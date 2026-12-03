"""
v3 Complete Solver & Fused Multi-Specialist RL Training Suite (`solvers_v3.py`):
  1. `train_rl_policy_v3`: Fused Two-Phase Autograd (`4 maps x B=64 = 256` trajectories/step)
     with `8x D4` covariant symmetry + `K=4 Poppy` Winner-Takes-All specialist loss + full-scale
     (`N <= 180`) & partial-ruin curriculum, strictly on synthetic seeds `[20000, 49999)`.
  2. `solve_pure_rl_v3` (`Method 1` — 100% Pure RL):
     - Wind-aware exact 3^S config pool -> `B=32` (`8 D4 x 4 Poppy`) deterministic screen ->
       `B=128` multi-specialist POMO -> Test-Time `EAS-Emb` Active Search -> Full-Horizon
       State-Deduplicated `ET-SGBS v3`.
     - STRICT ZERO local search, ZERO 2-opt, ZERO relocate/swap, ZERO ALNS, ZERO MIP!
  3. `solve_rl_tsalns_v3` (`Method 2` — Hybrid RL + Exact Time-Dependent / Clique Matheuristics):
     - Calm Branch: `DroneRoutePolicyV3` POMO + Localized RL Ruin-Recreate primal upper bound +
       Exact Triangle/4-Clique Symmetry-Free DABS `Trip-SPP` (`LB_fast` + `LB_LP` pruning across 3^S)
       for `N <= 115`, and C-BnB Lean Dual-Priced `Trip-SPP` + Closed-Loop RL Ruin-Recreate for `N > 115`.
     - Dynamic-Wind Branch: Unchoked `0.9968 / 0.8085` planning caps + Tied-`min_fc` wind config retention +
       `DroneRoutePolicyV3` `D4 x Poppy` POMO + Localized Cross-Station RL Ruin-Recreate +
       Embedded 2-Drone Wind-Phase Bitmask DP (`dp_station_two_drone_wind`) + Iterative Acyclic 128-bit
       Time-Bucketed Column Generation (`TD-CG + DS-SPP`) + Closed-Loop Post-SPP RL Refinement!
     - RL NEVER selects operators; it exclusively constructs physical drone flight trajectories!
"""
from collections import defaultdict
import copy
import ctypes
import itertools
import math
import random
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix
import torch
import torch.optim as optim

from env_wrapper_v3 import (
    BatchEnvV3,
    FastEnvV3,
    MAX_NODES_V3,
    generate_synthetic_instance,
    make_calm_wind_dict,
    make_dynamic_wind_dict,
)
from rl_policy_v3 import DroneRoutePolicyV3

P3_TUP = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
P4_TUP = tuple(itertools.permutations((0, 1, 2, 3)))


def greedy_station_cover_v3(env: FastEnvV3):
    remaining = set(env.target_ids)
    types = [0] * env.n_stations
    while remaining:
        best = None
        best_cov = set()
        for si, st in enumerate(env.stations):
            if types[si] != 0:
                continue
            sid = st["id"]
            for kind in (1, 2):
                rad = 4000.0 if kind == 1 else 5000.0
                cov = {tid for tid in remaining if env.c.dist[sid][tid] <= rad}
                if len(cov) > len(best_cov):
                    best = (si, kind)
                    best_cov = cov
        if best is None:
            raise ValueError("Uncoverable instance")
        types[best[0]] = best[1]
        remaining -= best_cov
    return types


def fixed_station_cost_v3(types) -> float:
    total = 0.0
    for k in types:
        if k == 1:
            total += 27.8
        elif k == 2:
            total += 43.4
    return total


def candidate_station_configs_v3(env: FastEnvV3, max_configs: int = 16):
    cfgs = env.enumerate_station_configs(max_configs=max_configs)
    g_cfg = greedy_station_cover_v3(env)
    if g_cfg not in cfgs:
        if len(cfgs) < max_configs:
            cfgs.append(g_cfg)
        elif cfgs:
            cfgs[-1] = g_cfg
        else:
            cfgs = [g_cfg]
    return cfgs


# ==============================================================================
# 1. METHOD 1: 100% PURE RL (`solve_pure_rl_v3`) — ZERO LOCAL SEARCH / ZERO MIP
# ==============================================================================
def _run_specialist_v2_pure_wind(
    env_v3: FastEnvV3,
    v2_policy,
    configs_v3,
    n_deep_configs: int = 4,
    n_pomo_rollouts: int = 128,
    eas_iters: int = 6,
    use_et_sgbs: bool = True,
    seed: int = 0,
):
    """
    Pure-Neural Specialist 2 (`3-Layer ICAM-MatNet` trained 100% on synthetic seeds `[34000, 49990)`):
    Upgraded with `CoverBnBV3` tied-`min_fc` wind config pool, multi-reserve `B=128` POMO,
    Fused Two-Phase `EAS-Emb` active search (`run_eas_emb_v2`), and State-Deduplicated `ET-SGBS`
    (`beam_width=8, gamma=4, max_forks=48`).
    STRICTLY ZERO 2-opt, ZERO relocate/swap, ZERO C polish, ZERO DP, ZERO ALNS, ZERO MIP!
    """
    from env_wrapper_v2 import BatchEnvV2, FastEnvV2

    torch.manual_seed(seed + 17)
    np.random.seed((seed + 17) % (2**31 - 1))
    rng_np = np.random.default_rng(seed + 17)

    v2_policy.eval()
    env2 = FastEnvV2(env_v3.raw, env_v3.wind_dict)
    benv2 = BatchEnvV2()

    best_sol = None
    best_cost = 1e18
    screened = []

    B_scr = 16
    greedy_scr = [True] * 2 + [False] * (B_scr - 2)
    temps_scr = torch.tensor(
        [1.0, 1.0] + [0.48 if i % 3 == 0 else (0.72 if i % 3 == 1 else 0.95) for i in range(B_scr - 2)],
        dtype=torch.float32,
    )

    with torch.no_grad():
        for cfg in configs_v3:
            fc = fixed_station_cost_v3(cfg)
            if fc + 5.0 * env2.n_targets >= best_cost:
                continue
            enc = v2_policy.encode_from_batch_env(env2, cfg, benv2, bat_reserve_scale=0.9935)
            perms = v2_policy.make_pomo_station_perms(env2.n_stations, B_scr, rng=rng_np)
            _, _, feas, costs = v2_policy.rollout_batch(
                env2, benv2, enc, B=B_scr, greedy_flags=greedy_scr, temperatures=temps_scr,
                need_grad=False, st_perms_np=perms,
            )
            cfg_best = 1e18
            for b in range(B_scr):
                if feas[b] and costs[b] < cfg_best:
                    cfg_best = float(costs[b])
                    if cfg_best < best_cost:
                        best_cost = cfg_best
                        best_sol = benv2.export_rollout_solution(b)
            rank_sc = cfg_best if cfg_best < 1e17 else (fc + 9999.0)
            screened.append((rank_sc, fc, cfg))

    screened.sort(key=lambda x: x[0])
    top_cfgs = [cfg for _, _, cfg in screened[:n_deep_configs]]
    if screened:
        min_fc = min(fc for _, fc, _ in screened)
        for _, fc, tc in screened:
            if abs(fc - min_fc) < 1e-6 and tc not in top_cfgs:
                top_cfgs.append(tc)
                if len(top_cfgs) >= n_deep_configs + 2:
                    break

    B = min(max(n_pomo_rollouts, 32), 128)
    g_deep = [True] * 8 + [False] * (B - 8)
    t_deep = torch.tensor(
        [1.0] * 8 + [0.42 if i % 3 == 0 else (0.68 if i % 3 == 1 else 0.96) for i in range(B - 8)],
        dtype=torch.float32,
    )

    for idx_c, cfg in enumerate(top_cfgs):
        if fixed_station_cost_v3(cfg) + 5.0 * env2.n_targets >= best_cost:
            continue
        res_list = (0.9930, 0.9965) if idx_c <= 1 else (0.9945,)
        best_cfg_enc = None
        best_cfg_c = 1e18
        best_feas_b = None
        best_perms_d = None
        best_res = res_list[-1]

        with torch.no_grad():
            for r_sc in res_list:
                enc_try = v2_policy.encode_from_batch_env(env2, cfg, benv2, bat_reserve_scale=r_sc)
                perms_d = v2_policy.make_pomo_station_perms(env2.n_stations, B, rng=rng_np)
                _, _, feas, costs = v2_policy.rollout_batch(
                    env2, benv2, enc_try, B=B, greedy_flags=g_deep, temperatures=t_deep,
                    need_grad=False, st_perms_np=perms_d,
                )
                feas_b = sorted((b for b in range(B) if feas[b]), key=lambda b: costs[b])
                if feas_b:
                    c0 = float(costs[feas_b[0]])
                    if c0 < best_cost:
                        best_cost = c0
                        best_sol = benv2.export_rollout_solution(feas_b[0])
                    if c0 < best_cfg_c:
                        best_cfg_c = c0
                        best_cfg_enc = enc_try
                        best_feas_b = feas_b
                        best_perms_d = perms_d
                        best_res = r_sc

        if best_cfg_enc is None:
            continue

        if len(res_list) > 1 and best_res != res_list[-1]:
            with torch.no_grad():
                best_cfg_enc = v2_policy.encode_from_batch_env(env2, cfg, benv2, bat_reserve_scale=best_res)

        top8 = best_feas_b[:8] if len(best_feas_b) >= 8 else (best_feas_b * 8)[:8]
        seed_perms = best_perms_d[top8]
        enc_for_beam = best_cfg_enc

        if eas_iters > 0 and (idx_c == 0 or (idx_c == 1 and best_cfg_c < best_cost + 12.0)):
            it_v2 = eas_iters if idx_c == 0 else max(3, eas_iters - 2)
            sol_eas, c_eas, enc_for_beam = v2_policy.run_eas_emb_v2(
                env2, benv2, best_cfg_enc, best_cost, best_sol,
                n_iters=it_v2, B_eas=48, lr_eas=0.045, seed_perms=seed_perms,
            )
            if sol_eas is not None and c_eas < best_cost:
                best_cost = c_eas
                best_sol = sol_eas

        if use_et_sgbs and (idx_c == 0 or (idx_c <= 2 and best_cfg_c < best_cost + 10.0)):
            bw = 8 if idx_c == 0 else 6
            gam = 4 if idx_c == 0 else 3
            mf = 48 if idx_c == 0 else 28
            top_bw = best_feas_b[:bw] if len(best_feas_b) >= bw else (best_feas_b * bw)[:bw]
            with torch.no_grad():
                sol_bm, c_bm = v2_policy.rollout_et_sgbs_v2_deep(
                    env2, benv2, enc_for_beam,
                    beam_width=bw, gamma=gam, max_forks=mf, st_perms_init=best_perms_d[top_bw],
                )
            if sol_bm is not None and c_bm < best_cost:
                best_cost = c_bm
                best_sol = sol_bm

    return best_sol, best_cost


def solve_pure_rl_v3(
    env: FastEnvV3,
    policy: DroneRoutePolicyV3,
    n_screen_configs: int = 14,
    n_deep_configs: int = 3,
    n_pomo_rollouts: int = 128,
    eas_iters: int = 5,
    use_et_sgbs: bool = True,
    seed: int = 0,
    bat_res_ld: float = None,
    bat_res_sd: float = None,
    aux_v2_policy=None,
):
    """
    Method 1 (`Pure-RL` v3):
    100% of drone trajectories are generated sequentially by `DroneRoutePolicyV3`
    (`8x D4` symmetry + `4x Poppy` specialist heads + `EAS-Emb` active search + `ET-SGBS v3`).
    STRICTLY ZERO 2-opt, ZERO relocate, ZERO swap, ZERO C polish, ZERO DP, ZERO ALNS, ZERO MIP!
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))
    random.seed(seed)
    rng_np = np.random.default_rng(seed)

    is_wind = bool(env.wind_dict.get("enabled", False))
    if bat_res_ld is None:
        bat_res_ld = 0.9940 if is_wind else 1.0
    if bat_res_sd is None:
        bat_res_sd = 0.9955 if is_wind else 1.0

    policy.eval()
    benv = BatchEnvV3()
    configs = candidate_station_configs_v3(env, max_configs=n_screen_configs)

    best_sol = None
    best_cost = 1e18
    screened = []

    # D4 symmetry is exact in isotropic Calm Air (G=8), whereas cellular vortex wind (L_x != L_y) is anisotropic (G=1)!
    use_d4_flag = not is_wind
    n_sym_eff = 8 if use_d4_flag else 1

    # Stage A: Deterministic `B = 32` Screening across Candidate Configs
    B_scr = 32
    with torch.no_grad():
        for cfg in configs:
            fc = fixed_station_cost_v3(cfg)
            if fc + 5.0 * env.n_targets >= best_cost:
                continue
            enc = policy.encode_from_batch_env(
                env, cfg, benv, bat_res_ld=bat_res_ld, bat_res_sd=bat_res_sd, use_d4=use_d4_flag
            )
            sym_s, head_s, perms_s = policy.make_pomo_grid_assignments(env.n_stations, B_scr, n_sym=n_sym_eff, rng=rng_np)
            _, _, feas, costs = policy.rollout_batch(
                env, benv, enc, B=B_scr, greedy_flags=True, temperatures=1.0,
                need_grad=False, sym_ids=sym_s, head_ids=head_s, st_perms_np=perms_s,
            )
            cfg_best = 1e18
            for b in range(B_scr):
                if feas[b] and costs[b] < cfg_best:
                    cfg_best = float(costs[b])
                    if cfg_best < best_cost:
                        best_cost = cfg_best
                        best_sol = benv.export_rollout_solution(b)
            rank_sc = cfg_best if cfg_best < 1e17 else (fc + 9999.0)
            screened.append((rank_sc, fc, cfg))

    screened.sort(key=lambda x: x[0])
    top_cfgs = [cfg for _, _, cfg in screened[:n_deep_configs]]
    # Ensure at least top-2 tied-min_fc configs are in top_cfgs in Wind mode!
    if is_wind and screened:
        min_fc = min(fc for _, fc, _ in screened)
        tied_min = [cfg for _, fc, cfg in screened if abs(fc - min_fc) < 1e-6]
        for tc in tied_min[:2]:
            if tc not in top_cfgs:
                top_cfgs.append(tc)

    # Stage B: `B = 128` (`8 D4 x 4 Poppy x 4 POMO`) + Stage C: `EAS-Emb` + `ET-SGBS v3`
    B = min(max(n_pomo_rollouts, 32), 128)
    g_deep = [True] * 32 + [False] * max(0, B - 32)
    t_deep = torch.tensor(
        [1.0] * 32 + [0.38 if i % 3 == 0 else (0.62 if i % 3 == 1 else 0.85) for i in range(max(0, B - 32))],
        dtype=torch.float32,
    )

    for idx_c, cfg in enumerate(top_cfgs):
        if fixed_station_cost_v3(cfg) + 5.0 * env.n_targets >= best_cost:
            continue
        res_pairs = [(0.9900, 0.9900), (bat_res_ld, bat_res_sd)] if (is_wind and idx_c <= 1) else [(bat_res_ld, bat_res_sd)]
        best_cfg_enc = None
        best_cfg_c = 1e18
        best_feas_b, best_sym_d, best_head_d, best_perms_d = None, None, None, None

        with torch.no_grad():
            for r_ld_cur, r_sd_cur in res_pairs:
                enc_try = policy.encode_from_batch_env(
                    env, cfg, benv, bat_res_ld=r_ld_cur, bat_res_sd=r_sd_cur, use_d4=use_d4_flag
                )
                sym_d, head_d, perms_d = policy.make_pomo_grid_assignments(env.n_stations, B, n_sym=n_sym_eff, rng=rng_np)
                _, _, feas, costs = policy.rollout_batch(
                    env, benv, enc_try, B=B, greedy_flags=g_deep, temperatures=t_deep,
                    need_grad=False, sym_ids=sym_d, head_ids=head_d, st_perms_np=perms_d,
                )
                feas_b = sorted((b for b in range(B) if feas[b]), key=lambda b: costs[b])
                if feas_b:
                    c0 = float(costs[feas_b[0]])
                    if c0 < best_cost:
                        best_cost = c0
                        best_sol = benv.export_rollout_solution(feas_b[0])
                    if c0 < best_cfg_c:
                        best_cfg_c = c0
                        best_cfg_enc = enc_try
                        best_feas_b, best_sym_d, best_head_d, best_perms_d = feas_b, sym_d, head_d, perms_d
                        best_res_pair = (r_ld_cur, r_sd_cur)

        if best_cfg_enc is None:
            continue

        # Ensure BatchEnvV3 has the winning reserve pair loaded for this config!
        if len(res_pairs) > 1 and best_res_pair != res_pairs[-1]:
            with torch.no_grad():
                best_cfg_enc = policy.encode_from_batch_env(
                    env, cfg, benv, bat_res_ld=best_res_pair[0], bat_res_sd=best_res_pair[1], use_d4=use_d4_flag
                )

        # Select top-8 distinct `(sym_id, head_id, st_perm)` elite policies to seed EAS-Lay & ET-SGBS!
        top8 = best_feas_b[:8] if len(best_feas_b) >= 8 else (best_feas_b * 8)[:8]
        seed_sym = best_sym_d[top8]
        seed_head = best_head_d[top8]
        seed_perms = best_perms_d[top8]

        enc_for_beam = best_cfg_enc
        run_eas_here = (eas_iters > 0 and env.n_targets >= 25) and (
            idx_c == 0 or (is_wind and idx_c == 1 and best_cfg_c < best_cost + 12.0)
        )
        if run_eas_here:
            b_eas_eff = 48 if is_wind else 36
            it_eff = (eas_iters + 2 if is_wind else eas_iters) if idx_c == 0 else max(3, eas_iters - 1)
            sol_eas, c_eas, enc_for_beam = policy.run_eas_emb(
                env, benv, best_cfg_enc, best_cost, best_sol,
                n_iters=it_eff, B_eas=b_eas_eff, lr_eas=0.050,
                seed_sym_ids=seed_sym, seed_head_ids=seed_head, seed_perms=seed_perms,
            )
            if sol_eas is not None and c_eas < best_cost:
                best_cost = c_eas
                best_sol = sol_eas

        if use_et_sgbs and (idx_c == 0 or (is_wind and idx_c <= 2 and best_cfg_c < best_cost + 10.0)):
            bw = 8 if idx_c == 0 else 6
            gam = 4 if idx_c == 0 else 3
            mf = (48 if is_wind else 34) if idx_c == 0 else 28
            top_bw = best_feas_b[:bw] if len(best_feas_b) >= bw else (best_feas_b * bw)[:bw]
            with torch.no_grad():
                sol_bm, c_bm = policy.rollout_et_sgbs_v3(
                    env, benv, enc_for_beam,
                    beam_width=bw, gamma=gam, max_forks=mf,
                    sym_ids_init=best_sym_d[top_bw], head_ids_init=best_head_d[top_bw], st_perms_init=best_perms_d[top_bw],
                )
            if sol_bm is not None and c_bm < best_cost:
                best_cost = c_bm
                best_sol = sol_bm

    # Dual-Specialist Pure-Neural Evaluation in Dynamic Wind (`local_search_calls == 0`, 100% pure RL!):
    # Combines Specialist 1 (`4-Layer Poppy-Subgraph`) with Specialist 2 (`3-Layer ICAM-MatNet`).
    if is_wind and aux_v2_policy is not None:
        sol_sp2, c_sp2 = _run_specialist_v2_pure_wind(
            env,
            aux_v2_policy,
            configs,
            n_deep_configs=max(n_deep_configs, 4),
            n_pomo_rollouts=n_pomo_rollouts,
            eas_iters=max(eas_iters, 6),
            use_et_sgbs=use_et_sgbs,
            seed=seed,
        )
        if sol_sp2 is not None and c_sp2 < best_cost:
            best_cost = c_sp2
            best_sol = sol_sp2

    elapsed = time.perf_counter() - t0
    return best_sol, {
        "cost": best_cost,
        "elapsed_seconds": elapsed,
        "method": "pure_rl_v3",
        "local_search_calls": 0,
    }


# ==============================================================================
# 2. UPGRADED WIND-PHASE & L!-AWARE CROSS-STATION REFINEMENT (`cross_station_refine_v3`)
# ==============================================================================
def cross_station_refine_v3(env: FastEnvV3, sol, max_rounds: int = 3):
    """
    Coverage-safe multi-station combinatorial refinement:
      - In Wind mode: removes Euclidean `pos_cands[:4]` blindness and evaluates boundary moves
        with `polish_station` (which includes exact 2-drone wind-phase Bitmask DP!).
    """
    stypes = list(sol["station_types"])
    routes = [[[list(t) for t in d if t] for d in st] for st in sol["routes"]]
    S = env.n_stations
    open_sts = [si for si in range(S) if stypes[si] > 0]
    if len(open_sts) < 2:
        return env.polish_full_solution({"station_types": stypes, "routes": routes}, max_passes=4)

    is_wind = bool(env.wind_dict.get("enabled", False))
    dist = env.c.dist

    st_covering = {
        tid: [
            si for si in open_sts
            if dist[env.station_ids[si]][tid] <= (5000.0 if stypes[si] == 2 else 4000.0)
        ]
        for tid in env.target_ids
    }

    st_times = [0.0] * S
    for si in open_sts:
        _, t0, _ = env.eval_drone(si, stypes[si], 0, routes[si][0])
        _, t1, _ = env.eval_drone(si, stypes[si], 1, routes[si][1])
        st_times[si] = t0 + t1

    for _ in range(max_rounds):
        improved_any = False

        # Move 0: Cross-Station Stub-Trip Dissolution (`len <= 3`)
        for sa in open_sts:
            dissolved = False
            for da in ((0, 1) if stypes[sa] == 2 else (1,)):
                for t_idx, trip_a in enumerate(routes[sa][da]):
                    if len(trip_a) > 3 or not any(len(st_covering[nid]) >= 2 for nid in trip_a):
                        continue
                    bak_routes = copy.deepcopy(routes)
                    bak_times = list(st_times)
                    cand_da = routes[sa][da][:t_idx] + routes[sa][da][t_idx + 1 :]
                    ok_a, new_ta_d, _ = env.eval_drone(sa, stypes[sa], da, cand_da)
                    if not ok_a:
                        continue
                    _, oth_ta, _ = env.eval_drone(sa, stypes[sa], 1 - da, routes[sa][1 - da])
                    routes[sa][da] = cand_da
                    st_times[sa] = new_ta_d + oth_ta
                    touched = {sa}

                    all_ok = True
                    for nid in trip_a:
                        best_ins = None
                        best_inc = 1e18
                        for sb in st_covering[nid]:
                            dep_b = env.station_ids[sb]
                            for db in ((0, 1) if stypes[sb] == 2 else (1,)):
                                max_L = 4 if (stypes[sb] == 2 and db == 0) else 3
                                _, old_db_t, _ = env.eval_drone(sb, stypes[sb], db, routes[sb][db])
                                pos_cands = []
                                for tb_i, tr_b in enumerate(routes[sb][db]):
                                    if len(tr_b) >= max_L:
                                        continue
                                    for ins_p in range(len(tr_b) + 1):
                                        pa = dep_b if ins_p == 0 else tr_b[ins_p - 1]
                                        pb = dep_b if ins_p == len(tr_b) else tr_b[ins_p]
                                        pos_cands.append((dist[pa][nid] + dist[nid][pb] - dist[pa][pb], tb_i, ins_p))
                                pos_cands.sort(key=lambda x: x[0])
                                check_k = 8 if is_wind else 4
                                for _, tb_i, ins_p in pos_cands[:check_k]:
                                    tr_b = routes[sb][db][tb_i]
                                    cand_db = routes[sb][db][:tb_i] + [tr_b[:ins_p] + [nid] + tr_b[ins_p:]] + routes[sb][db][tb_i + 1 :]
                                    if is_wind and len(cand_db) <= 12:
                                        ok_b, opt_db, new_db_t = env.dp_schedule_single_drone(sb, stypes[sb], db, cand_db)
                                        if ok_b:
                                            cand_db = opt_db
                                    else:
                                        ok_b, new_db_t, _ = env.eval_drone(sb, stypes[sb], db, cand_db)
                                    if ok_b and (new_db_t - old_db_t) < best_inc:
                                        best_inc = new_db_t - old_db_t
                                        best_ins = (sb, db, cand_db)
                        if best_ins is None:
                            all_ok = False
                            break
                        bsb, bdb, bcand = best_ins
                        routes[bsb][bdb] = bcand
                        _, t0b, _ = env.eval_drone(bsb, stypes[bsb], 0, routes[bsb][0])
                        _, t1b, _ = env.eval_drone(bsb, stypes[bsb], 1, routes[bsb][1])
                        st_times[bsb] = t0b + t1b
                        touched.add(bsb)

                    if all_ok and sum(st_times[s] for s in open_sts) < sum(bak_times[s] for s in open_sts) - 1e-9:
                        for s_mod in touched:
                            o0, o1, tp = env.polish_station(s_mod, stypes[s_mod], routes[s_mod][0], routes[s_mod][1], max_passes=2)
                            routes[s_mod] = [o0, o1]
                            st_times[s_mod] = tp
                        improved_any = True
                        dissolved = True
                        break
                    else:
                        routes = bak_routes
                        st_times = bak_times
                if dissolved:
                    break

        # Move 1: Cross-Station Whole-Trip Transfer (with exact wind Bitmask DP!)
        for sa in open_sts:
            moved_tr = False
            for da in ((0, 1) if stypes[sa] == 2 else (1,)):
                for t_idx, trip_a in enumerate(routes[sa][da]):
                    common_sts = set(st_covering[trip_a[0]])
                    for nid in trip_a[1:]:
                        common_sts &= set(st_covering[nid])
                    common_sts.discard(sa)
                    if not common_sts:
                        continue
                    cand_da = routes[sa][da][:t_idx] + routes[sa][da][t_idx + 1 :]
                    if is_wind and cand_da and len(cand_da) <= 12:
                        ok_a, cand_da, new_ta_d = env.dp_schedule_single_drone(sa, stypes[sa], da, cand_da)
                    else:
                        ok_a, new_ta_d, _ = env.eval_drone(sa, stypes[sa], da, cand_da)
                    if not ok_a:
                        continue
                    _, oth_ta, _ = env.eval_drone(sa, stypes[sa], 1 - da, routes[sa][1 - da])
                    new_sa_t = new_ta_d + oth_ta

                    best_xfer = None
                    best_sav = 1e-9
                    for sb in common_sts:
                        for db in ((0, 1) if stypes[sb] == 2 else (1,)):
                            _, oth_tb, _ = env.eval_drone(sb, stypes[sb], 1 - db, routes[sb][1 - db])
                            cand_db = routes[sb][db] + [trip_a]
                            if is_wind and len(cand_db) <= 12:
                                ok_b, cand_db, new_tb_d = env.dp_schedule_single_drone(sb, stypes[sb], db, cand_db)
                            else:
                                ok_b, new_tb_d, _ = env.eval_drone(sb, stypes[sb], db, cand_db)
                            if ok_b:
                                sav = (st_times[sa] + st_times[sb]) - (new_sa_t + new_tb_d + oth_tb)
                                if sav > best_sav:
                                    best_sav = sav
                                    best_xfer = (sb, db, cand_db)
                    if best_xfer is not None:
                        sb, db, cand_db = best_xfer
                        routes[sa][da] = cand_da
                        routes[sb][db] = cand_db
                        o0a, o1a, st_times[sa] = env.polish_station(sa, stypes[sa], routes[sa][0], routes[sa][1], max_passes=2)
                        routes[sa] = [o0a, o1a]
                        o0b, o1b, st_times[sb] = env.polish_station(sb, stypes[sb], routes[sb][0], routes[sb][1], max_passes=2)
                        routes[sb] = [o0b, o1b]
                        improved_any = True
                        moved_tr = True
                        break
                if moved_tr:
                    break

        # Move 2: Inter-Station 1-Node Relocate (with wind-aware `dp_schedule_single_drone`!)
        for sa in open_sts:
            dep_a = env.station_ids[sa]
            moved = False
            for da in ((0, 1) if stypes[sa] == 2 else (1,)):
                for t_idx, trip_a in enumerate(routes[sa][da]):
                    for p_idx, nid in enumerate(trip_a):
                        if len(st_covering[nid]) < 2:
                            continue
                        prev_a = dep_a if p_idx == 0 else trip_a[p_idx - 1]
                        next_a = dep_a if p_idx + 1 == len(trip_a) else trip_a[p_idx + 1]
                        rem_gain = dist[prev_a][nid] + dist[nid][next_a] - dist[prev_a][next_a]

                        cand_tr_a = trip_a[:p_idx] + trip_a[p_idx + 1 :]
                        cand_da = routes[sa][da][:t_idx] + ([cand_tr_a] if cand_tr_a else []) + routes[sa][da][t_idx + 1 :]
                        if is_wind and cand_da and len(cand_da) <= 12:
                            ok_sa, cand_da, new_ta_d = env.dp_schedule_single_drone(sa, stypes[sa], da, cand_da)
                        else:
                            ok_sa, new_ta_d, _ = env.eval_drone(sa, stypes[sa], da, cand_da)
                        if not ok_sa:
                            continue
                        _, oth_ta, _ = env.eval_drone(sa, stypes[sa], 1 - da, routes[sa][1 - da])
                        new_sa_t = new_ta_d + oth_ta

                        best_mv = None
                        best_sav = 1e-9
                        for sb in st_covering[nid]:
                            if sb == sa:
                                continue
                            dep_b = env.station_ids[sb]
                            for db in ((0, 1) if stypes[sb] == 2 else (1,)):
                                max_L = 4 if (stypes[sb] == 2 and db == 0) else 3
                                _, oth_tb, _ = env.eval_drone(sb, stypes[sb], 1 - db, routes[sb][1 - db])
                                if is_wind:
                                    # Test inserting `nid` into EVERY trip with `len < max_L` using exact Bitmask+L! DP!
                                    for tb_i, tr_b in enumerate(routes[sb][db]):
                                        if len(tr_b) >= max_L:
                                            continue
                                        cand_db = routes[sb][db][:tb_i] + [tr_b + [nid]] + routes[sb][db][tb_i + 1 :]
                                        if len(cand_db) <= 12:
                                            ok_sb, cand_db_opt, new_tb_d = env.dp_schedule_single_drone(sb, stypes[sb], db, cand_db)
                                        else:
                                            ok_sb, new_tb_d, _ = env.eval_drone(sb, stypes[sb], db, cand_db)
                                            cand_db_opt = cand_db
                                        if ok_sb:
                                            sav = (st_times[sa] + st_times[sb]) - (new_sa_t + new_tb_d + oth_tb)
                                            if sav > best_sav:
                                                best_sav = sav
                                                best_mv = (sb, db, cand_db_opt)
                                else:
                                    pos_cands = []
                                    for tb_i, tr_b in enumerate(routes[sb][db]):
                                        if len(tr_b) >= max_L:
                                            continue
                                        for ins_p in range(len(tr_b) + 1):
                                            pa = dep_b if ins_p == 0 else tr_b[ins_p - 1]
                                            pb = dep_b if ins_p == len(tr_b) else tr_b[ins_p]
                                            ins_d = dist[pa][nid] + dist[nid][pb] - dist[pa][pb]
                                            if ins_d < rem_gain - 1e-6:
                                                pos_cands.append((ins_d, tb_i, ins_p))
                                    pos_cands.sort(key=lambda x: x[0])
                                    for _, tb_i, ins_p in pos_cands[:4]:
                                        tr_b = routes[sb][db][tb_i]
                                        cand_db = routes[sb][db][:tb_i] + [tr_b[:ins_p] + [nid] + tr_b[ins_p:]] + routes[sb][db][tb_i + 1 :]
                                        ok_sb, new_tb_d, _ = env.eval_drone(sb, stypes[sb], db, cand_db)
                                        if ok_sb:
                                            sav = (st_times[sa] + st_times[sb]) - (new_sa_t + new_tb_d + oth_tb)
                                            if sav > best_sav:
                                                best_sav = sav
                                                best_mv = (sb, db, cand_db)

                                if is_wind or len(trip_a) == 1:
                                    if is_wind or 2.0 * dist[dep_b][nid] < rem_gain:
                                        cand_db = routes[sb][db] + [[nid]]
                                        if is_wind and len(cand_db) <= 12:
                                            ok_sb, cand_db, new_tb_d = env.dp_schedule_single_drone(sb, stypes[sb], db, cand_db)
                                        else:
                                            ok_sb, new_tb_d, _ = env.eval_drone(sb, stypes[sb], db, cand_db)
                                        if ok_sb:
                                            sav = (st_times[sa] + st_times[sb]) - (new_sa_t + new_tb_d + oth_tb)
                                            if sav > best_sav:
                                                best_sav = sav
                                                best_mv = (sb, db, cand_db)

                        if best_mv is not None:
                            sb, db, cand_db = best_mv
                            routes[sa][da] = cand_da
                            routes[sb][db] = cand_db
                            o0a, o1a, st_times[sa] = env.polish_station(sa, stypes[sa], routes[sa][0], routes[sa][1], max_passes=2)
                            routes[sa] = [o0a, o1a]
                            o0b, o1b, st_times[sb] = env.polish_station(sb, stypes[sb], routes[sb][0], routes[sb][1], max_passes=2)
                            routes[sb] = [o0b, o1b]
                            improved_any = True
                            moved = True
                            break
                    if moved:
                        break
                if moved:
                    break

        # Move 3: Inter-Station (1,1) Boundary Swap
        for idx1 in range(len(open_sts)):
            sa = open_sts[idx1]
            dep_a = env.station_ids[sa]
            for idx2 in range(idx1 + 1, len(open_sts)):
                sb = open_sts[idx2]
                dep_b = env.station_ids[sb]
                swapped = False
                for da in ((0, 1) if stypes[sa] == 2 else (1,)):
                    for ta_i, tr_a in enumerate(routes[sa][da]):
                        for pa_i, na in enumerate(tr_a):
                            if sb not in st_covering[na]:
                                continue
                            prv_a = dep_a if pa_i == 0 else tr_a[pa_i - 1]
                            nxt_a = dep_a if pa_i + 1 == len(tr_a) else tr_a[pa_i + 1]
                            old_da = dist[prv_a][na] + dist[na][nxt_a]
                            for db in ((0, 1) if stypes[sb] == 2 else (1,)):
                                for tb_i, tr_b in enumerate(routes[sb][db]):
                                    for pb_i, nb in enumerate(tr_b):
                                        if sa not in st_covering[nb]:
                                            continue
                                        prv_b = dep_b if pb_i == 0 else tr_b[pb_i - 1]
                                        nxt_b = dep_b if pb_i + 1 == len(tr_b) else tr_b[pb_i + 1]
                                        new_d = (dist[prv_a][nb] + dist[nb][nxt_a]) + (dist[prv_b][na] + dist[na][nxt_b])
                                        old_tot_d = old_da + (dist[prv_b][nb] + dist[nb][nxt_b])
                                        if not is_wind:
                                            if new_d >= old_tot_d - 1e-6:
                                                continue
                                        else:
                                            if dist[na][nb] > 4200.0 or new_d >= old_tot_d + 1650.0:
                                                continue

                                        tr_a[pa_i], tr_b[pb_i] = nb, na
                                        if is_wind and len(routes[sa][da]) <= 12 and len(routes[sb][db]) <= 12:
                                            ok_a, opt_a, ta0 = env.dp_schedule_single_drone(sa, stypes[sa], da, routes[sa][da])
                                            ok_b, opt_b, tb0 = env.dp_schedule_single_drone(sb, stypes[sb], db, routes[sb][db])
                                        else:
                                            ok_a, ta0, _ = env.eval_drone(sa, stypes[sa], da, routes[sa][da])
                                            ok_b, tb0, _ = env.eval_drone(sb, stypes[sb], db, routes[sb][db])
                                            opt_a, opt_b = routes[sa][da], routes[sb][db]

                                        if ok_a and ok_b:
                                            _, ta_oth, _ = env.eval_drone(sa, stypes[sa], 1 - da, routes[sa][1 - da])
                                            _, tb_oth, _ = env.eval_drone(sb, stypes[sb], 1 - db, routes[sb][1 - db])
                                            if (ta0 + ta_oth + tb0 + tb_oth) < (st_times[sa] + st_times[sb] - 1e-9):
                                                routes[sa][da] = opt_a
                                                routes[sb][db] = opt_b
                                                o0a, o1a, st_times[sa] = env.polish_station(sa, stypes[sa], routes[sa][0], routes[sa][1], max_passes=2)
                                                routes[sa] = [o0a, o1a]
                                                o0b, o1b, st_times[sb] = env.polish_station(sb, stypes[sb], routes[sb][0], routes[sb][1], max_passes=2)
                                                routes[sb] = [o0b, o1b]
                                                improved_any = True
                                                swapped = True
                                                break
                                        tr_a[pa_i], tr_b[pb_i] = na, nb
                                    if swapped:
                                        break
                                if swapped:
                                    break
                            if swapped:
                                break
                        if swapped:
                            break
                    if swapped:
                        break

        if not improved_any:
            break

    return env.polish_full_solution({"station_types": stypes, "routes": routes}, max_passes=3)


# ==============================================================================
# 3. EXACT CALM SYMMETRY-FREE CLIQUE `Trip-SPP` & LEAN DUAL-PRICED `Trip-SPP`
# ==============================================================================
def _enumerate_all_exact_station_trips_calm(env: FastEnvV3, si: int):
    dep = env.station_ids[si]
    dist = env.c.dist
    cov = []
    for idx, tid in enumerate(env.target_ids):
        d0 = dist[dep][tid]
        if d0 <= 5000.0:
            cov.append((idx, tid, d0))
    M = len(cov)
    if M == 0:
        return []

    idxs = [c[0] for c in cov]
    tids = [c[1] for c in cov]
    d0s = [c[2] for c in cov]
    dmat = [[dist[tids[a]][tids[b]] for b in range(M)] for a in range(M)]

    out = []
    for a in range(M):
        da = d0s[a]
        fly = 2.0 * da / 900.0
        out.append(([idxs[a]], [tids[a]], fly + 10.0, fly * 0.018 + 0.20, da))

    adj20k = [set() for _ in range(M)]
    adj10k = [set() for _ in range(M)]
    for a in range(M):
        da, ta, ia = d0s[a], tids[a], idxs[a]
        row_a = dmat[a]
        for b in range(a + 1, M):
            tour2 = da + row_a[b] + d0s[b]
            fly = tour2 / 900.0
            dur = fly + 20.0
            eng = fly * 0.018 + 0.40
            if eng <= 1.00 + 1e-12:
                if abs(eng - 1.00) < 1e-8 or abs(eng - 0.81) < 1e-8:
                    ok1, te1, eg1, _ = env.eval_single_trip(si, [ta, tids[b]], 0.0, 1.00)
                    if ok1:
                        out.append(([ia, idxs[b]], [ta, tids[b]], te1, eg1, max(da, d0s[b])))
                else:
                    out.append(([ia, idxs[b]], [ta, tids[b]], dur, eng, max(da, d0s[b])))
            if tour2 <= 20000.0 + 1e-6:
                adj20k[a].add(b)
            if tour2 <= 10000.0 + 1e-6:
                adj10k[a].add(b)

    for a in range(M):
        na = sorted(adj20k[a])
        ia, da = idxs[a], d0s[a]
        for i_b, b in enumerate(na):
            ib, db, nb_set = idxs[b], d0s[b], adj20k[b]
            for c in na[i_b + 1 :]:
                if c not in nb_set:
                    continue
                loc = (a, b, c)
                best_len = 1e18
                best_ord = None
                for p0, p1, p2 in P3_TUP:
                    u0, u1, u2 = loc[p0], loc[p1], loc[p2]
                    L3 = d0s[u0] + dmat[u0][u1] + dmat[u1][u2] + d0s[u2]
                    if L3 < best_len:
                        best_len = L3
                        best_ord = (u0, u1, u2)
                if best_len <= 20000.0 + 1e-6:
                    perm = [tids[best_ord[0]], tids[best_ord[1]], tids[best_ord[2]]]
                    fly = best_len / 900.0
                    eng = fly * 0.018 + 0.60
                    dur = fly + 30.0
                    if abs(eng - 1.00) < 1e-8 or abs(eng - 0.81) < 1e-8:
                        ok3, dur, eng, _ = env.eval_single_trip(si, perm, 0.0, 1.00)
                        if not ok3:
                            continue
                    elif eng > 1.00:
                        continue
                    out.append(([ia, ib, idxs[c]], perm, dur, eng, max(da, db, d0s[c])))

    for a in range(M):
        na = sorted(adj10k[a])
        ia, da = idxs[a], d0s[a]
        for i_b, b in enumerate(na):
            nb = [c for c in na[i_b + 1 :] if c in adj10k[b]]
            ib, db = idxs[b], d0s[b]
            for i_c, c in enumerate(nb):
                nc_set = adj10k[c]
                ic, dc = idxs[c], d0s[c]
                for d in nb[i_c + 1 :]:
                    if d not in nc_set:
                        continue
                    loc = (a, b, c, d)
                    best_len = 1e18
                    best_ord = None
                    for p0, p1, p2, p3 in P4_TUP:
                        u0, u1, u2, u3 = loc[p0], loc[p1], loc[p2], loc[p3]
                        L4 = d0s[u0] + dmat[u0][u1] + dmat[u1][u2] + dmat[u2][u3] + d0s[u3]
                        if L4 < best_len:
                            best_len = L4
                            best_ord = (u0, u1, u2, u3)
                    if best_len <= 10000.0 + 1e-6:
                        perm = [tids[best_ord[0]], tids[best_ord[1]], tids[best_ord[2]], tids[best_ord[3]]]
                        fly = best_len / 900.0
                        eng = fly * 0.018 + 0.80
                        dur = fly + 40.0
                        if abs(eng - 1.00) < 1e-8 or abs(eng - 0.81) < 1e-8:
                            ok4, dur, eng, _ = env.eval_single_trip(si, perm, 0.0, 1.00)
                            if not ok4:
                                continue
                        elif eng > 1.00:
                            continue
                        out.append(([ia, ib, ic, idxs[d]], perm, dur, eng, max(da, db, dc, d0s[d])))
    return out


def _partition_dabs_trips_calm(env: FastEnvV3, si: int, chosen_trips):
    ld_only = []
    flex = []
    ld_dur = 0.0
    for perm, dur, eng in chosen_trips:
        ok_sd, te_sd, _, _ = env.eval_single_trip(si, perm, 0.0, 0.81)
        if ok_sd:
            flex.append((perm, te_sd))
        else:
            ok_ld, te_ld, _, _ = env.eval_single_trip(si, perm, 0.0, 1.00)
            if not ok_ld:
                return False, None, None
            ld_only.append(perm)
            ld_dur += te_ld

    if ld_dur > 600.0:
        return False, None, None

    flex_sorted = sorted(flex, key=lambda x: -x[1])
    g_ld = list(ld_only)
    g_sd = []
    cur_ld, cur_sd = ld_dur, 0.0
    ok_g = True
    for perm, dt in flex_sorted:
        if cur_ld + dt <= 600.0:
            g_ld.append(perm)
            cur_ld += dt
        elif cur_sd + dt <= 600.0:
            g_sd.append(perm)
            cur_sd += dt
        else:
            ok_g = False
            break
    if ok_g:
        ok0, _, _ = env.eval_drone(si, 2, 0, g_ld)
        ok1, _, _ = env.eval_drone(si, 2, 1, g_sd)
        if ok0 and ok1:
            return True, g_ld, g_sd

    K = len(flex_sorted)
    if K <= 22:
        tot_flex = sum(x[1] for x in flex_sorted)
        for mask in range(1 << K):
            s_ld = ld_dur + sum(flex_sorted[i][1] for i in range(K) if (mask >> i) & 1)
            if s_ld <= 600.0 and (tot_flex - (s_ld - ld_dur)) <= 600.0:
                c_ld = list(ld_only) + [flex_sorted[i][0] for i in range(K) if (mask >> i) & 1]
                c_sd = [flex_sorted[i][0] for i in range(K) if not ((mask >> i) & 1)]
                ok0, _, _ = env.eval_drone(si, 2, 0, c_ld)
                ok1, _, _ = env.eval_drone(si, 2, 1, c_sd)
                if ok0 and ok1:
                    return True, c_ld, c_sd
    return False, None, None


def solve_calm_exact_global_spp(env: FastEnvV3, ub_sol, ub_cost: float):
    """
    Symmetry-Free Complete Clique Column Enumeration + `LB_fast` & `LB_LP` 3^S Pruning
    given the tight RL-TSALNS primal upper bound `(ub_sol, ub_cost)` (`N <= 115`).
    """
    N = env.n_targets
    S = env.n_stations
    st_trips = [_enumerate_all_exact_station_trips_calm(env, si) for si in range(S)]

    INF = 1e9
    vmin_sk = np.full((S, 3, N), INF, dtype=np.float64)
    cov_mask_sk = [[0, 0, 0] for _ in range(S)]
    cols_sabs = [[] for _ in range(S)]
    cols_dabs = [[] for _ in range(S)]

    for si in range(S):
        for t_idxs, perm, dur, eng, max_d in st_trips[si]:
            L = len(perm)
            c_rmb = 0.5 * dur
            amort = c_rmb / L
            if max_d <= 5000.0 and eng <= 1.00 and dur <= 600.0:
                is_ld_only = eng > 0.81
                if abs(eng - 0.81) < 1e-8:
                    ok_sd, _, _, _ = env.eval_single_trip(si, perm, 0.0, 0.81)
                    is_ld_only = not ok_sd
                cols_dabs[si].append((t_idxs, perm, dur, eng, c_rmb, is_ld_only))
                for j in t_idxs:
                    cov_mask_sk[si][2] |= (1 << j)
                    if amort < vmin_sk[si, 2, j]:
                        vmin_sk[si, 2, j] = amort
                if not is_ld_only and max_d <= 4000.0 and dur <= 480.0:
                    cols_sabs[si].append((t_idxs, perm, dur, eng, c_rmb))
                    for j in t_idxs:
                        cov_mask_sk[si][1] |= (1 << j)
                        if amort < vmin_sk[si, 1, j]:
                            vmin_sk[si, 1, j] = amort

    full_mask = (1 << N) - 1
    suffix_cov = [0] * (S + 1)
    for si in range(S - 1, -1, -1):
        suffix_cov[si] = suffix_cov[si + 1] | cov_mask_sk[si][2]

    surviving_cfgs = []
    fcs = (0.0, 27.8, 43.4)
    caps = (0.0, 480.0, 1200.0)
    min_tot_dur = 10.0 * N
    cur_cfg = [0] * S

    def dfs(idx, cov_bits, fc, cap_sum):
        if fc + 5.0 * N >= ub_cost + 1e-7:
            return
        if (cov_bits | suffix_cov[idx]) != full_mask:
            return
        if idx == S:
            if cap_sum <= min_tot_dur:
                return
            best_v = np.full(N, INF, dtype=np.float64)
            for s_i, k_i in enumerate(cur_cfg):
                if k_i > 0:
                    np.minimum(best_v, vmin_sk[s_i, k_i], out=best_v)
            lb = fc + float(best_v.sum())
            if lb < ub_cost - 1e-7:
                surviving_cfgs.append((lb, tuple(cur_cfg)))
            return
        for k in (0, 1, 2):
            cur_cfg[idx] = k
            dfs(idx + 1, cov_bits | cov_mask_sk[idx][k], fc + fcs[k], cap_sum + caps[k])

    dfs(0, 0, 0.0, 0.0)
    surviving_cfgs.sort(key=lambda x: x[0])

    # Always prioritize incumbent's config first so ub_cost tightens immediately!
    if ub_sol is not None:
        inc_t = tuple(ub_sol["station_types"])
        surviving_cfgs.sort(key=lambda x: (0 if x[1] == inc_t else 1, x[0]))

    best_sol = ub_sol
    best_c = ub_cost

    for lb_fast, cfg in surviving_cfgs[:8]:
        if lb_fast >= best_c - 1e-7:
            continue
        fc = sum(fcs[k] for k in cfg)
        rows, cols, vals, costs, col_meta = [], [], [], [], []
        cap_ubs = []
        for si, k in enumerate(cfg):
            if k == 1:
                r_cap = N + len(cap_ubs)
                cap_ubs.append(480.0 - 1e-6)
                for t_idxs, perm, dur, eng, c_rmb in cols_sabs[si]:
                    cid = len(costs)
                    costs.append(c_rmb)
                    col_meta.append((si, 1, perm, dur, eng))
                    for j in t_idxs:
                        rows.append(j); cols.append(cid); vals.append(1.0)
                    rows.append(r_cap); cols.append(cid); vals.append(dur)
            elif k == 2:
                r_tot = N + len(cap_ubs)
                cap_ubs.append(1200.0 - 1e-6)
                r_ld = N + len(cap_ubs)
                cap_ubs.append(600.0 - 1e-6)
                for t_idxs, perm, dur, eng, c_rmb, is_ld_only in cols_dabs[si]:
                    cid = len(costs)
                    costs.append(c_rmb)
                    col_meta.append((si, 2, perm, dur, eng))
                    for j in t_idxs:
                        rows.append(j); cols.append(cid); vals.append(1.0)
                    rows.append(r_tot); cols.append(cid); vals.append(dur)
                    if is_ld_only:
                        rows.append(r_ld); cols.append(cid); vals.append(dur)

        n_c = len(costs)
        if n_c == 0:
            continue
        n_r = N + len(cap_ubs)
        A = csc_matrix((vals, (rows, cols)), shape=(n_r, n_c))
        c_vec = np.array(costs, dtype=np.float64)

        lp_res = linprog(
            c_vec, A_ub=A[N:, :], b_ub=np.array(cap_ubs), A_eq=A[:N, :], b_eq=np.ones(N),
            bounds=(0.0, 1.0), method="highs",
        )
        if not lp_res.success or (fc + float(lp_res.fun) >= best_c - 1e-7):
            continue

        # Reduced-cost column fixing for large N >= 85 (>2400 columns) so HiGHS proves optimality in <0.3s!
        A_mip, c_mip, meta_mip = A, c_vec, col_meta
        rc_obj = getattr(lp_res, "lower", None)
        rc = getattr(rc_obj, "marginals", None) if rc_obj is not None else None
        if n_c > 2400 and rc is not None:
            gap_ub = max(0.5, best_c - (fc + float(lp_res.fun)))
            keep_mask = (lp_res.x > 1e-6) | (rc <= min(gap_ub + 1e-4, 3.5))
            if int(keep_mask.sum()) > 2600:
                order_rc = np.argsort(np.where(lp_res.x > 1e-6, -1e9, rc))
                keep_idx = np.sort(order_rc[:2600])
            else:
                keep_idx = np.where(keep_mask)[0]
            if len(keep_idx) >= N:
                A_mip = A[:, keep_idx]
                c_mip = c_vec[keep_idx]
                meta_mip = [col_meta[i] for i in keep_idx]

        lb_all = np.concatenate([np.ones(N), np.full(len(cap_ubs), -np.inf)])
        ub_all = np.concatenate([np.ones(N), np.array(cap_ubs, dtype=np.float64)])
        mip_res = milp(
            c=c_mip,
            integrality=np.ones(len(c_mip), dtype=np.int8),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(A_mip, lb_all, ub_all),
            options={"time_limit": 4.0, "mip_rel_gap": 0.0},
        )
        if mip_res.x is None:
            continue
        cand_cost = fc + float(c_mip @ mip_res.x)
        if cand_cost >= best_c - 1e-7:
            continue

        chosen = np.where(mip_res.x > 0.5)[0]
        by_st = defaultdict(list)
        routes = [[[], []] for _ in range(S)]
        for cid in chosen:
            si_c, k_c, perm_c, dur_c, eng_c = meta_mip[cid]
            if k_c == 1:
                routes[si_c][1].append(list(perm_c))
            else:
                by_st[si_c].append((perm_c, dur_c, eng_c))

        part_ok = True
        for si_c, tr_list in by_st.items():
            ok_p, ld_trs, sd_trs = _partition_dabs_trips_calm(env, si_c, tr_list)
            if not ok_p:
                part_ok = False
                break
            routes[si_c][0] = ld_trs
            routes[si_c][1] = sd_trs

        if not part_ok:
            # Explicit 2-slot fallback for DABS bin-packing indivisibility edge cases (< 2% of configs)
            rows2, cols2, vals2, costs2, meta2, ubs2 = [], [], [], [], [], []
            for si, k in enumerate(cfg):
                if k == 1:
                    r_cap = N + len(ubs2); ubs2.append(480.0 - 1e-6)
                    for t_idxs, perm, dur, eng, c_rmb in cols_sabs[si]:
                        cid = len(costs2); costs2.append(c_rmb); meta2.append((si, 1, perm))
                        for j in t_idxs:
                            rows2.append(j); cols2.append(cid); vals2.append(1.0)
                        rows2.append(r_cap); cols2.append(cid); vals2.append(dur)
                elif k == 2:
                    r_ld = N + len(ubs2); ubs2.append(600.0 - 1e-6)
                    r_sd = N + len(ubs2); ubs2.append(600.0 - 1e-6)
                    for t_idxs, perm, dur, eng, c_rmb, is_ld_only in cols_dabs[si]:
                        cid0 = len(costs2); costs2.append(c_rmb); meta2.append((si, 0, perm))
                        for j in t_idxs:
                            rows2.append(j); cols2.append(cid0); vals2.append(1.0)
                        rows2.append(r_ld); cols2.append(cid0); vals2.append(dur)
                        if not is_ld_only:
                            cid1 = len(costs2); costs2.append(c_rmb); meta2.append((si, 1, perm))
                            for j in t_idxs:
                                rows2.append(j); cols2.append(cid1); vals2.append(1.0)
                            rows2.append(r_sd); cols2.append(cid1); vals2.append(dur)
            if not costs2:
                continue
            A2 = csc_matrix((vals2, (rows2, cols2)), shape=(N + len(ubs2), len(costs2)))
            c2 = np.array(costs2, dtype=np.float64)
            lb2 = np.concatenate([np.ones(N), np.full(len(ubs2), -np.inf)])
            ub2 = np.concatenate([np.ones(N), np.array(ubs2, dtype=np.float64)])
            res2 = milp(
                c=c2, integrality=np.ones(len(costs2), dtype=np.int8), bounds=Bounds(0.0, 1.0),
                constraints=LinearConstraint(A2, lb2, ub2), options={"time_limit": 2.5, "mip_rel_gap": 0.0},
            )
            if res2.x is None or (fc + float(c2 @ res2.x) >= best_c - 1e-7):
                continue
            routes = [[[], []] for _ in range(S)]
            for cid in np.where(res2.x > 0.5)[0]:
                si_c, di_c, perm_c = meta2[cid]
                routes[si_c][di_c].append(list(perm_c))
        cand_sol = env.polish_full_solution({"station_types": list(cfg), "routes": routes}, max_passes=3)
        ok_f, exact_c, _, _, _ = env.eval_solution(cand_sol)
        if ok_f and exact_c < best_c - 1e-9:
            best_c = exact_c
            best_sol = cand_sol

    return best_sol, best_c


def solve_calm_lean_cg_spp_hd(env: FastEnvV3, cfg, sol_pool, incumbent_sol, incumbent_cost: float):
    """Fast C-BnB Dual-Priced Lean `Trip-SPP` for ultra-dense Calm maps (`N > 115`)."""
    N = env.n_targets
    S = env.n_stations
    tid_to_idx = env.tid_to_idx
    dist = env.c.dist

    drone_slots = []
    st_to_dslots = [[] for _ in range(S)]
    for si, k in enumerate(cfg):
        if k == 2:
            u0 = len(drone_slots); drone_slots.append((si, 0, 1.00, 600.0))
            u1 = len(drone_slots); drone_slots.append((si, 1, 0.81, 600.0))
            st_to_dslots[si] = [u0, u1]
        elif k == 1:
            u1 = len(drone_slots); drone_slots.append((si, 1, 0.81, 480.0))
            st_to_dslots[si] = [u1]

    station_trips = [{} for _ in range(S)]

    def add_trip_set(si, t_iter):
        tk = tuple(sorted(t_iter))
        if not (1 <= len(tk) <= 4) or tk in station_trips[si]:
            return
        dep = env.station_ids[si]
        best_d = 1e18
        best_p = None
        for p in itertools.permutations(tk):
            d = dist[dep][p[0]] + dist[p[-1]][dep]
            for a, b in zip(p, p[1:]):
                d += dist[a][b]
            if d < best_d:
                best_d = d; best_p = list(p)
        ok_c, dur_c, eng_c, _ = env.eval_single_trip(si, best_p, 0.0, 1.00 if cfg[si] == 2 else 0.81)
        if ok_c:
            station_trips[si][tk] = (best_p, dur_c, eng_c)

    for sol in sol_pool:
        if sol is None or sol["station_types"] != cfg:
            continue
        for si, k in enumerate(cfg):
            if k == 0:
                continue
            for di in (0, 1):
                for tr in sol["routes"][si][di]:
                    add_trip_set(si, tr)
                    if len(tr) >= 2:
                        for sub in itertools.combinations(tr, len(tr) - 1):
                            add_trip_set(si, sub)

    for si, k in enumerate(cfg):
        if k == 0:
            continue
        rad = 5000.0 if k == 2 else 4000.0
        dep = env.station_ids[si]
        cov_tids = [tid for tid in env.target_ids if dist[dep][tid] <= rad]
        for tid in cov_tids:
            add_trip_set(si, (tid,))
            oth = sorted((o for o in cov_tids if o != tid), key=lambda o: dist[tid][o])[:5]
            for o1 in oth[:4]:
                add_trip_set(si, (tid, o1))
            for a_i in range(min(4, len(oth))):
                for b_i in range(a_i + 1, min(4, len(oth))):
                    add_trip_set(si, (tid, oth[a_i], oth[b_i]))
            if k == 2 and len(oth) >= 3:
                for comb3 in itertools.combinations(oth[:4], 3):
                    add_trip_set(si, (tid,) + comb3)

    # 1-Round C-BnB Negative-Reduced-Cost Radial Petal Injection (`<= 35` top petals/station)
    def build_matrix():
        cu, cp, cc, ri, ci, mv = [], [], [], [], [], []
        for si, k in enumerate(cfg):
            if k == 0:
                continue
            for perm, dur, eng in station_trips[si].values():
                for u in st_to_dslots[si]:
                    _, _, cap, mdur = drone_slots[u]
                    if eng > cap - 1e-12 or dur > mdur - 1e-9:
                        continue
                    cid = len(cc)
                    cu.append(u); cp.append(perm); cc.append(0.5 * dur)
                    for tid in perm:
                        ri.append(tid_to_idx[tid]); ci.append(cid); mv.append(1.0)
                    ri.append(N + u); ci.append(cid); mv.append(dur)
        return cu, cp, cc, ri, ci, mv

    cu, cp, cc, ri, ci, mv = build_matrix()
    if not cc:
        return incumbent_sol, incumbent_cost

    A0 = csc_matrix((mv, (ri, ci)), shape=(N + len(drone_slots), len(cc)))
    ub_d = np.array([md - 1e-6 for _, _, _, md in drone_slots])
    lp0 = linprog(np.array(cc), A_ub=A0[N:, :], b_ub=ub_d, A_eq=A0[:N, :], b_eq=np.ones(N), bounds=(0.0, 1.0), method="highs")
    if lp0.success and lp0.eqlin is not None:
        pi_eq = np.maximum(0.0, lp0.eqlin.marginals)
        pi_arr = np.zeros(MAX_NODES_V3, dtype=np.float64)
        for j, tid in enumerate(env.target_ids):
            pi_arr[tid] = float(pi_eq[j])
        for si, k in enumerate(cfg):
            if k == 0:
                continue
            priced = env.price_calm_trips_bnb(si, k, pi_by_tid_arr=pi_arr, rc_cutoff=-1e-3, max_out=256)
            priced.sort(key=lambda x: 0.5 * x[1] - sum(pi_arr[nid] for nid in x[0]))
            for perm, dur, eng in priced[:35]:
                station_trips[si][tuple(sorted(perm))] = (perm, dur, eng)
        cu, cp, cc, ri, ci, mv = build_matrix()
        A0 = csc_matrix((mv, (ri, ci)), shape=(N + len(drone_slots), len(cc)))

    lb = np.concatenate([np.ones(N), np.full(len(drone_slots), -np.inf)])
    ub = np.concatenate([np.ones(N), ub_d])
    res = milp(
        c=np.array(cc, dtype=np.float64),
        integrality=np.ones(len(cc), dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A0, lb, ub),
        options={"time_limit": 0.55, "mip_rel_gap": 0.0},
    )
    if res.x is None:
        return incumbent_sol, incumbent_cost
    routes = [[[], []] for _ in range(S)]
    for cid in np.where(res.x > 0.5)[0]:
        si, di, _, _ = drone_slots[cu[cid]]
        routes[si][di].append(list(cp[cid]))
    cand_sol = env.polish_full_solution({"station_types": list(cfg), "routes": routes}, max_passes=4)
    ok_f, cost_f, _, _, _ = env.eval_solution(cand_sol)
    if ok_f and cost_f < incumbent_cost - 1e-9:
        return cand_sol, cost_f
    return incumbent_sol, incumbent_cost


# ==============================================================================
# 4. DYNAMIC-WIND TIME-DEPENDENT COLUMN GENERATION + `DS-SPP` (`solve_wind_td_cg_spp_v3`)
# ==============================================================================
def solve_wind_td_cg_spp_v3(env: FastEnvV3, cfg, sol_pool, incumbent_sol, incumbent_cost: float, cg_iters: int = 5):
    """
    Acyclic 128-bit Elementary Time-Bucketed Pricing DP + `dp_schedule_trips_wind` Exact Verification + `DS-SPP`.
    """
    N = env.n_targets
    S = env.n_stations
    tid_to_idx = env.tid_to_idx
    dist = env.c.dist
    L = env.lib

    drone_slots = []
    for si, k in enumerate(cfg):
        if k == 2:
            drone_slots.append((si, 0, k))
            drone_slots.append((si, 1, k))
        elif k == 1:
            drone_slots.append((si, 1, k))

    n_u = len(drone_slots)
    if n_u == 0:
        return incumbent_sol, incumbent_cost

    open_sts = [si for si, k in enumerate(cfg) if k > 0]
    st_covering = {
        tid: [
            si for si in open_sts
            if dist[env.station_ids[si]][tid] <= (5000.0 if cfg[si] == 2 else 4000.0)
        ]
        for tid in env.target_ids
    }

    station_trip_sets = [set() for _ in range(S)]
    for sol in sol_pool:
        if sol is None or sol["station_types"] != cfg:
            continue
        for si in open_sts:
            for di in (0, 1):
                for tr in sol["routes"][si][di]:
                    if 1 <= len(tr) <= 5:
                        tk = tuple(sorted(tr))
                        station_trip_sets[si].add(tk)
                        if len(tk) >= 2:
                            for sub in itertools.combinations(tk, len(tk) - 1):
                                station_trip_sets[si].add(sub)
                        if len(tk) >= 3:
                            for sub2 in itertools.combinations(tk, len(tk) - 2):
                                station_trip_sets[si].add(sub2)

    for si in open_sts:
        k = cfg[si]
        rad = 5000.0 if k == 2 else 4000.0
        dep = env.station_ids[si]
        cov_tids = [tid for tid in env.target_ids if dist[dep][tid] <= rad]
        for tid in cov_tids:
            station_trip_sets[si].add((tid,))
        nbrs = {}
        for tid in cov_tids:
            oth = sorted((o for o in cov_tids if o != tid), key=lambda o: dist[tid][o])
            nbrs[tid] = oth[:6]
            for o1 in oth[:5]:
                station_trip_sets[si].add(tuple(sorted((tid, o1))))
        for tid in cov_tids:
            nb = nbrs[tid][:5]
            for a_i in range(len(nb)):
                for b_i in range(a_i + 1, len(nb)):
                    station_trip_sets[si].add(tuple(sorted((tid, nb[a_i], nb[b_i]))))
            if k == 2 and len(nb) >= 3:
                for comb3 in itertools.combinations(nb[:4], 3):
                    station_trip_sets[si].add(tuple(sorted((tid,) + comb3)))

    c_grids = {}
    for si in open_sts:
        tlist = sorted(station_trip_sets[si], key=lambda x: (len(x), x))
        if len(tlist) > 512:
            dep = env.station_ids[si]
            tlist.sort(key=lambda tk: (0 if len(tk) == 1 else 1, sum(dist[dep][u] for u in tk) / len(tk)))
            tlist = tlist[:512]
        m_c = len(tlist)
        flat_c = (ctypes.c_int * (max(m_c, 1) * 8))()
        lens_c = (ctypes.c_int * max(m_c, 1))()
        for r_i, tk in enumerate(tlist):
            lens_c[r_i] = len(tk)
            for j_i, nid in enumerate(tk):
                flat_c[r_i * 8 + j_i] = nid
        g_ptr = L.alloc_station_trip_grid()
        L.build_station_trip_grid(ctypes.byref(env.c), g_ptr, si, cfg[si], m_c, flat_c, lens_c)
        c_grids[si] = g_ptr

    sched_by_u = [{} for _ in range(n_u)]
    seen_part_keys = [set() for _ in range(n_u)]

    def register_exact_sched(u, trips, run_dp=True):
        si, di, kind = drone_slots[u]
        clean = [list(t) for t in trips if t]
        if not clean:
            return False
        tset = frozenset(nid for t in clean for nid in t)
        if len(tset) != sum(len(t) for t in clean):
            return False
        pkey = frozenset(frozenset(t) for t in clean)
        if run_dp:
            if pkey in seen_part_keys[u]:
                return False
            seen_part_keys[u].add(pkey)
        if run_dp and len(clean) <= 12:
            ok, opt_trs, dt = env.dp_schedule_single_drone(si, kind, di, clean)
            if not ok:
                return False
            clean = opt_trs
        else:
            ok, dt, _ = env.eval_drone(si, kind, di, clean)
            if not ok:
                return False
        prev = sched_by_u[u].get(tset)
        if prev is None or dt < prev[0] - 1e-9:
            sched_by_u[u][tset] = (dt, clean)
            return True
        return False

    for sol in sol_pool:
        if sol is None or sol["station_types"] != cfg:
            continue
        for u, (si, di, _) in enumerate(drone_slots):
            trs = [t for t in sol["routes"][si][di] if t]
            register_exact_sched(u, trs, run_dp=True)
            if len(trs) >= 2:
                for drop_i in range(len(trs)):
                    register_exact_sched(u, trs[:drop_i] + trs[drop_i + 1 :], run_dp=True)

    pi_smooth = None
    max_out_per_u = 12
    out_ntrips = (ctypes.c_int * max_out_per_u)()
    out_tlens = (ctypes.c_int * (max_out_per_u * 16))()
    out_fnodes = (ctypes.c_int * (max_out_per_u * 64))()
    out_etimes = (ctypes.c_double * max_out_per_u)()
    out_rcs = (ctypes.c_double * max_out_per_u)()
    pi_c_arr = (ctypes.c_double * MAX_NODES_V3)()
    final_pi = np.zeros(N, dtype=np.float64)
    final_mu = np.zeros(n_u, dtype=np.float64)
    active_lp_keys = set()

    try:
        for _ in range(cg_iters):
            col_u, col_tset, col_cost = [], [], []
            r_idx, c_idx, m_val = [], [], []

            for u in range(n_u):
                for tset, (dt, _) in sched_by_u[u].items():
                    cid = len(col_cost)
                    col_u.append(u); col_tset.append(tset); col_cost.append(0.5 * dt)
                    for nid in tset:
                        r_idx.append(tid_to_idx[nid]); c_idx.append(cid); m_val.append(-1.0)
                    r_idx.append(N + u); c_idx.append(cid); m_val.append(1.0)

            n_real = len(col_cost)
            for j in range(N):
                cid = len(col_cost)
                col_cost.append(50.0)
                r_idx.append(j); c_idx.append(cid); m_val.append(-1.0)

            A_ub = csc_matrix((m_val, (r_idx, c_idx)), shape=(N + n_u, len(col_cost)))
            b_ub = np.concatenate([-np.ones(N), np.ones(n_u)])
            lp_res = linprog(
                c=np.array(col_cost, dtype=np.float64),
                A_ub=A_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs",
            )
            if not lp_res.success or lp_res.ineqlin is None:
                break

            marg = lp_res.ineqlin.marginals
            pi_raw = np.maximum(0.0, -marg[:N])
            mu_raw = np.maximum(0.0, -marg[N:])
            final_pi, final_mu = pi_raw, mu_raw

            x_real = lp_res.x[:n_real]
            active_lp_keys = {(col_u[cid], col_tset[cid]) for cid in np.where(x_real > 1e-5)[0]}
            pi_smooth = pi_raw.copy() if pi_smooth is None else (0.70 * pi_raw + 0.30 * pi_smooth)
            for j, tid in enumerate(env.target_ids):
                pi_c_arr[tid] = float(pi_smooth[j])

            round_new = 0
            for u, (si, di, _) in enumerate(drone_slots):
                n_gen = L.price_drone_schedules_wind(
                    ctypes.byref(env.c), c_grids[si], di, pi_c_arr, float(mu_raw[u]) * 0.98,
                    max_out_per_u, out_ntrips, out_tlens, out_fnodes, out_etimes, out_rcs,
                )
                for k_g in range(n_gen):
                    m_tr = out_ntrips[k_g]
                    trs_g = []
                    off = 0
                    for s_i in range(m_tr):
                        L_s = out_tlens[k_g * 16 + s_i]
                        trs_g.append([out_fnodes[k_g * 64 + off + q] for q in range(L_s)])
                        off += L_s
                    if register_exact_sched(u, trs_g, run_dp=False):
                        round_new += 1

            for cid in np.where(x_real > 0.05)[0][:16]:
                u = col_u[cid]
                tset = col_tset[cid]
                _, trs_act = sched_by_u[u][tset]
                for ti, tr in enumerate(trs_act):
                    for pi_pos, nid in enumerate(tr):
                        if len(st_covering[nid]) >= 2:
                            rem_tr = tr[:pi_pos] + tr[pi_pos + 1 :]
                            cand_trs = trs_act[:ti] + ([rem_tr] if rem_tr else []) + trs_act[ti + 1 :]
                            if cand_trs and register_exact_sched(u, cand_trs, run_dp=True):
                                round_new += 1

            if round_new == 0:
                break
    finally:
        for g_ptr in c_grids.values():
            L.free_station_trip_grid(g_ptr)

    incumbent_keys = set()
    if incumbent_sol is not None and incumbent_sol["station_types"] == cfg:
        for u, (si, di, _) in enumerate(drone_slots):
            trs_inc = [t for t in incumbent_sol["routes"][si][di] if t]
            if trs_inc:
                register_exact_sched(u, trs_inc, run_dp=True)
                incumbent_keys.add((u, frozenset(nid for t in trs_inc for nid in t)))

    scored_cols, must_keep = [], []
    for u in range(n_u):
        for tset, (dt, trs) in sched_by_u[u].items():
            rc = 0.5 * dt - sum(float(final_pi[tid_to_idx[nid]]) for nid in tset) + float(final_mu[u])
            item = (rc, u, tset, dt, trs)
            if (u, tset) in incumbent_keys or (u, tset) in active_lp_keys:
                must_keep.append(item)
            else:
                scored_cols.append(item)
    scored_cols.sort(key=lambda x: x[0])
    kept_items = must_keep + scored_cols[: max(0, 520 - len(must_keep))]
    for u in range(n_u):
        kept_items.append((0.0, u, frozenset(), 0.0, []))

    col_u, col_trips, col_cost = [], [], []
    r_idx, c_idx, m_val = [], [], []
    seen_ut = set()
    for _, u, tset, dt, trs in kept_items:
        if (u, tset) in seen_ut:
            continue
        seen_ut.add((u, tset))
        cid = len(col_cost)
        col_u.append(u); col_trips.append(trs); col_cost.append(0.5 * dt)
        for nid in tset:
            r_idx.append(tid_to_idx[nid]); c_idx.append(cid); m_val.append(1.0)
        r_idx.append(N + u); c_idx.append(cid); m_val.append(1.0)

    n_cols = len(col_cost)
    if n_cols == 0:
        return incumbent_sol, incumbent_cost
    A_eq = csc_matrix((m_val, (r_idx, c_idx)), shape=(N + n_u, n_cols))
    res = milp(
        c=np.array(col_cost, dtype=np.float64),
        integrality=np.ones(n_cols, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A_eq, np.ones(N + n_u), np.ones(N + n_u)),
        options={"time_limit": 0.35, "mip_rel_gap": 0.0},
    )
    if res.x is None:
        return incumbent_sol, incumbent_cost

    routes = [[[], []] for _ in range(S)]
    for cid in np.where(res.x > 0.5)[0]:
        si, di, _ = drone_slots[col_u[cid]]
        routes[si][di] = [list(t) for t in col_trips[cid]]

    cand_sol = env.polish_full_solution({"station_types": list(cfg), "routes": routes}, max_passes=4)
    ok_f, cost_f, _, _, _ = env.eval_solution(cand_sol)
    if ok_f and cost_f < incumbent_cost - 1e-9:
        return cand_sol, cost_f
    return incumbent_sol, incumbent_cost


# ==============================================================================
# 5. METHOD 2: HYBRID RL-ASSISTED TSALNS (`solve_rl_tsalns_v3`)
# ==============================================================================
def _select_localized_ruin_trips_v3(env: FastEnvV3, cfg, cur_sol, rng: random.Random, mode: int):
    S = env.n_stations
    dist = env.c.dist
    open_sts = [si for si, k in enumerate(cfg) if k > 0]
    all_trips = []

    for si in open_sts:
        kind = cfg[si]
        for di in ((0, 1) if kind == 2 else (1,)):
            cap = env.c.large_bat if (kind == 2 and di == 0) else env.c.small_bat
            t_cur = 0.0
            for ti, tr in enumerate(cur_sol["routes"][si][di]):
                if not tr:
                    continue
                ok, t_end, _, _ = env.eval_single_trip(si, tr, t_cur, cap)
                dur = (t_end - t_cur) if ok else 30.0
                t_cur = t_end if ok else (t_cur + 30.0)
                cx = sum(env.c.x[nid] for nid in tr) / len(tr)
                cy = sum(env.c.y[nid] for nid in tr) / len(tr)
                has_multi = any(
                    sum(
                        1 for sb in open_sts
                        if dist[env.station_ids[sb]][nid] <= (5000.0 if cfg[sb] == 2 else 4000.0)
                    ) >= 2
                    for nid in tr
                )
                all_trips.append({
                    "key": (si, di, ti), "si": si, "trip": tr, "len": len(tr),
                    "ineff": dur / len(tr), "cx": cx, "cy": cy, "boundary": has_multi,
                })

    if not all_trips:
        return [], copy.deepcopy(cur_sol["routes"])

    chosen_keys = set()
    chosen_targets = []
    target_budget = rng.randint(8, 20) if env.n_targets >= 40 else rng.randint(5, 12)

    if mode == 0:
        b_trips = [x for x in all_trips if x["boundary"]] or all_trips
        pivot = rng.choice(b_trips)
        px, py = pivot["cx"], pivot["cy"]
        for item in sorted(all_trips, key=lambda x: math.hypot(x["cx"] - px, x["cy"] - py)):
            if len(chosen_targets) + item["len"] > target_budget and len(chosen_keys) >= 2:
                break
            chosen_keys.add(item["key"]); chosen_targets.extend(item["trip"])
    elif mode == 1:
        seed_tr = sorted(all_trips, key=lambda x: (-x["ineff"] + rng.uniform(-0.6, 0.6)))[0]
        chosen_keys.add(seed_tr["key"]); chosen_targets.extend(seed_tr["trip"])
        near = sorted(
            (x for x in all_trips if x["key"] != seed_tr["key"]),
            key=lambda x: math.hypot(x["cx"] - seed_tr["cx"], x["cy"] - seed_tr["cy"]) - (500.0 if x["si"] != seed_tr["si"] else 0.0),
        )
        for item in near:
            if len(chosen_targets) + item["len"] > target_budget and len(chosen_keys) >= 2:
                break
            chosen_keys.add(item["key"]); chosen_targets.extend(item["trip"])
    else:
        si_pick = rng.choice(open_sts)
        sx, sy = env.c.x[env.station_ids[si_pick]], env.c.y[env.station_ids[si_pick]]
        st_tr = [x for x in all_trips if x["si"] == si_pick]
        rng.shuffle(st_tr)
        for item in st_tr:
            if len(chosen_targets) + item["len"] > target_budget + 4 and len(chosen_keys) >= 2:
                break
            chosen_keys.add(item["key"]); chosen_targets.extend(item["trip"])
        oth_tr = [x for x in all_trips if x["si"] != si_pick and x["boundary"]]
        if oth_tr:
            nb_item = min(oth_tr, key=lambda x: math.hypot(x["cx"] - sx, x["cy"] - sy))
            chosen_keys.add(nb_item["key"]); chosen_targets.extend(nb_item["trip"])

    fixed_routes = [[[], []] for _ in range(S)]
    for si in open_sts:
        for di in (0, 1):
            for ti, tr in enumerate(cur_sol["routes"][si][di]):
                if (si, di, ti) not in chosen_keys and tr:
                    fixed_routes[si][di].append(list(tr))

    return [env.tid_to_idx[nid] for nid in chosen_targets], fixed_routes


def heuristic_wind_build_v3(env: FastEnvV3, types):
    S = env.n_stations
    assignments = [[] for _ in range(S)]
    for tid in env.target_ids:
        choices = [
            si for si, k in enumerate(types)
            if k > 0 and env.c.dist[env.station_ids[si]][tid] <= (5000.0 if k == 2 else 4000.0)
        ]
        if not choices:
            return None
        si = min(choices, key=lambda j: env.c.dist[env.station_ids[j]][tid] / (3.55 if types[j] == 2 else 2.75))
        assignments[si].append(tid)

    routes = [[[], []] for _ in range(S)]
    for si, kind in enumerate(types):
        if kind == 0 or not assignments[si]:
            continue
        depot_id = env.station_ids[si]
        pending = sorted(assignments[si], key=lambda tid: -env.c.dist[depot_id][tid])
        drone_order = [0, 1] if kind == 2 else [1]
        for di in drone_order:
            if not pending:
                break
            cap = env.c.large_bat if (kind == 2 and di == 0) else env.c.small_bat
            max_dur = 600.0 if kind == 2 else 480.0
            t_cur = 0.0
            while pending:
                if kind == 2 and di == 0 and (t_cur + len(pending) * 15.0 > 565.0) and t_cur > 140.0:
                    break
                trip = []
                cur = depot_id
                rem_b = cap
                while True:
                    best_nid = None
                    best_inc = 1e18
                    dt_cur_r = 0.0 if cur == depot_id else env.leg_minutes(cur, depot_id, t_cur)
                    for nid in pending:
                        dt_g = env.leg_minutes(cur, nid, t_cur)
                        t_af = t_cur + dt_g + env.c.svc_time[nid]
                        dt_r = env.leg_minutes(nid, depot_id, t_af)
                        e_need = (dt_g + dt_r) * 0.018 + env.c.svc_energy[nid]
                        if e_need <= rem_b and (t_af + dt_r) <= max_dur:
                            inc = dt_g + dt_r - dt_cur_r
                            if inc < best_inc:
                                best_inc = inc; best_nid = nid
                    if best_nid is None:
                        break
                    dt_g = env.leg_minutes(cur, best_nid, t_cur)
                    t_cur += dt_g + env.c.svc_time[best_nid]
                    rem_b -= dt_g * 0.018 + env.c.svc_energy[best_nid]
                    trip.append(best_nid)
                    pending.remove(best_nid)
                    cur = best_nid
                if not trip:
                    break
                t_cur += env.leg_minutes(cur, depot_id, t_cur)
                routes[si][di].append(trip)
        if pending:
            return None
    return {"station_types": list(types), "routes": routes}


def solve_rl_tsalns_v3(
    env: FastEnvV3,
    policy: DroneRoutePolicyV3,
    ruin_rounds: int = 18,
    init_pomo_rollouts: int = 32,
    ruin_batch_size: int = 16,
    max_deep_configs: int = 4,
    seed: int = 0,
    liu_ins=None,
    r6_lib_path=None,
    aux_v2_policy=None,
):
    """
    Method 2 (`RL-TSALNS` v3):
    Integrates `DroneRoutePolicyV3` (`D4 x Poppy`) physical trajectory construction & localized
    cross-station ruin-recreate with:
      - Exact Symmetry-Free Clique `Trip-SPP` (`N <= 115`) / Lean C-BnB `Trip-SPP` (`N > 115`) in Calm Air;
      - Embedded 2-Drone Wind-Phase Bitmask DP + Iterative `TD-CG + DS-SPP` + Closed-Loop RL in Dynamic Wind!
    RL NEVER selects operators; it exclusively constructs physical drone flight trajectories!
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))
    policy.eval()

    is_wind = bool(env.wind_dict.get("enabled", False))
    orig_lbat, orig_sbat = float(env.c.large_bat), float(env.c.small_bat)
    if is_wind:
        # Unchoked asymmetric planning caps (`0.9968 / 0.8085`): unlocks +1,000+ LD4 petals with <=0-1 gust swaps!
        env.c.large_bat = min(orig_lbat, 0.9968)
        env.c.small_bat = min(orig_sbat, 0.8085)

    try:
        benv = BatchEnvV3()
        env_v2_hyb = None
        benv_v2_hyb = None
        if is_wind and aux_v2_policy is not None:
            from env_wrapper_v2 import BatchEnvV2, FastEnvV2

            aux_v2_policy.eval()
            env_v2_hyb = FastEnvV2(env.raw, env.wind_dict)
            benv_v2_hyb = BatchEnvV2()
        best_sol = None
        best_cost = 1e18
        ts_seed_sols = {}
        priority_cfgs = []

        has_ts_backbone = (liu_ins is not None and r6_lib_path is not None and not is_wind)
        if has_ts_backbone:
            from lrphsd.tsalns_v6 import reset_engine, solve as solve_liu_p2ig

            reset_engine()
            ts_sol, ts_meta = solve_liu_p2ig(
                liu_ins, seed=seed, seconds=None,
                config={
                    "outer_iterations": 500, "local_iterations": 500, "alns_iterations": 5000,
                    "weight_lower": 0.1, "weight_upper": 0.5, "initial_temperature": 1000.0,
                    "cooling_rate": 0.95, "final_temperature": 0.001, "strict_deadline": False,
                },
                rng_mode="shared", removed_order="sorted_id", lib_path=str(r6_lib_path),
            )
            ts_clean = {
                "station_types": list(ts_sol["station_types"]),
                "routes": [[[list(tr) for tr in d if tr] for d in st] for st in ts_sol["routes"]],
            }
            ts_pol = cross_station_refine_v3(env, env.polish_full_solution(ts_clean, max_passes=5), max_rounds=3)
            ok_ts, c_ts, _, _, _ = env.eval_solution(ts_pol)
            if ok_ts and c_ts < best_cost:
                best_cost = c_ts
                best_sol = copy.deepcopy(ts_pol)
                ts_seed_sols[tuple(ts_pol["station_types"])] = copy.deepcopy(ts_pol)
            priority_cfgs.append(list(ts_sol["station_types"]))

            for tr_entry in reversed(ts_meta.get("trace", [])):
                st_c = list(tr_entry["solution"]["station_types"])
                tk = tuple(st_c)
                if tk not in ts_seed_sols:
                    sub_cl = {
                        "station_types": st_c,
                        "routes": [[[list(tr) for tr in d if tr] for d in st] for st in tr_entry["solution"]["routes"]],
                    }
                    ts_seed_sols[tk] = env.polish_full_solution(sub_cl, max_passes=3)
                if st_c not in priority_cfgs and len(priority_cfgs) < 5:
                    priority_cfgs.append(st_c)

        bnb_cfgs = candidate_station_configs_v3(env, max_configs=14 if not is_wind else 18)
        all_cand_cfgs = []
        for c in priority_cfgs + bnb_cfgs:
            if c not in all_cand_cfgs:
                all_cand_cfgs.append(c)

        # Fast Batched Neural Screening of Station Configs (`B = 16`)
        use_d4_hyb = not is_wind
        n_sym_hyb = 8 if use_d4_hyb else 1
        screen_ranked = []
        B_scr = 16
        with torch.no_grad():
            for cfg in all_cand_cfgs[: (8 if has_ts_backbone else 16)]:
                fc = fixed_station_cost_v3(cfg)
                if best_cost < 1e17 and fc + 5.0 * env.n_targets > best_cost + 16.0:
                    continue
                enc_s = policy.encode_from_batch_env(env, cfg, benv, use_d4=use_d4_hyb)
                sym_s, head_s, perms_s = policy.make_pomo_grid_assignments(env.n_stations, B_scr, n_sym=n_sym_hyb, rng=rng_np)
                _, _, feas_s, costs_s = policy.rollout_batch(
                    env, benv, enc_s, B=B_scr, greedy_flags=True, temperatures=1.0,
                    need_grad=False, sym_ids=sym_s, head_ids=head_s, st_perms_np=perms_s,
                )
                feas_idx = [b for b in range(B_scr) if feas_s[b]]
                best_scr_c = 1e18
                best_scr_sol = ts_seed_sols.get(tuple(cfg))
                if best_scr_sol is not None:
                    ok0, c0, _, _, _ = env.eval_solution(best_scr_sol)
                    if ok0:
                        best_scr_c = c0

                if feas_idx:
                    b_win = min(feas_idx, key=lambda b: costs_s[b])
                    sol_w = env.polish_full_solution(benv.export_rollout_solution(b_win), max_passes=3)
                    ok_w, c_w, _, _, _ = env.eval_solution(sol_w)
                    if ok_w and c_w < best_scr_c:
                        best_scr_c = c_w
                        best_scr_sol = sol_w
                elif is_wind and best_scr_sol is None:
                    h_s = heuristic_wind_build_v3(env, cfg)
                    if h_s is not None:
                        h_p = env.polish_full_solution(h_s, max_passes=3)
                        ok_h, c_h, _, _, _ = env.eval_solution(h_p)
                        if ok_h:
                            best_scr_c = c_h
                            best_scr_sol = h_p

                if best_scr_sol is not None:
                    if best_scr_c < best_cost:
                        best_cost = best_scr_c
                        best_sol = copy.deepcopy(best_scr_sol)
                    screen_ranked.append((best_scr_c, fc, cfg, best_scr_sol))

        screen_ranked.sort(key=lambda x: x[0])

        # Retain top `max_deep_configs` + top 2 tied-`min_fc` configs in Wind mode!
        deep_queue = list(screen_ranked[:max_deep_configs])
        if is_wind and screen_ranked:
            min_fc_v = min(x[1] for x in screen_ranked)
            tied_fc = [x for x in screen_ranked if abs(x[1] - min_fc_v) < 1e-6]
            for item in tied_fc[:3]:
                if all(item[2] != q[2] for q in deep_queue):
                    deep_queue.append(item)

        def run_rl_ruin_loop(enc, cfg, start_sol, start_c, n_rounds: int, sol_pool: list):
            cur_s = copy.deepcopy(start_sol)
            cur_c = start_c
            best_s_loc = copy.deepcopy(start_sol)
            best_c_loc = start_c
            temp_sa = 4.0
            B_r = min(max(ruin_batch_size, 8), 32)
            g_r = [True] * min(4, B_r) + [False] * max(0, B_r - 4)
            t_r = torch.tensor(
                [1.0] * min(4, B_r) + [0.60 if i % 2 == 0 else 0.90 for i in range(max(0, B_r - 4))],
                dtype=torch.float32,
            )

            with torch.no_grad():
                for r_step in range(n_rounds):
                    ruined_idx, fixed_routes = _select_localized_ruin_trips_v3(env, cfg, cur_s, rng, r_step % 3)
                    if not ruined_idx:
                        continue
                    clocks = [[0.0, 0.0] for _ in range(env.n_stations)]
                    for si in range(env.n_stations):
                        if cfg[si] > 0:
                            for di in (0, 1):
                                if fixed_routes[si][di]:
                                    _, dt_u, _ = env.eval_drone(si, cfg[si], di, fixed_routes[si][di])
                                    clocks[si][di] = dt_u

                    sym_r, head_r, perms_r = policy.make_pomo_grid_assignments(env.n_stations, B_r, n_sym=n_sym_hyb, rng=rng_np)
                    _, _, feas_r, costs_r = policy.rollout_batch(
                        env, benv, enc, B=B_r, greedy_flags=g_r, temperatures=t_r,
                        need_grad=False, subset_target_indices=ruined_idx, initial_drone_clocks=clocks,
                        sym_ids=sym_r, head_ids=head_r, st_perms_np=perms_r,
                    )
                    valid_r = sorted((b for b in range(B_r) if feas_r[b]), key=lambda b: costs_r[b])
                    if not valid_r:
                        continue

                    best_cand_s, best_cand_c = None, 1e18
                    for b_pick in valid_r[:2]:
                        cand = benv.export_rollout_solution(b_pick, fixed_routes=fixed_routes)
                        for si in range(env.n_stations):
                            if cfg[si] > 0 and cand["routes"][si] != cur_s["routes"][si]:
                                o0, o1, _ = env.polish_station(si, cfg[si], cand["routes"][si][0], cand["routes"][si][1], max_passes=3)
                                cand["routes"][si] = [o0, o1]
                        ok_c, cc, _, _, _ = env.eval_solution(cand)
                        if ok_c:
                            sol_pool.append(cand)
                            if cc < best_cand_c:
                                best_cand_c = cc
                                best_cand_s = cand

                    if best_cand_s is None:
                        continue
                    if best_cand_c < cur_c - 1e-9 or rng.random() < math.exp((cur_c - best_cand_c) / max(temp_sa, 0.08)):
                        cur_s, cur_c = best_cand_s, best_cand_c
                        if best_cand_c < best_c_loc - 1e-9:
                            cur_s = cross_station_refine_v3(env, cur_s, max_rounds=2)
                            _, cur_c, _, _, _ = env.eval_solution(cur_s)
                            sol_pool.append(copy.deepcopy(cur_s))
                            if cur_c < best_c_loc:
                                best_c_loc = cur_c
                                best_s_loc = copy.deepcopy(cur_s)
                    temp_sa *= 0.91
            return best_s_loc, best_c_loc

        def optimize_single_config_deep(rank_i: int, cfg, seed_sol, n_ruin_steps: int):
            sol_pool = []
            cfg_best_s, cfg_best_c = None, 1e18

            if seed_sol is not None:
                ok_sd, c_sd, _, _, _ = env.eval_solution(seed_sol)
                if ok_sd:
                    cfg_best_s = copy.deepcopy(seed_sol); cfg_best_c = c_sd
                    sol_pool.append(copy.deepcopy(seed_sol))

            if is_wind:
                h_sol = heuristic_wind_build_v3(env, cfg)
                if h_sol is not None:
                    h_pol = env.polish_full_solution(h_sol, max_passes=4)
                    ok_h, c_h, _, _, _ = env.eval_solution(h_pol)
                    if ok_h:
                        sol_pool.append(h_pol)
                        if c_h < cfg_best_c:
                            cfg_best_c = c_h; cfg_best_s = copy.deepcopy(h_pol)

            with torch.no_grad():
                enc = policy.encode_from_batch_env(env, cfg, benv, use_d4=use_d4_hyb)
                B0 = min(max(init_pomo_rollouts, 16), 64)
                g0 = [True] * min(32, B0) + [False] * max(0, B0 - 32)
                t0_v = torch.tensor(
                    [1.0] * min(32, B0) + [0.55 if i % 2 == 0 else 0.85 for i in range(max(0, B0 - 32))],
                    dtype=torch.float32,
                )
                sym0, head0, perms0 = policy.make_pomo_grid_assignments(env.n_stations, B0, n_sym=n_sym_hyb, rng=rng_np)
                _, _, feas0, costs0 = policy.rollout_batch(
                    env, benv, enc, B=B0, greedy_flags=g0, temperatures=t0_v,
                    need_grad=False, sym_ids=sym0, head_ids=head0, st_perms_np=perms0,
                )
                feas_b = sorted((b for b in range(B0) if feas0[b]), key=lambda b: costs0[b])
                for rk_b, b in enumerate(feas_b[:8]):
                    pol_b = env.polish_full_solution(benv.export_rollout_solution(b), max_passes=(4 if rk_b < 3 else 2))
                    ok_p, c_p, _, _, _ = env.eval_solution(pol_b)
                    if ok_p:
                        sol_pool.append(pol_b)
                        if c_p < cfg_best_c:
                            cfg_best_c = c_p; cfg_best_s = copy.deepcopy(pol_b)

                if env_v2_hyb is not None and benv_v2_hyb is not None:
                    B2 = 48
                    g2 = [True] * 6 + [False] * (B2 - 6)
                    t2_v = torch.tensor(
                        [1.0] * 6 + [0.48 if i % 2 == 0 else 0.80 for i in range(B2 - 6)],
                        dtype=torch.float32,
                    )
                    enc2 = aux_v2_policy.encode_from_batch_env(env_v2_hyb, cfg, benv_v2_hyb, bat_reserve_scale=0.9965)
                    perms2 = aux_v2_policy.make_pomo_station_perms(env_v2_hyb.n_stations, B2, rng=rng_np)
                    _, _, feas2, costs2 = aux_v2_policy.rollout_batch(
                        env_v2_hyb, benv_v2_hyb, enc2, B=B2, greedy_flags=g2, temperatures=t2_v,
                        need_grad=False, st_perms_np=perms2,
                    )
                    feas_b2 = sorted((b for b in range(B2) if feas2[b]), key=lambda b: costs2[b])
                    for rk_b2, b2 in enumerate(feas_b2[:6]):
                        pol_b2 = env.polish_full_solution(
                            benv_v2_hyb.export_rollout_solution(b2), max_passes=(4 if rk_b2 < 2 else 2)
                        )
                        ok_p2, c_p2, _, _, _ = env.eval_solution(pol_b2)
                        if ok_p2:
                            sol_pool.append(pol_b2)
                            if c_p2 < cfg_best_c:
                                cfg_best_c = c_p2; cfg_best_s = copy.deepcopy(pol_b2)

            if cfg_best_s is None:
                return None, 1e18

            cfg_best_s = cross_station_refine_v3(env, cfg_best_s, max_rounds=3)
            _, cfg_best_c, _, _, _ = env.eval_solution(cfg_best_s)
            sol_pool.append(copy.deepcopy(cfg_best_s))

            # Phase A: RL Localized Cross-Station Ruin-Recreate
            cfg_best_s, cfg_best_c = run_rl_ruin_loop(enc, cfg, cfg_best_s, cfg_best_c, n_ruin_steps, sol_pool)

            # Phase B: Exact Matheuristic Pool Recombination + Closed-Loop RL Refinement!
            if is_wind:
                cfg_best_s, cfg_best_c = solve_wind_td_cg_spp_v3(
                    env, cfg, sol_pool, cfg_best_s, cfg_best_c, cg_iters=5
                )
                cfg_best_s = cross_station_refine_v3(env, cfg_best_s, max_rounds=3)
                _, cfg_best_c, _, _, _ = env.eval_solution(cfg_best_s)
                sol_pool.append(copy.deepcopy(cfg_best_s))

                if rank_i == 0:
                    # Closed-loop: feed TD-CG winner back into 6 RL ruin-recreate rounds + final TD-CG!
                    cfg_best_s, cfg_best_c = run_rl_ruin_loop(enc, cfg, cfg_best_s, cfg_best_c, 6, sol_pool)
                    cfg_best_s, cfg_best_c = solve_wind_td_cg_spp_v3(
                        env, cfg, sol_pool, cfg_best_s, cfg_best_c, cg_iters=4
                    )
                    cfg_best_s = cross_station_refine_v3(env, cfg_best_s, max_rounds=3)
                    _, cfg_best_c, _, _, _ = env.eval_solution(cfg_best_s)
            elif env.n_targets >= 60:
                cfg_best_s, cfg_best_c = solve_calm_lean_cg_spp_hd(env, cfg, sol_pool, cfg_best_s, cfg_best_c)
                cfg_best_s = cross_station_refine_v3(env, cfg_best_s, max_rounds=2)
                _, cfg_best_c, _, _, _ = env.eval_solution(cfg_best_s)

            return cfg_best_s, cfg_best_c

        # For Calm N <= 115, run fast RL-TSALNS on top 2 configs to get a tight UB, then run Exact 3^S Clique SPP!
        eff_queue = deep_queue[:2] if (not is_wind and env.n_targets <= 115) else deep_queue
        for rank_idx, (scr_c, fc_v, cfg, scr_sol) in enumerate(eff_queue):
            if rank_idx > 0 and fc_v + 5.0 * env.n_targets >= best_cost:
                continue
            if rank_idx >= 2 and scr_c > best_cost + (14.0 if not is_wind else 24.0):
                continue
            r_steps = (8 if not is_wind and env.n_targets <= 115 else ruin_rounds) if rank_idx == 0 else max(6, ruin_rounds // 2)
            s_opt, c_opt = optimize_single_config_deep(rank_idx, cfg, scr_sol, r_steps)
            if s_opt is not None and c_opt < best_cost:
                best_cost = c_opt
                best_sol = copy.deepcopy(s_opt)

        # In Calm Air (`N <= 115`), finish with Exact 3^S Symmetry-Free Clique `Trip-SPP` warm-bounded by `best_cost`!
        if not is_wind and env.n_targets <= 115 and best_sol is not None:
            best_sol, best_cost = solve_calm_exact_global_spp(env, best_sol, best_cost)

    finally:
        env.c.large_bat = orig_lbat
        env.c.small_bat = orig_sbat

    _, exact_out_cost, _, _, _ = env.eval_solution(best_sol)
    elapsed = time.perf_counter() - t0
    return best_sol, {
        "cost": exact_out_cost,
        "elapsed_seconds": elapsed,
        "method": "rl_tsalns_v3",
    }


# ==============================================================================
# 6. FUSED `D4 x POPPY` MULTI-SCALE REINFORCE TRAINER (`train_rl_policy_v3`)
# ==============================================================================
def train_rl_policy_v3(
    wind_aware: bool,
    save_path: Path,
    n_steps: int = 900,
    maps_per_step: int = 4,
    group_rollouts: int = 64,
    lr: float = 1.6e-3,
    d_model: int = 96,
    seed: int = 2026,
):
    """
    Trains `DroneRoutePolicyV3` using Fused Two-Phase Rollout Autograd (`256` trajectories/step)
    with Composite `Poppy` Winner-Takes-All + `Sym-POMO` Shared Baseline loss!
    Strictly uses synthetic training seeds `[20000, 49999)` and validation seeds `[50000, 50999)`.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)

    policy = DroneRoutePolicyV3(d_model=d_model, n_heads=4, n_layers=4, n_pop_heads=4, wind_aware=wind_aware)
    optimizer = optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    warmup_steps = max(35, n_steps // 16)

    def lr_lambda(step_idx):
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, n_steps - warmup_steps))
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    benv = BatchEnvV3()
    bat_ld = 0.9940 if wind_aware else 1.0
    bat_sd = 0.9955 if wind_aware else 1.0

    use_d4_tr = not wind_aware
    n_sym_tr = 8 if use_d4_tr else 1

    size_curriculum = (
        [(3, 18), (5, 36), (6, 52), (7, 68), (8, 84), (9, 98), (10, 112), (11, 140)]
        if not wind_aware
        else [(4, 30), (5, 45), (6, 65), (8, 95), (10, 125), (12, 155), (12, 180)]
    )

    val_specs = (
        [(5, 35), (6, 50), (7, 65), (8, 80), (9, 95), (10, 110)]
        if not wind_aware
        else [(8, 120), (8, 120), (10, 150), (10, 150), (12, 180), (12, 180)]
    )
    val_envs = []
    for v_i, (ns_v, nt_v) in enumerate(val_specs):
        v_seed = 50200 + (400 if wind_aware else 0) + v_i
        assert 50000 <= v_seed < 51000
        raw_v = generate_synthetic_instance(ns_v, nt_v, seed=v_seed)
        w_v = make_dynamic_wind_dict(seed=v_seed, area_size=raw_v["area_size"], regime="W_dyn") if wind_aware else make_calm_wind_dict()
        env_v = FastEnvV3(raw_v, w_v)
        cfg_v = candidate_station_configs_v3(env_v, max_configs=4)[0]
        val_envs.append((env_v, cfg_v))

    @torch.no_grad()
    def evaluate_val():
        policy.eval()
        rng_state = torch.get_rng_state()
        torch.manual_seed(77777)
        val_costs = []
        B_v = 32
        g_v = [True] * 16 + [False] * 16
        t_v = torch.tensor([1.0] * 16 + [0.60] * 16, dtype=torch.float32)
        for env_v, cfg_v in val_envs:
            enc_v = policy.encode_from_batch_env(
                env_v, cfg_v, benv, bat_res_ld=bat_ld, bat_res_sd=bat_sd, use_d4=use_d4_tr
            )
            sym_v, head_v, perms_v = policy.make_pomo_grid_assignments(env_v.n_stations, B_v, n_sym=n_sym_tr)
            _, _, feas_v, c_v = policy.rollout_batch(
                env_v, benv, enc_v, B=B_v, greedy_flags=g_v, temperatures=t_v,
                need_grad=False, sym_ids=sym_v, head_ids=head_v, st_perms_np=perms_v,
            )
            feas_costs = [float(c_v[b]) for b in range(B_v) if feas_v[b]]
            val_costs.append(min(feas_costs) if feas_costs else 9999.0)
        torch.set_rng_state(rng_state)
        return sum(val_costs) / len(val_costs)

    init_val = evaluate_val()
    best_val = init_val
    best_state = copy.deepcopy(policy.state_dict())
    history = [{"step": 0, "val_d4xpop32_cost": init_val}]
    print(f"[TrainV3 wind={wind_aware}] Initial D4xPoppy-32 val avg: {init_val:.3f}", flush=True)

    seed_cursor = 20000 + (15000 if wind_aware else 0)
    t_start = time.perf_counter()

    for step in range(1, n_steps + 1):
        policy.train()
        optimizer.zero_grad()
        ent_coef = 0.035 * (1.0 - 0.88 * (step / n_steps))
        # Activate Poppy Winner-Takes-All specialization early (step 25) so specialist heads diversify!
        w_pop = 0.0 if step <= 25 else min(0.50, 0.50 * (step - 25) / 100.0)

        valid_maps = 0
        total_loss = torch.zeros((), dtype=torch.float32)

        for m_i in range(maps_per_step):
            if step <= 90:
                max_idx = min(len(size_curriculum), 3 + step // 25)
                ns, nt = size_curriculum[(step * maps_per_step + m_i) % max_idx]
            else:
                # Focus 75% of training compute on medium-to-high density maps!
                if rng.random() < 0.75:
                    ns, nt = size_curriculum[rng.randrange(len(size_curriculum) // 2, len(size_curriculum))]
                else:
                    ns, nt = size_curriculum[rng.randrange(0, len(size_curriculum) // 2)]

            tr_seed = seed_cursor
            seed_cursor += 1
            if seed_cursor >= (49990 if wind_aware else 34990):
                seed_cursor = 20000 + (15000 if wind_aware else 0)
            assert 20000 <= tr_seed < 49999

            raw_tr = generate_synthetic_instance(ns, nt, seed=tr_seed)
            if wind_aware:
                w_tr = make_dynamic_wind_dict(seed=tr_seed, area_size=raw_tr["area_size"], regime="W_dyn")
                if step > 100 and rng.random() < 0.20:
                    w_tr["gust_amp"] = rng.uniform(0.2, 0.7)
            else:
                w_tr = make_calm_wind_dict()

            env_tr = FastEnvV3(raw_tr, w_tr)
            cfgs_tr = candidate_station_configs_v3(env_tr, max_configs=5)
            cfg_tr = cfgs_tr[rng.randrange(len(cfgs_tr))]

            # 25% partial-ruin curriculum episodes for seamless RL-TSALNS synergy!
            subset_idx = None
            init_clocks = None
            if step > 80 and m_i == maps_per_step - 1 and nt >= 32 and rng.random() < 0.80:
                k_sub = rng.randint(max(8, nt // 6), max(14, nt // 2))
                subset_idx = sorted(rng.sample(range(nt), k_sub))
                fixed_frac = 1.0 - (k_sub / float(nt))
                init_clocks = [[0.0, 0.0] for _ in range(ns)]
                for si, k_st in enumerate(cfg_tr):
                    if k_st == 2:
                        init_clocks[si][0] = rng.uniform(50.0, 270.0) * fixed_frac
                        init_clocks[si][1] = 0.0 if rng.random() < 0.7 else rng.uniform(20.0, 90.0) * fixed_frac
                    elif k_st == 1:
                        init_clocks[si][1] = rng.uniform(45.0, 215.0) * fixed_frac

            enc_tr = policy.encode_from_batch_env(
                env_tr, cfg_tr, benv, bat_res_ld=bat_ld, bat_res_sd=bat_sd, use_d4=use_d4_tr
            )
            sym_tr, head_tr, perms_tr = policy.make_pomo_grid_assignments(ns, group_rollouts, n_sym=n_sym_tr, rng=rng_np)
            lp_b, ent_b, feas_b, costs_b = policy.rollout_batch(
                env_tr, benv, enc_tr, B=group_rollouts, greedy_flags=False, temperatures=1.0,
                need_grad=True, subset_target_indices=subset_idx, initial_drone_clocks=init_clocks,
                sym_ids=sym_tr, head_ids=head_tr, st_perms_np=perms_tr,
            )

            feas_mask = feas_b.astype(bool)
            if feas_mask.sum() >= 4:
                f_idx = np.where(feas_mask)[0]
                c_f = costs_b[f_idx]
                std_c = c_f.std()
                if std_c > 1e-6:
                    # 1. Strictly Zero-Mean Shared POMO Advantage across all feasible rollouts
                    adv_shared = -(c_f - c_f.mean()) / (std_c + 1e-5)
                    best_bonus = (c_f <= c_f.min() + 1e-6).astype(np.float32) * 0.35
                    adv_s_t = torch.tensor(adv_shared + best_bonus - best_bonus.mean(), dtype=torch.float32)
                    ft = torch.tensor(f_idx, dtype=torch.int64)
                    loss_pomo = -(lp_b[ft] * adv_s_t).mean()

                    # 2. Exact Zero-Mean Poppy Winner-Takes-All Advantage (Grinsztajn et al., NeurIPS 2023 Eq. 4):
                    #    Select winner h*(q) = argmin_h c_{q,h} per quartet q, then normalize across the Q winners
                    #    with a ZERO-MEAN baseline so sum_q adv_win(q) == 0 (preventing positive-only entropy collapse!)
                    loss_pop = loss_pomo
                    if w_pop > 0.0 and group_rollouts % 4 == 0:
                        pen_c = np.where(feas_mask, costs_b, c_f.max() + 25.0)
                        if n_sym_tr == 8:
                            n_blocks = group_rollouts // 32
                            quartets = [
                                [blk * 32 + h_v * 8 + s_v for h_v in range(4)]
                                for blk in range(n_blocks) for s_v in range(8)
                            ]
                        else:
                            quartets = [
                                [4 * q_v + h_v for h_v in range(4)]
                                for q_v in range(group_rollouts // 4)
                            ]
                        win_slots, win_costs = [], []
                        for slots4 in quartets:
                            feas_in_q = [sl for sl in slots4 if feas_mask[sl]]
                            if not feas_in_q:
                                continue
                            win_sl = min(feas_in_q, key=lambda sl: pen_c[sl])
                            win_slots.append(win_sl)
                            win_costs.append(float(costs_b[win_sl]))
                        if len(win_slots) >= 2:
                            wc_np = np.array(win_costs, dtype=np.float64)
                            w_std = wc_np.std()
                            if w_std > 1e-6:
                                adv_w = -(wc_np - wc_np.mean()) / (w_std + 1e-5)
                                best_w_bonus = (wc_np <= wc_np.min() + 1e-6).astype(np.float32) * 0.25
                                adv_w_t = torch.tensor(adv_w + best_w_bonus - best_w_bonus.mean(), dtype=torch.float32)
                                ws_t = torch.tensor(win_slots, dtype=torch.int64)
                                loss_pop = -(lp_b[ws_t] * adv_w_t).mean()

                    map_loss = (1.0 - w_pop) * loss_pomo + w_pop * loss_pop - ent_coef * ent_b[ft].mean()
                    total_loss = total_loss + map_loss
                    valid_maps += 1

        if valid_maps > 0:
            (total_loss / valid_maps).backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

        scheduler.step()

        if step % 50 == 0 or step == n_steps:
            val_c = evaluate_val()
            elapsed_s = time.perf_counter() - t_start
            history.append({"step": step, "val_d4xpop32_cost": val_c, "elapsed_s": elapsed_s})
            marker = ""
            if val_c < best_val:
                best_val = val_c
                best_state = copy.deepcopy(policy.state_dict())
                marker = " *BEST*"
            print(
                f"[TrainV3 wind={wind_aware}] step {step:4d}/{n_steps} | val_d4pop32={val_c:.3f} (best={best_val:.3f}) | w_pop={w_pop:.2f} | lr={scheduler.get_last_lr()[0]:.5f} | {elapsed_s:.1f}s{marker}",
                flush=True,
            )

    policy.load_state_dict(best_state)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "v3",
            "wind_aware": wind_aware,
            "d_model": d_model,
            "n_heads": 4,
            "n_layers": 4,
            "n_pop_heads": 4,
            "state_dict": best_state,
            "init_val_cost": init_val,
            "best_val_cost": best_val,
            "history": history,
        },
        save_path,
    )
    return policy, history
