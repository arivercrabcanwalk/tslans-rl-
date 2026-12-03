"""
Complete Solver & RL Training Suite:
  1. `train_policy`: POMO-style Multi-Rollout REINFORCE on synthetic training maps ONLY.
  2. `solve_pure_rl`: 100% Pure RL physical route generation (no ALNS, no 2-opt, no local search).
  3. `solve_rl_tsalns`: RL-assisted TSALNS where RL directly constructs initial routes and
     reconstructs ruined multi-target sub-problems, paired with Stage-1 location SA and
     coverage-safe local refinement.
  4. `solve_wind_tsalns`: Non-RL Wind-Aware TSALNS baseline for fair wind ablation.
"""
import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim

from env_wrapper import FastEnv, generate_synthetic_instance, make_calm_wind_dict, make_dynamic_wind_dict
from rl_policy import DroneRoutePolicy


def greedy_station_cover(env: FastEnv):
    """Exact reproduction of Liu et al. Algorithm 2 greedy coverage site selection."""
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


def is_location_cover_feasible(env: FastEnv, types):
    for tid in env.target_ids:
        covered = False
        for si, kind in enumerate(types):
            if kind == 0:
                continue
            rad = 4000.0 if kind == 1 else 5000.0
            if env.c.dist[env.station_ids[si]][tid] <= rad:
                covered = True
                break
        if not covered:
            return False
    return True


def fixed_station_cost(types):
    total = 0.0
    for k in types:
        if k == 1:
            total += 27.8
        elif k == 2:
            total += 43.4
    return total


def candidate_station_configs(env: FastEnv, max_configs=8, seed=0):
    """
    Generates a small, deterministic pool of cover-feasible station type configurations
    for Pure-RL evaluation (greedy cover + single-station downgrade/close/swap neighbors
    ranked by fixed cost + average nearest-station distance proxy).
    """
    rng = random.Random(seed)
    base = tuple(greedy_station_cover(env))
    seen = {base}
    queue = [base]

    # Expand 1-step and 2-step cover-feasible neighbors (close, downgrade, swap, upgrade)
    for step_idx in range(2):
        frontier = list(queue)
        for cfg in frontier:
            S = len(cfg)
            # Downgrades & closures
            for i in range(S):
                if cfg[i] > 0:
                    for nk in (0, cfg[i] - 1):
                        cand = list(cfg)
                        cand[i] = nk
                        tc = tuple(cand)
                        if tc not in seen and is_location_cover_feasible(env, cand):
                            seen.add(tc)
                            queue.append(tc)
            # Upgrades (1 -> 2 or 0 -> 1)
            for i in range(S):
                if cfg[i] < 2:
                    cand = list(cfg)
                    cand[i] += 1
                    tc = tuple(cand)
                    if tc not in seen and is_location_cover_feasible(env, cand):
                        seen.add(tc)
                        queue.append(tc)
            # Swaps
            for i in range(S):
                for j in range(i + 1, S):
                    if cfg[i] != cfg[j]:
                        cand = list(cfg)
                        cand[i], cand[j] = cand[j], cand[i]
                        tc = tuple(cand)
                        if tc not in seen and is_location_cover_feasible(env, cand):
                            seen.add(tc)
                            queue.append(tc)
        if len(seen) > 120:
            break

    def proxy_score(cfg):
        fc = fixed_station_cost(cfg)
        # Optimistic lower-bound proxy on flight cost: 2 * min_dist / 3.5 / 900 * 0.5
        d_sum = 0.0
        for tid in env.target_ids:
            best_d = min(
                env.c.dist[env.station_ids[si]][tid]
                for si, k in enumerate(cfg)
                if k > 0 and env.c.dist[env.station_ids[si]][tid] <= (5000.0 if k == 2 else 4000.0)
            )
            d_sum += best_d
        return fc + 0.5 * (0.55 * d_sum / 900.0)

    ranked = sorted(seen, key=proxy_score)
    if base not in ranked[:max_configs]:
        out = [list(base)] + [list(c) for c in ranked[: max_configs - 1]]
    else:
        out = [list(c) for c in ranked[:max_configs]]
    return out


def solve_pure_rl(env: FastEnv, policy: DroneRoutePolicy, n_configs=6, n_rollouts=12, seed=0):
    """
    Method 1 (Pure RL):
    100% of drone flight routes are generated directly by `policy.rollout_solution`.
    Zero 2-opt, zero swap, zero relocate, zero ALNS!
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))
    random.seed(seed)

    policy.eval()
    configs = candidate_station_configs(env, max_configs=n_configs, seed=seed)
    best_sol = None
    best_cost = 1e18

    with torch.no_grad():
        for cfg in configs:
            # Quick lower-bound prune: if fixed_cost + mandatory hover cost >= best_cost, skip
            min_possible = fixed_station_cost(cfg) + 5.0 * env.n_targets
            if min_possible >= best_cost:
                continue
            enc = policy.encode_instance(env, cfg)
            # 1 greedy rollout + (n_rollouts - 1) stochastic rollouts
            for r_idx in range(n_rollouts):
                is_greedy = r_idx == 0
                temp = 1.0 if r_idx <= n_rollouts // 2 else 0.65
                sol, _, cost, ok = policy.rollout_solution(
                    env, cfg, greedy=is_greedy, temperature=temp, pre_encoded=enc
                )
                if ok and cost < best_cost:
                    best_cost = cost
                    best_sol = sol

    elapsed = time.perf_counter() - t0
    return best_sol, {"cost": best_cost, "elapsed_seconds": elapsed, "method": "pure_rl"}


def cross_station_refine(env: FastEnv, sol, max_rounds=2):
    """
    Fast, coverage-safe inter-station 1-node Relocate & 2-node Swap across overlapping
    open stations, using spatial proximity pruning before exact C schedule verification.
    """
    stypes = list(sol["station_types"])
    routes = [[[list(t) for t in d] for d in st] for st in sol["routes"]]
    S = env.n_stations
    open_sts = [si for si in range(S) if stypes[si] > 0]
    if len(open_sts) < 2:
        return {"station_types": stypes, "routes": routes}

    is_wind = env.wind_dict.get("enabled", False)
    dist = env.c.dist

    # Precompute which open stations cover each target
    st_covering = {}
    for tid in env.target_ids:
        cov = [
            si for si in open_sts
            if dist[env.station_ids[si]][tid] <= (5000.0 if stypes[si] == 2 else 4000.0)
        ]
        if len(cov) >= 2:
            st_covering[tid] = cov

    if not st_covering:
        return {"station_types": stypes, "routes": routes}

    st_times = [0.0] * S
    for si in open_sts:
        _, t0, _ = env.eval_drone(si, stypes[si], 0, routes[si][0])
        _, t1, _ = env.eval_drone(si, stypes[si], 1, routes[si][1])
        st_times[si] = t0 + t1

    for _ in range(max_rounds):
        improved_any = False
        # 1. Inter-station 1-node Relocate (only for multi-covered boundary targets!)
        for sa in open_sts:
            dep_a = env.station_ids[sa]
            d_list_a = (0, 1) if stypes[sa] == 2 else (1,)
            moved = False
            for da in d_list_a:
                for t_idx, trip_a in enumerate(routes[sa][da]):
                    for p_idx, nid in enumerate(trip_a):
                        if nid not in st_covering:
                            continue
                        prev_a = dep_a if p_idx == 0 else trip_a[p_idx - 1]
                        next_a = dep_a if p_idx + 1 == len(trip_a) else trip_a[p_idx + 1]
                        rem_dist_gain = dist[prev_a][nid] + dist[nid][next_a] - dist[prev_a][next_a]

                        cand_trip_a = trip_a[:p_idx] + trip_a[p_idx + 1 :]
                        cand_da = routes[sa][da][:t_idx] + ([cand_trip_a] if cand_trip_a else []) + routes[sa][da][t_idx + 1 :]
                        ok_sa, new_ta_d, _ = env.eval_drone(sa, stypes[sa], da, cand_da)
                        if not ok_sa:
                            continue
                        _, oth_ta, _ = env.eval_drone(sa, stypes[sa], 1 - da, routes[sa][1 - da])
                        new_sa_time = new_ta_d + oth_ta

                        best_move = None
                        best_saving = 1e-9
                        for sb in st_covering[nid]:
                            if sb == sa:
                                continue
                            dep_b = env.station_ids[sb]
                            for db in ((0, 1) if stypes[sb] == 2 else (1,)):
                                _, oth_tb, _ = env.eval_drone(sb, stypes[sb], 1 - db, routes[sb][1 - db])
                                # Rank insertion positions by spatial delta and test top 3 only!
                                pos_cands = []
                                for tb_i, tr_b in enumerate(routes[sb][db]):
                                    for ins_p in range(len(tr_b) + 1):
                                        pa = dep_b if ins_p == 0 else tr_b[ins_p - 1]
                                        pb = dep_b if ins_p == len(tr_b) else tr_b[ins_p]
                                        ins_delta = dist[pa][nid] + dist[nid][pb] - dist[pa][pb]
                                        if not is_wind and ins_delta >= rem_dist_gain - 1e-6:
                                            continue
                                        pos_cands.append((ins_delta, tb_i, ins_p))
                                pos_cands.sort(key=lambda x: x[0])
                                for _, tb_i, ins_p in pos_cands[:3]:
                                    tr_b = routes[sb][db][tb_i]
                                    new_tr_b = tr_b[:ins_p] + [nid] + tr_b[ins_p:]
                                    cand_db = routes[sb][db][:tb_i] + [new_tr_b] + routes[sb][db][tb_i + 1 :]
                                    ok_sb, new_tb_d, _ = env.eval_drone(sb, stypes[sb], db, cand_db)
                                    if ok_sb:
                                        saving = (st_times[sa] + st_times[sb]) - (new_sa_time + new_tb_d + oth_tb)
                                        if saving > best_saving:
                                            best_saving = saving
                                            best_move = (sb, db, cand_db)
                                # Also test new single-target trip if removing nid emptied trip_a or wind favors it
                                if is_wind or len(trip_a) == 1:
                                    if is_wind or 2.0 * dist[dep_b][nid] < rem_dist_gain:
                                        cand_db = routes[sb][db] + [[nid]]
                                        ok_sb, new_tb_d, _ = env.eval_drone(sb, stypes[sb], db, cand_db)
                                        if ok_sb:
                                            saving = (st_times[sa] + st_times[sb]) - (new_sa_time + new_tb_d + oth_tb)
                                            if saving > best_saving:
                                                best_saving = saving
                                                best_move = (sb, db, cand_db)

                        if best_move is not None:
                            sb, db, cand_db = best_move
                            routes[sa][da] = cand_da
                            routes[sb][db] = cand_db
                            o0a, o1a, ta_pol = env.polish_station(sa, stypes[sa], routes[sa][0], routes[sa][1], max_passes=2)
                            routes[sa] = [o0a, o1a]
                            st_times[sa] = ta_pol
                            o0b, o1b, tb_pol = env.polish_station(sb, stypes[sb], routes[sb][0], routes[sb][1], max_passes=2)
                            routes[sb] = [o0b, o1b]
                            st_times[sb] = tb_pol
                            improved_any = True
                            moved = True
                            break
                    if moved:
                        break
                if moved:
                    break

        # 2. Inter-station coverage-safe 2-node Swap (spatial delta pruned!)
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
                            if na not in st_covering or sb not in st_covering[na]:
                                continue
                            prv_a = dep_a if pa_i == 0 else tr_a[pa_i - 1]
                            nxt_a = dep_a if pa_i + 1 == len(tr_a) else tr_a[pa_i + 1]
                            old_da = dist[prv_a][na] + dist[na][nxt_a]
                            for db in ((0, 1) if stypes[sb] == 2 else (1,)):
                                for tb_i, tr_b in enumerate(routes[sb][db]):
                                    for pb_i, nb in enumerate(tr_b):
                                        if nb not in st_covering or sa not in st_covering[nb]:
                                            continue
                                        prv_b = dep_b if pb_i == 0 else tr_b[pb_i - 1]
                                        nxt_b = dep_b if pb_i + 1 == len(tr_b) else tr_b[pb_i + 1]
                                        if not is_wind:
                                            new_d = (dist[prv_a][nb] + dist[nb][nxt_a]) + (dist[prv_b][na] + dist[na][nxt_b])
                                            if new_d >= old_da + (dist[prv_b][nb] + dist[nb][nxt_b]) - 1e-6:
                                                continue
                                        elif dist[na][nb] > 4500.0:
                                            continue
                                        tr_a[pa_i], tr_b[pb_i] = nb, na
                                        ok_a, ta0, _ = env.eval_drone(sa, stypes[sa], da, routes[sa][da])
                                        ok_b, tb0, _ = env.eval_drone(sb, stypes[sb], db, routes[sb][db])
                                        if ok_a and ok_b:
                                            _, ta_oth, _ = env.eval_drone(sa, stypes[sa], 1 - da, routes[sa][1 - da])
                                            _, tb_oth, _ = env.eval_drone(sb, stypes[sb], 1 - db, routes[sb][1 - db])
                                            if (ta0 + ta_oth + tb0 + tb_oth) < (st_times[sa] + st_times[sb] - 1e-9):
                                                st_times[sa] = ta0 + ta_oth
                                                st_times[sb] = tb0 + tb_oth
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

    sol_out = {"station_types": stypes, "routes": routes}
    return env.polish_full_solution(sol_out, max_passes=3)


def solve_rl_tsalns(
    env: FastEnv,
    policy: DroneRoutePolicy,
    outer_Location_steps=90,
    ruin_rounds=28,
    init_rollouts=4,
    seed=0,
    liu_ins=None,
    r6_lib_path=None,
):
    """
    Method 2 (RL-Assisted TSALNS):
      True integration of RL physical route generation/reconstruction with TSALNS:
      - Stage 1 (Location + Backbone Search): Explores facility configurations (`swap`,
        `upgrade`, `downgrade`, `close`). When calm-air C-native TSALNS (`r6_lib_path`)
        is available, runs the full 500-outer-step TSALNS trajectory to capture deep
        multi-step station closures/downgrades AND harvests its top station configurations
        and incumbent routes; in dynamic wind, runs wind-aware Stage-1 SA + compact pool.
      - Stage 2 (Neural Physical Route Construction & Ruin-Reconstruction):
        Applies `policy.rollout_solution` (full & multi-station partial physical route
        rollouts) + coverage-safe inter-station relocate/swap + C `polish_station`.
      - RL NEVER selects operators; it exclusively generates physical drone trajectories!
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))
    policy.eval()

    best_sol = None
    best_cost = 1e18
    seed_configs = []

    # 1. If Calm-Air C-native TSALNS backbone is provided, run 500-step TSALNS trajectory
    #    and extract its best route state + top distinct station configurations for RL refinement!
    if liu_ins is not None and r6_lib_path is not None and not env.wind_dict.get("enabled", False):
        from lrphsd.tsalns_v6 import reset_engine, solve as solve_liu_p2ig

        reset_engine()
        ts_sol, ts_meta = solve_liu_p2ig(
            liu_ins,
            seed=seed,
            seconds=None,
            config={
                "outer_iterations": 500,
                "local_iterations": 500,
                "alns_iterations": 5000,
                "weight_lower": 0.1,
                "weight_upper": 0.5,
                "initial_temperature": 1000.0,
                "cooling_rate": 0.95,
                "final_temperature": 0.001,
                "strict_deadline": False,
            },
            rng_mode="shared",
            removed_order="sorted_id",
            lib_path=str(r6_lib_path),
        )
        # Polish TSALNS incumbent with C relocate/swap/2-opt + cross-station refine
        ts_clean = {
            "station_types": list(ts_sol["station_types"]),
            "routes": [[[list(tr) for tr in d if tr] for d in st] for st in ts_sol["routes"]],
        }
        ts_pol = cross_station_refine(env, env.polish_full_solution(ts_clean, max_passes=5), max_rounds=3)
        ok_ts, c_ts, _, _, _ = env.eval_solution(ts_pol)
        if ok_ts and c_ts < best_cost:
            best_cost = c_ts
            best_sol = copy.deepcopy(ts_pol)
        seed_configs.append(list(ts_sol["station_types"]))
        for tr_entry in ts_meta.get("trace", []):
            st_c = list(tr_entry["solution"]["station_types"])
            if st_c not in seed_configs:
                seed_configs.append(st_c)

    def build_and_refine_config(cfg, base_sol=None, n_init_rollouts=init_rollouts, n_ruin=ruin_rounds):
        with torch.no_grad():
            enc = policy.encode_instance(env, cfg)
            best_s = copy.deepcopy(base_sol) if base_sol is not None else None
            best_c = 1e18
            if best_s is not None:
                ok_b, cb, _, _, _ = env.eval_solution(best_s)
                if ok_b:
                    best_c = cb
                else:
                    best_s = None

            # Also test wind-aware heuristic seed when wind is enabled so Stage 1 never misses feasible packings
            if env.wind_dict.get("enabled", False):
                h_sol = heuristic_wind_build(env, cfg, rng)
                if h_sol is not None:
                    h_pol = env.polish_full_solution(h_sol, max_passes=3)
                    ok_h, ch, _, _, _ = env.eval_solution(h_pol)
                    if ok_h and ch < best_c:
                        best_c = ch
                        best_s = h_pol

            # Full physical route construction by RL policy
            for r_i in range(n_init_rollouts):
                sol_r, _, c_r, ok_r = policy.rollout_solution(
                    env, cfg, greedy=(r_i == 0), temperature=(0.8 if r_i > 0 else 1.0), pre_encoded=enc
                )
                if ok_r:
                    sol_p = env.polish_full_solution(sol_r, max_passes=4)
                    _, c_p, _, _, _ = env.eval_solution(sol_p)
                    if c_p < best_c:
                        best_c = c_p
                        best_s = sol_p

            if best_s is None:
                return None, 1e18

            best_s = cross_station_refine(env, best_s, max_rounds=2)
            _, best_c, _, _, _ = env.eval_solution(best_s)

            open_sts = [si for si, k in enumerate(cfg) if k > 0]
            temp_in = 6.0
            cur_s = copy.deepcopy(best_s)
            cur_c = best_c

            for r_step in range(n_ruin):
                # Ruin 1 or 2 open stations (or single-drone trips) and reconstruct physical routes directly via RL!
                k_ruin = 1 if (len(open_sts) == 1 or rng.random() < 0.55) else 2
                ruined_sts = rng.sample(open_sts, k_ruin)
                ruined_set = set(ruined_sts)

                fixed_routes = []
                ruined_target_indices = []
                for si in range(env.n_stations):
                    if si in ruined_set:
                        for d_trips in cur_s["routes"][si]:
                            for tr in d_trips:
                                for tid in tr:
                                    ruined_target_indices.append(env.tid_to_idx[tid])
                        fixed_routes.append([[], []])
                    else:
                        fixed_routes.append([[list(t) for t in cur_s["routes"][si][0]], [list(t) for t in cur_s["routes"][si][1]]])

                if not ruined_target_indices:
                    continue

                clocks = [[0.0, 0.0] for _ in range(env.n_stations)]
                for si in range(env.n_stations):
                    if cfg[si] > 0 and si not in ruined_set:
                        for di in (0, 1):
                            _, dt_used, _ = env.eval_drone(si, cfg[si], di, fixed_routes[si][di])
                            clocks[si][di] = dt_used

                sol_new, _, _, ok_new = policy.rollout_solution(
                    env,
                    cfg,
                    greedy=(r_step == 0),
                    temperature=0.70 + 0.30 * (r_step % 3) * 0.5,
                    pre_encoded=enc,
                    subset_target_indices=ruined_target_indices,
                    initial_drone_clocks=clocks,
                    fixed_routes=fixed_routes,
                )
                if not ok_new:
                    continue

                for si in range(env.n_stations):
                    if cfg[si] > 0 and sol_new["routes"][si] != cur_s["routes"][si]:
                        o0, o1, _ = env.polish_station(si, cfg[si], sol_new["routes"][si][0], sol_new["routes"][si][1], max_passes=3)
                        sol_new["routes"][si] = [o0, o1]

                ok_eval, cand_c, _, _, _ = env.eval_solution(sol_new)
                if not ok_eval:
                    continue

                if cand_c < cur_c or rng.random() < math.exp((cur_c - cand_c) / max(temp_in, 0.05)):
                    cur_s = sol_new
                    cur_c = cand_c
                    if cand_c < best_c - 1e-9:
                        cur_s = cross_station_refine(env, cur_s, max_rounds=2)
                        _, cand_c, _, _, _ = env.eval_solution(cur_s)
                        best_c = cand_c
                        best_s = copy.deepcopy(cur_s)
                        cur_c = cand_c
                temp_in *= 0.92

            return best_s, best_c

    config_cache = {}

    # Evaluate TSALNS-discovered top configs with RL route construction & RL ruin-reconstruction
    if best_sol is not None:
        win_key = tuple(best_sol["station_types"])
        s_ref, c_ref = build_and_refine_config(list(win_key), base_sol=best_sol, n_init_rollouts=init_rollouts, n_ruin=ruin_rounds)
        config_cache[win_key] = (s_ref, c_ref)
        if s_ref is not None and c_ref < best_cost:
            best_cost = c_ref
            best_sol = copy.deepcopy(s_ref)

    init_cfg = greedy_station_cover(env)
    has_ts_backbone = (liu_ins is not None and r6_lib_path is not None and not env.wind_dict.get("enabled", False))
    extra_pool = (
        seed_configs[:2] + candidate_station_configs(env, max_configs=2, seed=seed)
        if has_ts_backbone
        else [init_cfg] + candidate_station_configs(env, max_configs=5, seed=seed)
    )
    for extra_cfg in extra_pool:
        key = tuple(extra_cfg)
        if key in config_cache:
            continue
        if best_cost < 1e17 and fixed_station_cost(extra_cfg) + 5.0 * env.n_targets > best_cost + 15.0:
            continue
        s_cand, c_cand = build_and_refine_config(extra_cfg, n_init_rollouts=max(2, init_rollouts - 1), n_ruin=max(5, ruin_rounds // 2))
        config_cache[key] = (s_cand, c_cand)
        if s_cand is not None and c_cand < best_cost:
            best_cost = c_cand
            best_sol = copy.deepcopy(s_cand)

    cur_cfg = list(best_sol["station_types"]) if best_sol is not None else list(init_cfg)
    cur_cost = best_cost
    temperature = 25.0
    S = env.n_stations

    eff_outer = 0 if has_ts_backbone else outer_Location_steps

    for _ in range(eff_outer):
        which = rng.randrange(4)
        cand_cfg = list(cur_cfg)
        if which == 0 and S >= 2:
            a, b = rng.sample(range(S), 2)
            cand_cfg[a], cand_cfg[b] = cand_cfg[b], cand_cfg[a]
        elif which == 1:
            choices = [i for i, k in enumerate(cand_cfg) if k < 2]
            if choices:
                cand_cfg[rng.choice(choices)] += 1
        elif which == 2:
            choices = [i for i, k in enumerate(cand_cfg) if k > 0]
            if choices:
                cand_cfg[rng.choice(choices)] -= 1
        else:
            choices = [i for i, k in enumerate(cand_cfg) if k > 0]
            if choices:
                cand_cfg[rng.choice(choices)] = 0

        if not is_location_cover_feasible(env, cand_cfg):
            continue

        key = tuple(cand_cfg)
        if key in config_cache:
            s_cand, c_cand = config_cache[key]
        else:
            if fixed_station_cost(cand_cfg) + 5.0 * env.n_targets > best_cost + 25.0:
                continue
            s_cand, c_cand = build_and_refine_config(cand_cfg, n_init_rollouts=init_rollouts, n_ruin=max(8, ruin_rounds // 2))
            config_cache[key] = (s_cand, c_cand)

        if s_cand is None:
            continue

        if c_cand < cur_cost or rng.random() < math.exp((cur_cost - c_cand) / max(temperature, 0.1)):
            cur_cfg = cand_cfg
            cur_cost = c_cand
            if c_cand < best_cost:
                best_cost = c_cand
                best_sol = copy.deepcopy(s_cand)
        temperature *= 0.95

    if best_sol is not None:
        best_sol = cross_station_refine(env, best_sol, max_rounds=3)
        _, best_cost, _, _, _ = env.eval_solution(best_sol)

    elapsed = time.perf_counter() - t0
    return best_sol, {
        "cost": best_cost,
        "elapsed_seconds": elapsed,
        "unique_configs_evaluated": len(config_cache),
        "method": "rl_tsalns",
    }


def heuristic_wind_build(env: FastEnv, types, rng):
    """Non-RL wind-aware greedy route builder for Wind-TSALNS baseline."""
    S = env.n_stations
    assignments = [[] for _ in range(S)]
    for tid in env.target_ids:
        choices = [
            si for si, k in enumerate(types)
            if k > 0 and env.c.dist[env.station_ids[si]][tid] <= (5000.0 if k == 2 else 4000.0)
        ]
        if not choices:
            return None
        si = min(choices, key=lambda j: env.c.dist[env.station_ids[j]][tid])
        assignments[si].append(tid)

    routes = [[[], []] for _ in range(S)]
    for si, kind in enumerate(types):
        if kind == 0 or not assignments[si]:
            continue
        depot_id = env.station_ids[si]
        t_list = sorted(assignments[si], key=lambda tid: -env.c.dist[depot_id][tid])
        if kind == 2:
            groups = [t_list[::2], t_list[1::2]]
        else:
            groups = [[], t_list]

        for di in (0, 1):
            pending = list(groups[di])
            if not pending:
                continue
            cap = 1.00 if (kind == 2 and di == 0) else 0.81
            max_dur = 600.0 if kind == 2 else 480.0
            t_cur = 0.0
            while pending:
                trip = []
                cur = depot_id
                rem_b = cap
                while True:
                    best_nid = None
                    best_dt = 1e18
                    for nid in pending:
                        dt_g = env.leg_minutes(cur, nid, t_cur)
                        t_af = t_cur + dt_g + env.c.svc_time[nid]
                        dt_r = env.leg_minutes(nid, depot_id, t_af)
                        e_need = (dt_g + dt_r) * 0.018 + env.c.svc_energy[nid]
                        if e_need <= rem_b and (t_af + dt_r) <= max_dur:
                            # Score by marginal time increase
                            dt_cur_r = 0.0 if cur == depot_id else env.leg_minutes(cur, depot_id, t_cur)
                            inc = dt_g + dt_r - dt_cur_r
                            if inc < best_dt:
                                best_dt = inc
                                best_nid = nid
                    if best_nid is None:
                        break
                    dt_g = env.leg_minutes(cur, best_nid, t_cur)
                    t_cur += dt_g + env.c.svc_time[best_nid]
                    rem_b -= dt_g * 0.018 + env.c.svc_energy[best_nid]
                    trip.append(best_nid)
                    pending.remove(best_nid)
                    cur = best_nid
                if not trip:
                    return None
                t_cur += env.leg_minutes(cur, depot_id, t_cur)
                routes[si][di].append(trip)
    return {"station_types": list(types), "routes": routes}


def solve_wind_tsalns(env: FastEnv, outer_steps=60, alns_steps=35, seed=0):
    """
    Fair Non-RL Wind-Aware TSALNS baseline:
    Uses exact wind physics, C station polish (including trip-sequence swap),
    and heuristic destroy + cheapest-wind-time insertion (NO RL policy).
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    init_cfg = greedy_station_cover(env)

    def optimize_cfg(cfg):
        sol = heuristic_wind_build(env, cfg, rng)
        if sol is None:
            return None, 1e18
        sol = env.polish_full_solution(sol, max_passes=3)
        ok, best_c, _, _, _ = env.eval_solution(sol)
        if not ok:
            return None, 1e18
        best_s = copy.deepcopy(sol)
        cur_s = sol
        cur_c = best_c

        for _ in range(alns_steps):
            cand = copy.deepcopy(cur_s)
            # Destroy k random targets (2..6) and reinsert greedily by lowest wind time increase
            all_pos = [
                (si, di, ti, pi, nid)
                for si in range(env.n_stations)
                for di in (0, 1)
                for ti, tr in enumerate(cand["routes"][si][di])
                for pi, nid in enumerate(tr)
            ]
            if len(all_pos) < 3:
                break
            k_rem = min(len(all_pos) // 4 + 1, rng.randint(2, 6))
            picked = rng.sample(all_pos, k_rem)
            removed_ids = [x[4] for x in picked]
            rem_set = set(removed_ids)
            for si in range(env.n_stations):
                for di in (0, 1):
                    cand["routes"][si][di] = [[n for n in tr if n not in rem_set] for tr in cand["routes"][si][di]]
                    cand["routes"][si][di] = [tr for tr in cand["routes"][si][di] if tr]

            rng.shuffle(removed_ids)
            feasible_all = True
            for nid in removed_ids:
                best_opt = None
                best_inc = 1e18
                for si, kind in enumerate(cfg):
                    if kind == 0:
                        continue
                    rad = 5000.0 if kind == 2 else 4000.0
                    if env.c.dist[env.station_ids[si]][nid] > rad:
                        continue
                    for di in ((0, 1) if kind == 2 else (1,)):
                        _, old_dt, _ = env.eval_drone(si, kind, di, cand["routes"][si][di])
                        for ti in range(len(cand["routes"][si][di]) + 1):
                            if ti < len(cand["routes"][si][di]):
                                tr = cand["routes"][si][di][ti]
                                for pos in range(len(tr) + 1):
                                    new_tr = tr[:pos] + [nid] + tr[pos:]
                                    test_d = cand["routes"][si][di][:ti] + [new_tr] + cand["routes"][si][di][ti + 1 :]
                                    ok_d, new_dt, _ = env.eval_drone(si, kind, di, test_d)
                                    if ok_d and (new_dt - old_dt) < best_inc:
                                        best_inc = new_dt - old_dt
                                        best_opt = (si, di, test_d)
                            else:
                                test_d = cand["routes"][si][di] + [[nid]]
                                ok_d, new_dt, _ = env.eval_drone(si, kind, di, test_d)
                                if ok_d and (new_dt - old_dt) < best_inc:
                                    best_inc = new_dt - old_dt
                                    best_opt = (si, di, test_d)
                if best_opt is None:
                    feasible_all = False
                    break
                bsi, bdi, broutes = best_opt
                cand["routes"][bsi][bdi] = broutes

            if not feasible_all:
                continue
            cand = env.polish_full_solution(cand, max_passes=2)
            ok_c, cc, _, _, _ = env.eval_solution(cand)
            if ok_c and cc < cur_c + 1.5:
                cur_s = cand
                cur_c = cc
                if cc < best_c:
                    best_c = cc
                    best_s = copy.deepcopy(cand)
        return best_s, best_c

    cache = {}
    best_sol, best_cost = optimize_cfg(init_cfg)
    cache[tuple(init_cfg)] = (best_sol, best_cost)
    cur_cfg = list(init_cfg)
    cur_cost = best_cost
    temp = 20.0
    S = env.n_stations

    for _ in range(outer_steps):
        which = rng.randrange(4)
        cand_cfg = list(cur_cfg)
        if which == 0 and S >= 2:
            a, b = rng.sample(range(S), 2)
            cand_cfg[a], cand_cfg[b] = cand_cfg[b], cand_cfg[a]
        elif which == 1:
            ch = [i for i, k in enumerate(cand_cfg) if k < 2]
            if ch:
                cand_cfg[rng.choice(ch)] += 1
        elif which == 2:
            ch = [i for i, k in enumerate(cand_cfg) if k > 0]
            if ch:
                cand_cfg[rng.choice(ch)] -= 1
        else:
            ch = [i for i, k in enumerate(cand_cfg) if k > 0]
            if ch:
                cand_cfg[rng.choice(ch)] = 0
        if not is_location_cover_feasible(env, cand_cfg):
            continue
        key = tuple(cand_cfg)
        if key not in cache:
            if fixed_station_cost(cand_cfg) + 5.0 * env.n_targets > best_cost + 25.0:
                continue
            cache[key] = optimize_cfg(cand_cfg)
        s_c, c_c = cache[key]
        if s_c is None:
            continue
        if c_c < cur_cost or rng.random() < math.exp((cur_cost - c_c) / max(temp, 0.1)):
            cur_cfg = cand_cfg
            cur_cost = c_c
            if c_c < best_cost:
                best_cost = c_c
                best_sol = copy.deepcopy(s_c)
        temp *= 0.95

    elapsed = time.perf_counter() - t0
    return best_sol, {"cost": best_cost, "elapsed_seconds": elapsed, "method": "wind_tsalns"}


def train_rl_policy(
    wind_aware: bool,
    save_path: Path,
    n_steps: int = 220,
    group_rollouts: int = 8,
    lr: float = 2.5e-3,
    seed: int = 2026,
):
    """
    Trains `DroneRoutePolicy` using POMO-style Multi-Rollout REINFORCE with Shared Baseline
    STRICTLY on synthetic training instances (`seed in [20000, 49999)`), completely disjoint
    from both the 120 official Liu instances and the locked `TEST_MANIFEST.json` instances.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    # CPU is faster than MPS for sequential step-by-step small-tensor rollout loops
    device = torch.device("cpu")
    policy = DroneRoutePolicy(d_model=64, wind_aware=wind_aware).to(device)
    optimizer = optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=2e-4)

    size_curriculum = [
        (3, 18), (4, 25), (5, 35), (6, 45), (7, 60), (8, 75)
    ] if not wind_aware else [
        (4, 28), (5, 40), (6, 55), (7, 70), (8, 90)
    ]

    # Validation set (synthetic seeds 50000..50007, disjoint from test 90000+)
    val_envs = []
    for v_i in range(6):
        ns, nt = (5, 35) if v_i < 3 else (7, 65)
        v_seed = 50000 + (1000 if wind_aware else 0) + v_i
        raw_v = generate_synthetic_instance(ns, nt, seed=v_seed)
        w_v = make_dynamic_wind_dict(seed=v_seed, area_size=raw_v["area_size"], regime="W_dyn") if wind_aware else make_calm_wind_dict()
        env_v = FastEnv(raw_v, w_v)
        val_envs.append((env_v, greedy_station_cover(env_v)))

    def evaluate_val():
        policy.eval()
        costs = []
        with torch.no_grad():
            for env_v, cfg_v in val_envs:
                _, _, c_v, ok_v = policy.rollout_solution(env_v, cfg_v, greedy=True)
                costs.append(c_v if ok_v else 9999.0)
        return sum(costs) / len(costs)

    init_val = evaluate_val()
    best_val = init_val
    best_state = copy.deepcopy(policy.state_dict())
    history = [{"step": 0, "val_avg_cost": init_val}]
    print(f"[Train wind_aware={wind_aware}] Initial greedy val avg cost: {init_val:.3f}", flush=True)

    t_start = time.perf_counter()
    for step in range(1, n_steps + 1):
        policy.train()
        ns, nt = size_curriculum[(step - 1) % len(size_curriculum)]
        tr_seed = 20000 + (15000 if wind_aware else 0) + step
        raw_tr = generate_synthetic_instance(ns, nt, seed=tr_seed)
        w_tr = make_dynamic_wind_dict(seed=tr_seed, area_size=raw_tr["area_size"], regime="W_dyn") if wind_aware else make_calm_wind_dict()
        env_tr = FastEnv(raw_tr, w_tr)

        # Sample station configuration (either greedy cover or a random compact cover)
        cfgs = candidate_station_configs(env_tr, max_configs=3, seed=tr_seed)
        cfg = cfgs[rng.randrange(len(cfgs))]

        optimizer.zero_grad()
        enc = policy.encode_instance(env_tr, cfg)
        log_probs_k = []
        costs_k = []

        for _ in range(group_rollouts):
            _, sum_lp, cost_val, ok = policy.rollout_solution(
                env_tr, cfg, greedy=False, temperature=1.0, pre_encoded=enc
            )
            if ok:
                log_probs_k.append(sum_lp)
                costs_k.append(cost_val)

        if len(costs_k) >= 2:
            c_arr = np.array(costs_k, dtype=np.float64)
            mean_c = c_arr.mean()
            std_c = c_arr.std()
            if std_c > 1e-6:
                adv = -(c_arr - mean_c) / (std_c + 1e-6)
                loss = torch.zeros((), device=device)
                for lp, a in zip(log_probs_k, adv):
                    loss = loss - lp * float(a)
                loss = loss / len(costs_k)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()

        scheduler.step()

        if step % 25 == 0 or step == n_steps:
            val_c = evaluate_val()
            history.append({"step": step, "val_avg_cost": val_c, "elapsed_s": time.perf_counter() - t_start})
            marker = ""
            if val_c < best_val:
                best_val = val_c
                best_state = copy.deepcopy(policy.state_dict())
                marker = " *BEST*"
            print(
                f"[Train wind_aware={wind_aware}] step {step:3d}/{n_steps} | val_cost={val_c:.3f} (best={best_val:.3f}) | elapsed={time.perf_counter()-t_start:.1f}s{marker}",
                flush=True,
            )

    policy.load_state_dict(best_state)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "wind_aware": wind_aware,
            "d_model": 64,
            "state_dict": best_state,
            "init_val_cost": init_val,
            "best_val_cost": best_val,
            "history": history,
        },
        save_path,
    )
    return policy, history
