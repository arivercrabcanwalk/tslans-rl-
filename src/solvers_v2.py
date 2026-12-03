"""
v2 Complete Solver & Batched RL Training Suite (`solvers_v2.py`):
  1. `train_rl_policy_v2`: Multi-instance C-batched POMO REINFORCE (`M` maps x `B=32` rollouts)
     with multi-scale curriculum (`N=18..155`, `area=14..19km`), `25%` partial-ruin states,
     entropy annealing, strictly on synthetic training seeds `[20000, 49999)`.
  2. `solve_pure_rl_v2`: 100% Pure Neural Policy (`Method 1`):
     - Exact 3^S BnB station configuration candidate pool -> fast batched neural config screen
       -> top configs evaluated with `B=64` POMO multi-temperature rollouts + `ET-SGBS` beam search.
     - STRICT ZERO local search, ZERO 2-opt, ZERO relocate/swap, ZERO ALNS, ZERO MIP!
  3. `solve_rl_tsalns_v2`: Hybrid RL-Assisted TSALNS (`Method 2`):
     - Exact 3^S Pareto station pool (+ Stage-1 TSALNS trace tail in Calm mode).
     - Batched RL initial physical route construction + Localized Cross-Station Ruin
       (Boundary-Overlap, Stub/Headwind-Trip, Radial-Pair of 6..20 targets) + Batched `B=12`
       `DroneRoutePolicyV2` partial physical trajectory reconstruction.
     - C `polish_station_routes_v2` (`dissolve_trip` + `L!`-perm + `Trip-Relocate` + `Or-opt-2` + `2-opt*`)
       + `cross_station_refine_v2` (including cross-station trip dissolution & whole-trip transfer)
       + Exact Pool Set-Partitioning (`Trip-SPP` in Calm, `DS-SPP` in Dynamic Wind via HiGHS).
     - RL NEVER selects operators; it exclusively constructs physical drone flight trajectories!
"""
import copy
import itertools
import math
import random
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
import torch
import torch.optim as optim

from env_wrapper_v2 import (
    BatchEnvV2,
    FastEnvV2,
    generate_synthetic_instance,
    make_calm_wind_dict,
    make_dynamic_wind_dict,
)
from rl_policy_v2 import DroneRoutePolicyV2


def greedy_station_cover_v2(env: FastEnvV2):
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


def is_location_cover_feasible_v2(env: FastEnvV2, types) -> bool:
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


def fixed_station_cost_v2(types) -> float:
    total = 0.0
    for k in types:
        if k == 1:
            total += 27.8
        elif k == 2:
            total += 43.4
    return total


def candidate_station_configs_v2(env: FastEnvV2, max_configs: int = 14):
    """Exact 3^S Bitmask Cover + Load-Shedding BnB Station Pool, always retaining greedy cover fallback."""
    cfgs = env.enumerate_station_configs(max_configs=max_configs)
    g_cfg = greedy_station_cover_v2(env)
    if g_cfg not in cfgs:
        if len(cfgs) < max_configs:
            cfgs.append(g_cfg)
        elif cfgs:
            cfgs[-1] = g_cfg
        else:
            cfgs = [g_cfg]
    return cfgs


# ==============================================================================
# 1. METHOD 1: 100% PURE RL (`solve_pure_rl_v2`) — ZERO LOCAL SEARCH / ZERO MIP
# ==============================================================================
@torch.no_grad()
def solve_pure_rl_v2(
    env: FastEnvV2,
    policy: DroneRoutePolicyV2,
    n_screen_configs: int = 12,
    n_deep_configs: int = 4,
    n_pomo_rollouts: int = 64,
    use_et_sgbs: bool = True,
    seed: int = 0,
    bat_reserve_scale: float = None,
):
    """
    Method 1 (`Pure-RL` v2):
    100% of drone trajectories are generated sequentially by `DroneRoutePolicyV2`
    (`rollout_batch` POMO + `rollout_et_sgbs` neural simulation-guided beam search).
    STRICTLY ZERO 2-opt, ZERO relocate, ZERO swap, ZERO C polish, ZERO ALNS, ZERO MIP!
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))
    random.seed(seed)
    rng_np = np.random.default_rng(seed)

    is_wind = bool(env.wind_dict.get("enabled", False))
    if bat_reserve_scale is None:
        bat_reserve_scale = 0.993 if is_wind else 1.0

    policy.eval()
    benv = BatchEnvV2()
    configs = candidate_station_configs_v2(env, max_configs=n_screen_configs)

    best_sol = None
    best_cost = 1e18
    screened = []

    # Stage A: Fast Batched Neural Config Screening (`B = 8` parallel POMO rollouts per config)
    B_scr = 8
    greedy_scr = [True] + [False] * (B_scr - 1)
    temps_scr = torch.tensor([1.0, 0.50, 0.65, 0.75, 0.85, 0.95, 1.05, 0.60], dtype=torch.float32)

    for cfg in configs:
        if fixed_station_cost_v2(cfg) + 5.0 * env.n_targets >= best_cost:
            continue
        enc = policy.encode_from_batch_env(env, cfg, benv, bat_reserve_scale=bat_reserve_scale)
        perms = policy.make_pomo_station_perms(env.n_stations, B_scr, rng=rng_np)
        _, _, feas, costs = policy.rollout_batch(
            env, benv, enc, B=B_scr, greedy_flags=greedy_scr, temperatures=temps_scr,
            need_grad=False, st_perms_np=perms,
        )
        cfg_best = 1e18
        for b in range(B_scr):
            if feas[b] and costs[b] < cfg_best:
                cfg_best = float(costs[b])
                if cfg_best < best_cost:
                    best_cost = cfg_best
                    best_sol = benv.export_rollout_solution(b)
        # Keep config even if 8-shot missed tight feasibility on ultra-dense map, using proxy tie-break
        rank_score = cfg_best if cfg_best < 1e17 else (fixed_station_cost_v2(cfg) + 9999.0)
        screened.append((rank_score, cfg))

    screened.sort(key=lambda x: x[0])
    top_cfgs = [cfg for _, cfg in screened[:n_deep_configs]]

    # Stage B: Deep `B = n_pomo_rollouts` Multi-Temperature POMO + `ET-SGBS` on Top Configs
    B = min(max(n_pomo_rollouts, 8), 128)
    greedy_deep = [True] + [False] * (B - 1)
    t_list = [1.0]
    for b in range(1, B):
        if b < B // 3:
            t_list.append(0.50)
        elif b < (2 * B) // 3:
            t_list.append(0.80)
        else:
            t_list.append(1.10)
    temps_deep = torch.tensor(t_list, dtype=torch.float32)

    for idx_c, cfg in enumerate(top_cfgs):
        if fixed_station_cost_v2(cfg) + 5.0 * env.n_targets >= best_cost:
            continue
        enc = policy.encode_from_batch_env(env, cfg, benv, bat_reserve_scale=bat_reserve_scale)
        perms = policy.make_pomo_station_perms(env.n_stations, B, rng=rng_np)
        _, _, feas, costs = policy.rollout_batch(
            env, benv, enc, B=B, greedy_flags=greedy_deep, temperatures=temps_deep,
            need_grad=False, st_perms_np=perms,
        )
        for b in range(B):
            if feas[b] and costs[b] < best_cost:
                best_cost = float(costs[b])
                best_sol = benv.export_rollout_solution(b)

        # Event-Triggered Simulation-Guided Beam Search (`ET-SGBS`) on top 1 screened config!
        if use_et_sgbs and idx_c == 0:
            bw = 4
            sol_beam, c_beam = policy.rollout_et_sgbs(
                env, benv, enc, beam_width=bw, gamma=3, max_forks=8
            )
            if sol_beam is not None and c_beam < best_cost:
                best_cost = c_beam
                best_sol = sol_beam

    elapsed = time.perf_counter() - t0
    return best_sol, {
        "cost": best_cost,
        "elapsed_seconds": elapsed,
        "method": "pure_rl_v2",
        "local_search_calls": 0,
    }


# ==============================================================================
# 2. EXACT POOL SET-PARTITIONING (`Trip-SPP` for Calm, `DS-SPP` for Wind)
# ==============================================================================
def _best_calm_trip_perm(env: FastEnvV2, si: int, nodes_tuple):
    """Finds exact shortest-duration ordering of 1..4 targets in calm air (`w = 0`)."""
    L = len(nodes_tuple)
    depot = env.station_ids[si]
    dist = env.c.dist
    if L == 1:
        u = nodes_tuple[0]
        fly_m = 2.0 * dist[depot][u] / 900.0
        dur = fly_m + env.c.svc_time[u]
        eng = fly_m * 0.018 + env.c.svc_energy[u]
        return [u], dur, eng

    svc_t = sum(env.c.svc_time[u] for u in nodes_tuple)
    svc_e = sum(env.c.svc_energy[u] for u in nodes_tuple)
    best_d = 1e18
    best_p = None
    for p in itertools.permutations(nodes_tuple):
        d = dist[depot][p[0]] + dist[p[-1]][depot]
        for a, b in zip(p, p[1:]):
            d += dist[a][b]
        if d < best_d:
            best_d = d
            best_p = p
    fly_m = best_d / 900.0
    dur = fly_m + svc_t
    eng = fly_m * 0.018 + svc_e
    return list(best_p), dur, eng


def solve_calm_trip_spp(env: FastEnvV2, cfg, sol_pool, incumbent_sol, incumbent_cost: float):
    """
    Exact Trip-Level Set Partitioning with Drone Duration Knapsacks (`Trip-SPP`) via HiGHS.
    Valid & exact (`tol = 0.0`) in Calm Air (`w = 0`) because single-trip durations are time-invariant!
    Recombines trips across all RL rollouts, RL ruin-recreate trajectories, P2IG, and local KNN petals.
    """
    if env.wind_dict.get("enabled", False) or not sol_pool:
        return incumbent_sol, incumbent_cost

    N = env.n_targets
    S = env.n_stations
    tid_to_idx = env.tid_to_idx
    dist = env.c.dist

    # Active drone slots: list of (si, di, cap, max_dur, rad)
    drone_slots = []
    st_to_dslots = [[] for _ in range(S)]
    for si, k in enumerate(cfg):
        if k == 2:
            u0 = len(drone_slots)
            drone_slots.append((si, 0, 1.00, 600.0, 5000.0))
            u1 = len(drone_slots)
            drone_slots.append((si, 1, 0.81, 600.0, 5000.0))
            st_to_dslots[si] = [u0, u1]
        elif k == 1:
            u1 = len(drone_slots)
            drone_slots.append((si, 1, 0.81, 480.0, 4000.0))
            st_to_dslots[si] = [u1]

    if not drone_slots:
        return incumbent_sol, incumbent_cost

    # Collect unique sorted target-sets per station `si`
    station_trip_sets = [set() for _ in range(S)]
    for sol in sol_pool:
        if sol is None or sol["station_types"] != cfg:
            continue
        for si in range(S):
            if cfg[si] == 0:
                continue
            rad = 5000.0 if cfg[si] == 2 else 4000.0
            dep = env.station_ids[si]
            for di in (0, 1):
                for tr in sol["routes"][si][di]:
                    if 1 <= len(tr) <= 4:
                        tkey = tuple(sorted(tr))
                        station_trip_sets[si].add(tkey)
                        # Also add all (L-1) sub-trips so SPP can dissolve/split stubborn trips!
                        if len(tkey) >= 2:
                            for sub in itertools.combinations(tkey, len(tkey) - 1):
                                station_trip_sets[si].add(sub)

    # Enrich each open station with compact KNN 1..4-node petals so stub trips can always merge!
    for si, k in enumerate(cfg):
        if k == 0:
            continue
        rad = 5000.0 if k == 2 else 4000.0
        dep = env.station_ids[si]
        cov_tids = [tid for tid in env.target_ids if dist[dep][tid] <= rad]
        # Singletons (guaranteeing feasibility fallback)
        for tid in cov_tids:
            station_trip_sets[si].add((tid,))
        # Nearest 5 co-covered neighbors per target -> pairs, triples, and (for DABS) quads
        nbrs_of = {}
        for tid in cov_tids:
            oth = sorted((o for o in cov_tids if o != tid), key=lambda o: dist[tid][o])
            nbrs_of[tid] = oth[:5]
            for o1 in oth[:4]:
                station_trip_sets[si].add(tuple(sorted((tid, o1))))
        for tid in cov_tids:
            nb = nbrs_of[tid][:4]
            for a_i in range(len(nb)):
                for b_i in range(a_i + 1, len(nb)):
                    station_trip_sets[si].add(tuple(sorted((tid, nb[a_i], nb[b_i]))))
            if k == 2 and len(nb) >= 3:
                # Top 4-node petals for DABS LD (`cap = 1.00`)
                for comb3 in itertools.combinations(nb[:4], 3):
                    station_trip_sets[si].add(tuple(sorted((tid,) + comb3)))

    # Build MILP columns: each column is `(u_slot, perm_list, dur_min)`
    col_u = []
    col_perm = []
    col_cost = []
    row_indices = []
    col_indices = []
    mat_vals = []

    for si, k in enumerate(cfg):
        if k == 0:
            continue
        dslots = st_to_dslots[si]
        for tkey in station_trip_sets[si]:
            perm, dur, eng = _best_calm_trip_perm(env, si, tkey)
            if eng > 1.00 - 1e-12:
                continue
            # Double-check exact C single-trip feasibility
            for u in dslots:
                _, di, cap, max_dur, _ = drone_slots[u]
                if eng > cap - 1e-12 or dur > max_dur - 1e-9:
                    continue
                ok_c, t_end_c, eng_c, _ = env.eval_single_trip(si, perm, 0.0, cap)
                if not ok_c:
                    continue
                c_idx = len(col_cost)
                col_u.append(u)
                col_perm.append(perm)
                col_cost.append(0.5 * t_end_c)
                for tid in perm:
                    row_indices.append(tid_to_idx[tid])
                    col_indices.append(c_idx)
                    mat_vals.append(1.0)
                row_indices.append(N + u)
                col_indices.append(c_idx)
                mat_vals.append(t_end_c)

    n_cols = len(col_cost)
    if n_cols == 0:
        return incumbent_sol, incumbent_cost

    n_rows = N + len(drone_slots)
    A = csc_matrix((mat_vals, (row_indices, col_indices)), shape=(n_rows, n_cols))
    lb = np.empty(n_rows, dtype=np.float64)
    ub = np.empty(n_rows, dtype=np.float64)
    lb[:N] = 1.0
    ub[:N] = 1.0
    for u, (_, _, _, max_dur, _) in enumerate(drone_slots):
        lb[N + u] = -np.inf
        ub[N + u] = max_dur - 1e-6

    res = milp(
        c=np.array(col_cost, dtype=np.float64),
        integrality=np.ones(n_cols, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, lb, ub),
        options={"time_limit": 0.30, "mip_rel_gap": 0.0},
    )
    if res.x is None:
        return incumbent_sol, incumbent_cost

    chosen = np.where(res.x > 0.5)[0]
    routes = [[[], []] for _ in range(S)]
    for c_idx in chosen:
        u = col_u[c_idx]
        si, di, _, _, _ = drone_slots[u]
        routes[si][di].append(list(col_perm[c_idx]))

    cand_sol = env.polish_full_solution({"station_types": list(cfg), "routes": routes}, max_passes=4)
    ok_f, cost_f, _, _, _ = env.eval_solution(cand_sol)
    if ok_f and cost_f < incumbent_cost - 1e-9:
        return cand_sol, cost_f
    return incumbent_sol, incumbent_cost


def solve_wind_drone_spp(env: FastEnvV2, cfg, sol_pool, incumbent_sol, incumbent_cost: float):
    """
    Exact Full-Drone-Schedule Pool Set-Partitioning (`DS-SPP`) via HiGHS.
    100% Exact (`tol = 0.0`) under Spatiotemporal Dynamic Wind because each drone starts at `t = 0`!
    Also harvests single-trip-dropped sub-schedules `S[:k] + S[k+1:]` so stub/headwind trips
    can be shed to neighboring stations' schedules!
    """
    if not sol_pool:
        return incumbent_sol, incumbent_cost

    N = env.n_targets
    S = env.n_stations
    tid_to_idx = env.tid_to_idx

    drone_slots = []
    slot_map = {}
    for si, k in enumerate(cfg):
        if k == 2:
            slot_map[(si, 0)] = len(drone_slots)
            drone_slots.append((si, 0, k))
            slot_map[(si, 1)] = len(drone_slots)
            drone_slots.append((si, 1, k))
        elif k == 1:
            slot_map[(si, 1)] = len(drone_slots)
            drone_slots.append((si, 1, k))

    n_u = len(drone_slots)
    if n_u == 0:
        return incumbent_sol, incumbent_cost

    # Per drone slot u: map frozenset(target_ids) -> (best_dt, trips_list)
    sched_by_u = [{} for _ in range(n_u)]
    for u in range(n_u):
        sched_by_u[u][frozenset()] = (0.0, [])

    def register_schedule(u, si, kind, di, trips):
        clean = [list(t) for t in trips if t]
        tset = frozenset(nid for t in clean for nid in t)
        # Ensure no internal duplicate inside schedule
        if len(tset) != sum(len(t) for t in clean):
            return
        ok, dt, _ = env.eval_drone(si, kind, di, clean)
        if not ok:
            return
        prev = sched_by_u[u].get(tset)
        if prev is None or dt < prev[0] - 1e-9:
            sched_by_u[u][tset] = (dt, clean)

    for sol in sol_pool:
        if sol is None or sol["station_types"] != cfg:
            continue
        for u, (si, di, kind) in enumerate(drone_slots):
            trs = [t for t in sol["routes"][si][di] if t]
            register_schedule(u, si, kind, di, trs)
            # Harvest 1-trip-dropped sub-schedules (`S \ {tr_k}`) for cross-station recombination!
            if len(trs) >= 2:
                for drop_i in range(len(trs)):
                    sub_trs = trs[:drop_i] + trs[drop_i + 1 :]
                    register_schedule(u, si, kind, di, sub_trs)

    col_u = []
    col_trips = []
    col_cost = []
    row_indices = []
    col_indices = []
    mat_vals = []

    for u in range(n_u):
        for tset, (dt, trs) in sched_by_u[u].items():
            c_idx = len(col_cost)
            col_u.append(u)
            col_trips.append(trs)
            col_cost.append(0.5 * dt)
            for nid in tset:
                row_indices.append(tid_to_idx[nid])
                col_indices.append(c_idx)
                mat_vals.append(1.0)
            row_indices.append(N + u)
            col_indices.append(c_idx)
            mat_vals.append(1.0)

    n_cols = len(col_cost)
    n_rows = N + n_u
    A = csc_matrix((mat_vals, (row_indices, col_indices)), shape=(n_rows, n_cols))
    lb = np.ones(n_rows, dtype=np.float64)
    ub = np.ones(n_rows, dtype=np.float64)

    res = milp(
        c=np.array(col_cost, dtype=np.float64),
        integrality=np.ones(n_cols, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, lb, ub),
        options={"time_limit": 0.25, "mip_rel_gap": 0.0},
    )
    if res.x is None:
        return incumbent_sol, incumbent_cost

    chosen = np.where(res.x > 0.5)[0]
    routes = [[[], []] for _ in range(S)]
    for c_idx in chosen:
        u = col_u[c_idx]
        si, di, _ = drone_slots[u]
        routes[si][di] = [list(t) for t in col_trips[c_idx]]

    cand_sol = env.polish_full_solution({"station_types": list(cfg), "routes": routes}, max_passes=4)
    ok_f, cost_f, _, _, _ = env.eval_solution(cand_sol)
    if ok_f and cost_f < incumbent_cost - 1e-9:
        return cand_sol, cost_f
    return incumbent_sol, incumbent_cost


# ==============================================================================
# 3. UPGRADED CROSS-STATION REFINEMENT (`cross_station_refine_v2`)
# ==============================================================================
def cross_station_refine_v2(env: FastEnvV2, sol, max_rounds: int = 3):
    """
    Coverage-safe multi-station combinatorial refinement:
      1. Cross-Station Whole-Trip Dissolution (`dissolve_cross_station_trip` — dissolves 1..3 node
         boundary stub trips across neighboring open stations!).
      2. Cross-Station Whole-Trip Transfer (`transfer_whole_trip` — shifts a whole 2..4 node loop
         to an adjacent station / better wind-phase slot!).
      3. Inter-Station 1-Node Relocate & (1,1) Boundary Node Swap + C `polish_station_routes_v2`.
    """
    stypes = list(sol["station_types"])
    routes = [[[list(t) for t in d if t] for d in st] for st in sol["routes"]]
    S = env.n_stations
    open_sts = [si for si in range(S) if stypes[si] > 0]
    if len(open_sts) < 2:
        return env.polish_full_solution({"station_types": stypes, "routes": routes}, max_passes=4)

    is_wind = bool(env.wind_dict.get("enabled", False))
    dist = env.c.dist

    st_covering = {}
    for tid in env.target_ids:
        cov = [
            si for si in open_sts
            if dist[env.station_ids[si]][tid] <= (5000.0 if stypes[si] == 2 else 4000.0)
        ]
        st_covering[tid] = cov

    st_times = [0.0] * S
    for si in open_sts:
        _, t0, _ = env.eval_drone(si, stypes[si], 0, routes[si][0])
        _, t1, _ = env.eval_drone(si, stypes[si], 1, routes[si][1])
        st_times[si] = t0 + t1

    for _ in range(max_rounds):
        improved_any = False

        # Move 0: Cross-Station Stub-Trip Dissolution (breaks multi-station 1..3-node stub trips!)
        for sa in open_sts:
            d_list_a = (0, 1) if stypes[sa] == 2 else (1,)
            dissolved = False
            for da in d_list_a:
                for t_idx, trip_a in enumerate(routes[sa][da]):
                    if len(trip_a) > 3:
                        continue
                    if not any(len(st_covering[nid]) >= 2 for nid in trip_a):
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
                                _, old_db_t, _ = env.eval_drone(sb, stypes[sb], db, routes[sb][db])
                                pos_cands = []
                                for tb_i, tr_b in enumerate(routes[sb][db]):
                                    if len(tr_b) >= (4 if (stypes[sb] == 2 and db == 0) else 3) + 1:
                                        continue
                                    for ins_p in range(len(tr_b) + 1):
                                        pa = dep_b if ins_p == 0 else tr_b[ins_p - 1]
                                        pb = dep_b if ins_p == len(tr_b) else tr_b[ins_p]
                                        pos_cands.append((dist[pa][nid] + dist[nid][pb] - dist[pa][pb], tb_i, ins_p))
                                pos_cands.sort(key=lambda x: x[0])
                                for _, tb_i, ins_p in pos_cands[:4]:
                                    tr_b = routes[sb][db][tb_i]
                                    cand_db = routes[sb][db][:tb_i] + [tr_b[:ins_p] + [nid] + tr_b[ins_p:]] + routes[sb][db][tb_i + 1 :]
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
                            o0, o1, tp = env.polish_station(s_mod, stypes[s_mod], routes[s_mod][0], routes[s_mod][1], max_passes=3)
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

        # Move 1: Cross-Station Whole-Trip Transfer (especially powerful in Wind & SABS->DABS!)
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
                            # Try inserting at start (t=0 wind phase) and end of routes[sb][db]
                            slots_to_try = {0, len(routes[sb][db])}
                            if is_wind and len(routes[sb][db]) >= 2:
                                slots_to_try.add(len(routes[sb][db]) // 2)
                            for ins_t in slots_to_try:
                                for cand_trip in (trip_a, list(reversed(trip_a))):
                                    cand_db = routes[sb][db][:ins_t] + [cand_trip] + routes[sb][db][ins_t:]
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
                        o0a, o1a, ta_p = env.polish_station(sa, stypes[sa], routes[sa][0], routes[sa][1], max_passes=2)
                        routes[sa] = [o0a, o1a]
                        st_times[sa] = ta_p
                        o0b, o1b, tb_p = env.polish_station(sb, stypes[sb], routes[sb][0], routes[sb][1], max_passes=2)
                        routes[sb] = [o0b, o1b]
                        st_times[sb] = tb_p
                        improved_any = True
                        moved_tr = True
                        break
                if moved_tr:
                    break

        # Move 2: Inter-Station 1-Node Relocate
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
                                _, oth_tb, _ = env.eval_drone(sb, stypes[sb], 1 - db, routes[sb][1 - db])
                                pos_cands = []
                                for tb_i, tr_b in enumerate(routes[sb][db]):
                                    for ins_p in range(len(tr_b) + 1):
                                        pa = dep_b if ins_p == 0 else tr_b[ins_p - 1]
                                        pb = dep_b if ins_p == len(tr_b) else tr_b[ins_p]
                                        ins_d = dist[pa][nid] + dist[nid][pb] - dist[pa][pb]
                                        if not is_wind and ins_d >= rem_gain - 1e-6:
                                            continue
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
                            o0a, o1a, ta_p = env.polish_station(sa, stypes[sa], routes[sa][0], routes[sa][1], max_passes=2)
                            routes[sa] = [o0a, o1a]
                            st_times[sa] = ta_p
                            o0b, o1b, tb_p = env.polish_station(sb, stypes[sb], routes[sb][0], routes[sb][1], max_passes=2)
                            routes[sb] = [o0b, o1b]
                            st_times[sb] = tb_p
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
                                        if not is_wind:
                                            new_d = (dist[prv_a][nb] + dist[nb][nxt_a]) + (dist[prv_b][na] + dist[na][nxt_b])
                                            if new_d >= old_da + (dist[prv_b][nb] + dist[nb][nxt_b]) - 1e-6:
                                                continue
                                        elif dist[na][nb] > 5000.0:
                                            continue
                                        tr_a[pa_i], tr_b[pb_i] = nb, na
                                        ok_a, ta0, _ = env.eval_drone(sa, stypes[sa], da, routes[sa][da])
                                        ok_b, tb0, _ = env.eval_drone(sb, stypes[sb], db, routes[sb][db])
                                        if ok_a and ok_b:
                                            _, ta_oth, _ = env.eval_drone(sa, stypes[sa], 1 - da, routes[sa][1 - da])
                                            _, tb_oth, _ = env.eval_drone(sb, stypes[sb], 1 - db, routes[sb][1 - db])
                                            if (ta0 + ta_oth + tb0 + tb_oth) < (st_times[sa] + st_times[sb] - 1e-9):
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
# 4. METHOD 2: HYBRID RL-ASSISTED TSALNS (`solve_rl_tsalns_v2`)
# ==============================================================================
def _select_localized_ruin_trips(env: FastEnvV2, cfg, cur_sol, rng: random.Random, mode: int):
    """
    Selects `2..5` whole trips (`6..20` targets) across overlapping/inefficient stations to ruin,
    freeing drone clock capacity at MULTIPLE stations simultaneously so batched RL partial rollouts
    can reassign boundary targets and dissolve stub/headwind loops!
    """
    S = env.n_stations
    dist = env.c.dist
    is_wind = bool(env.wind_dict.get("enabled", False))
    bat_scale = 0.994 if is_wind else 1.0

    # Enumerate all existing trips `(si, di, ti, trip, dur_per_target, cx, cy, is_boundary)`
    all_trips = []
    open_sts = [si for si, k in enumerate(cfg) if k > 0]
    for si in open_sts:
        kind = cfg[si]
        for di in ((0, 1) if kind == 2 else (1,)):
            cap = (1.00 if (kind == 2 and di == 0) else 0.81) * bat_scale
            t_cur = 0.0
            for ti, tr in enumerate(cur_sol["routes"][si][di]):
                if not tr:
                    continue
                ok, t_end, _, _ = env.eval_single_trip(si, tr, t_cur, 1.00 if (kind == 2 and di == 0) else 0.81)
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
                    "key": (si, di, ti),
                    "si": si,
                    "trip": tr,
                    "len": len(tr),
                    "ineff": dur / len(tr),
                    "cx": cx,
                    "cy": cy,
                    "boundary": has_multi,
                })

    if not all_trips:
        return set(), [], copy.deepcopy(cur_sol["routes"])

    chosen_keys = set()
    chosen_targets = []
    target_budget = rng.randint(8, 18) if env.n_targets >= 35 else rng.randint(5, 12)

    if mode == 0:
        # Mode 0: Cross-Station Boundary Corridor Ruin around a multi-covered pivot trip
        b_trips = [x for x in all_trips if x["boundary"]] or all_trips
        pivot = rng.choice(b_trips)
        px, py = pivot["cx"], pivot["cy"]
        ranked = sorted(all_trips, key=lambda x: math.hypot(x["cx"] - px, x["cy"] - py))
        for item in ranked:
            if len(chosen_targets) + item["len"] > target_budget and len(chosen_keys) >= 2:
                break
            chosen_keys.add(item["key"])
            chosen_targets.extend(item["trip"])
    elif mode == 1:
        # Mode 1: Stub-Trip & High-Headwind Inefficiency Ruin + Spatial Neighbor Trip
        ranked_ineff = sorted(all_trips, key=lambda x: (-x["ineff"] + rng.uniform(-0.6, 0.6)))
        seed_tr = ranked_ineff[0]
        chosen_keys.add(seed_tr["key"])
        chosen_targets.extend(seed_tr["trip"])
        # Pull in 1..3 spatially closest trips (preferring different stations if available!)
        near = sorted(
            (x for x in all_trips if x["key"] != seed_tr["key"]),
            key=lambda x: math.hypot(x["cx"] - seed_tr["cx"], x["cy"] - seed_tr["cy"]) - (450.0 if x["si"] != seed_tr["si"] else 0.0),
        )
        for item in near:
            if len(chosen_targets) + item["len"] > target_budget and len(chosen_keys) >= 2:
                break
            chosen_keys.add(item["key"])
            chosen_targets.extend(item["trip"])
    else:
        # Mode 2: Whole-Station + Neighbor Boundary Trip Ruin
        si_pick = rng.choice(open_sts)
        sx, sy = env.c.x[env.station_ids[si_pick]], env.c.y[env.station_ids[si_pick]]
        st_tr = [x for x in all_trips if x["si"] == si_pick]
        rng.shuffle(st_tr)
        for item in st_tr:
            if len(chosen_targets) + item["len"] > target_budget + 4 and len(chosen_keys) >= 2:
                break
            chosen_keys.add(item["key"])
            chosen_targets.extend(item["trip"])
        # Add 1 closest trip from a neighboring open station so boundary targets can cross over!
        oth_tr = [x for x in all_trips if x["si"] != si_pick and x["boundary"]]
        if oth_tr:
            nb_item = min(oth_tr, key=lambda x: math.hypot(x["cx"] - sx, x["cy"] - sy))
            chosen_keys.add(nb_item["key"])
            chosen_targets.extend(nb_item["trip"])

    fixed_routes = [[[], []] for _ in range(S)]
    touched_sts = set()
    for si in open_sts:
        for di in (0, 1):
            for ti, tr in enumerate(cur_sol["routes"][si][di]):
                if (si, di, ti) in chosen_keys:
                    touched_sts.add(si)
                elif tr:
                    fixed_routes[si][di].append(list(tr))

    ruined_indices = [env.tid_to_idx[nid] for nid in chosen_targets]
    return touched_sts, ruined_indices, fixed_routes


def heuristic_wind_build_v2(env: FastEnvV2, types, rng: random.Random, bat_scale: float = 1.0):
    """Capacity-aware (LD-first!) wind-aware greedy route builder for Wind-TSALNS & warm fallback."""
    S = env.n_stations
    assignments = [[] for _ in range(S)]
    for tid in env.target_ids:
        choices = [
            si for si, k in enumerate(types)
            if k > 0 and env.c.dist[env.station_ids[si]][tid] <= (5000.0 if k == 2 else 4000.0)
        ]
        if not choices:
            return None
        # Prefer DABS slightly on equal distance (`2*d/3.55` vs `2*d/2.75`)
        si = min(choices, key=lambda j: env.c.dist[env.station_ids[j]][tid] / (3.55 if types[j] == 2 else 2.75))
        assignments[si].append(tid)

    routes = [[[], []] for _ in range(S)]
    for si, kind in enumerate(types):
        if kind == 0 or not assignments[si]:
            continue
        depot_id = env.station_ids[si]
        pending = sorted(assignments[si], key=lambda tid: -env.c.dist[depot_id][tid])

        # LD-first packing on DABS (only overflow to SD if LD hits duration limit!)
        drone_order = [0, 1] if kind == 2 else [1]
        for di in drone_order:
            if not pending:
                break
            base_cap = env.c.large_bat if (kind == 2 and di == 0) else env.c.small_bat
            cap = base_cap * bat_scale
            max_dur = 600.0 if kind == 2 else 480.0
            t_cur = 0.0
            while pending:
                # If DABS LD and overloaded (>34 targets), leave ~25% for SD at t=0 tailwind!
                if kind == 2 and di == 0 and (t_cur + len(pending) * 15.5 > 565.0) and t_cur > 120.0:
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
                                best_inc = inc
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
                    break
                t_cur += env.leg_minutes(cur, depot_id, t_cur)
                routes[si][di].append(trip)
        if pending:
            return None
    return {"station_types": list(types), "routes": routes}


def solve_rl_tsalns_v2(
    env: FastEnvV2,
    policy: DroneRoutePolicyV2,
    ruin_rounds: int = 16,
    init_pomo_rollouts: int = 16,
    ruin_batch_size: int = 12,
    max_deep_configs: int = 3,
    seed: int = 0,
    liu_ins=None,
    r6_lib_path=None,
    bat_reserve_scale: float = None,
):
    """
    Method 2 (`RL-TSALNS` v2):
      - Stage 1: Exact 3^S Bitmask BnB Station Pool (+ Stage-1 TSALNS trace tail in Calm mode),
        screened by batched `DroneRoutePolicyV2` rollouts.
      - Stage 2: Batched `DroneRoutePolicyV2` full physical route construction + Localized
        Cross-Station Ruin (`Boundary-Overlap`, `Stub/Headwind-Trip`, `Station+Boundary`) +
        Batched `B=12` `DroneRoutePolicyV2` partial physical reconstruction + C `polish_station_routes_v2`
        + `cross_station_refine_v2` + Exact Pool Set-Partitioning (`Trip-SPP` / `DS-SPP` via HiGHS).
      - RL NEVER selects operators; it exclusively constructs physical drone flight trajectories!
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))
    policy.eval()

    is_wind = bool(env.wind_dict.get("enabled", False))
    if bat_reserve_scale is None:
        bat_reserve_scale = 0.994 if is_wind else 1.0

    benv = BatchEnvV2()
    best_sol = None
    best_cost = 1e18
    ts_seed_sols_by_cfg = {}
    priority_cfgs = []

    # 1. If Calm-Air C-native TSALNS (`r6_lib_path`) is provided, run Stage-1 + backbone trajectory
    #    and harvest BOTH the best incumbent AND the LAST 4 converged trace configurations (`trace[-4:]`)!
    has_ts_backbone = (liu_ins is not None and r6_lib_path is not None and not is_wind)
    if has_ts_backbone:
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
        ts_clean = {
            "station_types": list(ts_sol["station_types"]),
            "routes": [[[list(tr) for tr in d if tr] for d in st] for st in ts_sol["routes"]],
        }
        ts_pol = cross_station_refine_v2(env, env.polish_full_solution(ts_clean, max_passes=6), max_rounds=3)
        ok_ts, c_ts, _, _, _ = env.eval_solution(ts_pol)
        if ok_ts and c_ts < best_cost:
            best_cost = c_ts
            best_sol = copy.deepcopy(ts_pol)
            ts_seed_sols_by_cfg[tuple(ts_pol["station_types"])] = copy.deepcopy(ts_pol)
        priority_cfgs.append(list(ts_sol["station_types"]))

        # Fix v1 bug: take `reversed(trace)` (`trace[-4:]` best late-stage converged configs, NOT `trace[:2]`)!
        for tr_entry in reversed(ts_meta.get("trace", [])):
            st_c = list(tr_entry["solution"]["station_types"])
            t_k = tuple(st_c)
            if t_k not in ts_seed_sols_by_cfg:
                sub_clean = {
                    "station_types": st_c,
                    "routes": [[[list(tr) for tr in d if tr] for d in st] for st in tr_entry["solution"]["routes"]],
                }
                ts_seed_sols_by_cfg[t_k] = env.polish_full_solution(sub_clean, max_passes=3)
            if st_c not in priority_cfgs and len(priority_cfgs) < 4:
                priority_cfgs.append(st_c)

    # Combine `priority_cfgs` with Exact 3^S BnB `candidate_station_configs_v2`!
    bnb_cfgs = candidate_station_configs_v2(env, max_configs=12 if not is_wind else 14)
    all_cand_cfgs = []
    for c in priority_cfgs + bnb_cfgs:
        if c not in all_cand_cfgs:
            all_cand_cfgs.append(c)

    # 2. Fast Batched Neural Screening of Station Configs (`B = 8` rollouts + quick polish on best 1)
    screen_ranked = []
    B_scr = 8
    g_scr = [True] + [False] * (B_scr - 1)
    t_scr = torch.tensor([1.0, 0.55, 0.70, 0.85, 1.0, 0.65, 0.90, 1.10], dtype=torch.float32)

    with torch.no_grad():
        for cfg in all_cand_cfgs[: (9 if has_ts_backbone else 14)]:
            t_key = tuple(cfg)
            if best_cost < 1e17 and fixed_station_cost_v2(cfg) + 5.0 * env.n_targets > best_cost + 14.0:
                continue
            enc_s = policy.encode_from_batch_env(env, cfg, benv, bat_reserve_scale=bat_reserve_scale)
            perms_s = policy.make_pomo_station_perms(env.n_stations, B_scr, rng=rng_np)
            _, _, feas_s, costs_s = policy.rollout_batch(
                env, benv, enc_s, B=B_scr, greedy_flags=g_scr, temperatures=t_scr,
                need_grad=False, st_perms_np=perms_s,
            )
            feas_idx = [b for b in range(B_scr) if feas_s[b]]
            best_scr_c = 1e18
            best_scr_sol = ts_seed_sols_by_cfg.get(t_key)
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
                h_s = heuristic_wind_build_v2(env, cfg, rng, bat_scale=bat_reserve_scale)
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
                screen_ranked.append((best_scr_c, cfg, best_scr_sol))

    screen_ranked.sort(key=lambda x: x[0])

    # 3. Deep RL Physical Construction + Localized Cross-Station RL Ruin-Recreate + Exact Pool SPP
    def optimize_single_config_deep(cfg, seed_sol, n_ruin_steps: int):
        sol_pool = []
        cfg_best_s = None
        cfg_best_c = 1e18

        if seed_sol is not None:
            ok_sd, c_sd, _, _, _ = env.eval_solution(seed_sol)
            if ok_sd:
                cfg_best_s = copy.deepcopy(seed_sol)
                cfg_best_c = c_sd
                sol_pool.append(copy.deepcopy(seed_sol))

        if is_wind:
            h_sol = heuristic_wind_build_v2(env, cfg, rng, bat_scale=bat_reserve_scale)
            if h_sol is not None:
                h_pol = env.polish_full_solution(h_sol, max_passes=4)
                ok_h, c_h, _, _, _ = env.eval_solution(h_pol)
                if ok_h:
                    sol_pool.append(h_pol)
                    if c_h < cfg_best_c:
                        cfg_best_c = c_h
                        cfg_best_s = copy.deepcopy(h_pol)

        with torch.no_grad():
            enc = policy.encode_from_batch_env(env, cfg, benv, bat_reserve_scale=bat_reserve_scale)

            # Full Batched POMO RL Rollouts (`init_pomo_rollouts`)
            B0 = min(max(init_pomo_rollouts, 4), 64)
            g0 = [True] + [False] * (B0 - 1)
            t0_arr = torch.tensor(
                [1.0] + [0.60 if i % 3 == 0 else (0.85 if i % 3 == 1 else 1.10) for i in range(1, B0)],
                dtype=torch.float32,
            )
            perms0 = policy.make_pomo_station_perms(env.n_stations, B0, rng=rng_np)
            _, _, feas0, costs0 = policy.rollout_batch(
                env, benv, enc, B=B0, greedy_flags=g0, temperatures=t0_arr,
                need_grad=False, st_perms_np=perms0,
            )
            # Polish top 6 distinct POMO trajectories and harvest all into `sol_pool`!
            feas_b = sorted((b for b in range(B0) if feas0[b]), key=lambda b: costs0[b])
            for rank_i, b in enumerate(feas_b[:6]):
                raw_b = benv.export_rollout_solution(b)
                pol_b = env.polish_full_solution(raw_b, max_passes=(5 if rank_i < 2 else 3))
                ok_p, c_p, _, _, _ = env.eval_solution(pol_b)
                if ok_p:
                    sol_pool.append(pol_b)
                    if c_p < cfg_best_c:
                        cfg_best_c = c_p
                        cfg_best_s = copy.deepcopy(pol_b)

            if cfg_best_s is None:
                return None, 1e18

            cfg_best_s = cross_station_refine_v2(env, cfg_best_s, max_rounds=3)
            _, cfg_best_c, _, _, _ = env.eval_solution(cfg_best_s)
            sol_pool.append(copy.deepcopy(cfg_best_s))

            cur_s = copy.deepcopy(cfg_best_s)
            cur_c = cfg_best_c
            temp_sa = 4.5
            B_ruin = min(max(ruin_batch_size, 4), 32)
            g_ruin = [True] + [False] * (B_ruin - 1)
            t_ruin = torch.tensor(
                [1.0] + [0.65 if i % 2 == 0 else 0.95 for i in range(1, B_ruin)],
                dtype=torch.float32,
            )

            for r_step in range(n_ruin_steps):
                mode = r_step % 3
                touched_sts, ruined_idx, fixed_routes = _select_localized_ruin_trips(env, cfg, cur_s, rng, mode)
                if not ruined_idx:
                    continue

                clocks = [[0.0, 0.0] for _ in range(env.n_stations)]
                for si in range(env.n_stations):
                    if cfg[si] > 0:
                        for di in (0, 1):
                            if fixed_routes[si][di]:
                                _, dt_u, _ = env.eval_drone(si, cfg[si], di, fixed_routes[si][di])
                                clocks[si][di] = dt_u

                perms_r = policy.make_pomo_station_perms(env.n_stations, B_ruin, rng=rng_np)
                _, _, feas_r, costs_r = policy.rollout_batch(
                    env,
                    benv,
                    enc,
                    B=B_ruin,
                    greedy_flags=g_ruin,
                    temperatures=t_ruin,
                    need_grad=False,
                    subset_target_indices=ruined_idx,
                    initial_drone_clocks=clocks,
                    st_perms_np=perms_r,
                )
                valid_r = sorted((b for b in range(B_ruin) if feas_r[b]), key=lambda b: costs_r[b])
                if not valid_r:
                    continue

                # Polish top 2 partial reconstructions and harvest BOTH into the Set-Partitioning pool!
                best_cand_s = None
                best_cand_c = 1e18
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
                    cur_s = best_cand_s
                    cur_c = best_cand_c
                    if best_cand_c < cfg_best_c - 1e-9:
                        cur_s = cross_station_refine_v2(env, cur_s, max_rounds=2)
                        _, cur_c, _, _, _ = env.eval_solution(cur_s)
                        sol_pool.append(copy.deepcopy(cur_s))
                        if cur_c < cfg_best_c:
                            cfg_best_c = cur_c
                            cfg_best_s = copy.deepcopy(cur_s)
                temp_sa *= 0.91

        # 4. Exact Pool Set-Partitioning Intensification (`Trip-SPP` in Calm, `DS-SPP` in Wind)
        if not is_wind:
            cfg_best_s, cfg_best_c = solve_calm_trip_spp(env, cfg, sol_pool, cfg_best_s, cfg_best_c)
        else:
            cfg_best_s, cfg_best_c = solve_wind_drone_spp(env, cfg, sol_pool, cfg_best_s, cfg_best_c)

        cfg_best_s = cross_station_refine_v2(env, cfg_best_s, max_rounds=3)
        _, cfg_best_c, _, _, _ = env.eval_solution(cfg_best_s)
        return cfg_best_s, cfg_best_c

    n_deep = min(max_deep_configs, len(screen_ranked))
    for rank_idx in range(n_deep):
        scr_c, cfg, scr_sol = screen_ranked[rank_idx]
        if rank_idx > 0 and fixed_station_cost_v2(cfg) + 5.0 * env.n_targets >= best_cost:
            continue
        if rank_idx > 0 and scr_c > best_cost + (14.0 if not is_wind else 22.0):
            continue
        r_steps = ruin_rounds if rank_idx == 0 else max(6, (ruin_rounds * 2) // 3)
        s_opt, c_opt = optimize_single_config_deep(cfg, scr_sol, r_steps)
        if s_opt is not None and c_opt < best_cost:
            best_cost = c_opt
            best_sol = copy.deepcopy(s_opt)

    elapsed = time.perf_counter() - t0
    return best_sol, {
        "cost": best_cost,
        "elapsed_seconds": elapsed,
        "configs_screened": len(screen_ranked),
        "configs_deep_refined": n_deep,
        "method": "rl_tsalns_v2",
    }


# ==============================================================================
# 5. BATCHED MULTI-SCALE POMO REINFORCE TRAINER (`train_rl_policy_v2`)
# ==============================================================================
def train_rl_policy_v2(
    wind_aware: bool,
    save_path: Path,
    n_steps: int = 650,
    maps_per_step: int = 3,
    group_rollouts: int = 32,
    lr: float = 1.5e-3,
    d_model: int = 96,
    seed: int = 2026,
):
    """
    Trains `DroneRoutePolicyV2` via Multi-Instance C-Batched POMO REINFORCE:
      - `maps_per_step * group_rollouts` = `3 * 32 = 96` trajectories per optimizer step
        (`62,400+` trajectories across `N = 18..155` and `area_size = 14km..19km`!).
      - Includes `25%` partial-ruin curriculum episodes so the SAME neural policy masters
        both full construction (`Pure-RL`) and non-zero-clock partial reconstruction (`RL-TSALNS`)!
      - Strictly uses synthetic training seeds `[20000, 49999)` and validation seeds `[50000, 50999)`,
        100% disjoint from official Liu instances and `TEST_MANIFEST.json` (`90000+`).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)

    policy = DroneRoutePolicyV2(d_model=d_model, n_heads=4, n_layers=3, wind_aware=wind_aware)
    optimizer = optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    warmup_steps = max(25, n_steps // 15)

    def lr_lambda(step_idx):
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, n_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    benv = BatchEnvV2()
    bat_scale = 0.993 if wind_aware else 1.0

    size_curriculum = (
        [(3, 16), (4, 26), (5, 38), (6, 52), (7, 68), (8, 84), (10, 110)]
        if not wind_aware
        else [(4, 30), (5, 45), (6, 65), (8, 95), (10, 125), (12, 155)]
    )

    # Validation set across BOTH medium and large maps (`seed in [50000, 50999)`)
    val_specs = (
        [(4, 25), (6, 50), (7, 65), (8, 80), (9, 95), (10, 110)]
        if not wind_aware
        else [(6, 65), (8, 110), (8, 120), (10, 140), (10, 150), (12, 165)]
    )
    val_envs = []
    for v_i, (ns_v, nt_v) in enumerate(val_specs):
        v_seed = 50100 + (400 if wind_aware else 0) + v_i
        assert 50000 <= v_seed < 51000
        raw_v = generate_synthetic_instance(ns_v, nt_v, seed=v_seed)
        w_v = make_dynamic_wind_dict(seed=v_seed, area_size=raw_v["area_size"], regime="W_dyn") if wind_aware else make_calm_wind_dict()
        env_v = FastEnvV2(raw_v, w_v)
        cfg_v = candidate_station_configs_v2(env_v, max_configs=4)[0]
        val_envs.append((env_v, cfg_v))

    @torch.no_grad()
    def evaluate_val():
        policy.eval()
        val_costs = []
        B_v = 16
        g_v = [True] + [False] * (B_v - 1)
        t_v = torch.tensor([1.0] + [0.70] * (B_v - 1), dtype=torch.float32)
        for env_v, cfg_v in val_envs:
            enc_v = policy.encode_from_batch_env(env_v, cfg_v, benv, bat_reserve_scale=bat_scale)
            perms_v = policy.make_pomo_station_perms(env_v.n_stations, B_v)
            _, _, feas_v, c_v = policy.rollout_batch(
                env_v, benv, enc_v, B=B_v, greedy_flags=g_v, temperatures=t_v,
                need_grad=False, st_perms_np=perms_v,
            )
            feas_costs = [float(c_v[b]) for b in range(B_v) if feas_v[b]]
            val_costs.append(min(feas_costs) if feas_costs else 9999.0)
        return sum(val_costs) / len(val_costs)

    init_val = evaluate_val()
    best_val = init_val
    best_state = copy.deepcopy(policy.state_dict())
    history = [{"step": 0, "val_pomo16_cost": init_val}]
    print(f"[TrainV2 wind={wind_aware}] Initial POMO-16 val avg cost: {init_val:.3f}", flush=True)

    seed_cursor = 20000 + (14000 if wind_aware else 0)
    t_start = time.perf_counter()

    for step in range(1, n_steps + 1):
        policy.train()
        optimizer.zero_grad()
        # Entropy weight decays smoothly from 0.012 -> 0.001
        ent_coef = 0.012 * (1.0 - 0.90 * (step / n_steps))
        valid_maps = 0
        total_loss = torch.zeros((), dtype=torch.float32)

        # Progressive curriculum bias: early steps favor small/medium, after step 120 sample full range
        max_curr_idx = min(len(size_curriculum), 3 + step // 40)
        for m_i in range(maps_per_step):
            ns, nt = size_curriculum[(step * maps_per_step + m_i) % max_curr_idx]
            tr_seed = seed_cursor
            seed_cursor += 1
            if seed_cursor >= (49990 if wind_aware else 33990):
                seed_cursor = 20000 + (14000 if wind_aware else 0)
            assert 20000 <= tr_seed < 49999

            raw_tr = generate_synthetic_instance(ns, nt, seed=tr_seed)
            w_tr = make_dynamic_wind_dict(seed=tr_seed, area_size=raw_tr["area_size"], regime="W_dyn") if wind_aware else make_calm_wind_dict()
            env_tr = FastEnvV2(raw_tr, w_tr)
            cfgs_tr = candidate_station_configs_v2(env_tr, max_configs=4)
            cfg_tr = cfgs_tr[rng.randrange(len(cfgs_tr))]

            # 25% of training instances after step 60 train on partial-ruin states (non-zero clocks + subset targets!)
            subset_idx = None
            init_clocks = None
            if step > 60 and m_i == maps_per_step - 1 and nt >= 30 and rng.random() < 0.75:
                k_sub = rng.randint(max(8, nt // 5), max(12, nt // 2))
                subset_idx = sorted(rng.sample(range(nt), k_sub))
                fixed_frac = 1.0 - (k_sub / float(nt))
                init_clocks = [[0.0, 0.0] for _ in range(ns)]
                for si, k_st in enumerate(cfg_tr):
                    if k_st == 2:
                        init_clocks[si][0] = rng.uniform(60.0, 260.0) * fixed_frac
                        init_clocks[si][1] = 0.0 if rng.random() < 0.7 else rng.uniform(20.0, 90.0) * fixed_frac
                    elif k_st == 1:
                        init_clocks[si][1] = rng.uniform(50.0, 210.0) * fixed_frac

            enc_tr = policy.encode_from_batch_env(env_tr, cfg_tr, benv, bat_reserve_scale=bat_scale)
            perms_tr = policy.make_pomo_station_perms(ns, group_rollouts, rng=rng_np)
            lp_b, ent_b, feas_b, costs_b = policy.rollout_batch(
                env_tr,
                benv,
                enc_tr,
                B=group_rollouts,
                greedy_flags=False,
                temperatures=1.0,
                need_grad=True,
                subset_target_indices=subset_idx,
                initial_drone_clocks=init_clocks,
                st_perms_np=perms_tr,
            )

            feas_mask = feas_b.astype(bool)
            if feas_mask.sum() >= 3:
                f_idx = np.where(feas_mask)[0]
                c_f = costs_b[f_idx]
                mean_c = c_f.mean()
                std_c = c_f.std()
                if std_c > 1e-6:
                    # Asymmetric best-anchored POMO advantage: extra weight on beating group minimum!
                    adv_np = -(c_f - mean_c) / (std_c + 1e-5)
                    best_bonus = (c_f <= c_f.min() + 1e-6).astype(np.float32) * 0.35
                    adv_t = torch.tensor(adv_np + best_bonus, dtype=torch.float32)
                    f_idx_t = torch.tensor(f_idx, dtype=torch.int64)
                    map_loss = -(lp_b[f_idx_t] * adv_t).mean() - ent_coef * ent_b[f_idx_t].mean()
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
            history.append({"step": step, "val_pomo16_cost": val_c, "elapsed_s": elapsed_s})
            marker = ""
            if val_c < best_val:
                best_val = val_c
                best_state = copy.deepcopy(policy.state_dict())
                marker = " *BEST*"
            print(
                f"[TrainV2 wind={wind_aware}] step {step:4d}/{n_steps} | val_pomo16={val_c:.3f} (best={best_val:.3f}) | lr={scheduler.get_last_lr()[0]:.5f} | {elapsed_s:.1f}s{marker}",
                flush=True,
            )

    policy.load_state_dict(best_state)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "v2",
            "wind_aware": wind_aware,
            "d_model": d_model,
            "n_heads": 4,
            "n_layers": 3,
            "state_dict": best_state,
            "init_val_cost": init_val,
            "best_val_cost": best_val,
            "history": history,
        },
        save_path,
    )
    return policy, history
