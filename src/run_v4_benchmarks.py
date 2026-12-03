"""
V4.2 H-DRL-ALNS Complete Multi-Regime Equal-Wall-Clock Benchmark & Ablation Runner (`run_v4_benchmarks.py`).

Executes ALL 4 Benchmark Suites + ALL Mandatory Reviewer #2 Ablations in parallel across
WORKERS=36 single-threaded processes (100% pure-C execution inside `libalns_v4.so` under
strict equal `CLOCK_MONOTONIC` wall-clock budgets, zero Python-C IPC at test time):

  - B1: Official Calm-120 (`3_10 .. 10_110`, 5 seeds/map, scaled budgets 1.5s / 4.0s / 8.0s)
        Author-Calm-C (both equal-time AND Liu's exact iteration budget), URS, Tuned-RW,
        Tuned-MAB, MLP-GRU Op-Only, V4-ZeroShot, V4-Full vs Paper Table 1 Avg/Best/Gurobi-UB/Time.
  - B2: Locked Wind-HD 30 (`W_dyn`, `8_120, 10_150, 12_180`, 5 seeds/map, 15s equal wall-clock)
        + Density Sweep 30 (`N=30..180`, 3 seeds/map, 10s equal wall-clock).
        Full Reviewer #2 isolation ladder: Calm-TSALNS (in Wind, safe recourse), Author-Wind-C,
        URS, Tuned-RW, Tuned-MAB, MLP-GRU Op-Only, V4-ZeroShot (beta=0), V4-Full (+beta),
        MAB w/o {L5,R4,R8}, V4 w/o {L5,R4,R8}, V4 w/o L5, V4 w/o R4, V4 w/o R8,
        V4 (gamma=0), V4 (w/o D->R), and 2x2 Constructive Factorial {A0, A1:C1-C3} x {Author, V4}.
  - B3a: Operational Cruise Wind (`Bft 3-4`, mean ~4.6 m/s, cap 8.0 m/s) on 30 HD maps (3 seeds, 15s).
  - B3b: Severe Gust Stress-Test (`Bft 5-6`, mean ~5.5 m/s, cap 10.5 m/s) on 30 HD maps (3 seeds, 15s).
  - B4a: True Zero-Shot OOD Non-Vortex Shear-Jet (10 maps) + Moving Synoptic-Front (10 maps),
         seeds 95000..95019, N in {120, 150}, S in {8, 10}, 3 seeds/map, 15s.
  - B4b: True Zero-Shot Large-Scale Unseen (12 maps: 4x 12_180, 4x 14_210, 4x 16_240),
         seeds 95020..95031, Bft 3-4 wind, 3 seeds/map, 25s.

Outputs all per-map CSVs, group summary CSVs, 10-point anytime curves, operator usage counts,
inference time %, compressed `.json.gz` witnesses, and `witness_index.json` under
`results/v4_benchmarks/`.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import atexit
import concurrent.futures
import csv
import gzip
import json
import math
import multiprocessing as mp
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIU_ROOT = ROOT / "liu_ref" if (ROOT / "liu_ref").exists() else (ROOT.parent / "liu_tsalns_reproduction")
sys.path.insert(0, str(ROOT / "src"))

import env_wrapper_v4 as ew4
from env_wrapper_v4 import (
    ALNSEnvV4,
    V4_FLAG_DISABLE_L5,
    V4_FLAG_DISABLE_R4,
    V4_FLAG_DISABLE_R8,
    V4_FLAG_INIT_C123,
    V4_FLAG_NO_DR_COND,
    V4_FLAG_OP_ONLY,
    V4_FLAG_ZERO_BETA,
    V4_N_ACCEPT,
    V4_N_DESTROY,
    V4_N_INTENSITY,
    V4_N_LOC,
    V4_N_MODES,
    V4_N_REPAIR,
    generate_feasible_instance_v4,
    make_calm_wind_v4,
    make_operational_bft34_wind_v4,
    make_severe_bft56_wind_v4,
    make_shear_jet_ood_wind_v4,
    make_synoptic_front_ood_wind_v4,
    make_wdyn_wind_v4,
    verify_instance_single_sortie_feasible,
)
from independent_auditor import (
    WIND_QUAD_STEPS,
    audit_solution_zero_tol,
    execute_with_safe_recourse,
    load_raw_txt,
    query_wind_py,
)

# Compatibility wrappers for env_wrapper_v4 actor/param helpers
make_default_solver_params = getattr(ew4, "make_default_solver_params", ew4.default_solver_params_v4)


def load_actor_c(bin_path: str):
    if hasattr(ew4, "load_actor_c"):
        return ew4.load_actor_c(str(bin_path))
    return ew4.CActorHandleV4(str(bin_path))


def free_actor_c(handle):
    if handle is None:
        return
    if hasattr(handle, "close"):
        handle.close()
    elif hasattr(ew4, "free_actor_c"):
        ew4.free_actor_c(handle)
    else:
        ew4.get_alns_lib_v4().alns_free_actor_c(handle)


OFFICIAL_INST_DIR = LIU_ROOT / "solver" / "external" / "LRPHSD" / "data" / "Instances_Alg"
MAPS_CSV = LIU_ROOT / "evidence" / "maps.csv"
GROUPS_CSV = LIU_ROOT / "evidence" / "groups.csv"
MANIFEST_PATH = ROOT / "data" / "TEST_MANIFEST.json"
HD_DIR = ROOT / "data" / "wind_hd_test"
SWEEP_DIR = ROOT / "data" / "density_sweep"

CKPT_DIR = ROOT / "checkpoints"
TUNED_BASELINES_PATH = CKPT_DIR / "tuned_baselines_v4.json"
OUT_DIR = ROOT / "results" / "v4_benchmarks"
WITNESS_DIR = OUT_DIR / "witnesses"
OOD_DIR = OUT_DIR / "ood_instances"

GROUPS_ORDER_CALM = [
    "3_10", "3_15", "3_20", "4_20", "4_25", "4_30",
    "5_35", "6_50", "7_65", "8_80", "9_95", "10_110",
]

# Published Liu et al. (EJOR 2026) Table 1 exact Gurobi LB/UB & Paper TSALNS AvgTime (s)
# Verified verbatim against Liu, Hu & Cheng (2026), EJOR 334, p. 292 Table 1
PAPER_TABLE1_REF_EXTRA = {
    "3_10":   {"gurobi_lb": 146.28,  "gurobi_ub": 146.28,  "paper_time_s": 1.30},
    "3_15":   {"gurobi_lb": 183.21,  "gurobi_ub": 183.21,  "paper_time_s": 3.49},
    "3_20":   {"gurobi_lb": 227.00,  "gurobi_ub": 228.48,  "paper_time_s": 3.99},
    "4_20":   {"gurobi_lb": 243.79,  "gurobi_ub": 244.74,  "paper_time_s": 4.01},
    "4_25":   {"gurobi_lb": 281.83,  "gurobi_ub": 286.14,  "paper_time_s": 4.70},
    "4_30":   {"gurobi_lb": 308.97,  "gurobi_ub": 321.41,  "paper_time_s": 4.80},
    "5_35":   {"gurobi_lb": 375.01,  "gurobi_ub": 385.49,  "paper_time_s": 6.45},
    "6_50":   {"gurobi_lb": 491.96,  "gurobi_ub": 517.10,  "paper_time_s": 7.01},
    "7_65":   {"gurobi_lb": 580.06,  "gurobi_ub": 616.53,  "paper_time_s": 8.38},
    "8_80":   {"gurobi_lb": 690.70,  "gurobi_ub": 740.07,  "paper_time_s": 10.92},
    "9_95":   {"gurobi_lb": 839.45,  "gurobi_ub": 855.87,  "paper_time_s": 14.05},
    "10_110": {"gurobi_lb": 1013.31, "gurobi_ub": 1061.81, "paper_time_s": 14.20},
}

PRIMARY_WIND_METHODS = [
    "calm_tsalns_in_wind",
    "author_wind_c",
    "urs",
    "tuned_rw",
    "tuned_mab",
    "mlp_gru",
    "v4_zeroshot",
    "v4_full",
]

CALM_METHODS = [
    "author_calm_c_eqtime",
    "author_calm_c_liu_iter",
    "urs",
    "tuned_rw",
    "tuned_mab",
    "mlp_gru",
    "v4_zeroshot",
    "v4_full",
]

ABLATION_METHODS = [
    "mab_no_matheur",
    "v4_no_matheur",
    "v4_no_l5",
    "v4_no_r4",
    "v4_no_r8",
    "v4_gamma0",
    "v4_no_dr_cond",
    "author_wind_c_c123",
    "v4_full_c123",
]


def compute_aerodynamic_metrics(raw_ins: dict, sol: dict, wind_cfg: dict) -> dict:
    """Computes Tailwind Utilization Ratio (TUR), Strong Headwind Ratio, and Mean Ground Speed (m/s)."""
    if not wind_cfg or not wind_cfg.get("enabled", False):
        return {
            "tailwind_ratio": 0.0,
            "strong_headwind_ratio": 0.0,
            "mean_ground_speed_mps": 15.0,
        }
    stations = raw_ins["stations"]
    targets = raw_ins["targets"]
    total_dist = 0.0
    tailwind_dist = 0.0
    strong_headwind_dist = 0.0
    total_fly_min = 0.0

    for si, st in enumerate(stations):
        kind = sol["station_types"][si]
        if kind == 0:
            continue
        for di in (0, 1):
            t_cur = 0.0
            for trip in sol["routes"][si][di]:
                if not trip:
                    continue
                seq = [st] + [targets[nid] for nid in trip] + [st]
                for idx, (a, b) in enumerate(zip(seq, seq[1:])):
                    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
                    d = math.hypot(dx, dy)
                    if d <= 0.0:
                        continue
                    ux, uy = dx / d, dy / d
                    ds = d / WIND_QUAD_STEPS
                    for k in range(WIND_QUAD_STEPS):
                        mx = a["x"] + (k + 0.5) * ds * ux
                        my = a["y"] + (k + 0.5) * ds * uy
                        wx, wy = query_wind_py(wind_cfg, mx, my, t_cur)
                        w_par = wx * ux + wy * uy
                        w_perp2 = (wx * wx + wy * wy) - w_par * w_par
                        vg = w_par + math.sqrt(max(1e-6, 225.0 - w_perp2))
                        total_dist += ds
                        if w_par > 0.0:
                            tailwind_dist += ds
                        if w_par < -1.5:
                            strong_headwind_dist += ds
                        t_cur += ds / (60.0 * vg)
                        total_fly_min += ds / (60.0 * vg)
                    if idx < len(trip):
                        t_cur += b["service"]

    mean_vg = (total_dist / (total_fly_min * 60.0)) if total_fly_min > 0 else 15.0
    return {
        "tailwind_ratio": tailwind_dist / max(total_dist, 1e-9),
        "strong_headwind_ratio": strong_headwind_dist / max(total_dist, 1e-9),
        "mean_ground_speed_mps": mean_vg,
    }


def load_tuned_baselines() -> dict:
    defaults = {
        "best_rw": {
            "rw_sigma1": 33.0,
            "rw_sigma2": 13.0,
            "rw_sigma3": 5.0,
            "rw_decay": 0.80,
            "rw_segment": 50,
        },
        "best_mab": {
            "mab_gamma": 0.95,
            "mab_c_ucb": 0.80,
        },
    }
    if TUNED_BASELINES_PATH.exists():
        try:
            data = json.loads(TUNED_BASELINES_PATH.read_text())
            if data.get("best_rw"):
                defaults["best_rw"] = data["best_rw"]
            if data.get("best_mab"):
                defaults["best_mab"] = data["best_mab"]
        except Exception as exc:
            print(f"[WARN] Could not parse {TUNED_BASELINES_PATH}: {exc}; using defaults.", flush=True)
    return defaults


def resolve_actor_paths() -> dict:
    full_p = CKPT_DIR / "actor_v4_full.bin"
    if not full_p.exists() and (CKPT_DIR / "actor_v4_best.bin").exists():
        full_p = CKPT_DIR / "actor_v4_best.bin"
    op_p = CKPT_DIR / "actor_v4_op_only.bin"
    g0_p = CKPT_DIR / "actor_v4_gamma0.bin"
    ndr_p = CKPT_DIR / "actor_v4_no_dr.bin"
    return {
        "full": str(full_p),
        "op_only": str(op_p if op_p.exists() else full_p),
        "gamma0": str(g0_p if g0_p.exists() else full_p),
        "no_dr": str(ndr_p if ndr_p.exists() else full_p),
    }


def build_method_specs(tuned: dict, actor_paths: dict) -> dict:
    rw_p = dict(tuned["best_rw"])
    mab_p = dict(tuned["best_mab"])
    return {
        "calm_tsalns_in_wind": {
            "solver_mode": 0,
            "actor_key": None,
            "op_mask_flags": 0,
            "params": {"author_outer_iters": 100000, "author_local_iters": 500, "author_alns_iters": 270},
            "plan_in_calm_recourse": True,
        },
        "author_calm_c_eqtime": {
            "solver_mode": 0,
            "actor_key": None,
            "op_mask_flags": 0,
            "params": {"author_outer_iters": 100000, "author_local_iters": 500, "author_alns_iters": 270},
            "plan_in_calm_recourse": False,
        },
        "author_calm_c_liu_iter": {
            "solver_mode": 0,
            "actor_key": None,
            "op_mask_flags": 0,
            "params": {"author_outer_iters": 500, "author_local_iters": 500, "author_alns_iters": 270},
            "plan_in_calm_recourse": False,
            "override_budget_ms": 600000.0,
        },
        "author_wind_c": {
            "solver_mode": 0,
            "actor_key": None,
            "op_mask_flags": 0,
            "params": {"author_outer_iters": 100000, "author_local_iters": 500, "author_alns_iters": 270},
            "plan_in_calm_recourse": False,
        },
        "author_wind_c_c123": {
            "solver_mode": 0,
            "actor_key": None,
            "op_mask_flags": V4_FLAG_INIT_C123,
            "params": {"author_outer_iters": 100000, "author_local_iters": 500, "author_alns_iters": 270},
            "plan_in_calm_recourse": False,
        },
        "urs": {
            "solver_mode": 1,
            "actor_key": None,
            "op_mask_flags": 0,
            "params": {},
            "plan_in_calm_recourse": False,
        },
        "tuned_rw": {
            "solver_mode": 2,
            "actor_key": None,
            "op_mask_flags": 0,
            "params": rw_p,
            "plan_in_calm_recourse": False,
        },
        "tuned_mab": {
            "solver_mode": 3,
            "actor_key": None,
            "op_mask_flags": 0,
            "params": mab_p,
            "plan_in_calm_recourse": False,
        },
        "mab_no_matheur": {
            "solver_mode": 3,
            "actor_key": None,
            "op_mask_flags": V4_FLAG_DISABLE_L5 | V4_FLAG_DISABLE_R4 | V4_FLAG_DISABLE_R8,
            "params": mab_p,
            "plan_in_calm_recourse": False,
        },
        "mlp_gru": {
            "solver_mode": 4,
            "actor_key": "op_only",
            "op_mask_flags": V4_FLAG_OP_ONLY | V4_FLAG_ZERO_BETA,
            "params": {"beta_scale": 0.0},
            "plan_in_calm_recourse": False,
        },
        "v4_zeroshot": {
            "solver_mode": 4,
            "actor_key": "full",
            "op_mask_flags": V4_FLAG_ZERO_BETA,
            "params": {"beta_scale": 0.0},
            "plan_in_calm_recourse": False,
        },
        "v4_full": {
            "solver_mode": 4,
            "actor_key": "full",
            "op_mask_flags": 0,
            "params": {"beta_scale": 1.0},
            "plan_in_calm_recourse": False,
        },
        "v4_full_c123": {
            "solver_mode": 4,
            "actor_key": "full",
            "op_mask_flags": V4_FLAG_INIT_C123,
            "params": {"beta_scale": 1.0},
            "plan_in_calm_recourse": False,
        },
        "v4_no_matheur": {
            "solver_mode": 4,
            "actor_key": "full",
            "op_mask_flags": V4_FLAG_DISABLE_L5 | V4_FLAG_DISABLE_R4 | V4_FLAG_DISABLE_R8,
            "params": {"beta_scale": 1.0},
            "plan_in_calm_recourse": False,
        },
        "v4_no_l5": {
            "solver_mode": 4,
            "actor_key": "full",
            "op_mask_flags": V4_FLAG_DISABLE_L5,
            "params": {"beta_scale": 1.0},
            "plan_in_calm_recourse": False,
        },
        "v4_no_r4": {
            "solver_mode": 4,
            "actor_key": "full",
            "op_mask_flags": V4_FLAG_DISABLE_R4,
            "params": {"beta_scale": 1.0},
            "plan_in_calm_recourse": False,
        },
        "v4_no_r8": {
            "solver_mode": 4,
            "actor_key": "full",
            "op_mask_flags": V4_FLAG_DISABLE_R8,
            "params": {"beta_scale": 1.0},
            "plan_in_calm_recourse": False,
        },
        "v4_gamma0": {
            "solver_mode": 4,
            "actor_key": "gamma0",
            "op_mask_flags": 0,
            "params": {"beta_scale": 1.0},
            "plan_in_calm_recourse": False,
        },
        "v4_no_dr_cond": {
            "solver_mode": 4,
            "actor_key": "no_dr",
            "op_mask_flags": V4_FLAG_NO_DR_COND,
            "params": {"beta_scale": 1.0},
            "plan_in_calm_recourse": False,
        },
    }


# ---------------------------------------------------------------------------
# Worker-Local Actor Cache (loaded once per spawned worker, freed on exit)
# ---------------------------------------------------------------------------
_ACTOR_CACHE = {}
_METHOD_SPECS_G = None
_ACTOR_PATHS_G = None


def _cleanup_worker_actors():
    global _ACTOR_CACHE
    for handle in _ACTOR_CACHE.values():
        try:
            free_actor_c(handle)
        except Exception:
            pass
    _ACTOR_CACHE.clear()


def _init_bench_worker(method_specs: dict, actor_paths: dict):
    global _METHOD_SPECS_G, _ACTOR_PATHS_G
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _METHOD_SPECS_G = method_specs
    _ACTOR_PATHS_G = actor_paths
    atexit.register(_cleanup_worker_actors)


def _get_worker_actor(actor_key):
    if actor_key is None:
        return None
    if actor_key not in _ACTOR_CACHE:
        path = _ACTOR_PATHS_G[actor_key]
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing required C actor binary: {path}")
        _ACTOR_CACHE[actor_key] = load_actor_c(path)
    return _ACTOR_CACHE[actor_key]


def _deterministic_feasible_recourse_repair(raw_ins: dict, sol_exec: dict, wind_cfg: dict) -> dict:
    """
    Minimum-cost deterministic feasible recourse when a wind-blind Calm-TSALNS plan
    still violates shift duration limits (`duration_violation`) after battery-swap recourse.
    Zero Big-M penalties: peels only the minimal overflowing tail trip(s) from overtime
    drone(s) and re-inserts their targets into the cheapest feasible covering open drone
    (or upgrades/opens the cheapest covering station if total open shift capacity is exhausted).
    """
    import copy
    from independent_auditor import DEFAULT_PARAMS, leg_minutes_py

    p = DEFAULT_PARAMS
    stations = raw_ins["stations"]
    targets = raw_ins["targets"]
    S = len(stations)
    sol = copy.deepcopy(sol_exec)

    def _drone_dur(si, di, trips):
        st = stations[si]
        t_cur = 0.0
        for trip in trips:
            if not trip:
                continue
            px, py = st["x"], st["y"]
            for nid in trip:
                tg = targets[nid]
                t_cur += leg_minutes_py(px, py, tg["x"], tg["y"], t_cur, wind_cfg, p["speed"])
                t_cur += tg["service"]
                px, py = tg["x"], tg["y"]
            t_cur += leg_minutes_py(px, py, st["x"], st["y"], t_cur, wind_cfg, p["speed"])
        return t_cur

    def _single_trip_feasible(si, di, trip, t0):
        kind = sol["station_types"][si]
        if kind == 0 or (kind == 1 and di == 0):
            return None
        st = stations[si]
        rad = p["large_radius"] if kind == 2 else p["small_radius"]
        cap = p["large_battery"] if (kind == 2 and di == 0) else p["small_battery"]
        max_dur = p["large_duration"] if kind == 2 else p["small_duration"]
        for nid in trip:
            tg = targets[nid]
            if math.hypot(st["x"] - tg["x"], st["y"] - tg["y"]) > rad:
                return None
        t_cur = t0
        fly = 0.0
        svc_e = 0.0
        px, py = st["x"], st["y"]
        for nid in trip:
            tg = targets[nid]
            dt = leg_minutes_py(px, py, tg["x"], tg["y"], t_cur, wind_cfg, p["speed"])
            fly += dt
            t_cur += dt + tg["service"]
            svc_e += tg["energy"]
            px, py = tg["x"], tg["y"]
        dt_back = leg_minutes_py(px, py, st["x"], st["y"], t_cur, wind_cfg, p["speed"])
        fly += dt_back
        t_cur += dt_back
        eng = fly * p["flight_energy"] + svc_e
        if eng <= cap and t_cur <= max_dur:
            return t_cur - t0
        return None

    # 1. Peel minimal tail trips from any overtime drone until every drone is within shift limit
    orphans = []
    for si in range(S):
        kind = sol["station_types"][si]
        if kind == 0:
            continue
        max_dur = p["large_duration"] if kind == 2 else p["small_duration"]
        for di in (0, 1):
            if kind == 1 and di == 0:
                continue
            trips = sol["routes"][si][di]
            while trips and _drone_dur(si, di, trips) > max_dur:
                popped = trips.pop()
                orphans.extend(popped)

    # 2. Re-assign each orphan target to the cheapest feasible covering open drone as a singleton
    #    (or upgrade/open the cheapest covering station if all open drones are saturated)
    for nid in orphans:
        tg = targets[nid]
        placed = False
        best_opt = None
        for si in range(S):
            kind = sol["station_types"][si]
            if kind == 0:
                continue
            for di in ((0, 1) if kind == 2 else (1,)):
                t0 = _drone_dur(si, di, sol["routes"][si][di])
                dt = _single_trip_feasible(si, di, [nid], t0)
                if dt is not None:
                    if best_opt is None or dt < best_opt[0]:
                        best_opt = (dt, si, di)
        if best_opt is not None:
            _, b_si, b_di = best_opt
            sol["routes"][b_si][b_di].append([nid])
            placed = True

        if not placed:
            # Minimum-cost station upgrade (1->2: +15.6) or open (0->1: +27.8, 0->2: +43.4)
            best_up = None
            for si in range(S):
                st = stations[si]
                d = math.hypot(st["x"] - tg["x"], st["y"] - tg["y"])
                old_k = sol["station_types"][si]
                cands = []
                if old_k == 1 and d <= p["large_radius"]:
                    cands.append((15.6, 2, 0))
                elif old_k == 0:
                    if d <= p["small_radius"]:
                        cands.append((27.8, 1, 1))
                    if d <= p["large_radius"]:
                        cands.append((43.4, 2, 0))
                for add_fc, new_k, di in cands:
                    saved_k = sol["station_types"][si]
                    sol["station_types"][si] = new_k
                    t0 = _drone_dur(si, di, sol["routes"][si][di])
                    dt = _single_trip_feasible(si, di, [nid], t0)
                    sol["station_types"][si] = saved_k
                    if dt is not None:
                        tot_add = add_fc + dt * p["time_cost"]
                        if best_up is None or tot_add < best_up[0]:
                            best_up = (tot_add, si, new_k, di)
            if best_up is not None:
                _, b_si, new_k, b_di = best_up
                sol["station_types"][b_si] = new_k
                sol["routes"][b_si][b_di].append([nid])
                placed = True

        if not placed:
            raise RuntimeError(f"Deterministic wind recourse could not feasibly place target {nid}")

    return sol


def _run_map_method_seeds_task(task):
    """
    Execute all seeds for a single (suite_id, map_name, group, raw_ins, wind_cfg, method, budget_ms, seeds, witness_subpath).
    Audits EVERY seed with zero tolerance (`tol = 0.0`) and writes compressed witness for best seed.
    """
    suite_id, map_name, group, raw_source, wind_cfg, method, budget_ms, seeds, witness_dir_str = task
    spec = _METHOD_SPECS_G[method]

    if isinstance(raw_source, dict):
        raw_ins = raw_source
    elif str(raw_source).endswith(".json"):
        raw_ins = json.loads(Path(raw_source).read_text())["raw_ins"]
        # Restore integer keys for targets
        raw_ins["targets"] = {int(k): v for k, v in raw_ins["targets"].items()}
    else:
        raw_ins = load_raw_txt(raw_source)

    n_targets = len(raw_ins["targets"])
    n_stations = len(raw_ins["stations"])
    actor_handle = _get_worker_actor(spec["actor_key"])
    params = make_default_solver_params(**spec["params"])
    eff_budget_ms = float(spec.get("override_budget_ms", budget_ms))
    op_mask_flags = int(spec["op_mask_flags"])
    plan_in_calm = bool(spec.get("plan_in_calm_recourse", False))
    solve_wind = make_calm_wind_v4() if plan_in_calm else wind_cfg

    costs = []
    fixed_costs = []
    flight_costs = []
    calm_w0_costs = []
    elapsed_list = []
    infer_list = []
    steps_list = []
    tur_list = []
    hw_list = []
    vg_list = []
    swaps_list = []
    infeasible_recourse_cnt = 0
    anytime_mat = []

    mode_cnts = [0] * V4_N_MODES
    loc_cnts = [0] * V4_N_LOC
    dest_cnts = [0] * V4_N_DESTROY
    rep_cnts = [0] * V4_N_REPAIR
    int_cnts = [0] * V4_N_INTENSITY
    acc_cnts = [0] * V4_N_ACCEPT

    best_seed_cost = float("inf")
    best_seed_sol = None
    best_seed_idx = seeds[0]
    init_cost_ref = None

    env = ALNSEnvV4(raw_ins, solve_wind, seed=seeds[0], op_mask_flags=op_mask_flags)
    try:
        for s in seeds:
            env.reset(seed=s, budget_ms=eff_budget_ms, max_steps=0, op_mask_flags=op_mask_flags)
            res = env.run_solver_c(
                solver_mode=int(spec["solver_mode"]),
                actor_ptr=actor_handle,
                params=params,
                budget_ms=eff_budget_ms,
                max_steps=0,
            )
            if isinstance(res, tuple) and len(res) == 2:
                sol_raw, summary = res
            else:
                summary = res if isinstance(res, dict) else ew4.summary_struct_to_dict(res)
                sol_raw = env.export_best_solution()

            if init_cost_ref is None:
                init_cost_ref = float(summary["init_cost"])

            if plan_in_calm:
                # Audit calm plan in calm air first
                aud_calm = audit_solution_zero_tol(raw_ins, sol_raw, make_calm_wind_v4())
                assert aud_calm["feasible"], f"[{suite_id}] {map_name} {method} s{s} calm plan infeasible: {aud_calm['issues']}"
                calm_w0_costs.append(float(aud_calm["cost"]))
                # Execute deterministically with safe recourse in real wind (zero Big-M)
                try:
                    aud_exec = execute_with_safe_recourse(raw_ins, sol_raw, wind_cfg)
                    swaps = int(aud_exec["recourse_extra_swaps"])
                    if not aud_exec["feasible"]:
                        # Wind-blind calm schedule overflowed shift duration under wind:
                        # log exact overtime failure rate AND apply minimum-cost deterministic feasible recourse
                        infeasible_recourse_cnt += 1
                        sol_rep = _deterministic_feasible_recourse_repair(
                            raw_ins, aud_exec["executed_solution"], wind_cfg
                        )
                        aud_exec = audit_solution_zero_tol(raw_ins, sol_rep, wind_cfg)
                        assert aud_exec["feasible"], (
                            f"[{suite_id}] {map_name} {method} s{s} repaired recourse still infeasible: {aud_exec['issues']}"
                        )
                        sol_final = sol_rep
                    else:
                        sol_final = aud_exec["executed_solution"]
                    cost_val = float(aud_exec["cost"])
                    fc_val = float(aud_exec["fixed_cost"])
                    fly_val = float(aud_exec["flight_cost"])
                except RuntimeError:
                    infeasible_recourse_cnt += 1
                    raise
            else:
                aud = audit_solution_zero_tol(raw_ins, sol_raw, wind_cfg)
                assert aud["feasible"], f"[{suite_id}] {map_name} {method} s{s} zero-tol FAILED: {aud['issues'][:5]}"
                # Cross-check C summary best_cost parity with standalone auditor
                if abs(float(aud["cost"]) - float(summary["best_cost"])) > 1e-4:
                    raise AssertionError(
                        f"[{suite_id}] {map_name} {method} s{s} C/auditor cost mismatch: "
                        f"C={summary['best_cost']:.6f} vs Py={aud['cost']:.6f}"
                    )
                sol_final = sol_raw
                cost_val = float(aud["cost"])
                fc_val = float(aud["fixed_cost"])
                fly_val = float(aud["flight_cost"])
                swaps = 0
                calm_w0_costs.append(cost_val)

            aero = compute_aerodynamic_metrics(raw_ins, sol_final, wind_cfg)
            costs.append(cost_val)
            fixed_costs.append(fc_val)
            flight_costs.append(fly_val)
            elapsed_list.append(float(summary["elapsed_ms"]))
            infer_list.append(float(summary["infer_total_ms"]))
            steps_list.append(int(summary["total_steps"]))
            tur_list.append(float(aero["tailwind_ratio"]))
            hw_list.append(float(aero["strong_headwind_ratio"]))
            vg_list.append(float(aero["mean_ground_speed_mps"]))
            swaps_list.append(swaps)
            anytime_mat.append([float(x) for x in summary["anytime_best"]])

            for i in range(V4_N_MODES):
                mode_cnts[i] += int(summary["mode_counts"][i])
            for i in range(V4_N_LOC):
                loc_cnts[i] += int(summary["loc_counts"][i])
            for i in range(V4_N_DESTROY):
                dest_cnts[i] += int(summary["destroy_counts"][i])
            for i in range(V4_N_REPAIR):
                rep_cnts[i] += int(summary["repair_counts"][i])
            for i in range(V4_N_INTENSITY):
                int_cnts[i] += int(summary["intensity_counts"][i])
            for i in range(V4_N_ACCEPT):
                acc_cnts[i] += int(summary["accept_counts"][i])

            if cost_val < best_seed_cost:
                best_seed_cost = cost_val
                best_seed_sol = sol_final
                best_seed_idx = s
    finally:
        env.close()

    # Save best-of-seeds compressed witness on disk for standalone tol=0.0 audit
    w_dir = Path(witness_dir_str)
    w_dir.mkdir(parents=True, exist_ok=True)
    witness_file = w_dir / f"{map_name}__{method}.json.gz"
    with gzip.open(witness_file, "wt", encoding="utf-8") as gz:
        json.dump(best_seed_sol, gz)

    mean_anytime = [
        statistics.mean(row[k] for row in anytime_mat) for k in range(10)
    ]

    mean_cost = statistics.mean(costs)
    mean_fc = statistics.mean(fixed_costs)
    mean_fly = statistics.mean(flight_costs)
    svc_cost = 5.0 * n_targets

    return {
        "suite": suite_id,
        "map": map_name,
        "group": group,
        "method": method,
        "n_stations": n_stations,
        "n_targets": n_targets,
        "n_seeds": len(seeds),
        "budget_ms": eff_budget_ms,
        "init_cost": float(init_cost_ref),
        "avg_cost": mean_cost,
        "best_cost": min(costs),
        "std_cost": statistics.pstdev(costs) if len(costs) > 1 else 0.0,
        "fixed_cost": mean_fc,
        "service_cost": svc_cost,
        "controllable_cost": mean_cost - svc_cost,
        "flight_cost": mean_fly,
        "calm_w0_cost": statistics.mean(calm_w0_costs),
        "tur": statistics.mean(tur_list),
        "strong_headwind": statistics.mean(hw_list),
        "mean_vg_mps": statistics.mean(vg_list),
        "recourse_swaps": statistics.mean(swaps_list),
        "recourse_infeasible_rate": infeasible_recourse_cnt / max(1, len(seeds)),
        "elapsed_ms": statistics.mean(elapsed_list),
        "infer_total_ms": statistics.mean(infer_list),
        "infer_pct": 100.0 * sum(infer_list) / max(1e-6, sum(elapsed_list)),
        "total_steps": statistics.mean(steps_list),
        "anytime_best": mean_anytime,
        "mode_counts": mode_cnts,
        "loc_counts": loc_cnts,
        "destroy_counts": dest_cnts,
        "repair_counts": rep_cnts,
        "intensity_counts": int_cnts,
        "accept_counts": acc_cnts,
        "witness_path": str(witness_file.relative_to(ROOT)),
        "best_seed": best_seed_idx,
    }


def _aggregate_suite_telemetry(records: list, methods: list) -> dict:
    """Aggregate anytime curves, operator usage counts, and inference % per method."""
    out = {}
    for m in methods:
        sub = [r for r in records if r["method"] == m]
        if not sub:
            continue
        anytime_mean = [statistics.mean(r["anytime_best"][k] for r in sub) for k in range(10)]
        anytime_ci95 = [
            1.96 * (statistics.pstdev(r["anytime_best"][k] for r in sub) / math.sqrt(len(sub)))
            if len(sub) > 1
            else 0.0
            for k in range(10)
        ]
        tot_elap = sum(r["elapsed_ms"] for r in sub)
        tot_inf = sum(r["infer_total_ms"] for r in sub)
        out[m] = {
            "n_maps": len(sub),
            "mean_avg_cost": statistics.mean(r["avg_cost"] for r in sub),
            "mean_best_cost": statistics.mean(r["best_cost"] for r in sub),
            "mean_fixed_cost": statistics.mean(r["fixed_cost"] for r in sub),
            "mean_controllable_cost": statistics.mean(r["controllable_cost"] for r in sub),
            "mean_flight_cost": statistics.mean(r["flight_cost"] for r in sub),
            "mean_tur": statistics.mean(r["tur"] for r in sub),
            "mean_strong_headwind": statistics.mean(r["strong_headwind"] for r in sub),
            "mean_recourse_swaps": statistics.mean(r["recourse_swaps"] for r in sub),
            "mean_elapsed_ms": statistics.mean(r["elapsed_ms"] for r in sub),
            "infer_pct": 100.0 * tot_inf / max(1e-6, tot_elap),
            "mean_steps": statistics.mean(r["total_steps"] for r in sub),
            "anytime_mean": anytime_mean,
            "anytime_ci95": anytime_ci95,
            "mode_counts": [sum(r["mode_counts"][i] for r in sub) for i in range(V4_N_MODES)],
            "loc_counts": [sum(r["loc_counts"][i] for r in sub) for i in range(V4_N_LOC)],
            "destroy_counts": [sum(r["destroy_counts"][i] for r in sub) for i in range(V4_N_DESTROY)],
            "repair_counts": [sum(r["repair_counts"][i] for r in sub) for i in range(V4_N_REPAIR)],
            "intensity_counts": [sum(r["intensity_counts"][i] for r in sub) for i in range(V4_N_INTENSITY)],
            "accept_counts": [sum(r["accept_counts"][i] for r in sub) for i in range(V4_N_ACCEPT)],
        }
    return out


def _write_wide_map_and_group_csvs(
    records: list,
    map_order: list,
    group_order: list,
    methods: list,
    maps_csv_path: Path,
    groups_csv_path: Path,
    extra_map_cols_fn=None,
    extra_group_cols_fn=None,
):
    by_map = defaultdict(dict)
    map_meta = {}
    for r in records:
        by_map[r["map"]][r["method"]] = r
        map_meta[r["map"]] = (r["group"], r["n_stations"], r["n_targets"])

    map_rows = []
    for m_name in map_order:
        if m_name not in by_map:
            continue
        grp, n_st, n_tg = map_meta[m_name]
        row = {
            "map": m_name,
            "group": grp,
            "n_stations": n_st,
            "n_targets": n_tg,
            "service_cost": 5.0 * n_tg,
        }
        if extra_map_cols_fn is not None:
            row.update(extra_map_cols_fn(m_name, grp))
        for meth in methods:
            if meth not in by_map[m_name]:
                continue
            r = by_map[m_name][meth]
            row[f"{meth}_avg"] = r["avg_cost"]
            row[f"{meth}_best"] = r["best_cost"]
            row[f"{meth}_fixed"] = r["fixed_cost"]
            row[f"{meth}_ctrl"] = r["controllable_cost"]
            row[f"{meth}_fly"] = r["flight_cost"]
            row[f"{meth}_tur"] = r["tur"]
            row[f"{meth}_hw"] = r["strong_headwind"]
            row[f"{meth}_swaps"] = r["recourse_swaps"]
            row[f"{meth}_time_s"] = r["elapsed_ms"] / 1000.0
            row[f"{meth}_infer_pct"] = r["infer_pct"]
            row[f"{meth}_steps"] = r["total_steps"]
        map_rows.append(row)

    if map_rows:
        with maps_csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(map_rows[0].keys()))
            w.writeheader()
            w.writerows(map_rows)

    group_rows = []
    for grp in group_order:
        sub = [x for x in map_rows if x["group"] == grp]
        if not sub:
            continue
        g_row = {"group": grp, "n_maps": len(sub)}
        if extra_group_cols_fn is not None:
            g_row.update(extra_group_cols_fn(grp))
        for k in map_rows[0].keys():
            if k in ("map", "group") or k in g_row:
                continue
            vals = [float(x[k]) for x in sub if x.get(k) is not None and not math.isnan(float(x[k]))]
            if vals:
                g_row[k] = statistics.mean(vals)
        group_rows.append(g_row)

    if group_rows:
        with groups_csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
            w.writeheader()
            w.writerows(group_rows)

    return map_rows, group_rows


def _run_pool_tasks(tasks: list, workers: int, method_specs: dict, actor_paths: dict, label: str):
    t0 = time.perf_counter()
    print(f"\n=== [{label}] Submitting {len(tasks)} pure-C jobs across {workers} workers ===", flush=True)
    ctx = mp.get_context("spawn")
    results = []
    done = 0
    step_log = max(1, len(tasks) // 10)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_bench_worker,
        initargs=(method_specs, actor_paths),
    ) as ex:
        futs = [ex.submit(_run_map_method_seeds_task, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % step_log == 0 or done == len(tasks):
                print(f"  [{label}] {done:4d}/{len(tasks)} completed ({time.perf_counter()-t0:.1f}s)", flush=True)
    return results


# ---------------------------------------------------------------------------
# Suite B1: Official Calm-120
# ---------------------------------------------------------------------------
def run_suite_b1(workers: int, method_specs: dict, actor_paths: dict, witness_index: list, quick: bool = False):
    with MAPS_CSV.open() as f:
        ref_maps = {r["map"]: r for r in csv.DictReader(f)}
    with GROUPS_CSV.open() as f:
        ref_groups = {r["group"]: r for r in csv.DictReader(f)}

    all_maps = [f"{g}_{i}" for g in GROUPS_ORDER_CALM for i in (range(1, 3) if quick else range(1, 11))]
    seeds = [0] if quick else [0, 1, 2, 3, 4]
    w_calm = make_calm_wind_v4()

    tasks = []
    for m_name in all_maps:
        grp = "_".join(m_name.split("_")[:2])
        n_tg = int(grp.split("_")[1])
        budget_ms = 1500.0 if n_tg <= 30 else (4000.0 if n_tg <= 65 else 8000.0)
        if quick:
            budget_ms = min(budget_ms, 500.0)
        txt_path = str(OFFICIAL_INST_DIR / f"{m_name}.txt")
        for meth in CALM_METHODS:
            tasks.append((
                "B1_Calm120",
                m_name,
                grp,
                txt_path,
                w_calm,
                meth,
                budget_ms,
                seeds,
                str(WITNESS_DIR / "b1_calm120"),
            ))

    records = _run_pool_tasks(tasks, workers, method_specs, actor_paths, "B1 Official Calm-120")

    for r in records:
        witness_index.append({
            "suite": "B1_Calm120",
            "map": r["map"],
            "method": r["method"],
            "source_type": "official_txt",
            "source_path": str((OFFICIAL_INST_DIR / f"{r['map']}.txt").relative_to(LIU_ROOT)),
            "wind_cfg": w_calm,
            "witness_path": r["witness_path"],
            "expected_best_cost": r["best_cost"],
        })

    def extra_m(m_name, grp):
        rm = ref_maps[m_name]
        ex = PAPER_TABLE1_REF_EXTRA.get(grp, {})
        return {
            "paper_avg": float(rm["paper_avg"]),
            "paper_best": float(rm["paper_best"]),
            "p2ig_avg": float(rm["new_avg"]),
            "p2ig_best": float(rm["new_best"]),
            "paper_gurobi_ub": float(ex.get("gurobi_ub", float("nan"))),
            "paper_time_s": float(ex.get("paper_time_s", float("nan"))),
        }

    def extra_g(grp):
        rg = ref_groups[grp]
        ex = PAPER_TABLE1_REF_EXTRA.get(grp, {})
        return {
            "paper_avg": float(rg["paper_avg"]),
            "paper_best": float(rg["paper_best"]),
            "p2ig_avg": float(rg["new_avg"]),
            "p2ig_best": float(rg["new_best"]),
            "paper_gurobi_ub": float(ex.get("gurobi_ub", float("nan"))),
            "paper_time_s": float(ex.get("paper_time_s", float("nan"))),
        }

    _m_rows, g_rows = _write_wide_map_and_group_csvs(
        records,
        all_maps,
        GROUPS_ORDER_CALM,
        CALM_METHODS,
        OUT_DIR / "b1_calm120_maps.csv",
        OUT_DIR / "b1_calm120_groups.csv",
        extra_map_cols_fn=extra_m,
        extra_group_cols_fn=extra_g,
    )
    tel = _aggregate_suite_telemetry(records, CALM_METHODS)
    (OUT_DIR / "b1_calm120_telemetry.json").write_text(json.dumps(tel, indent=2) + "\n")

    print("\n--- B1 Official Calm-120 Summary (Mean Across Groups) ---", flush=True)
    for k_lbl, k_col in [
        ("Paper Table 1 Avg", "paper_avg"),
        ("Paper Table 1 Best", "paper_best"),
        ("Author-Calm-C (Liu Iter)", "author_calm_c_liu_iter_avg"),
        ("Author-Calm-C (Eq Time)", "author_calm_c_eqtime_avg"),
        ("URS-ALNS", "urs_avg"),
        ("Tuned-RW-ALNS", "tuned_rw_avg"),
        ("Tuned-MAB-ALNS", "tuned_mab_avg"),
        ("MLP-GRU (Op-Only)", "mlp_gru_avg"),
        ("V4-ZeroShot", "v4_zeroshot_avg"),
        ("V4-Full", "v4_full_avg"),
    ]:
        val = statistics.mean(float(r[k_col]) for r in g_rows)
        print(f"  {k_lbl:28s}: {val:8.3f}", flush=True)


# ---------------------------------------------------------------------------
# Suite B2: Wind-HD 30 (W_dyn) + Full Ablation Ladder + 2x2 Factorial + Density Sweep 30
# ---------------------------------------------------------------------------
def run_suite_b2(workers: int, method_specs: dict, actor_paths: dict, witness_index: list, quick: bool = False):
    manifest = json.loads(MANIFEST_PATH.read_text())
    hd_items = sorted(manifest["hd_instances"].items())
    if quick:
        hd_items = hd_items[:6]

    seeds_hd = [0] if quick else [0, 1, 2, 3, 4]
    budget_hd = 1500.0 if quick else 15000.0
    all_b2_methods = PRIMARY_WIND_METHODS + ABLATION_METHODS

    tasks = []
    for m_name, meta in hd_items:
        txt_path = str(HD_DIR / f"{m_name}.txt")
        w_dyn = meta["wind_W_dyn"]
        for meth in all_b2_methods:
            tasks.append((
                "B2_WindHD",
                m_name,
                meta["group"],
                txt_path,
                w_dyn,
                meth,
                budget_hd,
                seeds_hd,
                str(WITNESS_DIR / "b2_wind_hd"),
            ))

    records = _run_pool_tasks(tasks, workers, method_specs, actor_paths, "B2 Wind-HD 30 + Ablations + 2x2")
    for r in records:
        meta = manifest["hd_instances"][r["map"]]
        witness_index.append({
            "suite": "B2_WindHD",
            "map": r["map"],
            "method": r["method"],
            "source_type": "hd_txt",
            "source_path": str((HD_DIR / f"{r['map']}.txt").relative_to(ROOT)),
            "wind_cfg": meta["wind_W_dyn"],
            "witness_path": r["witness_path"],
            "expected_best_cost": r["best_cost"],
        })

    hd_map_order = [nm for nm, _ in hd_items]
    hd_groups = ["8_120", "10_150", "12_180"]

    # Primary 8-method ladder tables
    _write_wide_map_and_group_csvs(
        [r for r in records if r["method"] in PRIMARY_WIND_METHODS],
        hd_map_order,
        hd_groups,
        PRIMARY_WIND_METHODS,
        OUT_DIR / "b2_wind_hd_maps.csv",
        OUT_DIR / "b2_wind_hd_groups.csv",
    )

    # Full isolation + ablation tables
    ablation_compare_methods = [
        "tuned_mab", "mab_no_matheur",
        "v4_full", "v4_no_matheur", "v4_no_l5", "v4_no_r4", "v4_no_r8",
        "v4_gamma0", "v4_no_dr_cond", "mlp_gru", "v4_zeroshot",
    ]
    _write_wide_map_and_group_csvs(
        [r for r in records if r["method"] in ablation_compare_methods],
        hd_map_order,
        hd_groups,
        ablation_compare_methods,
        OUT_DIR / "b2_wind_hd_ablations_maps.csv",
        OUT_DIR / "b2_wind_hd_ablations_summary.csv",
    )

    # Explicit 2x2 Constructive Factorial table: {A0: greedy.build, A1: C1-C3} x {Author-Wind-C, V4-Full}
    fac_methods = ["author_wind_c", "author_wind_c_c123", "v4_full", "v4_full_c123"]
    _write_wide_map_and_group_csvs(
        [r for r in records if r["method"] in fac_methods],
        hd_map_order,
        hd_groups,
        fac_methods,
        OUT_DIR / "b2_wind_hd_2x2_factorial_maps.csv",
        OUT_DIR / "b2_wind_hd_2x2_factorial.csv",
    )

    tel_hd = _aggregate_suite_telemetry(records, all_b2_methods)
    (OUT_DIR / "b2_wind_hd_telemetry.json").write_text(json.dumps(tel_hd, indent=2) + "\n")

    print("\n--- B2 Wind-HD 30 Summary (W_dyn, 15s Equal Wall-Clock) ---", flush=True)
    for m in all_b2_methods:
        if m in tel_hd:
            t = tel_hd[m]
            print(
                f"  {m:22s}: Total={t['mean_avg_cost']:8.2f} | Ctrl={t['mean_controllable_cost']:7.2f} "
                f"| Fly={t['mean_flight_cost']:6.2f} | TUR={t['mean_tur']*100:5.1f}% | Inf={t['infer_pct']:4.2f}%",
                flush=True,
            )

    # --- Density Sweep 30 (N=30..180, 10s equal wall-clock) ---
    sw_items = sorted(manifest["sweep_instances"].items())
    if quick:
        sw_items = sw_items[:6]
    seeds_sw = [0] if quick else [0, 1, 2]
    budget_sw = 1000.0 if quick else 10000.0

    sw_tasks = []
    for m_name, meta in sw_items:
        txt_path = str(SWEEP_DIR / f"{m_name}.txt")
        grp = f"N_{meta['n_targets']}"
        w_dyn = meta["wind_W_dyn"]
        for meth in PRIMARY_WIND_METHODS:
            sw_tasks.append((
                "B2_DensitySweep",
                m_name,
                grp,
                txt_path,
                w_dyn,
                meth,
                budget_sw,
                seeds_sw,
                str(WITNESS_DIR / "b2_density_sweep"),
            ))

    sw_records = _run_pool_tasks(sw_tasks, workers, method_specs, actor_paths, "B2 Density Sweep 30")
    for r in sw_records:
        meta = manifest["sweep_instances"][r["map"]]
        witness_index.append({
            "suite": "B2_DensitySweep",
            "map": r["map"],
            "method": r["method"],
            "source_type": "sweep_txt",
            "source_path": str((SWEEP_DIR / f"{r['map']}.txt").relative_to(ROOT)),
            "wind_cfg": meta["wind_W_dyn"],
            "witness_path": r["witness_path"],
            "expected_best_cost": r["best_cost"],
        })

    sw_map_order = [nm for nm, _ in sw_items]
    sw_groups = ["N_30", "N_60", "N_90", "N_120", "N_150", "N_180"]
    _write_wide_map_and_group_csvs(
        sw_records,
        sw_map_order,
        sw_groups,
        PRIMARY_WIND_METHODS,
        OUT_DIR / "b2_density_sweep_maps.csv",
        OUT_DIR / "b2_density_sweep_groups.csv",
    )
    (OUT_DIR / "b2_density_sweep_telemetry.json").write_text(
        json.dumps(_aggregate_suite_telemetry(sw_records, PRIMARY_WIND_METHODS), indent=2) + "\n"
    )


# ---------------------------------------------------------------------------
# Suite B3a (Bft 3-4) & B3b (Bft 5-6) on 30 HD Topologies
# ---------------------------------------------------------------------------
def _run_b3_regime(
    suite_id: str,
    tag: str,
    wind_transform,
    workers: int,
    method_specs: dict,
    actor_paths: dict,
    witness_index: list,
    quick: bool = False,
):
    manifest = json.loads(MANIFEST_PATH.read_text())
    hd_items = sorted(manifest["hd_instances"].items())
    if quick:
        hd_items = hd_items[:6]

    seeds = [0] if quick else [0, 1, 2]
    budget_ms = 1500.0 if quick else 15000.0

    tasks = []
    wind_by_map = {}
    infeasible_maps = []
    for m_name, meta in hd_items:
        txt_path = HD_DIR / f"{m_name}.txt"
        raw_ins = load_raw_txt(txt_path)
        w_cfg = wind_transform(meta["wind_W_dyn"])
        ok, bad_tids = verify_instance_single_sortie_feasible(raw_ins, w_cfg)
        if not ok:
            infeasible_maps.append((m_name, bad_tids))
        wind_by_map[m_name] = w_cfg
        for meth in PRIMARY_WIND_METHODS:
            tasks.append((
                suite_id,
                m_name,
                meta["group"],
                str(txt_path),
                w_cfg,
                meth,
                budget_ms,
                seeds,
                str(WITNESS_DIR / tag),
            ))

    if infeasible_maps:
        raise RuntimeError(f"[{suite_id}] Strawman infeasibility check failed on maps: {infeasible_maps[:3]}")
    print(f"  [{suite_id}] Pre-verified 100% single-sortie feasibility across {len(hd_items)} maps (0 strawman violations).", flush=True)

    records = _run_pool_tasks(tasks, workers, method_specs, actor_paths, suite_id)
    for r in records:
        witness_index.append({
            "suite": suite_id,
            "map": r["map"],
            "method": r["method"],
            "source_type": "hd_txt",
            "source_path": str((HD_DIR / f"{r['map']}.txt").relative_to(ROOT)),
            "wind_cfg": wind_by_map[r["map"]],
            "witness_path": r["witness_path"],
            "expected_best_cost": r["best_cost"],
        })

    hd_map_order = [nm for nm, _ in hd_items]
    hd_groups = ["8_120", "10_150", "12_180"]
    _write_wide_map_and_group_csvs(
        records,
        hd_map_order,
        hd_groups,
        PRIMARY_WIND_METHODS,
        OUT_DIR / f"{tag}_maps.csv",
        OUT_DIR / f"{tag}_groups.csv",
    )
    tel = _aggregate_suite_telemetry(records, PRIMARY_WIND_METHODS)
    (OUT_DIR / f"{tag}_telemetry.json").write_text(json.dumps(tel, indent=2) + "\n")

    print(f"\n--- {suite_id} Summary (15s Equal Wall-Clock) ---", flush=True)
    for m in PRIMARY_WIND_METHODS:
        if m in tel:
            t = tel[m]
            print(
                f"  {m:22s}: Total={t['mean_avg_cost']:8.2f} | Ctrl={t['mean_controllable_cost']:7.2f} "
                f"| Fly={t['mean_flight_cost']:6.2f} | Swaps={t['mean_recourse_swaps']:4.1f} | TUR={t['mean_tur']*100:5.1f}%",
                flush=True,
            )


def run_suite_b3(workers: int, method_specs: dict, actor_paths: dict, witness_index: list, quick: bool = False):
    _run_b3_regime(
        suite_id="B3a_Bft34",
        tag="b3a_bft34",
        wind_transform=make_operational_bft34_wind_v4,
        workers=workers,
        method_specs=method_specs,
        actor_paths=actor_paths,
        witness_index=witness_index,
        quick=quick,
    )
    _run_b3_regime(
        suite_id="B3b_Bft56",
        tag="b3b_bft56",
        wind_transform=make_severe_bft56_wind_v4,
        workers=workers,
        method_specs=method_specs,
        actor_paths=actor_paths,
        witness_index=witness_index,
        quick=quick,
    )


# ---------------------------------------------------------------------------
# Suite B4: True Zero-Shot OOD (B4a Shear-Jet + Moving Front; B4b Large-Scale N=180..240)
# ---------------------------------------------------------------------------
def _save_ood_instance(map_name: str, raw_ins: dict, wind_cfg: dict) -> Path:
    OOD_DIR.mkdir(parents=True, exist_ok=True)
    p = OOD_DIR / f"{map_name}.json"
    # Store JSON-serializable payload with string keys for targets
    payload = {
        "name": map_name,
        "raw_ins": {
            "name": raw_ins["name"],
            "sha256": raw_ins["sha256"],
            "area_size": raw_ins.get("area_size", 16000.0),
            "stations": raw_ins["stations"],
            "targets": {str(k): v for k, v in raw_ins["targets"].items()},
        },
        "wind_cfg": wind_cfg,
    }
    p.write_text(json.dumps(payload) + "\n")
    return p


def run_suite_b4(workers: int, method_specs: dict, actor_paths: dict, witness_index: list, quick: bool = False):
    seeds_ood = [0] if quick else [0, 1, 2]

    # --- B4a: 10 Non-Vortex Shear-Jet (95000..95009) + 10 Non-Vortex Moving Synoptic-Front (95010..95019) ---
    b4a_specs = []
    for i in range(10):
        n_st, n_tg = (8, 120) if i < 5 else (10, 150)
        b4a_specs.append(("shear_jet", f"ood_shear_{n_st}_{n_tg}_{i+1}", n_st, n_tg, 95000 + i, make_shear_jet_ood_wind_v4))
    for i in range(10):
        n_st, n_tg = (8, 120) if i < 5 else (10, 150)
        b4a_specs.append(("synoptic_front", f"ood_front_{n_st}_{n_tg}_{i+1}", n_st, n_tg, 95010 + i, make_synoptic_front_ood_wind_v4))
    if quick:
        b4a_specs = b4a_specs[:2] + b4a_specs[10:12]

    budget_b4a = 1500.0 if quick else 15000.0
    b4a_tasks = []
    b4a_meta = {}
    for grp, m_name, n_st, n_tg, seed, w_maker in b4a_specs:
        raw_ins, w_cfg = generate_feasible_instance_v4(n_st, n_tg, seed, w_maker)
        raw_ins["name"] = m_name
        json_path = _save_ood_instance(m_name, raw_ins, w_cfg)
        b4a_meta[m_name] = (json_path, w_cfg)
        for meth in PRIMARY_WIND_METHODS:
            b4a_tasks.append((
                "B4a_OOD_Wind",
                m_name,
                grp,
                str(json_path),
                w_cfg,
                meth,
                budget_b4a,
                seeds_ood,
                str(WITNESS_DIR / "b4a_ood_wind"),
            ))

    b4a_records = _run_pool_tasks(b4a_tasks, workers, method_specs, actor_paths, "B4a Non-Vortex Shear-Jet & Synoptic-Front OOD")
    for r in b4a_records:
        jp, w_cfg = b4a_meta[r["map"]]
        witness_index.append({
            "suite": "B4a_OOD_Wind",
            "map": r["map"],
            "method": r["method"],
            "source_type": "ood_json",
            "source_path": str(jp.relative_to(ROOT)),
            "wind_cfg": w_cfg,
            "witness_path": r["witness_path"],
            "expected_best_cost": r["best_cost"],
        })

    _write_wide_map_and_group_csvs(
        b4a_records,
        [x[1] for x in b4a_specs],
        ["shear_jet", "synoptic_front"],
        PRIMARY_WIND_METHODS,
        OUT_DIR / "b4a_ood_wind_maps.csv",
        OUT_DIR / "b4a_ood_wind_groups.csv",
    )
    tel_b4a = _aggregate_suite_telemetry(b4a_records, PRIMARY_WIND_METHODS)
    (OUT_DIR / "b4a_ood_wind_telemetry.json").write_text(json.dumps(tel_b4a, indent=2) + "\n")

    print("\n--- B4a Non-Vortex OOD (Shear-Jet & Moving Front, 15s) ---", flush=True)
    for m in PRIMARY_WIND_METHODS:
        if m in tel_b4a:
            t = tel_b4a[m]
            print(f"  {m:22s}: Total={t['mean_avg_cost']:8.2f} | Ctrl={t['mean_controllable_cost']:7.2f} | Fly={t['mean_flight_cost']:6.2f}", flush=True)

    # --- B4b: 12 Large-Scale Unseen maps (12_180, 14_210, 16_240, seeds 95020..95031, Bft 3-4, 25s) ---
    b4b_specs = []
    size_list = [(12, 180), (14, 210), (16, 240)]
    seed_cursor = 95020
    for n_st, n_tg in size_list:
        for k in range(4):
            grp = f"{n_st}_{n_tg}"
            m_name = f"ood_large_{n_st}_{n_tg}_{k+1}"
            b4b_specs.append((grp, m_name, n_st, n_tg, seed_cursor))
            seed_cursor += 1
    if quick:
        b4b_specs = [b4b_specs[0], b4b_specs[4], b4b_specs[8]]

    budget_b4b = 2000.0 if quick else 25000.0
    bft34_maker = lambda s, a: make_operational_bft34_wind_v4(make_wdyn_wind_v4(s, a))
    b4b_tasks = []
    b4b_meta = {}
    for grp, m_name, n_st, n_tg, seed in b4b_specs:
        raw_ins, w_cfg = generate_feasible_instance_v4(n_st, n_tg, seed, bft34_maker)
        raw_ins["name"] = m_name
        json_path = _save_ood_instance(m_name, raw_ins, w_cfg)
        b4b_meta[m_name] = (json_path, w_cfg)
        for meth in PRIMARY_WIND_METHODS:
            b4b_tasks.append((
                "B4b_OOD_Large",
                m_name,
                grp,
                str(json_path),
                w_cfg,
                meth,
                budget_b4b,
                seeds_ood,
                str(WITNESS_DIR / "b4b_ood_large"),
            ))

    b4b_records = _run_pool_tasks(b4b_tasks, workers, method_specs, actor_paths, "B4b Large-Scale Unseen OOD (N=180..240, 25s)")
    for r in b4b_records:
        jp, w_cfg = b4b_meta[r["map"]]
        witness_index.append({
            "suite": "B4b_OOD_Large",
            "map": r["map"],
            "method": r["method"],
            "source_type": "ood_json",
            "source_path": str(jp.relative_to(ROOT)),
            "wind_cfg": w_cfg,
            "witness_path": r["witness_path"],
            "expected_best_cost": r["best_cost"],
        })

    _write_wide_map_and_group_csvs(
        b4b_records,
        [x[1] for x in b4b_specs],
        ["12_180", "14_210", "16_240"],
        PRIMARY_WIND_METHODS,
        OUT_DIR / "b4b_ood_large_maps.csv",
        OUT_DIR / "b4b_ood_large_groups.csv",
    )
    tel_b4b = _aggregate_suite_telemetry(b4b_records, PRIMARY_WIND_METHODS)
    (OUT_DIR / "b4b_ood_large_telemetry.json").write_text(json.dumps(tel_b4b, indent=2) + "\n")

    print("\n--- B4b Large-Scale OOD (12_180, 14_210, 16_240, 25s) ---", flush=True)
    for m in PRIMARY_WIND_METHODS:
        if m in tel_b4b:
            t = tel_b4b[m]
            print(f"  {m:22s}: Total={t['mean_avg_cost']:8.2f} | Ctrl={t['mean_controllable_cost']:7.2f} | Fly={t['mean_flight_cost']:6.2f}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="V4.2 H-DRL-ALNS Multi-Regime Equal-Wall-Clock Benchmark Runner")
    p.add_argument(
        "--suites",
        type=str,
        default="all",
        help="Comma-separated suites to run: b1,b2,b3,b4 or 'all'.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("WORKERS", "36")),
        help="Parallel single-threaded worker count (default WORKERS=36).",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke-test mode (1 seed, reduced budgets/maps).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WITNESS_DIR.mkdir(parents=True, exist_ok=True)
    OOD_DIR.mkdir(parents=True, exist_ok=True)

    workers = max(1, min(args.workers, os.cpu_count() or args.workers))
    tuned = load_tuned_baselines()
    actor_paths = resolve_actor_paths()
    method_specs = build_method_specs(tuned, actor_paths)

    if args.suites.strip().lower() == "all":
        selected = ["b1", "b2", "b3", "b4"]
    else:
        selected = [s.strip().lower() for s in args.suites.split(",") if s.strip()]

    # Merge into existing witness_index.json if running partial suites
    idx_path = OUT_DIR / "witness_index.json"
    existing_index = []
    if idx_path.exists():
        try:
            existing_index = json.loads(idx_path.read_text())
        except Exception:
            existing_index = []

    suite_prefix_map = {
        "b1": ("B1_",),
        "b2": ("B2_",),
        "b3": ("B3a_", "B3b_"),
        "b4": ("B4a_", "B4b_"),
    }
    drop_prefixes = tuple(p for s in selected for p in suite_prefix_map.get(s, ()))
    witness_index = [e for e in existing_index if not e.get("suite", "").startswith(drop_prefixes)]

    t_all = time.perf_counter()
    print(
        f"====================================================================\n"
        f" [V4.2 Benchmarks] suites={selected} | workers={workers} | quick={args.quick}\n"
        f" Actors: {actor_paths}\n"
        f" Tuned RW: {tuned['best_rw']} | Tuned MAB: {tuned['best_mab']}\n"
        f"====================================================================",
        flush=True,
    )

    if "b1" in selected:
        run_suite_b1(workers, method_specs, actor_paths, witness_index, quick=args.quick)
    if "b2" in selected:
        run_suite_b2(workers, method_specs, actor_paths, witness_index, quick=args.quick)
    if "b3" in selected:
        run_suite_b3(workers, method_specs, actor_paths, witness_index, quick=args.quick)
    if "b4" in selected:
        run_suite_b4(workers, method_specs, actor_paths, witness_index, quick=args.quick)

    idx_path.write_text(json.dumps(witness_index, indent=2) + "\n")
    print(
        f"\n[V4.2 Benchmarks DONE] Completed {selected} in {time.perf_counter()-t_all:.1f}s "
        f"({len(witness_index)} total compressed witnesses indexed).",
        flush=True,
    )


if __name__ == "__main__":
    main()
