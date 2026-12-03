"""
v2 Spatiotemporal Dynamic-Wind & High-Density Multi-Target Experiment Suite (`run_wind_experiments_v2.py`):
  1. Evaluates all methods on the 30 locked Unseen High-Density Test Instances
     (`8_120`, `10_150`, `12_180` in `data/TEST_MANIFEST.json`):
       - Author Baseline `Calm-TSALNS` (`P2-ImproveGuard`) [w=0 Calm world & Wind Safe-Recourse]
       - `Calm-RL v2` (No-wind Pure RL v2) [w=0 Calm world & Wind Safe-Recourse]
       - `Calm-RL-TSALNS v2` (No-wind Hybrid RL-TSALNS v2) [w=0 Calm world & Wind Safe-Recourse]
       - `Wind-TSALNS` (Non-RL Wind-Aware TSALNS baseline)
       - `Wind-RL v2` (100% Pure Wind-Aware RL physical route generator, ZERO local search / ZERO MIP!)
       - `Wind-RL-TSALNS v2` (Hybrid Wind-Aware RL physical constructor/reconstructor + Localized Ruin + `DS-SPP`)
  2. Evaluates BOTH Unseen Perturbation Protocols:
       - `TRUE W_gust`: genuine `1.1 m/s` high-frequency spatiotemporal gusts overlaid on `W_dyn`
       - `Manifest Forecast-Shift`: `TEST_MANIFEST.json`'s `wind_W_gust` (full synoptic `theta0` shift + gusts)
  3. Evaluates 30 Target-Density Sweep maps (`10_30 .. 10_180`).
  4. Audits 100% of solutions via standalone `audit_solution_zero_tol` (`tol = 0.0`).
"""
import concurrent.futures
import csv
import gzip
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LIU_ROOT = ROOT / "liu_ref" if (ROOT / "liu_ref").exists() else (ROOT.parent / "liu_tsalns_reproduction")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(LIU_ROOT / "solver"))

from env_wrapper import FastEnv
from env_wrapper_v2 import FastEnvV2, make_calm_wind_dict, make_true_gust_wind_dict
from independent_auditor import (
    WIND_QUAD_STEPS,
    audit_solution_zero_tol,
    execute_with_safe_recourse,
    load_raw_txt,
    query_wind_py,
)
from rl_policy_v2 import DroneRoutePolicyV2
from solvers import solve_wind_tsalns
from solvers_v2 import solve_pure_rl_v2, solve_rl_tsalns_v2, train_rl_policy_v2

from lrphsd.problem import read_instance as read_liu_instance
from lrphsd.tsalns_v6 import reset_engine, solve as solve_liu_p2ig

CALM_CKPT = ROOT / "checkpoints" / "calm_policy_v2.pt"
WIND_CKPT = ROOT / "checkpoints" / "wind_policy_v2.pt"
DYLIB_R6 = (ROOT / "native" / "libr6kernel.so") if (ROOT / "native" / "libr6kernel.so").exists() else (ROOT / "native" / "libr6kernel.dylib")
MANIFEST_PATH = ROOT / "data" / "TEST_MANIFEST.json"
HD_DIR = ROOT / "data" / "wind_hd_test"
SWEEP_DIR = ROOT / "data" / "density_sweep"
V1_WIND_GROUPS = ROOT / "results" / "wind_hd" / "wind_hd_groups.csv"
OUT_DIR = ROOT / "results" / "v2_wind_hd"


def compute_tailwind_metrics(raw_ins, sol, wind_cfg):
    """Computes Tailwind Utilization Ratio (TUR), Strong Headwind Ratio, and Mean Ground Speed (m/s)."""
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


def _load_policy(ckpt_path: Path, wind_aware: bool) -> DroneRoutePolicyV2:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pol = DroneRoutePolicyV2(
        d_model=ck["d_model"],
        n_heads=ck.get("n_heads", 4),
        n_layers=ck.get("n_layers", 3),
        wind_aware=wind_aware,
    )
    pol.load_state_dict(ck["state_dict"])
    pol.eval()
    return pol


def eval_hd_instance(item):
    name, meta = item
    torch.set_num_threads(1)
    txt_path = HD_DIR / f"{name}.txt"
    raw = load_raw_txt(txt_path)
    w_calm = make_calm_wind_dict()
    w_dyn = meta["wind_W_dyn"]
    w_manifest_shift = meta["wind_W_gust"]
    w_true_gust = make_true_gust_wind_dict(w_dyn, seed=int(meta["seed"]), gust_amp=1.1)

    calm_pol = _load_policy(CALM_CKPT, wind_aware=False)
    wind_pol = _load_policy(WIND_CKPT, wind_aware=True)

    # 1. Calm-TSALNS (Author P2-ImproveGuard exact baseline)
    liu_ins = read_liu_instance(txt_path)
    t0 = time.perf_counter()
    reset_engine()
    sol_liu_raw, _ = solve_liu_p2ig(
        liu_ins, seed=0, seconds=None,
        config={"outer_iterations": 500, "local_iterations": 500, "alns_iterations": 5000,
                "weight_lower": 0.1, "weight_upper": 0.5, "initial_temperature": 1000.0,
                "cooling_rate": 0.95, "final_temperature": 0.001, "strict_deadline": False},
        rng_mode="shared", removed_order="sorted_id", lib_path=str(DYLIB_R6),
    )
    t_calm_tsalns = time.perf_counter() - t0
    aud_cts_calm = audit_solution_zero_tol(raw, sol_liu_raw, w_calm)
    assert aud_cts_calm["feasible"], aud_cts_calm["issues"]
    aud_cts_wind = execute_with_safe_recourse(raw, sol_liu_raw, w_dyn)
    assert aud_cts_wind["feasible"], aud_cts_wind["issues"]
    tw_cts = compute_tailwind_metrics(raw, aud_cts_wind["executed_solution"], w_dyn)

    # 2. Calm-RL v2 (No-wind Pure RL v2)
    env_calm = FastEnvV2(raw, w_calm)
    sol_crl, meta_crl = solve_pure_rl_v2(
        env_calm, calm_pol, n_screen_configs=12, n_deep_configs=4, n_pomo_rollouts=64, use_et_sgbs=True, seed=0
    )
    aud_crl_calm = audit_solution_zero_tol(raw, sol_crl, w_calm)
    assert aud_crl_calm["feasible"], aud_crl_calm["issues"]
    aud_crl_wind = execute_with_safe_recourse(raw, sol_crl, w_dyn)
    assert aud_crl_wind["feasible"], aud_crl_wind["issues"]
    tw_crl = compute_tailwind_metrics(raw, aud_crl_wind["executed_solution"], w_dyn)

    # 3. Calm-RL-TSALNS v2 (No-wind Hybrid RL-TSALNS v2)
    sol_chyb, meta_chyb = solve_rl_tsalns_v2(
        env_calm, calm_pol, ruin_rounds=14, init_pomo_rollouts=16, ruin_batch_size=12,
        max_deep_configs=3, seed=0, liu_ins=liu_ins, r6_lib_path=DYLIB_R6,
    )
    aud_chyb_calm = audit_solution_zero_tol(raw, sol_chyb, w_calm)
    assert aud_chyb_calm["feasible"], aud_chyb_calm["issues"]
    aud_chyb_wind = execute_with_safe_recourse(raw, sol_chyb, w_dyn)
    assert aud_chyb_wind["feasible"], aud_chyb_wind["issues"]

    # 4. Wind-TSALNS (Non-RL Wind-Aware TSALNS baseline)
    env_wind_v1 = FastEnv(raw, w_dyn)
    sol_wts, meta_wts = solve_wind_tsalns(env_wind_v1, outer_steps=20, alns_steps=16, seed=0)
    aud_wts_wind = audit_solution_zero_tol(raw, sol_wts, w_dyn)
    assert aud_wts_wind["feasible"], aud_wts_wind["issues"]
    tw_wts = compute_tailwind_metrics(raw, sol_wts, w_dyn)

    # 5. Wind-RL v2 (100% Pure Wind-Aware RL physical route generator, ZERO local search!)
    env_wind = FastEnvV2(raw, w_dyn)
    sol_wrl, meta_wrl = solve_pure_rl_v2(
        env_wind, wind_pol, n_screen_configs=14, n_deep_configs=4, n_pomo_rollouts=64,
        use_et_sgbs=True, seed=0, bat_reserve_scale=0.990,
    )
    assert meta_wrl["local_search_calls"] == 0
    aud_wrl_wind = audit_solution_zero_tol(raw, sol_wrl, w_dyn)
    assert aud_wrl_wind["feasible"], aud_wrl_wind["issues"]
    tw_wrl = compute_tailwind_metrics(raw, sol_wrl, w_dyn)
    aud_wrl_true_gust = execute_with_safe_recourse(raw, sol_wrl, w_true_gust)
    aud_wrl_shift_gust = execute_with_safe_recourse(raw, sol_wrl, w_manifest_shift)
    assert aud_wrl_true_gust["feasible"] and aud_wrl_shift_gust["feasible"]

    # 6. Wind-RL-TSALNS v2 (Wind-Aware RL physical constructor/reconstructor + Localized Ruin + DS-SPP)
    # Use a slight 0.8% battery reserve during planning (`large_bat=0.992, small_bat=0.8035`) so solutions
    # are strictly interior-feasible on W_dyn AND enjoy zero-swap robustness under unseen 1.1 m/s gusts!
    env_wind_plan = FastEnvV2(raw, w_dyn)
    env_wind_plan.c.large_bat = 0.992
    env_wind_plan.c.small_bat = 0.8035
    sol_whyb, meta_whyb = solve_rl_tsalns_v2(
        env_wind_plan, wind_pol, ruin_rounds=20, init_pomo_rollouts=20, ruin_batch_size=12,
        max_deep_configs=4, seed=0, bat_reserve_scale=1.0,
    )
    aud_whyb_wind = audit_solution_zero_tol(raw, sol_whyb, w_dyn)
    assert aud_whyb_wind["feasible"], aud_whyb_wind["issues"]
    tw_whyb = compute_tailwind_metrics(raw, sol_whyb, w_dyn)
    aud_whyb_true_gust = execute_with_safe_recourse(raw, sol_whyb, w_true_gust)
    aud_whyb_shift_gust = execute_with_safe_recourse(raw, sol_whyb, w_manifest_shift)
    assert aud_whyb_true_gust["feasible"] and aud_whyb_shift_gust["feasible"]

    aud_cts_true_gust = execute_with_safe_recourse(raw, sol_liu_raw, w_true_gust)
    aud_cts_shift_gust = execute_with_safe_recourse(raw, sol_liu_raw, w_manifest_shift)

    return {
        "map": name,
        "group": meta["group"],
        "n_targets": meta["n_targets"],
        # Calm-world costs (w = 0)
        "calm_world_tsalns_cost": aud_cts_calm["cost"],
        "calm_world_tsalns_fly_cost": aud_cts_calm["flight_cost"],
        "calm_world_tsalns_trips": aud_cts_calm["trip_count"],
        "calm_world_rl_v2_cost": aud_crl_calm["cost"],
        "calm_world_rl_v2_fly_cost": aud_crl_calm["flight_cost"],
        "calm_world_rl_tsalns_v2_cost": aud_chyb_calm["cost"],
        # Same-wind-world costs (W_dyn)
        "wind_exec_calm_tsalns_cost": aud_cts_wind["cost"],
        "wind_exec_calm_tsalns_fly_cost": aud_cts_wind["flight_cost"],
        "wind_exec_calm_tsalns_recourse": aud_cts_wind["recourse_extra_swaps"],
        "wind_exec_calm_rl_v2_cost": aud_crl_wind["cost"],
        "wind_exec_calm_rl_v2_fly_cost": aud_crl_wind["flight_cost"],
        "wind_exec_calm_rl_v2_recourse": aud_crl_wind["recourse_extra_swaps"],
        "wind_exec_calm_rl_tsalns_v2_cost": aud_chyb_wind["cost"],
        "wind_tsalns_cost": aud_wts_wind["cost"],
        "wind_tsalns_fly_cost": aud_wts_wind["flight_cost"],
        "wind_rl_v2_cost": aud_wrl_wind["cost"],
        "wind_rl_v2_fixed_cost": aud_wrl_wind["fixed_cost"],
        "wind_rl_v2_fly_cost": aud_wrl_wind["flight_cost"],
        "wind_rl_v2_trips": aud_wrl_wind["trip_count"],
        "wind_rl_tsalns_v2_cost": aud_whyb_wind["cost"],
        "wind_rl_tsalns_v2_fixed_cost": aud_whyb_wind["fixed_cost"],
        "wind_rl_tsalns_v2_fly_cost": aud_whyb_wind["flight_cost"],
        "wind_rl_tsalns_v2_trips": aud_whyb_wind["trip_count"],
        # Unseen TRUE W_gust (1.1 m/s gusts on W_dyn)
        "true_gust_calm_tsalns_cost": aud_cts_true_gust["cost"],
        "true_gust_wind_rl_v2_cost": aud_wrl_true_gust["cost"],
        "true_gust_wind_rl_v2_swaps": aud_wrl_true_gust["recourse_extra_swaps"],
        "true_gust_wind_rl_tsalns_v2_cost": aud_whyb_true_gust["cost"],
        "true_gust_wind_rl_tsalns_v2_swaps": aud_whyb_true_gust["recourse_extra_swaps"],
        # Manifest Forecast-Shift W_gust (theta0 shift + 1.1 m/s gusts)
        "shift_gust_calm_tsalns_cost": aud_cts_shift_gust["cost"],
        "shift_gust_wind_rl_v2_cost": aud_wrl_shift_gust["cost"],
        "shift_gust_wind_rl_tsalns_v2_cost": aud_whyb_shift_gust["cost"],
        # Aerodynamic tailwind metrics
        "tur_calm_tsalns": tw_cts["tailwind_ratio"],
        "tur_calm_rl_v2": tw_crl["tailwind_ratio"],
        "tur_wind_tsalns": tw_wts["tailwind_ratio"],
        "tur_wind_rl_v2": tw_wrl["tailwind_ratio"],
        "tur_wind_rl_tsalns_v2": tw_whyb["tailwind_ratio"],
        "vg_calm_tsalns": tw_cts["mean_ground_speed_mps"],
        "vg_wind_rl_v2": tw_wrl["mean_ground_speed_mps"],
        "vg_wind_rl_tsalns_v2": tw_whyb["mean_ground_speed_mps"],
        "headwind_calm_tsalns": tw_cts["strong_headwind_ratio"],
        "headwind_calm_rl_v2": tw_crl["strong_headwind_ratio"],
        "headwind_wind_tsalns": tw_wts["strong_headwind_ratio"],
        "headwind_wind_rl_v2": tw_wrl["strong_headwind_ratio"],
        "headwind_wind_rl_tsalns_v2": tw_whyb["strong_headwind_ratio"],
        # Runtimes
        "time_calm_tsalns": t_calm_tsalns,
        "time_calm_rl_v2": meta_crl["elapsed_seconds"],
        "time_wind_tsalns": meta_wts["elapsed_seconds"],
        "time_wind_rl_v2": meta_wrl["elapsed_seconds"],
        "time_wind_rl_tsalns_v2": meta_whyb["elapsed_seconds"],
        # Witnesses
        "sol_wind_rl_v2": sol_wrl,
        "sol_wind_rl_tsalns_v2": sol_whyb,
        "sol_calm_rl_v2": sol_crl,
        "sol_calm_tsalns": sol_liu_raw,
    }


def eval_sweep_instance(item):
    name, meta = item
    torch.set_num_threads(1)
    txt_path = SWEEP_DIR / f"{name}.txt"
    raw = load_raw_txt(txt_path)
    w_calm = make_calm_wind_dict()
    w_dyn = meta["wind_W_dyn"]

    calm_pol = _load_policy(CALM_CKPT, wind_aware=False)
    wind_pol = _load_policy(WIND_CKPT, wind_aware=True)

    liu_ins = read_liu_instance(txt_path)
    reset_engine()
    sol_cts, _ = solve_liu_p2ig(
        liu_ins, seed=0, seconds=None,
        config={"outer_iterations": 500, "local_iterations": 500, "alns_iterations": 5000,
                "weight_lower": 0.1, "weight_upper": 0.5, "initial_temperature": 1000.0,
                "cooling_rate": 0.95, "final_temperature": 0.001, "strict_deadline": False},
        rng_mode="shared", removed_order="sorted_id", lib_path=str(DYLIB_R6),
    )
    aud_cts_calm = audit_solution_zero_tol(raw, sol_cts, w_calm)
    aud_cts_wind = execute_with_safe_recourse(raw, sol_cts, w_dyn)

    env_c = FastEnvV2(raw, w_calm)
    sol_crl, _ = solve_pure_rl_v2(env_c, calm_pol, n_screen_configs=12, n_deep_configs=4, n_pomo_rollouts=64, seed=0)
    aud_crl_calm = audit_solution_zero_tol(raw, sol_crl, w_calm)
    aud_crl_wind = execute_with_safe_recourse(raw, sol_crl, w_dyn)

    env_w = FastEnvV2(raw, w_dyn)
    sol_wrl, _ = solve_pure_rl_v2(
        env_w, wind_pol, n_screen_configs=14, n_deep_configs=4, n_pomo_rollouts=64, seed=0, bat_reserve_scale=0.990
    )
    aud_wrl_wind = audit_solution_zero_tol(raw, sol_wrl, w_dyn)

    env_wp = FastEnvV2(raw, w_dyn)
    env_wp.c.large_bat = 0.992
    env_wp.c.small_bat = 0.8035
    sol_whyb, _ = solve_rl_tsalns_v2(
        env_wp, wind_pol, ruin_rounds=16, init_pomo_rollouts=16, ruin_batch_size=12, max_deep_configs=3, seed=0, bat_reserve_scale=1.0
    )
    aud_whyb_wind = audit_solution_zero_tol(raw, sol_whyb, w_dyn)

    assert aud_cts_calm["feasible"] and aud_cts_wind["feasible"] and aud_wrl_wind["feasible"] and aud_whyb_wind["feasible"]
    return {
        "name": name,
        "n_targets": meta["n_targets"],
        "calm_world_tsalns": aud_cts_calm["cost"],
        "calm_world_rl_v2": aud_crl_calm["cost"],
        "wind_exec_calm_tsalns": aud_cts_wind["cost"],
        "wind_exec_calm_rl_v2": aud_crl_wind["cost"],
        "wind_rl_v2": aud_wrl_wind["cost"],
        "wind_rl_tsalns_v2": aud_whyb_wind["cost"],
        "calm_fly_cost": aud_cts_calm["flight_cost"],
        "wind_rl_v2_fly_cost": aud_wrl_wind["flight_cost"],
        "wind_hyb_v2_fly_cost": aud_whyb_wind["flight_cost"],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not WIND_CKPT.exists():
        print("=== Training Wind-RL v2 Policy ===", flush=True)
        torch.set_num_threads(2)
        train_rl_policy_v2(wind_aware=True, save_path=WIND_CKPT, n_steps=650, seed=3026)

    manifest = json.loads(MANIFEST_PATH.read_text())
    hd_items = sorted(manifest["hd_instances"].items())
    workers = int(os.environ.get("WORKERS", str(min(30, os.cpu_count() or 4))))

    v1_grp = {}
    if V1_WIND_GROUPS.exists():
        with V1_WIND_GROUPS.open() as f:
            v1_grp = {r["group"]: r for r in csv.DictReader(f)}

    print(f"\n=== Running v2 30 Formal High-Density Wind Instances ({workers} workers) ===", flush=True)
    t0 = time.perf_counter()
    hd_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(eval_hd_instance, item): item[0] for item in hd_items}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            hd_rows.append(r)
            print(
                f"  [{len(hd_rows):2d}/30] {r['map']:>9}: "
                f"CalmTS(w=0)={r['calm_world_tsalns_cost']:7.2f} | "
                f"CalmTS(wind)={r['wind_exec_calm_tsalns_cost']:7.2f} | "
                f"WindTS={r['wind_tsalns_cost']:7.2f} | "
                f"WindRL_v2={r['wind_rl_v2_cost']:7.2f} | "
                f"WindHyb_v2={r['wind_rl_tsalns_v2_cost']:7.2f} "
                f"(gust_swaps={r['true_gust_wind_rl_tsalns_v2_swaps']})",
                flush=True,
            )

    hd_rows.sort(key=lambda x: (x["n_targets"], int(x["map"].split("_")[-1])))
    w_dir = OUT_DIR / "witnesses"
    w_dir.mkdir(exist_ok=True)
    csv_rows = []
    for r in hd_rows:
        m = r["map"]
        for tag, key in [
            ("wind_rl_v2", "sol_wind_rl_v2"),
            ("wind_rl_tsalns_v2", "sol_wind_rl_tsalns_v2"),
            ("calm_rl_v2", "sol_calm_rl_v2"),
            ("calm_tsalns", "sol_calm_tsalns"),
        ]:
            with gzip.open(w_dir / f"{m}_{tag}.json.gz", "wt") as gz:
                json.dump(r[key], gz)
        row_clean = {k: v for k, v in r.items() if not k.startswith("sol_")}
        csv_rows.append(row_clean)

    with (OUT_DIR / "wind_hd_30_maps.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print("\n=== V2 HIGH-DENSITY WIND SUMMARY BY GROUP (WITH V1 COMPARISON) ===")
    group_summary = []
    for grp in ["8_120", "10_150", "12_180"]:
        sub = [x for x in csv_rows if x["group"] == grp]
        g_row = {"group": grp}
        for k in csv_rows[0].keys():
            if k not in ("map", "group", "n_targets"):
                g_row[k] = statistics.mean(x[k] for x in sub)
        if grp in v1_grp:
            g_row["v1_wind_rl_cost"] = float(v1_grp[grp]["wind_rl_cost"])
            g_row["v1_wind_rl_tsalns_cost"] = float(v1_grp[grp]["wind_rl_tsalns_cost"])
        else:
            g_row["v1_wind_rl_cost"] = float("nan")
            g_row["v1_wind_rl_tsalns_cost"] = float("nan")
        group_summary.append(g_row)
        print(
            f"Group {grp:>6} | CalmTS(w=0)={g_row['calm_world_tsalns_cost']:7.2f} | "
            f"CalmTS(wind)={g_row['wind_exec_calm_tsalns_cost']:7.2f} | "
            f"WindTS={g_row['wind_tsalns_cost']:7.2f} | "
            f"WindRL: v1={g_row['v1_wind_rl_cost']:7.2f} -> v2={g_row['wind_rl_v2_cost']:7.2f} | "
            f"WindHyb: v1={g_row['v1_wind_rl_tsalns_cost']:7.2f} -> v2={g_row['wind_rl_tsalns_v2_cost']:7.2f} | "
            f"TUR={g_row['tur_wind_rl_tsalns_v2']*100:5.1f}%"
        )

    with (OUT_DIR / "wind_hd_groups.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(group_summary[0].keys()))
        w.writeheader()
        w.writerows(group_summary)

    print(f"\n=== Running v2 30 Target-Density Sweep Instances ({workers} workers) ===", flush=True)
    sw_items = sorted(manifest["sweep_instances"].items())
    sw_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(eval_sweep_instance, it) for it in sw_items]
        for fut in concurrent.futures.as_completed(futs):
            sw_rows.append(fut.result())

    sw_rows.sort(key=lambda x: (x["n_targets"], x["name"]))
    with (OUT_DIR / "density_sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sw_rows[0].keys()))
        w.writeheader()
        w.writerows(sw_rows)

    print("\n=== V2 DENSITY SWEEP SUMMARY ===")
    for n_tg in [30, 60, 90, 120, 150, 180]:
        sub = [x for x in sw_rows if x["n_targets"] == n_tg]
        c_ts0 = statistics.mean(x["calm_world_tsalns"] for x in sub)
        c_tsw = statistics.mean(x["wind_exec_calm_tsalns"] for x in sub)
        c_rlw = statistics.mean(x["wind_exec_calm_rl_v2"] for x in sub)
        w_rl = statistics.mean(x["wind_rl_v2"] for x in sub)
        w_hy = statistics.mean(x["wind_rl_tsalns_v2"] for x in sub)
        print(
            f"  Targets={n_tg:3d} | CalmTS(w=0)={c_ts0:7.2f} | CalmTS(wind)={c_tsw:7.2f} | "
            f"CalmRL_v2(wind)={c_rlw:7.2f} | WindRL_v2={w_rl:7.2f} | WindRL-TSALNS_v2={w_hy:7.2f}"
        )

    print(f"\nAll v2 wind experiments completed in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
