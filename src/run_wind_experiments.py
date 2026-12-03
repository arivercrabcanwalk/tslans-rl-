"""
Full Spatiotemporal Dynamic-Wind & High-Density Multi-Target Experiment Suite:
  1. Trains `Wind-RL` (`wind_policy.pt`) strictly on disjoint synthetic wind instances.
  2. Evaluates all 6 methods on the 30 locked Formal High-Density Test Instances
     (`8_120`, `10_150`, `12_180` in `data/TEST_MANIFEST.json`):
       - Author Baseline `Calm-TSALNS` (`P2-ImproveGuard`) [Calm world & Wind Safe-Recourse]
       - `Calm-RL` (No-wind Pure RL) [Calm world & Wind Safe-Recourse]
       - `Calm-RL-TSALNS` (No-wind RL-TSALNS) [Calm world & Wind Safe-Recourse]
       - `Wind-TSALNS` (Non-RL Wind-Aware TSALNS)
       - `Wind-RL` (Pure Wind-Aware RL physical route generator)
       - `Wind-RL-TSALNS` (Wind-Aware RL physical route constructor/reconstructor + TSALNS)
  3. Evaluates Unseen Gust Perturbation (`W_gust`) robustness & Target-Density Sweep (`30..180`).
  4. Audits 100% of solutions via standalone `audit_solution_zero_tol` (tol = 0.0) and
     computes Tailwind Utilization Ratio (TUR) & mean effective ground speed.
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
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LIU_ROOT = ROOT / "liu_ref" if (ROOT / "liu_ref").exists() else (ROOT.parent / "liu_tsalns_reproduction")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(LIU_ROOT / "solver"))

from env_wrapper import FastEnv, make_calm_wind_dict
from independent_auditor import (
    WIND_QUAD_STEPS,
    audit_solution_zero_tol,
    execute_with_safe_recourse,
    load_raw_txt,
    query_wind_py,
)
from rl_policy import DroneRoutePolicy
from solvers import solve_pure_rl, solve_rl_tsalns, solve_wind_tsalns, train_rl_policy

from lrphsd.problem import read_instance as read_liu_instance
from lrphsd.tsalns_v6 import reset_engine, solve as solve_liu_p2ig

CALM_CKPT = ROOT / "checkpoints" / "calm_policy.pt"
WIND_CKPT = ROOT / "checkpoints" / "wind_policy.pt"
DYLIB_R6 = (ROOT / "native" / "libr6kernel.so") if (ROOT / "native" / "libr6kernel.so").exists() else (ROOT / "native" / "libr6kernel.dylib")
MANIFEST_PATH = ROOT / "data" / "TEST_MANIFEST.json"
HD_DIR = ROOT / "data" / "wind_hd_test"
SWEEP_DIR = ROOT / "data" / "density_sweep"
OUT_DIR = ROOT / "results" / "wind_hd"


def compute_tailwind_metrics(raw_ins, sol, wind_cfg):
    """Computes Tailwind Utilization Ratio (TUR), Headwind Ratio, and Mean Ground Speed (m/s)."""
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


def eval_hd_instance(item):
    name, meta = item
    torch.set_num_threads(1)
    txt_path = HD_DIR / f"{name}.txt"
    raw = load_raw_txt(txt_path)
    w_calm = make_calm_wind_dict()
    w_dyn = meta["wind_W_dyn"]
    w_gust = meta["wind_W_gust"]

    calm_ck = torch.load(CALM_CKPT, map_location="cpu", weights_only=False)
    calm_pol = DroneRoutePolicy(d_model=calm_ck["d_model"], wind_aware=False)
    calm_pol.load_state_dict(calm_ck["state_dict"])
    calm_pol.eval()

    wind_ck = torch.load(WIND_CKPT, map_location="cpu", weights_only=False)
    wind_pol = DroneRoutePolicy(d_model=wind_ck["d_model"], wind_aware=True)
    wind_pol.load_state_dict(wind_ck["state_dict"])
    wind_pol.eval()

    # 1. Calm-TSALNS (Author P2-ImproveGuard exact baseline on this map)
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

    # 2. Calm-RL (No-wind Pure RL)
    env_calm = FastEnv(raw, w_calm)
    sol_crl, meta_crl = solve_pure_rl(env_calm, calm_pol, n_configs=6, n_rollouts=12, seed=0)
    aud_crl_calm = audit_solution_zero_tol(raw, sol_crl, w_calm)
    assert aud_crl_calm["feasible"], aud_crl_calm["issues"]
    aud_crl_wind = execute_with_safe_recourse(raw, sol_crl, w_dyn)
    assert aud_crl_wind["feasible"], aud_crl_wind["issues"]
    tw_crl = compute_tailwind_metrics(raw, aud_crl_wind["executed_solution"], w_dyn)

    # 3. Calm-RL-TSALNS (No-wind RL-TSALNS)
    sol_chyb, meta_chyb = solve_rl_tsalns(
        env_calm, calm_pol, outer_Location_steps=12, ruin_rounds=6, init_rollouts=2, seed=0,
        liu_ins=liu_ins, r6_lib_path=DYLIB_R6,
    )
    aud_chyb_calm = audit_solution_zero_tol(raw, sol_chyb, w_calm)
    assert aud_chyb_calm["feasible"], aud_chyb_calm["issues"]
    aud_chyb_wind = execute_with_safe_recourse(raw, sol_chyb, w_dyn)
    assert aud_chyb_wind["feasible"], aud_chyb_wind["issues"]

    # 4. Wind-TSALNS (Non-RL Wind-Aware TSALNS baseline)
    env_wind = FastEnv(raw, w_dyn)
    sol_wts, meta_wts = solve_wind_tsalns(env_wind, outer_steps=20, alns_steps=16, seed=0)
    aud_wts_wind = audit_solution_zero_tol(raw, sol_wts, w_dyn)
    assert aud_wts_wind["feasible"], aud_wts_wind["issues"]
    tw_wts = compute_tailwind_metrics(raw, sol_wts, w_dyn)

    # 5. Wind-RL (Pure Wind-Aware RL physical route generator, ZERO local search!)
    sol_wrl, meta_wrl = solve_pure_rl(env_wind, wind_pol, n_configs=7, n_rollouts=14, seed=0)
    aud_wrl_wind = audit_solution_zero_tol(raw, sol_wrl, w_dyn)
    assert aud_wrl_wind["feasible"], aud_wrl_wind["issues"]
    tw_wrl = compute_tailwind_metrics(raw, sol_wrl, w_dyn)
    aud_wrl_gust = execute_with_safe_recourse(raw, sol_wrl, w_gust)
    assert aud_wrl_gust["feasible"], aud_wrl_gust["issues"]

    # 6. Wind-RL-TSALNS (Wind-Aware RL physical route constructor/reconstructor + TSALNS)
    sol_whyb, meta_whyb = solve_rl_tsalns(
        env_wind, wind_pol, outer_Location_steps=22, ruin_rounds=10, init_rollouts=3, seed=0
    )
    aud_whyb_wind = audit_solution_zero_tol(raw, sol_whyb, w_dyn)
    assert aud_whyb_wind["feasible"], aud_whyb_wind["issues"]
    tw_whyb = compute_tailwind_metrics(raw, sol_whyb, w_dyn)
    aud_whyb_gust = execute_with_safe_recourse(raw, sol_whyb, w_gust)
    assert aud_whyb_gust["feasible"], aud_whyb_gust["issues"]

    return {
        "map": name,
        "group": meta["group"],
        "n_targets": meta["n_targets"],
        # Calm-world costs (w = 0)
        "calm_world_tsalns_cost": aud_cts_calm["cost"],
        "calm_world_tsalns_fly_cost": aud_cts_calm["flight_cost"],
        "calm_world_tsalns_trips": aud_cts_calm["trip_count"],
        "calm_world_rl_cost": aud_crl_calm["cost"],
        "calm_world_rl_fly_cost": aud_crl_calm["flight_cost"],
        "calm_world_rl_tsalns_cost": aud_chyb_calm["cost"],
        # Same-wind-world costs (W_dyn)
        "wind_exec_calm_tsalns_cost": aud_cts_wind["cost"],
        "wind_exec_calm_tsalns_fly_cost": aud_cts_wind["flight_cost"],
        "wind_exec_calm_tsalns_recourse": aud_cts_wind["recourse_extra_swaps"],
        "wind_exec_calm_rl_cost": aud_crl_wind["cost"],
        "wind_exec_calm_rl_fly_cost": aud_crl_wind["flight_cost"],
        "wind_exec_calm_rl_recourse": aud_crl_wind["recourse_extra_swaps"],
        "wind_exec_calm_rl_tsalns_cost": aud_chyb_wind["cost"],
        "wind_tsalns_cost": aud_wts_wind["cost"],
        "wind_tsalns_fly_cost": aud_wts_wind["flight_cost"],
        "wind_rl_cost": aud_wrl_wind["cost"],
        "wind_rl_fly_cost": aud_wrl_wind["flight_cost"],
        "wind_rl_trips": aud_wrl_wind["trip_count"],
        "wind_rl_tsalns_cost": aud_whyb_wind["cost"],
        "wind_rl_tsalns_fly_cost": aud_whyb_wind["flight_cost"],
        "wind_rl_tsalns_trips": aud_whyb_wind["trip_count"],
        # Unseen gust robustness (W_gust)
        "gust_calm_tsalns_cost": execute_with_safe_recourse(raw, sol_liu_raw, w_gust)["cost"],
        "gust_wind_rl_cost": aud_wrl_gust["cost"],
        "gust_wind_rl_tsalns_cost": aud_whyb_gust["cost"],
        # Aerodynamic tailwind metrics
        "tur_calm_tsalns": tw_cts["tailwind_ratio"],
        "tur_calm_rl": tw_crl["tailwind_ratio"],
        "tur_wind_tsalns": tw_wts["tailwind_ratio"],
        "tur_wind_rl": tw_wrl["tailwind_ratio"],
        "tur_wind_rl_tsalns": tw_whyb["tailwind_ratio"],
        "vg_calm_tsalns": tw_cts["mean_ground_speed_mps"],
        "vg_wind_rl": tw_wrl["mean_ground_speed_mps"],
        "vg_wind_rl_tsalns": tw_whyb["mean_ground_speed_mps"],
        "headwind_calm_tsalns": tw_cts["strong_headwind_ratio"],
        "headwind_calm_rl": tw_crl["strong_headwind_ratio"],
        "headwind_wind_tsalns": tw_wts["strong_headwind_ratio"],
        "headwind_wind_rl": tw_wrl["strong_headwind_ratio"],
        "headwind_wind_rl_tsalns": tw_whyb["strong_headwind_ratio"],
        # Runtimes
        "time_calm_tsalns": t_calm_tsalns,
        "time_wind_tsalns": meta_wts["elapsed_seconds"],
        "time_wind_rl": meta_wrl["elapsed_seconds"],
        "time_wind_rl_tsalns": meta_whyb["elapsed_seconds"],
        # Witnesses
        "sol_wind_rl": sol_wrl,
        "sol_wind_rl_tsalns": sol_whyb,
        "sol_calm_tsalns": sol_liu_raw,
    }


def eval_sweep_instance(item):
    name, meta = item
    torch.set_num_threads(1)
    txt_path = SWEEP_DIR / f"{name}.txt"
    raw = load_raw_txt(txt_path)
    w_calm = make_calm_wind_dict()
    w_dyn = meta["wind_W_dyn"]

    calm_ck = torch.load(CALM_CKPT, map_location="cpu", weights_only=False)
    calm_pol = DroneRoutePolicy(d_model=calm_ck["d_model"], wind_aware=False)
    calm_pol.load_state_dict(calm_ck["state_dict"])
    calm_pol.eval()

    wind_ck = torch.load(WIND_CKPT, map_location="cpu", weights_only=False)
    wind_pol = DroneRoutePolicy(d_model=wind_ck["d_model"], wind_aware=True)
    wind_pol.load_state_dict(wind_ck["state_dict"])
    wind_pol.eval()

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

    env_c = FastEnv(raw, w_calm)
    sol_crl, _ = solve_pure_rl(env_c, calm_pol, n_configs=6, n_rollouts=12, seed=0)
    aud_crl_calm = audit_solution_zero_tol(raw, sol_crl, w_calm)
    aud_crl_wind = execute_with_safe_recourse(raw, sol_crl, w_dyn)

    env_w = FastEnv(raw, w_dyn)
    sol_wrl, _ = solve_pure_rl(env_w, wind_pol, n_configs=8, n_rollouts=16, seed=0)
    aud_wrl_wind = audit_solution_zero_tol(raw, sol_wrl, w_dyn)

    sol_whyb, _ = solve_rl_tsalns(env_w, wind_pol, outer_Location_steps=18, ruin_rounds=8, init_rollouts=3, seed=0)
    aud_whyb_wind = audit_solution_zero_tol(raw, sol_whyb, w_dyn)

    assert aud_cts_calm["feasible"] and aud_cts_wind["feasible"] and aud_wrl_wind["feasible"] and aud_whyb_wind["feasible"]
    return {
        "name": name,
        "n_targets": meta["n_targets"],
        "calm_world_tsalns": aud_cts_calm["cost"],
        "calm_world_rl": aud_crl_calm["cost"],
        "wind_exec_calm_tsalns": aud_cts_wind["cost"],
        "wind_exec_calm_rl": aud_crl_wind["cost"],
        "wind_rl": aud_wrl_wind["cost"],
        "wind_rl_tsalns": aud_whyb_wind["cost"],
        "calm_fly_cost": aud_cts_calm["flight_cost"],
        "wind_rl_fly_cost": aud_wrl_wind["flight_cost"],
        "wind_hyb_fly_cost": aud_whyb_wind["flight_cost"],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not WIND_CKPT.exists():
        print("=== Step 1: Training Wind-RL Policy on synthetic dynamic-wind instances ===", flush=True)
        torch.set_num_threads(1)
        train_rl_policy(
            wind_aware=True,
            save_path=WIND_CKPT,
            n_steps=225,
            group_rollouts=8,
            lr=2.5e-3,
            seed=3026,
        )

    manifest = json.loads(MANIFEST_PATH.read_text())
    hd_items = sorted(manifest["hd_instances"].items())
    workers = int(os.environ.get("WORKERS", str(min(30, os.cpu_count() or 4))))

    print(f"\n=== Step 2: Running 30 Formal High-Density Wind Instances ({workers} workers) ===", flush=True)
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
                f"CalmRL(wind)={r['wind_exec_calm_rl_cost']:7.2f} | "
                f"WindRL={r['wind_rl_cost']:7.2f} | "
                f"WindRL-TSALNS={r['wind_rl_tsalns_cost']:7.2f}",
                flush=True,
            )

    hd_rows.sort(key=lambda x: (x["n_targets"], int(x["map"].split("_")[-1])))
    w_dir = OUT_DIR / "witnesses"
    w_dir.mkdir(exist_ok=True)
    csv_rows = []
    for r in hd_rows:
        m = r["map"]
        for tag, key in [("wind_rl", "sol_wind_rl"), ("wind_rl_tsalns", "sol_wind_rl_tsalns"), ("calm_tsalns", "sol_calm_tsalns")]:
            with gzip.open(w_dir / f"{m}_{tag}.json.gz", "wt") as gz:
                json.dump(r[key], gz)
        row_clean = {k: v for k, v in r.items() if not k.startswith("sol_")}
        csv_rows.append(row_clean)

    with (OUT_DIR / "wind_hd_30_maps.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print("\n=== HIGH-DENSITY WIND SUMMARY BY GROUP ===")
    group_summary = []
    for grp in ["8_120", "10_150", "12_180"]:
        sub = [x for x in csv_rows if x["group"] == grp]
        g_row = {"group": grp}
        for k in csv_rows[0].keys():
            if k not in ("map", "group", "n_targets"):
                g_row[k] = statistics.mean(x[k] for x in sub)
        group_summary.append(g_row)
        print(
            f"Group {grp:>6} | CalmTS(w=0)={g_row['calm_world_tsalns_cost']:8.2f} | "
            f"CalmRL(w=0)={g_row['calm_world_rl_cost']:8.2f} | "
            f"CalmTS(wind)={g_row['wind_exec_calm_tsalns_cost']:8.2f} | "
            f"CalmRL(wind)={g_row['wind_exec_calm_rl_cost']:8.2f} | "
            f"WindTS={g_row['wind_tsalns_cost']:8.2f} | "
            f"WindRL={g_row['wind_rl_cost']:8.2f} | "
            f"WindRL-TSALNS={g_row['wind_rl_tsalns_cost']:8.2f}"
        )

    with (OUT_DIR / "wind_hd_groups.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(group_summary[0].keys()))
        w.writeheader()
        w.writerows(group_summary)

    print(f"\n=== Step 3: Running 30 Target-Density Sweep Instances ({workers} workers) ===", flush=True)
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

    print("\n=== DENSITY SWEEP SUMMARY ===")
    for n_tg in [30, 60, 90, 120, 150, 180]:
        sub = [x for x in sw_rows if x["n_targets"] == n_tg]
        c_ts0 = statistics.mean(x["calm_world_tsalns"] for x in sub)
        c_tsw = statistics.mean(x["wind_exec_calm_tsalns"] for x in sub)
        c_rlw = statistics.mean(x["wind_exec_calm_rl"] for x in sub)
        w_rl = statistics.mean(x["wind_rl"] for x in sub)
        w_hy = statistics.mean(x["wind_rl_tsalns"] for x in sub)
        print(
            f"  Targets={n_tg:3d} | CalmTS(w=0)={c_ts0:7.2f} | CalmTS(wind)={c_tsw:7.2f} | "
            f"CalmRL(wind)={c_rlw:7.2f} | WindRL={w_rl:7.2f} | WindRL-TSALNS={w_hy:7.2f}"
        )

    print(f"\nAll wind experiments completed in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
