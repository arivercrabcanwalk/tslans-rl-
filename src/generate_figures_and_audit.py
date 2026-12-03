"""
Standalone End-to-End Witness Audit + Publication-Grade Figure Generator (300 DPI).
Re-opens EVERY compressed solution witness on disk and verifies 0-tolerance physical feasibility.
"""
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIU_ROOT = ROOT / "liu_ref" if (ROOT / "liu_ref").exists() else (ROOT.parent / "liu_tsalns_reproduction")
sys.path.insert(0, str(ROOT / "src"))

from env_wrapper import make_calm_wind_dict
from independent_auditor import audit_solution_zero_tol, load_raw_txt, query_wind_py

OFFICIAL_DIR = LIU_ROOT / "solver" / "external" / "LRPHSD" / "data" / "Instances_Alg"
CALM_RES = ROOT / "results" / "calm_120"
WIND_RES = ROOT / "results" / "wind_hd"
FIG_DIR = ROOT / "figures"
MANIFEST_PATH = ROOT / "data" / "TEST_MANIFEST.json"


def run_global_witness_audit():
    manifest = json.loads(MANIFEST_PATH.read_text())
    calm_w_dir = CALM_RES / "witnesses"
    wind_w_dir = WIND_RES / "witnesses"

    checked = 0
    errors = []
    max_cov = -1e9
    max_eng = -1e9
    max_dur = -1e9

    # 1. Audit all 240 Calm-120 witnesses (120 Pure-RL + 120 RL-TSALNS)
    for gz_path in sorted(calm_w_dir.glob("*.json.gz")):
        stem = gz_path.name.replace(".json.gz", "")
        if stem.endswith("_pure_rl"):
            m = stem[: -len("_pure_rl")]
        elif stem.endswith("_rl_tsalns"):
            m = stem[: -len("_rl_tsalns")]
        else:
            continue
        raw = load_raw_txt(OFFICIAL_DIR / f"{m}.txt")
        with gzip.open(gz_path, "rt") as f:
            sol = json.load(f)
        aud = audit_solution_zero_tol(raw, sol, make_calm_wind_dict())
        checked += 1
        max_cov = max(max_cov, aud["max_cov_excess"])
        max_eng = max(max_eng, aud["max_energy_excess"])
        max_dur = max(max_dur, aud["max_dur_excess"])
        if not aud["feasible"]:
            errors.append((str(gz_path), aud["issues"]))

    # 2. Audit all 90 High-Density Wind witnesses (30 Wind-RL + 30 Wind-RL-TSALNS + 30 Calm-TSALNS)
    for gz_path in sorted(wind_w_dir.glob("*.json.gz")):
        stem = gz_path.name.replace(".json.gz", "")
        for suffix, is_wind in [("_wind_rl_tsalns", True), ("_wind_rl", True), ("_calm_tsalns", False)]:
            if stem.endswith(suffix):
                m = stem[: -len(suffix)]
                raw = load_raw_txt(ROOT / "data" / "wind_hd_test" / f"{m}.txt")
                w_cfg = manifest["hd_instances"][m]["wind_W_dyn"] if is_wind else make_calm_wind_dict()
                with gzip.open(gz_path, "rt") as f:
                    sol = json.load(f)
                aud = audit_solution_zero_tol(raw, sol, w_cfg)
                checked += 1
                max_cov = max(max_cov, aud["max_cov_excess"])
                max_eng = max(max_eng, aud["max_energy_excess"])
                max_dur = max(max_dur, aud["max_dur_excess"])
                if not aud["feasible"]:
                    errors.append((str(gz_path), aud["issues"]))
                break

    report = {
        "total_witnesses_audited": checked,
        "zero_tolerance_errors": errors,
        "all_strictly_feasible": len(errors) == 0,
        "max_coverage_excess_m": max_cov,
        "max_battery_excess": max_eng,
        "max_duration_excess_min": max_dur,
    }
    (ROOT / "results" / "GLOBAL_AUDIT_RECEIPT.json").write_text(json.dumps(report, indent=2) + "\n")
    print("GLOBAL AUDIT RECEIPT:", json.dumps(report, indent=2))
    assert not errors, f"Audit failed: {errors}"
    return report


def generate_figures():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 300,
    })

    # --- Figure 1: Calm-120 Performance vs Author Baseline & Paper Table 1 ---
    with (CALM_RES / "calm_120_groups.csv").open() as f:
        c_groups = list(csv.DictReader(f))

    groups = [r["group"] for r in c_groups]
    gap_vs_p2ig = [float(r["hyb_vs_p2ig_avg_pct"]) for r in c_groups]
    gap_vs_paper = [float(r["hyb_vs_paper_avg_pct"]) for r in c_groups]
    t_rl = [float(r["calm_rl_time"]) for r in c_groups]
    t_hyb = [float(r["calm_rl_tsalns_time"]) for r in c_groups]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    x = np.arange(len(groups))
    w = 0.38
    ax1.bar(x - w / 2, gap_vs_p2ig, w, label="Calm-RL-TSALNS vs Author Code (P2-ImproveGuard)", color="#1f77b4")
    ax1.bar(x + w / 2, gap_vs_paper, w, label="Calm-RL-TSALNS vs Paper Table 1 Printed", color="#2ca02c", alpha=0.85)
    ax1.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, rotation=35, ha="right")
    ax1.set_ylabel("Relative Cost Difference (%) [Negative = Better]")
    ax1.set_title("(a) Solution Quality on 120 Official Calm-Air Instances")
    ax1.legend(frameon=True, fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    ax2.plot(x, t_rl, "o-", linewidth=2.0, color="#ff7f0e", label="Calm-RL (Pure Neural Route Gen)")
    ax2.plot(x, t_hyb, "s-", linewidth=2.0, color="#1f77b4", label="Calm-RL-TSALNS (Hybrid)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, rotation=35, ha="right")
    ax2.set_ylabel("Average Runtime per Run (s)")
    ax2.set_title("(b) Computational Scaling Across Instance Sizes")
    ax2.legend(frameon=True, fontsize=8.5)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_calm_120_comparison.png", dpi=300)
    plt.close(fig)

    # --- Figure 2: High-Density Dynamic-Wind Performance (8_120, 10_150, 12_180) ---
    with (WIND_RES / "wind_hd_groups.csv").open() as f:
        w_groups = list(csv.DictReader(f))

    g_labels = [r["group"] for r in w_groups]
    xg = np.arange(len(g_labels))
    bw = 0.14

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6))
    series_total = [
        ("Calm-TSALNS (in Wind)", "wind_exec_calm_tsalns_cost", "#d62728"),
        ("Calm-RL (in Wind)", "wind_exec_calm_rl_cost", "#ff9896"),
        ("Calm-TSALNS (w=0 Calm)", "calm_world_tsalns_cost", "#7f7f7f"),
        ("Wind-TSALNS (No RL)", "wind_tsalns_cost", "#9467bd"),
        ("Wind-RL (Pure RL)", "wind_rl_cost", "#2ca02c"),
        ("Wind-RL-TSALNS (Ours)", "wind_rl_tsalns_cost", "#1f77b4"),
    ]
    for idx, (lbl, key, col) in enumerate(series_total):
        vals = [float(r[key]) for r in w_groups]
        ax1.bar(xg + (idx - 2.5) * bw, vals, bw, label=lbl, color=col)
    ax1.set_xticks(xg)
    ax1.set_xticklabels([f"{g}\n({g.split('_')[1]} targets)" for g in g_labels])
    ax1.set_ylabel("Average Total System Cost (RMB)")
    ax1.set_title("(a) Total System Cost on High-Density Dynamic-Wind Maps")
    ax1.legend(frameon=True, fontsize=8.0, ncol=2)
    ax1.grid(axis="y", alpha=0.3)

    series_fly = [
        ("Calm-TSALNS (in Wind)", "wind_exec_calm_tsalns_fly_cost", "#d62728"),
        ("Calm-RL (in Wind)", "wind_exec_calm_rl_fly_cost", "#ff9896"),
        ("Calm-TSALNS (w=0 Calm)", "calm_world_tsalns_fly_cost", "#7f7f7f"),
        ("Wind-TSALNS (No RL)", "wind_tsalns_fly_cost", "#9467bd"),
        ("Wind-RL (Pure RL)", "wind_rl_fly_cost", "#2ca02c"),
        ("Wind-RL-TSALNS (Ours)", "wind_rl_tsalns_fly_cost", "#1f77b4"),
    ]
    for idx, (lbl, key, col) in enumerate(series_fly):
        vals = [float(r[key]) for r in w_groups]
        ax2.bar(xg + (idx - 2.5) * bw, vals, bw, label=lbl, color=col)
    ax2.set_xticks(xg)
    ax2.set_xticklabels([f"{g}\n({g.split('_')[1]} targets)" for g in g_labels])
    ax2.set_ylabel("Pure Cruise Flight Cost (RMB)")
    ax2.set_title("(b) Pure Flight Cost (Isolating Tailwind vs Headwind Effect)")
    ax2.legend(frameon=True, fontsize=8.0, ncol=2)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_wind_hd_performance.png", dpi=300)
    plt.close(fig)

    # --- Figure 3: Target Density Sweep & Aerodynamic Tailwind Utilization ---
    with (WIND_RES / "density_sweep.csv").open() as f:
        sw_rows = list(csv.DictReader(f))

    densities = [30, 60, 90, 120, 150, 180]
    rel_wind_rl_vs_calm_exec = []
    rel_hyb_vs_calm_exec = []
    rel_hyb_vs_calm_world = []
    rel_wrl_vs_calm_world = []

    for d in densities:
        sub = [r for r in sw_rows if int(r["n_targets"]) == d]
        c_w0 = np.mean([float(r["calm_world_tsalns"]) for r in sub])
        c_we = np.mean([float(r["wind_exec_calm_tsalns"]) for r in sub])
        w_rl = np.mean([float(r["wind_rl"]) for r in sub])
        w_hy = np.mean([float(r["wind_rl_tsalns"]) for r in sub])
        rel_wind_rl_vs_calm_exec.append((w_rl - c_we) / c_we * 100.0)
        rel_hyb_vs_calm_exec.append((w_hy - c_we) / c_we * 100.0)
        rel_wrl_vs_calm_world.append((w_rl - c_w0) / c_w0 * 100.0)
        rel_hyb_vs_calm_world.append((w_hy - c_w0) / c_w0 * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))
    ax1.plot(densities, rel_wind_rl_vs_calm_exec, "o--", linewidth=2.0, color="#2ca02c", label="Wind-RL vs Calm-TSALNS (in Wind)")
    ax1.plot(densities, rel_hyb_vs_calm_exec, "s-", linewidth=2.2, color="#1f77b4", label="Wind-RL-TSALNS vs Calm-TSALNS (in Wind)")
    ax1.plot(densities, rel_wrl_vs_calm_world, "^--", linewidth=1.8, color="#ff7f0e", label="Wind-RL vs Calm-TSALNS (w=0 Calm World)")
    ax1.plot(densities, rel_hyb_vs_calm_world, "d-", linewidth=2.0, color="#9467bd", label="Wind-RL-TSALNS vs Calm-TSALNS (w=0 Calm World)")
    ax1.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    ax1.set_xlabel("Number of Inspection Targets (|J|)")
    ax1.set_ylabel("Relative Total Cost Change (%) [Negative = Savings]")
    ax1.set_title("(a) Target Density Amplifies Tailwind Exploitation")
    ax1.legend(frameon=True, fontsize=8.2)
    ax1.grid(alpha=0.3)

    methods_aer = ["Calm-TSALNS\n(in Wind)", "Calm-RL\n(in Wind)", "Wind-TSALNS", "Wind-RL\n(Pure RL)", "Wind-RL-TSALNS\n(Hybrid)"]
    tur_vals = [
        np.mean([float(r["tur_calm_tsalns"]) * 100 for r in w_groups]),
        np.mean([float(r["tur_calm_rl"]) * 100 for r in w_groups]),
        np.mean([float(r["tur_wind_tsalns"]) * 100 for r in w_groups]),
        np.mean([float(r["tur_wind_rl"]) * 100 for r in w_groups]),
        np.mean([float(r["tur_wind_rl_tsalns"]) * 100 for r in w_groups]),
    ]
    with (WIND_RES / "wind_hd_30_maps.csv").open() as f:
        m30 = list(csv.DictReader(f))
    hw_vals = [
        np.mean([float(r["headwind_calm_tsalns"]) * 100 for r in m30]),
        np.mean([float(r["headwind_calm_rl"]) * 100 for r in m30]),
        np.mean([float(r["headwind_wind_tsalns"]) * 100 for r in m30]),
        np.mean([float(r["headwind_wind_rl"]) * 100 for r in m30]),
        np.mean([float(r["headwind_wind_rl_tsalns"]) * 100 for r in m30]),
    ]
    xm = np.arange(len(methods_aer))
    ax2.bar(xm - 0.18, tur_vals, 0.35, label="Tailwind-Assisted Distance (%)", color="#2ca02c")
    ax2.bar(xm + 0.18, hw_vals, 0.35, label="Strong Headwind (>1.5 m/s) Distance (%)", color="#d62728")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(methods_aer, fontsize=8.5)
    ax2.set_ylabel("Percentage of Total Flight Distance (%)")
    ax2.set_title("(b) Tailwind Utilization & Strong-Headwind Avoidance")
    ax2.legend(frameon=True, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_tailwind_and_density_sweep.png", dpi=300)
    plt.close(fig)

    # --- Figure 4: Spatiotemporal Wind Field & Route Showcase on 8_120_1 ---
    manifest = json.loads(MANIFEST_PATH.read_text())
    m_name = "8_120_1"
    raw = load_raw_txt(ROOT / "data" / "wind_hd_test" / f"{m_name}.txt")
    w_cfg = manifest["hd_instances"][m_name]["wind_W_dyn"]
    area = manifest["hd_instances"][m_name]["area_size"]
    with gzip.open(WIND_RES / "witnesses" / f"{m_name}_wind_rl_tsalns.json.gz", "rt") as f:
        sol_w = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.5))
    gx = np.linspace(500, area - 500, 16)
    gy = np.linspace(500, area - 500, 16)
    GX, GY = np.meshgrid(gx, gy)

    for ax, t_snap, title in [
        (ax1, 10.0, f"(a) Early Mission Wind Field (t = 10 min) & Opened Stations"),
        (ax2, 65.0, f"(b) Shifted Wind Field (t = 65 min) & Wind-RL-TSALNS Routes"),
    ]:
        U = np.zeros_like(GX)
        V = np.zeros_like(GY)
        for i in range(GX.shape[0]):
            for j in range(GX.shape[1]):
                wx, wy = query_wind_py(w_cfg, float(GX[i, j]), float(GY[i, j]), t_snap)
                U[i, j] = wx
                V[i, j] = wy
        spd = np.hypot(U, V)
        q = ax.quiver(GX / 1000.0, GY / 1000.0, U, V, spd, cmap="YlGnBu", alpha=0.65, scale=55)
        plt.colorbar(q, ax=ax, fraction=0.045, pad=0.03, label="Wind Speed (m/s)")

        # Plot targets
        txs = [t["x"] / 1000.0 for t in raw["targets"].values()]
        tys = [t["y"] / 1000.0 for t in raw["targets"].values()]
        ax.scatter(txs, tys, s=18, c="#333333", alpha=0.8, label="Inspection Targets (120)", zorder=3)

        # Plot stations & routes on right panel
        colors_st = plt.cm.tab10(np.linspace(0, 1, len(raw["stations"])))
        for si, st in enumerate(raw["stations"]):
            kind = sol_w["station_types"][si]
            sx, sy = st["x"] / 1000.0, st["y"] / 1000.0
            if kind == 0:
                ax.scatter([sx], [sy], marker="^", s=70, facecolors="none", edgecolors="gray", zorder=4)
            elif kind == 1:
                ax.scatter([sx], [sy], marker="^", s=105, color="#ff7f0e", edgecolors="black", zorder=5)
            else:
                ax.scatter([sx], [sy], marker="^", s=135, color="#d62728", edgecolors="black", zorder=5)

            if ax is ax2 and kind > 0:
                for di in (0, 1):
                    for trip in sol_w["routes"][si][di]:
                        if not trip:
                            continue
                        pts = [(sx, sy)] + [(raw["targets"][nid]["x"] / 1000.0, raw["targets"][nid]["y"] / 1000.0) for nid in trip] + [(sx, sy)]
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        ls = "-" if di == 0 else "--"
                        ax.plot(xs, ys, linestyle=ls, linewidth=1.1, color=colors_st[si], alpha=0.85, zorder=4)

        ax.set_xlim(0, area / 1000.0)
        ax.set_ylim(0, area / 1000.0)
        ax.set_xlabel("X Coordinate (km)")
        ax.set_ylabel("Y Coordinate (km)")
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_wind_trajectory_showcase.png", dpi=300)
    plt.close(fig)
    print("Generated all 4 publication figures in:", FIG_DIR)


if __name__ == "__main__":
    run_global_witness_audit()
    generate_figures()
