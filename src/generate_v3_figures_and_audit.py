"""
Standalone Zero-Tolerance Witness Audit + Statistical Tests + v1->v2->v3 Breakthrough Figures (300 DPI).
Verifies EVERY compressed v3 witness on disk at `tol = 0.0` using stdlib-only `independent_auditor.py`.
"""
import csv
import gzip
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
LIU_ROOT = ROOT / "liu_ref" if (ROOT / "liu_ref").exists() else (ROOT.parent / "liu_tsalns_reproduction")
sys.path.insert(0, str(ROOT / "src"))

from env_wrapper_v3 import make_calm_wind_dict
from independent_auditor import (
    WIND_QUAD_STEPS,
    audit_solution_zero_tol,
    execute_with_safe_recourse,
    load_raw_txt,
    query_wind_py,
)

OFFICIAL_DIR = LIU_ROOT / "solver" / "external" / "LRPHSD" / "data" / "Instances_Alg"
V1_CALM = ROOT / "results" / "calm_120"
V2_CALM = ROOT / "results" / "v2_calm_120"
V3_CALM = ROOT / "results" / "v3_calm_120"
V1_WIND = ROOT / "results" / "wind_hd"
V2_WIND = ROOT / "results" / "v2_wind_hd"
V3_WIND = ROOT / "results" / "v3_wind_hd"
FIG_DIR = ROOT / "figures"
MANIFEST_PATH = ROOT / "data" / "TEST_MANIFEST.json"


def run_v3_witness_audit():
    manifest = json.loads(MANIFEST_PATH.read_text())
    checked = 0
    errors = []
    max_cov = -1e9
    max_eng = -1e9
    max_dur = -1e9

    # 1. All 240 v3 Calm-120 witnesses
    for gz_path in sorted((V3_CALM / "witnesses").glob("*.json.gz")):
        stem = gz_path.name.replace(".json.gz", "")
        for suffix in ("_pure_rl_v3", "_rl_tsalns_v3"):
            if stem.endswith(suffix):
                m = stem[: -len(suffix)]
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
                break

    # 2. All 120 v3 Wind-HD witnesses
    for gz_path in sorted((V3_WIND / "witnesses").glob("*.json.gz")):
        stem = gz_path.name.replace(".json.gz", "")
        for suffix, is_wind in [
            ("_wind_rl_tsalns_v3", True),
            ("_wind_rl_v3", True),
            ("_calm_rl_v3", False),
            ("_calm_tsalns", False),
        ]:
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

    receipt = {
        "version": "v3",
        "total_witnesses_audited": checked,
        "zero_tolerance_errors": errors,
        "all_strictly_feasible": len(errors) == 0,
        "max_coverage_excess_m": max_cov,
        "max_battery_excess": max_eng,
        "max_duration_excess_min": max_dur,
    }
    (ROOT / "results" / "V3_GLOBAL_AUDIT_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("V3 GLOBAL AUDIT RECEIPT:", json.dumps(receipt, indent=2))
    assert not errors, f"v3 zero-tolerance audit failed: {errors}"
    return receipt


def _safe_wilcoxon_p(x, y):
    diffs = [a - b for a, b in zip(x, y) if abs(a - b) > 1e-12]
    if len(diffs) < 2:
        return 1.0
    return float(wilcoxon(x, y, alternative="less").pvalue)


def compute_comparison_and_figures():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 300,
    })

    with (V3_CALM / "calm_120_maps.csv").open() as f:
        c3_maps = list(csv.DictReader(f))
    with (V3_CALM / "calm_120_groups.csv").open() as f:
        c3_groups = list(csv.DictReader(f))
    c1_maps = {}
    if (V1_CALM / "calm_120_maps.csv").exists():
        with (V1_CALM / "calm_120_maps.csv").open() as f:
            c1_maps = {r["map"]: r for r in csv.DictReader(f)}
    c2_maps = {}
    if (V2_CALM / "calm_120_maps.csv").exists():
        with (V2_CALM / "calm_120_maps.csv").open() as f:
            c2_maps = {r["map"]: r for r in csv.DictReader(f)}

    with (V3_WIND / "wind_hd_30_maps.csv").open() as f:
        w3_maps = list(csv.DictReader(f))
    with (V3_WIND / "wind_hd_groups.csv").open() as f:
        w3_groups = list(csv.DictReader(f))
    w1_maps = {}
    if (V1_WIND / "wind_hd_30_maps.csv").exists():
        with (V1_WIND / "wind_hd_30_maps.csv").open() as f:
            w1_maps = {r["map"]: r for r in csv.DictReader(f)}
    w2_maps = {}
    if (V2_WIND / "wind_hd_30_maps.csv").exists():
        with (V2_WIND / "wind_hd_30_maps.csv").open() as f:
            w2_maps = {r["map"]: r for r in csv.DictReader(f)}

    stats_out = {
        "calm_120": {
            "pure_rl_v3_mean": statistics.mean(float(r["calm_rl_v3_avg"]) for r in c3_groups),
            "pure_rl_v3_best_mean": statistics.mean(float(r["calm_rl_v3_best"]) for r in c3_groups),
            "rl_tsalns_v3_mean": statistics.mean(float(r["calm_rl_tsalns_v3_avg"]) for r in c3_groups),
            "rl_tsalns_v3_best_mean": statistics.mean(float(r["calm_rl_tsalns_v3_best"]) for r in c3_groups),
            "p2_improveguard_mean": statistics.mean(float(r["p2_improveguard_avg"]) for r in c3_groups),
            "paper_table1_avg_mean": statistics.mean(float(r["paper_avg"]) for r in c3_groups),
            "paper_table1_best_mean": statistics.mean(float(r["paper_best"]) for r in c3_groups),
            "p_pure_v3_lt_p2ig": _safe_wilcoxon_p(
                [float(r["calm_rl_v3_avg"]) for r in c3_maps],
                [float(r["p2_improveguard_avg"]) for r in c3_maps],
            ),
            "p_pure_v3_lt_paper_avg": _safe_wilcoxon_p(
                [float(r["calm_rl_v3_avg"]) for r in c3_maps],
                [float(r["paper_avg"]) for r in c3_maps],
            ),
            "p_hyb_v3_lt_p2ig": _safe_wilcoxon_p(
                [float(r["calm_rl_tsalns_v3_avg"]) for r in c3_maps],
                [float(r["p2_improveguard_avg"]) for r in c3_maps],
            ),
            "p_hyb_v3_lt_paper_avg": _safe_wilcoxon_p(
                [float(r["calm_rl_tsalns_v3_avg"]) for r in c3_maps],
                [float(r["paper_avg"]) for r in c3_maps],
            ),
            "p_hyb_v3_lt_paper_best": _safe_wilcoxon_p(
                [float(r["calm_rl_tsalns_v3_avg"]) for r in c3_maps],
                [float(r["paper_best"]) for r in c3_maps],
            ),
        },
        "wind_hd_30": {
            "wind_rl_v3_mean": statistics.mean(float(r["wind_rl_v3_cost"]) for r in w3_maps),
            "wind_rl_tsalns_v3_mean": statistics.mean(float(r["wind_rl_tsalns_v3_cost"]) for r in w3_maps),
            "calm_tsalns_w0_mean": statistics.mean(float(r["calm_world_tsalns_cost"]) for r in w3_maps),
            "calm_tsalns_in_wind_mean": statistics.mean(float(r["wind_exec_calm_tsalns_cost"]) for r in w3_maps),
            "wind_tsalns_mean": statistics.mean(float(r["wind_tsalns_cost"]) for r in w3_maps),
            "tur_wind_rl_v3_pct": statistics.mean(float(r["tur_wind_rl_v3"]) * 100.0 for r in w3_maps),
            "tur_wind_rl_tsalns_v3_pct": statistics.mean(float(r["tur_wind_rl_tsalns_v3"]) * 100.0 for r in w3_maps),
            "true_gust_total_swaps_wind_rl_v3": sum(int(r["true_gust_wind_rl_v3_swaps"]) for r in w3_maps),
            "true_gust_total_swaps_wind_hyb_v3": sum(int(r["true_gust_wind_rl_tsalns_v3_swaps"]) for r in w3_maps),
            "p_wind_rl_v3_lt_wind_tsalns": _safe_wilcoxon_p(
                [float(r["wind_rl_v3_cost"]) for r in w3_maps],
                [float(r["wind_tsalns_cost"]) for r in w3_maps],
            ),
            "p_wind_rl_v3_lt_calm_tsalns_w0": _safe_wilcoxon_p(
                [float(r["wind_rl_v3_cost"]) for r in w3_maps],
                [float(r["calm_world_tsalns_cost"]) for r in w3_maps],
            ),
            "p_wind_hyb_v3_lt_calm_tsalns_w0": _safe_wilcoxon_p(
                [float(r["wind_rl_tsalns_v3_cost"]) for r in w3_maps],
                [float(r["calm_world_tsalns_cost"]) for r in w3_maps],
            ),
        },
    }
    if c1_maps:
        stats_out["calm_120"]["pure_rl_v1_mean"] = statistics.mean(float(c1_maps[r["map"]]["calm_rl_avg"]) for r in c3_maps)
        stats_out["calm_120"]["rl_tsalns_v1_mean"] = statistics.mean(float(c1_maps[r["map"]]["calm_rl_tsalns_avg"]) for r in c3_maps)
    if c2_maps:
        stats_out["calm_120"]["pure_rl_v2_mean"] = statistics.mean(float(c2_maps[r["map"]]["calm_rl_v2_avg"]) for r in c3_maps)
        stats_out["calm_120"]["rl_tsalns_v2_mean"] = statistics.mean(float(c2_maps[r["map"]]["calm_rl_tsalns_v2_avg"]) for r in c3_maps)
        stats_out["calm_120"]["p_pure_v3_lt_v2"] = _safe_wilcoxon_p(
            [float(r["calm_rl_v3_avg"]) for r in c3_maps],
            [float(c2_maps[r["map"]]["calm_rl_v2_avg"]) for r in c3_maps],
        )
        stats_out["calm_120"]["p_hyb_v3_lt_v2"] = _safe_wilcoxon_p(
            [float(r["calm_rl_tsalns_v3_avg"]) for r in c3_maps],
            [float(c2_maps[r["map"]]["calm_rl_tsalns_v2_avg"]) for r in c3_maps],
        )
    if w1_maps:
        stats_out["wind_hd_30"]["wind_rl_v1_mean"] = statistics.mean(float(w1_maps[r["map"]]["wind_rl_cost"]) for r in w3_maps)
        stats_out["wind_hd_30"]["wind_rl_tsalns_v1_mean"] = statistics.mean(float(w1_maps[r["map"]]["wind_rl_tsalns_cost"]) for r in w3_maps)
    if w2_maps:
        stats_out["wind_hd_30"]["wind_rl_v2_mean"] = statistics.mean(float(w2_maps[r["map"]]["wind_rl_v2_cost"]) for r in w3_maps)
        stats_out["wind_hd_30"]["wind_rl_tsalns_v2_mean"] = statistics.mean(float(w2_maps[r["map"]]["wind_rl_tsalns_v2_cost"]) for r in w3_maps)
        stats_out["wind_hd_30"]["p_wind_rl_v3_lt_v2"] = _safe_wilcoxon_p(
            [float(r["wind_rl_v3_cost"]) for r in w3_maps],
            [float(w2_maps[r["map"]]["wind_rl_v2_cost"]) for r in w3_maps],
        )
        stats_out["wind_hd_30"]["p_wind_hyb_v3_lt_v2"] = _safe_wilcoxon_p(
            [float(r["wind_rl_tsalns_v3_cost"]) for r in w3_maps],
            [float(w2_maps[r["map"]]["wind_rl_tsalns_v2_cost"]) for r in w3_maps],
        )
        stats_out["wind_hd_30"]["wind_rl_v3_wins_vs_v2"] = sum(
            float(r["wind_rl_v3_cost"]) < float(w2_maps[r["map"]]["wind_rl_v2_cost"]) - 1e-6 for r in w3_maps
        )
        stats_out["wind_hd_30"]["wind_hyb_v3_wins_vs_v2"] = sum(
            float(r["wind_rl_tsalns_v3_cost"]) < float(w2_maps[r["map"]]["wind_rl_tsalns_v2_cost"]) - 1e-6 for r in w3_maps
        )

    (ROOT / "results" / "V1_V2_V3_COMPARISON.json").write_text(json.dumps(stats_out, indent=2) + "\n")
    print("V1 vs V2 vs V3 COMPARISON:", json.dumps(stats_out, indent=2))

    # --- Figure 1: Calm-120 v1 -> v2 -> v3 Evolution ---
    groups = [r["group"] for r in c3_groups]
    x = np.arange(len(groups))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7))

    rl_v1_g = [(float(r["calm_rl_v1_avg"]) - float(r["p2_improveguard_avg"])) / float(r["p2_improveguard_avg"]) * 100.0 for r in c3_groups]
    rl_v2_g = [(float(r["calm_rl_v2_avg"]) - float(r["p2_improveguard_avg"])) / float(r["p2_improveguard_avg"]) * 100.0 for r in c3_groups]
    rl_v3_g = [(float(r["calm_rl_v3_avg"]) - float(r["p2_improveguard_avg"])) / float(r["p2_improveguard_avg"]) * 100.0 for r in c3_groups]
    ax1.bar(x - 0.25, rl_v1_g, 0.25, label="Pure Calm-RL v1", color="#ffbb78")
    ax1.bar(x, rl_v2_g, 0.25, label="Pure Calm-RL v2", color="#ff7f0e")
    ax1.bar(x + 0.25, rl_v3_g, 0.25, label="Pure Calm-RL v3 (D4xPoppy + LEHD + EAS + SGBS)", color="#d62728")
    ax1.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, rotation=35, ha="right")
    ax1.set_ylabel("Gap vs Author Code P2-ImproveGuard (%) [Lower = Better]")
    ax1.set_title("(a) Method 1 Evolution: Pure RL (Strict Zero Local Search)")
    ax1.legend(frameon=True, fontsize=8.0)
    ax1.grid(axis="y", alpha=0.3)

    hy_v1_pa = [(float(r["calm_rl_tsalns_v1_avg"]) - float(r["paper_avg"])) / float(r["paper_avg"]) * 100.0 for r in c3_groups]
    hy_v2_pa = [(float(r["calm_rl_tsalns_v2_avg"]) - float(r["paper_avg"])) / float(r["paper_avg"]) * 100.0 for r in c3_groups]
    hy_v3_pa = [(float(r["calm_rl_tsalns_v3_avg"]) - float(r["paper_avg"])) / float(r["paper_avg"]) * 100.0 for r in c3_groups]
    ax2.bar(x - 0.25, hy_v1_pa, 0.25, label="Calm-RL-TSALNS v1 vs Paper Table 1", color="#aec7e8")
    ax2.bar(x, hy_v2_pa, 0.25, label="Calm-RL-TSALNS v2 vs Paper Table 1", color="#1f77b4")
    ax2.bar(x + 0.25, hy_v3_pa, 0.25, label="Calm-RL-TSALNS v3 vs Paper Table 1", color="#2ca02c")
    ax2.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, rotation=35, ha="right")
    ax2.set_ylabel("Relative Cost vs Paper Table 1 Avg (%) [Negative = Better]")
    ax2.set_title("(b) Method 2 Evolution: Hybrid RL-TSALNS + Exact Clique SPP")
    ax2.legend(frameon=True, fontsize=8.0)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v3_fig1_calm_evolution.png", dpi=300)
    plt.close(fig)

    # --- Figure 2: High-Density Dynamic-Wind v1 -> v2 -> v3 Breakthrough ---
    g_labels = [r["group"] for r in w3_groups]
    xg = np.arange(len(g_labels))
    bw = 0.095
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8))

    series_w = [
        ("Calm-TSALNS (in Wind)", "wind_exec_calm_tsalns_cost", "#d62728"),
        ("Calm-TSALNS (w=0)", "calm_world_tsalns_cost", "#7f7f7f"),
        ("Wind-TSALNS (No RL)", "wind_tsalns_cost", "#9467bd"),
        ("Pure Wind-RL v1", "v1_wind_rl_cost", "#c7e9c0"),
        ("Pure Wind-RL v2", "v2_wind_rl_cost", "#74c476"),
        ("Pure Wind-RL v3", "wind_rl_v3_cost", "#006d2c"),
        ("Wind-RL-TSALNS v1", "v1_wind_rl_tsalns_cost", "#c6dbef"),
        ("Wind-RL-TSALNS v2", "v2_wind_rl_tsalns_cost", "#6baed6"),
        ("Wind-RL-TSALNS v3", "wind_rl_tsalns_v3_cost", "#08519c"),
    ]
    for idx, (lbl, key, col) in enumerate(series_w):
        vals = [float(r[key]) for r in w3_groups]
        ax1.bar(xg + (idx - 4.0) * bw, vals, bw, label=lbl, color=col)
    ax1.set_xticks(xg)
    ax1.set_xticklabels([f"{g}\n({g.split('_')[1]} targets)" for g in g_labels])
    ax1.set_ylabel("Average Total System Cost (RMB)")
    ax1.set_title("(a) Dynamic-Wind Total System Cost: v1 -> v2 -> v3")
    ax1.legend(frameon=True, fontsize=7.4, ncol=2)
    ax1.grid(axis="y", alpha=0.3)

    m_names = ["Calm-TSALNS\n(in Wind)", "Wind-TSALNS", "Pure Wind-RL\nv3", "Wind-RL-TSALNS\nv3"]
    tur_v = [
        np.mean([float(r["tur_calm_tsalns"]) * 100 for r in w3_maps]),
        np.mean([float(r["tur_wind_tsalns"]) * 100 for r in w3_maps]),
        np.mean([float(r["tur_wind_rl_v3"]) * 100 for r in w3_maps]),
        np.mean([float(r["tur_wind_rl_tsalns_v3"]) * 100 for r in w3_maps]),
    ]
    hw_v = [
        np.mean([float(r["headwind_calm_tsalns"]) * 100 for r in w3_maps]),
        np.mean([float(r["headwind_wind_tsalns"]) * 100 for r in w3_maps]),
        np.mean([float(r["headwind_wind_rl_v3"]) * 100 for r in w3_maps]),
        np.mean([float(r["headwind_wind_rl_tsalns_v3"]) * 100 for r in w3_maps]),
    ]
    xm = np.arange(len(m_names))
    ax2.bar(xm - 0.18, tur_v, 0.35, label="Tailwind-Assisted Distance (%)", color="#2ca02c")
    ax2.bar(xm + 0.18, hw_v, 0.35, label="Strong Headwind (>1.5 m/s) Distance (%)", color="#d62728")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_names)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Share of Total Flight Distance (%)")
    ax2.set_title("(b) v3 Aerodynamic Surfing vs Headwind Avoidance")
    ax2.legend(frameon=True, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v3_fig2_wind_evolution.png", dpi=300)
    plt.close(fig)

    # --- Figure 3: v3 Target-Density Sweep Crossover ---
    with (V3_WIND / "density_sweep.csv").open() as f:
        sw = list(csv.DictReader(f))
    dens = [30, 60, 90, 120, 150, 180]
    wrl_vs_c0, whyb_vs_c0, wrl_vs_cw, whyb_vs_cw = [], [], [], []
    for d in dens:
        sub = [r for r in sw if int(r["n_targets"]) == d]
        c0 = np.mean([float(r["calm_world_tsalns"]) for r in sub])
        cw = np.mean([float(r["wind_exec_calm_tsalns"]) for r in sub])
        wr = np.mean([float(r["wind_rl_v3"]) for r in sub])
        wh = np.mean([float(r["wind_rl_tsalns_v3"]) for r in sub])
        wrl_vs_cw.append((wr - cw) / cw * 100.0)
        whyb_vs_cw.append((wh - cw) / cw * 100.0)
        wrl_vs_c0.append((wr - c0) / c0 * 100.0)
        whyb_vs_c0.append((wh - c0) / c0 * 100.0)

    fig, ax = plt.subplots(1, 1, figsize=(7.6, 4.6))
    ax.plot(dens, wrl_vs_cw, "o--", linewidth=2.0, color="#2ca02c", label="Pure Wind-RL v3 vs Calm-TSALNS (in Wind)")
    ax.plot(dens, whyb_vs_cw, "s-", linewidth=2.3, color="#1f77b4", label="Wind-RL-TSALNS v3 vs Calm-TSALNS (in Wind)")
    ax.plot(dens, wrl_vs_c0, "^--", linewidth=2.0, color="#ff7f0e", label="Pure Wind-RL v3 vs Calm-TSALNS (w=0 Zero-Wind)")
    ax.plot(dens, whyb_vs_c0, "d-", linewidth=2.3, color="#9467bd", label="Wind-RL-TSALNS v3 vs Calm-TSALNS (w=0 Zero-Wind)")
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1.1)
    ax.set_xlabel("Number of Inspection Targets (|J|)")
    ax.set_ylabel("Relative Total Cost Difference (%) [Negative = Lower Cost]")
    ax.set_title("v3 Target-Density Scaling: Wind-RL & Wind-RL-TSALNS Beat Zero-Wind Baselines")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v3_fig3_density_crossover_v3.png", dpi=300)
    plt.close(fig)

    # --- Figure 4: v3 Policy Validation Convergence Curves ---
    import torch

    calm_ck = ROOT / "checkpoints" / "calm_policy_v3.pt"
    wind_ck = ROOT / "checkpoints" / "wind_policy_v3.pt"
    if calm_ck.exists() and wind_ck.exists():
        ck_c = torch.load(calm_ck, map_location="cpu", weights_only=False)
        ck_w = torch.load(wind_ck, map_location="cpu", weights_only=False)
        hc = ck_c.get("history", [])
        hw = ck_w.get("history", [])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

        sc = [pt["step"] for pt in hc]
        vc = [pt["val_d4xpop32_cost"] for pt in hc]
        bc = np.minimum.accumulate(vc)
        ax1.plot(sc, vc, "o-", color="#1f77b4", alpha=0.65, linewidth=1.6, label="Validation Cost (D4xPoppy-32)")
        ax1.plot(sc, bc, "--", color="#d62728", linewidth=2.1, label=f"Best Envelope (Min = {min(vc):.2f})")
        ax1.set_xlabel("REINFORCE Training Step")
        ax1.set_ylabel("Validation Objective (RMB)")
        ax1.set_title("(a) Calm-RL v3 Validation Convergence (Seeds 50200..50205)")
        ax1.legend(frameon=True, fontsize=8.5)
        ax1.grid(alpha=0.3)

        sw_s = [pt["step"] for pt in hw]
        vw = [pt["val_d4xpop32_cost"] for pt in hw]
        bw_v = np.minimum.accumulate(vw)
        ax2.plot(sw_s, vw, "s-", color="#2ca02c", alpha=0.65, linewidth=1.6, label="Validation Cost (Poppy-32)")
        ax2.plot(sw_s, bw_v, "--", color="#d62728", linewidth=2.1, label=f"Best Envelope (Min = {min(vw):.2f})")
        ax2.set_xlabel("REINFORCE Training Step")
        ax2.set_ylabel("Validation Objective (RMB)")
        ax2.set_title("(b) Wind-RL v3 Validation Convergence (Seeds 50600..50605)")
        ax2.legend(frameon=True, fontsize=8.5)
        ax2.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(FIG_DIR / "v3_fig4_training_curves.png", dpi=300)
        plt.close(fig)

    # --- Figure 5: 3-Panel Aerodynamic Tailwind-Surfing vs Headwind Route Showcase ---
    manifest = json.loads(MANIFEST_PATH.read_text())
    m_show = "8_120_10"
    raw_s = load_raw_txt(ROOT / "data" / "wind_hd_test" / f"{m_show}.txt")
    w_dyn_s = manifest["hd_instances"][m_show]["wind_W_dyn"]
    area_s = manifest["hd_instances"][m_show]["area_size"]

    with gzip.open(V3_WIND / "witnesses" / f"{m_show}_calm_tsalns.json.gz", "rt") as f:
        sol_cts_raw = json.load(f)
    exec_cts = execute_with_safe_recourse(raw_s, sol_cts_raw, w_dyn_s)
    sol_cts_exec = exec_cts["executed_solution"]

    with gzip.open(V3_WIND / "witnesses" / f"{m_show}_wind_rl_v3.json.gz", "rt") as f:
        sol_wrl_s = json.load(f)
    aud_wrl_s = audit_solution_zero_tol(raw_s, sol_wrl_s, w_dyn_s)

    with gzip.open(V3_WIND / "witnesses" / f"{m_show}_wind_rl_tsalns_v3.json.gz", "rt") as f:
        sol_whyb_s = json.load(f)
    aud_whyb_s = audit_solution_zero_tol(raw_s, sol_whyb_s, w_dyn_s)

    gx = np.linspace(600, area_s - 600, 15)
    gy = np.linspace(600, area_s - 600, 15)
    GX, GY = np.meshgrid(gx, gy)
    U = np.zeros_like(GX)
    V = np.zeros_like(GY)
    for i in range(GX.shape[0]):
        for j in range(GX.shape[1]):
            wx, wy = query_wind_py(w_dyn_s, float(GX[i, j]), float(GY[i, j]), 40.0)
            U[i, j] = wx
            V[i, j] = wy

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.3))
    panels = [
        (axes[0], sol_cts_exec, f"(a) Calm-TSALNS Executed in Wind\nCost = {exec_cts['cost']:.2f} RMB (Extra Swaps = {exec_cts['recourse_extra_swaps']})"),
        (axes[1], sol_wrl_s, f"(b) Method 1: Pure Wind-RL v3 (0 Local Search)\nCost = {aud_wrl_s['cost']:.2f} RMB (-{exec_cts['cost']-aud_wrl_s['cost']:.2f} RMB)"),
        (axes[2], sol_whyb_s, f"(c) Method 2: Wind-RL-TSALNS v3\nCost = {aud_whyb_s['cost']:.2f} RMB (-{exec_cts['cost']-aud_whyb_s['cost']:.2f} RMB)"),
    ]

    for ax, sol_p, p_title in panels:
        ax.quiver(GX / 1000.0, GY / 1000.0, U, V, color="#9ecae1", alpha=0.65, scale=60, zorder=1)
        txs = [t["x"] / 1000.0 for t in raw_s["targets"].values()]
        tys = [t["y"] / 1000.0 for t in raw_s["targets"].values()]
        ax.scatter(txs, tys, s=15, c="#333333", alpha=0.75, zorder=3)

        tw_d, tot_d, hw_d = 0.0, 0.0, 0.0
        for si, st in enumerate(raw_s["stations"]):
            kind = sol_p["station_types"][si]
            sx, sy = st["x"] / 1000.0, st["y"] / 1000.0
            if kind == 0:
                ax.scatter([sx], [sy], marker="^", s=65, facecolors="none", edgecolors="#888888", zorder=4)
                continue
            mk_col = "#ff7f0e" if kind == 1 else "#1f77b4"
            ax.scatter([sx], [sy], marker="^", s=115, color=mk_col, edgecolors="black", zorder=6)

            for di in (0, 1):
                t_cur = 0.0
                for trip in sol_p["routes"][si][di]:
                    if not trip:
                        continue
                    seq = [st] + [raw_s["targets"][nid] for nid in trip] + [st]
                    for idx_leg, (a, b) in enumerate(zip(seq, seq[1:])):
                        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
                        d = float(np.hypot(dx, dy))
                        if d > 0.0:
                            ux, uy = dx / d, dy / d
                            ds = d / WIND_QUAD_STEPS
                            w_par_sum = 0.0
                            for kq in range(WIND_QUAD_STEPS):
                                mx = a["x"] + (kq + 0.5) * ds * ux
                                my = a["y"] + (kq + 0.5) * ds * uy
                                wx, wy = query_wind_py(w_dyn_s, mx, my, t_cur)
                                wp = wx * ux + wy * uy
                                w_par_sum += wp
                                wp2 = max(1e-6, 225.0 - ((wx * wx + wy * wy) - wp * wp))
                                vg = wp + float(np.sqrt(wp2))
                                tot_d += ds
                                if wp > 0.0:
                                    tw_d += ds
                                if wp < -1.5:
                                    hw_d += ds
                                t_cur += ds / (60.0 * vg)
                            mean_wp = w_par_sum / WIND_QUAD_STEPS
                            seg_col = "#1b9e77" if mean_wp > 0.15 else ("#d95f02" if mean_wp < -1.2 else "#e6ab02")
                            lw = 1.35 if mean_wp > 0.15 else (1.45 if mean_wp < -1.2 else 1.0)
                            ax.plot(
                                [a["x"] / 1000.0, b["x"] / 1000.0],
                                [a["y"] / 1000.0, b["y"] / 1000.0],
                                color=seg_col,
                                linewidth=lw,
                                alpha=0.86,
                                zorder=4,
                            )
                        if idx_leg < len(trip):
                            t_cur += b["service"]

        tur_pct = 100.0 * tw_d / max(tot_d, 1e-9)
        hw_pct = 100.0 * hw_d / max(tot_d, 1e-9)
        ax.text(
            0.03,
            0.03,
            f"TUR: {tur_pct:.1f}% | Headwind: {hw_pct:.1f}%",
            transform=ax.transAxes,
            fontsize=8.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.88, edgecolor="#cccccc"),
            zorder=7,
        )
        ax.set_xlim(0, area_s / 1000.0)
        ax.set_ylim(0, area_s / 1000.0)
        ax.set_xlabel("X Coordinate (km)")
        ax.set_ylabel("Y Coordinate (km)")
        ax.set_title(p_title, fontsize=10.0)

    from matplotlib.lines import Line2D
    legend_els = [
        Line2D([0], [0], color="#1b9e77", lw=2.0, label="Tailwind-Surfing Leg (w_par > +0.15 m/s)"),
        Line2D([0], [0], color="#e6ab02", lw=1.6, label="Crosswind / Neutral Leg"),
        Line2D([0], [0], color="#d95f02", lw=2.0, label="Strong Headwind Leg (w_par < -1.2 m/s)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#1f77b4", markeredgecolor="k", markersize=9, label="Opened DABS (1 LD + 1 SD)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#ff7f0e", markeredgecolor="k", markersize=8, label="Opened SABS (1 SD)"),
    ]
    fig.legend(handles=legend_els, loc="lower center", ncol=5, frameon=True, fontsize=8.6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(FIG_DIR / "v3_fig5_aerodynamic_route_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Generated v3 figures in", FIG_DIR)


if __name__ == "__main__":
    run_v3_witness_audit()
    compute_comparison_and_figures()
