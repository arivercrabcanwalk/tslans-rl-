"""
Standalone Zero-Tolerance Witness Audit + Statistical Tests + v1-vs-v2 Breakthrough Figures (300 DPI).
Verifies EVERY compressed v2 witness on disk at `tol = 0.0` using stdlib-only `independent_auditor.py`.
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

from env_wrapper import make_calm_wind_dict
from independent_auditor import audit_solution_zero_tol, load_raw_txt

OFFICIAL_DIR = LIU_ROOT / "solver" / "external" / "LRPHSD" / "data" / "Instances_Alg"
V1_CALM = ROOT / "results" / "calm_120"
V2_CALM = ROOT / "results" / "v2_calm_120"
V1_WIND = ROOT / "results" / "wind_hd"
V2_WIND = ROOT / "results" / "v2_wind_hd"
FIG_DIR = ROOT / "figures"
MANIFEST_PATH = ROOT / "data" / "TEST_MANIFEST.json"


def run_v2_witness_audit():
    manifest = json.loads(MANIFEST_PATH.read_text())
    checked = 0
    errors = []
    max_cov = -1e9
    max_eng = -1e9
    max_dur = -1e9

    # 1. All 240 v2 Calm-120 witnesses
    for gz_path in sorted((V2_CALM / "witnesses").glob("*.json.gz")):
        stem = gz_path.name.replace(".json.gz", "")
        for suffix in ("_pure_rl_v2", "_rl_tsalns_v2"):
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

    # 2. All 120 v2 Wind-HD witnesses
    for gz_path in sorted((V2_WIND / "witnesses").glob("*.json.gz")):
        stem = gz_path.name.replace(".json.gz", "")
        for suffix, is_wind in [
            ("_wind_rl_tsalns_v2", True),
            ("_wind_rl_v2", True),
            ("_calm_rl_v2", False),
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
        "version": "v2",
        "total_witnesses_audited": checked,
        "zero_tolerance_errors": errors,
        "all_strictly_feasible": len(errors) == 0,
        "max_coverage_excess_m": max_cov,
        "max_battery_excess": max_eng,
        "max_duration_excess_min": max_dur,
    }
    (ROOT / "results" / "V2_GLOBAL_AUDIT_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("V2 GLOBAL AUDIT RECEIPT:", json.dumps(receipt, indent=2))
    assert not errors, f"v2 zero-tolerance audit failed: {errors}"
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

    with (V2_CALM / "calm_120_maps.csv").open() as f:
        c2_maps = list(csv.DictReader(f))
    with (V2_CALM / "calm_120_groups.csv").open() as f:
        c2_groups = list(csv.DictReader(f))
    c1_maps = {}
    if (V1_CALM / "calm_120_maps.csv").exists():
        with (V1_CALM / "calm_120_maps.csv").open() as f:
            c1_maps = {r["map"]: r for r in csv.DictReader(f)}

    with (V2_WIND / "wind_hd_30_maps.csv").open() as f:
        w2_maps = list(csv.DictReader(f))
    with (V2_WIND / "wind_hd_groups.csv").open() as f:
        w2_groups = list(csv.DictReader(f))
    w1_maps = {}
    if (V1_WIND / "wind_hd_30_maps.csv").exists():
        with (V1_WIND / "wind_hd_30_maps.csv").open() as f:
            w1_maps = {r["map"]: r for r in csv.DictReader(f)}

    # Statistical tests
    stats_out = {
        "calm_120": {
            "pure_rl_v2_mean": statistics.mean(float(r["calm_rl_v2_avg"]) for r in c2_groups),
            "pure_rl_v2_best_mean": statistics.mean(float(r["calm_rl_v2_best"]) for r in c2_groups),
            "rl_tsalns_v2_mean": statistics.mean(float(r["calm_rl_tsalns_v2_avg"]) for r in c2_groups),
            "rl_tsalns_v2_best_mean": statistics.mean(float(r["calm_rl_tsalns_v2_best"]) for r in c2_groups),
            "p2_improveguard_mean": statistics.mean(float(r["p2_improveguard_avg"]) for r in c2_groups),
            "paper_table1_avg_mean": statistics.mean(float(r["paper_avg"]) for r in c2_groups),
            "paper_table1_best_mean": statistics.mean(float(r["paper_best"]) for r in c2_groups),
            "p_hyb_v2_lt_p2ig": _safe_wilcoxon_p(
                [float(r["calm_rl_tsalns_v2_avg"]) for r in c2_maps],
                [float(r["p2_improveguard_avg"]) for r in c2_maps],
            ),
            "p_hyb_v2_lt_paper": _safe_wilcoxon_p(
                [float(r["calm_rl_tsalns_v2_avg"]) for r in c2_maps],
                [float(r["paper_avg"]) for r in c2_maps],
            ),
        },
        "wind_hd_30": {
            "wind_rl_v2_mean": statistics.mean(float(r["wind_rl_v2_cost"]) for r in w2_maps),
            "wind_rl_tsalns_v2_mean": statistics.mean(float(r["wind_rl_tsalns_v2_cost"]) for r in w2_maps),
            "calm_tsalns_w0_mean": statistics.mean(float(r["calm_world_tsalns_cost"]) for r in w2_maps),
            "calm_tsalns_in_wind_mean": statistics.mean(float(r["wind_exec_calm_tsalns_cost"]) for r in w2_maps),
            "wind_tsalns_mean": statistics.mean(float(r["wind_tsalns_cost"]) for r in w2_maps),
            "tur_wind_rl_v2_pct": statistics.mean(float(r["tur_wind_rl_v2"]) * 100.0 for r in w2_maps),
            "tur_wind_rl_tsalns_v2_pct": statistics.mean(float(r["tur_wind_rl_tsalns_v2"]) * 100.0 for r in w2_maps),
            "true_gust_total_swaps_wind_rl_v2": sum(int(r["true_gust_wind_rl_v2_swaps"]) for r in w2_maps),
            "true_gust_total_swaps_wind_hyb_v2": sum(int(r["true_gust_wind_rl_tsalns_v2_swaps"]) for r in w2_maps),
            "p_wind_rl_v2_lt_wind_tsalns": _safe_wilcoxon_p(
                [float(r["wind_rl_v2_cost"]) for r in w2_maps],
                [float(r["wind_tsalns_cost"]) for r in w2_maps],
            ),
            "p_wind_rl_v2_lt_calm_tsalns_w0": _safe_wilcoxon_p(
                [float(r["wind_rl_v2_cost"]) for r in w2_maps],
                [float(r["calm_world_tsalns_cost"]) for r in w2_maps],
            ),
            "p_wind_hyb_v2_lt_calm_tsalns_w0": _safe_wilcoxon_p(
                [float(r["wind_rl_tsalns_v2_cost"]) for r in w2_maps],
                [float(r["calm_world_tsalns_cost"]) for r in w2_maps],
            ),
        },
    }
    if c1_maps:
        stats_out["calm_120"]["pure_rl_v1_mean"] = statistics.mean(float(c1_maps[r["map"]]["calm_rl_avg"]) for r in c2_maps)
        stats_out["calm_120"]["rl_tsalns_v1_mean"] = statistics.mean(float(c1_maps[r["map"]]["calm_rl_tsalns_avg"]) for r in c2_maps)
        stats_out["calm_120"]["p_pure_v2_lt_v1"] = _safe_wilcoxon_p(
            [float(r["calm_rl_v2_avg"]) for r in c2_maps],
            [float(c1_maps[r["map"]]["calm_rl_avg"]) for r in c2_maps],
        )
        stats_out["calm_120"]["p_hyb_v2_lt_v1"] = _safe_wilcoxon_p(
            [float(r["calm_rl_tsalns_v2_avg"]) for r in c2_maps],
            [float(c1_maps[r["map"]]["calm_rl_tsalns_avg"]) for r in c2_maps],
        )
    if w1_maps:
        stats_out["wind_hd_30"]["wind_rl_v1_mean"] = statistics.mean(float(w1_maps[r["map"]]["wind_rl_cost"]) for r in w2_maps)
        stats_out["wind_hd_30"]["wind_rl_tsalns_v1_mean"] = statistics.mean(float(w1_maps[r["map"]]["wind_rl_tsalns_cost"]) for r in w2_maps)
        stats_out["wind_hd_30"]["p_wind_rl_v2_lt_v1"] = _safe_wilcoxon_p(
            [float(r["wind_rl_v2_cost"]) for r in w2_maps],
            [float(w1_maps[r["map"]]["wind_rl_cost"]) for r in w2_maps],
        )
        stats_out["wind_hd_30"]["p_wind_hyb_v2_lt_v1"] = _safe_wilcoxon_p(
            [float(r["wind_rl_tsalns_v2_cost"]) for r in w2_maps],
            [float(w1_maps[r["map"]]["wind_rl_tsalns_cost"]) for r in w2_maps],
        )

    (ROOT / "results" / "V1_VS_V2_COMPARISON.json").write_text(json.dumps(stats_out, indent=2) + "\n")
    print("V1 VS V2 COMPARISON:", json.dumps(stats_out, indent=2))

    # --- Figure 1: Calm-120 v1 vs v2 Breakthrough ---
    groups = [r["group"] for r in c2_groups]
    x = np.arange(len(groups))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))

    rl_v1_gap = [(float(r["calm_rl_v1_avg"]) - float(r["p2_improveguard_avg"])) / float(r["p2_improveguard_avg"]) * 100.0 for r in c2_groups]
    rl_v2_gap = [(float(r["calm_rl_v2_avg"]) - float(r["p2_improveguard_avg"])) / float(r["p2_improveguard_avg"]) * 100.0 for r in c2_groups]
    ax1.bar(x - 0.19, rl_v1_gap, 0.36, label="Pure Calm-RL v1", color="#ff9896")
    ax1.bar(x + 0.19, rl_v2_gap, 0.36, label="Pure Calm-RL v2 (ICAM + POMO-64 + ET-SGBS)", color="#d62728")
    ax1.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, rotation=35, ha="right")
    ax1.set_ylabel("Gap vs Author Code P2-ImproveGuard (%) [Lower = Better]")
    ax1.set_title("(a) Method 1 Breakthrough: Pure RL (Zero Local Search)")
    ax1.legend(frameon=True, fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    hy_v1_pa = [(float(r["calm_rl_tsalns_v1_avg"]) - float(r["paper_avg"])) / float(r["paper_avg"]) * 100.0 for r in c2_groups]
    hy_v2_pa = [(float(r["calm_rl_tsalns_v2_avg"]) - float(r["paper_avg"])) / float(r["paper_avg"]) * 100.0 for r in c2_groups]
    hy_v2_ig = [(float(r["calm_rl_tsalns_v2_avg"]) - float(r["p2_improveguard_avg"])) / float(r["p2_improveguard_avg"]) * 100.0 for r in c2_groups]
    ax2.bar(x - 0.25, hy_v1_pa, 0.25, label="Calm-RL-TSALNS v1 vs Paper Table 1", color="#9ecae1")
    ax2.bar(x, hy_v2_pa, 0.25, label="Calm-RL-TSALNS v2 vs Paper Table 1", color="#1f77b4")
    ax2.bar(x + 0.25, hy_v2_ig, 0.25, label="Calm-RL-TSALNS v2 vs P2-ImproveGuard", color="#2ca02c")
    ax2.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, rotation=35, ha="right")
    ax2.set_ylabel("Relative Cost Difference (%) [Negative = Beats Baseline]")
    ax2.set_title("(b) Method 2 Breakthrough: Hybrid RL-TSALNS + Exact Trip-SPP")
    ax2.legend(frameon=True, fontsize=8.0)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v2_fig1_calm_breakthrough.png", dpi=300)
    plt.close(fig)

    # --- Figure 2: High-Density Dynamic-Wind v1 vs v2 Breakthrough ---
    g_labels = [r["group"] for r in w2_groups]
    xg = np.arange(len(g_labels))
    bw = 0.12
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8))

    series_w = [
        ("Calm-TSALNS (in Wind)", "wind_exec_calm_tsalns_cost", "#d62728"),
        ("Calm-TSALNS (w=0 Calm)", "calm_world_tsalns_cost", "#7f7f7f"),
        ("Wind-TSALNS (No RL)", "wind_tsalns_cost", "#9467bd"),
        ("Pure Wind-RL v1", "v1_wind_rl_cost", "#98df8a"),
        ("Pure Wind-RL v2", "wind_rl_v2_cost", "#2ca02c"),
        ("Wind-RL-TSALNS v1", "v1_wind_rl_tsalns_cost", "#aec7e8"),
        ("Wind-RL-TSALNS v2", "wind_rl_tsalns_v2_cost", "#1f77b4"),
    ]
    for idx, (lbl, key, col) in enumerate(series_w):
        vals = [float(r[key]) for r in w2_groups]
        ax1.bar(xg + (idx - 3.0) * bw, vals, bw, label=lbl, color=col)
    ax1.set_xticks(xg)
    ax1.set_xticklabels([f"{g}\n({g.split('_')[1]} targets)" for g in g_labels])
    ax1.set_ylabel("Average Total System Cost (RMB)")
    ax1.set_title("(a) Dynamic-Wind Total System Cost: v1 vs v2")
    ax1.legend(frameon=True, fontsize=7.8, ncol=2)
    ax1.grid(axis="y", alpha=0.3)

    # Aerodynamic TUR & Headwind comparison
    m_names = ["Calm-TSALNS\n(in Wind)", "Wind-TSALNS", "Pure Wind-RL\nv2", "Wind-RL-TSALNS\nv2"]
    tur_v = [
        np.mean([float(r["tur_calm_tsalns"]) * 100 for r in w2_maps]),
        np.mean([float(r["tur_wind_tsalns"]) * 100 for r in w2_maps]),
        np.mean([float(r["tur_wind_rl_v2"]) * 100 for r in w2_maps]),
        np.mean([float(r["tur_wind_rl_tsalns_v2"]) * 100 for r in w2_maps]),
    ]
    hw_v = [
        np.mean([float(r["headwind_calm_tsalns"]) * 100 for r in w2_maps]),
        np.mean([float(r["headwind_wind_tsalns"]) * 100 for r in w2_maps]),
        np.mean([float(r["headwind_wind_rl_v2"]) * 100 for r in w2_maps]),
        np.mean([float(r["headwind_wind_rl_tsalns_v2"]) * 100 for r in w2_maps]),
    ]
    xm = np.arange(len(m_names))
    ax2.bar(xm - 0.18, tur_v, 0.35, label="Tailwind-Assisted Distance (%)", color="#2ca02c")
    ax2.bar(xm + 0.18, hw_v, 0.35, label="Strong Headwind (>1.5 m/s) Distance (%)", color="#d62728")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_names)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Share of Total Flight Distance (%)")
    ax2.set_title("(b) v2 Tailwind Surfing vs Headwind Avoidance")
    ax2.legend(frameon=True, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v2_fig2_wind_breakthrough.png", dpi=300)
    plt.close(fig)

    # --- Figure 3: v2 Target-Density Sweep Crossover ---
    with (V2_WIND / "density_sweep.csv").open() as f:
        sw = list(csv.DictReader(f))
    dens = [30, 60, 90, 120, 150, 180]
    wrl_vs_c0, whyb_vs_c0, wrl_vs_cw, whyb_vs_cw = [], [], [], []
    for d in dens:
        sub = [r for r in sw if int(r["n_targets"]) == d]
        c0 = np.mean([float(r["calm_world_tsalns"]) for r in sub])
        cw = np.mean([float(r["wind_exec_calm_tsalns"]) for r in sub])
        wr = np.mean([float(r["wind_rl_v2"]) for r in sub])
        wh = np.mean([float(r["wind_rl_tsalns_v2"]) for r in sub])
        wrl_vs_cw.append((wr - cw) / cw * 100.0)
        whyb_vs_cw.append((wh - cw) / cw * 100.0)
        wrl_vs_c0.append((wr - c0) / c0 * 100.0)
        whyb_vs_c0.append((wh - c0) / c0 * 100.0)

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.6))
    ax.plot(dens, wrl_vs_cw, "o--", linewidth=2.0, color="#2ca02c", label="Pure Wind-RL v2 vs Calm-TSALNS (in Wind)")
    ax.plot(dens, whyb_vs_cw, "s-", linewidth=2.3, color="#1f77b4", label="Wind-RL-TSALNS v2 vs Calm-TSALNS (in Wind)")
    ax.plot(dens, wrl_vs_c0, "^--", linewidth=2.0, color="#ff7f0e", label="Pure Wind-RL v2 vs Calm-TSALNS (w=0 Zero-Wind)")
    ax.plot(dens, whyb_vs_c0, "d-", linewidth=2.3, color="#9467bd", label="Wind-RL-TSALNS v2 vs Calm-TSALNS (w=0 Zero-Wind)")
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1.1)
    ax.set_xlabel("Number of Inspection Targets (|J|)")
    ax.set_ylabel("Relative Total Cost Difference (%) [Negative = Lower Cost]")
    ax.set_title("v2 Target-Density Scaling: Both Wind-RL Methods Beat Zero-Wind Baselines")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v2_fig3_density_crossover.png", dpi=300)
    plt.close(fig)
    print("Generated v2 figures in", FIG_DIR)


if __name__ == "__main__":
    run_v2_witness_audit()
    compute_comparison_and_figures()
