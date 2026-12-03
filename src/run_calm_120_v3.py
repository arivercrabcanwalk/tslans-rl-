"""
v3 Official 120-Map x 5-Seed Calm-Air Benchmark (`run_calm_120_v3.py`):
  1. `Calm-RL v3` (100% Pure RL: `8x D4` + `4x Poppy` + `LEHD-Subgraph` + `B=128 POMO` + `EAS-Emb` + `ET-SGBS v3`,
     STRICTLY ZERO local search, ZERO 2-opt, ZERO relocate/swap, ZERO ALNS, ZERO MIP!)
  2. `Calm-RL-TSALNS v3` (Hybrid RL physical trajectory constructor/reconstructor + Localized Ruin +
     Symmetry-Free Complete Clique `Trip-SPP` across 3^S station configurations)

Evaluates all 120 official Liu et al. (EJOR 2026) instances x 5 seeds (`0..4` = 600 runs per method).
Every single run (1,200/1,200) is verified by `independent_auditor.audit_solution_zero_tol` (`tol = 0.0`).
"""
import concurrent.futures
import csv
import gzip
import json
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

from env_wrapper_v3 import FastEnvV3, make_calm_wind_dict
from independent_auditor import audit_solution_zero_tol, load_raw_txt
from rl_policy_v3 import DroneRoutePolicyV3
from solvers_v3 import solve_pure_rl_v3, solve_rl_tsalns_v3, train_rl_policy_v3
from lrphsd.problem import read_instance as read_liu_instance

OFFICIAL_INST_DIR = LIU_ROOT / "solver" / "external" / "LRPHSD" / "data" / "Instances_Alg"
MAPS_CSV = LIU_ROOT / "evidence" / "maps.csv"
GROUPS_CSV = LIU_ROOT / "evidence" / "groups.csv"
V1_GROUPS_CSV = ROOT / "results" / "calm_120" / "calm_120_groups.csv"
V2_GROUPS_CSV = ROOT / "results" / "v2_calm_120" / "calm_120_groups.csv"
V2_MAPS_CSV = ROOT / "results" / "v2_calm_120" / "calm_120_maps.csv"
CKPT_PATH = ROOT / "checkpoints" / "calm_policy_v3.pt"
DYLIB_R6 = (ROOT / "native" / "libr6kernel.so") if (ROOT / "native" / "libr6kernel.so").exists() else (ROOT / "native" / "libr6kernel.dylib")
OUT_DIR = ROOT / "results" / "v3_calm_120"

GROUPS_ORDER = [
    "3_10", "3_15", "3_20", "4_20", "4_25", "4_30",
    "5_35", "6_50", "7_65", "8_80", "9_95", "10_110",
]


def eval_single_map(map_name):
    torch.set_num_threads(1)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    policy = DroneRoutePolicyV3(
        d_model=ckpt["d_model"],
        n_heads=ckpt.get("n_heads", 4),
        n_layers=ckpt.get("n_layers", 4),
        n_pop_heads=ckpt.get("n_pop_heads", 4),
        wind_aware=False,
    )
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()

    txt_path = OFFICIAL_INST_DIR / f"{map_name}.txt"
    raw = load_raw_txt(txt_path)
    liu_ins = read_liu_instance(txt_path)
    env = FastEnvV3(raw, make_calm_wind_dict())

    pure_costs, pure_times = [], []
    best_pure_sol, best_pure_cost = None, 1e18

    hyb_costs, hyb_times = [], []
    best_hyb_sol, best_hyb_cost = None, 1e18

    n_tg = env.n_targets
    ruin_rounds = 8 if n_tg <= 60 else 12
    eas_it = 0 if n_tg < 25 else 4

    for s in range(5):
        sol_p, meta_p = solve_pure_rl_v3(
            env,
            policy,
            n_screen_configs=12,
            n_deep_configs=2,
            n_pomo_rollouts=128,
            eas_iters=eas_it,
            use_et_sgbs=True,
            seed=s,
        )
        assert meta_p["local_search_calls"] == 0
        aud_p = audit_solution_zero_tol(raw, sol_p, make_calm_wind_dict())
        assert aud_p["feasible"], f"Pure-RL v3 infeasible on {map_name} s{s}: {aud_p['issues']}"
        pure_costs.append(aud_p["cost"])
        pure_times.append(meta_p["elapsed_seconds"])
        if aud_p["cost"] < best_pure_cost:
            best_pure_cost = aud_p["cost"]
            best_pure_sol = sol_p

        sol_h, meta_h = solve_rl_tsalns_v3(
            env,
            policy,
            ruin_rounds=ruin_rounds,
            init_pomo_rollouts=24,
            ruin_batch_size=16,
            max_deep_configs=2,
            seed=s,
            liu_ins=liu_ins,
            r6_lib_path=DYLIB_R6,
        )
        aud_h = audit_solution_zero_tol(raw, sol_h, make_calm_wind_dict())
        assert aud_h["feasible"], f"RL-TSALNS v3 infeasible on {map_name} s{s}: {aud_h['issues']}"
        hyb_costs.append(aud_h["cost"])
        hyb_times.append(meta_h["elapsed_seconds"])
        if aud_h["cost"] < best_hyb_cost:
            best_hyb_cost = aud_h["cost"]
            best_hyb_sol = sol_h

    return {
        "map": map_name,
        "group": "_".join(map_name.split("_")[:2]),
        "pure_rl_avg": statistics.mean(pure_costs),
        "pure_rl_best": min(pure_costs),
        "pure_rl_time": statistics.mean(pure_times),
        "pure_rl_runs": pure_costs,
        "rl_tsalns_avg": statistics.mean(hyb_costs),
        "rl_tsalns_best": min(hyb_costs),
        "rl_tsalns_time": statistics.mean(hyb_times),
        "rl_tsalns_runs": hyb_costs,
        "best_pure_sol": best_pure_sol,
        "best_hyb_sol": best_hyb_sol,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not CKPT_PATH.exists():
        print("=== Training Calm-RL v3 Policy ===", flush=True)
        torch.set_num_threads(6)
        train_rl_policy_v3(wind_aware=False, save_path=CKPT_PATH, n_steps=800, maps_per_step=3, group_rollouts=64, seed=2026)

    with MAPS_CSV.open() as f:
        ref_maps = {r["map"]: r for r in csv.DictReader(f)}
    with GROUPS_CSV.open() as f:
        ref_groups = {r["group"]: r for r in csv.DictReader(f)}

    v1_groups = {}
    if V1_GROUPS_CSV.exists():
        with V1_GROUPS_CSV.open() as f:
            v1_groups = {r["group"]: r for r in csv.DictReader(f)}
    v2_groups = {}
    if V2_GROUPS_CSV.exists():
        with V2_GROUPS_CSV.open() as f:
            v2_groups = {r["group"]: r for r in csv.DictReader(f)}
    v2_maps = {}
    if V2_MAPS_CSV.exists():
        with V2_MAPS_CSV.open() as f:
            v2_maps = {r["map"]: r for r in csv.DictReader(f)}

    all_maps = [f"{g}_{i}" for g in GROUPS_ORDER for i in range(1, 11)]
    t0 = time.perf_counter()
    results = {}
    workers = int(os.environ.get("WORKERS", str(min(36, os.cpu_count() or 4))))
    print(f"Running v3 Calm-120 benchmark across {len(all_maps)} maps x 5 seeds with {workers} workers...", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(eval_single_map, m): m for m in all_maps}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results[res["map"]] = res
            done += 1
            if done % 20 == 0 or done == len(all_maps):
                print(f"  Completed {done}/{len(all_maps)} maps ({time.perf_counter()-t0:.1f}s)", flush=True)

    sol_dir = OUT_DIR / "witnesses"
    sol_dir.mkdir(exist_ok=True)
    map_rows = []
    for m in all_maps:
        r = results[m]
        rm = ref_maps[m]
        with gzip.open(sol_dir / f"{m}_pure_rl_v3.json.gz", "wt") as gz:
            json.dump(r["best_pure_sol"], gz)
        with gzip.open(sol_dir / f"{m}_rl_tsalns_v3.json.gz", "wt") as gz:
            json.dump(r["best_hyb_sol"], gz)
        v2_rl_m = float(v2_maps[m]["calm_rl_v2_avg"]) if m in v2_maps else float("nan")
        v2_hy_m = float(v2_maps[m]["calm_rl_tsalns_v2_avg"]) if m in v2_maps else float("nan")
        map_rows.append({
            "map": m,
            "group": r["group"],
            "paper_avg": float(rm["paper_avg"]),
            "paper_best": float(rm["paper_best"]),
            "p2_improveguard_avg": float(rm["new_avg"]),
            "p2_improveguard_best": float(rm["new_best"]),
            "calm_rl_v2_avg": v2_rl_m,
            "calm_rl_v3_avg": r["pure_rl_avg"],
            "calm_rl_v3_best": r["pure_rl_best"],
            "calm_rl_v3_time": r["pure_rl_time"],
            "calm_rl_tsalns_v2_avg": v2_hy_m,
            "calm_rl_tsalns_v3_avg": r["rl_tsalns_avg"],
            "calm_rl_tsalns_v3_best": r["rl_tsalns_best"],
            "calm_rl_tsalns_v3_time": r["rl_tsalns_time"],
        })

    with (OUT_DIR / "calm_120_maps.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(map_rows[0].keys()))
        w.writeheader()
        w.writerows(map_rows)

    group_rows = []
    print("\n=== V3 CALM-120 GROUP SUMMARY (12 GROUPS x 10 MAPS x 5 SEEDS) ===")
    print(f"{'Group':>6} | {'PaperAvg':>8} | {'PaperBst':>8} | {'P2IG_Avg':>8} | {'RL_v1':>7} | {'RL_v2':>7} | {'RL_v3':>7} | {'RLv3Bst':>7} | {'Hyb_v2':>7} | {'Hyb_v3':>7} | {'Hybv3Bst':>8}")
    for g in GROUPS_ORDER:
        sub = [x for x in map_rows if x["group"] == g]
        pa = float(ref_groups[g]["paper_avg"])
        pb = float(ref_groups[g]["paper_best"])
        ig_a = float(ref_groups[g]["new_avg"])
        ig_b = float(ref_groups[g]["new_best"])
        v1_rl = float(v1_groups[g]["calm_rl_avg"]) if g in v1_groups else float("nan")
        v1_hy = float(v1_groups[g]["calm_rl_tsalns_avg"]) if g in v1_groups else float("nan")
        v2_rl = float(v2_groups[g]["calm_rl_v2_avg"]) if g in v2_groups else float("nan")
        v2_hy = float(v2_groups[g]["calm_rl_tsalns_v2_avg"]) if g in v2_groups else float("nan")

        rl_a = statistics.mean(x["calm_rl_v3_avg"] for x in sub)
        rl_b = statistics.mean(x["calm_rl_v3_best"] for x in sub)
        rl_t = statistics.mean(x["calm_rl_v3_time"] for x in sub)
        hy_a = statistics.mean(x["calm_rl_tsalns_v3_avg"] for x in sub)
        hy_b = statistics.mean(x["calm_rl_tsalns_v3_best"] for x in sub)
        hy_t = statistics.mean(x["calm_rl_tsalns_v3_time"] for x in sub)
        group_rows.append({
            "group": g,
            "paper_avg": pa,
            "paper_best": pb,
            "p2_improveguard_avg": ig_a,
            "p2_improveguard_best": ig_b,
            "calm_rl_v1_avg": v1_rl,
            "calm_rl_v2_avg": v2_rl,
            "calm_rl_v3_avg": rl_a,
            "calm_rl_v3_best": rl_b,
            "calm_rl_v3_time": rl_t,
            "calm_rl_tsalns_v1_avg": v1_hy,
            "calm_rl_tsalns_v2_avg": v2_hy,
            "calm_rl_tsalns_v3_avg": hy_a,
            "calm_rl_tsalns_v3_best": hy_b,
            "calm_rl_tsalns_v3_time": hy_t,
            "pure_rl_v3_vs_p2ig_pct": (rl_a - ig_a) / ig_a * 100.0,
            "pure_rl_v3_vs_paper_pct": (rl_a - pa) / pa * 100.0,
            "hyb_v3_vs_p2ig_pct": (hy_a - ig_a) / ig_a * 100.0,
            "hyb_v3_vs_paper_pct": (hy_a - pa) / pa * 100.0,
        })
        print(f"{g:>6} | {pa:8.2f} | {pb:8.2f} | {ig_a:8.2f} | {v1_rl:7.2f} | {v2_rl:7.2f} | {rl_a:7.2f} | {rl_b:7.2f} | {v2_hy:7.2f} | {hy_a:7.2f} | {hy_b:8.2f}")

    with (OUT_DIR / "calm_120_groups.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
        w.writeheader()
        w.writerows(group_rows)

    mean_pa = statistics.mean(x["paper_avg"] for x in group_rows)
    mean_pb = statistics.mean(x["paper_best"] for x in group_rows)
    mean_ig = statistics.mean(x["p2_improveguard_avg"] for x in group_rows)
    mean_rl1 = statistics.mean(x["calm_rl_v1_avg"] for x in group_rows) if v1_groups else float("nan")
    mean_rl2 = statistics.mean(x["calm_rl_v2_avg"] for x in group_rows) if v2_groups else float("nan")
    mean_rl3 = statistics.mean(x["calm_rl_v3_avg"] for x in group_rows)
    mean_rl3_b = statistics.mean(x["calm_rl_v3_best"] for x in group_rows)
    mean_hy1 = statistics.mean(x["calm_rl_tsalns_v1_avg"] for x in group_rows) if v1_groups else float("nan")
    mean_hy2 = statistics.mean(x["calm_rl_tsalns_v2_avg"] for x in group_rows) if v2_groups else float("nan")
    mean_hy3 = statistics.mean(x["calm_rl_tsalns_v3_avg"] for x in group_rows)
    mean_hy3_b = statistics.mean(x["calm_rl_tsalns_v3_best"] for x in group_rows)

    hyb_wins_ig = sum(x["calm_rl_tsalns_v3_avg"] <= x["p2_improveguard_avg"] + 1e-7 for x in group_rows)
    hyb_wins_pa = sum(x["calm_rl_tsalns_v3_avg"] <= x["paper_avg"] + 0.005 for x in group_rows)
    hyb_wins_pb = sum(x["calm_rl_tsalns_v3_avg"] <= x["paper_best"] + 0.005 for x in group_rows)
    pure_wins_ig = sum(x["calm_rl_v3_avg"] <= x["p2_improveguard_avg"] + 1e-7 for x in group_rows)
    pure_wins_pa = sum(x["calm_rl_v3_avg"] <= x["paper_avg"] + 0.005 for x in group_rows)
    map_wins_ig = sum(x["calm_rl_tsalns_v3_avg"] <= x["p2_improveguard_avg"] + 1e-7 for x in map_rows)
    pure_map_wins_ig = sum(x["calm_rl_v3_avg"] <= x["p2_improveguard_avg"] + 1e-7 for x in map_rows)

    print("-" * 116)
    print(f"OVERALL| {mean_pa:8.2f} | {mean_pb:8.2f} | {mean_ig:8.2f} | {mean_rl1:7.2f} | {mean_rl2:7.2f} | {mean_rl3:7.2f} | {mean_rl3_b:7.2f} | {mean_hy2:7.2f} | {mean_hy3:7.2f} | {mean_hy3_b:8.2f}")
    print(
        f"Pure RL v3 wins: {pure_wins_ig}/12 groups ({pure_map_wins_ig}/120 maps) vs P2IG, {pure_wins_pa}/12 vs PaperAvg | "
        f"Hyb v3 wins: {hyb_wins_ig}/12 ({map_wins_ig}/120 maps) vs P2IG, {hyb_wins_pa}/12 vs PaperAvg, {hyb_wins_pb}/12 vs PaperBest!"
    )

    summary = {
        "overall_paper_avg": mean_pa,
        "overall_paper_best": mean_pb,
        "overall_p2_improveguard_avg": mean_ig,
        "overall_calm_rl_v1_avg": mean_rl1,
        "overall_calm_rl_v2_avg": mean_rl2,
        "overall_calm_rl_v3_avg": mean_rl3,
        "overall_calm_rl_v3_best": mean_rl3_b,
        "overall_calm_rl_tsalns_v1_avg": mean_hy1,
        "overall_calm_rl_tsalns_v2_avg": mean_hy2,
        "overall_calm_rl_tsalns_v3_avg": mean_hy3,
        "overall_calm_rl_tsalns_v3_best": mean_hy3_b,
        "overall_calm_rl_v3_time_s": statistics.mean(x["calm_rl_v3_time"] for x in group_rows),
        "overall_calm_rl_tsalns_v3_time_s": statistics.mean(x["calm_rl_tsalns_v3_time"] for x in group_rows),
        "pure_rl_v3_group_wins_vs_p2ig": pure_wins_ig,
        "pure_rl_v3_group_wins_vs_paper_avg": pure_wins_pa,
        "pure_rl_v3_map_wins_vs_p2ig": pure_map_wins_ig,
        "hyb_v3_group_wins_vs_p2ig": hyb_wins_ig,
        "hyb_v3_group_wins_vs_paper_avg": hyb_wins_pa,
        "hyb_v3_group_wins_vs_paper_best": hyb_wins_pb,
        "hyb_v3_map_wins_vs_p2ig": map_wins_ig,
        "wall_seconds_total": time.perf_counter() - t0,
        "zero_tolerance_feasible_runs": len(map_rows) * 10,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
