"""
Evaluates BOTH Calm-Air RL Methods across all 120 Official Liu et al. (EJOR 2026) Instances:
  1. `Calm-RL` (Pure RL physical route generation, zero local search / zero ALNS)
  2. `Calm-RL-TSALNS` (RL physical route construction & ruin-reconstruction + TSALNS)

Compares against:
  - Author Baseline Reproduction (`P2-ImproveGuard`, 600 archived runs)
  - Author Published Paper Table 1 (`Liu et al., EJOR 2026, p. 293`)
Every single output solution is verified by `independent_auditor.audit_solution_zero_tol` (tol = 0.0)!
"""
import concurrent.futures
import csv
import gzip
import json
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
from independent_auditor import audit_solution_zero_tol, load_raw_txt
from rl_policy import DroneRoutePolicy
from solvers import solve_pure_rl, solve_rl_tsalns, train_rl_policy
from lrphsd.problem import read_instance as read_liu_instance

OFFICIAL_INST_DIR = LIU_ROOT / "solver" / "external" / "LRPHSD" / "data" / "Instances_Alg"
MAPS_CSV = LIU_ROOT / "evidence" / "maps.csv"
GROUPS_CSV = LIU_ROOT / "evidence" / "groups.csv"
CKPT_PATH = ROOT / "checkpoints" / "calm_policy.pt"
DYLIB_R6 = (ROOT / "native" / "libr6kernel.so") if (ROOT / "native" / "libr6kernel.so").exists() else (ROOT / "native" / "libr6kernel.dylib")
OUT_DIR = ROOT / "results" / "calm_120"

GROUPS_ORDER = [
    "3_10", "3_15", "3_20", "4_20", "4_25", "4_30",
    "5_35", "6_50", "7_65", "8_80", "9_95", "10_110",
]


def eval_single_map(map_name):
    torch.set_num_threads(1)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    policy = DroneRoutePolicy(d_model=ckpt["d_model"], wind_aware=False)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()

    txt_path = OFFICIAL_INST_DIR / f"{map_name}.txt"
    raw = load_raw_txt(txt_path)
    liu_ins = read_liu_instance(txt_path)
    env = FastEnv(raw, make_calm_wind_dict())

    # Run 5 seeds (0..4) strictly matching Liu et al. Table 1 & P2-ImproveGuard!
    pure_costs = []
    pure_times = []
    best_pure_sol = None
    best_pure_cost = 1e18

    hyb_costs = []
    hyb_times = []
    best_hyb_sol = None
    best_hyb_cost = 1e18

    n_tg = env.n_targets
    ruin_rounds = 6 if n_tg <= 50 else 8

    for s in range(5):
        sol_p, meta_p = solve_pure_rl(env, policy, n_configs=6, n_rollouts=10, seed=s)
        aud_p = audit_solution_zero_tol(raw, sol_p, make_calm_wind_dict())
        assert aud_p["feasible"], f"Pure-RL infeasible on {map_name} s{s}: {aud_p['issues']}"
        pure_costs.append(aud_p["cost"])
        pure_times.append(meta_p["elapsed_seconds"])
        if aud_p["cost"] < best_pure_cost:
            best_pure_cost = aud_p["cost"]
            best_pure_sol = sol_p

        sol_h, meta_h = solve_rl_tsalns(
            env,
            policy,
            outer_Location_steps=15,
            ruin_rounds=ruin_rounds,
            init_rollouts=2,
            seed=s,
            liu_ins=liu_ins,
            r6_lib_path=DYLIB_R6,
        )
        aud_h = audit_solution_zero_tol(raw, sol_h, make_calm_wind_dict())
        assert aud_h["feasible"], f"RL-TSALNS infeasible on {map_name} s{s}: {aud_h['issues']}"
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
        print("=== Training Calm-RL Policy on remote server (synthetic calm instances) ===", flush=True)
        torch.set_num_threads(1)
        train_rl_policy(
            wind_aware=False,
            save_path=CKPT_PATH,
            n_steps=240,
            group_rollouts=8,
            lr=2.5e-3,
            seed=2026,
        )
    with MAPS_CSV.open() as f:
        ref_maps = {r["map"]: r for r in csv.DictReader(f)}
    with GROUPS_CSV.open() as f:
        ref_groups = {r["group"]: r for r in csv.DictReader(f)}

    all_maps = [f"{g}_{i}" for g in GROUPS_ORDER for i in range(1, 11)]
    t0 = time.perf_counter()
    results = {}
    workers = int(os.environ.get("WORKERS", str(min(32, os.cpu_count() or 4))))
    print(f"Running Calm-120 benchmark across {len(all_maps)} maps with {workers} workers...", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(eval_single_map, m): m for m in all_maps}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results[res["map"]] = res
            done += 1
            if done % 20 == 0 or done == len(all_maps):
                print(f"  Completed {done}/{len(all_maps)} maps ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Save witnesses and per-map CSV
    sol_dir = OUT_DIR / "witnesses"
    sol_dir.mkdir(exist_ok=True)
    map_rows = []
    for m in all_maps:
        r = results[m]
        rm = ref_maps[m]
        with gzip.open(sol_dir / f"{m}_pure_rl.json.gz", "wt") as gz:
            json.dump(r["best_pure_sol"], gz)
        with gzip.open(sol_dir / f"{m}_rl_tsalns.json.gz", "wt") as gz:
            json.dump(r["best_hyb_sol"], gz)
        map_rows.append({
            "map": m,
            "group": r["group"],
            "paper_avg": float(rm["paper_avg"]),
            "paper_best": float(rm["paper_best"]),
            "p2_improveguard_avg": float(rm["new_avg"]),
            "p2_improveguard_best": float(rm["new_best"]),
            "calm_rl_avg": r["pure_rl_avg"],
            "calm_rl_best": r["pure_rl_best"],
            "calm_rl_time": r["pure_rl_time"],
            "calm_rl_tsalns_avg": r["rl_tsalns_avg"],
            "calm_rl_tsalns_best": r["rl_tsalns_best"],
            "calm_rl_tsalns_time": r["rl_tsalns_time"],
        })

    with (OUT_DIR / "calm_120_maps.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(map_rows[0].keys()))
        w.writeheader()
        w.writerows(map_rows)

    # Aggregate 12 groups
    group_rows = []
    print("\n=== CALM-120 GROUP SUMMARY (12 GROUPS x 10 MAPS) ===")
    print(f"{'Group':>6} | {'PaperAvg':>8} | {'P2IG_Avg':>8} | {'CalmRL_A':>8} | {'RL_TSALNS':>9} | {'vs_P2IG%':>8} | {'vs_Paper%':>9} | {'RL_Time':>7} | {'HybTime':>7}")
    for g in GROUPS_ORDER:
        sub = [x for x in map_rows if x["group"] == g]
        pa = float(ref_groups[g]["paper_avg"])
        pb = float(ref_groups[g]["paper_best"])
        ig_a = float(ref_groups[g]["new_avg"])
        ig_b = float(ref_groups[g]["new_best"])
        rl_a = statistics.mean(x["calm_rl_avg"] for x in sub)
        rl_b = statistics.mean(x["calm_rl_best"] for x in sub)
        rl_t = statistics.mean(x["calm_rl_time"] for x in sub)
        hy_a = statistics.mean(x["calm_rl_tsalns_avg"] for x in sub)
        hy_b = statistics.mean(x["calm_rl_tsalns_best"] for x in sub)
        hy_t = statistics.mean(x["calm_rl_tsalns_time"] for x in sub)
        gap_vs_ig = (hy_a - ig_a) / ig_a * 100.0
        gap_vs_pa = (hy_a - pa) / pa * 100.0
        group_rows.append({
            "group": g,
            "paper_avg": pa, "paper_best": pb,
            "p2_improveguard_avg": ig_a, "p2_improveguard_best": ig_b,
            "calm_rl_avg": rl_a, "calm_rl_best": rl_b, "calm_rl_time": rl_t,
            "calm_rl_tsalns_avg": hy_a, "calm_rl_tsalns_best": hy_b, "calm_rl_tsalns_time": hy_t,
            "hyb_vs_p2ig_avg_pct": gap_vs_ig,
            "hyb_vs_paper_avg_pct": gap_vs_pa,
        })
        print(f"{g:>6} | {pa:8.2f} | {ig_a:8.2f} | {rl_a:8.2f} | {hy_a:9.2f} | {gap_vs_ig:+8.3f}% | {gap_vs_pa:+8.3f}% | {rl_t:6.2f}s | {hy_t:6.2f}s")

    with (OUT_DIR / "calm_120_groups.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
        w.writeheader()
        w.writerows(group_rows)

    mean_pa = statistics.mean(x["paper_avg"] for x in group_rows)
    mean_ig = statistics.mean(x["p2_improveguard_avg"] for x in group_rows)
    mean_rl = statistics.mean(x["calm_rl_avg"] for x in group_rows)
    mean_hy = statistics.mean(x["calm_rl_tsalns_avg"] for x in group_rows)
    wins_vs_ig = sum(x["calm_rl_tsalns_avg"] <= x["p2_improveguard_avg"] + 1e-7 for x in group_rows)
    wins_vs_pa = sum(x["calm_rl_tsalns_avg"] <= x["paper_avg"] + 0.005 for x in group_rows)
    map_wins_ig = sum(x["calm_rl_tsalns_avg"] <= x["p2_improveguard_avg"] + 1e-7 for x in map_rows)
    print("-" * 88)
    print(f"OVERALL| {mean_pa:8.2f} | {mean_ig:8.2f} | {mean_rl:8.2f} | {mean_hy:9.2f} | {(mean_hy-mean_ig)/mean_ig*100:+8.3f}% | {(mean_hy-mean_pa)/mean_pa*100:+8.3f}%")
    print(f"Group wins vs P2-ImproveGuard: {wins_vs_ig}/12 | vs Paper Table 1: {wins_vs_pa}/12 | Map wins vs P2-ImproveGuard: {map_wins_ig}/120")

    summary = {
        "overall_paper_avg": mean_pa,
        "overall_p2_improveguard_avg": mean_ig,
        "overall_calm_rl_avg": mean_rl,
        "overall_calm_rl_tsalns_avg": mean_hy,
        "overall_calm_rl_time_s": statistics.mean(x["calm_rl_time"] for x in group_rows),
        "overall_calm_rl_tsalns_time_s": statistics.mean(x["calm_rl_tsalns_time"] for x in group_rows),
        "group_wins_vs_p2ig": wins_vs_ig,
        "group_wins_vs_paper": wins_vs_pa,
        "map_wins_vs_p2ig": map_wins_ig,
        "wall_seconds_total": time.perf_counter() - t0,
        "zero_tolerance_feasible_count": len(map_rows) * 10,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
