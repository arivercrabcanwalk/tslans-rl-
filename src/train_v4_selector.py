"""
V4.2 H-DRL-ALNS 36-Core Parallel Curriculum PPO Trainer & Validation Baseline Tuner (`train_v4_selector.py`).

Trains:
  - `full`:       StationGraphHistoryPPO(use_graph_pointer=True,  no_dr_cond=False) -> checkpoints/actor_v4_full.{pt,bin}
  - `op_only`:    StationGraphHistoryPPO(use_graph_pointer=False, no_dr_cond=False) -> checkpoints/actor_v4_op_only.{pt,bin}
  - `gamma0`:     Myopic ablation (gamma = 0.0)                                     -> checkpoints/actor_v4_gamma0.{pt,bin}
  - `no_dr_cond`: No D->R conditioning ablation (no_dr_cond=True)                   -> checkpoints/actor_v4_no_dr.{pt,bin}
  - `tune_baselines`: Tunes RW-ALNS & Factored Non-Stationary MAB-ALNS on the EXACT SAME
                      36-map stratified validation suite (seeds 50000..50035) under equal wall-clock time
                      -> checkpoints/tuned_baselines_v4.json

Strict Seed Isolation:
  - Synthetic training seeds: [20000, 49999)
  - Stratified validation suite: [50000, 50035] (36 maps: N in {30,60,100,150} x {Calm, W_dyn, Bft34, Shear/Front})
  - Offline compute telemetry logged to results/v4_training_log.json (Reviewer #2 G11).
"""
import os

# Enforce single-threaded BLAS/OpenMP before importing NumPy/PyTorch to prevent spin-lock deadlocks across 36 cores
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import random
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import env_wrapper_v4 as ew4
from env_wrapper_v4 import (
    ALNSEnvV4,
    V4_E_DIM,
    V4_FLAG_NO_DR_COND,
    V4_FLAG_OP_ONLY,
    V4_FLAG_ZERO_BETA,
    V4_G_DIM,
    V4_HIST_DIM,
    V4_HIST_H,
    V4_MAX_STATIONS,
    V4_N_ACCEPT,
    V4_N_DESTROY,
    V4_N_INTENSITY,
    V4_N_LOC,
    V4_N_MODES,
    V4_N_REPAIR,
    V4_V_DIM,
    generate_feasible_instance_v4,
    make_calm_wind_v4,
    make_operational_bft34_wind_v4,
    make_severe_bft56_wind_v4,
    make_shear_jet_ood_wind_v4,
    make_synoptic_front_ood_wind_v4,
    make_wdyn_wind_v4,
)
from rl_selector_v4 import (
    SUBHEAD_NAMES,
    StationGraphHistoryPPO,
    compute_semi_mdp_gae,
    export_actor_to_bin,
    pack_obs_batch,
    ppo_update_step,
)

# Compatibility wrappers matching env_wrapper_v4 exports cleanly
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


CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
TRAIN_LOG_PATH = RESULTS_DIR / "v4_training_log.json"
TUNED_BASELINES_PATH = CKPT_DIR / "tuned_baselines_v4.json"

TRAIN_SEED_MIN = 20000
TRAIN_SEED_MAX = 49999  # half-open [20000, 49999)
VAL_SEEDS = list(range(50000, 50036))  # 36 stratified validation maps

ACTION_KEYS = (
    "mode",
    "loc_op",
    "destroy_op",
    "repair_op",
    "intensity",
    "accept_op",
    "ptr_s1",
    "ptr_s2",
)


def _wind_maker_by_name(regime: str):
    if regime == "calm":
        return lambda seed, area: make_calm_wind_v4()
    if regime == "w_dyn":
        return lambda seed, area: make_wdyn_wind_v4(seed, area)
    if regime == "bft34":
        return lambda seed, area: make_operational_bft34_wind_v4(make_wdyn_wind_v4(seed, area))
    if regime == "bft56":
        return lambda seed, area: make_severe_bft56_wind_v4(make_wdyn_wind_v4(seed, area))
    if regime == "shear":
        return lambda seed, area: make_shear_jet_ood_wind_v4(seed, area)
    if regime == "front":
        return lambda seed, area: make_synoptic_front_ood_wind_v4(seed, area)
    raise ValueError(f"Unknown wind regime: {regime}")


def build_validation_specs():
    """
    Fixed 36-map stratified validation suite: seeds [50000, 50035]
    Stratified across N in {30, 60, 100, 150} x {Calm, W_dyn, Bft34, Bft56}.
    Deliberately excludes Non-Vortex Shear/Front and N>150 so B4a/B4b remain 100% true zero-shot OOD.
    """
    size_grid = [(4, 30), (6, 60), (8, 100), (10, 150)]
    regime_grid = ["calm", "w_dyn", "bft34", "bft56"]
    specs = []
    for idx, seed in enumerate(VAL_SEEDS):
        n_st, n_tg = size_grid[idx % len(size_grid)]
        actual_reg = regime_grid[(idx // len(size_grid)) % len(regime_grid)]
        specs.append({
            "seed": seed,
            "n_stations": n_st,
            "n_targets": n_tg,
            "regime_group": actual_reg,
            "regime": actual_reg,
            "name": f"val_{n_st}_{n_tg}_{actual_reg}_{seed}",
        })
    return specs


def sample_curriculum_instance(stage: int, rng: random.Random):
    """
    Sample a synthetic training instance strictly from seed range [20000, 49999).
    Deliberately excludes Non-Vortex Shear/Front and N>150 / S>12 so B4a (Shear/Front)
    and B4b (12_180, 14_210, 16_240) remain 100% genuine zero-shot OOD tests!
    Stage 0: N in [20, 80],  S in [4, 10], budget [200, 500] ms
    Stage 1: N in [30, 120], S in [5, 11], budget [400, 1500] ms
    Stage 2: N in [60, 150], S in [7, 12], budget [800, 2500] ms
    """
    seed = TRAIN_SEED_MIN + rng.randrange(0, TRAIN_SEED_MAX - TRAIN_SEED_MIN)
    assert TRAIN_SEED_MIN <= seed < TRAIN_SEED_MAX

    if stage == 0:
        n_targets = rng.randint(20, 80)
        n_stations = max(4, min(10, int(round(n_targets / 11.0)) + rng.randint(-1, 2)))
        budget_ms = rng.uniform(200.0, 500.0)
        max_steps = 400
        u = rng.random()
        if u < 0.30:
            regime = "calm"
        elif u < 0.60:
            regime = "w_dyn"
        elif u < 0.85:
            regime = "bft34"
        else:
            regime = "bft56"
    elif stage == 1:
        n_targets = rng.randint(30, 120)
        n_stations = max(5, min(11, int(round(n_targets / 12.0)) + rng.randint(-1, 1)))
        budget_ms = rng.uniform(400.0, 1500.0)
        max_steps = 650
        u = rng.random()
        if u < 0.25:
            regime = "calm"
        elif u < 0.55:
            regime = "w_dyn"
        elif u < 0.82:
            regime = "bft34"
        else:
            regime = "bft56"
    else:
        n_targets = rng.randint(60, 150)
        n_stations = max(7, min(12, int(round(n_targets / 13.0)) + rng.randint(-1, 1)))
        budget_ms = rng.uniform(800.0, 2500.0)
        max_steps = 950
        u = rng.random()
        if u < 0.20:
            regime = "calm"
        elif u < 0.50:
            regime = "w_dyn"
        elif u < 0.80:
            regime = "bft34"
        else:
            regime = "bft56"

    raw_ins, wind_dict = generate_feasible_instance_v4(n_stations, n_targets, seed, _wind_maker_by_name(regime))
    return raw_ins, wind_dict, seed, budget_ms, max_steps, regime


def _pack_obs_list_to_numpy(obs_list: list) -> dict:
    """Pad variable-S obs dicts to V4_MAX_STATIONS=24 in compact numpy arrays for fast IPC."""
    B = len(obs_list)
    g = np.zeros((B, V4_G_DIM), dtype=np.float32)
    x_v = np.zeros((B, V4_MAX_STATIONS, V4_V_DIM), dtype=np.float32)
    x_e = np.zeros((B, V4_MAX_STATIONS, V4_MAX_STATIONS, V4_E_DIM), dtype=np.float32)
    hist = np.zeros((B, V4_HIST_H, V4_HIST_DIM), dtype=np.float32)
    mask_mode = np.zeros((B, V4_N_MODES), dtype=np.uint8)
    mask_loc = np.zeros((B, V4_N_LOC), dtype=np.uint8)
    mask_destroy = np.zeros((B, V4_N_DESTROY), dtype=np.uint8)
    mask_repair = np.zeros((B, V4_N_REPAIR), dtype=np.uint8)
    mask_intensity = np.zeros((B, V4_N_INTENSITY), dtype=np.uint8)
    mask_accept = np.zeros((B, V4_N_ACCEPT), dtype=np.uint8)
    mask_ptr1_loc = np.zeros((B, V4_N_LOC, V4_MAX_STATIONS), dtype=np.uint8)
    mask_ptr1_dr = np.zeros((B, V4_MAX_STATIONS), dtype=np.uint8)
    n_stations = np.zeros((B,), dtype=np.int64)

    for i, ob in enumerate(obs_list):
        S = int(ob["n_stations"])
        n_stations[i] = S
        g[i] = ob["g"]
        if S > 0:
            x_v[i, :S] = ob["x_v"][:S]
            x_e[i, :S, :S] = ob["x_e"][:S, :S]
            mask_ptr1_loc[i, :, :S] = ob["mask_ptr1_loc"][:, :S]
            mask_ptr1_dr[i, :S] = ob["mask_ptr1_dr"][:S]
        hist[i] = ob["hist"]
        mask_mode[i] = ob["mask_mode"]
        mask_loc[i] = ob["mask_loc"]
        mask_destroy[i] = ob["mask_destroy"]
        mask_repair[i] = ob["mask_repair"]
        mask_intensity[i] = ob["mask_intensity"]
        mask_accept[i] = ob["mask_accept"]

    return {
        "g": g,
        "x_v": x_v,
        "x_e": x_e,
        "hist": hist,
        "mask_mode": mask_mode,
        "mask_loc": mask_loc,
        "mask_destroy": mask_destroy,
        "mask_repair": mask_repair,
        "mask_intensity": mask_intensity,
        "mask_accept": mask_accept,
        "mask_ptr1_loc": mask_ptr1_loc,
        "mask_ptr1_dr": mask_ptr1_dr,
        "n_stations": n_stations,
    }


# ---------------------------------------------------------------------------
# Worker-local state for spawned rollout pool
# ---------------------------------------------------------------------------
_WORKER_POLICY = None


def _init_rollout_worker(use_graph_pointer: bool, no_dr_cond: bool):
    global _WORKER_POLICY
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _WORKER_POLICY = StationGraphHistoryPPO(
        use_graph_pointer=use_graph_pointer,
        no_dr_cond=no_dr_cond,
    )
    _WORKER_POLICY.eval()


def _rollout_worker_task(args):
    """Collect `n_steps` transitions on curriculum instances in a single-threaded spawned worker."""
    state_dict_np, n_steps, stage, worker_seed, op_mask_flags, gamma0 = args
    global _WORKER_POLICY

    torch.set_num_threads(1)
    rng = random.Random(worker_seed)
    np.random.seed(worker_seed % (2**31 - 1))
    torch.manual_seed(worker_seed % (2**31 - 1))

    sd = {k: torch.from_numpy(v) for k, v in state_dict_np.items()}
    _WORKER_POLICY.load_state_dict(sd, strict=True)
    _WORKER_POLICY.eval()

    obs_buf = []
    act_buf = {k: [] for k in ACTION_KEYS}
    logp_buf = {k: [] for k in SUBHEAD_NAMES}
    rew_buf = []
    val_buf = []
    done_buf = []
    step_ms_buf = []
    budget_ms_buf = []

    adv_chunks = []
    ret_chunks = []
    ep_improvements = []
    collected = 0
    env = None

    try:
        while collected < n_steps:
            raw_ins, wind_dict, _inst_seed, budget_ms, max_steps, _regime = sample_curriculum_instance(stage, rng)
            ep_rng_seed = rng.randrange(1, 2**31 - 1)
            env = ALNSEnvV4(raw_ins, wind_dict, seed=ep_rng_seed, op_mask_flags=op_mask_flags)
            obs = env.reset(seed=ep_rng_seed, budget_ms=budget_ms, max_steps=max_steps, op_mask_flags=op_mask_flags)
            n_tg = len(raw_ins["targets"])
            init_cost = None
            best_cost = None

            ep_rew = []
            ep_val = []
            ep_done = []
            ep_dt = []
            ep_bud = []

            while collected < n_steps:
                act_dict, logps, value_f, _actives = _WORKER_POLICY.sample_action(obs, deterministic=False)
                next_obs, reward, done, info = env.step(act_dict)

                if init_cost is None:
                    init_cost = float(info.get("cur_cost", info.get("best_cost", 0.0)))
                best_cost = float(info.get("best_cost", init_cost))

                obs_buf.append(obs)
                for k in ACTION_KEYS:
                    act_buf[k].append(int(act_dict[k]))
                for hk in SUBHEAD_NAMES:
                    logp_buf[hk].append(float(logps[hk]))

                rew_f = float(reward)
                dt_f = max(1e-3, float(info.get("step_c_ms", 1.0)))
                done_f = 1.0 if done else 0.0

                rew_buf.append(rew_f)
                val_buf.append(float(value_f))
                done_buf.append(done_f)
                step_ms_buf.append(dt_f)
                budget_ms_buf.append(float(budget_ms))

                ep_rew.append(rew_f)
                ep_val.append(float(value_f))
                ep_done.append(done_f)
                ep_dt.append(dt_f)
                ep_bud.append(float(budget_ms))

                collected += 1
                obs = next_obs

                if done or collected >= n_steps:
                    if done:
                        last_val = 0.0
                        if init_cost is not None and init_cost > 0:
                            c_scale = max(init_cost - 5.0 * n_tg, 10.0)
                            ep_improvements.append((init_cost - best_cost) / c_scale)
                    else:
                        with torch.no_grad():
                            b_next = pack_obs_batch([obs])
                            _, _, fuse_in = _WORKER_POLICY.encode_context(
                                b_next["g"], b_next["x_v"], b_next["x_e"], b_next["hist"], b_next["n_stations"]
                            )
                            last_val = float(_WORKER_POLICY.compute_value(fuse_in)[0].item())

                    adv_ep, ret_ep = compute_semi_mdp_gae(
                        rewards=np.asarray(ep_rew, dtype=np.float32),
                        values=np.asarray(ep_val, dtype=np.float32),
                        dones=np.asarray(ep_done, dtype=np.float32),
                        step_dt_ms=np.asarray(ep_dt, dtype=np.float32),
                        budget_ms=np.asarray(ep_bud, dtype=np.float32),
                        last_value=last_val,
                        gae_lambda=0.95,
                        gamma_override=(0.0 if gamma0 else None),
                    )
                    adv_chunks.append(adv_ep)
                    ret_chunks.append(ret_ep)
                    break

            env.close()
            env = None
    finally:
        if env is not None:
            env.close()

    return {
        "obs": _pack_obs_list_to_numpy(obs_buf),
        "act": {k: np.asarray(v, dtype=np.int64) for k, v in act_buf.items()},
        "logp": {k: np.asarray(v, dtype=np.float32) for k, v in logp_buf.items()},
        "rewards": np.asarray(rew_buf, dtype=np.float32),
        "values": np.asarray(val_buf, dtype=np.float32),
        "advantages": np.concatenate(adv_chunks, axis=0),
        "returns": np.concatenate(ret_chunks, axis=0),
        "ep_improvements": ep_improvements,
    }


def _eval_val_map_c(args):
    """Evaluate a pure-C solver/actor on one stratified validation map."""
    spec, solver_mode, actor_bin_path, solver_params_dict, budget_ms, op_mask_flags, run_seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    raw_ins, wind_dict = generate_feasible_instance_v4(
        spec["n_stations"],
        spec["n_targets"],
        spec["seed"],
        _wind_maker_by_name(spec["regime"]),
    )
    params = make_default_solver_params(**solver_params_dict)
    actor_handle = load_actor_c(actor_bin_path) if actor_bin_path else None
    env = None
    try:
        env = ALNSEnvV4(raw_ins, wind_dict, seed=run_seed, op_mask_flags=op_mask_flags)
        env.reset(seed=run_seed, budget_ms=budget_ms, max_steps=0, op_mask_flags=op_mask_flags)
        res = env.run_solver_c(
            solver_mode=solver_mode,
            actor_ptr=actor_handle,
            params=params,
            budget_ms=budget_ms,
            max_steps=0,
        )
        if isinstance(res, tuple) and len(res) == 2:
            _sol, summary = res
        else:
            summary = res if isinstance(res, dict) else ew4.summary_struct_to_dict(res)
    finally:
        if env is not None:
            env.close()
        if actor_handle is not None:
            free_actor_c(actor_handle)

    init_c = float(summary["init_cost"])
    best_c = float(summary["best_cost"])
    c_scale = max(init_c - 5.0 * spec["n_targets"], 10.0)
    return {
        "seed": spec["seed"],
        "regime_group": spec["regime_group"],
        "n_targets": spec["n_targets"],
        "init_cost": init_c,
        "best_cost": best_c,
        "best_auc_cost": float(summary.get("best_auc_cost", best_c)),
        "rel_improv": (init_c - best_c) / c_scale,
        "ctrl_cost": best_c - 5.0 * spec["n_targets"],
        "elapsed_ms": float(summary.get("elapsed_ms", budget_ms)),
        "infer_total_ms": float(summary.get("infer_total_ms", 0.0)),
        "total_steps": int(summary.get("total_steps", 0)),
    }


def evaluate_on_validation_suite(
    val_specs,
    solver_mode: int,
    actor_bin_path: str,
    solver_params_dict: dict,
    budget_ms: float,
    op_mask_flags: int,
    n_workers: int,
    run_seed: int = 0,
):
    tasks = [
        (spec, solver_mode, actor_bin_path, solver_params_dict, budget_ms, op_mask_flags, run_seed)
        for spec in val_specs
    ]
    ctx = mp.get_context("spawn")
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(n_workers, len(tasks)), mp_context=ctx) as ex:
        for r in ex.map(_eval_val_map_c, tasks):
            rows.append(r)

    mean_cost = statistics.mean(r["best_cost"] for r in rows)
    mean_ctrl = statistics.mean(r["ctrl_cost"] for r in rows)
    mean_auc = statistics.mean(r["best_auc_cost"] for r in rows)
    mean_rel_imp = statistics.mean(r["rel_improv"] for r in rows)
    infer_pct = 100.0 * sum(r["infer_total_ms"] for r in rows) / max(1e-6, sum(r["elapsed_ms"] for r in rows))

    by_regime = {}
    for rg in ("calm", "w_dyn", "bft34", "bft56"):
        sub = [r for r in rows if r["regime_group"] == rg]
        if sub:
            by_regime[rg] = statistics.mean(r["best_cost"] for r in sub)

    return {
        "mean_best_cost": mean_cost,
        "mean_ctrl_cost": mean_ctrl,
        "mean_auc_cost": mean_auc,
        "mean_rel_improv": mean_rel_imp,
        "infer_pct": infer_pct,
        "by_regime": by_regime,
    }


def _merge_worker_chunks(chunks: list):
    obs_merged = {k: np.concatenate([c["obs"][k] for c in chunks], axis=0) for k in chunks[0]["obs"].keys()}
    act_merged = {k: np.concatenate([c["act"][k] for c in chunks], axis=0) for k in ACTION_KEYS}
    logp_merged = {k: np.concatenate([c["logp"][k] for c in chunks], axis=0) for k in SUBHEAD_NAMES}
    rewards = np.concatenate([c["rewards"] for c in chunks], axis=0)
    values = np.concatenate([c["values"] for c in chunks], axis=0)
    advantages = np.concatenate([c["advantages"] for c in chunks], axis=0)
    returns = np.concatenate([c["returns"] for c in chunks], axis=0)
    ep_imps = []
    for c in chunks:
        ep_imps.extend(c["ep_improvements"])
    return obs_merged, act_merged, logp_merged, rewards, values, advantages, returns, ep_imps


def _slice_minibatch(obs_np, act_np, logp_np, val_np, adv_np, ret_np, idx_np):
    obs_t = {}
    for k, arr in obs_np.items():
        sub = arr[idx_np]
        if k == "n_stations":
            obs_t[k] = torch.from_numpy(sub).long()
        elif k.startswith("mask_"):
            obs_t[k] = torch.from_numpy(sub).to(torch.uint8)
        else:
            obs_t[k] = torch.from_numpy(sub).float()
    act_t = {k: torch.from_numpy(arr[idx_np]).long() for k, arr in act_np.items()}
    logp_t = {k: torch.from_numpy(arr[idx_np]).float() for k, arr in logp_np.items()}
    val_t = torch.from_numpy(val_np[idx_np]).float()
    adv_t = torch.from_numpy(adv_np[idx_np]).float()
    ret_t = torch.from_numpy(ret_np[idx_np]).float()
    return obs_t, act_t, logp_t, val_t, adv_t, ret_t


# ---------------------------------------------------------------------------
# Main PPO Training Loop for One Variant
# ---------------------------------------------------------------------------
def train_ppo_variant(
    mode: str,
    updates: int,
    steps_per_update: int,
    val_every: int,
    n_workers: int,
    val_budget_ms: float,
    seed: int,
):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if mode == "full":
        use_graph_pointer = True
        no_dr_cond = False
        gamma0 = False
        op_mask_flags = 0
        ckpt_pt = CKPT_DIR / "actor_v4_full.pt"
        ckpt_bin = CKPT_DIR / "actor_v4_full.bin"
    elif mode == "op_only":
        use_graph_pointer = False
        no_dr_cond = False
        gamma0 = False
        op_mask_flags = V4_FLAG_OP_ONLY
        ckpt_pt = CKPT_DIR / "actor_v4_op_only.pt"
        ckpt_bin = CKPT_DIR / "actor_v4_op_only.bin"
    elif mode == "gamma0":
        use_graph_pointer = True
        no_dr_cond = False
        gamma0 = True
        op_mask_flags = 0
        ckpt_pt = CKPT_DIR / "actor_v4_gamma0.pt"
        ckpt_bin = CKPT_DIR / "actor_v4_gamma0.bin"
    elif mode == "no_dr_cond":
        use_graph_pointer = True
        no_dr_cond = True
        gamma0 = False
        op_mask_flags = V4_FLAG_NO_DR_COND
        ckpt_pt = CKPT_DIR / "actor_v4_no_dr.pt"
        ckpt_bin = CKPT_DIR / "actor_v4_no_dr.bin"
    else:
        raise ValueError(f"Unsupported PPO mode: {mode}")

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = StationGraphHistoryPPO(use_graph_pointer=use_graph_pointer, no_dr_cond=no_dr_cond)
    lr_start = 3.0e-4
    lr_end = 3.0e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_start, weight_decay=1e-4, eps=1e-5)

    val_specs = build_validation_specs()
    val_history = []
    best_val_cost = float("inf")
    best_val_update = 0
    total_transitions = 0
    t_start = time.perf_counter()

    steps_per_worker = max(32, math.ceil(steps_per_update / max(1, n_workers)))
    ppo_epochs = 4
    minibatch_size = 512

    print(
        f"\n====================================================================\n"
        f" [V4.2 PPO Trainer] mode={mode} | updates={updates} x {steps_per_worker*n_workers} steps "
        f"| workers={n_workers} | learner_threads=4 | val_budget={val_budget_ms:.0f}ms\n"
        f"====================================================================",
        flush=True,
    )

    # Initial validation checkpoint (update 0)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tmp_bin = tf.name
    try:
        export_actor_to_bin(model, tmp_bin)
        val_res0 = evaluate_on_validation_suite(
            val_specs=val_specs,
            solver_mode=4,
            actor_bin_path=tmp_bin,
            solver_params_dict={"beta_scale": 0.0},
            budget_ms=val_budget_ms,
            op_mask_flags=op_mask_flags | V4_FLAG_ZERO_BETA,
            n_workers=n_workers,
            run_seed=0,
        )
        best_val_cost = val_res0["mean_best_cost"]
        val_history.append({
            "update": 0,
            "transitions": 0,
            "wall_s": time.perf_counter() - t_start,
            **val_res0,
        })
        torch.save(
            {
                "mode": mode,
                "use_graph_pointer": use_graph_pointer,
                "no_dr_cond": no_dr_cond,
                "gamma0": gamma0,
                "update": 0,
                "best_val_cost": best_val_cost,
                "state_dict": model.state_dict(),
                "val_history": val_history,
            },
            ckpt_pt,
        )
        export_actor_to_bin(model, str(ckpt_bin))
        if mode == "full":
            shutil.copyfile(ckpt_bin, CKPT_DIR / "actor_v4_best.bin")
        print(
            f"  [Val upd=  0] mean_cost={val_res0['mean_best_cost']:8.3f} | ctrl={val_res0['mean_ctrl_cost']:7.3f} "
            f"| rel_imp={val_res0['mean_rel_improv']*100:5.2f}% | infer={val_res0['infer_pct']:4.2f}% "
            f"| regimes={ {k: round(v, 2) for k, v in val_res0['by_regime'].items()} }",
            flush=True,
        )
    finally:
        if os.path.exists(tmp_bin):
            os.remove(tmp_bin)

    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_rollout_worker,
        initargs=(use_graph_pointer, no_dr_cond),
    ) as pool:
        for upd in range(1, updates + 1):
            t_u0 = time.perf_counter()
            frac = (upd - 1) / max(1, updates)
            stage = 0 if frac < 0.25 else (1 if frac < 0.70 else 2)

            # Cosine LR + branch-normalized entropy annealing
            lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            ent_coef = 0.025 * (1.0 - frac) + 0.010 * frac

            sd_np = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
            worker_tasks = [
                (sd_np, steps_per_worker, stage, seed * 100003 + upd * 1009 + wid * 37, op_mask_flags, gamma0)
                for wid in range(n_workers)
            ]
            chunks = list(pool.map(_rollout_worker_task, worker_tasks))
            obs_np, act_np, logp_np, rew_np, val_np, adv_np, ret_np, ep_imps = _merge_worker_chunks(chunks)

            n_total = len(rew_np)
            total_transitions += n_total

            model.train()
            last_stats = {}
            perm_rng = np.random.default_rng(seed + upd * 97)
            for _ep in range(ppo_epochs):
                perm = perm_rng.permutation(n_total)
                for start in range(0, n_total, minibatch_size):
                    mb_idx = perm[start : start + minibatch_size]
                    if len(mb_idx) < 16:
                        continue
                    o_mb, a_mb, lp_mb, v_mb, adv_mb, ret_mb = _slice_minibatch(
                        obs_np, act_np, logp_np, val_np, adv_np, ret_np, mb_idx
                    )
                    last_stats = ppo_update_step(
                        model=model,
                        optimizer=optimizer,
                        obs_batch=o_mb,
                        act_batch=a_mb,
                        old_logp_dict=lp_mb,
                        advantages=adv_mb,
                        returns=ret_mb,
                        old_values=v_mb,
                        clip_eps=0.20,
                        vf_coef=0.50,
                        ent_coef=ent_coef,
                        vf_clip_eps=0.20,
                        max_grad_norm=0.50,
                    )
            model.eval()

            dt_u = time.perf_counter() - t_u0
            if upd % 10 == 0 or upd == 1 or upd == updates:
                mean_r = float(np.mean(rew_np))
                mean_imp = statistics.mean(ep_imps) * 100.0 if ep_imps else 0.0
                ent_v = float(last_stats.get("entropy", 0.0))
                vloss = float(last_stats.get("value_loss", 0.0))
                kl_v = float(last_stats.get("approx_kl", 0.0))
                print(
                    f"  [Upd {upd:3d}/{updates} | stg={stage}] steps={total_transitions:8d} | "
                    f"r={mean_r:+.4f} | ep_imp={mean_imp:5.2f}% | ent={ent_v:.3f} | vloss={vloss:.3f} "
                    f"| kl={kl_v:.4f} | lr={lr_now:.1e} | {dt_u:.2f}s",
                    flush=True,
                )

            if upd % val_every == 0 or upd == updates:
                with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
                    tmp_bin = tf.name
                try:
                    export_actor_to_bin(model, tmp_bin)
                    val_res = evaluate_on_validation_suite(
                        val_specs=val_specs,
                        solver_mode=4,
                        actor_bin_path=tmp_bin,
                        solver_params_dict={"beta_scale": 0.0},
                        budget_ms=val_budget_ms,
                        op_mask_flags=op_mask_flags | V4_FLAG_ZERO_BETA,
                        n_workers=n_workers,
                        run_seed=0,
                    )
                finally:
                    if os.path.exists(tmp_bin):
                        os.remove(tmp_bin)

                val_entry = {
                    "update": upd,
                    "transitions": total_transitions,
                    "wall_s": time.perf_counter() - t_start,
                    **val_res,
                }
                val_history.append(val_entry)
                improved = val_res["mean_best_cost"] < best_val_cost
                if improved:
                    best_val_cost = val_res["mean_best_cost"]
                    best_val_update = upd
                    torch.save(
                        {
                            "mode": mode,
                            "use_graph_pointer": use_graph_pointer,
                            "no_dr_cond": no_dr_cond,
                            "gamma0": gamma0,
                            "update": upd,
                            "best_val_cost": best_val_cost,
                            "state_dict": model.state_dict(),
                            "val_history": val_history,
                        },
                        ckpt_pt,
                    )
                    export_actor_to_bin(model, str(ckpt_bin))
                    if mode == "full":
                        shutil.copyfile(ckpt_bin, CKPT_DIR / "actor_v4_best.bin")
                star = " *BEST*" if improved else ""
                print(
                    f"  [Val upd={upd:3d}] mean_cost={val_res['mean_best_cost']:8.3f} (best={best_val_cost:8.3f}) "
                    f"| ctrl={val_res['mean_ctrl_cost']:7.3f} | rel_imp={val_res['mean_rel_improv']*100:5.2f}% "
                    f"| infer={val_res['infer_pct']:4.2f}%{star}",
                    flush=True,
                )

    wall_s = time.perf_counter() - t_start
    telemetry = {
        "mode": mode,
        "use_graph_pointer": use_graph_pointer,
        "no_dr_cond": no_dr_cond,
        "gamma0": gamma0,
        "updates": updates,
        "steps_per_update_target": steps_per_update,
        "total_transitions": total_transitions,
        "wall_clock_seconds": wall_s,
        "n_workers": n_workers,
        "learner_threads": 4,
        "cpu_count": os.cpu_count() or 1,
        "train_seed_range": [TRAIN_SEED_MIN, TRAIN_SEED_MAX],
        "val_seed_range": [VAL_SEEDS[0], VAL_SEEDS[-1]],
        "val_budget_ms": val_budget_ms,
        "best_val_cost": best_val_cost,
        "best_val_update": best_val_update,
        "checkpoint_pt": str(ckpt_pt),
        "checkpoint_bin": str(ckpt_bin),
        "val_history": val_history,
    }
    _update_training_log(mode, telemetry)
    print(f"  [DONE {mode}] best_val_cost={best_val_cost:.3f} @ upd={best_val_update} in {wall_s:.1f}s -> {ckpt_bin}", flush=True)
    return telemetry


# ---------------------------------------------------------------------------
# Equal-Wall-Clock Validation Tuner for RW-ALNS & Factored MAB-ALNS
# ---------------------------------------------------------------------------
def tune_baselines_on_validation(n_workers: int, val_budget_ms: float):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    val_specs = build_validation_specs()
    t0 = time.perf_counter()

    print(
        f"\n====================================================================\n"
        f" [V4.2 Baseline Tuner] Tuning RW-ALNS & Factored MAB-ALNS on 36 Val Maps "
        f"(seeds 50000..50035, budget={val_budget_ms:.0f}ms, workers={n_workers})\n"
        f"====================================================================",
        flush=True,
    )

    rw_candidates = [
        {"rw_sigma1": 33.0, "rw_sigma2": 9.0,  "rw_sigma3": 13.0, "rw_decay": 0.10, "rw_segment": 25},
        {"rw_sigma1": 33.0, "rw_sigma2": 13.0, "rw_sigma3": 5.0,  "rw_decay": 0.20, "rw_segment": 50},
        {"rw_sigma1": 33.0, "rw_sigma2": 13.0, "rw_sigma3": 3.0,  "rw_decay": 0.15, "rw_segment": 40},
        {"rw_sigma1": 25.0, "rw_sigma2": 10.0, "rw_sigma3": 4.0,  "rw_decay": 0.25, "rw_segment": 30},
        {"rw_sigma1": 40.0, "rw_sigma2": 15.0, "rw_sigma3": 5.0,  "rw_decay": 0.20, "rw_segment": 60},
        {"rw_sigma1": 20.0, "rw_sigma2": 8.0,  "rw_sigma3": 2.0,  "rw_decay": 0.30, "rw_segment": 25},
        {"rw_sigma1": 45.0, "rw_sigma2": 18.0, "rw_sigma3": 6.0,  "rw_decay": 0.10, "rw_segment": 80},
        {"rw_sigma1": 30.0, "rw_sigma2": 12.0, "rw_sigma3": 3.0,  "rw_decay": 0.25, "rw_segment": 50},
        {"rw_sigma1": 35.0, "rw_sigma2": 10.0, "rw_sigma3": 2.0,  "rw_decay": 0.15, "rw_segment": 100},
        {"rw_sigma1": 28.0, "rw_sigma2": 14.0, "rw_sigma3": 4.0,  "rw_decay": 0.20, "rw_segment": 25},
        {"rw_sigma1": 50.0, "rw_sigma2": 15.0, "rw_sigma3": 3.0,  "rw_decay": 0.15, "rw_segment": 50},
        {"rw_sigma1": 24.0, "rw_sigma2": 9.0,  "rw_sigma3": 1.0,  "rw_decay": 0.10, "rw_segment": 40},
    ]

    mab_candidates = [
        {"mab_gamma": g, "mab_c_ucb": c}
        for g in (0.90, 0.94, 0.97, 0.99)
        for c in (0.4, 0.8, 1.2, 1.8)
    ]

    rw_trials = []
    best_rw = None
    best_rw_cost = float("inf")
    for idx, cfg in enumerate(rw_candidates):
        res = evaluate_on_validation_suite(
            val_specs=val_specs,
            solver_mode=2,
            actor_bin_path=None,
            solver_params_dict=cfg,
            budget_ms=val_budget_ms,
            op_mask_flags=0,
            n_workers=n_workers,
            run_seed=0,
        )
        entry = {"params": cfg, "mean_best_cost": res["mean_best_cost"], "by_regime": res["by_regime"]}
        rw_trials.append(entry)
        star = ""
        if res["mean_best_cost"] < best_rw_cost:
            best_rw_cost = res["mean_best_cost"]
            best_rw = cfg
            star = " *BEST*"
        print(f"  [RW  {idx+1:2d}/{len(rw_candidates)}] {cfg} -> val_cost={res['mean_best_cost']:.3f}{star}", flush=True)

    mab_trials = []
    best_mab = None
    best_mab_cost = float("inf")
    for idx, cfg in enumerate(mab_candidates):
        res = evaluate_on_validation_suite(
            val_specs=val_specs,
            solver_mode=3,
            actor_bin_path=None,
            solver_params_dict=cfg,
            budget_ms=val_budget_ms,
            op_mask_flags=0,
            n_workers=n_workers,
            run_seed=0,
        )
        entry = {"params": cfg, "mean_best_cost": res["mean_best_cost"], "by_regime": res["by_regime"]}
        mab_trials.append(entry)
        star = ""
        if res["mean_best_cost"] < best_mab_cost:
            best_mab_cost = res["mean_best_cost"]
            best_mab = cfg
            star = " *BEST*"
        print(f"  [MAB {idx+1:2d}/{len(mab_candidates)}] {cfg} -> val_cost={res['mean_best_cost']:.3f}{star}", flush=True)

    urs_res = evaluate_on_validation_suite(
        val_specs=val_specs,
        solver_mode=1,
        actor_bin_path=None,
        solver_params_dict={},
        budget_ms=val_budget_ms,
        op_mask_flags=0,
        n_workers=n_workers,
        run_seed=0,
    )
    print(f"  [URS Reference] val_cost={urs_res['mean_best_cost']:.3f}", flush=True)

    wall_s = time.perf_counter() - t0
    payload = {
        "val_seed_range": [VAL_SEEDS[0], VAL_SEEDS[-1]],
        "val_budget_ms": val_budget_ms,
        "wall_clock_seconds": wall_s,
        "urs_val_cost": urs_res["mean_best_cost"],
        "best_rw": best_rw,
        "best_rw_val_cost": best_rw_cost,
        "best_mab": best_mab,
        "best_mab_val_cost": best_mab_cost,
        "rw_trials": rw_trials,
        "mab_trials": mab_trials,
    }
    TUNED_BASELINES_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    _update_training_log("tune_baselines", payload)
    print(
        f"  [DONE tune_baselines] URS={urs_res['mean_best_cost']:.3f} | "
        f"Best RW={best_rw_cost:.3f} {best_rw} | Best MAB={best_mab_cost:.3f} {best_mab} ({wall_s:.1f}s)",
        flush=True,
    )
    return payload


def _update_training_log(section_key: str, data: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    if TRAIN_LOG_PATH.exists():
        try:
            existing = json.loads(TRAIN_LOG_PATH.read_text())
        except Exception:
            existing = {}
    existing[section_key] = data
    existing["last_updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    TRAIN_LOG_PATH.write_text(json.dumps(existing, indent=2) + "\n")


def parse_args():
    p = argparse.ArgumentParser(description="V4.2 H-DRL-ALNS Curriculum PPO Trainer & Validation Baseline Tuner")
    p.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["full", "op_only", "gamma0", "no_dr_cond", "tune_baselines", "all"],
        help="Training/tuning mode to execute.",
    )
    p.add_argument(
        "--updates",
        type=int,
        default=int(os.environ.get("UPDATES", "350")),
        help="PPO updates per policy (default 350 or UPDATES env var).",
    )
    p.add_argument(
        "--steps-per-update",
        type=int,
        default=int(os.environ.get("STEPS_PER_UPDATE", "4096")),
        help="Total transitions collected across workers per PPO update (default 4096).",
    )
    p.add_argument(
        "--val-every",
        type=int,
        default=int(os.environ.get("VAL_EVERY", "25")),
        help="Validate every N PPO updates.",
    )
    p.add_argument(
        "--val-budget-ms",
        type=float,
        default=float(os.environ.get("VAL_BUDGET_MS", "1500.0")),
        help="Equal wall-clock budget (ms) per validation map.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("TRAIN_WORKERS", "28")),
        help="Parallel rollout/validation worker processes (default TRAIN_WORKERS=28).",
    )
    p.add_argument("--seed", type=int, default=42, help="Base random seed.")
    return p.parse_args()


def main():
    args = parse_args()
    n_workers = max(1, min(args.workers, os.cpu_count() or args.workers))

    if args.mode == "all":
        tune_baselines_on_validation(n_workers=n_workers, val_budget_ms=args.val_budget_ms)
        ab_updates = int(os.environ.get("ABLATION_UPDATES", str(args.updates)))
        train_ppo_variant("full", args.updates, args.steps_per_update, args.val_every, n_workers, args.val_budget_ms, args.seed)
        train_ppo_variant("op_only", ab_updates, args.steps_per_update, args.val_every, n_workers, args.val_budget_ms, args.seed + 101)
        train_ppo_variant("gamma0", ab_updates, args.steps_per_update, args.val_every, n_workers, args.val_budget_ms, args.seed + 202)
        train_ppo_variant("no_dr_cond", ab_updates, args.steps_per_update, args.val_every, n_workers, args.val_budget_ms, args.seed + 303)
    elif args.mode == "tune_baselines":
        tune_baselines_on_validation(n_workers=n_workers, val_budget_ms=args.val_budget_ms)
    else:
        train_ppo_variant(
            args.mode,
            args.updates,
            args.steps_per_update,
            args.val_every,
            n_workers,
            args.val_budget_ms,
            args.seed,
        )


if __name__ == "__main__":
    main()
