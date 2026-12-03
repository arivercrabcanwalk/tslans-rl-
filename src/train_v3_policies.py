"""
CLI Entrypoint for Training v3 Policies on Remote SC01 Server (`train_v3_policies.py`):
  - `python3 src/train_v3_policies.py calm` -> `checkpoints/calm_policy_v3.pt`
  - `python3 src/train_v3_policies.py wind` -> `checkpoints/wind_policy_v3.pt`

Trains `DroneRoutePolicyV3` (`8x D4` Exact Covariant Symmetry + `K=4 Poppy` Specialist Heads +
`LEHD`-Lite Candidate Subgraph Attention + Fused Two-Phase Rollout Autograd) strictly on
synthetic training seeds `[20000, 49999)` and validation seeds `[50000, 50999)`.
"""
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solvers_v3 import train_rl_policy_v3


def main():
    mode = sys.argv[1].strip().lower() if len(sys.argv) > 1 else "both"
    n_threads = int(os.environ.get("TORCH_THREADS", "8"))
    torch.set_num_threads(n_threads)

    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if mode in ("calm", "both"):
        t0 = time.perf_counter()
        print(f"=== Starting Calm-RL v3 Training (threads={n_threads}) ===", flush=True)
        train_rl_policy_v3(
            wind_aware=False,
            save_path=ckpt_dir / "calm_policy_v3.pt",
            n_steps=650,
            maps_per_step=2,
            group_rollouts=32,
            lr=1.0e-3,
            d_model=96,
            seed=2026,
        )
        print(f"=== Completed Calm-RL v3 Training in {time.perf_counter()-t0:.1f}s ===", flush=True)

    if mode in ("wind", "both"):
        t0 = time.perf_counter()
        print(f"=== Starting Wind-RL v3 Training (threads={n_threads}) ===", flush=True)
        train_rl_policy_v3(
            wind_aware=True,
            save_path=ckpt_dir / "wind_policy_v3.pt",
            n_steps=550,
            maps_per_step=2,
            group_rollouts=32,
            lr=1.0e-3,
            d_model=96,
            seed=3026,
        )
        print(f"=== Completed Wind-RL v3 Training in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
