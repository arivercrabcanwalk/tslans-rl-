"""
CLI Trainer for `DroneRoutePolicyV2` (`calm_policy_v2.pt` or `wind_policy_v2.pt`).
Designed to run concurrently on SC01 server (`OMP_NUM_THREADS=14` for C OpenMP rollout batching,
`torch.set_num_threads(2)` for compact tensor ops).
"""
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solvers_v2 import train_rl_policy_v2


def main():
    mode = sys.argv[1].strip().lower() if len(sys.argv) > 1 else "calm"
    torch.set_num_threads(2)
    if mode == "calm":
        ckpt = ROOT / "checkpoints" / "calm_policy_v2.pt"
        train_rl_policy_v2(
            wind_aware=False,
            save_path=ckpt,
            n_steps=700,
            maps_per_step=3,
            group_rollouts=32,
            lr=1.5e-3,
            d_model=96,
            seed=2026,
        )
    elif mode == "wind":
        ckpt = ROOT / "checkpoints" / "wind_policy_v2.pt"
        train_rl_policy_v2(
            wind_aware=True,
            save_path=ckpt,
            n_steps=650,
            maps_per_step=3,
            group_rollouts=32,
            lr=1.5e-3,
            d_model=96,
            seed=3026,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
