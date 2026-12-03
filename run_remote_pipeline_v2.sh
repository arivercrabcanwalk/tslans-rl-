#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/conda/bin:$PATH"
cd "$(dirname "$0")"

echo "=== [SC01-v2] Building Linux x86_64 native kernels (with OpenMP & strict IEEE-754) ==="
gcc -O3 -march=native -fopenmp -ffp-contract=off -shared -fPIC native/env_kernel.c -o native/libenvkernel.so -lm
gcc -O3 -march=native -fopenmp -ffp-contract=off -shared -fPIC native/env_kernel_v2.c -o native/libenvkernel_v2.so -lm
cp -f liu_ref/solver/native/libr6kernel.so native/libr6kernel.so

echo "=== [SC01-v2] Environment & SHA256 Snapshot ==="
hostname
uname -a
python3 -c "import torch, numpy, scipy; print('PyTorch:', torch.__version__, 'NumPy:', numpy.__version__, 'SciPy:', scipy.__version__)"
sha256sum native/libenvkernel_v2.so native/libr6kernel.so data/TEST_MANIFEST.json > results_v2_env_hashes.txt
cat results_v2_env_hashes.txt

echo "=== [SC01-v2] Phase 1: Concurrent Batched POMO Training of Calm-RL v2 & Wind-RL v2 ==="
rm -f checkpoints/calm_policy_v2.pt checkpoints/wind_policy_v2.pt
OMP_NUM_THREADS=14 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 -W ignore -u src/train_v2_policies.py calm > train_calm_v2.log 2>&1 &
PID_CALM=$!
OMP_NUM_THREADS=14 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 -W ignore -u src/train_v2_policies.py wind > train_wind_v2.log 2>&1 &
PID_WIND=$!

wait $PID_CALM
echo "--- Calm-RL v2 Training Finished ---"
tail -n 6 train_calm_v2.log

wait $PID_WIND
echo "--- Wind-RL v2 Training Finished ---"
tail -n 6 train_wind_v2.log

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export WORKERS=36

echo "=== [SC01-v2] Phase 2: 120-Map x 5-Seed Official Calm-Air Benchmark (1,200 Runs) ==="
python3 -W ignore -u src/run_calm_120_v2.py

echo "=== [SC01-v2] Phase 3: High-Density Dynamic-Wind (30 Maps) + Gust + Density Sweep (30 Maps) ==="
python3 -W ignore -u src/run_wind_experiments_v2.py

echo "=== [SC01-v2] Phase 4: Standalone Zero-Tolerance Witness Audit & v1-vs-v2 Figures ==="
python3 -W ignore -u src/generate_v2_figures_and_audit.py

echo "=== [SC01-v2] ALL V2 PIPELINE PHASES COMPLETED SUCCESSFULLY ==="
