#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export WORKERS=36

echo "=== [SC01] Building Linux x86_64 native kernels ==="
gcc -O3 -ffp-contract=off -shared -fPIC native/env_kernel.c -o native/libenvkernel.so -lm
cp -f liu_ref/solver/native/libr6kernel.so native/libr6kernel.so

echo "=== [SC01] Environment Snapshot ==="
hostname
uname -a
python3 -c "import torch, numpy; print('PyTorch:', torch.__version__, 'NumPy:', numpy.__version__)"
sha256sum native/libenvkernel.so native/libr6kernel.so data/TEST_MANIFEST.json > results_env_hashes.txt
cat results_env_hashes.txt

echo "=== [SC01] Phase 1: Train Calm-RL & Run 120-Map x 5-Seed Official Calm Benchmark ==="
python3 -W ignore -u src/run_calm_120_benchmark.py

echo "=== [SC01] Phase 2: Train Wind-RL & Run High-Density Dynamic-Wind + Density Sweep ==="
python3 -W ignore -u src/run_wind_experiments.py

echo "=== [SC01] Phase 3: Standalone Zero-Tolerance Witness Audit & Figure Generation ==="
python3 -W ignore -u src/generate_figures_and_audit.py

echo "=== [SC01] ALL PIPELINE PHASES COMPLETED SUCCESSFULLY ==="
