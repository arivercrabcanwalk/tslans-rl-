#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PY="/opt/conda/bin/python3"
if [ ! -x "$PY" ]; then
    PY="python3"
fi

echo "========================================================"
echo " [v3 Pipeline] 0. Compiling Native C Kernels (tol=0.0, ZERO libgomp clash)"
echo "========================================================"
gcc -O3 -march=native -ffp-contract=off -shared -fPIC native/env_kernel_v3.c -o native/libenvkernel_v3.so -lm
if [ -f native/env_kernel_v2.c ]; then
    gcc -O3 -march=native -ffp-contract=off -shared -fPIC native/env_kernel_v2.c -o native/libenvkernel_v2.so -lm
fi
if [ -f native/env_kernel.c ] && [ ! -f native/libenvkernel.so ]; then
    gcc -O3 -march=native -ffp-contract=off -shared -fPIC native/env_kernel.c -o native/libenvkernel.so -lm
fi
ls -lh native/*.so

mkdir -p checkpoints logs results/v3_calm_120 results/v3_wind_hd figures

echo "========================================================"
echo " [v3 Pipeline] 1. Calm-RL v3 & Wind-RL v3 Policy Training"
echo "========================================================"
T0=$(date +%s)

PID_CALM=""
if [ ! -f checkpoints/calm_policy_v3.pt ]; then
    TORCH_THREADS=6 OMP_NUM_THREADS=1 MKL_NUM_THREADS=6 "$PY" -u src/train_v3_policies.py calm > logs/train_calm_v3.log 2>&1 &
    PID_CALM=$!
    echo "  Launched Calm trainer (PID=$PID_CALM)..."
else
    echo "  [Cached] checkpoints/calm_policy_v3.pt already trained! Tail:"
    tail -n 3 logs/train_calm_v3.log || true
fi

if [ ! -f checkpoints/wind_policy_v3.pt ]; then
    TORCH_THREADS=8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=8 "$PY" -u src/train_v3_policies.py wind > logs/train_wind_v3.log 2>&1 &
    PID_WIND=$!
    echo "  Launched Wind trainer (PID=$PID_WIND)..."
    wait "$PID_WIND"
    echo "  [OK] Wind-RL v3 training finished! Tail:"
    tail -n 5 logs/train_wind_v3.log
fi

if [ -n "$PID_CALM" ]; then
    wait "$PID_CALM"
    echo "  [OK] Calm-RL v3 training finished! Tail:"
    tail -n 5 logs/train_calm_v3.log
fi

T1=$(date +%s)
echo "  Phase 1 total wall-clock: $((T1 - T0))s"

echo "========================================================"
echo " [v3 Pipeline] 2. Official 120-Map x 5-Seed Calm Benchmark"
echo "========================================================"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WORKERS=36 "$PY" -u src/run_calm_120_v3.py

echo "========================================================"
echo " [v3 Pipeline] 3. Formal 30-Map Wind-HD + 30-Map Sweep Benchmark"
echo "========================================================"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WORKERS=36 "$PY" -u src/run_wind_experiments_v3.py

echo "========================================================"
echo " [v3 Pipeline] 4. Zero-Tolerance Audit & Publication Figures"
echo "========================================================"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -u src/generate_v3_figures_and_audit.py

T_END=$(date +%s)
echo "========================================================"
echo " [v3 Pipeline] ALL PHASES COMPLETED SUCCESSFULLY IN $((T_END - T0))s!"
echo "========================================================"
