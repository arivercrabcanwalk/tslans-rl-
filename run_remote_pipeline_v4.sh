#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PY="/opt/conda/bin/python3"
if [ ! -x "$PY" ]; then
    PY="$(command -v python3)"
fi

CC_BIN="${CC:-gcc}"
if ! command -v "$CC_BIN" >/dev/null 2>&1; then
    CC_BIN="cc"
fi

TRAIN_WORKERS="${TRAIN_WORKERS:-28}"
WORKERS="${WORKERS:-36}"
UPDATES="${UPDATES:-200}"
VAL_EVERY="${VAL_EVERY:-20}"

mkdir -p checkpoints logs results/v4_benchmarks figures

T0=$(date +%s)

echo "===================================================================="
echo " [V4.2 Pipeline] Step 1/5: Compiling Pure-C Engine (ZERO -fopenmp)"
echo "===================================================================="
"$CC_BIN" -O3 -march=native -ffp-contract=off -fno-fast-math -fPIC -shared \
    native/alns_engine_v4.c -o native/libalns_v4.so -lm
ls -lh native/libalns_v4.so

echo "===================================================================="
echo " [V4.2 Pipeline] Step 2/5: Mandatory Pre-Training Verification Gates"
echo "===================================================================="
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$PY" -u src/test_v4_gates.py --gates 1,2,3,4,5 --op-calls 20

echo "===================================================================="
echo " [V4.2 Pipeline] Step 3/5: Curriculum PPO Training & Baseline Tuning"
echo "===================================================================="
T_TRAIN_0=$(date +%s)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    TRAIN_WORKERS="$TRAIN_WORKERS" UPDATES="$UPDATES" VAL_EVERY="$VAL_EVERY" \
    "$PY" -u src/train_v4_selector.py --mode all --updates "$UPDATES" --val-every "$VAL_EVERY" --workers "$TRAIN_WORKERS" \
    2>&1 | tee logs/train_v4_selector.log
T_TRAIN_1=$(date +%s)
echo "  [OK] Training & baseline tuning completed in $((T_TRAIN_1 - T_TRAIN_0))s."

echo "===================================================================="
echo " [V4.2 Pipeline] Step 4/5: Pure-C Equal-Wall-Clock Benchmarks (B1-B4)"
echo "===================================================================="
T_BENCH_0=$(date +%s)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    WORKERS="$WORKERS" \
    "$PY" -u src/run_v4_benchmarks.py --suites all --workers "$WORKERS" \
    2>&1 | tee logs/run_v4_benchmarks.log
T_BENCH_1=$(date +%s)
echo "  [OK] B1-B4 benchmarks & ablations completed in $((T_BENCH_1 - T_BENCH_0))s."

echo "===================================================================="
echo " [V4.2 Pipeline] Step 5/5: Zero-Tolerance Audit & 300-DPI Figures"
echo "===================================================================="
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$PY" -u src/audit_and_figures_v4.py \
    2>&1 | tee logs/audit_and_figures_v4.log

T_END=$(date +%s)
echo "===================================================================="
echo " [V4.2 Pipeline] ALL 5 STAGES SUCCEEDED IN $((T_END - T0))s!"
echo "===================================================================="
