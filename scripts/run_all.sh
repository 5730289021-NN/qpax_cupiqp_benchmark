#!/usr/bin/env bash
# Run the whole benchmark: problems, qpax (CPU + each GPU), cuPIQP (each GPU), report.
#
#   CUDA=13 GPUS="0 1" scripts/run_all.sh   # needs uv and an NVIDIA GPU
#   SKIP_GPU=1 scripts/run_all.sh           # qpax on the CPU only
#
# Env: CUDA (12|13, default 13); GPUS: GPU indices in PCI bus order, as nvidia-smi
# lists them (default: all); REPEATS (default 5); CPU_CORE (default 2);
# NEQS (default "0 8 16"); SKIP_CPU=1; SKIP_GPU=1.
#
# Each GPU gets its own pass with only that GPU visible, so JAX and Warp cannot
# pick different devices. Results: results/cpu/, results/gpu<index>/, results/REPORT.md.
set -euo pipefail
cd "$(dirname "$0")/.."

CUDA=${CUDA:-13}
REPEATS=${REPEATS:-5}
CPU_CORE=${CPU_CORE:-2}
NEQS=${NEQS:-"0 8 16"}
export CUDA_DEVICE_ORDER=PCI_BUS_ID

if [[ -n "${SKIP_GPU:-}" ]]; then
  uv sync
else
  uv sync --extra "cuda$CUDA"
  GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}
fi
PY="uv run --no-sync python"

JAX_PLATFORMS=cpu $PY bench/make_problems.py --neq $NEQS

if [[ -z "${SKIP_CPU:-}" ]]; then
  # One core, XLA single-threaded: the setting qpax's TESTS.md uses for CPU numbers.
  PIN=()
  command -v taskset >/dev/null && PIN=(taskset -c "$CPU_CORE")
  for neq in $NEQS; do
    BENCH_RESULTS_DIR=results/cpu JAX_PLATFORMS=cpu \
      XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
      "${PIN[@]}" $PY bench/run_qpax.py --config e32s --neq "$neq" --repeats "$REPEATS"
  done
fi

if [[ -z "${SKIP_GPU:-}" ]]; then
  for gpu in $GPUS; do
    export CUDA_VISIBLE_DEVICES=$gpu BENCH_RESULTS_DIR=results/gpu$gpu
    echo "=== GPU $gpu: $(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)"
    for neq in $NEQS; do
      for cfg in e32s e64s; do
        JAX_PLATFORMS=cuda $PY bench/run_qpax.py --config "$cfg" --neq "$neq" --repeats "$REPEATS"
      done
      for cfg in f32 f32tol5 f64tol5 f64; do
        $PY bench/run_cupiqp.py --config "$cfg" --neq "$neq" --repeats "$REPEATS"
      done
    done
  done
  unset CUDA_VISIBLE_DEVICES BENCH_RESULTS_DIR
fi

$PY bench/report.py
