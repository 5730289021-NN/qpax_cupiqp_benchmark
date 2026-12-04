#!/usr/bin/env bash
# Run the whole benchmark: problems, qpax (CPU + GPU), cuPIQP (GPU), report.
#
#   CUDA=13 scripts/run_all.sh            # needs uv and an NVIDIA GPU
#   SKIP_GPU=1 scripts/run_all.sh         # qpax on the CPU only
#
# Env: CUDA (12|13, default 13), REPEATS (default 5), CPU_CORE (default 2),
#      NEQS (default "0 8 16"), SKIP_CPU=1, SKIP_GPU=1.
set -euo pipefail
cd "$(dirname "$0")/.."

CUDA=${CUDA:-13}
REPEATS=${REPEATS:-5}
CPU_CORE=${CPU_CORE:-2}
NEQS=${NEQS:-"0 8 16"}

if [[ -n "${SKIP_GPU:-}" ]]; then
  uv sync
else
  uv sync --extra "cuda$CUDA"
fi
PY="uv run --no-sync python"

JAX_PLATFORMS=cpu $PY bench/make_problems.py --neq $NEQS

for neq in $NEQS; do
  if [[ -z "${SKIP_CPU:-}" ]]; then
    # One core, XLA single-threaded: the setting qpax's TESTS.md uses for CPU numbers.
    PIN=()
    command -v taskset >/dev/null && PIN=(taskset -c "$CPU_CORE")
    JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
      "${PIN[@]}" $PY bench/run_qpax.py --config e32s --neq "$neq" --repeats "$REPEATS"
  fi
  if [[ -z "${SKIP_GPU:-}" ]]; then
    for cfg in e32s e64s; do
      JAX_PLATFORMS=cuda $PY bench/run_qpax.py --config "$cfg" --neq "$neq" --repeats "$REPEATS"
    done
    for cfg in f32 f32tol5 f64tol5; do
      $PY bench/run_cupiqp.py --config "$cfg" --neq "$neq" --repeats "$REPEATS"
    done
  fi
done

$PY bench/report.py
