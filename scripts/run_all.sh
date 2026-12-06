#!/usr/bin/env bash
# Run the whole benchmark: problems, qpax (CPU + each GPU), cuPIQP (each GPU),
# the CPU solvers PIQP / quadprog / eigen-qld (one core; SSE2, AVX2 and AVX-512 builds), report.
#
#   CUDA=13 GPUS="0 1" scripts/run_all.sh   # needs uv and an NVIDIA GPU
#   SKIP_GPU=1 scripts/run_all.sh           # qpax on the CPU only
#
# Env: CUDA (12|13, default 13); GPUS: GPU indices in PCI bus order, as nvidia-smi
# lists them (default: all); REPEATS (default 5); CPU_CORE (default 2);
# NEQS (default "0 8 16"); SKIP_CPU=1; SKIP_GPU=1; SKIP_CPU_SOLVERS=1;
# CPU_BUILDS (default "base avx2", plus "avx512" if the CPU has it).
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

if [[ -z "${SKIP_CPU_SOLVERS:-}" ]] && ! { command -v gfortran >/dev/null \
    && [[ -f ${EIGEN_INC:-/usr/include/eigen3}/Eigen/Dense ]]; }; then
  echo "::warning::skipping PIQP/quadprog/eigen-qld: needs gfortran and Eigen 3 headers" \
    "(apt install gfortran libeigen3-dev, or set EIGEN_INC)"
  SKIP_CPU_SOLVERS=1
fi
if [[ -z "${SKIP_CPU_SOLVERS:-}" ]]; then
  # PIQP (dense), quadprog and eigen-qld, compiled as -O3 (SSE2), + AVX2/FMA, + AVX-512.
  # The AVX-512 build only runs on a CPU that has AVX-512 (CPU_BUILDS to choose).
  # qpax is re-run with XLA capped to the matching vector ISA for a like-for-like column
  # (XLA's default above uses every ISA the CPU has, e.g. AVX-512).
  if [[ -z "${CPU_BUILDS:-}" ]]; then
    CPU_BUILDS="base avx2"
    grep -qw avx512f /proc/cpuinfo && CPU_BUILDS+=" avx512"
  fi
  VARIANTS="$CPU_BUILDS" scripts/build_cpu.sh
  PIN=()
  command -v taskset >/dev/null && PIN=(taskset -c "$CPU_CORE")
  XLA1="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
  for neq in $NEQS; do
    for build in $CPU_BUILDS; do
      case $build in base) isa=SSE4_2 ;; avx2) isa=AVX2 ;; avx512) isa=AVX512 ;; esac
      BENCH_RESULTS_DIR=results/cpu JAX_PLATFORMS=cpu XLA_FLAGS="$XLA1 --xla_cpu_max_isa=$isa" \
        "${PIN[@]}" $PY bench/run_qpax.py --config e32s --tag "$build" --neq "$neq" --repeats "$REPEATS" \
        --single 4096
      for s in piqp_f64 piqp_f64tol5 piqp_f32 piqp_f32tol5 quadprog qld; do
        BENCH_RESULTS_DIR=results/cpu "${PIN[@]}" $PY bench/run_cpu_solvers.py \
          --solver "$s" --build "$build" --neq "$neq" --repeats "$REPEATS"
      done
    done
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
