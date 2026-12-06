# qpax vs cuPIQP benchmark

**Latest results: [RESULTS.md](RESULTS.md) (GPU), [RESULTS_CPU.md](RESULTS_CPU.md) (CPU solvers PIQP, quadprog, eigen-qld; SSE2 / AVX2 / AVX-512).**

Compares the batched QP solvers [qpax](https://github.com/5730289021-NN/qpax) (JAX) and
[cuPIQP](https://github.com/5730289021-NN/cupiqp) (NVIDIA Warp) on the same problems.
Both are pinned to specific commits in `pyproject.toml`.

## Problems

The synthetic problems from qpax's [TESTS.md section 1](https://github.com/5730289021-NN/qpax/blob/main/TESTS.md#1-synthetic-batched-qps-cpu-vs-gpu-and-baseline-solvers):
32 variables, 64 inequalities, m ∈ {0, 8, 16} equalities, Q = I (projection of a random point
onto a random polytope), seed 7, batch sizes 1, 8, 64, 512 and 4096. `bench/make_problems.py`
draws them once in float64 and saves them under `data/`. Every run casts the same problems to its
own precision. It also saves a reference solution (qpax float64, `tol_mode="scaled"`, tolerance 1e-9) for checking accuracy.

## What is timed

| run | what | stopping rule |
|---|---|---|
| `qpax e32s` | `jit(vmap(solve_qp))`, explicit backend, float32, full-precision matmuls (TESTS.md's headline config) | `solver_tol=1e-5`, `tol_mode="scaled"`, `max_iter=100` |
| `qpax e64s` | same, float64 | same |
| `cupiqp f32` | `DenseSolver(wp.float32)`: `update()` + `solve()` | cuPIQP float32 defaults (eps 1e-4), `max_iter=100` |
| `cupiqp f32tol5` | same | eps_abs = eps_rel = gap eps = 1e-5 |
| `cupiqp f64tol5` | `DenseSolver(wp.float64)` | eps 1e-5 |
| `cupiqp f64` | same | cuPIQP float64 defaults (eps 1e-8): a cross-check of the reference |

- The problem data is already on the device before timing starts. qpax's jit compile and cuPIQP's `setup()` (allocation, kernel build, CUDA-graph capture) run in an untimed warm-up.
- Each number is the median of `REPEATS` (default 5) runs after one warm-up.
- Each GPU gets its own pass with only that GPU visible (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES`), so JAX and Warp always use the same card. `GPUS="1"` restricts the run to one GPU.
- cuPIQP's `solve()`-only time is also recorded (`solve_only_ms` in the JSON).
- qpax on the CPU is pinned to one core with XLA single-threaded, as in TESTS.md. cuPIQP is GPU-only.
- The two solvers use different stopping tests: qpax uses scaled KKT residuals, and cuPIQP uses PIQP's absolute and relative residuals and duality gap. That is why the report shows each run's error against the shared reference, next to its time.

## CPU solvers: PIQP, quadprog, eigen-qld

The same problems are also solved by three CPU solvers, on one core:

| run | library | method | stopping rule |
|---|---|---|---|
| `piqp f64` | [PIQP](https://github.com/PREDICT-EPFL/piqp) `DenseSolver<double>` (C++, header-only) | proximal interior point | PIQP defaults (eps 1e-8 abs, 1e-9 rel), `max_iter=100` |
| `piqp f64tol5` | same | same | eps_abs = eps_rel = gap eps = 1e-5 |
| `piqp f32` | `DenseSolver<float>` | same | eps 1e-4 (like cuPIQP `f32`) |
| `piqp f32tol5` | `DenseSolver<float>` | same | eps 1e-5 |
| `quadprog f64` | [quadprog](https://github.com/quadprog/quadprog) `qpgen2_` (C) | Goldfarb–Idnani dual active set | exact (active set) |
| `eigen-qld f64` | [eigen-qld](https://github.com/jrl-umi3218/eigen-qld) `Eigen::QLD` (Fortran QLD) | Schittkowski's QL dual active set | eps 1e-12 (default) |

- `cpu/bench_cpu.cpp` links all three into one C++ program, so no Python call overhead is
  timed. `scripts/build_cpu.sh` clones them at pinned commits into `third_party/` and builds it
  three times: `build/cpu-base` with `-O3` (x86-64 baseline: SSE2, 128-bit vectors),
  `build/cpu-avx2` with `-O3 -mavx2 -mfma` (256-bit) and `build/cpu-avx512` with AVX-512
  F/CD/VL/DQ/BW added (512-bit; `run_all.sh` runs it only on a CPU with AVX-512). It needs g++,
  gfortran and the Eigen 3.4 headers (`apt install gfortran libeigen3-dev`; `run_all.sh` skips
  this part without them).
- A batch of B problems is solved one after another. Per problem, the timed work is copying
  its data into a solver that was allocated beforehand (PIQP: `update()` with all data, then
  `solve()`), and solving. Same median-of-`REPEATS` after one warm-up as above.
- **Single-problem latency:** each of the 4096 problems is also solved and timed on its own
  (after a warm-up pass); the report gives the median and p90 (`single_problem_us` in the
  JSON). For qpax this is the batch-1 `jit(vmap(solve_qp))` function, data already on the device.
- qpax is re-run on the CPU with XLA capped to the matching ISA
  (`--xla_cpu_max_isa=SSE4_2` / `AVX2` / `AVX512`): XLA otherwise uses every ISA the host
  has. Its config is tagged `e32s-base` / `e32s-avx2` / `e32s-avx512`.
- `bench/run_cpu_solvers.py --solver piqp_f64 --build avx2 --neq 8` runs one of them.

## Running

On the self-hosted GPU runner, through GitHub Actions: push a change to `bench/`, `scripts/`
or `pyproject.toml`, or start **Actions → benchmark → Run workflow**. Inputs:

- `cuda`: 12 or 13
- `repeats`
- `neqs`

The report appears in the run summary, and `results/` is uploaded as an artifact.

Locally (needs [uv](https://docs.astral.sh/uv/) and, for the GPU runs, an NVIDIA GPU):

```bash
CUDA=13 scripts/run_all.sh
```

```bash
SKIP_GPU=1 scripts/run_all.sh   # CPU only: qpax, PIQP, quadprog, eigen-qld
```

Individual pieces: `bench/make_problems.py`, `bench/run_qpax.py --config e32s --neq 8`,
`bench/run_cupiqp.py --config f32 --neq 8`, `bench/report.py` (writes `results/REPORT.md`).
