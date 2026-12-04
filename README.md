# qpax vs cuPIQP benchmark

**Latest results: [RESULTS.md](RESULTS.md).**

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
SKIP_GPU=1 scripts/run_all.sh   # qpax on the CPU only
```

Individual pieces: `bench/make_problems.py`, `bench/run_qpax.py --config e32s --neq 8`,
`bench/run_cupiqp.py --config f32 --neq 8`, `bench/report.py` (writes `results/REPORT.md`).
