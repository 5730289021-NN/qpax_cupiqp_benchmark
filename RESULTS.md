# Results: qpax vs cuPIQP

Run [47290908296](https://github.com/5730289021-NN/qpax_cupiqp_benchmark/actions/runs/47290908296) on the self-hosted runner. The runner has an Intel Core Ultra 9 185H, an RTX 4070 Laptop GPU and an RTX 5080, with JAX 0.12.1 and Warp 1.20.0. Versions: qpax `7b14726`, cuPIQP `d538dda`, 5 timed runs per cell. The setup is described in the [README](README.md).

## Summary

The headline comparison is the RTX 5080 at float32: qpax `e32s` (TESTS.md's config) against cuPIQP `f32` (its float32 defaults).

| batch | 0 eq: qpax / cuPIQP | 8 eq | 16 eq |
|---:|---|---|---|
| 1 | 0.87 / 1.99 ms (qpax 2.3x faster) | 2.20 / 3.05 (qpax 1.4x) | 2.33 / 2.83 (qpax 1.2x) |
| 64 | 1.51 / 2.61 (qpax 1.7x) | 3.16 / 3.01 (even) | 3.67 / 3.00 (cuPIQP 1.2x) |
| 4096 | 71.8 / 12.0 (cuPIQP 6.0x*) | 17.5 / 12.7 (cuPIQP 1.4x) | 23.1 / 13.0 (cuPIQP 1.8x) |

\* One float32 qpax problem in the 0-equality bank (and in the CPU run with 8 equalities) runs to the 100-iteration cap. Under `vmap` the whole batch waits for it, which inflates qpax's time at batch 512 and 4096 with 0 equalities. These problems are drawn in float64 and rounded to float32, as in qpax's own baseline comparison. TESTS.md reports the same 1-in-4096 non-convergence there.

- **Below about batch 64, qpax is faster.** One problem takes about 0.9–2.3 ms on the GPU and 0.16–0.27 ms on one CPU core. cuPIQP takes about 2–3.6 ms.
- **From batch 512, cuPIQP is faster in float32.** At batch 4096 it is 1.4–1.8x faster with equalities on the RTX 5080. On the RTX 4070 it is 1.2–1.5x faster.
- **cuPIQP's time barely changes with the equality count** (12.0–13.0 ms at batch 4096). qpax's grows with it.
- **In float64, cuPIQP is faster from batch 8 on both GPUs** (`f64tol5` vs `e64s`): 2.2–4.2x with equalities, 1.3–2.9x without. qpax's float64 path suffers more from consumer GPUs' low float64 throughput.
- **At small batches, most of cuPIQP's time is `update()`.** `solve()` alone takes about 0.6–1.0 ms on the 5080 (1.1–1.7 ms on the 4070) at batch 1–64. `update()` + `solve()` takes 2–3 ms. A loop that changes only some of the data (say `b`), or keeps it in a CUDA graph, would sit between these two numbers.
- **Accuracy at batch 4096**, as max |x − x_ref| per problem:

  | run | median error | max error |
  |---|---|---|
  | cuPIQP `f32` (eps 1e-4) | 1e-5 to 3e-4 | up to 9e-3 |
  | qpax `e32s` | 3e-5 to 5e-5 | about 2–3e-3 |
  | cuPIQP `f32tol5` | 1e-6 to 4e-6 | 3e-5 to 3e-3 |

  At equal tolerance, `f32tol5` costs 0–40% more time than `f32`, and it still beats qpax at batch 4096 with equalities (1.3–1.7x on the 5080).
- **Oddity:** cuPIQP `f64tol5` is *less* accurate than `f32tol5` (median 5e-5–1e-4). Its termination test apparently stops earlier in float64 at the same eps.
- **Cross-check:** cuPIQP float64 at its default tolerance agrees with the reference to a median of about 1e-8. qpax's CPU and GPU results also match TESTS.md (0.157 vs 0.148 ms at batch 1 on the CPU, and 17.5 vs 17.8 ms at batch 4096 with 8 equalities on the 5080).

### cuPIQP `f32`: `update()` + `solve()` vs `solve()` only (ms)

| GPU | eq | 1 | 8 | 64 | 512 | 4096 |
|---|---:|---|---|---|---|---|
| RTX 5080 | 0 | 1.99 / 0.62 | 2.08 / 0.70 | 2.61 / 1.01 | 3.29 / 1.77 | 12.0 / 9.86 |
| RTX 5080 | 8 | 3.05 / 1.01 | 2.96 / 0.96 | 3.01 / 1.01 | 3.63 / 1.62 | 12.7 / 10.1 |
| RTX 5080 | 16 | 2.83 / 0.89 | 2.91 / 0.96 | 3.00 / 1.00 | 3.65 / 1.64 | 13.0 / 10.3 |
| RTX 4070 | 0 | 2.39 / 1.06 | 2.56 / 1.23 | 3.23 / 1.81 | 7.72 / 6.14 | 56.3 / 46.8 |
| RTX 4070 | 8 | 3.49 / 1.72 | 3.57 / 1.67 | 3.89 / 2.15 | 7.41 / 5.53 | 57.2 / 46.5 |
| RTX 4070 | 16 | 3.64 / 1.53 | 3.57 / 1.67 | 3.83 / 1.96 | 7.68 / 5.06 | 55.6 / 44.0 |

## Full tables

Machine: `oak-Prestige-16-AI-Studio-B1VGG`, Intel(R) Core(TM) Ultra 9 185H.

Problems: 32 variables, 64 inequalities, m equalities, Q = I (qpax TESTS.md section 1). Times are the median wall time in ms for the whole batch. qpax: one `jit(vmap(solve_qp))` call. cuPIQP: `update()` + `solve()`. In both cases the data is already on the device, and compile/setup is not timed. Speedup = qpax time / cuPIQP time (> 1: cuPIQP is faster). Both solvers run a batch until its slowest problem stops, so one hard problem sets the time for the whole batch. Check `iterations max`.

### NVIDIA GeForce RTX 4070 Laptop GPU

#### 0 equality constraints

| batch | qpax e32s (CPU) | qpax e32s | qpax e64s | cupiqp f32 | cupiqp f32tol5 | cupiqp f64tol5 | cupiqp f64 | speedup f32 vs e32s | speedup f32tol5 vs e32s | speedup f64tol5 vs e64s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.157 | 1.14 | 2.88 | 2.39 | 2.67 | 4.97 | 5.13 | 0.48x | 0.43x | 0.58x |
| 8 | 0.588 | 2.15 | 6.08 | 2.56 | 2.77 | 3.63 | 3.08 | 0.84x | 0.78x | 1.68x |
| 64 | 4.48 | 2.63 | 8.26 | 3.23 | 3.53 | 4.22 | 4.26 | 0.81x | 0.75x | 1.96x |
| 512 | 362 | 27.4 | 36.6 | 7.72 | 7.24 | 12.8 | 13.3 | 3.55x | 3.78x | 2.86x |
| 4096 | 5702 | 296 | 236 | 56.3 | 73.8 | 102 | 138 | 5.25x | 4.00x | 2.32x |

| run | converged | iterations median / max | error median | error max |
|---|---:|---:|---:|---:|
| qpax e32s (CPU) | 100.0% | 9 / 100 | 5.2e-05 | 1.8e-03 |
| qpax e32s | 100.0% | 9 / 100 | 5.1e-05 | 1.8e-03 |
| qpax e64s | 100.0% | 10 / 15 | 1.0e-06 | 5.2e-05 |
| cupiqp f32 | 100.0% | 6 / 12 | 2.8e-04 | 8.9e-03 |
| cupiqp f32tol5 | 100.0% | 10 / 17 | 4.1e-06 | 1.5e-03 |
| cupiqp f64tol5 | 100.0% | 7 / 10 | 1.1e-04 | 3.3e-03 |
| cupiqp f64 | 100.0% | 9 / 12 | 1.4e-08 | 3.2e-05 |

Convergence, iterations and error are at batch 4096. Error = max |x − x_ref| per problem, against the float64 reference (qpax e64, scaled tol 1e-9).

#### 8 equality constraints

| batch | qpax e32s (CPU) | qpax e32s | qpax e64s | cupiqp f32 | cupiqp f32tol5 | cupiqp f64tol5 | cupiqp f64 | speedup f32 vs e32s | speedup f32tol5 vs e32s | speedup f64tol5 vs e64s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.252 | 2.84 | 7.4 | 3.49 | 3.48 | 6.5 | 6.55 | 0.81x | 0.82x | 1.14x |
| 8 | 0.877 | 4.22 | 10.9 | 3.57 | 3.38 | 3.6 | 3.86 | 1.18x | 1.25x | 3.03x |
| 64 | 6.9 | 4.63 | 13 | 3.89 | 3.65 | 4.54 | 4.53 | 1.19x | 1.27x | 2.87x |
| 512 | 73 | 8.87 | 49 | 7.41 | 7.04 | 13.3 | 15.2 | 1.20x | 1.26x | 3.68x |
| 4096 | 7964 | 66.4 | 378 | 57.2 | 65.1 | 103 | 128 | 1.16x | 1.02x | 3.68x |

| run | converged | iterations median / max | error median | error max |
|---|---:|---:|---:|---:|
| qpax e32s (CPU) | 100.0% | 9 / 100 | 4.4e-05 | 2.7e-03 |
| qpax e32s | 100.0% | 9 / 16 | 4.4e-05 | 2.7e-03 |
| qpax e64s | 100.0% | 10 / 15 | 1.1e-06 | 4.9e-05 |
| cupiqp f32 | 100.0% | 8 / 11 | 2.2e-05 | 1.9e-03 |
| cupiqp f32tol5 | 100.0% | 9 / 13 | 2.1e-06 | 3.1e-05 |
| cupiqp f64tol5 | 100.0% | 7 / 9 | 8.4e-05 | 3.2e-03 |
| cupiqp f64 | 100.0% | 9 / 12 | 1.2e-08 | 3.3e-05 |

Convergence, iterations and error are at batch 4096. Error = max |x − x_ref| per problem, against the float64 reference (qpax e64, scaled tol 1e-9).

#### 16 equality constraints

| batch | qpax e32s (CPU) | qpax e32s | qpax e64s | cupiqp f32 | cupiqp f32tol5 | cupiqp f64tol5 | cupiqp f64 | speedup f32 vs e32s | speedup f32tol5 vs e32s | speedup f64tol5 vs e64s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.273 | 3.04 | 6.8 | 3.64 | 3.37 | 6.54 | 6.58 | 0.83x | 0.90x | 1.04x |
| 8 | 1.09 | 3.97 | 10.2 | 3.57 | 3.4 | 3.95 | 4.08 | 1.11x | 1.17x | 2.59x |
| 64 | 9.22 | 4.87 | 14.5 | 3.83 | 3.72 | 4.63 | 4.82 | 1.27x | 1.31x | 3.13x |
| 512 | 121 | 9.98 | 54.2 | 7.68 | 7.31 | 14.1 | 14.8 | 1.30x | 1.37x | 3.85x |
| 4096 | 1646 | 84.9 | 419 | 55.6 | 73.5 | 107 | 134 | 1.53x | 1.15x | 3.91x |

| run | converged | iterations median / max | error median | error max |
|---|---:|---:|---:|---:|
| qpax e32s (CPU) | 100.0% | 9 / 18 | 2.6e-05 | 2.7e-03 |
| qpax e32s | 100.0% | 9 / 18 | 2.6e-05 | 2.7e-03 |
| qpax e64s | 100.0% | 10 / 15 | 7.6e-07 | 1.2e-04 |
| cupiqp f32 | 100.0% | 7 / 10 | 1.3e-05 | 1.2e-03 |
| cupiqp f32tol5 | 100.0% | 8 / 12 | 1.2e-06 | 1.1e-04 |
| cupiqp f64tol5 | 100.0% | 7 / 9 | 4.7e-05 | 2.4e-03 |
| cupiqp f64 | 100.0% | 9 / 12 | 7.0e-09 | 3.8e-05 |

Convergence, iterations and error are at batch 4096. Error = max |x − x_ref| per problem, against the float64 reference (qpax e64, scaled tol 1e-9).

### NVIDIA GeForce RTX 5080

#### 0 equality constraints

| batch | qpax e32s (CPU) | qpax e32s | qpax e64s | cupiqp f32 | cupiqp f32tol5 | cupiqp f64tol5 | cupiqp f64 | speedup f32 vs e32s | speedup f32tol5 vs e32s | speedup f64tol5 vs e64s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.157 | 0.873 | 1.85 | 1.99 | 2.22 | 3.18 | 3.77 | 0.44x | 0.39x | 0.58x |
| 8 | 0.588 | 1.59 | 3.22 | 2.08 | 2.33 | 2.46 | 2.66 | 0.76x | 0.68x | 1.31x |
| 64 | 4.48 | 1.51 | 4.08 | 2.61 | 2.83 | 2.73 | 3.26 | 0.58x | 0.53x | 1.49x |
| 512 | 362 | 13.5 | 11.2 | 3.29 | 3.82 | 4.78 | 5.91 | 4.11x | 3.54x | 2.33x |
| 4096 | 5702 | 71.8 | 70.4 | 12 | 16.9 | 29.3 | 33.8 | 5.97x | 4.25x | 2.40x |

| run | converged | iterations median / max | error median | error max |
|---|---:|---:|---:|---:|
| qpax e32s (CPU) | 100.0% | 9 / 100 | 5.2e-05 | 1.8e-03 |
| qpax e32s | 100.0% | 9 / 100 | 5.2e-05 | 1.8e-03 |
| qpax e64s | 100.0% | 10 / 15 | 1.0e-06 | 5.2e-05 |
| cupiqp f32 | 100.0% | 6 / 12 | 2.9e-04 | 8.9e-03 |
| cupiqp f32tol5 | 100.0% | 10 / 18 | 4.2e-06 | 3.0e-03 |
| cupiqp f64tol5 | 100.0% | 7 / 10 | 1.1e-04 | 3.3e-03 |
| cupiqp f64 | 100.0% | 9 / 12 | 1.4e-08 | 3.2e-05 |

Convergence, iterations and error are at batch 4096. Error = max |x − x_ref| per problem, against the float64 reference (qpax e64, scaled tol 1e-9).

#### 8 equality constraints

| batch | qpax e32s (CPU) | qpax e32s | qpax e64s | cupiqp f32 | cupiqp f32tol5 | cupiqp f64tol5 | cupiqp f64 | speedup f32 vs e32s | speedup f32tol5 vs e32s | speedup f64tol5 vs e64s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.252 | 2.2 | 4.74 | 3.05 | 3.16 | 4.48 | 5.08 | 0.72x | 0.70x | 1.06x |
| 8 | 0.877 | 2.9 | 6.92 | 2.96 | 3.08 | 2.89 | 3.49 | 0.98x | 0.94x | 2.39x |
| 64 | 6.9 | 3.16 | 7.94 | 3.01 | 3.17 | 3.15 | 3.51 | 1.05x | 1.00x | 2.52x |
| 512 | 73 | 3.64 | 17.6 | 3.63 | 3.85 | 5.36 | 6.46 | 1.00x | 0.95x | 3.29x |
| 4096 | 7964 | 17.5 | 115 | 12.7 | 13.5 | 29.4 | 36.7 | 1.38x | 1.29x | 3.91x |

| run | converged | iterations median / max | error median | error max |
|---|---:|---:|---:|---:|
| qpax e32s (CPU) | 100.0% | 9 / 100 | 4.4e-05 | 2.7e-03 |
| qpax e32s | 100.0% | 9 / 16 | 4.4e-05 | 2.7e-03 |
| qpax e64s | 100.0% | 10 / 15 | 1.1e-06 | 4.9e-05 |
| cupiqp f32 | 100.0% | 8 / 11 | 2.2e-05 | 1.5e-03 |
| cupiqp f32tol5 | 100.0% | 9 / 12 | 2.2e-06 | 3.1e-05 |
| cupiqp f64tol5 | 100.0% | 7 / 9 | 8.4e-05 | 3.2e-03 |
| cupiqp f64 | 100.0% | 9 / 12 | 1.2e-08 | 3.3e-05 |

Convergence, iterations and error are at batch 4096. Error = max |x − x_ref| per problem, against the float64 reference (qpax e64, scaled tol 1e-9).

#### 16 equality constraints

| batch | qpax e32s (CPU) | qpax e32s | qpax e64s | cupiqp f32 | cupiqp f32tol5 | cupiqp f64tol5 | cupiqp f64 | speedup f32 vs e32s | speedup f32tol5 vs e32s | speedup f64tol5 vs e64s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.273 | 2.33 | 4.39 | 2.83 | 3.1 | 4.49 | 5.02 | 0.82x | 0.75x | 0.98x |
| 8 | 1.09 | 3.1 | 7.18 | 2.91 | 3.17 | 3.23 | 3.54 | 1.07x | 0.98x | 2.22x |
| 64 | 9.22 | 3.67 | 8.84 | 3 | 3.16 | 3.35 | 3.75 | 1.23x | 1.16x | 2.64x |
| 512 | 121 | 4.55 | 19.7 | 3.65 | 3.76 | 5.52 | 6.16 | 1.25x | 1.21x | 3.56x |
| 4096 | 1646 | 23.1 | 128 | 13 | 13.9 | 30.5 | 37.9 | 1.77x | 1.66x | 4.21x |

| run | converged | iterations median / max | error median | error max |
|---|---:|---:|---:|---:|
| qpax e32s (CPU) | 100.0% | 9 / 18 | 2.6e-05 | 2.7e-03 |
| qpax e32s | 100.0% | 9 / 18 | 2.6e-05 | 2.7e-03 |
| qpax e64s | 100.0% | 10 / 15 | 7.6e-07 | 1.2e-04 |
| cupiqp f32 | 100.0% | 7 / 11 | 1.3e-05 | 1.2e-03 |
| cupiqp f32tol5 | 100.0% | 8 / 12 | 1.2e-06 | 1.2e-04 |
| cupiqp f64tol5 | 100.0% | 7 / 9 | 4.7e-05 | 2.4e-03 |
| cupiqp f64 | 100.0% | 9 / 12 | 7.0e-09 | 3.8e-05 |

Convergence, iterations and error are at batch 4096. Error = max |x − x_ref| per problem, against the float64 reference (qpax e64, scaled tol 1e-9).
