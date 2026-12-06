# Results: CPU solvers (PIQP, quadprog, eigen-qld) vs qpax, SSE2 / AVX2 / AVX-512

`SKIP_GPU=1 scripts/run_all.sh` in a cloud VM: 4 vCPUs of an Intel Xeon (family 6, model 207,
Emerald Rapids) at 2.1 GHz, KVM, no GPU. Everything runs pinned to one core. The setup is in the
[README](README.md#cpu-solvers-piqp-quadprog-eigen-qld). Versions: PIQP `0fec7e7`, quadprog
`d37244a`, eigen-qld `2cd9592`, qpax `7b14726`, JAX 0.12.1, g++/gfortran 13.3, Eigen 3.4.0.
5 timed runs per batch cell. It is a shared VM, so treat differences under about 10% as noise,
especially at batch 1–8.

## Summary

Single problem, median µs over the 4096 problems, each timed alone (best build in **bold**):

| run | 0 eq: base / avx2 / avx512 | 8 eq | 16 eq | max error |
|---|---|---|---|---:|
| quadprog f64 | 89 / **84** / 91 | 114 / **103** / 121 | 140 / **123** / 146 | 2e-7 |
| eigen-qld f64 | 106 / **96** / **96** | 129 / **118** / **118** | 154 / **142** / 148 | 2e-7 |
| PIQP f64 (eps 1e-8) | 247 / 184 / **183** | 273 / 193 / **183** | 263 / 191 / **181** | 3e-5 |
| PIQP f64 (eps 1e-5) | 205 / **153** / 157 | 246 / 161 / **154** | 227 / 160 / **159** | 3e-3 |
| PIQP f32 (eps 1e-4) | 150 / **117** / 134 | 256 / 234 / **213** | 256 / **202** / 230 | 1e-2 |
| PIQP f32 (eps 1e-5) | 237 / **196** / 209 | 287 / **212** / 239 | 288 / **229** / 262 | 3e-3 |
| qpax e32s (XLA ISA cap) | 333 / 332 / **331** | 452 / 458 / **448** | **491** / 492 / 494 | 3e-3 |

- **The active-set solvers are fastest on these problems.** quadprog takes 84–123 µs per problem
  and eigen-qld 96–142 µs. Both match the reference to about 1e-9 median (2e-7 max). They are
  1.3–2.2x faster than PIQP f64 (best build each) and about 4x faster than qpax per problem.
- **AVX2 helps PIQP the most.** At float64 it is 1.35–1.6x faster than the SSE2 build, because
  its dense KKT factorization is vectorized Eigen code. quadprog and eigen-qld gain 5–15%,
  since their loops are mostly scalar Givens/QR updates.
- **AVX-512 adds little over AVX2.** PIQP f64 gains another 0–5%. quadprog gets 8–19% slower,
  and float32 PIQP is mostly slower too (up to 15%).
  With 32 variables, the vectors are too short to fill 512-bit registers.
- **PIQP float32 is not faster than float64 here.** It needs more iterations (up to 50 vs 12),
  and at batch 4096 (AVX-512 build) it takes 0.8–1.4x the float64 time. It is also less accurate.
- **qpax is flat across ISA caps** (±1%). Its single-problem time is dominated by XLA dispatch
  and while-loop overhead, not by vector width.
- **Batch 4096 = 4096 single solves in a row.** quadprog takes 0.33–0.52 s (AVX2) and PIQP f64
  0.74–0.78 s (AVX-512). qpax takes 3.2 s with 16 equalities, and 10–15 s with 0 or 8: one
  problem there runs to the 100-iteration cap, and under `vmap` the whole batch waits for it.
  For comparison, cuPIQP's batch-4096 time on an RTX 5080 was 12–13 ms (see [RESULTS.md](RESULTS.md)).
- **PIQP at its default eps (1e-8) still has a max error of 3e-5 against the reference.** The
  median error is about 1e-8. Its stopping test uses residuals, not the error in x, and a few
  problems have a flat optimum.

## Full tables

### CPU solvers, one core: base / avx2 / avx512 builds

PIQP (dense, C++), quadprog (C) and eigen-qld (Fortran QLD) are built as `-O3` (base: x86-64 baseline, SSE2, 128-bit), `-O3 -mavx2 -mfma` (avx2: 256-bit) and `-O3` + AVX-512 F/CD/VL/DQ/BW (avx512: 512-bit). qpax is run with XLA capped to the matching ISA (`--xla_cpu_max_isa=SSE4_2` / `AVX2` / `AVX512`). One core.

#### 0 equality constraints

**Single problem**, each of the 4096 problems timed alone: median (p90) in µs, base / avx2 / avx512.

| run | base | avx2 | avx512 | best vs base |
|---|---:|---:|---:|---:|
| qpax e32s | 333 (386) | 332 (386) | 331 (385) | 1.01x |
| piqp f64 | 247 (277) | 184 (252) | 183 (224) | 1.35x |
| piqp f64tol5 | 205 (226) | 153 (176) | 157 (205) | 1.34x |
| piqp f32 | 150 (248) | 117 (190) | 134 (210) | 1.28x |
| piqp f32tol5 | 237 (299) | 196 (272) | 209 (295) | 1.21x |
| quadprog f64 | 89 (106) | 84 (107) | 91 (112) | 1.06x |
| eigen-qld f64 | 106 (125) | 96 (117) | 96 (115) | 1.10x |

**Batch**, solved one problem after another: median ms for the whole batch, base / avx2 / avx512.

| batch | qpax e32s | piqp f64 | piqp f64tol5 | piqp f32 | piqp f32tol5 | quadprog f64 | eigen-qld f64 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.288 / 0.298 / 0.337 | 0.226 / 0.204 / 0.179 | 0.182 / 0.131 / 0.134 | 0.118 / 0.0929 / 0.101 | 0.241 / 0.17 / 0.208 | 0.0956 / 0.0794 / 0.137 | 0.15 / 0.0978 / 0.1 |
| 8 | 1.21 / 1.17 / 1.14 | 1.9 / 1.36 / 1.59 | 1.62 / 1.59 / 1.23 | 1.06 / 0.892 / 1.05 | 1.9 / 1.73 / 1.49 | 0.724 / 0.632 / 1.09 | 0.833 / 0.762 / 0.748 |
| 64 | 9.38 / 8.8 / 8.74 | 16.1 / 12.1 / 12.7 | 13.3 / 11.9 / 14.3 | 10.7 / 8.14 / 9.4 | 16 / 12.3 / 13 | 5.8 / 5.23 / 8.67 | 6.83 / 6.19 / 6.08 |
| 512 | 722 / 716 / 730 | 143 / 94.9 / 103 | 107 / 77.9 / 79.4 | 89 / 69.5 / 79.7 | 131 / 99.3 / 108 | 47.8 / 41.7 / 50.2 | 56.1 / 49.9 / 50.6 |
| 4096 | 9768 / 10072 / 10914 | 1047 / 789 / 741 | 902 / 623 / 642 | 708 / 586 / 614 | 1018 / 785 / 881 | 384 / 334 / 386 | 443 / 402 / 399 |

| run | converged | iterations median / max | error median | error max |
|---|---:|---:|---:|---:|
| qpax e32s | 100.0% | 9 / 100 | 5.2e-05 | 1.8e-03 |
| piqp f64 | 100.0% | 9 / 12 | 1.5e-08 | 3.2e-05 |
| piqp f64tol5 | 100.0% | 7 / 10 | 1.4e-04 | 3.3e-03 |
| piqp f32 | 100.0% | 6 / 19 | 4.2e-04 | 7.9e-03 |
| piqp f32tol5 | 100.0% | 9 / 50 | 2.7e-06 | 2.1e-03 |
| quadprog f64 | 100.0% | 29 / 41 | 1.2e-09 | 5.4e-08 |
| eigen-qld f64 | 100.0% | not reported | 1.2e-09 | 5.4e-08 |

Convergence, iterations and error at batch 4096, widest build (the builds agree up to rounding).

#### 8 equality constraints

**Single problem**, each of the 4096 problems timed alone: median (p90) in µs, base / avx2 / avx512.

| run | base | avx2 | avx512 | best vs base |
|---|---:|---:|---:|---:|
| qpax e32s | 452 (567) | 458 (560) | 448 (521) | 1.01x |
| piqp f64 | 273 (320) | 193 (231) | 183 (210) | 1.49x |
| piqp f64tol5 | 246 (332) | 161 (191) | 154 (172) | 1.60x |
| piqp f32 | 256 (393) | 234 (385) | 213 (310) | 1.20x |
| piqp f32tol5 | 287 (399) | 212 (297) | 239 (333) | 1.36x |
| quadprog f64 | 114 (137) | 103 (127) | 121 (162) | 1.10x |
| eigen-qld f64 | 129 (155) | 118 (148) | 118 (141) | 1.09x |

**Batch**, solved one problem after another: median ms for the whole batch, base / avx2 / avx512.

| batch | qpax e32s | piqp f64 | piqp f64tol5 | piqp f32 | piqp f32tol5 | quadprog f64 | eigen-qld f64 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.502 / 0.498 / 0.858 | 0.253 / 0.184 / 0.172 | 0.213 / 0.152 / 0.146 | 0.56 / 0.298 / 0.232 | 0.363 / 0.196 / 0.238 | 0.104 / 0.091 / 0.0952 | 0.104 / 0.0927 / 0.166 |
| 8 | 2.07 / 2.07 / 2.06 | 2.05 / 1.45 / 1.4 | 1.75 / 1.24 / 1.18 | 4.95 / 2.8 / 2.33 | 2.95 / 1.72 / 2.37 | 0.961 / 0.884 / 0.92 | 1.01 / 0.875 / 1.04 |
| 64 | 17.2 / 16.6 / 20.8 | 17.1 / 11.9 / 11.8 | 14.4 / 10.5 / 10.1 | 37 / 14.4 / 14.1 | 19.6 / 15 / 16.1 | 8.09 / 6.58 / 7.36 | 8.19 / 7.23 / 8.37 |
| 512 | 166 / 169 / 162 | 141 / 101 / 93.7 | 113 / 95 / 82.4 | 144 / 108 / 113 | 169 / 124 / 126 | 59.3 / 52.4 / 62.3 | 78.6 / 58.9 / 61.7 |
| 4096 | 14573 / 15391 / 14426 | 1171 / 843 / 777 | 954 / 778 / 656 | 1280 / 917 / 911 | 1248 / 950 / 1052 | 504 / 434 / 509 | 593 / 488 / 511 |

| run | converged | iterations median / max | error median | error max |
|---|---:|---:|---:|---:|
| qpax e32s | 100.0% | 9 / 100 | 4.4e-05 | 2.7e-03 |
| piqp f64 | 100.0% | 9 / 12 | 1.2e-08 | 3.3e-05 |
| piqp f64tol5 | 100.0% | 7 / 9 | 9.9e-05 | 3.2e-03 |
| piqp f32 | 100.0% | 8 / 32 | 3.7e-05 | 8.5e-03 |
| piqp f32tol5 | 100.0% | 9 / 35 | 2.6e-06 | 2.4e-03 |
| quadprog f64 | 100.0% | 34 / 48 | 8.2e-10 | 1.7e-07 |
| eigen-qld f64 | 100.0% | not reported | 8.2e-10 | 1.7e-07 |

Convergence, iterations and error at batch 4096, widest build (the builds agree up to rounding).

#### 16 equality constraints

**Single problem**, each of the 4096 problems timed alone: median (p90) in µs, base / avx2 / avx512.

| run | base | avx2 | avx512 | best vs base |
|---|---:|---:|---:|---:|
| qpax e32s | 491 (579) | 492 (587) | 494 (600) | 1.00x |
| piqp f64 | 263 (292) | 191 (212) | 181 (202) | 1.45x |
| piqp f64tol5 | 227 (326) | 160 (177) | 159 (185) | 1.43x |
| piqp f32 | 256 (370) | 202 (310) | 230 (341) | 1.27x |
| piqp f32tol5 | 288 (415) | 229 (333) | 262 (392) | 1.26x |
| quadprog f64 | 140 (170) | 123 (146) | 146 (176) | 1.14x |
| eigen-qld f64 | 154 (183) | 142 (166) | 148 (182) | 1.09x |

**Batch**, solved one problem after another: median ms for the whole batch, base / avx2 / avx512.

| batch | qpax e32s | piqp f64 | piqp f64tol5 | piqp f32 | piqp f32tol5 | quadprog f64 | eigen-qld f64 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.534 / 0.501 / 0.513 | 0.263 / 0.185 / 0.174 | 0.217 / 0.159 / 0.158 | 0.285 / 0.212 / 0.237 | 0.335 / 0.214 / 0.248 | 0.109 / 0.109 / 0.114 | 0.126 / 0.116 / 0.127 |
| 8 | 2.57 / 2.44 / 2.59 | 2.05 / 1.47 / 1.42 | 1.74 / 1.3 / 1.23 | 2.19 / 1.74 / 1.89 | 2.46 / 1.8 / 2.01 | 0.929 / 0.851 / 0.985 | 1.02 / 0.964 / 1.05 |
| 64 | 22.3 / 21.7 / 23 | 17.4 / 12.3 / 11.8 | 15.2 / 10.5 / 10 | 18.8 / 13.1 / 15.5 | 20.7 / 15.1 / 17 | 8.73 / 7.63 / 9.76 | 9.57 / 8.78 / 9.77 |
| 512 | 242 / 250 / 273 | 147 / 99.2 / 95.7 | 117 / 82.3 / 82 | 140 / 113 / 123 | 158 / 124 / 141 | 71.1 / 64.6 / 79 | 78.7 / 72.9 / 76.9 |
| 4096 | 3220 / 3399 / 3284 | 1152 / 837 / 768 | 947 / 677 / 665 | 1179 / 923 / 1043 | 1329 / 999 / 1179 | 565 / 517 / 636 | 633 / 577 / 650 |

| run | converged | iterations median / max | error median | error max |
|---|---:|---:|---:|---:|
| qpax e32s | 100.0% | 9 / 18 | 2.6e-05 | 2.7e-03 |
| piqp f64 | 100.0% | 9 / 12 | 6.9e-09 | 3.3e-05 |
| piqp f64tol5 | 100.0% | 7 / 9 | 5.6e-05 | 2.8e-03 |
| piqp f32 | 100.0% | 8 / 34 | 2.3e-05 | 1.1e-02 |
| piqp f32tol5 | 100.0% | 10 / 36 | 1.8e-06 | 2.6e-03 |
| quadprog f64 | 100.0% | 39 / 54 | 6.1e-10 | 1.7e-07 |
| eigen-qld f64 | 100.0% | not reported | 6.1e-10 | 1.7e-07 |

Convergence, iterations and error at batch 4096, widest build (the builds agree up to rounding).
