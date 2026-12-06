"""Time qpax `solve_qp` (explicit backend, jit + vmap) on the shared problems.

The device is whatever JAX picks; choose it with JAX_PLATFORMS=cpu / cuda.
Run one config per process: jax_enable_x64 is global and must match the
precision, or float32 runs would silently promote to float64.

    JAX_PLATFORMS=cuda python bench/run_qpax.py --config e32s --neq 8
"""

import argparse
import os
import time

CONFIGS = {
    # TESTS.md's headline config: float32, scaled tolerance, full-precision matmuls.
    "e32s": {"f64": False, "tol_mode": "scaled", "precision": "highest"},
    "e64s": {"f64": True, "tol_mode": "scaled", "precision": "highest"},
    "e64": {"f64": True, "tol_mode": "absolute", "precision": "highest"},
}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", choices=CONFIGS, default="e32s")
    p.add_argument("--neq", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--batches", type=int, nargs="+", default=None)
    p.add_argument("--single", type=int, default=0,
                   help="also time the first N problems one at a time (batch-1 function)")
    p.add_argument("--tag", default="", help="suffix for the config name, e.g. the XLA ISA cap")
    args = p.parse_args()
    cfg = CONFIGS[args.config]
    config = f"{args.config}-{args.tag}" if args.tag else args.config

    import jax

    jax.config.update("jax_enable_x64", cfg["f64"])
    jax.config.update("jax_default_matmul_precision", cfg["precision"])
    import numpy as np
    from qpax.explicit import pdip

    import common as C

    dtype = np.float64 if cfg["f64"] else np.float32
    bank = C.load_problems(args.neq)
    batches = args.batches or list(C.BATCH_SIZES)
    device = jax.devices()[0]

    solve = jax.jit(
        jax.vmap(
            lambda Q, q, A, b, G, h: pdip.solve_qp(
                Q, q, A, b, G, h,
                solver_tol=C.SOLVER_TOL, max_iter=C.MAX_ITER, tol_mode=cfg["tol_mode"],
            )
        )
    )

    rows, x_last = [], None
    for B in batches:
        args_dev = [jax.device_put(bank[k][:B].astype(dtype), device) for k in C.KEYS]
        out = {}

        def run():
            out["r"] = solve(*args_dev)

        def sync():
            jax.block_until_ready(out["r"])

        times = C.time_ms(run, sync, args.repeats)
        x, _, _, _, conv, iters = (np.asarray(v) for v in out["r"])
        rows.append({
            "batch": B,
            "time_ms": C.median(times),
            "times_ms": times,
            "converged": float(np.mean(conv)),
            "iters_median": float(np.median(iters)),
            "iters_max": int(np.max(iters)),
            **C.accuracy(x, bank["x_ref"]),
        })
        x_last = x
        r = rows[-1]
        print(
            f"qpax {config} {device.platform} neq={args.neq} B={B:5d}: "
            f"{r['time_ms']:9.3f} ms  conv {100 * r['converged']:5.1f}%  "
            f"iters {r['iters_median']:.0f}/{r['iters_max']}  err max {r['err_max']:.1e}",
            flush=True,
        )

    single = None
    if args.single:
        # Each problem alone, through the batch-1 compiled function, data already on device.
        probs = [[jax.device_put(bank[k][i:i + 1].astype(dtype), device) for k in C.KEYS]
                 for i in range(args.single)]
        jax.block_until_ready(solve(*probs[0]))  # compile / warm-up
        for a in probs:  # warm-up pass, like the C++ harness
            jax.block_until_ready(solve(*a))
        us = []
        for a in probs:
            t0 = time.perf_counter()
            jax.block_until_ready(solve(*a))
            us.append(1e6 * (time.perf_counter() - t0))
        single = C.latency_stats(us)
        print(f"qpax {config} single problem: median {single['median']:.1f} us, "
              f"p90 {single['p90']:.1f}, max {single['max']:.1f}", flush=True)

    platform = "gpu" if device.platform in ("gpu", "cuda") else device.platform
    C.write_result(
        f"qpax_{config}_{platform}_neq{args.neq}",
        {
            "solver": "qpax",
            "config": config,
            "platform": platform,
            "device": str(device),
            "device_name": "CPU" if platform == "cpu" else device.device_kind,
            "neq": args.neq,
            "settings": {"solver_tol": C.SOLVER_TOL, "max_iter": C.MAX_ITER, **cfg,
                         "xla_flags": os.environ.get("XLA_FLAGS")},
            "versions": {"jax": jax.__version__},
            "rows": rows,
            **({"single_problem_us": single} if single else {}),
        },
        x_last,
    )


if __name__ == "__main__":
    main()
