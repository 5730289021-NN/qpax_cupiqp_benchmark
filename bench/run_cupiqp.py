"""Time cuPIQP `DenseSolver` (batched, CUDA graph) on the shared problems.

For each batch size a solver is `setup()` once (allocation, kernel build and
CUDA-graph capture are not timed, like qpax's jit compile), then each timed
run is `update(<all data>)` + `solve()` + stream sync: everything needed to
solve a fresh batch whose data is already on the GPU. `solve()` alone is
recorded too.

    python bench/run_cupiqp.py --config f32 --neq 8
"""

import argparse

CONFIGS = {
    # float64 at cuPIQP's default tolerance (1e-8): a cross-check of the reference.
    "f64": {"f64": True, "eps": None},
    # cuPIQP's float32 defaults (eps 1e-4: it warns that tighter may fail).
    "f32": {"f64": False, "eps": None},
    # float32 with qpax's tolerance.
    "f32tol5": {"f64": False, "eps": 1e-5},
    # float64 with qpax's tolerance (cuPIQP's float64 default is 1e-8).
    "f64tol5": {"f64": True, "eps": 1e-5},
}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", choices=CONFIGS, default="f32")
    p.add_argument("--neq", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--batches", type=int, nargs="+", default=None)
    args = p.parse_args()
    cfg = CONFIGS[args.config]

    import warnings

    import numpy as np
    import warp as wp

    import cupiqp
    from cupiqp import DenseSolver, Status

    import common as C

    wp.config.quiet = True
    wp.init()
    wdt = wp.float64 if cfg["f64"] else wp.float32
    ndt = np.float64 if cfg["f64"] else np.float32
    bank = C.load_problems(args.neq)
    batches = args.batches or list(C.BATCH_SIZES)
    device = wp.get_cuda_device()

    rows, x_last, settings_used = [], None, None
    for B in batches:
        data = {
            k: wp.array(np.ascontiguousarray(bank[k][:B], dtype=ndt), dtype=wdt, device=device)
            for k in C.KEYS
        }
        kw = dict(P=data["Q"], c=data["q"], G=data["G"], h_u=data["h"])
        if args.neq:
            kw.update(A=data["A"], b=data["b"])

        solver = DenseSolver(dtype=wdt)
        s = solver.settings
        s.max_iter = C.MAX_ITER
        if cfg["eps"] is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # tighter-than-recommended float32 warning
                for f in ("eps_abs", "eps_rel", "eps_duality_gap_abs", "eps_duality_gap_rel"):
                    setattr(s, f, cfg["eps"])
        settings_used = {
            f: getattr(s, f)
            for f in ("eps_abs", "eps_rel", "eps_duality_gap_abs", "eps_duality_gap_rel",
                      "max_iter", "enable_cuda_graph")
        }
        solver.setup(**kw)

        def update_solve():
            solver.update(**kw)
            solver.solve()

        def sync():
            wp.synchronize_stream(solver.stream)

        times = C.time_ms(update_solve, sync, args.repeats)
        times_solve = C.time_ms(solver.solve, sync, args.repeats, warmup=0)

        info = solver.result.info.to_host()
        x = solver.result.x.numpy()
        status = np.asarray([int(st) for st in info.status])
        rows.append({
            "batch": B,
            "time_ms": C.median(times),
            "times_ms": times,
            "solve_only_ms": C.median(times_solve),
            "converged": float(np.mean(status == Status.CUPIQP_SOLVED)),
            "status_counts": {Status(v).name: int(n) for v, n in zip(*np.unique(status, return_counts=True))},
            "iters_median": float(np.median(info.iter)),
            "iters_max": int(np.max(info.iter)),
            **C.accuracy(x, bank["x_ref"]),
        })
        x_last = x
        r = rows[-1]
        print(
            f"cupiqp {args.config} gpu neq={args.neq} B={B:5d}: "
            f"{r['time_ms']:9.3f} ms (solve only {r['solve_only_ms']:.3f})  "
            f"conv {100 * r['converged']:5.1f}%  iters {r['iters_median']:.0f}/{r['iters_max']}  "
            f"err max {r['err_max']:.1e}",
            flush=True,
        )
        del solver

    C.write_result(
        f"cupiqp_{args.config}_gpu_neq{args.neq}",
        {
            "solver": "cupiqp",
            "config": args.config,
            "platform": "gpu",
            "device": device.alias,
            "device_name": device.name,
            "neq": args.neq,
            "settings": settings_used,
            "versions": {"warp": wp.config.version, "cupiqp": getattr(cupiqp, "__version__", None)},
            "rows": rows,
        },
        x_last,
    )


if __name__ == "__main__":
    main()
