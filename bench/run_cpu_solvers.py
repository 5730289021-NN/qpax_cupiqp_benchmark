"""Time the CPU solvers PIQP, quadprog and eigen-qld on the shared problems.

Runs build/cpu-<build>/bench_cpu (see cpu/bench_cpu.cpp and scripts/build_cpu.sh)
on the same float64 problem bank as qpax and cuPIQP, then writes results in the
same JSON format, so bench/report.py puts them next to qpax's CPU column.

Each batch is solved one problem after another on one core: per problem, copy
its data into an already-allocated solver, then solve. Pin the process to a
core with taskset (scripts/run_all.sh does).

    python bench/run_cpu_solvers.py --solver piqp_f64 --build avx2 --neq 8
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import common as C

SOLVERS = {
    # name: (solver, config, settings)
    "piqp_f64": ("piqp", "f64", {"dtype": "float64", "eps": "defaults (1e-8 abs, 1e-9 rel)"}),
    "piqp_f64tol5": ("piqp", "f64tol5", {"dtype": "float64", "eps": 1e-5}),
    "piqp_f32": ("piqp", "f32", {"dtype": "float32", "eps": 1e-4}),
    "piqp_f32tol5": ("piqp", "f32tol5", {"dtype": "float32", "eps": 1e-5}),
    "quadprog": ("quadprog", "f64", {"dtype": "float64", "method": "Goldfarb-Idnani dual active set"}),
    "qld": ("eigen-qld", "f64", {"dtype": "float64", "eps": 1e-12, "method": "QL (Schittkowski), Fortran"}),
}
BUILDS = ("base", "avx2", "avx512")


def write_bank(bank: dict, path: Path) -> None:
    B, m, n = bank["A"].shape
    p = bank["G"].shape[1]
    with open(path, "wb") as f:
        np.asarray([B, n, m, p], dtype=np.int32).tofile(f)
        for k in C.KEYS:
            np.ascontiguousarray(bank[k], dtype=np.float64).tofile(f)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--solver", choices=SOLVERS, required=True)
    p.add_argument("--build", choices=BUILDS, default="base")
    p.add_argument("--neq", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--batches", type=int, nargs="+", default=None)
    args = p.parse_args()
    solver, config, settings = SOLVERS[args.solver]
    exe = C.ROOT / "build" / f"cpu-{args.build}" / "bench_cpu"
    if not exe.exists():
        raise SystemExit(f"{exe} is missing; run scripts/build_cpu.sh first")
    flags = (exe.parent / "FLAGS").read_text().strip()

    bank = C.load_problems(args.neq)
    batches = args.batches or list(C.BATCH_SIZES)
    B_max = max(batches)
    n = bank["q"].shape[1]

    with tempfile.TemporaryDirectory() as tmp:
        bank_path, out_path = Path(tmp) / "bank.bin", Path(tmp) / "out.bin"
        write_bank({k: bank[k][:B_max] for k in C.KEYS}, bank_path)
        proc = subprocess.run(
            [str(exe), str(bank_path), args.solver, str(args.repeats), str(out_path),
             *map(str, batches)],
            capture_output=True, text=True, check=True,
        )
        raw = out_path.read_bytes()
    x = np.frombuffer(raw, np.float64, B_max * n).reshape(B_max, n)
    status = np.frombuffer(raw, np.int32, B_max, offset=8 * B_max * n)
    iters = np.frombuffer(raw, np.int32, B_max, offset=8 * B_max * n + 4 * B_max)
    single_us = np.frombuffer(raw, np.float64, B_max, offset=8 * B_max * n + 8 * B_max)

    times = {}
    for line in proc.stdout.splitlines():
        tok = line.split()
        if tok and tok[0] == "batch":
            times[int(tok[1])] = [float(t) for t in tok[2:]]

    config = f"{config}-{args.build}"
    rows = []
    for B in batches:
        it = iters[:B]
        rows.append({
            "batch": B,
            "time_ms": C.median(times[B]),
            "times_ms": times[B],
            "converged": float(np.mean(status[:B] == 1)),
            "status_counts": {str(v): int(c) for v, c in zip(*np.unique(status[:B], return_counts=True))},
            "iters_median": float(np.median(it)) if (it >= 0).all() else float("nan"),
            "iters_max": int(it.max()) if (it >= 0).all() else -1,
            **C.accuracy(x[:B], bank["x_ref"]),
        })
        r = rows[-1]
        print(
            f"{solver} {config} cpu neq={args.neq} B={B:5d}: {r['time_ms']:9.3f} ms  "
            f"conv {100 * r['converged']:5.1f}%  iters {r['iters_median']:.0f}/{r['iters_max']}  "
            f"err max {r['err_max']:.1e}",
            flush=True,
        )

    C.write_result(
        f"{solver}_{config}_cpu_neq{args.neq}",
        {
            "solver": solver,
            "config": config,
            "platform": "cpu",
            "device": "cpu",
            "device_name": "CPU",
            "neq": args.neq,
            "single_problem_us": C.latency_stats(single_us),
            "settings": {**settings, "max_iter": C.MAX_ITER if solver == "piqp" else None,
                         "build": args.build, "compile_flags": flags},
            "rows": rows,
        },
        x,
    )


if __name__ == "__main__":
    main()
