"""Shared problem bank, timing and result I/O for both solvers.

Every solver reads the same float64 problems from ``data/problems_neq<N>.npz``
(written by ``make_problems.py``) and casts them to its own precision, so
QP number i is identical for every solver, precision and device.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("BENCH_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("BENCH_RESULTS_DIR", ROOT / "results"))

# Same sizes and generator as qpax TESTS.md section 1.
NX = 32
NCON = 64
NEQS = (0, 8, 16)
BATCH_SIZES = (1, 8, 64, 512, 4096)
MAX_BATCH = max(BATCH_SIZES)
PRNG_KEY = 7

# Stopping criteria shared by both solvers (see README for what each means).
SOLVER_TOL = 1e-5
MAX_ITER = 100

KEYS = ("Q", "q", "A", "b", "G", "h")


def problem_path(neq: int) -> Path:
    return DATA_DIR / f"problems_neq{neq}.npz"


def load_problems(neq: int) -> dict[str, np.ndarray]:
    path = problem_path(neq)
    if not path.exists():
        raise SystemExit(f"{path} is missing; run `python bench/make_problems.py` first")
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def time_ms(fn, sync, repeats: int, warmup: int = 1) -> list[float]:
    """Wall time of ``fn(); sync()`` in ms, ``repeats`` times after ``warmup``."""
    for _ in range(warmup):
        fn()
        sync()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        sync()
        out.append(1000.0 * (time.perf_counter() - t0))
    return out


def accuracy(x: np.ndarray, x_ref: np.ndarray) -> dict[str, float]:
    """Per-problem inf-norm error against the float64 reference."""
    err = np.max(np.abs(x.astype(np.float64) - x_ref[: len(x)]), axis=1)
    return {"err_median": float(np.median(err)), "err_max": float(np.max(err))}


def latency_stats(us) -> dict[str, float]:
    """Summary of per-problem solve times (microseconds), each problem timed alone."""
    us = np.asarray(us, dtype=np.float64)
    return {"n": int(len(us)), "median": float(np.median(us)), "mean": float(np.mean(us)),
            "p10": float(np.percentile(us, 10)), "p90": float(np.percentile(us, 90)),
            "p99": float(np.percentile(us, 99)), "max": float(np.max(us))}


def machine_info() -> dict:
    info = {"host": platform.node(), "python": platform.python_version()}
    try:
        info["cpu"] = next(
            line.split(":", 1)[1].strip()
            for line in open("/proc/cpuinfo")
            if line.startswith("model name")
        )
    except (OSError, StopIteration):
        info["cpu"] = platform.processor()
    try:
        info["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        info["gpu"] = None
    return info


def write_result(name: str, result: dict, x_last: np.ndarray | None = None) -> Path:
    """Write ``results/<name>.json`` (and the largest batch's x as ``.npy``)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {**result, "machine": machine_info()}
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(result, indent=1))
    if x_last is not None:
        np.save(RESULTS_DIR / f"{name}_x.npy", x_last)
    print(f"wrote {path}")
    return path


def median(xs) -> float:
    return float(statistics.median(xs))
