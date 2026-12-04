"""Collect results/*.json into results/REPORT.md (Markdown tables).

    python bench/report.py
"""

import json
from collections import defaultdict

import numpy as np

import common as C

# Column order; runs not present are skipped.
ORDER = [
    ("qpax", "e32s", "cpu"), ("qpax", "e32s", "gpu"), ("qpax", "e64s", "gpu"),
    ("cupiqp", "f32", "gpu"), ("cupiqp", "f32tol5", "gpu"), ("cupiqp", "f64tol5", "gpu"),
]
# (numerator, denominator): "how many times faster is denominator->numerator".
SPEEDUPS = [
    (("qpax", "e32s", "gpu"), ("cupiqp", "f32", "gpu")),
    (("qpax", "e32s", "gpu"), ("cupiqp", "f32tol5", "gpu")),
    (("qpax", "e64s", "gpu"), ("cupiqp", "f64tol5", "gpu")),
]


def label(key):
    solver, cfg, plat = key
    return f"{solver} {cfg} ({plat})"


def fmt_ms(v):
    return "–" if v is None else (f"{v:.3g}" if v < 100 else f"{v:.0f}")


def main():
    runs = defaultdict(dict)
    machine = None
    for path in sorted(C.RESULTS_DIR.glob("*.json")):
        r = json.loads(path.read_text())
        key = (r["solver"], r["config"], r["platform"])
        r["_x"] = path.with_name(path.stem + "_x.npy")
        runs[r["neq"]][key] = r
        machine = machine or r.get("machine")
    if not runs:
        raise SystemExit(f"no results in {C.RESULTS_DIR}")

    out = ["# qpax vs cuPIQP results", ""]
    if machine:
        out += [f"Machine: `{machine.get('host')}`, CPU {machine.get('cpu')}, "
                f"GPU {machine.get('gpu')}.", ""]
    out += [
        f"Problems: {C.NX} variables, {C.NCON} inequalities, m equalities, "
        "Q = I (qpax TESTS.md section 1). Times are the median wall time in ms for "
        "the whole batch. qpax: jit+vmap `solve_qp` call. cuPIQP: `update()` + "
        "`solve()` on data already on the GPU. Compile/setup is not timed.",
        "",
    ]

    for neq in sorted(runs):
        rs = runs[neq]
        keys = [k for k in ORDER if k in rs] + sorted(k for k in rs if k not in ORDER)
        sps = [(a, b) for a, b in SPEEDUPS if a in rs and b in rs]
        out += [f"## {neq} equality constraints", "", "### Time (ms)", ""]
        hdr = ["batch"] + [label(k) for k in keys] + [
            f"{label(b)} speedup vs {label(a)}" for a, b in sps
        ]
        out += ["| " + " | ".join(hdr) + " |", "|" + "---:|" * len(hdr)]
        batches = sorted({row["batch"] for r in rs.values() for row in r["rows"]})
        by_batch = {k: {row["batch"]: row for row in rs[k]["rows"]} for k in keys}
        for B in batches:
            cells = [str(B)]
            for k in keys:
                row = by_batch[k].get(B)
                cells.append(fmt_ms(row and row["time_ms"]))
            for a, b in sps:
                ra, rb = by_batch[a].get(B), by_batch[b].get(B)
                cells.append(f"{ra['time_ms'] / rb['time_ms']:.2f}x" if ra and rb else "–")
            out.append("| " + " | ".join(cells) + " |")

        out += ["", f"### Convergence and accuracy (largest batch)", "",
                "Error is max |x − x_ref| per problem against the float64 reference "
                "(qpax e64, tol 1e-9).", "",
                "| run | batch | converged | iterations (median / max) | error median | error max |",
                "|---|---:|---:|---:|---:|---:|"]
        for k in keys:
            row = rs[k]["rows"][-1]
            out.append(
                f"| {label(k)} | {row['batch']} | {100 * row['converged']:.1f}% | "
                f"{row['iters_median']:.0f} / {row['iters_max']} | "
                f"{row['err_median']:.1e} | {row['err_max']:.1e} |"
            )
        out.append("")

    text = "\n".join(out)
    (C.RESULTS_DIR / "REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
