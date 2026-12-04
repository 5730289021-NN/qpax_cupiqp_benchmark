"""Collect results/**/*.json into results/REPORT.md (Markdown tables).

One section per GPU; the qpax CPU run (one core) is repeated in each for scale.

    python bench/report.py
"""

import json
from collections import defaultdict

import common as C

ORDER = [("qpax", "e32s"), ("qpax", "e64s"),
         ("cupiqp", "f32"), ("cupiqp", "f32tol5"), ("cupiqp", "f64tol5"), ("cupiqp", "f64")]
# (baseline, contender): the column shows baseline time / contender time,
# so > 1 means cuPIQP is faster.
SPEEDUPS = [(("qpax", "e32s"), ("cupiqp", "f32")),
            (("qpax", "e32s"), ("cupiqp", "f32tol5")),
            (("qpax", "e64s"), ("cupiqp", "f64tol5"))]


def label(key, cpu=False):
    return f"{key[0]} {key[1]}" + (" (CPU)" if cpu else "")


def fmt_ms(v):
    if v is None:
        return "–"
    return f"{v:.3g}" if v < 100 else f"{v:.0f}"


def main():
    cpu = defaultdict(dict)                          # neq -> key -> result
    gpu = defaultdict(lambda: defaultdict(dict))     # device -> neq -> key -> result
    machine = None
    for path in sorted(C.RESULTS_DIR.glob("**/*.json")):
        r = json.loads(path.read_text())
        key = (r["solver"], r["config"])
        if r["platform"] == "cpu":
            cpu[r["neq"]][key] = r
        else:
            gpu[r.get("device_name", r["device"])][r["neq"]][key] = r
        machine = machine or r.get("machine")
    if not cpu and not gpu:
        raise SystemExit(f"no results in {C.RESULTS_DIR}")

    out = ["# qpax vs cuPIQP results", ""]
    if machine:
        out += [f"Machine: `{machine.get('host')}`, {machine.get('cpu')}.", ""]
    out += [
        f"Problems: {C.NX} variables, {C.NCON} inequalities, m equalities, Q = I "
        "(qpax TESTS.md section 1). Times are the median wall time in ms for the whole "
        "batch. qpax: one `jit(vmap(solve_qp))` call. cuPIQP: `update()` + `solve()`. "
        "In both cases the data is already on the device, and compile/setup is not timed. "
        "Speedup = qpax time / cuPIQP time (> 1: cuPIQP is faster). Both solvers run "
        "a batch until its slowest problem stops, so one hard problem sets the time "
        "for the whole batch. Check `iterations max`.",
        "",
    ]

    sections = list(gpu.items()) or [("CPU only", defaultdict(dict))]
    for dev, by_neq in sections:
        out += [f"## {dev}", ""]
        for neq in sorted(set(by_neq) | set(cpu)):
            rs = by_neq.get(neq, {})
            cs = cpu.get(neq, {})
            cols = [(k, True, cs[k]) for k in ORDER if k in cs]
            cols += [(k, False, rs[k]) for k in ORDER if k in rs]
            sps = [(a, b) for a, b in SPEEDUPS if a in rs and b in rs]
            out += [f"### {neq} equality constraints", ""]
            hdr = ["batch"] + [label(k, c) for k, c, _ in cols] + [
                f"speedup {b[1]} vs {a[1]}" for a, b in sps]
            out += ["| " + " | ".join(hdr) + " |", "|" + "---:|" * len(hdr)]
            rows = [{row["batch"]: row for row in r["rows"]} for _, _, r in cols]
            batches = sorted({b for rr in rows for b in rr})
            for B in batches:
                cells = [str(B)] + [fmt_ms(rr[B]["time_ms"]) if B in rr else "–" for rr in rows]
                for a, b in sps:
                    ra = next((x for x in rs[a]["rows"] if x["batch"] == B), None)
                    rb = next((x for x in rs[b]["rows"] if x["batch"] == B), None)
                    cells.append(f"{ra['time_ms'] / rb['time_ms']:.2f}x" if ra and rb else "–")
                out.append("| " + " | ".join(cells) + " |")
            out += ["", "| run | converged | iterations median / max | error median | error max |",
                    "|---|---:|---:|---:|---:|"]
            for k, c, r in cols:
                row = r["rows"][-1]
                out.append(
                    f"| {label(k, c)} | {100 * row['converged']:.1f}% | "
                    f"{row['iters_median']:.0f} / {row['iters_max']} | "
                    f"{row['err_median']:.1e} | {row['err_max']:.1e} |")
            out += ["", f"Convergence, iterations and error are at batch {C.MAX_BATCH}. "
                    "Error = max |x − x_ref| per problem, against the float64 reference "
                    "(qpax e64, scaled tol 1e-9).", ""]

    text = "\n".join(out)
    (C.RESULTS_DIR / "REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
