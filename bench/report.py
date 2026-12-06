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


# CPU solvers section: one column per run, each cell "base / avx2".
CPU_RUNS = [("qpax", "e32s"), ("piqp", "f64"), ("piqp", "f64tol5"), ("piqp", "f32"),
            ("piqp", "f32tol5"), ("quadprog", "f64"), ("eigen-qld", "f64")]
BUILDS = ("base", "avx2")


def cpu_solvers_section(cpu):
    """Tables for the CPU solvers (one core), SSE2 build vs AVX2 build."""
    if not any((s, f"{c}-{b}") in cpu[neq] for neq in cpu for s, c in CPU_RUNS for b in BUILDS):
        return []
    out = [
        "## CPU solvers, one core: baseline vs AVX2 build", "",
        "PIQP (dense, C++), quadprog (C) and eigen-qld (Fortran QLD) are compiled twice: "
        "`-O3` (x86-64 baseline, SSE2, 128-bit vectors) and `-O3 -mavx2 -mfma` (256-bit). "
        "qpax is run with XLA capped to the matching ISA (`--xla_cpu_max_isa=SSE4_2` / `AVX2`). "
        "Each batch is solved one problem after another on one core; per problem the time "
        "includes copying its data into the (already allocated) solver. Cells: base / AVX2 "
        "time in ms for the whole batch, then the AVX2 speedup over base.",
        "",
    ]
    for neq in sorted(cpu):
        runs = [k for k in CPU_RUNS if any((k[0], f"{k[1]}-{b}") in cpu[neq] for b in BUILDS)]
        out += [f"### {neq} equality constraints", ""]
        hdr = ["batch"] + [label(k) for k in runs]
        out += ["| " + " | ".join(hdr) + " |", "|" + "---:|" * len(hdr)]
        rowmap = {(k, b): {row["batch"]: row for row in cpu[neq][(k[0], f"{k[1]}-{b}")]["rows"]}
                  for k in runs for b in BUILDS if (k[0], f"{k[1]}-{b}") in cpu[neq]}
        batches = sorted({B for rr in rowmap.values() for B in rr})
        for B in batches:
            cells = [str(B)]
            for k in runs:
                t = [rowmap.get((k, b), {}).get(B, {}).get("time_ms") for b in BUILDS]
                cell = " / ".join(fmt_ms(v) for v in t)
                if all(t):
                    cell += f" ({t[0] / t[1]:.2f}x)"
                cells.append(cell)
            out.append("| " + " | ".join(cells) + " |")
        out += ["", "| run | converged | iterations median / max | error median | error max |",
                "|---|---:|---:|---:|---:|"]
        for k in runs:
            key = (k[0], f"{k[1]}-avx2")
            if key not in cpu[neq]:
                continue
            row = cpu[neq][key]["rows"][-1]
            its = (f"{row['iters_median']:.0f} / {row['iters_max']}"
                   if row["iters_max"] >= 0 else "not reported")
            out.append(f"| {label(k)} | {100 * row['converged']:.1f}% | {its} | "
                       f"{row['err_median']:.1e} | {row['err_max']:.1e} |")
        out += ["", f"Convergence, iterations and error are for the AVX2 build at batch "
                f"{C.MAX_BATCH} (the base build gives the same solutions up to rounding).", ""]
    return out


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

    out += cpu_solvers_section(cpu)
    text = "\n".join(out)
    (C.RESULTS_DIR / "REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
