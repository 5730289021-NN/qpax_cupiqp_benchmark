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


# CPU solvers section: one column per run, one value per build.
CPU_RUNS = [("qpax", "e32s"), ("piqp", "f64"), ("piqp", "f64tol5"), ("piqp", "f32"),
            ("piqp", "f32tol5"), ("quadprog", "f64"), ("eigen-qld", "f64")]
BUILDS = ("base", "avx2", "avx512")


def cpu_solvers_section(cpu):
    """Tables for the CPU solvers (one core), one value per build (SSE2 / AVX2 / AVX-512)."""
    def get(neq, k, b):
        return cpu[neq].get((k[0], f"{k[1]}-{b}"))

    builds = [b for b in BUILDS if any(get(neq, k, b) for neq in cpu for k in CPU_RUNS)]
    if not builds:
        return []
    bl = " / ".join(builds)
    out = [
        "## CPU solvers, one core: " + bl + " builds", "",
        "PIQP (dense, C++), quadprog (C) and eigen-qld (Fortran QLD) are built as `-O3` "
        "(base: x86-64 baseline, SSE2, 128-bit), `-O3 -mavx2 -mfma` (avx2: 256-bit) and "
        "`-O3` + AVX-512 F/CD/VL/DQ/BW (avx512: 512-bit). qpax is run with XLA capped to "
        "the matching ISA (`--xla_cpu_max_isa=SSE4_2` / `AVX2` / `AVX512`). One core.",
        "",
    ]
    for neq in sorted(cpu):
        runs = [k for k in CPU_RUNS if any(get(neq, k, b) for b in builds)]
        if not runs:
            continue
        out += [f"### {neq} equality constraints", "",
                f"**Single problem**, each of the {C.MAX_BATCH} problems timed alone: "
                f"median (p90) in µs, {bl}.", "",
                "| run | " + " | ".join(builds) + " | best vs base |",
                "|---|" + "---:|" * (len(builds) + 1)]
        for k in runs:
            st = [(get(neq, k, b) or {}).get("single_problem_us") for b in builds]
            cells = [f"{x['median']:.0f} ({x['p90']:.0f})" if x else "–" for x in st]
            med = [x["median"] for x in st if x]
            sp = f"{st[0]['median'] / min(med):.2f}x" if st[0] and med else "–"
            out.append(f"| {label(k)} | " + " | ".join(cells) + f" | {sp} |")
        out += ["", f"**Batch**, solved one problem after another: median ms for the whole "
                f"batch, {bl}.", "",
                "| batch | " + " | ".join(label(k) for k in runs) + " |",
                "|" + "---:|" * (len(runs) + 1)]
        rowmap = {(k, b): {r["batch"]: r for r in get(neq, k, b)["rows"]}
                  for k in runs for b in builds if get(neq, k, b)}
        for B in sorted({B for rr in rowmap.values() for B in rr}):
            cells = [" / ".join(fmt_ms(rowmap.get((k, b), {}).get(B, {}).get("time_ms"))
                                for b in builds) for k in runs]
            out.append(f"| {B} | " + " | ".join(cells) + " |")
        out += ["", "| run | converged | iterations median / max | error median | error max |",
                "|---|---:|---:|---:|---:|"]
        for k in runs:
            r = next((get(neq, k, b) for b in reversed(builds) if get(neq, k, b)), None)
            row = r["rows"][-1]
            its = (f"{row['iters_median']:.0f} / {row['iters_max']}"
                   if row["iters_max"] >= 0 else "not reported")
            out.append(f"| {label(k)} | {100 * row['converged']:.1f}% | {its} | "
                       f"{row['err_median']:.1e} | {row['err_max']:.1e} |")
        out += ["", f"Convergence, iterations and error at batch {C.MAX_BATCH}, widest build "
                "(the builds agree up to rounding).", ""]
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
