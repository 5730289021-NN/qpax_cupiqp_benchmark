"""Generate the shared problem bank and a tight float64 reference solution.

The generator is qpax's ``_make_problem_bank`` (benchmarks/benchmark_batch_forward_backward.py,
TESTS.md section 1), drawn in float64 like qpax's ``dump_problems.py``:

    Q = I,  q = -N(0, I),  G ~ U[-4, 4]^{64x32},  h = G z0 + U[0.5, 1.5],
    A ~ N(0, 1)^{m x 32},  b = A z0,  z0 = 0.5 * 1

so every problem is feasible with a unique solution. The reference x is qpax's
explicit float64 solver with tol_mode="scaled", solver_tol=1e-9, on the CPU.

    JAX_PLATFORMS=cpu python bench/make_problems.py
"""

import argparse

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from qpax.explicit import pdip  # noqa: E402

import common as C  # noqa: E402

INIT_POINT, G_MIN, G_MAX, SLACK_MIN, SLACK_MAX = 0.5, -4.0, 4.0, 0.5, 1.5


def make_bank(batch: int, neq: int) -> dict[str, np.ndarray]:
    # Same key, split and draw order as qpax's _make_problem_bank.
    keys = iter(jax.random.split(jax.random.PRNGKey(C.PRNG_KEY), 8))
    dt = jnp.float64
    normal = lambda shape: jax.random.normal(next(keys), shape, dtype=dt)  # noqa: E731
    uniform = lambda shape, lo, hi: jax.random.uniform(  # noqa: E731
        next(keys), shape, minval=lo, maxval=hi, dtype=dt
    )
    Q = jnp.broadcast_to(jnp.eye(C.NX, dtype=dt), (batch, C.NX, C.NX))
    q = -normal((batch, C.NX))
    z0 = jnp.full((batch, C.NX), INIT_POINT, dtype=dt)
    G = uniform((batch, C.NCON, C.NX), G_MIN, G_MAX)
    s0 = uniform((batch, C.NCON), SLACK_MIN, SLACK_MAX)
    h = jnp.einsum("bij,bj->bi", G, z0) + s0
    A = normal((batch, neq, C.NX))
    b = jnp.einsum("bij,bj->bi", A, z0)
    return {k: np.asarray(v) for k, v in dict(Q=Q, q=q, A=A, b=b, G=G, h=h).items()}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--neq", type=int, nargs="+", default=list(C.NEQS))
    p.add_argument("--batch", type=int, default=C.MAX_BATCH)
    args = p.parse_args()

    ref_solve = jax.jit(
        jax.vmap(lambda *a: pdip.solve_qp(*a, solver_tol=1e-9, max_iter=200, tol_mode="scaled"))
    )
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for neq in args.neq:
        bank = make_bank(args.batch, neq)
        x, _, _, _, conv, iters = ref_solve(*(bank[k] for k in C.KEYS))
        x, conv = np.asarray(x), np.asarray(conv).astype(bool)
        # Feasibility of the reference itself, as a sanity check.
        ineq = np.max(np.einsum("bij,bj->bi", bank["G"], x) - bank["h"], axis=1)
        eq = (
            np.max(np.abs(np.einsum("bij,bj->bi", bank["A"], x) - bank["b"]), axis=1)
            if neq else np.zeros(len(x))
        )
        np.savez(C.problem_path(neq), **bank, x_ref=x, ref_converged=conv)
        print(
            f"neq={neq}: {args.batch} problems, reference converged "
            f"{100 * conv.mean():.1f}%, median iters {np.median(iters):.0f}, "
            f"max violation ineq {max(ineq.max(), 0):.1e} eq {eq.max():.1e}"
        )


if __name__ == "__main__":
    main()
