"""``solve_bvp`` of ``scipy.integrate`` on the Rust core."""

import warnings as _warnings

import numers as _nm

from .._sciers import _integrate_bvp
from ..interpolate import PPoly as _PPoly
from ..optimize import OptimizeResult as _OptimizeResult

__all__ = ["solve_bvp"]

_EPS = 2.0**-52


class BVPResult(_OptimizeResult):
    """The result of :func:`solve_bvp`."""


_MESSAGES = (
    "The algorithm converged to the desired accuracy.",
    "The maximum number of mesh nodes is exceeded.",
    "A singular Jacobian encountered when solving the collocation system.",
    "The solver was unable to satisfy boundary conditions tolerance on iteration 10.",
)


def solve_bvp(fun, bc, x, y, p=None, S=None, fun_jac=None, bc_jac=None, tol=1e-3, max_nodes=1000, verbose=0,
              bc_tol=None):
    """Solves ``y' = fun(x, y, p) + S @ y / (x - a)`` with ``bc(y(a), y(b), p) = 0`` from ``x[0] = a`` to ``x[-1] = b``.

    ``y`` is a guess at the nodes ``x``, in columns, and ``p`` one of the unknown parameters; without them the functions
    get no ``p``. ``fun`` takes many points at once: it gives an array of the shape of ``y``. There are as many
    conditions as functions and parameters together. If ``y`` is complex, so is the solution. ``fun_jac`` gives
    ``df/dy`` of shape ``(n, n, m)``, and with parameters also ``df/dp``, ``(n, k, m)``; ``bc_jac`` gives the
    derivatives of the conditions with respect to ``y(a)``, ``y(b)``, and with parameters also ``p``. Without them, the
    derivatives are found by differences.

    Nodes are added, up to ``max_nodes``, until in each interval the root mean square of ``r / (1 + abs(f))`` is at
    most ``tol``, where ``r`` is by how much the solution misses the equations; the conditions have to be met within
    ``bc_tol``, which is ``tol`` if not given. ``verbose=1`` prints how it ended, and ``2`` also each iteration.

    The result has the solution as a cubic spline ``sol``, its values ``y`` and slopes ``yp`` at the nodes ``x``, the
    parameters ``p``, ``rms_residuals``, ``niter``, ``status``, ``message`` and ``success``.
    """
    x, y = _nm.asarray(x, dtype=float), _nm.asarray(y)
    dtype = complex if y.dtype.kind == "c" else float
    y = y.astype(dtype)
    p = _nm.zeros(0, dtype=dtype) if p is None else _nm.asarray(p, dtype=dtype)
    if tol < 100 * _EPS:
        _warnings.warn(f"`tol` is too low, setting to {100 * _EPS:.2e}", stacklevel=2)
        tol = 100 * _EPS
    if verbose not in (0, 1, 2):
        raise ValueError("`verbose` must be in [0, 1, 2].")

    def row(iteration, residual, bc_residual, nodes, added):
        added = f"({added})" if nodes + added > max_nodes else added
        print(f"{iteration:^15}{residual:^15.2e}{bc_residual:^15.2e}{nodes:^15}{added:^15}")

    if verbose == 2:
        print("".join(f"{name:^15}" for name in ("Iteration", "Max residual", "Max BC residual", "Total nodes",
                                                 "Nodes added")))
    r = _integrate_bvp.solve_bvp(fun, bc, x, y, p, None if S is None else _nm.asarray(S, dtype=dtype), fun_jac, bc_jac,
                                 float(tol), bc_tol, max(max_nodes, 0), row if verbose == 2 else None)
    status, niter = r["status"], r["niter"]
    if verbose:
        first = (f"Solved in {niter} iterations, number of nodes {r['x'].size}.",
                 f"Number of nodes is exceeded after iteration {niter}.",
                 f"Singular Jacobian encountered when solving the collocation system on iteration {niter}.",
                 f"The solver was unable to satisfy boundary conditions tolerance on iteration {niter}.")[status]
        print(first, f"Maximum relative residual: {r['residual']:.2e}",
              f"Maximum boundary residual: {r['bc_residual']:.2e}", sep=" \n")
    sol = _PPoly.construct_fast(r["c"], r["x"], True, axis=1)
    return BVPResult(sol=sol, p=r["p"] if p.size else None, x=r["x"], y=r["y"], yp=r["yp"],
                     rms_residuals=r["rms_residuals"], niter=niter, status=status, message=_MESSAGES[status],
                     success=status == 0)
