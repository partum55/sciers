"""``scipy.optimize``'s ``toms748`` and ``fixed_point``."""

import math as _math
import warnings as _warnings
from operator import index as _index

import numers as _nm

from .._sciers import _optimize
from ._base import RootResults, _tuple, _with

__all__ = ["fixed_point", "toms748"]

_EPS = 2.0**-52


def toms748(f, a, b, args=(), k=1, xtol=2e-12, rtol=4 * _EPS, maxiter=100, full_output=False, disp=True):
    """A root of ``f`` between ``a`` and ``b``, where it has different signs, by Algorithm 748."""
    if xtol <= 0:
        raise ValueError(f"xtol too small ({xtol:g} <= 0)")
    if rtol < _EPS:
        raise ValueError(f"rtol too small ({rtol:g} < {_EPS:g})")
    maxiter = _index(maxiter)
    if maxiter < 1:
        raise ValueError("maxiter must be greater than 0")
    if not _math.isfinite(a):
        raise ValueError(f"a is not finite {a}")
    if not _math.isfinite(b):
        raise ValueError(f"b is not finite {b}")
    if a >= b:
        raise ValueError(f"a and b are not an interval [{a}, {b}]")
    if not k >= 1:
        raise ValueError(f"k too small ({k} < 1)")
    if k > 100:
        _warnings.warn("toms748: Overriding k: ->100", RuntimeWarning, stacklevel=2)
        k = 100
    root, iterations, calls, converged = _optimize.toms748(_with(f, _tuple(args)), a, b, int(k), xtol, rtol, maxiter)
    if not converged and disp:
        raise RuntimeError(f"Failed to converge after {iterations + 1} iterations.")
    flag = "converged" if converged else "convergence error"
    return (root, RootResults(root, iterations, calls, flag, "toms748")) if full_output else root


def fixed_point(func, x0, args=(), xtol=1e-8, maxiter=500, method="del2"):
    """A point that ``func`` leaves where it is, element by element, from ``x0``: by Steffensen's method with Aitken's
    acceleration (``'del2'``), or by ``'iteration'``."""
    accelerate = {"del2": True, "iteration": False}[method]
    x0 = _nm.asarray(x0)
    if x0.dtype.kind not in "fc":
        x0 = x0.astype(float)
    if not _nm.isfinite(x0).all():
        raise ValueError("array must not contain infs or NaNs")
    return _optimize.fixed_point(_with(func, _tuple(args)), x0, xtol, _index(maxiter), accelerate)
