"""``quad_vec``, ``cubature`` and ``lebedev_rule`` of ``scipy.integrate`` on the Rust core."""

import multiprocessing as _multiprocessing
import sys as _sys
from contextlib import contextmanager as _contextmanager
from dataclasses import dataclass as _dataclass
from operator import index as _index
from types import SimpleNamespace as _SimpleNamespace

import numers as _nm

from .._sciers import _integrate_vec

__all__ = ["cubature", "lebedev_rule", "quad_vec"]


@_contextmanager
def _mapper(workers):
    """A function as ``map`` for ``workers``, or ``None`` if one process does it all."""
    if callable(workers):
        yield workers
    elif workers == 1:
        yield None
    else:
        with _multiprocessing.Pool(None if _index(workers) == -1 else _index(workers)) as pool:
            yield pool.map


class _WithArgs:
    """``f(x, *args)`` as a function of ``x``, which other processes can get."""

    def __init__(self, f, args):
        self.f, self.args = f, args

    def __call__(self, x):
        return self.f(x, *self.args)


_MESSAGES = ("Target precision reached.", "Target precision not reached.",
             "Target precision could not be reached due to rounding error.", "Non-finite values encountered.")


def quad_vec(f, a, b, epsabs=1e-200, epsrel=1e-8, norm="2", cache_size=100e6, limit=10000, workers=1, points=None,
             quadrature=None, full_output=False, *, args=()):
    """The integral of ``f(x, *args)``, whose values are arrays, from ``a`` to ``b``, and the norm of its error.

    Intervals are halved, at most ``limit``, until the norm of the error is below ``epsabs`` or ``epsrel`` times that
    of the integral. ``norm`` is ``"2"``, ``"max"`` or a function. ``quadrature`` is the rule for each interval:
    ``"gk21"`` or ``"gk15"`` of Gauss and Kronrod, or ``"trapezoid"``; without it, the first one, and the second one
    for infinite limits. The first intervals end at ``points``. ``cache_size`` bytes of integrals are remembered.
    ``workers`` processes, or a function as ``map``, evaluate ``f``.

    ``full_output`` adds an object with ``success``, ``status``, ``message``, ``neval``, the ``intervals``, and the
    ``integrals`` and ``errors`` of these.
    """
    if not isinstance(args, tuple):
        args = (args,)
    if not callable(norm) and norm not in (None, "max", "2"):
        raise ValueError(f"unknown norm {norm!r}")
    limit = _sys.maxsize if limit > _sys.maxsize else max(int(limit), 0)
    with _mapper(workers) as mapper:
        r = _integrate_vec.quad_vec(_WithArgs(f, args) if args else f, float(a), float(b), float(epsabs),
                                    float(epsrel), norm if callable(norm) else None, norm != "2", float(cache_size),
                                    limit, mapper, [] if points is None else [float(x) for x in points], quadrature)
    value, status = r["value"][()], r["status"]
    if not full_output:
        return value, r["error"]
    info = _SimpleNamespace(neval=r["neval"], success=status == 0, status=status, message=_MESSAGES[status],
                            intervals=_nm.asarray(r["intervals"], dtype=float).reshape(-1, 2),
                            integrals=r["integrals"], errors=_nm.asarray(r["errors"], dtype=float))
    return value, r["error"], info


@_dataclass
class CubatureRegion:
    """The integral over a part of the box."""

    estimate: object
    error: object
    a: object
    b: object


@_dataclass
class CubatureResult:
    """The result of :func:`cubature`."""

    estimate: object
    error: object
    status: str
    regions: list
    subdivisions: int
    atol: float
    rtol: float


def cubature(f, a, b, *, rule="gk21", rtol=1e-8, atol=0, max_subdivisions=10000, args=(), workers=1, points=None):
    """The integral of ``f(x, *args)`` over the box from ``a`` to ``b``, whose elements can be infinite.

    ``f`` takes points as an array ``(m, len(a))``, and gives an array whose first axis belongs to the points. The regions
    with the largest errors are divided at their middles, at most ``max_subdivisions`` times, until the error of each
    element of the integral is at most ``atol + rtol * abs(integral)``. ``rule`` is ``"gk21"`` or ``"gk15"``, Gauss and
    Kronrod's with 21 or 15 points along each axis, or ``"genz-malik"``, which has less points in many dimensions.
    ``f`` is not evaluated at ``points``: the first regions meet there. ``workers`` processes, or a function as
    ``map``, evaluate ``f``.

    The result has ``estimate``, ``error``, ``status`` (``"converged"`` or ``"not_converged"``), ``subdivisions`` and
    ``regions``.
    """
    if not isinstance(rule, str):
        raise NotImplementedError("`rule` must be the name of a rule")
    points = [] if points is None else points
    a, b, *points = _nm.broadcast_arrays(_nm.asarray(a), _nm.asarray(b), *map(_nm.asarray, points))
    dtype = _nm.result_type(a.dtype, b.dtype, *(p.dtype for p in points))
    if dtype.kind == "c":
        raise TypeError("the limits and points must be real.")
    if dtype.kind != "f":
        dtype = _nm.dtype(float)
    if a.size == 0:
        raise ValueError("`a` and `b` must be nonempty")
    if a.ndim != 1:
        raise ValueError("`a` and `b` must be 1D arrays")
    with _mapper(workers) as mapper:
        estimate, error, converged, subdivisions, regions = _integrate_vec.cubature(
            _WithArgs(f, args) if args else f, a.astype(dtype), b.astype(dtype), rule, float(rtol), float(atol),
            None if max_subdivisions is None or max_subdivisions == _nm.inf else max(_index(max_subdivisions), 0),
            mapper, [p.tolist() for p in points])
    return CubatureResult(estimate=estimate[()], error=error[()], status="converged" if converged else "not_converged",
                          regions=[CubatureRegion(*r) for r in regions], subdivisions=subdivisions, atol=atol, rtol=rtol)


def lebedev_rule(n):
    """Points on the unit sphere, ``(3, m)``, and weights for integrals over it, by Lebedev and Laikov.

    The rule is exact for polynomials of degree ``n``, which is an odd number from 3 to 31, or 35, 41, ... up to 131.
    """
    return _integrate_vec.lebedev_rule(_index(n))
