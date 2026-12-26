"""``scipy.integrate.tanhsinh`` and ``nsum``, part of ``sciers.integrate``."""

import math as _math

import numers as _nm

from ._elementwise import Function, as_args, float_dtype, monitor, numbers, shaped
from ._sciers import _elementwise as _core

__all__ = ["nsum", "tanhsinh"]


def _tolerances(atol, rtol, log, negative):
    """``atol`` and ``rtol`` as floats, ``rtol`` still ``None`` for the default."""
    if atol is None:
        atol = -_math.inf if log else 0.0
    params = numbers([atol, 0.0 if rtol is None else rtol, 0.0])
    if params is None or not _nm.issubdtype(params.dtype, _nm.floating):
        raise ValueError("`atol` and `rtol` must be real numbers.")
    if log:
        if _nm.any(params == _nm.inf) or (negative and _nm.any(_nm.isnan(params))):
            raise ValueError("`atol` and `rtol` may not be positive infinity or NaN.")
    elif _nm.any(params < 0) or not _nm.all(_nm.isfinite(params)):
        raise ValueError("`atol` and `rtol` must be non-negative and finite.")
    return float(params[0]), None if rtol is None else float(params[1])


def tanhsinh(f, a, b, *, args=(), kwargs=None, log=False, maxlevel=None, minlevel=2, atol=None, rtol=None,
             preserve_shape=False, callback=None):
    """The integral of ``f(x, *args)`` from ``a`` to ``b``, element by element, by tanh-sinh quadrature.

    ``a``, ``b`` and ``args`` are broadcast together; ``a`` and ``b`` may be infinite. ``f`` gets an array of
    points of several integrals at once, one row for each with ``args`` in columns of one, and returns the values in
    the same shape. With ``preserve_shape`` it always gets the points of all the integrals. With ``log``, ``f``
    gives the logarithm of the integrand, and the result is that of the integral.

    Level ``n`` of the quadrature has twice the points of level ``n - 1``. It goes from ``minlevel`` to
    ``maxlevel`` (10) until the estimated error is below ``atol`` or ``rtol`` (the precision to the power 3/4)
    times the integral. ``callback`` sees the result after each level and may raise ``StopIteration``.

    Returns ``success``, ``status`` (0 converged, -2 last level reached, -3 not finite, -4 stopped),
    ``integral``, ``error``, ``maxlevel`` and ``nfev``.
    """
    given = a, b
    a, b = _nm.asarray(a), _nm.asarray(b)
    if not callable(f):
        raise ValueError("`f` must be callable.")  # noqa: TRY004
    if a.dtype.kind == "c" or b.dtype.kind == "c":
        raise ValueError("All elements of `a` and `b` must be real numbers.")
    if log not in {True, False}:
        raise ValueError("`log` must be True or False.")
    atol, rtol = _tolerances(atol, rtol, log, False)
    big = 2**62
    maxlevel = 10 if maxlevel is None else maxlevel
    levels = numbers([big, maxlevel, minlevel])
    if levels is None or not _nm.all(_nm.isreal(levels)) or not _nm.all(levels.astype(_nm.int64) == levels):
        raise ValueError("`maxfun`, `maxlevel`, and `minlevel` must be integers.")
    if _nm.any(levels < 0):
        raise ValueError("`maxfun`, `maxlevel`, and `minlevel` must be non-negative.")
    maxlevel = int(maxlevel)
    minlevel = min(int(minlevel), maxlevel)
    if preserve_shape not in {True, False}:
        raise ValueError("`preserve_shape` must be True or False.")
    if callback is not None and not callable(callback):
        raise ValueError("`callback` must be callable.")

    dtype = float_dtype(*given)
    a, b = (x.astype(dtype) for x in _nm.broadcast_arrays(a, b))
    low, high = _nm.isinf(a), _nm.isinf(b)
    with _nm.errstate(over="ignore", invalid="ignore"):
        center = _nm.asarray((a.ravel() + b.ravel()) / 2).reshape(a.shape).copy()
        center[low] = b[low] - 1
        center[high] = a[high] + 1
        center[low & high] = 0
        function = Function(f, [center], as_args(args), kwargs, complex_ok=True, preserve_shape=preserve_shape)
        real = function.finfo.dtype
        a, b = (function.flat(x).astype(real).astype("float64") for x in (a, b))
        negative = (b < a).reshape(function.shape)

        def result(found):
            out = shaped(found, function, {"status": "status", "integral": "integral", "error": "error",
                                           "nfev": "nfev", "maxlevel": "maxlevel"})
            out.maxlevel = out.maxlevel.astype(_nm.int64)[()]
            if log and _nm.any(negative) and out.integral.dtype.kind != "c":
                out.integral = out.integral.astype(_nm.result_type(out.integral.dtype, "complex64"))[()]
            return out

        found = _core.tanhsinh(function, a, b, bool(log), minlevel, maxlevel, atol, rtol, function.single,
                               bool(preserve_shape), monitor(callback, result))
    return result(found)


def nsum(f, a, b, *, step=1, args=(), kwargs=None, log=False, maxterms=2**20, tolerances=None):
    """The sum of ``f(x, *args)`` over ``x = a, a + step, ...`` up to ``b``, element by element; either end may be
    infinite.

    Series of at most ``maxterms`` terms are added up. Of a longer one the first terms are, and the rest is taken
    from the integral of ``f`` by :func:`tanhsinh`: the terms must decrease. ``tolerances`` is a dict of ``atol``
    and ``rtol`` (the square root of the precision). With ``log``, ``f`` gives logarithms of the terms, and the
    result is that of the sum.

    Returns ``success``, ``status``, ``sum``, ``error`` and ``nfev``.
    """
    dtype = float_dtype(a, b, step)
    a, b, step = _nm.broadcast_arrays(_nm.asarray(a), _nm.asarray(b), _nm.asarray(step))
    if any(x.dtype.kind == "c" for x in (a, b, step)):
        raise ValueError("All elements of `a`, `b`, and `step` must be real numbers.")
    a, b, step = (x.astype(dtype) for x in (a, b, step))
    if not callable(f):
        raise ValueError("`f` must be callable.")  # noqa: TRY004
    if log not in {True, False}:
        raise ValueError("`log` must be True or False.")
    tolerances = {} if tolerances is None else tolerances
    atol, rtol = _tolerances(tolerances.get("atol"), tolerances.get("rtol"), log, True)
    if int(maxterms) != maxterms or maxterms < 0:
        raise ValueError("`maxterms` must be a non-negative integer.")

    function = Function(f, [a], as_args(args), kwargs)
    b, step = (function.flat(x).astype(function.dtype).astype("float64") for x in (b, step))
    [a] = function.take_first()
    with _nm.errstate(over="ignore", invalid="ignore", divide="ignore"):
        found = _core.nsum(function, a, b, step, bool(log), int(maxterms), atol, rtol, function.single)
    return shaped(found, function, {"sum": "sum", "error": "error", "status": "status", "nfev": "nfev"})
