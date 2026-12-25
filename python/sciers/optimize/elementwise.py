"""``scipy.optimize.elementwise``: brackets, roots and minima of many functions of one number at once.

``f(x, *args)`` gets an array of one point for each problem that goes on, with the same elements of ``args``, and
returns the values. The arguments are broadcast together. ``status`` of a result is 0 for success, -1 for a bracket
or points that do not fit, -2 if ``maxiter`` was not enough, -3 for a value that is not finite, -4 if the callback
stopped, and -5 for initial points that are not allowed.
"""

import numers as _nm

from .._elementwise import Function, as_args, float_dtype, is_real, monitor, numbers, promote, shaped
from .._sciers import _elementwise as _core

__all__ = ["bracket_minimum", "bracket_root", "find_minimum", "find_root"]


def _tolerances(tolerances, defaults, maxiter, callback, f):
    """The four tolerances, ``None`` for the default, after the checks of the solvers."""
    given = dict(defaults)
    given.update({} if tolerances is None else tolerances)
    unknown = set(given) - set(defaults)
    if unknown:
        raise TypeError(f"unexpected tolerances: {', '.join(sorted(unknown))}")
    if not callable(f):
        raise ValueError("`func` must be callable.")  # noqa: TRY004
    values = [given[k] for k in ("xatol", "xrtol", "fatol", "frtol")]
    checked = numbers([1 if v is None else v for v in values])
    if checked is None or _nm.any(checked < 0) or _nm.any(_nm.isnan(checked)) or checked.shape != (4,):
        raise ValueError("Tolerances must be non-negative scalars.")
    if maxiter is not None and (maxiter != int(maxiter) or maxiter < 0):
        raise ValueError("`maxiter` must be a non-negative integer.")
    if callback is not None and not callable(callback):
        raise ValueError("`callback` must be callable.")
    return values


def _bracketed(found, function, parts):
    """A result with its points and values as ``bracket`` and ``f_bracket``."""
    keys = {"status": "status", "x": "x", "f_x": "f_x", "nfev": "nfev", "nit": "nit"}
    out = shaped(found, function, keys | {f"{v}{p}": f"{v}{p}" for v in "xf" for p in parts})
    out["bracket"] = tuple(out.pop(f"x{p}") for p in parts)
    out["f_bracket"] = tuple(out.pop(f"f{p}") for p in parts)
    return out


def find_root(f, init, /, *, args=(), kwargs=None, tolerances=None, maxiter=None, callback=None):
    """The root of ``f(x, *args)`` in the bracket ``init = (xl, xr)``, element by element, by Chandrupatla's method.

    ``tolerances`` is a dict of ``xatol``, ``xrtol``, ``fatol`` and ``frtol``: it stops when ``|f(x)| <= fatol +
    frtol * min(|f(xl)|, |f(xr)|)`` or when the bracket is narrower than ``xatol + xrtol * |x|``. ``callback``
    sees the result after each iteration and may raise ``StopIteration``.

    Returns ``success``, ``status``, ``x``, ``f_x``, ``nfev``, ``nit``, ``bracket`` and ``f_bracket``.
    """
    xl, xr = init
    defaults = {"xatol": None, "xrtol": None, "fatol": None, "frtol": 0}
    values = _tolerances(tolerances, defaults, maxiter, callback, f)
    function = Function(f, [xl, xr], as_args(args), kwargs)
    info = function.finfo
    defaults = 4 * info.smallest_normal, 4 * info.eps, info.smallest_normal, 0
    values = [float(d if v is None else v) for v, d in zip(values, defaults, strict=True)]
    if maxiter is None:
        # The number of bisections between the smallest and the greatest number.
        maxiter = int(_nm.ceil(_nm.log2(info.max) - _nm.log2(info.smallest_normal)))

    def result(found):
        return _bracketed(found, function, "lr")

    a, b = function.take_first()
    with _nm.errstate(divide="ignore", invalid="ignore"):
        found = _core.find_root(function, a, b, values, function.single, int(maxiter), monitor(callback, result))
    return result(found)


def find_minimum(f, init, /, *, args=(), kwargs=None, tolerances=None, maxiter=100, callback=None):
    """The minimum of ``f(x, *args)`` in the bracket ``init = (xl, xm, xr)``, element by element, by Chandrupatla's
    method: ``f(xm)`` may not be above ``f(xl)`` and ``f(xr)``.

    ``tolerances`` is a dict of ``xatol``, ``xrtol`` (the square root of the precision), ``fatol`` and ``frtol``.
    ``callback`` sees the result after each iteration and may raise ``StopIteration``.

    Returns ``success``, ``status``, ``x``, ``f_x``, ``nfev``, ``nit``, ``bracket`` and ``f_bracket``.
    """
    xl, xm, xr = init
    defaults = {"xatol": None, "xrtol": None, "fatol": None, "frtol": None}
    values = _tolerances(tolerances, defaults, maxiter, callback, f)
    function = Function(f, [xl, xm, xr], as_args(args), kwargs)
    info = function.finfo
    defaults = info.smallest_normal, _nm.sqrt(info.eps), info.smallest_normal, info.smallest_normal
    values = [float(d if v is None else v) for v, d in zip(values, defaults, strict=True)]

    def result(found):
        return _bracketed(found, function, "lmr")

    a, m, b = function.take_first()
    with _nm.errstate(divide="ignore", invalid="ignore"):
        found = _core.find_minimum(function, a, m, b, values, function.single, int(maxiter),
                                   monitor(callback, result))
    return result(found)


def _search(xm0, xmin, xmax, factor, args, maxiter):
    """The checks of the bracket searches: the limits and factor broadcast with the other arguments."""
    for name, value in (("xmin", xmin), ("xmax", xmax), ("factor", factor)):
        if value.dtype.kind not in "biuf":
            raise ValueError(f"`{name}` must be numeric and real.")
    if not _nm.all(factor > 1):
        raise ValueError("All elements of `factor` must be greater than 1.")
    count = _nm.asarray(maxiter)
    if count.dtype.kind not in "biuf" or count.shape != () or maxiter != int(maxiter) or maxiter < 0:
        raise ValueError("`maxiter` must be a non-negative integer.")


def _bracket_result(found, function, parts):
    keys = {"status": "status", "nit": "nit", "nfev": "nfev"}
    out = shaped(found, function, keys | {f"{v}{p}": f"{v}{p}" for v in "xf" for p in parts})
    out["bracket"] = tuple(out.pop(f"x{p}") for p in parts)
    out["f_bracket"] = tuple(out.pop(f"f{p}") for p in parts)
    return out


def bracket_root(f, xl0, xr0=None, *, xmin=None, xmax=None, factor=None, args=(), kwargs=None, maxiter=1000):
    """A bracket of a root of ``f(x, *args)``, element by element: from the interval ``xl0, xr0`` it moves and
    widens by ``factor`` in both directions, within ``xmin`` and ``xmax``, until ``f`` changes sign.

    Returns ``success``, ``status`` (also -1 at a limit and 2 where the other direction succeeded), ``bracket``,
    ``f_bracket``, ``nfev`` and ``nit``.
    """
    if not callable(f):
        raise ValueError("`func` must be callable.")  # noqa: TRY004
    args = as_args(args)
    values = [xl0, _nm.nan if xr0 is None else xr0, -_nm.inf if xmin is None else xmin,
              _nm.inf if xmax is None else xmax, 2.0 if factor is None else factor]
    xl0_, xr0_, xmin, xmax, factor = promote(*values)
    given = _nm.asarray(xl0)
    if not is_real(given):
        raise ValueError("`xl0` must be numeric and real.")
    if xr0 is not None and _nm.asarray(xr0).dtype.kind not in "biuf":
        raise ValueError("`xr0` must be numeric and real.")
    _search(xl0_, xmin, xmax, factor, args, maxiter)
    xl0 = xl0_
    if xr0 is None:
        with _nm.errstate(invalid="ignore"):
            xr0_ = (xl0 + _nm.minimum((xmax - xl0) / 8, 1.0)).astype(float_dtype(xl0))
    function = Function(f, [xl0, xr0_], args, kwargs)
    xmin, xmax, factor = (function.flat(x).astype(function.dtype).astype("float64") for x in (xmin, xmax, factor))
    left, right = function.take_first()
    # The problems above ``n`` are the searches to the right.
    function.args = [_nm.concatenate((a, a)) for a in function.args]
    with _nm.errstate(divide="ignore", invalid="ignore", over="ignore"):
        found = _core.bracket_root(function, left, right, xmin, xmax, factor, function.single, int(maxiter))
    return _bracket_result(found, function, "lr")


def bracket_minimum(f, xm0, *, xl0=None, xr0=None, xmin=None, xmax=None, factor=None, args=(), kwargs=None,
                    maxiter=1000):
    """A bracket of a minimum of ``f(x, *args)``, element by element: from the points ``xl0 < xm0 < xr0`` it steps
    downhill, within ``xmin`` and ``xmax``, each step ``factor`` times the one before.

    Returns ``success``, ``status`` (also -1 at a limit), ``bracket``, ``f_bracket``, ``nfev`` and ``nit``.
    """
    if not callable(f):
        raise ValueError("`func` must be callable.")  # noqa: TRY004
    args = as_args(args)
    values = [xm0, _nm.nan if xl0 is None else xl0, _nm.nan if xr0 is None else xr0,
              -_nm.inf if xmin is None else xmin, _nm.inf if xmax is None else xmax,
              2.0 if factor is None else factor]
    xm, xl, xr, xmin, xmax, factor = promote(*values)
    if not is_real(_nm.asarray(xm0)):
        raise ValueError("`xm0` must be numeric and real.")
    for name, value in (("xl0", xl0), ("xr0", xr0)):
        if value is not None and _nm.asarray(value).dtype.kind not in "biuf":
            raise ValueError(f"`{name}` must be numeric and real.")
    _search(xm, xmin, xmax, factor, args, maxiter)
    with _nm.errstate(invalid="ignore"):
        if xl0 is None:
            xl = (xm - _nm.minimum((xm - xmin) / 16, 0.5)).astype(xm.dtype)
        if xr0 is None:
            xr = (xm + _nm.minimum((xmax - xm) / 16, 0.5)).astype(xm.dtype)
    function = Function(f, [xl, xm, xr], args, kwargs)
    xmin, xmax, factor = (function.flat(x).astype(function.dtype).astype("float64") for x in (xmin, xmax, factor))
    left, middle, right = function.take_first()
    with _nm.errstate(divide="ignore", invalid="ignore", over="ignore"):
        found = _core.bracket_minimum(function, left, middle, right, xmin, xmax, factor, function.single,
                                      int(maxiter))
    return _bracket_result(found, function, "lmr")
