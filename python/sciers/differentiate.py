"""``scipy.differentiate``: derivatives, Jacobians and Hessians by finite differences whose steps shrink until the
estimated error is small enough.
"""

import warnings as _warnings

import numers as _nm

from ._elementwise import Function as _Function
from ._elementwise import as_args as _as_args
from ._elementwise import monitor as _monitor
from ._elementwise import numbers as _numbers
from ._elementwise import promote as _promote
from ._elementwise import shaped as _shaped
from ._sciers import _elementwise as _core

__all__ = ["derivative", "hessian", "jacobian"]


def derivative(f, x, *, args=(), kwargs=None, tolerances=None, maxiter=10, order=8, initial_step=0.5,
               step_factor=2.0, step_direction=0, preserve_shape=False, callback=None):
    """The derivative of ``f(x, *args)`` at ``x``, element by element.

    ``f`` gets an array of points of several problems at once, one row for each with ``args`` in columns of one,
    and returns the values in the same shape; with ``preserve_shape`` it always gets the points of all the problems.
    The differences have the order ``order``; the first step is ``initial_step`` and each iteration divides it by
    ``step_factor``. ``step_direction`` says on which side of ``x`` to evaluate ``f``: on both for 0, else on that
    of its sign. It stops when the change of the estimate is below ``atol + rtol * |df|``, keys of ``tolerances``,
    or grows. ``callback`` sees the result after each iteration and may raise ``StopIteration``.

    Returns ``success``, ``status`` (0 converged, -1 the error grew, -2 ``maxiter``, -3 not finite, -4 stopped),
    ``df``, ``error``, ``nit``, ``nfev`` and ``x``.
    """
    if not callable(f):
        raise ValueError("`f` must be callable.")  # noqa: TRY004
    tolerances = {} if tolerances is None else tolerances
    atol, rtol = tolerances.get("atol"), tolerances.get("rtol")
    checked = _numbers([1 if atol is None else atol, 1 if rtol is None else rtol, step_factor])
    if checked is None or _nm.any(checked < 0) or _nm.any(_nm.isnan(checked)) or checked.shape != (3,):
        raise ValueError("Tolerances and step parameters must be non-negative scalars.")
    step_factor = float(checked[2])
    if maxiter != int(maxiter) or maxiter <= 0:
        raise ValueError("`maxiter` must be a positive integer.")
    if order != int(order) or order <= 0:
        raise ValueError("`order` must be a positive integer.")
    x, step_direction, initial_step = _nm.broadcast_arrays(
        _nm.asarray(x), _nm.asarray(step_direction), _nm.asarray(initial_step))
    if preserve_shape not in {True, False}:
        raise ValueError("`preserve_shape` must be True or False.")
    if callback is not None and not callable(callback):
        raise ValueError("`callback` must be callable.")

    function = _Function(f, [x], _as_args(args), kwargs, preserve_shape=bool(preserve_shape))
    info, dtype = function.finfo, function.dtype
    atol = float(info.smallest_normal if atol is None else atol)
    rtol = float(info.eps**0.5 if rtol is None else rtol)
    direction = _nm.sign(function.flat(step_direction).astype(dtype)).astype("float64")
    steps = function.flat(initial_step).astype(dtype).astype("float64")
    [at] = function.take_first()

    def result(found):
        out = _shaped(found, function, {"status": "status", "df": "df", "error": "error", "nit": "nit",
                                        "nfev": "nfev"})
        out.x = function.xs[0].reshape(function.shape)[()]
        return out

    with _nm.errstate(divide="ignore", invalid="ignore", over="ignore"):
        found = _core.derivative(function, at, steps, direction, atol, rtol, int(maxiter), int(order), step_factor,
                                 function.single, bool(preserve_shape),
                                 _monitor(callback, result))
    return result(found)


def jacobian(f, x, *, tolerances=None, maxiter=10, order=8, initial_step=0.5, step_factor=2.0, step_direction=0):
    """The Jacobian of ``f`` at the points ``x``, whose first axis holds the variables.

    ``f(x)`` takes an array of shape ``(m, ...)`` and returns one of shape ``(n, ...)``, broadcasting over the
    trailing axes; ``df`` of the result has the shape ``(n, m, ...)``. The arguments are those of
    :func:`derivative`.
    """
    [x0] = _promote(x)
    if x0.ndim < 1:
        raise ValueError("Argument `x` must be at least 1-D.")
    m = x0.shape[0]
    i = _nm.arange(m)

    def wrapped(x):
        points = () if x.ndim == x0.ndim else (x.shape[-1],)
        shape = (m, m, *x0.shape[1:], *points)
        moved = x0[:, _nm.newaxis]
        if points:
            moved = moved[..., _nm.newaxis]
        moved = _nm.broadcast_to(moved, shape).copy()
        moved[i, i] = x
        return f(moved)

    res = derivative(wrapped, x, tolerances=tolerances, maxiter=maxiter, order=order, initial_step=initial_step,
                     step_factor=step_factor, preserve_shape=True, step_direction=step_direction)
    del res.x
    return res


def hessian(f, x, *, tolerances=None, maxiter=10, order=8, initial_step=0.5, step_factor=2.0):
    """The Hessian of the scalar function ``f`` at the points ``x``, as the Jacobian of the Jacobian.

    ``f(x)`` takes an array of shape ``(m, ...)`` and returns one of shape ``(...)``; ``ddf`` of the result has the
    shape ``(m, m, ...)``. The arguments are those of :func:`derivative`.
    """
    options = {"maxiter": maxiter, "order": order, "initial_step": initial_step, "step_factor": step_factor}
    tolerances = {} if tolerances is None else tolerances
    atol, rtol = tolerances.get("atol"), tolerances.get("rtol")
    [x0] = _promote(x)
    info = _nm.finfo(x0.dtype)
    rtol = info.eps**0.5 if rtol is None else rtol
    lowest = info.eps * 100
    if 0 < rtol < lowest:
        _warnings.warn(f"The specified `{rtol=}`, but error estimates are likely to be unreliable when "
                       f"`rtol < {lowest}`.", RuntimeWarning, stacklevel=2)
        rtol = lowest
    counts = []

    def gradient(x):
        inner = jacobian(f, x, tolerances={"rtol": rtol / 100, "atol": atol}, **options)
        counts.append(inner.nfev if not counts else inner.nfev.sum(axis=-1))
        return inner.df

    res = jacobian(gradient, x, tolerances=tolerances, **options)
    total = _nm.cumsum(_nm.stack(counts), axis=0)
    res.nfev = _nm.take_along_axis(total, res.nit[_nm.newaxis, ...].astype(_nm.int64), axis=0)[0]
    res.ddf = res.pop("df")
    del res.nit
    return res
