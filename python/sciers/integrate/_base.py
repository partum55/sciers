"""``scipy.integrate`` on the Rust core.

Functions of one number are called with ``float``, those of a vector with ``numers.Array``, and results hold
``numers.Array``.
"""

import bisect as _bisect
import math as _math
import warnings as _warnings
from functools import partial as _partial
from itertools import pairwise as _pairwise
from typing import NamedTuple as _NamedTuple

import numers as _nm

from .._sciers import _integrate
from .._tanhsinh import nsum, tanhsinh
from ..optimize import OptimizeResult as _OptimizeResult
from ..sparse import csr_array as _csr_array
from ..sparse import issparse as _issparse
from ..special import logsumexp as _logsumexp

__all__ = ["BDF", "DOP853", "RK23", "RK45", "DenseOutput", "IntegrationWarning", "OdeSolution", "OdeSolver", "Radau",
           "cumulative_simpson", "cumulative_trapezoid", "dblquad", "fixed_quad", "newton_cotes", "nquad", "nsum", "qmc_quad", "quad", "romb",
           "simpson", "solve_ivp", "tanhsinh", "tplquad", "trapezoid"]

DenseOutput = _integrate.DenseOutput

_EPS = 2.0**-52


class IntegrationWarning(UserWarning):
    """An integral that may be inaccurate."""


# Samples.


def trapezoid(y, x=None, dx=1.0, axis=-1):
    """The integral of the samples ``y`` along ``axis`` by the trapezoidal rule.

    The samples were taken at ``x``, which has one axis or the shape of ``y``, or at a distance of ``dx``. Of a masked
    array, the steps with a hidden end are left out.
    """
    if isinstance(y, _nm.ma.MaskedArray) or isinstance(x, _nm.ma.MaskedArray):
        y = _nm.moveaxis(_nm.ma.asarray(y), axis, -1)
        if x is not None:
            x = _nm.ma.asarray(x)
            dx = _nm.diff(x if x.ndim == 1 else _nm.moveaxis(x, axis, -1))
        return (dx * (y[..., 1:] + y[..., :-1]) / 2.0).sum(-1)[()]
    return _integrate.trapezoid(y, x, dx if x is None else 1.0, axis)[()]


def cumulative_trapezoid(y, x=None, dx=1.0, axis=-1, initial=None):
    """The integrals from the first sample to each of the others; with ``initial=0`` also that to the first one."""
    if initial is not None and (not isinstance(initial, (int, float, _nm.generic)) or initial != 0):
        raise ValueError("`initial` must be `None` or `0`.")
    r = _integrate.cumulative_trapezoid(y, x, dx if x is None else 1.0, axis)
    if initial is None:
        return r
    shape = list(r.shape)
    shape[axis] = 1
    return _nm.concatenate((_nm.zeros(shape, dtype=r.dtype), r), axis=axis)


def simpson(y, x=None, *, dx=1.0, axis=-1):
    """The integral of the samples ``y`` along ``axis`` by Simpson's rule, as :func:`trapezoid`."""
    return _integrate.simpson(y, x, dx if x is None else 1.0, axis)[()]


def cumulative_simpson(y, *, x=None, dx=1.0, axis=-1, initial=None):
    """The integrals from the first sample to each of the others by Simpson's rule.

    ``x`` must increase. ``dx`` and ``initial``, which is the integral up to the first sample, can be arrays of the
    shape of ``y`` but with a length of 1 along ``axis``.
    """
    y = _nm.asarray(y)
    if not -y.ndim <= axis < y.ndim:
        raise ValueError(f"`axis={axis}` is not valid for `y` with `y.ndim={y.ndim}`.")
    one = list(y.shape)
    one[axis] = 1

    def broadcast(value, name):
        value = _nm.asarray(value)
        if value.shape not in ((), tuple(one)):
            raise ValueError(f"If provided, `{name}` must either be a scalar or have the same shape as `y` but with "
                             "only 1 point along `axis`.")
        return value if value.dtype.kind in "fc" else value.astype(float)

    if x is not None:
        x = _nm.asarray(x)
        if y.shape[axis] >= 3 and x.shape not in (y.shape, (y.shape[axis],)):
            raise ValueError("If given, shape of `x` must be the same as `y` or 1-D with the same length as `y` along "
                             "`axis`.")
        r = _integrate.cumulative_simpson(y, x, 1.0, axis)
    elif isinstance(dx, (int, float)):
        r = _integrate.cumulative_simpson(y, None, float(dx), axis)
    else:
        r = _integrate.cumulative_simpson(y, None, 1.0, axis) * broadcast(dx, "dx")
    if initial is None:
        return r
    initial = _nm.broadcast_to(broadcast(initial, "initial"), one)
    if not isinstance(initial, float):
        initial = initial.astype(_nm.result_type(initial, r)) if r.dtype.kind == "c" else initial.astype(r.dtype)
    return _nm.concatenate((initial, r + initial), axis=axis)


def romb(y, dx=1.0, axis=-1, show=False):
    """The integral of ``2**k + 1`` samples ``y`` at a distance of ``dx`` along ``axis`` by Romberg's method.

    ``show`` prints the table of extrapolations of one data set, and can be ``(precision, width)``.
    """
    y = _nm.asarray(y)
    r, table = _integrate.romb(y, dx, axis)
    if show:
        if y.ndim != 1:
            print("*** Printing table only supported for integrals of a single data set.")
        else:
            precision, width = (*show, 8)[:2] if isinstance(show, (tuple, list)) else (5, 8)
            title = "Richardson Extrapolation Table for Romberg Integration"
            print(title, "=" * len(title), sep="\n")
            for row in table:
                print(*(f"{x:{width}.{precision}f}" for x in row))
            print("=" * len(title))
    return r[()]


# Rules with fixed points.


def fixed_quad(func, a, b, args=(), n=5):
    """The integral of ``func`` from ``a`` to ``b`` by Gauss-Legendre quadrature with ``n`` points, and ``None``.

    ``func`` takes all points at once, and gives an array whose last axis belongs to them.
    """
    dtype = _nm.result_type(_nm.asarray(a), _nm.asarray(b))
    a, b = float(a), float(b)
    if _math.isinf(a) or _math.isinf(b):
        raise ValueError("Gaussian quadrature is only available for finite limits.")
    x, w = (_nm.asarray(v, dtype=dtype if dtype.kind == "f" else float) for v in _integrate.gauss_legendre(n))
    y = _nm.asarray(func((b - a) * (x + 1) / 2 + a, *args))
    return (b - a) / 2 * (w * y).sum(axis=-1), None


def newton_cotes(rn, equal=0):
    """The weights of samples at ``rn``, and the coefficient of the error.

    ``rn`` is the order, for samples at 0, 1, ..., ``rn``, or their positions, from 0 to their number less one.
    """
    if hasattr(rn, "__len__"):
        points = [float(x) for x in rn]
        n = len(points) - 1
        even = bool(equal) or all(b - a == 1 for a, b in _pairwise(points))
        if equal:
            points = [float(i) for i in range(n + 1)]
    else:
        points, even = [float(i) for i in range(int(rn) + 1)], True
    w, error = _integrate.newton_cotes(points, even)
    return _nm.asarray(w), error


# Functions.


_MESSAGES = {
    1: "The maximum number of subdivisions ({limit}) has been achieved.\n  If increasing the limit yields no improvement "
       "it is advised to analyze \n  the integrand in order to determine the difficulties.  If the position of a \n  "
       "local difficulty can be determined (singularity, discontinuity) one will \n  probably gain from splitting up "
       "the interval and calling the integrator \n  on the subranges.  Perhaps a special-purpose integrator should be "
       "used.",
    2: "The occurrence of roundoff error is detected, which prevents \n  the requested tolerance from being achieved.  "
       "The error may be \n  underestimated.",
    3: "Extremely bad integrand behavior occurs at some points of the\n  integration interval.",
    4: "The algorithm does not converge.  Roundoff error is detected\n  in the extrapolation table.  It is assumed that "
       "the requested tolerance\n  cannot be achieved, and that the returned result (if full_output = 1) is \n  the best "
       "which can be obtained.",
    5: "The integral is probably divergent, or slowly convergent.",
}


def _check_function(func):
    """Only functions that Python can call with floats."""
    argtypes = getattr(func, "argtypes", None)  # of ctypes
    if not callable(func) or (argtypes is not None and len(argtypes) != 1):
        raise NotImplementedError("`func` must be a function of floats: `LowLevelCallable` is not implemented")


def _information(r, limit, points):
    """The ``infodict`` of :func:`quad`; arrays are padded to a length of ``limit``."""

    def padded(x, dtype=float, fill=0):
        return _nm.asarray(x + [fill] * (limit - len(x)), dtype=dtype)

    fill = 0.0 if r["neval"] else _math.nan
    info = {"neval": r["neval"], "last": len(r["alist"]), "iord": padded(r["iord"], "int32"),
            "alist": padded(r["alist"], fill=fill), "blist": padded(r["blist"], fill=fill), "rlist": padded(r["rlist"]),
            "elist": padded(r["elist"])}
    if points is not None and r["neval"]:
        info["pts"] = _nm.asarray(points)
        info["level"] = padded(r["level"], "int32")
        info["ndin"] = _nm.asarray(r["ndin"], dtype="int32")
    return info


def quad(func, a, b, args=(), full_output=0, epsabs=1.49e-8, epsrel=1.49e-8, limit=50, points=None, weight=None,
         wvar=None, wopts=None, maxp1=50, limlst=50, complex_func=False):
    """The integral of ``func`` from ``a`` to ``b``, which can be infinite, and an estimate of the error.

    ``limit`` is the most intervals, and ``points`` are places inside where ``func`` is not smooth. With
    ``full_output`` there is a dict with details too, and a message instead of an :class:`IntegrationWarning` if the
    integral may be inaccurate. ``weight`` is not implemented.
    """
    if weight is not None:
        raise NotImplementedError("`weight` is not implemented")
    _check_function(func)
    if not isinstance(args, tuple):
        args = (args,)
    options = (epsabs, epsrel, limit, points)
    if complex_func:
        parts = [_quad(lambda x, *args, part=part: getattr(func(x, *args), part), a, b, args, full_output, *options)
                 for part in ("real", "imag")]
        value, error = (complex(re, im) for re, im in zip(*(p[:2] for p in parts), strict=True))
        if not full_output:
            return value, error
        if a == b:
            return value, error, {"real": parts[0][2], "imag": parts[1][2]}
        return value, error, {"real": parts[0][2:], "imag": parts[1][2:]}
    return _quad(func, a, b, args, full_output, *options)


def _quad(func, a, b, args, full_output, epsabs, epsrel, limit, points):
    a, b, limit = float(a), float(b), int(limit)
    if points is not None:
        points = [float(p) for p in points]
    f = (lambda x: func(x, *args)) if args else func
    r = _integrate.quad(f, a, b, epsabs, epsrel, max(limit, 0), points)
    value, error, status = r["value"], r["error"], r["status"]
    details = ()
    if full_output:
        if points is not None:
            low, high = min(a, b), max(a, b)
            points = [low, *sorted({p for p in points if low < p < high}), high]
        details = (_information(r, limit, points),)
    if status:
        message = _MESSAGES[status].format(limit=limit)
        if full_output:
            details += (message,)
        else:
            _warnings.warn(message, IntegrationWarning, stacklevel=3)
    return value, error, *details


def dblquad(func, a, b, gfun, hfun, args=(), epsabs=1.49e-8, epsrel=1.49e-8):
    """The integral of ``func(y, x)`` for ``x`` from ``a`` to ``b`` and ``y`` from ``gfun(x)`` to ``hfun(x)``.

    Bounds of ``y`` can be numbers.
    """
    def inner(x, *_):
        return [g(x) if callable(g) else g for g in (gfun, hfun)]

    return nquad(func, [inner, [a, b]], args=args, opts={"epsabs": epsabs, "epsrel": epsrel})


def tplquad(func, a, b, gfun, hfun, qfun, rfun, args=(), epsabs=1.49e-8, epsrel=1.49e-8):
    """The integral of ``func(z, y, x)`` for ``x`` from ``a`` to ``b``, ``y`` from ``gfun(x)`` to ``hfun(x)`` and ``z``
    from ``qfun(x, y)`` to ``rfun(x, y)``.
    """
    def innermost(y, x, *_):
        return [q(x, y) if callable(q) else q for q in (qfun, rfun)]

    def inner(x, *_):
        return [g(x) if callable(g) else g for g in (gfun, hfun)]

    return nquad(func, [innermost, inner, [a, b]], args=args, opts={"epsabs": epsabs, "epsrel": epsrel})


def nquad(func, ranges, args=None, opts=None, full_output=False):
    """The integral of ``func(x0, x1, ...)`` over ``ranges``, first that of ``x0``, and an estimate of the error.

    A range is a pair of bounds, or a function of the later variables that gives one. ``opts`` are arguments for
    :func:`quad`: a dict, or for each variable one or a function as for the ranges.
    """
    depth = len(ranges)
    opts = [opts or {}] * depth if opts is None or isinstance(opts, dict) else opts
    worst, neval = 0.0, 0

    def integrate(i, *later):
        nonlocal worst, neval
        low, high = ranges[i](*later) if callable(ranges[i]) else ranges[i]
        options = dict(opts[i](*later) if callable(opts[i]) else opts[i])
        if "points" in options:
            options["points"] = [x for x in options["points"] if low <= x <= high]
        f = func if i == 0 else _partial(integrate, i - 1)
        value, error, *details = quad(f, low, high, args=later, full_output=full_output, **options)
        if full_output and i == 0:
            neval += details[0]["neval"]
        worst = max(worst, error)
        return value

    value = integrate(depth - 1, *(args or ()))
    return (value, worst, {"neval": neval}) if full_output else (value, worst)


# Differential equations.


class OdeResult(_OptimizeResult):
    """The result of :func:`solve_ivp`."""


def _tolerances(rtol, atol, n):
    """Lists of one float or of ``n``."""
    rtol, atol = _nm.asarray(rtol, dtype=float), _nm.asarray(atol, dtype=float)
    if (rtol < 100 * _EPS).any():
        _warnings.warn(f"At least one element of `rtol` is too small. Setting `rtol = np.maximum(rtol, {100 * _EPS})`.",
                       stacklevel=4)
    if atol.ndim > 0 and atol.shape != (n,):
        raise ValueError("`atol` has wrong shape.")
    return rtol.ravel().tolist(), atol.ravel().tolist()


def _jacobian(jac, sparsity, t0, y0):
    """``jac`` and ``jac_sparsity`` for the core: the function or matrix, and where the Jacobian is sparse, which of
    ``'function'``, ``'matrix'`` or ``'structure'`` it is.
    """
    n = y0.size
    dtype = complex if y0.dtype.kind == "c" else float

    def arrays(a, name="jac", dtype=dtype):
        a = _csr_array(a, dtype=dtype)
        if a.shape != (n, n):
            raise ValueError(f"`{name}` is expected to have shape ({n}, {n}), but actually has {a.shape}.")
        return a.shape, (1, 1), a.indptr, a.indices, a.data

    if callable(jac):
        if y0.ndim != 1:
            return jac, None
        # The first matrix says whether all of them are sparse.
        first = [jac(t0, y0.astype(dtype))]
        if not _issparse(first[0]):
            return (lambda t, y: first.pop() if first else jac(t, y)), None
        return (lambda t, y: arrays(first.pop() if first else jac(t, y))), "function"
    if jac is not None:
        return (arrays(jac), "matrix") if _issparse(jac) else (jac, None)
    if sparsity is None:
        return None, None
    # Only the entries that are not zero count.
    if _issparse(sparsity):
        sparsity = _csr_array(sparsity, copy=True)
        sparsity.sum_duplicates()
        sparsity.eliminate_zeros()
    else:
        sparsity = _nm.asarray(sparsity)
    return arrays(sparsity, "jac_sparsity", None), "structure"


def _extraneous(names):
    if names:
        _warnings.warn("The following arguments have no effect for a chosen solver: "
                       f"{', '.join(f'`{x}`' for x in names)}.", stacklevel=4)


class OdeSolver:
    """Solves ``y' = fun(t, y)`` from ``y(t0) = y0`` step by step.

    This is the base of :class:`RK23`, :class:`RK45`, :class:`DOP853`, :class:`Radau` and :class:`BDF`, and no solver.
    """

    _implicit = False

    def __init__(self, fun, t0, y0, t_bound, max_step=_math.inf, rtol=1e-3, atol=1e-6, vectorized=False,
                 first_step=None, **extraneous):
        if type(self) not in _METHODS.values():
            raise NotImplementedError("solvers of your own are not implemented")
        y0 = _nm.asarray(y0)
        jac = sparse = None
        if self._implicit:
            given = extraneous.pop("jac", None), extraneous.pop("jac_sparsity", None)
            jac, sparse = _jacobian(*given, float(t0), y0)
        _extraneous(extraneous)
        steps = (*_tolerances(rtol, atol, y0.size), float(max_step), first_step)
        self.t_bound, self.vectorized, self.n = t_bound, vectorized, y0.size
        self._solver = _integrate.Solver(type(self).__name__, fun, t0, y0, t_bound, steps, jac, sparse,
                                         vectorized)

    t = property(lambda self: self._solver.t, doc="Where the solver is.")
    t_old = property(lambda self: self._solver.t_old, doc="Where it was before the last step.")
    y = property(lambda self: self._solver.y, doc="The solution at ``t``.")
    h_abs = property(lambda self: self._solver.h_abs, doc="The length that the next step is tried with.")
    direction = property(lambda self: self._solver.direction, doc="1 if ``t`` grows, else -1.")
    status = property(lambda self: self._solver.status, doc="``'running'``, ``'finished'`` or ``'failed'``.")
    nfev = property(lambda self: self._solver.nfev, doc="Calls of the function, without those for differences.")
    njev = property(lambda self: self._solver.njev, doc="Jacobians.")
    nlu = property(lambda self: self._solver.nlu, doc="LU decompositions.")

    @property
    def step_size(self):
        """The length of the last step."""
        return None if self.t_old is None else abs(self.t - self.t_old)

    def step(self):
        """Makes one step, and gives a message if there cannot be one."""
        return None if self._solver.step() else _TOO_SMALL

    def dense_output(self):
        """The solution inside the last step, a function of ``t``."""
        return self._solver.dense_output()


class RK23(OdeSolver):
    """The explicit Runge-Kutta method of order 3(2) by Bogacki and Shampine."""

    order, error_estimator_order = 3, 2


class RK45(OdeSolver):
    """The explicit Runge-Kutta method of order 5(4) by Dormand and Prince."""

    order, error_estimator_order = 5, 4


class DOP853(OdeSolver):
    """The explicit Runge-Kutta method of order 8(5, 3) by Hairer."""

    order, error_estimator_order = 8, 7


class Radau(OdeSolver):
    """The implicit Runge-Kutta method of the Radau IIA family of order 5, for stiff equations."""

    _implicit = True


class BDF(OdeSolver):
    """Backward differentiation of orders 1 to 5, for stiff equations."""

    _implicit = True


_METHODS = {c.__name__: c for c in (RK23, RK45, DOP853, Radau, BDF)}
_TOO_SMALL = "Required step size is less than spacing between numbers."


class OdeSolution:
    """The solution of a differential equation over all steps, a function of ``t``.

    ``ts`` are the ends of the steps and ``interpolants`` the solution inside each. Where two of them meet the earlier one
    counts, or with ``alt_segment`` the later one.
    """

    def __init__(self, ts, interpolants, alt_segment=False):
        points = [float(t) for t in ts]
        pairs = list(_pairwise(points))
        if not (all(b > a for a, b in pairs) or all(b < a for a, b in pairs) or (len(pairs) == 1 and points[0] == points[1])):
            raise ValueError("`ts` must be strictly increasing or decreasing.")
        self.n_segments = len(interpolants)
        if len(points) != self.n_segments + 1:
            raise ValueError("Numbers of time stamps and interpolants don't match.")
        self.ts, self.interpolants = _nm.asarray(points), interpolants
        self.ascending = points[-1] >= points[0]
        self.t_min, self.t_max = min(points[0], points[-1]), max(points[0], points[-1])
        self._direction = 1.0 if self.ascending else -1.0
        self._ends = [self._direction * t for t in points]
        self._search = _bisect.bisect_right if alt_segment else _bisect.bisect_left

    def __call__(self, t):
        """The solution at ``t``, with a column for each if there are several."""
        t = _nm.asarray(t, dtype=float)
        if t.ndim == 0:
            return self.interpolants[self._segment(float(t))](t)
        # Those in the same step are evaluated together.
        groups = {}
        points = t.tolist()
        for i, x in enumerate(points):
            groups.setdefault(self._segment(x), []).append(i)
        order = [i for group in groups.values() for i in group]
        ys = [self.interpolants[k](_nm.asarray([points[i] for i in group])) for k, group in groups.items()]
        back = sorted(range(len(order)), key=order.__getitem__)
        return _nm.concatenate(ys, axis=1)[:, back]

    def _segment(self, t):
        i = self._search(self._ends, self._direction * t)
        return min(max(i - 1, 0), self.n_segments - 1)


def _event(event):
    """How often the event may happen, and the direction."""
    terminal = getattr(event, "terminal", None)
    if terminal is None or terminal == 0:
        terminal = None
    elif int(terminal) == terminal and terminal > 0:
        terminal = int(terminal)
    else:
        raise ValueError("The `terminal` attribute of each event must be a boolean or positive integer.")
    return terminal, float(getattr(event, "direction", 0))


def solve_ivp(fun, t_span, y0, method="RK45", t_eval=None, dense_output=False, events=None, vectorized=False, args=None,
              **options):
    """Solves ``y' = fun(t, y)`` from ``y(t_span[0]) = y0`` to ``t_span[1]``.

    ``method`` is ``'RK45'``, ``'RK23'``, ``'DOP853'``, or for stiff equations ``'Radau'`` or ``'BDF'``. The solution is
    given at ``t_eval``, or at the ends of the steps, and with ``dense_output`` also as a function ``sol``. ``events``
    are functions of ``t`` and ``y`` whose zeros are looked for; one with an attribute ``terminal`` ends the integration,
    and one with a ``direction`` counts only where it grows (positive) or falls (negative). Options are ``rtol``,
    ``atol``, ``max_step``, ``first_step``, and for the methods for stiff equations ``jac`` and ``jac_sparsity``. Where
    ``jac`` is or gives a sparse matrix, or ``jac_sparsity`` says which of its entries can be other than zero, the
    systems are solved by a sparse factorization.
    """
    if isinstance(method, type):
        if method not in _METHODS.values():
            raise NotImplementedError("solvers of your own and LSODA are not implemented")
        method = method.__name__
    if method == "LSODA":
        raise NotImplementedError("the method LSODA is not implemented")
    if method not in _METHODS:
        raise ValueError(f"`method` must be one of {list(_METHODS)} or one of their classes.")
    t0, tf = map(float, t_span)
    jac = options.pop("jac", None) if _METHODS[method]._implicit else None
    if args is not None:
        try:
            args = (*args,)
        except TypeError as e:
            raise TypeError("Supplied 'args' cannot be unpacked. Please supply `args` as a tuple "
                            f"(e.g. `args=({args},)`)") from e
    functions = () if events is None else (events,) if callable(events) else tuple(events)
    watched = [(f, *_event(f)) for f in functions]
    if args:
        def bound(f):
            return lambda t, y: f(t, y, *args)

        fun, jac = bound(fun), bound(jac) if callable(jac) else jac
        watched = [(bound(f), terminal, direction) for f, terminal, direction in watched]
    y0 = _nm.asarray(y0)
    sparse = None
    if _METHODS[method]._implicit:
        jac, sparse = _jacobian(jac, options.pop("jac_sparsity", None), t0, y0)
    if t_eval is not None:
        t_eval = _nm.asarray(t_eval, dtype=float)
        if t_eval.ndim != 1:
            raise ValueError("`t_eval` must be 1-dimensional.")
        t_eval = t_eval.tolist()
    tolerances = _tolerances(options.pop("rtol", 1e-3), options.pop("atol", 1e-6), y0.size)
    steps = (*tolerances, float(options.pop("max_step", _math.inf)), options.pop("first_step", None))
    _extraneous(options)
    r = _integrate.solve_ivp(fun, (t0, tf), y0, method, t_eval, bool(dense_output), watched, steps, jac, sparse,
                             vectorized)
    sol = r["sol"] and OdeSolution(*r["sol"], alt_segment=method == "BDF")
    t_events = y_events = None
    if events is not None:
        t_events = [_nm.asarray(t, dtype=float) for t in r["t_events"]]
        y_events = [y if y.shape[0] else _nm.asarray([], dtype=float) for y in r["y_events"]]
    status = r["status"]
    message = {0: "The solver successfully reached the end of the integration interval.",
               1: "A termination event occurred.", -1: _TOO_SMALL}[status]
    return OdeResult(t=_nm.asarray(r["t"], dtype=float), y=r["y"], sol=sol, t_events=t_events, y_events=y_events,
                     nfev=r["nfev"], njev=r["njev"], nlu=r["nlu"], status=status, message=message, success=status >= 0)


class QMCQuadResult(_NamedTuple):
    """What :func:`qmc_quad` returns."""

    integral: object
    standard_error: object


def qmc_quad(func, a, b, *, n_estimates=8, n_points=1024, qrng=None, log=False):
    """The integral of ``func`` over the box from ``a`` to ``b`` by randomized quasi-Monte Carlo.

    ``func`` takes points as the columns of an array, or one point. ``n_estimates`` samples of ``n_points`` points
    of the engine ``qrng`` (``scipy.stats.qmc.Halton`` if none is given), each scrambled anew, give estimates whose
    mean and standard error are returned. With ``log``, ``func`` returns the logarithm of the integrand, and the
    result is that of the integral.
    """
    from ..stats import qmc

    if not callable(func):
        raise TypeError("`func` must be callable.")
    a, b = _nm.atleast_1d(_nm.asarray(a)), _nm.atleast_1d(_nm.asarray(b))
    dtype = _nm.result_type(a.dtype, b.dtype)
    if dtype.kind != "f":
        dtype = _nm.float64
    a, b = (v.astype(dtype) for v in _nm.broadcast_arrays(a, b))
    dim = a.shape[0]
    try:
        func((a + b) / 2)
    except Exception as e:
        raise ValueError("`func` must evaluate the integrand at points within the integration range; e.g. "
                         "`func( (a + b) / 2)` must return the integrand at the centroid of the integration "
                         "volume.") from e
    try:
        func(_nm.stack([a, b]).T)
        vectorized = func
    except Exception as e:  # noqa: BLE001 - whatever `func` raises for two dimensions
        _warnings.warn(f"Exception encountered when attempting vectorized call to `func`: {e}. For better "
                       "performance, `func` should accept two-dimensional array `x` with shape `(len(a), n_points)` "
                       "and return an array of the integrand value at each of the `n_points`.", stacklevel=2)

        def vectorized(x):
            return _nm.apply_along_axis(func, -1, x)

    if n_points != int(n_points):
        raise TypeError("`n_points` must be an integer.")
    if n_estimates != int(n_estimates):
        raise TypeError("`n_estimates` must be an integer.")
    n_points, n_estimates = int(n_points), int(n_estimates)
    if qrng is None:
        qrng = qmc.Halton(dim)
    elif not isinstance(qrng, qmc.QMCEngine):
        raise TypeError("`qrng` must be an instance of scipy.stats.qmc.QMCEngine.")
    if qrng.d != dim:
        raise ValueError("`qrng` must be initialized with dimensionality equal to the number of variables in `a`, "
                         "i.e., `qrng.random().shape[-1]` must equal `a.shape[0]`.")
    if not isinstance(log, bool):
        raise TypeError("`log` must be boolean (`True` or `False`).")

    if (a == b).any():
        _warnings.warn("A lower limit was equal to an upper limit, so the value of the integral is zero by "
                       "definition.", stacklevel=2)
        return QMCQuadResult(_nm.asarray(-_nm.inf if log else 0, dtype=dtype)[()], _nm.asarray(0.0, dtype=dtype)[()])
    swapped = b < a
    sign = -1.0 if _nm.count_nonzero(swapped) % 2 else 1.0
    a, b = _nm.where(swapped, b, a), _nm.where(swapped, a, b)
    step = _nm.prod(b - a) / n_points

    estimates = _nm.zeros(n_estimates, dtype=dtype)
    children = qrng.rng.spawn(n_estimates)
    for i, child in enumerate(children):
        sample = _nm.asarray(qrng.random(n_points), dtype=dtype)
        values = vectorized((sample * (b - a) + a).T)
        estimates[i] = _logsumexp(values) + _math.log(step) if log else _nm.sum(values * step)
        qrng = type(qrng)(seed=child, **qrng._init_quad)

    if log:
        integral = _logsumexp(estimates) - _math.log(n_estimates)
        # The logarithm of |exp(estimates) - exp(integral)|, without leaving the logarithms.
        gap = _nm.abs(estimates - integral)
        deviations = _nm.maximum(estimates, integral) + _nm.log(-_nm.expm1(-gap))
        error = 0.5 * (_logsumexp(2 * deviations) - _math.log(n_estimates - 1)) - 0.5 * _math.log(n_estimates)
        integral = integral + _math.pi * 1j if sign < 0 else integral
    else:
        integral = _nm.mean(estimates)
        error = _nm.std(estimates, ddof=1) / _math.sqrt(n_estimates)
        integral = integral * sign
    return QMCQuadResult(integral, error)
