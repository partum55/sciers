"""``scipy.optimize`` on the Rust core.

Functions to optimize are called with ``numers.Array`` (or ``float``, where there is one variable), and results hold
``numers.Array``.
"""

import math as _math
import warnings as _warnings
from collections import namedtuple as _namedtuple
from operator import index as _index

import numers as _nm

from .. import linalg as _la
from .._rng import default_rng
from .._sciers import _optimize
from .._signature import signature as _signature
from ..sparse import csr_array as _csr_array
from ..sparse import issparse as _issparse
from ..sparse.linalg import LinearOperator as _LinearOperator
from ..sparse.linalg import aslinearoperator as _aslinearoperator
from ..sparse.linalg._interface import _native
from ._hessian import BFGS, HessianUpdateStrategy

__all__ = ["Bounds", "BracketError", "LbfgsInvHessProduct", "LinearConstraint", "NonlinearConstraint", "OptimizeResult",
           "OptimizeWarning", "RootResults", "approx_fprime", "bisect", "bracket", "brenth", "brentq", "check_grad",
           "curve_fit", "fsolve", "least_squares", "leastsq", "lsq_linear", "minimize", "minimize_scalar", "newton",
           "nnls", "ridder", "root", "root_scalar", "rosen", "rosen_der"]

_EPS = 2.0**-52
_STEP = _EPS**0.5
_FD_METHODS = ("2-point", "3-point")


class OptimizeWarning(UserWarning):
    """Something about an optimization that may not be as intended."""


class BracketError(RuntimeError):
    """No three points that enclose a minimum were found. ``data`` holds the last ones."""


class OptimizeResult(dict):
    """The result of an optimization: a dict whose items are attributes too."""

    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __repr__(self):
        if not self:
            return f"{type(self).__name__}()"
        first = ["message", "success", "status", "fun", "x", "nit", "converged", "flag", "function_calls", "iterations",
                 "root"]
        names = [k for k in first if k in self] + [k for k in self if k not in first]
        width = max(map(len, names)) + 1
        pad = "\n" + " " * (width + 2)
        return "\n".join(f"{k:>{width}}: {str(self[k]).replace(chr(10), pad)}" for k in names)

    def __dir__(self):
        return list(self)


_ArrayResult = _namedtuple("result", ("root", "converged", "zero_der"))


class RootResults(OptimizeResult):
    """The result of a search for a root: ``root``, ``iterations``, ``function_calls``, ``converged``, ``flag``."""

    def __init__(self, root, iterations, function_calls, flag, method):
        super().__init__(root=root, iterations=iterations, function_calls=function_calls, converged=flag == "converged",
                         flag=flag, method=method)


class Bounds:
    """Lower and upper bounds on the variables: numbers, or arrays with one for each variable."""

    def __init__(self, lb=-_math.inf, ub=_math.inf, keep_feasible=False):
        self.lb, self.ub = _nm.asarray(lb, dtype=float), _nm.asarray(ub, dtype=float)
        self.keep_feasible = keep_feasible

    def __repr__(self):
        return f"Bounds({self.lb!r}, {self.ub!r})"


class LinearConstraint:
    """``lb <= A @ x <= ub``, for one row of ``A`` or several. Where both limits are the same, it is an equality."""

    def __init__(self, A, lb=-_math.inf, ub=_math.inf, keep_feasible=False):
        if _issparse(lb) or _issparse(ub):
            raise ValueError("Constraint limits must be dense arrays.")
        if _issparse(keep_feasible):
            raise ValueError("`keep_feasible` must be a dense array.")
        # A sparse ``A`` stays sparse.
        self.A = A if _issparse(A) else _nm.atleast_2d(_nm.asarray(A, dtype=float))
        if self.A.ndim != 2:
            raise ValueError("`A` must have exactly two dimensions.")
        try:
            self.lb, self.ub, self.keep_feasible = (
                _nm.broadcast_to(_nm.atleast_1d(_nm.asarray(v, dtype=t)), self.A.shape[:1])
                for v, t in ((lb, float), (ub, float), (keep_feasible, bool)))
        except ValueError:
            raise ValueError("`lb`, `ub`, and `keep_feasible` must be broadcastable to shape `A.shape[0:1]`") from None

    def residual(self, x):
        """How far ``A @ x`` is above ``lb`` and below ``ub``."""
        y = self.A @ _nm.asarray(x)
        return y - self.lb, self.ub - y


class NonlinearConstraint:
    """``lb <= fun(x) <= ub``, for a function with one value or several. Where both limits are the same, it is an
    equality. ``jac`` is the Jacobian, or it is taken from finite differences.
    """

    def __init__(self, fun, lb, ub, jac="2-point", hess=None, keep_feasible=False, finite_diff_rel_step=None,
                 finite_diff_jac_sparsity=None):
        self.fun, self.lb, self.ub, self.jac = fun, lb, ub, jac
        self.hess = BFGS() if hess is None else hess
        self.keep_feasible, self.finite_diff_rel_step = keep_feasible, finite_diff_rel_step
        self.finite_diff_jac_sparsity = finite_diff_jac_sparsity


def _dense(a):
    return a.toarray() if _issparse(a) else a


def _tuple(args):
    return args if isinstance(args, tuple) else (args,)


def _with(f, args):
    """``f`` with these further arguments."""
    return (lambda x: f(x, *args)) if args else f


def _floats(x, n, what):
    """``n`` floats, from an array of them or one number."""
    x = _nm.asarray(x)
    if x.dtype.kind == "c" or x.shape not in ((), (n,)):
        raise ValueError(f"{what} must be a real number, or have one for each of the {n} variables.")
    x = x.astype(float).ravel().tolist()
    return x * n if len(x) != n else x


def _scalar(x):
    """A float, also of an array with one element."""
    return float(x.item() if hasattr(x, "item") else x)


def _limits(bounds, n):
    """The lower and the upper bounds of ``n`` variables, or ``None`` without bounds."""
    if bounds is None:
        return None
    if isinstance(bounds, Bounds):
        if not {bounds.lb.shape, bounds.ub.shape} <= {(), (1,), (n,)}:
            raise ValueError("The number of bounds is not compatible with the length of `x0`.")
        return tuple(_floats(b[0] if b.shape == (1,) else b, n, "Bounds") for b in (bounds.lb, bounds.ub))
    pairs = [tuple(pair) for pair in bounds]
    if len(pairs) != n or any(len(pair) != 2 for pair in pairs):
        raise ValueError("The number of bounds is not compatible with the length of `x0`.")
    low = [-_math.inf if a is None else _scalar(a) for a, _ in pairs]
    return low, [_math.inf if b is None else _scalar(b) for _, b in pairs]


def _steps(method, abs_step=None, rel_step=None):
    if method not in _FD_METHODS:
        raise ValueError(f"Unknown method '{method}'.")

    def several(s):
        return None if s is None else _nm.atleast_1d(_nm.asarray(s, dtype=float)).tolist()

    return method, several(abs_step), several(rel_step)


class _ComplexStep:
    """The derivative of ``f`` by the complex step, ``Im f(x + ih) / h``: exact to rounding where ``f`` is analytic.

    Called as ``f`` is; ``calls`` counts the calls of ``f``.
    """

    def __init__(self, f, rel_step=None):
        self.f, self.rel_step, self.calls = f, rel_step, 0

    def __call__(self, x, *args, **kwargs):
        x = _nm.atleast_1d(_nm.asarray(x, dtype=float))
        values = x.tolist()
        signs = [1.0 if v >= 0 else -1.0 for v in values]
        steps = [_STEP * sign * max(1.0, abs(v)) for sign, v in zip(signs, values, strict=True)]
        if self.rel_step is not None:
            given = _floats(self.rel_step, len(values), "`rel_step`")
            relative = (r * sign * abs(v) for r, sign, v in zip(given, signs, values, strict=True))
            steps = [h if v + h != v else default for h, v, default in zip(relative, values, steps, strict=True)]
        columns = []
        for i, h in enumerate(steps):
            z = x.astype(complex)
            z[i] += 1j * h
            self.calls += 1
            columns.append(_nm.asarray(self.f(z, *args, **kwargs)).imag / h)
        return _nm.stack(columns, axis=-1)


class _ProductByStep:
    """The product of the Hessian with ``p``, by a complex step of the gradient along ``p``; ``calls`` counts them."""

    def __init__(self, gradient):
        self.gradient, self.calls = gradient, 0

    def __call__(self, x, p, *args):
        x, p = _nm.asarray(x, dtype=float), _nm.asarray(p, dtype=float)
        length = float(_nm.linalg.norm(p))
        if length == 0:
            return _nm.zeros_like(x)
        h = _STEP / length
        self.calls += 1
        return _nm.asarray(self.gradient(x + 1j * h * p, *args)).imag / h


def _unknown(options):
    if options:
        _warnings.warn(f"Unknown solver options: {', '.join(map(str, options))}", OptimizeWarning, stacklevel=4)


class _Memo:
    """A function that gives its value and its derivative, as two functions that share calls."""

    def __init__(self, f):
        self.f, self.x, self.result = f, None, None

    def _call(self, x, args):
        if self.x is None or not _nm.array_equal(x, self.x):
            self.x, self.result = _nm.asarray(x).copy(), self.f(x, *args)

    def value(self, x, *args):
        self._call(x, args)
        return self.result[0]

    def derivative(self, x, *args):
        self._call(x, args)
        return self.result[1]


class _Stop:
    """A callback that says whether to stop: ``StopIteration`` of the user's function does."""

    def __init__(self, f, name="fun"):
        self.f, self.name, self.stopped, self.nit = f, name, False, 0
        try:
            self.keyword = set(_signature(f).parameters) == {"intermediate_result"}
        except (TypeError, ValueError):
            self.keyword = False

    def __call__(self, x, value):
        self.nit += 1
        try:
            if self.keyword:
                self.f(intermediate_result=OptimizeResult({"x": x, self.name: value, "nit": self.nit}))
            else:
                self.f(x)
        except StopIteration:
            self.stopped = True
        return self.stopped


# Functions of one variable: roots

_RTOL = 4 * _EPS


def _root_between(method, f, a, b, args, xtol, rtol, maxiter, full_output, disp):
    maxiter = _index(maxiter)
    if maxiter < 0:
        raise ValueError("maxiter must be >= 0")
    r = _optimize.root_between(method, _with(f, _tuple(args)), a, b, xtol, rtol, maxiter)
    root, iterations, calls, status = r
    if status != "converged" and disp:
        raise RuntimeError(f"Failed to converge after {iterations} iterations.")
    flag = "converged" if status == "converged" else "convergence error"
    return (root, RootResults(root, iterations, calls, flag, method)) if full_output else root


def brentq(f, a, b, args=(), xtol=2e-12, rtol=_RTOL, maxiter=100, full_output=False, disp=True):
    """A root of ``f`` between ``a`` and ``b``, where it has different signs, by Brent's method."""
    return _root_between("brentq", f, a, b, args, xtol, rtol, maxiter, full_output, disp)


def brenth(f, a, b, args=(), xtol=2e-12, rtol=_RTOL, maxiter=100, full_output=False, disp=True):
    """``brentq`` with hyperbolic extrapolation."""
    return _root_between("brenth", f, a, b, args, xtol, rtol, maxiter, full_output, disp)


def ridder(f, a, b, args=(), xtol=2e-12, rtol=_RTOL, maxiter=100, full_output=False, disp=True):
    """A root of ``f`` between ``a`` and ``b``, where it has different signs, by Ridder's method."""
    return _root_between("ridder", f, a, b, args, xtol, rtol, maxiter, full_output, disp)


def bisect(f, a, b, args=(), xtol=2e-12, rtol=_RTOL, maxiter=100, full_output=False, disp=True):
    """A root of ``f`` between ``a`` and ``b``, where it has different signs, by halving."""
    return _root_between("bisect", f, a, b, args, xtol, rtol, maxiter, full_output, disp)


def newton(func, x0, fprime=None, args=(), tol=1.48e-8, maxiter=50, fprime2=None, x1=None, rtol=0.0, full_output=False,
           disp=True):
    """A root of ``func`` near ``x0``: by the secant method, by Newton's with ``fprime``, by Halley's with ``fprime2``.

    With an array ``x0``, the roots are sought element by element, and ``full_output`` gives ``(root, converged,
    zero_der)``. Raises ``RuntimeError`` if there is no convergence, unless ``disp`` is false.
    """
    if tol <= 0:
        raise ValueError(f"tol too small ({tol:g} <= 0)")
    maxiter = _index(maxiter)
    if maxiter < 1:
        raise ValueError("maxiter must be greater than 0")
    args = tuple(args) if isinstance(args, list) else _tuple(args)
    if _nm.size(x0) > 1:
        return _newton_array(_with(func, args), x0, None if fprime is None else _with(fprime, args),
                             None if fprime2 is None else _with(fprime2, args), tol, maxiter, full_output)
    method = "secant" if fprime is None else "halley" if fprime2 else "newton"
    f, derivative = _with(func, args), None if fprime is None else _with(fprime, args)
    second = _with(fprime2, args) if method == "halley" else None
    start = _nm.asarray(x0).item()
    imaginary = isinstance(start, complex) or isinstance(x1, complex)
    if not imaginary:
        # The values say whether the root is complex; the first one is kept for the solver.
        start = float(start)
        first = [f(start)]
        imaginary = _nm.iscomplexobj(first[0])

        def f(x, once=f):
            if first and x == start:
                return first.pop()
            first.clear()
            return once(x)

    if imaginary:
        def pair(z):
            return None if z is None else (complex(z).real, complex(z).imag)

        root, iterations, calls, status = _optimize.root_near_complex(
            f, derivative, second, pair(start), pair(x1), tol, rtol, maxiter)
        root = complex(*root)
    else:
        root, iterations, calls, status = _optimize.root_near(
            f, derivative, second, start, None if x1 is None else float(x1), tol, rtol, maxiter)
    if status != "converged":
        what = {"zero derivative": "Derivative was zero.", "flat": "Tolerance of the function reached."}.get(status)
        if disp:
            msg = f"Failed to converge after {iterations} iterations, value is {root}."
            raise RuntimeError(f"{what} {msg}" if what else msg)
        if what:
            _warnings.warn(what, RuntimeWarning, stacklevel=2)
    flag = "converged" if status == "converged" else "convergence error"
    return (root, RootResults(root, iterations, calls, flag, method)) if full_output else root


def _newton_array(func, x0, fprime, fprime2, tol, maxiter, full_output):
    x0 = _nm.asarray(x0)
    p, failed, flat, spread = _optimize.newton_array(func, fprime, fprime2, x0, tol, maxiter)
    failures, zero_der = (_nm.asarray(v, dtype=bool).reshape(x0.shape) for v in (failed, flat))
    if zero_der.any():
        if fprime is None:
            if spread is not None:
                _warnings.warn(f"RMS of {spread:g} reached", RuntimeWarning, stacklevel=3)
        else:
            some = "all" if zero_der.all() else "some"
            _warnings.warn(f"{some} derivatives were zero", RuntimeWarning, stacklevel=3)
    elif failures.any():
        message = f"{'all' if failures.all() else 'some'} failed to converge after {maxiter} iterations"
        if failures.all():
            raise RuntimeError(message)
        _warnings.warn(message, RuntimeWarning, stacklevel=3)
    if full_output:
        return _ArrayResult(p, ~failures, zero_der)
    return p


def root_scalar(f, args=(), method=None, bracket=None, fprime=None, fprime2=None, x0=None, x1=None, xtol=None,
                rtol=None, maxiter=None, options=None):
    """A root of a function of one number, as ``RootResults``.

    ``method`` is ``'brentq'``, ``'brenth'``, ``'ridder'``, ``'bisect'`` or ``'toms748'``, which need a
    ``bracket=(a, b)`` with
    different signs at its ends, or ``'secant'``, ``'newton'`` or ``'halley'``, which need ``x0``. By default, it is
    what fits the arguments. ``fprime=True`` says that ``f`` gives its derivative too, ``fprime2=True`` the second.
    """
    args = _tuple(args)
    given = {"xtol": xtol, "rtol": rtol, "maxiter": maxiter}
    options = {k: v for k, v in given.items() if v is not None} | (options or {})
    calls = None
    if (fprime2 is not None and not callable(fprime2) and fprime2) or (
            fprime is not None and not callable(fprime) and fprime):
        seen, calls, both = {}, [0], f

        def part(i):
            def get(x, *args):
                if x not in seen:
                    seen.clear()
                    seen[x] = both(x, *args)
                    calls[0] += 1
                return seen[x][i]
            return get

        f, fprime = part(0), part(1)
        fprime2 = part(2) if fprime2 is not None and not callable(fprime2) and fprime2 else fprime2
    fprime = fprime if callable(fprime) else None
    fprime2 = fprime2 if callable(fprime2) else None
    if not method:
        if bracket is not None:
            method = "brentq"
        elif x0 is None:
            raise ValueError("Unable to select a solver as neither bracket nor starting point provided.")
        elif fprime:
            method = "halley" if fprime2 else "newton"
        else:
            method = "newton" if x1 is None else "secant"
    name = method.lower()
    if name in ("brentq", "brenth", "ridder", "bisect", "toms748"):
        if bracket is None or _nm.ndim(bracket) != 1:
            raise ValueError(f"Bracket needed for {method}")
        nan = {"calls": 0}

        def checked(x, *args):
            y = f(x, *args)
            nan["calls"] += 1
            if _math.isnan(y) if isinstance(y, float) else _nm.isnan(y).any():
                nan["x"] = x
            return y

        from ._roots import toms748

        solver = {"brentq": brentq, "brenth": brenth, "ridder": ridder, "bisect": bisect, "toms748": toms748}[name]
        try:
            _, result = solver(checked, *bracket[:2], args=args, full_output=True, disp=False, **options)
        except ValueError as e:
            if "x" not in nan:
                raise
            result = RootResults(nan["x"], _math.nan, nan["calls"], str(e), method)
        return result
    if name not in ("secant", "newton", "halley"):
        raise ValueError(f"Unknown solver {method}")
    if x0 is None:
        raise ValueError(f"x0 must not be None for {method}")
    if "xtol" in options:
        options["tol"] = options.pop("xtol")
    for what, given in (("fprime", fprime), ("fprime2", fprime2)):
        if name == "halley" and not given:
            raise ValueError(f"{what} must be specified for {method}")
    if name == "newton" and not fprime:
        def fprime(x, *args):
            return _optimize.approx_derivative(lambda v: f(v[0], *args), [x], _steps("2-point"), None)[0, 0]
    _, result = newton(f, x0, None if name == "secant" else fprime, args, x1=x1 if name == "secant" else None,
                       fprime2=fprime2 if name == "halley" else None, full_output=True, disp=False, **options)
    if calls:
        result.function_calls = calls[0]
    return result


# Functions of one variable: minima

def bracket(func, xa=0.0, xb=1.0, args=(), grow_limit=110.0, maxiter=1000):
    """``(xa, xb, xc, fa, fb, fc, calls)``: three points around a minimum, found downhill from the first two."""
    (xa, xb, xc), (fa, fb, fc), calls, valid = _optimize.bracket(_with(func, _tuple(args)), xa, xb, grow_limit, maxiter)
    data = (xa, xb, xc, fa, fb, fc, calls)
    if not valid:
        e = BracketError("The algorithm terminated without finding a valid bracket. Consider trying different initial "
                         "points.")
        e.data = data
        raise e
    return data


def _bracketed(method, f, brack, xtol, maxiter, recover=True):
    if brack is None or len(brack) == 2:
        try:
            *_, calls = found = bracket(f, *(brack or ()))
        except BracketError as e:
            if not recover:
                raise
            x, y = e.data[:3], e.data[3:6]
            low = min(range(3), key=y.__getitem__)
            bad = any(map(_math.isnan, x + y))
            x, y = (_math.nan, _math.nan) if bad else (x[low], y[low])
            return OptimizeResult(fun=y, nfev=e.data[6], x=x, nit=0, success=False, message=str(e))
        x, y = found[:3], found[3:6]
    elif len(brack) == 3:
        x = tuple(map(float, brack))
        x = x[::-1] if x[0] > x[2] else x
        if not x[0] < x[1] < x[2]:
            raise ValueError("Bracketing values (xa, xb, xc) do not fulfill this requirement: (xa < xb) and (xb < xc)")
        y, calls = tuple(float(f(v)) for v in x), 3
        if not (y[1] < y[0] and y[1] < y[2]):
            raise ValueError("Bracketing values (xa, xb, xc) do not fulfill this requirement: (f(xb) < f(xa)) and "
                             "(f(xb) < f(xc))")
    else:
        raise ValueError("Bracketing interval must be length 2 or 3 sequence.")
    x, fun, nit, nfev, success = _optimize.minimize_bracketed(method, f, (x, y, calls, True), xtol, maxiter)
    if success:
        message = ("\nOptimization terminated successfully;\nThe returned value satisfies the termination criteria\n"
                   f"(using xtol = {xtol} )")
    else:
        message = _MESSAGES["nan"] if _math.isnan(x) or _math.isnan(fun) else "\nMaximum number of iterations exceeded"
    return OptimizeResult(fun=fun, x=x, nit=nit, nfev=nfev, success=success, message=message)


def minimize_scalar(fun, bracket=None, bounds=None, args=(), method=None, tol=None, options=None):
    """The minimum of a function of one number, as ``OptimizeResult``.

    ``method`` is ``'brent'`` or ``'golden'``, which start from a ``bracket`` of two or three points, or ``'bounded'``,
    which looks between two ``bounds``. ``options`` are ``xtol`` (``xatol`` for ``'bounded'``) and ``maxiter``.
    """
    f = _with(fun, _tuple(args))
    if callable(method):
        return method(fun, args=_tuple(args), bracket=bracket, bounds=bounds, **(options or {}))
    name = ("brent" if bounds is None else "bounded") if method is None else method.lower()
    if bounds is not None and name in ("brent", "golden"):
        raise ValueError(f"Use of `bounds` is incompatible with 'method={method}'.")
    options = dict(options or {})
    disp = options.pop("disp", 0)
    maxiter = _limit(options.pop("maxiter", {"golden": 5000}.get(name, 500)))
    if name in ("brent", "golden"):
        xtol = options.pop("xtol", tol if tol is not None else 1.48e-8 if name == "brent" else _STEP)
        _unknown(options)
        if xtol < 0:
            raise ValueError(f"tolerance should be >= 0, got {xtol!r}")
        result = _bracketed(name, f, bracket, xtol, maxiter)
    elif name == "bounded":
        if bounds is None:
            raise ValueError("The `bounds` parameter is mandatory for method `bounded`.")
        if len(bounds) != 2:
            raise ValueError("bounds must have two elements.")
        if tol is not None and "xatol" not in options:
            _warnings.warn("Method 'bounded' does not support relative tolerance in x; defaulting to absolute "
                           "tolerance.", RuntimeWarning, stacklevel=2)
            options["xatol"] = tol
        xatol = options.pop("xatol", 1e-5)
        _unknown(options)
        low, high = map(_nm.asarray, bounds)
        if not all(b.size == 1 and _math.isfinite(b.item()) for b in (low, high)):
            raise ValueError("Optimization bounds must be finite scalars.")
        x, y, nit, nfev, success = _optimize.minimize_bounded(f, float(low.item()), float(high.item()), xatol, maxiter)
        status = 0 if success else 2 if _math.isnan(x) or _math.isnan(y) else 1
        message = ["Solution found.", "Maximum number of function calls reached.", _MESSAGES["nan"]][status]
        result = OptimizeResult(fun=y, status=status, success=success, message=message, x=x, nfev=nfev, nit=nit)
    else:
        raise ValueError(f"Unknown solver {method}")
    if disp:
        _say(result.message.strip(), None if result.success else OptimizeWarning)
    return result


def _say(message, warning):
    """Prints a message, or warns with it."""
    if warning:
        _warnings.warn(message, warning, stacklevel=3)
    else:
        print(message)


# Functions of many variables

_MESSAGES = {
    "converged": "Optimization terminated successfully.",
    "maxfev": "Maximum number of function evaluations has been exceeded.",
    "maxiter": "Maximum number of iterations has been exceeded.",
    "precision": "Desired error not necessarily achieved due to precision loss.",
    "nan": "NaN result encountered.",
    "out of bounds": "The result is outside of the provided bounds.",
    "not convex": "CG iterations didn't converge. The Hessian is not positive definite.",
}
_SLSQP_MESSAGES = {
    0: "Optimization terminated successfully",
    2: "More equality constraints than independent variables",
    3: "More than 3*n iterations in LSQ subproblem",
    4: "Inequality constraints incompatible",
    5: "Singular matrix E in LSQ subproblem",
    6: "Singular matrix C in LSQ subproblem",
    8: "Positive directional derivative for linesearch",
    9: "Iteration limit reached",
}
_LBFGSB_MESSAGES = {
    "converged": "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL",
    "small decrease": "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH",
    "maxfev": "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT",
    "maxiter": "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT",
    "precision": "ABNORMAL: no lower point was found along the search direction",
}
_REGION = ("dogleg", "trust-ncg", "trust-exact", "trust-krylov")
_CODES = {
    "nelder-mead": {"maxfev": 1, "maxiter": 2},
    "bfgs": {"maxiter": 1, "precision": 2, "nan": 3},
    "cg": {"maxiter": 1, "precision": 2, "nan": 3},
    "l-bfgs-b": {"small decrease": 0, "maxiter": 1, "maxfev": 1, "precision": 2},
    "powell": {"maxfev": 1, "maxiter": 2, "nan": 3, "out of bounds": 4},
    "newton-cg": {"maxiter": 1, "precision": 2, "nan": 3, "not convex": 3},
    "slsqp": {},
    "trust-constr": {},
    "cobyla": {},
    "cobyqa": {},
    "tnc": {},
    **{name: {"maxiter": 1, "precision": 2, "not convex": 3} for name in _REGION},
}


_REGION_MESSAGES = ("Optimization terminated successfully.", "Maximum number of iterations has been exceeded.",
                    "A bad approximation caused failure to predict improvement.",
                    "A linalg error occurred, such as a non-psd Hessian.")


def _trust_region(key, f, x0, jac, hess, hessp, args, call, tol, options):
    """``_optimize.trust_region`` with the arguments and options of ``minimize``."""
    if jac is None:
        what = {"dogleg": "dogleg minimization", "trust-ncg": "Newton-CG trust-region minimization",
                "trust-exact": "trust region exact minimization.", "trust-krylov": "trust region exact minimization."}
        raise ValueError(f"Jacobian is required for {what[key]}")
    if key in ("dogleg", "trust-exact") and not callable(hess):
        what = "Hessian is" if key == "dogleg" else "Hessian matrix is"
        end = "dogleg minimization" if key == "dogleg" else "trust region exact minimization."
        raise ValueError(f"{what} required for {end}")
    if hess is None and hessp is None:
        end = "Newton-CG trust-region" if key == "trust-ncg" else "Krylov trust-region"
        raise ValueError(f"Either the Hessian or the Hessian-vector product is required for {end} minimization")
    workers = options.pop("workers", None)
    del workers  # accepted, and changes nothing
    arguments = [options.pop("initial_trust_radius", 1.0), options.pop("max_trust_radius", 1000.0),
                 options.pop("eta", 0.15), options.pop("gtol", 1e-4 if tol is None else tol),
                 _limit(options.pop("maxiter", None)), _limit(options.pop("subproblem_maxiter", None)),
                 options.pop("inexact", True)]
    _unknown(options)
    curvature = _curvature(hess, None if key in ("dogleg", "trust-exact") else hessp, args)
    return _optimize.trust_region(key, f, x0, jac, _steps("2-point"), curvature, call, *arguments)


def _curvature(hess, hessp, args):
    """The kind and the object of the Hessian for the core, from ``hess`` and ``hessp``."""
    if callable(hessp):
        return "product", (lambda x, p: hessp(x, p, *args))
    if callable(hess):
        return "matrix", (lambda x: _dense(hess(x, *args)))
    if isinstance(hess, HessianUpdateStrategy):
        return "update", hess
    if isinstance(hess, str) and hess in _FD_METHODS:
        return hess, None
    raise ValueError("Either the Hessian or the Hessian-vector product is currently required for trust-region methods")


def _split_constraint(con, x0):
    """The dicts for the equalities and the inequalities of a ``LinearConstraint`` or ``NonlinearConstraint``."""
    if isinstance(con, LinearConstraint):
        if con.keep_feasible.any():
            _warnings.warn("Constraint option `keep_feasible` is ignored by this method.", OptimizeWarning,
                           stacklevel=4)

        # The method takes dense matrices.
        A = _dense(con.A)

        def fun(x):
            return A @ x

        def jac(x):
            return A
    else:
        if (con.finite_diff_jac_sparsity is not None or con.finite_diff_rel_step is not None
                or not isinstance(con.hess, BFGS) or con.keep_feasible):
            _warnings.warn("Constraint options `finite_diff_jac_sparsity`, `finite_diff_rel_step`, `keep_feasible`, "
                           "and `hess`are ignored by this method.", OptimizeWarning, stacklevel=4)
        fun, jac = con.fun, con.jac if callable(con.jac) else None
    m = len(con.lb) if isinstance(con, LinearConstraint) else _nm.atleast_1d(_nm.asarray(fun(x0))).size
    low, high = _floats(con.lb, m, "`lb`"), _floats(con.ub, m, "`ub`")
    pairs = list(enumerate(zip(low, high, strict=True)))
    if any(a == -_math.inf and b == _math.inf for _, (a, b) in pairs):
        _warnings.warn("At least one constraint is unbounded above and below. Such constraints are ignored.",
                       OptimizeWarning, stacklevel=4)
    # Which values, with which sign, less which limit.
    equal = [(i, 1.0, a) for i, (a, b) in pairs if a == b]
    unequal = [(i, 1.0, a) for i, (a, b) in pairs if a != b and a != -_math.inf]
    unequal += [(i, -1.0, b) for i, (a, b) in pairs if a != b and b != _math.inf]

    def part(kind, rows):
        at = [i for i, _, _ in rows]
        sign, limit = _nm.asarray([s for _, s, _ in rows]), _nm.asarray([v for _, _, v in rows])
        out = {"type": kind, "fun": lambda x: sign * (_nm.asarray(fun(x)).ravel()[at] - limit)}
        if jac is not None:
            out["jac"] = lambda x: sign[:, None] * _nm.atleast_2d(_nm.asarray(_dense(jac(x))))[at]
        return out

    if equal and unequal:
        _warnings.warn("Equality and inequality constraints are specified in the same element of the constraint list. "
                       "For efficient use with this method, equality and inequality constraints should be specified in "
                       "separate elements of the constraint list. ", OptimizeWarning, stacklevel=4)
    return [part(kind, rows) for kind, rows in (("eq", equal), ("ineq", unequal)) if rows]


def _constraint_functions(constraints, x0):
    """``(is an equality, function, Jacobian or None)`` for each constraint."""
    kinds = (LinearConstraint, NonlinearConstraint)
    constraints = [constraints] if isinstance(constraints, (*kinds, dict)) else list(constraints)
    extra = []
    for i, con in enumerate(constraints):
        if isinstance(con, kinds):
            first, *rest = _split_constraint(con, x0) or [None]
            constraints[i] = first
            extra += rest
    out = []
    for i, con in enumerate(c for c in [*constraints, *extra] if c is not None):
        try:
            kind = con["type"].lower()
        except KeyError as e:
            raise KeyError(f"Constraint {i} has no type defined.") from e
        except TypeError as e:
            raise TypeError("Constraints must be defined using a dictionary.") from e
        except AttributeError as e:
            raise TypeError("Constraint's type must be a string.") from e
        if kind not in ("eq", "ineq"):
            raise ValueError(f"Unknown constraint type '{con['type']}'.")
        if "fun" not in con:
            raise ValueError(f"Constraint {i} has no function defined.")
        args, jac = _tuple(con.get("args", ())), con.get("jac")
        out.append((kind == "eq", _with(con["fun"], args), _with(jac, args) if callable(jac) else None))
    return out


def _all_fixed(f, x, constraints=()):
    """The result of ``minimize`` if there is only one point in the bounds."""
    x = _nm.asarray(x)
    message, worst = "All independent variables were fixed by bounds.", 0.0
    if constraints:
        message = "All independent variables were fixed by bounds at values that satisfy the constraints."
        for equal, fun, _ in constraints:
            y = _nm.atleast_1d(_nm.asarray(fun(x), dtype=float)).ravel().tolist()
            worst = max([worst, *(abs(v) if equal else -v for v in y)])
        if worst > 0:
            message = ("All independent variables were fixed by bounds, but the independent variables do not satisfy "
                       f"the constraints exactly. (Maximum violation: {worst}).")
    return OptimizeResult(x=x, fun=f(x), success=worst == 0, message=message, nfev=1, njev=0, nhev=0)


def _slsqp(f, x0, exact, steps, constraints, limits, call, ftol, maxiter, disp):
    """``_optimize.slsqp`` without the variables that the bounds fix, if there are finite differences."""
    fixed = [a == b for a, b in zip(*limits, strict=True)] if limits else []
    remove = any(fixed) and (exact is None or any(jac is None for _, _, jac in constraints))
    if remove:
        free = [i for i, held in enumerate(fixed) if not held]
        base = _nm.asarray(limits[0])

        def whole(x):
            y = base.copy()
            y[free] = x
            return y

        def reduced(function, columns=False):
            if function is None:
                return None
            if columns:
                return lambda x: _nm.asarray(function(whole(x)))[..., free]
            return lambda x, *more: function(whole(x), *more)

        f, exact, call, x0 = reduced(f), reduced(exact, True), reduced(call), x0[free]
        constraints = [(equal, reduced(fun), reduced(jac, True)) for equal, fun, jac in constraints]
        limits = tuple([side[i] for i in free] for side in limits)
    d = _optimize.slsqp(f, x0, exact, steps, constraints, limits, call, ftol, maxiter)
    if remove:
        jac = _nm.full(len(fixed), _math.nan)
        jac[free] = d["jac"]
        d["x"], d["jac"] = whole(d["x"]), jac
    if disp:
        print(f"{_SLSQP_MESSAGES.get(d['status'], '')}    (Exit mode {d['status']})")
        print("            Current function value:", d["fun"])
        print("            Iterations:", d["nit"])
        print("            Function evaluations:", d["nfev"])
        print("            Gradient evaluations:", d["njev"])
    return d


def _hessian(hess, hessp, args):
    """What ``_optimize.newton_cg`` takes for these arguments of ``minimize``: a kind and a function."""
    if callable(hess):
        def matrix(x):
            return _dense(hess(x, *args))

        return "matrix", matrix
    if hess is not None:
        if isinstance(hess, HessianUpdateStrategy):
            return "update", hess
        if hess not in _FD_METHODS:
            raise NotImplementedError("hess= must be a function, '2-point' or '3-point'; others are not implemented")
        return hess, None
    if hessp is not None:
        return "product", (lambda x, p: hessp(x, p, *args))
    return "forward", None


def minimize(fun, x0, args=(), method=None, jac=None,hess=None, hessp=None, bounds=None, constraints=(), tol=None,
             callback=None, options=None):
    """The minimum of a function of many variables near ``x0``, as ``OptimizeResult``.

    ``method`` is ``'BFGS'`` (the default), ``'L-BFGS-B'`` (the default with ``bounds``), ``'SLSQP'`` (the default
    with ``constraints``), ``'CG'``, ``'Newton-CG'``, ``'Nelder-Mead'``, ``'Powell'``, ``'TNC'``, ``'COBYLA'``,
    ``'COBYQA'``, ``'trust-constr'`` or one of the trust regions ``'dogleg'``, ``'trust-ncg'``, ``'trust-exact'``
    and ``'trust-krylov'``. ``jac`` is the gradient, ``True`` if ``fun`` gives ``(value, gradient)``, or
    ``'2-point'``, ``'3-point'`` or ``'cs'`` (the complex step, for analytic functions that take complex arrays).
    ``hess(x)`` or ``hessp(x, p)`` give the Hessian or its product with ``p``, and ``hess`` may be ``BFGS()`` or
    ``SR1()``. ``bounds`` is a ``Bounds`` or a ``(low, high)`` for each variable, with ``None`` where there is none.
    ``constraints`` are ``LinearConstraint``, ``NonlinearConstraint`` or a dict ``{'type': 'eq' or 'ineq', 'fun': f,
    'jac': j, 'args': ()}`` for ``f(x) == 0`` or ``f(x) >= 0``: one or a sequence of them. ``callback(x)`` or
    ``callback(intermediate_result)`` is called after each iteration, and stops by raising ``StopIteration``.
    ``options`` are those of SciPy.
    """
    args = _tuple(args)
    if callable(method):
        return method(fun, _nm.atleast_1d(x0), args=args, jac=jac, hess=hess, hessp=hessp, bounds=bounds,
                      constraints=constraints, callback=callback, **(options or {}))
    name = ("SLSQP" if constraints else "BFGS" if bounds is None else "L-BFGS-B") if method is None else method
    key = name.lower()
    if key not in _CODES:
        raise ValueError(f"Unknown solver {method}")
    if isinstance(jac, str) and jac == "cs":
        if key in ("newton-cg", *_REGION):
            jac = None  # as SciPy, which has no differences for these
        elif key in ("bfgs", "cg", "l-bfgs-b", "tnc", "slsqp", "trust-constr"):
            if isinstance(hess, str) and hess in (*_FD_METHODS, "cs"):
                raise ValueError("Whenever the gradient is estimated via finite-differences, we require the Hessian to "
                                 "be estimated using one of the quasi-Newton strategies.")
            derivative = _ComplexStep(fun, (options or {}).get("finite_diff_rel_step"))
            result = minimize(fun, x0, args, method, derivative, hess, hessp, bounds, constraints, tol, callback,
                              options)
            result.nfev += derivative.calls
            return result
    x0 = _nm.atleast_1d(_nm.asarray(x0))
    if x0.ndim != 1:
        raise ValueError("'x0' must only have one dimension.")
    x0 = x0.astype(float) if x0.dtype.kind != "c" else x0
    for what, given in (("use gradient information (jac)", key in ("nelder-mead", "powell", "cobyla", "cobyqa") and bool(jac)),
                        ("use Hessian information (hess)",
                         key not in ("newton-cg", "trust-constr", *_REGION) and hess is not None),
                        ("use Hessian-vector product information (hessp)",
                         key not in ("newton-cg", "trust-constr", "trust-ncg", "trust-krylov") and hessp is not None)):
        if given:
            _warnings.warn(f"Method {name} does not {what}.", RuntimeWarning, stacklevel=2)
    if constraints and key not in ("slsqp", "trust-constr", "cobyla", "cobyqa"):
        _warnings.warn(f"Method {name} cannot handle constraints.", RuntimeWarning, stacklevel=2)
    if bounds is not None and key in ("bfgs", "cg", "newton-cg", *_REGION):
        _warnings.warn(f"Method {name} cannot handle bounds.", RuntimeWarning, stacklevel=2)
    if jac is True:
        memo = _Memo(fun)
        fun, jac = memo.value, memo.derivative
    if isinstance(hess, str) and hess == "cs" and key in ("newton-cg", "trust-constr", "trust-ncg", "trust-krylov"):
        if not callable(jac):
            raise ValueError("The complex step of the Hessian needs the gradient as a function.")
        product = _ProductByStep(jac)
        result = minimize(fun, x0, args, method, jac, None, product, bounds, constraints, tol, callback, options)
        result.njev += product.calls
        return result
    if key in ("cobyla", "cobyqa"):
        from ._derivative_free import cobyla, cobyqa

        options = dict(options or {})
        if options.get("return_all"):
            _warnings.warn(f"Method {name} does not support the return_all option.", RuntimeWarning, stacklevel=2)
        if tol is not None:
            options.setdefault("tol" if key == "cobyla" else "final_tr_radius", tol)
        solve = cobyla if key == "cobyla" else cobyqa
        return solve(fun, x0, args, bounds, constraints, callback, options)
    if key == "tnc":
        from ._tnc import tnc

        options = dict(options or {})
        if options.pop("return_all", False):
            _warnings.warn(f"Method {name} does not support the return_all option.", RuntimeWarning, stacklevel=2)
        if tol is not None:
            for one in ("xtol", "ftol", "gtol"):
                options.setdefault(one, tol)
        limits = _limits(bounds, x0.size)
        if limits and all(a == b for a, b in zip(*limits, strict=True)):
            return _all_fixed(_with(fun, args), limits[0])
        return tnc(fun, x0, args, jac, bounds, callback, options)
    if key == "trust-constr":
        from ._trust_constr import trust_constr

        options = dict(options or {})
        if tol is not None:
            for name in ("xtol", "gtol", "barrier_tol"):
                options.setdefault(name, tol)
        return trust_constr(_with(fun, args), x0, jac, hess, hessp, args, bounds, constraints, callback, options)
    f, limits = _with(fun, args), _limits(bounds, x0.size)
    options = dict(options or {})
    disp, all_points = options.pop("disp", False), options.pop("return_all", False)
    fixed = [i for i, (a, b) in enumerate(zip(*limits, strict=True)) if a == b] if limits else []
    cons = _constraint_functions(constraints, x0) if key == "slsqp" and constraints else []
    if key in ("l-bfgs-b", "slsqp") and fixed and len(fixed) == x0.size:
        return _all_fixed(f, limits[0], cons)
    points = [x0.copy()]
    stop = None if callback is None else _Stop(callback)
    call = stop
    if all_points:
        def call(x, value):
            points.append(x.copy())
            return stop(x, value) if stop else False

    if key in ("nelder-mead", "powell"):
        tol = 1e-4 if tol is None else tol
        if limits and any(not a <= x <= b for x, a, b in zip(x0.tolist(), *limits, strict=True)):
            _warnings.warn("Initial guess is not within the specified bounds", OptimizeWarning, stacklevel=2)
    if key in _REGION:
        d = _trust_region(key, f, x0, _with(jac, args) if callable(jac) else None, hess, hessp, args, call, tol,
                          options)
    elif key == "powell":
        maxiter, maxfev = options.pop("maxiter", None), options.pop("maxfev", None)
        # What is not given is limited too, unless the other limit is finite.
        maxiter, maxfev = (1000 * x0.size if a is None and b in (None, _math.inf) else a
                           for a, b in ((maxiter, maxfev), (maxfev, maxiter)))
        direc = options.pop("direc", None)
        if direc is not None:
            direc = _nm.asarray(direc, dtype=float)
            if int(_nm.linalg.matrix_rank(direc)) != direc.shape[0]:
                _warnings.warn("direc input is not full rank, some parameters may not be optimized", OptimizeWarning,
                               stacklevel=2)
        arguments = [options.pop("xtol", tol), options.pop("ftol", tol), _limit(maxiter), _limit(maxfev), direc]
        _unknown(options)
        d = _optimize.powell(f, x0, limits, call, *arguments)
        del d["njev"]
    elif key == "nelder-mead":
        arguments = [options.pop("xatol", tol), options.pop("fatol", tol), _limit(options.pop("maxiter", None)),
                     _limit(options.pop("maxfev", None)), options.pop("adaptive", False),
                     options.pop("initial_simplex", None)]
        _unknown(options)
        d = _optimize.nelder_mead(f, x0, limits, call, *arguments)
        del d["njev"]
    else:
        eps, rel_step = options.pop("eps", _STEP), options.pop("finite_diff_rel_step", None)
        options.pop("workers", None)
        exact = _with(jac, args) if callable(jac) else None
        steps = _steps(jac, rel_step=rel_step) if isinstance(jac, str) else _steps("2-point", eps, rel_step)
        gtol = 1e-5 if tol is None else tol
        if key == "slsqp":
            arguments = [options.pop("ftol", 1e-6 if tol is None else tol), max(int(options.pop("maxiter", 100)), 0)]
            options.pop("iprint", None)
            _unknown(options)
            d = _slsqp(f, x0, exact, steps, cons, limits, call, *arguments, disp)
        elif key == "newton-cg":
            if not jac:
                raise ValueError("Jacobian is required for Newton-CG method")
            maxiter = _limit(options.pop("maxiter", None))
            arguments = [options.pop("xtol", gtol), None if maxiter is None else max(maxiter, 0),
                         options.pop("c1", 1e-4), options.pop("c2", 0.9)]
            _unknown(options)
            d = _optimize.newton_cg(f, x0, exact, steps, _hessian(hess, hessp, args), eps, call, *arguments)
            d = {"jac": None} | d
        elif key == "l-bfgs-b":
            gtol = options.pop("gtol", gtol)
            arguments = [options.pop("maxcor", 10), options.pop("ftol", 2.220446049250313e-09 if tol is None else tol),
                         gtol, _limit(options.pop("maxfun", 15000)), _limit(options.pop("maxiter", 15000)),
                         options.pop("maxls", 20)]
            _unknown(options)
            d = _optimize.lbfgsb(f, x0, exact, steps, limits, call, *arguments)
            d["hess_inv"] = LbfgsInvHessProduct(*d.pop("corrections"))
            if fixed and not exact:
                d["jac"][fixed] = _math.nan  # there is no room for a difference
        else:
            arguments = [options.pop("gtol", gtol), float(options.pop("norm", _math.inf)), _limit(options.pop("maxiter", None)),
                         options.pop("c1", 1e-4), options.pop("c2", 0.4 if key == "cg" else 0.9)]
            arguments += [options.pop("xrtol", 0.0), options.pop("hess_inv0", None)] if key == "bfgs" else [0.0, None]
            _unknown(options)
            d = _optimize.quasi_newton(key, f, x0, exact, steps, call, *arguments)
    how = d.pop("status")
    if stop and stop.stopped:
        status, message = 99, "`callback` raised `StopIteration`."
    elif key == "slsqp":
        status, message = how, _SLSQP_MESSAGES[how]
    elif key in _REGION:
        status = _CODES[key].get(how, 0)
        message = _REGION_MESSAGES[status]
    else:
        status = _CODES[key].get(how, 0)
        message = (_LBFGSB_MESSAGES if key == "l-bfgs-b" else _MESSAGES)[how]
        if key == "newton-cg" and how in ("maxiter", "precision", "not convex"):
            message = "Warning: " + message
    result = OptimizeResult(d, message=message, success=status == 0, status=status)
    if all_points:
        result.allvecs = points
    if disp and key != "slsqp":
        warning = {"nelder-mead": RuntimeWarning, "powell": RuntimeWarning, "l-bfgs-b": None}.get(key, OptimizeWarning)
        warning = RuntimeWarning if key in _REGION else warning
        _say(message, None if result.success else warning)
    return result


class LbfgsInvHessProduct:
    """The approximate inverse of the Hessian of ``L-BFGS-B``, from its last steps ``sk`` and the changes ``yk`` of the
    gradient over them. ``h @ x`` and ``h(x)`` multiply with it, ``h.todense()`` gives the matrix.
    """

    def __init__(self, sk, yk):
        self.sk, self.yk = _nm.asarray(sk, dtype=float), _nm.asarray(yk, dtype=float)
        if self.sk.shape != self.yk.shape or self.sk.ndim != 2:
            raise ValueError("sk and yk must have matching shape, (n_corrs, n)")
        self.n_corrs, n = self.sk.shape
        self.shape, self.dtype = (n, n), self.sk.dtype
        self.rho = 1 / (self.sk * self.yk).sum(axis=1)

    def __matmul__(self, x):
        x = _nm.asarray(x, dtype=float)
        if x.ndim not in (1, 2) or x.shape[0] != self.shape[0]:
            raise ValueError(f"cannot multiply shapes {self.shape} and {x.shape}")
        q = x.reshape(x.shape[0], -1)
        pairs = list(zip(self.sk, self.yk, self.rho.tolist(), strict=True))
        alphas = []
        for s, y, rho in reversed(pairs):
            alphas.append(rho * (s @ q))
            q = q - y[:, None] * alphas[-1]
        for (s, y, rho), alpha in zip(pairs, reversed(alphas), strict=True):
            q = q + s[:, None] * (alpha - rho * (y @ q))
        return q.reshape(x.shape)

    __call__ = __mul__ = dot = matvec = matmat = __matmul__

    def todense(self):
        return self @ _nm.eye(self.shape[0])

    def __repr__(self):
        return f"<{self.shape[0]}x{self.shape[1]} LbfgsInvHessProduct with dtype=float64>"


def _limit(n):
    """A greatest number of steps, which may be a float, or ``None`` for no limit."""
    return None if n is None or n == _math.inf else int(n)


def approx_fprime(xk, f, epsilon=_STEP, *args):
    """The gradient of ``f`` at ``xk`` by forward differences, or the Jacobian if ``f`` gives an array."""
    x = _nm.atleast_1d(_nm.asarray(xk, dtype=float))
    jac = _optimize.approx_derivative(_with(f, args), x, _steps("2-point", epsilon), None)
    return jac[0] if jac.shape[0] == 1 else jac


def check_grad(func, grad, x0, *args, epsilon=_STEP, direction="all", rng=None):
    """The norm of the difference between ``grad`` and finite differences of ``func`` at ``x0``.

    With ``direction='random'``, only the slope in one random direction is compared, which is faster.
    """
    x0 = _nm.asarray(x0)
    if direction not in ("all", "random"):
        raise ValueError(f"{direction} is not a valid string for ``direction`` argument")
    exact = _nm.asarray(grad(x0, *args))
    if direction == "random":
        if exact.ndim > 1:
            raise ValueError("'random' can only be used with scalar valued func")
        v = _nm.asarray(default_rng(rng).standard_normal(x0.shape))
        slope = approx_fprime([0.0], lambda t: func(x0 + t[0] * v, *args), epsilon)
        return abs(float((exact * v).sum()) - float(slope[0]))
    return float(_nm.sqrt(((exact - approx_fprime(x0, func, epsilon, *args)) ** 2).sum()))


def rosen(x):
    """The Rosenbrock function, a valley with its minimum of 0 at ones."""
    x = _nm.asarray(x)
    return (100.0 * (x[1:] - x[:-1] ** 2.0) ** 2.0 + (1 - x[:-1]) ** 2.0).sum(axis=0)


def rosen_der(x):
    """The gradient of ``rosen``."""
    x = _nm.asarray(x)
    d = _nm.zeros_like(x, dtype=float)
    d[1:] = 200 * (x[1:] - x[:-1] ** 2)
    d[:-1] += -400 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2 * (1 - x[:-1])
    return d


# Systems of equations

def _shape_error(e):
    """The ``TypeError`` that SciPy raises for results of the wrong shape, else ``e`` itself."""
    wrong = ("Improper input", "The Jacobian has the wrong shape", "The function gives")
    changed = "different sizes" in str(e)
    return TypeError(str(e)) if str(e).startswith(wrong) and not changed else e


def _hybrid(func, x0, args=(), jac=None, col_deriv=False, xtol=1.49012e-8, maxfev=0, band=None, eps=None, factor=100,
            diag=None, **unknown):
    _unknown(unknown)
    if band is not None:
        raise NotImplementedError("band= is not implemented")
    x0 = _nm.asarray(x0, dtype=float).ravel()
    n = x0.size
    if jac is not None:
        jac = _with(jac, args)
        jac = (lambda x, jac=jac: _nm.asarray(jac(x)).T) if col_deriv else jac
    try:
        d = _optimize.hybrid(_with(func, args), x0, jac, xtol, _index(maxfev) or None, _EPS if eps is None else eps,
                             factor, None if diag is None else _floats(diag, n, "diag"))
    except ValueError as e:
        raise _shape_error(e) from None
    limit = maxfev or (200 if jac is None else 100) * (n + 1)
    message = {
        1: "The solution converged.",
        2: f"The number of calls to function has reached maxfev = {limit}.",
        3: f"xtol={xtol:f} is too small, no further improvement in the approximate\n solution is possible.",
        4: "The iteration is not making good progress, as measured by the \n improvement from the last five Jacobian "
           "evaluations.",
        5: "The iteration is not making good progress, as measured by the \n improvement from the last ten iterations.",
    }[d["status"]]
    return OptimizeResult(d, success=d["status"] == 1, method="hybr", message=message)


def fsolve(func, x0, args=(), fprime=None, full_output=False, col_deriv=False, xtol=1.49012e-8, maxfev=0, band=None,
           epsfcn=None, factor=100, diag=None):
    """A root of ``n`` functions of ``n`` variables near ``x0``, by Powell's hybrid method.

    With ``full_output``, ``(x, info, status, message)``; status 1 is success. Else warns if there is no convergence.
    """
    r = _hybrid(func, x0, _tuple(args), fprime, col_deriv, xtol, maxfev, band, epsfcn, factor, diag)
    if full_output:
        info = {k: r[k] for k in ("nfev", "njev", "fjac", "r", "qtf") if k in r}
        return r.x, info | {"fvec": r.fun}, r.status, r.message
    if r.status != 1:
        _warnings.warn(r.message, RuntimeWarning, stacklevel=2)
    return r.x


def root(fun, x0, args=(), method="hybr", jac=None, tol=None, callback=None, options=None):
    """A root of a system of equations, as ``OptimizeResult``.

    ``method`` is ``'hybr'`` (Powell's hybrid method), ``'lm'`` (Levenberg-Marquardt, also for more equations than
    variables), ``'broyden1'``, ``'broyden2'``, ``'anderson'``, ``'linearmixing'``, ``'diagbroyden'``,
    ``'excitingmixing'``, ``'krylov'`` or ``'df-sane'``. ``jac`` is the Jacobian, or ``True`` if ``fun`` gives
    ``(values, jacobian)``; only ``'hybr'`` and ``'lm'`` use it.
    """
    args, name, options = _tuple(args), method.lower(), dict(options or {})
    large = ("broyden1", "broyden2", "anderson", "linearmixing", "diagbroyden", "excitingmixing", "krylov")
    if tol is not None:
        if name in large:
            options.setdefault("xtol", tol)
            for one in ("xatol", "ftol", "fatol"):
                options.setdefault(one, _math.inf)
        else:
            options.setdefault("ftol" if name == "df-sane" else "xtol", tol)
    if name in large or name == "df-sane":
        from ._nonlin import _df_sane, _root_nonlin

        if jac is not None:
            _warnings.warn(f"Method {method} does not use the jacobian (jac).", RuntimeWarning, stacklevel=2)
        calls = [0]

        def counted(*values):
            calls[0] += 1
            return fun(*values)

        if name == "df-sane":
            result = _df_sane(counted, x0, args, callback, **options)
        else:
            result = _root_nonlin(name, counted, x0, args, jac, callback, **options)
        result.nfev = calls[0]
        return result
    if name not in ("hybr", "lm"):
        raise ValueError(f"Unknown solver {method}")
    if callback is not None:
        _warnings.warn(f"Method {method} does not accept callback.", RuntimeWarning, stacklevel=2)
    if not callable(jac):
        if jac:
            memo = _Memo(fun)
            fun, jac = memo.value, memo.derivative
        else:
            jac = None
    if name == "hybr":
        return _hybrid(fun, x0, args, jac, **options)
    known = {"col_deriv": "col_deriv", "xtol": "xtol", "ftol": "ftol", "gtol": "gtol", "maxiter": "maxfev",
             "eps": "epsfcn", "factor": "factor", "diag": "diag"}
    _unknown([k for k in options if k not in known])
    x, cov_x, info, message, status = leastsq(fun, x0, args, jac, full_output=True,
                                              **{known[k]: v for k, v in options.items() if k in known})
    return OptimizeResult(x=x, message=message, status=status, success=status in (1, 2, 3, 4), cov_x=cov_x,
                          method="lm", fun=info.pop("fvec"), **info)


# Least squares

def leastsq(func, x0, args=(), Dfun=None, full_output=False, col_deriv=False, ftol=1.49012e-8, xtol=1.49012e-8,
            gtol=0.0, maxfev=0, epsfcn=None, factor=100, diag=None):
    """``(x, status)``: the minimum of the sum of the squares of ``func(x)`` by Levenberg-Marquardt.

    With ``full_output``, ``(x, cov_x, info, message, status)``. Statuses 1 to 4 are success.
    """
    args = _tuple(args)
    x0 = _nm.asarray(x0, dtype=float).ravel()
    jac = None if Dfun is None else _with(Dfun, args)
    if jac and col_deriv:
        jac = (lambda x, jac=jac: _nm.asarray(jac(x)).T)
    try:
        d = _optimize.levenberg(_with(func, args), x0, jac, ftol, xtol, gtol, _index(maxfev) or None,
                                _EPS if epsfcn is None else epsfcn, factor,
                                None if diag is None else _floats(diag, x0.size, "diag"))
    except ValueError as e:
        raise _shape_error(e) from None
    x, cov_x, status = d.pop("x"), d.pop("cov_x"), d.pop("info")
    limit = maxfev or (200 if jac is None else 100) * (x0.size + 1)
    decrease = f"Both actual and predicted relative reductions in the sum of squares\n  are at most {ftol:f}"
    step = f"he relative error between two consecutive iterates is at most {xtol:f}"
    message = {
        1: decrease,
        2: "T" + step,
        3: f"{decrease} and t{step}",
        4: f"The cosine of the angle between func(x) and any column of the\n  Jacobian is at most {gtol:f} in absolute "
           "value",
        5: f"Number of calls to function has reached maxfev = {limit}.",
        6: f"ftol={ftol:f} is too small, no further reduction in the sum of squares\n  is possible.",
        7: f"xtol={xtol:f} is too small, no further improvement in the approximate\n  solution is possible.",
        8: f"gtol={gtol:f} is too small, func(x) is orthogonal to the columns of\n  the Jacobian to machine precision.",
    }[status]
    if full_output:
        return x, cov_x if status <= 4 else None, d, message, status
    if status > 4:
        _warnings.warn(message, RuntimeWarning, stacklevel=2)
    return x, status


_LSQ_MESSAGES = {
    -2: "Terminated because `callback` function raised `StopIteration`.",
    0: "The maximum number of function evaluations is exceeded.",
    1: "`gtol` termination condition is satisfied.",
    2: "`ftol` termination condition is satisfied.",
    3: "`xtol` termination condition is satisfied.",
    4: "Both `ftol` and `xtol` termination conditions are satisfied.",
}


def _pair_limits(bounds, n):
    """The bounds of ``least_squares``: ``(low, high)``, each a number or an array."""
    if isinstance(bounds, Bounds):
        bounds = (bounds.lb, bounds.ub)
    if len(bounds) != 2:
        raise ValueError("`bounds` must contain 2 elements.")
    return tuple(_floats(b, n, "Bounds") for b in bounds)


def _finite_limits(limits):
    return any(b not in (-_math.inf, _math.inf) for side in limits for b in side)


def _finite(x):
    x = _nm.asarray(x, dtype=float)
    if not _nm.isfinite(x).all():
        raise ValueError("array must not contain infs or NaNs")
    return x


def nnls(A, b, *, maxiter=None):
    """``(x, rnorm)``: the ``x`` without negative elements that minimizes the norm of ``A @ x - b``, and that norm.

    ``maxiter`` is the greatest number of iterations, by default 3 for each column.
    """
    A, b = _finite(A), _finite(b)
    if A.ndim != 2:
        raise ValueError(f"Expected a 2D array, but the shape of A is {A.shape}")
    if b.ndim > 2 or b.ndim == 2 and b.shape[1] != 1:
        raise ValueError("Expected a 1D array,(or 2D with one column), but the, "
                         f"shape of b is {b.shape}")
    b = b.ravel()
    if A.shape[0] != b.size:
        raise ValueError("Incompatible dimensions. The first dimension of "
                         f"A is {A.shape[0]}, while the shape of b is {b.shape}")
    return _optimize.nnls(A, b, None if maxiter is None else _index(maxiter))


_LINEAR_MESSAGES = {
    -1: "The algorithm was not able to make progress on the last iteration.",
    0: "The maximum number of iterations is exceeded.",
    1: "The first-order optimality measure is less than `tol`.",
    2: "The relative change of the cost function is less than `tol`.",
    3: "The unconstrained solution is optimal.",
}


def lsq_linear(A, b, bounds=(-_math.inf, _math.inf), method="trf", tol=1e-10, lsq_solver=None, lsmr_tol=None,
               max_iter=None, verbose=0, *, lsmr_maxiter=None):
    """The minimum of half the square of the norm of ``A @ x - b`` inside ``bounds``, as ``OptimizeResult``.

    ``method`` is ``'trf'``, which takes steps inside the bounds, or ``'bvls'``, which finds the variables at their
    bounds one by one and is exact, but slow for many variables. ``lsq_solver`` is ``'exact'``, by factorizations, for
    a dense ``A``, or ``'lsmr'``, the default for a sparse matrix or ``LinearOperator``; ``lsmr_tol``, a number or
    ``'auto'``, and ``lsmr_maxiter`` are for it. ``unbounded_sol`` is what ``numpy.linalg.lstsq`` or ``lsmr`` gives.
    """
    if method not in ("trf", "bvls"):
        raise ValueError("`method` must be 'trf' or 'bvls'")
    if lsq_solver not in (None, "exact", "lsmr"):
        raise ValueError("`solver` must be None, 'exact' or 'lsmr'.")
    if verbose not in (0, 1, 2):
        raise ValueError("`verbose` must be in [0, 1, 2].")
    if _issparse(A):
        A = _csr_array(A)
    elif hasattr(A, "matvec"):
        A = _aslinearoperator(A)
    else:
        A = _nm.atleast_2d(_nm.asarray(A, dtype=float))
    dense = isinstance(A, _nm.Array)
    if method == "bvls" and lsq_solver == "lsmr":
        raise ValueError("method='bvls' can't be used with lsq_solver='lsmr'")
    if method == "bvls" and not dense:
        raise ValueError("method='bvls' can't be used with `A` being sparse or LinearOperator.")
    if lsq_solver == "exact" and not dense:
        raise ValueError("`exact` solver can't be used when `A` is sparse or LinearOperator.")
    lsq_solver = lsq_solver or ("exact" if dense else "lsmr")
    if len(A.shape) != 2:
        raise ValueError("`A` must have at most 2 dimensions.")
    if max_iter is not None and max_iter <= 0:
        raise ValueError("`max_iter` must be None or positive integer.")
    b = _nm.atleast_1d(_nm.asarray(b, dtype=float))
    if b.ndim != 1:
        raise ValueError("`b` must have at most 1 dimension.")
    if b.size != A.shape[0]:
        raise ValueError("Inconsistent shapes between `A` and `b`.")
    if lsmr_maxiter is not None and lsmr_maxiter < 1:
        raise ValueError("`lsmr_maxiter` must be None or positive integer.")
    if not (isinstance(lsmr_tol, float) and lsmr_tol > 0 or lsmr_tol in ("auto", None)):
        raise ValueError("`lsmr_tol` must be None, 'auto', or positive float.")
    low, high = _pair_limits(bounds, A.shape[1])
    lsmr = None
    if lsq_solver == "lsmr":
        A = _native(_aslinearoperator(A))
        lsmr = (None if lsmr_tol == "auto" else lsmr_tol), lsmr_tol == "auto", lsmr_maxiter
    result = OptimizeResult(_optimize.lsq_linear(A, b, low, high, method == "bvls", tol, max_iter, lsmr))
    initial_cost = result.pop("initial_cost")
    result.message, result.success = _LINEAR_MESSAGES[result.status], result.status > 0
    if verbose:
        print(result.message)
        if result.status == 3:
            print(f"Final cost {result.cost:.4e}, first-order optimality {result.optimality:.2e}")
        else:
            print(f"Number of iterations {result.nit}, initial cost {initial_cost:.4e}, final cost {result.cost:.4e}, "
                  f"first-order optimality {result.optimality:.2e}.")
    return result


def least_squares(fun, x0, jac="2-point", bounds=(-_math.inf, _math.inf), method="trf", ftol=1e-8, xtol=1e-8,
                  gtol=1e-8, x_scale=None, loss="linear", f_scale=1.0, diff_step=None, tr_solver=None, tr_options=None,
                  jac_sparsity=None, max_nfev=None, verbose=0, args=(), kwargs=None, callback=None, workers=None):
    """The minimum of half the sum of ``loss(fun(x)**2)``, as ``OptimizeResult``.

    ``method`` is ``'trf'``, which knows ``bounds`` and robust losses (``'soft_l1'``, ``'huber'``, ``'cauchy'``,
    ``'arctan'`` or a function), ``'dogbox'``, which knows them too and is often better for few variables with
    bounds, or ``'lm'``, which is fast for small problems without either. ``jac`` is the Jacobian,
    ``'2-point'`` or ``'3-point'``. ``x_scale`` holds the scales of the variables, or is ``'jac'``.

    For large problems with few entries that are not zero, ``jac`` gives a sparse matrix or a ``LinearOperator``, or
    ``jac_sparsity`` says where those of the differences are. The steps are then found by ``lsmr``
    (``tr_solver='lsmr'``), which takes ``tr_options``: its own and ``'regularize'``.
    """
    if method not in ("trf", "dogbox", "lm"):
        raise ValueError("`method` must be 'trf', 'dogbox' or 'lm'.")
    if tr_solver not in (None, "exact", "lsmr"):
        raise ValueError("`tr_solver` must be None, 'exact' or 'lsmr'.")
    if not callable(loss) and loss not in ("linear", "soft_l1", "huber", "cauchy", "arctan"):
        raise ValueError("`loss` must be one of 'linear', 'soft_l1', 'huber', 'cauchy' and 'arctan', or a callable.")
    if method == "lm" and loss != "linear":
        raise ValueError("method='lm' supports only 'linear' loss function.")
    if max_nfev is not None and max_nfev <= 0:
        raise ValueError("`max_nfev` must be None or positive integer.")
    x0 = _nm.atleast_1d(_nm.asarray(x0))
    if x0.dtype.kind == "c":
        raise ValueError("`x0` must be real.")
    if x0.ndim > 1:
        raise ValueError("`x0` must have at most 1 dimension.")
    x0 = x0.astype(float)
    n = x0.size
    limits = _pair_limits(bounds, n)
    if method == "lm" and _finite_limits(limits):
        raise ValueError("Method 'lm' doesn't support bounds.")
    ftol, xtol, gtol = (0.0 if t is None else t for t in (ftol, xtol, gtol))
    if method == "lm" and min(ftol, xtol, gtol) < _EPS:
        raise ValueError(f"All tolerances must be higher than machine epsilon ({_EPS:.2e}) for method 'lm'.")
    if max(ftol, xtol, gtol) < _EPS:
        raise ValueError(f"At least one of the tolerances must be higher than machine epsilon ({_EPS:.2e}).")
    jac_scale = isinstance(x_scale, str)
    if jac_scale and x_scale != "jac":
        raise ValueError("`x_scale` must be 'jac' or array_like with positive numbers.")
    if x_scale is not None and not jac_scale:
        x_scale = _floats(x_scale, n, "`x_scale`")
        if not all(0 < s < _math.inf for s in x_scale):
            raise ValueError("`x_scale` must be 'jac' or array_like with positive numbers.")
    args, kwargs = _tuple(args), kwargs or {}

    def f(x):
        r = _nm.atleast_1d(fun(x, *args, **kwargs))
        if r.ndim > 1:
            raise ValueError(f"`fun` must return at most 1-d array_like. f0.shape: {r.shape}")
        return r

    tr_options = dict(tr_options or {})
    operator = []  # the last one that ``jac`` gave

    def derivative(x):
        j = jac(x, *args, **kwargs)
        if not (_issparse(j) or hasattr(j, "matvec")):
            return _nm.atleast_2d(j)
        if method == "lm":
            raise ValueError("method='lm' works only with dense Jacobian matrices.")
        if tr_solver != "exact":
            _lsmr_options(tr_options)
        if _issparse(j):
            return _compressed(_csr_array(j, dtype=float))
        operator[:] = [_aslinearoperator(j)]
        return operator[0]

    complex_step = isinstance(jac, str) and jac == "cs"
    if complex_step:
        jac = _ComplexStep(fun, diff_step)
        if jac_sparsity is not None:
            # ponytail: a call for each variable, where one for each group of columns would do.
            entries = _nm.asarray(_dense(jac_sparsity)) != 0
            step, jac = jac, lambda x, *a, **k: _csr_array(step(x, *a, **k) * entries)
    exact = derivative if callable(jac) else None
    steps = _steps("2-point" if exact else jac, rel_step=diff_step)
    structure = None
    if jac_sparsity is not None and not exact:
        if method == "lm":
            raise ValueError("method='lm' does not support `jac_sparsity`.")
        sparsity = jac_sparsity if _issparse(jac_sparsity) else _nm.atleast_2d(_nm.asarray(jac_sparsity))
        sparsity = _csr_array(sparsity, dtype=float, copy=True)
        sparsity.sum_duplicates()
        sparsity.eliminate_zeros()
        structure = _compressed(sparsity)
    if method == "lm":
        if callback is not None:
            _warnings.warn("Callback function specified, but not supported with `lm` method.", stacklevel=2)
        derivative = exact or (lambda x: _optimize.approx_derivative(f, x, steps, None))
        scale = None if jac_scale or x_scale is None else [1 / s for s in x_scale]
        d = _optimize.levenberg(f, x0, derivative, ftol, xtol, gtol, max_nfev or 100 * n, _EPS, 100.0, scale)
        jacobian, r = derivative(d["x"]), d["fvec"]
        grad = jacobian.T @ r
        d = {"x": d["x"], "cost": 0.5 * float(r @ r), "fun": r, "jac": jacobian, "grad": grad,
             "optimality": float(abs(grad).max()), "active_mask": _nm.zeros(n, dtype=int), "nfev": d["nfev"],
             "njev": d["njev"] if exact and not complex_step else None, "status": {1: 2, 2: 3, 3: 4, 4: 1}.get(d["info"], 0)}
    else:
        stop = None if callback is None else _Stop(callback, "cost")
        if method == "dogbox" and tr_solver == "lsmr" and "regularize" in tr_options:
            _warnings.warn("The keyword 'regularize' in `tr_options` is not relevant for 'dogbox' method.", stacklevel=2)
            del tr_options["regularize"]
        lsmr = _lsmr_options(tr_options, check=tr_solver == "lsmr" or structure is not None)
        d = _optimize.trf(f, x0, exact, steps, structure, limits, loss, f_scale, None if jac_scale else x_scale,
                          jac_scale, ftol, xtol, gtol, max_nfev, stop, tr_solver, lsmr, method == "dogbox")
        if isinstance(d["jac"], tuple):
            shape, indptr, indices, data = d["jac"]
            d["jac"] = _csr_array((data, indices, indptr), shape=shape)
        elif d["jac"] is None:
            d["jac"] = _weighed(operator[0], d.pop("weights"))
    result = OptimizeResult(d, message=_LSQ_MESSAGES[d["status"]], success=d["status"] > 0)
    if verbose:
        print(result.message)
        print(f"Function evaluations {result.nfev}, final cost {result.cost:.4e}, first-order optimality "
              f"{result.optimality:.2e}.")
    return result


def _compressed(a):
    """A CSR matrix as the core takes it."""
    return a.shape, (1, 1), a.indptr, a.indices, a.data


def _lsmr_options(options, check=True):
    """``tr_options`` for ``tr_solver='lsmr'``, in the order in which the core takes them."""
    names = {"damp": 0.0, "atol": 1e-6, "btol": 1e-6, "conlim": 1e8, "maxiter": None, "x0": None, "regularize": True}
    unknown = [name for name in options if name not in names and name != "show"]
    if check and unknown:
        raise TypeError(f"lsmr() got an unexpected keyword argument '{unknown[0]}'")
    if check and options.get("show"):
        raise NotImplementedError("tr_options={'show': True} is not implemented")
    names.update((name, options[name]) for name in names if name in options)
    if names["x0"] is not None:
        names["x0"] = _nm.asarray(names["x0"], dtype=float)
    return tuple(names.values())


def _weighed(a, weights):
    """``diag(weights) @ a`` for an operator ``a``."""
    if weights is None:
        return a
    return _LinearOperator(a.shape, matvec=lambda x: weights * a.matvec(x), matmat=lambda x: weights[:, None] * a.matmat(x),
                           rmatvec=lambda x: a.rmatvec(x.ravel() * weights), dtype=float)


def _first_guess(limits):
    """The middle of the bounds, or 1 from the only one, or 1."""
    def guess(low, high):
        if low > -_math.inf:
            return 0.5 * (low + high) if high < _math.inf else low + 1
        return high - 1 if high < _math.inf else 1.0

    return [guess(*pair) for pair in zip(*limits, strict=True)]


def curve_fit(f, xdata, ydata, p0=None, sigma=None, absolute_sigma=False, check_finite=None,
              bounds=(-_math.inf, _math.inf), method=None, jac=None, *, full_output=False, nan_policy=None, **kwargs):
    """``(popt, pcov)``: the parameters with which ``f(xdata, *parameters)`` fits ``ydata`` best, and their covariance.

    ``p0`` is the first guess, by default ones or the middle of the ``bounds``. ``sigma`` holds the standard
    deviations of ``ydata`` or their covariance matrix; unless ``absolute_sigma``, only their ratios count. ``method``
    is ``'lm'``, or ``'trf'`` if there are bounds. ``jac(xdata, *parameters)`` is the Jacobian. With ``full_output``,
    ``(popt, pcov, info, message, status)``.
    """
    if p0 is None:
        n = sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in
                _signature(f).parameters.values()) - 1
        if n < 1:
            raise ValueError("Unable to determine number of fit parameters.")
    else:
        p0 = _nm.atleast_1d(_nm.asarray(p0, dtype=float))
        n = p0.size
    limits = _pair_limits(bounds, n)
    p0 = _nm.asarray(_first_guess(limits)) if p0 is None else p0
    bounded = _finite_limits(limits)
    method = method or ("trf" if bounded else "lm")
    if method == "lm" and bounded:
        raise ValueError("Method 'lm' only works for unconstrained problems. Use 'trf' or 'dogbox' instead.")
    if nan_policy == "propagate":
        raise ValueError("`nan_policy='propagate'` is not supported by this function.")
    if nan_policy not in (None, "raise", "omit"):
        raise ValueError("nan_policy must be one of {None, 'raise', 'omit'}")
    check_finite = nan_policy is None if check_finite is None else check_finite
    ydata = _nm.asarray(ydata, dtype=float)
    if isinstance(xdata, list | tuple) or hasattr(xdata, "__array__"):
        xdata = _nm.asarray(xdata, dtype=float)
    arrays = [a for a in (xdata, ydata) if isinstance(a, _nm.Array)]
    if check_finite and not all(_nm.isfinite(a).all() for a in arrays):
        raise ValueError("array must not contain infs or NaNs")
    if ydata.size == 0:
        raise ValueError("`ydata` must not be empty!")
    sigma = None if sigma is None else _nm.asarray(sigma, dtype=float)
    if nan_policy and any(_nm.isnan(a).any() for a in arrays):
        if nan_policy == "raise":
            raise ValueError("The input contains nan values")
        good = ~_nm.isnan(ydata)
        if isinstance(xdata, _nm.Array):
            good &= ~_nm.isnan(xdata).reshape(-1, xdata.shape[-1]).any(axis=0)
            xdata = xdata[..., good]
        ydata = ydata[good]
        if sigma is not None and sigma.ndim:
            sigma = sigma[good] if sigma.ndim == 1 else sigma[good][:, good]
    m = ydata.size
    if sigma is None:
        def weigh(r):
            return r
    elif sigma.size == 1 or sigma.shape == (m,):
        weights = 1.0 / sigma.ravel()

        def weigh(r):
            return (r.T * weights).T
    elif sigma.shape == (m, m):
        try:
            factor = _la.cholesky(sigma, lower=True)
        except _la.LinAlgError as e:
            raise ValueError("`sigma` must be positive definite.") from e

        def weigh(r):
            return _la.solve_triangular(factor, r, lower=True)
    else:
        raise ValueError("`sigma` has incorrect shape.")

    def residuals(p):
        return weigh(_nm.asarray(f(xdata, *p.tolist())) - ydata)

    def dense(j):
        # The covariance takes the singular values of the Jacobian, so it has to be dense.
        if _issparse(j) or hasattr(j, "matvec"):
            raise ValueError("Sparse Jacobians and linear operators are not supported by this function.")
        return j

    exact = (lambda p: weigh(_nm.asarray(dense(jac(xdata, *p.tolist()))))) if callable(jac) else jac
    if "args" in kwargs:
        raise ValueError("'args' is not a supported keyword argument.")
    if method == "lm":
        if m != 1 and n > m:
            raise TypeError(f"The number of func parameters={n} must not exceed the number of data points={m}")
        popt, pcov, info, message, status = leastsq(residuals, p0, Dfun=exact, full_output=True, **kwargs)
        if status > 4:
            raise RuntimeError("Optimal parameters not found: " + message)
        cost, size = float((info["fvec"] ** 2).sum()), info["fvec"].size
    else:
        if "max_nfev" not in kwargs:
            kwargs["max_nfev"] = kwargs.pop("maxfev", None)
        r = least_squares(residuals, p0, jac=exact or "2-point", bounds=limits, method=method, **kwargs)
        if not r.success:
            raise RuntimeError("Optimal parameters not found: " + r.message)
        popt, message, status = r.x, r.message, r.status
        info, cost, size = {"nfev": r.nfev, "fvec": r.fun}, 2 * r.cost, r.fun.size
        # The pseudoinverse of J.T @ J, without the singular values that are 0 but for rounding.
        _, s, vh = _la.svd(dense(r.jac), full_matrices=False)
        big = s > _EPS * max(r.jac.shape) * s[0]
        vh = vh[big] / s[big][:, None]
        pcov = vh.T @ vh
    known = pcov is not None and not _nm.isnan(pcov).any()
    if known and not absolute_sigma:
        known = size > n
        if known:
            pcov = pcov * (cost / (size - n))
    if not known:
        pcov = _nm.full((n, n), _math.inf)
        _warnings.warn("Covariance of the parameters could not be estimated", OptimizeWarning, stacklevel=2)
    return (popt, pcov, info, message, status) if full_output else (popt, pcov)
