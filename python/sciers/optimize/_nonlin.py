"""Roots of large systems: ``scipy.optimize``'s Broyden family, ``newton_krylov`` and ``df-sane``."""

import difflib as _difflib
import math as _math
import warnings as _warnings

import numers as _nm

from .. import linalg as _la
from .._sciers import _optimize
from ..sparse import issparse as _issparse
from ..sparse import linalg as _sparse_linalg
from ._base import OptimizeResult

__all__ = ["BroydenFirst", "InverseJacobian", "KrylovJacobian", "NoConvergence", "anderson", "broyden1", "broyden2",
           "diagbroyden", "excitingmixing", "linearmixing", "newton_krylov"]


class NoConvergence(Exception):
    """A solver of a system did not converge. Its argument is the last point."""


class _Jacobian:
    """An approximation of a Jacobian, as ``nonlin_solve`` uses it: ``solve``, and ``setup`` and ``update`` at each
    point. The keywords give the methods of one."""

    def __init__(self, **kw):
        names = ["solve", "update", "matvec", "rmatvec", "rsolve", "matmat", "todense", "shape", "dtype", "setup"]
        for name, value in kw.items():
            if name not in names:
                raise ValueError(f"Unknown keyword argument {name}")
            if value is not None:
                setattr(self, name, value)

    def aspreconditioner(self):
        return InverseJacobian(self)

    def solve(self, v, /, tol=0):
        raise NotImplementedError

    def update(self, x, F, /):
        pass

    def setup(self, x, F, func, /):
        self.func, self.shape, self.dtype = func, (F.size, x.size), F.dtype
        if type(self).setup is _Jacobian.setup:
            self.update(x, F)


class InverseJacobian:
    """The inverse of a Jacobian approximation: its ``matvec`` is ``jacobian.solve``."""

    def __init__(self, jacobian):
        self.jacobian = jacobian
        self.matvec, self.update = jacobian.solve, jacobian.update
        if hasattr(jacobian, "setup"):
            self.setup = jacobian.setup
        if hasattr(jacobian, "rsolve"):
            self.rmatvec = jacobian.rsolve

    @property
    def shape(self):
        return self.jacobian.shape

    @property
    def dtype(self):
        return self.jacobian.dtype


class _Built(_Jacobian):
    """A Jacobian that the core builds from the steps."""

    def setup(self, x, F, func, /):
        self.func, self.shape, self.dtype = func, (F.size, x.size), F.dtype
        self._core.setup(x, F)

    def update(self, x, F, /):
        self._core.update(x, F)

    def solve(self, v, /, tol=0):
        return self._core.solve(v)

    def matvec(self, v):
        return self._core.product(v)


class _Transposable(_Built):
    def rsolve(self, v, tol=0):
        return self._core.solve(v, True)

    def rmatvec(self, v):
        return self._core.product(v, True)

    def todense(self):
        return self._core.to_dense()


class BroydenFirst(_Transposable):
    """Broyden's first ("good") approximation. ``alpha``: the first Jacobian is ``-1 / alpha``. ``reduction_method`` is
    ``'restart'``, ``'simple'`` or ``('svd', to_retain)``, once there are ``max_rank`` vectors."""

    _kind = "first"

    def __init__(self, alpha=None, reduction_method="restart", max_rank=None):
        name, *more = (reduction_method,) if isinstance(reduction_method, str) else reduction_method
        if max_rank is not None and _math.isinf(max_rank):
            max_rank = None
        self._core = _optimize.broyden(self._kind, alpha, name, more[0] if more else None,
                                       None if max_rank is None else int(max_rank))


class _BroydenSecond(BroydenFirst):
    _kind = "second"


class _Anderson(_Built):
    def __init__(self, alpha=None, w0=0.01, M=5):
        self._core = _optimize.broyden("anderson", alpha, w0=w0, m=int(M))


class _DiagBroyden(_Transposable):
    def __init__(self, alpha=None):
        self._core = _optimize.broyden("diagonal", alpha)


class _LinearMixing(_Transposable):
    def __init__(self, alpha=None):
        self._core = _optimize.broyden("linear", alpha)


class _ExcitingMixing(_Transposable):
    def __init__(self, alpha=None, alphamax=1.0):
        self._core = _optimize.broyden("exciting", alpha, alpha_max=alphamax)


_KRYLOV = ("lgmres", "gmres", "bicgstab", "cgs", "minres", "tfqmr")


class KrylovJacobian(_Jacobian):
    """The Jacobian by differences, inverted by a Krylov method of ``sciers.sparse.linalg``: ``method`` is ``'lgmres'``,
    ``'gmres'``, ``'bicgstab'``, ``'cgs'``, ``'minres'`` or ``'tfqmr'``, ``inner_M`` a preconditioner, and
    ``inner_m``, ``inner_rtol``, ``inner_atol`` go to the method."""

    def __init__(self, rdiff=None, method="lgmres", inner_maxiter=20, inner_M=None, outer_k=10, **kw):
        name = next((n for n in _KRYLOV if method == n or method is getattr(_sparse_linalg, n)), None)
        if name is None:
            raise NotImplementedError(f"KrylovJacobian(method={method!r}) is not implemented; there are {_KRYLOV}")
        self.preconditioner = inner_M
        given = {"inner_m": 30, "rtol": None, "atol": 0.0, "restart": None}
        valid = {"rtol", "x0", "M", "maxiter", "callback",
                 *{"lgmres": ("atol", "inner_m", "outer_k", "outer_v", "store_outer_Av", "prepend_outer_v"),
                   "gmres": ("atol", "restart", "callback_type"),
                   "minres": ("shift", "check", "show")}.get(name, ("atol",))}
        for key, value in kw.items():
            if not key.startswith("inner_"):
                raise ValueError(f"Unknown parameter {key}")
            inner = key[6:]
            if inner not in valid:
                close = _difflib.get_close_matches(inner, valid, n=1)
                _warnings.warn(f"Option '{key}' is invalid for the inner method: {method}. It will be ignored."
                               "Please check inner method documentation for valid options."
                               + (f" Did you mean '{close[0]}'?" if close else ""), UserWarning, stacklevel=3)
                continue
            if inner not in given:
                raise NotImplementedError(f"KrylovJacobian(inner_{inner}=) is not implemented")
            given[inner] = value
        self._core = _optimize.krylov(rdiff, name, int(given["restart"] or inner_maxiter), int(given["inner_m"]),
                                      int(outer_k), given["rtol"], float(given["atol"]))

    def setup(self, x, F, func, /):
        self.func, self.shape, self.dtype = func, (F.size, x.size), F.dtype
        self._core.setup(x, F)
        if hasattr(self.preconditioner, "setup"):
            self.preconditioner.setup(x, F, func)

    def update(self, x, F, /):
        self._core.update(x, F)
        if hasattr(self.preconditioner, "update"):
            self.preconditioner.update(x, F)

    def matvec(self, v):
        return self._core.product(v, False, self.func)

    def solve(self, v, /, tol=0):
        return self._core.solve(v, False, tol, self.func, self.preconditioner)


_NAMED = {"broyden1": BroydenFirst, "broyden2": _BroydenSecond, "anderson": _Anderson, "diagbroyden": _DiagBroyden,
          "linearmixing": _LinearMixing, "excitingmixing": _ExcitingMixing, "krylov": KrylovJacobian}


def _asjacobian(J):
    """``J`` as a ``_Jacobian``: one, a class of them, its name, a matrix, or a function that gives the matrix at a
    point."""
    if isinstance(J, _Jacobian):
        return J
    if isinstance(J, type) and issubclass(J, _Jacobian):
        return J()
    if isinstance(J, str):
        return _NAMED[J]()

    def solve(m, v):
        if _issparse(m):
            return _sparse_linalg.spsolve(m, v)
        return _la.solve(m, v)

    if hasattr(J, "ndim") and not hasattr(J, "solve"):
        matrix = J
        if not _issparse(J):
            if J.ndim > 2:
                raise ValueError("array must have rank <= 2")
            matrix = _nm.atleast_2d(_nm.asarray(J))
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"{'matrix' if _issparse(J) else 'array'} must be square")
        return _Jacobian(matvec=lambda v: matrix @ v, rmatvec=lambda v: matrix.conj().T @ v,
                         solve=lambda v, tol=0: solve(matrix, v),
                         rsolve=lambda v, tol=0: solve(matrix.conj().T, v), dtype=matrix.dtype, shape=matrix.shape)
    if hasattr(J, "shape") and hasattr(J, "dtype") and hasattr(J, "solve"):
        rest = {n: getattr(J, n, None) for n in ("matvec", "rmatvec", "rsolve", "update", "setup")}
        return _Jacobian(solve=J.solve, dtype=J.dtype, shape=J.shape, **rest)
    if callable(J):
        class Given(_Jacobian):
            def update(self, x, F):
                self.x = x

            def _matrix(self):
                m = J(self.x)
                return m if _issparse(m) else _nm.atleast_2d(_nm.asarray(m))

            def solve(self, v, tol=0):
                return solve(self._matrix(), v)

            def matvec(self, v):
                return self._matrix() @ v

            def rsolve(self, v, tol=0):
                return solve(self._matrix().conj().T, v)

            def rmatvec(self, v):
                return self._matrix().conj().T @ v

        return Given()
    raise TypeError("Cannot convert object to a Jacobian")


def _inexact(x):
    x = _nm.asarray(x)
    return x if x.dtype.kind in "fc" else x.astype(float)


def _maxnorm(x):
    return _nm.absolute(x).max()


def _nonlin_solve(F, x0, jacobian="krylov", iter=None, verbose=False, maxiter=None, f_tol=None, f_rtol=None,
                  x_tol=None, x_rtol=None, tol_norm=None, line_search="armijo", callback=None, full_output=False,
                  raise_exception=True):
    """A root of ``F`` near ``x0`` by an inexact Newton method with this approximation of the Jacobian."""
    x0 = _inexact(x0)

    def func(z):
        return _inexact(F(z.reshape(x0.shape))).ravel()

    if line_search is True:
        line_search = "armijo"
    elif line_search is False:
        line_search = None
    if line_search not in (None, "armijo", "wolfe"):
        raise ValueError("Invalid line search")
    jacobian = _asjacobian(jacobian)
    count = [0]

    def step(x, f, s):
        if callback:
            callback(x, f)
        if verbose:
            print(f"{count[0]}:  |F(x)| = {float((tol_norm or _maxnorm)(f)):g}; step {s:g}", flush=True)
        count[0] += 1

    x, f, nit, status = _optimize.nonlin_solve(
        func, x0.ravel(), jacobian, None if iter is None else int(iter), None if maxiter is None else int(maxiter),
        tuple(None if t is None else float(t) for t in (f_tol, f_rtol, x_tol, x_rtol)), tol_norm, line_search, step)
    x = x.reshape(x0.shape)
    if status == "maxiter" and raise_exception:
        raise NoConvergence(x)
    if not full_output:
        return x
    status = 1 if status == "converged" else 2
    message = {1: "A solution was found at the specified tolerance.",
               2: "The maximum number of iterations allowed has been reached."}[status]
    return x, {"nit": nit, "fun": f, "status": status, "success": status == 1, "message": message}


def broyden1(F, xin, iter=None, alpha=None, reduction_method="restart", max_rank=None, verbose=False, maxiter=None,
             f_tol=None, f_rtol=None, x_tol=None, x_rtol=None, tol_norm=None, line_search="armijo", callback=None,
             **kw):
    """A root of ``F`` by Broyden's first method."""
    jac = BroydenFirst(alpha=alpha, reduction_method=reduction_method, max_rank=max_rank, **kw)
    return _nonlin_solve(F, xin, jac, iter, verbose, maxiter, f_tol, f_rtol, x_tol, x_rtol, tol_norm, line_search,
                         callback)


def broyden2(F, xin, iter=None, alpha=None, reduction_method="restart", max_rank=None, verbose=False, maxiter=None,
             f_tol=None, f_rtol=None, x_tol=None, x_rtol=None, tol_norm=None, line_search="armijo", callback=None,
             **kw):
    """A root of ``F`` by Broyden's second method."""
    jac = _BroydenSecond(alpha=alpha, reduction_method=reduction_method, max_rank=max_rank, **kw)
    return _nonlin_solve(F, xin, jac, iter, verbose, maxiter, f_tol, f_rtol, x_tol, x_rtol, tol_norm, line_search,
                         callback)


def anderson(F, xin, iter=None, alpha=None, w0=0.01, M=5, verbose=False, maxiter=None, f_tol=None, f_rtol=None,
             x_tol=None, x_rtol=None, tol_norm=None, line_search="armijo", callback=None, **kw):
    """A root of ``F`` by Anderson mixing."""
    jac = _Anderson(alpha=alpha, w0=w0, M=M, **kw)
    return _nonlin_solve(F, xin, jac, iter, verbose, maxiter, f_tol, f_rtol, x_tol, x_rtol, tol_norm, line_search,
                         callback)


def linearmixing(F, xin, iter=None, alpha=None, verbose=False, maxiter=None, f_tol=None, f_rtol=None, x_tol=None,
                 x_rtol=None, tol_norm=None, line_search="armijo", callback=None, **kw):
    """A root of ``F`` with a constant for the Jacobian."""
    jac = _LinearMixing(alpha=alpha, **kw)
    return _nonlin_solve(F, xin, jac, iter, verbose, maxiter, f_tol, f_rtol, x_tol, x_rtol, tol_norm, line_search,
                         callback)


def diagbroyden(F, xin, iter=None, alpha=None, verbose=False, maxiter=None, f_tol=None, f_rtol=None, x_tol=None,
                x_rtol=None, tol_norm=None, line_search="armijo", callback=None, **kw):
    """A root of ``F`` with the diagonal of Broyden's matrix."""
    jac = _DiagBroyden(alpha=alpha, **kw)
    return _nonlin_solve(F, xin, jac, iter, verbose, maxiter, f_tol, f_rtol, x_tol, x_rtol, tol_norm, line_search,
                         callback)


def excitingmixing(F, xin, iter=None, alpha=None, alphamax=1.0, verbose=False, maxiter=None, f_tol=None, f_rtol=None,
                   x_tol=None, x_rtol=None, tol_norm=None, line_search="armijo", callback=None, **kw):
    """A root of ``F`` with a tuned diagonal Jacobian."""
    jac = _ExcitingMixing(alpha=alpha, alphamax=alphamax, **kw)
    return _nonlin_solve(F, xin, jac, iter, verbose, maxiter, f_tol, f_rtol, x_tol, x_rtol, tol_norm, line_search,
                         callback)


def newton_krylov(F, xin, iter=None, rdiff=None, method="lgmres", inner_maxiter=20, inner_M=None, outer_k=10,
                  verbose=False, maxiter=None, f_tol=None, f_rtol=None, x_tol=None, x_rtol=None, tol_norm=None,
                  line_search="armijo", callback=None, **kw):
    """A root of ``F`` by Newton's method, with the steps from a Krylov method."""
    jac = KrylovJacobian(rdiff, method, inner_maxiter, inner_M, outer_k, **kw)
    return _nonlin_solve(F, xin, jac, iter, verbose, maxiter, f_tol, f_rtol, x_tol, x_rtol, tol_norm, line_search,
                         callback)


def _root_nonlin(method, fun, x0, args, jac, callback, nit=None, disp=False, maxiter=None, ftol=None, fatol=None,
                 xtol=None, xatol=None, tol_norm=None, line_search="armijo", jac_options=None, **unknown):
    """``root`` with one of these approximations."""
    _unknown(unknown)

    def f(x):
        y = fun(x, *args)
        return y[0] if args and jac is True else y

    x, info = _nonlin_solve(f, x0, _NAMED[method](**(jac_options or {})), nit, disp, maxiter, fatol, ftol, xatol,
                            xtol, tol_norm, line_search, callback, full_output=True, raise_exception=False)
    return OptimizeResult(x=x, method=method, **info)


def _unknown(options):
    if options:
        from ._base import OptimizeWarning

        _warnings.warn(f"Unknown solver options: {', '.join(map(str, options))}", OptimizeWarning, stacklevel=4)


def _df_sane(fun, x0, args=(), callback=None, ftol=1e-8, fatol=1e-300, maxfev=1000, fnorm=None, disp=False, M=10,
             eta_strategy=None, sigma_eps=1e-10, sigma_0=1.0, line_search="cruz", **unknown):
    """``root(method='df-sane')``."""
    _unknown(unknown)
    if line_search not in ("cheng", "cruz"):
        raise ValueError(f"Invalid value {line_search!r} for 'line_search'")
    x0 = _nm.asarray(x0)
    shape = x0.shape
    first = _nm.asarray(fun(x0, *args)).ravel()
    complex_ = _nm.iscomplexobj(x0) or _nm.iscomplexobj(first)

    # A complex system is one of twice as many real equations.
    def pairs(z):
        z = _nm.asarray(z).ravel().astype(complex)
        return _nm.stack([z.real, z.imag], axis=1).ravel()

    def joined(x):
        return x[0::2] + 1j * x[1::2] if complex_ else x

    def real(x):
        v = _nm.asarray(fun(joined(x).reshape(shape), *args))
        return pairs(v) if complex_ else v.ravel().astype(float)

    start = pairs(x0) if complex_ else x0.ravel().astype(float)
    value = pairs(first) if complex_ else first.astype(float)

    def after(x, f):
        if disp:
            norm = fnorm(f) if fnorm else _math.sqrt(float(_nm.dot(f, f)))
            print(f"||F|| = {float(norm):g}")
        if callback is not None:
            callback(x, f)

    d = _optimize.df_sane(
        real, start.tolist(), value.tolist(), ftol, fatol, int(min(maxfev, 2**62)), fnorm,
        after if disp or callback is not None else None, int(M), eta_strategy, sigma_eps, sigma_0,
        line_search == "cheng")
    success = d["success"]
    message = "successful convergence" if success else "too many function evaluations required"
    return OptimizeResult(x=joined(d["x"]).reshape(shape), success=success, message=message, fun=joined(d["fun"]),
                          nfev=d["nfev"], nit=d["nit"], method="df-sane")
