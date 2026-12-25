"""The older interface of ``scipy.optimize``: the ``fmin`` family, the functions of one variable, ``line_search``,
``brute``, the Hessian of ``rosen`` and ``show_options``.
"""

import inspect as _inspect
import math as _math
import multiprocessing as _multiprocessing
import warnings as _warnings

import numers as _nm

from .._sciers import _optimize
from . import _base

__all__ = ["brent", "brute", "fmin", "fmin_bfgs", "fmin_cg", "fmin_l_bfgs_b", "fmin_ncg", "fmin_powell",
           "fmin_slsqp", "fminbound", "golden", "line_search", "rosen_hess", "rosen_hess_prod", "show_options"]


class LineSearchWarning(RuntimeWarning):
    """A line search did not find a step that meets its conditions."""


def _returned(result, full_output, names, retall):
    """What an ``fmin`` function returns of an ``OptimizeResult``."""
    if full_output:
        out = tuple(result[name] for name in names)
        return (*out, result["allvecs"]) if retall else out
    return (result["x"], result["allvecs"]) if retall else result["x"]


def fmin(func, x0, args=(), xtol=1e-4, ftol=1e-4, maxiter=None, maxfun=None, full_output=0, disp=1, retall=0,
         callback=None, initial_simplex=None):
    """``minimize`` by ``'Nelder-Mead'``; ``full_output`` gives ``(x, fun, nit, nfev, status)``."""
    result = _base.minimize(func, x0, args, "Nelder-Mead", callback=callback, options={
        "xatol": xtol, "fatol": ftol, "maxiter": maxiter, "maxfev": maxfun, "disp": disp, "return_all": retall,
        "initial_simplex": initial_simplex})
    return _returned(result, full_output, ("x", "fun", "nit", "nfev", "status"), retall)


def fmin_powell(func, x0, args=(), xtol=1e-4, ftol=1e-4, maxiter=None, maxfun=None, full_output=0, disp=1, retall=0,
                callback=None, direc=None):
    """``minimize`` by ``'Powell'``; ``full_output`` gives ``(x, fun, direc, nit, nfev, status)``."""
    result = _base.minimize(func, x0, args, "Powell", callback=callback, options={
        "xtol": xtol, "ftol": ftol, "maxiter": maxiter, "maxfev": maxfun, "disp": disp, "direc": direc,
        "return_all": retall})
    # One variable comes back as a number, as in SciPy.
    return _returned(result, full_output, ("x", "fun", "direc", "nit", "nfev", "status"), retall)


def fmin_bfgs(f, x0, fprime=None, args=(), gtol=1e-5, norm=_math.inf, epsilon=_base._STEP, maxiter=None,
              full_output=0, disp=1, retall=0, callback=None, xrtol=0, c1=1e-4, c2=0.9, hess_inv0=None):
    """``minimize`` by ``'BFGS'``; ``full_output`` gives ``(x, fun, jac, hess_inv, nfev, njev, status)``."""
    result = _base.minimize(f, x0, args, "BFGS", fprime, callback=callback, options={
        "gtol": gtol, "norm": norm, "eps": epsilon, "disp": disp, "maxiter": maxiter, "return_all": retall,
        "xrtol": xrtol, "c1": c1, "c2": c2, "hess_inv0": hess_inv0})
    return _returned(result, full_output, ("x", "fun", "jac", "hess_inv", "nfev", "njev", "status"), retall)


def fmin_cg(f, x0, fprime=None, args=(), gtol=1e-5, norm=_math.inf, epsilon=_base._STEP, maxiter=None,
            full_output=0, disp=1, retall=0, callback=None, c1=1e-4, c2=0.4):
    """``minimize`` by ``'CG'``; ``full_output`` gives ``(x, fun, nfev, njev, status)``."""
    result = _base.minimize(f, x0, args, "CG", fprime, callback=callback, options={
        "gtol": gtol, "norm": norm, "eps": epsilon, "disp": disp, "maxiter": maxiter, "return_all": retall,
        "c1": c1, "c2": c2})
    return _returned(result, full_output, ("x", "fun", "nfev", "njev", "status"), retall)


def fmin_ncg(f, x0, fprime, fhess_p=None, fhess=None, args=(), avextol=1e-5, epsilon=_base._STEP, maxiter=None,
             full_output=0, disp=1, retall=0, callback=None, c1=1e-4, c2=0.9):
    """``minimize`` by ``'Newton-CG'``; ``full_output`` gives ``(x, fun, nfev, njev, nhev, status)``."""
    result = _base.minimize(f, x0, args, "Newton-CG", fprime, fhess, fhess_p, callback=callback, options={
        "xtol": avextol, "eps": epsilon, "maxiter": maxiter, "disp": disp, "return_all": retall, "c1": c1, "c2": c2})
    return _returned(result, full_output, ("x", "fun", "nfev", "njev", "nhev", "status"), retall)


def fmin_l_bfgs_b(func, x0, fprime=None, args=(), approx_grad=0, bounds=None, m=10, factr=1e7, pgtol=1e-5,
                  epsilon=1e-8, maxfun=15000, maxiter=15000, callback=None, maxls=20):
    """``minimize`` by ``'L-BFGS-B'``: ``(x, f, info)``. ``func`` gives the value and the gradient, unless ``fprime``
    gives the gradient or ``approx_grad`` asks for finite differences.
    """
    jac = None if approx_grad else True if fprime is None else fprime
    result = _base.minimize(func, x0, args, "L-BFGS-B", jac, bounds=bounds, callback=callback, options={
        "maxcor": m, "ftol": factr * 2.0**-52, "gtol": pgtol, "eps": epsilon, "maxfun": maxfun, "maxiter": maxiter,
        "maxls": maxls})
    info = {"grad": result["jac"], "task": result["message"], "funcalls": result["nfev"], "nit": result["nit"],
            "warnflag": result["status"]}
    return result["x"], result["fun"], info


def fmin_slsqp(func, x0, eqcons=(), f_eqcons=None, ieqcons=(), f_ieqcons=None, bounds=(), fprime=None,
               fprime_eqcons=None, fprime_ieqcons=None, args=(), iter=100, acc=1e-6, iprint=1, disp=None,
               full_output=0, epsilon=_base._STEP, callback=None):
    """``minimize`` by ``'SLSQP'``; ``full_output`` gives ``(x, fun, nit, status, message)``."""
    if disp is not None:
        iprint = disp
    constraints = [{"type": kind, "fun": c, "args": args}
                   for kind, given in (("eq", eqcons), ("ineq", ieqcons)) for c in given]
    for kind, c, jac in (("eq", f_eqcons, fprime_eqcons), ("ineq", f_ieqcons, fprime_ieqcons)):
        if c:
            constraint = {"type": kind, "fun": c, "args": args}
            constraints.append(constraint if jac is None else constraint | {"jac": jac})
    result = _base.minimize(func, x0, args, "SLSQP", fprime, bounds=None if len(bounds) == 0 else bounds,
                            constraints=constraints, callback=callback,
                            options={"maxiter": iter, "ftol": acc, "disp": iprint != 0, "eps": epsilon})
    if full_output:
        return result["x"], result["fun"], result["nit"], result["status"], result["message"]
    return result["x"]


# Functions of one variable

def fminbound(func, x1, x2, args=(), xtol=1e-5, maxfun=500, full_output=0, disp=1):
    """The minimum of ``func`` between ``x1`` and ``x2``; ``full_output`` gives ``(x, fun, status, nfev)``."""
    result = _base.minimize_scalar(func, bounds=(x1, x2), args=args, method="bounded",
                                   options={"xatol": xtol, "maxiter": maxfun, "disp": disp if disp > 1 else 0})
    if full_output:
        return result["x"], result["fun"], result["status"], result["nfev"]
    return result["x"]


def _bracketed(method, func, args, brack, tol, maxiter):
    """As ``minimize_scalar``, but no bracket is an error."""
    if tol < 0:
        raise ValueError(f"tolerance should be >= 0, got {tol!r}")
    return _base._bracketed(method, _base._with(func, _base._tuple(args)), brack, tol, _base._limit(maxiter),
                            recover=False)


def brent(func, args=(), brack=None, tol=1.48e-8, full_output=0, maxiter=500):
    """The minimum of a function of one number by Brent's method; ``full_output`` gives ``(x, fun, nit, nfev)``."""
    result = _bracketed("brent", func, args, brack, tol, maxiter)
    if full_output:
        return result["x"], result["fun"], result["nit"], result["nfev"]
    return result["x"]


def golden(func, args=(), brack=None, tol=_base._STEP, full_output=0, maxiter=5000):
    """The minimum of a function of one number by golden section; ``full_output`` gives ``(x, fun, nfev)``."""
    result = _bracketed("golden", func, args, brack, tol, maxiter)
    if full_output:
        return result["x"], result["fun"], result["nfev"]
    return result["x"]


# The line search

_LINE_SEARCH_FAILURES = {1: "Rounding errors prevent the line search from converging",
                         2: "The line search algorithm could not find a solution less than or equal to amax: {}",
                         3: "The line search algorithm did not converge"}


def line_search(f, myfprime, xk, pk, gfk=None, old_fval=None, old_old_fval=None, args=(), c1=1e-4, c2=0.9, amax=None,
                extra_condition=None, maxiter=10):
    """A step along ``pk`` from ``xk`` that meets the strong Wolfe conditions.

    Returns ``(alpha, fc, gc, new_fval, old_fval, new_slope)``: the step, how often ``f`` and ``myfprime`` were called,
    ``f`` after and before the step and the gradient after it. ``alpha`` and ``new_slope`` are ``None`` if no step was
    found.
    """
    xk, pk = _nm.asarray(xk), _nm.asarray(pk)
    calls = [0, 0]
    gradient = [None, None]  # where it was last taken, and its value

    def phi(alpha):
        calls[0] += 1
        return f(xk + alpha * pk, *args)

    def derphi(alpha):
        calls[1] += 1
        gradient[:] = alpha, myfprime(xk + alpha * pk, *args)
        return _nm.dot(gradient[1], pk)

    def accept(alpha, value):
        if extra_condition is None:
            return True
        if gradient[0] != alpha:
            derphi(alpha)
        return extra_condition(alpha, xk + alpha * pk, value, gradient[1])

    if gfk is None:
        gfk = myfprime(xk, *args)
    slope = float(_nm.asarray(_nm.dot(gfk, pk)).item())
    alpha, value, start, reached, failure = _optimize.line_search_wolfe(
        phi, derphi, accept, None if old_fval is None else float(old_fval),
        None if old_old_fval is None else float(old_old_fval), slope, c1, c2,
        None if amax is None else float(amax), max(int(maxiter), 0))
    if failure:
        _warnings.warn(_LINE_SEARCH_FAILURES[failure].format(amax), LineSearchWarning, stacklevel=2)
    if reached is None:
        _warnings.warn("The line search algorithm did not converge", LineSearchWarning, stacklevel=2)
    return alpha, calls[0], calls[1], value, start, None if reached is None else gradient[1]


# The Rosenbrock function

def rosen_hess(x):
    """The Hessian of ``rosen``."""
    x = _nm.atleast_1d(_nm.asarray(x))
    x = x.astype(_nm.result_type(x, 1.0))
    off = -400 * x[:-1]
    diagonal = _nm.zeros(x.shape[0], dtype=x.dtype)
    diagonal[0] = 1200 * x[0] ** 2 - 400 * x[1] + 2
    diagonal[-1] = 200
    diagonal[1:-1] = 202 + 1200 * x[1:-1] ** 2 - 400 * x[2:]
    return _nm.diag(diagonal) + _nm.diag(off, 1) + _nm.diag(off, -1)


def rosen_hess_prod(x, p):
    """``rosen_hess(x) @ p``."""
    x = _nm.atleast_1d(_nm.asarray(x))
    x = x.astype(_nm.result_type(x, 1.0))
    p = _nm.asarray(p, dtype=x.dtype)
    product = _nm.zeros(x.shape[0], dtype=x.dtype)
    product[0] = (1200 * x[0] ** 2 - 400 * x[1] + 2) * p[0] - 400 * x[0] * p[1]
    product[1:-1] = (-400 * x[:-2] * p[:-2] + (202 + 1200 * x[1:-1] ** 2 - 400 * x[2:]) * p[1:-1]
                     - 400 * x[1:-1] * p[2:])
    product[-1] = -400 * x[-2] * p[-2] + 200 * p[-1]
    return product


# The least value on a grid

def _axis(given, count):
    """One axis of ``mgrid``: of a slice, or of ``(start, stop)`` or ``(start, stop, step)``."""
    if not isinstance(given, slice):
        given = tuple(given)
        given = slice(*(given if len(given) == 3 else (*given, complex(count))))
    start = 0 if given.start is None else given.start
    step = 1 if given.step is None else given.step
    if isinstance(step, complex):
        size = int(abs(step))
        step = (given.stop - start) / float(size - 1) if size != 1 else 0
    else:
        size = max(_math.ceil((given.stop - start) / step), 0)
    return _nm.arange(size) * step + start


class _Wrapped:
    """``func`` of a grid point, which can be sent to another process."""

    def __init__(self, func, args):
        self.func, self.args = func, args

    def __call__(self, x):
        return self.func(_nm.asarray(x).flatten(), *self.args)


def brute(func, ranges, args=(), Ns=20, full_output=0, finish=fmin, disp=False, workers=1):
    """The minimum of ``func`` on a grid, refined by ``finish``.

    ``ranges`` holds a slice, or ``(low, high)`` with ``Ns`` points, for each variable. With ``full_output`` the result
    is ``(x, fval, grid, values)``. NaN is never the minimum of the grid.
    """
    n = len(ranges)
    if n > 40:
        raise ValueError("Brute Force not possible with more than 40 variables.")
    axes = [_axis(r, Ns) for r in ranges]
    shape = tuple(a.size for a in axes)
    if not n or not _math.prod(shape):
        raise ValueError("the grid is empty")
    if not _nm.iterable(args):
        args = (args,)
    args = () if args is None else tuple(args)
    if n == 1:
        grid = axes[0]
        points = list(grid)
    else:
        grid = _nm.stack(_nm.meshgrid(*axes, indexing="ij"))
        points = list(grid.reshape(n, -1).T)
    wrapped = _Wrapped(func, args)
    if callable(workers):
        values = list(workers(wrapped, points))
    elif workers == 1:
        values = [wrapped(x) for x in points]
    else:
        with _multiprocessing.Pool(None if int(workers) == -1 else int(workers)) as pool:
            values = pool.map(wrapped, points)
    values = _nm.asarray(values)
    values = values.squeeze() if n == 1 else values.reshape(shape)
    flat = values.ravel()
    best = 0 if flat.size < 2 or bool(_nm.isnan(flat).all()) else int(_nm.nanargmin(flat))
    index = []
    for size in reversed(shape):
        best, i = divmod(best, size)
        index.insert(0, i)
    index = tuple(index)
    if n == 1:
        xmin, fmin_ = grid[index], values[index] if values.ndim else values[()]
    else:
        xmin = _nm.asarray([grid[(k, *index)] for k in range(n)], dtype=float)
        fmin_ = values[index]
    if callable(finish):
        names = _inspect.getfullargspec(finish).args
        kwargs = {}
        if "full_output" in names:
            kwargs["full_output"] = 1
        if "disp" in names:
            kwargs["disp"] = disp
        elif "options" in names:
            kwargs["options"] = {"disp": disp}
        found = finish(func, xmin, args=args, **kwargs)
        if isinstance(found, dict):
            xmin, fmin_, success = found["x"], found["fun"], found["success"]
        else:
            xmin, fmin_, success = found[0], found[1], found[-1] == 0
        if not success and disp:
            _warnings.warn("Either final optimization did not succeed or `finish` does not return `statuscode` as its "
                           "last argument.", RuntimeWarning, stacklevel=2)
    if full_output:
        return xmin, fmin_, grid, values
    return xmin


# Options

_OPTIONS = {
    "minimize": {
        "Nelder-Mead": "disp, maxiter, maxfev, return_all, initial_simplex, xatol, fatol, adaptive, bounds",
        "Powell": "disp, xtol, ftol, maxiter, maxfev, direc, return_all",
        "CG": "disp, maxiter, gtol, norm, eps, return_all, finite_diff_rel_step, c1, c2",
        "BFGS": "disp, maxiter, gtol, norm, eps, return_all, finite_diff_rel_step, xrtol, c1, c2, hess_inv0",
        "Newton-CG": "disp, xtol, maxiter, eps, return_all, c1, c2",
        "L-BFGS-B": "maxcor, ftol, gtol, eps, maxfun, maxiter, maxls, finite_diff_rel_step",
        "TNC": "eps, scale, offset, disp, maxCGit, eta, stepmx, accuracy, minfev, ftol, xtol, gtol, rescale, maxfun",
        "COBYLA": "rhobeg, tol, disp, maxiter, catol, f_target",
        "COBYQA": "disp, maxfev, maxiter, f_target, feasibility_tol, initial_tr_radius, final_tr_radius, scale",
        "SLSQP": "ftol, eps, disp, maxiter, finite_diff_rel_step",
        "dogleg": "initial_trust_radius, max_trust_radius, eta, gtol",
        "trust-constr": "gtol, xtol, barrier_tol, sparse_jacobian, initial_tr_radius, initial_constr_penalty, "
                        "initial_barrier_parameter, initial_barrier_tolerance, factorization_method, "
                        "finite_diff_rel_step, maxiter, verbose, disp",
        "trust-ncg": "initial_trust_radius, max_trust_radius, eta, gtol",
        "trust-exact": "initial_trust_radius, max_trust_radius, eta, gtol",
        "trust-krylov": "initial_trust_radius, max_trust_radius, eta, gtol, inexact",
    },
    "root": {
        "hybr": "col_deriv, xtol, maxfev, band, eps, factor, diag",
        "lm": "col_deriv, ftol, xtol, gtol, maxiter, eps, factor, diag",
        **dict.fromkeys(("broyden1", "broyden2", "anderson", "linearmixing", "diagbroyden", "excitingmixing",
                         "krylov"), "nit, disp, maxiter, ftol, fatol, xtol, xatol, tol_norm, line_search, jac_options"),
        "df-sane": "ftol, fatol, fnorm, maxfev, disp, eta_strategy, sigma_eps, sigma_0, M, line_search",
    },
    "minimize_scalar": {
        "brent": "maxiter, xtol, disp",
        "golden": "maxiter, xtol, disp",
        "bounded": "maxiter, disp, xatol",
    },
    "root_scalar": dict.fromkeys(("bisect", "brentq", "brenth", "ridder", "toms748", "secant", "newton", "halley"),
                                 "args, xtol, rtol, maxiter, disp"),
    "linprog": {
        **dict.fromkeys(("highs", "highs-ds", "highs-ipm"), "maxiter, disp, presolve, time_limit"),
        **dict.fromkeys(("interior-point", "revised simplex", "simplex"), "maxiter, disp, presolve, tol, autoscale, rr"),
    },
    "quadratic_assignment": {
        "faq": "maximize, partial_match, rng, P0, shuffle_input, maxiter, tol",
        "2opt": "maximize, rng, partial_match, partial_guess",
    },
}


def show_options(solver=None, method=None, disp=True):
    """The names of the options of a solver and method, printed, or returned with ``disp=False``."""
    if solver is None:
        solvers = _OPTIONS
    elif solver.lower() in _OPTIONS:
        solvers = {solver.lower(): _OPTIONS[solver.lower()]}
    else:
        raise ValueError(f"Unknown solver {solver!r}")
    lines = []
    for name, methods in solvers.items():
        if method is not None:
            methods = {m: o for m, o in methods.items() if m.lower() == method.lower()}
            if not methods and solver is not None:
                raise ValueError(f"Unknown method {method!r}")
        lines += [f"{name} method {m!r}: {o}" for m, o in methods.items()]
    text = "\n".join(lines)
    if disp:
        print(text)
        return None
    return text
