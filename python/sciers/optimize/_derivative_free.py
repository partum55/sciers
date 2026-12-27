"""``minimize(method='cobyla')``, ``'cobyqa'`` and ``fmin_cobyla``: the constraints for the core and the results."""

import math as _math

import numers as _nm

from .._sciers import _optimize
from .._signature import signature as _signature
from ._base import (
    Bounds,
    LinearConstraint,
    NonlinearConstraint,
    OptimizeResult,
    _all_fixed,
    _dense,
    _limit,
    _limits,
    _Stop,
    _tuple,
    _unknown,
    _with,
)
from ._trust_constr import _constraints

__all__ = ["fmin_cobyla"]

_EPS = 2.0**-52
_REASONS = {
    0: "the trust region radius reaches its lower bound.",
    1: "the target function value is achieved.",
    3: "the objective function has been evaluated MAXFUN times.",
    20: "the maximal number of trust region iterations has been reached.",
    -1: "NaN or Inf occurs in x.",
    -2: "the objective/constraint function returns NaN/+Inf.",
    7: "rounding errors are becoming damaging.",
    30: "the callback function requested termination",
}


class _Problem:
    """The variables that the bounds leave free, and the constraints as COBYLA takes them."""

    def __init__(self, x0, bounds, constraints):
        n = x0.size
        low, high = _limits(bounds, n) or ([-_math.inf] * n, [_math.inf] * n)
        if any(b < a for a, b in zip(low, high, strict=True)):
            raise ValueError("An upper bound is less than the corresponding lower bound.")
        finite = [abs(v) for v in (*low, *high) if _math.isfinite(v)]
        tol = 10 * _EPS * max(n, 1) * max([1.0, *finite])
        self.free = [i for i, (a, b) in enumerate(zip(low, high, strict=True)) if not abs(a - b) < tol]
        self.fixed = [i for i in range(n) if i not in self.free]
        self.base = x0.copy()
        for i in self.fixed:
            self.base[i] = min(max(0.5 * (low[i] + high[i]), low[i]), high[i])
        self.low, self.high = [low[i] for i in self.free], [high[i] for i in self.free]
        linear, self.nonlinear = [], []
        for con in _constraints(constraints):
            if isinstance(con, LinearConstraint):
                A = _nm.atleast_2d(_nm.asarray(_dense(con.A), dtype=float))
                if A.shape[1] != n:
                    raise ValueError("`A` has the wrong number of columns.")
                m = A.shape[0]
                lb, ub = (_nm.broadcast_to(_nm.asarray(v, dtype=float), (m,)) for v in (con.lb, con.ub))
                if self.fixed:
                    shift = A[:, self.fixed] @ self.base[self.fixed]
                    A, lb, ub = A[:, self.free], lb - shift, ub - shift
                linear += zip(A.tolist(), lb.tolist(), ub.tolist(), strict=True)
            elif isinstance(con, NonlinearConstraint):
                self.nonlinear.append(con)
            else:
                raise ValueError(f"Constraint type {type(con)} not recognized")  # noqa: TRY004 (SciPy's error)
        self.linear = linear

    def whole(self, x):
        if not self.fixed:
            return x
        y = self.base.copy()
        y[self.free] = x
        return y

    def rows(self):
        """``(A, b)`` of ``A x <= b`` and of ``A x == b``."""
        equal, unequal, above = ([], []), ([], []), ([], [])
        for a, lb, ub in self.linear:
            if ub <= lb + 2 * _EPS:
                equal[0].append(a)
                equal[1].append((lb + ub) / 2)
                continue
            if lb > -_math.inf:
                unequal[0].append([-v for v in a])
                unequal[1].append(-lb)
            if ub < _math.inf:
                above[0].append(a)
                above[1].append(ub)
        return (unequal[0] + above[0], unequal[1] + above[1]), equal

    def violations(self, x):
        """The values of ``c(x) <= 0`` of the nonlinear constraints."""
        out = []
        for con in self.nonlinear:
            values = _nm.atleast_1d(_nm.asarray(con.fun(x), dtype=float)).ravel()
            m = values.size
            limits = []
            for v, what in ((con.lb, "lower"), (con.ub, "upper")):
                v = _nm.atleast_1d(_nm.asarray(v, dtype=float))
                if v.size not in (1, m):
                    raise ValueError("The number of elements in the constraint function's output does not match the "
                                     f"number of elements in the {what} bound.")
                limits.append(_nm.broadcast_to(v, (m,)).tolist())
            values = values.tolist()
            out += [a - v for a, v in zip(limits[0], values, strict=True) if a > -_math.inf]
            out += [v - b for v, b in zip(values, limits[1], strict=True) if b < _math.inf]
        return out

    def project(self, x0):
        """``x0`` moved into the bounds and the linear constraints, if there are no others."""
        low, high = _nm.asarray(self.low), _nm.asarray(self.high)

        def clip(x):
            return _nm.asarray([min(max(a, v), b) if not _math.isnan(v) else a for v, a, b in
                                zip(x.tolist(), self.low, self.high, strict=True)])

        if not self.linear:
            return clip(x0)
        A = _nm.asarray([a for a, _, _ in self.linear])
        lb, ub = (_nm.asarray([row[i] for row in self.linear]) for i in (1, 2))
        if (all(abs(b - a) <= _EPS for _, a, b in self.linear) and max(self.low) <= -1e20 and min(self.high) >= 1e20):
            return clip(x0 + _nm.linalg.lstsq(A, (lb + ub) / 2 - A @ x0, rcond=None)[0])
        y = (A @ x0).tolist()
        outside = any(v != a if a == b else v > b or a > v for v, (_, a, b) in zip(y, self.linear, strict=True))
        if not (outside or bool(_nm.any(x0 > high)) or bool(_nm.any(x0 < low))):
            return x0
        from ._base import minimize

        parts = [[i for i, (_, a, b) in enumerate(self.linear) if (a == b) is equal] for equal in (False, True)]
        parts = [LinearConstraint(A[at], lb[at], ub[at]) for at in parts if at]
        return minimize(lambda x: (x - x0) @ (x - x0) / 2, x0, jac=lambda x: x - x0, bounds=Bounds(low, high),
                        constraints=parts).x


def _scalar(fun):
    """``fun`` with its value as a float, called once where it is asked twice at the same point."""
    last = [None, None]

    def value(x):
        key = x.tolist()
        if key != last[0]:
            y = fun(x.copy())
            try:
                y = _nm.asarray(y).item()
            except (TypeError, ValueError) as e:
                raise ValueError("The user-provided objective function must return a scalar value.") from e
            last[:] = key, float(y)
        return last[1]

    return value


def _wrapped(callback, whole):
    """``callback`` as the core calls it, which stops when it gives ``True``."""
    if callback is None:
        return None
    result = set(_signature(callback).parameters) == {"intermediate_result"}

    def call(x, fun, nfev, nit, maxcv):
        x = whole(x.copy())
        try:
            if result:
                callback(intermediate_result=OptimizeResult(x=x, fun=fun, nfev=nfev, nit=nit, maxcv=maxcv))
            else:
                callback(x)
        except StopIteration:
            return True
        return False

    return call


def cobyla(fun, x0, args, bounds, constraints, callback, options):
    """``minimize(method='cobyla')``."""
    options = dict(options)
    rhobeg, rhoend = options.pop("rhobeg", 1.0), options.pop("tol", 1e-4)
    maxiter, disp = _limit(options.pop("maxiter", 1000)), options.pop("disp", 0)
    catol, target = options.pop("catol", None), options.pop("f_target", -_math.inf)
    options.pop("return_all", None)
    _unknown(options)
    disp = 0 if disp is None else disp
    if disp not in (0, 1, 2, 3):
        raise ValueError(f"disp argument to minimize must be 0, 1, 2, or 3, received {disp}")
    ctol = _EPS**0.5 if catol is None else catol
    x0 = _nm.atleast_1d(_nm.asarray(x0, dtype=float))
    f = _scalar(_with(fun, args))
    f(x0)
    problem = _Problem(x0, bounds, constraints)
    if not problem.free:
        x = problem.base

        def held(_):
            return [-v for v in problem.violations(x.copy())] + [min(-a, b) for _, a, b in problem.linear]

        return _all_fixed(f, x, [(False, held, None)] if constraints else [])

    def calc(x):
        y = problem.whole(x)
        return f(y), _nm.asarray(problem.violations(y.copy()), dtype=float)

    start = x0[problem.free]
    if not problem.nonlinear:
        start = problem.project(start)
    unequal, equal = problem.rows()
    d = _optimize.cobyla(calc, start, unequal, equal, (problem.low, problem.high), _wrapped(callback, problem.whole),
                         rhobeg, rhoend, max(maxiter, 0), ctol, target)
    status = d["status"]
    message = f"Return from COBYLA because {_REASONS[status]}"
    success = status in (0, 1)
    if d["maxcv"] > ctol:
        success = False
        message = "Did not converge to a solution satisfying the constraints. See `maxcv` for the magnitude of the " \
                  "violation."
    result = OptimizeResult(x=problem.whole(d["x"]), status=status, success=success, message=message,
                            nfev=d["nfev"], fun=d["fun"], maxcv=d["maxcv"])
    if disp:
        print(f"{message}\nNumber of function values = {result.nfev}\nLeast value of F = {result.fun}\n"
              f"The corresponding X is: {result.x}\nThe constraint violation = {result.maxcv}")
    return result


_COBYQA_MESSAGES = {
    0: "The lower bound for the trust-region radius has been reached",
    1: "The target objective function value has been reached",
    2: "All variables are fixed by the bound constraints",
    3: "The callback requested to stop the optimization procedure",
    4: "The feasibility problem received has been solved successfully",
    5: "The maximum number of function evaluations has been exceeded",
    6: "The maximum number of iterations has been exceeded",
    -1: "The bound constraints are infeasible",
    -2: "A linear algebra error occurred",
}


def _limit_vector(v, m=None):
    """The limits of a constraint as a list, of ``m`` if that is known."""
    v = _nm.atleast_1d(_nm.asarray(v, dtype=float)).ravel()
    if m is None:
        return v.tolist()
    if v.size not in (1, m):
        raise ValueError("`lb` and `ub` must be broadcastable to the number of constraints.")
    return _nm.broadcast_to(v, (m,)).tolist()


def cobyqa(fun, x0, args, bounds, constraints, callback, options):
    """``minimize(method='cobyqa')``."""
    options = dict(options)
    x0 = _nm.atleast_1d(_nm.asarray(x0, dtype=float))
    n = x0.size
    disp = bool(options.pop("disp", False))
    maxfev, maxiter = options.pop("maxfev", None), options.pop("maxiter", None)
    maxfev = 500 * n if maxfev is None else int(maxfev)
    maxiter = 1000 * n if maxiter is None else int(maxiter)
    if maxfev <= 0:
        raise ValueError("The maximum number of function evaluations must be positive.")
    if maxiter <= 0:
        raise ValueError("The maximum number of iterations must be positive.")
    arguments = [float(options.pop("initial_tr_radius", 1.0)), float(options.pop("final_tr_radius", 1e-6)), maxfev,
                 maxiter, float(options.pop("f_target", -_math.inf)), float(options.pop("feasibility_tol", 1e-8)),
                 bool(options.pop("scale", False))]
    options.pop("return_all", None)
    _unknown(options)
    linear, nonlinear = [], []
    for con in _constraints(constraints):
        if isinstance(con, LinearConstraint):
            A = _nm.atleast_2d(_nm.asarray(_dense(con.A), dtype=float))
            m = A.shape[0]
            linear.append((A.tolist(), _limit_vector(con.lb, m), _limit_vector(con.ub, m)))
        elif isinstance(con, NonlinearConstraint):
            nonlinear.append((lambda x, f=con.fun: _nm.atleast_1d(_nm.asarray(f(x), dtype=float)),
                              _limit_vector(con.lb), _limit_vector(con.ub)))
        else:
            raise TypeError("The constraints must be instances of scipy.optimize.LinearConstraint, "
                            "scipy.optimize.NonlinearConstraint, or dict.")
    if callback is not None and not callable(callback):
        raise TypeError("The callback must be a callable function.")
    stop = None if callback is None else _Stop(callback)
    f = _with(fun, args)

    def value(x):
        y = _nm.asarray(f(x))
        if y.size != 1:
            raise TypeError("The user-provided objective function must return a scalar value.")
        return y.item()

    d = _optimize.cobyqa(value, x0, linear, nonlinear, _limits(bounds, n), stop, *arguments)
    status = d["status"]
    result = OptimizeResult(message=_COBYQA_MESSAGES[status], success=d["success"], status=status, x=d["x"],
                            fun=d["fun"], maxcv=d["maxcv"], nfev=d["nfev"], nit=d["nit"])
    if disp:
        print(f"{result.message}.\nNumber of function evaluations: {result.nfev}.\nNumber of iterations: "
              f"{result.nit}.\nLeast value of the function: {result.fun}.\nMaximum constraint violation: "
              f"{result.maxcv}.\nCorresponding point: {result.x}.")
    return result


def fmin_cobyla(func, x0, cons, args=(), consargs=None, rhobeg=1.0, rhoend=1e-4, maxfun=1000, disp=None,
                catol=2e-4, *, callback=None):
    """The ``x`` that COBYLA finds for ``func``, with ``c(x) >= 0`` for each ``c`` of ``cons``."""
    error = "cons must be a sequence of callable functions or a single callable function."
    try:
        len(cons)
    except TypeError as e:
        if not callable(cons):
            raise TypeError(error) from e
        cons = [cons]
    else:
        if not all(callable(c) for c in cons):
            raise TypeError(error)
    consargs = _tuple(args if consargs is None else consargs)
    constraints = [NonlinearConstraint(lambda x, c=c: c(x, *consargs), 0, _math.inf) for c in cons]
    options = {"rhobeg": rhobeg, "tol": rhoend, "disp": disp, "maxiter": maxfun, "catol": catol}
    result = cobyla(func, x0, _tuple(args), None, constraints, callback, options)
    if disp and not result.success:
        print(f"COBYLA failed to find a solution: {result.message}")
    return result.x
