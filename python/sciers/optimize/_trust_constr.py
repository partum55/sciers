"""``minimize(method='trust-constr')``: the arguments for the core, the result and the reports."""

import time as _time
import warnings as _warnings

import numers as _nm

from .._sciers import _optimize
from .._signature import signature as _signature
from ..sparse import csr_array as _csr_array
from ..sparse import issparse as _issparse
from ..sparse.linalg import LinearOperator as _LinearOperator
from ._base import (
    _FD_METHODS,
    Bounds,
    LinearConstraint,
    NonlinearConstraint,
    OptimizeResult,
    _ComplexStep,
    _compressed,
    _floats,
    _limit,
    _steps,
    _tuple,
    _with,
)
from ._hessian import BFGS, HessianUpdateStrategy

__all__ = []

_MESSAGES = ("The maximum number of function evaluations is exceeded.", "`gtol` termination condition is satisfied.",
             "`xtol` termination condition is satisfied.", "`callback` raised `StopIteration`.",
             "Constraint violation exceeds 'gtol'")
# Names, widths and formats of the columns of the reports of verbose 2, and of more for equalities and inequalities.
_BASIC = [("niter", 7, "^7"), ("f evals", 7, "^7"), ("CG iter", 7, "^7"), ("obj func", 13, "^+13.4e"),
          ("tr radius", 10, "^10.2e"), ("opt", 10, "^10.2e"), ("c viol", 10, "^10.2e")]
_SQP = [*_BASIC, ("penalty", 10, "^10.2e"), ("CG stop", 7, "^7")]
_IP = [*_BASIC, ("penalty", 10, "^10.2e"), ("barrier param", 13, "^13.2e"), ("CG stop", 7, "^7")]


def _for_core(m):
    """A matrix as the core takes it: the arrays of a CSR matrix, an operator or a dense array."""
    if _issparse(m):
        return _compressed(m.tocsr())
    if isinstance(m, _LinearOperator):
        return m
    return _nm.atleast_2d(_nm.asarray(m, dtype=float))


def _bounds(bounds, n):
    """``(low, high, keep_feasible)`` with one for each variable."""
    if not isinstance(bounds, Bounds):
        pairs = [tuple(pair) for pair in bounds]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError("The number of bounds is not compatible with the length of `x0`.")
        bounds = Bounds([-_nm.inf if a is None else float(_nm.asarray(a).item()) for a, _ in pairs],
                        [_nm.inf if b is None else float(_nm.asarray(b).item()) for _, b in pairs])
    low, high = _nm.atleast_1d(bounds.lb), _nm.atleast_1d(bounds.ub)
    if bool(_nm.any(high < low)):
        raise ValueError("An upper bound is less than the corresponding lower bound.")
    try:
        low, high = (_nm.broadcast_to(side, (n,)).tolist() for side in (low, high))
        keep = _nm.broadcast_to(_nm.atleast_1d(_nm.asarray(bounds.keep_feasible, dtype=bool)), (n,)).tolist()
    except ValueError:
        raise ValueError("The number of bounds is not compatible with the length of `x0`.") from None
    return low, high, keep


def _constraints(constraints):
    """The constraints as a list, with dicts made into ``NonlinearConstraint``."""
    kinds = (NonlinearConstraint, LinearConstraint, dict)
    if constraints is None:
        return []
    out = [constraints] if isinstance(constraints, kinds) else list(constraints)
    for i, con in enumerate(out):
        if isinstance(con, dict):
            try:
                kind = con["type"].lower()
            except KeyError as e:
                raise KeyError(f"Constraint {i} has no type defined.") from e
            except AttributeError as e:
                raise TypeError("Constraint's type must be a string.") from e
            if kind not in ("eq", "ineq"):
                raise ValueError(f"Unknown constraint type '{con['type']}'.")
            if "fun" not in con:
                raise ValueError(f"Constraint {i} has no function defined.")
            args, jac = _tuple(con.get("args", ())), con.get("jac", "2-point")
            out[i] = NonlinearConstraint(_with(con["fun"], args), 0, 0 if kind == "eq" else _nm.inf,
                                         _with(jac, args) if callable(jac) else jac)
    return out


def _second(hess, what="hess"):
    """The kind and the object of a second derivative that is not a function."""
    if isinstance(hess, HessianUpdateStrategy):
        return "update", hess
    if isinstance(hess, str) and hess in _FD_METHODS:
        return hess, None
    if hess == "cs":
        raise NotImplementedError(f"the complex step ('cs') of `{what}` is not implemented")
    raise ValueError(f"`{what}` must be either callable, HessianUpdateStrategy or one of {_FD_METHODS}.")


def _passed(con, n):
    """A constraint as the core takes it."""
    if isinstance(con, LinearConstraint):
        A = con.A if _issparse(con.A) else _nm.asarray(con.A, dtype=float)
        if A.shape[1] != n:
            raise ValueError(f"`A` must have {n} columns")
        jac, steps, structure, hess, of = None, _steps("2-point"), None, None, _for_core(A)
    elif isinstance(con, NonlinearConstraint):
        fun, jac, hess = con.fun, con.jac, BFGS() if con.hess is None else con.hess

        def of(x):
            return _nm.atleast_1d(_nm.asarray(fun(x), dtype=float)).ravel()

        structure, steps = None, _steps("2-point")
        if callable(jac):
            exact = jac
            jac = lambda x: _for_core(exact(x))
        elif jac == "cs":
            step = _ComplexStep(lambda z: _nm.atleast_1d(fun(z)).ravel(), con.finite_diff_rel_step)
            jac = lambda x: _for_core(step(x))
        elif jac in _FD_METHODS:
            steps = _steps(jac, rel_step=con.finite_diff_rel_step)
            jac = None
            if con.finite_diff_jac_sparsity is not None:
                sparsity = _csr_array(con.finite_diff_jac_sparsity)
                structure = _compressed(sparsity)
        else:
            raise ValueError(f"`jac` must be either callable or one of {_FD_METHODS}.")
        if callable(hess):
            second = hess
            hess = "matrix", lambda x, v: _for_core(second(x, v))
        else:
            hess = _second(hess)
    else:
        raise ValueError("`constraint` of an unknown type is passed.")  # noqa: TRY004 (SciPy's error)
    low, high = _nm.atleast_1d(_nm.asarray(con.lb, dtype=float)), _nm.atleast_1d(_nm.asarray(con.ub, dtype=float))
    keep = _nm.atleast_1d(_nm.asarray(con.keep_feasible, dtype=bool))
    return of, jac, steps, structure, hess, low.tolist(), high.tolist(), keep.tolist()


def _wrapped(callback):
    """Whether to stop after the iteration with this state, as the user's callback says."""

    try:
        intermediate = set(_signature(callback).parameters) == {"intermediate_result"}
    except (TypeError, ValueError):
        intermediate = False

    def stop(state):
        try:
            if intermediate:
                return callback(intermediate_result=state)
            return callback(state.x.copy(), state)
        except StopIteration:
            return True

    return stop


def _row(columns, values):
    print("|" + "|".join(format(v, f) for (_, _, f), v in zip(columns, values, strict=True)) + "|")


def trust_constr(f, x0, jac, hess, hessp, args, bounds, constraints, callback, options):
    """The result of ``minimize(method='trust-constr')``; ``f`` already takes its further arguments."""
    n = x0.shape[0]
    options = dict(options)
    xtol, gtol, barrier_tol = (options.pop(name, 1e-8) for name in ("xtol", "gtol", "barrier_tol"))
    sparse, maxiter = options.pop("sparse_jacobian", None), options.pop("maxiter", 1000)
    verbose, disp = options.pop("verbose", 0), options.pop("disp", False)
    rel_step, method = options.pop("finite_diff_rel_step", None), options.pop("factorization_method", None)
    penalty, radius = options.pop("initial_constr_penalty", 1.0), options.pop("initial_tr_radius", 1.0)
    barrier = options.pop("initial_barrier_parameter", 0.1), options.pop("initial_barrier_tolerance", 0.1)
    options.pop("workers", None)  # accepted, and changes nothing
    if options:
        raise TypeError(f"_minimize_trustregion_constr() got an unexpected keyword argument '{next(iter(options))}'")
    if disp and verbose == 0:
        verbose = 1
    if callable(jac):
        exact, steps = _with(jac, args), _steps("2-point")

        def gradient(x):
            return _nm.atleast_1d(_nm.asarray(exact(x), dtype=float)).ravel()
    else:
        how = jac if isinstance(jac, str) and jac in _FD_METHODS else "2-point"
        gradient, steps = None, _steps(how, rel_step=rel_step)
    if hess is None:
        hess = None if callable(hessp) else BFGS()
    if hess is None:
        hessian = "product", lambda x, p: _nm.asarray(hessp(x, p, *args), dtype=float)
    elif callable(hess):
        hessian = "matrix", lambda x, v: _for_core(hess(x, *args))
    else:
        hessian = _second(hess)
    limits = None if bounds is None else _bounds(bounds, n)
    passed = [_passed(con, n) for con in _constraints(constraints)]
    linear = [_nm.asarray(of) if jac is None and hess is None and not isinstance(of, tuple) else None
              for of, jac, _, _, hess, *_ in passed]
    if method == "NormalEquation":
        _warnings.warn("Only accepts 'NormalEquation' option when scikit-sparse is available. Using "
                       "'AugmentedSystem' option instead.", ImportWarning, stacklevel=3)
    start, seen = _time.time(), OptimizeResult(columns=None)
    user = None if callback is None else _wrapped(callback)

    def result_of(state):
        state["jac"] = [j if not isinstance(j, tuple) else _csr_array((j[3], j[2], j[1]), shape=j[0])
                        for j in state["jac"]]
        # Matrices of linear constraints are given as they are, without a copy for each look.
        for i, A in enumerate(linear):
            if A is not None and state["jac"]:
                state["jac"][i] = A
        out = OptimizeResult(state, niter=state["nit"], execution_time=_time.time() - start)
        out.method = "tr_interior_point" if "barrier_parameter" in state else "equality_constrained_sqp"
        return out

    def report(state):
        out = result_of(state)
        if verbose >= 2:
            columns = _BASIC if verbose == 2 else _IP if "barrier_parameter" in out else _SQP
            if seen.columns is None:
                print("|" + "|".join(f"{name:^{width}}" for name, width, _ in columns) + "|")
                print("|" + "|".join("-" * width for _, width, _ in columns) + "|")
                seen.columns = columns
            values = [out.nit, out.nfev, out.cg_niter, out.fun, out.tr_radius, out.optimality, out.constr_violation]
            if columns is _SQP:
                values += [out.constr_penalty, out.cg_stop_cond]
            elif columns is _IP:
                values += [out.constr_penalty, out.barrier_parameter, out.cg_stop_cond]
            _row(columns, values)
        return bool(user(out)) if user else False

    settings = (xtol, gtol, barrier_tol, sparse, _limit(maxiter) if maxiter is not None else 2**62, penalty, radius,
                *barrier, method,
                None if rel_step is None else _floats(rel_step, n, "`finite_diff_rel_step`"))
    call = report if user or verbose >= 2 else None
    state = _optimize.trust_constr(f, x0, gradient, steps, hessian, passed, limits, settings, call)
    if state.pop("singular"):
        _warnings.warn("Singular Jacobian matrix. Using SVD decomposition to perform the factorizations.",
                       stacklevel=3)
    result = result_of(state)
    result.success = result.status in (1, 2)
    result.message = _MESSAGES[result.status]
    if verbose >= 2:
        print()
    if verbose >= 1:
        print(result.message)
        print(f"Number of iterations: {result.nit}, function evaluations: {result.nfev}, CG iterations: "
              f"{result.cg_niter}, optimality: {result.optimality:.2e}, constraint violation: "
              f"{result.constr_violation:.2e}, execution time: {result.execution_time:4.2} s.")
    return result
