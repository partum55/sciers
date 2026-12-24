"""``linprog`` and ``milp`` of ``scipy.optimize``, on the simplex method and branch and bound of sciers."""

import math as _math
import warnings as _warnings
from operator import index as _index

import numers as _nm

from .._sciers import _optimize
from ..sparse import csr_array as _csr_array
from ..sparse import issparse as _issparse
from ..sparse import vstack as _vstack
from . import _base
from ._base import Bounds, LinearConstraint, OptimizeResult

__all__ = ["linprog", "linprog_verbose_callback", "milp"]

_HIGHS = ("highs", "highs-ds", "highs-ipm")
_LEGACY = ("simplex", "revised simplex", "interior-point")
_LEGACY_OPTIONS = {
    "simplex": {"bland"},
    "revised simplex": {"pivot", "maxupdate", "mast"},
    "interior-point": {"alpha0", "beta", "sparse", "lstsq", "sym_pos", "cholesky", "pc", "ip", "permc_spec"},
}
# The status of the core as SciPy's status and message.
_STATUS = {
    "optimal": (0, "Optimization terminated successfully. (HiGHS Status 7: Optimal)"),
    "iterations": (1, "Iteration limit reached. (HiGHS Status 14: model_status is Iteration limit reached)"),
    "time": (1, "Time limit reached. (HiGHS Status 13: model_status is Time limit reached)"),
    "nodes": (1, "Iteration limit reached. (HiGHS Status 14: model_status is Node limit reached)"),
    "infeasible": (2, "The problem is infeasible. (HiGHS Status 8: model_status is Infeasible)"),
    "unbounded": (3, "The problem is unbounded. (HiGHS Status 10: model_status is Unbounded)"),
    "unbounded or infeasible": (4, ("The problem is unbounded or infeasible. (HiGHS Status 9: model_status is Primal "
                                    "infeasible or unbounded)")),
    "numerical": (4, "(HiGHS Status 4: Solve error)"),
}
_LEGACY_STATUS = {
    0: "Optimization terminated successfully.",
    1: "Iteration limit reached.",
    2: "The problem appears to be infeasible.",
    3: "The problem appears to be unbounded.",
    4: "Numerical difficulties were encountered.",
}
_INVALID = "Invalid input for linprog: "


def _nans(x):
    """``x`` with ``nan`` for ``None``, which NumPy makes of it and numers does not."""
    if isinstance(x, (list, tuple)):
        return [_nans(v) for v in x]
    return _math.nan if x is None else x


def _floats(x, what):
    try:
        x = _nm.asarray(_nans(x))
        if x.dtype.kind == "c":
            raise TypeError("complex numbers")
        return x.astype(float)
    except (TypeError, ValueError) as e:
        raise TypeError(_INVALID + what) from e


def _vector(b, rows, name, matrix):
    """The right-hand side of ``rows`` constraints."""
    what = f"{name} must be a 1-D array of numerical values"
    if b is None:
        b = _nm.zeros(0)
    else:
        b = _floats(b, what).squeeze()
        if b.size == 1:
            b = b.reshape(-1)
    if b.shape != (rows,):
        raise ValueError(_INVALID + f"{name} must be a 1-D array; {name} must not have more than one non-singleton "
                         f"dimension and the number of rows in {matrix} must equal the number of values in {name}")
    if not _nm.isfinite(b).all():
        raise ValueError(_INVALID + f"{name} must not contain values inf, nan, or None")
    return b


def _constraint_matrix(A, n, name):
    """The constraint matrix as a ``csr_array``."""
    what = f"{name} must be a 2-D array of numerical values"
    if A is None:
        A = _nm.zeros((0, n))
    if not _issparse(A):
        A = _floats(A, what)
    if A.ndim != 2 or A.shape[1] != n:
        raise ValueError(_INVALID + f"{name} must have exactly two dimensions, and the number of columns in {name} "
                         "must be equal to the size of c")
    A = _csr_array(A, dtype=float, copy=True)
    A.sum_duplicates()
    if not _nm.isfinite(A.data).all():
        raise ValueError(_INVALID + f"{name} must not contain values inf, nan, or None")
    return A


def _variable_bounds(bounds, n):
    """The lower and the upper bounds of ``n`` variables."""
    bounds = None if bounds is None else _nans(bounds)
    if bounds is not None:
        try:
            b = _nm.atleast_2d(_nm.asarray(bounds, dtype=float))
        except ValueError as e:
            raise ValueError(_INVALID + f"unable to interpret bounds, check values and dimensions: {e}") from e
        except TypeError as e:
            raise TypeError(_INVALID + f"unable to interpret bounds, check values and dimensions: {e}") from e
    if bounds is None or (b.size == 0 and b.ndim == 2 and b.shape[0] == 1):
        return [0.0] * n, [_math.inf] * n
    if b.ndim > 2:
        raise ValueError(_INVALID + f"provide a 2-D array for bounds, not a {b.ndim}-D array.")
    if b.shape == (n, 2):
        low, high = b[:, 0].tolist(), b[:, 1].tolist()
    elif b.shape in ((2, 1), (1, 2)):
        a, z = b.ravel().tolist()
        low, high = [a] * n, [z] * n
    elif b.shape == (2, n):
        raise ValueError(_INVALID + f"provide a {n} x 2 array for bounds, not a 2 x {n} array.")
    else:
        raise ValueError(_INVALID + f"unable to interpret bounds with this dimension tuple: {b.shape}.")
    return ([-_math.inf if _math.isnan(v) else v for v in low],
            [_math.inf if _math.isnan(v) else v for v in high])


def _arrays(A):
    return A.shape, (1, 1), A.indptr, A.indices, A.data


def _warn(message, category=None, stacklevel=3):
    _warnings.warn(message, category or _base.OptimizeWarning, stacklevel=stacklevel + 1)


def _highs_options(options):
    """The options of the HiGHS methods that the core takes; the others are checked and change nothing."""
    known = {"maxiter": None, "time_limit": None, "presolve": True, "disp": False, "mip_rel_gap": None,
             "mip_max_nodes": None, "dual_feasibility_tolerance": None, "primal_feasibility_tolerance": None,
             "ipm_optimality_tolerance": None, "simplex_dual_edge_weight_strategy": None}
    unknown = {k: v for k, v in options.items() if k not in known}
    if unknown:
        _warn(f"Unrecognized options detected: {unknown}. These will be passed to HiGHS verbatim.")
    out = dict(known)
    for name, value in options.items():
        if name not in known or value is None:
            continue
        if name in ("presolve", "disp"):
            valid = value in (True, False) and value != -1
        elif name == "simplex_dual_edge_weight_strategy":
            valid = str(value).lower() in ("dantzig", "devex", "steepest-devex", "steepest")
        elif name.endswith("tolerance"):
            valid = value > 0
        else:
            valid = value >= 0
        if valid:
            out[name] = value
        else:
            _warn(f"Option {name} is {value}, which is not allowed. Using the default.")
    return out


def _limits(*limits):
    """The limits as HiGHS takes them, for which 1e20 and more is infinite."""
    return tuple([_math.copysign(_math.inf, v) if abs(v) >= 1e20 else v for v in side] for side in limits)


def _count(value):
    return None if value is None or value == _math.inf else _index(int(value))


def linprog(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=(0, None), method="highs", callback=None,
            options=None, x0=None, integrality=None):
    """Minimize ``c @ x`` with ``A_ub @ x <= b_ub``, ``A_eq @ x == b_eq`` and ``x`` within ``bounds``.

    Every method runs the one simplex method of sciers: ``'highs'``, ``'highs-ds'``, ``'highs-ipm'`` and the deprecated
    ``'simplex'``, ``'revised simplex'`` and ``'interior-point'``. ``integrality`` gives a mixed-integer program, as in
    :func:`milp`.
    """
    meth = method.lower()
    if meth not in _HIGHS + _LEGACY:
        raise ValueError(f"Unknown solver '{method}'")
    if x0 is not None and meth != "revised simplex":
        _warn("x0 is used only when method is 'revised simplex'. ", stacklevel=2)
    whole = integrality is not None and bool(_nm.any(_nm.asarray(integrality)))
    if whole and meth != "highs":
        _warn("Only `method='highs'` supports integer constraints. Ignoring `integrality`.", stacklevel=2)
        whole = False

    options = dict(options or {})
    options.pop("_sparse_presolve", None)
    sparse = _issparse(A_ub) or _issparse(A_eq)
    if sparse and meth in ("simplex", "revised simplex"):
        raise ValueError(f"Method '{meth}' does not support sparse constraint matrices. Please consider using one of "
                         f"{set(_HIGHS)}.")
    if c is None:
        raise TypeError(_INVALID + "c must be a 1-D array of numerical coefficients")
    c = _floats(c, "c must be a 1-D array of numerical coefficients").squeeze()
    if c.size == 1:
        c = c.reshape(-1)
    n = len(c) if c.ndim else 0
    if c.ndim != 1 or n == 0:
        raise ValueError(_INVALID + "c must be a 1-D array and must not have more than one non-singleton dimension")
    if not _nm.isfinite(c).all():
        raise ValueError(_INVALID + "c must not contain values inf, nan, or None")
    A_ub = _constraint_matrix(A_ub, n, "A_ub")
    b_ub = _vector(b_ub, A_ub.shape[0], "b_ub", "A_ub")
    A_eq = _constraint_matrix(A_eq, n, "A_eq")
    b_eq = _vector(b_eq, A_eq.shape[0], "b_eq", "A_eq")
    if x0 is not None:
        x0 = _floats(x0, "x0 must be a 1-D array of numerical coefficients").squeeze().reshape(-1)
        if x0.size != n or not _nm.isfinite(x0).all():
            raise ValueError(_INVALID + "x0 and c should contain the same number of elements")
    lower, upper = _variable_bounds(bounds, n)

    if meth in _LEGACY:
        _warn(f"`method='{meth}'` is deprecated and will be removed in SciPy 1.11.0. Please use one of the HiGHS "
              "solvers (e.g. `method='highs'`) in new code.", DeprecationWarning, stacklevel=2)
        if callback is not None:
            raise NotImplementedError("callback is not implemented")
        if x0 is not None and meth == "revised simplex":
            raise NotImplementedError("x0 is not implemented")
        common = {"maxiter", "disp", "presolve", "tol", "autoscale", "rr", "rr_method"}
        unknown = [k for k in options if k not in common | _LEGACY_OPTIONS[meth]]
        if unknown:
            _warn(f"Unknown solver options: {', '.join(unknown)}", stacklevel=2)
        settings = {"maxiter": options.get("maxiter"), "presolve": options.get("presolve", True),
                    "disp": options.get("disp", False), "time_limit": None}
    else:
        if callback is not None:
            raise NotImplementedError("HiGHS solvers do not support the callback interface.")
        settings = _highs_options(options)

    rows = _vstack([A_ub, A_eq], format="csr")
    m_ub = A_ub.shape[0]
    limits = _limits([-_math.inf] * m_ub + b_eq.tolist(), b_ub.tolist() + b_eq.tolist(), lower, upper)
    lower, upper = limits[2:]
    lb, ub = _nm.asarray(lower, dtype=float), _nm.asarray(upper, dtype=float)

    if whole:
        try:
            kinds = _nm.broadcast_to(_nm.asarray(integrality), c.shape).tolist()
        except ValueError:
            raise ValueError(_INVALID + "integrality must be broadcastable to the shape of c") from None
        if any(k not in (0, 1, 2, 3) for k in kinds):
            raise ValueError(_INVALID + "integrality must contain integers 0-3")
        gap = settings["mip_rel_gap"]
        r = _optimize.milp(c.tolist(), _arrays(rows), limits, [int(k) for k in kinds],
                           _count(settings["mip_max_nodes"]), settings["time_limit"], 1e-4 if gap is None else gap,
                           bool(settings["presolve"]))
        x, fun = r["x"], r["fun"]
        row_value = None if x is None else rows @ x
        zeros = _nm.zeros(rows.shape[0]), _nm.zeros(n), _nm.zeros(n)
        row_dual, lower_dual, upper_dual = zeros
    else:
        r = _optimize.linprog(c.tolist(), _arrays(rows), limits, _count(settings["maxiter"]), settings["time_limit"],
                              bool(settings["presolve"]))
        x, fun, row_value = r["x"], r["fun"], r["row_value"]
        row_dual, lower_dual, upper_dual = r["row_dual"], r["lower_dual"], r["upper_dual"]

    status, message = _STATUS[r["status"]]
    legacy = meth in _LEGACY
    if not legacy and not whole and status != 0:
        x = None
    slack = con = None
    if x is not None:
        slack, con = b_ub - row_value[:m_ub], b_eq - row_value[m_ub:]
        status, message = _check(status, message, x, fun, slack, con, lb, ub, whole)
    if legacy:
        message = _LEGACY_STATUS[status]
    if settings["disp"]:
        print(f"{message}\n         Current function value: {fun}\n         Iterations: {r['nit']}")
    result = OptimizeResult(x=x, fun=None if x is None else fun, slack=slack, con=con, status=status, message=message,
                            success=status == 0, nit=r["nit"])
    if legacy:
        return result
    found = x is not None
    result.update(
        crossover_nit=0,
        ineqlin=OptimizeResult(residual=slack, marginals=row_dual[:m_ub] if found else None),
        eqlin=OptimizeResult(residual=con, marginals=row_dual[m_ub:] if found else None),
        lower=OptimizeResult(residual=x - lb if found else None, marginals=lower_dual if found else None),
        upper=OptimizeResult(residual=ub - x if found else None, marginals=upper_dual if found else None),
    )
    if whole and found:
        result.update(mip_node_count=r["mip_node_count"], mip_dual_bound=r["mip_dual_bound"], mip_gap=r["mip_gap"])
    return result


def _check(status, message, x, fun, slack, con, lb, ub, whole):
    """SciPy's last look at a solution: one that does not satisfy the constraints is not a success."""
    tol = _math.sqrt(1e-9) * 10
    if status != 0:
        return status, message
    within = (x >= lb - tol) & (x <= ub + tol)
    if whole:
        within |= abs(x) <= tol
    if _math.isnan(fun) or not within.all() or (slack < -tol).any() or (abs(con) > tol).any():
        return 4, (f"The solution does not satisfy the constraints within the required tolerance of {tol:.2E}, yet no "
                   "errors were raised and there is no certificate of infeasibility or unboundedness.")
    return status, message


def _linear_constraints(constraints, n):
    """The matrix and the limits of the ``constraints`` of :func:`milp`."""
    message = ("`constraints` (or each element within `constraints`) must be convertible into an instance of "
               "`scipy.optimize.LinearConstraint`.")
    if isinstance(constraints, LinearConstraint):
        constraints = [constraints]
    elif not constraints:
        return _csr_array(_nm.zeros((0, n))), [], []
    else:
        try:
            constraints = list(constraints)
            if len(constraints) == 3:
                try:
                    constraints = [LinearConstraint(*constraints)]
                except (TypeError, ValueError):
                    pass
        except TypeError as e:
            raise ValueError(message) from e
    matrices, lower, upper = [], [], []
    try:
        for constraint in constraints:
            if not isinstance(constraint, LinearConstraint):
                constraint = LinearConstraint(*constraint)
            matrices.append(_csr_array(constraint.A, dtype=float, copy=True))
            lower += constraint.lb.tolist()
            upper += constraint.ub.tolist()
        A = matrices[0] if len(matrices) == 1 else _vstack(matrices, format="csr")
    except (TypeError, ValueError) as e:
        raise ValueError(message) from e
    if A.shape != (len(lower), n):
        raise ValueError("The shape of `A` must be (len(b_l), len(c)).")
    A.sum_duplicates()
    return A, lower, upper


def _milp_bounds(bounds, n):
    if bounds is None:
        return [0.0] * n, [_math.inf] * n
    convertible = "`bounds` must be convertible into an instance of `scipy.optimize.Bounds`."
    reals = "`bounds.lb` and `bounds.ub` must contain reals and be broadcastable to `c.shape`."
    if not isinstance(bounds, Bounds):
        try:
            pair = tuple(bounds)
        except TypeError as e:
            raise ValueError(convertible) from e
        if len(pair) > 3:
            raise ValueError(convertible)
        if any(_issparse(b) or hasattr(b, "toarray") for b in pair):
            raise ValueError("Lower and upper bounds must be dense arrays.")
        try:
            bounds = Bounds(*pair)
        except (TypeError, ValueError) as e:
            raise ValueError(reals) from e
        lb, ub = bounds.lb.shape, bounds.ub.shape
        if len(lb) == len(ub) == 1 and lb != ub and 1 not in lb + ub:
            raise ValueError("`lb`, `ub`, and `keep_feasible` must be broadcastable.")
    try:
        return tuple(_nm.broadcast_to(b, (n,)).astype(float).tolist() for b in (bounds.lb, bounds.ub))
    except ValueError as e:
        raise ValueError(reals) from e


def milp(c, *, integrality=None, bounds=None, constraints=None, options=None):
    """Minimize ``c @ x`` with linear ``constraints``, ``bounds`` and whole numbers where ``integrality`` says so.

    ``integrality`` is 0 for a continuous variable, 1 for an integer one, 2 for one that is 0 or within its bounds and 3
    for one that is 0 or an integer within its bounds. The options are ``disp``, ``presolve``, ``time_limit``,
    ``node_limit`` and ``mip_rel_gap``. The solver is branch and bound on the simplex method, without cutting planes.
    """
    if _issparse(c):
        raise ValueError("`c` must be a dense array.")
    message = "`c` must be a one-dimensional array of finite numbers with at least one element."
    try:
        c = _nm.atleast_1d(_nm.asarray(c, dtype=float))
    except (TypeError, ValueError) as e:
        raise ValueError(message) from e
    if c.ndim != 1 or c.size == 0 or not _nm.isfinite(c).all():
        raise ValueError(message)
    n = c.size
    if _issparse(integrality):
        raise ValueError("`integrality` must be a dense array.")
    message = "`integrality` must contain integers 0-3 and be broadcastable to `c.shape`."
    try:
        kinds = _nm.broadcast_to(_nm.asarray(0 if integrality is None else integrality), (n,)).tolist()
        kinds = [int(k) for k in kinds]
    except (TypeError, ValueError) as e:
        raise ValueError(message) from e
    if any(k not in (0, 1, 2, 3) for k in kinds):
        raise ValueError(message)
    lower, upper = _milp_bounds(bounds, n)
    A, row_lower, row_upper = _linear_constraints(constraints, n)

    options = dict(options or {})
    unsupported = set(options) - {"disp", "presolve", "time_limit", "node_limit", "mip_rel_gap"}
    if unsupported:
        _warn(f"Unrecognized options detected: {unsupported}. These will be passed to HiGHS verbatim.", RuntimeWarning,
              stacklevel=2)
    presolve = bool(options.get("presolve", True))
    time_limit, gap = options.get("time_limit"), options.get("mip_rel_gap")
    limits = _limits(row_lower, row_upper, lower, upper)
    # HiGHS refuses values below 0 and keeps its own.
    time_limit, gap = (None if v is not None and v < 0 else v for v in (time_limit, gap))

    if any(kinds):
        r = _optimize.milp(c.tolist(), _arrays(A), limits, kinds, _count(options.get("node_limit")), time_limit,
                           1e-4 if gap is None else gap, presolve)
        x = r["x"]
        extra = {k: None if x is None else r[k] for k in ("mip_node_count", "mip_dual_bound", "mip_gap")}
    else:
        r = _optimize.linprog(c.tolist(), _arrays(A), limits, None, time_limit, presolve)
        x = r["x"] if r["status"] == "optimal" else None
        extra = dict.fromkeys(("mip_node_count", "mip_dual_bound", "mip_gap"))
    status, message = _STATUS[r["status"]]
    if options.get("disp"):
        print(message)
    return OptimizeResult(status=status, message=message, success=status == 0, x=x,
                          fun=None if x is None else r["fun"], **extra)


def linprog_verbose_callback(res):
    """A callback of ``linprog`` that prints each iteration. No method of sciers calls it."""
    if res["status"]:
        print("--------- Simplex Early Exit -------\n")
        print(f"The simplex method exited early with status {res['status']:d}")
        print(res["message"])
    elif res["complete"]:
        print("--------- Simplex Complete --------\n")
        print(f"Iterations required: {res['nit']}")
    else:
        print(f"--------- Iteration {res['nit']:d}  ---------\n")
    if res["nit"] > 0:
        print("Current Pseudo-Objective Value:" if res["phase"] == 1 else "Current Objective Value:")
        print("f = ", res["fun"])
        print()
        print("Current Solution Vector:")
        print("x = ", res["x"])
        print()
