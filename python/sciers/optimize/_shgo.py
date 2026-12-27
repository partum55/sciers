"""``shgo``, the simplicial homology global optimization of ``scipy.optimize``."""

import math as _math
import multiprocessing as _multiprocessing
import warnings as _warnings
from functools import partial as _partial

import numers as _nm

from .._sciers import _optimize
from . import _base

__all__ = ["shgo"]

# What of `minimizer_kwargs` each method takes, besides what all of them do.
_SOLVER_ARGS = {
    "_custom": ["jac", "hess", "hessp", "bounds", "constraints"],
    "nelder-mead": [],
    "powell": [],
    "cg": ["jac"],
    "bfgs": ["jac"],
    "newton-cg": ["jac", "hess", "hessp"],
    "l-bfgs-b": ["jac", "bounds"],
    "tnc": ["jac", "bounds"],
    "cobyla": ["constraints", "catol"],
    "cobyqa": ["bounds", "constraints", "feasibility_tol"],
    "slsqp": ["jac", "bounds", "constraints"],
    "dogleg": ["jac", "hess"],
    "trust-ncg": ["jac", "hess", "hessp"],
    "trust-krylov": ["jac", "hess", "hessp"],
    "trust-exact": ["jac", "hess"],
    "trust-constr": ["jac", "hess", "hessp", "constraints"],
}


def _value(func, args, pair, x):
    y = func(x, *args)
    return _nm.asarray(y[0] if pair else y).item()


def _count(limit):
    """A limit as the core takes it: a whole number, or ``None`` for none."""
    if limit is None or not limit < 2**62:
        return None
    return max(_math.ceil(limit), 0)


def _sampler(method, d):
    """The function of the number and the dimension of points that samples the unit cube by ``method``."""
    if callable(method):
        return method
    from ..stats import qmc

    engine = qmc.Sobol(d=d, scramble=False, seed=0) if method == "sobol" else qmc.Halton(d=d, scramble=True, seed=0)
    return lambda n, d: engine.random(n)


def shgo(func, bounds, args=(), constraints=None, n=100, iters=1, callback=None, minimizer_kwargs=None, options=None,
         sampling_method="simplicial", *, workers=1):
    """The local and the global minima of ``func`` within ``bounds``, by simplicial homology global optimization
    (Endres, Sandrock and Focke).

    The box is covered by a complex of simplices that is refined in each of ``iters`` iterations, and ``minimize``
    with ``minimizer_kwargs`` starts from each vertex that is below all its neighbours. ``x`` and ``fun`` are the
    least minimum, ``xl`` and ``funl`` all of them.

    The vertices are corners and centers of the box and its parts (``sampling_method='simplicial'``) or a Delaunay
    triangulation of ``n`` more points in each iteration: a ``'sobol'`` or ``'halton'`` sequence, or what your own function
    of the number and the dimension of the points gives in the unit cube.
    """
    if isinstance(bounds, _base.Bounds):
        lb, ub = _nm.broadcast_arrays(_nm.atleast_1d(bounds.lb), _nm.atleast_1d(bounds.ub))
        bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))
    bounds = [(-_math.inf if lo is None else float(lo), _math.inf if hi is None else float(hi)) for lo, hi in bounds]
    d = len(bounds)
    lower = [lo if _math.isfinite(lo) else -1e50 for lo, _ in bounds]
    upper = [hi if _math.isfinite(hi) else 1e50 for _, hi in bounds]
    limits = list(zip(lower, upper, strict=True))
    if isinstance(sampling_method, str) and sampling_method not in ("halton", "sobol", "simplicial"):
        raise ValueError("Unknown sampling_method specified. Valid methods: halton, sobol, simplicial")
    kwargs = dict(minimizer_kwargs or {})
    options = None if options is None else dict(options)
    if options is not None and options.get("jac") is True:
        kwargs["jac"] = options.pop("jac")
    pair = kwargs.get("jac") is True
    args = _base._tuple(args)

    minimizer = {"method": "SLSQP", "bounds": limits, "options": {}, "callback": callback}
    if minimizer_kwargs is None:
        minimizer["options"] = {"ftol": 1e-12}
    minimizer.update(kwargs)
    minimizer["options"] = dict(minimizer["options"])
    inequalities = []
    if constraints is not None:
        middle = _nm.asarray([(lo + hi) / 2 for lo, hi in limits])
        inequalities = [fun for equal, fun, _ in _base._constraint_functions(constraints, middle) if not equal]
        minimizer["constraints"] = constraints
    o = {} if options is None else options
    minimizer["options"].update(o)
    for name in ("jac", "hess", "hessp"):
        if name in minimizer["options"]:
            minimizer[name] = minimizer["options"].pop(name)
    for name in ("jac", "hess", "hessp"):
        if callable(minimizer.get(name)):
            minimizer[name] = _partial(lambda f, x, *a: f(x, *a, *args), minimizer[name])
    minimizer.pop("args", None)
    method = minimizer["method"]
    taken = ["fun", "x0", "args", "callback", "options", "method",
             *_SOLVER_ARGS.get("_custom" if callable(method) else method.lower(), [])]
    minimizer = {name: value for name, value in minimizer.items() if name in taken}
    minimizer["options"] = {name: value for name, value in minimizer["options"].items()
                            if name in taken or name == "ftol"}

    if o.get("symmetry"):
        raise NotImplementedError("shgo: the option 'symmetry' is not implemented")
    simplicial = isinstance(sampling_method, str) and sampling_method == "simplicial"
    if simplicial and (n == 100 or (n is None and iters is None)):
        n = 2**d + 1
    elif not simplicial and n is None:
        n = 100
    if isinstance(sampling_method, str) and sampling_method == "sobol":
        n = 2 ** _math.ceil(_math.log2(n))
    if iters is None:
        iters = 1
    if any(o.get(name) is not None for name in ("maxiter", "maxfev", "maxev", "minhgrd", "f_min")):
        iters = None
    f_min, f_tol = o.get("f_min"), o.get("f_tol", 1e-4)
    growth = o.get("minhgrd")

    objective = _partial(_value, func, args, pair)

    def target(x):
        return func(x, *args)

    pool = None
    if callable(workers):
        mapper = workers
    elif workers == 1:
        mapper = map
    else:
        pool = _multiprocessing.Pool(None if int(workers) == -1 else int(workers))
        mapper = pool.map

    def holds(x):
        return not any((_nm.asarray(g(x)) < 0.0).any() for g in inequalities)

    draw = None if simplicial else _sampler(sampling_method, d)

    def sample(count, found):
        points = _nm.asarray(draw(count, d), dtype=_nm.float64)
        points = [[x * (hi - lo) + lo for x, (lo, hi) in zip(p, limits, strict=True)] for p in points.tolist()] + found
        return points if o.get("infty_constraints", True) else [p for p in points if holds(_nm.asarray(p))]

    def values(points):
        points = [points[i] for i in range(len(points))]
        feasible = [holds(x) for x in points]
        found = iter(mapper(objective, [x.copy() for x, ok in zip(points, feasible, strict=True) if ok]))
        return [float(next(found)) if ok else None for ok in feasible]

    counts = {"nlfev": 0, "nljev": 0, "nlhev": 0}

    def local(x, lb, ub):
        if "bounds" in taken:
            minimizer["bounds"] = list(zip(lb, ub, strict=True))
        result = _base.minimize(target, x, **minimizer)
        counts["nlfev"] += result.nfev
        counts["nljev"] += result.get("njev", 0)
        counts["nlhev"] += result.get("nhev", 0)
        fun = _nm.asarray(result.fun).ravel()[0].item()
        return result.x, fun

    try:
        xl, funl, lowest, nit, nfev, sampled, stop = _optimize.shgo(
            values, local, lower, upper, _count(n), _count(iters), _count(o.get("maxiter")), _count(o.get("maxfev")),
            _count(o.get("maxev")), None if o.get("maxtime") is None else float(o["maxtime"]),
            None if f_min is None else float(f_min), float(f_tol),
            None if growth is None else _math.floor(growth), bool(o.get("minimize_every_iter", True)),
            max(int(o.get("local_iter") or 0), 0), None if simplicial else sample)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    least = min(funl[:1] + ([] if lowest is None else [lowest[1]]), default=None)
    if f_min and least is not None and least <= f_min and abs((least - f_min) / f_min) >= 2 * f_tol:
        _warnings.warn(f"A much lower value than expected f* = {f_min} was found f_lowest = {least}", stacklevel=2)
    result = _base.OptimizeResult(nit=nit, **counts)
    if xl:
        result.xl = _nm.asarray(xl)
        result.funl = _nm.asarray(funl)
        result.x = result.xl[0].copy()
        result.fun = funl[0]
        result.nfev = nfev + counts["nlfev"]
        result.success = not stop and not _math.isnan(funl[0])
        result.message = ("Optimization terminated successfully." if result.success else
                          "Sampling stopped before a stopping criterion was met." if stop else
                          "Every local minimization gave NaN.")
    else:
        result.x = None if lowest is None else _nm.asarray(lowest[0])
        result.fun = None if lowest is None else lowest[1]
        result.nfev = nfev
        result.tnev = sampled
        result.success = False
        result.message = f"Failed to find a feasible minimizer point. Lowest sampling point = {result.fun}"
    return result
