"""The global optimizers of ``scipy.optimize``.

``rng`` takes a generator of ``numers.random`` or of NumPy, or a seed for ``default_rng``; the older ``seed`` takes a
generator or a seed for ``RandomState``. Without either, the global state of ``numers.random`` is used. The streams are
those of NumPy and they are drawn from in SciPy's order, so a seed gives the run that SciPy would give.
"""

import inspect as _inspect
import math as _math
import multiprocessing as _multiprocessing
import warnings as _warnings

import numers as _nm

from .._rng import default_rng
from .._sciers import _optimize
from .._signature import signature as _signature
from . import _base

__all__ = ["basinhopping", "differential_evolution", "direct", "dual_annealing"]

_UNSET = object()

# The order of `Mutation` in the core.
_RULES = {"best1": 0, "rand1": 1, "randtobest1": 2, "currenttobest1": 3, "best2": 4, "rand2": 5}
_STRATEGIES = {name + crossover: (rule, crossover == "exp")
               for name, rule in _RULES.items() for crossover in ("bin", "exp")}


class _Draws:
    """A generator as the core draws from it."""

    def __init__(self, rng):
        self.rng = rng

    def uniform(self, n):
        return self.rng.uniform(size=n).tolist()

    def integers(self, high, n):
        draw = getattr(self.rng, "integers", None) or self.rng.randint
        return draw(high, size=n).tolist()

    def permutation(self, n):
        return self.rng.permutation(n).tolist()

    def normal(self, n):
        return self.rng.normal(size=n).tolist()


def _intermediate(callback):
    """``callback`` as a function of the intermediate result, whichever of the two signatures it has."""
    if callback is None:
        return None
    try:
        keyword = set(_signature(callback).parameters) == {"intermediate_result"}
    except (TypeError, ValueError):
        keyword = False
    if keyword:
        return lambda result: callback(intermediate_result=result)
    return lambda result: callback(result.x.copy(), result.convergence)


def _generator(rng, seed):
    if rng is not _UNSET:
        if seed is not _UNSET:
            raise TypeError("got multiple values for argument now known as `rng`. Specify one of `rng` or `seed`.")
        if rng is None or hasattr(rng, "uniform"):
            return _nm.random.default_rng() if rng is None else rng
        return default_rng(rng)
    if seed is _UNSET or seed is None:
        return _nm.random
    if hasattr(seed, "uniform"):
        return seed
    return _nm.random.RandomState(seed)


def _quasi_random(name, n, popsize, lower, upper, generator):
    """The first population of ``init='sobol'`` or ``'halton'``, as points of the unit cube."""
    from ..stats import qmc

    members = max(5, popsize * max(1, sum(a != b for a, b in zip(lower, upper, strict=True))))
    if name == "sobol":
        members = 1 << (members - 1).bit_length()
    # An engine cannot keep the global state of numers.random, so that gives it a seed.
    seed = int(generator.randint(2**31 - 1)) if generator is _nm.random else generator
    return (qmc.Sobol if name == "sobol" else qmc.Halton)(d=n, seed=seed).random(members)


def _finite_limits(bounds):
    """The lower and the upper limits as two lists."""
    wrong = "bounds should be a sequence containing finite real valued (min, max) pairs for each value in x"
    if isinstance(bounds, _base.Bounds):
        lb, ub = _nm.broadcast_arrays(_nm.atleast_1d(bounds.lb), _nm.atleast_1d(bounds.ub))
    else:
        limits = _nm.asarray(bounds, dtype=float)
        if limits.ndim != 2 or limits.shape[1] != 2:
            raise ValueError(wrong)
        lb, ub = limits[:, 0], limits[:, 1]
    if lb.ndim != 1 or not (_nm.isfinite(lb).all() and _nm.isfinite(ub).all()):
        raise ValueError(wrong)
    return lb.tolist(), ub.tolist()


class _Constraint:
    """One constraint as a function, and by how much points break it."""

    def __init__(self, constraint, x0):
        if isinstance(constraint, _base.NonlinearConstraint):
            def fun(x):
                return _nm.atleast_1d(constraint.fun(x))
        elif isinstance(constraint, _base.LinearConstraint):
            A = constraint.A if _base._issparse(constraint.A) else _nm.atleast_2d(constraint.A)

            def fun(x):
                y = A @ x
                return _nm.asarray(y)[:, 0] if x.ndim == 1 and y.ndim == 2 else y
        elif isinstance(constraint, _base.Bounds):
            def fun(x):
                return x
        else:
            raise ValueError("`constraint` of an unknown type is passed.")  # noqa: TRY004 (SciPy raises it)
        self.fun = fun
        self.num_constr = fun(x0).size
        self.lb, self.ub = (_nm.asarray(v, dtype=float) for v in (constraint.lb, constraint.ub))
        if self.lb.ndim == 0:
            self.lb = _nm.full(self.num_constr, self.lb)
        if self.ub.ndim == 0:
            self.ub = _nm.full(self.num_constr, self.ub)

    def violation(self, x):
        value = self.fun(_nm.asarray(x))
        try:
            low = _nm.maximum(self.lb - value.T, 0)
            high = _nm.maximum(value.T - self.ub, 0)
        except ValueError as error:
            raise RuntimeError(_WRONG_SHAPE) from error
        return (low + high).T


_WRONG_SHAPE = ("An array returned from a Constraint has the wrong shape. If `vectorized is False` the Constraint "
                "should return an array of shape (M,). If `vectorized is True` then the Constraint must return an "
                "array of shape (M, S), where S is the number of solution vectors and M is the number of constraint "
                "components in a given Constraint object.")


class _Evolution:
    """The problem as the core calls it."""

    def __init__(self, func, args, mapper, vectorized, constraints, strategy, rng, callback, disp, tol):
        self.func, self.args, self.mapper, self.vectorized = func, args, mapper, vectorized
        self.constraints, self.strategy, self.rng = constraints, strategy, rng
        self.callback, self.disp, self.tol = callback, disp, tol

    def one(self, x):
        return self.func(x, *self.args)

    def energies(self, points):
        count = points.shape[0]
        try:
            if self.vectorized:
                values = _nm.atleast_1d(self.func(points.T, *self.args))
            else:
                values = list(self.mapper(self.one, list(points)))
            values = _nm.asarray(values, dtype=float).squeeze()
        except (TypeError, ValueError) as error:
            raise RuntimeError("The map-like callable must be of the form f(func, iterable), returning a sequence of "
                               "numbers the same length as 'iterable'") from error
        if values.size != count:
            if self.vectorized:
                raise RuntimeError("The vectorized function must return an array of shape (S,) when given an array of "
                                   "shape (len(x), S)")
            raise RuntimeError("func(x, *args) must return a scalar value")
        return values.reshape(count)

    def violations(self, points):
        if not self.vectorized:
            return _nm.concatenate([self.violations_of(x, 1) for x in points], axis=0)
        return self.violations_of(points, points.shape[0])

    def violations_of(self, x, count):
        """``(count, M)``: the violations of one point, or of the rows of ``x``."""
        columns = []
        for constraint in self.constraints:
            c = constraint.violation(x.T).T
            if c.shape[-1] != constraint.num_constr or (count > 1 and c.shape[0] != count):
                raise RuntimeError(_WRONG_SHAPE)
            columns.append(c.reshape(count, constraint.num_constr).astype(float))
        return _nm.concatenate(columns, axis=1)

    def mutate(self, candidate, population):
        trial = _nm.asarray(self.strategy(candidate, population, rng=self.rng), dtype=float)
        if trial.shape != (population.shape[1],):
            raise RuntimeError("strategy must have signature f(candidate: int, population: np.ndarray, rng=None) "
                               "returning an array of shape (N,)")
        return trial

    def result(self, state, message, success):
        state = dict(state)
        convergence = state.pop("convergence")
        res = _base.OptimizeResult(x=state["x"], fun=state["fun"], nfev=state["nfev"], nit=state["nit"],
                                   message=message, success=success, population=state["population"],
                                   population_energies=state["population_energies"])
        if self.constraints:
            res.constr = [c.violation(res.x) for c in self.constraints]
            res.constr_violation = _nm.max(_nm.concatenate(res.constr))
            res.maxcv = res.constr_violation
            if res.maxcv > 0:
                res.success = False
        return res, convergence

    def generation(self, state):
        if self.disp:
            print(f"differential_evolution step {state['nit']}: f(x)= {state['fun']}")
        if self.callback is None:
            return False
        res, convergence = self.result(state, "in progress", True)
        res.convergence = self.tol / (convergence + 2.0**-52)
        try:
            return bool(self.callback(res))
        except StopIteration:
            return True


def differential_evolution(func, bounds, args=(), strategy="best1bin", maxiter=1000, popsize=15, tol=0.01,
                           mutation=(0.5, 1), recombination=0.7, seed=_UNSET, callback=None, disp=False, polish=True,
                           init="latinhypercube", atol=0, updating="immediate", workers=1, constraints=(), x0=None, *,
                           integrality=None, vectorized=False, rng=_UNSET):
    """The global minimum of ``func`` within ``bounds`` by differential evolution (Storn and Price).

    Each generation makes a trial vector for every member of a population of ``popsize * len(x)`` points and keeps it
    where it is better. It ends when the values agree to ``atol + tol * |mean|``. With ``polish`` the best member is
    then refined by L-BFGS-B, or by ``trust-constr`` under constraints. NaN, of the objective or of a constraint,
    counts as infinitely bad.
    """
    if not callable(strategy) and strategy not in _STRATEGIES:
        raise ValueError("Please select a valid mutation strategy")
    if updating not in ("immediate", "deferred"):
        raise ValueError("`updating` must be 'immediate' or 'deferred'")
    if workers != 1 and updating == "immediate":
        _warnings.warn("differential_evolution: the 'workers' keyword has overridden updating='immediate' to "
                       "updating='deferred'", UserWarning, stacklevel=2)
        updating = "deferred"
    if vectorized and workers != 1:
        _warnings.warn("differential_evolution: the 'workers' keyword overrides the 'vectorized' keyword",
                       stacklevel=2)
        vectorized = False
    if vectorized and updating == "immediate":
        _warnings.warn("differential_evolution: the 'vectorized' keyword has overridden updating='immediate' to "
                       "updating='deferred'", UserWarning, stacklevel=2)
        updating = "deferred"

    scales = _nm.atleast_1d(_nm.asarray(mutation, dtype=float)).tolist()
    if len(scales) > 2 or not scales:
        raise ValueError("`mutation` must be a number or a pair of numbers")
    lower, upper = _finite_limits(bounds)
    n = len(lower)

    if isinstance(init, str):
        if init not in ("latinhypercube", "sobol", "halton", "random"):
            raise ValueError("The population initialization method must be one of 'latinhypercube', 'sobol', 'halton' "
                             "or 'random', or an array of shape (S, N) where N is the number of parameters and S>5")
    else:
        init = _nm.asarray(init, dtype=float)
        if init.ndim != 2 or init.shape[1] != n or init.shape[0] < 5:
            raise ValueError("The population supplied needs to have shape (S, len(x)), where S > 4.")

    integral = []
    if integrality is not None:
        flags = _nm.broadcast_to(_nm.asarray(integrality).astype(bool), (n,)).tolist()
        integral = flags if any(flags) else []

    generator = _generator(rng, seed)
    if isinstance(init, str) and init in ("sobol", "halton"):
        init = (_quasi_random(init, n, max(int(popsize), 0), lower, upper, generator),)
    wrapped = []
    if constraints is not None:
        given = constraints if hasattr(constraints, "__len__") else [constraints]
        if len(given):
            middle = _nm.asarray([0.5 * (a + b) for a, b in zip(lower, upper, strict=True)])
            wrapped = [_Constraint(c, middle) for c in given]

    pool = None
    if callable(workers):
        mapper = workers
    elif workers == 1:
        mapper = map
    else:
        pool = _multiprocessing.Pool(None if int(workers) == -1 else int(workers))
        mapper = pool.map
    args = tuple(args)
    problem = _Evolution(func, args, mapper, vectorized, wrapped, strategy, generator,
                         _intermediate(callback), disp, tol)
    try:
        status, lower, upper, state = _optimize.differential_evolution(
            problem, _Draws(generator), lower, upper, None if callable(strategy) else _STRATEGIES[strategy],
            1000 if maxiter is None else max(int(maxiter), 0), max(int(popsize), 0), float(tol), float(atol),
            (scales[0], scales[-1]), float(recombination), init, updating == "deferred",
            None if x0 is None else _nm.asarray(x0, dtype=float).ravel().tolist(), integral, bool(vectorized),
            bool(wrapped), bool(disp) or callback is not None)
        message = ("Optimization terminated successfully.", "Maximum number of iterations has been exceeded.",
                   "callback function requested stop early")[status]
        result, _ = problem.result(state, message, status == 0)
        if polish and not (integral and all(integral)):
            _polish(result, problem, polish, lower, upper, integral, constraints)
    finally:
        if pool is not None:
            pool.terminate()

    if wrapped:
        result.constr = [c.violation(result.x) for c in wrapped]
        result.constr_violation = _nm.max(_nm.concatenate(result.constr))
        result.maxcv = result.constr_violation
        if result.maxcv > 0:
            result.success = False
            result.message = f"The solution does not satisfy the constraints, MAXCV = {result.maxcv}"
    return result


def _polish(result, problem, polish, lower, upper, integral, constraints):
    """Refines ``result`` in place by a local minimization; what is an integer stays."""
    lower, upper = _nm.asarray(lower), _nm.asarray(upper)
    for i, flag in enumerate(integral):
        if flag:
            lower[i] = upper[i] = result.x[i]
    method = "trust-constr" if problem.constraints else "L-BFGS-B"
    if problem.constraints and _nm.any(problem.violations_of(result.x, 1) > 0):
        _warnings.warn("differential evolution didn't find a solution satisfying the constraints, attempting to polish "
                       "from the least infeasible solution", UserWarning, stacklevel=3)
    if callable(polish):
        run, kwargs = polish, {"constraints": constraints}

        def one(x):
            return problem.func(x, *problem.args)
    else:
        run = _base.minimize
        kwargs = {"method": method}
        if problem.constraints:
            kwargs["constraints"] = constraints

        def one(x):
            if problem.vectorized:
                return problem.func(_nm.atleast_2d(x).T, *problem.args)
            return next(iter(problem.mapper(problem.one, [_nm.asarray(x)])))

        if problem.disp:
            print(f"Polishing solution with '{method}'")
    found = run(one, result.x.copy(), bounds=_base.Bounds(lb=lower, ub=upper), **kwargs)
    # SciPy's results are dictionaries too.
    if not (isinstance(found, dict) and {"x", "fun", "success"} <= found.keys()):
        raise ValueError("The result from a user defined polishing function should return an OptimizeResult.")
    result.nfev += found.get("nfev", 0)
    # A NaN passes neither comparison, so it is never taken.
    if found.fun < result.fun and found.success and _nm.all(found.x <= upper) and _nm.all(lower <= found.x):
        result.fun = found.fun
        result.x = found.x
        result.jac = found.get("jac", None)
        result.population_energies[0] = found.fun


_ANNEALING_MESSAGES = ("Maximum number of iteration reached",
                       "Callback function requested to stop early by returning True",
                       "Maximum number of function call reached during annealing",
                       "Maximum number of function call reached during local search",
                       "Maximum number of function call reached during dual annealing")


class _Annealing:
    """The problem as the core calls it."""

    def __init__(self, func, args, lower, upper, minimizer_kwargs, callback):
        self.func, self.args, self.callback = func, args, callback
        self.calls = 0
        kwargs = dict(minimizer_kwargs or {})
        kwargs.pop("args", None)
        if not kwargs:
            iterations = min(max(6 * len(lower), 100), 1000)
            kwargs = {"method": "L-BFGS-B", "options": {"maxiter": iterations},
                      "bounds": list(zip(lower, upper, strict=True))}
        else:
            for name, count in (("jac", 1), ("hess", 1), ("hessp", 2)):
                given = kwargs.get(name)
                if callable(given):
                    kwargs[name] = _with_args(given, args, count)
        self.kwargs = kwargs

    def energy(self, x):
        self.calls += 1
        value = self.func(x, *self.args)
        if value is None:
            raise ValueError("Objective function is returning None")
        return value

    def minimize(self, x):
        before = self.calls
        found = _base.minimize(self.energy, x, **self.kwargs)
        point = _nm.asarray(found.x, dtype=float).ravel()
        return (point, float(_nm.asarray(found.fun).item()), self.calls - before, found.get("njev", 0),
                found.get("nhev", 0))

    def found(self, x, value, context):
        return None if self.callback is None else self.callback(x, value, context)


def _with_args(f, args, count):
    """A derivative of ``count`` arguments with ``args`` after them."""
    if count == 1:
        return lambda x: f(x, *args)
    return lambda x, p: f(x, p, *args)


def dual_annealing(func, bounds, args=(), maxiter=1000, minimizer_kwargs=None, initial_temp=5230.0,
                   restart_temp_ratio=2e-5, visit=2.62, accept=-5.0, maxfun=1e7, seed=_UNSET, no_local_search=False,
                   callback=None, x0=None, *, rng=_UNSET):
    """The global minimum of ``func`` within finite ``bounds`` by dual annealing.

    Generalized simulated annealing, with a local minimization (L-BFGS-B, or as ``minimizer_kwargs`` say) from the
    points that improve on the best. ``callback(x, f, context)`` stops it by returning ``True``.
    """
    if isinstance(bounds, _base.Bounds):
        lower, upper = _nm.broadcast_arrays(_nm.atleast_1d(bounds.lb), _nm.atleast_1d(bounds.ub))
    else:
        pairs = _nm.asarray(bounds, dtype=float)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("Bounds do not have the same dimensions")
        lower, upper = pairs[:, 0], pairs[:, 1]
    lower, upper = lower.astype(float).tolist(), upper.astype(float).tolist()
    if x0 is not None:
        x0 = _nm.asarray(x0, dtype=float).ravel().tolist()
    problem = _Annealing(func, tuple(args), lower, upper, minimizer_kwargs, callback)
    calls = 2**62 if not maxfun < 2**62 else max(int(maxfun), 0)
    x, value, nit, nfev, njev, nhev, stop = _optimize.dual_annealing(
        problem, _Draws(_generator(rng, seed)), lower, upper, max(int(maxiter), 0), float(initial_temp),
        float(restart_temp_ratio), float(visit), float(accept), calls, bool(no_local_search), x0)
    return _base.OptimizeResult(success=stop == 0, status=0, x=x, fun=value, nit=nit, nfev=nfev, njev=njev, nhev=nhev,
                                message=[_ANNEALING_MESSAGES[stop]])


_BASIN_MESSAGES = ("requested number of basinhopping iterations completed successfully",
                   "success condition satisfied",
                   "callback function requested stop early byreturning True")


class _Displacement:
    """The default step: each variable moves uniformly by at most ``stepsize``."""

    def __init__(self, stepsize, rng):
        self.stepsize, self.rng = stepsize, rng

    def __call__(self, x):
        x += self.rng.uniform(-self.stepsize, self.stepsize, x.shape)
        return x


class _Hopping:
    """The problem as the core calls it. It keeps the results of the local minimizations that are still needed."""

    def __init__(self, func, shape, kwargs, take_step, accept_test, callback, disp, target, factor):
        self.func, self.shape, self.kwargs, self.callback, self.disp = func, shape, kwargs, callback, disp
        self.target, self.factor = target, factor
        self.take_step, self.accept_test = take_step, accept_test
        self.counts = {}
        self.last = self.incumbent = self.best = None
        self.step_number = 0
        if accept_test is not None:
            try:
                parameters = _signature(accept_test).parameters.values()
                self.new_signature = [(p.name, p.kind) for p in parameters] == [
                    (name, _inspect.Parameter.KEYWORD_ONLY) for name in ("res_new", "res_old")]
            except (TypeError, ValueError):
                self.new_signature = False

    def minimize(self, x):
        found = _base.minimize(self.func, x.reshape(self.shape), **self.kwargs)
        for name in ("nfev", "njev", "nhev"):
            if name in found:
                self.counts[name] = self.counts.get(name, 0) + found[name]
        if not found.success and self.disp:
            print("warning: basinhopping: local minimization failure")
        self.last = found
        value = _nm.asarray(found.fun).item()
        return _nm.asarray(found.x, dtype=float).ravel(), float(value), bool(found.success)

    def step(self, x):
        self.step_number += 1
        return _nm.asarray(self.take_step(x.reshape(self.shape).copy()), dtype=float).ravel()

    def adapt(self, rate, grow):
        if hasattr(self.take_step, "stepsize"):
            old = self.take_step.stepsize
            if grow:
                self.take_step.stepsize /= self.factor
            else:
                self.take_step.stepsize *= self.factor
            if self.disp:
                print(f"adaptive stepsize: acceptance rate {rate:f} target {self.target:f} new stepsize "
                      f"{self.take_step.stepsize:g} old stepsize {old:g}")

    def test(self):
        if self.accept_test is None:
            return 0
        new, old = self.last, self.incumbent
        if self.new_signature:
            verdict = self.accept_test(res_new=new, res_old=old)
        else:
            verdict = self.accept_test(f_new=new.fun, x_new=new.x, f_old=old.fun, x_old=old.x)
        if verdict == "force accept":
            return 2
        if verdict is None:
            raise ValueError("accept_tests must return True, False, or 'force accept'")
        return 0 if verdict else 1

    def lowest(self):
        self.best = self.last

    def found(self, accepted):
        first = self.incumbent is None
        previous = self.incumbent
        if accepted or first:
            self.incumbent = self.last
        if not first:
            report = getattr(self.take_step, "report", None)
            if report is not None:
                report(accepted, f_new=self.last.fun, x_new=self.last.x, f_old=previous.fun, x_old=previous.x)
        if self.disp:
            if first:
                print(f"basinhopping step 0: f {self.incumbent.fun:g}")
            else:
                print(f"basinhopping step {self.step_number}: f {self.incumbent.fun:g} trial_f {self.last.fun:g} "
                      f"accepted {accepted} lowest_f {self.best.fun:g}")
        if not callable(self.callback):
            return False
        shown = self.best if first else self.last
        stop = self.callback(shown.x, shown.fun, accepted)
        return False if first else stop


def basinhopping(func, x0, niter=100, T=1.0, stepsize=0.5, minimizer_kwargs=None, take_step=None, accept_test=None,
                 callback=None, interval=50, disp=False, niter_success=None, seed=_UNSET, *, rng=_UNSET,
                 target_accept_rate=0.5, stepwise_factor=0.9):
    """The global minimum of ``func`` by basin-hopping (Wales and Doye).

    ``niter`` times, a random step from the current point is followed by ``minimize`` with ``minimizer_kwargs``, and
    the minimum found is kept by the Metropolis criterion at temperature ``T``.
    """
    if target_accept_rate <= 0.0 or target_accept_rate >= 1.0:
        raise ValueError("target_accept_rate has to be in range (0, 1)")
    if stepwise_factor <= 0.0 or stepwise_factor >= 1.0:
        raise ValueError("stepwise_factor has to be in range (0, 1)")
    if take_step is not None and not callable(take_step):
        raise TypeError("take_step must be callable")
    if accept_test is not None and not callable(accept_test):
        raise TypeError("accept_test must be callable")
    if int(interval) < 1:
        raise ValueError("interval has to be positive")
    x0 = _nm.atleast_1d(_nm.asarray(x0, dtype=float))
    generator = _generator(rng, seed)
    step = take_step if take_step is not None else _Displacement(stepsize, generator)
    problem = _Hopping(func, x0.shape, dict(minimizer_kwargs or {}), step, accept_test, callback, disp,
                       target_accept_rate, stepwise_factor)
    niter = max(int(niter), 0)
    success_after = niter + 2 if niter_success is None else max(int(niter_success), 0)
    nit, failures, stop = _optimize.basinhopping(
        problem, _Draws(generator), x0.ravel().tolist(), niter, float(T), float(stepsize), int(interval),
        success_after, float(target_accept_rate), float(stepwise_factor))
    best = problem.best
    result = _base.OptimizeResult(minimization_failures=failures, **problem.counts)
    result.lowest_optimization_result = best
    result.x = _nm.asarray(best.x).copy()
    result.fun = best.fun
    result.message = [_BASIN_MESSAGES[stop]]
    result.nit = nit
    result.success = bool(best.success) and not _math.isnan(_nm.asarray(best.fun).item())
    return result


# What the status of `direct` means, from 1.
_DIRECT_MESSAGES = (
    "Number of function evaluations done is larger than maxfun={}",
    "Number of iterations is larger than maxiter={}",
    "The best function value found is within a relative error={} of the (known) global optimum f_min",
    "The volume of the hyperrectangle containing the lowest function value found is below vol_tol={}",
    "The side length measure of the hyperrectangle containing the lowest function value found is below len_tol={}",
)
_DIRECT_FAILURES = {-4: "There was an error in the creation of the sample points",
                    -6: "Maximum number of levels has been reached."}


def direct(func, bounds, *, args=(), eps=1e-4, maxfun=None, maxiter=1000, locally_biased=True, f_min=-_math.inf,
           f_min_rtol=1e-4, vol_tol=1e-16, len_tol=1e-6, callback=None):
    """The global minimum of ``func`` within finite ``bounds``, by DIRECT (Jones and coworkers) or DIRECT-L.

    The box is cut into thirds again and again where a hyperrectangle may hold the minimum, so a run has no random
    part. ``callback`` receives the best point after each iteration.
    """
    if not isinstance(bounds, _base.Bounds):
        if not isinstance(bounds, (list, tuple)):
            raise ValueError("bounds must be a sequence or instance of Bounds class")  # noqa: TRY004, as in SciPy
        limits = [(-_math.inf if lo is None else float(lo), _math.inf if hi is None else float(hi))
                  for lo, hi in bounds]
        bounds = _base.Bounds([lo for lo, _ in limits], [hi for _, hi in limits])
    lb, ub = _nm.broadcast_arrays(_nm.atleast_1d(_nm.asarray(bounds.lb, dtype=float)),
                                  _nm.atleast_1d(_nm.asarray(bounds.ub, dtype=float)))
    if not (lb < ub).all():
        raise ValueError("Bounds are not consistent min < max")
    if _nm.isinf(lb).any() or _nm.isinf(ub).any():
        raise ValueError("Bounds must not be inf.")
    for name, tol in (("vol_tol", vol_tol), ("len_tol", len_tol), ("f_min_rtol", f_min_rtol)):
        if tol < 0 or tol > 1:
            raise ValueError(f"{name} must be between 0 and 1.")
    if lb.size == 0:
        raise ValueError("DIRECT requires at least one dimension, got 0")
    if maxfun is None:
        maxfun = 1000 * lb.size
    for name, limit in (("maxfun", maxfun), ("maxiter", maxiter)):
        if not isinstance(limit, int):
            raise ValueError(f"{name} must be of type int.")  # noqa: TRY004, SciPy raises ValueError
        if limit < 0:
            raise ValueError(f"{name} must be > 0.")
    if not isinstance(locally_biased, bool):
        raise ValueError("locally_biased must be True or False.")  # noqa: TRY004, SciPy raises ValueError

    def fun(x):
        y = func(x, *args) if args else func(x)
        return _nm.asarray(y).item()

    x, value, status, nfev, nit = _optimize.direct(
        fun, callback, lb.tolist(), ub.tolist(), float(eps), maxfun, maxiter, locally_biased, float(f_min),
        float(f_min_rtol), float(vol_tol), float(len_tol))
    limit = (maxfun, maxiter, f_min_rtol, vol_tol, len_tol)
    message = _DIRECT_MESSAGES[status - 1].format(limit[status - 1]) if status > 0 else _DIRECT_FAILURES[status]
    # DIRECT takes NaN for +inf, so a run that never had a number must not report a success.
    success = status > 2 and value < _math.inf
    return _base.OptimizeResult(x=_nm.asarray(x), fun=value, status=status, success=success, message=message,
                                nfev=nfev, nit=nit)
