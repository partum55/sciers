"""The global optimizers, against SciPy. A seed gives the same random numbers in both, so the runs are compared whole."""

import numers as nm
import numpy as np
import pytest
import sciers.optimize as ours
import scipy.optimize as theirs


def waves(x):
    """Many local minima; the same sum for NumPy and for numers."""
    x = np.asarray(x)
    return float(((x - 0.3) ** 2).sum() + 0.1 * np.sin(20 * x).sum())


def columns(x):
    x = np.asarray(x)
    return ((x - 0.3) ** 2).sum(0) + 0.1 * np.sin(20 * x).sum(0)


BOUNDS = [(-2, 2)] * 3
RULES = [f"{rule}{crossover}" for rule in ("best1", "rand1", "randtobest1", "currenttobest1", "best2", "rand2")
         for crossover in ("bin", "exp")]


def same(a, b):
    assert (a.nit, a.nfev, a.success, a.message) == (b.nit, b.nfev, b.success, b.message)
    np.testing.assert_allclose(np.asarray(a.x), b.x, atol=1e-7)
    np.testing.assert_allclose(a.fun, b.fun, rtol=1e-12)


def both(func=waves, bounds=BOUNDS, **kwargs):
    a = ours.differential_evolution(func, bounds, **kwargs)
    b = theirs.differential_evolution(func, bounds, **kwargs)
    same(a, b)
    return a, b


@pytest.mark.parametrize("strategy", RULES)
@pytest.mark.parametrize("updating", ["immediate", "deferred"])
def test_de_strategies(strategy, updating):
    a, b = both(strategy=strategy, updating=updating, rng=3, maxiter=15, polish=False)
    np.testing.assert_allclose(np.asarray(a.population), b.population, atol=1e-12)


@pytest.mark.parametrize("options", [
    {"rng": 1},
    {"seed": 5},
    {"rng": 1, "init": "random", "popsize": 5},
    {"rng": 2, "x0": [0.1, 0.1, 0.1], "maxiter": 3, "mutation": 0.6, "recombination": 0.9},
    {"rng": 4, "tol": 0.0, "atol": 0.05},
])
def test_de_options(options):
    both(**options)


def test_de_vectorized():
    both(columns, rng=1, vectorized=True, updating="deferred")


def test_de_callable_strategy_and_workers():
    def strategy(candidate, population, rng=None):
        i = rng.permutation(len(population))[:3]
        return population[i[0]] + 0.5 * (population[i[1]] - population[i[2]])

    both(strategy=strategy, rng=9, polish=False, maxiter=10)
    with pytest.warns(UserWarning, match="overridden"):
        both(rng=9, workers=map, maxiter=10)


def test_de_generator_is_advanced():
    g, h = np.random.default_rng(11), np.random.default_rng(11)
    a = ours.differential_evolution(waves, BOUNDS, rng=g, polish=False, maxiter=5)
    b = theirs.differential_evolution(waves, BOUNDS, rng=h, polish=False, maxiter=5)
    same(a, b)
    assert g.random() == h.random()


def constraint(module, kind):
    return {"linear": lambda: module.LinearConstraint([[1, 1, 1]], -np.inf, 0.2),
            "nonlinear": lambda: module.NonlinearConstraint(lambda x: x[0] ** 2 + x[1] ** 2, -np.inf, 0.3),
            "bounds": lambda: module.Bounds([-1, -1, -1], [0.1, 0.1, 0.1])}[kind]()


@pytest.mark.parametrize("kind", ["linear", "nonlinear", "bounds"])
@pytest.mark.parametrize("updating", ["immediate", "deferred"])
def test_de_constraints(kind, updating):
    kwargs = {"rng": 7, "updating": updating, "polish": False, "maxiter": 40}
    a = ours.differential_evolution(waves, BOUNDS, constraints=constraint(ours, kind), **kwargs)
    b = theirs.differential_evolution(waves, BOUNDS, constraints=constraint(theirs, kind), **kwargs)
    same(a, b)
    np.testing.assert_allclose(a.maxcv, b.maxcv, atol=1e-12)


def test_de_callback():
    logs = []
    for module in (ours, theirs):
        logs.append([])

        def stop(intermediate_result):
            logs[-1].append((intermediate_result.nit, intermediate_result.nfev, intermediate_result.fun,
                        intermediate_result.convergence))
            if intermediate_result.nit == 4:
                raise StopIteration

        r = module.differential_evolution(waves, BOUNDS, rng=2, callback=stop, polish=False)
        assert not r.success and r.message == "callback function requested stop early"
    np.testing.assert_allclose(logs[0], logs[1], rtol=1e-10)


def test_de_integers_stay_within_bounds():
    # SciPy scales integers by the bounds as given, and returns 4 here.
    r = ours.differential_evolution(lambda x: -x[0], [(-3, 3.7)], integrality=[True], rng=1)
    assert r.x[0] == 3
    r = ours.differential_evolution(waves, BOUNDS, integrality=[True, False, True], rng=2)
    assert r.success and all(float(v).is_integer() for v in (r.x[0], r.x[2]))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("updating", ["immediate", "deferred"])
def test_de_without_a_finite_value(value, updating):
    r = ours.differential_evolution(lambda x: value, BOUNDS, updating=updating, maxiter=3, rng=0)
    assert not r.success and r.nit == 3


def test_de_nan_is_never_the_best():
    r = ours.differential_evolution(lambda x: float("nan") if x[0] < 0 else waves(x), BOUNDS, rng=0)
    assert r.success and r.x[0] >= 0 and np.isfinite(r.fun)


def test_de_errors():
    for kwargs, match in [({"strategy": "nope"}, "valid mutation strategy"), ({"mutation": 3}, "mutation constant"),
                          ({"init": "nope"}, "initialization"), ({"init": nm.zeros((3, 3))}, "S > 4"),
                          ({"x0": [9, 0, 0]}, "outside the specified bounds")]:
        with pytest.raises(ValueError, match=match):
            ours.differential_evolution(waves, BOUNDS, **kwargs)
    with pytest.raises(ValueError, match="bounds should be"):
        ours.differential_evolution(waves, [(0, np.inf)])
    with pytest.raises(RuntimeError, match="must return a scalar"):
        ours.differential_evolution(lambda x: x, BOUNDS)
    with pytest.raises(ZeroDivisionError):
        ours.differential_evolution(lambda x: 1 / 0, BOUNDS)


@pytest.mark.parametrize("init", ["sobol", "halton"])
def test_de_quasi_random_population(init):
    result = ours.differential_evolution(lambda x: ((x - 0.3) ** 2).sum(), [(-1, 1)] * 3, init=init, rng=1)
    assert result.success
    np.testing.assert_allclose(result.x.tolist(), 0.3, atol=1e-6)


@pytest.mark.parametrize("options", [
    {"rng": 1}, {"rng": 2, "no_local_search": True}, {"seed": 3}, {"rng": 4, "maxfun": 500},
    {"rng": 7, "x0": [1.0, 2.0, 1.0], "initial_temp": 100.0, "visit": 2.0, "accept": -10.0},
    {"rng": 9, "minimizer_kwargs": {"method": "Nelder-Mead", "bounds": BOUNDS}},
])
def test_dual_annealing(options):
    a = ours.dual_annealing(waves, BOUNDS, maxiter=50, **options)
    b = theirs.dual_annealing(waves, BOUNDS, maxiter=50, **options)
    assert (a.success, a.message, a.nit) == (b.success, b.message, b.nit)
    # Jumps of up to 1e8 folded back into the bounds amplify the rounding of exp and log.
    np.testing.assert_allclose(np.asarray(a.x), b.x, atol=1e-5)
    np.testing.assert_allclose(a.fun, b.fun, rtol=1e-5)


def test_dual_annealing_callback_and_errors():
    seen = []

    def stop(x, value, context):
        seen.append(context)
        return True

    r = ours.dual_annealing(waves, BOUNDS, rng=3, callback=stop)
    assert not r.success and seen == [0] and "stop early" in r.message[0]
    for kwargs, match in [({"restart_temp_ratio": 1.0}, "ratio"), ({"x0": [0.0]}, "does not match"),
                          ({"initial_temp": -1.0}, "positive")]:
        with pytest.raises(ValueError, match=match):
            ours.dual_annealing(waves, BOUNDS, **kwargs)
    for bounds in ([(0, np.inf)], [(1, 1)], [(np.nan, 1)]):
        with pytest.raises(ValueError, match=r"ounds"):
            ours.dual_annealing(waves, bounds)
    assert ours.dual_annealing(waves, BOUNDS, maxiter=0, rng=0).nit == 0


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_dual_annealing_without_a_finite_value(value):
    with pytest.raises(ValueError, match="Stopping algorithm"):
        ours.dual_annealing(lambda x: value, BOUNDS, rng=0)


def test_dual_annealing_nan_is_never_the_best():
    r = ours.dual_annealing(lambda x: float("nan") if x[0] < 0 else waves(x), BOUNDS, rng=0, maxiter=100)
    assert np.isfinite(r.fun) and r.x[0] >= 0


@pytest.mark.parametrize("options", [
    {"rng": 1}, {"seed": 2, "niter": 60, "T": 0.0, "interval": 10}, {"rng": 4, "niter_success": 5},
    {"rng": 4, "niter": 0}, {"rng": 5, "minimizer_kwargs": {"method": "Nelder-Mead"}, "stepsize": 2.0, "interval": 5},
])
def test_basinhopping(options):
    a = ours.basinhopping(waves, [1.0, -2.0], **options)
    b = theirs.basinhopping(waves, [1.0, -2.0], **options)
    assert (a.success, a.message, a.nit, sorted(a)) == (b.success, b.message, b.nit, sorted(b))
    np.testing.assert_allclose(np.asarray(a.x), b.x, atol=1e-5)
    np.testing.assert_allclose(a.fun, b.fun, rtol=1e-7)


class Step:
    def __init__(self):
        self.stepsize, self.rng = 0.7, np.random.default_rng(1)

    def __call__(self, x):
        return np.asarray(x) + self.rng.uniform(-self.stepsize, self.stepsize, x.shape)


def test_basinhopping_hooks():
    seen = []
    for module in (ours, theirs):
        step, log = Step(), []
        seen.append((step, log))

        def inside(f_new, x_new, f_old, x_old):
            return bool(np.abs(np.asarray(x_new)).max() < 3)

        def stop(x, value, accepted):
            seen[-1][1].append((round(float(value), 6), bool(accepted)))
            return len(seen[-1][1]) == 8

        module.basinhopping(waves, [1.0, 1.0], take_step=step, accept_test=inside, callback=stop, rng=2, interval=3)
    assert seen[0][1] == seen[1][1] and seen[0][0].stepsize == seen[1][0].stepsize


def test_basinhopping_forced():
    def force(*, res_new, res_old):
        return "force accept"

    a = ours.basinhopping(waves, [1.0, 1.0], accept_test=force, rng=2, niter=10)
    b = theirs.basinhopping(waves, [1.0, 1.0], accept_test=force, rng=2, niter=10)
    np.testing.assert_allclose(np.asarray(a.x), b.x, atol=1e-5)
    with pytest.raises(ValueError, match="force accept"):
        ours.basinhopping(waves, [1.0], accept_test=lambda **kwargs: None, niter=1)
    for kwargs in ({"take_step": 1}, {"accept_test": 1}):
        with pytest.raises(TypeError, match="callable"):
            ours.basinhopping(waves, [1.0], **kwargs)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_basinhopping_without_a_finite_value(value):
    r = ours.basinhopping(lambda x: value, [1.0, 1.0], niter=3, rng=0)
    assert not r.success


def bumps(x, shift=0.0):
    x = np.asarray(x)
    return float(((x - 0.33 - shift) ** 2).sum() + np.cos(7 * x).sum())


@pytest.mark.parametrize("ranges, kwargs", [
    ([(-2, 2)], {}), ([(-2, 2), slice(-1, 1, 0.25)], {}),
    ([(-2, 2, 5j), slice(-1, 1, 4j), (0, 1)], {"args": (0.1,), "Ns": 6, "finish": None}),
])
def test_brute(ranges, kwargs):
    a = ours.brute(bumps, ranges, full_output=1, **kwargs)
    b = theirs.brute(bumps, ranges, full_output=1, **kwargs)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(np.asarray(x), y, atol=1e-6)
    np.testing.assert_allclose(np.asarray(ours.brute(bumps, ranges, **kwargs)), b[0], atol=1e-6)


def test_brute_finish_and_nan():
    a = ours.brute(bumps, [(-2, 2)] * 2, finish=ours.minimize, full_output=1)
    b = theirs.brute(bumps, [(-2, 2)] * 2, finish=theirs.minimize, full_output=1)
    np.testing.assert_allclose(np.asarray(a[0]), b[0], atol=1e-5)
    x, value, *_ = ours.brute(lambda x: float("nan") if x[0] < 0 else bumps(x), [(-2, 2)], finish=None, full_output=1)
    assert x >= 0 and np.isfinite(value)
    with pytest.raises(ValueError, match="more than 40"):
        ours.brute(bumps, [(0, 1)] * 41)


def styblinski(x):
    x = np.asarray(x)
    return float(0.5 * np.sum(x**4 - 16 * x**2 + 5 * x))


@pytest.mark.parametrize("options", [
    {}, {"locally_biased": False}, {"maxiter": 3}, {"maxfun": 57}, {"eps": -1e-3}, {"vol_tol": 1e-3},
    {"len_tol": 1e-2}, {"f_min": -117.5, "f_min_rtol": 1e-2}, {"maxiter": 0, "maxfun": 300}])
def test_direct(options):
    bounds = [(-4 - 0.1 * i, 5 + 0.3 * i) for i in range(3)]
    seen = [], []
    for log, lib in zip(seen, (ours, theirs)):
        def fun(x, log=log):
            log.append(np.asarray(x).tolist())
            return styblinski(x)
        log.append(lib.direct(fun, bounds, **options))
    (*points, a), (*expected, b) = seen
    assert points == expected
    assert (a.status, a.success, a.message, a.nfev, a.nit, a.fun) == (
        b.status, b.success, b.message, b.nfev, b.nit, b.fun)
    np.testing.assert_array_equal(np.asarray(a.x), b.x)


def test_direct_callback_args_and_errors():
    best = []
    r = ours.direct(lambda x, c: float(((np.asarray(x) - c) ** 2).sum()), ours.Bounds([-1, -1], [2, 2]), args=(0.3,),
                    callback=lambda x: best.append(np.asarray(x).tolist()), maxiter=5)
    assert len(best) == r.nit - 2 and best[-1] == r.x.tolist()
    for bounds, options in (([(1, 0)], {}), ([(0, None)], {}), ([(0, 1)], {"maxfun": -1}), ([(0, 1)], {"len_tol": 2}),
                            ([(0, 1)], {"locally_biased": 1}), ("ab", {}), ([], {})):
        with pytest.raises(ValueError):
            ours.direct(styblinski, bounds, **options)
    # Never a number: no success.
    assert not ours.direct(lambda x: float("nan"), [(0, 1)] * 2, len_tol=1e-2).success


def bowl(x):
    x = np.asarray(x)
    return float(((x - 0.31) ** 2).sum())


# Where each iteration halves the whole box, or one triangulates it, the vertices are those of SciPy. The local
# minima then agree as far as the local searches do.
@pytest.mark.parametrize("function, bounds, options", [
    (bowl, [(-2, 3)] * 2, {}),
    (bowl, [(-2, 3)] * 3, {"n": None, "iters": 2}),
    (styblinski, [(-5, 4)] * 3, {}),
    (waves, [(-2, 2)] * 2, {"n": None, "iters": 3}),
    (bowl, [(1, 4), (None, None)], {}),
    (bowl, [(-2, 3)] * 2, {"constraints": {"type": "ineq", "fun": lambda x: x[0] + x[1] - 1}}),
    (bowl, [(-2, 3)] * 2, {"minimizer_kwargs": {"method": "L-BFGS-B"}, "n": 4}),
    (waves, [(-2, 2)] * 2, {"sampling_method": "sobol", "n": 50}),
    (waves, [(-2, 2)] * 2, {"sampling_method": "halton", "n": 30, "iters": 3}),
    (styblinski, [(-5, 4)] * 3, {"sampling_method": "halton", "iters": 2}),
    (bowl, [(-2, 3)], {"sampling_method": "halton", "n": 9}),
    (bowl, [(-2, 3)] * 2, {"sampling_method": lambda n, d: np.random.default_rng(1).random((n, d)), "n": 20}),
    (bowl, [(-2, 3)] * 2, {"sampling_method": "sobol", "options": {"infty_constraints": False},
                           "constraints": {"type": "ineq", "fun": lambda x: x[0] + x[1] - 1}}),
])
def test_shgo(function, bounds, options):
    a, b = (lib.shgo(function, bounds, **options) for lib in (ours, theirs))
    assert (a.success, a.nit, len(a.xl), a.message) == (b.success, b.nit, len(b.xl), b.message)
    np.testing.assert_allclose(a.fun, b.fun, atol=1e-7)
    np.testing.assert_allclose(np.sort(np.asarray(a.funl)), np.sort(b.funl), atol=1e-6)


def test_shgo_ends_and_says_what_is_missing():
    box = [(-1, 2)] * 2
    calls = []
    r = ours.shgo(lambda x: calls.append(1) or bowl(x), box, iters=3, workers=map)
    assert r.success and r.nfev == len(calls)
    for value in (float("nan"), float("inf")):
        r = ours.shgo(lambda x, value=value: value, box, options={"f_min": -1.0})
        assert not r.success
    r = ours.shgo(bowl, box, constraints={"type": "ineq", "fun": lambda x: -1.0}, options={"maxev": 40})
    assert not r.success and r.x is None
    with pytest.raises(NotImplementedError):
        ours.shgo(bowl, box, options={"symmetry": True})
    with pytest.raises(ValueError):
        ours.shgo(bowl, box, sampling_method="other")
    with pytest.raises(ValueError):
        ours.shgo(bowl, [(1, 0)])
    with pytest.raises(ValueError):
        ours.shgo(bowl, [(0, 1)] * 20)
