"""``minimize(method='cobyqa')`` against SciPy.

The path of COBYQA turns on rounding where its trials lie symmetrically, in SciPy too, so that points are compared where
there are no such ties, and elsewhere only what is found.
"""

import math

import numers as nm
import numpy as np
import pytest
import sciers.optimize as oo
import scipy.optimize as so


def plain(x):
    return [float(v) for v in x.tolist()]


def quadratic(x):
    return sum((i + 1) * (v - 0.3 * i)**2 for i, v in enumerate(x))


def rosenbrock(x):
    return sum(100 * (x[i + 1] - x[i]**2)**2 + (1 - x[i])**2 for i in range(len(x) - 1))


def solve(lib, f, x0, constraints=(), bounds=None, **kwargs):
    xp = np if lib is so else nm

    def wrap(g):
        return lambda x: xp.asarray(g(plain(x)))

    built = []
    for con in constraints:
        if con[0] == "nl":
            built.append(lib.NonlinearConstraint(wrap(con[1]), *con[2:]))
        elif con[0] == "lin":
            built.append(lib.LinearConstraint(*con[1:]))
        else:
            built.append({"type": con[0], "fun": wrap(con[1])})
    return lib.minimize(lambda x: f(plain(x)), x0, method="cobyqa", constraints=built,
                        bounds=None if bounds is None else lib.Bounds(*bounds), **kwargs)


def both(*args, **kwargs):
    return solve(so, *args, **kwargs), solve(oo, *args, **kwargs)


SAME_PATH = {
    "one": (lambda x: (x[0] - 3)**4 + x[0], [0.3], {}),
    "target": (lambda x: x[0]**2, [500.0], {"options": {"f_target": 250}}),
    "maxfev": (rosenbrock, [-1.2, 1.0], {"options": {"maxfev": 7}}),
    "maxfev before the models": (rosenbrock, [-1.2, 1.0, 1.0], {"options": {"maxfev": 3}}),
    "maxiter": (rosenbrock, [-1.2, 1.0], {"options": {"maxiter": 9}}),
}


@pytest.mark.parametrize("name", SAME_PATH)
def test_same_path(name):
    f, x0, kwargs = SAME_PATH[name]
    theirs, ours = both(f, x0, **kwargs)
    assert (ours.nfev, ours.nit, ours.status, ours.success, ours.message) == (
        theirs.nfev, theirs.nit, theirs.status, theirs.success, theirs.message)
    np.testing.assert_allclose(ours.x.tolist(), theirs.x, rtol=1e-9, atol=1e-9)


FOUND = {
    "rosenbrock": (rosenbrock, [-1.2, 1.0], (), None),
    "rosenbrock of five": (rosenbrock, [-1.2, 1.0, 0.5, 2.0, -0.3], (), None),
    "quadratic": (quadratic, [1.0] * 5, (), None),
    "disc": (lambda x: x[0] * x[1], [0.0, 0.1], (("ineq", lambda x: 1 - x[0]**2 - x[1]**2), ("ineq", lambda x: x[1])),
             None),
    "vector": (lambda x: (x[0] - 1)**2 + (x[1] - 2.5)**2, [2.0, 0.0],
               (("ineq", lambda x: [x[0] - 2 * x[1] + 2, -x[0] - 2 * x[1] + 6, -x[0] + 2 * x[1] + 2]),
                ("ineq", lambda x: x)), None),
    "sphere": (sum, [1.0, 1.0, 1.0], (("eq", lambda x: x[0]**2 + x[1]**2 + x[2]**2 - 3),), None),
    "bounds": (quadratic, [1.0, 2.0, 3.0], (), ([-1, 1, -math.inf], [0.5, 4, 0.2])),
    "box": (rosenbrock, [0.1, 0.2, 0.3], (), ([-0.5] * 3, [0.7, 0.8, 0.9])),
    "fixed": (quadratic, [1.0, 2.0, 3.0, 4.0], (), ([-5, 0.5, -5, 2], [5, 0.5, 5, 2])),
    "equality": (quadratic, [2.0, -1.0, 3.0], (("lin", [[1.0, 1, 1]], 1.0, 1.0),), None),
    "inequalities": (quadratic, [5.0, 5.0, 5.0],
                     (("lin", [[1.0, 1, 1], [1.0, -1, 0]], [-math.inf, -1], [0.5, 1]),), None),
    "both kinds": (quadratic, [2.0, -1.0, 3.0],
                   (("lin", [[1.0, 1, 1]], 0, 2), ("nl", lambda x: [x[0] * x[1], x[2]], [-1, 0], [1, 2])), None),
    "bounds and curve": (rosenbrock, [0.0, 0.0], (("nl", lambda x: x[0]**2 + x[1]**2, -math.inf, 1.0),),
                         ([-2, -2], [0.6, 2])),
}


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("name", FOUND)
def test_found(name, scale):
    f, x0, constraints, bounds = FOUND[name]
    theirs, ours = both(f, x0, constraints, bounds, options={"scale": scale})
    assert ours.success and theirs.success
    assert ours.status == theirs.status == 0
    assert ours.maxcv < 1e-8
    if scale and name == "bounds and curve":
        # SciPy takes the violation of the curve at the scaled point, and stops short of the minimum.
        assert ours.fun == pytest.approx(0.16, abs=1e-8) and theirs.fun > 0.17
        return
    assert ours.fun == pytest.approx(theirs.fun, abs=1e-5)
    assert ours.nfev <= 1.5 * theirs.nfev + 10


def test_conflicting_constraints():
    theirs, ours = both(lambda x: x[0], [0.0], (("ineq", lambda x: 4 - x[0]), ("ineq", lambda x: x[0] - 5)))
    assert not ours.success and not theirs.success
    assert 0.5 <= ours.maxcv <= 1.0


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_values_that_are_not_numbers(bad):
    def f(x):
        return bad if x[0] > 0.5 else (x[0] - 1)**2 + x[1]**2

    theirs, ours = both(f, [0.0, 0.0])
    assert ours.success and theirs.success
    assert ours.x[0] <= 0.5 and ours.fun == pytest.approx(0.25, abs=0.02)


def test_fixed_variables_and_constraints():
    seen = []

    def constraint(x):
        seen.append(x.size)
        return x[0] + x[1] + x[2] - 1

    result = oo.minimize(lambda x: quadratic(plain(x)), [2.0, 7.0, 3.0], method="cobyqa",
                         bounds=[(None, None), (0.5, 0.5), (None, None)],
                         constraints=[{"type": "ineq", "fun": constraint}, oo.LinearConstraint([[0, 1, 1]], ub=1.0)])
    # The constraints are given all the variables.
    assert set(seen) == {3}
    assert result.success
    np.testing.assert_allclose(result.x.tolist(), [0.0, 0.5, 0.5], atol=1e-5)


def test_all_variables_fixed():
    result = oo.minimize(lambda x: quadratic(plain(x)), [2.0, 7.0], method="cobyqa", bounds=[(1, 1), (2, 2)])
    assert result.success and result.status == 2 and result.x.tolist() == [1.0, 2.0] and result.nfev == 1


@pytest.mark.parametrize("new", [False, True])
def test_callback(new):
    results = []
    for lib in (so, oo):
        seen = []

        def see(x, seen=seen):
            seen.append(plain(x))
            if len(seen) == 8:
                raise StopIteration

        def one(intermediate_result):
            see(intermediate_result.x)
            assert intermediate_result.fun >= 0

        r = lib.minimize(lambda x: quadratic(plain(x)), [1.0, 1.0], method="cobyqa",
                         callback=one if new else lambda x, see=see: see(x))
        results.append((r.status, r.success, r.nfev, seen))
    theirs, ours = results
    assert ours[:3] == theirs[:3]
    np.testing.assert_allclose(ours[3], theirs[3], atol=1e-9)


@pytest.mark.parametrize("x0", [[math.nan, 1.0], [math.inf, -math.inf]])
def test_starts_that_are_not_numbers(x0):
    for lib in (so, oo):
        try:
            result = lib.minimize(lambda x: sum(v * v for v in plain(x)), x0, method="cobyqa",
                                  options={"maxfev": 100})
        except ValueError:
            continue
        assert not result.success


@pytest.mark.parametrize("x0", [[1e300, 1.0], [1e-300, -0.0], [1e10, -1e10]])
def test_large_and_small_starts(x0):
    result = oo.minimize(lambda x: sum(v * v for v in plain(x)), x0, method="cobyqa", options={"maxfev": 300},
                         constraints={"type": "ineq", "fun": lambda x: 1e10 - x[0]})
    assert result.nfev <= 300


@pytest.mark.parametrize("call, error", [
    (lambda lib: lib.minimize(sum, [1.0], method="cobyqa", options={"maxfev": 0}), ValueError),
    (lambda lib: lib.minimize(sum, [1.0], method="cobyqa", options={"initial_tr_radius": -1}), ValueError),
    (lambda lib: lib.minimize(sum, [1.0], method="cobyqa", options={"initial_tr_radius": 1e-9}), ValueError),
    (lambda lib: lib.minimize(sum, [1.0], method="cobyqa", bounds=[(1, 0)]), ValueError),
    (lambda lib: lib.minimize(sum, [1.0], method="cobyqa", constraints={"type": "le", "fun": sum}), ValueError),
    (lambda lib: lib.minimize(sum, [1.0], method="cobyqa", callback=3), TypeError),
])
def test_errors(call, error):
    for lib in (so, oo):
        with pytest.raises(error):
            call(lib)


def test_exception_of_the_function():
    def f(x):
        raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        oo.minimize(f, [1.0], method="cobyqa")
