"""``minimize(method='cobyla')`` and ``fmin_cobyla`` against SciPy.

The path of COBYLA hangs on the last bit of a sum wherever the radius is halved, in SciPy too, so points and counts are
compared where no such tie comes up, and elsewhere only what is found.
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
    return lib.minimize(lambda x: f(plain(x)), x0, method="cobyla", constraints=built,
                        bounds=None if bounds is None else lib.Bounds(*bounds), **kwargs)


def both(*args, **kwargs):
    return solve(so, *args, **kwargs), solve(oo, *args, **kwargs)


SAME_PATH = {
    "quadratic": (quadratic, [1.0] * 5, (), {"tol": 1e-6}),
    "vector": (lambda x: (x[0] - 1)**2 + (x[1] - 2.5)**2, [2.0, 0.0],
               (("ineq", lambda x: [x[0] - 2 * x[1] + 2, -x[0] - 2 * x[1] + 6, -x[0] + 2 * x[1] + 2]),
                ("ineq", lambda x: x)), {"tol": 1e-5}),
    "conflict": (lambda x: x[0], [0.0], (("ineq", lambda x: 4 - x[0]), ("ineq", lambda x: x[0] - 5)),
                 {"options": {"catol": 0.4}}),
    "corner": (lambda x: x[0] + 2 * x[1], [0.0, 0.0],
               (("nl", lambda x: [x[0], x[1], x[0] + x[1]], [-1, -1, -1.5], math.inf),), {"tol": 1e-8}),
    "target": (lambda x: x[0]**2, [500.0], (), {"options": {"f_target": 250}}),
    "maxiter": (lambda x: 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2, [-1.2, 1.0], (), {"options": {"maxiter": 7}}),
}


@pytest.mark.parametrize("name", SAME_PATH)
def test_same_path(name):
    f, x0, constraints, kwargs = SAME_PATH[name]
    theirs, ours = both(f, x0, constraints, **kwargs)
    assert (ours.nfev, ours.status, ours.success, ours.message) == (theirs.nfev, theirs.status, theirs.success,
                                                                    theirs.message)
    np.testing.assert_allclose(ours.x.tolist(), theirs.x, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ours.maxcv, theirs.maxcv, atol=1e-9)


SPHERE = ("eq", lambda x: x[0]**2 + x[1]**2 + x[2]**2 - 3)
FOUND = {
    "circle": (lambda x: x[0]**2 + abs(x[1])**3, [4.95, 0.667],
               (("ineq", lambda x: x[0]**2 + x[1]**2 - 25), ("ineq", lambda x: 25 - x[0]**2 - x[1]**2)), None),
    "disc": (lambda x: x[0] * x[1], [0.0, 0.1], (("ineq", lambda x: 1 - x[0]**2 - x[1]**2), ("ineq", lambda x: x[1])),
             None),
    "sphere": (sum, [1.0, 1.0, 1.0], (SPHERE,), None),
    "bounds": (quadratic, [1.0, 2.0, 3.0], (), ([-1, 1, -math.inf], [0.5, 4, 0.2])),
    "bounds and curve": (lambda x: 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2, [0.0, 0.0],
                         (("nl", lambda x: x[0]**2 + x[1]**2, -math.inf, 1.0),), ([-2, -2], [0.6, 2])),
    "equality": (lambda x: x[0]**2 + abs(x[1])**3, [4.9, 0.6667], (("lin", [[1.0, 1.0]], 1.0, 1.0),), None),
    "inequalities": (quadratic, [5.0, 5.0, 5.0],
                     (("lin", [[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]], [-math.inf, -1], [0.5, 1]),), None),
    "both kinds": (quadratic, [2.0, -1.0, 3.0],
                   (("lin", [[1.0, 1.0, 1.0]], 0, 2), ("nl", lambda x: [x[0] * x[1], x[2]], [-1, 0], [1, 2])), None),
}


@pytest.mark.parametrize("name", FOUND)
def test_found(name):
    f, x0, constraints, bounds = FOUND[name]
    theirs, ours = both(f, x0, constraints, bounds, tol=1e-6)
    assert ours.success and theirs.success
    assert ours.maxcv < 1e-6
    assert ours.fun == pytest.approx(float(np.asarray(theirs.fun).item()), abs=1e-4)


def test_fixed_variables():
    seen = []

    def constraint(x):
        seen.append(x.size)
        return x[0] + x[1] + x[2] - 1

    result = oo.minimize(lambda x: quadratic(plain(x)), [2.0, 7.0, 3.0], method="cobyla", tol=1e-6,
                         bounds=[(None, None), (0.5, 0.5), (None, None)],
                         constraints=[{"type": "ineq", "fun": constraint}, oo.LinearConstraint([[0, 1, 1]], ub=1.0)])
    # The constraints are given all the variables.
    assert set(seen) == {3}
    reference = so.minimize(lambda x: quadratic([x[0], 0.5, x[1]]), [2.0, 3.0], method="slsqp", tol=1e-12,
                            constraints=[{"type": "ineq", "fun": lambda x: x[0] + 0.5 + x[1] - 1},
                                         {"type": "ineq", "fun": lambda x: 0.5 - x[1]}])
    assert result.success
    assert result.x[1] == 0.5
    np.testing.assert_allclose(result.x.tolist(), [reference.x[0], 0.5, reference.x[1]], atol=1e-5)


def test_all_variables_fixed():
    result = oo.minimize(lambda x: quadratic(plain(x)), [2.0, 7.0], method="cobyla", bounds=[(1, 1), (2, 2)],
                         constraints={"type": "ineq", "fun": lambda x: x[0]})
    assert result.success and result.x.tolist() == [1.0, 2.0] and result.nfev == 1


@pytest.mark.parametrize("new", [False, True])
def test_callback(new):
    results = []
    for lib in (so, oo):
        seen = []

        def see(x, seen=seen):
            seen.append(plain(x))
            if len(seen) == 3:
                raise StopIteration

        def one(intermediate_result):
            assert intermediate_result.nit >= 0 and intermediate_result.maxcv == 0
            see(intermediate_result.x)

        r = lib.minimize(lambda x: quadratic(plain(x)), [1.0, 1.0, 1.0], method="cobyla",
                         callback=one if new else lambda x, see=see: see(x))
        results.append((r.status, r.success, r.nfev, seen))
    (theirs, ours) = results
    assert ours[:3] == theirs[:3]
    np.testing.assert_allclose(ours[3], theirs[3], atol=1e-12)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_values_that_are_not_numbers(bad):
    def f(x):
        return bad if x[0] > 0.5 else (x[0] - 1)**2 + x[1]**2

    theirs, ours = both(f, [0.0, 0.0])
    assert ours.status == theirs.status == 0
    assert ours.x[0] <= 0.5
    assert ours.fun < f([0.0, 0.0])


@pytest.mark.parametrize("x0", [[math.nan, 1.0], [math.inf, -math.inf], [1e300, 1.0], [1e-300, -0.0]])
def test_strange_starts(x0):
    result = oo.minimize(lambda x: sum(v * v for v in plain(x)), x0, method="cobyla", options={"maxiter": 200},
                         constraints={"type": "ineq", "fun": lambda x: 1e10 - x[0]})
    assert result.nfev <= 200


def test_fmin_cobyla():
    constraints = [lambda x: 1 - x[0]**2 - x[1]**2, lambda x: x[1]]
    theirs = so.fmin_cobyla(lambda x: x[0] * x[1], [0.0, 0.1], constraints, rhoend=1e-7)
    ours = oo.fmin_cobyla(lambda x: x[0] * x[1], [0.0, 0.1], constraints, rhoend=1e-7)
    # The objective is flat along the circle: SciPy's own point moves by 1e-4 when `x0` moves by 1e-15.
    np.testing.assert_allclose(ours.tolist(), theirs, atol=5e-4)
    assert ours[0] * ours[1] == pytest.approx(theirs[0] * theirs[1], abs=1e-6)
    single = oo.fmin_cobyla(lambda x, a: (x[0] - a)**2, [0.0], lambda x: 1 - x[0], args=(3.0,), consargs=(),
                            rhoend=1e-7)
    # The default `catol` allows that much.
    assert single[0] == pytest.approx(1.0, abs=2e-4)


@pytest.mark.parametrize("call, error", [
    (lambda lib: lib.minimize(lambda x: x, [1.0, 2.0], method="cobyla"), ValueError),
    (lambda lib: lib.minimize(sum, [1.0], method="cobyla", options={"disp": 4}), ValueError),
    (lambda lib: lib.minimize(sum, [1.0], method="cobyla", bounds=[(1, 0)]), ValueError),
    (lambda lib: lib.minimize(sum, [1.0], method="cobyla", constraints={"type": "le", "fun": sum}), ValueError),
    (lambda lib: lib.fmin_cobyla(sum, [1.0], 3), TypeError),
])
def test_errors(call, error):
    for lib in (so, oo):
        with pytest.raises(error):
            call(lib)


def test_exception_of_the_function():
    def f(x):
        raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        oo.minimize(f, [1.0], method="cobyla")
