"""``least_squares(method='dogbox')`` and ``curve_fit`` with it against SciPy."""

import math

import numers as nm
import numpy as np
import pytest
import sciers.optimize as oo
import sciers.sparse as osp
import scipy.optimize as so
import scipy.sparse as sp


def problem(seed):
    """Residuals, their Jacobian, a start and bounds."""
    r = np.random.default_rng(seed)
    n = int(r.integers(1, 7))
    m = n + int(r.integers(0, 6))
    a, b = r.standard_normal((m, n)), r.standard_normal(m)

    def fun(x):
        return a @ x + 0.3 * np.sin(2 * (a @ x)) + 0.1 * np.resize(x, m)**3 - b

    def jac(x):
        j = a * (1 + 0.6 * np.cos(2 * (a @ x)))[:, None]
        for i in range(m):
            j[i, i % n] += 0.3 * x[i % n]**2
        return j

    lb, ub = -r.random(n) - 0.1, r.random(n) + 0.1
    lb[r.random(n) < 0.2] = -np.inf
    return fun, jac, np.clip(r.standard_normal(n), lb, ub), (lb.tolist(), ub.tolist())


def solve(lib, seed, how, bounded, **kwargs):
    fun, jac, x0, bounds = problem(seed)

    def convert(values):
        return values if lib is so else nm.asarray(values.tolist())

    def f(x):
        return convert(fun(np.array(x.tolist())))

    def dense(x):
        return convert(jac(np.array(x.tolist())))

    def sparse(x):
        return (sp if lib is so else osp).csr_array(dense(x))

    if bounded:
        kwargs["bounds"] = bounds
    else:
        x0 = x0 + 0.1
    jacobian = {"exact": dense, "differences": "2-point", "lsmr": dense, "sparse": sparse}[how]
    if how == "lsmr":
        kwargs["tr_solver"] = "lsmr"
    return lib.least_squares(f, x0.tolist(), jac=jacobian, method="dogbox", **kwargs)


@pytest.mark.parametrize("kwargs", [{}, {"x_scale": "jac"}])
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("how", ["exact", "differences", "lsmr", "sparse"])
@pytest.mark.parametrize("seed", range(6))
def test_as_scipy(seed, how, bounded, kwargs):
    theirs, ours = solve(so, seed, how, bounded, **kwargs), solve(oo, seed, how, bounded, **kwargs)
    assert (ours.nfev, ours.njev, ours.status, ours.success) == (theirs.nfev, theirs.njev, theirs.status, theirs.success)
    assert ours.active_mask.tolist() == theirs.active_mask.tolist()
    np.testing.assert_allclose(ours.x.tolist(), theirs.x, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ours.fun.tolist(), theirs.fun, rtol=1e-6, atol=1e-6)
    assert ours.cost == pytest.approx(theirs.cost, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy", "arctan"])
def test_losses(loss):
    for seed in range(6):
        theirs = solve(so, seed, "exact", True, loss=loss, f_scale=0.5)
        ours = solve(oo, seed, "exact", True, loss=loss, f_scale=0.5)
        assert (ours.nfev, ours.status) == (theirs.nfev, theirs.status)
        np.testing.assert_allclose(ours.x.tolist(), theirs.x, rtol=1e-5, atol=1e-5)


def test_start_on_a_bound():
    results = []
    for lib, xp in ((so, np), (oo, nm)):
        seen = []

        def f(x, xp=xp, seen=seen):
            seen.append(x.tolist())
            return xp.asarray([x[0] - 3, x[1] + 1])

        results.append((lib.least_squares(f, [2.0, -5.0], bounds=([0, -5], [2, 5]), method="dogbox"), seen))
    (theirs, sa), (ours, sb) = results
    # Not moved inside, as with 'trf'.
    assert sb[0] == sa[0] == [2.0, -5.0]
    assert ours.x.tolist() == theirs.x.tolist() == [2.0, -1.0]
    assert ours.active_mask.tolist() == [1, 0]
    assert (ours.nfev, ours.status) == (theirs.nfev, theirs.status)


def test_values_that_are_not_finite():
    for bad in (math.nan, math.inf):
        for lib, xp in ((so, np), (oo, nm)):
            r = lib.least_squares(lambda x, xp=xp, bad=bad: xp.asarray([bad if x[0] > 0.5 else x[0] - 1.0]), [0.0],
                                  jac=lambda x, xp=xp: xp.asarray([[1.0]]), method="dogbox", max_nfev=200)
            assert r.x[0] <= 0.5 and r.cost == pytest.approx(0.125, abs=1e-6)


@pytest.mark.parametrize("x0", [[1e300, 1.0], [1e-300, -0.0], [1e10, -1e10]])
def test_large_and_small_starts(x0):
    result = oo.least_squares(lambda x: x - 1.0, x0, method="dogbox", max_nfev=200)
    assert result.nfev <= 200


def stopper(after):
    """The costs that a callback sees, and the callback that stops after ``after`` of them."""
    seen = []

    def stop(intermediate_result):
        seen.append(intermediate_result.cost)
        if len(seen) == after:
            raise StopIteration

    return seen, stop


def test_callback():
    counts = []
    for lib in (so, oo):
        seen, stop = stopper(2)

        r = solve(lib, 3, "exact", True, callback=stop)
        counts.append((r.status, r.nfev, seen))
    assert counts[1][:2] == counts[0][:2]
    np.testing.assert_allclose(counts[1][2], counts[0][2], rtol=1e-8)


def test_curve_fit():
    t = np.linspace(0, 3, 30)
    y = 2.5 * np.exp(-1.3 * t) + 0.5 + 0.02 * np.sin(17 * t)

    def model(xp):
        return lambda t, a, b, c: a * xp.exp(-b * t) + c

    kwargs = {"bounds": ([0, 0, 0], [3, 2, 0.45]), "method": "dogbox"}
    p, cov = so.curve_fit(model(np), t, y, **kwargs)
    q, ours = oo.curve_fit(model(nm), t.tolist(), y.tolist(), **kwargs)
    np.testing.assert_allclose(q.tolist(), p, rtol=1e-6)
    np.testing.assert_allclose(ours.tolist(), cov, rtol=1e-5)
