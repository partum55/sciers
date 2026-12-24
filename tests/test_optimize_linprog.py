import warnings

import numers as nm
import numpy as np
import pytest
import sciers.optimize as opt
import sciers.sparse as sp
import scipy.optimize as so

inf = float("inf")


def problem(rng, kind):
    """A small LP with a point in it, which may be unbounded; ``infeasible`` ones may have none."""
    m, n = int(rng.integers(1, 12)), int(rng.integers(1, 12))
    A = rng.integers(-4, 5, (m, n)) * (rng.random((m, n)) < 0.6) * 1.0
    if kind == "real":
        A *= rng.random((m, n)) * 10.0 ** rng.integers(-2, 3, (m, 1))
    x = rng.integers(-2, 3, n) * 1.0
    slack = rng.integers(0, 3, m) * 1.0  # zeros make degenerate vertices
    if kind == "infeasible":
        slack -= 2
    k = int(rng.integers(0, m + 1))
    lb = np.where(rng.random(n) < 0.2, -inf, np.minimum(x, rng.integers(-4, 1, n)))
    ub = np.where(rng.random(n) < 0.4, inf, np.maximum(x, rng.integers(0, 5, n)))
    c = rng.integers(-4, 5, n) * 1.0
    return c, A[:k], A[:k] @ x + slack[:k], A[k:], A[k:] @ x, np.c_[lb, ub]


def certifies(r, c, A_ub, b_ub, A_eq, b_eq, bounds):
    """Whether ``x`` with the marginals is optimal: a test of the marginals that holds though they are not unique."""
    x, y, z = (np.asarray(v) for v in (r.x, r.ineqlin.marginals, r.eqlin.marginals))
    low, high = np.asarray(r.lower.marginals), np.asarray(r.upper.marginals)
    lb, ub = bounds.T
    tol = 1e-7 * (1 + max(np.abs(v).max(initial=0) for v in (y, z, low, high)))
    assert (A_ub @ x <= b_ub + tol).all()
    np.testing.assert_allclose(A_eq @ x, b_eq, atol=tol)
    assert (x >= lb - tol).all() and (x <= ub + tol).all()
    np.testing.assert_allclose(c, A_ub.T @ y + A_eq.T @ z + low + high, atol=tol)
    assert (y <= tol).all() and (low >= -tol).all() and (high <= tol).all()
    np.testing.assert_allclose(y * (b_ub - A_ub @ x), 0, atol=10 * tol)
    np.testing.assert_allclose(low[low != 0] * (x - lb)[low != 0], 0, atol=10 * tol)
    np.testing.assert_allclose(high[high != 0] * (ub - x)[high != 0], 0, atol=10 * tol)
    np.testing.assert_allclose(np.asarray(r.slack), b_ub - A_ub @ x, atol=tol)


@pytest.mark.parametrize("kind", ["integer", "real", "infeasible"])
@pytest.mark.parametrize("presolve", [True, False])
def test_linprog(kind, presolve):
    rng = np.random.default_rng(5)
    seen = set()
    for _ in range(300):
        c, A_ub, b_ub, A_eq, b_eq, bounds = data = problem(rng, kind)
        options = {"presolve": presolve}
        ref = so.linprog(c, A_ub, b_ub, A_eq, b_eq, bounds, options=options)
        r = opt.linprog(*(nm.asarray(v) for v in (c, A_ub, b_ub, A_eq, b_eq, bounds)), options=options)
        if ref.status == 4:  # HiGHS could not tell
            continue
        assert r.status == ref.status, (r.message, ref.message)
        seen.add(r.status)
        if r.status == 0:
            np.testing.assert_allclose(r.fun, ref.fun, atol=1e-7 * (1 + abs(ref.fun)))
            certifies(r, *data)
        else:
            assert r.x is None and r.fun is None
    assert seen >= ({0, 2} if kind == "infeasible" else {0, 3})


def test_linprog_sparse_and_larger():
    rng = np.random.default_rng(6)
    A = rng.random((150, 300)) * (rng.random((150, 300)) < 0.03)
    b = A @ rng.random(300)
    c = -rng.random(300)
    r = opt.linprog(nm.asarray(c), sp.csr_array(nm.asarray(A)), nm.asarray(b), bounds=(0, 1))
    ref = so.linprog(c, A, b, bounds=(0, 1))
    np.testing.assert_allclose(r.fun, ref.fun, rtol=1e-9)
    certifies(r, c, A, b, np.zeros((0, 300)), np.zeros(0), np.tile([0.0, 1.0], (300, 1)))


def test_linprog_badly_scaled():
    rng = np.random.default_rng(7)
    for _ in range(20):
        A = rng.random((20, 30)) * 10.0 ** rng.integers(-4, 5, (20, 1)) * 10.0 ** rng.integers(-3, 4, 30)
        b = A @ rng.random(30)
        c = -rng.random(30)
        r = opt.linprog(nm.asarray(c), nm.asarray(A), nm.asarray(b), bounds=(0, 1))
        ref = so.linprog(c, A, b, bounds=(0, 1))
        assert r.status == ref.status == 0
        np.testing.assert_allclose(r.fun, ref.fun, rtol=1e-6)


def test_linprog_methods_and_options():
    c, A, b = [-1.0, -2.0], [[1.0, 1.0], [1.0, 3.0]], [4.0, 6.0]
    for method in ("highs", "highs-ds", "highs-ipm"):
        assert opt.linprog(c, A, b, method=method).fun == pytest.approx(-5.0)
    for method in ("simplex", "revised simplex", "interior-point"):
        with pytest.warns(DeprecationWarning):
            assert opt.linprog(c, A, b, method=method).fun == pytest.approx(-5.0)
        with pytest.raises(NotImplementedError), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opt.linprog(c, A, b, method=method, callback=print)
    for options in ({"maxiter": 0}, {"time_limit": 0}):
        r = opt.linprog(c, A, b, options=options)
        assert (r.status, r.x) == (1, None)
    with pytest.warns(opt.OptimizeWarning):
        assert opt.linprog(c, A, b, options={"nothing": 1}).status == 0
    # 1e20 and more is infinite, as for HiGHS.
    assert opt.linprog([-1.0], bounds=(0, 1e30)).status == 3
    for args in (([],), ([float("nan")],), ([1.0, 1.0], [[1.0, 1.0]], [inf]), ([1.0], None, None, None, None, (0, 1, 2))):
        with pytest.raises(ValueError) as expected:
            so.linprog(*args)
        with pytest.raises(ValueError) as got:
            opt.linprog(*args)
        assert str(got.value) == str(expected.value)


@pytest.mark.parametrize("kinds", [(0, 2), (0, 4)], ids=["integer", "semi"])
@pytest.mark.parametrize("presolve", [True, False])
def test_milp(kinds, presolve):
    rng = np.random.default_rng(8)
    for _ in range(200):
        m, n = int(rng.integers(0, 6)), int(rng.integers(1, 8))
        A = rng.integers(-6, 7, (m, n)) * (rng.random((m, n)) < 0.7) * 1.0
        k = rng.integers(*kinds, n)
        activity = A @ rng.integers(-2, 3, n)
        low = np.where(rng.random(m) < 0.5, -inf, activity - rng.integers(0, 4, m))
        high = np.where((rng.random(m) < 0.5) & np.isfinite(low), inf, activity + rng.integers(0, 4, m))
        lb = np.where(k >= 2, rng.integers(0, 4, n), rng.integers(-4, 1, n)) * 1.0
        ub = lb + rng.integers(0, 7, n)
        c = rng.integers(-5, 6, n) * 1.0
        options = {"presolve": presolve, "mip_rel_gap": 0}
        ref = so.milp(c, integrality=k, bounds=so.Bounds(lb, ub), options=options,
                      constraints=so.LinearConstraint(A, low, high) if m else None)
        r = opt.milp(nm.asarray(c), integrality=nm.asarray(k), bounds=opt.Bounds(nm.asarray(lb), nm.asarray(ub)),
                     constraints=(nm.asarray(A), nm.asarray(low), nm.asarray(high)) if m else None, options=options)
        if "Solve error" in ref.message:
            continue
        assert r.status == ref.status, (r.message, ref.message)
        if r.status == 0:
            x = np.asarray(r.x)
            np.testing.assert_allclose(r.fun, ref.fun, atol=1e-6)
            np.testing.assert_allclose(r.fun, c @ x, atol=1e-9)
            off = (k >= 2) & (x == 0)
            assert ((x >= lb - 1e-6) & (x <= ub + 1e-6) | off).all()
            assert (A @ x >= low - 1e-6).all() and (A @ x <= high + 1e-6).all()
            whole = x[(k == 1) | (k == 3)]
            np.testing.assert_allclose(whole, np.round(whole), atol=1e-6)


def test_milp_limits():
    rng = np.random.default_rng(9)
    A = nm.asarray(rng.integers(1, 100, (20, 100)) * 1.0)
    c = nm.asarray(rng.integers(1, 100, 100) * -1.0)
    args = {"integrality": 1, "bounds": (0, 1), "constraints": (A, -inf, A.sum(1) // 2)}
    for options in ({"node_limit": 3}, {"time_limit": 0.05}):
        r = opt.milp(c, options={**options, "mip_rel_gap": 0}, **args)
        assert (r.status, r.success) == (1, False)
        if r.x is not None:
            assert r.mip_gap > 0 and r.mip_dual_bound <= r.fun
    best = opt.milp(c, options={"mip_rel_gap": 0}, **args)
    loose = opt.milp(c, options={"mip_rel_gap": 0.05}, **args)
    assert loose.mip_node_count < best.mip_node_count
    assert best.fun <= loose.fun <= best.fun + 0.05 * abs(best.fun)


def test_milp_special_cases():
    # A row that fixes a whole-number variable between two whole numbers.
    assert opt.milp([1.0, 0.0], integrality=[0, 1], bounds=opt.Bounds([0, -inf], [inf, inf]),
                    constraints=([[0.0, 1.0]], 0.5, 0.5)).status == 2
    assert opt.milp([-1.0], integrality=1, bounds=(2.2, 2.8)).status == 2
    assert opt.linprog([-1.0, -1.0], [[1.0, 1.0]], [1.5], integrality=[1, 0]).fun == -1.5
    for bad in ([], [float("nan")], [[1.0, 2.0], [3.0, 4.0]]):
        with pytest.raises(ValueError, match="`c` must be"):
            opt.milp(bad)


def test_milp_with_an_unbounded_direction_ends():
    # The relaxation grows without end in x0 and x5, and a dive that way never finds a whole point.
    inf = np.inf
    result = opt.linprog([0, 2, 5, 0, 0, 0], A_ub=[[0, 0, 0, 5, 2, 2], [0, 0, -1, 1, 0, 0]], b_ub=[-1, 0],
                        A_eq=[[-2, -2, -2, 2, 0, -2]], b_eq=[-2],
                        bounds=[(1, inf), (0, 1), (-5, 3), (0, 0), (0, inf), (-inf, 0)],
                        integrality=[1, 0, 0, 1, 1, 0], options={"time_limit": 20})
    assert result.status == 0
    assert result.fun == pytest.approx(0.0, abs=1e-9)


def test_milp_row_without_a_whole_point():
    # -2 x1 - 2 x3 = 5 has no whole solution, and the relaxation is unbounded.
    result = opt.linprog([5, 2, 0, -2], A_eq=[[0, -2, 0, -2]], b_eq=[5], bounds=[(0, 3), (-5, None), (0, None), (None, 1)],
                         integrality=[0, 1, 0, 1], options={"time_limit": 20})
    assert result.status == 2


def test_milp_rounds_rows_of_whole_variables():
    # -2 x1 + 2 x3 <= 1 is -x1 + x3 <= 0 for whole numbers; as it stands, the bound stays at -1.5 along a ray.
    result = opt.linprog([1, -1], A_ub=[[-2, 2], [-2, 0]], b_ub=[1, -2], integrality=[1, 1],
                         options={"time_limit": 20})
    assert result.status == 0
    assert result.fun == pytest.approx(0.0, abs=1e-9)
