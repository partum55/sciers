"""``sciers.optimize`` against ``scipy.optimize``: SLSQP, Powell, Newton-CG and linear least squares with bounds."""

import warnings

import numers as nm
import numpy as np
import pytest
import sciers.optimize as so
import scipy.optimize as sp

X0 = [-1.2, 1.0, 0.5]


def rosen(x):
    return float(sp.rosen(np.asarray(x)))


def rosen_der(x):
    return np.asarray(sp.rosen_der(np.asarray(x)))


def rosen_hess(x):
    return np.asarray(sp.rosen_hess(np.asarray(x)))


def both(*args, **kwargs):
    """The results of sciers and SciPy, where ``constraints`` may be a function of the module."""
    out = []
    for module in (so, sp):
        kw = dict(kwargs)
        if callable(kw.get("constraints")):
            kw["constraints"] = kw["constraints"](module)
        out.append(module.minimize(*args, **kw))
    return out


def agree(r, r2, x=1e-5, counts=("nit", "nfev", "njev")):
    np.testing.assert_allclose(np.asarray(r.x), r2.x, atol=x)
    assert isinstance(r.x, nm.Array)
    assert (r.success, r.status, r.message) == (r2.success, r2.status, r2.message)
    assert set(r) == set(r2)
    for key in counts:
        assert r.get(key) == r2.get(key), key


LINE = {"type": "eq", "fun": lambda x: x[0] + x[1] - 1}
LINE_JAC = LINE | {"jac": lambda x: [1.0, 1.0, 0.0]}
BALL = {"type": "ineq", "fun": lambda x: 1 - float(np.sum(np.asarray(x) ** 2))}
BOX = {"type": "ineq", "fun": lambda x, a: np.asarray(x) - a, "args": (0.1,)}


@pytest.mark.parametrize("kw", [
    {}, {"jac": rosen_der}, {"jac": "3-point"}, {"bounds": [(-1, 0.5)] * 3}, {"options": {"maxiter": 4}},
    {"options": {"ftol": 1e-10}, "jac": rosen_der}, {"tol": 1e-3, "jac": rosen_der}, {"options": {"eps": 1e-6}},
    {"constraints": LINE}, {"constraints": (LINE_JAC, BALL)}, {"constraints": [BALL, LINE], "jac": rosen_der},
    {"constraints": BOX, "bounds": [(None, 0.4), (None, None), (0, None)]},
    {"constraints": [LINE], "bounds": [(None, None), (0.4, 0.4), (0, None)]},
    {"constraints": [LINE_JAC], "bounds": [(None, None), (0.4, 0.4), (0, None)], "jac": rosen_der},
    {"constraints": {"type": "eq", "fun": lambda x: np.arange(4) + float(x[0])}},
    {"constraints": lambda m: m.LinearConstraint([[1, 1, 1], [1, -1, 0]], [0, -np.inf], [1, 0.1])},
    {"constraints": lambda m: m.LinearConstraint([1, 1, 1], 0.5, 0.5)},
    {"constraints": lambda m: [m.NonlinearConstraint(lambda x: float(np.sum(np.asarray(x) ** 2)), 0.5, 1), LINE]},
    {"constraints": lambda m: m.NonlinearConstraint(lambda x: np.asarray(x) ** 2, 0.1, [0.5, 0.6, np.inf],
                                                    jac=lambda x: 2 * np.diag(np.asarray(x)))},
])
def test_slsqp(kw):
    r, r2 = both(rosen, X0, method="SLSQP", **kw)
    if "maxiter" in kw.get("options", {}):
        assert r.status == 9
    agree(r, r2, 2e-5)
    np.testing.assert_allclose(np.asarray(r.jac), r2.jac, atol=1e-2)
    np.testing.assert_allclose(np.asarray(r.multipliers), r2.multipliers, atol=1e-3)


@pytest.mark.parametrize("n", [4, 15, 40])
def test_slsqp_quadratic(n):
    rng = np.random.default_rng(n)
    q, a, c = rng.normal(size=(n, n)), rng.normal(size=(n // 2, n)), rng.normal(size=n)
    r, r2 = both(lambda x: float(np.sum((q @ np.asarray(x)) ** 2) / 2 + c @ np.asarray(x)), np.zeros(n),
                 jac=lambda x: q.T @ (q @ np.asarray(x)) + c, bounds=[(-1, 1)] * n, tol=1e-10,
                 constraints={"type": "ineq", "fun": lambda x: a @ np.asarray(x) - 0.2, "jac": lambda x: a})
    assert r.success and r2.success
    np.testing.assert_allclose(np.asarray(r.x), r2.x, atol=1e-6)
    np.testing.assert_allclose(np.asarray(r.multipliers), r2.multipliers, atol=1e-5)


def test_slsqp_infeasible():
    def square(x):
        return float(x[0] ** 2 + x[1] ** 2)

    r, r2 = both(square, [1, 2], bounds=[(0, None)] * 2,
                 constraints=[{"type": "eq", "fun": lambda x: x[0] + x[1] - 1}, {"type": "ineq", "fun": lambda x: x[0] - 2}])
    assert not r.success and r.status == r2.status
    # The start is only infeasible for the slopes there.
    r, r2 = both(square, [0, 1], bounds=[(0, None)] * 2,
                 constraints=[{"type": "eq", "fun": lambda x: x[0] + x[1] - 2},
                              {"type": "ineq", "fun": lambda x: x[0] ** 2 - 1}])
    agree(r, r2)


def test_slsqp_interface(capsys):
    seen = {so: [], sp: []}
    for m, points in seen.items():
        m.minimize(rosen, X0, constraints=LINE, callback=lambda x, points=points: points.append(np.asarray(x).copy()))
    assert len(seen[so]) == len(seen[sp])
    np.testing.assert_allclose(seen[so], seen[sp], atol=1e-6)

    def stop(intermediate_result):
        raise StopIteration

    r, r2 = both(rosen, X0, constraints=LINE, callback=stop)
    agree(r, r2)
    assert r.status == 99
    # Every variable is fixed.
    for con in ((), LINE, {"type": "ineq", "fun": lambda x: x[0] - 9}):
        r, r2 = both(rosen, X0, method="SLSQP", bounds=[(1, 1)] * 3, constraints=con)
        assert (r.success, r.fun, r.nfev) == (r2.success, r2.fun, r2.nfev)
        assert r.message == r2.message
    both(rosen, X0, constraints=LINE, options={"disp": True, "maxiter": 2})
    text = capsys.readouterr().out
    ours, theirs = text[:len(text) // 2], text[len(text) // 2:]
    assert [line.split(":")[0] for line in ours.split("\n")] == [line.split(":")[0] for line in theirs.split("\n")]
    for con, error in (({"fun": len}, KeyError), ([1], TypeError), ({"type": 1, "fun": len}, TypeError),
                       ({"type": "le", "fun": len}, ValueError), ({"type": "eq"}, ValueError)):
        for f in (sp, so):
            with pytest.raises(error, match="[Cc]onstraint"):
                f.minimize(rosen, X0, constraints=con)
    for f in (sp, so):
        with pytest.raises(ValueError):
            f.minimize(rosen, X0, method="SLSQP", bounds=[(1, 0)] * 3)
        with pytest.raises(ZeroDivisionError):
            f.minimize(rosen, X0, constraints={"type": "eq", "fun": lambda x: 1 / 0})
        with pytest.warns(RuntimeWarning, match="cannot handle constraints"):
            f.minimize(rosen, X0, method="BFGS", constraints=LINE)
        with pytest.warns(f.OptimizeWarning, match="unbounded above and below"):
            f.minimize(rosen, X0, constraints=[f.LinearConstraint(np.eye(3), -np.inf, [1, 1, np.inf])])
        with pytest.warns(f.OptimizeWarning, match="Equality and inequality"):
            f.minimize(rosen, X0, constraints=f.LinearConstraint(np.eye(3), 0.5, [0.5, 1, 1]))


def test_constraint_classes():
    for f in (sp, so):
        c = f.LinearConstraint([[1, 2], [3, 4], [5, 6]], ub=[1, 2, 3])
        below, above = (np.asarray(v) for v in c.residual([1.0, 1.0]))
        assert (below == np.inf).all() and above.tolist() == [-2, -5, -8]
        with pytest.raises(ValueError, match="two dimensions"):
            f.LinearConstraint(np.zeros((1, 2, 3)))
        with pytest.raises(ValueError, match="broadcastable"):
            f.LinearConstraint(np.eye(3), [1, 2])


@pytest.mark.parametrize("options", [
    {}, {"maxfev": 40}, {"maxiter": 2}, {"maxiter": 0}, {"xtol": 1e-8, "ftol": 1e-12},
    {"direc": [[1, 1, 0], [0, 1, 1], [1, 0, 1]]}, {"maxfev": np.inf}, {"maxiter": np.inf},
])
def test_powell(options):
    for bounds in (None, [(-2, 0.7), (-1, 2), (0, 3)], [(-2, None), (None, 0.9), (0, 3)], [(0, 1), (0, 1), (0, 1)]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # starts outside the bounds
            r, r2 = both(rosen, X0, method="Powell", options=options, bounds=bounds)
        agree(r, r2, 1e-9)
        np.testing.assert_allclose(np.asarray(r.direc), r2.direc, atol=1e-6)


def test_powell_interface():
    r, r2 = both(lambda x: float(x) ** 2 if np.ndim(x) == 0 else float(x[0]) ** 2, 3.0, method="Powell", tol=1e-3)
    agree(r, r2, 1e-9)
    for f in (sp, so):
        with pytest.warns(f.OptimizeWarning, match="full rank"):
            f.minimize(rosen, [0.0, 1.0], method="Powell", options={"direc": [[1, 0], [1, 0]]})
        with pytest.warns(f.OptimizeWarning, match="not within the specified bounds"):
            f.minimize(rosen, [0.0, 3.0], method="Powell", bounds=[(-1, 1)] * 2)
        with pytest.raises(ZeroDivisionError):
            f.minimize(lambda x: 1 / 0, [0.0, 1.0], method="Powell")
        assert f.minimize(lambda x: np.nan, [0.0, 1.0], method="Powell").status == 3


@pytest.mark.parametrize("kw", [
    {"hess": rosen_hess}, {"hessp": lambda x, p: rosen_hess(x) @ np.asarray(p)}, {"hess": "2-point"},
    {"hess": "3-point"}, {"hess": rosen_hess, "options": {"maxiter": 3}}, {"hess": rosen_hess, "tol": 1e-2},
    {"hess": rosen_hess, "options": {"c1": 1e-2, "c2": 0.5}},
])
def test_newton_cg(kw):
    for x0 in (X0, np.linspace(-1, 1, 12)):
        r, r2 = both(rosen, x0, method="Newton-CG", jac=rosen_der, **kw)
        if isinstance(kw.get("hess"), str) and len(x0) > 3:  # rounding in the differences shows
            np.testing.assert_allclose(np.asarray(r.x), 1, atol=1e-3)
            continue
        agree(r, r2, 1e-6, ("nit", "nfev", "njev", "nhev"))


def test_newton_cg_interface():
    # Without a Hessian, there are differences of gradients; that at the point itself is not computed again.
    r, r2 = both(lambda x: float(np.sum(np.cosh(np.asarray(x)))), X0, jac=lambda x: np.sinh(np.asarray(x)),
                 method="Newton-CG")
    agree(r, r2, 1e-6, ("nit", "nfev", "nhev"))
    assert r.njev <= r2.njev
    # Where the function is not convex, the first step goes down the gradient.
    r, r2 = both(lambda x: float(np.cos(x[0])), [0.1], jac=lambda x: [-float(np.sin(x[0]))],
                 hess=lambda x: [[-float(np.cos(x[0]))]], method="Newton-CG")
    agree(r, r2)
    for f in (sp, so):
        with pytest.raises(ValueError, match="Jacobian is required"):
            f.minimize(rosen, X0, method="Newton-CG")


@pytest.mark.parametrize("shape", [(8, 5), (5, 8), (6, 6), (60, 40), (1, 1), (3, 1), (1, 3)])
def test_nnls(shape):
    rng = np.random.default_rng(sum(shape))
    for a in (rng.normal(size=shape), rng.random(shape), np.round(rng.random(shape) * 2)):
        b = rng.normal(size=shape[0])
        (x, r), (x2, r2) = so.nnls(a, b), sp.nnls(a, b)
        assert r == pytest.approx(r2, abs=1e-12)
        x = np.asarray(x)
        assert (x >= 0).all() and np.linalg.norm(a @ x - b) == pytest.approx(r, abs=1e-12)
        if np.linalg.matrix_rank(a) == shape[1]:
            np.testing.assert_allclose(x, x2, atol=1e-12)


def test_nnls_interface():
    x, r = so.nnls([[1, 0], [1, 0], [0, 1]], [2, 1, 1])
    assert isinstance(x, nm.Array) and x.tolist() == pytest.approx([1.5, 1]) and r == pytest.approx(0.5**0.5)
    for f in (sp, so):
        with pytest.raises(RuntimeError, match="Maximum number of iterations"):
            f.nnls(np.eye(5), np.ones(5), maxiter=1)
        for a, b in (([1.0, 2], [1.0]), (np.eye(2), [1.0]), (np.eye(2), np.eye(2)), ([[np.nan]], [1.0])):
            with pytest.raises(ValueError):
                f.nnls(a, b)


@pytest.mark.parametrize("method", ["trf", "bvls"])
@pytest.mark.parametrize("shape", [(8, 5), (5, 8), (6, 6), (60, 40), (1, 2)])
def test_lsq_linear(method, shape):
    rng = np.random.default_rng(sum(shape))
    a, b = rng.normal(size=shape), rng.normal(size=shape[0])
    n = shape[1]
    for bounds in ((-np.inf, np.inf), (0, np.inf), (-np.inf, 0.05), (-0.1, 0.1),
                   (np.r_[-np.inf, np.zeros(n - 1)], np.full(n, 0.2))):
        r, r2 = (f.lsq_linear(a, b, bounds, method=method) for f in (so, sp))
        assert set(r) == set(r2)
        assert r.cost == pytest.approx(r2.cost, rel=1e-6, abs=1e-12)
        assert r.success and abs(r.nit - r2.nit) <= (2 if method == "trf" else 0)
        np.testing.assert_allclose(np.asarray(r.fun), a @ np.asarray(r.x) - b, atol=1e-13)
        for ours, theirs in zip(r.unbounded_sol, r2.unbounded_sol, strict=True):
            np.testing.assert_allclose(np.asarray(ours), theirs, atol=1e-11)
        if shape[0] >= n:
            np.testing.assert_allclose(np.asarray(r.x), r2.x, atol=1e-5)
        if method == "bvls":
            assert (r.status, r.message) == (r2.status, r2.message)
            assert np.asarray(r.active_mask).tolist() == r2.active_mask.tolist()


def test_lsq_linear_interface(capsys):
    a, b = np.array([[1.0, 2], [3, 4], [5, 7]]), [1.0, 0, 1]
    r = so.lsq_linear(a, b, so.Bounds([0, 0], 1), verbose=1)
    np.testing.assert_allclose(np.asarray(r.x), sp.lsq_linear(a, b, (0, 1)).x, atol=1e-9)
    assert "first-order optimality" in capsys.readouterr().out
    r, r2 = (f.lsq_linear(a, b, (0, 1), max_iter=1) for f in (so, sp))
    assert (r.status, r.success, r.nit) == (r2.status, r2.success, r2.nit)
    for kw in ({"method": "x"}, {"lsq_solver": "x"}, {"verbose": 5}, {"max_iter": 0}, {"bounds": (1, 0)},
               {"bounds": ([0, 0, 0], 1)}, {"method": "bvls", "lsq_solver": "lsmr"}, {"lsmr_tol": -1.0}):
        for f in (sp, so):
            with pytest.raises(ValueError):
                f.lsq_linear(a, b, **kw)
    with pytest.raises(NotImplementedError):
        so.lsq_linear(a, b, lsq_solver="lsmr")
