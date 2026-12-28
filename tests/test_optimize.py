"""``sciers.optimize`` against ``scipy.optimize``."""

import math
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.optimize as so
import scipy.optimize as sp

ROOTS = [
    (lambda x: x**3 - 2 * x - 5, 2.0, 3.0),
    (lambda x: math.cos(x) - x, 0.0, 1.0),
    (lambda x: math.exp(x) - 5, -3.0, 4.0),
    (lambda x: math.atan(x - 1.3), -40.0, 7.0),
    (lambda x: (x - 1) ** 5, 0.0, 3.0),
    (lambda x: x - 1, 1.0, 3.0),
    (lambda x: x - 3, 1.0, 3.0),
    (lambda x: math.copysign(1, x - 0.7), 0.0, 1.0),
]


@pytest.mark.parametrize("name", ["brentq", "brenth", "ridder", "bisect"])
@pytest.mark.parametrize(("f", "a", "b"), ROOTS)
def test_roots_between(name, f, a, b):
    for options in ({}, {"xtol": 1e-4}, {"rtol": 1e-6}, {"maxiter": 3}):
        x, r = getattr(so, name)(f, a, b, full_output=True, disp=False, **options)
        x2, r2 = getattr(sp, name)(f, a, b, full_output=True, disp=False, **options)
        assert x == pytest.approx(x2, rel=1e-14, abs=1e-14)
        for key in ("function_calls", "converged", "flag", "method"):
            assert r[key] == r2[key]
        # SciPy 1.18 does not set the iterations if an end is a root.
        assert r.iterations == (0 if f(a) * f(b) == 0 else r2.iterations)


def test_roots_between_errors():
    for f in (sp, so):
        with pytest.raises(ValueError, match="different signs"):
            f.brentq(lambda x: x * x + 1, 0, 1)
        with pytest.raises(RuntimeError, match="Failed to converge after 2 iterations"):
            f.brentq(lambda x: x**3 - 2, 0, 5, maxiter=2)
        with pytest.raises(ValueError, match="is NaN; solver cannot continue"):
            f.brentq(lambda x: math.nan, 0, 1)
        with pytest.raises(ValueError, match="xtol too small"):
            f.bisect(lambda x: x, -1, 1, xtol=0)
        with pytest.raises(ValueError, match="rtol too small"):
            f.bisect(lambda x: x, -1, 1, rtol=0)
        with pytest.raises(ZeroDivisionError):
            f.brentq(lambda x: 1 / 0, 0, 1)
        r = f.root_scalar(lambda x: x if abs(x) > 0.5 else math.nan, bracket=(-1, 1.5))
        assert not r.converged
    assert so.brentq(lambda x, a, b: a * x - b, 0, 9, args=(2, 6)) == pytest.approx(3)


@pytest.mark.parametrize("x0", [2.0, -1.0, 0.5])
def test_newton(x0):
    f, d, d2 = (lambda x: x**3 - 2 * x - 5), (lambda x: 3 * x * x - 2), (lambda x: 6 * x)
    for kw in ({}, {"x1": x0 + 1}, {"fprime": d}, {"fprime": d, "fprime2": d2}, {"rtol": 1e-3}, {"tol": 1e-3}):
        x, r = so.newton(f, x0, full_output=True, disp=False, **kw)
        x2, r2 = sp.newton(f, x0, full_output=True, disp=False, **kw)
        assert x == pytest.approx(x2, rel=1e-12)
        assert dict(r, root=0) == dict(r2, root=0)
    for f in (sp, so):
        with pytest.raises(RuntimeError, match="Derivative was zero"):
            f.newton(lambda x: x * x + 1, 0.0, fprime=lambda x: 2 * x)
        with pytest.raises(RuntimeError, match="Failed to converge after 50 iterations"):
            f.newton(lambda x: x * x + 1, 0.4, fprime=lambda x: 2 * x)
        with pytest.raises(ValueError):
            f.newton(lambda x: x, 1.0, tol=0)
        with pytest.raises(ValueError):
            f.newton(lambda x: x, 1.0, x1=1.0)


def test_root_scalar():
    def f(x):
        return x**3 - 2

    def both(x):
        return x**3 - 2, 3 * x * x

    def three(x):
        return x**3 - 2, 3 * x * x, 6 * x

    d, d2 = (lambda x: 3 * x * x), (lambda x: 6 * x)
    for g, kw in [
        (f, {"bracket": [0, 3]}), (f, {"bracket": (0, 3), "method": "bisect"}), (f, {"x0": 1.0}),
        (f, {"x0": 1.0, "x1": 2.0}), (f, {"x0": 1.0, "fprime": d}), (f, {"x0": 1.0, "fprime": d, "fprime2": d2}),
        (both, {"x0": 1.0, "fprime": True}), (three, {"x0": 1.0, "fprime": True, "fprime2": True}),
        (f, {"x0": 1.0, "method": "secant"}), (f, {"bracket": [0, 3], "xtol": 1e-3, "maxiter": 50}),
    ]:
        r, r2 = so.root_scalar(g, **kw), sp.root_scalar(g, **kw)
        assert r.root == pytest.approx(r2.root, rel=1e-12)
        assert dict(r, root=0) == dict(r2, root=0)
    for f_ in (sp, so):
        for kw in ({}, {"method": "brentq"}, {"method": "newton"}, {"method": "halley", "x0": 1.0},
                   {"method": "x", "x0": 1.0}):
            with pytest.raises(ValueError):
                f_.root_scalar(f, **kw)


SCALAR = [
    lambda x: (x - 2) ** 2,
    lambda x: (x - 2) * x * (x + 2) ** 2,
    lambda x: math.cos(x) + x / 5,
    lambda x: abs(x - 0.3) + 1,
    lambda x: math.exp(x) - 3 * x,
]


@pytest.mark.parametrize("f", SCALAR)
def test_minimize_scalar(f):
    cases = [
        {}, {"method": "golden"}, {"bracket": (1, 2)}, {"bracket": (-3, -1), "method": "golden"}, {"tol": 1e-3},
        {"bounds": (-3, 1)}, {"bounds": (0, 5), "options": {"xatol": 1e-9}}, {"options": {"maxiter": 4}},
        {"bounds": (0, 5), "options": {"maxiter": 4}},
    ]
    for kw in cases:
        r, r2 = so.minimize_scalar(f, **kw), sp.minimize_scalar(f, **kw)
        assert r.x == pytest.approx(r2.x, rel=1e-9, abs=1e-9)
        assert r.fun == pytest.approx(r2.fun, rel=1e-12)
        assert (r.nit, r.nfev, r.success) == (r2.nit, r2.nfev, r2.success)
        assert r.message == r2.message


def test_minimize_scalar_edges():
    for f in (sp, so):
        r = f.minimize_scalar(lambda x: -x)  # no minimum
        assert not r.success
        for kw in ({"bounds": (3, 1)}, {"bounds": (0, math.inf)}, {"method": "bounded"}, {"method": "x"},
                   {"bounds": (0, 1), "method": "brent"}, {"bracket": (1, 2, 3)}, {"bracket": (3, 5, 4)}):
            with pytest.raises(ValueError):
                f.minimize_scalar(lambda x: (x - 9) ** 2, **kw)
    assert so.bracket(SCALAR[0], 0, 1) == pytest.approx(sp.bracket(SCALAR[0], 0, 1))
    r = so.minimize_scalar(lambda x, a: (x - a) ** 2, bracket=(0, 1, 9), args=(2,))
    assert r.x == pytest.approx(2)


def rosen(x):
    x = np.asarray(x)
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def rosen_der(x):
    return np.asarray(sp.rosen_der(np.asarray(x)))


def quartic(x):
    x = np.asarray(x)
    return float(np.sum((x - np.arange(len(x))) ** 4) + x @ x)


STARTS = [[-1.2, 1.0], [1.3, 0.7, 0.8, 1.9, 1.2], [0.0, 0.0, 0.0]]


def agree(r, r2, x=1e-5):
    """The same end, on the same way."""
    np.testing.assert_allclose(np.asarray(r.x), r2.x, atol=x)
    assert isinstance(r.x, nm.Array)
    assert (r.success, r.status) == (r2.success, r2.status)
    assert set(r2) - set(r) == set()


@pytest.mark.parametrize("x0", STARTS)
@pytest.mark.parametrize("f", [rosen, quartic])
@pytest.mark.parametrize("options", [
    {}, {"adaptive": True}, {"maxiter": 20}, {"maxfev": 31}, {"xatol": 1e-9, "fatol": 1e-9, "maxiter": 5000},
])
def test_nelder_mead(f, x0, options):
    for bounds in (None, [(-1, 0.9)] * len(x0)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # starts outside the bounds
            r = so.minimize(f, x0, method="Nelder-Mead", options=options, bounds=bounds)
            r2 = sp.minimize(f, x0, method="Nelder-Mead", options=options, bounds=bounds)
        agree(r, r2, 1e-6)
        assert r.message == r2.message
        if len(x0) == 5 and options.get("maxiter", 0) > 1000:  # so long that rounding shows
            assert r.nit == pytest.approx(r2.nit, rel=0.05) and r.nfev == pytest.approx(r2.nfev, rel=0.05)
        else:
            assert (r.nit, r.nfev) == (r2.nit, r2.nfev)
        assert r.final_simplex[0].shape == r2.final_simplex[0].shape


@pytest.mark.parametrize("method", ["BFGS", "CG"])
@pytest.mark.parametrize("x0", STARTS)
def test_quasi_newton(method, x0):
    for kw in ({"jac": rosen_der}, {}, {"jac": "2-point"}, {"jac": "3-point"},
               {"jac": rosen_der, "options": {"maxiter": 5}}, {"jac": rosen_der, "options": {"norm": 2, "gtol": 1e-3}},
               {"jac": rosen_der, "tol": 1e-8}):
        r, r2 = so.minimize(rosen, x0, method=method, **kw), sp.minimize(rosen, x0, method=method, **kw)
        if not callable(kw.get("jac")):
            # Rounding in the differences decides on the way of CG down the valley, and for both methods on whether
            # the end counts as success: with SciPy, a quarter of all starts end with a loss of precision.
            np.testing.assert_allclose(np.asarray(r.x), r2.x, atol=1e-3 if method == "CG" else 1e-4)
            continue
        agree(r, r2)
        assert r.message == r2.message
        assert (r.nit, r.nfev, r.njev) == (r2.nit, r2.nfev, r2.njev)
        if method == "BFGS":
            np.testing.assert_allclose(np.asarray(r.hess_inv), r2.hess_inv, rtol=1e-3, atol=1e-6)


def test_bfgs_options():
    h = np.diag([2.0, 3.0])
    for kw in ({"hess_inv0": h}, {"xrtol": 1e-2}, {"c1": 1e-3, "c2": 0.5}):
        r, r2 = (f.minimize(rosen, [-1.2, 1], jac=rosen_der, options=kw) for f in (so, sp))
        agree(r, r2)
        assert (r.nit, r.nfev) == (r2.nit, r2.nfev)
    for kw in ({"hess_inv0": -h}, {"c1": 0.9, "c2": 0.1}):
        for f in (sp, so):
            with pytest.raises(ValueError):
                f.minimize(rosen, [-1.2, 1], options=kw)


@pytest.mark.parametrize("x0", STARTS)
def test_lbfgsb(x0):
    n = len(x0)
    boxes = [
        None, [(None, None)] * n, [(-2, 2)] * n, [(-2, 0.5)] * n, [(1.1, None)] * n, [(None, 0.3)] + [(0, 5)] * (n - 1),
        [(0.5, 0.5)] + [(None, None)] * (n - 1),
    ]
    for bounds in boxes:
        for kw in ({"jac": rosen_der}, {}):
            r = so.minimize(rosen, x0, method="L-BFGS-B", bounds=bounds, **kw)
            r2 = sp.minimize(rosen, x0, method="L-BFGS-B", bounds=bounds, **kw)
            assert r.success and r2.success
            np.testing.assert_allclose(np.asarray(r.x), r2.x, atol=2e-3)
            assert r.fun <= r2.fun + 1e-7
            assert r.nit <= 1.6 * r2.nit + 3
            for x, (low, high) in zip(r.x.tolist(), bounds or [(None, None)] * n, strict=True):
                assert (low is None or x >= low) and (high is None or x <= high)


def test_lbfgsb_same_steps():
    # Without bounds that matter, the numbers of steps are those of SciPy.
    x0 = np.full(50, 1.5)
    r, r2 = (f.minimize(rosen, x0, method="L-BFGS-B", jac=rosen_der) for f in (so, sp))
    assert abs(r.nit - r2.nit) <= 3
    np.testing.assert_allclose(np.asarray(r.x), 1, atol=1e-4)
    for options in ({"maxiter": 4}, {"maxfun": 6}, {"maxcor": 2}, {"ftol": 1e-1}, {"gtol": 10}):
        r, r2 = (f.minimize(rosen, x0, method="L-BFGS-B", jac=rosen_der, options=options) for f in (so, sp))
        assert (r.status, r.success, r.message) == (r2.status, r2.success, r2.message)
    r, r2 = (f.minimize(quartic, x0, method="L-BFGS-B", jac=lambda x: 4 * (np.asarray(x) - np.arange(50)) ** 3
                        + 2 * np.asarray(x), bounds=[(3, 20)] * 50) for f in (so, sp))
    np.testing.assert_allclose(np.asarray(r.x), r2.x, atol=1e-3)
    assert r.fun <= r2.fun * (1 + 1e-8)


def test_lbfgsb_inverse_hessian():
    a = np.diag([1.0, 3.0, 8.0]) + 0.5
    r = so.minimize(lambda x: float(np.asarray(x) @ a @ np.asarray(x)) / 2, [1.0, 2, 3], method="L-BFGS-B",
                    jac=lambda x: a @ np.asarray(x), options={"gtol": 1e-10, "ftol": 0})
    h = r.hess_inv
    np.testing.assert_allclose(np.asarray(h.todense()), np.linalg.inv(a), atol=1e-2)
    want = sp.LbfgsInvHessProduct(np.asarray(h.sk), np.asarray(h.yk))
    np.testing.assert_allclose(np.asarray(h.todense()), want.todense(), atol=1e-12)
    np.testing.assert_allclose(np.asarray(h @ [1.0, 2, 3]), want @ np.array([1.0, 2, 3]), atol=1e-12)


def test_minimize_interface():
    seen = []
    r = so.minimize(lambda x, a: ((x - a) ** 2).sum(), [0.0, 0.0], args=(3,), callback=seen.append)
    np.testing.assert_allclose(np.asarray(r.x), 3, atol=1e-5)
    assert len(seen) == r.nit and isinstance(seen[0], nm.Array)
    assert so.minimize(so.rosen, [0.0, 0.0], jac=so.rosen_der).x.tolist() == pytest.approx([1, 1], abs=1e-4)
    r = so.minimize(lambda x: (rosen(x), rosen_der(x)), [0.0, 0.0], jac=True)
    assert r.success and r.nfev == sp.minimize(rosen, [0.0, 0.0], jac=rosen_der).nfev

    def stop(intermediate_result):
        assert intermediate_result.fun == pytest.approx(rosen(intermediate_result.x))
        raise StopIteration

    for method in ("BFGS", "CG", "L-BFGS-B", "Nelder-Mead", "Powell", "SLSQP"):
        r = so.minimize(rosen, [0.0, 0.0], method=method, callback=stop)
        assert (r.status, r.success) == (99, False)
        with pytest.raises(ZeroDivisionError):
            so.minimize(lambda x: 1 / 0, [1.0, 2.0], method=method)
        with pytest.raises(ValueError):
            so.minimize(lambda x: x, [1.0, 2.0], method=method)  # not one number
        r = so.minimize(lambda x: math.nan, [1.0, 2.0], method=method)
        assert r.fun != r.fun
        assert so.minimize(lambda x: 1.0, [1.0, 2.0], method=method).success
    assert len(so.minimize(rosen, [0.0, 0.0], options={"return_all": True}).allvecs) > 2
    r = so.minimize(rosen, [2, 3])
    assert "message: Optimization terminated successfully." in repr(r) and r["x"] is r.x and "fun" in dir(r)
    assert so.minimize(lambda x: (x - 1) ** 2, 5.0).x.tolist() == pytest.approx([1])
    b = so.Bounds([0, 0], [0.5, 2])
    assert so.minimize(rosen, [0.1, 0.1], bounds=b).x.tolist() == pytest.approx([0.5, 0.25], abs=1e-4)
    for call in (lambda f: f.minimize(rosen, [[1.0, 2.0]]), lambda f: f.minimize(rosen, [1.0, 2.0], method="x"),
                 lambda f: f.minimize(rosen, [1.0, 2.0], bounds=[(0, 1)] * 3),
                 lambda f: f.minimize(rosen, [1.0, 2.0], bounds=[(1, 0), (0, 1)])):
        for f in (sp, so):
            with pytest.raises(ValueError):
                call(f)
    with pytest.warns(so.OptimizeWarning, match="Unknown solver options: foo"):
        so.minimize(rosen, [1.0, 2.0], options={"foo": 1})
    with pytest.warns(RuntimeWarning, match="cannot handle bounds"):
        so.minimize(rosen, [1.0, 2.0], method="BFGS", bounds=[(0, 1)] * 2)


def test_differences():
    def f(x):
        return nm.stack([x[0] ** 2 * x[1], x[1] ** 3, nm.sin(x[0])])

    x = [1.5, -0.3]
    want = sp.approx_fprime(x, lambda x: np.array([x[0] ** 2 * x[1], x[1] ** 3, np.sin(x[0])]), 1e-7)
    np.testing.assert_allclose(np.asarray(so.approx_fprime(x, f, 1e-7)), want, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(so.approx_fprime(x, rosen)), sp.approx_fprime(x, rosen), rtol=1e-12)
    assert so.check_grad(so.rosen, so.rosen_der, x) < 1e-4
    assert so.check_grad(so.rosen, lambda x: x, x) > 1


SYSTEMS = [
    (lambda x: [x[0] * math.cos(x[1]) - 4, x[1] * x[0] - x[1] - 5],
     lambda x: [[math.cos(x[1]), -x[0] * math.sin(x[1])], [x[1], x[0] - 1]], [1.0, 1.0]),
    (lambda x: [10 * (x[1] - x[0] ** 2), 1 - x[0]], lambda x: [[-20 * x[0], 10], [-1, 0]], [-1.2, 1.0]),
    (lambda x: [x[0] + 0.5 * (x[0] - x[1]) ** 3 - 1, 0.5 * (x[1] - x[0]) ** 3 + x[1]],
     lambda x: [[1 + 1.5 * (x[0] - x[1]) ** 2, -1.5 * (x[0] - x[1]) ** 2],
                [-1.5 * (x[1] - x[0]) ** 2, 1 + 1.5 * (x[1] - x[0]) ** 2]], [0.0, 0.0]),
    (lambda x: [x[0] ** 2 + 1], lambda x: [[2 * x[0]]], [3.0]),  # no root
    (lambda x: [x[0] + 10 * x[1], 5**0.5 * (x[2] - x[3]), (x[1] - 2 * x[2]) ** 2, 10**0.5 * (x[0] - x[3]) ** 2],
     lambda x: [[1, 10, 0, 0], [0, 0, 5**0.5, -(5**0.5)], [0, 2 * (x[1] - 2 * x[2]), -4 * (x[1] - 2 * x[2]), 0],
                [2 * 10**0.5 * (x[0] - x[3]), 0, 0, -2 * 10**0.5 * (x[0] - x[3])]], [3.0, -1.0, 0.0, 1.0]),  # singular
]


@pytest.mark.parametrize(("f", "jac", "x0"), SYSTEMS)
def test_hybrid(f, jac, x0):
    for kw in ({}, {"fprime": jac}, {"xtol": 1e-3}, {"factor": 0.1}, {"maxfev": 4}, {"diag": [1.0] * len(x0)}):
        x, info, status, message = so.fsolve(f, x0, full_output=True, **kw)
        x2, info2, status2, message2 = sp.fsolve(f, x0, full_output=True, **kw)
        q, n = np.asarray(info["fjac"]), len(x0)
        np.testing.assert_allclose(q @ q.T, np.eye(n), atol=1e-12)
        if n == 4 and "maxfev" not in kw:  # the Jacobian is singular at the root: rounding decides on the end
            np.testing.assert_allclose(np.asarray(x), x2, atol=0.1)
            continue
        assert (status, message) == (status2, message2)
        np.testing.assert_allclose(np.asarray(x), x2, rtol=1e-6, atol=1e-6)
        assert abs(info["nfev"] - info2["nfev"]) <= 2  # SciPy calls once or twice more to look at the results
        r = np.zeros((n, n))
        r[np.triu_indices(n)] = np.asarray(info["r"])
        np.testing.assert_allclose(np.abs(r), np.abs(sp_triangle(info2, n)), rtol=1e-3, atol=1e-3)
    r = so.root(lambda x: (f(x), jac(x)), x0, jac=True)
    r2 = sp.root(lambda x: (f(x), jac(x)), x0, jac=True)
    assert len(x0) == 4 or (r.status, r.success, r.message) == (r2.status, r2.success, r2.message)


def sp_triangle(info, n):
    r = np.zeros((n, n))
    r[np.triu_indices(n)] = info["r"]
    return r


def test_root_interface():
    for f in (sp, so):
        with pytest.warns(RuntimeWarning, match="not making good progress"):
            f.fsolve(lambda x: x**2 + 1, 3.0)
        with pytest.raises(ZeroDivisionError):
            f.fsolve(lambda x: 1 / 0, 3.0)
        with pytest.raises(ValueError):
            f.root(lambda x: x, [1.0], method="x")
        r = f.root(lambda x, a: x**2 - a, [1.0, 2.0], args=(4,), method="lm")
        assert r.success and np.asarray(r.x).tolist() == pytest.approx([2, 2])
    assert so.fsolve(lambda x, a: x - a, [1.0, 2.0], args=(5,)).tolist() == pytest.approx([5, 5])
    for f in (sp, so):
        with pytest.raises(TypeError):
            f.fsolve(lambda x: [1.0, 2.0, 3.0], [1.0, 2.0])
        with pytest.raises(RuntimeError, match="No valid bracket"):
            f.bracket(lambda x: -(x**2), 0, 1, maxiter=2)
    assert so.root(lambda x: x - 1, [3.0], method="krylov").success
    # Many equations: a boundary value problem.
    n = 40

    def f(x):
        h = 1 / (n + 1)
        padded = np.concatenate([[0], np.asarray(x), [0]])
        return 2 * padded[1:-1] - padded[:-2] - padded[2:] + h * h * (padded[1:-1] + h * np.arange(1, n + 1) + 1) ** 3 / 2

    r, r2 = so.root(f, np.zeros(n)), sp.root(f, np.zeros(n))
    np.testing.assert_allclose(np.asarray(r.x), r2.x, atol=1e-9)


T = np.linspace(0, 4, 50)
NOISE = np.random.default_rng(3).normal(size=T.size) * 0.05
Y = 2.5 * np.exp(-1.3 * T) + 0.5 + NOISE


def model(t, a, b, c):
    return a * np.exp(-b * t) + c


def residuals(p):
    return model(T, *np.asarray(p)) - Y


def jacobian(p):
    a, b, _ = np.asarray(p)
    e = np.exp(-b * T)
    return np.stack([e, -a * T * e, np.ones_like(T)], axis=1)


def powell_singular(x):
    x = np.asarray(x)
    return np.array([x[0] + 10 * x[1], 5**0.5 * (x[2] - x[3]), (x[1] - 2 * x[2]) ** 2, 10**0.5 * (x[0] - x[3]) ** 2])


def helical(x):
    x = np.asarray(x)
    theta = math.atan2(x[1], x[0]) / (2 * math.pi)
    return np.array([10 * (x[2] - 10 * theta), 10 * (math.hypot(x[0], x[1]) - 1), x[2]])


FITS = [(residuals, [1.0, 1.0, 1.0]), (residuals, [10.0, 0.1, -3.0]), (powell_singular, [3.0, -1, 0, 1]),
        (helical, [-1.0, 0, 0]), (lambda x: np.array([10 * (x[1] - x[0] ** 2), 1 - x[0]]), [-1.2, 1.0])]


@pytest.mark.parametrize(("f", "x0"), FITS)
def test_leastsq(f, x0):
    for kw in ({}, {"ftol": 1e-3}, {"maxfev": 9}, {"factor": 1}, {"diag": [2.0] * len(x0)}, {"gtol": 1e-2}):
        x, cov, info, message, status = so.leastsq(f, x0, full_output=True, **kw)
        x2, cov2, info2, message2, status2 = sp.leastsq(f, x0, full_output=True, **kw)
        if f is powell_singular and "maxfev" not in kw:  # rounding decides on the end
            assert np.sum(np.asarray(info["fvec"]) ** 2) < 1e-4
            continue
        assert status == status2 and message == message2.replace("at \n  most", "at most")
        np.testing.assert_allclose(np.asarray(x), x2, rtol=1e-5, atol=1e-5)
        assert info["nfev"] == info2["nfev"]
        assert (cov is None) == (cov2 is None)
        if cov is not None:
            np.testing.assert_allclose(np.asarray(cov), cov2, rtol=1e-4, atol=1e-9)
            np.testing.assert_array_equal(np.asarray(info["ipvt"]), info2["ipvt"])
            np.testing.assert_allclose(np.asarray(info["fjac"]), info2["fjac"], rtol=1e-4, atol=1e-5)


def test_leastsq_interface():
    x, status = so.leastsq(residuals, [1.0, 1, 1], Dfun=jacobian)
    x2, status2 = sp.leastsq(residuals, [1.0, 1, 1], Dfun=jacobian)
    np.testing.assert_allclose(np.asarray(x), x2, rtol=1e-8)
    assert status == status2
    x, _ = so.leastsq(residuals, [1.0, 1, 1], Dfun=lambda p: jacobian(p).T, col_deriv=True)
    np.testing.assert_allclose(np.asarray(x), x2, rtol=1e-8)
    for f in (sp, so):
        with pytest.raises(TypeError, match="Improper input"):
            f.leastsq(lambda x: x[:1], [1.0, 2.0])
        with pytest.warns(RuntimeWarning, match="maxfev = 5"):
            f.leastsq(residuals, [1.0, 1, 1], maxfev=5)


@pytest.mark.parametrize("loss", ["linear", "soft_l1", "huber", "cauchy", "arctan"])
@pytest.mark.parametrize(("f", "x0"), FITS)
def test_least_squares(f, x0, loss):
    n = len(x0)
    for kw in ({}, {"x_scale": "jac"}, {"x_scale": [1.0 + i for i in range(n)]}, {"f_scale": 0.1}, {"jac": "3-point"},
               {"max_nfev": 5}, {"bounds": ([-np.inf] * n, [12.0] * n)}, {"bounds": (-20, 20)},
               {"bounds": (np.array(x0) - 0.3, np.array(x0) + 0.2)}):
        r, r2 = so.least_squares(f, x0, loss=loss, **kw), sp.least_squares(f, x0, loss=loss, **kw)
        assert r.cost == pytest.approx(r2.cost, rel=1e-5, abs=1e-9)
        if f is residuals or "bounds" in kw:
            np.testing.assert_allclose(np.asarray(r.x), r2.x, rtol=1e-3, atol=1e-3)
        if kw.get("max_nfev") or f is residuals:
            # The last gradient can be within rounding of ``gtol``: SciPy stops by it (1) or by ``ftol`` (2) by the
            # kernels of its BLAS.
            assert r.success == r2.success
            assert (r.status, r.message) == (r2.status, r2.message) or {r.status, r2.status} == {1, 2}
            assert abs(r.nfev - r2.nfev) <= 3
        np.testing.assert_array_equal(np.asarray(r.active_mask), r2.active_mask)
        assert set(r2) <= set(r)


def test_least_squares_interface():
    def loss(z):
        return np.array([np.log1p(z), 1 / (1 + z), -1 / (1 + z) ** 2])

    r, r2 = (g.least_squares(residuals, [1.0, 1, 1], jac=jacobian, loss=loss, f_scale=0.1) for g in (so, sp))
    np.testing.assert_allclose(np.asarray(r.x), r2.x, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(r.jac), r2.jac, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(np.asarray(r.fun), r2.fun, rtol=1e-4, atol=1e-6)
    r, r2 = (g.least_squares(residuals, [1.0, 1, 1], method="lm") for g in (so, sp))
    np.testing.assert_allclose(np.asarray(r.x), r2.x, rtol=1e-6)
    assert (r.status, r.nfev, r.njev) == (r2.status, r2.nfev, r2.njev)
    r = so.least_squares(lambda x, a, b=0: x - a - b, 1.0, args=(2,), kwargs={"b": 3})
    assert r.x.tolist() == pytest.approx([5])

    def stop(intermediate_result):
        raise StopIteration

    assert so.least_squares(residuals, [1.0, 1, 1], callback=stop).status == -2
    for kw in ({"method": "x"}, {"loss": "x"}, {"bounds": (2, 3)}, {"bounds": (3, 2)}, {"x_scale": -1}, {"x_scale": "x"},
               {"method": "lm", "bounds": (0, 3)}, {"method": "lm", "loss": "huber"}, {"max_nfev": 0},
               {"ftol": None, "xtol": None, "gtol": None}, {"loss": lambda z: z}):
        for g in (sp, so):
            with pytest.raises((ValueError, IndexError)):
                g.least_squares(residuals, [1.0, 1, 1], **kw)
    with pytest.raises(ValueError, match="not finite in the initial point"):
        so.least_squares(lambda x: x * math.nan, [1.0])


def test_curve_fit():
    sigma = np.linspace(0.05, 0.2, T.size)
    cov = np.diag(sigma**2) + 1e-3

    def jac(t, a, b, c):
        return jacobian([a, b, c])

    for kw in ({}, {"p0": [2, 1, 0]}, {"sigma": sigma}, {"sigma": sigma, "absolute_sigma": True}, {"sigma": 0.1},
               {"sigma": cov, "absolute_sigma": True}, {"bounds": (0, [3, 2, 1])}, {"bounds": (0, np.inf), "sigma": sigma},
               {"method": "trf"}, {"jac": jac}, {"jac": jac, "sigma": sigma, "method": "trf"}, {"jac": jac, "sigma": cov}):
        (p, c), (p2, c2) = (g.curve_fit(model, T, Y, **kw) for g in (so, sp))
        np.testing.assert_allclose(np.asarray(p), p2, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(c), c2, rtol=1e-3)
        assert isinstance(p, nm.Array) and isinstance(c, nm.Array)
    p, _, info, message, status = so.curve_fit(model, T, Y, full_output=True)
    _, _, info2, message2, status2 = sp.curve_fit(model, T, Y, full_output=True)
    assert (status, message, info["nfev"]) == (status2, message2, info2["nfev"])
    # Functions of numers arrays.
    p2, _ = so.curve_fit(lambda t, a, b, c: a * nm.exp(-b * t) + c, nm.asarray(T), nm.asarray(Y))
    np.testing.assert_allclose(np.asarray(p2), np.asarray(p), rtol=1e-6)
    y = Y.copy()
    y[3] = np.nan
    (p, _), (p2, _) = (g.curve_fit(model, T, y, nan_policy="omit") if g is sp else
                       g.curve_fit(lambda t, a, b, c: a * nm.exp(-b * t) + c, T, y, nan_policy="omit") for g in (so, sp))
    np.testing.assert_allclose(np.asarray(p), p2, rtol=1e-6)
    for g in (sp, so):
        with pytest.raises(ValueError):
            g.curve_fit(model, T, y)
        with pytest.raises(ValueError):
            g.curve_fit(model, T, Y, sigma=[1, 2])
        with pytest.raises(ValueError):
            g.curve_fit(model, T, Y, bounds=(0, 1), method="lm")
        with pytest.raises(TypeError):
            g.curve_fit(lambda t, a, b, c: a * t + b + c, [1, 2], [1, 2])
        with pytest.raises(RuntimeError, match="Optimal parameters not found"):
            g.curve_fit(model, T, Y, maxfev=3)
        with pytest.warns(g.OptimizeWarning, match="Covariance of the parameters could not be estimated"):
            g.curve_fit(lambda t, a, b: a * np.asarray(t) + b, [1, 2], [1, 2])


@pytest.mark.parametrize(("m", "n"), [(40, 30), (30, 40), (120, 90)])
def test_larger_nnls(m, n):
    rng = np.random.default_rng(m)
    A, b = rng.normal(size=(m, n)), rng.normal(size=m)
    (x, r), (y, s) = so.nnls(A, b), sp.nnls(A, b)
    assert r == pytest.approx(s, rel=1e-12)
    if m >= n:
        np.testing.assert_allclose(np.asarray(x), y, atol=1e-12)
