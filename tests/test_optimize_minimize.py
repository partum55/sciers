"""The methods of ``minimize`` with trust regions, and Hessian update strategies, against SciPy."""

import sys
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.optimize as so
import scipy.optimize as sp

REGION = ["dogleg", "trust-ncg", "trust-exact", "trust-krylov"]


def np_(x):
    return np.asarray(x, dtype=float)


# Functions of numpy arrays, so that both libraries compute the same values.
def rosen(x):
    x = np_(x)
    return float(sp.rosen(x))


def rosen_grad(x):
    return sp.rosen_der(np_(x))


def rosen_hess(x):
    return sp.rosen_hess(np_(x))


def rosen_hessp(x, p):
    return sp.rosen_hess_prod(np_(x), np_(p))


def both(f, grad, hess, x0, **kwargs):
    """The results of SciPy and sciers."""
    return [run(lib, wrap, f, grad, hess, x0, **kwargs) for lib, wrap in ((sp, np.asarray), (so, nm.asarray))]


def wrapped(wrap, f):
    return (lambda *args: wrap(f(*args))) if callable(f) else f


def run(lib, wrap, f, grad, hess, x0, **kwargs):
    more = dict(kwargs)
    if isinstance(hess, tuple):
        more["hess"] = getattr(lib, hess[0])(**hess[1])
    elif hess is not None:
        more["hess"] = wrapped(wrap, hess)
    if "hessp" in more:
        more["hessp"] = wrapped(wrap, more["hessp"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lib.minimize(f, x0, jac=wrapped(wrap, grad), **more)


def same(a, b, counts=True, x=1e-6, products=0):
    assert (b.success, b.status, b.message) == (a.success, a.status, a.message)
    np.testing.assert_allclose(np_(b.x), a.x, rtol=x, atol=x)
    assert b.fun == pytest.approx(a.fun, rel=1e-6, abs=1e-10)
    if counts:
        assert (b.nit, b.nfev, b.njev) == (a.nit, a.nfev, a.njev)
        assert abs(b.nhev - a.nhev) <= products


STARTS = [[-1.2, 1.0], [2.0, 3.0, -1.0, 0.5], np.linspace(-1, 1.5, 9)]


@pytest.mark.parametrize("method", REGION)
@pytest.mark.parametrize("x0", STARTS)
def test_region_methods(method, x0):
    a, b = both(rosen, rosen_grad, rosen_hess, x0, method=method)
    same(a, b)
    if "hess" in a:
        np.testing.assert_allclose(np_(b.hess), a.hess, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("method", ["trust-ncg", "trust-krylov"])
@pytest.mark.parametrize("hess", ["2-point", "3-point", ("BFGS", {}), ("SR1", {}), None])
def test_region_methods_without_the_matrix(method, hess):
    x0 = [-1.2, 1.0, 0.3, 2.0]
    more = {"hessp": rosen_hessp} if hess is None else {}
    a, b = both(rosen, rosen_grad, hess, x0, method=method, **more)
    # SciPy's Lanczos iteration takes 96 or 99 products with SR1, by the kernels of its BLAS.
    same(a, b, x=1e-4, products=3 if method == "trust-krylov" else 0)


@pytest.mark.parametrize("method", REGION)
def test_region_options(method):
    for options in ({"maxiter": 3}, {"initial_trust_radius": 0.1, "max_trust_radius": 0.5}, {"eta": 0.0},
                    {"gtol": 1e-8}, {"return_all": True, "maxiter": 5}):
        a, b = both(rosen, rosen_grad, rosen_hess, [-1.2, 1.0], method=method, options=options)
        same(a, b)
        if "allvecs" in a:
            np.testing.assert_allclose(np_(b.allvecs), a.allvecs, rtol=1e-9)


@pytest.mark.parametrize("method", REGION)
def test_region_errors(method):
    for lib in (sp, so):
        with pytest.raises(ValueError, match="Jacobian is required"):
            lib.minimize(rosen, [1.0, 2.0], method=method, hess=rosen_hess)
        with pytest.raises(ValueError, match="Hessian"):
            lib.minimize(rosen, [1.0, 2.0], method=method, jac=rosen_grad)
        with pytest.raises(ValueError, match="trust radius"):
            lib.minimize(rosen, [1.0, 2.0], method=method, jac=rosen_grad, hess=rosen_hess,
                         options={"initial_trust_radius": -1})
        with pytest.raises(ZeroDivisionError):
            lib.minimize(lambda x: 1 / 0, [1.0, 2.0], method=method, jac=rosen_grad, hess=rosen_hess)


@pytest.mark.parametrize("method", REGION)
def test_region_indefinite_and_hard(method):
    # A saddle: the Hessian has a negative eigenvalue, and the gradient none of its direction.
    f = lambda x: float(np_(x)[0] ** 2 - np_(x)[1] ** 2 + np_(x)[1] ** 4)
    g = lambda x: np.array([2 * np_(x)[0], -2 * np_(x)[1] + 4 * np_(x)[1] ** 3])
    h = lambda x: np.diag([2.0, -2 + 12 * np_(x)[1] ** 2])
    for x0 in ([1.0, 0.0], [1.0, 1e-3]):
        a, b = both(f, g, h, x0, method=method)
        assert b.status == a.status
        if method != "trust-krylov":  # trlib stops in the space of the gradient
            np.testing.assert_allclose(np.abs(np_(b.x)), np.abs(a.x), atol=1e-4)


@pytest.mark.parametrize("method", REGION)
def test_region_not_a_number_ends(method):
    nan = lambda x: np.full((2, 2), np.nan)
    a = so.minimize(rosen, [1.0, 2.0], method=method, jac=lambda x: nm.asarray(rosen_grad(x)), hess=nan,
                    options={"maxiter": 20})
    assert not a.success


@pytest.mark.parametrize("method", ["BFGS", "SR1"])
def test_hessian_strategies(method):
    rng = np.random.default_rng(1)
    kwargs = [{}, {"init_scale": 3.0}, {"init_scale": np.eye(4) * 2}]
    kwargs += [{"exception_strategy": "damp_update"}] if method == "BFGS" else [{"min_denominator": 1e-2}]
    for options in kwargs:
        for kind in ("hess", "inv_hess"):
            a, b = getattr(sp, method)(**options), getattr(so, method)(**options)
            a.initialize(4, kind)
            b.initialize(4, kind)
            for k in range(8):
                dx, dg = rng.standard_normal(4), rng.standard_normal(4)
                dg = dg + 2 * dx if k % 3 else dg
                a.update(dx, dg)
                b.update(dx, dg)
                p = rng.standard_normal(4)
                np.testing.assert_allclose(np_(b.dot(p)), a.dot(p), rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(np_(b @ p), a @ p, rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(np_(b.get_matrix()), a.get_matrix(), rtol=1e-10, atol=1e-12)


def test_hessian_strategy_errors():
    for lib in (sp, so):
        with pytest.raises(ValueError, match="exception_strategy"):
            lib.BFGS(exception_strategy="no")
        b = lib.BFGS()
        with pytest.raises(ValueError, match="approx_type"):
            b.initialize(2, "no")
        b = lib.SR1(init_scale=np.array([[1.0, 2.0], [0.0, 1.0]]))
        with pytest.raises(ValueError, match="symmetric"):
            b.initialize(2, "hess")
            b.update(np.ones(2), np.ones(2))
        b = lib.BFGS()
        b.initialize(2, "hess")
        with pytest.warns(UserWarning, match="delta_grad == 0.0"):
            b.update(np.ones(2), np.zeros(2))


def test_own_strategy():
    class Identity(so.HessianUpdateStrategy):
        def initialize(self, n, approx_type):
            self.m = nm.eye(n) * 500

        def update(self, dx, dg):
            pass

        def dot(self, p):
            return self.m @ p

        def get_matrix(self):
            return self.m

    r = so.minimize(lambda x: float(((np_(x) - 1) ** 2).sum()), [3.0, -1.0], method="trust-ncg",
                    jac=lambda x: 2 * (x - 1), hess=Identity(), options={"maxiter": 3000})
    assert r.success
    np.testing.assert_allclose(np_(r.x), 1, atol=1e-4)


def test_newton_cg_with_a_strategy():
    r = so.minimize(rosen, [-1.2, 1.0], method="Newton-CG", jac=lambda x: nm.asarray(rosen_grad(x)), hess=so.BFGS(),
                    tol=1e-5)
    assert r.success
    np.testing.assert_allclose(np_(r.x), 1, rtol=1e-4)


@pytest.mark.parametrize("method", ["dogleg", "trust-ncg", "trust-exact", "trust-krylov"])
def test_trust_region_from_nan_is_no_success(method):
    with pytest.raises(ValueError, match="infs or NaNs"):
        so.minimize(lambda x: float((np.asarray(x) ** 2).sum()), [np.nan, 1.0], method=method,
                   jac=lambda x: 2 * np.asarray(x), hess=lambda x: 2 * np.eye(2))


def test_annotations_without_a_value():
    """Names that only a type checker sees: Python 3.14 looks them up when it is asked for the signature."""
    if sys.version_info < (3, 14):
        pytest.skip("they are looked up when the function is defined")
    space = {}
    exec(  # noqa: S102
         "def f(x: Missing, *a: Missing) -> Missing: return ((x - 1) ** 2).sum()\n"
         "def callback(xk: Missing) -> Missing: pass\n"
         "def line(x: Missing, a: Missing) -> Missing: return a * x", space)
    assert so.minimize(space["f"], [0.0, 0.0], method="Nelder-Mead", callback=space["callback"]).success
    assert so.curve_fit(space["line"], [1.0, 2, 3], [2.0, 4, 6])[0][0] == pytest.approx(2)
