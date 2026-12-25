"""The complex step (``'cs'``) for derivatives, against SciPy."""

import math

import numers as nm
import numpy as np
import pytest
import sciers.optimize as oo
import scipy.optimize as so

X0 = [-1.2, 1.0]
BOTH = [(so, np), (oo, nm)]


def rosen(x):
    return (100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2).sum()


def gradient(xp):
    return lambda x: xp.stack([-400 * x[0] * (x[1] - x[0]**2) - 2 * (1 - x[0]), 200 * (x[1] - x[0]**2)])


def residuals(xp):
    return lambda x: xp.stack([10 * (x[1] - x[0]**2), 1 - x[0], xp.exp(x[1] * 0.1) - 1.1])


@pytest.mark.parametrize("method", ["BFGS", "CG", "L-BFGS-B", "SLSQP", "trust-constr"])
def test_minimize(method):
    theirs, ours = (lib.minimize(rosen, X0, method=method, jac="cs") for lib, _ in BOTH)
    assert (ours.nfev, ours.njev, ours.status) == (theirs.nfev, theirs.njev, theirs.status)
    np.testing.assert_allclose(ours.x.tolist(), theirs.x, atol=1e-7)


def test_tnc():
    # TNC takes differences of the gradient, which turn on its last digit.
    theirs, ours = (lib.minimize(rosen, X0, method="TNC", jac="cs") for lib, _ in BOTH)
    assert ours.success and theirs.success
    assert ours.nfev == pytest.approx(theirs.nfev, rel=0.2)


@pytest.mark.parametrize("method", ["Newton-CG", "trust-ncg", "trust-krylov", "trust-constr"])
def test_hessian(method):
    theirs, ours = (lib.minimize(rosen, X0, method=method, jac=gradient(xp), hess="cs") for lib, xp in BOTH)
    assert ours.success and theirs.success
    assert ours.nit == theirs.nit
    assert ours.njev == pytest.approx(theirs.njev, abs=5)
    np.testing.assert_allclose(ours.x.tolist(), theirs.x, atol=1e-5)


@pytest.mark.parametrize("call", [
    lambda lib, xp: lib.minimize(rosen, X0, method="Newton-CG", jac="cs"),
    lambda lib, xp: lib.minimize(rosen, X0, method="trust-ncg", jac="cs", hess="2-point"),
    lambda lib, xp: lib.minimize(rosen, X0, method="trust-constr", jac="cs", hess="cs"),
])
def test_not_possible(call):
    for lib, xp in BOTH:
        with pytest.raises(ValueError):
            call(lib, xp)


def test_constraint():
    theirs, ours = (lib.minimize(rosen, [0.0, 0.0], method="trust-constr", jac="cs",
                                 constraints=lib.NonlinearConstraint(lambda x: x[0]**2 + x[1]**2, -math.inf, 1.0,
                                                                     jac="cs")) for lib, _ in BOTH)
    assert (ours.nfev, ours.status) == (theirs.nfev, theirs.status)
    np.testing.assert_allclose(ours.x.tolist(), theirs.x, atol=1e-6)


def test_arguments_and_step():
    theirs, ours = (lib.minimize(lambda x, a: ((x - a)**2).sum(), X0, args=(2.0,), jac="cs",
                                 options={"finite_diff_rel_step": 1e-5}) for lib, _ in BOTH)
    assert (ours.nfev, ours.njev) == (theirs.nfev, theirs.njev)
    np.testing.assert_allclose(ours.x.tolist(), theirs.x, atol=1e-9)


@pytest.mark.parametrize("kwargs", [{"method": "trf"}, {"method": "dogbox"}, {"method": "lm"},
                                    {"jac_sparsity": [[1, 1], [1, 0], [0, 1]]}])
def test_least_squares(kwargs):
    theirs, ours = (lib.least_squares(residuals(xp), X0, jac="cs", **kwargs) for lib, xp in BOTH)
    assert (ours.nfev, ours.njev, ours.status) == (theirs.nfev, theirs.njev, theirs.status)
    np.testing.assert_allclose(ours.x.tolist(), theirs.x, atol=1e-9)
    jac = ours.jac.toarray() if hasattr(ours.jac, "toarray") else ours.jac
    exact = theirs.jac.toarray() if hasattr(theirs.jac, "toarray") else theirs.jac
    # Exact to rounding, where differences have half of the digits.
    np.testing.assert_allclose(jac.tolist(), exact, rtol=1e-12, atol=1e-12)


def decay(xp):
    return lambda t, a, b: a * xp.exp(-b * t)


def test_curve_fit():
    theirs, ours = (lib.curve_fit(decay(xp), xp.asarray([0.0, 1, 2, 3]), xp.asarray([2.0, 1.1, 0.7, 0.4]), jac="cs",
                                  method="trf")[0] for lib, xp in BOTH)
    np.testing.assert_allclose(ours.tolist(), theirs, rtol=1e-10)


@pytest.mark.parametrize("x0", [[math.nan, 1.0], [math.inf, -math.inf], [1e300, 1.0], [1e-300, -0.0], [1e10, -1e10]])
def test_starts_of_all_kinds(x0):
    result = oo.minimize(lambda x: ((x - 1)**2).sum(), x0, jac="cs", options={"maxiter": 50})
    assert result.nit <= 50


def test_hessian_of_a_constraint():
    constraint = oo.NonlinearConstraint(lambda x: x[0], 0, 1, jac=lambda x: nm.asarray([[1.0, 0.0]]), hess="cs")
    with pytest.raises(NotImplementedError):
        oo.minimize(rosen, X0, method="trust-constr", constraints=constraint)
