"""tanhsinh, nsum, the elementwise solvers and the differences against SciPy."""

import numpy as np
import pytest
import sciers.differentiate
import sciers.integrate
import sciers.optimize

scipy_differentiate = pytest.importorskip("scipy.differentiate")
scipy_integrate = pytest.importorskip("scipy.integrate")
scipy_elementwise = pytest.importorskip("scipy.optimize.elementwise")
import scipy.optimize

inf, nan = np.inf, np.nan


def close(ours, theirs, keys, rtol=1e-12, atol=0.0):
    for key in keys:
        a, b = getattr(ours, key), getattr(theirs, key)
        if isinstance(b, tuple):
            for x, y in zip(a, b, strict=True):
                np.testing.assert_allclose(np.asarray(x), y, rtol=rtol, atol=atol, err_msg=key)
            continue
        assert np.shape(a) == np.shape(b), key
        np.testing.assert_allclose(np.asarray(a), b, rtol=rtol, atol=atol, err_msg=key)


@pytest.mark.parametrize(
    ("a", "b", "kwargs"),
    [
        (0.0, 1.0, {}),
        (0.0, [1.0, inf, nan, 0.0], {}),
        (-inf, inf, {}),
        (inf, 0.0, {}),
        (0.0, inf, {"log": True}),
        (0.0, 1.0, {"minlevel": 0, "maxlevel": 3}),
        (0.0, [1.0, 2.0], {"preserve_shape": True}),
    ],
)
def test_tanhsinh(a, b, kwargs):
    def f(x):
        return -x**2 if kwargs.get("log") else np.exp(-(x**2))

    ours = sciers.integrate.tanhsinh(f, a, b, **kwargs)
    theirs = scipy_integrate.tanhsinh(f, a, b, **kwargs)
    close(ours, theirs, ["integral", "status", "nfev", "maxlevel"])
    close(ours, theirs, ["error"], rtol=1e-4, atol=2e-15)


@pytest.mark.parametrize(
    ("a", "b", "step"),
    [
        (1, 10, 1),
        (1, inf, 1),
        (-inf, -1, 1),
        (-inf, inf, 1),
        (1, [inf, 100.0, 0.0, nan], 0.5),
        (1, 10, [0.0, -1.0, inf]),
    ],
)
def test_nsum(a, b, step):
    def f(k):
        return 1 / (k**2 + 1)

    ours = sciers.integrate.nsum(f, a, b, step=step)
    theirs = scipy_integrate.nsum(f, a, b, step=step)
    close(ours, theirs, ["sum", "status", "nfev"])
    close(ours, theirs, ["error"], rtol=1e-4, atol=1e-12)


def test_solvers():
    c = np.asarray([0.5, 1.5, 30.0])

    def f(x, c):
        return x**3 - c

    args = (c,)
    ours = sciers.optimize.elementwise.find_root(f, (-1.0, 10.0), args=args)
    theirs = scipy_elementwise.find_root(f, (-1.0, 10.0), args=args)
    close(ours, theirs, ["x", "status", "nit", "nfev", "bracket"])

    def g(x, c):
        return (x - c) ** 2 + 1

    ours = sciers.optimize.elementwise.find_minimum(g, (-1.0, 1.0, 40.0), args=args)
    theirs = scipy_elementwise.find_minimum(g, (-1.0, 1.0, 40.0), args=args)
    close(ours, theirs, ["x", "f_x", "status", "nit", "nfev", "bracket"])

    ours = sciers.optimize.elementwise.bracket_root(f, 0.0, xmin=-5.0, args=args)
    theirs = scipy_elementwise.bracket_root(f, 0.0, xmin=-5.0, args=args)
    close(ours, theirs, ["status", "nit", "nfev", "bracket", "f_bracket"])

    ours = sciers.optimize.elementwise.bracket_minimum(g, 0.0, xmax=100.0, args=args)
    theirs = scipy_elementwise.bracket_minimum(g, 0.0, xmax=100.0, args=args)
    close(ours, theirs, ["status", "nit", "nfev", "bracket", "f_bracket"])


@pytest.mark.parametrize("kwargs", [{}, {"order": 2, "maxiter": 3}, {"step_direction": [-1, 0, 1]}])
def test_derivative(kwargs):
    x = np.asarray([0.5, 1.0, 2.0])
    ours = sciers.differentiate.derivative(np.exp, x, **kwargs)
    theirs = scipy_differentiate.derivative(np.exp, x, **kwargs)
    close(ours, theirs, ["df"], rtol=1e-11)
    close(ours, theirs, ["status", "nit", "nfev"])


def test_jacobian_and_hessian():
    x = np.asarray([0.5, 1.5])
    ours = sciers.differentiate.jacobian(scipy.optimize.rosen, x)
    theirs = scipy_differentiate.jacobian(scipy.optimize.rosen, x)
    close(ours, theirs, ["df"], rtol=1e-8)
    close(ours, theirs, ["status"])
    ours = sciers.differentiate.hessian(scipy.optimize.rosen, x)
    np.testing.assert_allclose(np.asarray(ours.ddf), scipy.optimize.rosen_hess(x), rtol=1e-7)


@pytest.mark.parametrize("value", [nan, inf, -inf, 0.0, -0.0, 1e-300, 1e300, 1e10])
def test_special_values_end(value):
    """Every solver ends, and reports no success for a NaN."""

    def f(x):
        return x - value

    results = [
        sciers.integrate.tanhsinh(np.exp, value, 1.0),
        sciers.integrate.nsum(np.exp, value, value),
        sciers.optimize.elementwise.find_root(f, (-1.0, value)),
        sciers.optimize.elementwise.bracket_root(f, value),
        sciers.optimize.elementwise.bracket_minimum(f, value),
        sciers.differentiate.derivative(np.sin, value),
    ]
    if np.isnan(value):
        assert not any(np.any(np.asarray(r.success)) for r in results)


def test_exceptions_and_callbacks():
    class Stop(Exception):
        pass

    def fail(x):
        raise Stop

    with pytest.raises(Stop):
        sciers.integrate.tanhsinh(fail, 0.0, 1.0)

    seen = []

    def callback(result):
        seen.append(result.nit)
        if result.nit == 2:
            raise StopIteration

    found = sciers.optimize.elementwise.find_root(np.cos, (0.0, 3.0))
    assert found.success
    stopped = sciers.differentiate.derivative(np.exp, 1.0, tolerances={"atol": 0, "rtol": 0}, callback=callback)
    assert stopped.status == -4
    assert seen[-1] == 2
