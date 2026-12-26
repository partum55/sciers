"""Rational functions, ``NdPPoly`` and the older names against ``scipy.interpolate``."""

import pickle
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.interpolate as si
import scipy.interpolate as sp

RNG = np.random.default_rng(5)
X = np.linspace(-1, 1, 200)
AT = np.append(RNG.uniform(-1, 1, 30), X[:9]).reshape(3, 13)


def close(ours, theirs, tol=1e-9):
    assert isinstance(ours, nm.Array | nm.generic)
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert (ours.shape, ours.dtype) == (theirs.shape, theirs.dtype)
    np.testing.assert_allclose(ours, theirs, rtol=tol, atol=tol)


def quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def both(name, *args, **kwargs):
    return [quiet(getattr(m, name), *args, **kwargs) for m in (si, sp)]


def same_error(f):
    with pytest.raises(Exception) as theirs:
        f(sp)
    with pytest.raises(theirs.type) as ours:
        f(si)
    return str(ours.value), str(theirs.value)


def same_set(ours, theirs, size, tol):
    """That both have the same numbers less than ``size``, in any order."""
    assert ours.dtype == theirs.dtype
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    for a, b in ((ours, theirs), (theirs, ours)):
        for z in a[np.abs(a) < size]:
            assert np.abs(b - z).min() < tol


@pytest.mark.parametrize("f", [np.exp, lambda x: np.tan(2 * x + 0.1), lambda x: 1 / (x - 2j), lambda x: x * 0,
                               lambda x: np.exp(x).astype(np.float32)])
def test_aaa(f):
    for kwargs in ({}, {"max_terms": 5}, {"rtol": 1e-4}):
        a, b = both("AAA", X, f(X), **kwargs)
        close(a(AT), b(AT), 1e-5 if a.weights.dtype == nm.float32 else 1e-7)
        assert len(a.errors) == len(b.errors)
        assert a.errors.dtype == b.errors.dtype
        close(a.support_points, b.support_points)
        close(a.support_values, b.support_values)
    a, b = both("AAA", X, f(X), rtol=1e-3)
    same_set(a.poles(), b.poles(), 4, 1e-3)
    same_set(a.roots(), b.roots(), 4, 1e-3)


@pytest.mark.parametrize("f", [np.abs, lambda x: x > 0.0])
def test_aaa_of_what_is_not_smooth(f):
    """The points are taken in another order than in SciPy where errors differ by rounding, but it is as near."""
    a, b = both("AAA", X, f(X))
    assert abs(len(a.errors) - len(b.errors)) < 9
    assert np.abs(np.asarray(a(X)) - f(X)).max() < 1e-12
    at = AT[np.abs(AT) > 0.02]
    np.testing.assert_allclose(np.asarray(a(at)), f(at), atol=1e-9)


def test_aaa_finds_poles():
    x = np.linspace(-1.337, 2, 400)
    with np.errstate(divide="ignore"):
        y = np.exp(x) / x
    r = si.AAA(x, y)
    at = np.argmin(np.abs(np.asarray(r.poles())))
    assert abs(r.poles()[at]) < 1e-10
    assert abs(r.residues()[at] - 1) < 1e-10
    # A pole on a point, NaN, copies, and points in any order.
    x = np.concatenate((x, [0.0, 0.0, 1.0, 1.0]))
    y = np.concatenate((y, [np.inf, np.nan, np.e, np.e]))
    i = RNG.permutation(len(x))
    s = si.AAA(x[i], y[i])
    close(s(np.array([0.5, 1.5])), np.exp([0.5, 1.5]) / [0.5, 1.5], 1e-9)
    assert np.isnan(np.asarray(s(np.nan)))
    assert np.isfinite(np.asarray(r(np.inf)))
    assert r([]).shape == (0,)


def test_aaa_cleans_up():
    z = np.exp(np.linspace(-0.5, 0.5 + 15j * np.pi, 1000))
    y = np.tan(np.pi * z / 2)
    with pytest.warns(RuntimeWarning, match="failed to converge"):
        r = si.AAA(z, y, rtol=0, max_terms=60, clean_up=False)
    before = len(r.poles())
    with pytest.warns(RuntimeWarning, match="Froissart"):
        count = r.clean_up()
    assert count >= 1
    assert len(r.poles()) < before
    np.testing.assert_allclose(np.asarray(r(z)), y, atol=1e-9, rtol=1e-9)


def test_rational_errors():
    for f in (lambda m: m.AAA([0], [1, 1]), lambda m: m.AAA([[0], [0]], [[1], [1]]), lambda m: m.AAA([np.inf], [1]),
              lambda m: m.AAA([1], [1], max_terms=1.0), lambda m: m.AAA([1], [1], max_terms=-1), lambda m: m.AAA([], []),
              lambda m: m.AAA([1, 2], [np.nan] * 2), lambda m: m.FloaterHormannInterpolator([[0]], [0], d=0),
              lambda m: m.FloaterHormannInterpolator([0], 0, d=0), lambda m: m.FloaterHormannInterpolator([0], [0], d=1),
              lambda m: m.FloaterHormannInterpolator([0, 1], np.ones((2, 2)), d=1).residues()):
        same_error(f)


@pytest.mark.parametrize("d", [0, 1, 3, 8])
def test_floater_hormann(d):
    x = np.sort(RNG.uniform(-1, 1, 20))
    for x_, y, axis in ((x, np.sin(x), 0), (x[::-1], RNG.normal(size=(3, 20, 2)), 1), (x + 1j * x, np.exp(1j * x), 0),
                        (x.astype(np.float32), x.astype(np.float32), 0), (np.arange(20), np.arange(20), 0)):
        a, b = both("FloaterHormannInterpolator", x_, y, d=d, axis=axis)
        if y.dtype == np.float32:
            # The weights of SciPy have only the digits of float32 here, which are too few for a large d.
            double = sp.FloaterHormannInterpolator(x_.astype(float), y.astype(float), d=d)
            for at in (AT[0, :5], AT[0, 0], x_[:4]):
                close(a(at), double(at).astype(a(at).dtype), 1e-5)
            continue
        close(a.weights / np.abs(b.weights).max(), b.weights / np.abs(b.weights).max(), 1e-7)
        for at in (AT[0, :5], AT[0, 0], np.asarray(x_)[:4]):
            close(a(at), b(at), 1e-4 if x_.dtype.kind == "c" else 1e-7)
        if y.ndim == 1 and d < 8:
            same_set(a.poles(), b.poles(), 1.5, 1e-4)


@pytest.mark.parametrize("dtype", [float, complex])
def test_nd_ppoly(dtype):
    x = [np.sort(RNG.uniform(0, 1, n)) for n in (4, 3, 5)]
    c = RNG.normal(size=(3, 4, 2, 3, 2, 4, 2)).astype(dtype)
    if dtype is complex:
        c *= 1 + 0.5j
    a, b = both("NdPPoly", c, x)
    at = RNG.uniform(-0.2, 1.2, (6, 5, 3))
    at[0, 0, 1] = np.nan
    for nu in (None, (1, 0, 1), (0, 5, 0)):
        for extrapolate in (None, False):
            close(a(at, nu, extrapolate), b(at, nu, extrapolate), 1e-8)
    for nu in ((1, 2, 0), (3, 0, 2)):
        close(a.derivative(nu).c, b.derivative(nu).c)
        close(a.antiderivative(nu).c, b.antiderivative(nu).c)
    close(a.integrate(((0, 1), (0.2, 0.7), (1, 0.5))), b.integrate(((0, 1), (0.2, 0.7), (1, 0.5))))
    p, q = a.integrate_1d(0.1, 0.9, 1), b.integrate_1d(0.1, 0.9, 1)
    close(p.c, q.c)
    close(p(at[..., :2]), q(at[..., :2]))
    close(pickle.loads(pickle.dumps(a))(at), a(at))
    one, other = both("NdPPoly", c[:, 0, 0, :, 0, 0, 0], x[:1])
    close(one(at[..., 0].ravel()), other(at[..., 0].ravel()))
    close(one.integrate_1d(0, 1, 0), other.integrate_1d(0, 1, 0))
    for f in (lambda m: m.NdPPoly(c, x[:2]), lambda m: m.NdPPoly(c, [v[::-1] for v in x]), lambda m: m.NdPPoly(c[0], x),
              lambda m: m.NdPPoly(c, x)(at, (1, 0)), lambda m: m.NdPPoly(c, x)(at, (-1, 0, 0)),
              lambda m: m.NdPPoly(c, x).integrate([(0, 1)])):
        same_error(f)


@pytest.mark.parametrize("function", ["multiquadric", "inverse multiquadric", "Gaussian", "linear", "cubic", "quintic", "thin-plate"])
def test_rbf(function):
    x, y = RNG.uniform(0, 1, (2, 30))
    for kwargs in ({}, {"smooth": 0.1, "epsilon": 2}, {"norm": "cityblock"}):
        a, b = both("Rbf", x, y, np.sin(x) + y, function=function, **kwargs)
        assert a.function == b.function
        close(a(x[:6].reshape(2, 3), y[:6].reshape(2, 3)), b(x[:6].reshape(2, 3), y[:6].reshape(2, 3)), 1e-4)
        close(a.A, b.A)
        close(a(0.4, 0.6), b(0.4, 0.6), 1e-4)


def test_rbf_options():
    x, y = RNG.uniform(0, 1, (2, 30))
    two = np.stack((x + y, x * y), axis=1)
    a, b = both("Rbf", x, y, two, mode="N-D")
    close(a(x, y), b(x, y), 1e-6)
    a, b = si.Rbf(x, y, x + y, function=lambda r: nm.exp(-r)), sp.Rbf(x, y, x + y, function=lambda r: np.exp(-r))
    close(a(y, x), b(y, x), 1e-6)
    a = si.Rbf(x, y, x + y, function=lambda self, r: nm.exp(-r / self.scale), scale=0.5)
    b = sp.Rbf(x, y, x + y, function=lambda self, r: np.exp(-r / self.scale), scale=0.5)
    close(a(y, x), b(y, x), 1e-6)
    for f in (lambda m: m.Rbf(x, y, x[1:]), lambda m: m.Rbf(x, y, x, function="what"), lambda m: m.Rbf(x, y, x, mode="2-D"),
              lambda m: m.Rbf(x, y, x)(x, y[1:])):
        same_error(f)


def test_interp2d():
    assert "RectBivariateSpline" in same_error(lambda m: m.interp2d([0, 1], [0, 1], [[0, 1], [1, 2]]))[0]
