"""``sciers.interpolate`` against ``scipy.interpolate``."""

import math
import pickle
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.interpolate as si
import scipy.interpolate as sp

RNG = np.random.default_rng(7)
X = np.sort(RNG.uniform(-3, 5, 12))
AT = np.concatenate((X, RNG.uniform(-4, 6, 30), [np.nan])).reshape(43, 1)
VALUES = {
    "one": (RNG.normal(size=12), 0),
    "steps": (np.repeat([1.0, 3.0, 3.0, 2.0], 3), 0),
    "integers": (RNG.integers(0, 9, 12), 0),
    "complex": (RNG.normal(size=12) + 1j * RNG.normal(size=12), 0),
    "first": (RNG.normal(size=(12, 3, 2)), 0),
    "middle": (RNG.normal(size=(3, 12, 2)), 1),
    "last": (RNG.normal(size=(3, 2, 12)), -1),
}


def close(ours, theirs, tol=1e-9):
    assert isinstance(ours, nm.Array | nm.generic | float | int)
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert ours.shape == theirs.shape
    assert ours.dtype == theirs.dtype
    np.testing.assert_allclose(ours, theirs, rtol=tol, atol=tol)


def same_csr(ours, theirs):
    """The same stored entries, and so also the same zeros."""
    assert (type(ours).__name__, ours.format, ours.shape) == ("csr_array", theirs.format, theirs.shape)
    for name in ("indptr", "indices", "data"):
        close(getattr(ours, name), getattr(theirs, name))


def both(name, *args, **kwargs):
    return getattr(si, name)(*args, **kwargs), getattr(sp, name)(*args, **kwargs)


def same_error(f, *args, **kwargs):
    """That both raise the same."""
    with pytest.raises(Exception) as theirs:
        f(sp, *args, **kwargs)
    with pytest.raises(theirs.type) as ours:
        f(si, *args, **kwargs)
    return str(ours.value), str(theirs.value)


def check_piecewise(a, b):
    """That two interpolants agree, with all that comes from them."""
    close(a.c, b.c, 1e-7)
    close(a.x, b.x)
    assert (a.axis, a.extrapolate) == (b.axis, b.extrapolate)
    for extrapolate in (None, True, False, "periodic"):
        # SciPy's BPoly fails for orders above the degree.
        for nu in range(len(b.c) if isinstance(b, sp.BPoly) else 5):
            close(a(AT, nu, extrapolate), b(AT, nu, extrapolate), 1e-6)
        for ends in ((-1, 2), (3, -2.5), (-9, 17), (X[0], X[0])):
            close(a.integrate(*ends, extrapolate=extrapolate), b.integrate(*ends, extrapolate=extrapolate), 1e-6)
    for nu in range(5):
        close(a.derivative(nu).c, b.derivative(nu).c, 1e-6)
    for nu in range(1, 3):
        close(a.antiderivative(nu).c, b.antiderivative(nu).c, 1e-6)
        assert a.antiderivative(nu).extrapolate == b.antiderivative(nu).extrapolate
    close(a(1.25), b(1.25))


@pytest.mark.parametrize("name", VALUES)
def test_cubics(name):
    y, axis = VALUES[name]
    check_piecewise(*both("CubicSpline", X, y, axis=axis))
    d = np.cos(y.real) + (1j * y if y.dtype.kind == "c" else 0)
    check_piecewise(*both("CubicHermiteSpline", X, y, d, axis=axis))
    if y.dtype.kind == "c":
        for method in ("PchipInterpolator", "Akima1DInterpolator"):
            ours, theirs = same_error(lambda m, f: getattr(m, f)(X, y), method)
            assert ours == theirs
        return
    check_piecewise(*both("PchipInterpolator", X, y, axis=axis))
    for method in ("akima", "makima"):
        check_piecewise(*both("Akima1DInterpolator", X, y, axis=axis, method=method))
    close(si.pchip_interpolate(X, y, [0.5, 1], der=1, axis=axis), sp.pchip_interpolate(X, y, [0.5, 1], der=1, axis=axis))


@pytest.mark.parametrize("bc", ["not-a-knot", "clamped", "natural", ("clamped", "not-a-knot"), ((1, 0.5), (2, -1.0)),
                                ("natural", (1, 2 + 1j)), "periodic"])
@pytest.mark.parametrize("n", [2, 3, 4, 5, 12])
def test_cubic_spline_boundaries(bc, n):
    y = VALUES["one"][0][:n].copy()
    if bc == "periodic":
        y[-1] = y[0]
    a, b = both("CubicSpline", X[:n], y, bc_type=bc)
    close(a.c, b.c, 1e-8)
    assert a.extrapolate == b.extrapolate
    if bc in ("not-a-knot", "clamped", "natural", "periodic") and n > 3:
        close(si.BSpline.from_power_basis(a, bc)(AT), sp.BSpline.from_power_basis(b, bc)(AT), 1e-7)


def test_cubic_errors():
    x, y = [0, 1, 2, 3], [1, 2, 0, 1]
    calls = [
        lambda m: m.CubicSpline([0, 1, 1, 2], y), lambda m: m.CubicSpline([1j, 2], [1, 2]),
        lambda m: m.CubicSpline([x], y), lambda m: m.CubicSpline([1], [1]), lambda m: m.CubicSpline(x, y[:3]),
        lambda m: m.CubicSpline([0, 1, 2, math.inf], y), lambda m: m.CubicSpline(x, [1, 2, math.nan, 1]),
        lambda m: m.CubicSpline(x, y, bc_type="what"), lambda m: m.CubicSpline(x, y, bc_type=("natural", "periodic")),
        lambda m: m.CubicSpline(x, [1, 2, 0, 3], bc_type="periodic"), lambda m: m.CubicSpline(x, y, bc_type=((3, 1), (1, 1))),
        lambda m: m.CubicSpline(x, y, bc_type=((1, [1, 2]), (1, 1))), lambda m: m.CubicSpline(x, y, bc_type=(1, 2, 3)),
        lambda m: m.CubicHermiteSpline(x, y, y[:3]), lambda m: m.Akima1DInterpolator(x, y, method="what"),
        lambda m: m.Akima1DInterpolator(x, y).extend(None, None), lambda m: m.Akima1DInterpolator.from_spline(None),
        lambda m: m.CubicSpline(x, y)(1, -1),
    ]
    for f in calls:
        ours, theirs = same_error(f)
        assert ours == theirs


@pytest.mark.parametrize("basis", ["PPoly", "BPoly"])
@pytest.mark.parametrize("shape", [(4, 11), (1, 11, 2), (5, 11, 2, 3)])
def test_piecewise(basis, shape):
    c = RNG.normal(size=shape)
    for d in (c, c + 1j):
        check_piecewise(*both(basis, d, X))
        a, b = both(basis, d, X[::-1])
        close(a(AT), b(AT), 1e-7)
        other, convert = ("BPoly", "from_power_basis") if basis == "PPoly" else ("PPoly", "from_bernstein_basis")
        close(getattr(getattr(si, other), convert)(a).c, getattr(getattr(sp, other), convert)(b).c, 1e-6)
    if len(shape) == 3:
        a, b = both(basis, RNG.normal(size=(3, 2, 11)), X, axis=1)
        close(a.c, b.c)
        close(a(AT), b(AT), 1e-7)


def test_extend():
    for basis in ("PPoly", "BPoly"):
        for x in ([5.0, 6, 8], [-9.0, -8, -5]):
            a, b = both(basis, np.ones((3, 11, 2)), X)
            # Before the first piece, SciPy only takes the same degree.
            more = RNG.normal(size=(5 if x[0] > 0 else 3, 3, 2))
            a.extend(more, x)
            b.extend(more, x)
            close(a.c, b.c)
            close(a.x, b.x)
    a = [[1.0, 2]]
    for x in ([0.5, 1.5], [3, 2.0], [2.0, 3, 4]):
        ours, theirs = same_error(lambda m, x: m.PPoly(a, [0, 1, 2]).extend(a, x), x)
        assert ours == theirs


def test_roots():
    for k in range(1, 7):
        c = RNG.normal(size=(k, 11))
        for y, jumps, extrapolate in ((0, True, True), (0.3, False, True), (-0.2, True, False)):
            a, b = both("PPoly", c, X)
            close(a.solve(y, jumps, extrapolate), b.solve(y, jumps, extrapolate), 1e-7)
    a, b = both("PPoly", [[0.0, 1], [0, -1]], [0, 1, 3])
    close(a.roots(), b.roots())
    a, b = both("PPoly", RNG.normal(size=(4, 11, 2)), X)
    for r, r2 in zip(a.roots(), b.roots(), strict=True):
        close(r, r2, 1e-7)
    a, b = both("PPoly", RNG.normal(size=(4, 11, 2, 3)), X)
    for i in range(2):
        for j in range(3):
            close(a.roots()[i][j], b.roots()[i, j], 1e-7)


def test_from_derivatives():
    x, y = [0, 1, 3], [[1, 2], [0, 1, 4], [3]]
    y = [np.array(v, dtype=float).reshape(-1, 1) for v in y]
    for orders in (None, 3, [2, 5]):
        try:
            b = sp.BPoly.from_derivatives(x, y, orders)
        except ValueError as e:
            with pytest.raises(ValueError, match=".") as mine:
                si.BPoly.from_derivatives(x, y, orders)
            assert str(mine.value).split()[:3] == str(e).split()[:3]
            continue
        close(si.BPoly.from_derivatives(x, y, orders).c, b.c)


@pytest.mark.parametrize("k", range(6))
@pytest.mark.parametrize("name", VALUES)
def test_interp_spline(k, name):
    y, axis = VALUES[name]
    a, b = both("make_interp_spline", X, y, k, axis=axis)
    for v, w in zip(a.tck, b.tck, strict=True):
        close(v, w, 1e-7)
    for extrapolate in (True, False, "periodic"):
        for nu in range(k + 1):
            close(a(AT, nu, extrapolate), b(AT, nu, extrapolate), 1e-5)
        for ends in ((-1, 2), (3, -2.5), (X[0], X[-1]), (-9, 17)):
            if y.dtype.kind == "c":  # SciPy fails
                parts = [si.BSpline(a.t, c, k).integrate(*ends, extrapolate) for c in (a.c.real, a.c.imag)]
                close(a.integrate(*ends, extrapolate=extrapolate), np.asarray(parts[0]) + 1j * np.asarray(parts[1]))
                continue
            if k == 0 and extrapolate is False:  # SciPy gives NaN
                close(a.integrate(*ends, extrapolate=False), a.integrate(*np.clip(ends, X[0], X[-1]).tolist()))
                continue
            close(a.integrate(*ends, extrapolate=extrapolate), b.integrate(*ends, extrapolate=extrapolate), 1e-5)
    if k:
        close(a.derivative().c, b.derivative().c, 1e-6)
    close(a.antiderivative(2).c, b.antiderivative(2).c, 1e-6)
    close(a.antiderivative(2).t, b.antiderivative(2).t)
    if y.ndim == 1 and y.dtype.kind != "c":
        close(si.PPoly.from_spline(a).c, sp.PPoly.from_spline(b).c, 1e-6)
    for m in (1, 2):
        c, d = a.insert_knot(1.0, m), b.insert_knot(1.0, m)
        close(c.t, d.t)
        close(c.c, d.c, 1e-7)


@pytest.mark.parametrize("k", range(1, 8))
@pytest.mark.parametrize("n", [2, 3, 5, 12])
def test_periodic_spline(k, n):
    for y in (RNG.normal(size=n), RNG.normal(size=(n, 2))):
        y[-1] = y[0]
        a, b = both("make_interp_spline", X[:n], y, k, bc_type="periodic")
        assert a.extrapolate == b.extrapolate
        close(a.t, b.t)
        # For some n and k there is no such spline, or many.
        if np.abs(b.c).max() < 1e3:
            close(a(AT), b(AT), 1e-6)


def test_interp_spline_boundaries():
    y = VALUES["first"][0]
    d = np.ones((3, 2))
    cases = [(3, "natural"), (3, "clamped"), (3, (None, None)), (5, ([(1, d), (2, 0 * d)], [(3, d), (4, d)])),
             (3, ([(2, d)], [(1, 3 * d)])), (3, ([(1, d), (2, d)], None))]
    for k, bc in cases:
        t = None
        if bc is cases[-1][1]:
            t = np.concatenate(([X[0]] * 4, X[1:-1], [X[-1]] * 4))
        a, b = both("make_interp_spline", X, y, k, t, bc_type=bc)
        close(a.c, b.c, 1e-7)
    calls = [
        lambda m: m.make_interp_spline(X, y[:4]), lambda m: m.make_interp_spline([0, 0, 1, 2], [1, 2, 3, 4]),
        lambda m: m.make_interp_spline([0, 3, 1, 2], [1, 2, 3, 4]), lambda m: m.make_interp_spline(X, y, bc_type="what"),
        lambda m: m.make_interp_spline(X, y, 0, bc_type="natural"), lambda m: m.make_interp_spline(X, y, 1, bc_type="natural"),
        lambda m: m.make_interp_spline(X, y, bc_type="periodic"), lambda m: m.make_interp_spline(X, y, t=[1, 2]),
        lambda m: m.make_interp_spline(X, y, bc_type=([(7, d)], [(1, d)])), lambda m: m.make_interp_spline(X, y, 5, bc_type="natural"),
        lambda m: m.BSpline([0, 1, 2], [1], 1), lambda m: m.BSpline([0, 1, 2, 1], [1, 2], 1),
        lambda m: m.BSpline([0, 1, 2, 3], [1], 1), lambda m: m.BSpline([0, 1, 1, 3], [1, 1], 1), lambda m: m.BSpline([0, 1], [1], -1),
    ]
    for f in calls:
        ours, theirs = same_error(f)
        assert ours[:30] == theirs[:30]
    # Points where a B-spline is 0 everywhere (Schoenberg and Whitney).
    with pytest.raises(nm.linalg.LinAlgError, match="singular"):
        si.make_interp_spline([0, 1, 2, 3, 4, 5.0], np.ones(6), t=[0, 0, 0, 0, 0.1, 0.2, 5, 5, 5, 5.0])


def test_basis():
    a, b = si.BSpline.basis_element([0, 1, 3, 4, 6]), sp.BSpline.basis_element([0, 1, 3, 4, 6])
    close(a.c, b.c)
    close(a(AT), b(AT))
    t = np.array([0, 0, 0, 0, 1, 2, 4, 5, 5, 5, 5.0])
    x = np.linspace(0, 5, 9)
    for args in ((x, t, 3), (x + 3, t, 3, "periodic")):
        same_csr(si.BSpline.design_matrix(*args), sp.BSpline.design_matrix(*args))
    with pytest.raises(ValueError, match="Out of bounds"):
        si.BSpline.design_matrix(x + 3, t, 3)


@pytest.mark.parametrize("method", ["qr", "norm-eq"])
def test_lsq_spline(method):
    x = np.linspace(0, 5, 60)
    t = np.array([0, 0, 0, 0, 1, 2, 4, 5, 5, 5, 5.0])
    for y in (np.sin(x), np.exp(1j * x), RNG.normal(size=(60, 2, 3))):
        for w in (None, 1 + x):
            a, b = both("make_lsq_spline", x, y, t, w=w, method=method)
            close(a.c, b.c, 1e-9)


def test_smoothing_spline():
    x = np.sort(RNG.uniform(0, 5, 40))
    y = np.sin(x) + 0.1 * RNG.normal(size=40)
    for w in (None, 1 + x):
        for lam in (None, 0, 0.1, 100.0):
            a, b = both("make_smoothing_spline", x, y, w, lam)
            close(a.t, b.t)
            # The search for lam ends at 1e-5.
            close(a.c, b.c, 1e-3 if lam is None else 1e-6)
    y = np.stack((y, np.cos(x)))
    a, b = both("make_smoothing_spline", x, y, axis=1)
    close(a(x), b(x), 1e-3)


@pytest.mark.parametrize("k", range(1, 6))
def test_splrep(k):
    y = VALUES["one"][0]
    for kwargs in ({}, {"xb": -4, "xe": 7}, {"t": [0, 1.5]}, {"per": 1}, {"s": 1.0}, {"s": 5.0, "w": np.linspace(1, 2, 12)},
                   {"s": 1e3}):
        a, b = both("splrep", X, y, k=k, full_output=1, **kwargs)
        close(a[0][0], b[0][0])
        n = len(b[0][0]) - k - 1
        close(a[0][1][:n], b[0][1][:n], 1e-6)
        assert a[1] == pytest.approx(b[1], abs=1e-6, rel=1e-6)
        assert a[2:] == (b[2], a[3])
    tck, tck2 = both("splrep", X, y, k=k)
    points = np.linspace(-4, 6, 40)
    for ext in (0, 1, 3):
        for der in range(k + 1):
            close(si.splev(points, tck, der, ext), sp.splev(points, tck2, der, ext), 1e-6)
    with pytest.raises(ValueError, match="not in the domain"):
        si.splev(points, tck, ext=2)
    assert si.splint(-1, 3, tck) == pytest.approx(sp.splint(-1, 3, tck2))
    assert si.splint(-10, 30, tck) == pytest.approx(sp.splint(-10, 30, tck2))
    for name in ("splder", "splantider"):
        (t, c, _), (t2, c2, _) = getattr(si, name)(tck), getattr(sp, name)(tck2)
        close(t, t2)
        close(c, c2, 1e-6)
    for v, w in zip(si.spalde([0.5, 1], tck), sp.spalde([0.5, 1], tck2), strict=True):
        close(v, w, 1e-6)
    t, t2 = si.insert(1.0, tck, 2), sp.insert(1.0, tck2, 2)
    close(si.splev(X, t), sp.splev(X, t2), 1e-9)
    if k == 3:
        close(si.sproot(tck, 30), sp.sproot(tck2, 30), 1e-8)


def test_splprep():
    t = np.linspace(0, 6, 30)
    curve = [np.cos(t), np.sin(t) * t]
    for kwargs in ({"s": 0}, {"s": 0.1}, {}, {"s": 0, "k": 2}, {"u": t, "s": 0.5}, {"s": 0, "per": 1}):
        (tck, u), (tck2, u2) = both("splprep", curve, **kwargs)
        close(u, u2)
        close(tck[0], tck2[0], 1e-8)
        for a, b in zip(si.splev(t / 7, tck), sp.splev(t / 7, tck2), strict=True):
            close(a, b, 1e-6)


def test_univariate_spline():
    x = np.linspace(-3, 3, 50)
    y = np.exp(-(x**2)) + 0.1 * RNG.normal(size=50)
    for name, args in (("UnivariateSpline", ()), ("InterpolatedUnivariateSpline", ()), ("LSQUnivariateSpline", ([-1, 0, 1],))):
        a, b = both(name, x, y, *args)
        for s in (0.3, 0.6) if name == "UnivariateSpline" else ():
            a, b = both(name, x, y, s=s)
        close(a.get_knots(), b.get_knots())
        close(a.get_coeffs(), b.get_coeffs(), 1e-6)
        assert a.get_residual() == pytest.approx(b.get_residual(), abs=1e-9)
        close(a(AT[:-1, 0], 1), b(AT[:-1, 0], 1), 1e-5)
        close(a.roots(), b.roots(), 1e-6)
        close(a.derivative()(x), b.derivative()(x), 1e-5)
        close(a.antiderivative()(x), b.antiderivative()(x), 1e-6)
        close(a.derivatives(0.3), b.derivatives(0.3), 1e-5)
        assert a.integral(-1, 2) == pytest.approx(b.integral(-1, 2))
        close(a(7, ext="const"), b(7, ext="const"))
    a, b = both("UnivariateSpline", x, y)
    a.set_smoothing_factor(0.5)
    assert a.get_residual() == pytest.approx(0.5, rel=2e-3)


@pytest.mark.parametrize("kind", ["linear", "nearest", "nearest-up", "previous", "next", "zero", "slinear", "quadratic",
                                  "cubic", 4])
@pytest.mark.parametrize("name", VALUES)
def test_interp1d(kind, name):
    y, axis = VALUES[name]
    mixed = RNG.permutation(12)
    x, y = X[mixed], np.take(y, mixed, axis=axis)
    inside = np.concatenate((X, (X[1:] + X[:-1]) / 2, RNG.uniform(X[0], X[-1], (8,)))).reshape(1, -1)
    a, b = both("interp1d", x, y, kind=kind, axis=axis)
    close(a(inside), b(inside), 1e-7)
    for fill in ("extrapolate", 7.0, (1.0, 2.0), math.nan):
        a, b = both("interp1d", x, y, kind=kind, axis=axis, fill_value=fill, bounds_error=False)
        close(a(AT), b(AT), 1e-5)
    ours, theirs = same_error(lambda m: m.interp1d(x, y, kind=kind, axis=axis)(X[-1] + 2))
    assert ours == theirs
    ours, theirs = same_error(lambda m: m.interp1d(x, y, axis=axis, fill_value=np.ones((2, 9, 9))))
    assert ours == theirs


@pytest.mark.parametrize("name", VALUES)
def test_polynomials(name):
    y, axis = VALUES[name]
    at = np.concatenate((X[:3], RNG.uniform(X[0], X[-1], 5))).reshape(4, 2)
    for kind in ("KroghInterpolator", "BarycentricInterpolator"):
        a, b = both(kind, X, y, axis)
        close(a(at), b(at), 1e-5)
        close(a.derivative(at, 2), b.derivative(at, 2), 1e-4)
        close(a.derivatives(at, 3), b.derivatives(at, 3), 1e-4)
        close(a(0.5), b(0.5), 1e-6)
    close(si.krogh_interpolate(X, y, at, der=[0, 2], axis=axis), sp.krogh_interpolate(X, y, at, der=[0, 2], axis=axis), 1e-4)
    close(si.barycentric_interpolate(X, y, at, der=1, axis=axis), sp.barycentric_interpolate(X, y, at, der=1, axis=axis), 1e-4)


def test_krogh_with_derivatives():
    a, b = both("KroghInterpolator", [0, 0, 0, 1, 1, 3], [1, 2.0, -1, 4, 0, 2])
    close(a.c, b.c)
    close(a.derivatives([0, 1, 2]), b.derivatives([0, 1, 2]))


def test_barycentric_more_points():
    for n in (7, 8):
        a = si.BarycentricInterpolator(X[:n], X[:n] ** 2)
        a.add_xi(X[n:], np.sin(X[n:]))
        # SciPy's add_xi goes wrong for an even number of old points: the weights get different signs.
        b = sp.BarycentricInterpolator(X, np.concatenate((X[:n] ** 2, np.sin(X[n:]))))
        close(a(0.3), b(0.3), 1e-7)
    a.set_yi(X)
    assert a(0.3) == pytest.approx(0.3)
    # Many points, in any order.
    x = np.cos(np.linspace(0, np.pi, 1500))
    assert float(si.BarycentricInterpolator(x, np.sin(x))(0.123)) == pytest.approx(math.sin(0.123))


GRID = np.array([0, 1, 2.5, 3, 4, 6]), np.linspace(5, -1, 7), np.arange(8.0)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("method", ["linear", "nearest", "slinear", "cubic", "quintic", "pchip"])
def test_regular_grid(method, ndim):
    points = GRID[:ndim]
    shape = tuple(len(p) for p in points)
    xi = RNG.uniform(0.2, 4.8, (9, 2, ndim))
    for values in (RNG.normal(size=shape), RNG.normal(size=(*shape, 2))):
        # SciPy solves iteratively.
        kwargs = {"solver_args": {"atol": 1e-13, "rtol": 1e-13}} if method in ("cubic", "quintic", "slinear") else {}
        a, b = both("RegularGridInterpolator", points, values, method, False, None, **kwargs)
        close(a(xi), b(xi), 1e-7)
        close(a(xi + 3), b(xi + 3), 1e-6)
        a.fill_value = b.fill_value = 9.5
        close(a(xi + 3), b(xi + 3), 1e-6)
        if kwargs:
            nu = [1] * ndim
            close(a(xi, nu=nu), b(xi, nu=nu), 1e-5)
        close(a(xi, "linear"), b(xi, "linear"), 1e-9)
    if method != "pchip":
        a, b = both("interpn", points, RNG.normal(size=shape) * 1j, xi, method)
        close(a, b, 1e-3)
    # With descending points SciPy rounds what it finds between integers.
    a = si.RegularGridInterpolator(points, np.ones(shape, dtype=int), method)
    close(a(xi[0]), np.ones(2))


def test_regular_grid_errors():
    p, v = ([0, 1, 2], [0, 1.0]), np.ones((3, 2))
    calls = [
        lambda m: m.RegularGridInterpolator(p, v, "what"), lambda m: m.RegularGridInterpolator(p, v, "cubic"),
        lambda m: m.RegularGridInterpolator(p, v.T), lambda m: m.RegularGridInterpolator(p, v[0]),
        lambda m: m.RegularGridInterpolator(([0, 2, 1], [0, 1]), v), lambda m: m.RegularGridInterpolator(p, v, fill_value=1j),
        lambda m: m.RegularGridInterpolator(p, v)([1, 5]), lambda m: m.RegularGridInterpolator(p, v)([[1, 5, 6]]),
        lambda m: m.RegularGridInterpolator(p, v)([1, 1], nu=[1, 0]), lambda m: m.interpn(p, v, [1, 1], "what"),
    ]
    for f in calls:
        ours, theirs = same_error(f)
        assert ours[:40] == theirs[:40]


def test_nd_spline():
    t = np.array([0, 0, 0, 0, 1, 2, 4, 5, 5, 5, 5.0]), np.array([0, 0, 0, 1, 2, 2, 2.0])
    c = RNG.normal(size=(7, 4, 2))
    xi = RNG.uniform(0, 2, (5, 3, 2))
    a, b = si.NdBSpline(t, c, (3, 2)), sp.NdBSpline(t, c, (3, 2))
    for extrapolate in (True, False):
        for nu in (None, (1, 0), (2, 1)):
            close(a(3 * xi, nu=nu, extrapolate=extrapolate), b(3 * xi, nu=nu, extrapolate=extrapolate))
    close(a.derivative((1, 2))(xi), b.derivative((1, 2))(xi))
    m, m2 = si.NdBSpline.design_matrix(xi[0], t, (3, 2)), sp.NdBSpline.design_matrix(xi[0], t, (3, 2)).toarray()
    assert m.shape == (3, 28)
    # SciPy's stops at the last column with something in it.
    close(m.toarray()[:, :m2.shape[1]], m2)


@pytest.mark.parametrize("kernel", ["linear", "thin_plate_spline", "cubic", "quintic", "multiquadric",
                                    "inverse_multiquadric", "inverse_quadratic", "gaussian"])
def test_rbf(kernel):
    y, x = RNG.uniform(-1, 1, (40, 2)), RNG.uniform(-1, 1, (15, 2))
    for d in (np.sin(y[:, 0]), RNG.normal(size=(40, 2, 2)), y[:, 0] + 1j * y[:, 1]):
        for kwargs in ({}, {"smoothing": 0.1}, {"smoothing": np.linspace(0, 1, 40)}, {"neighbors": 12}, {"degree": 3}, {"degree": -1}):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                a, b = both("RBFInterpolator", y, d, kernel=kernel, epsilon=2.0, **kwargs)
            close(a(x), b(x), 1e-4)
    close(pickle.loads(pickle.dumps(a))(x), a(x))
    with pytest.raises(nm.linalg.LinAlgError, match="full column rank"):
        si.RBFInterpolator(np.ones((9, 2)), np.ones(9))


def test_not_implemented():
    x = np.linspace(0, 1, 9)
    calls = [
        lambda: si.interp1d(x, x, "what"),
    ]
    for f in calls:
        with pytest.raises(NotImplementedError):
            f()


@pytest.mark.parametrize("kind", ["linear", "nearest", "nearest-up", "previous", "next"])
def test_interp1d_at_points_in_any_order(kind):
    """Each search starts where the one before ended: points that go up, down and jump, on repeated knots."""
    x = np.asarray([0.0, 1.0, 1.0, 2.0, 4.0, 4.0, 4.0, 7.0, 8.0])
    y = np.arange(9.0) ** 2
    up = np.linspace(-1, 9, 81)
    at = np.concatenate([up, up[::-1], np.random.default_rng(0).permutation(up), x, [np.nan, 3.0, np.nan]])
    ours = si.interp1d(x, y, kind, bounds_error=False, fill_value="extrapolate")(at)
    theirs = sp.interp1d(x, y, kind, bounds_error=False, fill_value="extrapolate")(at)
    np.testing.assert_allclose(ours.tolist(), theirs, rtol=1e-12)


@pytest.mark.parametrize("mest", [0, 1, 4, 10, 60])
def test_sproot_of_many_roots(mest):
    x = np.linspace(0.1, 30, 200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours, theirs = (m.sproot(m.splrep(x, np.sin(4 * x)), mest) for m in (si, sp))
    np.testing.assert_allclose(np.asarray(ours), theirs, rtol=1e-12)


@pytest.mark.parametrize("n", [5, 12, 400])
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_quick_ways_of_splines(n, k):
    if n <= k:
        return
    x = np.linspace(-3, 5, n) + RNG.uniform(0, 3 / n, n)
    y = np.sin(3 * x) + 0.3
    ours, theirs = si.splrep(x, y, k=k), sp.splrep(x, y, k=k)
    for a, b in zip(ours, theirs, strict=True):
        close(a, b, 1e-7)
    ends = [x[0] - 1, x[0], x[1], 0.5 * (x[0] + x[-1]), x[-2], x[-1], x[-1] + 2]
    for a in ends:
        for b in ends:
            assert si.splint(a, b, theirs) == pytest.approx(sp.splint(a, b, theirs), rel=1e-11, abs=1e-12)
            for extrapolate in (True, False, "periodic"):
                f, g = si.BSpline(*theirs).integrate(a, b, extrapolate), sp.BSpline(*theirs).integrate(a, b, extrapolate)
                np.testing.assert_allclose(np.asarray(f), g, rtol=1e-6, atol=1e-10)
    for at in (x[:3], x[-1:], x[2] + 0.001):
        for a, b in zip(si.spalde(at, theirs), sp.spalde(at, theirs), strict=True):
            np.testing.assert_allclose(np.asarray(a), b, rtol=1e-8, atol=1e-8)
    if k == 3:
        for mest in (0, 2, 500):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                roots, zeros = np.asarray(si.sproot(theirs, mest)), sp.PPoly.from_spline(theirs).roots(extrapolate=False)
            np.testing.assert_allclose(roots, zeros[:mest], rtol=1e-11, atol=1e-12)
