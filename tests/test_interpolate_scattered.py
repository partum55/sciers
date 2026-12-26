"""``griddata`` and the interpolators of scattered points against ``scipy.interpolate``."""

import pickle
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.interpolate as si
import sciers.spatial
import scipy.interpolate as sp

RNG = np.random.default_rng(3)
KINDS = ("LinearNDInterpolator", "CloughTocher2DInterpolator", "NearestNDInterpolator")


def close(ours, theirs, tol=1e-9):
    assert isinstance(ours, nm.Array)
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert (ours.shape, ours.dtype) == (theirs.shape, theirs.dtype)
    np.testing.assert_allclose(ours, theirs, rtol=tol, atol=tol)


def values(x, kind):
    y = np.sin(3 * x[:, 0]) + x[:, 1] ** 2
    return {"real": y, "float32": y.astype(np.float32), "integers": np.arange(len(x)), "complex": y + 1j * x[:, 0],
            "more": np.stack((y, x[:, 0], y * 0, x[:, 1]), axis=1).reshape(-1, 2, 2)}[kind]


@pytest.mark.parametrize("kind", ["real", "float32", "integers", "complex", "more"])
@pytest.mark.parametrize("name", KINDS)
def test_interpolators(name, kind):
    x = RNG.uniform(-1, 2, (60, 2)) * [1, 50]
    y = values(x, kind)
    at = RNG.uniform(-1.5, 2.5, (7, 20, 2)) * [1, 50]
    for rescale in (False, True):
        a, b = getattr(si, name)(x, y, rescale=rescale), getattr(sp, name)(x, y, rescale=rescale)
        close(a(at), b(at), 1e-5)
        close(a(at[..., 0], at[..., 1]), b(at[..., 0], at[..., 1]), 1e-5)
        close(a(at[0, :, 0], 1.0), b(at[0, :, 0], 1.0), 1e-5)
        close(a(at[:0]), b(at[:0]))
        close(pickle.loads(pickle.dumps(a))(at), a(at))
    close(a(x), y.astype(np.result_type(y, float)), 1e-6)


@pytest.mark.parametrize("ndim", [2, 3, 4])
def test_griddata(ndim):
    x, at = RNG.uniform(size=(80, ndim)), RNG.uniform(size=(40, ndim))
    y = np.stack((x.sum(axis=1), np.cos(x[:, 0])), axis=1)
    for method in ("nearest", "linear"):
        close(si.griddata(x, y, at, method, -7.0), sp.griddata(x, y, at, method, -7.0), 1e-8)
    if ndim > 2:
        with pytest.raises(ValueError, match="Unknown interpolation method 'cubic' for"):
            si.griddata(x, y, at, "cubic")
    x = x[:, 0]
    for method in ("nearest", "linear", "cubic"):
        close(si.griddata(x, y, at[:, 0], method), sp.griddata(x, y, at[:, 0], method), 1e-6)
        close(si.griddata((x,), y, (at,), method), sp.griddata((x,), y, (at,), method), 1e-6)


def test_given_triangulation():
    x = RNG.uniform(size=(30, 2))
    tri, y, at = sciers.spatial.Delaunay(x), values(x, "complex"), RNG.uniform(size=(50, 2))
    for name in KINDS[:2]:
        f = getattr(si, name)(tri, y, fill_value=2j)
        assert f.tri is tri
        close(f(at), getattr(sp, name)(x, y, fill_value=2j)(at), 1e-5)
        with pytest.raises(ValueError, match="Rescaling is not supported"):
            getattr(si, name)(tri, y, rescale=True)
    f = si.CloughTocher2DInterpolator(tri, None)
    assert f.values is None
    f._set_values(y)
    close(f(at), si.CloughTocher2DInterpolator(x, y)(at))


def test_gradients_are_the_smoothest():
    """At the solution, no change of a gradient makes the integrals over the edges less."""
    x = RNG.uniform(size=(25, 2))
    y = values(x, "real")
    f = si.CloughTocher2DInterpolator(x, y, tol=1e-13, maxiter=10000)
    edges = {(a, b) for s in f.tri.simplices.tolist() for a in s for b in s if a < b}
    a, b = np.asarray(sorted(edges)).T
    e = x[b] - x[a]
    cube = np.linalg.norm(e, axis=1) ** 3

    def bend(grad):
        da, db = (grad[a] * e).sum(axis=1), -(grad[b] * e).sum(axis=1)
        return ((4 * (da**2 - da * db + db**2) + 12 * (y[a] - y[b]) * (da - db) + 12 * (y[a] - y[b]) ** 2) / cube).sum()

    grad = np.asarray(f.grad)[:, 0]
    least = bend(grad)
    for _ in range(50):
        assert bend(grad + RNG.normal(size=grad.shape) * 1e-3) > least


def test_duplicate_and_collinear_points():
    x = np.asarray([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [1, 1], [0, 0], [0.5, 0]])
    y, at = np.arange(9.0), RNG.uniform(0, 1, (30, 2)) * [2, 1]
    y[6:8] = y[[4, 0]]
    for name in KINDS:
        out = getattr(si, name)(x, y)(at)
        assert nm.isfinite(out).all()
        np.testing.assert_allclose(getattr(si, name)(x, y)(x), y, atol=1e-9)
    for name in KINDS[:2]:
        with pytest.raises(sciers.spatial.QhullError):
            getattr(si, name)(np.stack((np.arange(5.0), np.arange(5.0)), axis=1), np.ones(5))


@pytest.mark.parametrize("name", KINDS)
def test_nan(name):
    x = np.asarray([[0, 0], [1, 0], [0, 1], [1, 1.1], [0.4, 0.3]])
    y = np.asarray([1.0, 2.0, np.nan, 3.0, 4.0])
    at = np.asarray([[0.45, 0.1], [0.1, 0.9], [0.9, 0.9]])
    np.testing.assert_allclose(getattr(si, name)(x, y)(at), getattr(sp, name)(x, y)(at), rtol=1e-9)
    if name != "NearestNDInterpolator":
        out = getattr(si, name)(x, np.nan_to_num(y))([[np.nan, 0.1], [0.4, 0.2], [np.inf, 0.0]])
        assert nm.isnan(out).tolist() == [True, False, True]


def test_errors():
    x, y = RNG.uniform(size=(9, 2)), np.ones(9)
    for name in KINDS:
        for args, text in (((x, y[:4]), "different number of values and points"),
                           ((x[:4], y), "different number of values and points")):
            with pytest.raises(ValueError, match=text):
                getattr(si, name)(*args)
        with pytest.raises(ValueError, match="number of dimensions in xi does not match x"):
            getattr(si, name)(x, y)(np.ones((3, 3)))
    with pytest.raises(ValueError, match="only for 2-D data"):
        si.CloughTocher2DInterpolator(RNG.uniform(size=(9, 3)), y)
    with pytest.raises(ValueError, match="simplex_tolerance must be positive"):
        si.griddata(x, y, x, simplex_tolerance=0)
    with pytest.raises(ValueError, match="invalid number of dimensions in xi"):
        si.griddata(x[:, 0], y, (y, y))
    with pytest.warns(si._scattered.GradientEstimationWarning, match="did not converge"):
        si.CloughTocher2DInterpolator(x, x[:, 0] ** 2, maxiter=1)


def test_nearest_options():
    x, y, at = RNG.uniform(size=(20, 2)), np.arange(20.0), RNG.uniform(size=(20, 2))
    for kwargs in ({"distance_upper_bound": 0.1}, {"p": np.inf}, {"eps": 0.0}):
        close(si.NearestNDInterpolator(x, y)(at, **kwargs), sp.NearestNDInterpolator(x, y)(at, **kwargs))


def test_huge_and_tiny():
    """No crash, no hang, and no numbers from nothing."""
    x = RNG.uniform(size=(12, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for scale in (1e-150, 1e-300, 1e150, 1e300):
            for name in KINDS[:2]:
                out = np.asarray(getattr(si, name)(x * scale, x[:, 0])(x * scale))
                assert (np.isnan(out) | (abs(out - x[:, 0]) < 1e-6)).all()
