"""The decompositions of ``sciers.linalg`` against ``scipy.linalg``."""

import numers as nm
import numpy as np
import pytest
import sciers.linalg as sl
import scipy.linalg as sp
from test_linalg import DTYPES, matrix, same, spd, tol

SHAPES = [(1, 1), (4, 4), (7, 3), (3, 7), (1, 5), (5, 1), (40, 25), (25, 40), (2, 3, 6, 4), (2, 4, 6)]


@pytest.fixture
def rng():
    return np.random.default_rng(2)


def alike(got, want):
    """The same types, dtypes and shapes."""
    # SciPy gives a list for some stacks.
    got, want = (x if isinstance(x, tuple | list) else (x,) for x in (got, want))
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        g, w = np.asarray(g), np.asarray(w)
        assert (g.dtype, g.shape) == (w.dtype, w.shape)
    return [np.asarray(g) for g in got]


def h(a):
    return a.conj().swapaxes(-1, -2)


def close(got, want, dtype):
    np.testing.assert_allclose(got, want, atol=tol(dtype), rtol=tol(dtype))


def orthonormal(q, dtype):
    close(h(q) @ q, np.broadcast_to(np.eye(q.shape[-1]), (*q.shape[:-2], q.shape[-1], q.shape[-1])), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("pivoting", [False, True])
def test_qr(rng, pivoting, shape, dtype):
    a = matrix(rng, shape, dtype, shift=False)
    for mode in ("full", "economic"):
        q, r, *p = alike(sl.qr(a, mode=mode, pivoting=pivoting), sp.qr(a, mode=mode, pivoting=pivoting))
        orthonormal(q, dtype)
        assert (np.tril(r, -1) == 0).all()
        moved = np.take_along_axis(a, p[0][..., None, :].astype(int), -1) if pivoting else a
        close(q @ r, moved, dtype)
        if pivoting:
            d = np.abs(np.diagonal(r, axis1=-2, axis2=-1))
            assert (np.diff(d, axis=-1) <= tol(dtype)).all()
            np.testing.assert_array_equal(p[0], sp.qr(a, pivoting=True)[2])
        elif np.dtype(dtype).kind == "f" and shape[-2] > shape[-1]:
            close(r, sp.qr(a, mode=mode)[1], dtype)
        (r2, *_) = alike(sl.qr(a, mode="r", pivoting=pivoting), sp.qr(a, mode="r", pivoting=pivoting))
        close(r2[..., : r.shape[-2], :], r, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_svd(rng, shape, dtype):
    a = matrix(rng, shape, dtype, shift=False)
    for full in (False, True):
        want = sp.svd(a, full_matrices=full)
        u, s, vh = alike(sl.svd(a, full_matrices=full), want)
        orthonormal(u, dtype)
        orthonormal(h(vh), dtype)
        close(s, want[1], dtype)
        k = s.shape[-1]
        close((u[..., :k] * s[..., None, :]) @ vh[..., :k, :], a, dtype)
    same(sl.svdvals(a), sp.svdvals(a), dtype)
    same(sl.svd(a, compute_uv=False), sp.svd(a, compute_uv=False), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("n", [1, 2, 5, 40])
def test_eigh(rng, n, lower, dtype):
    # Only one triangle may be read.
    a = matrix(rng, (3, n, n), dtype)
    a[..., range(n), range(n)] = a[..., range(n), range(n)].real
    full = np.tril(a) if lower else np.triu(a)
    full = full + h(full) - np.eye(n) * a[..., range(n), range(n)][..., None].real
    want = sp.eigh(a, lower=lower)
    w, v = alike(sl.eigh(a, lower=lower), want)
    close(w, want[0], dtype)
    orthonormal(v, dtype)
    close(full @ v, v * w[..., None, :], dtype)
    same(sl.eigvalsh(a, lower=lower), sp.eigvalsh(a, lower=lower), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("problem", [1, 2, 3])
def test_eigh_generalized(rng, problem, lower, dtype):
    n = 6
    a = matrix(rng, (2, n, n), dtype)
    a = a + h(a)
    b = spd(rng, (n, n), dtype)
    b /= np.abs(b).max()
    want = sp.eigh(a, b, type=problem, lower=lower)
    w, v = alike(sl.eigh(a, b, type=problem, lower=lower), want)
    np.testing.assert_allclose(w, want[0], rtol=10 * tol(dtype))
    left, right = {1: (a @ v, b @ v * w[..., None, :]), 2: (a @ b @ v, v * w[..., None, :]),
                   3: (b @ a @ v, v * w[..., None, :])}[problem]
    np.testing.assert_allclose(left, right, atol=10 * tol(dtype) * np.abs(left).max())
    metric = np.linalg.inv(b) if problem == 3 else b
    np.testing.assert_allclose(h(v) @ metric @ v, np.stack([np.eye(n)] * 2), atol=10 * tol(dtype))


def test_eigh_subsets(rng):
    a = matrix(rng, (8, 8), "f8")
    a = a + a.T
    w = sp.eigvalsh(a)
    b = spd(rng, (8, 8), "f8")
    for kw in ({"subset_by_index": [2, 4]}, {"subset_by_index": (0, 7)}, {"subset_by_value": [(w[0] + w[1]) / 2, (w[5] + w[6]) / 2]},
               {"subset_by_value": (-np.inf, np.inf)}, {"subset_by_value": (1e6, 1e7)}):
        for other in (None, b):
            want = sp.eigh(a, other, **kw)
            got = alike(sl.eigh(a, other, **kw), want)
            close(got[0], want[0], "f8")
            close(np.abs(got[1]), np.abs(want[1]), "f8")
            same(sl.eigvalsh(a, other, **kw), sp.eigvalsh(a, other, **kw))
    for kw in ({"subset_by_index": [2, 8]}, {"subset_by_index": [3, 2]}, {"subset_by_index": [-1, 2]},
               {"subset_by_value": [2, 1]}, {"subset_by_value": [0, 1], "subset_by_index": [0, 1]}, {"driver": "x"},
               {"driver": "gv"}, {"driver": "ev", "subset_by_index": [0, 1]}):
        for f in (sp, sl):
            with pytest.raises(ValueError):
                f.eigh(a, **kw)
    for f in (sp, sl):
        with pytest.raises(f.LinAlgError, match="leading minor of order 1 of B is not positive definite"):
            f.eigh(a, -b)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3, 6, 30])
def test_eig(rng, n, dtype):
    a = matrix(rng, (3, n, n), dtype, shift=False)
    if n > 1:
        a[1] = a[1] + h(a[1])  # real eigenvalues among complex ones
    want = sp.eig(a, left=True)
    w, vl, vr = alike(sl.eig(a, left=True), want)
    near(w, want[0], dtype)
    for v in (vl, vr):
        close(np.linalg.vector_norm(v, axis=-2), np.ones((3, n)), dtype)
    close(a @ vr, vr * w[..., None, :], dtype)
    close(h(vl) @ a, w[..., :, None] * h(vl), dtype)
    alike(sl.eig(a), sp.eig(a))
    alike(sl.eig(a, left=True, right=False), sp.eig(a, left=True, right=False))
    near(alike(sl.eigvals(a), sp.eigvals(a))[0], want[0], dtype)
    near(np.sort_complex(alike(sl.eigvals(a[0], homogeneous_eigvals=True), sp.eigvals(a[0], homogeneous_eigvals=True))[0]),
         np.sort_complex(sp.eigvals(a[0], homogeneous_eigvals=True)), dtype)
    s = a + h(a)
    if np.dtype(dtype).kind == "f":
        alike(sl.eig(s), sp.eig(s))  # real vectors


def near(got, want, dtype):
    """The same numbers in any order."""
    for g, w in zip(got.reshape(-1, got.shape[-1]), np.asarray(want).reshape(-1, got.shape[-1]), strict=True):
        d = np.abs(g[:, None] - w[None])
        assert d.min(axis=0).max() < tol(dtype) * 10 and d.min(axis=1).max() < tol(dtype) * 10


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(5, 3), (3, 5), (4, 4), (30, 20), (2, 6, 4), (2, 4, 6)])
@pytest.mark.parametrize("driver", [None, "gelss", "gelsy"])
def test_lstsq(rng, driver, shape, dtype):
    a = matrix(rng, shape, dtype)
    low = a.copy()
    low[..., -1] = low[..., 0]  # rank n - 1
    m = shape[-2]
    for x in (a, low) if min(shape[-2:]) == shape[-1] else (a,):
        for b in (matrix(rng, (m,), dtype, False), matrix(rng, (m, 2), dtype, False)):
            want = sp.lstsq(x, b, lapack_driver=driver, cond=1e-4)
            got = sl.lstsq(x, b, lapack_driver=driver, cond=1e-4)
            assert (got[3] is None) == (want[3] is None)
            for g, w in zip(alike(got[:3 + (driver != "gelsy")], want[:3 + (driver != "gelsy")]), want, strict=False):
                close(g, w, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_pinv(rng, dtype):
    for shape in SHAPES:
        a = matrix(rng, shape, dtype)
        want = sp.pinv(a, return_rank=True)
        x, rank = alike(sl.pinv(a, return_rank=True), want)
        close(x, want[0], dtype)
        np.testing.assert_array_equal(rank, want[1])
    s = spd(rng, (5, 5), dtype)
    s = s - np.linalg.eigvalsh(s)[2] * np.eye(5, dtype=dtype)  # rank 4
    for lower in (False, True):
        want = sp.pinvh(s, return_rank=True, lower=lower, rtol=1e-4)
        x, rank = sl.pinvh(s, return_rank=True, lower=lower, rtol=1e-4)
        same(x, want[0], dtype)
        assert rank == want[1] == 4
    for f in (sp, sl):
        for name in ("pinv", "pinvh"):
            with pytest.raises(ValueError):
                getattr(f, name)(s, rtol=-1.0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_bases(rng, dtype):
    a = matrix(rng, (6, 2), dtype) @ matrix(rng, (2, 5), dtype)
    for x in (a, np.stack([a, 2 * a]), a[:2], a.T, np.zeros((3, 4), dtype), np.eye(3, dtype=dtype)):
        q, = alike(sl.orth(x, rcond=1e-4), sp.orth(x, rcond=1e-4))
        orthonormal(q, dtype)
        close(q @ (h(q) @ x), x, dtype)
        z, = alike(sl.null_space(x, rcond=1e-4), sp.null_space(x, rcond=1e-4))
        orthonormal(z, dtype)
        close(x @ z, np.zeros((*x.shape[:-1], z.shape[-1])), dtype)
    for f in (sp, sl):
        with pytest.raises(ValueError):
            f.null_space(np.stack([np.eye(2), np.ones((2, 2))]))


def test_norm(rng):
    a = matrix(rng, (4, 3), "c16")
    for ord in (None, "fro", "nuc", 1, -1, 2, -2, np.inf, -np.inf):
        assert sl.norm(a, ord) == pytest.approx(sp.norm(a, ord))
    same(sl.norm(a, axis=0, keepdims=True), sp.norm(a, axis=0, keepdims=True))
    with pytest.raises(ValueError, match="infs or NaNs"):
        sl.norm([1, np.nan])
    assert np.isnan(sl.norm([1, np.nan], check_finite=False))


@pytest.mark.parametrize("scale", [1e-300, 1e-170, 1e170, 1e300])
def test_extreme_scales(rng, scale):
    a = matrix(rng, (6, 6), "f8")
    s = a + a.T
    for name, x in (("svdvals", a), ("eigvalsh", s)):
        np.testing.assert_allclose(np.asarray(getattr(sl, name)(x * scale)) / scale, getattr(sp, name)(x), rtol=1e-12)
    near(np.asarray(sl.eigvals(a * scale)) / scale, sp.eigvals(a), "f8")
    q, r = (np.asarray(x) for x in sl.qr(a * scale))
    orthonormal(q, "f8")
    np.testing.assert_allclose(q @ (r / scale), a, atol=1e-12)
    np.testing.assert_allclose(np.asarray(sl.pinv(a * scale)) * scale, sp.pinv(a), rtol=1e-10)


def test_defective_and_repeated():
    jordan = np.array([[2.0, 1, 0], [0, 2, 1], [0, 0, 2]])
    w, v = (np.asarray(x) for x in sl.eig(jordan))
    np.testing.assert_allclose(w, 2, atol=1e-4)
    np.testing.assert_allclose(jordan @ v, v * w, atol=1e-12)
    for a in (np.zeros((4, 4)), np.eye(4), np.ones((4, 4)), np.diag([1.0, 0, 0, 1])):
        for f in (sl.eigh, sl.eig):
            w, v = (np.asarray(x) for x in f(a))
            np.testing.assert_allclose(a @ v, v * w, atol=1e-14)
        u, s, vh = (np.asarray(x) for x in sl.svd(a))
        np.testing.assert_allclose((u * s) @ vh, a, atol=1e-14)
        orthonormal(u, "f8")
        q, r = (np.asarray(x) for x in sl.qr(a))
        np.testing.assert_allclose(q @ r, a, atol=1e-14)


def test_non_finite():
    for bad in (np.nan, np.inf):
        a = np.full((3, 3), bad)
        for name in ("svd", "svdvals", "eigh", "eigvalsh", "eig", "eigvals", "pinv", "pinvh", "null_space"):
            with pytest.raises(ValueError, match="infs or NaNs"):
                getattr(sl, name)(a)
            with pytest.raises(sl.LinAlgError, match="did not converge"):
                getattr(sl, name)(a, check_finite=False)
        assert np.isnan(np.asarray(sl.qr(a, check_finite=False)[1])).any()


def test_empty():
    for shape in [(0, 0), (0, 3), (3, 0), (2, 0, 3), (0, 2, 2)]:
        e = np.empty(shape)
        # SciPy gives one permutation for a whole stack here.
        for f in (lambda m, x: m.qr(x), lambda m, x: m.qr(x, mode="economic", pivoting=x.ndim == 2), lambda m, x: m.svd(x),
                  lambda m, x: m.svd(x, full_matrices=False)):
            if shape[0] or len(shape) == 2:
                alike(f(sl, e), f(sp, e))
            else:
                f(sl, e)
        assert sl.pinv(e).shape == (*shape[:-2], shape[-1], shape[-2])
        assert sl.svdvals(e).shape == (*shape[:-2], min(shape[-2:]))
    e = np.empty((0, 0))
    for name in ("eigh", "eig", "eigvals", "eigvalsh"):
        alike(getattr(sl, name)(e), getattr(sp, name)(e))
        getattr(sl, name)(np.empty((0, 2, 2)))
    for a, b in ((np.empty((0, 3)), np.empty(0)), (np.empty((3, 0)), np.ones(3)), (np.empty((3, 0)), np.ones((3, 2)))):
        got, want = sl.lstsq(a, b), sp.lstsq(a, b)
        for g, w in zip(got, want, strict=True):
            np.testing.assert_allclose(np.asarray(g), w)


def test_bad_arguments():
    a = np.eye(3)
    for call in (
        lambda f: f.qr([1.0, 2]),
        lambda f: f.qr(a, mode="x"),
        lambda f: f.svd([1.0, 2]),
        lambda f: f.svd(a, lapack_driver="x"),
        lambda f: f.eigh(np.ones((2, 3))),
        lambda f: f.eigh(a, np.eye(2)),
        lambda f: f.eigh(a, a, type=4),
        lambda f: f.eig(np.ones((2, 3))),
        lambda f: f.lstsq(a, np.ones(2)),
        lambda f: f.lstsq(a, np.ones(3), lapack_driver="x"),
    ):
        for f in (sp, sl):
            with pytest.raises(ValueError):
                call(f)
    for call in (lambda: sl.eig(a, a), lambda: sl.qr(a, mode="raw")):
        with pytest.raises(NotImplementedError):
            call()
    assert isinstance(sl.svdvals(nm.eye(2)), nm.Array)


def test_large(rng):
    a = matrix(rng, (400, 300), "f8")
    q, r = (np.asarray(x) for x in sl.qr(a, mode="economic"))
    close(q @ r, a, "f8")
    same(sl.svdvals(a), sp.svdvals(a))
    s = a.T @ a
    same(sl.eigvalsh(s), sp.eigvalsh(s))
    w, v = (np.asarray(x) for x in sl.eig(a[:300]))
    close(a[:300] @ v, v * w, "f8")
