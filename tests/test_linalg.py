"""``sciers.linalg`` against ``scipy.linalg``."""

import warnings

import numers as nm
import numpy as np
import pytest
import sciers.linalg as sl
import scipy.linalg as sp

DTYPES = ["f4", "f8", "c8", "c16"]
SIZES = [1, 2, 3, 5, 17, 40]


def tol(dtype):
    return 2e-3 if np.dtype(dtype) in (np.float32, np.complex64) else 1e-9


def matrix(rng, shape, dtype, shift=True):
    a = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal(shape)
    if shift:  # keeps the condition number small
        a = a + 2 * np.sqrt(shape[-1]) * np.eye(shape[-2], shape[-1])
    return a.astype(dtype)


def spd(rng, shape, dtype):
    a = matrix(rng, shape, dtype)
    return a @ a.conj().swapaxes(-1, -2)


def same(got, want, dtype="f8"):
    """The same type of array, dtype and shape as SciPy's, and close to it."""
    assert isinstance(got, nm.Array)
    got, want = np.asarray(got), np.asarray(want)
    assert (got.dtype, got.shape) == (want.dtype, want.shape)
    np.testing.assert_allclose(got, want, rtol=tol(dtype), atol=tol(dtype))


@pytest.fixture
def rng():
    return np.random.default_rng(1)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_solve(rng, n, dtype):
    a = matrix(rng, (n, n), dtype)
    # SciPy 1.18 fails on a 1x1 matrix and a stack of right-hand sides.
    for shape in [(n,), (n, 1), (n, 3)] + [(2, n, 3)] * (n > 1):
        b = matrix(rng, shape, dtype, shift=False)
        same(sl.solve(a, b), sp.solve(a, b), dtype)
    if a.dtype.kind == "f":
        same(sl.solve(a, b, transposed=True), sp.solve(a, b, transposed=True), dtype)
    else:  # SciPy has no transposed complex systems
        same(sl.solve(a, b, transposed=True), sp.solve(a.T, b), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("assume_a", [
    None, "gen", "diagonal", "tridiagonal", "banded", "upper triangular", "lower triangular", "sym", "her", "pos",
])
def test_structures(rng, assume_a, lower, dtype):
    # Only the part that the structure names may be read, so the matrix need not have it.
    a = matrix(rng, (3, 9, 9), dtype)
    a[..., range(9), range(9)] += 9
    if assume_a in ("her", "pos"):
        a[..., range(9), range(9)] = a[..., range(9), range(9)].real
    b = matrix(rng, (9, 2), dtype, shift=False)
    want = sp.solve(a, b, assume_a=assume_a, lower=lower)
    same(sl.solve(a, b, assume_a=assume_a, lower=lower), want, dtype)


def test_structures_are_found(rng):
    n = 40
    full = matrix(rng, (n, n), "f8")
    band = np.triu(np.tril(full, 1), -2)
    indefinite = full + full.T
    indefinite[np.diag_indices(n)] = 1
    b = matrix(rng, (n, 2), "f8", shift=False)
    cases = [np.diag(np.diag(full)), np.triu(full), np.tril(full), band, full @ full.T, indefinite, full]
    for a in cases:
        same(sl.solve(a, b), sp.solve(a, b))
        same(sl.inv(a), sp.inv(a))
    same(sl.solve(np.stack(cases), b), sp.solve(np.stack(cases), b))


@pytest.mark.parametrize("n", [300, 600])
def test_large(rng, n):
    a, b = matrix(rng, (n, n), "f8"), matrix(rng, (n, 4), "f8", shift=False)
    same(sl.solve(a, b), sp.solve(a, b))
    same(sl.solve(a @ a.T, b), sp.solve(a @ a.T, b))
    same(sl.inv(a), sp.inv(a))
    for got, want in zip(sl.lu_factor(a), sp.lu_factor(a), strict=True):
        same(got, want)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
def test_inv_det(rng, n, dtype):
    for shape in [(n, n), (2, 3, n, n)]:
        a = matrix(rng, shape, dtype)
        same(sl.inv(a), sp.inv(a), dtype)
        got, want = np.asarray(sl.det(a)), np.asarray(sp.det(a))
        assert (got.dtype, got.shape) == (want.dtype, want.shape)
        if np.isfinite(want).all():  # SciPy's overflow in single precision, before it converts them
            np.testing.assert_allclose(got, want, rtol=tol(dtype))
        assert np.isfinite(got).all()
    assert not isinstance(sl.det(np.eye(2)), nm.Array)
    assert sl.det([[0.0, 1.0], [1.0, 0.0]]) == -1


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(4, 4), (7, 3), (3, 7), (1, 5), (5, 1), (30, 20), (20, 30), (2, 6, 4)])
def test_lu(rng, shape, dtype):
    a = matrix(rng, shape, dtype, shift=False)
    p, low, u = sl.lu(a)
    np.testing.assert_allclose(np.asarray(p @ low @ u), a, atol=tol(dtype))
    index, low2, _ = sl.lu(a, p_indices=True)
    np.testing.assert_array_equal(np.asarray(low2), np.asarray(low))
    pl, _ = sl.lu(a, permute_l=True)
    np.testing.assert_allclose(np.asarray(pl), np.asarray(p @ low), atol=0)
    if np.dtype(dtype).kind == "f":  # LAPACK measures complex pivots as |re| + |im|
        for got, want in zip((p, low, u), sp.lu(a), strict=True):
            same(got, want, dtype)
        same(index, sp.lu(a, p_indices=True)[0])
        for got, want in zip(sl.lu_factor(a), sp.lu_factor(a), strict=True):
            same(got, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("trans", [0, 1, 2])
def test_lu_solve(rng, trans, dtype):
    a = matrix(rng, (3, 8, 8), dtype)[:, ::-1]
    for b in (matrix(rng, (8,), dtype, shift=False), matrix(rng, (8, 2), dtype, shift=False)):
        same(sl.lu_solve(sl.lu_factor(a), b, trans), sp.lu_solve(sp.lu_factor(a), b, trans), dtype)
    # The factors are interchangeable with SciPy's.
    same(sl.lu_solve(sp.lu_factor(a[0]), b, trans), sp.lu_solve(sl.lu_factor(a[0]), b, trans), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("n", SIZES)
def test_cholesky(rng, n, lower, dtype):
    for shape in [(n, n), (3, n, n)]:
        a = spd(rng, shape, dtype)
        b = matrix(rng, (n, 2), dtype, shift=False)
        same(sl.cholesky(a, lower=lower), sp.cholesky(a, lower=lower), dtype)
        c, low = sl.cho_factor(a, lower=lower)
        assert np.shape(low) == shape[:-2] and np.all(np.asarray(low) == lower)
        same(sl.cho_solve((c, low), b), sp.cho_solve((sp.cholesky(a, lower=lower), lower), b), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("trans", [0, 1, 2, "N", "T", "C"])
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("unit", [False, True])
def test_solve_triangular(rng, unit, lower, trans, dtype):
    a = matrix(rng, (2, 12, 12), dtype)
    if unit:
        a /= 10
    for b in (matrix(rng, (12,), dtype, shift=False), matrix(rng, (12, 3), dtype, shift=False)):
        want = sp.solve_triangular(a, b, trans, lower, unit)
        same(sl.solve_triangular(a, b, trans, lower, unit), want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bands", [(0, 0), (1, 1), (0, 2), (2, 0), (3, 1), (1, 3), (12, 12), (15, 1)])
def test_solve_banded(rng, bands, dtype):
    ab = matrix(rng, (sum(bands) + 1, 10), dtype, shift=False)  # so rows are swapped
    ab[bands[1]] += 1
    dense = np.array([[ab[bands[1] + i - j, j] if -bands[1] <= i - j <= bands[0] else 0 for j in range(10)]
                      for i in range(10)])
    for b in (matrix(rng, (10,), dtype, shift=False), matrix(rng, (10, 3), dtype, shift=False)):
        x = sl.solve_banded(bands, ab, b)
        assert np.asarray(x).dtype == dtype
        scale = np.abs(dense).sum() * np.abs(np.asarray(x)).max()
        assert np.abs(dense @ np.asarray(x) - b).max() <= 10 * np.finfo(dtype).eps * scale


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scale", [0, 1e-3, 0.02, 0.1, 0.5, 3, 30])
def test_expm(rng, scale, dtype):
    a = (scale * matrix(rng, (4, 6, 6), dtype, shift=False) / 6).astype(dtype)
    got, want = np.asarray(sl.expm(a)), sp.expm(a)
    assert (got.dtype, got.shape) == (want.dtype, want.shape)
    np.testing.assert_allclose(got, want, rtol=0, atol=tol(dtype) * np.abs(want).max())


def test_expm_known():
    # Nonnormal: plain scaling and squaring halves it too often and loses digits.
    big = 1e6
    want = np.array([[np.e, big * np.sinh(1)], [0, 1 / np.e]])
    np.testing.assert_allclose(np.asarray(sl.expm([[1, big], [0, -1]])), want, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(sl.expm([[0, 1, 2], [0, 0, 3], [0, 0, 0]])), [[1, 1, 3.5], [0, 1, 3],
                                                                                    [0, 0, 1]], rtol=1e-14)
    same(sl.expm(2.0), sp.expm(2.0))
    assert np.isnan(np.asarray(sl.expm([[np.nan, 1], [1, 2]]))).all()


def test_badly_scaled_is_not_singular():
    # numers.linalg.solve 1.1.0 calls these singular.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a in ([[1, 0], [0, 1e-200]], [[0, 1], [1e-200, 0]], [[1, 1e-3], [1e-30, 1e-20]], sp.hilbert(13)):
            b = np.ones(len(a))
            x = np.asarray(sl.solve(a, b))
            residual = np.abs(np.asarray(a) @ x - b).max()
            assert residual <= 1e-15 * len(a) ** 2 * (np.abs(a) @ np.abs(x)).max()


def test_ill_conditioned_warns():
    for f in (sp, sl):
        for a in (sp.hilbert(14), [[1, 0], [0, 1e-20]], [[1, 1], [0, 1e-20]], [[1, 1], [1, 1 + 2.3e-16]]):
            with pytest.warns(f.LinAlgWarning, match="ill-conditioned matrix detected: slice 0"):
                f.solve(a, np.ones(len(a)))
            with pytest.warns(f.LinAlgWarning, match="ill-conditioned"):
                f.inv(a)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            f.solve(sp.hilbert(10), np.ones(10))
            f.solve([[1, 0], [0, 1e-10]], [1, 2])


def test_singular():
    one = np.ones((3, 3))
    for f in (sp, sl):
        for a in (one, np.zeros((3, 3)), np.diag([1, 0, 1]), np.triu(one, 1), np.stack([np.eye(3), one])):
            with pytest.raises(f.LinAlgError, match="singular"):
                f.solve(a, [1, 2, 3])
            with pytest.raises(f.LinAlgError, match="singular"):
                f.inv(a)
        for args in ((np.zeros((3, 3)), [1, 2, 3]), ([[1, 0, 1], [0, 0, 1]], [1, 2, 3])):
            bands = (1, 1) if len(args[0]) == 3 else (1, 0)
            with pytest.raises(f.LinAlgError, match="singular matrix"):
                f.solve_banded(bands, *args)
        with pytest.raises(f.LinAlgError, match="resolution failed at diagonal 1"):
            f.solve_triangular(np.diag([1, 0, 1]), [1, 2, 3])
        with pytest.raises(f.LinAlgError):
            f.cholesky(np.diag([1.0, -1, 1]))
        with pytest.raises(f.LinAlgError):
            f.solve(-np.eye(3), [1, 2, 3], assume_a="pos")
        assert f.det(one) == 0
    assert issubclass(sl.LinAlgError, ValueError)
    with pytest.raises(sl.LinAlgError, match="2-th leading minor"):
        sl.cholesky(np.diag([1.0, -1, 1]))


def test_factors_of_singular_matrices():
    # Columns without a pivot are stepped over, and leave no NaNs.
    cases = [np.zeros((3, 3)), np.ones((3, 3)), np.array([[0, 1, 2], [0, 3, 4], [0, 5, 7.0]]), np.ones((4, 2)),
             np.ones((2, 4)), np.pad(np.arange(9.0).reshape(3, 3), (20, 20))]
    for a in cases:
        with pytest.warns(sp.LinAlgWarning) as want_w:
            want = sp.lu_factor(a)
        with pytest.warns(sl.LinAlgWarning) as got_w:
            got = sl.lu_factor(a)
        assert str(got_w[0].message) == str(want_w[0].message)
        same(got[0], want[0])
        same(got[1], want[1])


def test_dtypes():
    a = np.array([[4, 1], [2, 3]])
    for dtype in ["i4", "i8", "u4", "f2", "f4", "f8", "c8", "c16"]:
        x = a.astype(dtype)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            for name in ("inv", "expm", "det", "cholesky"):
                got, want = (np.asarray(getattr(f, name)(x)) for f in (sl, sp))
                assert got.dtype == want.dtype, (name, dtype)
            for other in ("i4", "f4", "c16"):
                b = np.ones(2, other)
                assert np.asarray(sl.solve(x, b)).dtype == sp.solve(x, b).dtype
    # SciPy computes these as float32, which cannot hold every result that an int16 matrix has.
    for dtype in ["?", "i1", "u1", "i2", "u2"]:
        assert sl.inv(np.eye(2, dtype=dtype)).dtype == nm.float64
    for bad in (np.array([["a"]]), np.array([["2020"]], "M8[D]"), np.array([[None]])):
        with pytest.raises((TypeError, ValueError, NotImplementedError)):
            sl.inv(bad)


def test_empty():
    e, v = np.empty((0, 0)), np.empty(0)
    same(sl.solve(e, v), sp.solve(e, v))
    same(sl.solve(np.eye(3), np.empty((3, 0))), sp.solve(np.eye(3), np.empty((3, 0))))
    same(sl.solve_triangular(e, v), sp.solve_triangular(e, v))
    same(sl.lu_solve(sl.lu_factor(e), v), v)
    for name in ("inv", "expm", "cholesky"):
        same(getattr(sl, name)(e), getattr(sp, name)(e))
        assert getattr(sl, name)(np.empty((0, 2, 2))).shape == (0, 2, 2)
        assert getattr(sl, name)(np.empty((2, 0, 0))).shape == (2, 0, 0)
    assert sl.det(e) == 1
    assert np.asarray(sl.det(np.empty((2, 0, 0)))).tolist() == [1, 1]
    for shape in [(0, 3), (3, 0), (2, 0, 3)]:
        _, low, u = sl.lu(np.empty(shape))
        _, slow, su = sp.lu(np.empty(shape))
        assert (low.shape, u.shape) == (slow.shape, su.shape)
    assert sl.solve_banded((0, 0), np.empty((1, 0)), v).shape == (0,)


def test_bad_arguments():
    a = np.eye(2)
    for call in (
        lambda f: f.solve(a, [1, 2, 3]),
        lambda f: f.solve(np.stack([a] * 3), np.ones((4, 2, 1))),
        lambda f: f.solve(np.stack([a] * 3), np.ones((3, 2))),
        lambda f: f.solve(a, [1, 2], assume_a="square"),
        lambda f: f.solve(np.ones((2, 3)), [1, 2]),
        lambda f: f.solve([1, 2], [1]),
        lambda f: f.solve(a, [1, np.nan]),
        lambda f: f.inv([1, 2]),
        lambda f: f.inv(np.ones((2, 3))),
        lambda f: f.inv([[np.inf, 1], [1, 1]]),
        lambda f: f.det([1, 2]),
        lambda f: f.det(np.ones((2, 3))),
        lambda f: f.lu([1, 2]),
        lambda f: f.cholesky(np.ones((2, 3))),
        lambda f: f.cho_solve((a, True), [1, 2, 3]),
        lambda f: f.solve_triangular(a, [1, 2, 3]),
        lambda f: f.lu_solve((a, [0, 1]), [1, 2, 3]),
        lambda f: f.solve_banded((1, 1), np.ones((2, 3)), np.ones(3)),
        lambda f: f.solve_banded((1, 1), np.ones((3, 3)), np.ones(4)),
        lambda f: f.expm(np.ones((2, 3))),
    ):
        for f in (sp, sl):
            with pytest.raises(ValueError):
                call(f)
    for call in (
        lambda: sl.lu_solve((a, [0, 2]), [1, 2]),
        lambda: sl.lu_solve((a, [0, -1]), [1, 2]),
        lambda: sl.lu_solve((a, [0]), [1, 2]),
        lambda: sl.solve_triangular(a, [1, 2], trans=3),
        lambda: sl.solve_triangular(a, 1),
    ):
        with pytest.raises(ValueError):
            call()


def test_non_finite_without_the_check():
    a = np.array([[np.nan, 1], [1, 2]])
    for f in (sl.solve, sl.solve_triangular):
        assert np.isnan(np.asarray(f(a, [1, 2], check_finite=False))).any()
    sl.lu_factor(a, check_finite=False)
    sl.lu(np.full((30, 30), np.inf), check_finite=False)
    with pytest.raises(sl.LinAlgError):
        sl.cholesky(a, check_finite=False)


def test_layouts_and_ownership(rng):
    a = matrix(rng, (12, 12), "f8")
    b = np.ones(6)
    views = [np.asfortranarray(a)[:6, :6], a[::2, ::2], a[::-2, ::-2], a.T[:6, 6:]]
    raw = np.frombuffer(b"x" + a[:6, :6].tobytes(), "u1")[1:].view("f8").reshape(6, 6)  # misaligned
    for v in [*views, raw]:
        before = v.copy()
        same(sl.solve(v, b), sp.solve(v, b))
        same(sl.solve(nm.asarray(v), nm.asarray(b)), sp.solve(v, b))
        np.testing.assert_array_equal(v, before)
    readonly = a.copy()
    readonly.setflags(write=False)
    x = sl.inv(readonly)
    del readonly
    assert x.flags["WRITEABLE"] and x.flags["C_CONTIGUOUS"]
    x[0, 0] = 7
    y = x[1:, 1:]
    want = np.asarray(y).copy()
    del x
    np.testing.assert_array_equal(np.asarray(y), want)


def test_det_of_a_singular_matrix_with_huge_pivots():
    a = np.diag([1e200, 1e200, 0.0])
    assert sp.det(a) == sl.det(a) == 0


@pytest.mark.parametrize("shape", [(3, 0), (0, 3), (0, 0), (2, 3, 0)])
@pytest.mark.parametrize("arguments", [{}, {"permute_l": True}, {"p_indices": True}])
def test_lu_of_an_empty_matrix(shape, arguments):
    ours, theirs = sl.lu(nm.zeros(shape), **arguments), sp.lu(np.zeros(shape), **arguments)
    assert [x.shape for x in ours] == [x.shape for x in theirs]


@pytest.mark.parametrize("dtype", ["f4", "f8", "c8", "c16"])
@pytest.mark.parametrize("shape", [(3,), (3, 3), (50, 50)])
def test_norm_where_squares_are_no_numbers(shape, dtype):
    size = np.prod(shape)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for v in (1e30, 1e-30) if dtype in ("f4", "c8") else (1e200, 1e-200, 1.0):
            np.testing.assert_allclose(sl.norm(np.full(shape, v, dtype)), v * size**0.5, rtol=1e-6)
        assert np.isnan(sl.norm(np.full(shape, np.nan, dtype), check_finite=False))
