"""The structured part of ``sciers.linalg`` against ``scipy.linalg``.

Where a result is not unique (QR, RQ, CS, eigenvectors), the tests check what defines it.
"""

import numers as nm
import numpy as np
import pytest
import scipy.linalg as sl
from sciers import linalg as ours

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
rng = np.random.default_rng(7)


def random(*shape, dtype=np.float64):
    a = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal(shape)
    return a.astype(dtype)


def hermitian(n, dtype=np.float64):
    a = random(n, n, dtype=dtype)
    return a + a.conj().T


def unitary(n, dtype=np.float64):
    return sl.qr(random(n, n, dtype=dtype))[0]


def tol(dtype):
    return 2e-4 if np.dtype(dtype).char in "fF" else 1e-10


def same(mine, theirs, rtol=1e-12, dtype=True):
    mine, theirs = np.asarray(mine), np.asarray(theirs)
    assert mine.shape == theirs.shape
    if dtype:
        assert mine.dtype == theirs.dtype
    np.testing.assert_allclose(mine, theirs, rtol=rtol, atol=rtol)


# -- special matrices -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.complex128])
def test_from_vectors(dtype):
    a, b, s = random(5, dtype=dtype) * 3, random(3, dtype=dtype) * 3, random(4, dtype=dtype)
    a[0], b[0] = 2, 3
    for name, args in [("toeplitz", (a,)), ("toeplitz", (a, b)), ("hankel", (a,)), ("hankel", (a, b)),
                       ("circulant", (a,)), ("companion", (a,)), ("leslie", (a, s)), ("fiedler", (a,)),
                       ("fiedler_companion", (a,)), ("fiedler_companion", (b,)), ("fiedler_companion", (a[:2],))]:
        same(getattr(ours, name)(*args), getattr(sl, name)(*args), rtol=1e-6)
    for n in (1, 3, 5, 9):
        for mode in ("full", "same", "valid"):
            same(ours.convolution_matrix(a, n, mode), sl.convolution_matrix(a, n, mode))


def test_stacks_of_vectors():
    c, r = random(2, 3, 4), random(3, 4)
    for name, args in [("toeplitz", (c, r)), ("circulant", (c,)), ("companion", (c,))]:
        same(getattr(ours, name)(*args), getattr(sl, name)(*args))
    same(ours.fiedler_companion(c), sl.fiedler_companion(c))


@pytest.mark.parametrize("n", [1, 2, 5, 8, 13])
def test_from_orders(n):
    for name in ("hilbert", "invhilbert", "helmert", "pascal", "invpascal", "dft"):
        if name == "helmert" and n == 1:
            continue
        same(getattr(ours, name)(n), getattr(sl, name)(n), rtol=1e-12)
    same(ours.invhilbert(n, exact=True), sl.invhilbert(n, exact=True))
    same(ours.helmert(n, full=True), sl.helmert(n, full=True))
    for kind in ("symmetric", "lower", "upper"):
        for exact in (True, False):
            same(ours.pascal(n, kind, exact), sl.pascal(n, kind, exact))
            same(ours.invpascal(n, kind, exact), sl.invpascal(n, kind, exact))
    for scale in ("sqrtn", "n"):
        same(ours.dft(n, scale), sl.dft(n, scale))


def test_hadamard_block_diag_khatri_rao():
    for n in (1, 2, 16):
        same(ours.hadamard(n), sl.hadamard(n))
        same(ours.hadamard(n, complex), sl.hadamard(n, complex))
    for bad in (0, 3, -2):
        with pytest.raises(ValueError):
            ours.hadamard(bad)
    args = ([1, 2], random(2, 3), np.zeros((0, 2)), 5)
    same(ours.block_diag(*args), sl.block_diag(*args))
    same(ours.block_diag(), sl.block_diag())
    same(ours.block_diag(random(2, 1, 2, 2), np.eye(3)).shape, (2, 1, 5, 5))
    a, b = random(3, 4), random(2, 4)
    same(ours.khatri_rao(a, b), sl.khatri_rao(a, b))
    with pytest.raises(ValueError):
        ours.khatri_rao(a, b.T)


@pytest.mark.parametrize("dtype", [bool, np.int8, np.float64, np.complex64])
def test_structure(dtype):
    a = np.triu(np.tril(np.ones((6, 4), dtype), 1), -2)
    assert ours.bandwidth(a) == sl.bandwidth(a)
    for mine, theirs in zip(ours.bandwidth(np.stack([a, a.T.reshape(6, 4)])), sl.bandwidth(np.stack([a, a.T.reshape(6, 4)]))):
        same(mine, theirs)
    h = np.ones((3, 3), dtype)
    assert ours.issymmetric(h) and ours.ishermitian(h) == sl.ishermitian(h)
    h[0, 1] = 0
    assert not ours.issymmetric(h)
    assert ours.issymmetric(h, atol=2) == sl.issymmetric(h, atol=2)


# -- solvers ----------------------------------------------------------------------------------------------------------

def band(n, u, dtype, lower):
    """A positive definite band matrix, and its storage."""
    a = np.triu(np.tril(hermitian(n, dtype), u), -u) + 8 * (u + 1) * np.eye(n, dtype=dtype)
    ab = np.zeros((u + 1, n), dtype)
    for i in range(u + 1):
        if lower:
            ab[i, :n - i] = np.diag(a, -i)
        else:
            ab[u - i, i:] = np.diag(a, i)
    return a, ab


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("u", [0, 1, 3])
def test_hermitian_band(dtype, lower, u):
    a, ab = band(9, u, dtype, lower)
    b = random(9, 2, dtype=dtype)
    c = ours.cholesky_banded(ab, lower=lower)
    same(c, sl.cholesky_banded(ab, lower=lower), rtol=tol(dtype))
    same(ours.cho_solve_banded((c, lower), b), sl.cho_solve_banded((np.asarray(c), lower), b), rtol=tol(dtype))
    same(ours.solveh_banded(ab, b, lower=lower), sl.solveh_banded(ab, b, lower=lower), rtol=tol(dtype))
    same(ours.solveh_banded(ab, b[:, 0], lower=lower), np.linalg.solve(a, b[:, 0]), rtol=tol(dtype), dtype=False)
    w, v = map(np.asarray, ours.eig_banded(ab, lower=lower))
    same(w, sl.eig_banded(ab, lower=lower)[0], rtol=tol(dtype))
    np.testing.assert_allclose(a @ v, v * w, atol=30 * tol(dtype))
    np.testing.assert_allclose(v.conj().T @ v, np.eye(9), atol=tol(dtype))
    for select, span in (("i", (2, 4)), ("v", (w[1] + 0.01, w[5] + 0.01))):
        same(ours.eigvals_banded(ab, lower=lower, select=select, select_range=span),
             sl.eigvals_banded(ab, lower=lower, select=select, select_range=span), rtol=tol(dtype))


def test_not_positive_definite():
    ab = np.array([[1.0, -1.0, 1.0]])
    with pytest.raises(nm.linalg.LinAlgError, match="2-th leading minor"):
        ours.cholesky_banded(ab)
    with pytest.raises(nm.linalg.LinAlgError):
        ours.solveh_banded(ab, np.ones(3))


@pytest.mark.parametrize("dtype", DTYPES)
def test_toeplitz_systems(dtype):
    c, r = random(7, dtype=dtype), random(7, dtype=dtype)
    c[0] += 5
    for b in (random(7, dtype=dtype), random(7, 3, dtype=dtype)):
        for arg in (c, (c, r)):
            same(ours.solve_toeplitz(arg, b), sl.solve_toeplitz(arg, b), rtol=tol(dtype))
            same(ours.matmul_toeplitz(arg, b), sl.matmul_toeplitz(arg, b), rtol=tol(dtype))
    same(ours.matmul_toeplitz((c, r[:3]), r[:3]), sl.matmul_toeplitz((c, r[:3]), r[:3]), rtol=tol(dtype))
    with pytest.raises(nm.linalg.LinAlgError):
        ours.solve_toeplitz([0.0, 1.0], [1.0, 1.0])


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_circulant_systems(dtype):
    c, b = random(6, dtype=dtype), random(6, 2, dtype=dtype)
    same(ours.solve_circulant(c, b), sl.solve_circulant(c, b), rtol=1e-10)
    c, b = random(2, 1, 6, dtype=dtype), random(6, 3, dtype=dtype)
    same(ours.solve_circulant(c, b, outaxis=1), sl.solve_circulant(c, b, outaxis=1), rtol=1e-10)
    singular = np.array([1, 1, 0, 0], dtype)
    with pytest.raises(nm.linalg.LinAlgError, match="near singular"):
        ours.solve_circulant(singular, np.ones(4))
    same(ours.solve_circulant(singular, np.arange(4), singular="lstsq"),
         sl.solve_circulant(singular, np.arange(4), singular="lstsq"), rtol=1e-10)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("n, u", [(5, 0), (6, 1), (20, 2), (41, 7), (120, 3)])
def test_narrow_band_eigenvalues(dtype, lower, n, u):
    # Narrow enough for the reduction of the band itself.
    a, ab = band(n, u, dtype, lower)
    every = np.linalg.eigvalsh(a)
    w = ours.eigvals_banded(ab, lower=lower)
    same(w, sl.eigvals_banded(ab, lower=lower), rtol=10 * tol(dtype))
    np.testing.assert_allclose(w, every, rtol=10 * tol(dtype))
    same(ours.eigvals_banded(ab, lower=lower, select="i", select_range=(1, 3)), every[1:4].astype(w.dtype),
         rtol=10 * tol(dtype))


def test_bandwidth_of_any_layout():
    a = np.zeros((7, 9))
    for i, j in [(6, 1), (0, 4), (3, 3)]:
        a[i, j] = 1
    for x in (a, a.T, np.asfortranarray(a), a[::2, ::2], a[::-1]):
        assert ours.bandwidth(nm.asarray(x)) == sl.bandwidth(np.ascontiguousarray(x))
    assert ours.bandwidth(nm.asarray(a).T) == sl.bandwidth(np.ascontiguousarray(a.T))


@pytest.mark.parametrize("n", [1, 2, 40, 300])
def test_tridiagonal_eigen(n):
    d, e = random(n), random(n - 1)
    a = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
    every = sl.eigvalsh_tridiagonal(d, e)
    subsets = [{}, {"select": "i", "select_range": (0, min(n - 1, 4))}, {"select": "v", "select_range": (-0.5, 0.5)}]
    for kwargs in subsets:
        w, v = map(np.asarray, ours.eigh_tridiagonal(d, e, **kwargs))
        same(w, sl.eigvalsh_tridiagonal(d, e, **kwargs), rtol=1e-10)
        np.testing.assert_allclose(a @ v, v * w, atol=1e-10 * np.abs(every).max())
        np.testing.assert_allclose(v.T @ v, np.eye(len(w)), atol=1e-9)


def test_tridiagonal_with_equal_eigenvalues():
    d, e = np.ones(6), np.array([0.0, 0, 1, 0, 0])
    w, v = map(np.asarray, ours.eigh_tridiagonal(d, e, select="i", select_range=(0, 4)))
    a = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
    np.testing.assert_allclose(a @ v, v * w, atol=1e-12)
    np.testing.assert_allclose(v.T @ v, np.eye(5), atol=1e-12)


# -- factorizations ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("n", [1, 2, 5, 40])
def test_ldl(dtype, lower, n):
    for is_hermitian in (True, False):
        a = hermitian(n, dtype) if is_hermitian else random(n, n, dtype=dtype)
        if not is_hermitian:
            a = a + a.T
        # A small diagonal, so that blocks of order 2 occur.
        a = a - np.diag(np.diag(a)) * 0.9
        lu, d, perm = map(np.asarray, ours.ldl(a, lower=lower, hermitian=is_hermitian))
        star = lu.conj().T if is_hermitian else lu.T
        np.testing.assert_allclose(lu @ d @ star, a, atol=tol(dtype) * n)
        triangle = lu[perm]
        np.testing.assert_array_equal(triangle, np.tril(triangle) if lower else np.triu(triangle))
        theirs = sl.ldl(a, lower=lower, hermitian=is_hermitian)
        if np.dtype(dtype).kind == "f":
            for mine, their in zip((lu, d, perm), theirs):
                same(mine, their, rtol=tol(dtype), dtype=False)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(4, 4), (6, 3), (3, 6), (0, 3), (3, 0)])
def test_polar_and_rq(dtype, shape):
    a = random(*shape, dtype=dtype)
    if a.size:
        for side in ("right", "left"):
            for mine, theirs in zip(ours.polar(a, side), sl.polar(a, side)):
                same(mine, theirs, rtol=tol(dtype))
    for mode in ("full", "economic"):
        r, q = map(np.asarray, ours.rq(a, mode=mode))
        their_r, their_q = sl.rq(a, mode=mode)
        assert (r.shape, q.shape, r.dtype, q.dtype) == (their_r.shape, their_q.shape, their_r.dtype, their_q.dtype)
        np.testing.assert_allclose(r @ q, a, atol=tol(dtype))
        np.testing.assert_allclose(q @ q.conj().T, np.eye(len(q)), atol=tol(dtype))
        np.testing.assert_array_equal(r, np.triu(r, r.shape[1] - r.shape[0]))
        same(ours.rq(a, mode="r") if mode == "full" else r, their_r if not a.size else r, rtol=tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(5, 3), (3, 5), (4, 4)])
def test_qr_multiply(dtype, shape):
    a = random(*shape, dtype=dtype)
    m, n = shape
    k = min(m, n)
    for mode, c in (("right", random(2, m, dtype=dtype)), ("right", random(m, dtype=dtype)),
                    ("left", random(k, 2, dtype=dtype)), ("left", random(k, dtype=dtype))):
        for extra in ({}, {"pivoting": True}, {"conjugate": True}):
            mine = ours.qr_multiply(a, c, mode, **extra)
            theirs = sl.qr_multiply(a, c, mode, **extra)
            assert len(mine) == len(theirs)
            q_mine = np.asarray(ours.qr(a, mode="economic", pivoting=extra.get("pivoting", False))[0])
            if extra.get("conjugate"):
                q_mine = q_mine.conj()
            same(mine[0], c @ q_mine if mode == "right" else q_mine @ c, rtol=tol(dtype))
            assert np.asarray(mine[0]).shape == theirs[0].shape
            assert np.asarray(mine[1]).shape == theirs[1].shape
    same(ours.qr_multiply(a, np.eye(m, 2, dtype=dtype), "left", overwrite_c=True)[0].shape,
         sl.qr_multiply(a, np.eye(m, 2, dtype=dtype, order="F"), "left", overwrite_c=True)[0].shape)


def check_qr(q, r, a, dtype):
    q, r = np.asarray(q), np.asarray(r)
    assert q.dtype == r.dtype == a.dtype
    scale = max(1, np.abs(a).max()) if a.size else 1
    np.testing.assert_allclose(q @ r, a, atol=20 * tol(dtype) * scale)
    np.testing.assert_allclose(q.conj().T @ q, np.eye(q.shape[1]), atol=20 * tol(dtype))
    np.testing.assert_allclose(np.tril(r, -1), 0, atol=20 * tol(dtype) * scale)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(6, 6), (8, 4), (4, 7), (6, 5), (5, 1), (1, 4)])
@pytest.mark.parametrize("mode", ["full", "economic"])
def test_qr_updates(dtype, shape, mode):
    a = random(*shape, dtype=dtype)
    m, n = shape
    q, r = sl.qr(a, mode=mode)
    u, v = random(m, dtype=dtype), random(n, dtype=dtype)
    check_qr(*ours.qr_update(q, r, u, v), a + np.outer(u, v.conj()), dtype)
    p = min(2, m, n)
    u, v = random(m, p, dtype=dtype), random(n, p, dtype=dtype)
    check_qr(*ours.qr_update(q, r, u, v), a + u @ v.conj().T, dtype)
    for k, p in ((0, 1), (m - 1, 1), (1, 3)):
        if p <= m - k and k >= 0:
            check_qr(*ours.qr_delete(q, r, k, p), np.delete(a, slice(k, k + p), 0), dtype)
    for k, p in ((0, 1), (n - 1, 1), (1, 3)):
        if p <= n - k:
            mine = ours.qr_delete(q, r, k, p, which="col")
            check_qr(*mine, np.delete(a, slice(k, k + p), 1), dtype)
            assert [x.shape for x in mine] == [x.shape for x in sl.qr_delete(q, r, k, p, which="col")]
    for k, p in ((0, 1), (m, 1), (1, 3)):
        rows = random(p, n, dtype=dtype)
        mine = ours.qr_insert(q, r, rows if p > 1 else rows[0], k)
        check_qr(*mine, np.insert(a, [k] * p, rows, 0), dtype)
    for k, p in ((0, 1), (n, 1), (1, 3)):
        if mode == "economic" and m > n and p > m - n:
            continue
        cols = random(m, p, dtype=dtype)
        mine = ours.qr_insert(q, r, cols if p > 1 else cols[:, 0], k, which="col")
        check_qr(*mine, np.insert(a, [k] * p, cols, 1), dtype)
        theirs = sl.qr_insert(q, r, cols if p > 1 else cols[:, 0], k, which="col")
        assert [x.shape for x in mine] == [x.shape for x in theirs]


def test_qr_insert_in_the_span():
    q, r = sl.qr(random(6, 3), mode="economic")
    with pytest.raises(nm.linalg.LinAlgError, match="span of Q"):
        ours.qr_insert(q, r, q[:, 1].copy(), 0, which="col")
    # Updates and deletions work there.
    check_qr(*ours.qr_update(q, r, q[:, 1].copy(), np.ones(3)), q @ r + np.outer(q[:, 1], np.ones(3)), np.float64)
    q = np.eye(5, 3)
    r = np.triu(random(3, 3))
    check_qr(*ours.qr_delete(q, r, 1), np.delete(q @ r, 1, 0), np.float64)


def check_cossin(x, p, q, swap, dtype):
    u, cs, vh = map(np.asarray, ours.cossin(x, p, q, swap_sign=swap))
    their_u, their_cs, their_vh = sl.cossin(x, p, q, swap_sign=swap)
    assert (u.dtype, cs.dtype, vh.dtype) == (their_u.dtype, their_cs.dtype, their_vh.dtype)
    atol = tol(dtype)
    np.testing.assert_allclose(cs, their_cs, atol=atol)
    np.testing.assert_allclose(u @ cs @ vh, x, atol=atol)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(len(u)), atol=atol)
    np.testing.assert_allclose(vh.conj().T @ vh, np.eye(len(vh)), atol=atol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m, p, q", [(2, 1, 1), (5, 2, 4), (8, 5, 3), (9, 7, 8), (20, 11, 9)])
def test_cossin(dtype, m, p, q):
    for swap in (False, True):
        check_cossin(unitary(m, dtype), p, q, swap, dtype)


def test_cossin_angles_near_0_and_90_degrees():
    # Cosines and sines that rounding cannot tell from 1 and 0, several of each.
    angles = np.array([0, 1e-12, 2e-9, 1e-8, 0.7, np.pi / 4, np.pi / 4, np.pi / 2 - 1e-9, np.pi / 2])
    k = len(angles)
    c, s = np.diag(np.cos(angles)), np.diag(np.sin(angles))
    middle = np.block([[c, -s], [s, c]])
    x = sl.block_diag(unitary(k), unitary(k)) @ middle @ sl.block_diag(unitary(k), unitary(k))
    check_cossin(x, k, k, False, np.float64)
    np.testing.assert_allclose(ours.cossin(x, k, k, separate=True)[1], angles, atol=1e-14)
    check_cossin(np.eye(6), 4, 3, False, np.float64)


@pytest.mark.parametrize("dtype", DTYPES)
def test_from_singular_values(dtype):
    a, b = random(6, 3, dtype=dtype), random(6, 4, dtype=dtype)
    for x, y in ((a, b), (b, a), (a, a[:, :2])):
        # An angle of 0 comes out as an arccosine of 1 - eps, about sqrt(eps).
        noise = 5 * np.sqrt(np.finfo(dtype).eps)
        np.testing.assert_allclose(ours.subspace_angles(x, y), sl.subspace_angles(x, y), atol=noise)
        assert ours.subspace_angles(x, y).dtype == sl.subspace_angles(x, y).dtype
    for mine, theirs in zip(ours.orthogonal_procrustes(a, b[:, :3]), sl.orthogonal_procrustes(a, b[:, :3])):
        same(mine, theirs, rtol=10 * tol(dtype))
    s = random(3, dtype=dtype)
    for shape in ((3, 5), (5, 3), (3, 3)):
        same(ours.diagsvd(s, *shape), sl.diagsvd(s, *shape))
    with pytest.raises(ValueError):
        ours.diagsvd(s, 4, 5)


@pytest.mark.parametrize("dtype", DTYPES)
def test_matrix_balance(dtype):
    a = random(7, 7, dtype=dtype) * 10.0 ** rng.integers(-4, 5, (7, 7))
    # Zeros that isolate eigenvalues.
    a[2, :2] = a[2, 3:] = 0
    a[[0, 1, 2, 3, 5, 6], 4] = 0
    for permute, scale in ((True, True), (False, True), (True, False)):
        b, (d, perm) = ours.matrix_balance(a, permute, scale, separate=True)
        their_b, (their_d, their_perm) = sl.matrix_balance(a, permute, scale, separate=True)
        same(perm, their_perm)
        same(d, their_d, dtype=False)
        same(b, their_b, rtol=tol(dtype))
        b, t = map(np.asarray, ours.matrix_balance(a, permute, scale))
        np.testing.assert_allclose(a @ t, t @ b, rtol=tol(dtype), atol=1e-12)


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.complex128])
def test_sketch(dtype):
    a = (random(12, 4, dtype=np.float64) * 5).astype(dtype)
    for seed in (3, np.random.default_rng(3)):
        for kwargs in ({"rng": 11}, {"seed": 11}):
            same(ours.clarkson_woodruff_transform(a, 5, **kwargs), sl.clarkson_woodruff_transform(a, 5, **kwargs))
    stack = np.stack([a, 2 * a])
    same(ours.clarkson_woodruff_transform(stack, 5, rng=2), sl.clarkson_woodruff_transform(stack, 5, rng=2))
    import scipy.sparse

    with pytest.raises(NotImplementedError):
        ours.clarkson_woodruff_transform(scipy.sparse.csc_array(a), 5)


def test_empty():
    empty = np.zeros((0, 0))
    for name in ("cholesky_banded", "eigvals_banded"):
        same(getattr(ours, name)(empty), getattr(sl, name)(empty))
    for mine, theirs in zip(ours.ldl(empty), sl.ldl(empty)):
        same(mine, theirs)
    same(ours.solve_toeplitz([], []), sl.solve_toeplitz([], []))
    for mine, theirs in zip(ours.matrix_balance(empty), sl.matrix_balance(empty)):
        same(mine, theirs)
    same(ours.circulant([]), sl.circulant([]))
    same(ours.khatri_rao(empty, empty), sl.khatri_rao(empty, empty))


@pytest.mark.parametrize("dc, db", [("float32", "float32"), ("complex64", "float32"), ("float16", "float16"),
                                    ("float32", "float64"), ("float32", "int8")])
def test_solve_circulant_keeps_single_precision(dc, db):
    c, b = np.array([3, 1, 0], dc), np.ones(3, db)
    mine, theirs = np.asarray(ours.solve_circulant(c, b)), sl.solve_circulant(c, b)
    assert mine.dtype == theirs.dtype
    np.testing.assert_allclose(mine, theirs, rtol=1e-6)
