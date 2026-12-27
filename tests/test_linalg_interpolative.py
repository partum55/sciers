"""``sciers.linalg.interpolative`` against SciPy, with the same random numbers, and against the definitions."""

import numers as nm
import numpy as np
import pytest
import sciers.linalg.interpolative as ours
import sciers.sparse
import scipy.linalg.interpolative as theirs
from sciers.sparse.linalg import aslinearoperator
from scipy.sparse.linalg import aslinearoperator as their_operator

SHAPES = [(1, 1), (1, 5), (5, 1), (2, 2), (6, 4), (4, 9), (16, 12), (30, 20), (20, 30), (70, 40)]


def low_rank(rng, m, n, r, kind):
    """With singular values 1, 1/2, 1/4, ..."""
    def orthonormal(rows):
        x = rng.normal(size=(rows, r)) + (1j * rng.normal(size=(rows, r)) if kind is complex else 0)
        return np.linalg.qr(x)[0]

    return orthonormal(m) * 0.5 ** np.arange(r) @ orthonormal(n).conj().T


def cases(kind):
    rng = np.random.default_rng(3)
    for m, n in SHAPES:
        for r in {1, min(m, n) // 2 or 1, min(m, n)}:
            yield low_rank(rng, m, n, r, kind), r


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(np.asarray(a), b, rtol=0, atol=tol)


@pytest.mark.parametrize("kind", [float, complex])
def test_array(kind):
    for a, r in cases(kind):
        for tol, rand in ((1e-9, False), (1e-9, True), (0.1, False), (0.1, True), (r, False), (r, True)):
            got = ours.interp_decomp(a, tol, rand=rand, rng=7)
            assert len(got) == (3 if tol < 1 else 2)
            idx, proj = np.asarray(got[-2]), np.asarray(got[-1])
            k = got[0] if tol < 1 else r
            assert proj.shape == (k, a.shape[1] - k) and sorted(idx) == list(range(a.shape[1]))
            if a.shape[0] > 2:  # SciPy fails for less rows
                expected = theirs.interp_decomp(a, tol, rand=rand, rng=7)
                assert proj.shape == expected[-1].shape
                if k < r:
                    np.testing.assert_array_equal(idx[:k], expected[-2][:k])
            b = ours.reconstruct_skel_matrix(a, k, idx)
            # The error is at most that of the columns, times a modest number.
            error = a - np.asarray(ours.reconstruct_matrix_from_id(b, idx, proj))
            assert np.linalg.norm(error) <= (1e-9 if tol != 0.1 else 0.1) * 5 * min(a.shape)
            close(b @ np.asarray(ours.reconstruct_interp_matrix(idx, proj)), a - error)
            for u, s, v in (ours.id_to_svd(b, idx, proj), ours.svd(a, tol, rand=rand, rng=7)):
                u, s, v = map(np.asarray, (u, s, v))
                close(u * s @ v.conj().T, a - error)
                close(u.conj().T @ u, np.eye(k))
                close(v.conj().T @ v, np.eye(k))
                assert (np.diff(s) <= 0).all() and (s >= 0).all()


@pytest.mark.parametrize("kind", [float, complex])
def test_operator(kind):
    for a, r in cases(kind):
        op, their_op = aslinearoperator(a), their_operator(a)
        for tol in (1e-9, r):
            idx, proj = map(np.asarray, ours.interp_decomp(op, tol, rng=7)[-2:])
            k = len(proj)
            assert k >= min(r, 28)  # the 30th singular value is less than 1e-9
            close(a[:, idx[:k]] @ np.asarray(ours.reconstruct_interp_matrix(idx, proj)), a, 1e-6)
            u, s, v = map(np.asarray, ours.svd(op, tol, rng=7))
            assert u.shape == (a.shape[0], k) and v.shape == (a.shape[1], k)
            close(u * s @ v.conj().T, a, 1e-6)
        assert ours.estimate_rank(op, 1e-9, rng=7) == theirs.estimate_rank(their_op, 1e-9, rng=7)


@pytest.mark.parametrize("kind", [float, complex])
def test_estimates(kind):
    for a, _ in cases(kind):
        if a.shape[0] > 2:  # as above
            for eps in (1e-9, 0.1):
                assert ours.estimate_rank(a, eps, rng=5) == theirs.estimate_rank(a, eps, rng=5)
        for its in (1, 20):
            expected = theirs.estimate_spectral_norm(a, its, rng=5)
            assert ours.estimate_spectral_norm(a, its, rng=5) == pytest.approx(expected, rel=1e-10)
            expected = theirs.estimate_spectral_norm_diff(a, a[::-1], its, rng=5)
            got = ours.estimate_spectral_norm_diff(a, a[::-1].copy(), its, rng=5)
            assert got == pytest.approx(expected, rel=1e-8, abs=1e-14)


@pytest.mark.parametrize("scale", [1e-300, 1e-160, 1e160, 1e300])
def test_scale(scale):
    a = low_rank(np.random.default_rng(1), 8, 6, 3, float)
    for args in ({"rand": False}, {"rng": 1}):
        k, _, proj = ours.interp_decomp(a * scale, 1e-9, **args)
        assert k == 3
        close(proj, np.asarray(ours.interp_decomp(a, 1e-9, **args)[2]))
    assert ours.estimate_rank(a * scale, 1e-9, rng=1) == ours.estimate_rank(a, 1e-9, rng=1)


def test_special():
    zero = np.zeros((4, 3))
    proj = ours.interp_decomp(zero, 1e-9, rand=False)[-1]
    assert np.isfinite(np.asarray(proj)).all()
    idx, proj = ours.interp_decomp(np.ones((4, 3)), 2)  # of a lower rank than asked for
    close(ours.reconstruct_matrix_from_id(np.ones((4, 2)), idx, proj), np.ones((4, 3)))
    assert ours.estimate_spectral_norm(zero, rng=1) == 0
    assert np.isnan(np.asarray(ours.interp_decomp(np.full((3, 4), np.nan), 2)[1])).any()
    a = np.random.default_rng(1).random((6, 5))
    keep = a.copy()
    ours.svd(a, 3, rng=nm.random.default_rng(1))
    ours.interp_decomp(np.asfortranarray(a), 0.1, rng=np.random.default_rng(1))
    np.testing.assert_array_equal(a, keep)


def test_checks():
    a = np.ones((4, 3))
    for wrong in (a.astype(np.float32), a.astype(int), np.zeros((0, 3)), np.ones(3)):
        with pytest.raises(ValueError):
            ours.interp_decomp(wrong, 0.1)
    for wrong in ([[1.0]], None, sciers.sparse.csr_array(a)):
        with pytest.raises(TypeError):
            ours.interp_decomp(wrong, 0.1)
    for f in (ours.svd, ours.interp_decomp):
        for x in (a, aslinearoperator(a)):
            with pytest.raises(ValueError, match="exceeds"):
                f(x, 4)
    for idx in ([0, 1], [0, 1, 1], [0, 1, 3], [-1, 0, 1]):
        with pytest.raises(ValueError):
            ours.reconstruct_interp_matrix(np.array(idx), np.ones((2, 1)))
    with pytest.raises(ValueError):
        ours.id_to_svd(np.ones((4, 1)), np.arange(3), np.ones((2, 1)))
