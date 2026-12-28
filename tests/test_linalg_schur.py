"""The Schur part of ``sciers.linalg`` against ``scipy.linalg``.

Schur and QZ forms are not unique, and faer's are not LAPACK's, so the tests check what defines them.
"""

import warnings

import numers as nm
import numpy as np
import pytest
import scipy.linalg as sl
from sciers import linalg as ours

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


def random(*shape, dtype=np.float64, seed=0):
    rng = np.random.default_rng([seed, *shape])
    a = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal(shape)
    return a.astype(dtype)


def tol(dtype):
    return 2e-4 if np.dtype(dtype).char in "fF" else 1e-10


def arrays(*xs):
    return [np.asarray(x) for x in xs]


def near(x, y, rtol=1e-10, scale=None):
    x, y = np.asarray(x), np.asarray(y)
    assert x.shape == y.shape
    size = np.abs(y).max(initial=0.0) if scale is None else scale
    np.testing.assert_allclose(x, y, rtol=0, atol=rtol * max(size, 1e-300))


def close(mine, theirs, rtol=1e-10, dtype=True):
    mine, theirs = np.asarray(mine), np.asarray(theirs)
    assert mine.shape == theirs.shape
    if dtype:
        assert mine.dtype == theirs.dtype
    near(mine, theirs, rtol)


def jordan(n, value):
    return np.diag(np.full(n, float(value))) + np.diag(np.ones(n - 1), 1)


def hard_matrices():
    n = 12
    q = np.linalg.qr(random(n, n, seed=1))[0]
    graded = np.diag(10.0 ** np.arange(-6, 6))
    companion = sl.companion(np.poly(np.arange(1, 11)))
    cycle = np.roll(np.eye(7), 1, axis=0)
    return {
        "jordan": jordan(n, 2.0),
        "rotated jordan": q @ jordan(n, 2.0) @ q.T,
        "nilpotent": jordan(n, 0.0),
        "clustered": q @ np.diag(1 + 1e-12 * np.arange(n)) @ q.T,
        "repeated": q @ np.diag([1.0] * 6 + [2.0] * 6) @ q.T,
        "badly scaled": graded @ random(n, n, seed=2) @ np.linalg.inv(graded),
        "companion": companion,
        "cycle": cycle,
        "double cycle": sl.block_diag(cycle, cycle),
        "zero": np.zeros((n, n)),
        "identity": np.eye(n),
        "huge": 1e300 * random(n, n, seed=3),
        "tiny": 1e-300 * random(n, n, seed=4),
        "rank one": np.ones((n, n)),
        "skew": random(n, n, seed=5) - random(n, n, seed=5).T,
        "orthogonal": q,
        "large": random(200, 200, seed=6),
        "large complex": random(150, 150, dtype=np.complex128, seed=7),
        "large symmetric": random(300, 300, seed=8) + random(300, 300, seed=8).T,
        "large low rank": random(160, 3, seed=9) @ random(3, 160, seed=10),
        "large cycle": np.roll(np.eye(100), 1, axis=0),
        "large jordan": jordan(90, 1.0),
    }


HARD = hard_matrices()


def check_triangular(t, real):
    """Upper triangular, or for a real Schur form with standard blocks of two."""
    n = len(t)
    assert not np.tril(t, -2 if real else -1).any()
    if real:
        below = np.diag(t, -1)
        assert not ((below[1:] != 0) & (below[:-1] != 0)).any()
        for k in np.flatnonzero(below):
            assert t[k, k] == t[k + 1, k + 1]
            assert np.sign(t[k, k + 1]) * np.sign(t[k + 1, k]) < 0
    return n


def check_schur(a, t, z, rtol):
    n = len(a)
    size = np.abs(a).max(initial=0.0)
    near(z @ z.conj().T, np.eye(n), rtol, scale=1.0)
    # Scaled first, for the products of huge numbers.
    unit = size or 1.0
    near(z @ (t / unit) @ z.conj().T, a / unit, rtol, scale=1.0)
    check_triangular(t, t.dtype.kind != "c")


# -- decompositions ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", HARD)
@pytest.mark.parametrize("output", ["real", "complex"])
def test_schur_hard(name, output):
    a = HARD[name]
    t, z = arrays(*ours.schur(a, output=output))
    assert t.dtype == z.dtype == sl.schur(a, output=output)[0].dtype
    check_schur(a, t, z, 1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3, 8, 40])
def test_schur(n, dtype):
    a = random(n, n, dtype=dtype)
    t, z = arrays(*ours.schur(a))
    assert t.dtype == z.dtype == a.dtype
    check_schur(a, t, z, tol(dtype))
    tc, zc = arrays(*ours.rsf2csf(*ours.schur(a)))
    assert tc.dtype == sl.rsf2csf(*sl.schur(a))[0].dtype
    check_schur(a, tc, zc, tol(dtype))
    w = np.asarray(ours.eigvals(a))
    np.testing.assert_allclose(np.sort_complex(np.diag(tc)), np.sort_complex(w), rtol=tol(dtype) * 10,
                               atol=tol(dtype) * 10)


@pytest.mark.parametrize("n", [76, 200, 650])
@pytest.mark.parametrize("kind", ["random", "cycle", "graded", "jordan", "low rank", "companion", "symmetric"])
def test_schur_with_many_shifts(kind, n):
    a = random(n, n)
    if kind == "cycle":
        a = np.roll(np.eye(n), 1, 0)
    elif kind == "graded":
        a *= np.logspace(0, -12, n)[:, None]
    elif kind == "jordan":
        a = np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-n + 1) * 1e-10
    elif kind == "low rank":
        a = a[:, :5] @ a[:5]
    elif kind == "companion":
        a = np.vstack([a[0], np.eye(n - 1, n)])
    elif kind == "symmetric":
        a = a + a.T
    t, z = arrays(*ours.schur(a))
    check_schur(a, t, z, 1e-12)
    # The blocks of two are those of complex pairs, with equal elements on the diagonal.
    k = np.flatnonzero(np.diag(t, -1))
    assert (np.diff(k) > 1).all() and (t[k, k] == t[k + 1, k + 1]).all() and (t[k, k + 1] * t[k + 1, k] < 0).all()


@pytest.mark.parametrize("name", HARD)
@pytest.mark.parametrize("sort", ["lhp", "rhp", "iuc", "ouc"])
def test_schur_sort(name, sort):
    a = HARD[name]
    try:
        _, _, expected = sl.schur(a, sort=sort)
    except sl.LinAlgError:
        expected = None
    try:
        t, z, sdim = ours.schur(a, sort=sort)
    except ours.LinAlgError as e:
        # Eigenvalues on the boundary that rounding takes to either side.
        assert "sort condition" in str(e) or "too close" in str(e)
        return
    t, z = arrays(t, z)
    check_schur(a, t, z, 1e-12)
    # The counts agree where no eigenvalue is near the boundary.
    w = np.linalg.eigvals(a)
    distance = np.abs(w.real) if sort[1:] == "hp" else np.abs(np.abs(w) - 1)
    if expected is not None and distance.min() > 1e-3 * max(1.0, np.abs(a).max()):
        assert sdim == expected


def test_schur_sort_callable():
    a = random(9, 9)
    for sort in (lambda x: x > 0, lambda x, y: x * x + y * y > 1):
        t, z, sdim = ours.schur(a, sort=sort)
        assert sdim == sl.schur(a, sort=sort)[2]
        check_schur(a, *arrays(t, z), 1e-12)
    with pytest.raises(ValueError):
        ours.schur(a, sort="up")
    with pytest.raises(ZeroDivisionError):
        ours.schur(a, sort=lambda x, y: 1 / 0)


@pytest.mark.parametrize("name", HARD)
def test_hessenberg(name):
    a = HARD[name]
    h, q = arrays(*ours.hessenberg(a, calc_q=True))
    assert not np.tril(h, -2).any()
    unit = np.abs(a).max(initial=0.0) or 1.0
    near(q @ (h / unit) @ q.conj().T, a / unit, 1e-12, scale=1.0)
    near(q @ q.conj().T, np.eye(len(a)), 1e-12, scale=1.0)
    close(ours.hessenberg(a), h)


def check_qz(a, b, aa, bb, q, z, rtol):
    n = len(a)
    for u in (q, z):
        near(u @ u.conj().T, np.eye(n), rtol, scale=1.0)
    for m, mm in ((a, aa), (b, bb)):
        unit = np.abs(m).max(initial=0.0) or 1.0
        near(q @ (mm / unit) @ z.conj().T, m / unit, rtol, scale=1.0)
    assert not np.tril(bb, -1).any()
    assert not np.tril(aa, -2 if aa.dtype.kind != "c" else -1).any()
    d = np.diag(bb)
    assert not d.imag.any() and (d.real >= 0).all()
    if aa.dtype.kind != "c":
        below = np.diag(aa, -1)
        assert not ((below[1:] != 0) & (below[:-1] != 0)).any()
        for k in np.flatnonzero(below):
            assert bb[k, k + 1] == 0


def same_spectrum(alpha, beta, expected_alpha, expected_beta, rtol):
    """Each pair (alpha, beta) is near one of the expected, as points of the projective line."""
    mine = np.stack([alpha, beta], 1).astype(complex)
    theirs = np.stack([expected_alpha, expected_beta], 1).astype(complex)
    mine /= np.linalg.norm(mine, axis=1, keepdims=True)
    theirs /= np.linalg.norm(theirs, axis=1, keepdims=True)
    left = list(range(len(theirs)))
    for x in mine:
        gap = [1 - abs(np.vdot(x, theirs[j])) for j in left]
        best = int(np.argmin(gap))
        assert gap[best] < rtol
        del left[best]


def near_each(w, expected, rtol):
    """Each of ``w`` is near its own one of ``expected``, whatever their order."""
    w, left = np.asarray(w).ravel(), list(np.asarray(expected).ravel())
    assert len(w) == len(left)
    for x in w:
        y = left.pop(int(np.argmin(np.abs(np.array(left) - x))))
        assert abs(x - y) <= rtol * max(1.0, abs(y)), (x, y)


def pencils():
    n = 12
    b = random(n, n, seed=20)
    singular = b.copy()
    singular[:, :3] = singular[:, 3:6]
    out = {name: (a, random(len(a), len(a), seed=21)) for name, a in HARD.items()}
    out.update({
        "singular b": (random(n, n, seed=22), singular),
        "zero b": (random(n, n, seed=23), np.zeros((n, n))),
        "zero a": (np.zeros((n, n)), b),
        "nilpotent b": (np.eye(n), jordan(n, 0.0)),
        "diagonal": (np.diag(np.arange(1.0, n + 1)), np.diag([0.0, 1.0] * 6)),
        "large singular b": (random(150, 150, seed=24), np.diag([1.0] * 140 + [0.0] * 10)),
    })
    return out


PENCILS = pencils()


@pytest.mark.parametrize("name", PENCILS)
@pytest.mark.parametrize("output", ["real", "complex"])
def test_qz_hard(name, output):
    a, b = PENCILS[name]
    aa, bb, q, z = arrays(*ours.qz(a, b, output=output))
    assert aa.dtype == sl.qz(a, b, output=output)[0].dtype
    check_qz(a, b, aa, bb, q, z, 1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3, 8, 40])
def test_qz(n, dtype):
    a, b = random(n, n, dtype=dtype), random(n, n, dtype=dtype, seed=1)
    aa, bb, q, z = arrays(*ours.qz(a, b))
    assert aa.dtype == bb.dtype == q.dtype == z.dtype == a.dtype
    check_qz(a, b, aa, bb, q, z, tol(dtype))


@pytest.mark.parametrize("sort", ["lhp", "rhp", "iuc", "ouc"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("n", [2, 5, 30])
def test_ordqz(n, dtype, sort):
    a, b = random(n, n, dtype=dtype), random(n, n, dtype=dtype, seed=1)
    mine = arrays(*ours.ordqz(a, b, sort=sort))
    theirs = sl.ordqz(a, b, sort=sort)
    aa, bb, alpha, beta, q, z = mine
    assert [x.dtype for x in mine] == [x.dtype for x in theirs]
    check_qz(a, b, aa, bb, q, z, 1e-10)
    same_spectrum(alpha, beta, theirs[2], theirs[3], 1e-10)
    w = alpha / beta
    chosen = {"lhp": w.real < 0, "rhp": w.real > 0, "iuc": abs(w) < 1, "ouc": abs(w) > 1}[sort]
    w = theirs[2] / theirs[3]
    theirs_chosen = {"lhp": w.real < 0, "rhp": w.real > 0, "iuc": abs(w) < 1, "ouc": abs(w) > 1}[sort]
    k = chosen.sum()
    assert k == theirs_chosen.sum()
    assert chosen[:k].all()


def test_ordqz_callable_and_singular_b():
    a, b = PENCILS["singular b"]
    for sort in ("lhp", "ouc", lambda alpha, beta: beta != 0):
        aa, bb, _, _, q, z = arrays(*ours.ordqz(a, b, sort=sort))
        check_qz(a, b, aa, bb, q, z, 1e-10)
    with pytest.raises(ZeroDivisionError):
        ours.ordqz(a, b, sort=lambda alpha, beta: 1 / 0)
    with pytest.raises(ValueError):
        ours.ordqz(a, b, sort="up")
    with pytest.raises(ValueError):
        ours.qz(a, b, sort="lhp")


@pytest.mark.parametrize("name", PENCILS)
def test_eig_generalized_hard(name):
    a, b = PENCILS[name]
    w, vl, vr = arrays(*ours.eig(a, b, left=True, right=True, homogeneous_eigvals=True))
    alpha, beta = w
    na, nb = np.abs(a).max() or 1.0, np.abs(b).max() or 1.0
    scale = np.abs(alpha) / na + np.abs(beta) / nb
    # Each pair solves both eigenproblems, whatever its size.
    pairs = np.where(scale == 0, 1, scale)
    right = (a / na) @ vr * (beta / nb / pairs) - (b / nb) @ vr * (alpha / na / pairs)
    left = vl.conj().T @ (a / na) * (beta / nb / pairs)[:, None] - vl.conj().T @ (b / nb) * (alpha / na / pairs)[:, None]
    near(right, np.zeros_like(right), 1e-9, scale=1.0)
    near(left, np.zeros_like(left), 1e-9, scale=1.0)
    for v in (vl, vr):
        near(np.linalg.norm(v, axis=0), np.ones(len(a)), 1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 7, 40])
def test_eig_generalized(n, dtype):
    a, b = random(n, n, dtype=dtype), random(n, n, dtype=dtype, seed=1)
    w, vr = arrays(*ours.eig(a, b))
    expected, ev = sl.eig(a, b)
    assert w.dtype == expected.dtype and vr.dtype == ev.dtype
    near_each(w, expected, tol(dtype) * 100)
    order = [int(np.argmin(np.abs(expected - x))) for x in w]
    np.testing.assert_allclose(np.abs(np.sum(vr.conj() * ev[:, order], 0)), 1, rtol=tol(dtype) * 100)
    near_each(ours.eigvals(a, b), expected, tol(dtype) * 100)
    near(ours.eigvals(a, b, homogeneous_eigvals=True)[0] / ours.eigvals(a, b, homogeneous_eigvals=True)[1], w,
         tol(dtype))


def test_eig_generalized_infinite_and_stacks():
    a, b = np.diag([1.0, 2.0, 0.0]), np.diag([2.0, 0.0, 0.0])
    mine, theirs = np.asarray(ours.eigvals(a, b)), sl.eigvals(a, b)
    np.testing.assert_array_equal(np.sort_complex(mine), np.sort_complex(theirs))
    a, b = random(2, 3, 4, 4), random(4, 4, seed=1)
    w = np.asarray(ours.eigvals(a, b))
    assert w.shape == (2, 3, 4)
    for index in np.ndindex(2, 3):
        near_each(w[index], sl.eigvals(a[index], b), 1e-10)
    for args in ((np.ones((2, 3)), np.eye(2)), (np.eye(2), np.ones((2, 3))), (np.eye(2), np.eye(3)),
                 (np.eye(2), np.full((2, 2), np.nan))):
        for f in (ours, sl):
            with pytest.raises(ValueError):
                f.eig(*args)


# -- matrix equations -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m, n", [(1, 1), (3, 5), (40, 7), (90, 80)])
def test_solve_sylvester(m, n, dtype):
    a, b, q = random(m, m, dtype=dtype), random(n, n, dtype=dtype, seed=1), random(m, n, dtype=dtype, seed=2)
    x = np.asarray(ours.solve_sylvester(a, b, q))
    assert x.dtype == sl.solve_sylvester(a, b, q).dtype
    residual = a @ x + x @ b - q
    scale = np.linalg.norm(a) * np.linalg.norm(x) + np.linalg.norm(q)
    assert np.linalg.norm(residual) <= tol(dtype) * scale


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("n", [1, 2, 5, 11, 70])
def test_solve_lyapunov(n, dtype):
    a, q = random(n, n, dtype=dtype) - 3 * np.sqrt(n) * np.eye(n), random(n, n, dtype=dtype, seed=1)
    close(ours.solve_continuous_lyapunov(a, q), sl.solve_continuous_lyapunov(a, q), 1e-9)
    close(ours.solve_lyapunov(a, q), sl.solve_lyapunov(a, q), 1e-9)
    a = a / (6 * np.sqrt(n))
    for method in (None, "direct", "bilinear"):
        if method == "direct" and n > 11:
            continue
        close(ours.solve_discrete_lyapunov(a, q, method=method), sl.solve_discrete_lyapunov(a, q, method=method),
              1e-9)


def test_lyapunov_perturbed():
    a, q = np.diag([1.0, -1.0]), np.ones((2, 2))
    for f in (ours, sl):
        with pytest.warns(RuntimeWarning, match="perturbing"):
            f.solve_continuous_lyapunov(a, q)


def riccati(n, m, dtype, seed):
    a, b = random(n, n, dtype=dtype, seed=seed), random(n, m, dtype=dtype, seed=seed + 1)
    half = random(n, n, dtype=dtype, seed=seed + 2)
    q = half @ half.conj().T + np.eye(n)
    half = random(m, m, dtype=dtype, seed=seed + 3)
    r = half @ half.conj().T + np.eye(m)
    e = random(n, n, dtype=dtype, seed=seed + 4) + n * np.eye(n)
    s = 0.1 * random(n, m, dtype=dtype, seed=seed + 5)
    return a, b, (q + q.conj().T) / 2, (r + r.conj().T) / 2, e, s


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("n, m", [(1, 1), (4, 2), (12, 5)])
@pytest.mark.parametrize("name", ["solve_continuous_are", "solve_discrete_are"])
def test_are(name, n, m, dtype):
    a, b, q, r, e, s = riccati(n, m, dtype, 3)
    for extra in ((None, None), (e, None), (None, s), (e, s)):
        for balanced in (True, False):
            try:
                expected = getattr(sl, name)(a, b, q, r, *extra, balanced=balanced)
            except np.linalg.LinAlgError:
                # Balancing with a random e can lose the subspace.
                with pytest.raises(ours.LinAlgError):
                    getattr(ours, name)(a, b, q, r, *extra, balanced=balanced)
                continue
            close(getattr(ours, name)(a, b, q, r, *extra, balanced=balanced), expected, 1e-7)


def test_are_scalars_stacks_and_errors():
    close(ours.solve_continuous_are(1, 1, 1, 1), sl.solve_continuous_are(1, 1, 1, 1))
    a, b, q, r, e, s = riccati(3, 2, np.float64, 5)
    close(ours.solve_discrete_are(np.stack([a, 2 * a]), b, q, r, s=s),
          sl.solve_discrete_are(np.stack([a, 2 * a]), b, q, r, s=s), 1e-8)
    for args in ((a, b, q, 0 * r), (a, b, q + np.triu(q, 1), r), (a, b[:2], q, r), (a, b, q, r, 0 * e),
                 (a, b, q, r, None, s[:2])):
        for f in (ours, sl):
            with pytest.raises(ValueError):
                f.solve_continuous_are(*args)
    for f in (ours, sl):
        with pytest.raises(np.linalg.LinAlgError if f is sl else ours.LinAlgError):
            f.solve_continuous_are(np.zeros((2, 2)), np.zeros((2, 1)), np.eye(2), np.eye(1))


# -- functions of matrices --------------------------------------------------------------------------------------------

FUNCTIONS = ["sqrtm", "logm", "signm", "cosm", "sinm", "tanm", "coshm", "sinhm", "tanhm"]


def quietly(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


@pytest.mark.parametrize("dtype", DTYPES + [np.int64])
@pytest.mark.parametrize("name", FUNCTIONS)
def test_functions(name, dtype):
    for n in (1, 2, 5, 20):
        a = random(n, n, dtype=dtype) if dtype != np.int64 else np.arange(n * n).reshape(n, n) % 3 - np.eye(n, dtype=int)
        a = (a / 3).astype(dtype) if dtype != np.int64 else a
        mine = np.asarray(quietly(getattr(ours, name), a))
        theirs = quietly(getattr(sl, name), a)
        assert mine.shape == theirs.shape
        assert mine.dtype.kind == theirs.dtype.kind, (mine.dtype, theirs.dtype)
        rtol = 2e-2 if np.dtype(dtype).char in "fF" else 1e-7
        if dtype == np.int64 and name in ("sqrtm", "logm") and n >= 5:
            # -1 is an eigenvalue many times over, on the cut, so rounding picks the branch of each: SciPy's own result
            # changes with the processor. What holds is that the function is undone.
            near(mine @ mine if name == "sqrtm" else sl.expm(mine), a, rtol)
        else:
            near(mine, theirs, rtol)


@pytest.mark.parametrize("name", [n for n, a in HARD.items() if len(a) <= 12 and np.abs(a).max() < 1e10])
def test_sqrtm_hard(name):
    a = HARD[name]
    x = np.asarray(quietly(ours.sqrtm, a))
    theirs = quietly(sl.sqrtm, a)
    scale = np.linalg.norm(x) ** 2 + np.linalg.norm(a)
    if np.isfinite(theirs).all() and np.linalg.norm(theirs @ theirs - a) <= 1e-8 * scale:
        assert np.linalg.norm(x @ x - a) <= 1e-8 * scale


def test_sqrtm_special():
    for a in ([[4.0, 0], [0, -4]], [[0, 1.0], [-1, 0]], [[-1.0]], [[2.0, 1], [0, 2]]):
        close(ours.sqrtm(a), sl.sqrtm(a))
    for a in ([[0, 2.0, 2], [0, 0, 0], [0, 0, 0]], np.zeros((3, 3))):
        for f in (ours, sl):
            with pytest.warns(RuntimeWarning, match="singular"):
                f.sqrtm(a)
    a = random(2, 3, 4, 4)
    close(ours.sqrtm(a), sl.sqrtm(a))
    assert ours.sqrtm(np.zeros((0, 0))).shape == (0, 0)
    for bad in (np.ones(3), np.ones((2, 3))):
        with pytest.raises(ours.LinAlgError):
            ours.sqrtm(bad)


def test_logm():
    for n in (2, 6, 30):
        a = random(n, n) / 5 + 2 * np.eye(n)
        close(ours.logm(a), sl.logm(a), 1e-10)
        close(ours.logm(ours.expm(a / 3)), a / 3, 1e-10, dtype=False)
    for a in ([[-1.0, 0], [0, 2]], [[1.0, 1], [0, 1]], [[0, -1.0], [1, 0]], jordan(6, 3.0)):
        close(ours.logm(a), sl.logm(a), 1e-10)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        ours.logm(np.zeros((2, 2)))
    assert {w.category.__name__ for w in seen} >= {"LogmExactlySingularWarning", "RuntimeWarning"}


@pytest.mark.parametrize("t", [0.0, 2.0, -1.0, 0.5, -0.5, 1.5, -2.3, 0.01])
def test_fractional_matrix_power(t):
    for a in (random(5, 5) / 3 + 2 * np.eye(5), random(5, 5), random(4, 4, dtype=np.complex128), jordan(5, 2.0)):
        close(ours.fractional_matrix_power(a, t), sl.fractional_matrix_power(a, t), 1e-8, dtype=False)


def test_funm_and_signm():
    for n in (1, 5, 12):
        for dtype in (np.float64, np.complex128):
            a = random(n, n, dtype=dtype) / 2
            mine, error = ours.funm(a, nm.sin, disp=False)
            theirs, expected = sl.funm(a, np.sin, disp=False)
            close(mine, theirs, 1e-8)
            assert error < 100 * expected + 1e-10
    defective = [[0.0, 1], [0, 0]]
    ours.funm(defective, nm.exp)
    close(ours.signm(jordan(5, 2.0)), np.eye(5), 1e-6)
    close(ours.signm(jordan(5, -2.0)), -np.eye(5), 1e-6)
    with pytest.raises(ZeroDivisionError):
        ours.funm(np.eye(2), lambda x: 1 / 0)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("size", [1e-3, 0.1, 1.0, 3.0, 30.0])
def test_expm_frechet(size, dtype):
    for n in (1, 3, 10):
        a, e = random(n, n, dtype=dtype), random(n, n, dtype=dtype, seed=1)
        a *= size / np.linalg.norm(a, 1)
        for method in (None, "blockEnlarge"):
            x, derivative = ours.expm_frechet(a, e, method=method)
            expected, theirs = sl.expm_frechet(a, e, method=method)
            close(x, expected, 1e-9)
            close(derivative, theirs, 1e-9)
        close(ours.expm_frechet(a, e, compute_expm=False), theirs, 1e-9)
        np.testing.assert_allclose(ours.expm_cond(a), sl.expm_cond(a), rtol=1e-8)


def test_results_are_tuples_and_stacks_of_pencils():
    a, b = random(2, 3, 4, 4), random(2, 3, 4, 4, seed=1)
    for name, args in (("qz", (a, b)), ("ordqz", (a, b)), ("rsf2csf", ours.schur(a)), ("expm_frechet", (a, b))):
        out = getattr(ours, name)(*args)
        assert isinstance(out, tuple)
        for x, y in zip(out, getattr(ours, name)(*(x[1, 2] for x in args))):
            np.testing.assert_allclose(np.asarray(x[1, 2]), np.asarray(y))


def test_ordqz_singular_pencil():
    a, b = np.diag([0.0, 1.0]), np.diag([0.0, 0.5])
    for sort, first in (("rhp", 2), ("ouc", 2)):
        _, _, alpha, beta, _, _ = arrays(*ours.ordqz(a, b, sort=sort))
        assert alpha[0] / beta[0] == first and alpha[1] == beta[1] == 0


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_schur_of_an_exponential_of_a_sparse_matrix(dtype):
    a = np.zeros((400, 400))
    rng = np.random.default_rng(100)
    i, j = rng.integers(0, 399, 500), rng.integers(0, 399, 500)
    a[i, j] = rng.random(500)
    e = sl.expm(a).astype(dtype)
    t, z = arrays(*ours.schur(e))
    check_schur(e, t, z, 1e-12)


def test_stacks_and_shapes():
    a = random(2, 3, 4, 4) / 3 + np.eye(4)
    for name in FUNCTIONS[1:]:
        close(quietly(getattr(ours, name), a), quietly(getattr(sl, name), a), 1e-8)
    t, z = ours.schur(a)
    assert t.shape == z.shape == a.shape
    assert ours.schur(a, sort="lhp")[2].shape == (2, 3)
    for name in ("cosm", "funm", "signm", "logm"):
        with pytest.raises(ValueError):
            getattr(ours, name)(*([np.ones((2, 3))] + ([nm.sin] if name == "funm" else [])))
    empty = np.zeros((0, 0))
    for name in FUNCTIONS:
        assert quietly(getattr(ours, name), empty).shape == (0, 0)
    for f in (ours.schur, ours.qz):
        out = f(empty) if f is ours.schur else f(empty, empty)
        assert all(x.shape == (0, 0) for x in out)
    assert ours.hessenberg(empty).shape == (0, 0)
    assert ours.solve_sylvester(empty, np.eye(2), np.zeros((0, 2))).shape == (0, 2)
    assert ours.solve_continuous_lyapunov(empty, empty).shape == (0, 0)
    assert ours.solve_discrete_lyapunov(empty, empty).shape == (0, 0)
    assert ours.eigvals(empty, empty).shape == (0,)


def test_complex_qz_of_a_singular_b():
    """faer's iteration gives a wrong ``q`` here; it is made again from the other factors."""
    rng = np.random.default_rng(0)
    for n in [2, 3, 5]:
        for _ in range(100):
            a, b = (g - g.T for g in (rng.standard_normal((2, n, n)) + 0j))
            aa, bb, q, z = map(np.asarray, ours.qz(nm.asarray(a), nm.asarray(b)))
            np.testing.assert_allclose(q @ aa @ z.conj().T, a, atol=1e-12)
            np.testing.assert_allclose(q @ bb @ z.conj().T, b, atol=1e-12)
            np.testing.assert_allclose(q.conj().T @ q, np.eye(n), atol=1e-12)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_reordering_far_from_one(scale):
    a = np.random.default_rng(1).standard_normal((12, 12)) * scale
    t, z = map(np.asarray, ours.schur(nm.asarray(a), sort="lhp")[:2])
    np.testing.assert_allclose(z @ (t / scale) @ z.T, a / scale, atol=1e-12)
    aa, bb, _, _, q, z = map(np.asarray, ours.ordqz(nm.asarray(a), nm.asarray(a.T), sort="lhp"))
    np.testing.assert_allclose(q @ (aa / scale) @ z.T, a / scale, atol=1e-12)
    np.testing.assert_allclose(q @ (bb / scale) @ z.T, a.T / scale, atol=1e-12)


def test_eig_of_a_pair_far_apart_in_scale():
    a = np.random.default_rng(2).standard_normal((8, 8))
    b = np.random.default_rng(3).standard_normal((8, 8))
    alpha, beta = np.asarray(ours.eig(nm.asarray(a * 1e300), nm.asarray(b * 1e-300), homogeneous_eigvals=True)[0])
    assert np.isfinite(alpha).all() and np.isfinite(beta).all()
    def ordered(z):
        # Not ``sort_complex``: rounding decides which of a conjugate pair has the smaller real part.
        return z[np.lexsort((z.imag, z.real.round(6)))]

    np.testing.assert_allclose(ordered((alpha / 1e300) / (beta / 1e-300)), ordered(sl.eig(a, b)[0]), rtol=1e-10)


def test_schur_of_a_complex_constant_matrix():
    """The iterations meet elements of 1e-270, whose squares underflow."""
    a = np.full((25, 25), 1 + 1j)
    t, z = map(np.asarray, ours.schur(nm.asarray(a)))
    np.testing.assert_allclose(z @ t @ z.conj().T, a, atol=1e-12)


@pytest.mark.parametrize("shape", [(1, 1), (5, 5), (0, 0), (3, 6, 6), (2, 0, 3, 3), (2, 3, 0, 0)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_cdf2rdf(shape, dtype):
    x = random(*shape, dtype=np.float64)
    w, v = np.linalg.eig(x) if x.size else (np.empty(shape[:-1]), np.empty(shape))
    if np.dtype(dtype).kind == "f":
        w, v = w.real, v.real
    elif w.dtype.kind == "f":
        w = w.astype(complex)
    w, v = w.astype(dtype if np.dtype(dtype).kind == w.dtype.kind else complex), v.astype(dtype)
    for mine, theirs in zip(ours.cdf2rdf(w, v), sl.cdf2rdf(w, v), strict=True):
        close(mine, theirs, rtol=tol(dtype))


def test_cdf2rdf_errors():
    eye = np.eye(3)
    for w, v, message in [(1.0, eye, "at least 1D"), ([1.0], [1.0], "at least 2D"), ([1.0], eye[None], "exactly one"),
                          ([1.0, 2.0], eye[:2], "square"), ([1.0, 2.0], eye, "same number"),
                          ([1, 2, 1j], eye, "conjugate pairs"), ([1, np.nan, 1], eye, "infs or NaNs")]:
        with pytest.raises(ValueError, match=message):
            ours.cdf2rdf(w, v)
    # Two in the stack, but not in one matrix.
    with pytest.raises(ValueError, match="conjugate pairs"):
        ours.cdf2rdf([[1, 2, 1j], [1, 2, -1j]], np.stack([eye, eye]))
