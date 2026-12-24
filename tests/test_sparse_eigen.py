"""``scipy.sparse.linalg``: a few eigenvalues and singular values, against SciPy."""

import warnings

import numers
import numpy as np
import pytest
import sciers.sparse
import sciers.sparse.linalg as ours
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg as theirs

N = 60
FORMS = ["dense", "csr_array", "csc_array", "operator"]


def matrix(kind, dtype=float, n=N, seed=1):
    """A test matrix with separate eigenvalues."""
    rng = np.random.default_rng(seed)
    A = np.where(rng.random((n, n)) < 0.15, rng.random((n, n)), 0.0).astype(dtype)
    if np.iscomplexobj(A):
        A = A + 1j * rng.random((n, n)) * (A != 0)
    if kind in ("symmetric", "spd"):
        A = (A + A.conj().T) / 2 + np.diag(np.linspace(-6, 8, n) if kind == "symmetric" else np.linspace(2, 12, n))
    else:
        A = A + np.diag(np.linspace(-3, 9, n))
    return A


def as_ours(A, form):
    mine = numers.asarray(A)
    if form == "dense":
        return mine
    if form == "operator":
        return ours.LinearOperator(A.shape, matvec=lambda x: mine @ x, rmatvec=lambda x: mine.conj().T @ x,
                                   matmat=lambda x: mine @ x, rmatmat=lambda x: mine.conj().T @ x, dtype=mine.dtype)
    return getattr(sciers.sparse, form)(mine)


def inverse(A, sigma, M=None):
    """``(A - sigma M)^-1``."""
    shifted = A - sigma * (np.eye(len(A)) if M is None else M)
    return numers.asarray(np.linalg.inv(shifted))


def check(A, w, v, M=None, rtol=1e-8):
    """``A v = w M v`` for unit vectors."""
    v = np.asarray(v)
    residual = A @ v - (v if M is None else M @ v) * np.asarray(w)
    assert np.abs(residual).max() < rtol * np.abs(A).max() * max(1, np.abs(w).max())


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("which", ["LM", "SM", "LA", "SA", "BE"])
def test_eigsh(form, dtype, which):
    if which == "BE" and dtype is complex:
        pytest.skip("not for complex matrices")
    A = matrix("symmetric", dtype)
    expected = theirs.eigsh(A, 5, which=which, return_eigenvectors=False)
    w, v = ours.eigsh(as_ours(A, form), 5, which=which)
    np.testing.assert_allclose(np.asarray(w), np.sort(expected), rtol=1e-9, atol=1e-9)
    check(A, w, v)
    np.testing.assert_allclose(np.asarray(v).conj().T @ np.asarray(v), np.eye(5), atol=1e-9)


@pytest.mark.parametrize("form", ["dense", "csr_array", "operator"])
@pytest.mark.parametrize("mode, sigma", [("normal", None), ("normal", 0.3), ("buckling", 0.7), ("cayley", 0.3)])
def test_eigsh_generalized_and_modes(form, mode, sigma):
    A = matrix("spd" if mode == "buckling" else "symmetric")
    M = matrix("spd", seed=2)
    kwargs = {} if sigma is None else {"sigma": sigma, "mode": mode}
    expected = theirs.eigsh(A, 4, M, return_eigenvectors=False, **kwargs)
    if form == "operator" and sigma is not None:
        kwargs["OPinv"] = inverse(A, sigma, M)
    w, v = ours.eigsh(as_ours(A, form), 4, as_ours(M, form), **kwargs)
    np.testing.assert_allclose(np.asarray(w), np.sort(expected), rtol=1e-7)
    check(A, w, v, M, rtol=1e-6)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("which", ["LM", "LR", "SR", "LI"])
def test_eigs(form, dtype, which):
    A = matrix("general", dtype)
    every = scipy.linalg.eigvals(A)
    key = {"LM": np.abs, "LR": np.real, "SR": lambda x: -x.real,
           "LI": (lambda x: x.imag) if dtype is complex else (lambda x: np.abs(x.imag))}[which]
    wanted = np.sort(key(every))[-4:]
    w, v = ours.eigs(as_ours(A, form), 4, which=which, ncv=30)
    np.testing.assert_allclose(np.sort(key(np.asarray(w))), wanted, rtol=1e-8, atol=1e-8)
    check(A, w, v, rtol=1e-7)


@pytest.mark.parametrize("form", ["dense", "csc_array", "operator"])
@pytest.mark.parametrize("dtype, sigma, part", [(float, 1.2, None), (float, 1.2 + 0.5j, "r"), (float, 1.2 + 0.5j, "i"),
                                                (complex, 1.2 + 0.5j, None)])
@pytest.mark.parametrize("general", [False, True])
def test_eigs_shift_invert(form, dtype, sigma, part, general):
    A = matrix("general", dtype)
    M = matrix("spd", seed=2) if general else None
    # SciPy's eigenvalues of a real problem with a complex shift are zero without the vectors.
    expected = theirs.eigs(A, 4, M, sigma=sigma, OPpart=part)[0]
    # GMRES, which inverts an operator for SciPy and for sciers, does not converge on these.
    OPinv = inverse(A, sigma, M) if form == "operator" else None
    w, v = ours.eigs(as_ours(A, form), 4, None if M is None else as_ours(M, form), sigma=sigma, OPpart=part,
                     OPinv=OPinv)
    for value in np.asarray(w):
        assert np.abs(expected - value).min() < 1e-6 or np.abs(expected - value.conjugate()).min() < 1e-6
    check(A, w, v, M, rtol=1e-6)


@pytest.mark.parametrize("off", [0.0, 1e-10, 1e-6])
def test_shift_next_to_an_eigenvalue(off):
    A = matrix("symmetric", n=200)
    every = scipy.linalg.eigvalsh(A)
    w, v = ours.eigsh(sciers.sparse.csc_array(numers.asarray(A)), 6, sigma=every[100] + off)
    np.testing.assert_allclose(np.asarray(w), every[np.sort(np.argsort(np.abs(every - every[100] - off))[:6])],
                               atol=1e-12)
    check(A, w, v, rtol=1e-12)


def test_shift_invert_of_an_operator_with_gmres():
    A = matrix("spd")
    w = ours.eigsh(as_ours(A, "operator"), 3, sigma=1.0, return_eigenvectors=False, tol=1e-10)
    np.testing.assert_allclose(np.sort(np.asarray(w)), np.linalg.eigvalsh(A)[:3], rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_single_precision(dtype):
    A = matrix("symmetric", np.result_type(dtype, np.float64)).astype(dtype)
    w, v = ours.eigsh(numers.asarray(A), 3)
    assert w.dtype == numers.float32 and v.dtype.name == dtype.__name__
    np.testing.assert_allclose(np.asarray(w), np.sort(theirs.eigsh(A, 3, return_eigenvectors=False)), rtol=1e-4)
    w, v = ours.eigs(numers.asarray(A), 3)
    assert w.dtype == numers.complex64 and v.dtype == numers.complex64


def test_no_convergence_holds_what_converged():
    A = matrix("symmetric", n=200)
    with pytest.raises(ours.ArpackNoConvergence, match="ARPACK error -1: No convergence") as error:
        ours.eigsh(numers.asarray(A), 8, ncv=20, maxiter=4, rng=0)
    w, v = error.value.eigenvalues, error.value.eigenvectors
    assert 0 < w.size < 8 and v.shape == (200, w.size)
    check(A, w, v)


def test_repeated_eigenvalues_and_invariant_subspaces():
    w, v = ours.eigsh(numers.eye(13), 6)
    np.testing.assert_allclose(np.asarray(w), 1)
    np.testing.assert_allclose(np.asarray(v).T @ np.asarray(v), np.eye(6), atol=1e-12)
    w, _ = ours.eigs(numers.eye(13), 6)
    np.testing.assert_allclose(np.asarray(w), 1)
    w, _ = ours.eigsh(numers.asarray(np.zeros((10, 10))), 3)
    np.testing.assert_allclose(np.asarray(w), 0)
    block = scipy.linalg.block_diag(*[np.array([[0.0, -1], [1, 0]]) * k for k in range(1, 21)])
    w, v = ours.eigs(numers.asarray(block), 3)
    np.testing.assert_allclose(np.sort(np.abs(np.asarray(w))), [19, 20, 20])
    check(block, w, v)


@pytest.mark.parametrize("function, k", [("eigs", N - 1), ("eigsh", N)])
def test_dense_fallback_and_errors(function, k):
    A = numers.asarray(matrix("symmetric"))
    f = getattr(ours, function)
    with pytest.warns(RuntimeWarning, match="Attempting to use"):
        assert f(A, k)[0].size == N
    with pytest.warns(RuntimeWarning), pytest.raises(TypeError, match="Cannot use scipy.linalg"):
        f(sciers.sparse.csr_array(A), k)
    for kwargs, message in [({"k": 0}, "greater than 0"), ({"ncv": 3}, "ncv must be"), ({"which": "XX"}, "which"),
                            ({"maxiter": 0}, "maxiter")]:
        with pytest.raises(ValueError, match=message):
            f(A, **{"k": 3, **kwargs})
    with pytest.raises(ours.ArpackError, match="Starting vector is zero"):
        f(A, 3, v0=numers.zeros(N))


@pytest.mark.parametrize("solver", ["arpack", "lobpcg", "propack"])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("shape", [(70, 50), (50, 70)])
@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("which", ["LM", "SM"])
def test_svds(solver, form, shape, dtype, which):
    rng = np.random.default_rng(3)
    A = rng.standard_normal(shape).astype(dtype)
    if dtype is complex:
        A = A + 1j * rng.standard_normal(shape)
    s = np.sort(scipy.linalg.svdvals(A))
    wanted = s[-4:] if which == "LM" else s[:4]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        u, found, vh = ours.svds(as_ours(A, form), 4, which=which, solver=solver, rng=0, maxiter=None
                                 if solver != "lobpcg" else 500)
    u, found, vh = np.asarray(u), np.asarray(found), np.asarray(vh)
    accuracy = 1e-4 if solver == "lobpcg" else 1e-8
    np.testing.assert_allclose(found, wanted, rtol=accuracy)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(4), atol=1e-8)
    np.testing.assert_allclose(vh @ vh.conj().T, np.eye(4), atol=1e-8)
    np.testing.assert_allclose(A @ vh.conj().T, u * found, atol=100 * accuracy)


def test_svds_options():
    A = numers.asarray(np.random.default_rng(4).standard_normal((30, 20)))
    s = np.sort(scipy.linalg.svdvals(np.asarray(A)))
    np.testing.assert_allclose(np.asarray(ours.svds(A, 3, return_singular_vectors=False)), s[-3:])
    u, _, vh = ours.svds(A, 3, return_singular_vectors="u")
    assert u.shape == (30, 3) and vh is None
    u, _, vh = ours.svds(A, 3, return_singular_vectors="vh", solver="propack")
    assert u is None and vh.shape == (3, 20)
    # All of them, which only propack gives.
    u, found, vh = ours.svds(A, 20, solver="propack")
    np.testing.assert_allclose(np.asarray(found), s)
    np.testing.assert_allclose(np.asarray((u * found) @ vh), np.asarray(A), atol=1e-12)
    with pytest.raises(numers.linalg.LinAlgError, match="did not converge within"):
        ours.svds(A, 1, maxiter=1, solver="propack", rng=0)
    with pytest.raises(ours.ArpackNoConvergence):
        ours.svds(A, 1, ncv=3, maxiter=1, rng=0)
    np.testing.assert_allclose(ours.norm(sciers.sparse.csr_array(A), 2), s[-1])


def test_svds_keeps_small_values_with_propack():
    rng = np.random.default_rng(6)
    U, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    V, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    s = np.geomspace(1e-10, 1, 40)
    _, found, _ = ours.svds(numers.asarray((U * s) @ V), 3, which="SM", solver="propack", maxiter=40)
    np.testing.assert_allclose(np.asarray(found), s[:3], rtol=1e-4)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("generalized", [False, True])
def test_lobpcg(form, largest, generalized):
    n = 80
    A = np.diag(np.arange(1.0, n + 1))
    B = np.diag(np.linspace(1, 2, n)) if generalized else None
    X = np.random.default_rng(7).standard_normal((n, 3))
    # An approximate inverse of A preconditions the smallest eigenvalues only.
    M = None if largest else np.diag(1 / np.arange(1.0, n + 1))
    kwargs = {"largest": largest, "maxiter": 500, "tol": 1e-7}
    expected = theirs.lobpcg(A, X, B, M, **kwargs)[0]
    w, v = ours.lobpcg(as_ours(A, form), numers.asarray(X), None if B is None else as_ours(B, form),
                       None if M is None else as_ours(M, form), **kwargs)
    np.testing.assert_allclose(np.asarray(w), expected, rtol=1e-9)
    check(A, w, v, B, rtol=1e-6)


@pytest.mark.parametrize("dtype", [float, complex])
def test_lobpcg_history_constraints_and_callables(dtype):
    A = matrix("spd", dtype, n=50)
    X = np.random.default_rng(8).standard_normal((50, 2))
    every, vectors = scipy.linalg.eigh(A)
    mine = numers.asarray(A)
    with pytest.warns(UserWarning, match="Exited"):
        w, v, lambdas, residuals = ours.lobpcg(lambda x: mine @ x, numers.asarray(X), maxiter=3,
                                               retLambdaHistory=True, retResidualNormsHistory=True)
    with pytest.warns(UserWarning, match="Exited"):
        expected = theirs.lobpcg(lambda x: A @ x, X, maxiter=3, retLambdaHistory=True, retResidualNormsHistory=True)
    assert len(lambdas) == len(expected[2]) and len(residuals) == len(expected[3])
    np.testing.assert_allclose(np.asarray(w), expected[0], rtol=1e-8)
    np.testing.assert_allclose(np.asarray(numers.stack(lambdas)), expected[2], rtol=1e-6)
    w, v = ours.lobpcg(mine, numers.asarray(X), Y=numers.asarray(vectors[:, :2]), largest=False, maxiter=300, tol=1e-7)
    np.testing.assert_allclose(np.asarray(w), every[2:4], rtol=1e-9)
    np.testing.assert_allclose(vectors[:, :2].conj().T @ np.asarray(v), 0, atol=1e-6)


def test_lobpcg_of_a_small_problem():
    A = matrix("spd", n=8)
    with pytest.warns(UserWarning, match="The problem size"):
        w, v = ours.lobpcg(numers.asarray(A), numers.asarray(np.eye(8, 3)))
    np.testing.assert_allclose(np.asarray(w), scipy.linalg.eigvalsh(A)[::-1][:3])
    check(A, w, v)


@pytest.mark.parametrize("which", ["LI", "SI"])
def test_eigs_by_imaginary_part_of_a_real_spectrum(which):
    """All values tie, and ARPACK gives some of them."""
    a = np.diag(np.arange(80.0) - 40)
    w, v = ours.eigs(numers.asarray(a), k=4, which=which)
    w, v = np.asarray(w), np.asarray(v)
    np.testing.assert_allclose(a @ v, v * w, atol=1e-8)


@pytest.mark.parametrize("name", ["eigsh", "eigs"])
@pytest.mark.parametrize("sparse", [False, True])
def test_shift_on_a_repeated_eigenvalue(name, sparse):
    """The matrix is singular but for rounding: without moving the shift, wrong pairs seemed to converge."""
    q = np.linalg.qr(np.random.default_rng(2).standard_normal((40, 40)))[0]
    d = np.arange(40) % 21 * 1.0
    a = (q * d) @ q.T
    a = (a + a.T) / 2
    A = sciers.sparse.csr_array(numers.asarray(a)) if sparse else numers.asarray(a)
    w, v = getattr(ours, name)(A, k=6, sigma=10.0)
    w, v = np.asarray(w), np.asarray(v)
    np.testing.assert_allclose(a @ v, v * w, atol=1e-6)
    np.testing.assert_allclose(np.sort(np.abs(w - 10)), [0, 0, 1, 1, 1, 1], atol=1e-6)


@pytest.mark.parametrize("dtype", [float, "float32"])
def test_smallest_of_a_singular_laplacian(dtype):
    # A path with weights that round: the constant vector has eigenvalue 0, and the factors have no pivot of exactly 0.
    n = 30
    a = np.zeros((n, n), dtype)
    for i, weight in enumerate((np.random.default_rng(3).random(n - 1) + 0.5).astype(dtype)):
        a[i:i + 2, i:i + 2] += weight * np.array([[1, -1], [-1, 1]], dtype)
    w, v = ours.eigsh(sciers.sparse.csr_array(numers.asarray(a)), k=4, sigma=0)
    w, v = np.asarray(w), np.asarray(v)
    np.testing.assert_allclose(np.sort(w), np.linalg.eigvalsh(a.astype(float))[:4], atol=1e-5)
    np.testing.assert_allclose(a @ v, v * w, atol=1e-4)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_shift_on_an_eigenvalue_in_single_precision(dtype):
    a = np.diag(np.arange(12) % 7 * 1.0).astype(dtype)
    w, v = ours.eigsh(numers.asarray(a), k=4, sigma=2.0)
    assert (w.dtype.name, v.dtype.name) == ("float32", dtype)
    np.testing.assert_allclose(a @ np.asarray(v), np.asarray(v) * np.asarray(w), atol=1e-4)
