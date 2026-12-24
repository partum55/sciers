"""``scipy.sparse.linalg``: linear operators, iterative solvers and functions of matrices, against SciPy."""

import pickle
import warnings

import numers
import numpy as np
import pytest
import sciers.linalg
import sciers.sparse
import sciers.sparse.linalg as ours
import scipy.sparse
import scipy.sparse.linalg as theirs

rng = np.random.default_rng(5)


def matrix(n, kind="general", dtype=float):
    """A sparse test matrix for both libraries, and its dense form."""
    A = scipy.sparse.random_array((n, n), density=0.1, rng=np.random.default_rng(n)).toarray().astype(dtype)
    if dtype is complex:
        A = A + 1j * np.random.default_rng(n + 1).random((n, n)) * (A != 0)
    if kind == "spd":
        A = A @ A.conj().T + np.eye(n)
    elif kind == "symmetric":
        A = A + A.conj().T + np.diag(np.where(np.arange(n) % 2, 4.0, -4.0))
    else:
        A = A + 4 * np.eye(n)
    return A


def both(A, form):
    """``A`` as SciPy and sciers take it."""
    if form == "dense":
        return A, numers.asarray(A)
    if form == "operator":
        mine = numers.asarray(A)
        return theirs.aslinearoperator(A), ours.LinearOperator(
            A.shape, matvec=lambda x: mine @ x, rmatvec=lambda x: mine.conj().T @ x, dtype=mine.dtype)
    return getattr(scipy.sparse, form)(A), getattr(sciers.sparse, form)(numers.asarray(A))


def solved(found, expected, rtol=1e-6):
    x, info = found[:2]
    assert info == expected[1]
    np.testing.assert_allclose(np.asarray(x), expected[0], rtol=rtol, atol=1e-10)


SOLVERS = ["cg", "cgs", "bicg", "bicgstab", "qmr", "tfqmr", "gmres", "lgmres", "gcrotmk", "minres"]
FORMS = ["dense", "csr_array", "csc_array", "coo_array", "operator"]


@pytest.mark.parametrize("name", SOLVERS)
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("dtype", [float, complex])
def test_solvers(name, form, dtype):
    kind = {"cg": "spd", "minres": "symmetric"}.get(name, "general")
    A = matrix(30, kind, dtype)
    b = A @ np.arange(1.0, 31.0)
    a, m = both(A, form)
    kwargs = {"rtol": 1e-10}
    expected = getattr(theirs, name)(a, b, **kwargs)
    found = getattr(ours, name)(m, numers.asarray(b), **kwargs)
    solved(found, expected)


@pytest.mark.parametrize("name", SOLVERS)
def test_options(name):
    """A preconditioner, a first guess, too few iterations and a callback."""
    A = matrix(40, {"cg": "spd", "minres": "spd"}.get(name, "general"))
    b = rng.random(40)
    x0 = rng.random(40)
    M = np.diag(1 / np.diag(A))
    a, m = both(A, "csr_array")
    mine = numers.asarray(M)
    precondition = {"M1": theirs.aslinearoperator(M), "M2": theirs.aslinearoperator(np.eye(40))} if name == "qmr" \
        else {"M": M}
    ours_too = {k: numers.eye(40) if k == "M2" else mine for k in precondition}
    calls = [[], []]
    extra = {"callback_type": "x"} if name == "gmres" else {}
    expected = getattr(theirs, name)(a, b, x0=x0, maxiter=2, callback=lambda x: calls[0].append(np.copy(x)),
                                     **precondition, **extra)
    found = getattr(ours, name)(m, numers.asarray(b), x0=numers.asarray(x0), maxiter=2,
                                callback=lambda x: calls[1].append(np.array(x)), **ours_too, **extra)
    solved(found, expected)
    assert len(calls[0]) == len(calls[1])
    np.testing.assert_allclose(calls[1], calls[0], rtol=1e-8)
    if name != "tfqmr":
        found = getattr(ours, name)(m, numers.asarray(b), x0="Mb", **ours_too)
        solved(found, getattr(theirs, name)(a, b, x0="Mb", **precondition), rtol=1e-4)


def test_gmres_residuals():
    A, b = matrix(25), rng.random(25)
    seen = [[], []]
    expected = theirs.gmres(A, b, rtol=1e-12, restart=5, callback=seen[0].append, callback_type="pr_norm")
    found = ours.gmres(numers.asarray(A), b, rtol=1e-12, restart=5, callback=seen[1].append, callback_type="pr_norm")
    solved(found, expected)
    np.testing.assert_allclose(seen[1], seen[0], rtol=1e-6, atol=1e-14)
    with pytest.warns(DeprecationWarning, match="callback_type"):
        assert ours.gmres(numers.asarray(A), b, maxiter=1, rtol=1e-14, callback=lambda r: None)[1] == 1


def test_recycled_vectors():
    """``outer_v`` and ``CU`` are filled, and help with the next solve."""
    A, b = matrix(60), rng.random(60)
    a, m = both(A, "csr_array")
    for name, key, kwargs in [("lgmres", "outer_v", {"inner_m": 5}), ("gcrotmk", "CU", {"m": 5}),
                              ("gcrotmk", "CU", {"m": 5, "k": 4, "truncate": "smallest"})]:
        kept = [[], []]
        for c in (1.0, 2.0):
            expected = getattr(theirs, name)(a, c * b, rtol=1e-10, **kwargs, **{key: kept[0]})
            found = getattr(ours, name)(m, numers.asarray(c * b), rtol=1e-10, **kwargs, **{key: kept[1]})
            solved(found, expected)
        assert len(kept[0]) == len(kept[1]) > 0


def test_errors():
    A = numers.eye(3)
    b = numers.ones(3)
    for name in SOLVERS:
        solver = getattr(ours, name)
        with pytest.raises(ValueError, match="incompatible"):
            solver(A, numers.ones(4))
        with pytest.raises(ValueError, match="square"):
            solver(numers.ones((3, 2)), b)
        with pytest.raises(TypeError):
            solver(A, b, b, 1e-5)
        if name != "minres":
            with pytest.raises(ValueError, match="atol"):
                solver(A, b, atol=-1)
        x, info = solver(A, numers.zeros(3))
        assert info == 0 and not x.any()

    def fail(x):
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        ours.cg(ours.LinearOperator((3, 3), fail, dtype=float), b)
    with pytest.raises(KeyError, match="mine"):
        ours.cg(matrix_of_ones := numers.eye(3) * 2, numers.arange(3.0), callback=fail)
    del matrix_of_ones


@pytest.mark.parametrize("name", ["lsqr", "lsmr"])
@pytest.mark.parametrize("shape", [(40, 20), (20, 40), (30, 30)])
@pytest.mark.parametrize("dtype", [float, complex])
def test_least_squares(name, shape, dtype):
    # Well conditioned: an ill-conditioned one amplifies the rounding, in SciPy against itself as much as here.
    A = np.random.default_rng(1).random(shape).astype(dtype) + 5 * np.eye(*shape)
    if dtype is complex:
        A += 1j * np.random.default_rng(2).random(shape)
    b = np.random.default_rng(3).random(shape[0]).astype(dtype)
    a, m = both(A, "csr_array")
    x0 = np.ones(shape[1], dtype=dtype)
    # A few steps, where the two agree to rounding.
    for kwargs in [{}, {"damp": 0.5}, {"x0": x0}]:
        steps = {"iter_lim" if name == "lsqr" else "maxiter": 4, "atol": 0, "btol": 0, "conlim": 0}
        expected = getattr(theirs, name)(a, b, **kwargs, **steps)
        mine = dict(kwargs, x0=numers.asarray(x0)) if "x0" in kwargs else kwargs
        found = getattr(ours, name)(m, numers.asarray(b), **mine, **steps)
        assert found[1:3] == expected[1:3]
        np.testing.assert_allclose(np.asarray(found[0]), expected[0], rtol=1e-8)
        np.testing.assert_allclose(found[3:8], expected[3:8], rtol=1e-8)
    # To convergence. Golub-Kahan bidiagonalization amplifies rounding, in SciPy against itself as much as here.
    for kwargs in [{}, {"damp": 0.5, "atol": 1e-10, "btol": 1e-10}, {"conlim": 2}]:
        expected = getattr(theirs, name)(a, b, **kwargs)
        found = getattr(ours, name)(m, numers.asarray(b), **kwargs)
        assert found[1] == expected[1] and abs(found[2] - expected[2]) <= 1
        np.testing.assert_allclose(np.asarray(found[0]), expected[0], rtol=1e-4, atol=1e-5)
    if name == "lsqr":
        expected = theirs.lsqr(a, b, iter_lim=4, calc_var=True)[9]
        found = ours.lsqr(m, numers.asarray(b), iter_lim=4, calc_var=True)[9]
        np.testing.assert_allclose(np.asarray(found), expected, rtol=1e-8)


@pytest.mark.parametrize("name", ["minres", "lsqr", "lsmr", "tfqmr"])
def test_show(name, capsys):
    """What is printed is what SciPy prints."""
    A, b = matrix(12, "symmetric"), np.arange(1.0, 13.0)
    getattr(theirs, name)(A, b, show=True)
    expected = capsys.readouterr().out.split()
    getattr(ours, name)(numers.asarray(A), numers.asarray(b), show=True)
    found = capsys.readouterr().out.split()
    assert len(found) == len(expected)
    for f, e in zip(found, expected):
        try:
            # Numbers near zero differ by rounding.
            np.testing.assert_allclose(float(f), float(e), rtol=1e-2, atol=1e-6)
        except ValueError:
            assert f == e


@pytest.mark.parametrize("form", FORMS)
def test_linear_operator(form):
    A, B = matrix(6), matrix(6, dtype=complex)
    (a, m), (c, n) = both(A, form), both(B, form)
    a, c = theirs.aslinearoperator(a), theirs.aslinearoperator(c)
    m, n = ours.aslinearoperator(m), ours.aslinearoperator(n)
    x, X = rng.random(6), rng.random((6, 3))
    for f in [lambda a, c: a, lambda a, c: a + c, lambda a, c: a @ c, lambda a, c: a - c, lambda a, c: 2j * a,
              lambda a, c: a / 4, lambda a, c: a ** 3, lambda a, c: c.H, lambda a, c: c.T, lambda a, c: -a]:
        theirs_op, ours_op = f(a, c), f(m, n)
        assert ours_op.shape == theirs_op.shape and ours_op.dtype == np.dtype(theirs_op.dtype).name
        for method, v in [("matvec", x), ("rmatvec", x), ("matmat", X), ("rmatmat", X)]:
            expected = getattr(theirs_op, method)(v)
            np.testing.assert_allclose(np.asarray(getattr(ours_op, method)(numers.asarray(v))), expected)
    v = numers.asarray(x)
    np.testing.assert_allclose(np.asarray(v @ m), x @ A)
    np.testing.assert_allclose(np.asarray(m @ v), A @ x)
    assert repr(ours.aslinearoperator(numers.eye(2))) == "<2x2 MatrixLinearOperator with dtype=float64>"
    with pytest.raises(ValueError, match="mismatch"):
        m @ numers.ones(5)


def test_numpy_and_pickle():
    A, b = matrix(20, "spd"), np.arange(20.0)
    solved(ours.cg(A, b, rtol=1e-10), theirs.cg(A, b, rtol=1e-10))
    op = pickle.loads(pickle.dumps(ours.aslinearoperator(numers.asarray(A)) * 2))
    np.testing.assert_allclose(np.asarray(op @ numers.asarray(b)), 2 * A @ b)


def test_subclass():
    class Doubling(ours.LinearOperator):
        def __init__(self):
            super().__init__(None, (4, 4))

        def _matvec(self, x):
            return 2 * x

        def _adjoint(self):
            return self

    x, info = ours.cg(Doubling(), numers.arange(4.0))
    assert info == 0
    np.testing.assert_allclose(x, np.arange(4.0) / 2)
    x = ours.lsqr(Doubling(), numers.arange(4.0))[0]
    np.testing.assert_allclose(x, np.arange(4.0) / 2)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("dtype", [float, complex])
def test_onenormest(form, dtype):
    A = matrix(80, dtype=dtype) - 4 * np.eye(80)
    a, m = both(A, form)
    for t in (1, 2, 4, 200):
        np.random.seed(7)
        expected = theirs.onenormest(a, t=t, compute_v=True, compute_w=True)
        numers.random.seed(7)
        found = ours.onenormest(m, t=t, compute_v=True, compute_w=True)
        for f, e in zip(found, expected):
            np.testing.assert_allclose(np.asarray(f), e)


@pytest.mark.parametrize("form", ["dense", "csr_array", "csc_array", "operator"])
@pytest.mark.parametrize("dtype", [float, complex])
def test_expm_multiply(form, dtype):
    A = matrix(30, dtype=dtype) - 4 * np.eye(30)
    for scale in (0.1, 30):
        a, m = both(scale * A, form)
        for b in (rng.random(30), rng.random((30, 3))):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                expected = theirs.expm_multiply(a, b)
                found = ours.expm_multiply(m, numers.asarray(b))
            np.testing.assert_allclose(np.asarray(found), expected, rtol=1e-8)


def test_expm_multiply_interval():
    A = 3 * (matrix(20) - 5 * np.eye(20))
    _, m = both(A, "csr_array")
    b = rng.random((20, 2))
    # Every case: fewer samples than steps, a multiple of them and not.
    for kwargs in [{"start": 0, "stop": 1, "num": 5}, {"start": 0.1, "stop": 4, "num": 301},
                   {"start": 0, "stop": 4, "num": 290},
                   {"start": 1, "stop": 2, "num": 7, "endpoint": False}, {"start": 1, "stop": -1, "num": 9}]:
        for v in (b, b[:, 0]):
            found = ours.expm_multiply(m, numers.asarray(v), **kwargs)
            times = np.linspace(kwargs["start"], kwargs["stop"], kwargs["num"],
                                endpoint=kwargs.get("endpoint", True))
            expected = np.array([scipy.linalg.expm(t * A) @ v for t in times])
            np.testing.assert_allclose(np.asarray(found), expected, rtol=1e-9, atol=1e-12)
    with pytest.raises(ValueError, match="two time points"):
        ours.expm_multiply(m, numers.asarray(b), start=0, stop=1, num=1)
    with pytest.warns(UserWarning, match="Trace of LinearOperator not available"):
        ours.expm_multiply(ours.aslinearoperator(m), numers.asarray(b))


@pytest.mark.parametrize("form", ["dense", "csr_array", "csc_array"])
@pytest.mark.parametrize("dtype", [float, complex])
def test_expm(form, dtype):
    base = matrix(30, dtype=dtype) - 4 * np.eye(30)
    for A in (1e-3 * base, 0.3 * base, base, 20 * base, np.triu(base), np.diag(np.diag(base))):
        a, m = both(A, form)
        expected = theirs.expm(a)
        found = ours.expm(m)
        if form != "dense":
            assert found.format == expected.format
            expected, found = expected.toarray(), found.toarray()
        np.testing.assert_allclose(np.asarray(found), expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("kind", ["general", "hermitian"])
@pytest.mark.parametrize("dtype", [float, complex])
def test_funm_multiply_krylov(kind, dtype):
    A = matrix(50, "spd" if kind == "hermitian" else "general", dtype)
    _, m = both(A / 4, "csr_array")
    b = rng.random(50)
    for f, t, restart in [(scipy.linalg.expm, 1.0, None), (scipy.linalg.expm, -0.5, 6), (scipy.linalg.cosm, 1.0, 10),
                          (scipy.linalg.expm, 1j, None)]:
        expected = scipy.linalg.expm(t * A / 4) @ b if f is scipy.linalg.expm else f(A / 4) @ b
        found = ours.funm_multiply_krylov(lambda H, f=f: f(np.asarray(H)), m, numers.asarray(b), assume_a=kind, t=t,
                                          rtol=1e-12, restart_every_m=restart)
        np.testing.assert_allclose(np.asarray(found), expected, rtol=1e-8)
    # An eigenvector: the space is invariant at once. SciPy gives zeros.
    found = ours.funm_multiply_krylov(sciers.linalg.expm, numers.diag(numers.arange(1.0, 4.0)),
                                      numers.asarray([0.0, 1.0, 0.0]))
    np.testing.assert_allclose(found, [0.0, np.e ** 2, 0.0])


def test_norm():
    A = matrix(12, dtype=complex) * (rng.random((12, 12)) < 0.4)
    for form in ["csr_array", "csc_array", "coo_array", "dia_array", "lil_array"]:
        a, m = both(A, form)
        for order, axis in [(None, None), ("fro", None), (1, None), (-1, None), (np.inf, None), (-np.inf, None),
                            (1, (1, 0)), (None, 0), (2, 1), (1, 0), (np.inf, 1), (-np.inf, 0), (0, 1), (3, 0)]:
            expected = theirs.norm(a, order, axis)
            np.testing.assert_allclose(np.asarray(ours.norm(m, order, axis)), expected)
    with pytest.raises(TypeError, match="sparse"):
        ours.norm(numers.eye(2))


@pytest.mark.parametrize("boundary", ["neumann", "dirichlet", "periodic"])
def test_laplacian_nd(boundary):
    for grid in [(5,), (3, 4), (2, 3, 5)]:
        a = theirs.LaplacianNd(grid, boundary_conditions=boundary)
        m = ours.LaplacianNd(grid, boundary_conditions=boundary)
        expected = a.toarray()
        np.testing.assert_array_equal(m.toarray(), expected)
        np.testing.assert_array_equal(m.tosparse().toarray(), expected)
        for count in (None, 3):
            np.testing.assert_allclose(m.eigenvalues(count), a.eigenvalues(count), atol=1e-12)
        vectors, values = np.asarray(m.eigenvectors()), np.asarray(m.eigenvalues())
        np.testing.assert_allclose(expected @ vectors, vectors * values, atol=1e-12)
        x = np.arange(m.shape[0]) + 1.0
        np.testing.assert_allclose(np.asarray(m @ numers.asarray(x)), expected @ x)


def test_matrix_power():
    A = matrix(8) * (rng.random((8, 8)) < 0.5)
    a, m = both(A, "csr_array")
    for p in range(5):
        np.testing.assert_allclose(ours.matrix_power(m, p).toarray(), theirs.matrix_power(a, p).toarray())


def test_laplacian_operator():
    G = numers.asarray(matrix(10) * (rng.random((10, 10)) < 0.5))
    x = numers.asarray(rng.random((10, 2)))  # one vector fails here as in SciPy
    for graph in (G, sciers.sparse.csr_array(G)):
        for kwargs in [{}, {"normed": True}, {"symmetrized": True}]:
            expected = sciers.sparse.csgraph.laplacian(graph, **kwargs)
            found = sciers.sparse.csgraph.laplacian(graph, form="lo", **kwargs)
            np.testing.assert_allclose(found @ x, expected @ x)


@pytest.mark.parametrize("name", ["lgmres", "gcrotmk", "gmres"])
def test_breakdown(name):
    """A nilpotent matrix, whose Krylov space leaves a rank deficient least squares problem."""
    A = np.triu(np.ones((4, 4)), 1)
    for b in np.tril(np.ones((4, 4))):
        expected = getattr(theirs, name)(A, b, maxiter=1)[0]
        found = getattr(ours, name)(numers.asarray(A), numers.asarray(b), maxiter=1)[0]
        residual, theirs_ = np.linalg.norm(A @ np.asarray(found) - b), np.linalg.norm(A @ expected - b)
        # SciPy's gmres divides by the rounding left on the diagonal, and can end further off.
        assert residual <= theirs_ + 1e-10
        if name != "gmres":
            np.testing.assert_allclose(residual, theirs_, atol=1e-10)


def test_gmres_with_nan_gives_nan():
    a = np.eye(3)
    a[0, 1] = np.nan
    x, info = ours.gmres(numers.asarray(a), numers.ones(3), maxiter=1)
    assert info != 0 and np.isnan(np.asarray(x)).all()


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_funm_multiply_krylov_keeps_single_precision(dtype):
    a = np.diag([1, 2, 3]).astype(dtype)
    y = ours.funm_multiply_krylov(sciers.linalg.expm, numers.asarray(a), numers.ones(3, dtype=dtype))
    assert y.dtype.name == dtype
    np.testing.assert_allclose(np.asarray(y), np.exp([1, 2, 3]), rtol=1e-5)
