"""Sparse input and output of modules other than ``sciers.sparse``, against SciPy's."""

import numers as nm
import numpy as np
import pytest
import sciers.integrate as si
import sciers.linalg as sl
import sciers.optimize as so
import sciers.sparse as ss
import sciers.spatial as st
import scipy.integrate as pi
import scipy.linalg as pl
import scipy.optimize as po
import scipy.sparse as ps
import scipy.spatial as pt

N = 40


# The heat equation on a line, with a term that makes it nonlinear: a Jacobian of three diagonals.
def fun(t, y):
    xp = nm if isinstance(y, nm.Array) else np
    left = xp.concatenate((0 * y[:1], y[:-1]))
    right = xp.concatenate((y[1:], 0 * y[:1]))
    return 100 * (left - 2 * y + right) - y**3 + 1


def jac(t, y):
    y = np.asarray(y)
    off = np.full(N - 1, 100.0, dtype=y.dtype)
    return np.diag(-200 - 3 * y**2) + np.diag(off, 1) + np.diag(off, -1)


PATTERN = np.abs(np.subtract.outer(np.arange(N), np.arange(N))) <= 1
CONSTANT = jac(0, np.zeros(N))
Y0 = np.linspace(0, 1, N)


def options(kind, sparse):
    """What to give each library; ``sparse`` is its ``scipy.sparse``."""
    matrix = nm.asarray if sparse is ss else np.asarray
    return {
        "jac_sparsity": {"jac_sparsity": sparse.csr_array(matrix(PATTERN))},
        "dense jac_sparsity": {"jac_sparsity": matrix(PATTERN)},
        "function": {"jac": lambda t, y: sparse.csc_array(matrix(jac(t, y)))},
        "spmatrix function": {"jac": lambda t, y: sparse.coo_matrix(matrix(jac(t, y)))},
        "constant": {"jac": sparse.csr_array(matrix(CONSTANT))},
    }[kind]


KINDS = ["jac_sparsity", "dense jac_sparsity", "function", "spmatrix function", "constant"]


@pytest.mark.parametrize("method", ["BDF", "Radau"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("vectorized", [False, True])
def test_sparse_jacobian(method, kind, vectorized):
    def columns(t, y):
        return fun(t, y) if y.ndim == 1 else (nm if isinstance(y, nm.Array) else np).stack(
            [fun(t, y[:, j]) for j in range(y.shape[1])], axis=1)

    kwargs = {"method": method, "vectorized": vectorized, "rtol": 1e-7, "atol": 1e-9}
    ours = si.solve_ivp(columns, (0, 0.5), nm.asarray(Y0), **kwargs, **options(kind, ss))
    theirs = pi.solve_ivp(columns, (0, 0.5), Y0, **kwargs, **options(kind, ps))
    assert ours.success and theirs.success
    np.testing.assert_allclose(np.asarray(ours.y[:, -1]), theirs.y[:, -1], rtol=1e-6, atol=1e-8)
    assert ours.njev == theirs.njev
    assert abs(len(ours.t) - len(theirs.t)) <= 2
    assert abs(ours.nlu - theirs.nlu) <= 4


@pytest.mark.parametrize("method", ["BDF", "Radau"])
def test_sparse_is_dense(method):
    # The differences that are taken at once are exactly those taken one by one.
    dense = si.solve_ivp(fun, (0, 0.5), nm.asarray(Y0), method=method)
    sparse = si.solve_ivp(fun, (0, 0.5), nm.asarray(Y0), method=method, jac_sparsity=nm.asarray(PATTERN))
    assert (sparse.nfev, sparse.njev, sparse.nlu, len(sparse.t)) == (dense.nfev, dense.njev, dense.nlu, len(dense.t))
    np.testing.assert_allclose(np.asarray(sparse.y), np.asarray(dense.y), rtol=1e-10)


def test_complex_sparse_jacobian():
    a = (1j - 3) * np.eye(5) + np.eye(5, k=1)
    y0 = nm.asarray(np.arange(5) + 1j)

    def f(t, y):
        return nm.asarray(a) @ y

    for kwargs in ({"jac": ss.csr_array(nm.asarray(a))}, {"jac_sparsity": nm.asarray(a != 0)},
                   {"jac": lambda t, y: ss.csc_array(nm.asarray(a))}):
        r = si.solve_ivp(f, (0, 1), y0, method="BDF", rtol=1e-8, atol=1e-10, **kwargs)
        np.testing.assert_allclose(np.asarray(r.y[:, -1]), pl.expm(a) @ np.asarray(y0), rtol=1e-6)


def test_solver_class_and_arguments():
    solver = si.BDF(fun, 0, nm.asarray(Y0), 0.1, jac_sparsity=nm.asarray(PATTERN))
    while solver.status == "running":
        solver.step()
    assert solver.status == "finished" and solver.njev >= 1 and solver.nlu >= 1
    assert solver.dense_output()(0.1).shape == (N,)
    r = si.solve_ivp(lambda t, y, a: a * y, (0, 1), [1.0, 2.0], method="Radau", args=(-2,),
                     jac=lambda t, y, a: ss.eye_array(2) * a)
    np.testing.assert_allclose(np.asarray(r.y[:, -1]), np.exp(-2) * np.array([1, 2]), rtol=1e-3)


def test_sparse_jacobian_errors():
    y0 = [1.0, 2.0]

    def f(t, y):
        return -y

    with pytest.raises(ValueError, match="expected to have shape"):
        si.solve_ivp(f, (0, 1), y0, method="BDF", jac=ss.eye_array(3))
    with pytest.raises(ValueError, match="expected to have shape"):
        si.solve_ivp(f, (0, 1), y0, method="BDF", jac=lambda t, y: ss.eye_array(3))
    with pytest.raises(ValueError, match="expected to have shape"):
        si.solve_ivp(f, (0, 1), y0, method="Radau", jac_sparsity=ss.eye_array(3))

    def broken(t, y):
        if t:
            raise KeyError("in jac")
        return ss.eye_array(2) * 0  # so wrong that another one is asked for

    with pytest.raises(KeyError, match="in jac"):
        si.solve_ivp(lambda t, y: -1000 * y, (0, 10), y0, method="BDF", jac=broken)
    with pytest.warns(UserWarning, match="`jac_sparsity`"):
        si.solve_ivp(f, (0, 1), y0, jac_sparsity=ss.eye_array(2))


@pytest.mark.parametrize("kind", ["dok_matrix", "dok_array", "coo_matrix", "coo_array"])
def test_sparse_distance_matrix(kind):
    rng = np.random.default_rng(3)
    a, b = rng.random((30, 2)), rng.random((20, 2))
    a[0] = b[0]  # a distance of 0 is stored
    ours = st.KDTree(nm.asarray(a)).sparse_distance_matrix(st.KDTree(nm.asarray(b)), 0.3, output_type=kind)
    theirs = pt.KDTree(a).sparse_distance_matrix(pt.KDTree(b), 0.3, output_type=kind)
    assert (type(ours).__name__, ours.shape, ours.nnz) == (type(theirs).__name__, theirs.shape, theirs.nnz)
    x, y = ours.tocoo(), theirs.tocoo()
    assert x.row.dtype == y.row.dtype
    entries = sorted(zip(x.row.tolist(), x.col.tolist(), x.data.tolist()))
    np.testing.assert_allclose(entries, sorted(zip(y.row.tolist(), y.col.tolist(), y.data.tolist())))


def test_sparse_distance_matrix_default():
    tree = st.cKDTree([[0.0], [1.0]])
    assert type(tree.sparse_distance_matrix(tree, 2)).__name__ == "dok_matrix"
    with pytest.raises(ValueError, match="Invalid output type"):
        tree.sparse_distance_matrix(tree, 2, output_type="csr_matrix")


A = np.array([[1.0, 1, 0], [0, 1, 1]])


def test_sparse_linear_constraint():
    ours = so.LinearConstraint(ss.csr_array(nm.asarray(A)), 1, [2, 3])
    theirs = po.LinearConstraint(ps.csr_array(A), 1, [2, 3])
    assert ss.issparse(ours.A)
    for a, b in zip(ours.residual(nm.ones(3)), theirs.residual(np.ones(3))):
        np.testing.assert_allclose(np.asarray(a), b)

    def square(x):
        return ((x - 3) ** 2).sum()

    dense = so.minimize(square, nm.zeros(3), method="SLSQP", constraints=so.LinearConstraint(nm.asarray(A), 1, [2, 3]))
    sparse = so.minimize(square, nm.zeros(3), method="SLSQP", constraints=ours)
    np.testing.assert_allclose(np.asarray(sparse.x), np.asarray(dense.x))
    with pytest.raises(ValueError, match="dense"):
        so.LinearConstraint(nm.asarray(A), ss.csr_array(nm.ones((1, 2))))
    with pytest.raises(ValueError, match="keep_feasible"):
        so.LinearConstraint(nm.asarray(A), 0, 1, ss.csr_array(nm.ones((1, 2))))


def test_sparse_jacobian_of_a_constraint():
    r = so.minimize(lambda x: ((x - 3) ** 2).sum(), nm.zeros(3), method="SLSQP", constraints=so.NonlinearConstraint(
        lambda x: nm.asarray(A) @ x, -np.inf, 2, jac=lambda x: ss.csr_array(nm.asarray(A))))
    assert r.success
    np.testing.assert_allclose(np.asarray(r.x), [5 / 3, 1 / 3, 5 / 3], atol=1e-6)


@pytest.mark.parametrize("kind", ["csc_array", "csr_array", "coo_array", "csr_matrix", "lil_array", "dok_matrix"])
def test_sketch_of_a_sparse_matrix(kind):
    a = ps.random_array((50, 6), density=0.2, rng=np.random.default_rng(5)).toarray()
    ours = sl.clarkson_woodruff_transform(getattr(ss, kind)(nm.asarray(a)), 10, rng=7)
    theirs = pl.clarkson_woodruff_transform(getattr(ps, kind)(a), 10, rng=7)
    assert (type(ours).__name__, ours.format, ours.shape, ours.dtype.name) == (
        type(theirs).__name__, theirs.format, theirs.shape, theirs.dtype.name)
    np.testing.assert_allclose(np.asarray(ours.toarray()), theirs.toarray())
    np.testing.assert_allclose(np.asarray(ours.toarray()), np.asarray(sl.clarkson_woodruff_transform(a, 10, rng=7)))


def test_sketch_of_a_sparse_stack():
    with pytest.raises(NotImplementedError, match="Batch"):
        sl.clarkson_woodruff_transform(ss.coo_array(nm.ones((2, 3, 4))), 2)
