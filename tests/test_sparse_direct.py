"""The direct solvers of ``sciers.sparse.linalg`` against ``scipy.sparse.linalg``."""

import contextlib
import warnings

import numpy as np
import pytest
import sciers.linalg as scl
import sciers.sparse as ss
import sciers.sparse.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as spl

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
ORDERS = ["NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD"]


def matrix(n, dtype=np.float64, density=0.15, seed=0, shift=None):
    """A sparse matrix that is not singular, dense."""
    rng = np.random.default_rng(seed)
    a = np.where(rng.random((n, n)) < density, rng.standard_normal((n, n)), 0)
    if np.issubdtype(dtype, np.complexfloating):
        a = a + 1j * np.where(a != 0, rng.standard_normal((n, n)), 0)
    a = a + (n if shift is None else shift) * np.eye(n)[rng.permutation(n)]
    return a.astype(dtype)


def rhs(dtype, *shape, seed=1):
    rng = np.random.default_rng(seed)
    b = rng.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        b = b + 1j * rng.standard_normal(shape)
    return b.astype(dtype)


@contextlib.contextmanager
def warnings_of():
    """The messages of the sparse warnings of a block."""
    messages = []
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        yield messages
    messages.extend((w.category.__name__, str(w.message)) for w in records
                    if w.category.__name__.startswith(("Sparse", "Matrix")))


def close(ours, theirs, rtol=None):
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert ours.shape == theirs.shape and ours.dtype == theirs.dtype
    rtol = rtol or (1e-3 if theirs.dtype.char in "fF" else 1e-9)
    np.testing.assert_allclose(ours, theirs, rtol=rtol, atol=rtol)


def check_factors(a, lu):
    """``L`` and ``U`` are what defines them: triangular, and their product is ``A`` with its rows and columns moved."""
    n = len(a)
    low, up = np.asarray(lu.L.toarray()), np.asarray(lu.U.toarray())
    perm_r, perm_c = np.asarray(lu.perm_r), np.asarray(lu.perm_c)
    assert sorted(perm_r) == sorted(perm_c) == list(range(n))
    np.testing.assert_array_equal(low, np.tril(low))
    np.testing.assert_array_equal(np.diag(low), 1)
    np.testing.assert_array_equal(up, np.triu(up))
    moved = np.zeros_like(a)
    moved[np.ix_(perm_r, perm_c)] = a
    bound = 100 * np.finfo(a.dtype).eps * max(1, (np.abs(low) @ np.abs(up)).max())
    np.testing.assert_allclose(low @ up, moved, atol=bound)
    assert lu.L.format == lu.U.format == "csc" and lu.L.dtype == lu.U.dtype == a.dtype
    assert lu.L.has_canonical_format and lu.U.has_canonical_format


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("order", ORDERS)
def test_splu(dtype, order):
    # A small shift leaves the pivoting something to do.
    a = matrix(30, dtype, shift=0.5, density=0.3)
    lu = sl.splu(ss.csc_array(a), permc_spec=order)
    assert lu.shape == (30, 30)
    check_factors(a, lu)
    assert lu.nnz >= lu.L.nnz + lu.U.nnz
    if order == "NATURAL":
        np.testing.assert_array_equal(lu.perm_c, np.arange(30))
    tol = 1e-2 if a.dtype.char in "fF" else 1e-10
    for shape in [(30,), (30, 1), (30, 4), (30, 0)]:
        b = rhs(dtype, *shape)
        for trans, m in [("N", a), ("T", a.T), ("H", a.T.conj())]:
            x = np.asarray(lu.solve(b, trans))
            assert x.shape == shape and x.dtype == a.dtype
            np.testing.assert_allclose(m @ x, b, atol=tol)


@pytest.mark.parametrize("thresh", [0.0, 0.1, 1.0])
def test_pivot_threshold(thresh):
    a = matrix(25, shift=0.3, density=0.3) + 0.01 * np.eye(25)
    lu = sl.splu(ss.csc_array(a), permc_spec="NATURAL", diag_pivot_thresh=thresh)
    check_factors(a, lu)
    theirs = spl.splu(sp.csc_array(a), permc_spec="NATURAL", diag_pivot_thresh=thresh)
    # With the columns in their order, the pivots are determined, so the factors are SciPy's.
    np.testing.assert_array_equal(lu.perm_r, theirs.perm_r)
    # A threshold of 0 takes small pivots, so the factors are large and agree to fewer digits.
    for mine, other in [(lu.L, theirs.L), (lu.U, theirs.U)]:
        np.testing.assert_allclose(mine.toarray(), other.toarray(), atol=1e-9 * abs(other).max())


def test_symmetric_structure_keeps_diagonal_pivots():
    a = matrix(30, shift=0)
    a = a + a.T + 40 * np.eye(30)
    lu = sl.splu(ss.csc_array(a))
    np.testing.assert_array_equal(lu.perm_r, lu.perm_c)


def test_ordering_keeps_factors_sparse():
    # An arrow that points the wrong way fills the factors completely unless the first column goes last.
    n = 200
    a = np.eye(n) * 10
    a[0, :] = a[:, 0] = 1
    a[0, 0] = 10
    # ``A^T A`` is full, so no order from its pattern, ``MMD_ATA``, can help.
    for order in ["MMD_AT_PLUS_A", "COLAMD"]:
        assert sl.splu(ss.csc_array(a), permc_spec=order).nnz < 5 * n, order
    assert sl.splu(ss.csc_array(a), permc_spec="NATURAL").nnz > n * n // 2


def test_grid():
    """A Laplacian, large enough for dense rows of the ordering, fill-in and pruning."""
    n = 40
    one = sp.diags_array([-1, 2.1, -1.2], offsets=[-1, 0, 1], shape=(n, n))
    a = (sp.kron(sp.eye_array(n), one) + sp.kron(one, sp.eye_array(n))).tocsc()
    ours = ss.csc_array((a.data, a.indices, a.indptr), shape=a.shape)
    b = rhs(np.float64, n * n, 3)
    theirs = spl.splu(a)
    lu = sl.splu(ours)
    check_factors(a.toarray(), lu)
    close(lu.solve(b), theirs.solve(b))
    assert lu.nnz < 1.3 * theirs.nnz


@pytest.mark.parametrize("dtype", DTYPES)
def test_spilu(dtype):
    a = matrix(60, dtype, density=0.1, shift=5)
    b = rhs(dtype, 60)
    lu = sl.spilu(ss.csc_array(a), drop_tol=0.01)
    full = sl.splu(ss.csc_array(a))
    assert lu.nnz < full.nnz
    x = np.asarray(lu.solve(b))
    assert 0 < np.abs(a @ x - b).max() < 0.1 * np.abs(b).max()
    # Nothing dropped is the complete factorization.
    check_factors(a, sl.spilu(ss.csc_array(a), drop_tol=0, fill_factor=1e9, diag_pivot_thresh=1))


@pytest.mark.parametrize("rule", ["basic", "column", "area", "basic,column", "basic,area"])
def test_spilu_fill_factor(rule):
    a = matrix(80, density=0.08, shift=8)
    nnz = np.count_nonzero(a)
    lu = sl.spilu(ss.csc_array(a), drop_tol=1e-8, fill_factor=1.5, drop_rule=rule)
    if rule == "basic":
        assert lu.nnz > 1.5 * nnz + 160
    else:
        assert lu.nnz <= 1.5 * nnz + 160
    check = np.asarray(lu.solve(a @ np.ones(80)))
    assert check.shape == (80,)


@pytest.mark.parametrize("dtype", DTYPES + [np.int8, np.int64, bool])
@pytest.mark.parametrize("fmt", ["csc", "csr"])
def test_spsolve(dtype, fmt):
    if dtype in (np.int8, np.int64, bool):
        a = (2 * np.eye(6) + np.eye(6, k=1) + np.eye(6, k=-1) + np.eye(6, k=3)).astype(dtype)
        a = a if dtype is not bool else np.eye(6, dtype=bool)[::-1]
    else:
        a = matrix(30, dtype)
    n = len(a)
    ours, theirs = getattr(ss, f"{fmt}_array")(a), getattr(sp, f"{fmt}_array")(a)
    for shape in [(n,), (n, 1), (n, 3)]:
        b = rhs(np.float32 if dtype in (np.int8, bool) else dtype, *shape)
        close(sl.spsolve(ours, b), spl.spsolve(theirs, b))
    close(sl.inv(ours).toarray(), spl.inv(theirs).toarray())


@pytest.mark.parametrize("fmt", ["csc", "csr"])
@pytest.mark.parametrize("columns", [2, 40])
def test_spsolve_sparse_b(fmt, columns):
    a = matrix(50)
    b = np.where(np.random.default_rng(2).random((50, columns)) < 0.05, 1.0, 0)
    with warnings_of() as theirs:
        expected = spl.spsolve(getattr(sp, f"{fmt}_array")(a), sp.csc_array(b))
    with warnings_of() as ours:
        x = sl.spsolve(getattr(ss, f"{fmt}_array")(a), ss.csc_array(b))
    assert ours == theirs
    assert x.format == expected.format and x.shape == expected.shape
    close(x.toarray(), expected.toarray())
    matrices = sl.spsolve(ss.csc_matrix(a), ss.csc_matrix(b))
    assert isinstance(matrices, ss.csc_matrix)


def test_warnings_and_errors():
    singular = np.diag([1.0, 0, 1])
    with pytest.warns(sl.MatrixRankWarning, match="exactly singular"):
        assert np.isnan(np.asarray(sl.spsolve(ss.csc_array(singular), np.ones(3)))).all()
    for f in [sl.splu, sl.spilu, sl.factorized]:
        with pytest.raises(RuntimeError, match="Factor is exactly singular"):
            f(ss.csc_array(singular))
        with pytest.raises(RuntimeError, match="Factor is exactly singular"):
            f(ss.csc_array((4, 4)))
        with pytest.raises(ValueError, match="can only factor square matrices"):
            f(ss.csc_array((3, 4)))
    for f in [sl.splu, sl.spilu]:
        with pytest.warns(ss.SparseEfficiencyWarning, match=f"{f.__name__} converted its input to CSC format"):
            f(ss.csr_array(np.eye(3)))
    with pytest.warns(ss.SparseEfficiencyWarning, match="spsolve requires A be CSC or CSR"):
        sl.spsolve(np.eye(3), np.ones(3))
    a = ss.csc_array(np.eye(3))
    with pytest.raises(ValueError, match="matrix must be square"):
        sl.spsolve(ss.csc_array((3, 4)), np.ones(3))
    with pytest.raises(ValueError, match="dimension mismatch"):
        sl.spsolve(a, np.ones(4))
    with pytest.raises(TypeError, match="Input must be a sparse"):
        sl.inv(np.eye(3))
    lu = sl.splu(a)
    for b in [np.ones(4), np.ones((4, 2))]:
        with pytest.raises(ValueError, match="incompatible size"):
            lu.solve(b)
    with pytest.raises(ValueError, match="too deep"):
        lu.solve(np.ones((3, 2, 2)))
    with pytest.raises(TypeError, match="Cannot cast array data"):
        lu.solve(np.ones(3) + 1j)
    with pytest.raises(ValueError, match="trans must be N, T, or H"):
        lu.solve(np.ones(3), "X")
    with pytest.raises(ValueError, match="invalid value for 'ColPerm'"):
        sl.splu(a, permc_spec="BEST")
    with pytest.raises(TypeError, match="invalid keyword argument"):
        sl.splu(a, options={"Colour": 1})
    with pytest.raises(ValueError, match="value not a boolean"):
        sl.splu(a, options={"Equil": 1})
    with pytest.raises(NotImplementedError):
        sl.spilu(a, drop_rule="dynamic")
    with pytest.raises(NotImplementedError):
        sl.spilu(a, options={"ILU_MILU": "SMILU_1"})
    with pytest.raises(NotImplementedError):
        sl.splu(a, permc_spec="MY_PERMC")
    sl.splu(a, relax=1, panel_size=2, options={"Equil": False, "IterRefine": "single", "SymmetricMode": True})
    sl.spilu(a, drop_rule=[b"basic", "area"], permc_spec="mmd_at_plus_a")
    sl.use_solver(useUmfpack=False)


def test_input_is_left_summed():
    """Duplicates add up, and ``splu`` and ``spsolve`` leave the matrix in canonical format, as SciPy does."""
    data, indices, indptr = np.array([1.0, 2.0, 3.0, 1.0]), np.array([1, 0, 0, 1]), np.array([0, 2, 4])
    a = ss.csc_array((data, indices, indptr), shape=(2, 2))
    dense = np.array([[2.0, 3.0], [1.0, 1.0]])
    close(sl.spsolve(a, np.ones(2)), np.linalg.solve(dense, np.ones(2)))
    assert a.has_canonical_format


def test_empty():
    lu = sl.splu(ss.csc_array((0, 0)))
    assert lu.shape == (0, 0) and lu.nnz == 0 and lu.L.shape == (0, 0)
    assert np.asarray(lu.solve(np.zeros(0))).shape == (0,)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("unit", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
def test_spsolve_triangular(fmt, lower, unit, dtype):
    a = matrix(20, dtype, shift=0, density=0.3)
    a = (np.tril if lower else np.triu)(a) + 4 * np.eye(20, dtype=dtype)
    ours, theirs = getattr(ss, f"{fmt}_array")(a), getattr(sp, f"{fmt}_array")(a)
    for shape in [(20,), (20, 3), (20, 0)]:
        for b in [rhs(dtype, *shape), rhs(np.float32, *shape)]:
            if shape == (20, 0):
                assert np.asarray(sl.spsolve_triangular(ours, b, lower=lower, unit_diagonal=unit)).shape == shape
                continue
            close(sl.spsolve_triangular(ours, b, lower=lower, unit_diagonal=unit),
                  spl.spsolve_triangular(theirs, b, lower=lower, unit_diagonal=unit))


def test_spsolve_triangular_errors():
    for fmt in ["csr", "csc"]:
        for lower in [True, False]:
            with pytest.raises(scl.LinAlgError, match="zero entry on diagonal"):
                sl.spsolve_triangular(getattr(ss, f"{fmt}_array")((3, 3)), np.ones(3), lower=lower)
    with pytest.warns(ss.SparseEfficiencyWarning, match="CSC or CSR matrix format is required"):
        close(sl.spsolve_triangular(np.eye(3), np.ones(3)), np.ones(3))
    a = ss.csr_array(np.eye(3))
    with pytest.raises(ValueError, match="must be a square matrix"):
        sl.spsolve_triangular(ss.csr_array((3, 4)), np.ones(3))
    with pytest.raises(ValueError, match="1 or 2 dims"):
        sl.spsolve_triangular(a, np.ones((3, 1, 1)))
    with pytest.raises(ValueError, match="size of the dimensions"):
        sl.spsolve_triangular(a, np.ones(2))


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo", "dia", "dok", "lil", "bsr"])
def test_triangles_and_bandwidth(fmt):
    a = matrix(12, shift=1)
    # SciPy's raises on a DIA matrix without diagonals.
    empty = [] if fmt == "dia" else [np.zeros((4, 4))]
    for dense in [a, np.tril(a), np.triu(a), np.diag(np.diag(a) + 1), *empty]:
        ours, theirs = getattr(ss, f"{fmt}_array")(dense), getattr(sp, f"{fmt}_array")(dense)
        with warnings_of() as expected_warnings:
            expected = spl.is_sptriangular(theirs)
        with warnings_of() as got_warnings:
            got = sl.is_sptriangular(ours)
        assert tuple(map(bool, got)) == tuple(map(bool, expected))
        assert got_warnings == expected_warnings
        if dense.any():
            with warnings_of():
                expected = spl.spbandwidth(theirs)
            with warnings_of():
                assert sl.spbandwidth(ours) == expected


def test_spilu_preconditions():
    """On a grid, the incomplete factors make an iterative solver converge in a few steps."""
    n = 30
    one = sp.diags_array([-1, 2.0, -1], offsets=[-1, 0, 1], shape=(n, n))
    a = (sp.kron(sp.eye_array(n), one) + sp.kron(one, sp.eye_array(n))).tocsc()
    b = np.ones(n * n)
    lu = sl.spilu(ss.csc_array((a.data, a.indices, a.indptr), shape=a.shape))
    assert lu.nnz < sl.splu(ss.csc_array((a.data, a.indices, a.indptr), shape=a.shape)).nnz
    preconditioner = spl.LinearOperator(a.shape, lambda v: np.asarray(lu.solve(np.asarray(v))), dtype=float)
    steps = []
    _, info = spl.bicgstab(a, b, M=preconditioner, rtol=1e-8, callback=steps.append)
    assert info == 0 and len(steps) < 15
