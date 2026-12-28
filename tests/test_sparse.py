"""``sciers.sparse`` against ``scipy.sparse``."""

import copy
import io
import operator
import pickle
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.sparse as ss
import scipy.sparse as sp

RNG = np.random.default_rng(3)


def random(*shape):
    return np.where(RNG.random(shape) < 0.4, RNG.integers(-4, 5, shape), 0).astype(float)


A, B, C = random(5, 7), random(5, 7), random(7, 3)
V = RNG.random(7)
FORMATS = ["csr", "csc", "coo", "lil", "dok", "dia", "bsr"]
KINDS = ["array", "matrix"]


def dense(x):
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x)


def same(ours, theirs):
    """Equal values, shape, type and, for sparse results, format."""
    ours_dense, theirs_dense = dense(ours), dense(theirs)
    assert ours_dense.shape == theirs_dense.shape
    assert ours_dense.dtype == theirs_dense.dtype
    np.testing.assert_allclose(ours_dense, theirs_dense)
    assert getattr(ours, "format", None) == getattr(theirs, "format", None)


def make(module, kind, fmt, *arrays):
    return [getattr(module, f"{fmt}_{kind}")(a) for a in arrays]


OPERATIONS = {
    "toarray": lambda a, b, c: a,
    "add": lambda a, b, c: a + b,
    "sub": lambda a, b, c: a - b,
    "scalar": lambda a, b, c: a * 2.5,
    "multiply": lambda a, b, c: a.multiply(b),
    "divide": lambda a, b, c: a / b,
    "matmul": lambda a, b, c: a @ c,
    "vector": lambda a, b, c: a @ V,
    "dense": lambda a, b, c: a @ C,
    "rvector": lambda a, b, c: V @ a.T,
    "add_dense": lambda a, b, c: a + B,
    "radd_dense": lambda a, b, c: B + a,
    "transpose": lambda a, b, c: a.T,
    "sum": lambda a, b, c: a.sum(),
    "sum0": lambda a, b, c: a.sum(axis=0),
    "sum1": lambda a, b, c: a.sum(axis=1),
    "mean": lambda a, b, c: a.mean(axis=0),
    "eq": lambda a, b, c: a == b,
    "ne": lambda a, b, c: a != b,
    "lt": lambda a, b, c: a < b,
    "ge": lambda a, b, c: a >= b,
    "gt0": lambda a, b, c: a > 0,
    "neg": lambda a, b, c: -a,
    "abs": lambda a, b, c: abs(a),
    "power": lambda a, b, c: a.power(2),
    "maximum": lambda a, b, c: a.maximum(b),
    "diagonal": lambda a, b, c: a.diagonal(1),
    "astype": lambda a, b, c: a.astype(np.int32),
    "reshape": lambda a, b, c: a.reshape((7, 5)),
    **{f"to{f}": lambda a, b, c, f=f: a.asformat(f) for f in FORMATS},
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("fmt", FORMATS)
def test_operations(fmt, kind):
    ours, theirs = make(ss, kind, fmt, A, B, C), make(sp, kind, fmt, A, B, C)
    for name, operation in OPERATIONS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = operation(*theirs)
            got = operation(*ours)
        try:
            same(got, want)
        except AssertionError as error:
            raise AssertionError(f"{fmt}_{kind}: {name}") from error


INDICES = [1, -1, (1, 2), slice(1, 4), (slice(1, 4), slice(None, None, 2)), (2, slice(None)), (slice(None), -2),
           (slice(None, None, -1), slice(5, 1, -2)), [0, 2, 2], ([0, 2, 2], [1, 3, 5]),
           (np.array([[0], [3]]), np.array([6, 0, 1, 1])), np.array([True, False, True, True, False]),
           (slice(None), [6, 0, 0]), (..., 3)]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("fmt", ["csr", "csc", "lil", "dok", "coo"])
def test_indexing(fmt, kind):
    if fmt == "coo" and kind == "matrix":
        pytest.skip("coo_matrix is not subscriptable")
    (a,), (b,) = make(ss, kind, fmt, A), make(sp, kind, fmt, A)
    for key in INDICES:
        try:
            want = b[key]
        except (IndexError, NotImplementedError, TypeError, ValueError) as error:
            with pytest.raises(type(error)):
                a[key]
            continue
        np.testing.assert_allclose(dense(a[key]), dense(want), err_msg=str(key))
        assert dense(a[key]).shape == dense(want).shape, key


ASSIGNMENTS = [((1, 2), 5.0), ((1, 2), 0), ((slice(1, 3), 2), 3.0), ((2, slice(None)), V),
               (([0, 1, 4], [6, 5, 0]), [1.0, 2.0, 3.0]), ((slice(None, 2), slice(None, 3)), A[3:, 4:])]


@pytest.mark.parametrize("fmt", ["csr", "csc", "lil", "dok", "coo"])
def test_assignment(fmt):
    for key, value in ASSIGNMENTS:
        (a,), (b,) = make(ss, "array", fmt, A), make(sp, "array", fmt, A)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a[key] = value
            b[key] = value
        np.testing.assert_allclose(a.toarray(), b.toarray(), err_msg=str(key))


def test_reductions():
    for fmt in ("csr", "csc", "coo"):
        (a,), (b,) = make(ss, "array", fmt, A), make(sp, "array", fmt, A)
        for name in ("max", "min", "argmax", "argmin", "nanmax", "nanmin"):
            for axis in (None, 0, 1):
                if name.startswith("nan") and axis is None:
                    continue
                np.testing.assert_allclose(dense(getattr(a, name)(axis=axis)), dense(getattr(b, name)(axis=axis)),
                                           err_msg=f"{fmt} {name} {axis}")
        for axis in (None, 0, 1):
            np.testing.assert_array_equal(dense(a.count_nonzero(axis=axis)), dense(b.count_nonzero(axis=axis)))


def test_canonical_format():
    """Duplicates are added up, and indices are sorted, when asked for."""
    data, indices, indptr = [1.0, 2.0, 3.0, 0.0], [2, 0, 2, 1], [0, 3, 4]
    a, b = ss.csr_array((data, indices, indptr), shape=(2, 3)), sp.csr_array((data, indices, indptr), shape=(2, 3))
    for x in (a, b):
        assert not x.has_canonical_format
        x.sum_duplicates()
    assert a.has_canonical_format and a.has_sorted_indices
    assert a.data.tolist() == b.data.tolist() and a.indices.tolist() == b.indices.tolist()
    a.eliminate_zeros()
    assert a.nnz == 2 and a.indptr.tolist() == [0, 2, 2]
    assert a.indices.dtype == b.indices.dtype


def constructions(m):
    a, b, c, am = m.csr_array(A), m.csr_array(B), m.csr_array(C), m.csr_matrix(A)
    square = m.csr_array(A[:5, :5])
    stack = m.coo_array(np.stack([A, B]))
    return {
        "eye": m.eye(4, 5, 1), "eye_array": m.eye_array(4, format="csr"), "identity": m.identity(3),
        "diags_array": m.diags_array([[1.0, 2], [3.0, 4, 5]], offsets=[1, 0], dtype=float),
        "diags": m.diags([1.0, -2, 1], [-1, 0, 1], shape=(4, 4), dtype=float),
        "spdiags": m.spdiags(np.arange(1.0, 9).reshape(2, 4), [0, 1], 4, 4),
        "kron": m.kron(a, c), "kron_blocks": m.kron(a, m.csr_array(np.ones((2, 2)))),
        "kronsum": m.kronsum(square, square),
        "hstack": m.hstack([a, b]), "vstack": m.vstack([a, b]), "hstack_csc": m.hstack([a.tocsc(), b.tocsc()]),
        "vstack_csc": m.vstack([a.tocsc(), b.tocsc()]), "block_array": m.block_array([[a, b], [b, None]]),
        "bmat": m.bmat([[am, None], [None, am]], format="csr"), "block_diag": m.block_diag([a, c]),
        "tril": m.tril(a, 1), "triu": m.triu(am),
        "swapaxes": m.swapaxes(a, 0, 1), "permute_dims": m.permute_dims(a.tocoo()), "mT": m.matrix_transpose(a),
        "bsr": m.bsr_array(A[:4, :6], blocksize=(2, 2)),
        "bsr_product": m.bsr_array(A[:4, :6], blocksize=(2, 2)) @ m.bsr_array(C[:6, :2], blocksize=(2, 1)),
        "bsr_sum": m.bsr_array(A[:4, :6], blocksize=(2, 3)) + m.bsr_array(B[:4, :6], blocksize=(2, 3)),
        "dia_product": m.dia_array(A) @ m.dia_array(C), "dia_sum": m.dia_array(A) + m.dia_array(B),
        "coo_nd_sum": stack.sum(axis=0), "coo_nd_product": stack @ m.coo_array(np.stack([C, C])),
        "coo_nd_dot": stack.dot(C), "coo_nd_tensordot": stack.tensordot(C, axes=1),
        "coo_nd_reshape": stack.reshape((5, 14)), "coo_1d": m.coo_array(V) @ A.T,
        "csr_1d": m.csr_array(V)[2:6], "csr_1d_product": m.csr_array(V) @ m.csr_array(C),
    }


def test_construction():
    ours, theirs = constructions(ss), constructions(sp)
    for name, got in ours.items():
        try:
            same(got, theirs[name])
        except AssertionError as error:
            raise AssertionError(name) from error
    for ours_part, theirs_part in zip(ss.find(ss.csr_array(A)), sp.find(sp.csr_array(A)), strict=True):
        np.testing.assert_array_equal(np.asarray(ours_part), theirs_part)


def test_random():
    a = ss.random_array((20, 30), density=0.2, rng=1)
    assert a.nnz == 120 and a.shape == (20, 30) and a.format == "coo"
    assert ss.random(5, 6, 0.5, random_state=3).nnz == 15
    assert ss.rand(4, 4, 0.5, rng=np.random.default_rng(0)).nnz == 8
    assert ss.random_array((3, 4), density=1, dtype=np.int32, rng=0).dtype == nm.int32


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo", "dia", "bsr"])
def test_npz_both_ways(fmt):
    for writer, reader in ((ss, ss), (ss, sp), (sp, ss)):
        for kind in KINDS:
            file = io.BytesIO()
            writer.save_npz(file, getattr(writer, f"{fmt}_{kind}")(A[:4, :6]))
            file.seek(0)
            loaded = reader.load_npz(file)
            assert loaded.format == fmt and isinstance(loaded, getattr(reader, f"{fmt}_{kind}"))
            np.testing.assert_array_equal(dense(loaded), A[:4, :6])


@pytest.mark.parametrize("fmt", FORMATS)
def test_copy_and_pickle(fmt):
    (a,) = make(ss, "array", fmt, A)
    for b in (a.copy(), copy.deepcopy(a), pickle.loads(pickle.dumps(a))):
        assert type(b) is type(a)
        np.testing.assert_array_equal(dense(b), A)


def test_errors_and_warnings():
    a, b = ss.csr_array(A), sp.csr_array(A)
    for operation in (lambda x: x + 1, lambda x: x @ x, lambda x: x + x.T, lambda x: x @ 2, len, bool,
                      lambda x: x[9], lambda x: x.sum(axis=2), lambda x: x.reshape((3, 3))):
        with pytest.raises(Exception) as theirs:
            operation(b)
        with pytest.raises(type(theirs.value)) as ours:
            operation(a)
        assert str(ours.value) == str(theirs.value)
    for operation in (lambda x: x == 0, lambda x: operator.le(x, x)):
        with pytest.warns(ss.SparseEfficiencyWarning):
            operation(a)
    with pytest.warns(ss.SparseEfficiencyWarning):
        a[tuple(np.argwhere(A == 0)[0].tolist())] = 1
    assert ss.issparse(a) and not ss.isspmatrix(a) and ss.isspmatrix(ss.csr_matrix(A))
    assert repr(ss.csr_array(A)) == repr(sp.csr_array(A))
    assert str(ss.csr_array(A)) == str(sp.csr_array(A))


def test_index_type():
    a = ss.csr_array((np.ones(1), np.array([0]), np.array([0, 1])), shape=(1, 2**31 + 1))
    assert a.indices.dtype == a.indptr.dtype == nm.int64
    assert a.nnz == 1 and a[:, :1].toarray().tolist() == [[1.0]]


def test_real_by_complex_division_keeps_the_imaginary_part():
    a = ss.csr_array(nm.asarray([[1, 0], [2, 3]]))
    b = ss.csr_array(nm.asarray([[1j, 1], [0, 3]]))
    q = np.asarray((a / b).tolist())
    assert q[0, 0] == -1j and q[1, 1] == 1 and np.isnan(q[1, 0])


@pytest.mark.parametrize("index", [np.int32, np.int64])
@pytest.mark.parametrize("dtype", ["f8", "f4", "c16", "i8", "?"])
def test_large_kernels(index, dtype):
    """The quick ways of the kernels: sorted rows, rows in any order with repeated entries, and threads."""
    def make(m, n, count):
        parts = (RNG.integers(-3, 9, count) + (1j if dtype == "c16" else 0)).astype(dtype)
        return parts, (RNG.integers(0, m, count).astype(index), RNG.integers(0, n, count).astype(index))

    m, n = 700, 900
    (d, ij), (e, kl) = make(m, n, 200_000), make(m, n, 3000)
    ours = [ss.coo_array((nm.asarray(v), tuple(map(nm.asarray, at))), shape=(m, n)) for v, at in ((d, ij), (e, kl))]
    theirs = [sp.coo_array((v, at), shape=(m, n)) for v, at in ((d, ij), (e, kl))]
    x, y = RNG.random(n), RNG.random((n, 3))
    for name in ("tocsr", "tocsc"):
        (a, b), (c, f) = ([getattr(s, name)() for s in side] for side in (ours, theirs))
        for what in (operator.add, operator.mul, operator.ne, operator.lt):
            if dtype == "c16" and what is operator.lt:
                continue
            got, want = what(a, b), what(c, f)
            assert got.dtype == want.dtype
            assert got.nnz == want.nnz
            np.testing.assert_array_equal(dense(got), dense(want))
        for v in (x, y, RNG.random((n, 15)), x.astype("f4")):
            got, want = np.asarray(a @ nm.asarray(v)), c @ v
            assert got.dtype == want.dtype
            np.testing.assert_allclose(got, want, rtol=1e-6 if want.dtype.char in "fF" else 1e-12)
        np.testing.assert_allclose(dense(b @ a.T), dense(f @ c.T), rtol=1e-6)
        for k in (-m + 1, -2, 0, 3, n - 1):
            np.testing.assert_array_equal(np.asarray(a.diagonal(k)), c.diagonal(k))
        for stack in ("hstack", "vstack"):
            for form in ("csr", "csc"):
                got = getattr(ss, stack)([a, b, a], format=form)
                np.testing.assert_array_equal(dense(got), dense(getattr(sp, stack)([c, f, c], format=form)))
    # Rows that are neither sorted nor free of repeated entries.
    at = np.array([0, 3, 5]), np.array([2, 0, 2, 1, 1])
    v = np.arange(1, 6).astype(dtype)
    a, c = ss.csr_array((nm.asarray(v), nm.asarray(at[1]), nm.asarray(at[0])), shape=(2, 3)), sp.csr_array((v, at[1], at[0]), shape=(2, 3))
    np.testing.assert_array_equal(dense(a + a), dense(c + c))
    np.testing.assert_array_equal(dense(a * a), dense(c * c))
    np.testing.assert_array_equal(np.asarray(a.diagonal()), c.diagonal())
