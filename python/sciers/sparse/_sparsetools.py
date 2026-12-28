"""The routines of SciPy's ``_sparsetools``, with their signatures, on the Rust core.

The core returns new arrays, which are copied into the arrays that the caller passes for the results. A matrix goes to
the core as ``(shape, blocksize, indptr, indices, data)``.
"""

import numers as np

from .._sciers import _sparse as _s

_ANY = 1 << 62
"""A number of columns for routines that do not need one."""


def _m(rows, cols, ptr, ind, data, block=(1, 1)):
    return (int(rows), int(cols)), block, ptr, ind, data


def _rows(ptr, ind, data):
    return _m(len(ptr) - 1, _ANY, ptr, ind, data)


def _put(parts, ptr, ind, data):
    p, j, x = parts
    ptr[...] = p
    ind[:len(j)] = j
    data.reshape(-1)[:len(x)] = x


# Compressed rows and columns


def csr_matvec(M, N, ptr, ind, data, x, y):
    y += _s.matmul_dense(_m(M, N, ptr, ind, data), x, False).reshape(y.shape)


def csc_matvec(M, N, ptr, ind, data, x, y):
    y += _s.matmul_dense(_m(N, M, ptr, ind, data), x, True).reshape(y.shape)


def csr_matvecs(M, N, n_vecs, ptr, ind, data, x, y):
    y += _s.matmul_dense(_m(M, N, ptr, ind, data), x.reshape(N, n_vecs), False).reshape(y.shape)


def csc_matvecs(M, N, n_vecs, ptr, ind, data, x, y):
    y += _s.matmul_dense(_m(N, M, ptr, ind, data), x.reshape(N, n_vecs), True).reshape(y.shape)


def _binop(name):
    def f(M, N, ap, aj, ax, bp, bj, bx, cp, cj, cx):
        _put(_s.binop(_m(M, N, ap, aj, ax), _m(M, N, bp, bj, bx), name), cp, cj, cx)

    return f


def _block_binop(name):
    def f(n_brow, n_bcol, R, C, ap, aj, ax, bp, bj, bx, cp, cj, cx):
        shape, block = (n_brow * R, n_bcol * C), (R, C)
        _put(_s.binop(_m(*shape, ap, aj, ax, block), _m(*shape, bp, bj, bx, block), name), cp, cj, cx)

    return f


_OPS = ("plus", "minus", "elmul", "eldiv", "maximum", "minimum", "ne", "lt", "gt", "le", "ge")
globals().update({f"csr_{op}_csr": _binop(op) for op in _OPS})
globals().update({f"bsr_{op}_bsr": _block_binop(op) for op in _OPS})


def csr_matmat_maxnnz(M, N, ap, aj, bp, bj):
    K = len(bp) - 1
    return _s.matmul_size(_m(M, K, ap, aj, aj), _m(K, N, bp, bj, bj))


def csr_matmat(M, N, ap, aj, ax, bp, bj, bx, cp, cj, cx):
    K = len(bp) - 1
    _put(_s.matmul(_m(M, K, ap, aj, ax), _m(K, N, bp, bj, bx), len(cj)), cp, cj, cx)


def csr_tocsc(M, N, ap, aj, ax, bp, bi, bx):
    _put(_s.transposed(_m(M, N, ap, aj, ax)), bp, bi, bx)


def csr_tobsr(M, N, R, C, ap, aj, ax, bp, bj, bx):
    _put(_s.to_blocks(_m(M, N, ap, aj, ax), (R, C)), bp, bj, bx)


def csr_count_blocks(M, N, R, C, ap, aj):
    return _s.count_blocks(_m(M, N, ap, aj, aj), (R, C))


def csr_todense(M, N, ap, aj, ax, out):
    out = out.reshape(M, N)
    out += _s.to_dense(_m(M, N, ap, aj, ax))


def csr_dense(M, N, ap, aj, ax):
    """:func:`csr_todense` into a new array."""
    return _s.to_dense(_m(M, N, ap, aj, ax))


# The same into new arrays.


def matvec(M, N, ptr, ind, data, x, transpose=False):
    return _s.matmul_dense(_m(M, N, ptr, ind, data), x, transpose)


def binop(M, N, a, b, name):
    return _s.binop(_m(M, N, *a), _m(M, N, *b), name)


def matmat_size(M, K, N, a, b):
    return _s.matmul_size(_m(M, K, *a, a[1]), _m(K, N, *b, b[1]))


def matmat(M, K, N, a, b, size):
    return _s.matmul(_m(M, K, *a), _m(K, N, *b), size)


def tocsc(M, N, ptr, ind, data):
    return _s.transposed(_m(M, N, ptr, ind, data))


def tocsr(M, N, row, col, data):
    return _s.coo_to_compressed(M, N, row, col, data)


def diagonal(k, M, N, ptr, ind, data):
    return _s.diagonal(_m(M, N, ptr, ind, data), k)


def stack_side_by_side(rows, blocks):
    """``blocks`` are ``(columns, indptr, indices, data)``."""
    return _s.hstack([_m(rows, *block) for block in blocks])


def _between(start, stop, ap, aj, ax):
    """These rows alone, as the core looks at all of what it is given."""
    ap = ap[start:stop + 1]
    first, last = int(ap[0]), int(ap[-1])
    return ap - first, aj[first:last], ax[first:last]


def get_csr_submatrix(M, N, ap, aj, ax, ir0, ir1, ic0, ic1):
    if 0 <= ir0 <= ir1 <= M:
        ap, aj, ax = _between(ir0, ir1, ap, aj, ax)
        M, ir0, ir1 = ir1 - ir0, 0, ir1 - ir0
    return _s.submatrix(_m(M, N, ap, aj, ax), ir0, ir1, ic0, ic1)


def csr_row_index(n_rows, rows, ap, aj, ax, bj, bx):
    if rows.size:
        start, stop = int(rows.min()), int(rows.max()) + 1
        if 0 <= start < stop < len(ap):
            ap, aj, ax = _between(start, stop, ap, aj, ax)
            rows = rows - start
    _, j, x = _s.select_rows(_rows(ap, aj, ax), rows)
    bj[:len(j)] = j
    bx[:len(x)] = x


def csr_row_slice(start, stop, step, ap, aj, ax, bj, bx):
    csr_row_index(None, np.arange(start, stop, step), ap, aj, ax, bj, bx)


def csr_select_columns(M, N, ap, aj, ax, cols):
    """SciPy's ``csr_column_index1`` and ``csr_column_index2`` in one."""
    return _s.select_columns(_m(M, N, ap, aj, ax), cols)


def csr_sample_values(M, N, ap, aj, ax, n_samples, bi, bj, bx):
    bx[...] = _s.sample_values(_m(M, N, ap, aj, ax), bi, bj)


def csr_sample_offsets(M, N, ap, aj, n_samples, bi, bj, out):
    found = _s.sample_offsets(_m(M, N, ap, aj, aj), bi, bj)
    if found is None:
        return 1
    out[...] = found
    return 0


def csr_diagonal(k, M, N, ap, aj, ax, y):
    y[...] = _s.diagonal(_m(M, N, ap, aj, ax), k)


def expandptr(n_rows, ap, out):
    rows = _s.expand_pointers(ap)
    out[:len(rows)] = rows


def csr_has_sorted_indices(M, ap, aj):
    return _s.has_sorted_indices(_rows(ap, aj, aj))


def csr_has_canonical_format(M, ap, aj):
    return _s.has_canonical_format(_rows(ap, aj, aj))


def csr_sort_indices(M, ap, aj, ax):
    _, j, x = _s.sort_indices(_rows(ap, aj, ax))
    aj[:len(j)] = j
    ax[:len(x)] = x


def csr_sum_duplicates(M, N, ap, aj, ax):
    _put(_s.sum_duplicates(_m(M, N, ap, aj, ax)), ap, aj, ax)


def csr_eliminate_zeros(M, N, ap, aj, ax):
    if ax.all():
        return
    _put(_s.eliminate_zeros(_m(M, N, ap, aj, ax)), ap, aj, ax)


def csr_hstack(n_blocks, n_rows, widths, ap, aj, ax, bp, bj, bx):
    blocks, start = [], 0
    for b in range(n_blocks):
        ptr = ap[b * (n_rows + 1):(b + 1) * (n_rows + 1)]
        stop = start + int(ptr[-1])
        blocks.append(_m(n_rows, widths[b], ptr, aj[start:stop], ax[start:stop]))
        start = stop
    _put(_s.hstack(blocks), bp, bj, bx)


# Block sparse rows


def bsr_matvec(n_brow, n_bcol, R, C, ap, aj, ax, x, y):
    y += _s.matmul_dense(_m(n_brow * R, n_bcol * C, ap, aj, ax, (R, C)), x, False).reshape(y.shape)


def bsr_matvecs(n_brow, n_bcol, n_vecs, R, C, ap, aj, ax, x, y):
    a = _m(n_brow * R, n_bcol * C, ap, aj, ax, (R, C))
    y += _s.matmul_dense(a, x.reshape(n_bcol * C, n_vecs), False).reshape(y.shape)


def bsr_matmat(maxnnz, n_brow, n_bcol, R, C, n, ap, aj, ax, bp, bj, bx, cp, cj, cx):
    K = len(bp) - 1
    a = _m(n_brow * R, K * n, ap, aj, ax, (R, n))
    b = _m(K * n, n_bcol * C, bp, bj, bx, (n, C))
    _put(_s.matmul(a, b, maxnnz), cp, cj, cx)


def bsr_transpose(n_brow, n_bcol, R, C, ap, aj, ax, bp, bj, bx):
    _put(_s.transposed(_m(n_brow * R, n_bcol * C, ap, aj, ax, (R, C))), bp, bj, bx)


def bsr_tocsr(n_brow, n_bcol, R, C, ap, aj, ax, bp, bj, bx):
    _put(_s.unblocked(_m(n_brow * R, n_bcol * C, ap, aj, ax, (R, C))), bp, bj, bx)


def bsr_sort_indices(n_brow, n_bcol, R, C, ap, aj, ax):
    _, j, x = _s.sort_indices(_m(n_brow * R, n_bcol * C, ap, aj, ax, (R, C)))
    aj[:len(j)] = j
    ax[:len(x)] = x


def bsr_diagonal(k, n_brow, n_bcol, R, C, ap, aj, ax, y):
    y += _s.diagonal(_m(n_brow * R, n_bcol * C, ap, aj, ax, (R, C)), k)


# Coordinates


def coo_tocsr(M, N, nnz, row, col, data, bp, bj, bx):
    _put(_s.coo_to_compressed(M, N, row, col, data), bp, bj, bx)


def coo_todense_nd(shape, coords, data, out, fortran):
    """``out`` is the flat view of the dense array in its memory order."""
    dense = _s.coo_to_dense(shape, coords, data)
    out += dense.ravel(order="F" if fortran else "C")


def coo_dense_nd(shape, coords, data):
    """:func:`coo_todense_nd` into a new array, in C order."""
    return _s.coo_to_dense(shape, coords, data)


def coo_todense(M, N, nnz, row, col, data, out, fortran):
    coo_todense_nd((M, N), (row, col), data, out, fortran)


def coo_matvec_nd(shape, coords, data, x, y):
    y += _s.coo_matmul_dense(shape, coords, data, x).ravel()


def coo_matvec(nnz, row, col, data, x, y):
    coo_matvec_nd((len(y), len(x)), (row, col), data, x, y)


def coo_matmat_dense_nd(shape, coords, data, x, y):
    y += _s.coo_matmul_dense(shape, coords, data, x).reshape(y.shape)


def coo_matmat_dense(nnz, n_vecs, row, col, data, x, y):
    if not n_vecs:
        return
    shape = (y.size // n_vecs, x.size // n_vecs)
    coo_matmat_dense_nd(shape, (row, col), data, x.reshape(shape[1], n_vecs), y)


# Diagonals


def dia_matvec(M, N, n_diags, L, offsets, data, x, y):
    y += _s.dia_matmul_dense(((M, N), offsets, data.reshape(n_diags, L)), x).reshape(y.shape)


def dia_matvecs(M, N, n_diags, L, offsets, data, n_vecs, x, y):
    a = (M, N), offsets, data.reshape(n_diags, L)
    y += _s.dia_matmul_dense(a, x.reshape(N, n_vecs)).reshape(y.shape)


def dia_matmat(M, K, n_diags, L, offsets, data, N, other_diags, other_L, other_offsets, other_data):
    a = (M, K), offsets, data.reshape(n_diags, L)
    b = (K, N), other_offsets, other_data.reshape(other_diags, other_L)
    offsets, data = _s.dia_matmul(a, b)
    return offsets, data.ravel()


def dia_tocsr(M, N, n_diags, L, offsets, data, order, csr_data, indices, indptr):
    parts = _s.dia_to_compressed(((M, N), offsets, data.reshape(n_diags, L)))
    _put(parts, indptr, indices, csr_data)
    return len(parts[1])
