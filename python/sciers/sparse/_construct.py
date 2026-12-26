# ruff: noqa: RUF046, SIM102  -- as in SciPy's module, which this follows
"""Functions to construct sparse matrices and arrays"""

__docformat__ = "restructuredtext en"

__all__ = [
    'block_array',
    'block_diag',
    'bmat',
    'diags',
    'diags_array',
    'expand_dims',
    'eye',
    'eye_array',
    'hstack',
    'identity',
    'kron',
    'kronsum',
    'matrix_transpose',
    'permute_dims',
    'rand',
    'random',
    'random_array',
    'spdiags',
    'swapaxes',
    'vstack',
]

import functools
import math
import numbers
import os
from warnings import warn

import numers as np

from .._rng import default_rng
from ._base import issparse, sparray, spmatrix
from ._bsr import bsr_array, bsr_matrix
from ._coo import coo_array, coo_matrix
from ._csc import csc_array, csc_matrix
from ._csr import csr_array, csr_matrix
from ._dia import dia_array, dia_matrix
from ._sparsetools import csr_hstack
from ._sputils import get_index_dtype, isintlike, isscalarlike, upcast

_NoValue = object()


def _transition_to_rng(function):
    """SciPy's handling of the argument ``rng``, formerly ``random_state``: by the new name a seed goes to
    ``default_rng``, by position or by the old name to ``RandomState``."""

    @functools.wraps(function)
    def f(*args, **kwargs):
        if "random_state" in kwargs:
            if "rng" in kwargs:
                raise TypeError(f"{function.__name__}() got multiple values for argument now known as `rng`. "
                                "Specify one of `rng` or `random_state`.")
            kwargs["rng"] = kwargs.pop("random_state")
        elif "rng" in kwargs and not hasattr(kwargs["rng"], "choice"):
            kwargs["rng"] = default_rng(kwargs["rng"])
        return function(*args, **kwargs)

    return f


def _check_random_state(seed):
    """``None``, a seed or a generator, of ``numers.random`` or of NumPy, as a generator."""
    if seed is None:
        return np.random
    if isinstance(seed, numbers.Integral):
        return np.random.RandomState(seed)
    if hasattr(seed, "choice") and hasattr(seed, "uniform"):
        return seed
    raise ValueError(f"'{seed}' cannot be used to seed a numpy.random.RandomState instance")


def _rng_integers(gen, low, high, size, dtype="int64"):
    """Integers below ``high`` from a ``Generator`` or a ``RandomState``."""
    draw = getattr(gen, "integers", None) or gen.randint
    return np.asarray(draw(low, high, size=size, dtype=np.dtype(dtype).name))


def expand_dims(A, /, *, axis=0):
    """Add trivial axes to an array."""
    if not isintlike(axis):
        raise ValueError(f"Invalid axis {axis}. Must be an integer.")
    idx = axis if axis >= 0 else axis + A.ndim + 1
    if idx < 0 or idx > A.ndim:
        raise ValueError(f"Invalid axis {axis} for N={A.ndim}. Must be in [-N-1, N].")

    newA = A.tocoo(copy=True)
    new_coord = np.zeros_like(newA.coords[0])

    newA.coords = newA.coords[:idx] + (new_coord,) + newA.coords[idx:]
    newA._shape = newA.shape[:idx] + (1,) + newA.shape[idx:]
    if A.format == "coo":
        newA.has_canonical_format = A.has_canonical_format
    return newA


def swapaxes(A, axis1, axis2):
    """Interchange two axes of an array."""
    axes = np.arange(A.ndim)
    try:
        axes[[axis1, axis2]] = axes[[axis2, axis1]]
    except IndexError as err:
        # original msg looks like: "index -4 is out of bounds for axis 0 with size 2"
        msg = str(err)
        msg = msg.removeprefix('index ').split(' axis ', 1)[0]
        # Final error is: "Invalid axis: -4 is out of bounds for ndim=2"
        raise ValueError(f"Invalid axis: {msg} ndim={A.ndim}")

    axes = tuple(axes)
    return permute_dims(A, axes=axes, copy=True)


def permute_dims(A, axes=None, copy=False):
    """Permute the axes of the sparse array `A` to the order `axes`."""
    ndim = A.ndim
    if axes is None:
        axes = tuple(range(ndim)[::-1])
    elif len(axes) != ndim:
        raise ValueError(f"Incorrect number of axes: {ndim} instead of {A.ndim}")

    # -------------This is from _sputils.validateaxis which almost does what we want
    # TODO stop _sputils.validateaxis from returning `None` when len(axes)==ndim
    if not isinstance(axes, tuple | list):
        # If not a tuple, check that the provided axes is actually
        # an integer and raise a TypeError similar to NumPy's
        if not isinstance(axes, numbers.Integral):
            raise TypeError(f'axis must be an integer/tuple of ints, not {type(axes)}')
        axes = (axes,)

    canon_axes = []
    for ax in axes:
        if not isintlike(ax):
            raise TypeError(f"axis must be an integer. (given {ax})")
        if ax < 0:
            ax += ndim
        if ax < 0 or ax >= ndim:
            raise ValueError("axis out of range for ndim")
        canon_axes.append(ax)

    if len(canon_axes) != len(set(canon_axes)):
        raise ValueError("duplicate value in axis")
    # -------------End of code from  _sputils.validateaxis
    axes = canon_axes
    if axes == list(range(ndim)):
        return A if not copy else A.copy()

    A = A.tocoo(copy=copy)
    A._shape = tuple(A.shape[idx] for idx in axes)
    A.coords = tuple(A.coords[idx] for idx in axes)
    A.has_canonical_format = False  # data usually no longer sorted
    return A


def matrix_transpose(A):
    """Return the matrix transpose of `A`."""
    return A.mT


def spdiags(data, diags, m=None, n=None, format=None):
    """Return a sparse matrix from diagonals."""
    if m is None and n is None:
        m = n = len(data[0])
    elif n is None:
        m, n = m
    return dia_matrix((data, diags), shape=(m, n)).asformat(format)


def diags_array(diagonals, /, *, offsets=0, shape=None, format=None, dtype=_NoValue):
    """Construct a sparse array from diagonals."""
    # if offsets is not a sequence, assume that there's only one diagonal
    if isscalarlike(offsets):
        # now check that there's actually only one diagonal
        if len(diagonals) == 0 or isscalarlike(diagonals[0]):
            diagonals = [np.atleast_1d(diagonals)]
        else:
            raise ValueError("Different number of diagonals and offsets.")
    else:
        diagonals = list(map(np.atleast_1d, diagonals))

    offsets = np.atleast_1d(offsets)

    # Basic check
    if len(diagonals) != len(offsets):
        raise ValueError("Different number of diagonals and offsets.")

    # Determine shape, if omitted
    if shape is None:
        m = len(diagonals[0]) + abs(int(offsets[0]))
        shape = (m, m)

    # Determine data type, if omitted
    if dtype is None:
        dtype = np.result_type(*diagonals)
    elif dtype is _NoValue:
        # This is the old deprecated behavior that uses np.common_type().
        # After the deprecation period, this elif branch can be removed,
        # and the default for the `dtype` parameter changed back to `None`.
        dtype = np.dtype(np.common_type(*diagonals))
        future_dtype = np.result_type(*diagonals)
        if (dtype != future_dtype):
            warn(
                f"Input has data type {future_dtype}, but the output has been cast "
                f"to {dtype}.  In the future, the output data type will match the "
                "input. To avoid this warning, set the `dtype` parameter to `None` "
                "to have the output dtype match the input, or set it to the "
                "desired output data type.",
                FutureWarning,
                skip_file_prefixes=(os.path.dirname(__file__),)
            )

    # Construct data array
    m, n = shape

    M = max([min(m + offset, n - offset) + max(0, offset)
             for offset in offsets])
    M = max(0, M)
    data_arr = np.zeros((len(offsets), M), dtype=dtype)

    K = min(m, n)

    for j, diagonal in enumerate(diagonals):
        offset = offsets[j]
        k = max(0, offset)
        length = min(m + offset, n - offset, K)
        if length < 0:
            raise ValueError(f"Offset {offset} (index {j}) out of bounds")
        try:
            data_arr[j, k:k+length] = diagonal[...,:length]
        except ValueError as e:
            if len(diagonal) != length and len(diagonal) != 1:
                raise ValueError(
                    f"Diagonal length (index {j}: {len(diagonal)} at"
                    f" offset {offset}) does not agree with array size ({m}, {n})."
                ) from e
            raise

    return dia_array((data_arr, offsets), shape=(m, n)).asformat(format)


def diags(diagonals, offsets=0, shape=None, format=None, dtype=_NoValue):
    """Construct a sparse matrix from diagonals."""
    A = diags_array(diagonals, offsets=offsets, shape=shape, dtype=dtype)
    return dia_matrix(A).asformat(format)


def identity(n, dtype='d', format=None):
    """Identity matrix in sparse format."""
    return eye(n, n, dtype=dtype, format=format)


def eye_array(m, n=None, *, k=0, dtype=float, format=None):
    """Sparse array of chosen shape with ones on the kth diagonal and zeros elsewhere."""
    # TODO: delete next 15 lines [combine with _eye()] once spmatrix removed
    return _eye(m, n, k, dtype, format)


def _eye(m, n, k, dtype, format, as_sparray=True):
    if as_sparray:
        csr_sparse = csr_array
        csc_sparse = csc_array
        coo_sparse = coo_array
        diags_sparse = diags_array
    else:
        csr_sparse = csr_matrix
        csc_sparse = csc_matrix
        coo_sparse = coo_matrix
        diags_sparse = diags

    if n is None:
        n = m
    m, n = int(m), int(n)

    if m == n and k == 0:
        # fast branch for special formats
        if format in ['csr', 'csc']:
            idx_dtype = get_index_dtype(maxval=n)
            indptr = np.arange(n+1, dtype=idx_dtype)
            indices = np.arange(n, dtype=idx_dtype)
            data = np.ones(n, dtype=dtype)
            cls = {'csr': csr_sparse, 'csc': csc_sparse}[format]
            return cls((data, indices, indptr), (n, n))

        elif format == 'coo':
            idx_dtype = get_index_dtype(maxval=n)
            row = np.arange(n, dtype=idx_dtype)
            col = np.arange(n, dtype=idx_dtype)
            data = np.ones(n, dtype=dtype)
            return coo_sparse((data, (row, col)), (n, n))

    data = np.ones((1, max(0, min(m + k, n))), dtype=dtype)
    return diags_sparse(data, offsets=[k], shape=(m, n), dtype=dtype).asformat(format)


def eye(m, n=None, k=0, dtype=float, format=None):
    """Sparse matrix of chosen shape with ones on the kth diagonal and zeros elsewhere."""
    return _eye(m, n, k, dtype, format, False)


def kron(A, B, format=None):
    """Sparse representation of the Kronecker product of `A` and `B`."""
    # TODO: delete this if-clause and replace _sparse with _array when spmatrix removed
    if isinstance(A, sparray) or isinstance(B, sparray):
        # convert to local variables
        bsr_sparse = bsr_array
        csr_sparse = csr_array
        coo_sparse = coo_array
    elif isinstance(A, spmatrix) or isinstance(B, spmatrix):
        bsr_sparse = bsr_matrix
        csr_sparse = csr_matrix
        coo_sparse = coo_matrix
    else:  # all dense
        msg = """`kron` is switching to the sparse array interface.

        For the case where input arrays are numpy arrays, this function is
        switching to returning a sparse array instead of sparse matrix.
        Recover the sparse matrix return value by making one input a sparse matrix.
        For example, kron(coo_matrix(A), B).
        Avoid this message for sparse array output by using kron(coo_array(A), B).
        For more information, see the spmatrix to sparray migration guide
        https://docs.scipy.org/doc/scipy/reference/sparse.migration_to_sparray.html

        This function will be changed no earlier than v1.20.
        """
        prefixes = (os.path.dirname(__file__),)
        warn(msg, category=DeprecationWarning, skip_file_prefixes=prefixes)
        # default when all input are ndarray
        bsr_sparse = bsr_matrix
        csr_sparse = csr_matrix
        coo_sparse = coo_matrix

    B = coo_sparse(B)

    # B is 2D and fairly dense, and format aligns with bsr, compute using BSR
    if (
        (format is None or format == "bsr") and
        B.ndim == 2 and 2*B.nnz >= math.prod(B.shape)
    ):
        if not hasattr(A, 'ndim') or A.ndim != 2:
            # CSR routes thru COO in constructor so can make COO to check ndim
            A = coo_sparse(A)
        if A.ndim == 2:
            A = csr_sparse(A, copy=True)
            output_shape = (A.shape[0]*B.shape[0], A.shape[1]*B.shape[1])

            if A.nnz == 0 or B.nnz == 0:
                # kronecker product is the zero matrix
                return coo_sparse(output_shape).asformat(format)

            B = B.toarray()
            data = A.data.repeat(B.size).reshape(-1, B.shape[0], B.shape[1])
            data = data * B

            return bsr_sparse((data, A.indices, A.indptr), shape=output_shape)
    else:
        A = coo_sparse(A)  # no copy needed as we use np.repeat below

    # compute using COO (convert to desired format just before return)
    if coo_sparse is coo_matrix:
        output_shape = (A.shape[0] * B.shape[0], A.shape[1] * B.shape[1])
        ndim_diff = 0
    else:
        ndim_diff = A.ndim - B.ndim
        A_shape = A.shape if ndim_diff >= 0 else (1,) * (-ndim_diff) + A.shape
        B_shape = B.shape if ndim_diff <= 0 else (1,) * ndim_diff + B.shape
        output_shape = tuple(a * b for a, b in zip(A_shape, B_shape))

    if A.nnz == 0 or B.nnz == 0:
        # kronecker product is the zero matrix
        return coo_sparse(output_shape).asformat(format)

    # expand entries of a into blocks
    data = A.data.repeat(B.nnz)
    idx_dtype = get_index_dtype(A.coords, maxval=max(output_shape))
    coords = [np.asarray(co, dtype=idx_dtype).repeat(B.nnz) for co in A.coords]
    if ndim_diff < 0:
        new_co = np.zeros_like(coords[0])
        coords = [new_co] + [new_co.copy() for _ in range(-ndim_diff - 1)] + coords

    # The last B.ndim coords need to be updated. Any previous columns in B are from
    # prepending (1,)s, so coord from A is what we need (B coord axis is all 0)
    for co, B_shape_i in zip(coords[-B.ndim:], B.shape):
        co *= B_shape_i

    # increment block indices
    coords[-B.ndim:] = [(co.reshape(-1, B.nnz) + Bco).ravel()
                        for co, Bco in zip(coords[-B.ndim:], B.coords)]
    # compute block entries
    data = (data.reshape(-1, B.nnz) * B.data).ravel()

    return coo_sparse((data, tuple(coords)), shape=output_shape).asformat(format)


def kronsum(A, B, format=None):
    """Kronecker sum of square sparse matrices `A` and `B`."""
    # TODO: delete this if-clause and replace _sparse with _array when spmatrix removed
    if isinstance(A, sparray) or isinstance(B, sparray):
        # convert to local variables
        coo_sparse = coo_array
        identity_sparse = eye_array
    elif isinstance(A, spmatrix) or isinstance(B, spmatrix):
        coo_sparse = coo_matrix
        identity_sparse = identity
    else:  # all dense
        msg = """`kronsum` is switching to the sparse array interface.

        For the case where input arrays are numpy arrays, this function is
        switching to returning a sparse array instead of sparse matrix.
        Recover the sparse matrix return value by making one input a sparse matrix.
        For example, kronsum(coo_matrix(A), B).
        Avoid this message for sparse array output by using kronsum(coo_array(A), B).
        For more information, see the spmatrix to sparray migration guide
        https://docs.scipy.org/doc/scipy/reference/sparse.migration_to_sparray.html

        This function will be changed no earlier than v1.20.
        """
        prefixes = (os.path.dirname(__file__),)
        warn(msg, category=DeprecationWarning, skip_file_prefixes=prefixes)
        # default when all input are ndarray
        coo_sparse = coo_matrix
        identity_sparse = identity

    A = coo_sparse(A)
    B = coo_sparse(B)

    if A.ndim != 2:
        raise ValueError(f"kronsum requires 2D inputs. `A` is {A.ndim}D.")
    if B.ndim != 2:
        raise ValueError(f"kronsum requires 2D inputs. `B` is {B.ndim}D.")
    if A.shape[0] != A.shape[1]:
        raise ValueError('A is not square')
    if B.shape[0] != B.shape[1]:
        raise ValueError('B is not square')

    dtype = upcast(A.dtype, B.dtype)

    I_n = identity_sparse(A.shape[0], dtype=dtype)
    I_m = identity_sparse(B.shape[0], dtype=dtype)
    L = kron(I_m, A, format='coo')
    R = kron(B, I_n, format='coo')

    return (L + R).asformat(format)


def _compressed_sparse_stack(blocks, axis, return_spmatrix):
    """Stacking fast path for CSR/CSC matrices or arrays (i) vstack for CSR, (ii) hstack for CSC."""
    other_axis = 1 if axis == 0 else 0
    data = np.concatenate([b.data for b in blocks])
    constant_dim = blocks[0]._shape_as_2d[other_axis]
    idx_dtype = get_index_dtype(arrays=[b.indptr for b in blocks],
                                maxval=max(data.size, constant_dim))
    indices = np.empty(data.size, dtype=idx_dtype)
    indptr = np.empty(sum(b._shape_as_2d[axis] for b in blocks) + 1, dtype=idx_dtype)
    last_indptr = idx_dtype(0)
    sum_dim = 0
    sum_indices = 0
    for b in blocks:
        if b._shape_as_2d[other_axis] != constant_dim:
            raise ValueError(f'incompatible dimensions for axis {other_axis}')
        indices[sum_indices:sum_indices+b.indices.size] = b.indices
        sum_indices += b.indices.size
        idxs = slice(sum_dim, sum_dim + b._shape_as_2d[axis])
        indptr[idxs] = b.indptr[:-1]
        indptr[idxs] += last_indptr
        sum_dim += b._shape_as_2d[axis]
        last_indptr += b.indptr[-1]
    indptr[-1] = last_indptr
    # TODO remove this if-structure when sparse matrices removed
    if return_spmatrix:
        if axis == 0:
            return csr_matrix((data, indices, indptr),
                              shape=(sum_dim, constant_dim))
        else:
            return csc_matrix((data, indices, indptr),
                              shape=(constant_dim, sum_dim))

    if axis == 0:
        return csr_array((data, indices, indptr),
                          shape=(sum_dim, constant_dim))
    else:
        return csc_array((data, indices, indptr),
                          shape=(constant_dim, sum_dim))


def _stack_along_minor_axis(blocks, axis):
    """Stacking fast path for CSR/CSC matrices along the minor axis (i) hstack for CSR, (ii) vstack for..."""
    n_blocks = len(blocks)
    if n_blocks == 0:
        raise ValueError('Missing block matrices')

    if n_blocks == 1:
        return blocks[0]

    # check for incompatible dimensions
    other_axis = 1 if axis == 0 else 0
    other_axis_dims = {b._shape_as_2d[other_axis] for b in blocks}
    if len(other_axis_dims) > 1:
        raise ValueError(f'Mismatching dimensions along axis {other_axis}: '
                         f'{other_axis_dims}')
    constant_dim, = other_axis_dims

    # Do the stacking
    indptr_list = [b.indptr for b in blocks]
    data_cat = np.concatenate([b.data for b in blocks])

    # Need to check if any indices/indptr, would be too large post-
    # concatenation for np.int32:
    # - The max value of indices is the output array's stacking-axis length - 1
    # - The max value in indptr is the number of non-zero entries. This is
    #   exceedingly unlikely to require int64, but is checked out of an
    #   abundance of caution.
    sum_dim = sum(b._shape_as_2d[axis] for b in blocks)
    nnz = sum(len(b.indices) for b in blocks)
    idx_dtype = get_index_dtype(indptr_list, maxval=max(sum_dim - 1, nnz))
    stack_dim_cat = np.array([b._shape_as_2d[axis] for b in blocks], dtype=idx_dtype)
    if data_cat.size > 0:
        indptr_cat = np.concatenate(indptr_list, dtype=idx_dtype)
        indices_cat = np.concatenate([b.indices for b in blocks], dtype=idx_dtype)
        indptr = np.empty(constant_dim + 1, dtype=idx_dtype)
        indices = np.empty_like(indices_cat)
        data = np.empty_like(data_cat)
        csr_hstack(n_blocks, constant_dim, stack_dim_cat,
                   indptr_cat, indices_cat, data_cat,
                   indptr, indices, data)
    else:
        indptr = np.zeros(constant_dim + 1, dtype=idx_dtype)
        indices = np.empty(0, dtype=idx_dtype)
        data = np.empty(0, dtype=data_cat.dtype)

    if axis == 0:
        return blocks[0]._csc_container((data, indices, indptr),
                          shape=(sum_dim, constant_dim))
    else:
        return blocks[0]._csr_container((data, indices, indptr),
                          shape=(constant_dim, sum_dim))


def _grid(blocks):
    """``blocks`` as rows of equal length, where SciPy makes a 2-D array of objects, which ``numers`` has not."""
    wrong = ValueError('blocks must be 2-D, and some must be sparse')
    if not isinstance(blocks, list | tuple) or not blocks:
        raise wrong
    if not all(isinstance(row, list | tuple) for row in blocks):
        raise wrong
    rows = [list(row) for row in blocks]
    if len({len(row) for row in rows}) > 1:
        raise wrong
    entries = [b for row in rows for b in row]
    # Dense arrays of one shape would have made an array of more than two dimensions.
    if entries and all(not issparse(b) and hasattr(b, 'shape') for b in entries):
        if len({b.shape for b in entries}) == 1:
            raise wrong
    return rows


def hstack(blocks, format=None, dtype=None):
    """Stack sparse matrices horizontally (column wise)."""
    blocks = list(blocks)
    if any(isinstance(b, sparray) for b in blocks):
        return _block([blocks], format, dtype)
    else:
        return _block([blocks], format, dtype, return_spmatrix=True)


def vstack(blocks, format=None, dtype=None):
    """Stack sparse arrays vertically (row wise)."""
    blocks = list(blocks)
    if any(isinstance(b, sparray) for b in blocks):
        return _block([[b] for b in blocks], format, dtype)
    else:
        return _block([[b] for b in blocks], format, dtype, return_spmatrix=True)


def bmat(blocks, format=None, dtype=None):
    """Build a sparse array or matrix from sparse sub-blocks."""
    blocks = _grid(blocks)
    if any(isinstance(b, sparray) for row in blocks for b in row):
        return _block(blocks, format, dtype)
    else:
        return _block(blocks, format, dtype, return_spmatrix=True)


def block_array(blocks, *, format=None, dtype=None):
    """Build a sparse array from sparse sub-blocks."""
    return _block(blocks, format, dtype)


def _block(blocks, format, dtype, return_spmatrix=False):
    blocks = _grid(blocks)
    M, N = len(blocks), len(blocks[0])

    # check for fast path cases
    if (format in (None, 'csr') and
        all(issparse(b) and b.format == 'csr' for row in blocks for b in row)
    ):
        if N > 1:
            # stack along columns (axis 1): must have shape (M, 1)
            blocks = [[_stack_along_minor_axis(row, 1)] for row in blocks]

        # stack along rows (axis 0):
        A = _compressed_sparse_stack([row[0] for row in blocks], 0, return_spmatrix)
        if dtype is not None:
            A = A.astype(dtype, copy=False)
        return A
    elif (format in (None, 'csc') and
          all(issparse(b) and b.format == 'csc' for row in blocks for b in row)
    ):
        if M > 1:
            # stack along rows (axis 0): must have shape (1, N)
            blocks = [[_stack_along_minor_axis([row[b] for row in blocks], 0) for b in range(N)]]

        # stack along columns (axis 1):
        A = _compressed_sparse_stack(blocks[0], 1, return_spmatrix)
        if dtype is not None:
            A = A.astype(dtype, copy=False)
        return A

    present = []  # the blocks that are not ``None``
    brow_lengths = np.zeros(M, dtype=np.int64)
    bcol_lengths = np.zeros(N, dtype=np.int64)

    # convert everything to COO format
    for i in range(M):
        for j in range(N):
            if blocks[i][j] is not None:
                A = coo_array(blocks[i][j])
                present.append((i, j, A))

                if brow_lengths[i] == 0:
                    brow_lengths[i] = A._shape_as_2d[0]
                elif brow_lengths[i] != A._shape_as_2d[0]:
                    msg = (f'blocks[{i},:] has incompatible row dimensions. '
                           f'Got blocks[{i},{j}].shape[0] == {A._shape_as_2d[0]}, '
                           f'expected {brow_lengths[i]}.')
                    raise ValueError(msg)

                if bcol_lengths[j] == 0:
                    bcol_lengths[j] = A._shape_as_2d[1]
                elif bcol_lengths[j] != A._shape_as_2d[1]:
                    msg = (f'blocks[:,{j}] has incompatible column '
                           f'dimensions. '
                           f'Got blocks[{i},{j}].shape[1] == {A._shape_as_2d[1]}, '
                           f'expected {bcol_lengths[j]}.')
                    raise ValueError(msg)

    nnz = sum(block.nnz for _, _, block in present)
    if dtype is None:
        all_dtypes = [block.dtype for _, _, block in present]
        dtype = upcast(*all_dtypes) if all_dtypes else None

    row_offsets = np.append(0, np.cumsum(brow_lengths))
    col_offsets = np.append(0, np.cumsum(bcol_lengths))

    shape = (row_offsets[-1], col_offsets[-1])

    data = np.empty(nnz, dtype=dtype)
    idx_dtype = get_index_dtype([b.coords[0] for _, _, b in present],
                                maxval=max(shape))
    row = np.empty(nnz, dtype=idx_dtype)
    col = np.empty(nnz, dtype=idx_dtype)

    nnz = 0
    for i, j, B in present:
        idx = slice(nnz, nnz + B.nnz)
        data[idx] = B.data
        np.add(B.row, row_offsets[i], out=row[idx], dtype=idx_dtype)
        np.add(B.col, col_offsets[j], out=col[idx], dtype=idx_dtype)
        nnz += B.nnz

    if return_spmatrix:
        return coo_matrix((data, (row, col)), shape=shape).asformat(format)
    return coo_array((data, (row, col)), shape=shape).asformat(format)


def block_diag(mats, format=None, dtype=None):
    """Build a block diagonal sparse matrix or array from provided matrices."""
    if any(isinstance(a, sparray) for a in mats):
        container = coo_array
    elif any(isinstance(a, spmatrix) for a in mats):
        container = coo_matrix
    else:  # all dense
        msg = """`block_diag` is switching to the sparse array interface.

        For the case where input arrays are numpy arrays, this function is
        switching to returning a sparse array instead of sparse matrix.
        Recover the sparse matrix return value by making one input a sparse matrix.
        For example, block_diag([coo_matrix(A), B]).
        Avoid this message for sparse array output using block_diag([coo_array(A), B]).
        For more information, see the spmatrix to sparray migration guide
        https://docs.scipy.org/doc/scipy/reference/sparse.migration_to_sparray.html

        This function will be changed no earlier than v1.20.
        """
        prefixes = (os.path.dirname(__file__),)
        warn(msg, category=DeprecationWarning, skip_file_prefixes=prefixes)

        # default when all input are ndarray
        container = coo_matrix

    row = []
    col = []
    data = []
    idx_arrays = []  # track idx_dtype of incoming sparse arrays
    r_idx = 0
    c_idx = 0
    for a in mats:
        if isinstance(a, (list | numbers.Number)):
            a = coo_array(np.atleast_2d(a))
        if issparse(a):
            a = a.tocoo()
            if not idx_arrays and a.coords[0].dtype == np.int64:
                idx_arrays.append(a.coords[0])
            nrows, ncols = a._shape_as_2d
            row.append(a.row + r_idx)
            col.append(a.col + c_idx)
            data.append(a.data)
        else:
            nrows, ncols = a.shape
            a_row, a_col = np.divmod(np.arange(nrows*ncols), ncols)
            row.append(a_row + r_idx)
            col.append(a_col + c_idx)
            data.append(a.ravel())
        r_idx += nrows
        c_idx += ncols
    idx_dtype = get_index_dtype(idx_arrays, maxval=max(r_idx, c_idx))
    row = np.concatenate(row, dtype=idx_dtype)
    col = np.concatenate(col, dtype=idx_dtype)
    data = np.concatenate(data)
    new_shape = (r_idx, c_idx)

    return container((data, (row, col)), shape=new_shape, dtype=dtype).asformat(format)


@_transition_to_rng
def random_array(shape, *, density=0.01, format='coo', dtype=None,
                 rng=None, data_sampler=None):
    """Return a sparse array of uniformly random numbers in [0, 1)."""
    data, ind = _random(shape, density, format, dtype, rng, data_sampler)

    # downcast, if safe, before calling coo_constructor
    idx_dtype = get_index_dtype(maxval=max(shape))
    ind = tuple(np.asarray(co, dtype=idx_dtype) for co in ind)
    return coo_array((data, ind), shape=shape).asformat(format)


def _random(shape, density=0.01, format=None, dtype=None,
            rng=None, data_sampler=None):
    if density < 0 or density > 1:
        raise ValueError("density expected to be 0 <= density <= 1")

    tot_prod = math.prod(shape)  # use `math` for when prod is >= 2**64

    # Number of non zero values
    size = int(round(density * tot_prod))

    rng = _check_random_state(rng)
    dtype = np.dtype(dtype)

    if data_sampler is None:
        if np.issubdtype(dtype, np.integer):
            def data_sampler(size):
                return _rng_integers(rng,
                                    np.iinfo(dtype).min,
                                    np.iinfo(dtype).max,
                                    size,
                                    dtype=dtype)
        elif np.issubdtype(dtype, np.complexfloating):
            def data_sampler(size):
                return (np.asarray(rng.uniform(size=size)) +
                        np.asarray(rng.uniform(size=size)) * 1j)
        else:
            data_sampler = rng.uniform

    idx_dtype = get_index_dtype(maxval=max(shape))
    # rng.choice uses int64 if first arg is an int
    if tot_prod <= np.iinfo(np.int64).max:
        raveled_ind = np.asarray(rng.choice(tot_prod, size=size, replace=False))
        ind = np.unravel_index(raveled_ind, shape=shape, order='F')
        ind = tuple(np.asarray(co, idx_dtype) for co in ind)
    else:
        # for ravel indices bigger than dtype max, use sets to remove duplicates
        ndim = len(shape)
        seen = set()
        while len(seen) < size:
            dsize = size - len(seen)
            seen.update(map(tuple, _rng_integers(rng, 0, shape, size=(dsize, ndim)).tolist()))
        ind = tuple(np.array(list(seen), dtype=idx_dtype).T)

    # size kwarg allows eg data_sampler=partial(np.random.poisson, lam=5)
    vals = np.asarray(data_sampler(size=size)).astype(dtype, copy=False)
    return vals, ind


@_transition_to_rng
def random(m, n, density=0.01, format='coo', dtype=None,
           rng=None, data_rvs=None):
    """Generate a sparse matrix of the given shape and density with randomly distributed values."""
    if n is None:
        n = m
    m, n = int(m), int(n)
    # make keyword syntax work for data_rvs e.g. data_rvs(size=7)
    if data_rvs is not None:
        def data_rvs_kw(size):
            return data_rvs(size)
    else:
        data_rvs_kw = None
    vals, ind = _random((m, n), density, format, dtype, rng, data_rvs_kw)
    return coo_matrix((vals, ind), shape=(m, n)).asformat(format)


@_transition_to_rng
def rand(m, n, density=0.01, format="coo", dtype=None, rng=None):
    """Generate a sparse matrix of the given shape and density with uniformly distributed values."""
    return random(m, n, density, format, dtype, rng)
