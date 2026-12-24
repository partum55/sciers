"""Special matrices, structured solvers and eigenproblems, more factorizations and their updates.

Functions of one matrix or vector take stacks of them too, and broadcast the leading axes, where SciPy's do.
"""

import collections.abc as _abc
import functools as _functools
import math as _math
import warnings as _warnings

import numers as _nm

from .._sciers import _linalg
from .._sciers import _structured as _rs

__all__ = ["bandwidth", "block_diag", "cho_solve_banded", "cholesky_banded", "circulant", "clarkson_woodruff_transform",
           "companion", "convolution_matrix", "cossin", "dft", "diagsvd", "eig_banded", "eigh_tridiagonal",
           "eigvals_banded", "eigvalsh_tridiagonal", "fiedler", "fiedler_companion", "hadamard", "hankel", "helmert",
           "hilbert", "invhilbert", "invpascal", "ishermitian", "issymmetric", "khatri_rao", "ldl", "leslie",
           "matmul_toeplitz", "matrix_balance", "orthogonal_procrustes", "pascal", "polar", "qr_delete", "qr_insert",
           "qr_multiply", "qr_update", "rq", "solve_circulant", "solve_toeplitz", "solveh_banded", "subspace_angles",
           "toeplitz"]


class ComplexWarning(RuntimeWarning):
    """An imaginary part is ignored."""


def _stacked(results, batch):
    """The results of a function for each index of a batch, in an array for each of its outputs.

    As in SciPy, an output that is a tuple becomes one array.
    """
    if isinstance(results[0], tuple):
        return tuple(_stack(r, batch) for r in zip(*results))
    return _stack(results, batch)


def _stack(results, batch):
    out = _nm.stack([_nm.asarray(r) for r in results])
    return out.reshape(batch + out.shape[1:])


def _over_batch(*specs):
    """Calls a function of vectors or matrices for each of a stack of them, as SciPy does.

    ``specs`` names the first arguments and their number of axes; ``'1|2'`` is a vector, or a matrix or a stack of them.
    """
    names = [name for name, _ in specs]

    def decorator(f):
        @_functools.wraps(f)
        def wrapper(*args, **kwargs):
            args = list(args)
            arrays, rest = args[:len(names)], args[len(names):]
            for i, name in enumerate(names):
                if name in kwargs:
                    if i < len(args):
                        raise ValueError(f"{f.__name__}() got multiple values for argument `{name}`.")
                    arrays.append(kwargs.pop(name))
            batches, cores = [], []
            for i, (array, (_, ndim)) in enumerate(zip(arrays, specs)):
                array = None if array is None else _nm.asarray(array)
                if ndim == "1|2":
                    ndim = 2 if array.ndim >= 2 else 1
                shape = () if array is None else array.shape
                arrays[i] = array
                batches.append(shape[:-ndim] if ndim else shape)
                cores.append(shape[-ndim:] if ndim else ())
            if not any(batches):
                return f(*arrays, *rest, **kwargs)
            batch = _nm.broadcast_shapes(*batches)
            if _math.prod(batch) == 0:
                raise ValueError(f"`{f.__name__}` does not support zero-size batches.")
            arrays = [None if a is None else _nm.broadcast_to(a, batch + core) for a, core in zip(arrays, cores)]
            results = [f(*(None if a is None else a[index] for a in arrays), *rest, **kwargs)
                       for index in _nm.ndindex(*batch)]
            return _stacked(results, batch)

        return wrapper

    return decorator


def _finite(*arrays):
    for a in arrays:
        _linalg.check_finite(a)


def _atleast_1d(a):
    a = _nm.asarray(a)
    return a.reshape(1) if a.ndim == 0 else a


# -- special matrices -------------------------------------------------------------------------------------------------

def toeplitz(c, r=None):
    """The matrix with constant diagonals, the first column ``c`` and the first row ``r``, by default ``c.conj()``."""
    c = _atleast_1d(c)
    r = c.conj() if r is None else _atleast_1d(r)
    return _toeplitz(c, r)


@_over_batch(("c", 1), ("r", 1))
def _toeplitz(c, r):
    return _rs.toeplitz(c, r)


def circulant(c):
    """The matrix whose columns are ``c``, rotated down by one more each."""
    c = _atleast_1d(c)
    if c.ndim > 1 and not c.size:
        return _nm.zeros((*c.shape, c.shape[-1]), dtype=c.dtype)
    return _circulant(c)


@_over_batch(("c", 1))
def _circulant(c):
    return _rs.circulant(c)


def hankel(c, r=None):
    """The matrix with constant anti-diagonals, the first column ``c`` and the last row ``r``, by default zeros."""
    c = _nm.asarray(c)
    r = _nm.zeros_like(c) if r is None else _nm.asarray(r)
    if c.ndim > 1 or r.ndim > 1:
        _warnings.warn("Beginning in SciPy 1.19, multidimensional input will be treated as a batch, not `ravel`ed. "
                       "To preserve the existing behavior and silence this warning, `ravel` arguments before passing "
                       "them to `hankel`.", FutureWarning, stacklevel=2)
        c, r = c.ravel(), r.ravel()
    return _rs.hankel(c, r)


def hadamard(n, dtype=int):
    """Sylvester's Hadamard matrix of order ``n``, a power of 2."""
    if n < 1 or 2 ** int(_math.log2(n)) != n:
        raise ValueError("n must be a positive integer, and n must be a power of 2")
    return _rs.hadamard(int(n)).astype(dtype)


def leslie(f, s):
    """The Leslie matrix with the fecundities ``f`` in the first row and the survival ratios ``s`` below the diagonal."""
    return _leslie(_atleast_1d(f), _atleast_1d(s))


@_over_batch(("f", 1), ("s", 1))
def _leslie(f, s):
    return _rs.leslie(f, s)


def block_diag(*arrs):
    """The arrays along the diagonal of a matrix that is zero elsewhere."""
    return _rs.block_diag([_nm.asarray(a) for a in arrs or ([],)])


def companion(a):
    """The companion matrix of the polynomial with the coefficients ``a``, highest first."""
    a = _atleast_1d(a)
    n = a.shape[-1]
    if n < 2:
        raise ValueError("The length of `a` along the last axis must be at least 2.")
    if a.ndim > 1 and not a.size:
        return _nm.zeros((*a.shape[:-1], n - 1, n - 1), dtype=(1.0 * a).dtype)
    return _companion(a)


@_over_batch(("a", 1))
def _companion(a):
    return _rs.companion(a)


def helmert(n, full=False):
    """The Helmert matrix of order ``n``, without its first row unless ``full``."""
    if n < 1:
        raise IndexError("index 0 is out of bounds for axis 0 with size 0")
    return _rs.helmert(n, bool(full))


def hilbert(n):
    """The Hilbert matrix, ``1 / (1 + i + j)``."""
    return _rs.hilbert(max(n, 0))


def invhilbert(n, exact=False):
    """The inverse of ``hilbert(n)``, in ``int64`` if ``exact``, which is implemented up to order 14."""
    return _rs.invhilbert(n, bool(exact))


def pascal(n, kind="symmetric", exact=True):
    """The Pascal matrix of binomial coefficients; ``kind`` is ``'symmetric'``, ``'lower'`` or ``'upper'``."""
    if kind not in ("symmetric", "lower", "upper"):
        raise ValueError("kind must be 'symmetric', 'lower', or 'upper'")
    return _rs.pascal(n, kind, bool(exact))


def invpascal(n, kind="symmetric", exact=True):
    """The inverse of ``pascal(n, kind)``."""
    if kind not in ("symmetric", "lower", "upper"):
        raise ValueError("'kind' must be 'symmetric', 'lower' or 'upper'.")
    return _rs.invpascal(n, kind, bool(exact))


def dft(n, scale=None):
    """The matrix of the discrete Fourier transform; ``scale`` is ``None``, ``'sqrtn'`` or ``'n'``."""
    if scale not in (None, "sqrtn", "n"):
        raise ValueError(f"scale must be None, 'sqrtn', or 'n'; {scale!r} is not valid.")
    return _rs.dft(n, scale)


def fiedler(a):
    """The symmetric matrix of ``abs(a[i] - a[j])``."""
    return _rs.fiedler(a)


def fiedler_companion(a):
    """The pentadiagonal matrix with the eigenvalues of ``companion(a)``."""
    a = _atleast_1d(a)
    if a.ndim > 1:
        flat = a.reshape(_math.prod(a.shape[:-1]), a.shape[-1])
        return _stacked([fiedler_companion(row) for row in flat], a.shape[:-1])
    if a.size < 2:
        return _nm.zeros((0, 0) if a.size else 0, dtype=a.dtype)
    return _rs.fiedler_companion(a)


def convolution_matrix(a, n, mode="full"):
    """The matrix ``m`` with ``m @ x = convolve(a, x, mode)`` for vectors ``x`` of length ``n``."""
    if n <= 0:
        raise ValueError("n must be a positive integer.")
    a = _nm.asarray(a)
    if a.size == 0:
        raise ValueError("len(a) must be at least 1.")
    if mode not in ("full", "valid", "same"):
        raise ValueError("'mode' argument must be one of ('full', 'valid', 'same')")
    if a.ndim > 1:
        flat = a.reshape(_math.prod(a.shape[:-1]), a.shape[-1])
        return _stacked([_rs.convolution_matrix(row, n, mode) for row in flat], a.shape[:-1])
    return _rs.convolution_matrix(a, n, mode)


def khatri_rao(a, b):
    """The Kronecker products of the columns of ``a`` and ``b``, side by side."""
    a, b = _nm.asarray(a), _nm.asarray(b)
    return _khatri_rao(a, b)


@_over_batch(("a", 2), ("b", 2))
def _khatri_rao(a, b):
    if not (a.ndim == 2 and b.ndim == 2):
        raise ValueError("The both arrays should be 2-dimensional.")
    if a.shape[1] != b.shape[1]:
        raise ValueError("The number of columns for both arrays should be equal.")
    return _rs.khatri_rao(a, b)


# -- what a matrix looks like -----------------------------------------------------------------------------------------

def bandwidth(a):
    """``(lower, upper)``: how far below and above the diagonal the last element that is not zero lies."""
    a = _nm.asarray(a)
    if a.ndim < 2:
        raise ValueError("Input array must be at least 2D.")
    if a.dtype == _nm.float16:
        raise TypeError(f"Input array with {a.dtype} dtype is not supported.")
    if a.dtype.kind not in "biufc":
        raise TypeError(f"Input array must have a numeric dtype, got {a.dtype}.")
    if a.ndim == 2:
        low, up = _rs.bandwidth(a)
        return _nm.int64(low), _nm.int64(up)
    batch = a.shape[:-2]
    found = [_rs.bandwidth(a[index]) for index in _nm.ndindex(*batch)]
    return tuple(_nm.asarray([f[i] for f in found], dtype=_nm.int64).reshape(batch) for i in (0, 1))


def _symmetry(check, a, atol, rtol):
    if a.ndim != 2:
        raise ValueError("Input array must be a 2D NumPy array.")
    if a.shape[0] != a.shape[1]:
        raise ValueError("Input array must be square.")
    if a.dtype.kind not in "biufc" or a.dtype == _nm.float16:
        raise TypeError(f"Input array with {a.dtype} dtype is not supported.")
    return check(a, atol or 0.0, rtol or 0.0)


@_over_batch(("a", 2))
def issymmetric(a, atol=None, rtol=None):
    """Whether a square matrix equals its transpose, to within ``atol + rtol * abs(a.T)`` if either is given."""
    return _symmetry(_rs.issymmetric, a, atol, rtol)


@_over_batch(("a", 2))
def ishermitian(a, atol=None, rtol=None):
    """Whether a square matrix equals its conjugate transpose, with ``atol`` and ``rtol`` as for ``issymmetric``."""
    return _symmetry(_rs.ishermitian, a, atol, rtol)


# -- banded, Toeplitz and circulant systems ---------------------------------------------------------------------------

def _solution_type(*arrays):
    """The dtype that linear algebra computes these in."""
    dtype = _nm.result_type(*(a.dtype for a in arrays))
    return dtype if dtype.kind in "fc" else _nm.float64


@_over_batch(("ab", 2))
def cholesky_banded(ab, overwrite_ab=False, lower=False, check_finite=True):
    """The Cholesky factor of a Hermitian positive definite band matrix, in the same band storage as ``ab``.

    ``ab[u + i - j, j] = a[i, j]``, or ``ab[i - j, j] = a[i, j]`` if ``lower``.
    """
    if check_finite:
        _finite(ab)
    if not ab.size:
        return _nm.empty_like(ab, dtype=_solution_type(ab, ab))
    return _rs.cholesky_banded(ab, bool(lower))


def cho_solve_banded(cb_and_lower, b, overwrite_b=False, check_finite=True):
    """The ``x`` with ``a @ x = b``, given ``(cholesky_banded(a), lower)``."""
    cb, lower = cb_and_lower
    return _cho_solve_banded(cb, b, lower, check_finite)


@_over_batch(("cb", 2), ("b", "1|2"))
def _cho_solve_banded(cb, b, lower, check_finite):
    if check_finite:
        _finite(cb, b)
    if not b.size and b.ndim and cb.shape[-1] == b.shape[0]:
        return _nm.empty_like(b, dtype=_solution_type(cb, b))
    return _rs.cho_solve_banded(cb, bool(lower), b)


@_over_batch(("a", 2), ("b", "1|2"))
def solveh_banded(ab, b, overwrite_ab=False, overwrite_b=False, lower=False, check_finite=True):
    """The ``x`` with ``a @ x = b`` for a Hermitian positive definite band matrix, stored as for ``cholesky_banded``."""
    if check_finite:
        _finite(ab, b)
    if b.ndim == 0 or ab.shape[-1] != b.shape[0]:
        raise ValueError("shapes of ab and b are not compatible.")
    if not b.size:
        return _nm.empty_like(b, dtype=_solution_type(ab, b))
    return _rs.solveh_banded(ab, b, bool(lower))


def _column_and_row(c_or_cr):
    if isinstance(c_or_cr, tuple):
        c, r = c_or_cr
        return _nm.asarray(c), _nm.asarray(r)
    c = _nm.asarray(c_or_cr)
    return c, c.conj()


def solve_toeplitz(c_or_cr, b, check_finite=True):
    """The ``x`` with ``toeplitz(c, r) @ x = b`` by Levinson's recursion; ``c_or_cr`` is ``c`` or ``(c, r)``."""
    c, r = _column_and_row(c_or_cr)
    return _solve_toeplitz(c, r, b, check_finite)


@_over_batch(("c", 1), ("r", 1), ("b", "1|2"))
def _solve_toeplitz(c, r, b, check_finite):
    if b is None:
        raise ValueError("`b` must be an array, not None.")
    if check_finite:
        _finite(c, r, b)
    if c.ndim != 1 or r.ndim != 1 or b.ndim == 0 or r.shape[0] != c.shape[0] or b.shape[0] != r.shape[0]:
        raise ValueError("Incompatible dimensions.")
    return _rs.solve_toeplitz(c, r, b)


def matmul_toeplitz(c_or_cr, x, check_finite=False, workers=None):
    """``toeplitz(c, r) @ x`` by FFTs, without building the matrix. ``workers`` changes nothing."""
    c, r = _column_and_row(c_or_cr)
    return _matmul_toeplitz(r, c, x, check_finite)


@_over_batch(("r", 1), ("c", 1), ("x", "1|2"))
def _matmul_toeplitz(r, c, x, check_finite):
    if x is None:
        raise ValueError("`b` must be an array, not None.")
    if check_finite:
        _finite(c, r, x)
    if c.ndim != 1 or r.ndim != 1 or x.ndim == 0 or x.shape[0] != r.shape[0]:
        raise ValueError("Incompatible dimensions.")
    return _rs.matmul_toeplitz(c, r, x)


def _axis_length(name, a, axis):
    at = axis + a.ndim if axis < 0 else axis
    if 0 <= at < a.ndim:
        return a.shape[at]
    raise ValueError(f"'{name}axis' entry is out of bounds")


def solve_circulant(c, b, singular="raise", tol=None, caxis=-1, baxis=0, outaxis=0):
    """The ``x`` with ``circulant(c) @ x = b`` by FFTs.

    The systems run along ``caxis`` of ``c`` and ``baxis`` of ``b``; the other axes are broadcast, and the result has its
    own along ``outaxis``. Eigenvalues up to ``tol`` count as 0: then ``singular='raise'`` is a ``LinAlgError``, and
    ``'lstsq'`` gives the least squares solution of smallest norm.
    """
    c, b = _atleast_1d(c), _atleast_1d(b)
    n, nb = _axis_length("c", c, caxis), _axis_length("b", b, baxis)
    if n != nb:
        raise ValueError(f"Shapes of c {c.shape} and b {b.shape} are incompatible")
    if b.size == 0:
        single = solve_circulant(_nm.arange(3, dtype=c.dtype), _nm.ones(3, dtype=b.dtype))
        return _nm.empty_like(b, dtype=single.dtype)
    x = _rs.solve_circulant(_nm.moveaxis(c, caxis, -1), _nm.moveaxis(b, baxis, -1), singular != "raise", tol)
    # As SciPy, whose transforms stay in single precision if both arrays are in it or narrower.
    if all(a.dtype in (_nm.float16, _nm.float32, _nm.complex64) for a in (c, b)):
        x = x.astype(_nm.complex64 if x.dtype.kind == "c" else _nm.float32)
    return x if outaxis == -1 else _nm.moveaxis(x, -1, outaxis)


# -- banded and tridiagonal eigenproblems -----------------------------------------------------------------------------

_SELECT = {0: 0, 1: 1, 2: 2, "all": 0, "a": 0, "value": 1, "v": 1, "index": 2, "i": 2}


def _check_select(select, select_range, n):
    """``(by_index, by_value)``, one of them ``None``, or both for every eigenvalue."""
    if isinstance(select, str):
        select = select.lower()
    try:
        select = _SELECT[select]
    except KeyError as e:
        raise ValueError("invalid argument for select") from e
    if select == 0:
        return None, None
    sr = _nm.asarray(select_range)
    if sr.ndim != 1 or sr.size != 2 or sr[1] < sr[0]:
        raise ValueError("select_range must be a 2-element array-like in nondecreasing order")
    if select == 1:
        return None, (float(sr[0]), float(sr[1]))
    if sr.dtype.char.lower() not in "hilqp":
        raise ValueError(f'when using select="i", select_range must contain integers, got dtype {sr.dtype} '
                         f"({sr.dtype.char})")
    first, last = int(sr[0]), int(sr[1])
    if first < 0 or last >= n:
        raise ValueError("select_range out of bounds")
    return (first, last), None


@_over_batch(("a_band", 2))
def eig_banded(a_band, lower=False, eigvals_only=False, overwrite_a_band=False, select="a", select_range=None, max_ev=0,
               check_finite=True):
    """The ascending eigenvalues, and unless ``eigvals_only`` the eigenvectors, of a Hermitian band matrix.

    ``a_band`` holds it as ``cholesky_banded``'s ``ab`` does. ``select`` ``'i'`` picks the eigenvalues with the indices
    ``select_range``, ``'v'`` those in the half-open interval ``(min, max]``. ``max_ev`` changes nothing.
    """
    if check_finite:
        _finite(a_band)
    if a_band.ndim != 2:
        raise ValueError("expected a 2-D array")
    if not a_band.size:
        v = _nm.empty((0, 0), dtype=_solution_type(a_band))
        return v.real.ravel() if eigvals_only else (v.real.ravel(), v)
    by_index, by_value = _check_select(select, select_range, a_band.shape[1])
    w, v = _rs.eig_banded(a_band, bool(lower), not eigvals_only, by_index, by_value)
    return w if eigvals_only else (w, v)


def eigvals_banded(a_band, lower=False, overwrite_a_band=False, select="a", select_range=None, check_finite=True):
    """The ascending eigenvalues of a Hermitian band matrix. The arguments are those of ``eig_banded``."""
    return eig_banded(a_band, lower=lower, eigvals_only=True, select=select, select_range=select_range,
                      check_finite=check_finite)


@_over_batch(("d", 1), ("e", 1))
def eigh_tridiagonal(d, e, eigvals_only=False, select="a", select_range=None, check_finite=True, tol=0.0,
                     lapack_driver="auto"):
    """The ascending eigenvalues, and unless ``eigvals_only`` the eigenvectors, of a real symmetric tridiagonal matrix.

    ``d`` is its diagonal and ``e`` the one beside it. ``select`` and ``select_range`` are as for ``eig_banded``.
    ``lapack_driver`` is checked, and it and ``tol`` change nothing.
    """
    if check_finite:
        _finite(d, e)
    for x in (d, e):
        if x.ndim != 1:
            raise ValueError("expected a 1-D array")
        if x.dtype.kind == "c":
            raise TypeError("Only real arrays currently supported")
    if d.size != e.size + 1:
        raise ValueError(f"d ({d.size}) must have one more element than e ({e.size})")
    by_index, by_value = _check_select(select, select_range, d.size)
    if not isinstance(lapack_driver, str):
        raise TypeError("lapack_driver must be str")
    drivers = ("auto", "stemr", "sterf", "stebz", "stev", "stevd")
    if lapack_driver not in drivers:
        raise ValueError(f"lapack_driver must be one of {drivers}, got {lapack_driver}")
    if (by_index or by_value) and lapack_driver in ("sterf", "stev", "stevd"):
        raise ValueError(f'{lapack_driver} can only be used when select == "a"')
    if lapack_driver == "sterf" and not eigvals_only:
        raise ValueError("sterf can only be used when eigvals_only is True")
    w, v = _rs.eigh_tridiagonal(d, e, not eigvals_only, by_index, by_value)
    return w if eigvals_only else (w, v)


@_over_batch(("d", 1), ("e", 1))
def eigvalsh_tridiagonal(d, e, select="a", select_range=None, check_finite=True, tol=0.0, lapack_driver="auto"):
    """The ascending eigenvalues of a real symmetric tridiagonal matrix, as ``eigh_tridiagonal`` finds them."""
    return eigh_tridiagonal(d, e, eigvals_only=True, select=select, select_range=select_range,
                            check_finite=check_finite, tol=tol, lapack_driver=lapack_driver)


# -- factorizations ---------------------------------------------------------------------------------------------------

@_over_batch(("A", 2))
def ldl(A, lower=True, hermitian=True, overwrite_a=False, check_finite=True):
    """``(lu, d, perm)`` with ``A = lu @ d @ lu.conj().T``, ``lu.T`` if not ``hermitian``.

    ``d`` is block diagonal with blocks of order 1 and 2, and ``lu[perm]`` is triangular. Only the ``lower`` (or upper)
    triangle of ``A`` is read.
    """
    a = A.reshape(1, -1) if A.ndim < 2 else A
    if check_finite:
        _finite(a)
    if a.shape[0] != a.shape[1]:
        raise ValueError('The input array "a" should be square.')
    if a.size == 0:
        return _nm.empty_like(a), _nm.empty_like(a), _nm.asarray([], dtype=int)
    if a.dtype.kind == "c" and hermitian and a.diagonal().imag.any():
        _warnings.warn('scipy.linalg.ldl():\nThe imaginary parts of the diagonalare ignored. Use "hermitian=False" for '
                       "factorization ofcomplex symmetric arrays.", ComplexWarning, stacklevel=3)
    return tuple(_rs.ldl(a, bool(lower), bool(hermitian)))


@_over_batch(("a", 2))
def polar(a, side="right"):
    """``(u, p)`` with ``a = u @ p``, or ``p @ u`` if ``side`` is ``'left'``: ``u`` unitary, ``p`` positive semidefinite.

    A ``u`` that is not square has orthonormal rows or columns.
    """
    if side not in ("right", "left"):
        raise ValueError("`side` must be either 'right' or 'left'")
    if a.ndim != 2:
        raise ValueError("`a` must be a 2-D array.")
    _finite(a)
    return tuple(_rs.polar(a, side == "left"))


@_over_batch(("a", 2))
def rq(a, overwrite_a=False, lwork=None, mode="full", check_finite=True):
    """``(r, q)`` with ``a = r @ q``, for an upper triangular ``r`` and a unitary ``q``.

    ``mode`` ``'economic'`` gives ``min(m, n)`` rows of ``q`` and columns of ``r``, ``'r'`` gives ``r`` alone.
    """
    if mode not in ("full", "r", "economic"):
        raise ValueError("Mode argument should be one of ['full', 'r', 'economic']")
    if check_finite:
        _finite(a)
    if a.ndim != 2:
        raise ValueError("expected matrix")
    r, q = _rs.rq(a, mode == "economic")
    return r if mode == "r" else (r, q)


@_over_batch(("a", 2), ("c", "1|2"))
def qr_multiply(a, c, mode="right", pivoting=False, conjugate=False, overwrite_a=False, overwrite_c=False):
    """``(cq, r)``, or ``(cq, r, p)`` if ``pivoting``: the product of ``c`` with ``q`` from ``a = q @ r``.

    ``cq`` is ``q @ c`` if ``mode`` is ``'left'``, else ``c @ q``, with ``min(m, n)`` columns of ``q``, or all of them
    for ``'left'`` with ``overwrite_c``. If ``conjugate``, ``q.conj()`` takes the place of ``q``.
    """
    if mode not in ("left", "right"):
        raise ValueError(f"Mode argument can only be 'left' or 'right' but not '{mode}'")
    _finite(c)
    vector = c.ndim < 2
    if vector:
        c = c.reshape(1, -1)
        if mode == "left":
            c = c.T
    a = a.reshape(1, -1) if a.ndim < 2 else a
    _finite(a)
    m, n = a.shape
    left = mode == "left"
    if left:
        if c.shape[0] != min(m, n + bool(overwrite_c) * (m - n)):
            raise ValueError(f"Array shapes are not compatible for Q @ c operation: {a.shape} vs {c.shape}")
    elif m != c.shape[1]:
        raise ValueError(f"Array shapes are not compatible for c @ Q operation: {c.shape} vs {a.shape}")
    cq, *rest = _rs.qr_multiply(a, c, left, bool(pivoting), bool(conjugate), left and bool(overwrite_c) and m > n)
    if not c.size:
        cq = _nm.empty_like(c)
    elif vector:
        cq = cq.ravel()
    return (cq, *rest)


def cossin(X, p=None, q=None, separate=False, swap_sign=False, compute_u=True, compute_vh=True):
    """``(u, cs, vh)`` with ``X = u @ cs @ vh``, the cosine-sine decomposition of a unitary ``X``.

    ``X`` is split after ``p`` rows and ``q`` columns, or given as the four blocks. ``u`` and ``vh`` are block diagonal,
    and ``cs`` holds cosines, sines, ones and zeros. If ``separate``, the result is ``((u1, u2), theta, (v1h, v2h))``.
    With ``swap_sign`` the minus signs move from the upper right block of ``cs`` to the lower left one.
    """
    if p or q:
        p = 1 if p is None else int(p)
        q = 1 if q is None else int(q)
        X = _nm.asarray(X)
        _finite(X)
        if X.ndim < 2 or X.shape[-2] != X.shape[-1]:
            raise ValueError(f"Cosine Sine decomposition only supports square matrices, got {X.shape[-2:]}")
        m = X.shape[-2]
        if p >= m or p <= 0:
            raise ValueError(f"invalid p={p}, 0<p<{m} must hold")
        if q >= m or q <= 0:
            raise ValueError(f"invalid q={q}, 0<q<{m} must hold")
        blocks = X[..., :p, :q], X[..., :p, q:], X[..., p:, :q], X[..., p:, q:]
    elif not isinstance(X, _abc.Iterable):
        raise ValueError("When p and q are None, X must be an Iterable containing the subblocks of X")
    else:
        if len(X) != 4:
            raise ValueError(f"When p and q are None, exactly four arrays should be in X, got {len(X)}")
        blocks = tuple(x.reshape(1, -1) if x.ndim < 2 else x for x in map(_nm.asarray, X))
    return _cossin(*blocks, separate=separate, swap_sign=swap_sign, compute_u=compute_u, compute_vh=compute_vh)


@_over_batch(("x11", 2), ("x12", 2), ("x21", 2), ("x22", 2))
def _cossin(x11, x12, x21, x22, separate, swap_sign, compute_u, compute_vh):
    for name, block in (("x11", x11), ("x12", x12), ("x21", x21), ("x22", x22)):
        if block.shape[1] == 0:
            raise ValueError(f"{name} can't be empty")
    p, q = x11.shape
    mmp, mmq = x22.shape
    if x12.shape != (p, mmq):
        raise ValueError(f"Invalid x12 dimensions: desired {(p, mmq)}, got {x12.shape}")
    if x21.shape != (mmp, q):
        raise ValueError(f"Invalid x21 dimensions: desired {(mmp, q)}, got {x21.shape}")
    if p + mmp != q + mmq:
        raise ValueError("The subblocks have compatible sizes but don't form a square array (instead they form a "
                         f"{p + mmp}x{q + mmq} array). This might be due to missing p, q arguments.")
    u1, u2, theta, v1h, v2h, cs = _rs.cossin(x11, x12, x21, x22, bool(swap_sign))
    if not compute_u:
        u1 = u2 = _nm.empty((0, 0), dtype=u1.dtype)
    if not compute_vh:
        v1h = v2h = _nm.empty((0, 0), dtype=v1h.dtype)
    if separate:
        return (u1, u2), theta, (v1h, v2h)
    return _rs.block_diag([u1, u2]), cs, _rs.block_diag([v1h, v2h])


@_over_batch(("s", 1))
def diagsvd(s, M, N):
    """The ``M`` by ``N`` matrix with the singular values ``s`` on its diagonal."""
    return _rs.diagsvd(s, M, N)


@_over_batch(("A", 2), ("B", 2))
def subspace_angles(A, B):
    """The principal angles between the column spaces of ``A`` and ``B``, the largest first."""
    _finite(A)
    if A.ndim != 2:
        raise ValueError(f"expected 2D array, got shape {A.shape}")
    _finite(B)
    if B.ndim != 2:
        raise ValueError(f"expected 2D array, got shape {B.shape}")
    return _rs.subspace_angles(A, B)


@_over_batch(("A", 2), ("B", 2))
def orthogonal_procrustes(A, B, check_finite=True):
    """``(r, scale)``: the unitary ``r`` that brings ``A @ r`` closest to ``B``, and the trace of the singular values."""
    if check_finite:
        _finite(A, B)
    if A.ndim != 2:
        raise ValueError(f"expected ndim to be 2, but observed {A.ndim}")
    if A.shape != B.shape:
        raise ValueError(f"the shapes of A and B differ ({A.shape} vs {B.shape})")
    r, scale = _rs.orthogonal_procrustes(A, B)
    return r, scale[()]


def clarkson_woodruff_transform(input_matrix, sketch_size, seed=None, *, rng=None):
    """``S @ input_matrix`` for a random sketching matrix ``S`` of ``sketch_size`` rows with one 1 or -1 per column.

    ``rng`` is a generator of ``numers.random`` or NumPy, or a seed for ``default_rng``. The third argument, ``seed``, is
    a generator or a seed for ``RandomState``. A sparse ``input_matrix`` of ``sciers.sparse`` gives a sparse result.
    """
    if rng is not None:
        if seed is not None:
            raise TypeError("clarkson_woodruff_transform() got multiple values for argument now known as `rng`. "
                            "Specify one of `rng` or `seed`.")
        seed = rng if hasattr(rng, "choice") else _nm.random.default_rng(rng)
    # Here, because ``sciers.sparse`` imports this package.
    from ..sparse import csc_array, issparse

    sparse = issparse(input_matrix)
    if sparse and input_matrix.ndim > 2:
        raise NotImplementedError("Batch support for sparse arrays is not available.")
    a = input_matrix if sparse else _nm.asarray(input_matrix)
    columns = a.shape[-2]
    if seed is None or seed is _nm.random:
        seed = _nm.random
    elif not hasattr(seed, "choice"):
        if not hasattr(seed, "__index__"):
            raise ValueError(f"'{seed}' cannot be used to seed a numpy.random.RandomState instance")
        seed = _nm.random.RandomState(seed)
    draw = seed.integers if hasattr(seed, "integers") else seed.randint
    rows = draw(0, sketch_size, columns)
    signs = seed.choice([1, -1], columns)
    if sparse:
        s = csc_array((signs, rows, _nm.arange(columns + 1)), shape=(sketch_size, columns))
        # ``s @ a``, in the format and the class of ``a``.
        return (a.T @ s.T).T
    a = a.astype(_nm.result_type(_nm.int64, a.dtype))
    batch = a.shape[:-2]
    sketch = [_rs.count_sketch(a[index], rows, signs, sketch_size).astype(a.dtype) for index in _nm.ndindex(*batch)]
    return _stacked(sketch, batch) if batch else sketch[0]


@_over_batch(("A", 2))
def matrix_balance(A, permute=True, scale=True, separate=False, overwrite_a=False):
    """``(B, T)`` with ``B = inv(T) @ A @ T``, whose rows and columns have 2-norms of about the same size.

    ``T`` is a permutation times a diagonal matrix of powers of 2; if ``separate``, it is given as ``(scaling, perm)``.
    """
    a = A.reshape(1, -1) if A.ndim < 2 else A
    _finite(a)
    if a.shape[0] != a.shape[1]:
        raise ValueError("The data matrix for balancing should be square.")
    b, scaling, perm = _rs.matrix_balance(a, bool(permute), bool(scale))
    if separate:
        if not a.size:
            scaling = _nm.ones(len(a), dtype=a.dtype)
        return b, (scaling, perm)
    if not a.size:
        return b, _nm.empty_like(a, dtype=_nm.float64)
    return b, _nm.diag(scaling)[_nm.argsort(perm), :]


# -- updates of QR factorizations -------------------------------------------------------------------------------------

_QR_DTYPES = (_nm.float32, _nm.float64, _nm.complex64, _nm.complex128)


def _check_qr(q, r, check_finite):
    if q.ndim != 2 or r.ndim != 2:
        raise ValueError("Q and R must be 2-D")
    if q.dtype != r.dtype:
        raise ValueError("Q and R must have the same dtype")
    if q.dtype not in _QR_DTYPES:
        raise ValueError("Only arrays with dtypes float32, float64, complex64, and complex128 are supported.")
    (m, k), (rows, n) = q.shape, r.shape
    if k != rows:
        raise ValueError(f"Q and R do not have compatible shapes. Expected (M,M) (M,N) or (M,N) (N,N) but found "
                         f"{q.shape} {r.shape} for Q and R respectively")
    if m != k and rows != n:
        raise ValueError(f"Expected (M,M) (M,N) or (M,N) (N,N) but found {q.shape} {r.shape} for Q and R respectively")
    if check_finite:
        _array_finite(q, r)
    # Whether the factorization is an economic one.
    return m, n, m != k


def _array_finite(*arrays):
    for a in arrays:
        if not _nm.isfinite(a).all():
            raise ValueError("array must not contain infs or NaNs")


def _same_dtype(q, u, name):
    if u.dtype != q.dtype:
        raise ValueError(f"'{name}' must have the same type as 'Q' and 'R'")


@_over_batch(("Q", 2), ("R", 2), ("k", 0))
def qr_delete(Q, R, k, p=1, which="row", overwrite_qr=False, check_finite=True):
    """The QR factorization of ``a`` without ``p`` of its rows or columns (``which``) from ``k`` on, given that of ``a``."""
    if which not in ("row", "col"):
        raise ValueError("'which' must be either 'row' or 'col'")
    m, n, _ = _check_qr(Q, R, check_finite)
    size, k = m if which == "row" else n, int(k)
    if not -size <= k < size:
        raise ValueError("'k' is out of bounds")
    k %= size
    if k + p > size or p <= 0:
        raise ValueError("'p' is out of range")
    return tuple((_rs.qr_delete_rows if which == "row" else _rs.qr_delete_cols)(Q, R, k, p))


@_over_batch(("Q", 2), ("R", 2), ("u", "1|2"), ("k", 0))
def qr_insert(Q, R, u, k, which="row", rcond=None, overwrite_qru=False, check_finite=True):
    """The QR factorization of ``a`` with the rows or columns (``which``) ``u`` inserted before ``k``.

    Inserting columns into an economic factorization is a ``LinAlgError`` if one lies in the span of ``Q``, by
    ``rcond``.
    """
    if which not in ("row", "col"):
        raise ValueError("'which' must be either 'row' or 'col'")
    if which == "row" and rcond is not None:
        raise ValueError("'rcond' is unused when inserting rows and must be None")
    m, n, economic = _check_qr(Q, R, check_finite)
    _same_dtype(Q, u, "u")
    size, k = m if which == "row" else n, int(k)
    if not -size <= k <= size:
        raise ValueError("'k' is out of bounds")
    k += size if k < 0 else 0
    if which == "row":
        if u.ndim not in (1, 2) or u.shape[-1] != n:
            raise ValueError(f"'u' should be either (N,) or (p,N) when inserting rows. Found {u.shape}.")
    elif u.ndim not in (1, 2) or u.shape[0] != m:
        raise ValueError(f"'u' should be either (M,) or (M,p) when inserting columns. Found {u.shape}.")
    if check_finite:
        _array_finite(u)
    if which == "row":
        return tuple(_rs.qr_insert_rows(Q, R, u, k))
    if rcond is not None and not economic:
        raise ValueError("'rcond' is not used when updating full, (M,M) (M,N) decompositions and must be None.")
    return tuple(_rs.qr_insert_cols(Q, R, u, k, rcond))


@_over_batch(("Q", 2), ("R", 2), ("u", "1|2"), ("v", "1|2"))
def qr_update(Q, R, u, v, overwrite_qruv=False, check_finite=True):
    """The QR factorization of ``a + u @ v.conj().T``, given that of ``a``."""
    m, n, _ = _check_qr(Q, R, check_finite)
    if u.dtype != Q.dtype or v.dtype != Q.dtype:
        raise ValueError("u and v must have the same type as Q and R")
    if u.ndim not in (1, 2):
        raise ValueError("u must be either 1- or 2-D.")
    if v.ndim not in (1, 2):
        raise ValueError("v must be either 1- or 2-D.")
    if u.shape[0] != m:
        raise ValueError("u.shape[0] must equal Q.shape[0]")
    if v.shape[0] != n:
        raise ValueError("v.shape[0] must equal R.shape[1]")
    if u.ndim != v.ndim:
        raise ValueError("u and v must have the same number of dimensions")
    if u.ndim == 2 and u.shape[1] != v.shape[1]:
        raise ValueError("Second dimension of u and v must be the same")
    rank = 1 if u.ndim == 1 else u.shape[1]
    if rank > n or rank > m:
        raise ValueError("Update rank larger than np.dot(Q, R).")
    if check_finite:
        _array_finite(u, v)
    return tuple(_rs.qr_update(Q, R, u, v))
