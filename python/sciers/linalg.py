"""``scipy.linalg`` on the Rust core.

Arguments are anything ``numers.asarray`` takes, and results are ``numers.Array``. ``overwrite_*`` arguments are
accepted and change nothing: inputs are never written to.
"""

import warnings as _warnings

import numers as _nm
from numers.linalg import LinAlgError

from ._sciers import _linalg

__all__ = ["LinAlgError", "LinAlgWarning", "cho_factor", "cho_solve", "cholesky", "det", "expm", "inv", "lu",
           "lu_factor", "lu_solve", "solve", "solve_banded", "solve_triangular"]


class LinAlgWarning(RuntimeWarning):
    """A result of linear algebra that may be inaccurate."""


def _warn_ill(ill):
    if ill is not None:
        msg = f"An ill-conditioned matrix detected: slice {ill[0]} has rcond = {ill[1]}."
        _warnings.warn(msg, LinAlgWarning, stacklevel=3)


def _matrix(a):
    a = _nm.asarray(a)
    return a.reshape(1, -1) if a.ndim < 2 else a


def solve(a, b, lower=False, overwrite_a=False, overwrite_b=False, check_finite=True, assume_a=None,
          transposed=False):
    """The ``x`` with ``a @ x = b`` (``a.T @ x = b`` if ``transposed``), for a square ``a`` or a stack of them.

    ``b`` is a vector if it has one axis, else a matrix (or a stack) with a system per column. ``assume_a`` says what
    ``a`` is: ``'general'``, ``'diagonal'``, ``'tridiagonal'``, ``'banded'``, ``'upper triangular'``,
    ``'lower triangular'``, ``'symmetric'``, ``'hermitian'`` or ``'positive definite'`` (``'gen'``, ``'sym'``,
    ``'her'``, ``'pos'``). Without it, that is found out. ``lower`` picks the triangle of the last three that is read.

    Warns with ``LinAlgWarning`` if ``a`` is so ill-conditioned that ``x`` may have no correct digits, and raises
    ``LinAlgError`` if it is singular.
    """
    a, b = _matrix(a), _nm.asarray(b)
    if b.ndim == 0:
        b = b.reshape(1)
    if a.size == 1 and b.size and b.shape[-2 if b.ndim > 1 else 0] != 1 and a.shape[-1] == 1:
        # As SciPy, a single number solves for a `b` of any shape.
        a = a.reshape(1, 1) * _nm.eye(b.shape[-2 if b.ndim > 1 else 0], dtype=a.dtype)
    x, ill = _linalg.solve(a, b, lower, check_finite, assume_a, transposed)
    _warn_ill(ill)
    return x


def inv(a, overwrite_a=False, check_finite=True, *, assume_a=None, lower=False):
    """The inverse of a square matrix, or of each in a stack. ``assume_a`` and ``lower`` are as for ``solve``."""
    x, ill = _linalg.inv(a, lower, check_finite, assume_a)
    _warn_ill(ill)
    return x


def det(a, overwrite_a=False, check_finite=True):
    """The determinant of a square matrix, or of each in a stack, in double precision."""
    return _linalg.det(a, check_finite)[()]


def lu(a, permute_l=False, overwrite_a=False, check_finite=True, p_indices=False):
    """``(p, l, u)`` with ``a = p @ l @ u``, by partial pivoting, for a matrix or each in a stack.

    ``(p @ l, u)`` if ``permute_l``. If ``p_indices``, ``p`` is an array of row indices, with ``a = l[p] @ u``.
    """
    p, low, u = _linalg.lu(a, check_finite)
    if permute_l:
        return _nm.take_along_axis(low, p[..., None], axis=-2), u
    if p_indices:
        return p, low, u
    real = _nm.float32 if low.dtype in (_nm.float32, _nm.complex64) else _nm.float64
    return _nm.eye(p.shape[-1], dtype=real)[p], low, u


def lu_factor(a, overwrite_a=False, check_finite=True):
    """``(lu, piv)`` for ``lu_solve``: both factors in one matrix, and the row that each row was swapped with.

    Warns with ``LinAlgWarning`` if the matrix is singular.
    """
    lu_, piv, zero = _linalg.lu_factor(a, check_finite)
    if zero is not None:
        _warnings.warn(f"Diagonal number {zero + 1} is exactly zero. Singular matrix.", LinAlgWarning, stacklevel=2)
    return lu_, piv


def lu_solve(lu_and_piv, b, trans=0, overwrite_b=False, check_finite=True):
    """The ``x`` with ``a @ x = b``, given ``lu_factor(a)``. ``trans`` 1 is for ``a.T``, 2 for ``a.conj().T``."""
    lu_, piv = lu_and_piv
    return _linalg.lu_solve(lu_, piv, b, trans, check_finite)


def cholesky(a, lower=False, overwrite_a=False, check_finite=True):
    """The upper triangular ``u`` with ``a = u.conj().T @ u``, or the lower ``l`` with ``a = l @ l.conj().T``.

    Only that triangle of ``a`` is read. Raises ``LinAlgError`` if ``a`` is not positive definite.
    """
    return _linalg.cholesky(_matrix(a), lower, True, check_finite)


def cho_factor(a, lower=False, overwrite_a=False, check_finite=True):
    """``(c, lower)`` for ``cho_solve``, where ``c`` is ``cholesky(a, lower)`` with garbage in the other triangle."""
    return _linalg.cholesky(_matrix(a), lower, False, check_finite), lower


def cho_solve(c_and_lower, b, overwrite_b=False, check_finite=True):
    """The ``x`` with ``a @ x = b``, given ``cho_factor(a)``."""
    c, lower = c_and_lower
    return _linalg.cho_solve(c, bool(lower), b, check_finite)


def solve_triangular(a, b, trans=0, lower=False, unit_diagonal=False, overwrite_b=False, check_finite=True):
    """The ``x`` with ``a @ x = b`` for a triangular ``a``, whose other triangle is not read.

    ``trans`` is 0 or ``'N'`` for ``a``, 1 or ``'T'`` for ``a.T``, 2 or ``'C'`` for ``a.conj().T``. If
    ``unit_diagonal``, the diagonal is taken to be 1 and not read either.
    """
    return _linalg.solve_triangular(a, b, trans, lower, unit_diagonal, check_finite)


def solve_banded(l_and_u, ab, b, overwrite_ab=False, overwrite_b=False, check_finite=True):
    """The ``x`` with ``a @ x = b`` for an ``a`` with ``l`` diagonals below the main one and ``u`` above.

    They are given in the rows of ``ab``: ``ab[u + i - j, j] = a[i, j]``.
    """
    return _linalg.solve_banded(l_and_u, ab, b, check_finite)


def expm(A):
    """The exponential of a square matrix, or of each in a stack."""
    a = _nm.asarray(A)
    return _linalg.expm(a.reshape(1, 1) if a.size == 1 and a.ndim < 2 else a)
