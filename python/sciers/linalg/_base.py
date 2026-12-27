"""Solvers, factorizations, eigenvalues and norms."""

import warnings as _warnings

import numers as _nm
from numers.linalg import LinAlgError

from .._sciers import _linalg, _schur

__all__ = ["LinAlgError", "LinAlgWarning", "cho_factor", "cho_solve", "cholesky", "det", "eig", "eigh", "eigvals",
           "eigvalsh", "expm", "inv", "lstsq", "lu", "lu_factor", "lu_solve", "norm", "null_space",
           "orth", "pinv", "pinvh", "qr", "solve", "solve_banded", "solve_triangular", "svd", "svdvals"]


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
    x, ill = _linalg.solve(a, b, bool(lower), bool(check_finite), assume_a, bool(transposed))
    _warn_ill(ill)
    return x


def inv(a, overwrite_a=False, check_finite=True, *, assume_a=None, lower=False):
    """The inverse of a square matrix, or of each in a stack. ``assume_a`` and ``lower`` are as for ``solve``."""
    x, ill = _linalg.inv(a, bool(lower), bool(check_finite), assume_a)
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
    if low.shape[-1] == 0:
        # as SciPy, no rows to permute where there is no column of L
        p = p[..., :0]
        if permute_l:
            return low, u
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
    piv = _nm.asarray(piv)
    piv = piv if piv.size else piv.astype(int)  # an empty list has no dtype of its own
    return _linalg.lu_solve(lu_, piv, b, trans, check_finite)


def cholesky(a, lower=False, overwrite_a=False, check_finite=True):
    """The upper triangular ``u`` with ``a = u.conj().T @ u``, or the lower ``l`` with ``a = l @ l.conj().T``.

    Only that triangle of ``a`` is read. Raises ``LinAlgError`` if ``a`` is not positive definite.
    """
    return _linalg.cholesky(_matrix(a), bool(lower), True, bool(check_finite))


def cho_factor(a, lower=False, overwrite_a=False, check_finite=True):
    """``(c, lower)`` for ``cho_solve``, where ``c`` is ``cholesky(a, lower)`` with garbage in the other triangle.

    For a stack of matrices, ``lower`` comes back as an array with a boolean for each.
    """
    c = _linalg.cholesky(_matrix(a), bool(lower), False, bool(check_finite))
    return c, _nm.full(c.shape[:-2], bool(lower)) if c.ndim > 2 else lower


def cho_solve(c_and_lower, b, overwrite_b=False, check_finite=True):
    """The ``x`` with ``a @ x = b``, given ``cho_factor(a)``."""
    c, lower = c_and_lower
    lower = _nm.asarray(lower)
    if lower.all() != lower.any() and lower.size:
        raise NotImplementedError("cho_solve with upper and lower factors in one stack is not implemented")
    return _linalg.cho_solve(c, bool(lower.any()), b, bool(check_finite))


def solve_triangular(a, b, trans=0, lower=False, unit_diagonal=False, overwrite_b=False, check_finite=True):
    """The ``x`` with ``a @ x = b`` for a triangular ``a``, whose other triangle is not read.

    ``trans`` is 0 or ``'N'`` for ``a``, 1 or ``'T'`` for ``a.T``, 2 or ``'C'`` for ``a.conj().T``. If
    ``unit_diagonal``, the diagonal is taken to be 1 and not read either.
    """
    return _linalg.solve_triangular(a, b, trans, bool(lower), bool(unit_diagonal), bool(check_finite))


def solve_banded(l_and_u, ab, b, overwrite_ab=False, overwrite_b=False, check_finite=True):
    """The ``x`` with ``a @ x = b`` for an ``a`` with ``l`` diagonals below the main one and ``u`` above.

    They are given in the rows of ``ab``: ``ab[u + i - j, j] = a[i, j]``.
    """
    low, up = map(_nm.asarray, l_and_u)
    if low.ndim or up.ndim:
        raise NotImplementedError("solve_banded with other numbers of diagonals for each matrix is not implemented")
    return _linalg.solve_banded((int(low), int(up)), ab, b, bool(check_finite))


def expm(A):
    """The exponential of a square matrix, or of each in a stack."""
    a = _nm.asarray(A)
    return _linalg.expm(a.reshape(1, 1) if a.size == 1 and a.ndim < 2 else a)


def qr(a, overwrite_a=False, lwork=None, mode="full", pivoting=False, check_finite=True):
    """``(q, r)`` with ``a = q @ r``, for a unitary ``q`` and an upper triangular ``r``.

    ``mode`` ``'economic'`` gives ``min(m, n)`` columns of ``q`` and rows of ``r``, ``'r'`` gives ``(r,)``. If
    ``pivoting``, ``p`` comes last, with ``a[:, p] = q @ r`` and a diagonal of ``r`` that does not increase.
    """
    if mode == "raw":
        raise NotImplementedError("qr(mode='raw') is not implemented: the reflectors are not LAPACK's")
    if mode not in ("full", "qr", "r", "economic"):
        raise ValueError("Mode argument should be one of ['full', 'qr', 'r', 'raw', 'economic']")
    q, r, p = _linalg.qr(a, mode == "r", mode == "economic", bool(pivoting), bool(check_finite))
    return (() if mode == "r" else (q,)) + (r,) + ((p,) if pivoting else ())


def _svd_driver(name):
    if not isinstance(name, str):
        raise TypeError("lapack_driver must be a string")
    if name not in ("gesdd", "gesvd"):
        raise ValueError(f'lapack_driver must be "gesdd" or "gesvd", not "{name}"')


def svd(a, full_matrices=True, compute_uv=True, overwrite_a=False, check_finite=True, lapack_driver="gesdd"):
    """``(u, s, vh)`` with ``a = u @ diag(s) @ vh`` and ``s`` in descending order; only ``s`` unless ``compute_uv``.

    ``u`` and ``vh`` are square if ``full_matrices``, else they have ``min(m, n)`` columns and rows. ``lapack_driver``
    is checked and changes nothing.
    """
    _svd_driver(lapack_driver)
    if not compute_uv:
        return _linalg.svdvals(a, check_finite)
    return tuple(_linalg.svd(a, bool(full_matrices), bool(check_finite)))


def svdvals(a, overwrite_a=False, check_finite=True):
    """The singular values in descending order."""
    return _linalg.svdvals(a, check_finite)


def orth(A, rcond=None):
    """An orthonormal basis of the range of ``A``, in columns. Singular values up to ``rcond * max(s)`` count as 0."""
    return _linalg.basis(A, rcond, False, True)


def null_space(A, rcond=None, *, overwrite_a=False, check_finite=True, lapack_driver="gesdd"):
    """An orthonormal basis of the null space of ``A``, in columns, with ``rcond`` as for ``orth``."""
    _svd_driver(lapack_driver)
    return _linalg.basis(A, rcond, True, check_finite)


def eigh(a, b=None, *, lower=True, eigvals_only=False, overwrite_a=False, overwrite_b=False, type=1,
         check_finite=True, subset_by_index=None, subset_by_value=None, driver=None):
    """``(w, v)``: the ascending eigenvalues and, in columns, the eigenvectors of a symmetric or Hermitian ``a``.

    With a positive definite ``b``, ``type`` 1 solves ``a @ v = w * b @ v``, 2 ``a @ b @ v = w * v`` and 3
    ``b @ a @ v = w * v``. Only the ``lower`` (or upper) triangles are read. ``subset_by_index=(first, last)`` and
    ``subset_by_value=(above, up_to)`` pick eigenvalues. ``driver`` is checked and changes nothing.
    """
    if driver is not None:
        if driver not in ("ev", "evd", "evr", "evx", "gv", "gvd", "gvx"):
            raise ValueError(f'"{driver}" is unknown.')
        if (b is None) == driver.startswith("g"):
            raise ValueError(f'"{driver}" does not fit {"a standard" if b is None else "a generalized"} problem.')
        if driver in ("ev", "evd", "gv", "gvd") and not (subset_by_index is None and subset_by_value is None):
            raise ValueError(f'"{driver}" cannot compute subsets of eigenvalues')
    by_index = None if subset_by_index is None else tuple(int(i) for i in subset_by_index)
    by_value = None if subset_by_value is None else tuple(float(x) for x in subset_by_value)
    w, v = _linalg.eigh(a, b, bool(lower), bool(eigvals_only), type, bool(check_finite), by_index, by_value)
    return w if eigvals_only else (w, v)


def eigvalsh(a, b=None, *, lower=True, overwrite_a=False, overwrite_b=False, type=1, check_finite=True,
             subset_by_index=None, subset_by_value=None, driver=None):
    """The ascending eigenvalues of a symmetric or Hermitian matrix. The arguments are as for ``eigh``."""
    return eigh(a, b, lower=lower, eigvals_only=True, type=type, check_finite=check_finite,
                subset_by_index=subset_by_index, subset_by_value=subset_by_value, driver=driver)


def eig(a, b=None, left=False, right=True, overwrite_a=False, overwrite_b=False, check_finite=True,
        homogeneous_eigvals=False):
    """``(w, vl, vr)``, without the vectors not asked for: the eigenvalues of a square matrix and its eigenvectors.

    They are in columns, with norm 1: ``a @ vr = vr * w`` and ``vl.conj().T @ a = w[:, None] * vl.conj().T``. The
    eigenvalues are complex; the vectors of a real matrix with real eigenvalues are real.

    With ``b``, it is the generalized problem ``a @ vr = b @ vr * w``. An eigenvalue is infinite, or NaN, where ``b``
    makes it so; ``homogeneous_eigvals`` gives the ``alpha`` and ``beta`` of ``w = alpha / beta`` in two rows.
    """
    a = _nm.asarray(a)
    if b is None:
        w, vl, vr = _linalg.eig(a, bool(left), bool(right), bool(check_finite))
        beta, real = None, a.dtype.kind != "c"
    else:
        b = _nm.asarray(b)
        w, beta, vl, vr = _generalized(a, b, bool(left), bool(right), check_finite)
        real = a.dtype.kind != "c" and b.dtype.kind != "c"
    if homogeneous_eigvals:
        w = _nm.stack([w, _nm.ones_like(w) if beta is None else beta.astype(w.dtype)], axis=-2)
    elif beta is not None:
        alpha, none = w, beta == 0
        w = alpha / _nm.where(none, 1, beta).astype(alpha.dtype)
        w[none & (alpha != 0)] = _nm.inf
        w[none & (alpha == 0)] = complex(_nm.nan, _nm.nan) if alpha.imag.any() else _nm.nan
    if real and not w.imag.any():
        vl, vr = (None if v is None else v.real.copy() for v in (vl, vr))
    out = (w,) + ((vl,) if left else ()) + ((vr,) if right else ())
    return out if len(out) > 1 else w


def _generalized(a, b, left, right, check_finite):
    """``(alpha, beta, vl, vr)`` of a square pencil or of a stack of them."""
    if check_finite:
        _linalg.check_finite(a)
        _linalg.check_finite(b)
    if a.ndim < 2 or a.shape[-1] != a.shape[-2]:
        raise ValueError(f"Expected a square matrix or a batch of square matrices. Got {a.shape = }")
    if b.ndim < 2 or b.shape[-1] != b.shape[-2]:
        raise ValueError("expected square matrix")
    if a.shape[-1] != b.shape[-1]:
        raise ValueError("a and b must have the same shape")
    batch = _nm.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    if not batch:
        return _schur.eig_generalized(a, b, left, right)
    a, b = _nm.broadcast_to(a, batch + a.shape[-2:]), _nm.broadcast_to(b, batch + b.shape[-2:])
    found = [_schur.eig_generalized(a[index], b[index], left, right) for index in _nm.ndindex(*batch)]
    return tuple(None if x[0] is None else _nm.stack(x).reshape(batch + x[0].shape) for x in zip(*found))


def eigvals(a, b=None, overwrite_a=False, overwrite_b=False, check_finite=True, homogeneous_eigvals=False):
    """The eigenvalues of a square matrix."""
    return eig(a, b, left=False, right=False, check_finite=check_finite, homogeneous_eigvals=homogeneous_eigvals)


def lstsq(a, b, cond=None, overwrite_a=False, overwrite_b=False, check_finite=True, lapack_driver=None):
    """``(x, residuals, rank, s)``: the ``x`` that minimizes the norm of ``b - a @ x``, the smallest if there are many.

    ``residuals`` holds the squared norms of the columns of ``b - a @ x``; it is empty if ``m <= n``, and NaN where the
    rank is below ``n``. Singular values ``s`` up to ``cond * max(s)`` count as 0. All drivers compute the same;
    ``'gelsy'`` gives no ``residuals`` and ``None`` for ``s``.
    """
    if lapack_driver not in (None, "gelsd", "gelss", "gelsy"):
        raise ValueError(f'LAPACK driver "{lapack_driver}" is not found')
    x, residuals, rank, s = _linalg.lstsq(a, b, cond, check_finite)
    if lapack_driver == "gelsy":
        residuals, s = _nm.zeros((*rank.shape, 0), dtype=x.dtype), None
    return x, residuals[()], rank[()], s


def pinv(a, *, atol=None, rtol=None, return_rank=False, check_finite=True):
    """The Moore-Penrose inverse, and the rank if ``return_rank``.

    Singular values up to ``atol + rtol * max(s)`` count as 0. By default ``atol`` is 0 and ``rtol`` is
    ``max(m, n) * eps``.
    """
    x, rank = _linalg.pinv(a, atol, rtol, None, check_finite)
    return (x, rank[()]) if return_rank else x


def pinvh(a, atol=None, rtol=None, lower=True, return_rank=False, check_finite=True):
    """``pinv`` of a symmetric or Hermitian matrix, of which the ``lower`` (or upper) triangle is read."""
    x, rank = _linalg.pinv(a, atol, rtol, bool(lower), bool(check_finite))
    return (x, rank[()]) if return_rank else x


def norm(a, ord=None, axis=None, keepdims=False, check_finite=True):
    """``numers.linalg.norm``, which refuses infinities and NaNs if ``check_finite``.

    The Euclidean norm of a vector is right also where the squares of its elements are no numbers.
    """
    a = _nm.asarray(a)
    if check_finite:
        _linalg.check_finite(a)
    if (a.size and a.dtype.kind in "fc" and axis is None and not keepdims
            and (ord is None or a.ndim == 1 and ord == 2 or a.ndim == 2 and ord == "fro")):
        # As real numbers, of which numers has the fast loops.
        wide = a.ravel(order="K").astype(complex if a.dtype.kind == "c" else float, copy=False).view(float)
        result = float(_nm.linalg.norm(wide))
        if not 1e-140 < result < 1e150:
            top = float(abs(wide).max())
            if 0 < top < _nm.inf:
                result = top * float(_nm.linalg.norm(wide / top))
        return a.real.dtype.type(result)
    return _nm.linalg.norm(a, ord=ord, axis=axis, keepdims=keepdims)
