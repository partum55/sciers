"""``scipy.linalg.interpolative``: decompositions of a matrix into some of its own columns and small coefficients.

Matrices are ``float64`` or ``complex128``, given as arrays or, where random sampling is enough, as a
``LinearOperator``. For the same ``rng`` the random numbers are those that SciPy draws.
"""

import math

import numers as _nm

from .._rng import default_rng
from .._sciers import _interpolative
from ..sparse import issparse
from ..sparse.linalg import LinearOperator, aslinearoperator

__all__ = ["estimate_rank", "estimate_spectral_norm", "estimate_spectral_norm_diff", "id_to_svd", "interp_decomp",
           "reconstruct_interp_matrix", "reconstruct_matrix_from_id", "reconstruct_skel_matrix", "svd"]


def _is_real(a):
    kind = getattr(a, "dtype", None)
    if kind is None or issparse(a):
        raise TypeError("invalid input type (must be array or LinearOperator)")
    if kind not in (_nm.float64, _nm.complex128):
        raise ValueError("invalid input dtype (input must be float64 or complex128)")
    return kind == _nm.float64


def _matrix(a):
    """An operator as it is, or a matrix, and whether it is real."""
    real = _is_real(a)
    if not isinstance(a, LinearOperator):
        a = _nm.asarray(a)
        if a.ndim != 2:
            raise ValueError(f"expected a matrix, but got an array of {a.ndim} dimensions")
    if 0 in a.shape:
        raise ValueError("the matrix is empty")
    return a, real


def _sketch(a, real, eps, rng):
    """The estimated rank of an array, or None if it is nearly full, and a random transform of its rows."""
    m = a.shape[0]
    size = max(1 << (m - 1).bit_length() >> 1, 1)  # the largest power of two below ``m``
    if real:
        turns = rng.uniform(-1.0, 1.0, [3, m, 2])
        turns /= _nm.hypot(turns[..., :1], turns[..., 1:])
        phases = []
    else:
        angles = rng.uniform(0.0, 2.0, [3, m, 2]) * math.pi
        turns, phases = (_nm.stack([_nm.cos(x), _nm.sin(x)], axis=-1).reshape(-1, 2).tolist()
                         for x in (angles[..., 0], angles[..., 1]))
    shuffles = [i for _ in range(3) for i in rng.permutation(m).tolist()]
    rows = rng.choice(m, size, replace=False).tolist() if m > 1 or not real else [0]
    turns = turns.reshape(-1, 2).tolist() if real else turns
    return _interpolative.estimate_rank(a, eps, turns, phases, shuffles, rows, rng.permutation(size).tolist())


def _row_space(a, real, most, eps, rng):
    """Random combinations of the rows of an operator: ``most`` of them, or as many as span it to within ``eps``."""
    m, n = a.shape

    def sample():
        if real:
            return a.rmatvec(rng.uniform(size=m))
        x = rng.uniform(size=(m, 2))
        return a.rmatvec(x[:, 0] + 1j * x[:, 1])

    return _interpolative.row_space(n, most, eps, sample)


def _rank(eps_or_k, shape):
    """The rank that ``eps_or_k`` asks for, or None."""
    if eps_or_k < 1:
        return None
    k = int(eps_or_k)
    if k > min(shape):
        raise ValueError(f"Approximation rank {k} exceeds min(A.shape) = {min(shape)}")
    return k


def interp_decomp(A, eps_or_k, rand=True, rng=None):
    """The interpolative decomposition of ``A``: ``A[:, idx[k:]] = A[:, idx[:k]] @ proj``.

    With ``eps_or_k < 1`` to this relative precision, giving ``(k, idx, proj)``, otherwise to this rank ``k``, giving
    ``(idx, proj)``. ``rand`` allows random sampling for an array; for a ``LinearOperator``, which needs ``rmatvec``,
    there is nothing else.
    """
    rng = default_rng(rng)
    A, real = _matrix(A)
    k = _rank(eps_or_k, A.shape)
    eps = float(eps_or_k)
    if isinstance(A, LinearOperator):
        most = min(A.shape)
        A = _row_space(A, real, most if k is None else min(k + 2, most), eps if k is None else 0.0, rng)
    elif k is None and rand:
        rank, rows = _sketch(A, real, eps, rng)
        A = A if rank is None else rows[:rank]
    idx, proj = _interpolative.interp_decomp(A, k, eps)
    return (proj.shape[0], idx, proj) if k is None else (idx, proj)


def reconstruct_matrix_from_id(B, idx, proj):
    """The matrix with the columns ``B`` and the interpolative decomposition ``idx``, ``proj``."""
    B = _nm.atleast_2d(_nm.asarray(B))
    _is_real(B)
    return B @ reconstruct_interp_matrix(idx, proj)


def reconstruct_interp_matrix(idx, proj):
    """The matrix ``P`` with ``A = B @ P``, where ``B`` are the first columns of ``A`` that ``idx`` lists."""
    _is_real(proj)
    return _interpolative.interp_matrix(idx, proj)


def reconstruct_skel_matrix(A, k, idx):
    """The columns ``A[:, idx[:k]]``, of which the others are made."""
    return A[:, idx[:k]]


def id_to_svd(B, idx, proj):
    """The singular value decomposition ``(U, S, V)`` of the matrix with the columns ``B`` and the interpolative
    decomposition ``idx``, ``proj``. That matrix is ``U @ diag(S) @ V.conj().T``."""
    _is_real(B)
    return tuple(_interpolative.id_to_svd(B, idx, proj))


def estimate_spectral_norm(A, its=20, rng=None):
    """An estimate of the largest singular value of ``A`` by ``its`` steps of the power method."""
    rng = default_rng(rng)
    A = aslinearoperator(A)
    return _norm(_is_real(A), A.shape[1], its, rng, lambda v: A.rmatvec(A.matvec(v)))


def estimate_spectral_norm_diff(A, B, its=20, rng=None):
    """An estimate of the largest singular value of ``A - B`` by ``its`` steps of the power method."""
    rng = default_rng(rng)
    A, B = aslinearoperator(A), aslinearoperator(B)

    def apply(v):
        u = A.matvec(v) - B.matvec(v)
        return A.rmatvec(u) - B.rmatvec(u)

    return _norm(_is_real(A), A.shape[1], its, rng, apply)


def _norm(real, n, its, rng, apply):
    v = rng.uniform(-1.0, 1.0, n if real else (n, 2))
    return _interpolative.estimate_spectral_norm(v if real else v[:, 0] + 1j * v[:, 1], max(its, 0), apply)


def svd(A, eps_or_k, rand=True, rng=None):
    """The singular value decomposition ``(U, S, V)`` of ``A`` by way of its interpolative decomposition, to the relative
    precision or the rank ``eps_or_k``. ``A`` is about ``U @ diag(S) @ V.conj().T``.
    """
    *_, idx, proj = interp_decomp(A, eps_or_k, rand, rng)
    columns = idx[:proj.shape[0]]
    if not isinstance(A, LinearOperator):
        return id_to_svd(_nm.asarray(A)[:, columns], idx, proj)
    x = _nm.zeros(A.shape[1], dtype=A.dtype)
    chosen = []
    for j in columns.tolist():
        x[j] = 1.0
        chosen.append(_nm.asarray(A.matvec(x)))
        x[j] = 0.0
    return id_to_svd(_nm.stack(chosen, axis=1), idx, proj)


def estimate_rank(A, eps, rng=None):
    """An estimate of the rank of ``A`` to the relative precision ``eps``, for an array typically about 8 too high."""
    rng = default_rng(rng)
    A, real = _matrix(A)
    if isinstance(A, LinearOperator):
        return _row_space(A, real, min(A.shape), eps, rng).shape[0]
    rank, _ = _sketch(A, real, eps, rng)
    return min(A.shape) if rank is None else rank
