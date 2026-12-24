"""Assignment problems of ``scipy.optimize``."""

import warnings as _warnings
from operator import index as _index

import numers as _nm

from .._sciers import _optimize
from . import _base

__all__ = ["linear_sum_assignment", "quadratic_assignment"]


def linear_sum_assignment(cost_matrix, maximize=False):
    """The row and column indices of the assignment with the least total cost, or the greatest with ``maximize``.

    Each row gets a column of its own, or each column a row where there are fewer columns. The rows are in ascending
    order. An entry of ``inf`` (``-inf`` with ``maximize``) is a pair that is not allowed.
    """
    cost = _nm.asarray(cost_matrix)
    if cost.dtype.kind not in "biuf":
        raise TypeError(f"Cannot cast array data from dtype('{cost.dtype}') to dtype('float64') according to the "
                        "rule 'safe'")
    return _optimize.linear_sum_assignment(cost, bool(maximize))


def _matches(value, n, name):
    """``value`` as a list of pairs of rows of ``A`` and ``B``."""
    if value is None:
        return []
    pairs = _nm.atleast_2d(_nm.asarray(value))
    if pairs.size == 0:
        return []
    message = None
    if pairs.shape[0] > n:
        message = ("can have only as many seeds as there are nodes" if name == "partial_match"
                   else "can have only as many entries as there are nodes")
    elif pairs.shape[1] != 2:
        message = "must have two columns"
    elif pairs.ndim != 2:
        message = "must have exactly two dimensions"
    else:
        pairs = pairs.astype(int).tolist()
        if any(i < 0 or j < 0 for i, j in pairs):
            message = "must contain only positive indices"
        elif any(i >= n or j >= n for i, j in pairs):
            message = "entries must be less than number of nodes"
        elif any(len(set(column)) != len(pairs) for column in zip(*pairs, strict=True)):
            message = "column entries must be unique"
    if message is not None:
        raise ValueError(f"`{name}` {message}")
    return [(i, j) for i, j in pairs]


def quadratic_assignment(A, B, method="faq", options=None):
    """An approximate permutation ``col_ind`` with the least ``sum(A * B[col_ind][:, col_ind])``.

    ``method`` is ``'faq'``, the Fast Approximate QAP algorithm, or ``'2opt'``, which exchanges two entries as long as
    that helps. The options of both are ``maximize``, ``partial_match`` (pairs of a node of ``A`` and one of ``B`` that
    stay matched) and ``rng``. ``'faq'`` also has ``P0``, ``shuffle_input``, ``maxiter`` and ``tol``; ``'2opt'`` also
    has ``partial_guess``, pairs to start from.
    """
    method = method.lower()
    methods = {"faq": _faq, "2opt": _two_opt}
    if method not in methods:
        raise ValueError(f"method {method} must be in {methods}.")
    return methods[method](A, B, **(options or {}))


def _inputs(A, B, partial_match, unknown):
    if unknown:
        _warnings.warn(f"Unknown solver options: {', '.join(map(str, unknown))}", _base.OptimizeWarning, stacklevel=4)
    A, B = _nm.atleast_2d(_nm.asarray(A)), _nm.atleast_2d(_nm.asarray(B))
    if A.shape[0] != A.shape[1]:
        raise ValueError("`A` must be square")
    if B.shape[0] != B.shape[1]:
        raise ValueError("`B` must be square")
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("`A` and `B` must have exactly two dimensions")
    if A.shape != B.shape:
        raise ValueError("`A` and `B` matrices must be of equal size")
    for M in (A, B):
        if M.dtype.kind not in "biuf":
            raise TypeError(f"`A` and `B` must be real, not of dtype {M.dtype}")
    return A, B, _matches(partial_match, A.shape[0], "partial_match")


def _generator(rng):
    """``rng`` as a generator of ``numers.random`` or of NumPy, or a seed for ``default_rng``."""
    return rng if hasattr(rng, "permutation") else _nm.random.default_rng(rng)


def _result(A, B, col_ind, nit):
    return _base.OptimizeResult(col_ind=col_ind, fun=(A * B[col_ind][:, col_ind]).sum(), nit=nit)


def _faq(A, B, maximize=False, partial_match=None, rng=None, P0="barycenter", shuffle_input=False, maxiter=30,
         tol=0.03, **unknown):
    maxiter = _index(maxiter)
    A, B, match = _inputs(A, B, partial_match, unknown)
    if isinstance(P0, str) and P0 not in ("barycenter", "randomized"):
        raise ValueError("Invalid 'P0' parameter string")
    if maxiter <= 0:
        raise ValueError("'maxiter' must be a positive integer")
    if not tol > 0:
        raise ValueError("'tol' must be a positive float")
    rng = _generator(rng)
    free = A.shape[0] - len(match)
    start, random = None, False
    if not isinstance(P0, str):
        start = _nm.atleast_2d(_nm.asarray(P0, dtype=float))
    elif P0 == "randomized":
        start, random = _nm.asarray(rng.uniform(size=(free, free))), True
    order = None
    if shuffle_input:
        seeded = {j for _, j in match}
        order = rng.permutation([j for j in range(A.shape[0]) if j not in seeded]).tolist()
    return _result(A, B, *_optimize.quadratic_assignment_faq(A, B, bool(maximize), match, start, random, order,
                                                             maxiter, float(tol)))


def _two_opt(A, B, maximize=False, rng=None, partial_match=None, partial_guess=None, **unknown):
    rng = _generator(rng)
    A, B, match = _inputs(A, B, partial_match, unknown)
    n = A.shape[0]
    if n == 0 or len(match) == n:
        return _result(A, B, _nm.asarray([j for _, j in match], dtype=int), 0)
    # A match overrides a guess; what neither gives is random.
    fixed = dict(match)
    perm = {**dict(_matches(partial_guess, n, "partial_guess")), **fixed}
    taken = set(perm.values())
    rows = [i for i in range(n) if i not in perm]
    columns = [j for j in range(n) if j not in taken]
    if len(rows) != len(columns):
        raise ValueError("`partial_guess` and `partial_match` give two nodes of `A` the same node of `B`")
    perm.update(zip(rows, rng.permutation(columns).tolist() if rows else [], strict=True))
    return _result(A, B, *_optimize.quadratic_assignment_2opt(A, B, [perm[i] for i in range(n)],
                                                              [i in fixed for i in range(n)], bool(maximize)))
