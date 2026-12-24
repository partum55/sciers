"""Functions of sparse matrices and linear operators: exponentials, powers and norms."""

import warnings

import numers as np

from ..._sciers import _sparse_iterative as _core
from ...linalg import expm as _dense_expm
from ...linalg import solve as _dense_solve
from .._base import SparseEfficiencyWarning, issparse
from .._construct import eye_array
from .._csr import csr_array
from .._extract import tril
from .._sputils import _todata, isintlike
from ._interface import LinearOperator, _native, aslinearoperator

__all__ = ["expm", "expm_multiply", "funm_multiply_krylov", "is_sptriangular", "matrix_power", "norm", "onenormest",
           "spbandwidth"]


def _signs(n):
    return np.random.randint(0, 2, size=n) * 2 - 1


def onenormest(A, t=2, itmax=5, compute_v=False, compute_w=False):
    """Compute a lower bound of the 1-norm of a sparse array."""
    A = aslinearoperator(A)
    if A.shape[0] != A.shape[1]:
        raise ValueError("expected the operator to act like a square matrix")
    est, v, w = _core.onenormest(_native(aslinearoperator(A)), int(t), int(itmax), _signs)
    est = np.float64(est)
    if not (compute_v or compute_w):
        return est
    return (est,) + ((v,) if compute_v else ()) + ((w,) if compute_w else ())


def _trace_estimate(A, m3):
    """Hutch++: an estimate of the trace of an operator from ``3 m3`` products."""
    rng = np.random.default_rng()
    n = A.shape[-1]
    S = rng.choice([-1.0, +1.0], [n, m3])
    Q, _ = np.linalg.qr(A.matmat(S))
    trQAQ = np.trace(Q.conj().T @ A.matmat(Q))
    G = rng.choice([-1.0, +1.0], [n, m3])
    right = G - Q @ (Q.conj().T @ G)
    trGAG = np.trace(right.conj().T @ A.matmat(right))
    return trQAQ + trGAG / m3


def expm_multiply(A, B, start=None, stop=None, num=None, endpoint=None, traceA=None):
    """Compute the action of the matrix exponential of A on B."""
    interval = not all(arg is None for arg in (start, stop, num, endpoint))
    if len(A.shape) != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("expected A to be like a square matrix")
    sparse = type(B) if issparse(B) else None
    B = B.toarray() if sparse else np.asarray(B)
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"shapes of matrices A {A.shape} and B {B.shape} are incompatible")
    if B.ndim not in (1, 2):
        raise ValueError("expected B to be like a matrix or a vector")
    op = aslinearoperator(A)
    if traceA is None and isinstance(A, LinearOperator):
        warnings.warn("Trace of LinearOperator not available, it will be estimated. Provide `traceA` to ensure performance.",
             stacklevel=2)
        traceA = _trace_estimate(A, m3=5 if interval else 1)
    if traceA is not None:
        traceA = complex(traceA)
        traceA = traceA.real, traceA.imag

    times = None
    if interval:
        options = {"retstep": True}
        if num is not None:
            options["num"] = num
        if endpoint is not None:
            options["endpoint"] = endpoint
        samples, step = np.linspace(start, stop, **options)
        if len(samples) < 2:
            raise ValueError("at least two time points are required")
        times = float(samples[0]), float(step), len(samples)

    X = _core.expm_multiply(_native(op), B, times, traceA, _signs)
    dtype = np.result_type(op.dtype, B.dtype, *([float] if interval else []))
    if dtype.kind in "biu":
        dtype = np.dtype(float)
    if X.dtype.kind == "c" and dtype.kind != "c":
        dtype = np.result_type(dtype, np.complex64)
    X = X.astype(dtype, copy=False)
    return sparse(X) if sparse and not interval else X


def funm_multiply_krylov(f, A, b, *, assume_a="general", t=1.0, atol=0.0, rtol=1e-6, restart_every_m=None,
                         max_restarts=20):
    """A restarted Krylov method for evaluating ``y = f(tA) b``."""
    name = "scipy.sparse.linalg.funm_multiply_krylov"
    if assume_a not in {"hermitian", "general", "her", "gen"}:
        raise ValueError(f"{name}: {assume_a} is not a recognized matrix structure")
    if len(b.shape) != 1:
        raise ValueError(f"{name}: argument 'b' must be a 1D array.")
    n = b.shape[0]
    restart_every_m = min(20, n) if restart_every_m is None else int(restart_every_m)
    max_restarts = int(max_restarts)
    if restart_every_m <= 0:
        raise ValueError(f"{name}: argument 'restart_every_m' must be positive.")
    if max_restarts <= 0:
        raise ValueError(f"{name}: argument 'max_restarts' must be positive.")
    if atol is None or isinstance(atol, str) or atol < 0:
        raise ValueError(f"'{name}' called with invalid `atol`={atol}; "
                         "if set, `atol` must be a real, non-negative number.")
    return _core.funm_multiply_krylov(f, _native(aslinearoperator(A)), np.asarray(b), assume_a.startswith("her"), (complex(t).real, complex(t).imag),
                                      float(atol), float(rtol), restart_every_m, max_restarts)


# -- expm -----------------------------------------------------------------------------------------------------------

def _onenorm(A):
    """The largest sum of magnitudes in a column of a sparse matrix."""
    return max(abs(A).sum(axis=0).flat)


class _Product(LinearOperator):
    """The product of square matrices, which is never formed."""

    def __init__(self, *matrices):
        self._matrices = matrices
        super().__init__(np.result_type(*[A.dtype for A in matrices]), matrices[0].shape)

    def _matmat(self, X):
        for A in reversed(self._matrices):
            X = A.dot(X)
        return X

    _matvec = _matmat

    def _rmatmat(self, X):
        for A in self._matrices:
            X = A.T.conj().dot(X)
        return X

    _rmatvec = _rmatmat


def _onenormest_product(*matrices):
    return onenormest(_Product(*matrices))


def _ell(A, m):
    """A helper function for expm_2009: how many more squarings the degree ``m`` needs."""
    # Coefficients of terms of a generating function series expansion, (2.2) and (2.6) of the 2005 expm paper.
    c = {3: 100800., 5: 10059033600., 7: 4487938430976000., 9: 5914384781877411840000.,
         13: 113250775606021113483283660800000000.}[m]
    # The 1-norm of abs(A) to the power 2m + 1, from products with a vector of ones.
    v = np.ones((A.shape[0], 1))
    M = abs(A).T
    for _ in range(2 * m + 1):
        v = M.dot(v)
    norm = np.max(v)
    if not norm:
        return 0
    alpha = norm / (_onenorm(A) * c)
    return max(int(np.ceil(np.log2(alpha / 2**-53) / (2 * m))), 0)


def _solve_P_Q(U, V):
    """``(V - U)^-1 (V + U)``."""
    from . import _direct
    P, Q = U + V, -U + V
    spsolve = getattr(_direct, "spsolve", None)
    if spsolve is not None:
        return spsolve(Q, P)
    # Until the direct solvers are there, a dense solve.
    return type(Q)(_dense_solve(Q.toarray(), P.toarray()))


def _exp_sinch(a, x):
    """``exp(a) sinh(x) / x`` without cancellation."""
    if abs(x) < 0.0135:
        x2 = x * x
        return np.exp(a) * (1 + (x2 / 6.) * (1 + (x2 / 20.) * (1 + (x2 / 42.))))
    return (np.exp(a + x) - np.exp(a - x)) / (2 * x)


def _square_triangular(X, T, s):
    """``X^(2^s)`` of the approximant ``X`` of an upper triangular ``T``, with the diagonal and the one above it from
    their formulas after each squaring (code fragment 2.1).
    """
    d = T.diagonal()
    t = T.diagonal(1)
    with np.errstate(all="ignore"):
        for i in range(s, -1, -1):
            if i < s:
                X = X.dot(X)
            scale = 2.0 ** -i
            X.setdiag(np.exp(scale * d))
            if i < s:
                a = 0.5 * scale * (d[:-1] + d[1:])
                half = 0.5 * scale * (d[:-1] - d[1:])
                above = [scale * t[k] * _exp_sinch(a[k], half[k]) for k in range(len(t))]
                X.setdiag(np.asarray(above, dtype=X.dtype), k=1)
    return X


def _sparse_expm(A):
    """Algorithm 6.1 of A. H. Al-Mohy and N. J. Higham, "A New Scaling and Squaring Algorithm for the Matrix
    Exponential" (2009), on a sparse matrix.
    """
    triangular = not tril(A, -1).count_nonzero()
    ident = eye_array(A.shape[0], dtype=A.dtype, format=A.format)
    exact = A.shape[0] < 200  # where exact 1-norms are cheaper than estimates
    A2 = A.dot(A)
    A4 = A2.dot(A2)
    A6 = A4.dot(A2)

    def pade(b, *powers):
        U = A.dot(sum((b[2 * i + 3] * P for i, P in enumerate(powers)), b[1] * ident))
        V = sum((b[2 * i + 2] * P for i, P in enumerate(powers)), b[0] * ident)
        return _solve_P_Q(U, V)

    d4 = _onenorm(A4) ** (1 / 4) if exact else _onenormest_product(A2, A2) ** (1 / 4)
    d6 = _onenorm(A6) ** (1 / 6) if exact else _onenormest_product(A2, A2, A2) ** (1 / 6)
    if max(d4, d6) < 1.495585217958292e-2 and _ell(A, 3) == 0:
        return pade((120., 60., 12., 1.), A2)
    d4 = _onenorm(A4) ** (1 / 4)
    if max(d4, d6) < 2.539398330063230e-1 and _ell(A, 5) == 0:
        return pade((30240., 15120., 3360., 420., 30., 1.), A2, A4)
    d6 = _onenorm(A6) ** (1 / 6)
    A8 = A6.dot(A2) if exact else None
    d8 = _onenorm(A8) ** (1 / 8) if exact else _onenormest_product(A4, A4) ** (1 / 8)
    eta_3 = max(d6, d8)
    if eta_3 < 9.504178996162932e-1 and _ell(A, 7) == 0:
        return pade((17297280., 8648640., 1995840., 277200., 25200., 1512., 56., 1.), A2, A4, A6)
    if eta_3 < 2.097847961257068 and _ell(A, 9) == 0:
        b = (17643225600., 8821612800., 2075673600., 302702400., 30270240., 2162160., 110880., 3960., 90., 1.)
        return pade(b, A2, A4, A6, A6.dot(A2) if A8 is None else A8)

    d10 = _onenorm(A4.dot(A6)) ** (1 / 10) if exact else _onenormest_product(A4, A6) ** (1 / 10)
    eta_5 = min(eta_3, max(d8, d10))
    # The smallest s >= 0 with 2^-s eta_5 <= theta_13; 0 for a nilpotent matrix.
    s = 0 if eta_5 == 0 else max(int(np.ceil(np.log2(eta_5 / 4.25))), 0)
    s += _ell(2.0 ** -s * A, 13)
    b = (64764752532480000., 32382376266240000., 7771770303897600., 1187353796428800., 129060195264000.,
         10559470521600., 670442572800., 33522128640., 1323241920., 40840800., 960960., 16380., 182., 1.)
    B, B2, B4, B6 = A * 2.0 ** -s, A2 * 2.0 ** (-2 * s), A4 * 2.0 ** (-4 * s), A6 * 2.0 ** (-6 * s)
    U = B.dot(B6.dot(b[13] * B6 + b[11] * B4 + b[9] * B2) + b[7] * B6 + b[5] * B4 + b[3] * B2 + b[1] * ident)
    V = B6.dot(b[12] * B6 + b[10] * B4 + b[8] * B2) + b[6] * B6 + b[4] * B4 + b[2] * B2 + b[0] * ident
    X = _solve_P_Q(U, V)
    if triangular:
        with warnings.catch_warnings():
            # Setting the diagonals of a compressed matrix is as cheap as it gets here.
            warnings.simplefilter("ignore", SparseEfficiencyWarning)
            return _square_triangular(X, A, s)
    for _ in range(s):
        X = X.dot(X)
    return X


def expm(A):
    """Compute the matrix exponential using Pade approximation."""
    if isinstance(A, (list, tuple)):
        A = np.asarray(A)
    if len(A.shape) != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("expected a square matrix")
    if not issparse(A):
        return _dense_expm(A)
    if A.shape == (0, 0):
        return type(A)(np.zeros([0, 0], dtype=A.dtype))
    if A.shape == (1, 1):
        return type(A)(np.exp(A.toarray()))
    if not np.issubdtype(A.dtype, np.inexact):
        A = A.astype(float)
    if A.format not in ("csr", "csc"):
        A = A.tocsc()
    return _sparse_expm(A)


# -- powers, norms and structure ------------------------------------------------------------------------------------

def matrix_power(A, power):
    """Raise a square matrix to the integer power, `power`."""
    M, N = A.shape
    if M != N:
        raise TypeError("sparse matrix is not square")
    if not isintlike(power):
        raise ValueError("exponent must be an integer")
    power = int(power)
    if power < 0:
        raise ValueError("exponent must be >= 0")
    if power == 0:
        return eye_array(M, dtype=A.dtype)
    if power == 1:
        return A.copy()
    half = matrix_power(A, power // 2)
    return A @ half @ half if power % 2 else half @ half


def _ravel(M):
    return M.toarray().ravel() if issparse(M) else np.asarray(M).ravel()


def norm(x, ord=None, axis=None):
    """Norm of a sparse matrix."""
    if not issparse(x):
        raise TypeError("input is not sparse. use numpy.linalg.norm")
    # The default case first.
    if axis is None and ord in (None, "fro", "f"):
        return np.linalg.norm(_todata(x))
    # DIA format has no .max() or .min().
    if x.format == "dia":
        x = x.tocsr()

    if axis is None:
        axis = tuple(range(x.ndim))
    elif not isinstance(axis, tuple):
        msg = "'axis' must be None, an integer or a tuple of integers"
        try:
            int_axis = int(axis)
        except TypeError as e:
            raise TypeError(msg) from e
        if axis != int_axis:
            raise TypeError(msg)
        axis = (int_axis,)

    nd = x.ndim
    if len(axis) == 2:
        row_axis, col_axis = axis
        if not (-nd <= row_axis < nd and -nd <= col_axis < nd):
            raise ValueError(f"Invalid axis {axis!r} for an array with shape {x.shape!r}")
        if row_axis % nd == col_axis % nd:
            raise ValueError("Duplicate axes given.")
        if ord == 2:
            from . import _eigen
            svds = getattr(_eigen, "svds", None)
            if svds is None:
                raise NotImplementedError("the 2-norm needs `svds`")
            return svds(x, k=1, solver="arpack", rng=None)[1][0]
        if ord == -2:
            raise NotImplementedError
        if ord in (None, "f", "fro"):
            # The order of the axes does not matter for this norm.
            return np.linalg.norm(_todata(x))
        if np.can_cast(x.dtype, float):
            x = x.astype(float, copy=False)
        if ord == 1:
            return abs(x).sum(axis=row_axis).max()
        elif ord == np.inf:
            return abs(x).sum(axis=col_axis).max()
        elif ord == -1:
            return abs(x).sum(axis=row_axis).min()
        elif ord == -np.inf:
            return abs(x).sum(axis=col_axis).min()
        raise ValueError("Invalid norm order for matrices.")
    elif len(axis) == 1:
        a, = axis
        if not (-nd <= a < nd):
            raise ValueError(f"Invalid axis {axis!r} for an array with shape {x.shape!r}")
        if ord == 0:
            return x.count_nonzero(axis=a)
        if np.can_cast(x.dtype, float):
            x = x.astype(float, copy=False)
        if ord == np.inf:
            return _ravel(abs(x).max(axis=a))
        if ord == -np.inf:
            return _ravel(abs(x).min(axis=a))
        if ord == 1:
            return _ravel(abs(x).sum(axis=a))
        if ord in (2, None):
            return _ravel(np.sqrt(abs(x).power(2).sum(axis=a)))
        try:
            ord + 1
        except TypeError as e:
            raise ValueError("Invalid norm order for vectors.") from e
        return np.power(abs(x).power(ord).sum(axis=a), 1 / ord)
    raise ValueError("Improper number of dimensions to norm.")


def is_sptriangular(A):
    """Check if sparse A is in triangular form: ``(lower, upper)``."""
    if not (issparse(A) and A.format in ("csc", "csr", "coo", "dia", "dok", "lil")):
        warnings.warn("is_sptriangular needs sparse and not BSR format. Converting to CSR.", SparseEfficiencyWarning,
             stacklevel=2)
        A = csr_array(A)
    if A.format == "dia":
        return A.offsets.max() <= 0, A.offsets.min() >= 0
    elif A.format == "coo":
        rows, cols = A.coords
        return (cols <= rows).all(), (cols >= rows).all()
    elif A.format == "dok":
        keys = list(A.keys())
        return all(c <= r for r, c in keys), all(c >= r for r, c in keys)
    elif A.format == "lil":
        lower = all(col <= row for row, cols in enumerate(A.rows) for col in cols)
        upper = all(col >= row for row, cols in enumerate(A.rows) for col in cols)
        return lower, upper
    major = np.repeat(np.arange(len(A.indptr) - 1), np.diff(A.indptr))
    minor = A.indices[:A.indptr[-1]]
    before, after = (minor <= major).all(), (minor >= major).all()
    return (before, after) if A.format == "csr" else (after, before)


def spbandwidth(A):
    """Return the lower and upper bandwidth of a 2D numeric array: ``(below, above)``."""
    if not (issparse(A) and A.format in ("csc", "csr", "coo", "dia", "dok")):
        warnings.warn("spbandwidth needs sparse format not LIL and BSR. Converting to CSR.", SparseEfficiencyWarning,
             stacklevel=2)
        A = csr_array(A)
    if A.format == "dia":
        return max(0, -A.offsets.min().item()), max(0, A.offsets.max().item())
    if A.format in ("csc", "csr"):
        gap = np.repeat(np.arange(len(A.indptr) - 1), np.diff(A.indptr)) - A.indices[:A.indptr[-1]]
        if A.format == "csr":
            gap = -gap
    elif A.format == "coo":
        gap = A.coords[1] - A.coords[0]
    else:
        gap = [0, *(c - r for r, c in A.keys())]  # noqa: SIM118 - the keys of a sparse array
        return -min(gap), max(gap)
    return max(-np.min(gap).item(), 0), max(np.max(gap).item(), 0)
