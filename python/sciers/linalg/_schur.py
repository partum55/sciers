"""Schur and QZ decompositions, matrix equations and functions of matrices.

Functions of matrices take stacks of them too, and broadcast the leading axes, where SciPy's do.
"""

import warnings as _warnings

import numers as _nm

from .._sciers import _schur as _rs
from .._signature import signature as _signature
from . import _base
from ._structured import _finite, _over_batch

__all__ = ["cdf2rdf", "coshm", "cosm", "expm_cond", "expm_frechet", "fractional_matrix_power", "funm", "hessenberg",
           "logm", "ordqz", "qz", "rsf2csf", "schur", "signm", "sinhm", "sinm", "solve_continuous_are",
           "solve_continuous_lyapunov", "solve_discrete_are", "solve_discrete_lyapunov", "solve_lyapunov",
           "solve_sylvester", "sqrtm", "tanhm", "tanm"]


class LogmRankWarning(UserWarning):
    """``logm`` of a matrix that is singular or nearly so."""


class LogmExactlySingularWarning(LogmRankWarning):
    """The matrix has an eigenvalue of exactly 0."""


class LogmNearlySingularWarning(LogmRankWarning):
    """The matrix has an eigenvalue of nearly 0."""


def _array(a, check_finite=True):
    a = _nm.asarray(a)
    if check_finite:
        _finite(a)
    return a


def _complex(a):
    return a.astype(_nm.complex64 if a.dtype in (_nm.float32, _nm.complex64) else _nm.complex128)


def _square(a, message="expected square array_like input"):
    a = _nm.asarray(a)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(message)
    return a


# -- decompositions ---------------------------------------------------------------------------------------------------

@_over_batch(("a", 2))
def hessenberg(a, calc_q=False, overwrite_a=False, check_finite=True):
    """``h``, or ``(h, q)`` if ``calc_q``: upper Hessenberg ``h`` with ``a = q @ h @ q.conj().T``."""
    h, q = _rs.hessenberg(_array(a, check_finite), bool(calc_q))
    return (h, q) if calc_q else h


def _arguments(f):
    """How many of the two arguments of a selection function for real Schur forms ``f`` takes."""
    try:
        parameters = _signature(f).parameters.values()
    except (TypeError, ValueError):
        return 2
    if any(p.kind == p.VAR_POSITIONAL for p in parameters):
        return 2
    return min(2, sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in parameters))


_REGIONS = {
    "lhp": lambda w: w.real < 0.0,
    "rhp": lambda w: w.real >= 0.0,
    "iuc": lambda w: abs(w) <= 1.0,
    "ouc": lambda w: abs(w) > 1.0,
}


@_over_batch(("a", 2))
def schur(a, output="real", lwork=None, overwrite_a=False, sort=None, check_finite=True):
    """``(t, z)`` with ``a = z @ t @ z.conj().T``, unitary ``z`` and upper (quasi-)triangular ``t``.

    A real ``a`` with ``output='real'`` gives 2 by 2 blocks for the pairs of complex eigenvalues. ``sort`` moves some
    eigenvalues to the top, and the result is then ``(t, z, sdim)``: ``'lhp'``, ``'rhp'``, ``'iuc'``, ``'ouc'``, or a
    function of an eigenvalue, which for a real ``t`` is given as its real and imaginary parts.
    """
    if output not in ("real", "complex", "r", "c"):
        raise ValueError("argument must be 'real', or 'complex'")
    a = _array(a, check_finite)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("expected square matrix")
    if output in ("complex", "c"):
        a = _complex(a)
    if sort is None:
        t, z, _ = _rs.schur(a, None)
        return t, z
    if callable(sort):
        if a.dtype.kind == "c" or _arguments(sort) < 2:
            real = a.dtype.kind != "c"

            def select(w):
                return [bool(sort(x.real if real else x)) for x in w.tolist()]
        else:
            def select(w):
                return [bool(sort(x.real, x.imag)) for x in w.tolist()]
    elif sort in _REGIONS:
        region = _REGIONS[sort]

        def select(w):
            return [region(x) for x in w.tolist()]
    else:
        raise ValueError("'sort' parameter must either be 'None', or a callable, or one of ('lhp','rhp','iuc','ouc')")
    return _rs.schur(a, select)


@_over_batch(("T", 2), ("Z", 2))
def rsf2csf(T, Z, check_finite=True):
    """The complex Schur form ``(T, Z)`` of a real one."""
    T, Z = _array(T, check_finite), _array(Z, check_finite)
    for name, x in (("Z", Z), ("T", T)):
        if x.ndim != 2 or x.shape[0] != x.shape[1]:
            raise ValueError(f"Input '{name}' must be square.")
    if T.shape[0] != Z.shape[0]:
        raise ValueError(f"Input array shapes must match: Z: {Z.shape} vs. T: {T.shape}")
    return tuple(_rs.rsf2csf(T, Z))


def cdf2rdf(w, v):
    """Complex eigenvalues ``w`` and eigenvectors ``v`` of a real matrix ``x`` as real ``(wr, vr)``.

    ``x @ vr = vr @ wr`` with 2 by 2 blocks on the diagonal of ``wr`` for the conjugate pairs. Pairs may not be
    interleaved. Stacks of ``w`` and ``v`` are taken too.
    """
    w, v = _array(w), _array(v)
    if w.ndim < 1:
        raise ValueError("expected w to be at least 1D")
    if v.ndim < 2:
        raise ValueError("expected v to be at least 2D")
    if v.ndim != w.ndim + 1:
        raise ValueError("expected eigenvectors array to have exactly one dimension more than eigenvalues array")
    if v.shape[-2] != v.shape[-1]:
        raise ValueError("expected v to be a square matrix or stacked square matrices: v.shape[-2] = v.shape[-1]")
    if v.shape[-1] != w.shape[-1]:
        raise ValueError("expected the same number of eigenvalues as eigenvectors")
    return tuple(_rs.cdf2rdf(w, v))


def _pencil(A, B, output, check_finite):
    if output not in ("real", "complex", "r", "c"):
        raise ValueError("argument must be 'real', or 'complex'")
    a, b = _array(A, check_finite), _array(B, check_finite)
    if not (a.ndim == b.ndim == 2 and a.shape[0] == a.shape[1] and a.shape == b.shape):
        raise ValueError("Array dimensions must be square and agree")
    if output in ("complex", "c"):
        a, b = _complex(a), _complex(b)
    return a, b


@_over_batch(("A", 2), ("B", 2))
def qz(A, B, output="real", lwork=None, sort=None, overwrite_a=False, overwrite_b=False, check_finite=True):
    """``(AA, BB, Q, Z)``, the generalized Schur form: ``A = Q @ AA @ Z.conj().T``, ``B = Q @ BB @ Z.conj().T``.

    ``BB`` is upper triangular with a diagonal that is not negative, ``AA`` upper (quasi-)triangular.
    """
    if sort is not None:
        raise ValueError("The 'sort' input of qz() has to be None and will be removed in a future release. "
                         "Use ordqz instead.")
    return tuple(_rs.qz(*_pencil(A, B, output, check_finite)))


def _ratios(alpha, beta):
    """``alpha / beta`` for each, ``None`` where ``beta`` is 0."""
    return [x / y if y != 0 else None for x, y in zip(alpha.tolist(), beta.tolist())]


_PENCIL_REGIONS = {
    "lhp": lambda alpha, beta: [w is not None and w.real < 0.0 for w in _ratios(alpha, beta)],
    "rhp": lambda alpha, beta: [w is not None and w.real > 0.0 for w in _ratios(alpha, beta)],
    "iuc": lambda alpha, beta: [w is not None and abs(w) < 1.0 for w in _ratios(alpha, beta)],
    "ouc": lambda alpha, beta: [x != 0 if w is None else abs(w) > 1.0
                                for x, w in zip(alpha.tolist(), _ratios(alpha, beta))],
}


@_over_batch(("A", 2), ("B", 2))
def ordqz(A, B, sort="lhp", output="real", overwrite_a=False, overwrite_b=False, check_finite=True):
    """``(AA, BB, alpha, beta, Q, Z)``: ``qz`` with the selected eigenvalues ``alpha / beta`` at the top.

    ``sort`` is ``'lhp'``, ``'rhp'``, ``'iuc'``, ``'ouc'``, or a function of the arrays ``alpha`` and ``beta`` that
    gives an array of booleans.
    """
    a, b = _pencil(A, B, output, check_finite)
    if callable(sort):
        def select(alpha, beta):
            return [bool(x) for x in _nm.asarray(sort(alpha, beta)).ravel().tolist()]
    elif sort in _PENCIL_REGIONS:
        select = _PENCIL_REGIONS[sort]
    else:
        raise ValueError("sort parameter must be None, a callable, or one of ('lhp','rhp','iuc','ouc')")
    return tuple(_rs.ordqz(a, b, select))


# -- matrix equations -------------------------------------------------------------------------------------------------

@_over_batch(("a", 2), ("b", 2), ("q", 2))
def solve_sylvester(a, b, q):
    """The ``x`` with ``a @ x + x @ b = q``."""
    return _rs.solve_sylvester(_array(a), _array(b), _array(q))


def _equation(a, q):
    a, q = _nm.atleast_2d(_array(a)), _nm.atleast_2d(_array(q))
    for name, x in (("a", a), ("q", q)):
        if x.shape[-1] != x.shape[-2]:
            raise ValueError(f"Matrix {name} should be square.")
    if a.shape != q.shape:
        raise ValueError("Matrix a and q should have the same shape.")
    return a, q


@_over_batch(("a", 2), ("q", 2))
def solve_continuous_lyapunov(a, q):
    """The ``x`` with ``a @ x + x @ a.conj().T = q``."""
    x, perturbed = _rs.solve_continuous_lyapunov(*_equation(a, q))
    if perturbed:
        _warnings.warn('Input "a" has an eigenvalue pair whose sum is very close to or exactly zero. The solution is '
                       "obtained via perturbing the coefficients.", RuntimeWarning, stacklevel=2)
    return x


solve_lyapunov = solve_continuous_lyapunov


@_over_batch(("a", 2), ("q", 2))
def solve_discrete_lyapunov(a, q, method=None):
    """The ``x`` with ``a @ x @ a.conj().T - x + q = 0``.

    ``method`` is ``'direct'``, a system of order ``n * n``, or ``'bilinear'``, through a continuous equation; the
    latter is the default from ``n = 10``.
    """
    a, q = _equation(a, q)
    if method is None:
        method = "bilinear" if a.shape[0] >= 10 else "direct"
    if method.lower() not in ("direct", "bilinear"):
        raise ValueError(f"Unknown solver {method}")
    return _rs.solve_discrete_lyapunov(a, q, method.lower() == "bilinear")


def _singular(a):
    """Whether the square matrix ``a`` is numerically singular."""
    smallest = _nm.linalg.svdvals(a)[-1]
    return smallest == 0.0 or smallest < 2.220446049250313e-16 * _nm.linalg.norm(a, 1)


@_over_batch(("a", 2), ("b", 2), ("q", 2), ("r", 2), ("e", 2), ("s", 2))
def _are(a, b, q, r, e, s, discrete, balanced):
    for name, x in (("a", a), ("q", q), ("r", r)):
        if x.shape[0] != x.shape[1]:
            raise ValueError(f"Matrix {name} should be square.")
    m, n = b.shape
    if m != a.shape[0]:
        raise ValueError("Matrix a and b should have the same number of rows.")
    if m != q.shape[0]:
        raise ValueError("Matrix a and q should have the same shape.")
    if n != r.shape[0]:
        raise ValueError("Matrix b and r should have the same number of cols.")
    for name, x in (("q", q), ("r", r)):
        size = _nm.linalg.norm(x, 1)
        if _nm.linalg.norm(x - x.conj().T, 1) > _nm.spacing(size) * 100:
            raise ValueError(f"Matrix {name} should be symmetric/hermitian.")
    if not discrete and _singular(r):
        raise ValueError("Matrix r is numerically singular.")
    if e is not None:
        if e.shape[0] != e.shape[1]:
            raise ValueError("Matrix e should be square.")
        if m != e.shape[0]:
            raise ValueError("Matrix a and e should have the same shape.")
        if _singular(e):
            raise ValueError("Matrix e is numerically singular.")
    if s is not None and s.shape != b.shape:
        raise ValueError("Matrix b and s should have the same shape.")
    return _rs.solve_are(discrete, a, b, q, r, e, s, balanced)


def _riccati(a, b, q, r, e, s, discrete, balanced):
    a, b, q, r, e, s = (None if x is None else _nm.atleast_2d(_array(x)) for x in (a, b, q, r, e, s))
    return _are(a, b, q, r, e, s, discrete, bool(balanced))


def solve_continuous_are(a, b, q, r, e=None, s=None, balanced=True):
    """The stabilizing ``x`` of the continuous-time algebraic Riccati equation.

    ``e^H x a + a^H x e - (e^H x b + s) r^-1 (b^H x e + s^H) + q = 0``, with ``e`` the identity and ``s`` zero by
    default. ``balanced`` scales the problem first.
    """
    return _riccati(a, b, q, r, e, s, False, balanced)


def solve_discrete_are(a, b, q, r, e=None, s=None, balanced=True):
    """The stabilizing ``x`` of the discrete-time algebraic Riccati equation.

    ``a^H x a - e^H x e - (a^H x b + s) (r + b^H x b)^-1 (b^H x a + s^H) + q = 0``, with ``e`` the identity and ``s``
    zero by default. ``balanced`` scales the problem first.
    """
    return _riccati(a, b, q, r, e, s, True, balanced)


# -- functions of matrices --------------------------------------------------------------------------------------------

def sqrtm(A):
    """The principal square root of a square matrix, or of each in a stack."""
    # numers has no long doubles.
    long = getattr(getattr(A, "dtype", None), "char", "")
    if long in ("g", "G"):
        A = A.astype(long.replace("g", "d").replace("G", "D"))
    a = _nm.asarray(A)
    if a.size == 1 and a.ndim < 2:
        a = a.reshape(1, 1)
    if a.ndim < 2:
        raise _base.LinAlgError("The input array must be at least two-dimensional")
    if a.shape[-1] != a.shape[-2]:
        raise _base.LinAlgError("Last 2 dimensions of the array must be square")
    batch = a.shape[:-2]
    if not a.size:
        return _nm.zeros_like(a, dtype=_rs.sqrtm(_nm.eye(2, dtype=a.dtype))[0].dtype)
    found = [_rs.sqrtm(a[index]) for index in _nm.ndindex(*batch)]
    # One element is its own root, and SciPy says nothing of it.
    message = None
    if a.shape[-1] > 1 and any(singular for _, singular, _ in found):
        message = "Matrix is singular. The result might be inaccurate or the array might not have a square root."
    elif any(ill for _, _, ill in found):
        message = "Matrix is ill-conditioned. The result might be inaccurate or the array might not have a square root."
    if message:
        _warnings.warn(message, _base.LinAlgWarning, stacklevel=2)
    if not batch:
        return found[0][0]
    out = _nm.stack([x for x, _, _ in found])
    return out.reshape(a.shape)


@_over_batch(("A", 2))
def logm(A):
    """The principal logarithm of a square matrix."""
    a = _square(A, "expected a square matrix")
    x, singular, nearly, error = _rs.logm(a)
    if singular:
        _warnings.warn("The logm input matrix is exactly singular.", LogmExactlySingularWarning, stacklevel=2)
    elif nearly:
        _warnings.warn("The logm input matrix may be nearly singular.", LogmNearlySingularWarning, stacklevel=2)
    if a.size and not error < 1000 * 2.220446049250313e-16:
        _warnings.warn(f"logm result may be inaccurate, approximate err = {error}", RuntimeWarning, stacklevel=2)
    return x


@_over_batch(("A", 2))
def funm(A, func, disp=True):
    """``func`` of a square matrix, by the method of Schur and Parlett.

    ``func`` is given the eigenvalues as a complex array. With ``disp=False`` the result is ``(F, errest)``; with it, a
    message is printed where the estimated error is large.
    """
    a = _square(A)
    x, error = _rs.funm(a, func)
    if not disp:
        return x, error
    if error > 1000 * _tolerance(x):
        print("funm result may be inaccurate, approximate err =", error)
    return x


def _tolerance(x):
    return 1.1920928955078125e-07 if x.dtype in (_nm.float32, _nm.complex64) else 2.220446049250313e-16


@_over_batch(("A", 2))
def signm(A):
    """The sign function of a square matrix."""
    a = _square(A)
    x, error = _rs.signm(a)
    if not error < 1000 * _tolerance(x):
        print("signm result may be inaccurate, approximate err =", error)
    return x


@_over_batch(("A", 2))
def fractional_matrix_power(A, t):
    """``A`` to the power ``t``."""
    return _rs.fractional_matrix_power(_square(A), float(t))


@_over_batch(("A", 2))
def cosm(A):
    """The cosine of a square matrix."""
    return _rs.cosm(_square(A))


@_over_batch(("A", 2))
def sinm(A):
    """The sine of a square matrix."""
    return _rs.sinm(_square(A))


@_over_batch(("A", 2))
def tanm(A):
    """The tangent of a square matrix."""
    return _rs.tanm(_square(A))


@_over_batch(("A", 2))
def coshm(A):
    """The hyperbolic cosine of a square matrix."""
    return _rs.coshm(_square(A))


@_over_batch(("A", 2))
def sinhm(A):
    """The hyperbolic sine of a square matrix."""
    return _rs.sinhm(_square(A))


@_over_batch(("A", 2))
def tanhm(A):
    """The hyperbolic tangent of a square matrix."""
    return _rs.tanhm(_square(A))


@_over_batch(("A", 2), ("E", 2))
def expm_frechet(A, E, method=None, compute_expm=True, check_finite=True):
    """``(expm(A), L)``, or ``L`` alone: the derivative ``L`` of the exponential at ``A`` in the direction ``E``."""
    a, e = _array(A, check_finite), _array(E, check_finite)
    a = _square(a, "expected A to be a square matrix")
    e = _square(e, "expected E to be a square matrix")
    if a.shape != e.shape:
        raise ValueError("expected A and E to be the same shape")
    if method not in (None, "SPS", "blockEnlarge"):
        raise ValueError(f"Unknown implementation {method}")
    x, derivative = _rs.expm_frechet(a, e, method == "blockEnlarge")
    return (x, derivative) if compute_expm else derivative


@_over_batch(("A", 2))
def expm_cond(A, check_finite=True):
    """The relative condition number of the exponential at ``A``, in the Frobenius norm."""
    return _rs.expm_cond(_square(_array(A, check_finite), "expected a square matrix"))[()]
