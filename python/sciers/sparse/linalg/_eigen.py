"""A few eigenvalues or singular values."""

import math
import warnings

import numers as np

from ..._sciers import _sparse_eigen as _core
from ...linalg import LinAlgError, eig, eigh, lu_factor, lu_solve
from .._base import issparse
from .._construct import _check_random_state, _transition_to_rng, eye_array
from ._direct import splu
from ._interface import LinearOperator, _native, aslinearoperator
from ._iterative import gmres

__all__ = ["ArpackError", "ArpackNoConvergence", "eigs", "eigsh", "lobpcg", "svds"]

# What ARPACK's ``info`` means, for the errors that can happen here.
_ERRORS = {-9: "Starting vector is zero."}


class ArpackError(RuntimeError):
    """ARPACK error."""

    def __init__(self, info, infodict=None):
        msg = (_ERRORS if infodict is None else infodict).get(info, "Unknown error")
        super().__init__(f"ARPACK error {info}: {msg}")


class ArpackNoConvergence(ArpackError):
    """The iteration did not converge. What did is in the attributes ``eigenvalues`` and ``eigenvectors``."""

    def __init__(self, msg, eigenvalues, eigenvectors):
        ArpackError.__init__(self, -1, {-1: msg})
        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors


def _dense(x):
    """A NumPy array, or one of numers, as one of numers; anything else as it is."""
    if x is not None and hasattr(x, "__array__") and not issparse(x) and not hasattr(x, "matvec"):
        return np.asarray(x)
    return x


# -- the inverses that shift-invert and generalized problems take ---------------------------------------------------------

def _lu_inverse(M):
    lu = lu_factor(M)
    return LinearOperator(M.shape, matvec=lambda x: lu_solve(lu, x), dtype=M.dtype)


def _splu_inverse(M, hermitian):
    if M.format == "csr" and hermitian and not np.issubdtype(M.dtype, np.complexfloating):
        M = M.T
    else:
        M = M.tocsc()
    solve = splu(M).solve
    return LinearOperator(M.shape, matvec=lambda x: solve(x), dtype=M.dtype)


def _gmres_inverse(M, dtype, tol, name):
    """Solves with ``M`` by GMRES; ``tol`` of 0 stands for the precision of the machine."""
    if tol <= 0:
        tol = 2 * np.finfo(dtype).eps

    def solve(b):
        b = np.asarray(b)
        x, info = gmres(M, b, rtol=max(tol, 1000 * math.sqrt(b.size) * np.finfo(b.dtype).eps), atol=0)
        if info != 0:
            raise ValueError(f"Error in inverting {name}: function gmres did not converge (info = {info}).")
        return x

    return LinearOperator(M.shape, matvec=solve, dtype=dtype)


def _inverse(M, hermitian=False, tol=0):
    if issparse(M):
        return _splu_inverse(M, hermitian)
    if isinstance(M, np.ndarray):
        return _lu_inverse(M)
    dtype = getattr(M, "dtype", None)
    if dtype is None:
        dtype = (M @ np.zeros(M.shape[1])).dtype
    return _gmres_inverse(M, dtype, tol, "M")


def _shifted_inverse(A, M, sigma, hermitian=False, tol=0):
    """The inverse of ``A - sigma M``, and the shift that it has.

    A shift on an eigenvalue, or next to it, leaves a matrix that is singular but for rounding. Its inverse is so large in
    one direction that the rest of the Krylov space is rounding, and wrong pairs would seem to have converged. The
    shift then moves away a little; the eigenvalues are found from the shift that was used, so they stay the same.
    """
    solve = _factored_shift(A, M, sigma, hermitian, tol)
    matrices = [x for x in (A, M) if x is not None]
    if not all(issparse(x) or isinstance(x, np.ndarray) for x in matrices):
        return solve, sigma  # GMRES finds no inverse of a singular matrix
    sizes = [float(np.asarray(abs(x).sum(axis=0)).max()) for x in matrices]
    size = sizes[0] + abs(sigma) * (1 if M is None else sizes[1])
    dtype = np.result_type(solve.dtype, np.float32)  # also where the matrices are of integers
    b = np.asarray(np.random.default_rng(0).standard_normal(A.shape[0])).astype(dtype)
    x = np.asarray(solve.matvec(b))
    if np.linalg.norm(x) * size <= 1e7 * np.linalg.norm(b):  # not where it is inf or NaN
        return solve, sigma
    sigma = sigma + 1.5e-7 * (size / (1 if M is None else sizes[1] or 1) or 1)
    return _factored_shift(A, M, sigma, hermitian, tol), sigma


def _factored_shift(A, M, sigma, hermitian, tol):
    """The inverse of ``A - sigma M`` as it is."""
    if sigma == 0:
        return _inverse(A, hermitian, tol)
    matrix = issparse(A) or isinstance(A, np.ndarray)
    if M is None:
        if isinstance(A, np.ndarray):
            if not np.issubdtype(A.dtype, np.complexfloating) and np.imag(sigma) != 0:
                A = A + 0j
            return _lu_inverse(A - sigma * np.eye(A.shape[0], dtype=A.dtype))
        if issparse(A):
            return _splu_inverse(A - sigma * eye_array(A.shape[0]), hermitian)
    elif matrix and (issparse(M) or isinstance(M, np.ndarray)):
        if isinstance(A, np.ndarray) or isinstance(M, np.ndarray):
            return _lu_inverse(np.asarray((A.toarray() if issparse(A) else A)
                                          - sigma * (M.toarray() if issparse(M) else M)))
        return _splu_inverse(A - sigma * M, hermitian)
    A = aslinearoperator(A)
    M = None if M is None else aslinearoperator(M)

    def shifted(x):
        return A.matvec(x) - sigma * (x if M is None else M.matvec(x))

    dtype = shifted(np.zeros(A.shape[1])).dtype
    return _gmres_inverse(LinearOperator(A.shape, matvec=shifted, dtype=dtype), dtype, tol, "[A-sigma*M]")


def _single(x):
    return x is not None and (issparse(x) or isinstance(x, np.ndarray)) and x.dtype.name in ("float32", "complex64")


def _in_double(solver, arguments):
    """Shift-invert of matrices of single precision, computed in double: next to an eigenvalue the factors of single
    precision have too little left of the rest of the spectrum. The results are of single precision, as SciPy's."""
    for name in ("A", "M"):
        if (x := arguments[name]) is not None:
            arguments[name] = x.astype(np.result_type(x.dtype, np.float64))
    found = solver(**arguments)

    def narrow(x):
        return x.astype(np.complex64 if x.dtype.kind == "c" else np.float32)

    return tuple(map(narrow, found)) if arguments["return_eigenvectors"] else narrow(found)


# -- eigs and eigsh -------------------------------------------------------------------------------------------------------

def _operand(x):
    return None if x is None else _native(aslinearoperator(x))


def _solve(symmetric, A, k, which, M, solve, sigma, mode, imaginary, v0, ncv, maxiter, tol, return_eigenvectors, rng):
    n = A.shape[0]
    if maxiter is not None and maxiter <= 0:
        raise ValueError(f"maxiter must be positive, maxiter={maxiter}")
    tp = "d" if getattr(A, "dtype", None) is None else np.dtype(A.dtype).char
    if tp not in "fdFD":
        if not np.can_cast(tp, "d"):
            raise ValueError("matrix type must be 'f', 'd', 'F', or 'D'")
        tp = "d"
    if v0 is None:
        generator = rng if hasattr(rng, "uniform") else np.random.default_rng(rng)
        v0 = np.asarray(generator.uniform(low=-1.0, high=1.0, size=n)).astype(tp)
    else:
        v0 = np.array(v0, dtype=tp).ravel()
        if v0.size != n:
            raise ValueError(f"v0 must have {n} elements")
        if not np.any(v0):
            raise ArpackError(-9)
    sigma = None if sigma is None else (float(np.real(sigma)), float(np.imag(sigma)))
    w, v, converged, iterations = _core.eigen(
        symmetric, _operand(A), k, which, _operand(M), _operand(solve), sigma, mode, imaginary, v0,
        None if ncv is None else max(int(ncv), 0), None if maxiter is None else int(maxiter), float(tol),
        not return_eigenvectors)
    if not converged:
        msg = f"No convergence ({iterations} iterations, {w.size}/{k} eigenvectors converged)"
        raise ArpackNoConvergence(msg, w, v)
    return (w, v) if return_eigenvectors else w


def _check(A, M):
    if (ndim := len(A.shape)) > 2:
        raise ValueError(f"{ndim}-dimensional `A` is unsupported, expected 2-D.")
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"expected square matrix (shape={A.shape})")
    if M is not None:
        if M.shape != A.shape:
            raise ValueError(f"wrong M dimensions {M.shape}, should be {A.shape}")
        dtypes = getattr(M, "dtype", None), getattr(A, "dtype", None)
        if None not in dtypes and np.dtype(dtypes[0]).char.lower() != np.dtype(dtypes[1]).char.lower():
            warnings.warn("M does not have the same type precision as A. This may adversely affect ARPACK convergence",
                          stacklevel=3)


def eigs(A, k=6, M=None, sigma=None, which="LM", v0=None, ncv=None, maxiter=None, tol=0, return_eigenvectors=True,
         Minv=None, OPinv=None, OPpart=None, rng=None):
    """``k`` eigenvalues and eigenvectors of the square matrix ``A``, or of ``A x = w M x``.

    Parameters
    ----------
    A : array, sparse array or LinearOperator
        A real or complex square matrix.
    k : int, optional
        How many, less than ``n - 1``.
    M : array, sparse array or LinearOperator, optional
        Hermitian positive definite, or semidefinite if `sigma` is given.
    sigma : real or complex, optional
        Find the eigenvalues near `sigma`, by shift-invert.
    which : {'LM', 'SM', 'LR', 'SR', 'LI', 'SI'}, optional
        Which eigenvalues: with `sigma`, of the shifted and inverted ones.
    v0 : array, optional
        The starting vector; random by default.
    ncv : int, optional
        The vectors of the Krylov basis, more than ``k + 1``; ``min(n, max(2 * k + 1, 20))`` by default.
    maxiter : int, optional
        The most restarts, ``10 * n`` by default.
    tol : float, optional
        The relative accuracy; 0 for that of the machine.
    return_eigenvectors : bool, optional
        Whether to give the eigenvectors too.
    Minv : array, sparse array or LinearOperator, optional
        The inverse of `M`.
    OPinv : array, sparse array or LinearOperator, optional
        The inverse of ``A - sigma * M``.
    OPpart : {'r', 'i'}, optional
        For a real `A` and a complex `sigma`: the real or imaginary part of the inverse is iterated.
    rng : numpy.random.Generator or seed, optional
        For the starting vector.

    Returns
    -------
    w : array
        The eigenvalues.
    v : array
        The eigenvectors in the columns, if `return_eigenvectors`.

    Raises
    ------
    ArpackNoConvergence
        If not all converge; it holds those that did.
    """
    A, M = _dense(A), _dense(M)
    if sigma is not None and OPinv is None and _single(A) and (M is None or _single(M)):
        return _in_double(eigs, dict(locals()))
    _check(A, M)
    return _eigs(False, A, k, M, sigma, which, v0, ncv, maxiter, tol, return_eigenvectors, Minv, OPinv, OPpart, rng)


def _eigs(hermitian, A, k, M, sigma, which, v0, ncv, maxiter, tol, return_eigenvectors, Minv, OPinv, OPpart, rng):
    n = A.shape[0]
    if k <= 0:
        raise ValueError(f"k={k} must be greater than 0.")
    if k >= n - 1:
        warnings.warn("k >= N - 1 for N * N square matrix. Attempting to use scipy.linalg.eig instead.",
                      RuntimeWarning, stacklevel=3)
        if issparse(A):
            raise TypeError("Cannot use scipy.linalg.eig for sparse A with k >= N - 1. Use "
                            "scipy.linalg.eig(A.toarray()) or reduce k.")
        if isinstance(A, LinearOperator):
            raise TypeError("Cannot use scipy.linalg.eig for LinearOperator A with k >= N - 1.")
        if isinstance(M, LinearOperator):
            raise TypeError("Cannot use scipy.linalg.eig for LinearOperator M with k >= N - 1.")
        return eig(A, b=M, right=return_eigenvectors)
    imaginary = False
    if sigma is None:
        if OPinv is not None:
            raise ValueError("OPinv should not be specified with sigma = None.")
        if OPpart is not None:
            raise ValueError("OPpart should not be specified with sigma = None or complex A")
        if M is None:
            if Minv is not None:
                raise ValueError("Minv should not be specified with M = None.")
            solve = None
        else:
            solve = _inverse(M, True, tol) if Minv is None else _dense(Minv)
    else:
        if np.issubdtype(A.dtype, np.complexfloating):
            if OPpart is not None:
                raise ValueError("OPpart should not be specified with sigma=None or complex A")
        elif OPpart is not None and OPpart.lower() == "i":
            if np.imag(sigma) == 0:
                raise ValueError("OPpart cannot be 'i' if sigma is real")
            imaginary = True
        elif OPpart is not None and OPpart.lower() != "r":
            raise ValueError("OPpart must be one of ('r','i')")
        if Minv is not None:
            raise ValueError("Minv should not be specified when sigma isspecified.")
        solve, sigma = _shifted_inverse(A, M, sigma, False, tol) if OPinv is None else (_dense(OPinv), sigma)
    if which not in ("LM", "SM", "LR", "SR", "LI", "SI"):
        raise ValueError("Parameter which must be one of LM SM LR SR LI SI")
    symmetric = hermitian and (sigma is None or bool(np.imag(sigma) == 0))
    return _solve(symmetric, A, k, which, M, solve, sigma, "normal", imaginary, v0, ncv, maxiter, tol,
                  return_eigenvectors, rng)


def eigsh(A, k=6, M=None, sigma=None, which="LM", v0=None, ncv=None, maxiter=None, tol=0, return_eigenvectors=True,
          Minv=None, OPinv=None, mode="normal", rng=None):
    """``k`` eigenvalues and eigenvectors of a real symmetric or complex Hermitian ``A``, or of ``A x = w M x``.

    Parameters
    ----------
    A : array, sparse array or LinearOperator
        Real symmetric or complex Hermitian; positive definite for ``mode='buckling'``.
    k : int, optional
        How many, less than ``n``.
    M : array, sparse array or LinearOperator, optional
        Positive definite; semidefinite if `sigma` is given; indefinite in buckling mode.
    sigma : float, optional
        Find the eigenvalues near `sigma`, by shift-invert.
    which : {'LM', 'SM', 'LA', 'SA', 'BE'}, optional
        Which eigenvalues: with `sigma`, of the transformed ones. ``'BE'`` takes half from each end.
    v0, ncv, maxiter, tol, return_eigenvectors, Minv, OPinv, rng
        As in `eigs`; `ncv` has to be more than `k`.
    mode : {'normal', 'buckling', 'cayley'}, optional
        The transformation of shift-invert, for a real `A`.

    Returns
    -------
    w : array
        The eigenvalues, ascending if the eigenvectors are asked for.
    v : array
        The eigenvectors in the columns, if `return_eigenvectors`.

    Raises
    ------
    ArpackNoConvergence
        If not all converge; it holds those that did.
    """
    A, M = _dense(A), _dense(M)
    if sigma is not None and OPinv is None and _single(A) and (M is None or _single(M)):
        return _in_double(eigsh, dict(locals()))
    _check(A, M)
    if np.issubdtype(A.dtype, np.complexfloating):
        if mode != "normal":
            raise ValueError(f"mode={mode} cannot be used with complex matrix A")
        if which == "BE":
            raise ValueError("which='BE' cannot be used with complex matrix A")
        which = {"LA": "LR", "SA": "SR"}.get(which, which)
        found = _eigs(True, A, k, M, sigma, which, v0, ncv, maxiter, tol, return_eigenvectors, Minv, OPinv, None, rng)
        return (found[0].real, found[1]) if return_eigenvectors else found.real

    n = A.shape[0]
    if k <= 0:
        raise ValueError("k must be greater than 0.")
    if k >= n:
        warnings.warn("k >= N for N * N square matrix. Attempting to use scipy.linalg.eigh instead.",
                      RuntimeWarning, stacklevel=2)
        if issparse(A):
            raise TypeError("Cannot use scipy.linalg.eigh for sparse A with k >= N. Use "
                            "scipy.linalg.eigh(A.toarray()) or reduce k.")
        if isinstance(A, LinearOperator):
            raise TypeError("Cannot use scipy.linalg.eigh for LinearOperator A with k >= N.")
        if isinstance(M, LinearOperator):
            raise TypeError("Cannot use scipy.linalg.eigh for LinearOperator M with k >= N.")
        return eigh(A, b=M, eigvals_only=not return_eigenvectors)

    if sigma is None:
        if OPinv is not None:
            raise ValueError("OPinv should not be specified with sigma = None.")
        if M is None:
            if Minv is not None:
                raise ValueError("Minv should not be specified with M = None.")
            solve = None
        else:
            solve = _inverse(M, True, tol) if Minv is None else _dense(Minv)
        mode = "normal"
    else:
        if Minv is not None:
            raise ValueError("Minv should not be specified when sigma is specified.")
        if mode not in ("normal", "buckling", "cayley"):
            raise ValueError(f"unrecognized mode '{mode}'")
        solve, sigma = _shifted_inverse(A, M, sigma, True, tol) if OPinv is None else (_dense(OPinv), sigma)
    if which not in ("LM", "SM", "LA", "SA", "BE"):
        raise ValueError("which must be one of LM SM LA SA BE")
    return _solve(True, A, k, which, M, solve, sigma, mode, False, v0, ncv, maxiter, tol, return_eigenvectors, rng)


# -- lobpcg ---------------------------------------------------------------------------------------------------------------

def lobpcg(A, X, B=None, M=None, Y=None, tol=None, maxiter=None, largest=True, verbosityLevel=0,
           retLambdaHistory=False, retResidualNormsHistory=False, restartControl=20):
    """The largest or smallest eigenvalues of ``A x = w B x`` for a Hermitian ``A``, by the locally optimal block
    preconditioned conjugate gradient method.

    Parameters
    ----------
    A : array, sparse array, LinearOperator or callable
        Hermitian, of shape ``(n, n)``.
    X : array
        The first guess of the eigenvectors, of shape ``(n, k)``.
    B : array, sparse array, LinearOperator or callable, optional
        Hermitian positive definite.
    M : array, sparse array, LinearOperator or callable, optional
        The preconditioner, an approximation of the inverse of `A`.
    Y : array, optional
        The iterations stay orthogonal to its columns.
    tol : float, optional
        The norm of the residual to reach, ``n * sqrt(eps)`` by default.
    maxiter : int, optional
        The most iterations, 20 by default.
    largest : bool, optional
        The largest eigenvalues, else the smallest.
    verbosityLevel : int, optional
        Above 0, progress is printed.
    retLambdaHistory, retResidualNormsHistory : bool, optional
        Whether to give the eigenvalues and the norms of the residuals of each iteration.
    restartControl : int, optional
        Restart when the residuals grow ``2 ** restartControl`` times above the smallest.

    Returns
    -------
    w : array
        The ``k`` eigenvalues.
    v : array
        Their eigenvectors, of shape ``(n, k)``.
    """
    if X is None:
        raise ValueError("The mandatory initial matrix X cannot be None")
    X = np.asarray(X)
    if len(X.shape) != 2:
        raise ValueError("expected rank-2 array for argument X")
    n, k = X.shape
    if not np.issubdtype(X.dtype, np.inexact):
        warnings.warn(f"Data type for argument X is {X.dtype}, which is not inexact, so casted to np.float32.",
                      UserWarning, stacklevel=2)
        X = X.astype(np.float32)
    if Y is not None and len(Y.shape) != 2:
        warnings.warn(f"Expected rank-2 array for argument Y, instead got {len(Y.shape)}, so ignore it and use no "
                      "constraints.", UserWarning, stacklevel=2)
        Y = None
    size_y = 0 if Y is None else Y.shape[1]
    if verbosityLevel:
        print(f"Solving {'standard' if B is None else 'generalized'} eigenvalue problem with"
              f"{'out' if M is None else ''} preconditioning\n\nmatrix size {n}\nblock size {k}\n")
        print("No constraints\n" if Y is None else f"{size_y} constraint{'s' if size_y > 1 else ''}\n")
    dense = n - size_y < 5 * k
    if dense:
        warnings.warn(f"The problem size {n} minus the constraints size {size_y} is too small relative to the block "
                      f"size {k}. Using a dense eigensolver instead of LOBPCG iterations.No output of the history of "
                      "the iterations.", UserWarning, stacklevel=2)

    def operand(m):
        if m is None:
            return None
        if callable(m) and not isinstance(m, LinearOperator):
            # SciPy declares the dtype of X; a complex operator with a real X has to be known as complex here.
            m = LinearOperator((n, n), matvec=m, matmat=m, dtype=np.result_type(X.dtype, np.asarray(m(X)).dtype))
        return _operand(m)

    w, v, lambdas, residuals, messages = _core.lobpcg(
        operand(A), X, operand(B), operand(M), None if Y is None else np.asarray(Y),
        None if tol is None else float(tol), None if maxiter is None else max(int(maxiter), 0), bool(largest),
        int(restartControl), print if verbosityLevel else None)
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=2)
    if dense:
        return w, v
    if verbosityLevel:
        print(f"Final postprocessing eigenvalue(s):\n{w}")
    result = [w, v]
    for history, asked in ((lambdas, retLambdaHistory), (residuals, retResidualNormsHistory)):
        if asked:
            result.append([np.squeeze(np.array(row, dtype=w.dtype)) for row in history])
    return tuple(result)


# -- svds -----------------------------------------------------------------------------------------------------------------

@_transition_to_rng
def svds(A, k=6, ncv=None, tol=0, which="LM", v0=None, maxiter=None, return_singular_vectors=True, solver="arpack",
         rng=None, options=None):
    """The ``k`` largest or smallest singular values and vectors of ``A``, the values ascending.

    Parameters
    ----------
    A : array, sparse array or LinearOperator
        Of shape ``(M, N)``.
    k : int, optional
        How many, less than ``min(M, N)``, or up to it for ``'propack'``.
    ncv : int, optional
        The vectors of the Lanczos basis of ``'arpack'``.
    tol : float, optional
        The relative accuracy; 0 for that of the machine.
    which : {'LM', 'SM'}, optional
        The largest or the smallest.
    v0 : array, optional
        The starting vector, of ``min(M, N)`` elements, or of ``M`` for ``'propack'``.
    maxiter : int, optional
        The most restarts of ``'arpack'`` and iterations of ``'lobpcg'``; the most vectors of ``'propack'``.
    return_singular_vectors : {True, False, 'u', 'vh'}, optional
        Which vectors to give.
    solver : {'arpack', 'lobpcg', 'propack'}, optional
        The method.
    rng : numpy.random.Generator or seed, optional
        For the starting vector.
    options : dict, optional
        Reserved.

    Returns
    -------
    u : array
        The left singular vectors in the columns.
    s : array
        The singular values, which are all that is given if `return_singular_vectors` is False.
    vh : array
        The right singular vectors, conjugated, in the rows.
    """
    solver = str(solver).lower()
    if solver not in ("arpack", "lobpcg", "propack"):
        raise ValueError("solver must be one of {'arpack', 'lobpcg', 'propack'}.")
    if getattr(getattr(A, "dtype", None), "kind", None) == "O":
        raise ValueError("`A` must be of numeric data type.")
    A = aslinearoperator(A)
    if not np.issubdtype(A.dtype, np.number):
        raise ValueError("`A` must be of numeric data type.")
    if math.prod(A.shape) == 0:
        raise ValueError("`A` must not be empty.")
    if A.ndim != 2:
        raise ValueError("Only 2-D input is supported for `A` (a single matrix)")
    short = min(A.shape)
    if int(k) != k or not 0 < k <= (short if solver == "propack" else short - 1):
        raise ValueError("`k` must be an integer satisfying `0 < k < min(A.shape)`.")
    k = int(k)
    if solver == "arpack" and ncv is not None:
        if int(ncv) != ncv or not k < ncv < short:
            raise ValueError("`ncv` must be an integer satisfying `k < ncv < min(A.shape)`.")
        ncv = int(ncv)
    if tol < 0 or not np.isfinite(tol):
        raise ValueError("`tol` must be a non-negative floating point value.")
    which = str(which).upper()
    if which not in ("LM", "SM"):
        raise ValueError("`which` must be in {'LM', 'SM'}.")
    length = A.shape[0] if solver == "propack" else short
    if v0 is not None:
        v0 = np.atleast_1d(v0)
        if not (np.issubdtype(v0.dtype, np.complexfloating) or np.issubdtype(v0.dtype, np.floating)):
            raise ValueError("`v0` must be of floating or complex floating data type.")
        if v0.shape != (length,):
            raise ValueError(f"`v0` must have shape {(length,)}.")
    if maxiter is not None:
        if int(maxiter) != maxiter or maxiter <= 0:
            raise ValueError("`maxiter` must be a positive integer.")
        maxiter = int(maxiter)
    if return_singular_vectors not in (True, False, "vh", "u"):
        raise ValueError("`return_singular_vectors` must be in {True, False, 'u', 'vh'}.")
    rng = _check_random_state(rng)

    if solver == "lobpcg":
        if short < 5 * k:
            warnings.warn(f"The problem size {short} minus the constraints size 0 is too small relative to the block "
                          f"size {k}. Using a dense eigensolver instead of LOBPCG iterations.No output of the history "
                          "of the iterations.", UserWarning, stacklevel=2)
        if v0 is None or k > 1:
            v0 = np.asarray(rng.standard_normal(size=(short, k)))
    elif v0 is None:
        v0 = np.asarray(rng.standard_normal(size=(length,)))
    no_u = return_singular_vectors not in (True, "u")
    no_vh = return_singular_vectors not in (True, "vh")
    u, s, vh, converged, messages = _core.svds(_native(A), k, which == "SM", solver, ncv, float(tol), v0, maxiter,
                                               no_u, no_vh)
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=2)
    if not converged:
        if solver == "propack":
            raise LinAlgError(f"k={k} singular triplets did not converge within kmax={maxiter or max(10 * k, 20)} "
                              "iterations")
        raise ArpackNoConvergence(f"No convergence ({s.size}/{k} eigenvectors converged)", s, np.zeros((short, 0)))
    if return_singular_vectors is False:
        return s
    return u, s, vh
