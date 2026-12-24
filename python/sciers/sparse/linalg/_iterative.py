"""Iterative solvers, linear operators and functions of them."""

import warnings

import numers as np

from ..._sciers import _sparse_iterative as _core
from . import _matfuncs
from ._interface import IdentityOperator, LinearOperator, _native, aslinearoperator
from ._matfuncs import *
from ._special import LaplacianNd

__all__ = ["LaplacianNd", "LinearOperator", "aslinearoperator", "bicg", "bicgstab", "cg", "cgs", "gcrotmk",
           "gmres", "lgmres", "lsmr", "lsqr", "minres", "qmr", "tfqmr"]
__all__ += _matfuncs.__all__


def _preconditioner(M):
    return None if type(M) is IdentityOperator else _native(M)


def _square(A):
    """``A`` as an operator, which has to be a square matrix."""
    A = aslinearoperator(A)
    if A.ndim > 2:
        raise ValueError(f"{A.ndim}-dimensional `A` is unsupported, expected 2-D.")
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"expected square matrix, but got shape={(A.shape,)}")
    return A


def _make_system(A, M, x0, b):
    """``A``, ``M``, the first guess (``None`` for zeros) and ``b`` of a linear system, in the dtype of the solution."""
    A_ = A
    A = _square(A)
    N = A.shape[0]

    b = np.asanyarray(b)
    if not (b.shape == (N, 1) or b.shape == (N,)):
        raise ValueError(f"shapes of A {A.shape} and b {b.shape} are incompatible")
    if b.dtype.char not in "fdFD":
        b = b.astype("d")  # upcast non-FP types to double

    # Integers and the like compute in double precision.
    xtype = A.dtype.char if getattr(A, "dtype", None) is not None else A.matvec(b).dtype.char
    xtype = np.promote_types(xtype if xtype in "fdFD" else "d", b.dtype)
    b = np.asarray(b, dtype=xtype).ravel()

    if M is None:
        psolve, rpsolve = getattr(A_, "psolve", None), getattr(A_, "rpsolve", None)
        if psolve is None and rpsolve is None:
            M = IdentityOperator(shape=A.shape, dtype=A.dtype)
        else:
            M = LinearOperator(A.shape, matvec=psolve or (lambda x: x), rmatvec=rpsolve or (lambda x: x),
                               dtype=A.dtype)
    else:
        M = aslinearoperator(M)
        if A.shape != M.shape:
            raise ValueError("matrix and preconditioner have different shapes")

    if x0 is None:
        x = None
    elif isinstance(x0, str):
        if x0 != "Mb":
            raise ValueError(f"unknown initial guess: {x0!r}")
        x = np.asarray(M.matvec(b.copy()), dtype=xtype).ravel()
    else:
        x = np.array(x0, dtype=xtype)
        if not (x.shape == (N, 1) or x.shape == (N,)):
            raise ValueError(f"shapes of A {A.shape} and x0 {x.shape} are incompatible")
        x = x.ravel()
    return A, M, x, b


def _atol(name, atol):
    if atol is None or isinstance(atol, str) or atol < 0:
        raise ValueError(f"'scipy.sparse.linalg.{name}' called with invalid `atol`={atol}; "
                         "if set, `atol` must be a real, non-negative number.")
    return float(atol)


def _count(n):
    return None if n is None else max(int(n), 0)


def _krylov(name, A, b, x0, rtol, atol, maxiter, M, callback):
    A, M, x, b = _make_system(A, M, x0, b)
    return _core.krylov(name, _native(A), b, x, float(rtol), _atol(name, atol), _count(maxiter), _preconditioner(M),
                        callback or None, None)[:2]


def cg(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """Solve ``Ax = b`` with the Conjugate Gradient method, for a symmetric, positive-definite `A`."""
    return _krylov("cg", A, b, x0, rtol, atol, maxiter, M, callback)


def cgs(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """Solve ``Ax = b`` with the Conjugate Gradient Squared method."""
    return _krylov("cgs", A, b, x0, rtol, atol, maxiter, M, callback)


def bicg(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """Solve ``Ax = b`` with the BIConjugate Gradient method."""
    return _krylov("bicg", A, b, x0, rtol, atol, maxiter, M, callback)


def bicgstab(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """Solve ``Ax = b`` with the BIConjugate Gradient STABilized method."""
    return _krylov("bicgstab", A, b, x0, rtol, atol, maxiter, M, callback)


def qmr(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M1=None, M2=None, callback=None):
    """Solve ``Ax = b`` with the Quasi-Minimal Residual method."""
    A_ = A
    A, _, x, b = _make_system(A, None, x0, b)
    atol = _atol("qmr", atol)
    if M1 is None and M2 is None and hasattr(A_, "psolve"):
        M1 = LinearOperator(A.shape, matvec=lambda v: A_.psolve(v, "left"), rmatvec=lambda v: A_.rpsolve(v, "left"))
        M2 = LinearOperator(A.shape, matvec=lambda v: A_.psolve(v, "right"), rmatvec=lambda v: A_.rpsolve(v, "right"))
    M1, M2 = (None if M is None else _preconditioner(aslinearoperator(M)) for M in (M1, M2))
    return _core.krylov("qmr", _native(A), b, x, float(rtol), atol, _count(maxiter), M1, callback or None, M2)[:2]


def tfqmr(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None, show=False):
    """Solve ``Ax = b`` with the Transpose-Free Quasi-Minimal Residual method."""
    A, M, x, b = _make_system(A, M, x0, b)
    x, info, iterations = _core.krylov("tfqmr", _native(A), b, x, float(rtol), _atol("tfqmr", atol), _count(maxiter),
                                       _preconditioner(M), callback, None)
    if show and iterations:
        outcome = "converged due to reach TOL" if info == 0 else "not converged due to reach MAXIT"
        print(f"TFQMR: Linear solve {outcome} iterations {iterations}")
    return x, info


def gmres(A, b, x0=None, *, rtol=1e-5, atol=0., restart=None, maxiter=None, M=None, callback=None,
          callback_type=None):
    """Solve ``Ax = b`` with the Generalized Minimal RESidual method."""
    if callback is not None and callback_type is None:
        warnings.warn("scipy.sparse.linalg.gmres called without specifying `callback_type`. The default value will "
                      "be changed in a future release. For compatibility, specify a value for `callback_type` "
                      "explicitly, e.g., ``gmres(..., callback_type='pr_norm')``, or to retain the old behavior "
                      "``gmres(..., callback_type='legacy')``", category=DeprecationWarning, stacklevel=2)
    if callback_type is None:
        callback_type = "legacy"
    if callback_type not in ("x", "pr_norm", "legacy"):
        raise ValueError(f"Unknown callback_type: {callback_type!r}")
    if callback is None:
        callback_type = None

    A, M, x, b = _make_system(A, M, x0, b)
    norms = None
    if callback_type in ("legacy", "pr_norm"):
        def norms(r):
            callback(np.float64(r))  # as SciPy, which gives a NumPy scalar

    return _core.gmres(_native(A), b, x, float(rtol), _atol("gmres", atol), _count(restart), _count(maxiter),
                       _preconditioner(M), callback if callback_type == "x" else None,
                       norms, callback_type == "legacy")


def lgmres(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=1000, M=None, callback=None, inner_m=30, outer_k=3,
           outer_v=None, store_outer_Av=True, prepend_outer_v=False):
    """Solve ``Ax = b`` with the LGMRES algorithm."""
    A, M, x, b = _make_system(A, M, x0, b)
    if not np.isfinite(b).all():
        raise ValueError("RHS must contain only finite numbers")
    atol = _atol("lgmres", atol)
    x, info, kept = _core.lgmres(_native(A), b, x, float(rtol), atol, _count(maxiter), _preconditioner(M), callback,
                                 _count(inner_m), _count(outer_k), list(outer_v or ()), bool(store_outer_Av),
                                 bool(prepend_outer_v))
    if outer_v is not None:
        outer_v[:] = kept
    return x, info


def gcrotmk(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=1000, M=None, callback=None, m=20, k=None, CU=None,
            discard_C=False, truncate="oldest"):
    """Solve ``Ax = b`` with the flexible GCROT(m,k) algorithm."""
    A, M, x, b = _make_system(A, M, x0, b)
    if not np.isfinite(b).all():
        raise ValueError("RHS must contain only finite numbers")
    if truncate not in ("oldest", "smallest"):
        raise ValueError(f"Invalid value for 'truncate': {truncate!r}")
    atol = _atol("gcrotmk", atol)
    x, info, kept = _core.gcrotmk(_native(A), b, x, float(rtol), atol, _count(maxiter), _preconditioner(M), callback,
                                  _count(m), _count(m if k is None else k), list(CU or ()), bool(discard_C),
                                  truncate == "smallest")
    if CU is not None:
        CU[:] = kept
    return x, info


_MINRES_STOP = (" beta2 = 0.  If M = I, b and x are eigenvectors    ",
                " beta1 = 0.  The exact solution is x0          ",
                " A solution to Ax = b was found, given rtol        ",
                " A least-squares solution was found, given rtol    ",
                " Reasonable accuracy achieved, given eps           ",
                " x has converged to an eigenvector                 ",
                " acond has exceeded 0.1/eps                        ",
                " The iteration limit was reached                   ",
                " A  does not define a symmetric matrix             ",
                " M  does not define a symmetric matrix             ",
                " M  does not define a pos-def preconditioner       ")


def minres(A, b, x0=None, *, rtol=1e-5, shift=0.0, maxiter=None, M=None, callback=None, show=False, check=False):
    """Solve ``Ax = b`` with the MINimum RESidual method, for a real symmetric or complex hermitian matrix `A`."""
    A, M, x, b = _make_system(A, M, x0, b)
    n = A.shape[0]
    maxiter = 5 * n if maxiter is None else _count(maxiter)
    first, last = "Enter minres.   ", "Exit  minres.   "
    monitor = None
    if show:
        print(first + "Solution of symmetric Ax = b")
        print(first + f"n      =  {n:3g}     shift  =  {shift:23.14e}")
        print(first + f"itnlim =  {maxiter:3g}     rtol   =  {rtol:11.2e}")
        print()
        print()
        print()
        print("   Itn     x(1)     Compatible    LS       norm(A)  cond(A) gbar/|A|")

        def monitor(itn, x0, numbers):
            test1, test2, anorm, acond, gbar, qrnorm, epsx, epsr, istop = numbers
            if (n <= 40 or itn <= 10 or itn >= maxiter - 10 or itn % 10 == 0 or qrnorm <= 10 * epsx
                    or qrnorm <= 10 * epsr or acond <= 1e-2 / np.finfo(b.dtype).eps or istop != 0):
                x0 = x0 if b.dtype.kind == "c" else x0.real
                print(f"{itn:6g} {x0:12.5e} {test1:10.3e} {test2:10.3e} {anorm:8.1e} {acond:8.1e} {gbar:8.1e}")
                if itn % 10 == 0:
                    print()

    x, info, istop, (itn, anorm, acond, rnorm, ynorm, arnorm) = _core.minres(
        _native(A), b, x, float(rtol), float(shift), maxiter, _preconditioner(M), callback, bool(check), monitor)
    if show and istop is not None:
        print()
        print(last + f" istop   =  {istop:3g}               itn   ={int(itn):5g}")
        print(last + f" Anorm   =  {anorm:12.4e}      Acond =  {acond:12.4e}")
        print(last + f" rnorm   =  {rnorm:12.4e}      ynorm =  {ynorm:12.4e}")
        print(last + f" Arnorm  =  {arnorm:12.4e}")
        print(last + _MINRES_STOP[istop + 1])
    return x, info


def _least_squares(A, b, x0):
    """The operator, ``b`` and the first guess of a least squares problem."""
    A = aslinearoperator(A)
    if A.ndim > 2:
        raise ValueError(f"{A.ndim}-dimensional `A` is unsupported, expected 2-D.")
    b = np.atleast_1d(b)
    if b.ndim > 1:
        b = b.squeeze()
    b = np.atleast_1d(b)
    if x0 is not None:
        x0 = np.atleast_1d(x0)
        b = b.astype(np.result_type(b, x0), copy=False)
    return A, b, x0


_LSQ_STOP = ("The exact solution is  x = 0                              ",
             "Ax - b is small enough, given atol, btol                  ",
             "The least-squares solution is good enough, given atol     ",
             "The estimate of cond(Abar) has exceeded conlim            ",
             "Ax - b is small enough for this machine                   ",
             "The least-squares solution is good enough for this machine",
             "Cond(Abar) seems to be too large for this machine         ",
             "The iteration limit has been reached                      ")


def lsqr(A, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, iter_lim=None, show=False, calc_var=False, x0=None):
    """Find the least-squares solution to a large, sparse, linear system of equations."""
    A, b, x0 = _least_squares(A, b, x0)
    m, n = A.shape
    iter_lim = 2 * n if iter_lim is None else _count(iter_lim)
    monitor = None
    if show:
        ctol = 1 / conlim if conlim > 0 else 0
        print(" ")
        print("LSQR            Least-squares solution of  Ax = b")
        print(f"The matrix A has {m} rows and {n} columns")
        print(f"damp = {damp:20.14e}   calc_var = {calc_var:8g}")
        print(f"atol = {atol:8.2e}                 conlim = {conlim:8.2e}")
        print(f"btol = {btol:8.2e}               iter_lim = {iter_lim:8g}")

        def monitor(itn, first, numbers):
            r1norm, r2norm, test1, test2, anorm, acond, test3, rtol, istop = numbers
            first = first if first.imag else first.real
            line = f"{itn:6g} {first:12.5e} {r1norm:10.3e} {r2norm:10.3e}  {test1:8.1e} {test2:8.1e}"
            if itn == 0:
                print(" ")
                print("   Itn      x[0]       r1norm     r2norm   Compatible    LS      Norm A   Cond A")
                print(line)
            elif (n <= 40 or itn <= 10 or itn >= iter_lim - 10 or test3 <= 2 * ctol or test2 <= 10 * atol
                  or test1 <= 10 * rtol or istop != 0):
                print(line, f"{anorm:8.1e} {acond:8.1e}")

    found = _core.lsq("lsqr", _native(A), b, float(damp), float(atol), float(btol), float(conlim), iter_lim, x0,
                      bool(calc_var), monitor)
    _, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm, _ = found
    if show and arnorm == 0:
        print(_LSQ_STOP[0])
    elif show:
        print(" ")
        print("LSQR finished")
        print(_LSQ_STOP[istop])
        print(" ")
        print(f"istop ={istop:8g}   r1norm ={r1norm:8.1e}   anorm ={anorm:8.1e}   arnorm ={arnorm:8.1e}")
        print(f"itn   ={itn:8g}   r2norm ={r2norm:8.1e}   acond ={acond:8.1e}   xnorm  ={xnorm:8.1e}")
        print(" ")
    return found


def lsmr(A, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, maxiter=None, show=False, x0=None):
    """Iterative solver for least-squares problems."""
    A, b, x0 = _least_squares(A, b, x0)
    m, n = A.shape
    maxiter = min(m, n) if maxiter is None else _count(maxiter)
    monitor, printed = None, []
    if show:
        ctol = 1 / conlim if conlim > 0 else 0
        print(" ")
        print("LSMR            Least-squares solution of  Ax = b\n")
        print(f"The matrix A has {m} rows and {n} columns")
        print(f"damp = {damp:20.14e}\n")
        print(f"atol = {atol:8.2e}                 conlim = {conlim:8.2e}\n")
        print(f"btol = {btol:8.2e}             maxiter = {maxiter:8g}\n")
        heading = "   itn      x(1)       norm r    norm Ar  compatible   LS      norm A   cond A"

        def monitor(itn, first, numbers):
            normr, normar, test1, test2, norm_a, cond_a, _, rtol, istop = numbers
            first = first if first.imag else first.real
            parts = (f"{itn:6g} {first:12.5e}", f" {normr:10.3e} {normar:10.3e}", f"  {test1:8.1e} {test2:8.1e}",
                     f" {norm_a:8.1e} {cond_a:8.1e}")
            if itn == 0:
                print(" ")
                print(heading)
                print("".join(parts[:3]))
            elif (n <= 40 or itn <= 10 or itn >= maxiter - 10 or itn % 10 == 0 or 1 / cond_a <= 1.1 * ctol
                  or test2 <= 1.1 * atol or test1 <= 1.1 * rtol or istop != 0):
                if len(printed) % 20 == 0 and printed:
                    print(" ")
                    print(heading)
                printed.append(parts)
                print("".join(parts))

    found = _core.lsq("lsmr", _native(A), b, float(damp), float(atol), float(btol), float(conlim), maxiter, x0, False,
                      monitor)
    x, istop, itn, normr, _, norm_a, cond_a, normar, normx, _ = found
    if show and normar == 0:
        print(_LSQ_STOP[0])
    elif show:
        print(" ")
        print("LSMR finished")
        print(_LSQ_STOP[istop])
        print(f"istop ={istop:8g}    normr ={normr:8.1e}")
        print(f"    normA ={norm_a:8.1e}    normAr ={normar:8.1e}")
        print(f"itn   ={itn:8g}    condA ={cond_a:8.1e}")
        print(f"    normx ={normx:8.1e}")
        if printed:
            # SciPy ends with its last line once more, cut in two.
            print(*printed[-1][:2])
            print(*printed[-1][2:])
    return x, istop, itn, normr, normar, norm_a, cond_a, normx
