from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from numers import Array

from ..sparse import sparray, spmatrix

type _ArrayLike = Any
type _Args = tuple[Any, ...]
type _Function = Callable[..., Any]
type _Differences = Literal["2-point", "3-point"]
type _Loss = Literal["linear", "soft_l1", "huber", "cauchy", "arctan"]

__all__ = ["Bounds", "BracketError", "LbfgsInvHessProduct", "LinearConstraint", "NonlinearConstraint", "OptimizeResult",
           "OptimizeWarning", "RootResults", "approx_fprime", "bisect", "bracket", "brenth", "brentq", "check_grad",
           "curve_fit", "fsolve", "least_squares", "leastsq", "lsq_linear", "minimize", "minimize_scalar", "newton",
           "nnls", "ridder", "root", "root_scalar", "rosen", "rosen_der"]

class OptimizeWarning(UserWarning): ...

class BracketError(RuntimeError):
    data: tuple[float, float, float, float, float, float, int]

class OptimizeResult(dict[str, Any]):
    def __getattr__(self, name: str) -> Any: ...
    def __setattr__(self, name: str, value: Any, /) -> None: ...

class RootResults(OptimizeResult):
    root: float
    iterations: int
    function_calls: int
    converged: bool
    flag: str
    method: str
    def __init__(self, root: float, iterations: int, function_calls: int, flag: str, method: str) -> None: ...

class Bounds:
    lb: Array
    ub: Array
    keep_feasible: bool
    def __init__(self, lb: _ArrayLike = ..., ub: _ArrayLike = ..., keep_feasible: bool = False) -> None: ...

class LinearConstraint:
    A: Array | sparray | spmatrix
    lb: Array
    ub: Array
    keep_feasible: Array
    def __init__(self, A: _ArrayLike | sparray | spmatrix, lb: _ArrayLike = ..., ub: _ArrayLike = ...,
                 keep_feasible: _ArrayLike = False) -> None: ...
    def residual(self, x: _ArrayLike) -> tuple[Array, Array]: ...

class NonlinearConstraint:
    fun: _Function
    lb: _ArrayLike
    ub: _ArrayLike
    jac: _Function | _Differences
    hess: Any
    keep_feasible: _ArrayLike
    finite_diff_rel_step: _ArrayLike | None
    finite_diff_jac_sparsity: Any
    def __init__(self, fun: _Function, lb: _ArrayLike, ub: _ArrayLike, jac: _Function | _Differences = "2-point",
                 hess: Any = None, keep_feasible: _ArrayLike = False, finite_diff_rel_step: _ArrayLike | None = None,
                 finite_diff_jac_sparsity: Any = None) -> None: ...

class LbfgsInvHessProduct:
    sk: Array
    yk: Array
    rho: Array
    n_corrs: int
    shape: tuple[int, int]
    dtype: Any
    def __init__(self, sk: _ArrayLike, yk: _ArrayLike) -> None: ...
    def __matmul__(self, x: _ArrayLike) -> Array: ...
    def __call__(self, x: _ArrayLike) -> Array: ...
    def matvec(self, x: _ArrayLike) -> Array: ...
    def matmat(self, x: _ArrayLike) -> Array: ...
    def dot(self, x: _ArrayLike) -> Array: ...
    def todense(self) -> Array: ...

type _Bounds = Bounds | Sequence[tuple[float | None, float | None]]
type _Constraint = LinearConstraint | NonlinearConstraint | Mapping[str, Any]

def brentq(f: _Function, a: float, b: float, args: _Args = (), xtol: float = 2e-12, rtol: float = ...,
           maxiter: int = 100, full_output: bool = False, disp: bool = True) -> Any: ...
def brenth(f: _Function, a: float, b: float, args: _Args = (), xtol: float = 2e-12, rtol: float = ...,
           maxiter: int = 100, full_output: bool = False, disp: bool = True) -> Any: ...
def ridder(f: _Function, a: float, b: float, args: _Args = (), xtol: float = 2e-12, rtol: float = ...,
           maxiter: int = 100, full_output: bool = False, disp: bool = True) -> Any: ...
def bisect(f: _Function, a: float, b: float, args: _Args = (), xtol: float = 2e-12, rtol: float = ...,
           maxiter: int = 100, full_output: bool = False, disp: bool = True) -> Any: ...
def newton(func: _Function, x0: float, fprime: _Function | None = None, args: _Args = (), tol: float = 1.48e-8,
           maxiter: int = 50, fprime2: _Function | None = None, x1: float | None = None, rtol: float = 0.0,
           full_output: bool = False, disp: bool = True) -> Any: ...
def root_scalar(f: _Function, args: _Args = (), method: str | None = None, bracket: Sequence[float] | None = None,
                fprime: _Function | bool | None = None, fprime2: _Function | bool | None = None,
                x0: float | None = None, x1: float | None = None, xtol: float | None = None,
                rtol: float | None = None, maxiter: int | None = None,
                options: Mapping[str, Any] | None = None) -> RootResults: ...
def bracket(func: _Function, xa: float = 0.0, xb: float = 1.0, args: _Args = (), grow_limit: float = 110.0,
            maxiter: int = 1000) -> tuple[float, float, float, float, float, float, int]: ...
def minimize_scalar(fun: _Function, bracket: Sequence[float] | None = None, bounds: Sequence[float] | None = None,
                    args: _Args = (), method: str | _Function | None = None, tol: float | None = None,
                    options: Mapping[str, Any] | None = None) -> OptimizeResult: ...
def minimize(fun: _Function, x0: _ArrayLike, args: _Args = (), method: str | _Function | None = None,
             jac: _Function | bool | _Differences | None = None, hess: Any = None, hessp: Any = None,
             bounds: _Bounds | None = None, constraints: _Constraint | Sequence[_Constraint] = (),
             tol: float | None = None, callback: _Function | None = None,
             options: Mapping[str, Any] | None = None) -> OptimizeResult: ...
def nnls(A: _ArrayLike, b: _ArrayLike, *, maxiter: int | None = None) -> tuple[Array, float]: ...
def lsq_linear(A: _ArrayLike, b: _ArrayLike, bounds: Bounds | tuple[_ArrayLike, _ArrayLike] = ...,
               method: Literal["trf", "bvls"] = "trf", tol: float = 1e-10, lsq_solver: Literal["exact", "lsmr"] | None = None,
               lsmr_tol: float | Literal["auto"] | None = None, max_iter: int | None = None,
               verbose: Literal[0, 1, 2] = 0, *, lsmr_maxiter: int | None = None) -> OptimizeResult: ...
def approx_fprime(xk: _ArrayLike, f: _Function, epsilon: _ArrayLike = ..., *args: Any) -> Array: ...
def check_grad(func: _Function, grad: _Function, x0: _ArrayLike, *args: Any, epsilon: float = ...,
               direction: Literal["all", "random"] = "all", rng: Any = None) -> float: ...
def rosen(x: _ArrayLike) -> Any: ...
def rosen_der(x: _ArrayLike) -> Array: ...
def fsolve(func: _Function, x0: _ArrayLike, args: _Args = (), fprime: _Function | None = None,
           full_output: bool = False, col_deriv: bool = False, xtol: float = 1.49012e-8, maxfev: int = 0,
           band: None = None, epsfcn: float | None = None, factor: float = 100,
           diag: _ArrayLike | None = None) -> Any: ...
def root(fun: _Function, x0: _ArrayLike, args: _Args = (), method: Literal["hybr", "lm"] = "hybr",
         jac: _Function | bool | None = None, tol: float | None = None, callback: _Function | None = None,
         options: Mapping[str, Any] | None = None) -> OptimizeResult: ...
def leastsq(func: _Function, x0: _ArrayLike, args: _Args = (), Dfun: _Function | None = None,
            full_output: bool = False, col_deriv: bool = False, ftol: float = 1.49012e-8, xtol: float = 1.49012e-8,
            gtol: float = 0.0, maxfev: int = 0, epsfcn: float | None = None, factor: float = 100,
            diag: _ArrayLike | None = None) -> Any: ...
def least_squares(fun: _Function, x0: _ArrayLike, jac: _Function | _Differences = "2-point",
                  bounds: Bounds | tuple[_ArrayLike, _ArrayLike] = ..., method: Literal["trf", "lm"] = "trf",
                  ftol: float | None = 1e-8, xtol: float | None = 1e-8, gtol: float | None = 1e-8,
                  x_scale: _ArrayLike | Literal["jac"] | None = None, loss: _Loss | _Function = "linear",
                  f_scale: float = 1.0, diff_step: _ArrayLike | None = None, tr_solver: Literal["exact", "lsmr"] | None = None,
                  tr_options: Mapping[str, Any] | None = None, jac_sparsity: _ArrayLike | None = None, max_nfev: int | None = None, verbose: int = 0,
                  args: _Args = (), kwargs: Mapping[str, Any] | None = None, callback: _Function | None = None,
                  workers: Any = None) -> OptimizeResult: ...
def curve_fit(f: _Function, xdata: _ArrayLike, ydata: _ArrayLike, p0: _ArrayLike | None = None,
              sigma: _ArrayLike | None = None, absolute_sigma: bool = False, check_finite: bool | None = None,
              bounds: Bounds | tuple[_ArrayLike, _ArrayLike] = ..., method: Literal["lm", "trf"] | None = None,
              jac: _Function | _Differences | None = None, *, full_output: bool = False,
              nan_policy: Literal["raise", "omit"] | None = None, **kwargs: Any) -> Any: ...
