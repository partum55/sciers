from collections.abc import Callable
from typing import Any

__all__ = ["brent", "brute", "fmin", "fmin_bfgs", "fmin_cg", "fmin_l_bfgs_b", "fmin_ncg", "fmin_powell",
           "fmin_slsqp", "fminbound", "golden", "line_search", "rosen_hess", "rosen_hess_prod", "show_options"]

class LineSearchWarning(RuntimeWarning): ...

def fmin(
    func: Callable[..., Any], x0: Any, args: tuple = ..., xtol: float = ..., ftol: float = ...,
    maxiter: int | None = ..., maxfun: int | None = ..., full_output: int = ..., disp: int = ..., retall: int = ...,
    callback: Callable[..., Any] | None = ..., initial_simplex: Any = ...) -> Any: ...
def fmin_powell(
    func: Callable[..., Any], x0: Any, args: tuple = ..., xtol: float = ..., ftol: float = ...,
    maxiter: int | None = ..., maxfun: int | None = ..., full_output: int = ..., disp: int = ..., retall: int = ...,
    callback: Callable[..., Any] | None = ..., direc: Any = ...) -> Any: ...
def fmin_bfgs(
    f: Callable[..., Any], x0: Any, fprime: Callable[..., Any] | None = ..., args: tuple = ..., gtol: float = ...,
    norm: float = ..., epsilon: float = ..., maxiter: int | None = ..., full_output: int = ..., disp: int = ...,
    retall: int = ..., callback: Callable[..., Any] | None = ..., xrtol: float = ..., c1: float = ...,
    c2: float = ..., hess_inv0: Any = ...) -> Any: ...
def fmin_cg(
    f: Callable[..., Any], x0: Any, fprime: Callable[..., Any] | None = ..., args: tuple = ..., gtol: float = ...,
    norm: float = ..., epsilon: float = ..., maxiter: int | None = ..., full_output: int = ..., disp: int = ...,
    retall: int = ..., callback: Callable[..., Any] | None = ..., c1: float = ..., c2: float = ...) -> Any: ...
def fmin_ncg(
    f: Callable[..., Any], x0: Any, fprime: Callable[..., Any], fhess_p: Callable[..., Any] | None = ...,
    fhess: Callable[..., Any] | None = ..., args: tuple = ..., avextol: float = ..., epsilon: float = ...,
    maxiter: int | None = ..., full_output: int = ..., disp: int = ..., retall: int = ...,
    callback: Callable[..., Any] | None = ..., c1: float = ..., c2: float = ...) -> Any: ...
def fmin_l_bfgs_b(
    func: Callable[..., Any], x0: Any, fprime: Callable[..., Any] | None = ..., args: tuple = ...,
    approx_grad: int = ..., bounds: Any = ..., m: int = ..., factr: float = ..., pgtol: float = ...,
    epsilon: float = ..., maxfun: int = ..., maxiter: int = ..., callback: Callable[..., Any] | None = ...,
    maxls: int = ...) -> tuple[Any, float, dict[str, Any]]: ...
def fmin_slsqp(
    func: Callable[..., Any], x0: Any, eqcons: Any = ..., f_eqcons: Callable[..., Any] | None = ...,
    ieqcons: Any = ..., f_ieqcons: Callable[..., Any] | None = ..., bounds: Any = ...,
    fprime: Callable[..., Any] | None = ..., fprime_eqcons: Callable[..., Any] | None = ...,
    fprime_ieqcons: Callable[..., Any] | None = ..., args: tuple = ..., iter: int = ..., acc: float = ...,
    iprint: int = ..., disp: int | None = ..., full_output: int = ..., epsilon: float = ...,
    callback: Callable[..., Any] | None = ...) -> Any: ...
def fminbound(
    func: Callable[..., Any], x1: float, x2: float, args: tuple = ..., xtol: float = ..., maxfun: int = ...,
    full_output: int = ..., disp: int = ...) -> Any: ...
def brent(
    func: Callable[..., Any], args: tuple = ..., brack: tuple | None = ..., tol: float = ..., full_output: int = ...,
    maxiter: int = ...) -> Any: ...
def golden(
    func: Callable[..., Any], args: tuple = ..., brack: tuple | None = ..., tol: float = ..., full_output: int = ...,
    maxiter: int = ...) -> Any: ...
def line_search(
    f: Callable[..., Any], myfprime: Callable[..., Any], xk: Any, pk: Any, gfk: Any = ...,
    old_fval: float | None = ..., old_old_fval: float | None = ..., args: tuple = ..., c1: float = ...,
    c2: float = ..., amax: float | None = ..., extra_condition: Callable[..., Any] | None = ...,
    maxiter: int = ...) -> tuple: ...
def rosen_hess(x: Any) -> Any: ...
def rosen_hess_prod(x: Any, p: Any) -> Any: ...
def brute(
    func: Callable[..., Any], ranges: Any, args: tuple = ..., Ns: int = ..., full_output: int = ...,
    finish: Callable[..., Any] | None = ..., disp: bool = ..., workers: int | Callable[..., Any] = ...) -> Any: ...
def show_options(solver: str | None = ..., method: str | None = ..., disp: bool = ...) -> str | None: ...
