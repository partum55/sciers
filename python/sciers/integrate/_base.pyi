from collections.abc import Callable, Sequence
from typing import Any, Literal, NamedTuple

from numers import Array

from ..optimize import OptimizeResult
from ..sparse import sparray, spmatrix

type _ArrayLike = Any
type _Args = tuple[Any, ...]
type _Weight = Literal["cos", "sin", "alg", "alg-loga", "alg-logb", "alg-log", "cauchy"]
type _Function = Callable[..., Any]
type _Bound = float | Callable[..., float]
type _Method = Literal["RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"] | type[OdeSolver]

__all__ = ["BDF", "DOP853", "LSODA", "RK23", "RK45", "DenseOutput", "IntegrationWarning", "OdeSolution", "OdeSolver", "Radau",
           "cumulative_simpson", "cumulative_trapezoid", "dblquad", "fixed_quad", "newton_cotes", "nquad", "nsum", "qmc_quad", "quad", "romb",
           "simpson", "solve_ivp", "tanhsinh", "tplquad", "trapezoid"]

class IntegrationWarning(UserWarning): ...

def tanhsinh(f: _Function, a: _ArrayLike, b: _ArrayLike, *, args: Any = (), kwargs: dict[str, Any] | None = None,
             log: bool = False, maxlevel: int | None = None, minlevel: int = 2, atol: float | None = None,
             rtol: float | None = None, preserve_shape: bool = False,
             callback: _Function | None = None) -> OptimizeResult: ...
def nsum(f: _Function, a: _ArrayLike, b: _ArrayLike, *, step: _ArrayLike = 1, args: Any = (),
         kwargs: dict[str, Any] | None = None, log: bool = False, maxterms: int = 1048576,
         tolerances: dict[str, float] | None = None) -> OptimizeResult: ...

def trapezoid(y: _ArrayLike, x: _ArrayLike | None = None, dx: float = 1.0, axis: int = -1) -> Any: ...
def cumulative_trapezoid(y: _ArrayLike, x: _ArrayLike | None = None, dx: float = 1.0, axis: int = -1,
                         initial: Literal[0] | None = None) -> Array: ...
def simpson(y: _ArrayLike, x: _ArrayLike | None = None, *, dx: float = 1.0, axis: int = -1) -> Any: ...
def cumulative_simpson(y: _ArrayLike, *, x: _ArrayLike | None = None, dx: _ArrayLike = 1.0, axis: int = -1,
                       initial: _ArrayLike | None = None) -> Array: ...
def romb(y: _ArrayLike, dx: float = 1.0, axis: int = -1, show: bool | tuple[int, ...] = False) -> Any: ...
def fixed_quad(func: _Function, a: float, b: float, args: _Args = (), n: int = 5) -> tuple[Any, None]: ...
def newton_cotes(rn: int | Sequence[float] | Array, equal: int = 0) -> tuple[Array, float]: ...
def quad(func: _Function, a: float, b: float, args: Any = (), full_output: int = 0, epsabs: float = 1.49e-8,
         epsrel: float = 1.49e-8, limit: int = 50, points: Sequence[float] | None = None, weight: _Weight | None = None,
         wvar: float | tuple[float, float] | None = None, wopts: tuple[int, _ArrayLike] | None = None, maxp1: int = 50, limlst: int = 50,
         complex_func: bool = False) -> tuple[Any, ...]: ...
def dblquad(func: _Function, a: float, b: float, gfun: _Bound, hfun: _Bound, args: _Args = (), epsabs: float = 1.49e-8,
            epsrel: float = 1.49e-8) -> tuple[float, float]: ...
def tplquad(func: _Function, a: float, b: float, gfun: _Bound, hfun: _Bound, qfun: _Bound, rfun: _Bound,
            args: _Args = (), epsabs: float = 1.49e-8, epsrel: float = 1.49e-8) -> tuple[float, float]: ...
def nquad(func: _Function, ranges: Sequence[Any], args: _Args | None = None, opts: Any = None,
          full_output: bool = False) -> tuple[Any, ...]: ...

class DenseOutput:
    t_old: float
    t: float
    t_min: float
    t_max: float
    def __init__(self, t_old: float, t: float) -> None: ...
    def __call__(self, t: _ArrayLike) -> Array: ...
    def _call_impl(self, t: Array) -> Array: ...

class OdeSolution:
    ts: Array
    interpolants: Sequence[Callable[[Any], Any]]
    n_segments: int
    ascending: bool
    t_min: float
    t_max: float
    def __init__(self, ts: _ArrayLike, interpolants: Sequence[Callable[[Any], Any]], alt_segment: bool = False) -> None: ...
    def __call__(self, t: _ArrayLike) -> Array: ...

class OdeResult(OptimizeResult): ...

class OdeSolver:
    TOO_SMALL_STEP: str
    n: int
    t: float
    t_old: float | None
    t_bound: float
    y: Array
    vectorized: bool
    direction: float
    status: Literal["running", "finished", "failed"]
    nfev: int
    njev: int
    nlu: int
    fun_single: Callable[[float, Array], Array]
    fun_vectorized: Callable[[float, Array], Array]
    def __init__(self, fun: _Function, t0: float, y0: _ArrayLike, t_bound: float, vectorized: bool,
                 support_complex: bool = False) -> None: ...
    def fun(self, t: float, y: Array) -> Array: ...
    @property
    def step_size(self) -> float | None: ...
    def step(self) -> str | None: ...
    def dense_output(self) -> DenseOutput: ...
    def _step_impl(self) -> tuple[bool, str | None]: ...
    def _dense_output_impl(self) -> DenseOutput: ...

class _Native(OdeSolver):
    h_abs: float
    def __init__(self, fun: _Function, t0: float, y0: _ArrayLike, t_bound: float, max_step: float = ...,
                 rtol: _ArrayLike = 1e-3, atol: _ArrayLike = 1e-6, vectorized: bool = False,
                 first_step: float | None = None, **extraneous: Any) -> None: ...

class RK23(_Native):
    order: int
    error_estimator_order: int

class RK45(_Native):
    order: int
    error_estimator_order: int

class DOP853(_Native):
    order: int
    error_estimator_order: int

class Radau(_Native): ...
class BDF(_Native): ...
class LSODA(_Native): ...

def solve_ivp(fun: _Function, t_span: tuple[float, float] | Sequence[float], y0: _ArrayLike, method: _Method = "RK45",
              t_eval: _ArrayLike | None = None, dense_output: bool = False,
              events: _Function | Sequence[_Function] | None = None, vectorized: bool = False, args: _Args | None = None,
              *, rtol: _ArrayLike = 1e-3, atol: _ArrayLike = 1e-6, max_step: float = ..., first_step: float | None = None,
              jac: _ArrayLike | sparray | spmatrix | _Function | None = None,
              jac_sparsity: _ArrayLike | sparray | spmatrix | None = None, lband: int | None = None,
              uband: int | None = None, min_step: float = 0.0, **options: Any) -> OdeResult: ...

class QMCQuadResult(NamedTuple):
    integral: Any
    standard_error: Any

def qmc_quad(func: _Function, a: _ArrayLike, b: _ArrayLike, *, n_estimates: int = 8, n_points: int = 1024,
             qrng: Any = None, log: bool = False) -> QMCQuadResult: ...
