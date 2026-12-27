from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from numers import Array

__all__ = ["cubature", "lebedev_rule", "quad_vec"]

type _ArrayLike = Any
type _Function = Callable[..., Any]

def quad_vec(f: _Function, a: float, b: float, epsabs: float = 1e-200, epsrel: float = 1e-8,
             norm: Literal["max", "2"] | Callable[[Any], float] | None = "2", cache_size: float = 100e6,
             limit: float = 10000, workers: int | Callable[..., Any] = 1, points: Sequence[float] | None = None,
             quadrature: Literal["gk21", "gk15", "trapezoid"] | None = None, full_output: bool = False, *,
             args: Any = ()) -> tuple[Any, ...]: ...

@dataclass
class CubatureRegion:
    estimate: Any
    error: Any
    a: Array
    b: Array

@dataclass
class CubatureResult:
    estimate: Any
    error: Any
    status: Literal["converged", "not_converged"]
    regions: list[CubatureRegion]
    subdivisions: int
    atol: float
    rtol: float

def cubature(f: _Function, a: _ArrayLike, b: _ArrayLike, *,
             rule: Literal["gk21", "gk15", "gauss-kronrod", "genz-malik"] = "gk21", rtol: float = 1e-8, atol: float = 0,
             max_subdivisions: int | None = 10000, args: tuple[Any, ...] = (), workers: int | Callable[..., Any] = 1,
             points: Sequence[_ArrayLike] | None = None) -> CubatureResult: ...
def lebedev_rule(n: int) -> tuple[Array, Array]: ...
