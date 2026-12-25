from collections.abc import Callable
from typing import Any

from ._base import OptimizeResult

__all__ = ["differential_evolution", "dual_annealing"]

def differential_evolution(
    func: Callable[..., Any], bounds: Any, args: tuple = ..., strategy: str | Callable[..., Any] = ...,
    maxiter: int | None = ..., popsize: int = ..., tol: float = ..., mutation: float | tuple[float, float] = ...,
    recombination: float = ..., seed: Any = ..., callback: Callable[..., Any] | None = ..., disp: bool = ...,
    polish: bool | Callable[..., Any] = ..., init: Any = ..., atol: float = ..., updating: str = ...,
    workers: int | Callable[..., Any] = ..., constraints: Any = ..., x0: Any = ..., *, integrality: Any = ...,
    vectorized: bool = ..., rng: Any = ...) -> OptimizeResult: ...

def dual_annealing(
    func: Callable[..., Any], bounds: Any, args: tuple = ..., maxiter: int = ..., minimizer_kwargs: dict | None = ...,
    initial_temp: float = ..., restart_temp_ratio: float = ..., visit: float = ..., accept: float = ...,
    maxfun: float = ..., seed: Any = ..., no_local_search: bool = ..., callback: Callable[..., Any] | None = ...,
    x0: Any = ..., *, rng: Any = ...) -> OptimizeResult: ...
