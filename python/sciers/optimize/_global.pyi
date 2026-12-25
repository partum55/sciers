from collections.abc import Callable
from typing import Any

from ._base import OptimizeResult

__all__ = ["basinhopping", "differential_evolution", "direct", "dual_annealing"]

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

def basinhopping(
    func: Callable[..., Any], x0: Any, niter: int = ..., T: float = ..., stepsize: float = ...,
    minimizer_kwargs: dict | None = ..., take_step: Callable[..., Any] | None = ...,
    accept_test: Callable[..., Any] | None = ..., callback: Callable[..., Any] | None = ..., interval: int = ...,
    disp: bool = ..., niter_success: int | None = ..., seed: Any = ..., *, rng: Any = ...,
    target_accept_rate: float = ..., stepwise_factor: float = ...) -> OptimizeResult: ...

def direct(
    func: Callable[..., Any], bounds: Any, *, args: tuple = ..., eps: float = ..., maxfun: int | None = ...,
    maxiter: int = ..., locally_biased: bool = ..., f_min: float = ..., f_min_rtol: float = ..., vol_tol: float = ...,
    len_tol: float = ..., callback: Callable[..., Any] | None = ...) -> OptimizeResult: ...
