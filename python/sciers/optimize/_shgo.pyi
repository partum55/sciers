from collections.abc import Callable
from typing import Any

from ._base import OptimizeResult

__all__ = ["shgo"]

def shgo(
    func: Callable[..., Any], bounds: Any, args: tuple = ..., constraints: Any = ..., n: int | None = ...,
    iters: int | None = ..., callback: Callable[..., Any] | None = ..., minimizer_kwargs: dict | None = ...,
    options: dict | None = ..., sampling_method: str | Callable[..., Any] = ..., *,
    workers: int | Callable[..., Any] = ...) -> OptimizeResult: ...
