from collections.abc import Callable
from typing import Any

from ._base import OptimizeResult

__all__ = ["bracket_minimum", "bracket_root", "find_minimum", "find_root"]

def find_root(f: Callable[..., Any], init: tuple[Any, Any], /, *, args: Any = (),
              kwargs: dict[str, Any] | None = None, tolerances: dict[str, float] | None = None,
              maxiter: int | None = None, callback: Callable[..., Any] | None = None) -> OptimizeResult: ...
def find_minimum(f: Callable[..., Any], init: tuple[Any, Any, Any], /, *, args: Any = (),
                 kwargs: dict[str, Any] | None = None, tolerances: dict[str, float] | None = None,
                 maxiter: int = 100, callback: Callable[..., Any] | None = None) -> OptimizeResult: ...
def bracket_root(f: Callable[..., Any], xl0: Any, xr0: Any = None, *, xmin: Any = None, xmax: Any = None,
                 factor: Any = None, args: Any = (), kwargs: dict[str, Any] | None = None,
                 maxiter: int = 1000) -> OptimizeResult: ...
def bracket_minimum(f: Callable[..., Any], xm0: Any, *, xl0: Any = None, xr0: Any = None, xmin: Any = None,
                    xmax: Any = None, factor: Any = None, args: Any = (), kwargs: dict[str, Any] | None = None,
                    maxiter: int = 1000) -> OptimizeResult: ...
