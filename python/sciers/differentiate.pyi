from collections.abc import Callable
from typing import Any

from .optimize import OptimizeResult

__all__ = ["derivative", "hessian", "jacobian"]

def derivative(f: Callable[..., Any], x: Any, *, args: Any = (), kwargs: dict[str, Any] | None = None,
               tolerances: dict[str, float] | None = None, maxiter: int = 10, order: int = 8, initial_step: Any = 0.5,
               step_factor: float = 2.0, step_direction: Any = 0, preserve_shape: bool = False,
               callback: Callable[..., Any] | None = None) -> OptimizeResult: ...
def jacobian(f: Callable[..., Any], x: Any, *, tolerances: dict[str, float] | None = None, maxiter: int = 10,
             order: int = 8, initial_step: Any = 0.5, step_factor: float = 2.0,
             step_direction: Any = 0) -> OptimizeResult: ...
def hessian(f: Callable[..., Any], x: Any, *, tolerances: dict[str, float] | None = None, maxiter: int = 10,
            order: int = 8, initial_step: Any = 0.5, step_factor: float = 2.0) -> OptimizeResult: ...
