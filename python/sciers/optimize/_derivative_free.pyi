from collections.abc import Callable
from typing import Any

from ._base import OptimizeResult

__all__ = ["fmin_cobyla"]

def cobyla(fun: Any, x0: Any, args: tuple, bounds: Any, constraints: Any, callback: Any, options: dict
           ) -> OptimizeResult: ...
def cobyqa(fun: Any, x0: Any, args: tuple, bounds: Any, constraints: Any, callback: Any, options: dict
           ) -> OptimizeResult: ...
def fmin_cobyla(func: Callable[..., Any], x0: Any, cons: Any, args: tuple = ..., consargs: tuple | None = ...,
                rhobeg: float = ..., rhoend: float = ..., maxfun: int = ..., disp: int | None = ..., catol: float = ...,
                *, callback: Callable[..., Any] | None = ...) -> Any: ...
