from collections.abc import Callable
from typing import Any

import numers as nm

from ._base import OptimizeResult

__all__ = ["fmin_tnc"]

def tnc(fun: Any, x0: Any, args: tuple, jac: Any, bounds: Any, callback: Any, options: dict) -> OptimizeResult: ...
def fmin_tnc(func: Callable[..., Any], x0: Any, fprime: Callable[..., Any] | None = None, args: tuple = (),
             approx_grad: int | bool = 0, bounds: Any = None, epsilon: float = 1e-8, scale: Any = None,
             offset: Any = None, messages: int = 15, maxCGit: int = -1, maxfun: int | None = None, eta: float = -1,
             stepmx: float = 0, accuracy: float = 0, fmin: float = 0, ftol: float = -1, xtol: float = -1,
             pgtol: float = -1, rescale: float = -1, disp: int | None = None,
             callback: Callable[..., Any] | None = None) -> tuple[nm.Array, int, int]: ...
