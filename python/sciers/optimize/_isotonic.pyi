from typing import Any

from ._base import OptimizeResult

__all__ = ["isotonic_regression"]

def isotonic_regression(y: Any, *, weights: Any = None, increasing: bool = True) -> OptimizeResult: ...
