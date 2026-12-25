from typing import Any

from ._base import OptimizeResult

__all__ = []

def trust_constr(f: Any, x0: Any, jac: Any, hess: Any, hessp: Any, args: tuple, bounds: Any, constraints: Any,
                 callback: Any, options: dict) -> OptimizeResult: ...
