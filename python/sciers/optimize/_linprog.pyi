from collections.abc import Mapping
from typing import Any

from ._base import OptimizeResult

__all__ = ["linprog", "linprog_verbose_callback", "milp"]

def linprog(c: Any, A_ub: Any = None, b_ub: Any = None, A_eq: Any = None, b_eq: Any = None, bounds: Any = (0, None),
            method: str = "highs", callback: Any = None, options: Mapping[str, Any] | None = None, x0: Any = None,
            integrality: Any = None) -> OptimizeResult: ...
def milp(c: Any, *, integrality: Any = None, bounds: Any = None, constraints: Any = None,
         options: Mapping[str, Any] | None = None) -> OptimizeResult: ...
def linprog_verbose_callback(res: Mapping[str, Any]) -> None: ...
