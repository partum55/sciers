from typing import Any

from numers import Array

from ._base import OptimizeResult

__all__ = ["linear_sum_assignment", "quadratic_assignment"]

def linear_sum_assignment(cost_matrix: Any, maximize: bool = False) -> tuple[Array, Array]: ...
def quadratic_assignment(A: Any, B: Any, method: str = "faq", options: dict[str, Any] | None = None) -> OptimizeResult: ...
