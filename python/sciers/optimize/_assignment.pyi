from typing import Any

from numers import Array

__all__ = ["linear_sum_assignment"]

def linear_sum_assignment(cost_matrix: Any, maximize: bool = False) -> tuple[Array, Array]: ...
