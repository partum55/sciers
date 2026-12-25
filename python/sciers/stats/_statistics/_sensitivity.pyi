from typing import Any

__all__ = [
    "sobol_indices",
]

def saltelli_2010(f_A: Any, f_B: Any, f_AB: Any) -> Any: ...

class BootstrapSobolResult:
    first_order: Any
    total_order: Any
    def __init__(self, first_order: Any, total_order: Any) -> None: ...

class SobolResult:
    first_order: Any
    total_order: Any
    def __init__(self, first_order: Any, total_order: Any, _indices_method: Any, _f_A: Any, _f_B: Any, _f_AB: Any, _A:
        Any = ..., _B: Any = ..., _AB: Any = ..., _bootstrap_result: Any = ...) -> None: ...
    def bootstrap(self, confidence_level: Any = ..., n_resamples: Any = ...) -> Any: ...

def sobol_indices(*, func: Any, n: Any, dists: Any = ..., method: Any = ..., rng: Any = ..., random_state: Any =
        ...) -> Any: ...
