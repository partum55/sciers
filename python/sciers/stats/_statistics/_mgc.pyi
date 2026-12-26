from typing import Any

__all__ = [
    "multiscale_graphcorr",
]

class MGCResult(tuple):
    statistic: Any
    pvalue: Any
    mgc_dict: Any

def multiscale_graphcorr(x: Any, y: Any, compute_distance: Any = ..., reps: Any = ..., workers: Any = ..., is_twosamp:
        Any = ..., random_state: Any = ...) -> Any: ...
