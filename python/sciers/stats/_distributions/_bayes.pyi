from typing import Any, NamedTuple

__all__ = ["bayes_mvs", "mvsdist"]

class Mean(NamedTuple):
    statistic: Any
    minmax: Any

class Variance(NamedTuple):
    statistic: Any
    minmax: Any

class Std_dev(NamedTuple):
    statistic: Any
    minmax: Any

def bayes_mvs(data: Any, alpha: float = ...) -> tuple[Mean, Variance, Std_dev]: ...
def mvsdist(data: Any) -> tuple[Any, Any, Any]: ...
