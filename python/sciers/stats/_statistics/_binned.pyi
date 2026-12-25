from typing import Any, NamedTuple

__all__ = ["binned_statistic", "binned_statistic_2d", "binned_statistic_dd"]

class BinnedStatisticResult(NamedTuple):
    statistic: Any
    bin_edges: Any
    binnumber: Any

class BinnedStatistic2dResult(NamedTuple):
    statistic: Any
    x_edge: Any
    y_edge: Any
    binnumber: Any

class BinnedStatisticddResult(NamedTuple):
    statistic: Any
    bin_edges: list[Any]
    binnumber: Any

def binned_statistic(x: Any, values: Any, statistic: Any = ..., bins: Any = ...,
                     range: Any = ...) -> BinnedStatisticResult: ...
def binned_statistic_2d(x: Any, y: Any, values: Any, statistic: Any = ..., bins: Any = ..., range: Any = ...,
                        expand_binnumbers: bool = ...) -> BinnedStatistic2dResult: ...
def binned_statistic_dd(sample: Any, values: Any, statistic: Any = ..., bins: Any = ..., range: Any = ...,
                        expand_binnumbers: bool = ...,
                        binned_statistic_result: Any = ...) -> BinnedStatisticddResult: ...
