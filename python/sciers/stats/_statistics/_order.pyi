from typing import Any, NamedTuple

__all__ = [
    "cumfreq", "estimated_cdf", "percentileofscore", "quantile", "rankdata", "relfreq", "scoreatpercentile",
    "tiecorrect",
]

class CumfreqResult(NamedTuple):
    cumcount: Any
    lowerlimit: Any
    binsize: Any
    extrapoints: Any

class RelfreqResult(NamedTuple):
    frequency: Any
    lowerlimit: Any
    binsize: Any
    extrapoints: Any

def cumfreq(a: Any, numbins: int = ..., defaultreallimits: Any = ..., weights: Any = ...) -> CumfreqResult: ...
def estimated_cdf(x: Any, y: Any, *, method: str = ..., axis: int | None = ..., nan_policy: str = ...,
                  keepdims: bool | None = ...) -> Any: ...
def percentileofscore(a: Any, score: Any, kind: str = ..., nan_policy: str = ...) -> Any: ...
def quantile(x: Any, p: Any, *, method: str = ..., axis: int | None = ..., nan_policy: str = ...,
             keepdims: bool | None = ..., weights: Any = ...) -> Any: ...
def rankdata(a: Any, method: str = ..., *, axis: int | None = ..., nan_policy: str = ...) -> Any: ...
def relfreq(a: Any, numbins: int = ..., defaultreallimits: Any = ..., weights: Any = ...) -> RelfreqResult: ...
def scoreatpercentile(a: Any, per: Any, limit: Any = ..., interpolation_method: str = ...,
                      axis: int | None = ...) -> Any: ...
def tiecorrect(rankvals: Any) -> float: ...
