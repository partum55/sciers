from typing import Any

__all__ = [
    "chatterjeexi", "kendalltau", "linregress", "page_trend_test", "pearsonr", "pointbiserialr", "siegelslopes",
    "somersd", "spearmanr", "spearmanrho", "theilslopes", "weightedtau",
]

class PearsonRResultBase(tuple):
    statistic: Any
    pvalue: Any

class LinregressResult(tuple):
    slope: Any
    intercept: Any
    rvalue: Any
    pvalue: Any
    stderr: Any

class TheilslopesResult(tuple):
    slope: Any
    intercept: Any
    low_slope: Any
    high_slope: Any

class SiegelslopesResult(tuple):
    slope: Any
    intercept: Any

class PageTrendTestResult(tuple):
    statistic: Any
    pvalue: Any
    method: Any

class SomersDResult:
    statistic: Any
    pvalue: Any
    table: Any
    def __init__(self, statistic: Any, pvalue: Any, table: Any) -> None: ...

class PearsonRResult(tuple):
    statistic: Any
    pvalue: Any
    def confidence_interval(self, confidence_level: Any = ..., method: Any = ...) -> Any: ...

def pearsonr(x: Any, y: Any, *, alternative: str = ..., method: Any = ..., axis: Any = ...) -> Any: ...

def pointbiserialr(x: Any, y: Any, *, axis: Any = ..., nan_policy: str = ..., keepdims: bool = ...) -> Any: ...

def spearmanrho(x: Any, y: Any, /, *, alternative: str = ..., method: Any = ..., axis: Any = ..., nan_policy: str = ...,
        keepdims: bool = ...) -> Any: ...

def spearmanr(a: Any, b: Any = ..., axis: Any = ..., nan_policy: str = ..., alternative: str = ...) -> Any: ...

def kendalltau(x: Any, y: Any, *, nan_policy: str = ..., method: Any = ..., variant: str = ..., alternative: str = ...,
        axis: Any = ..., keepdims: bool = ...) -> Any: ...

def weightedtau(x: Any, y: Any, rank: Any = ..., weigher: Any = ..., additive: Any = ..., *, axis: Any = ...,
        nan_policy: str = ..., keepdims: bool = ...) -> Any: ...

def chatterjeexi(x: Any, y: Any, *, axis: Any = ..., y_continuous: Any = ..., method: Any = ..., nan_policy: str = ...,
        keepdims: bool = ...) -> Any: ...

def somersd(x: Any, y: Any = ..., alternative: str = ...) -> Any: ...

def page_trend_test(data: Any, ranked: Any = ..., predicted_ranks: Any = ..., method: Any = ...) -> Any: ...

def linregress(x: Any, y: Any, alternative: str = ..., *, axis: Any = ..., nan_policy: str = ..., keepdims: bool =
        ...) -> Any: ...

def theilslopes(y: Any, x: Any = ..., alpha: Any = ..., method: Any = ..., *, axis: Any = ..., nan_policy: str = ...,
        keepdims: bool = ...) -> Any: ...

def siegelslopes(y: Any, x: Any = ..., method: Any = ..., *, axis: Any = ..., nan_policy: str = ..., keepdims: bool =
        ...) -> Any: ...
