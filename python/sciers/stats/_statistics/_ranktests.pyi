from typing import Any

__all__ = [
    "ansari", "bartlett", "brunnermunzel", "bws_test", "fligner", "friedmanchisquare", "kruskal", "levene",
    "mannwhitneyu", "median_test", "mood", "quantile_test", "ranksums", "wilcoxon",
]

class MannwhitneyuResult(tuple):
    statistic: Any
    pvalue: Any

class RanksumsResult(tuple):
    statistic: Any
    pvalue: Any

class WilcoxonResult(tuple):
    statistic: Any
    pvalue: Any

class KruskalResult(tuple):
    statistic: Any
    pvalue: Any

class FriedmanchisquareResult(tuple):
    statistic: Any
    pvalue: Any

class BrunnerMunzelResult(tuple):
    statistic: Any
    pvalue: Any

class AnsariResult(tuple):
    statistic: Any
    pvalue: Any

class LeveneResult(tuple):
    statistic: Any
    pvalue: Any

class FlignerResult(tuple):
    statistic: Any
    pvalue: Any

class BartlettResult(tuple):
    statistic: Any
    pvalue: Any

class MedianTestResult(tuple):
    statistic: Any
    pvalue: Any
    median: Any
    table: Any

def mannwhitneyu(x: Any, y: Any, use_continuity: Any = ..., alternative: str = ..., axis: Any = ..., method: Any = ...,
        *, nan_policy: str = ..., keepdims: bool = ...) -> Any: ...

def bws_test(x: Any, y: Any, *, alternative: str = ..., axis: Any = ..., method: Any = ...) -> Any: ...

def ranksums(x: Any, y: Any, alternative: str = ..., *, axis: Any = ..., nan_policy: str = ..., keepdims: bool =
        ...) -> Any: ...

def wilcoxon(x: Any, y: Any = ..., zero_method: str = ..., correction: Any = ..., alternative: str = ..., method: Any =
        ..., *, axis: Any = ..., nan_policy: str = ..., keepdims: bool = ..., **renamed: Any) -> Any: ...

def kruskal(*samples: Any, nan_policy: str = ..., axis: Any = ..., keepdims: bool = ...) -> Any: ...

def friedmanchisquare(*samples: Any, axis: Any = ..., nan_policy: str = ..., keepdims: bool = ...) -> Any: ...

def brunnermunzel(x: Any, y: Any, alternative: str = ..., distribution: str = ..., nan_policy: str = ..., *, axis: Any =
        ..., keepdims: bool = ...) -> Any: ...

def ansari(x: Any, y: Any, alternative: str = ..., *, axis: Any = ..., method: Any = ..., nan_policy: str = ...,
        keepdims: bool = ...) -> Any: ...

def mood(x: Any, y: Any, axis: Any = ..., alternative: str = ..., *, nan_policy: str = ..., keepdims: bool =
        ...) -> Any: ...

def levene(*samples: Any, center: str = ..., proportiontocut: Any = ..., axis: Any = ..., nan_policy: str = ...,
        keepdims: bool = ...) -> Any: ...

def fligner(*samples: Any, center: str = ..., proportiontocut: Any = ..., axis: Any = ..., nan_policy: str = ...,
        keepdims: bool = ...) -> Any: ...

def bartlett(*samples: Any, axis: Any = ..., nan_policy: str = ..., keepdims: bool = ...) -> Any: ...

def median_test(*samples: Any, ties: str = ..., correction: Any = ..., lambda_: Any = ..., nan_policy: str =
        ...) -> Any: ...

class QuantileTestResult:
    def __init__(self, statistic: Any, statistic_type: Any, pvalue: Any, x: Any, p: Any, alternative: str, axis: Any,
        keepdims: bool) -> None: ...
    def confidence_interval(self, confidence_level: Any = ...) -> Any: ...

def quantile_test(x: Any, *, q: Any = ..., p: Any = ..., alternative: str = ..., axis: Any = ..., keepdims: bool =
        ...) -> Any: ...
