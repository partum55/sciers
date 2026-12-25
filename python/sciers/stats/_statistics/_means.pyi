from typing import Any

__all__ = [
    "alexandergovern", "combine_pvalues", "dunnett", "f_oneway", "false_discovery_control", "ttest_1samp", "ttest_ind",
    "ttest_ind_from_stats", "ttest_rel", "tukey_hsd",
]

class ConfidenceInterval(tuple):
    low: Any
    high: Any

class TtestResultBase(tuple):
    statistic: Any
    pvalue: Any

class Ttest_indResult(tuple):
    statistic: Any
    pvalue: Any

class F_onewayResult(tuple):
    statistic: Any
    pvalue: Any

class AlexanderGovernResult(tuple):
    statistic: Any
    pvalue: Any

class TtestResult(tuple):
    statistic: Any
    pvalue: Any
    def confidence_interval(self, confidence_level: Any = ...) -> Any: ...

def ttest_1samp(a: Any, popmean: Any, axis: Any = ..., nan_policy: str = ..., alternative: str = ..., *, keepdims: bool
        = ...) -> Any: ...

def ttest_rel(a: Any, b: Any, axis: Any = ..., nan_policy: str = ..., alternative: str = ..., *, keepdims: bool =
        ...) -> Any: ...

def ttest_ind(a: Any, b: Any, *, axis: Any = ..., equal_var: Any = ..., nan_policy: str = ..., alternative: str = ...,
        trim: Any = ..., method: Any = ..., keepdims: bool = ...) -> Any: ...

def ttest_ind_from_stats(mean1: Any, std1: Any, nobs1: Any, mean2: Any, std2: Any, nobs2: Any, equal_var: Any = ...,
        alternative: str = ...) -> Any: ...

def f_oneway(*samples: Any, axis: Any = ..., equal_var: Any = ..., nan_policy: str = ..., keepdims: bool =
        ...) -> Any: ...

def alexandergovern(*samples: Any, nan_policy: str = ..., axis: Any = ..., keepdims: bool = ...) -> Any: ...

class TukeyHSDResult:
    def __init__(self, statistic: Any, pvalue: Any, _ntreatments: Any, _df: Any, _stand_err: Any) -> None: ...
    def confidence_interval(self, confidence_level: Any = ...) -> Any: ...

def tukey_hsd(*samples: Any, equal_var: Any = ...) -> Any: ...

class DunnettResult:
    def __init__(self, statistic: Any, pvalue: Any, _alternative: Any, _lambda: Any, _df: Any, _std: Any, _mean_samples:
        Any, _mean_control: Any, _error: Any) -> None: ...
    def confidence_interval(self, confidence_level: Any = ...) -> Any: ...

def dunnett(*samples: Any, control: Any, alternative: str = ..., rng: Any = ..., random_state: Any = ...) -> Any: ...

def false_discovery_control(ps: Any, *, axis: Any = ..., method: Any = ...) -> Any: ...

def combine_pvalues(pvalues: Any, method: Any = ..., weights: Any = ..., *, axis: Any = ..., nan_policy: str = ...,
        keepdims: bool = ...) -> Any: ...
