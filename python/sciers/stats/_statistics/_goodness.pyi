from typing import Any

__all__ = [
    "anderson", "anderson_ksamp", "chisquare", "cramervonmises", "cramervonmises_2samp", "epps_singleton_2samp",
    "jarque_bera", "ks_1samp", "ks_2samp", "kstest", "kurtosistest", "normaltest", "power_divergence", "shapiro",
    "skewtest",
]

class SkewtestResult(tuple):
    statistic: Any
    pvalue: Any

class KurtosistestResult(tuple):
    statistic: Any
    pvalue: Any

class NormaltestResult(tuple):
    statistic: Any
    pvalue: Any

class ShapiroResult(tuple):
    statistic: Any
    pvalue: Any

class Power_divergenceResult(tuple):
    statistic: Any
    pvalue: Any

class KstestResult(tuple):
    statistic: Any
    pvalue: Any

class CramerVonMisesResult(tuple):
    statistic: Any
    pvalue: Any

class AndersonResult(tuple):
    statistic: Any
    critical_values: Any
    significance_level: Any

class Anderson_ksampResult(tuple):
    statistic: Any
    critical_values: Any
    pvalue: Any

class Epps_Singleton_2sampResult(tuple):
    statistic: Any
    pvalue: Any

class FitParams(tuple):
    loc: Any
    scale: Any

def skewtest(a: Any, axis: Any = ..., nan_policy: str = ..., alternative: str = ..., *, keepdims: bool =
        ...) -> Any: ...

def kurtosistest(a: Any, axis: Any = ..., nan_policy: str = ..., alternative: str = ..., *, keepdims: bool =
        ...) -> Any: ...

def normaltest(a: Any, axis: Any = ..., nan_policy: str = ..., *, keepdims: bool = ...) -> Any: ...

def jarque_bera(x: Any, *, axis: Any = ..., nan_policy: str = ..., keepdims: bool = ...) -> Any: ...

def shapiro(x: Any, *, axis: Any = ..., nan_policy: str = ..., keepdims: bool = ...) -> Any: ...

def power_divergence(f_obs: Any, f_exp: Any = ..., ddof: Any = ..., axis: Any = ..., lambda_: Any = ..., *, nan_policy:
        str = ..., keepdims: bool = ...) -> Any: ...

def chisquare(f_obs: Any, f_exp: Any = ..., ddof: Any = ..., axis: Any = ..., *, sum_check: Any = ..., nan_policy: str =
        ..., keepdims: bool = ...) -> Any: ...

def ks_1samp(x: Any, cdf: Any, args: Any = ..., alternative: str = ..., method: Any = ..., *, axis: Any = ...,
        nan_policy: str = ..., keepdims: bool = ..., **renamed: Any) -> Any: ...

def ks_2samp(data1: Any, data2: Any, alternative: str = ..., method: Any = ..., *, axis: Any = ..., nan_policy: str =
        ..., keepdims: bool = ..., **renamed: Any) -> Any: ...

def kstest(rvs: Any, cdf: Any, args: Any = ..., N: Any = ..., alternative: str = ..., method: Any = ..., *, axis: Any =
        ..., nan_policy: str = ..., keepdims: bool = ..., **renamed: Any) -> Any: ...

def cramervonmises(rvs: Any, cdf: Any, args: Any = ..., *, axis: Any = ..., nan_policy: str = ..., keepdims: bool =
        ...) -> Any: ...

def cramervonmises_2samp(x: Any, y: Any, method: Any = ..., *, axis: Any = ..., nan_policy: str = ..., keepdims: bool =
        ...) -> Any: ...

def anderson(x: Any, dist: str = ..., *, method: Any = ...) -> Any: ...

def anderson_ksamp(samples: Any, midrank: Any = ..., *, variant: str = ..., method: Any = ...) -> Any: ...

def epps_singleton_2samp(x: Any, y: Any, t: Any = ..., *, axis: Any = ..., nan_policy: str = ..., keepdims: bool =
        ...) -> Any: ...
