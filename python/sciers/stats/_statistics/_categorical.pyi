from typing import Any

__all__ = [
    "barnard_exact", "binomtest", "boschloo_exact", "chi2_contingency", "fisher_exact", "poisson_means_test",
]

class Chi2ContingencyResult(tuple):
    statistic: Any
    pvalue: Any
    dof: Any
    expected_freq: Any

class BarnardExactResult(tuple):
    statistic: Any
    pvalue: Any

class BoschlooExactResult(tuple):
    statistic: Any
    pvalue: Any

def chi2_contingency(observed: Any, correction: Any = ..., lambda_: Any = ..., *, method: Any = ...) -> Any: ...

def fisher_exact(table: Any, alternative: str = ..., *, method: Any = ...) -> Any: ...

def barnard_exact(table: Any, alternative: str = ..., pooled: Any = ..., n: Any = ...) -> Any: ...

def boschloo_exact(table: Any, alternative: str = ..., n: Any = ...) -> Any: ...

class BinomTestResult:
    def __init__(self, k: Any, n: Any, alternative: str, statistic: Any, pvalue: Any) -> None: ...
    def proportion_ci(self, confidence_level: Any = ..., method: Any = ...) -> Any: ...

def binomtest(k: Any, n: Any, p: Any = ..., alternative: str = ...) -> Any: ...

def poisson_means_test(k1: Any, n1: Any, k2: Any, n2: Any, *, diff: Any = ..., alternative: str = ...) -> Any: ...
