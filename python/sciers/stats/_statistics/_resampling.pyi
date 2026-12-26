from typing import Any

__all__ = [
    "BootstrapMethod", "MonteCarloMethod", "PermutationMethod", "bootstrap", "monte_carlo_test", "permutation_test",
    "power",
]

def resampled(run: Any, samples: Any, *, axis: Any, nan_policy: str = ..., keepdims: bool = ..., paired: Any =
        ...) -> Any: ...

class BootstrapResult:
    confidence_interval: Any
    bootstrap_distribution: Any
    standard_error: Any
    def __init__(self, confidence_interval: Any, bootstrap_distribution: Any, standard_error: Any) -> None: ...

def bootstrap(data: Any, statistic: Any, *, n_resamples: Any = ..., batch: Any = ..., vectorized: Any = ..., paired: Any
        = ..., axis: Any = ..., confidence_level: Any = ..., alternative: str = ..., method: Any = ...,
        bootstrap_result: Any = ..., rng: Any = ..., random_state: Any = ...) -> Any: ...

class MonteCarloTestResult:
    statistic: Any
    pvalue: Any
    null_distribution: Any
    def __init__(self, statistic: Any, pvalue: Any, null_distribution: Any) -> None: ...

def monte_carlo_test(data: Any, rvs: Any, statistic: Any, *, vectorized: Any = ..., n_resamples: Any = ..., batch: Any =
        ..., alternative: str = ..., axis: Any = ..., sample: Any = ...) -> Any: ...

class PowerResult:
    power: Any
    pvalues: Any
    def __init__(self, power: Any, pvalues: Any) -> None: ...

def power(test: Any, rvs: Any, n_observations: Any, *, significance: Any = ..., vectorized: Any = ..., n_resamples: Any
        = ..., batch: Any = ..., kwargs: Any = ...) -> Any: ...

class PermutationTestResult:
    statistic: Any
    pvalue: Any
    null_distribution: Any
    def __init__(self, statistic: Any, pvalue: Any, null_distribution: Any) -> None: ...

def permutation_test(data: Any, statistic: Any, *, permutation_type: Any = ..., vectorized: Any = ..., n_resamples: Any
        = ..., batch: Any = ..., alternative: str = ..., axis: Any = ..., rng: Any = ..., random_state: Any =
        ...) -> Any: ...

class ResamplingMethod:
    n_resamples: Any
    batch: Any
    def __init__(self, n_resamples: Any = ..., batch: Any = ...) -> None: ...

class MonteCarloMethod(ResamplingMethod):
    n_resamples: Any
    batch: Any
    rvs: Any
    rng: Any
    def __init__(self, n_resamples: Any = ..., batch: Any = ..., rvs: Any = ..., rng: Any = ...) -> None: ...

class PermutationMethod(ResamplingMethod):
    n_resamples: Any
    batch: Any
    rng: Any
    def __init__(self, n_resamples: Any = ..., batch: Any = ..., random_state: Any = ..., *, rng: Any =
        ...) -> None: ...

class BootstrapMethod(ResamplingMethod):
    n_resamples: Any
    batch: Any
    rng: Any
    method: Any
    def __init__(self, n_resamples: Any = ..., batch: Any = ..., random_state: Any = ..., method: Any = ..., *, rng: Any
        = ...) -> None: ...
