from typing import Any

from ._variable import ContinuousDistribution, DiscreteDistribution

__all__ = ["Binomial", "Logistic", "Normal", "Uniform"]

class Normal(ContinuousDistribution):
    def __init__(self, *, mu: Any = ..., sigma: Any = ..., **kwargs: Any) -> None: ...

class Logistic(ContinuousDistribution):
    def __init__(self, **kwargs: Any) -> None: ...

class Uniform(ContinuousDistribution):
    def __init__(self, *, a: Any = ..., b: Any = ..., **kwargs: Any) -> None: ...

class Binomial(DiscreteDistribution):
    def __init__(self, *, n: Any, p: Any, **kwargs: Any) -> None: ...
