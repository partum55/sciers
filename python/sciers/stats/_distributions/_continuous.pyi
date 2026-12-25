from typing import Any

from ._infrastructure import rv_continuous

__all__ = [
    "beta", "cauchy", "chi", "chi2", "erlang", "expon", "f", "gamma", "gumbel_l", "gumbel_r", "halfnorm",
    "invgamma", "laplace", "logistic", "lognorm", "norm", "pareto", "rayleigh", "rv_histogram", "t", "truncnorm",
    "uniform", "weibull_max", "weibull_min",
]

class rv_histogram(rv_continuous):
    def __init__(self, histogram: Any, *args: Any, density: bool | None = ..., **kwargs: Any) -> None: ...

beta: rv_continuous
cauchy: rv_continuous
chi: rv_continuous
chi2: rv_continuous
erlang: rv_continuous
expon: rv_continuous
f: rv_continuous
gamma: rv_continuous
gumbel_l: rv_continuous
gumbel_r: rv_continuous
halfnorm: rv_continuous
invgamma: rv_continuous
laplace: rv_continuous
logistic: rv_continuous
lognorm: rv_continuous
norm: rv_continuous
pareto: rv_continuous
rayleigh: rv_continuous
t: rv_continuous
truncnorm: rv_continuous
uniform: rv_continuous
weibull_max: rv_continuous
weibull_min: rv_continuous
