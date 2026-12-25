
from ._infrastructure import rv_discrete

__all__ = [
    "bernoulli", "betabinom", "betanbinom", "binom", "boltzmann", "dlaplace", "geom", "hypergeom", "logser",
    "nbinom", "nchypergeom_fisher", "nchypergeom_wallenius", "nhypergeom", "planck", "poisson", "poisson_binom",
    "randint", "skellam", "yulesimon", "zipf", "zipfian",
]

bernoulli: rv_discrete
betabinom: rv_discrete
betanbinom: rv_discrete
binom: rv_discrete
boltzmann: rv_discrete
dlaplace: rv_discrete
geom: rv_discrete
hypergeom: rv_discrete
logser: rv_discrete
nbinom: rv_discrete
nchypergeom_fisher: rv_discrete
nchypergeom_wallenius: rv_discrete
nhypergeom: rv_discrete
planck: rv_discrete
poisson: rv_discrete
poisson_binom: rv_discrete
randint: rv_discrete
skellam: rv_discrete
yulesimon: rv_discrete
zipf: rv_discrete
zipfian: rv_discrete
