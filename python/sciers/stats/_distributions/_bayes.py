"""``bayes_mvs`` and ``mvsdist``, the distributions of the mean, variance and standard deviation behind a sample.

Follows ``scipy/stats/_morestats.py``; see ``crates/sciers/THIRD_PARTY.md``.
"""

import collections
import math

import numers as _nm

from ._continuous import invgamma, norm, t
from ._elementary import gengamma

__all__ = ["bayes_mvs", "mvsdist"]

Mean = collections.namedtuple("Mean", ("statistic", "minmax"))
Variance = collections.namedtuple("Variance", ("statistic", "minmax"))
Std_dev = collections.namedtuple("Std_dev", ("statistic", "minmax"))


def bayes_mvs(data, alpha=0.90):
    """The means of the distributions of ``mvsdist`` for the mean, variance and standard deviation behind ``data``,
    each with the interval that holds it with probability ``alpha``.
    """
    mean, variance, deviation = mvsdist(data)
    if alpha >= 1 or alpha <= 0:
        raise ValueError(f"0 < alpha < 1 is required, but {alpha=} was given.")
    return (Mean(mean.mean(), mean.interval(alpha)), Variance(variance.mean(), variance.interval(alpha)),
            Std_dev(deviation.mean(), deviation.interval(alpha)))


def mvsdist(data):
    """The distributions of the mean, variance and standard deviation of the normal variable that ``data`` samples,
    with Jeffreys' prior.
    """
    x = _nm.ravel(data)
    n = len(x)
    if n < 2:
        raise ValueError("Need at least 2 data-points.")
    mean = x.mean()
    spread = x.var()
    if n > 1000:
        # Normal to within the errors of so many points.
        return (norm(loc=mean, scale=math.sqrt(spread / n)),
                norm(loc=spread, scale=math.sqrt(2.0 / n) * spread),
                norm(loc=math.sqrt(spread), scale=math.sqrt(spread / (2.0 * n))))
    fac = n * spread / 2.0
    half = (n - 1) / 2.0
    return (t(n - 1, loc=mean, scale=math.sqrt(spread / (n - 1))),
            invgamma(half, scale=fac),
            gengamma(half, -2, scale=math.sqrt(fac)))
