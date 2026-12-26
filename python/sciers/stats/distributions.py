"""``scipy.stats.distributions``: the univariate distributions by name."""

from . import _distributions as _all
from ._distributions._continuous import rv_histogram
from ._distributions._infrastructure import rv_continuous, rv_discrete, rv_frozen  # noqa: F401
from ._statistics import entropy

_names = [name for name in _all.__all__ if isinstance(getattr(_all, name), (rv_continuous, rv_discrete))]
globals().update({name: getattr(_all, name) for name in _names})

__all__ = ["entropy", "rv_continuous", "rv_discrete", "rv_histogram", *_names]  # noqa: PLE0604
