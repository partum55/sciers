"""``scipy.stats`` on the Rust core."""

from . import _distributions, _statistics, contingency, mstats, qmc
from ._distributions import *
from ._statistics import *

__all__: list[str] = []
__all__ += _distributions.__all__
__all__ += _statistics.__all__
__all__ += ["contingency", "mstats", "qmc"]
