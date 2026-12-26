"""Contingency tables: ``scipy.stats.contingency``."""

from ._statistics import _contingency
from ._statistics._categorical import chi2_contingency
from ._statistics._contingency import *

__all__ = _contingency.__all__ + ["chi2_contingency"]
