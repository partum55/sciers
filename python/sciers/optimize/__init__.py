"""``scipy.optimize`` on the Rust core.

Functions to optimize are called with ``numers.Array`` (or ``float``, where there is one variable), and results hold
``numers.Array``.
"""

from . import _base
from ._base import *

__all__: list[str] = []
__all__ += _base.__all__
