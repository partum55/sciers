"""``scipy.optimize`` on the Rust core.

Functions to optimize are called with ``numers.Array`` (or ``float``, where there is one variable), and results hold
``numers.Array``.
"""

from . import _assignment, _base, _isotonic
from ._assignment import *
from ._base import *
from ._isotonic import *

__all__: list[str] = []
__all__ += _assignment.__all__
__all__ += _base.__all__
__all__ += _isotonic.__all__
