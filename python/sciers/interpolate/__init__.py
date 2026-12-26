"""``scipy.interpolate`` on the Rust core.

Interpolants are objects to call with new points; they hold ``numers.Array`` and give ``numers.Array``.
"""

from . import _base
from ._base import *

__all__: list[str] = []
__all__ += _base.__all__
