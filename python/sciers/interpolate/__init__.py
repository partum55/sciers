"""``scipy.interpolate`` on the Rust core.

Interpolants are objects to call with new points; they hold ``numers.Array`` and give ``numers.Array``.
"""

from . import _base, _scattered, _surfaces
from ._base import *
from ._scattered import *
from ._surfaces import *

__all__: list[str] = []
__all__ += _base.__all__
__all__ += _scattered.__all__
__all__ += _surfaces.__all__
