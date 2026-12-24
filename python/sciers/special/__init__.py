"""``scipy.special`` on the Rust core.

Most functions work on every element of their arguments, which are broadcast together. They compute in double
precision, and give ``float32`` if the arguments are ``float32`` together, else ``float64``: integers count as
``float64``, and Python numbers do not count next to an array. All are for real numbers except ``lambertw``.
"""

from . import _base
from ._base import *

__all__: list[str] = []
__all__ += _base.__all__
