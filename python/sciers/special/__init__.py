"""``scipy.special`` on the Rust core.

Most functions work on every element of their arguments, which are broadcast together. They compute in double
precision, and give ``float32`` if the arguments are ``float32`` together, else ``float64``: integers count as
``float64``, and Python numbers do not count next to an array. All are for real numbers, except ``lambertw``, ``exp2``,
``exp10``, ``expm1``, ``log1p``, ``sinc`` and Carlson's elliptic integrals.
"""

from . import _base, _combinatorics, _distributions, _elementary, _errors
from ._base import *
from ._combinatorics import *
from ._distributions import *
from ._elementary import *
from ._errors import *

__all__: list[str] = []
__all__ += _base.__all__
__all__ += _combinatorics.__all__
__all__ += _distributions.__all__
__all__ += _elementary.__all__
__all__ += _errors.__all__
