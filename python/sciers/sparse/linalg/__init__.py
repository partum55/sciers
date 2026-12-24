"""``scipy.sparse.linalg`` on the Rust core."""

from . import _direct, _eigen, _iterative
from ._direct import *
from ._eigen import *
from ._iterative import *

__all__: list[str] = []
__all__ += _direct.__all__ + _eigen.__all__ + _iterative.__all__
