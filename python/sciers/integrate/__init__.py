"""``scipy.integrate`` on the Rust core: integrals of functions and samples, and differential equations."""

from . import _base
from ._base import *

__all__: list[str] = []
__all__ += _base.__all__
