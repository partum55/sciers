"""SciPy's API on a Rust core, built on top of ``numers.Array``."""

from . import integrate, interpolate, linalg, optimize, special
from ._sciers import __version__

__all__ = ["__version__", "integrate", "interpolate", "linalg", "optimize", "special"]
