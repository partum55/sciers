"""SciPy's API on a Rust core, built on top of ``numers.Array``."""

from . import integrate, linalg, optimize
from ._sciers import __version__

__all__ = ["__version__", "integrate", "linalg", "optimize"]
