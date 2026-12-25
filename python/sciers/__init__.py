"""SciPy's API on a Rust core, built on top of ``numers.Array``."""

from . import cluster, fft, integrate, interpolate, linalg, ndimage, optimize, signal, sparse, spatial, special, stats
from ._sciers import __version__

__all__ = ["__version__", "cluster", "fft", "integrate", "interpolate", "linalg", "ndimage", "optimize", "signal", "sparse", "spatial", "special", "stats"]
