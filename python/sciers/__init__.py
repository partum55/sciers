"""SciPy's API on a Rust core, built on top of ``numers.Array``."""

from . import (
    cluster,
    constants,
    datasets,
    differentiate,
    fft,
    fftpack,
    integrate,
    interpolate,
    io,
    linalg,
    ndimage,
    optimize,
    signal,
    sparse,
    spatial,
    special,
    stats,
)
from ._sciers import __version__

__all__ = ["__version__", "cluster", "constants", "datasets", "differentiate", "fft", "fftpack", "integrate", "interpolate", "io", "linalg", "ndimage", "optimize", "signal", "sparse", "spatial", "special", "stats"]
