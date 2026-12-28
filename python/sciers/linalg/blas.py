"""``scipy.linalg.blas``: the functions of BLAS by their names, such as ``dgemm``.

Signatures, defaults, checks and results are SciPy's. Arrays are converted to the element type of the function, and
results are in Fortran order. ``overwrite_*`` arguments are accepted and change nothing: inputs are never written to, also
not by the functions that SciPy lets write to them, such as ``daxpy``.
"""

from .._sciers import _blas
from . import _blas_families, _f2py
from ._f2py import error

__all__ = ["error", "find_best_blas_type", "get_blas_funcs"]

_ROUTINES = _f2py.routines(_blas.names(), _blas_families, _blas.call, "fblas",
                          lambda name, narrow: _blas.Quick.blas(name))
globals().update(_ROUTINES[False])

_ALIAS = {"cnrm2": "scnrm2", "znrm2": "dznrm2", "cdot": "cdotc", "zdot": "zdotc", "cger": "cgerc", "zger": "zgerc",
          "sdotc": "sdot", "sdotu": "sdot", "ddotc": "ddot", "ddotu": "ddot"}


def find_best_blas_type(arrays=(), dtype=None):
    """``(prefix, dtype, prefer_fortran)`` of the functions of BLAS and LAPACK for ``arrays``, or for ``dtype`` if there
    are none: the letter and the element type that hold the most general of them, and whether that one is in Fortran
    order.
    """
    return _f2py.best_type(arrays, dtype)


def get_blas_funcs(names, arrays=(), dtype=None, ilp64="preferred"):
    """The functions of BLAS of these names, which are without the letter of the type, for ``arrays`` or ``dtype``.

    Gives one function for a string and a list for a sequence of them. All of them take sizes of 64 bits, so that
    ``ilp64`` only chooses the ``int_dtype`` that they name: ``int32`` for ``False``, else ``int64``.
    """
    return _f2py.find(names, arrays, dtype, ilp64, "BLAS", _ROUTINES, _ALIAS)
