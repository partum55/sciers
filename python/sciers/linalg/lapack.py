"""``scipy.linalg.lapack``: the functions of LAPACK by their names, such as ``dgesv``.

Signatures, defaults, checks, storage and the order of the results are SciPy's, and failure is in ``info``. Arrays are
converted to the element type of the function, and results are in Fortran order. ``overwrite_*`` arguments are accepted and
change nothing: inputs are never written to. Work arrays do not exist here: ``*_lwork`` functions and ``lwork=-1`` give the
sizes that the reference has as the best ones, and ``lwork`` is only checked.
"""

from .._sciers import _blas, _lapack
from . import _f2py, _lapack_families
from ._f2py import error

__all__ = ["error", "get_lapack_funcs", "ilaver"]


def _names():
    for name, family, letter in _lapack.names():
        yield name, family, letter
        if hasattr(_lapack_families, f"{family}_lwork"):
            yield f"{name}_lwork", f"{family}_lwork", letter
    yield from (("slamch", "lamch", "s"), ("dlamch", "lamch", "d"))


_ROUTINES = _f2py.routines(_names(), _lapack_families, _lapack.call, "flapack", _blas.Quick.lapack)
globals().update(_ROUTINES[False])

_ALIAS = {f"{t}or{name}": f"{t}un{name}" for t in "cz"
          for name in ("ghr", "ghr_lwork", "gqr", "mqr", "grq")}


def ilaver():
    """``(major, minor, patch)`` of the LAPACK whose results these functions have."""
    return 3, 12, 0


def get_lapack_funcs(names, arrays=(), dtype=None, ilp64="preferred"):
    """The functions of LAPACK of these names, which are without the letter of the type, for ``arrays`` or ``dtype``.

    Gives one function for a string and a list for a sequence of them. All of them take sizes of 64 bits, so that
    ``ilp64`` only chooses the ``int_dtype`` that they name, and that of pivots: ``int32`` for ``False``, else ``int64``.
    """
    return _f2py.find(names, arrays, dtype, ilp64, "LAPACK", _ROUTINES, _ALIAS)
