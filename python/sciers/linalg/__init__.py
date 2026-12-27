"""``scipy.linalg`` on the Rust core.

Arguments are anything ``numers.asarray`` takes, and results are ``numers.Array``. ``overwrite_*`` arguments are
accepted and change nothing: inputs are never written to.
"""

from . import _base, _schur, _structured
from ._base import *
from ._schur import *
from ._structured import *
from .blas import find_best_blas_type, get_blas_funcs
from .lapack import get_lapack_funcs

__all__: list[str] = []
__all__ += _base.__all__ + _schur.__all__ + _structured.__all__
__all__ += ["find_best_blas_type", "get_blas_funcs", "get_lapack_funcs"]
