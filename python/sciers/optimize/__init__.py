"""``scipy.optimize`` on the Rust core.

Functions to optimize are called with ``numers.Array`` (or ``float``, where there is one variable), and results hold
``numers.Array``.
"""

from . import (
    _assignment,
    _base,
    _derivative_free,
    _global,
    _hessian,
    _isotonic,
    _legacy,
    _linprog,
    _nonlin,
    _roots,
    _tnc,
    elementwise,
)
from ._assignment import *
from ._base import *
from ._derivative_free import *
from ._global import *
from ._hessian import *
from ._isotonic import *
from ._legacy import *
from ._linprog import *
from ._nonlin import *
from ._roots import *
from ._shgo import *
from ._tnc import *

__all__: list[str] = ["elementwise"]
__all__ += _assignment.__all__
__all__ += _base.__all__
__all__ += _derivative_free.__all__
__all__ += _hessian.__all__
__all__ += _isotonic.__all__
__all__ += _linprog.__all__
__all__ += _global.__all__
__all__ += _legacy.__all__
__all__ += _nonlin.__all__
__all__ += _roots.__all__
__all__ += _shgo.__all__
__all__ += _tnc.__all__
