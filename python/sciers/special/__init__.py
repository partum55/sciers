"""``scipy.special`` on the Rust core.

Most functions work on every element of their arguments, which are broadcast together. They compute in double
precision, and give ``float32`` if the arguments are ``float32`` together, else ``float64``: integers count as
``float64``, and Python numbers do not count next to an array.
"""

from . import (
    _base,
    _bessel,
    _combinatorics,
    _distributions,
    _elementary,
    _ellipsoidal,
    _errors,
    _hypergeometric,
    _integrals,
    _legendre,
    _mathieu,
    _orthogonal,
    _parabolic,
    _spheroidal,
)
from ._base import *
from ._bessel import *
from ._combinatorics import *
from ._distributions import *
from ._elementary import *
from ._ellipsoidal import *
from ._errors import *
from ._hypergeometric import *
from ._integrals import *
from ._legendre import *
from ._mathieu import *
from ._orthogonal import *
from ._parabolic import *
from ._spheroidal import *

__all__: list[str] = []
__all__ += _base.__all__
__all__ += _combinatorics.__all__
__all__ += _distributions.__all__
__all__ += _elementary.__all__
__all__ += _errors.__all__
__all__ += _bessel.__all__
__all__ += _integrals.__all__
__all__ += _hypergeometric.__all__
__all__ += _orthogonal.__all__
__all__ += _legendre.__all__
__all__ += _parabolic.__all__
__all__ += _mathieu.__all__
__all__ += _spheroidal.__all__
__all__ += _ellipsoidal.__all__
