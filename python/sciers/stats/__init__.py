"""``scipy.stats`` on the Rust core."""

import functools as _functools
import inspect as _inspect
import sys as _sys

import numers as _nm

from . import _distributions, _statistics, contingency, distributions, mstats, qmc, sampling
from ._distributions import *
from ._statistics import *

__all__: list[str] = []
__all__ += _distributions.__all__
__all__ += _statistics.__all__
__all__ += ["contingency", "distributions", "mstats", "qmc", "sampling"]


def _takes_numpy_masked(function, module):
    """``function`` with NumPy's masked arrays given to it as numers ones: to numers they are plain arrays, in which
    what is masked would count.
    """
    @_functools.wraps(function)
    def call(*args, **kwargs):
        numpy = _sys.modules.get("numpy")  # unless it is imported, nothing is masked by it
        if numpy is not None:
            def own(x):
                if isinstance(x, numpy.ma.MaskedArray):
                    return _nm.ma.array(numpy.asarray(x.data), mask=numpy.ma.getmaskarray(x))
                return x

            args = [own(x) for x in args]
            kwargs = {name: own(x) for name, x in kwargs.items()}
        return function(*args, **kwargs)

    call.__module__ = module  # where pickle looks for it
    return call


_wrapped = {}  # a function with two names stays one
for _namespace, _names in [(globals(), __all__), *((vars(m), m.__all__) for m in (contingency, distributions, mstats))]:
    for _name in _names:
        _function = _namespace[_name]
        if _inspect.isfunction(_function):
            if _function not in _wrapped:
                _wrapped[_function] = _takes_numpy_masked(_function, _namespace["__name__"])
            _namespace[_name] = _wrapped[_function]
del _wrapped, _namespace, _names, _name, _function
