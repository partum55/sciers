"""The pytest plugin of ``scipy_suite.py``: puts the functions of sciers into ``scipy.linalg`` and ``scipy.optimize``,
and its functions and classes into ``scipy.interpolate``.

SciPy's tests check NumPy types and SciPy's classes, so results are converted to them, and so are the arguments of
functions that the tests pass in. What is under test is what sciers computes, accepts and refuses.
"""

import abc
import functools
import inspect

import numers
import numpy as np
import sciers.interpolate
import sciers.linalg
import sciers.optimize
import scipy.interpolate
import scipy.linalg
import scipy.optimize
import scipy.signal
import scipy.sparse
import scipy.stats
from scipy._lib._array_api import xp_capabilities_table
from scipy.interpolate import _bsplines, _fitpack2, _fitpack_py, _rbfinterp

# The same classes, so that tests for warnings and errors see their own.
sciers.linalg.LinAlgWarning = scipy.linalg.LinAlgWarning
sciers.optimize.OptimizeWarning = scipy.optimize.OptimizeWarning
sciers.optimize.BracketError = scipy.optimize._optimize.BracketError
numers.linalg.LinAlgError = sciers.linalg.LinAlgError = np.linalg.LinAlgError
numers.exceptions.AxisError = np.exceptions.AxisError


def out(x):
    """A result of sciers as SciPy would give it."""
    if isinstance(x, numers.Array):
        return np.asarray(x)
    if isinstance(x, numers.generic):
        return np.asarray(x)[()]
    if isinstance(x, sciers.optimize.RootResults):
        return scipy.optimize.RootResults(**{k: v for k, v in x.items() if k != "converged"}
                                          | {"flag": 0 if x.converged else -2 if x.flag == "convergence error" else x.flag})
    if isinstance(x, sciers.optimize.OptimizeResult) or type(x) is dict:
        kind = dict if type(x) is dict else scipy.optimize.OptimizeResult
        return kind({k: out(v) for k, v in x.items()})
    if isinstance(x, sciers.optimize.LbfgsInvHessProduct):
        return scipy.optimize.LbfgsInvHessProduct(np.asarray(x.sk), np.asarray(x.yk))
    if type(x) in proxies:
        p = object.__new__(proxies[type(x)])
        p.__dict__["_ours"] = x
        return p
    if type(x) in (tuple, list):
        items = [out(v) for v in x]
        return x if all(a is b for a, b in zip(items, x, strict=True)) else type(x)(items)
    return x


def into(x):
    """An argument of a test as sciers takes it."""
    if isinstance(x, scipy.optimize.Bounds):
        return sciers.optimize.Bounds(x.lb, x.ub, x.keep_feasible)
    if type(x) is _bsplines.BSpline:  # from functions that are SciPy's still
        return sciers.interpolate.BSpline(x.t, x.c, x.k, x.extrapolate)
    if isinstance(x, Proxy):
        return x._ours
    if inspect.isclass(x) or not callable(x):
        return x

    def f(*args, **kwargs):
        return x(*map(out, args), **{k: out(v) for k, v in kwargs.items()})

    try:
        f.__signature__ = inspect.signature(x)
    except (TypeError, ValueError):
        pass
    return f


def swapped(ours, theirs):
    @functools.wraps(theirs)
    def f(*args, **kwargs):
        return out(ours(*map(into, args), **{k: into(v) for k, v in kwargs.items()}))

    # SciPy's tests look up here with which array libraries a function works.
    if theirs in xp_capabilities_table:
        xp_capabilities_table[f] = xp_capabilities_table[theirs]
    return f


def method(name, kind):
    """A method that calls that of the object or class of sciers. Subclasses that tests define get their own kind."""

    def f(self, *args, **kwargs):
        cls = self if inspect.isclass(self) else type(self)
        x = getattr(cls._kind if kind is classmethod else self._ours, name)
        x = out(x(*map(into, args), **{k: into(v) for k, v in kwargs.items()}))
        if name == "design_matrix":
            return scipy.sparse.csr_array(x)
        if name in ("roots", "solve") and type(x) is list:
            # SciPy gives an array of arrays.
            shape = self._ours.c.shape[2:]
            objects = np.empty(shape, dtype=object)
            for i in np.ndindex(shape):
                objects[i] = functools.reduce(lambda v, j: v[j], i, x)
            return objects
        if isinstance(x, Proxy) and cls not in proxies.values() and issubclass(cls, type(x)):
            object.__setattr__(x, "__class__", cls)
        return x

    return classmethod(f) if kind is classmethod else f


class Proxy(abc.ABC):
    """An object of a class of sciers whose attributes and results are converted."""

    def __init__(self, *args, **kwargs):
        self.__dict__["_ours"] = self._kind(*map(into, args), **{k: into(v) for k, v in kwargs.items()})

    def __getattr__(self, name):
        if name.startswith("__") or name == "_ours":
            raise AttributeError(name)
        return out(getattr(self._ours, name))

    def __setattr__(self, name, value):
        setattr(self._ours, name, numers.asarray(value) if isinstance(value, np.ndarray) else into(value))

    def __call__(self, *args, **kwargs):
        return out(self._ours(*map(into, args), **{k: into(v) for k, v in kwargs.items()}))

    def __reduce__(self):
        return out, (self._ours,)


proxies = {}


def proxied(ours, theirs):
    """A stand-in for a class of SciPy that makes objects of ``ours``."""
    if ours not in proxies:
        bases = tuple(proxied(b, None) for b in ours.__bases__ if b.__name__ in sciers.interpolate.__all__)
        content = {"_kind": ours}
        for name, v in inspect.getmembers_static(ours):
            if inspect.isfunction(v) and not name.startswith("__"):
                content[name] = method(name, None)
            elif isinstance(v, classmethod | staticmethod):
                content[name] = method(name, classmethod)
            elif isinstance(v, list | tuple):
                content[name] = v
        proxies[ours] = abc.ABCMeta(ours.__name__, bases or (Proxy,), content)
        if ours is sciers.interpolate.BSpline:
            proxies[ours].register(_bsplines.BSpline)
    if theirs in xp_capabilities_table:
        xp_capabilities_table[proxies[ours]] = xp_capabilities_table[theirs]
    return proxies[ours]


for ours, theirs in ((sciers.linalg, scipy.linalg), (sciers.optimize, scipy.optimize),
                     (sciers.interpolate, scipy.interpolate), (sciers.interpolate, _fitpack_py),
                     (sciers.interpolate, _fitpack2), (sciers.interpolate, _rbfinterp)):
    for name in ours.__all__:
        if inspect.isfunction(getattr(ours, name)) and hasattr(theirs, name):
            setattr(theirs, name, swapped(getattr(ours, name), getattr(theirs, name)))
        elif theirs is scipy.interpolate or (theirs in (_fitpack2, _rbfinterp) and hasattr(theirs, name)):
            setattr(theirs, name, proxied(getattr(ours, name), getattr(theirs, name)))
