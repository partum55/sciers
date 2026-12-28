"""The pytest plugin of ``scipy_suite.py``: puts the functions and classes of sciers into the modules of SciPy.

SciPy's tests check NumPy types and SciPy's classes, so results are converted to them, and so are the arguments of
functions that the tests pass in. What is under test is what sciers computes, accepts and refuses.
"""

import abc
import copy
import functools
import importlib
import inspect
import multiprocessing
import sys
import types
import weakref

import numers
import numpy as np
import sciers.cluster
import sciers.differentiate
import sciers.integrate
import sciers.interpolate
import sciers.linalg
import sciers.optimize
import sciers.signal
import sciers.spatial
import sciers.special
import sciers.stats
import scipy.cluster
import scipy.integrate
import scipy.interpolate
import scipy.linalg
import scipy.optimize
import scipy.signal
import scipy.sparse
import scipy.spatial
import scipy.special
import scipy.stats
import scipy.stats.sampling  # which the processes of workers do not import on their own
from sciers._signature import signature
from scipy._lib._array_api import xp_capabilities_table
from scipy.interpolate import _bsplines, _fitpack2, _fitpack_py, _rbfinterp

# The same classes, so that tests for warnings and errors see their own.
sciers.integrate._base.IntegrationWarning = sciers.integrate.IntegrationWarning = scipy.integrate.IntegrationWarning
sciers.linalg._base.LinAlgWarning = sciers.linalg.LinAlgWarning = scipy.linalg.LinAlgWarning
sciers.optimize._base.OptimizeWarning = sciers.optimize.OptimizeWarning = scipy.optimize.OptimizeWarning
sciers.optimize._base.BracketError = sciers.optimize.BracketError = scipy.optimize._optimize.BracketError
numers.linalg.LinAlgError = sciers.linalg._base.LinAlgError = sciers.linalg.LinAlgError = np.linalg.LinAlgError
numers.exceptions.AxisError = np.exceptions.AxisError


class Wrapped:
    """An object of sciers whose attributes, methods and calls give what SciPy would."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        x = getattr(self._inner, name)
        return swapped(x) if inspect.ismethod(x) else out(x)

    def __call__(self, *args):
        return out(self._inner(*args))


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
    if isinstance(x, (sciers.integrate.DenseOutput, sciers.integrate.OdeSolution)):
        return Wrapped(x)
    if type(x) in proxies:
        p = object.__new__(proxies[type(x)])
        p.__dict__["_ours"] = x
        return p
    if type(x) in (tuple, list):
        items = [out(v) for v in x]
        return x if all(a is b for a, b in zip(items, x, strict=True)) else type(x)(items)
    return x


CONSTRAINTS = dict, scipy.optimize.LinearConstraint, scipy.optimize.NonlinearConstraint


def into(x):
    """An argument of a test as sciers takes it."""
    if isinstance(x, scipy.optimize.Bounds):
        return sciers.optimize.Bounds(x.lb, x.ub, x.keep_feasible)
    if type(x) is _bsplines.BSpline:  # from functions that are SciPy's still
        return sciers.interpolate.BSpline(x.t, x.c, x.k, x.extrapolate)
    if isinstance(x, Proxy):
        return x._ours
    if isinstance(x, scipy.optimize.LinearConstraint):
        return sciers.optimize.LinearConstraint(x.A, x.lb, x.ub, x.keep_feasible)
    if isinstance(x, scipy.optimize.NonlinearConstraint):
        hess = into(x.hess)
        return sciers.optimize.NonlinearConstraint(into(x.fun), x.lb, x.ub, into(x.jac), hess, x.keep_feasible,
                                                   x.finite_diff_rel_step, x.finite_diff_jac_sparsity)
    if type(x) is dict:
        return {k: into(v) for k, v in x.items()}
    if type(x) in (tuple, list) and any(callable(v) or isinstance(v, CONSTRAINTS) for v in x):
        return type(x)(map(into, x))
    if inspect.isclass(x) or not callable(x):
        return SOLVERS.get(x, x) if inspect.isclass(x) else x
    if hasattr(x, "argtypes"):  # a function of ctypes
        return x

    def f(*args, **kwargs):
        return x(*map(out, args), **{k: out(v) for k, v in kwargs.items()})

    # The attributes of events.
    f.__dict__.update(getattr(x, "__dict__", {}))
    try:
        f.__signature__ = signature(x)
    except (TypeError, ValueError):
        pass
    return f


def swapped(ours, theirs=None):
    @functools.wraps(ours if theirs is None else theirs)
    def f(*args, **kwargs):
        if isinstance(theirs, np.ufunc):
            kwargs.pop("sig", None)  # which loop of a ufunc to run
        return out(ours(*map(into, args), **{k: into(v) for k, v in kwargs.items()}))

    f.from_sciers = True  # for scipy_suite_trace
    # SciPy's tests look up here with which array libraries a function works.
    if theirs in xp_capabilities_table:
        xp_capabilities_table[f] = xp_capabilities_table[theirs]
    if isinstance(theirs, np.ufunc):
        f.types, f.nin, f.nout = theirs.types, theirs.nin, theirs.nout
    return f


def solver(ours):
    """A class of solvers in place of one of SciPy's."""
    def init(self, *args, **kwargs):
        Wrapped.__init__(self, ours(*map(into, args), **{k: into(v) for k, v in kwargs.items()}))

    order = getattr(ours, "error_estimator_order", None)
    return type(ours.__name__, (Wrapped,), {"__init__": init, "error_estimator_order": order})


# Modules whose functions are swapped one for one; classes need a stand-in, such as those below.
SWAPPED = ("integrate", "linalg", "optimize", "special", "fft", "ndimage", "signal", "signal.windows", "spatial",
           "spatial.distance", "spatial.transform", "cluster.hierarchy", "cluster.vq", "sparse", "sparse.linalg",
           "sparse.csgraph", "stats", "stats.contingency", "stats.mstats", "stats.qmc", "optimize.elementwise", "differentiate",
           "stats.distributions", "constants", "fftpack", "io", "io.arff", "io.matlab", "io.wavfile", "datasets",
           "linalg.blas", "linalg.lapack", "linalg.interpolative")
for module in SWAPPED:
    ours, theirs = (importlib.import_module(f"{root}.{module}") for root in ("sciers", "scipy"))
    for name in ours.__all__:
        if inspect.isfunction(getattr(ours, name)) or type(getattr(ours, name)) is type(sciers.special.erf):
            old = getattr(theirs, name)
            new = swapped(getattr(ours, name), old)
            setattr(theirs, name, new)
            # Some tests take it from the private module that defines it.
            private = scipy.special._ufuncs if isinstance(old, np.ufunc) else sys.modules.get(getattr(old, "__module__", None))
            if getattr(private, name, None) is old:
                setattr(private, name, new)

SOLVERS = {}
for name in ("RK23", "RK45", "DOP853", "Radau", "BDF"):
    ours = getattr(sciers.integrate, name)
    wrapped = solver(ours)
    SOLVERS[wrapped] = ours
    setattr(scipy.integrate, name, wrapped)
scipy.integrate.OdeSolution = swapped(sciers.integrate.OdeSolution, scipy.integrate.OdeSolution)


def method(name, kind):
    """A method that calls that of the object or class of sciers. Subclasses that tests define get their own kind."""

    def f(self, *args, **kwargs):
        cls = self if inspect.isclass(self) else type(self)
        x = getattr(cls._kind if kind is classmethod else self._ours, name)
        x = out(x(*map(into, args), **{k: into(v) for k, v in kwargs.items()}))
        if name == "design_matrix":
            return sout(x)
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


# Not into the private modules that define everything: what SciPy builds on its own splines should stay SciPy's.
ours = sciers.interpolate
for theirs in (scipy.interpolate, _fitpack_py, _fitpack2, _rbfinterp):
    for name in ours.__all__:
        if inspect.isfunction(getattr(ours, name)) and hasattr(theirs, name):
            setattr(theirs, name, swapped(getattr(ours, name), getattr(theirs, name)))
        elif theirs is scipy.interpolate or (theirs in (_fitpack2, _rbfinterp) and hasattr(theirs, name)):
            setattr(theirs, name, proxied(getattr(ours, name), getattr(theirs, name)))


# -- scipy.spatial -----------------------------------------------------------------------------------------------------

def named_metrics(name, at):
    """``cdist`` and ``pdist`` recognise their functions of pairs by name, which ``into`` would take from them."""
    theirs, ours = scipy.spatial.distance, sciers.spatial.distance
    pairs = {getattr(theirs, key): getattr(ours, key) for key in ours.__all__}
    usual = getattr(theirs, name)

    @functools.wraps(usual)
    def f(*args, **kwargs):
        metric = args[at] if len(args) > at else kwargs.get("metric")
        if not inspect.isfunction(metric) or metric not in pairs:
            return usual(*args, **kwargs)
        kwargs["metric"] = pairs[metric]
        args = args[:at] + args[at + 1:]
        return out(getattr(ours, name)(*map(into, args), **kwargs))

    setattr(theirs, name, f)


named_metrics("pdist", 1)
named_metrics("cdist", 2)


def query_ball_point(self, x, *args, **kwargs):
    """Many points get an array of lists, which ``numers`` cannot hold."""
    found = out(self._ours.query_ball_point(into(x), *args, **kwargs))
    shape = np.shape(x)[:-1]
    if shape and type(found) is list:
        objects = np.empty(shape, dtype=object)
        for i in np.ndindex(shape):
            objects[i] = functools.reduce(lambda v, j: v[j], i, found)
        return objects
    return found


for name in ("cKDTree", "KDTree", "Rectangle"):
    ours = getattr(sciers.spatial, name)
    stand_in = proxied(ours, getattr(scipy.spatial, name))
    if name != "Rectangle":
        stand_in.query_ball_point = query_ball_point
    setattr(scipy.spatial, name, stand_in)
scipy.spatial.cKDTree.register(scipy.spatial.KDTree)
for name in ("node", "leafnode", "innernode"):
    setattr(scipy.spatial.KDTree, name, getattr(sciers.spatial.KDTree, name))
scipy.spatial._ckdtree.cKDTreeNode = sciers.spatial._kdtree.cKDTreeNode


# -- scipy.cluster -----------------------------------------------------------------------------------------------------

# The same classes of warnings and errors; SciPy's classes of nodes and disjoint sets give way to those of sciers.
sciers.cluster.hierarchy.ClusterWarning = scipy.cluster.hierarchy.ClusterWarning
sciers.cluster.vq.ClusterError = scipy.cluster.vq.ClusterError
for name in ("ClusterNode", "DisjointSet"):
    for theirs in (scipy.cluster.hierarchy, sys.modules["scipy.cluster.hierarchy._hierarchy_impl"]):
        setattr(theirs, name, getattr(sciers.cluster.hierarchy, name))

# fft: the tests of _duccfft and of fftlog take some functions from the modules behind scipy.fft.
for name in ("_duccfft", "_duccfft.basic", "_duccfft.realtransforms", "_fftlog"):
    theirs = importlib.import_module(f"scipy.fft.{name}")
    for key in sciers.fft.__all__:
        if inspect.isfunction(getattr(sciers.fft, key)) and hasattr(theirs, key):
            setattr(theirs, key, swapped(getattr(sciers.fft, key), getattr(theirs, key)))

# SciPy's conftest makes multiprocessing use a fork server, whose processes must swap as well.
multiprocessing.set_forkserver_preload([__name__])


# -- scipy.signal: spectra, peaks and waveforms --------------------------------------------------------------------------

sciers.signal._spectral.PeakPropertyWarning = scipy.signal._peak_finding_utils.PeakPropertyWarning
for name in ("CZT", "ShortTimeFFT", "ZoomFFT"):
    setattr(scipy.signal, name, proxied(getattr(sciers.signal, name), getattr(scipy.signal, name)))
scipy.signal.ShortTimeFFT.__class_getitem__ = classmethod(types.GenericAlias)
# The tests of the class take it from the module that defines it.
importlib.import_module("scipy.signal._short_time_fft").ShortTimeFFT = scipy.signal.ShortTimeFFT


def sweep_poly(t, poly, phi=0, _ours=scipy.signal.sweep_poly):
    """``into`` takes a ``poly1d``, which can be called, for a function."""
    return _ours(t, poly.coeffs if isinstance(poly, np.poly1d) else poly, phi)


sweep_poly.from_sciers = True
scipy.signal.sweep_poly = scipy.signal._waveforms.sweep_poly = sweep_poly


# -- scipy.spatial.transform -------------------------------------------------------------------------------------------

def operator(name):
    """An operator or other special method that calls that of the object of sciers."""
    def f(self, *args):
        return out(getattr(self._ours, name)(*map(into, args)))

    return f


OPERATORS = ("__bool__", "__getitem__", "__len__", "__mul__", "__pow__", "__repr__", "__rmul__", "__setitem__")
for name in ("Rotation", "RigidTransform", "Slerp", "RotationSpline"):
    ours = getattr(sciers.spatial.transform, name)
    stand_in = proxied(ours, getattr(scipy.spatial.transform, name))
    for special in OPERATORS:
        if special in vars(ours):
            setattr(stand_in, special, operator(special))
    if "__iter__" in vars(ours):
        stand_in.__iter__ = lambda self: map(out, self._ours)
    # Calls of class and static methods count as calls of sciers for scipy_suite_trace.
    for value in vars(stand_in).values():
        if isinstance(value, classmethod):
            value.__func__.from_sciers = True
    setattr(scipy.spatial.transform, name, stand_in)


# -- scipy.signal: filtering -------------------------------------------------------------------------------------------

sciers.signal._filters_design.BadCoefficients = scipy.signal.BadCoefficients
# The tests of filter design take some functions from the module that defines them.
for key in sciers.signal._filters.__all__:
    theirs = sys.modules["scipy.signal._filter_design"]
    if inspect.isfunction(getattr(sciers.signal, key)) and hasattr(theirs, key):
        setattr(theirs, key, getattr(scipy.signal, key))


# The classes of linear systems make each other in ``__new__``, and have operators.
def system_proxy(ours):
    """A stand-in for a class of linear systems, whose objects take the class of those of sciers."""
    if ours in proxies:
        return proxies[ours]
    bases = tuple(system_proxy(b) for b in ours.__bases__ if b is not object) or (Proxy,)

    def new(cls, *args, **kwargs):
        return out(cls._kind(*map(into, args), **{k: into(v) for k, v in kwargs.items()}))

    content = {"_kind": ours, "__new__": new, "__init__": lambda self, *args, **kwargs: None,
               "__repr__": lambda self: repr(self._ours), "__array_ufunc__": None, "__array_priority__": 100.0,
               "__class_getitem__": classmethod(types.GenericAlias)}
    for name, v in vars(ours).items():
        if isinstance(v, staticmethod) and not name.startswith("__"):
            content[name] = staticmethod(swapped(v.__func__))
        if name in ("__mul__", "__rmul__", "__add__", "__radd__", "__sub__", "__rsub__", "__neg__", "__truediv__"):
            content[name] = lambda self, *args, _name=name: out(getattr(self._ours, _name)(*map(into, args)))
        elif inspect.isfunction(v) and not name.startswith("__"):
            content[name] = method(name, None)
    proxies[ours] = abc.ABCMeta(ours.__name__, bases, content)
    return proxies[ours]


for name in ("lti", "dlti", "TransferFunction", "ZerosPolesGain", "StateSpace"):
    ours = getattr(sciers.signal, name)
    setattr(scipy.signal, name, system_proxy(ours))
    for kind in ("Continuous", "Discrete"):
        if form := getattr(sciers.signal._filters_lti, name + kind, None):
            system_proxy(form)


def place_poles(*args, _place=scipy.signal.place_poles, **kwargs):
    """The result is an object with arrays in it."""
    result = _place(*args, **kwargs)
    result.__dict__.update({k: out(v) for k, v in result.__dict__.items()})
    return result


scipy.signal.place_poles = place_poles


def smoothed(*args, _smooth=scipy.signal.whittaker_henderson, **kwargs):
    """The result is a dictionary with attributes, which ``out`` does not know."""
    result = _smooth(*args, **kwargs)
    result.update({k: out(v) for k, v in result.items()})
    return result


scipy.signal.whittaker_henderson = smoothed


# -- scipy.linalg: structured matrices and solvers ---------------------------------------------------------------------

sciers.linalg._structured.ComplexWarning = np.exceptions.ComplexWarning


# -- scipy.linalg: Schur decompositions, matrix equations and functions of matrices ------------------------------------

for name in ("LogmExactlySingularWarning", "LogmNearlySingularWarning"):
    setattr(sciers.linalg._schur, name, getattr(importlib.import_module("scipy.linalg._matfuncs_inv_ssq"), name))


# -- scipy.sparse ------------------------------------------------------------------------------------------------------

# Its classes have operators, are subclassed and told apart, so they get stand-ins of their own. SciPy's ``longdouble``
# types are not in ``numers``.
scipy.sparse._sputils.supported_dtypes[:] = [t for t in scipy.sparse._sputils.supported_dtypes
                                             if t not in (np.longdouble, np.clongdouble)]

DUNDERS = ("__abs__", "__add__", "__bool__", "__contains__", "__delitem__", "__eq__", "__ge__", "__getitem__",
           "__gt__", "__iadd__", "__imul__", "__ior__", "__isub__", "__iter__", "__itruediv__", "__le__", "__len__",
           "__lt__", "__matmul__", "__mul__", "__ne__", "__neg__", "__or__", "__pow__", "__radd__", "__repr__",
           "__reversed__", "__rmatmul__", "__rmul__", "__ror__", "__round__", "__rsub__", "__rtruediv__",
           "__setitem__", "__str__", "__sub__", "__truediv__")
# Those of spmatrix whose two-dimensional results SciPy gives as ``np.matrix``, which ``numers`` has not.
MATRIX = ("todense", "sum", "mean", "argmax", "argmin", "maximum", "minimum", "__add__", "__radd__", "__sub__",
          "__rsub__", "__truediv__", "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__")
STANDS = weakref.WeakValueDictionary()
ARRAYS = weakref.WeakValueDictionary()  # so that an attribute is the same array each time
stands = {}


def sin(x):
    """An argument of a test as ``sciers.sparse`` takes it."""
    if isinstance(x, SparseStand):
        return x._ours
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return [sin(v) for v in x]
        try:
            return numers.asarray(x.view(np.ndarray))
        except TypeError:  # a type that ``numers`` has not
            return x
    if isinstance(x, np.generic):
        return numers.asarray(x)[()]
    if isinstance(x, scipy.sparse._base._spbase):  # an object that a function still of SciPy made
        cls = getattr(sciers.sparse, type(x).__name__)
        if x.format in ("csr", "csc", "bsr"):
            return cls(tuple(map(sin, (x.data, x.indices, x.indptr))), shape=x.shape)
        if x.format == "coo":
            return cls((sin(x.data), tuple(map(sin, x.coords))), shape=x.shape)
        return cls(sin(x.tocsr()))
    if type(x) in (tuple, list):
        return type(x)(map(sin, x))
    if type(x) is slice:
        return slice(sin(x.start), sin(x.stop), sin(x.step))
    if type(x) is dict:
        return {sin(k): sin(v) for k, v in x.items()}
    if inspect.isroutine(x) or type(x) is functools.partial:
        return lambda *args, **kwargs: sin(x(*map(sout, args), **{k: sout(v) for k, v in kwargs.items()}))
    return x


def sout(x):
    """A result of ``sciers.sparse`` as SciPy would give it."""
    if type(x) in stands:
        stand = STANDS.get(id(x))
        if stand is None:
            stand = object.__new__(stands[type(x)])
            object.__setattr__(stand, "_ours", x)
            STANDS[id(x)] = stand
        return stand
    if isinstance(x, numers.Array):
        array = ARRAYS.get(id(x))
        if array is None:
            array = ARRAYS[id(x)] = out(x)
        return array
    if isinstance(x, numers.generic):
        return out(x)
    if isinstance(x, numers.dtype):
        return np.dtype(x.name)
    if inspect.isclass(x) and issubclass(x, numers.generic):
        return np.dtype(x).type
    if type(x) in (tuple, list):
        return type(x)(map(sout, x))
    if type(x) is dict:
        return {sout(k): sout(v) for k, v in x.items()}
    if isinstance(x, types.GeneratorType):
        return map(sout, x)
    return x


def sparse_call(name, function, args, kwargs, matrix=False):
    given = [*args, *kwargs.values()]
    result = function(*map(sin, args), **{k: sin(v) for k, v in kwargs.items()})
    if result is NotImplemented:
        return result
    result = sout(result)
    if isinstance(result, np.ndarray):
        for a in given:  # ``out=`` comes back as the same array
            if (isinstance(a, np.ndarray) and a.shape == result.shape and a.dtype == result.dtype
                    and a.ctypes.data == result.ctypes.data):
                return a
        if result.ndim == 2 and (matrix and name in MATRIX or any(isinstance(a, np.matrix) for a in given)):
            return result.view(np.matrix)
    return result


class SparseStand(metaclass=abc.ABCMeta):
    __slots__ = ("__weakref__", "_ours")
    __array_priority__ = 10.1
    __class_getitem__ = classmethod(types.GenericAlias)
    __hash__ = None

    def __init__(self, *args, **kwargs):
        ours = self._kind(*map(sin, args), **{k: sin(v) for k, v in kwargs.items()})
        object.__setattr__(self, "_ours", ours)
        STANDS[id(ours)] = self

    def __getattr__(self, name):
        if name.startswith("__") or name == "_ours":
            raise AttributeError(name)
        value = getattr(self._ours, name)
        if name in ("rows", "data") and self._ours.format == "lil":
            lists = np.empty(len(value), dtype=object)
            for i, row in enumerate(value):
                lists[i] = row
            return lists
        if not inspect.isroutine(value):
            return sout(value)
        matrix = isinstance(self._ours, sciers.sparse.spmatrix)

        def f(*args, **kwargs):
            return sparse_call(name, value, args, kwargs, matrix)

        f.__name__, f.__doc__, f.from_sciers = name, value.__doc__, True
        return f

    def __setattr__(self, name, value):
        setattr(self._ours, name, sin(value))

    @property
    def __dict__(self):
        return {k: sout(v) for k, v in vars(self._ours).items()}

    def __reduce__(self):
        return sout, (self._ours,)

    def __copy__(self):
        return sout(copy.copy(self._ours))

    def __deepcopy__(self, memo):
        return sout(copy.deepcopy(self._ours, memo))


def dunder(name):
    def f(self, *args):
        value = getattr(self._ours, name)
        matrix = isinstance(self._ours, sciers.sparse.spmatrix)
        return sparse_call(name, value, args, {}, matrix)

    f.__name__, f.from_sciers = name, True
    return f


def scalar_array(self, dtype=None, copy=None):
    """``self`` as the only element of an array of objects."""
    array = np.empty((), dtype=object)
    array[()] = self
    return array


ORIGINALS = {}  # SciPy's class of each stand-in


class StandIn(abc.ABCMeta):
    def __instancecheck__(cls, x):
        # Also what SciPy's own modules, which imported its classes before, still make.
        return super().__instancecheck__(x) or isinstance(x, ORIGINALS.get(cls, ()))


def stand_in(ours):
    """The stand-in for a class of ``sciers.sparse``."""
    if ours not in stands:
        public = [b for b in ours.__mro__[1:] if b in (sciers.sparse.sparray, sciers.sparse.spmatrix)]
        content = {"_kind": ours, "__slots__": ()}
        if hasattr(ours, "_swap"):  # asked of the class by SciPy's ``coo_array.tocsr``
            content["_swap"] = staticmethod(ours._swap)
        for name in DUNDERS:
            found = inspect.getattr_static(ours, name, None)
            if found is not None and found is not getattr(object, name, None):
                content[name] = dunder(name)
        # The methods of dictionaries are listed on the class of DOK.
        if issubclass(ours, dict):
            # NumPy takes what has a length and items for a sequence, unless it is a dictionary or says otherwise.
            content["__array__"] = scalar_array
            for name in dir(dict):
                if not name.startswith("__") and name != "fromkeys":
                    content[name] = property(functools.partial(SparseStand.__getattr__, name=name))
            content["fromkeys"] = classmethod(lambda cls, *args: sout(cls._kind.fromkeys(*map(sin, args))))
        stands[ours] = StandIn(ours.__name__, tuple(map(stand_in, public)) or (SparseStand,), content)
    return stands[ours]


def index_functions(name):
    """``test_64bit`` replaces the functions that choose index types in SciPy's modules; ours then follow."""
    usual, original = getattr(sciers.sparse._sputils, name), getattr(scipy.sparse._coo, name)

    def f(*args, **kwargs):
        now = getattr(scipy.sparse._coo, name)
        if now is original:
            return usual(*args, **kwargs)
        return sin(now(*map(sout, args), **{k: sout(v) for k, v in kwargs.items()}))

    for module in [m for key, m in sys.modules.items() if key.startswith("sciers.sparse._")]:
        if getattr(module, name, None) is usual:
            setattr(module, name, f)


index_functions("get_index_dtype")
index_functions("downcast_intp_index")

# The same classes of warnings.
for name in ("SparseWarning", "SparseEfficiencyWarning"):
    for module in [m for key, m in sys.modules.items() if key.startswith("sciers.sparse")]:
        if hasattr(module, name):
            setattr(module, name, getattr(scipy.sparse, name))

# Some tests take names from the private modules.
PRIVATE = [sys.modules[f"scipy.sparse.{key}"] for key in ("_construct", "_extract", "_matrix_io", "_sputils")]
for name in [*sciers.sparse.__all__, "_compressed_sparse_stack"]:
    ours = getattr(sciers.sparse, name, None) or getattr(sys.modules.get("sciers.sparse._construct"), name, None)
    if inspect.isclass(ours):
        if issubclass(ours, Warning):
            continue
        new = stand_in(ours)
        if hasattr(scipy.sparse, name):
            ORIGINALS[new] = getattr(scipy.sparse, name)
            if isinstance(ORIGINALS[new], abc.ABCMeta):
                ORIGINALS[new].register(new)  # and SciPy's modules take the stand-in for theirs
    elif inspect.isfunction(ours):
        def new(*args, _name=name, _ours=ours, **kwargs):
            return sparse_call(_name, _ours, args, kwargs)

        functools.update_wrapper(new, ours)
        del new.__wrapped__  # the signature is that of sciers
        new.from_sciers = True
    else:
        continue
    for module in [scipy.sparse, *PRIVATE]:
        if hasattr(module, name):
            setattr(module, name, new)

scipy.sparse._csr.csr_array = scipy.sparse.csr_array
# csgraph asks ``isinstance(x, spmatrix)`` of SciPy's class, which is no abstract one that a stand-in could register with.
for module in [m for key, m in sys.modules.items() if key.startswith("scipy.sparse.csgraph.")]:
    if inspect.isclass(getattr(module, "spmatrix", None)):
        module.spmatrix = scipy.sparse.spmatrix
# Stand-ins count as SciPy's classes where SciPy asks what an object is.
scipy.sparse._base._spbase.register(SparseStand)
scipy.sparse._data._minmax_mixin = abc.ABCMeta("_minmax_mixin", (), {})
for ours, stand in stands.items():
    for module, name in (("_compressed", "_cs_matrix"), ("_data", "_data_matrix"), ("_data", "_minmax_mixin")):
        base = getattr(sys.modules[f"scipy.sparse.{module}"], name)
        if any(c.__name__ == name for c in ours.__mro__):
            base.register(stand)

into_before, out_before = into, out


def into(x):
    return x._ours if isinstance(x, SparseStand) else into_before(x)


def out(x):
    return sout(x) if type(x) in stands else out_before(x)


# -- scipy.sparse.csgraph ----------------------------------------------------------------------------------------------

sys.modules["sciers.sparse.csgraph._shortest_path"].NegativeCycleError = scipy.sparse.csgraph.NegativeCycleError

into_plain, out_plain = into, out


def into(x):
    if isinstance(x, np.ma.MaskedArray):  # its mask would be lost on the way
        return numers.ma.masked_array(into_plain(x.data), into_plain(np.ma.getmaskarray(x)))
    if isinstance(x, scipy.sparse._base._spbase):  # also those that functions still of SciPy made
        return sin(x)
    return into_plain(x)


def out(x):
    if isinstance(x, numers.ma.MaskedArray):
        return np.ma.masked_array(out_plain(x.data), out_plain(numers.ma.getmaskarray(x)))
    if type(x) is sciers.sparse.csgraph._flow.MaximumFlowResult:
        return type(x)(out_plain(x.flow_value), out_plain(x.flow))
    return out_plain(x)


# -- scipy.sparse.linalg: direct solvers -------------------------------------------------------------------------------

# Their arguments are the stand-ins and SciPy's own sparse objects, their results sparse objects, factorizations and
# functions that solve.


class SuperLUStand:
    """The stand-in for a factorization."""

    def __init__(self, ours):
        self._ours = ours

    def __getattr__(self, name):
        value = getattr(self._ours, name)
        return direct_call(name, value) if inspect.isroutine(value) else sout(value)


def direct_call(name, function):
    def f(*args, **kwargs):
        return sparse_call(name, function, args, kwargs)

    f.__name__, f.from_sciers = name, True
    return f


sout_before = sout


def sout(x):
    if isinstance(x, sciers.sparse.linalg.SuperLU):
        return SuperLUStand(x)
    if inspect.ismethod(x) and isinstance(x.__self__, sciers.sparse.linalg.SuperLU):
        return direct_call(x.__name__, x)  # what ``factorized`` returns
    return sout_before(x)


scipy.sparse.linalg.SuperLU = SuperLUStand
for name in sciers.sparse.linalg._direct.__all__:
    ours = getattr(sciers.sparse.linalg, name)
    theirs = getattr(scipy.sparse.linalg, name)
    if name == "SuperLU":
        continue
    if inspect.isclass(ours):  # the warning
        setattr(sciers.sparse.linalg._direct, name, theirs)
        continue
    new = direct_call(name, ours)
    for module in [scipy.sparse.linalg, *(sys.modules[f"scipy.sparse.linalg.{key}"]
                                          for key in ("_dsolve", "_dsolve.linsolve", "_matfuncs"))]:
        if hasattr(module, name):
            setattr(module, name, new)


# -- scipy.sparse.linalg: linear operators -----------------------------------------------------------------------------

# The tests subclass ``LinearOperator``, tell its classes apart and use its operators: each class of sciers gets a
# stand-in that wraps an object of it, and a subclass that a test defines is called back through one of sciers.
LinearOperator = sciers.sparse.linalg.LinearOperator
USER_METHODS = ("_matvec", "_rmatvec", "_matmat", "_rmatmat", "_adjoint", "_transpose")
operator_stands = {}


def converted(function, *args):
    """A function of a test, on the arrays of NumPy that it expects; at module level, so that it pickles."""
    return operator_in(function(*map(out, args)))


def operator_in(x):
    if isinstance(x, np.ndarray):
        return sin(x)
    return functools.partial(converted, x) if inspect.isfunction(x) else into(x)


def operator_call(function, args, kwargs):
    kwargs.pop("xp", None)  # the array library of SciPy's tests
    return function(*map(operator_in, args), **{k: operator_in(v) for k, v in kwargs.items()})


def bridge(cls):
    """A subclass of sciers that calls the methods which a test's subclass of the stand-in ``cls`` defines."""
    content = {}
    for name in USER_METHODS:
        if next(c for c in cls.__mro__ if name in vars(c)) not in operator_stands.values():
            def f(self, *args, _name=name):
                return operator_in(getattr(self._stand, _name)(*map(out, args)))

            content[name] = f
    return type(cls.__name__, (LinearOperator,), content)


def operator_method(name):
    def f(self, *args, **kwargs):
        return out(operator_call(getattr(self._ours, name), args, kwargs))

    f.__name__, f.from_sciers = name, True
    return f


def default_method(name):
    """What a test's ``super()._matvec(x)`` reaches."""
    def f(self, *args):
        return out(operator_call(functools.partial(getattr(self._kind, name), self._ours), args, {}))

    return f


def new_operator(cls, *args, **kwargs):
    if cls is operator_stands[LinearOperator]:
        return out(operator_call(LinearOperator, args, kwargs))
    return object.__new__(cls)


def init_operator(self, *args, **kwargs):
    if "_ours" in self.__dict__:
        return
    cls = type(self)
    kind = self._kind if cls in operator_stands.values() else bridge(cls)
    ours = operator_call(kind, args, kwargs)
    ours._stand = self
    self.__dict__["_ours"] = ours


def operator_getattr(self, name):
    if name.startswith("__") or name == "_ours":
        raise AttributeError(name)
    value = getattr(self._ours, name)
    if not inspect.isroutine(value):
        return out(value)

    def f(*args, **kwargs):
        return out(operator_call(value, args, kwargs))

    f.from_sciers = True
    return f


def reduce_operator(self, protocol):
    if type(self) in operator_stands.values():
        return out, (self._ours,)
    return object.__reduce_ex__(self, protocol)  # a test's subclass


def operator_attribute(name, inward, outward):
    return property(lambda self: outward(getattr(self._ours, name)),
                    lambda self, value: setattr(self._ours, name, inward(value)))


def operator_stand(ours):
    if ours not in operator_stands:
        bases = tuple(operator_stand(b) for b in ours.__bases__ if issubclass(b, LinearOperator))
        content = {"_kind": ours}
        if not bases:
            content |= {
                "__new__": new_operator, "__init__": init_operator, "__getattr__": operator_getattr,
                "__array_ufunc__": None, "__class_getitem__": classmethod(types.GenericAlias),
                "__reduce_ex__": reduce_operator,
                "shape": operator_attribute("shape", tuple, lambda v: v),
                "dtype": operator_attribute("dtype", lambda v: None if v is None else numers.dtype(np.dtype(v).name),
                                            lambda v: None if v is None else np.dtype(v.name)),
                "H": property(operator_method("adjoint")), "T": property(operator_method("transpose")),
            }
            content |= {name: operator_method(name) for name in
                        ("matvec", "rmatvec", "matmat", "rmatmat", "dot", "rdot", "adjoint", "transpose", "_init_dtype",
                         "__call__", "__mul__", "__rmul__", "__matmul__", "__rmatmul__", "__add__", "__sub__",
                         "__neg__", "__pow__", "__truediv__", "__repr__")}
            content |= {name: default_method(name) for name in USER_METHODS}
        operator_stands[ours] = StandIn(ours.__name__, bases, content)
    return operator_stands[ours]


private_interface = sys.modules["scipy.sparse.linalg._interface"]
THEIR_OPERATOR = private_interface.LinearOperator
# The tests of the operators get a module of their own in place of the private one, since SciPy's own operators, such
# as those of its ``expm``, have to find their classes where they were.
fake_interface = types.ModuleType(private_interface.__name__)
fake_interface.__dict__.update(vars(private_interface))
sys.modules[private_interface.__name__] = scipy.sparse.linalg._interface = fake_interface
for name in ("LinearOperator", "IdentityOperator", "MatrixLinearOperator", "_CustomLinearOperator",
             "_AdjointLinearOperator", "_TransposedLinearOperator", "_SumLinearOperator", "_ProductLinearOperator",
             "_ScaledLinearOperator", "_PowerLinearOperator", "_AdjointMatrixOperator", "LaplacianNd"):
    home = scipy.sparse.linalg if name == "LaplacianNd" else private_interface
    ours = sys.modules["sciers.sparse.linalg._special" if name == "LaplacianNd" else "sciers.sparse.linalg._interface"]
    new = operator_stand(getattr(ours, name))
    ORIGINALS[new] = getattr(home, name)
    if ORIGINALS[new] in xp_capabilities_table:  # where SciPy's tests look up with which array libraries it works
        xp_capabilities_table[new] = xp_capabilities_table[ORIGINALS[new]]
    for module in (scipy.sparse.linalg, fake_interface):
        if hasattr(module, name):
            setattr(module, name, new)

# The tests of the iterative solvers take them from their package.
for name in sciers.sparse.linalg.__all__:
    if hasattr(sys.modules["scipy.sparse.linalg._isolve"], name):
        setattr(sys.modules["scipy.sparse.linalg._isolve"], name, getattr(scipy.sparse.linalg, name))

into_dense, out_dense, sin_dense = into, out, sin


def sin(x):  # the sparse stand-ins take operators too
    return x._ours if "_ours" in getattr(x, "__dict__", ()) and type(type(x)) is StandIn else sin_dense(x)


def into(x):
    if "_ours" in getattr(x, "__dict__", ()) and type(type(x)) is StandIn:
        return x._ours
    # An operator that SciPy itself made, such as those of its ``expm``, or an object that works as one, such as the
    # Jacobian of ``newton_krylov``.
    if type(x).__module__.startswith("scipy.") and hasattr(x, "matvec") and hasattr(x, "shape"):
        def call(name):
            if hasattr(x, name):
                return lambda v: operator_in(getattr(x, name)(out(v)))
            return None

        dtype = None if getattr(x, "dtype", None) is None else numers.dtype(np.dtype(x.dtype).name)
        return LinearOperator(x.shape, call("matvec"), call("rmatvec"), call("matmat"), dtype, call("rmatmat"))
    return into_dense(x)


def out(x):
    if not isinstance(x, LinearOperator):
        return out_dense(x)
    if "_stand" not in vars(x):  # that of a test's subclass has its own
        stand = STANDS.get(id(x))
        if stand is None:
            stand = object.__new__(operator_stand(type(x)))
            stand.__dict__["_ours"] = x
            STANDS[id(x)] = stand
        return stand
    return x._stand


# -- sparse input and output of the other modules ----------------------------------------------------------------------

# Sparse matrices of SciPy's tests go in as those of sciers, and those of sciers come out with SciPy's interface. A
# function of a test, such as a Jacobian, can give one too.
def into(x, _into=into):
    if isinstance(x, (SparseStand, scipy.sparse._base._spbase)):
        return sin(x)
    if isinstance(x, scipy.optimize.LinearConstraint):
        return sciers.optimize.LinearConstraint(into(x.A), x.lb, x.ub, x.keep_feasible)
    y = _into(x)
    if y is x or not inspect.isfunction(y):
        return y

    @functools.wraps(y)
    def f(*args, **kwargs):
        result = y(*args, **kwargs)
        return sin(result) if isinstance(result, (SparseStand, scipy.sparse._base._spbase)) else result

    del f.__wrapped__  # so that the signature stays what ``into`` gave
    if hasattr(y, "__signature__"):
        f.__signature__ = y.__signature__
    return f


def out(x, _out=out):
    return sout(x) if isinstance(x, sciers.sparse._base._spbase) else _out(x)


# -- scipy.sparse.linalg: eigenvalues and singular values --------------------------------------------------------------

# SciPy's tests take the functions from the packages that define them, and expect SciPy's exceptions, which have to hold
# NumPy's arrays.
their_arpack = importlib.import_module("scipy.sparse.linalg._eigen.arpack")
our_eigen = sys.modules["sciers.sparse.linalg._eigen"]


class ArpackNoConvergence(their_arpack.ArpackNoConvergence):
    def __init__(self, msg, eigenvalues, eigenvectors):
        super().__init__(msg, out(eigenvalues), out(eigenvectors))


our_eigen.ArpackError, our_eigen.ArpackNoConvergence = their_arpack.ArpackError, ArpackNoConvergence
our_eigen.LinAlgError = np.linalg.LinAlgError
for module, names in (("arpack", ("eigs", "eigsh")), ("lobpcg", ("lobpcg",)), ("", ("svds",))):
    package = importlib.import_module(f"scipy.sparse.linalg._eigen.{module}".rstrip("."))
    for name in names:
        setattr(package, name, getattr(scipy.sparse.linalg, name))


# -- scipy.optimize: milp ----------------------------------------------------------------------------------------------

# A constraint may be a tuple of a sparse matrix and the limits, which ``into`` leaves as it is.
def milp(*args, _milp=scipy.optimize.milp, **kwargs):
    if type(kwargs.get("constraints")) is tuple:
        kwargs["constraints"] = sin(kwargs["constraints"])
    return _milp(*args, **kwargs)


milp.from_sciers = True
scipy.optimize.milp = milp


# -- scipy.special: errors ---------------------------------------------------------------------------------------------

# SciPy's classes, and both states set together: its tests of them also raise errors through a function of its own.
our_errors = sys.modules["sciers.special._errors"]
our_errors.SpecialFunctionError = sciers.special.SpecialFunctionError = scipy.special.SpecialFunctionError
our_errors.SpecialFunctionWarning = sciers.special.SpecialFunctionWarning = scipy.special.SpecialFunctionWarning
our_seterr, their_seterr = our_errors.seterr, scipy.special.seterr.__wrapped__


def seterr(**kwargs):
    old = our_seterr(**kwargs)
    their_seterr(**kwargs)
    return old


our_errors.seterr = seterr
scipy.special.seterr = scipy.special._ufuncs.seterr = swapped(seterr, their_seterr)


# -- scipy.optimize: Hessian update strategies -------------------------------------------------------------------------

their_strategies = scipy.optimize._hessian_update_strategy


class Strategy(their_strategies.HessianUpdateStrategy):
    """``BFGS`` or ``SR1`` of sciers where SciPy's tests make one; SciPy's private tests keep SciPy's."""

    def __init__(self, *args, **kwargs):
        self._ours = self.kind(*args, **kwargs)

    def initialize(self, n, approx_type):
        self._ours.initialize(n, approx_type)

    def update(self, delta_x, delta_grad):
        self._ours.update(delta_x, delta_grad)

    def dot(self, p):
        return out(self._ours.dot(p))

    def get_matrix(self):
        return out(self._ours.get_matrix())


class TheirStrategy(sciers.optimize.HessianUpdateStrategy):
    """A strategy of SciPy, or one that a test defines, as sciers calls it."""

    def __init__(self, theirs):
        self.theirs = theirs

    def initialize(self, n, approx_type):
        self.theirs.initialize(n, approx_type)

    def update(self, delta_x, delta_grad):
        self.theirs.update(out(delta_x), out(delta_grad))

    def dot(self, p):
        return into(self.theirs.dot(out(p)))

    def get_matrix(self):
        return into(self.theirs.get_matrix())


def into(x, _into=into):
    if isinstance(x, Strategy):
        return x._ours
    # A new one of the same settings: SciPy makes them as defaults of its own classes.
    if type(x) is their_strategies.BFGS:
        return sciers.optimize.BFGS(x.exception_strategy, x.min_curvature, x.init_scale)
    if type(x) is their_strategies.SR1:
        return sciers.optimize.SR1(x.min_denominator, x.init_scale)
    if isinstance(x, their_strategies.HessianUpdateStrategy):
        return TheirStrategy(x)
    return _into(x)


for name in ("BFGS", "SR1"):
    setattr(scipy.optimize, name, type(name, (Strategy,), {"kind": getattr(sciers.optimize, name)}))


# -- scipy.special: orthogonal polynomials -----------------------------------------------------------------------------

class OrthogonalPolynomial(np.poly1d):
    """An ``orthopoly1d`` of sciers as NumPy's ``poly1d``, which the tests compare with."""

    def __init__(self, ours):
        super().__init__(np.asarray(ours.coeffs))
        for name in ("weights", "weight_func", "limits", "normcoef"):
            self.__dict__[name] = out(getattr(ours, name))
        self.__dict__["_ours"] = ours

    def __call__(self, v):
        if isinstance(v, np.poly1d):
            return super().__call__(v)
        return out(self._ours(into(v)))


def polynomial(name):
    family = getattr(scipy.special, name)

    def f(*args, **kwargs):
        return OrthogonalPolynomial(family(*args, **kwargs))

    f.from_sciers = True
    setattr(scipy.special, name, f)
    setattr(sys.modules["scipy.special._orthogonal"], name, f)


for name in ("legendre", "chebyt", "chebyu", "chebyc", "chebys", "jacobi", "laguerre", "genlaguerre", "hermite",
             "hermitenorm", "gegenbauer", "sh_legendre", "sh_chebyt", "sh_chebyu", "sh_jacobi"):
    polynomial(name)


# -- scipy.optimize: roots of large systems ----------------------------------------------------------------------------

ours = sys.modules["sciers.optimize._nonlin"]
theirs = importlib.import_module("scipy.optimize._nonlin")
ours.NoConvergence = sciers.optimize.NoConvergence = scipy.optimize.NoConvergence
for name, kind in (("BroydenFirst", ours.BroydenFirst), ("BroydenSecond", ours._BroydenSecond),
                   ("Anderson", ours._Anderson), ("DiagBroyden", ours._DiagBroyden),
                   ("LinearMixing", ours._LinearMixing), ("ExcitingMixing", ours._ExcitingMixing),
                   ("KrylovJacobian", ours.KrylovJacobian), ("InverseJacobian", ours.InverseJacobian)):
    stand_in = proxied(kind, getattr(theirs, name))
    SOLVERS[stand_in] = kind  # given to ``nonlin_solve`` as a class
    setattr(theirs, name, stand_in)
    if hasattr(scipy.optimize, name):
        setattr(scipy.optimize, name, stand_in)


def solve_system(F, x0, jacobian="krylov", *args, _ours=ours._nonlin_solve, **kwargs):
    """SciPy's tests of linear systems call ``nonlin_solve``, also with matrices of SciPy."""
    if scipy.sparse.issparse(jacobian):
        jacobian = sciers.sparse.csr_array(jacobian.toarray())
    return _ours(F, x0, jacobian, *args, **kwargs)


theirs.nonlin_solve = swapped(solve_system, theirs.nonlin_solve)


def out(x, _out=out):
    """``newton`` of many numbers gives a named tuple."""
    if isinstance(x, sciers.optimize._base._ArrayResult):
        return type(x)(*map(_out, x))
    return _out(x)


# -- scipy.optimize: global optimizers ---------------------------------------------------------------------------------


def out(x, _out=out):
    """A polishing function of a test gets bounds, which it expects as SciPy's."""
    if isinstance(x, sciers.optimize.Bounds):
        return scipy.optimize.Bounds(_out(x.lb), _out(x.ub), x.keep_feasible)
    return _out(x)


class Sent:
    """A function of a test as sciers takes it, which can be sent to another process."""

    def __init__(self, f):
        self.f = f

    def __call__(self, *args):
        return self.f(*map(out, args))


def into(x, _into=into):
    return x if isinstance(x, Sent) else _into(x)


def brute(func, *args, _theirs=scipy.optimize.brute, **kwargs):
    """With ``workers`` the function goes to other processes, where the closure of ``into`` cannot."""
    return _theirs(Sent(func) if kwargs.get("workers", 1) != 1 else func, *args, **kwargs)


brute.from_sciers = True
scipy.optimize.brute = scipy.optimize._optimize.brute = brute


class Stepper:
    """A ``take_step`` of a test with a ``stepsize``, which ``basinhopping`` writes."""

    def __init__(self, step, call):
        self.__dict__["_step"], self.__dict__["_call"] = step, call

    def __call__(self, x):
        return self._call(x)

    def __getattr__(self, name):
        return getattr(self._step, name)

    def __setattr__(self, name, value):
        setattr(self._step, name, value)


def into(x, _into=into):
    y = _into(x)
    return Stepper(x, y) if y is not x and hasattr(x, "stepsize") else y


# -- scipy.spatial, interpolate and integrate: the last functions -------------------------------------------------------
# Lane A of the last batch adds its stand-ins here, above the next heading.

sciers.spatial._qhull.QhullError = sciers.spatial.QhullError = scipy.spatial.QhullError
for name in ("ConvexHull", "Delaunay", "Voronoi", "HalfspaceIntersection", "SphericalVoronoi"):
    stand_in = proxied(getattr(sciers.spatial, name), getattr(scipy.spatial, name))
    setattr(scipy.spatial, name, stand_in)
    if name != "SphericalVoronoi":
        setattr(scipy.spatial._qhull, name, stand_in)


def shgo(func, *args, _theirs=scipy.optimize.shgo, **kwargs):
    """As ``brute``: the function may go to other processes."""
    return _theirs(Sent(func) if kwargs.get("workers", 1) not in (1, map) else func, *args, **kwargs)


shgo.from_sciers = True
scipy.optimize.shgo = scipy.optimize._shgo.shgo = shgo


import scipy.interpolate._interpnd
import scipy.interpolate._rbf

# The private modules that tests take interpolators from, and what only those have.
_interpnd = scipy.interpolate._interpnd
sciers.interpolate._scattered.GradientEstimationWarning = _interpnd.GradientEstimationWarning
_interpnd.estimate_gradients_2d_global = swapped(sciers.interpolate._scattered.estimate_gradients_2d_global,
                                                 _interpnd.estimate_gradients_2d_global)
for name in ("LinearNDInterpolator", "CloughTocher2DInterpolator"):
    setattr(_interpnd, name, getattr(scipy.interpolate, name))
scipy.interpolate._rbf.Rbf = scipy.interpolate.Rbf
triangulations = {}


def into(x, _into=into):
    y = _into(x)
    if isinstance(y, sciers.spatial.Delaunay) and y is not x:
        triangulations[id(y)] = x
    return y


def out(x, _out=out):
    """An interpolator gives back the very stand-in for a triangulation that it was made from, and sets of knots come one
    after the other."""
    if isinstance(x, types.GeneratorType):
        return map(out, x)
    return triangulations[id(x)] if id(x) in triangulations and triangulations[id(x)]._ours is x else _out(x)


# integrate: the solvers of ordinary differential equations.
sciers.integrate._ode.ODEintWarning = sciers.integrate.ODEintWarning = scipy.integrate.ODEintWarning
for name in ("ode", "complex_ode"):
    setattr(scipy.integrate, name, proxied(getattr(sciers.integrate, name), getattr(scipy.integrate, name)))
wrapped = solver(sciers.integrate.LSODA)
SOLVERS[wrapped] = sciers.integrate.LSODA
scipy.integrate.LSODA = wrapped


def quad_vec(func, *args, _theirs=scipy.integrate.quad_vec, **kwargs):
    """As ``brute``: the function may go to other processes."""
    return _theirs(Sent(func) if kwargs.get("workers", 1) not in (1, map) else func, *args, **kwargs)


quad_vec.from_sciers = True
xp_capabilities_table[quad_vec] = xp_capabilities_table[scipy.integrate.quad_vec]
scipy.integrate.quad_vec = quad_vec


def out(x, _out=out):
    """The results of ``quad_vec`` and ``cubature`` are neither dicts nor tuples."""
    if isinstance(x, (types.SimpleNamespace, sciers.integrate._vec.CubatureResult, sciers.integrate._vec.CubatureRegion)):
        return type(x)(**{k: out(v) for k, v in vars(x).items()})
    return _out(x)


# -- scipy.constants, fftpack, io, datasets, linalg.blas, lapack and interpolative ---------------------------------------
# Lane B of the last batch adds its stand-ins here, above the next heading.
import sciers.constants
import sciers.datasets
import sciers.io
import scipy.cluster.vq
import scipy.constants
import scipy.io

# The numbers and the table too, and the same class of warnings.
sciers.constants.ConstantWarning = scipy.constants.ConstantWarning
for name in sciers.constants.__all__:
    if not callable(value := getattr(sciers.constants, name)):
        setattr(scipy.constants, name, value)
# What fftpack only exports from NumPy was swapped in ``numpy.fft`` as well, where it should stay NumPy's.
for name in ("fftfreq", "fftshift", "ifftshift"):
    setattr(np.fft, name, getattr(np.fft._helper, name))
# The tests call the function behind the deprecated one.
theirs = sys.modules["scipy.cluster.vq._vq_impl"]
theirs._py_vq = swapped(sciers.cluster.vq._py_vq, theirs._py_vq)
# With ``pooch``, without which SciPy skips them, the tests of the data sets look for the files in its folder.
if fetcher := sys.modules["scipy.datasets._fetchers"].data_fetcher:
    fetcher.path = sciers.datasets._cache()

# io: the same classes of errors, warnings and structs. They are looked up in all of its modules.
OURS_IO = [m for name, m in sys.modules.items() if name.startswith("sciers.io")]
THEIRS_IO = [m for name, m in sys.modules.items() if name.startswith("scipy.io")]
for name, value in [(key, value) for m in OURS_IO for key, value in vars(m).items()]:
    if inspect.isclass(value) and (issubclass(value, Exception) or name == "mat_struct"):
        for theirs in THEIRS_IO:
            if inspect.isclass(theirs := getattr(theirs, name, None)):
                for m in OURS_IO:
                    if getattr(m, name, None) is value:
                        setattr(m, name, theirs)
                break
# Functions that the tests take from modules of their own, behind which there is a function of sciers.
for m in (m for m in THEIRS_IO if m.__name__.startswith(("scipy.io._", "scipy.io.arff._"))):
    for name, ours in ("mmread", sciers.io), ("mmwrite", sciers.io), ("mminfo", sciers.io), (
            "read_header", sciers.io.arff):
        if hasattr(m, name):
            setattr(m, name, swapped(getattr(ours, name), getattr(m, name)))
Objects = sciers.io._objects.ObjectArray
MATLAB = {getattr(sciers.io.matlab, name): getattr(scipy.io.matlab, name)
          for name in ("MatlabObject", "MatlabFunction", "MatlabOpaque")}


made = {}


def once(x):
    """What ``out`` gives, the same object each time, as the tests of pointers compare them so."""
    if id(x) not in made:
        made[id(x)] = x, out(x)
    return made[id(x)][1]


def objects_out(x):
    """An array of NumPy with the objects of one of sciers."""
    def filled(items):
        array = np.empty(len(items), object)
        for i, item in enumerate(items):
            array[i] = once(item)
        return array

    names = x.dtype.names
    if names is None:
        array = filled(list(x.ravel())).reshape(x.shape)
    else:
        columns = [filled(list(c)) if isinstance(c, Objects) else np.asarray(c) for c in (x[n].ravel() for n in names)]
        # IDL's fields have a second name.
        dtype = [((n.lower(), n) if x._attributes else n, c.dtype) for n, c in zip(names, columns, strict=True)]
        array = np.empty(x.size, dtype)
        for n, c in zip(names, columns, strict=True):
            array[n] = c
        array = array.reshape(x.shape)
        if x._attributes:
            array = array.view(np.recarray)
    if type(x) in MATLAB:
        array = array.view(MATLAB[type(x)])
        if hasattr(x, "classname"):
            array.classname = x.classname
    return array


def sin(x, _sin=sin):  # ``issparse`` of a struct
    return x if isinstance(x, np.void) and x.dtype.hasobject else _sin(x)


def objects_in(x):
    """The other way round, for ``savemat``. Other functions get the arrays of the tests, as numers refuses them."""
    if type(x) is dict:
        return {k: objects_in(v) for k, v in x.items()}
    if not isinstance(x, np.ndarray) or not x.dtype.hasobject:
        return x

    def filled(items):
        return [objects_in(item) for item in items]

    flat = np.asarray(x).ravel()
    data = filled(flat) if x.dtype.names is None else {
        n: filled(flat[n]) if flat[n].dtype == object else numers.asarray(flat[n]) for n in x.dtype.names}
    array = Objects(data, x.shape)
    if isinstance(x, scipy.io.matlab.MatlabObject):
        return sciers.io.matlab.MatlabObject(array, x.classname)
    return next((ours(array) for ours, theirs in MATLAB.items() if type(x) is theirs), array)


def out(x, _out=out):
    if isinstance(x, Objects):
        return objects_out(x)
    if type(x) is scipy.io.matlab.mat_struct:
        for name in x._fieldnames:
            setattr(x, name, out(getattr(x, name)))
    if type(x) is sciers.io._idl._Names:
        return scipy.io._idl.AttrDict({k: once(v) for k, v in x.items()})
    return NetcdfVariable(x) if type(x) is sciers.io.netcdf_variable else _out(x)


class File(Wrapped):
    """A file of sciers, whose methods and attributes are those of SciPy's."""

    def __init__(self, *args, **kwargs):
        self.__dict__["_inner"] = self._kind(*map(into, args), **{k: into(v) for k, v in kwargs.items()})

    def __getattr__(self, name):
        # Tests put something into this one.
        return self._inner._attributes if name == "_attributes" else super().__getattr__(name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, into(value))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._inner.close()


class FortranFile(File):
    _kind = sciers.io.FortranFile


class NetcdfFile(File):
    _kind = sciers.io.netcdf_file


class NetcdfVariable(File):
    def __init__(self, inner):
        self.__dict__["_inner"] = inner

    def __getitem__(self, index):
        return out(self._inner[index])

    def __setitem__(self, index, value):
        self._inner[index] = into(value)


scipy.io.FortranFile, scipy.io.netcdf_file = FortranFile, NetcdfFile
scipy.io.arff.MetaData = sciers.io.arff.MetaData


def filling(function, key, at):
    """``function``, which puts its result into the dictionary that it is given, and not into a copy."""
    @functools.wraps(function)
    def f(*args, **kwargs):
        found, given = function(*args, **kwargs), args[at] if len(args) > at else kwargs.get(key)
        if given is None:
            return found
        given.update(found)
        return given

    return f


class MatFile5Reader:
    """The class behind ``loadmat``, which many tests use for the variables only."""

    def __init__(self, mat_stream, **options):
        self.__dict__.update(_stream=mat_stream, _options=options)

    def get_variables(self, variable_names=None):
        return scipy.io.loadmat(self._stream, spmatrix=False, variable_names=variable_names, **self._options)

    def __setattr__(self, name, value):
        if name == "mat_stream" or "_private" in vars(self):
            assert self.mat_stream
            setattr(self._private, name, value)
        if name == "mat_stream":
            self.__dict__["_stream"] = value
        else:
            self._options[name] = value

    def __getattr__(self, name):  # what is private there is SciPy's
        if "_private" not in vars(self):
            self.__dict__["_private"] = SCIPY_READER(self._stream, **self._options)
        return getattr(self._private, name)


SCIPY_READER = scipy.io.matlab._mio5.MatFile5Reader
scipy.io.matlab._mio5.MatFile5Reader = MatFile5Reader
@functools.wraps(sciers.io.savemat)
def savemat(file_name, mdict, *args, **kwargs):
    return sciers.io.savemat(file_name, objects_in(mdict), *args, **kwargs)


savemat = swapped(savemat, scipy.io.savemat)
scipy.io.readsav = filling(scipy.io.readsav, "idict", 1)
for m in (scipy.io, scipy.io.matlab, sys.modules["scipy.io.matlab._mio"]):
    m.loadmat, m.savemat = filling(m.loadmat, "mdict", 1), savemat



class Routine:
    """A function of BLAS or LAPACK. Unlike a function, it is no method when a test keeps it in a class."""

    def __init__(self, ours):
        self._ours, self.from_sciers = ours, True

    def __call__(self, *args, **kwargs):
        return out(self._ours(*map(into, args), **{k: into(v) for k, v in kwargs.items()}))

    def __getattr__(self, name):
        x = getattr(self._ours, name)
        return np.dtype(x.str) if isinstance(x, numers.dtype) else x


ROUTINES = {}


def out(x, _out=out):
    if isinstance(x, sciers.linalg._f2py.Routine):
        return ROUTINES.setdefault(x, Routine(x))
    return _out(x)


def library(name, ours):
    """New modules in place of ``scipy.linalg.<name>`` and the two behind it. SciPy's own code keeps the old ones, whose
    functions write to the arrays that it gives them."""
    old = getattr(scipy.linalg, name)
    modules = {}
    for suffix, table in zip(("", "_64"), ours._ROUTINES, strict=True):
        key = f"_f{name}{suffix}"
        modules[key] = types.ModuleType(f"scipy.linalg.{key}")
        vars(modules[key]).update({f: out(routine) for f, routine in table.items()})
        setattr(modules[key], f"_{key}_error", ours.error)
    new = types.ModuleType(old.__name__, old.__doc__)
    vars(new).update({k: v for k, v in vars(old).items() if not k.startswith("__")}, **modules)
    vars(new).update({k: v for k, v in vars(modules[f"_f{name}"]).items() if not k.startswith("_")})
    for key, module in {name: new, **modules}.items():
        sys.modules[f"scipy.linalg.{key}"] = module
        setattr(scipy.linalg, key, module)


library("blas", sciers.linalg.blas)
library("lapack", sciers.linalg.lapack)

# -- scipy.stats: distributions ----------------------------------------------------------------------------------------
# The distributions lane adds its stand-ins here, above the next heading.
ours = sciers.stats._distributions
# The same classes of errors, which the fits look up when they raise.
for name in ("FitDataError", "FitSolverError"):
    setattr(ours._continuous, name, getattr(scipy.stats._continuous_distns, name))
ours._continuous.FitError = ours._infrastructure.FitError = scipy.stats.FitError


def numpy_result(f):
    """A method of a distribution of sciers whose results are NumPy's, as are the arguments of functions given to it."""
    @functools.wraps(f)
    def g(self, *args, **kwargs):
        x = out(f(self, *map(into, args), **{k: into(v) for k, v in kwargs.items()}))
        # NumPy gives a scalar where numers may give an array without axes.
        return x[()] if isinstance(x, np.ndarray) and x.ndim == 0 else x

    g.from_sciers = True
    return g


# NumPy's global generator is that of ``np.random.seed``, which the tests use; numers has its own.
def random_state(seed, _check=ours._infrastructure._check_random_state):
    if seed is None or seed is np.random:
        return np.random.mtrand._rand
    return np.random.RandomState(seed) if isinstance(seed, int | np.integer) else _check(seed)


ours._infrastructure._check_random_state = random_state
PUBLIC = ("rvs", "pdf", "logpdf", "pmf", "logpmf", "cdf", "logcdf", "sf", "logsf", "ppf", "isf", "stats", "entropy",
          "moment", "median", "mean", "var", "std", "interval", "support", "expect", "fit", "fit_loc_scale", "nnlf")
# SciPy's tests also call the private methods of the built-in distributions.
PRIVATE = ("_pdf", "_logpdf", "_pmf", "_logpmf", "_cdf", "_logcdf", "_sf", "_logsf", "_ppf", "_isf", "_munp")

# The methods of sciers's own classes are changed, so that subclasses that tests define have them too.
for module in (ours._infrastructure, ours._continuous, ours._discrete, ours._closed, ours._elementary, ours._numeric,
               ours._stable):
    for cls in {c for c in vars(module).values() if inspect.isclass(c) and c.__module__.startswith("sciers")}:
        for name in PUBLIC if module is ours._infrastructure else PUBLIC + PRIVATE:
            if name in vars(cls):
                setattr(cls, name, numpy_result(vars(cls)[name]))


class AnyMethod:
    """Equal to the method of that name of either library: a test asks whether a distribution has its own."""

    def __init__(self, *methods):
        self.methods = methods

    def __eq__(self, other):
        return other in self.methods

    __hash__ = None


class EitherMeta(type):
    """The metaclass of a stand-in of which SciPy's own objects, of distributions sciers lacks, are instances too."""

    def __instancecheck__(cls, x):
        return super().__instancecheck__(x) or isinstance(x, EITHER.get(cls, ()))

    def __call__(cls, *args, **kwargs):
        # A stand-in that a test calls is sciers's class, whose ``__new__`` may make a subclass of it.
        return EITHER[cls][0](*args, **kwargs) if cls in EITHER else super().__call__(*args, **kwargs)

    @property
    def _munp(cls):
        return next(MUNP[c] for c in cls.__mro__ if c in MUNP)


EITHER, MUNP = {}, {}
for name in ("rv_continuous", "rv_discrete", "rv_histogram"):
    mine, original = getattr(ours, name), getattr(scipy.stats, name)
    stand = EitherMeta(name, (mine,), {"__module__": mine.__module__})
    EITHER[stand] = mine, original
    MUNP[stand] = AnyMethod(mine._munp, original._munp)
    for theirs in (scipy.stats, scipy.stats.distributions):
        setattr(theirs, name, stand)
DISTRIBUTIONS = [(getattr(ours, n), getattr(scipy.stats, n)) for n in ours.__all__
             if hasattr(scipy.stats, n) and not n.startswith("rv_")]
for theirs in (scipy.stats, scipy.stats.distributions):
    for name in ours.__all__:
        if hasattr(theirs, name) and not name.startswith("rv_"):
            setattr(theirs, name, getattr(ours, name))
# ``FastGeneratorInversion`` asks whether what it is given is a frozen distribution.
frozen = EitherMeta("rv_frozen", (), {})
EITHER[frozen] = ours._infrastructure.rv_frozen, scipy.stats.distributions.rv_frozen
scipy.stats.distributions.rv_frozen = frozen


# The classes of random variables: their public methods give NumPy's results, and the tests take some private names.
for module in (ours._variable, ours._families):
    for cls in {c for c in vars(module).values() if inspect.isclass(c) and c.__module__ == module.__name__
                and issubclass(c, (ours._variable.UnivariateDistribution, ours._variable.Mixture))}:
        for name, value in list(vars(cls).items()):
            if inspect.isfunction(value) and not name.startswith("_"):
                setattr(cls, name, numpy_result(value))
# The tests call the domains and parameters too; not ``validation``, which changes the dictionary it is given.
for cls in (ours._variable._Interval, ours._variable._RealInterval, ours._variable._IntegerInterval,
            ours._variable._Parameter, ours._variable._RealParameter, ours._variable._Parameterization):
    for name in ("contains", "get_numerical_endpoints", "draw"):
        if name in vars(cls):
            setattr(cls, name, numpy_result(vars(cls)[name]))


def numpy_scalar(x):
    x = out(x)
    return x[()] if isinstance(x, np.ndarray) and x.ndim == 0 else x


# The tests compare which parameters are valid with a mask of their own.
ours._variable.UnivariateDistribution._invalid = property(
    lambda self: numpy_scalar(self.__dict__["_invalid"]), lambda self, v: self.__dict__.__setitem__("_invalid", v))


def assert_equal(actual, desired, *args, _plain=np.testing.assert_equal, **kwargs):
    # ``test_continuous`` compares masks that it makes from the parameters with those of sciers.
    if sys._getframe(1).f_globals.get("__name__", "").endswith("test_continuous"):
        actual, desired = out(actual), out(desired)
    _plain(actual, desired, *args, **kwargs)


np.testing.assert_equal = assert_equal
for theirs, mine, names in (
    (scipy.stats._distribution_infrastructure, ours._variable,
     ("_Domain", "_RealInterval", "_IntegerInterval", "_Parameter", "_Parameterization", "_RealParameter",
      "UnivariateDistribution", "ContinuousDistribution", "DiscreteDistribution", "ShiftedScaledDistribution",
      "_fiinfo", "_generate_domain_support", "_logexpxmexpy", *ours._variable.__all__)),
    (scipy.stats._new_distributions, ours._families,
     ("StandardNormal", "_LogUniform", "_Gamma", *ours._families.__all__)),
):
    for name in names:
        if hasattr(mine, name):
            setattr(theirs, name, getattr(mine, name))
            if hasattr(scipy.stats, name):
                setattr(scipy.stats, name, getattr(mine, name))
scipy.stats._new_distributions.DiscreteDistribution = ours._variable.DiscreteDistribution

# The generators of ``stats.sampling``: their methods give NumPy's results, and they draw from NumPy's generators.
sciers.stats.sampling._check_random_state = ours._sampling._check_random_state = random_state
for name in sciers.stats.sampling.__all__:
    cls = getattr(sciers.stats.sampling, name)
    for base in cls.__mro__:
        if base.__module__.startswith("sciers"):
            for key, value in list(vars(base).items()):
                if inspect.isfunction(value) and not key.startswith("_") and not hasattr(value, "from_sciers"):
                    setattr(base, key, numpy_result(value))
    setattr(scipy.stats.sampling, name, cls)

PRIVATE_TESTED = ("_logpdf", "_to_corr", "_process_parameters", "_process_parameters_psd")
# The multivariate distributions and ``Covariance``: all their methods give NumPy's results, as do the private ones that
# the tests call, and they draw from NumPy's generator.
for module in (ours._multivariate, ours._matrix, ours._simplex, ours._covariance):
    for cls in {c for c in vars(module).values() if inspect.isclass(c) and c.__module__ == module.__name__}:
        for name, value in list(vars(cls).items()):
            if inspect.isfunction(value) and (not name.startswith("_") or name in PRIVATE_TESTED):
                setattr(cls, name, numpy_result(value))
            elif isinstance(value, staticmethod) and name in PRIVATE_TESTED:
                setattr(cls, name, staticmethod(lambda *args, _f=value.__func__: out(_f(*map(into, args)))))
            elif isinstance(value, property) and name != "random_state":
                setattr(cls, name, property(numpy_result(value.fget)))
ours._multivariate._check_random_state = random_state
# The tests take these from the private modules.
for name in ("_PSD", "multivariate_normal_frozen"):
    setattr(scipy.stats._multivariate, name, getattr(ours._multivariate, name))
scipy.stats._multivariate._lnB = ours._simplex._lnB
for name in ("Covariance", "CovViaDiagonal", "CovViaPrecision", "CovViaCholesky", "CovViaEigendecomposition",
             "CovViaPSD"):
    setattr(scipy.stats._covariance, name, getattr(ours._covariance, name))
# ``goodness_of_fit`` looks the distributions that it knows how to fit up by the object.
scipy.stats._fit._fit_funs[ours.norm] = scipy.stats._fit._fit_norm


# -- scipy.stats: statistics, tests, resampling and quasi-Monte Carlo ---------------------------------------------------
# The statistics lane adds its stand-ins here, at the end of the file.

out_of_values = out


def out(x):
    """Named tuples of results, which ``out`` leaves as they are, and the masked constant, which SciPy's tests of
    ``mstats`` compare by identity.
    """
    if x is numers.ma.masked:
        return np.ma.masked
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        items = [out(v) for v in x]
        if all(a is b for a, b in zip(items, x, strict=True)):
            return x
        # Some have attributes beside those of the tuple.
        new = tuple.__new__(type(x), items)
        for name, value in getattr(x, "__dict__", {}).items():
            object.__setattr__(new, name, out(value))
        return new
    return out_of_values(x)


# The same class of warnings, and SciPy's tests ask their functions to run without SciPy's decorator.
sciers.stats._statistics._axis.SmallSampleWarning = scipy.stats._axis_nan_policy.SmallSampleWarning
# SciPy's tests ask for the class of the result, and compare its arrays as NumPy's. ``confidence_interval`` gives the
# same object again, so what it keeps is what they get.
importlib.import_module("scipy.stats._multicomp").DunnettResult = sciers.stats._statistics._means.DunnettResult
def numpy_statistics(self, name):
    """Tukey's result is not a tuple, so ``out`` does not reach its arrays."""
    value = object.__getattribute__(self, name)
    return out(value) if name in ("statistic", "pvalue") else value


sciers.stats._statistics._means.TukeyHSDResult.__getattribute__ = numpy_statistics
for module in ("_stats_py", "_stats_mstats_common"):
    private = importlib.import_module(f"scipy.stats.{module}")
    for owner, name in (("_means", "TtestResult"), ("_association", "LinregressResult")):
        if hasattr(private, name):
            setattr(private, name, getattr(getattr(sciers.stats._statistics, owner), name))
for cls in (sciers.stats._statistics._means.DunnettResult, sciers.stats._statistics._means.TukeyHSDResult):
    def interval(self, *args, _ours=cls.confidence_interval, **kwargs):
        found = out(_ours(self, *args, **kwargs))
        if hasattr(self, "_ci"):
            self._ci = found
        return found

    cls.confidence_interval = interval
for name in ("DegenerateDataWarning", "ConstantInputWarning", "NearConstantInputWarning"):
    for module in ("_result", "_association"):
        setattr(getattr(sciers.stats._statistics, module), name, getattr(scipy.stats, name))


def without_deco(f):
    @functools.wraps(f)
    def g(*args, _no_deco=False, **kwargs):
        return f(*args, **kwargs)

    return g


for name in sciers.stats._statistics.__all__:
    theirs = getattr(scipy.stats, name)
    if inspect.isfunction(theirs):
        new = without_deco(theirs)
        if theirs in xp_capabilities_table:
            xp_capabilities_table[new] = xp_capabilities_table[theirs]
        setattr(scipy.stats, name, new)
        for module in ("_stats_py", "_morestats", "_entropy", "_variation", "_quantile", "_binned_statistic",
                       "_correlation", "_hypotests", "_mannwhitneyu", "_wilcoxon", "_binomtest", "_multicomp",
                       "_page_trend_test", "contingency"):
            private = sys.modules.get(f"scipy.stats.{module}")
            if getattr(private, name, None) is theirs:
                setattr(private, name, new)


def public_method(name):
    def f(self, *args, **kwargs):
        ours = getattr(sciers.stats.gaussian_kde, name)
        # An estimate can be called, so ``into`` would take it for a function.
        args = [a if isinstance(a, sciers.stats.gaussian_kde) else into(a) for a in args]
        return out(ours(self, *args, **{k: into(v) for k, v in kwargs.items()}))

    f.from_sciers = True
    return f


def set_array(self, name, value):
    object.__setattr__(self, name, numers.asarray(value) if isinstance(value, np.ndarray) else value)


# A subclass, not a wrapper: SciPy's tests subclass it and set what it computes from.
theirs = scipy.stats.gaussian_kde
# Also where ``marginal`` of sciers finds its class.
sciers.stats._statistics._kde.gaussian_kde = scipy.stats.gaussian_kde = scipy.stats._kde.gaussian_kde = type("gaussian_kde", (sciers.stats.gaussian_kde,), {
    "__setattr__": set_array,
    **{name: public_method(name) for name in (
        "evaluate", "__call__", "pdf", "logpdf", "integrate_gaussian", "integrate_box_1d", "integrate_box",
        "integrate_kde", "resample", "marginal")}})
if theirs in xp_capabilities_table:
    xp_capabilities_table[scipy.stats.gaussian_kde] = xp_capabilities_table[theirs]


# A NumPy generator of a test goes in as one of numers in the same state, which draws the same numbers.
GENERATORS = {}


def generator(x):
    if isinstance(x, np.random.Generator):
        if id(x) not in GENERATORS:
            ss = x.bit_generator.seed_seq
            sequence = numers.random.SeedSequence(ss.entropy, spawn_key=ss.spawn_key, pool_size=ss.pool_size,
                                                  n_children_spawned=ss.n_children_spawned)
            ours = numers.random.Generator(getattr(numers.random, type(x.bit_generator).__name__)(sequence))
            ours.bit_generator.state = x.bit_generator.state
            GENERATORS[id(x)] = x, ours
        return GENERATORS[id(x)][1]
    if isinstance(x, np.random.RandomState):
        ours = numers.random.RandomState(0)
        ours.set_state(x.get_state())
        return ours
    return into(x)


DEPTH = [0]


def outermost(f):
    """A method of a class of sciers whose results a test gets as NumPy's; sciers itself gets its own."""
    @functools.wraps(f)
    def g(self, *args, **kwargs):
        DEPTH[0] += 1
        try:
            result = f(self, *map(generator, args), **{k: generator(v) for k, v in kwargs.items()})
        finally:
            DEPTH[0] -= 1
        return result if DEPTH[0] else out(result)

    g.from_sciers = True
    return g


for name in sciers.stats.qmc.__all__:
    cls = getattr(sciers.stats.qmc, name)
    if not inspect.isclass(cls):
        continue
    for method_name in ("__init__", "random", "random_base2", "integers", "fill_space"):
        if method_name in vars(cls):
            setattr(cls, method_name, outermost(vars(cls)[method_name]))
    original = getattr(scipy.stats._qmc, name)
    if isinstance(original, abc.ABCMeta):
        original.register(cls)  # SciPy's modules that imported theirs before take ours for it
    setattr(scipy.stats.qmc, name, cls)
    setattr(scipy.stats._qmc, name, cls)
for name in ("van_der_corput", "n_primes", "primes_from_2_to"):
    setattr(scipy.stats._qmc, name, swapped(getattr(sciers.stats._statistics._qmc, name), getattr(scipy.stats._qmc, name)))
scipy.stats._qmc.update_discrepancy = scipy.stats.qmc.update_discrepancy
infrastructure = importlib.import_module("scipy.stats._distribution_infrastructure")


def spawn_either(rng, n, _spawn=infrastructure._rng_spawn):
    """SciPy's code spawns from an engine's generator by NumPy's private names."""
    return rng.spawn(n) if isinstance(rng, numers.random.Generator) else _spawn(rng, n)


infrastructure._rng_spawn = spawn_either


def into(x, _into=into):
    if isinstance(x, scipy.stats.CensoredData):
        return sciers.stats.CensoredData(x._uncensored, left=x._left, right=x._right, interval=x._interval)
    if isinstance(x, SCIPY_DISTRIBUTIONS):
        return our_distribution(x)
    return _into(x)


SCIPY_DISTRIBUTIONS = (scipy.stats.rv_continuous, scipy.stats.rv_discrete, type(scipy.stats.norm()))


def our_distribution(x):
    """sciers' distribution of the same name, frozen as SciPy's is; a subclass of a test's own stays."""
    if not isinstance(x, (scipy.stats.rv_continuous, scipy.stats.rv_discrete)):
        return our_distribution(x.dist)(*x.args, **x.kwds)
    if not type(x).__module__.startswith("scipy."):
        return x
    ours = getattr(sciers.stats, x.name, None)
    if ours is None:
        raise NotImplementedError(f"sciers.stats has no distribution {x.name}")
    return ours


class Shared:
    """A test's NumPy generator as sciers draws from it: the test sees it advance, as with SciPy."""

    def __init__(self, theirs):
        self.theirs = theirs

    def __deepcopy__(self, memo):
        return Shared(copy.deepcopy(self.theirs, memo))

    def __getattr__(self, name):
        if name == "randint" and isinstance(self.theirs, np.random.Generator):
            name = "integers"
        value = getattr(self.theirs, name)
        if not callable(value):
            return value

        def draw(*args, **kwargs):
            found = value(*map(out, args), **{k: out(v) for k, v in kwargs.items()})
            return [Shared(g) for g in found] if name == "spawn" else numers.asarray(found)

        return draw


def sharing(f):
    @functools.wraps(f)
    def g(*args):
        if isinstance(args[-1], (np.random.Generator, np.random.RandomState)):
            return Shared(args[-1])
        return args[-1] if isinstance(args[-1], Shared) else f(*args)

    return g


def shared_default_rng(seed=None, _make=numers.random.default_rng):
    if isinstance(seed, (np.random.Generator, np.random.RandomState)):
        return Shared(seed)
    return seed if isinstance(seed, Shared) else _make(seed)


numers.random.default_rng = shared_default_rng
# The tests want SciPy's numbers, so here sciers does not seed its own generator from one of NumPy, but shares it.
importlib.import_module("sciers._rng").is_numpy_generator = lambda x: False
resampling = importlib.import_module("sciers.stats._statistics._resampling")
given, random_state_of = resampling._given, resampling._random_state


def shared_given(function, rng, random_state):
    for x in (rng, random_state):
        if isinstance(x, (np.random.Generator, np.random.RandomState)):
            return Shared(x)
    return given(function, rng, random_state)


check_seed = importlib.import_module("sciers.stats._statistics._qmc").check_random_state


def shared_check(seed=None):
    return seed if isinstance(seed, Shared | np.random.Generator | np.random.RandomState) else check_seed(seed)


for name in ("_qmc", "_sensitivity"):
    importlib.import_module(f"sciers.stats._statistics.{name}").check_random_state = shared_check
for name in ("_resampling", "_means", "_ranktests", "_association", "_categorical", "_goodness", "_fitting", "_mgc",
             "_sensitivity"):
    module = importlib.import_module(f"sciers.stats._statistics.{name}")
    if hasattr(module, "_given"):
        module._given = shared_given
    if hasattr(module, "_random_state"):
        module._random_state = sharing(random_state_of)
    if hasattr(module, "DegenerateDataWarning"):
        module.DegenerateDataWarning = scipy.stats.DegenerateDataWarning


def numpy_attributes(cls):
    """A test reads the arrays of a result of sciers as NumPy's; sciers itself, in a method, gets its own."""
    def get(self, name):
        value = object.__getattribute__(self, name)
        return value if DEPTH[0] or name.startswith("__") or callable(value) else out(value)

    cls.__getattribute__ = get
    for method_name in ("evaluate", "confidence_interval", "bootstrap", "nllf"):
        if method_name in vars(cls):
            setattr(cls, method_name, outermost(vars(cls)[method_name]))


for module, names in (("_resampling", ("BootstrapResult", "MonteCarloTestResult", "PermutationTestResult",
                                       "PowerResult")),
                      ("_survival", ("EmpiricalDistributionFunction", "ECDFResult", "LogRankResult")),
                      ("_sensitivity", ("SobolResult", "BootstrapSobolResult")),
                      ("_fitting", ("FitResult", "GoodnessOfFitResult"))):
    for name in names:
        numpy_attributes(getattr(importlib.import_module(f"sciers.stats._statistics.{module}"), name))
# SciPy's tests build these themselves and give them to sciers, or ask for the class of what sciers returns.
for name in ("PermutationMethod", "MonteCarloMethod", "BootstrapMethod"):
    ours = getattr(sciers.stats, name)
    for private in ("scipy.stats", "scipy.stats._resampling", "scipy.stats._stats_py"):
        setattr(importlib.import_module(private), name, ours)
