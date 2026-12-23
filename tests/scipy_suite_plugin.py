"""The pytest plugin of ``scipy_suite.py``: puts the functions of sciers into ``scipy.linalg`` and ``scipy.optimize``.

SciPy's tests check NumPy types and SciPy's classes, so results are converted to them, and so are the arguments of
functions that the tests pass in. What is under test is what sciers computes, accepts and refuses.
"""

import functools
import inspect

import numers
import numpy as np
import sciers.linalg
import sciers.optimize
import scipy.linalg
import scipy.optimize
import scipy.signal
import scipy.stats
from scipy._lib._array_api import xp_capabilities_table

# The same classes, so that tests for warnings and errors see their own.
sciers.linalg.LinAlgWarning = scipy.linalg.LinAlgWarning
sciers.optimize.OptimizeWarning = scipy.optimize.OptimizeWarning
sciers.optimize.BracketError = scipy.optimize._optimize.BracketError
numers.linalg.LinAlgError = sciers.linalg.LinAlgError = np.linalg.LinAlgError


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
    if type(x) in (tuple, list):
        items = [out(v) for v in x]
        return x if all(a is b for a, b in zip(items, x, strict=True)) else type(x)(items)
    return x


CONSTRAINTS = dict, scipy.optimize.LinearConstraint, scipy.optimize.NonlinearConstraint


def into(x):
    """An argument of a test as sciers takes it."""
    if isinstance(x, scipy.optimize.Bounds):
        return sciers.optimize.Bounds(x.lb, x.ub, x.keep_feasible)
    if isinstance(x, scipy.optimize.LinearConstraint):
        return sciers.optimize.LinearConstraint(x.A, x.lb, x.ub, x.keep_feasible)
    if isinstance(x, scipy.optimize.NonlinearConstraint):
        hess = None if isinstance(x.hess, scipy.optimize.BFGS) else x.hess
        return sciers.optimize.NonlinearConstraint(into(x.fun), x.lb, x.ub, into(x.jac), hess, x.keep_feasible,
                                                   x.finite_diff_rel_step, x.finite_diff_jac_sparsity)
    if type(x) is dict:
        return {k: into(v) for k, v in x.items()}
    if type(x) in (tuple, list) and any(isinstance(v, CONSTRAINTS) for v in x):
        return type(x)(map(into, x))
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


for ours, theirs in ((sciers.linalg, scipy.linalg), (sciers.optimize, scipy.optimize)):
    for name in ours.__all__:
        if inspect.isfunction(getattr(ours, name)):
            setattr(theirs, name, swapped(getattr(ours, name), getattr(theirs, name)))
