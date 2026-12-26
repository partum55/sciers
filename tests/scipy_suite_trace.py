"""The pytest plugin of ``scipy_suite.py`` that says whose functions a test calls.

SciPy's tests of a module also call functions that sciers does not have yet, which are then SciPy's own. Such a test
says little about sciers, even if it passes. This loads ``scipy_suite_plugin``, watches the calls that the tests make,
and notes with each test the public functions of SciPy that it called (``theirs``) and whether it called any of sciers.
"""

import importlib
import inspect
import pkgutil
import sys

import pytest
import scipy


def public():
    """The public modules of SciPy, by name."""
    names = ["scipy." + m.name for m in pkgutil.iter_modules(scipy.__path__) if not m.name.startswith("_")]
    names += ["scipy.sparse.linalg", "scipy.sparse.csgraph", "scipy.spatial.distance", "scipy.spatial.transform",
              "scipy.signal.windows",
              "scipy.cluster.hierarchy", "scipy.cluster.vq", "scipy.special.cython_special",
              "scipy.stats.contingency", "scipy.stats.mstats", "scipy.stats.qmc", "scipy.stats.sampling",
              "scipy.optimize.elementwise"]
    found = {}
    for name in names:
        if name not in ("scipy.conftest", "scipy.version"):
            found[name] = importlib.import_module(name)
    return found


def callables(module):
    return {k: v for k, v in vars(module).items() if not k.startswith("_") and callable(v)}


before = {name: callables(module) for name, module in public().items()}
importlib.import_module("scipy_suite_plugin")
# What the plugin put in is ours. Classes of the same name that it left alone, such as Bounds, only carry arguments.
OURS, NEUTRAL, THEIRS = {}, {}, {}
for name, old in before.items():
    ours = "sciers" + name.removeprefix("scipy")
    ours = sys.modules.get(ours)
    for key, value in callables(sys.modules[name]).items():
        full = f"{name}.{key}"
        if value is not old.get(key):
            OURS[id(value)] = full
        elif key in getattr(ours, "__all__", ()):
            NEUTRAL[id(value)] = full
        # Not what SciPy only imports, such as ``functools.partial``.
        elif str(getattr(value, "__module__", "scipy")).startswith("scipy") and not inspect.ismodule(value):
            THEIRS[id(value)] = full

WATCHED = ("/tests/", "numpy/testing/", "unittest/case.py")
used, borrowed = [False], set()
TOOL = sys.monitoring.PROFILER_ID


def on_call(code, _offset, function, _first):
    path = code.co_filename
    if not (path.startswith(scipy.__path__[0]) and "/tests/" in path) and not any(w in path for w in WATCHED[1:]):
        return sys.monitoring.DISABLE
    owner = type(getattr(function, "__self__", None))
    if id(function) in OURS or id(owner) in OURS or "from_sciers" in getattr(function, "__dict__", ()):
        used[0] = True
        return None
    if {id(function), id(owner), id(type(function))} & NEUTRAL.keys():
        return None
    module = getattr(function, "__module__", None) or owner.__module__
    private = (not isinstance(module, str) or ".tests" in module or module.endswith(("_testutils", "_tstutils"))
               or module.startswith(("scipy._lib", "scipy._external", "scipy.conftest")))
    private |= getattr(function, "__name__", "") == "_is_subdtype"  # asks for a dtype, computes nothing
    is_scipy = id(function) in THEIRS or (not private and module.startswith("scipy."))
    if is_scipy and not (inspect.isclass(function) and issubclass(function, BaseException)):
        borrowed.add(THEIRS.get(id(function)) or f"{module}.{getattr(function, '__qualname__', '?')}")
    return None


sys.monitoring.use_tool_id(TOOL, "scipy_suite")
sys.monitoring.register_callback(TOOL, sys.monitoring.events.CALL, on_call)
sys.monitoring.set_events(TOOL, sys.monitoring.events.CALL)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    used[0] = False
    borrowed.clear()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    finally:
        item.user_properties.append(("ours", used[0]))
        item.user_properties.append(("theirs", " ".join(sorted(borrowed))))
