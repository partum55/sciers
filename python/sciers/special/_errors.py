"""What special functions do about errors: ignore them, warn or raise, as ``seterr`` says."""

import contextlib as _contextlib
import threading as _threading
import warnings as _warnings

from .._sciers import _special

__all__ = ["SpecialFunctionError", "SpecialFunctionWarning", "errstate", "geterr", "seterr"]


class SpecialFunctionWarning(Warning):
    """Warning that can be emitted by special functions."""


_warnings.simplefilter("always", category=SpecialFunctionWarning)


class SpecialFunctionError(Exception):
    """Exception that can be raised by special functions."""


_KINDS = ("singular", "underflow", "overflow", "slow", "loss", "no_result", "domain", "arg", "other", "memory")
_DEFAULT = dict.fromkeys(_KINDS, "ignore") | {"memory": "raise"}


class _State(_threading.local):
    actions = _DEFAULT
    active = False


_state = _State()


def geterr():
    """How each kind of special-function error is handled: "ignore", "warn" or "raise"."""
    return dict(_state.actions)


def seterr(**kwargs):
    """Sets how special-function errors are handled, and returns how they were.

    The keywords are those of ``geterr``, and ``all`` for every kind, which is applied first. By default all are
    ignored. Only the functions of real numbers report errors.
    """
    old = geterr()
    new = dict.fromkeys(_KINDS, kwargs.pop("all")) if "all" in kwargs else dict(old)
    new.update(kwargs)
    for kind, action in new.items():
        if kind not in _KINDS:
            raise KeyError(kind)
        if action not in ("ignore", "warn", "raise"):
            raise KeyError(action)
    _state.actions = new
    # Looking for errors takes time, so it is done only if one could show.
    _state.active = any(action != "ignore" for kind, action in new.items() if kind != "memory")
    return old


@_contextlib.contextmanager
def errstate(**kwargs):
    """``seterr`` for the length of a ``with`` block, and of a function it decorates."""
    old = seterr(**kwargs)
    try:
        yield
    finally:
        seterr(**old)


def active():
    return _state.active


def emit(name, kind, words):
    action = _state.actions[kind]
    message = f"scipy.special/{name}: {words}"
    if action == "warn":
        _warnings.warn(message, SpecialFunctionWarning, stacklevel=4)
    elif action == "raise":
        raise SpecialFunctionError(message)


def check(name, args, result):
    """Warns or raises for the errors of these values of the function ``name``."""
    for kind, words in _special.errors(name, args, result):
        emit(name, kind, words)
