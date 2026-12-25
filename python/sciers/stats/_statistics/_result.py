"""The results of the tests, and what their wrappers share."""

import numers as _nm

from . import _axis

__all__ = ["ConstantInputWarning", "DegenerateDataWarning", "NearConstantInputWarning"]


class DegenerateDataWarning(RuntimeWarning):
    """The data leave a statistic undefined."""


class ConstantInputWarning(DegenerateDataWarning):
    """An input is constant."""


class NearConstantInputWarning(DegenerateDataWarning):
    """An input is nearly constant, so that the result is not accurate."""


ALTERNATIVES = {"two-sided": 0, "less": 1, "greater": 2}


def code(alternative):
    """The number the core has for ``alternative``."""
    if not isinstance(alternative, str) or alternative not in ALTERNATIVES:
        raise ValueError("`alternative` must be 'less', 'greater', or 'two-sided'.")
    return ALTERNATIVES[alternative]


def rebuild(name, values):
    """A result from its name and values, for pickling."""
    return _types[name](*values)


_types: dict = {}


def bunch(name, fields, extra=""):
    """A tuple of the ``fields`` with them and the ``extra`` ones as attributes."""
    fields, extra = tuple(fields.split()), tuple(extra.split())
    names = fields + extra

    def __new__(cls, *args, **kwargs):
        if len(args) > len(names):
            raise TypeError(f"{name} takes {len(names)} values")
        values = dict(zip(names, args))
        values.update(kwargs)
        missing = [f for f in names if f not in values]
        if missing:
            raise TypeError(f"{name} is missing {missing}")
        self = tuple.__new__(cls, [values[f] for f in fields])
        for f in extra:
            object.__setattr__(self, f, values[f])
        return self

    def __repr__(self):
        return f"{name}({', '.join(f'{f}={getattr(self, f)!r}' for f in names)})"

    def _asdict(self):
        return {f: getattr(self, f) for f in names}

    def __reduce__(self):
        return rebuild, (name, tuple(getattr(self, f) for f in names)), self.__dict__

    body = {"__new__": __new__, "__repr__": __repr__, "_asdict": _asdict, "__reduce__": __reduce__,
            "_fields": fields, "__module__": __name__}
    for i, f in enumerate(fields):
        body[f] = property(lambda self, i=i: self[i])
    _types[name] = cls = type(name, (tuple,), body)
    return cls


SignificanceResult = bunch("SignificanceResult", "statistic pvalue")
ConfidenceInterval = bunch("ConfidenceInterval", "low high")


def significance(statistic, pvalue):
    """A :class:`SignificanceResult` that has the statistic as ``correlation`` too."""
    result = SignificanceResult(statistic, pvalue)
    result.correlation = statistic
    return result


def renamed_method(function, method, renamed):
    """SciPy still takes ``mode`` for ``method``."""
    if not renamed:
        return method
    if set(renamed) != {"mode"}:
        raise TypeError(f"{function}() got an unexpected keyword argument {min(renamed)!r}")
    if method != "auto":
        raise TypeError(f"{function}() got multiple values for argument now known as `method`")
    return renamed["mode"]


def samples_of(values):
    """``values`` as arrays (masked ones stay), in the dtype of their results."""
    values = [v if _nm.ma.isMaskedArray(v) else _nm.asarray(v) for v in values]
    dtype = _axis.floating(*(_axis.split_mask(v)[0] for v in values))
    return values, dtype
