"""The functions of the built-in distributions, which are in the Rust core."""

import inspect as _inspect

import numers as _nm

from ..._sciers import _stats_distributions

# The private methods of a class that the core has, and their names there.
_CONTINUOUS = {"_pdf": "pdf", "_logpdf": "logpdf", "_cdf": "cdf", "_sf": "sf", "_logcdf": "logcdf",
               "_logsf": "logsf", "_ppf": "ppf", "_isf": "isf"}
_DISCRETE = {**{k: v for k, v in _CONTINUOUS.items() if k not in ("_pdf", "_logpdf")}, "_pmf": "pmf",
             "_logpmf": "logpmf"}


def call(distribution, method, *args):
    """The method of the distribution of that name, of every element of the arguments, broadcast together."""
    args = [_nm.asarray(a) for a in args]
    if any(_nm.iscomplexobj(a) for a in args):
        raise NotImplementedError("complex arguments are not implemented")
    return _stats_distributions.call(distribution, method, [_nm.asarray(a, dtype=_nm.float64) for a in args])


def _method(name, distribution, method, parameters, discrete):
    """A method of ``parameters`` that calls the core."""
    if method in ("stats", "entropy") and not parameters:
        def f(self):
            return call(distribution, method, 0.0)
    else:
        def f(self, *args, **kwds):
            if kwds:
                args = signature.bind(self, *args, **kwds).args[1:]
            return call(distribution, method, *args)
    kind = _inspect.Parameter.POSITIONAL_OR_KEYWORD
    signature = f.__signature__ = _inspect.Signature([_inspect.Parameter(p, kind) for p in ("self", *parameters)])
    f.__name__ = name
    # The public method for one set of parameters.
    located = _stats_distributions.Located.find(distribution, method, discrete)
    f.located = located and located.call
    return f


def from_core(shapes="", without=""):
    """Gives a class ``<name>_gen`` the methods of the core that it does not define itself, but for those named in
    ``without``, which the generic methods compute.
    """
    shapes = shapes.split()

    def decorate(cls):
        distribution = cls.__name__.removesuffix("_gen")
        discrete = any(base.__name__ == "rv_discrete" for base in cls.__mro__)
        methods = _DISCRETE if discrete else _CONTINUOUS
        x = "k" if discrete else "x"
        wanted = [(name, method, [x, *shapes]) for name, method in methods.items()]
        wanted += [("_stats", "stats", shapes), ("_entropy", "entropy", shapes)]
        for name, method, parameters in wanted:
            if name not in vars(cls) and name not in without.split():
                if name in ("_ppf", "_isf"):
                    parameters = ["q", *shapes]
                setattr(cls, name, _method(name, distribution, method, parameters, discrete))
        return cls

    return decorate
