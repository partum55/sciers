"""The classes of distributions: what every distribution does with its arguments, and the generic methods for those
that define only some of their functions, such as subclasses of users. Behaviour follows ``_distn_infrastructure.py``
of SciPy (see THIRD_PARTY.md); the functions of the built-in distributions are in the Rust core.
"""

import functools as _functools
import inspect as _inspect
import keyword as _keyword
import numbers as _numbers
import re as _re
import types as _types
import warnings as _warnings

import numers as _nm

from ... import integrate as _integrate
from ... import optimize as _optimize
from ... import special as _sc
from ..._signature import signature as _signature

__all__ = ["FitError", "rv_continuous", "rv_discrete"]

_XMAX = 1.7976931348623157e308
_LOGXMAX = 709.782712893384
_NUMBERS = (int, float, _nm.float64)


class FitError(RuntimeError):
    """An error while fitting a distribution to data."""

    def __init__(self, msg=None):
        self.args = ("An error occurred when fitting a distribution to data." if msg is None else msg,)


def _check_random_state(seed):
    """A generator for ``seed``: the global one, a new one of a whole number, or ``seed`` itself."""
    if seed is None or seed is _nm.random:
        return _nm.random.mtrand._rand
    if isinstance(seed, _numbers.Integral | _nm.integer):
        return _nm.random.RandomState(seed)
    if hasattr(seed, "uniform"):
        return seed
    raise ValueError(f"'{seed}' cannot be used to seed a numpy.random.RandomState instance")


def _moment(data, n, mu=None):
    if mu is None:
        mu = data.mean()
    return ((data - mu)**n).mean()


def _moment_from_stats(n, mu, mu2, g1, g2, moment_func, args):
    """The raw moment of order ``n`` from whichever of the mean, variance, skewness and kurtosis are given."""
    if n == 0:
        return 1.0
    if n == 1:
        return moment_func(1, *args) if mu is None else mu
    if n == 2:
        return moment_func(2, *args) if mu2 is None or mu is None else mu2 + mu*mu
    if n == 3:
        if g1 is None or mu2 is None or mu is None:
            return moment_func(3, *args)
        mu3 = g1 * _nm.power(mu2, 1.5)
        return mu3 + 3*mu*mu2 + mu*mu*mu
    if n == 4:
        if g1 is None or g2 is None or mu2 is None or mu is None:
            return moment_func(4, *args)
        mu4 = (g2 + 3.0) * (mu2**2.0)
        mu3 = g1 * _nm.power(mu2, 1.5)
        return mu4 + 4*mu*mu3 + 6*mu*mu*mu2 + mu*mu*mu*mu
    return moment_func(n, *args)


def _skew(data):
    data = _nm.ravel(data)
    mu = data.mean()
    return ((data - mu)**3).mean() / _nm.power(((data - mu)**2).mean(), 1.5)


def _kurtosis(data):
    data = _nm.ravel(data)
    mu = data.mean()
    return ((data - mu)**4).mean() / ((data - mu)**2).mean()**2 - 3


def _vectorize_rvs_over_shapes(one):
    """Makes a sampler of one set of shape parameters take arrays of them."""
    def rvs(*args, size, random_state):
        shape = _nm.shape(args[0])
        ndim = max(len(shape), len(size))
        shape = (1,) * (ndim - len(shape)) + tuple(shape)
        size = (1,) * (ndim - len(size)) + tuple(size)
        # The axes of `size` along which the parameters do not vary are sampled together.
        together = [s > a or a == s == 1 for a, s in zip(shape, size, strict=True)]
        if all(together):
            return one(*args, size, random_state)
        out = _nm.empty(size)
        axes = list(range(out.ndim))
        order = [i for i in axes if not together[i]] + [i for i in axes if together[i]]
        out = _nm.moveaxis(out, order, axes)
        inner = tuple(s for s, t in zip(size, together, strict=True) if t)
        for index in _nm.ndindex(*(s for s, t in zip(size, together, strict=True) if not t)):
            out[index] = one(*[_nm.squeeze(a)[index] for a in args], inner, random_state)
        return _nm.moveaxis(out, axes, order)

    return rvs


def _isintegral(x):
    return x == _nm.round(x)


def _uncensor(data):
    """``data``, or of censored data its bounds and the middles of its intervals, to start a fit from."""
    if not hasattr(data, "num_censored"):
        return data
    return _nm.concatenate((data._uncensored, data._left, data._right, data._interval.mean(axis=1)))


def _sum_finite(x):
    """The sum of the finite elements, and how many are not."""
    finite = _nm.isfinite(x)
    return _nm.sum(x[finite]), finite.size - _nm.count_nonzero(finite)


def _argspec(method):
    """The names of the positional parameters of a bound method, and what else it takes."""
    parameters = _signature(method).parameters.values()
    kinds = {kind: [p for p in parameters if p.kind is kind] for kind in _inspect._ParameterKind}
    positional = kinds[_inspect.Parameter.POSITIONAL_ONLY] + kinds[_inspect.Parameter.POSITIONAL_OR_KEYWORD]
    keyword_only = [p.name for p in kinds[_inspect.Parameter.KEYWORD_ONLY]]
    return ([p.name for p in positional], bool(kinds[_inspect.Parameter.VAR_POSITIONAL]),
            bool(kinds[_inspect.Parameter.VAR_KEYWORD]), keyword_only,
            any(p.default is not p.empty for p in positional))


class rv_frozen:
    """A distribution with its shape parameters, location and scale fixed."""

    __class_getitem__ = classmethod(_types.GenericAlias)

    def __init__(self, dist, *args, **kwds):
        self.args = args
        self.kwds = kwds
        self.dist = dist.__class__(**dist._updated_ctor_param())
        shapes, _, _ = self.dist._parse_args(*args, **kwds)
        self.a, self.b = self.dist._get_support(*shapes)

    @property
    def random_state(self):
        return self.dist._random_state

    @random_state.setter
    def random_state(self, seed):
        self.dist._random_state = _check_random_state(seed)

    def cdf(self, x):
        return self.dist.cdf(x, *self.args, **self.kwds)

    def logcdf(self, x):
        return self.dist.logcdf(x, *self.args, **self.kwds)

    def ppf(self, q):
        return self.dist.ppf(q, *self.args, **self.kwds)

    def isf(self, q):
        return self.dist.isf(q, *self.args, **self.kwds)

    def rvs(self, size=None, random_state=None):
        return self.dist.rvs(*self.args, **self.kwds, size=size, random_state=random_state)

    def sf(self, x):
        return self.dist.sf(x, *self.args, **self.kwds)

    def logsf(self, x):
        return self.dist.logsf(x, *self.args, **self.kwds)

    def stats(self, moments="mv"):
        return self.dist.stats(*self.args, **{**self.kwds, "moments": moments})

    def median(self):
        return self.dist.median(*self.args, **self.kwds)

    def mean(self):
        return self.dist.mean(*self.args, **self.kwds)

    def var(self):
        return self.dist.var(*self.args, **self.kwds)

    def std(self):
        return self.dist.std(*self.args, **self.kwds)

    def moment(self, order=None):
        return self.dist.moment(order, *self.args, **self.kwds)

    def entropy(self):
        return self.dist.entropy(*self.args, **self.kwds)

    def interval(self, confidence=None):
        return self.dist.interval(confidence, *self.args, **self.kwds)

    def expect(self, func=None, lb=None, ub=None, conditional=False, **kwds):
        args, loc, scale = self.dist._parse_args(*self.args, **self.kwds)
        if isinstance(self.dist, rv_discrete):
            return self.dist.expect(func, args, loc, lb, ub, conditional, **kwds)
        return self.dist.expect(func, args, loc, scale, lb, ub, conditional, **kwds)

    def support(self):
        return self.dist.support(*self.args, **self.kwds)


class rv_discrete_frozen(rv_frozen):
    """A discrete distribution with its shape parameters and location fixed."""

    def pmf(self, k):
        return self.dist.pmf(k, *self.args, **self.kwds)

    def logpmf(self, k):
        return self.dist.logpmf(k, *self.args, **self.kwds)


class rv_continuous_frozen(rv_frozen):
    """A continuous distribution with its shape parameters, location and scale fixed."""

    def pdf(self, x):
        return self.dist.pdf(x, *self.args, **self.kwds)

    def logpdf(self, x):
        return self.dist.logpdf(x, *self.args, **self.kwds)


def argsreduce(cond, *args):
    """The elements of the arguments where ``cond`` holds, broadcast to its shape; those of one element stay."""
    newargs = _nm.atleast_1d(*args)
    if not isinstance(newargs, list | tuple):
        newargs = (newargs,)
    if _nm.all(cond):
        *newargs, cond = _nm.broadcast_arrays(*newargs, cond)
        return [a.ravel() for a in newargs]
    shape = _nm.shape(cond)
    return [a if _nm.size(a) == 1 else _nm.extract(cond, _nm.broadcast_to(a, shape)) for a in newargs]


def _place(output, cond, values):
    """``numpy.place``, where ``cond`` has the shape of ``output``, or broadcasts to it."""
    _nm.place(output, _nm.broadcast_to(cond, output.shape), values)


_PARSE_ARGS = """
def _parse_args(self, {shapes}{locscale_in}):
    return ({shapes}), {locscale_out}

def _parse_args_rvs(self, {shapes}{locscale_in}, size=None):
    return self._argcheck_rvs({shapes}{locscale_out}, size=size)

def _parse_args_stats(self, {shapes}{locscale_in}, moments='mv'):
    return ({shapes}), {locscale_out}, moments
"""

_UNPICKLED = ["_parse_args", "_parse_args_stats", "_parse_args_rvs", "_cdfvec", "_ppfvec", "vecentropy",
              "generic_moment"]


class rv_generic:
    """What continuous and discrete distributions share."""

    def __init__(self, seed=None):
        super().__init__()
        names, _, varkw, keyword_only, _ = _argspec(self._stats)
        self._stats_has_moments = varkw or "moments" in names or "moments" in keyword_only
        self._random_state = _check_random_state(seed)

    @property
    def random_state(self):
        """The generator that ``rvs`` draws from."""
        return self._random_state

    @random_state.setter
    def random_state(self, seed):
        self._random_state = _check_random_state(seed)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in _UNPICKLED}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._attach_methods()

    def _attach_methods(self):
        raise NotImplementedError

    def _attach_argparser_methods(self):
        ns = {}
        exec(self._parse_arg_template, ns)  # noqa: S102  (our template, with names that are identifiers)
        for name in ["_parse_args", "_parse_args_stats", "_parse_args_rvs"]:
            setattr(self, name, _types.MethodType(ns[name], self))

    def _construct_argparser(self, meths_to_inspect, locscale_in, locscale_out):
        """Makes the parsers of arguments, for the shape parameters of ``shapes`` or of the signatures of the
        methods given.
        """
        if self.shapes:
            if not isinstance(self.shapes, str):
                raise TypeError("shapes must be a string.")
            shapes = self.shapes.replace(",", " ").split()
            for field in shapes:
                if _keyword.iskeyword(field):
                    raise SyntaxError("keywords cannot be used as shapes.")
                if not _re.match("^[_a-zA-Z][_a-zA-Z0-9]*$", field):
                    raise SyntaxError("shapes must be valid python identifiers")
        else:
            found = []
            for meth in meths_to_inspect:
                names, varargs, varkw, keyword_only, defaults = _argspec(meth)
                if names[1:]:  # without `x`
                    found.append(names[1:])
                    if varargs:
                        raise TypeError("*args are not allowed w/out explicit shapes")
                    if varkw:
                        raise TypeError("**kwds are not allowed w/out explicit shapes")
                    if keyword_only:
                        raise TypeError("kwonly args are not allowed w/out explicit shapes")
                    if defaults:
                        raise TypeError("defaults are not allowed for shapes")
            shapes = found[0] if found else []
            if any(item != shapes for item in found):
                raise TypeError("Shape arguments are inconsistent.")
        self._parse_arg_template = _PARSE_ARGS.format(shapes="".join(f"{s}, " for s in shapes),
                                                      locscale_in=locscale_in, locscale_out=locscale_out)
        self.shapes = ", ".join(shapes) if shapes else None
        if not hasattr(self, "numargs"):
            self.numargs = len(shapes)

    def _describe(self, name, longname, kind):
        """A docstring for a distribution whose class has none."""
        if longname is None:
            longname = ("An " if name[:1] in "aeiouAEIOU" else "A ") + name
        if self.__doc__ is None:
            shapes = f", with the shape parameters {self.shapes}" if self.shapes else ""
            self.__doc__ = f"{longname} {kind} random variable{shapes}."

    def freeze(self, *args, **kwds):
        """The distribution with these shape parameters, location and scale."""
        if isinstance(self, rv_continuous):
            return rv_continuous_frozen(self, *args, **kwds)
        return rv_discrete_frozen(self, *args, **kwds)

    def __call__(self, *args, **kwds):
        return self.freeze(*args, **kwds)

    def _stats(self, *args, **kwds):
        return None, None, None, None

    def _munp(self, n, *args):
        with _nm.errstate(all="ignore"):
            return self.generic_moment(n, *args)

    def _argcheck_rvs(self, *args, size=None):
        everything = _nm.broadcast_arrays(*args)

        def squeeze_left(a):
            while a.ndim > 0 and a.shape[0] == 1:
                a = a[0]
            return a

        everything = [squeeze_left(a) for a in everything]
        shape = everything[0].shape
        ndim = everything[0].ndim
        size_ = shape if size is None else tuple(_nm.atleast_1d(size).tolist())
        more = ndim - len(size_)
        if more < 0:
            shape = (1,) * -more + shape
        elif more > 0:
            size_ = (1,) * more + size_
        if not all(b == 1 or b == s for b, s in zip(shape, size_, strict=True)):
            raise ValueError(f"size does not match the broadcast shape of the parameters. {size}, {size_}, {shape}")
        return everything[:-2], everything[-2], everything[-1], size_

    def _argcheck(self, *args):
        """Where the shape parameters are allowed: by default, where all are positive."""
        cond = True
        for arg in args:
            cond = _nm.logical_and(cond, _nm.asarray(arg) > 0)
        return cond

    def _get_support(self, *args, **kwargs):
        return self.a, self.b

    def _support_mask(self, x, *args):
        a, b = self._get_support(*args)
        with _nm.errstate(invalid="ignore"):
            return (a <= x) & (x <= b)

    def _open_support_mask(self, x, *args):
        a, b = self._get_support(*args)
        with _nm.errstate(invalid="ignore"):
            return (a < x) & (x < b)

    def _located(self, method, x, args, kwds):
        """The values at ``x`` of the public method that ``method`` is the standard form of, from the core at once.

        ``None`` unless ``method`` is that of the core, the parameters are numbers that are allowed, and ``x`` is a plain
        array or a number.
        """
        located = getattr(getattr(self, method), "located", None)
        cls = type(self)
        if (located is None or self.badvalue == self.badvalue
                or cls._support_mask is not rv_generic._support_mask and method in ("_pdf", "_logpdf")
                or cls._open_support_mask is not rv_generic._open_support_mask
                or getattr(cls, "_nonzero", rv_discrete._nonzero) is not rv_discrete._nonzero):
            return None
        args, loc, scale = self._parse_args(*args, **kwds)
        if any(type(a) not in _NUMBERS for a in args):
            return None
        shapes = tuple(map(_nm.asarray, args))
        if not self._argcheck(*shapes):
            return None
        a, b = self._get_support(*shapes)
        return located(x, args, loc, scale, (float(a), float(b)))

    def _rvs(self, *args, size=None, random_state=None):
        return self._ppf(random_state.uniform(size=size), *args)

    def _logcdf(self, x, *args):
        with _nm.errstate(divide="ignore"):
            return _nm.log(self._cdf(x, *args))

    def _sf(self, x, *args):
        return 1.0 - self._cdf(x, *args)

    def _logsf(self, x, *args):
        with _nm.errstate(divide="ignore"):
            return _nm.log(self._sf(x, *args))

    def _ppf(self, q, *args):
        return self._ppfvec(q, *args)

    def _isf(self, q, *args):
        return self._ppf(1.0 - q, *args)

    def rvs(self, *args, **kwds):
        """Random variates, of the shape ``size``, drawn with ``random_state`` if given."""
        discrete = kwds.pop("discrete", None)
        rndm = kwds.pop("random_state", None)
        args, loc, scale, size = self._parse_args_rvs(*args, **kwds)
        if not _nm.all(_nm.logical_and(self._argcheck(*args), scale >= 0)):
            raise ValueError("Domain error in arguments. The `scale` parameter must be positive for all "
                             "distributions, and many distributions have restrictions on shape parameters. "
                             f"Please see the `scipy.stats.{self.name}` documentation for details.")
        if _nm.all(scale == 0):
            return loc * _nm.ones(size, "d")
        random_state = self._random_state if rndm is None else _check_random_state(rndm)
        vals = self._rvs(*args, size=size, random_state=random_state)
        vals = vals * scale + loc
        if discrete and not isinstance(self, rv_sample):
            vals = int(vals) if size == () else vals.astype(_nm.int64)
        return vals

    def stats(self, *args, **kwds):
        """The mean (``m``), variance (``v``), skewness (``s``) and excess kurtosis (``k``) that ``moments`` asks for.
        """
        args, loc, scale, moments = self._parse_args_stats(*args, **kwds)
        loc, scale = _nm.asarray(loc), _nm.asarray(scale)
        args = tuple(map(_nm.asarray, args))
        cond = _nm.asarray(self._argcheck(*args) & (scale > 0) & ~_nm.isnan(loc))
        output = []
        default = _nm.full(cond.shape, self.badvalue)
        if _nm.any(cond):
            goodargs = argsreduce(cond, *(args + (scale, loc)))
            scale, loc, goodargs = goodargs[-2], goodargs[-1], goodargs[:-2]
            if self._stats_has_moments:
                mu, mu2, g1, g2 = self._stats(*goodargs, moments=moments)
            else:
                mu, mu2, g1, g2 = self._stats(*goodargs)

            def put(values):
                out = default.copy()
                _place(out, cond, values)
                output.append(out)

            if "m" in moments:
                if mu is None:
                    mu = self._munp(1, *goodargs)
                put(mu * scale + loc)
            if "v" in moments:
                if mu2 is None:
                    mu2p = self._munp(2, *goodargs)
                    if mu is None:
                        mu = self._munp(1, *goodargs)
                    with _nm.errstate(invalid="ignore"):
                        mu2 = _nm.where(~_nm.isinf(mu), mu2p - mu**2, _nm.inf)
                put(mu2 * scale * scale)
            if "s" in moments:
                if g1 is None:
                    mu3p = self._munp(3, *goodargs)
                    if mu is None:
                        mu = self._munp(1, *goodargs)
                    if mu2 is None:
                        mu2p = self._munp(2, *goodargs)
                        with _nm.errstate(invalid="ignore"):
                            mu2 = mu2p - mu * mu
                    with _nm.errstate(invalid="ignore"):
                        mu3 = (-mu*mu - 3*mu2)*mu + mu3p
                        g1 = mu3 / _nm.power(mu2, 1.5)
                put(g1)
            if "k" in moments:
                if g2 is None:
                    mu4p = self._munp(4, *goodargs)
                    if mu is None:
                        mu = self._munp(1, *goodargs)
                    if mu2 is None:
                        mu2p = self._munp(2, *goodargs)
                        with _nm.errstate(invalid="ignore"):
                            mu2 = mu2p - mu * mu
                    if g1 is None:
                        mu3p = self._munp(3, *goodargs)
                        with _nm.errstate(invalid="ignore"):
                            mu3 = (-mu * mu - 3 * mu2) * mu + mu3p
                    else:
                        mu3 = g1 * _nm.power(mu2, 1.5)
                    with _nm.errstate(invalid="ignore"):
                        mu4 = ((-mu**2 - 6*mu2) * mu - 4*mu3)*mu + mu4p
                        g2 = mu4 / mu2**2.0 - 3.0
                put(g2)
        else:
            output = [default.copy() for _ in moments]
        output = [out[()] for out in output]
        return output[0] if len(output) == 1 else tuple(output)

    def entropy(self, *args, **kwds):
        """The entropy, in natural units."""
        args, loc, scale = self._parse_args(*args, **kwds)
        loc, scale = _nm.asarray(loc), _nm.asarray(scale)
        args = tuple(map(_nm.asarray, args))
        cond0 = _nm.asarray(self._argcheck(*args) & (scale > 0) & ~_nm.isnan(loc))
        output = _nm.zeros(cond0.shape, "d")
        _place(output, ~cond0, self.badvalue)
        if _nm.any(cond0):
            goodargs = argsreduce(cond0, scale, *args)
            _place(output, cond0, self.vecentropy(*goodargs[1:]) + _nm.log(goodargs[0]))
        return output[()]

    def moment(self, order, *args, **kwds):
        """The raw moment of the whole number ``order``."""
        n = order
        shapes, loc, scale = self._parse_args(*args, **kwds)
        args = _nm.broadcast_arrays(*(*shapes, loc, scale))
        *shapes, loc, scale = args
        i0 = _nm.asarray(_nm.logical_and(self._argcheck(*shapes), scale > 0))
        i1 = _nm.asarray(_nm.logical_and(i0, loc == 0))
        i2 = _nm.asarray(_nm.logical_and(i0, loc != 0))
        args = argsreduce(i0, *shapes, loc, scale)
        *shapes, loc, scale = args
        if _nm.floor(n) != n:
            raise ValueError("Moment must be an integer.")
        if n < 0:
            raise ValueError("Moment must be positive.")
        n = int(n)
        mu, mu2, g1, g2 = None, None, None, None
        if 0 < n < 5:
            mdict = {"moments": {1: "m", 2: "v", 3: "vs", 4: "mvsk"}[n]} if self._stats_has_moments else {}
            mu, mu2, g1, g2 = self._stats(*shapes, **mdict)
        val = _nm.empty(loc.shape)
        val[...] = _moment_from_stats(n, mu, mu2, g1, g2, self._munp, shapes)
        result = _nm.zeros(i0.shape)
        _place(result, ~i0, self.badvalue)
        if i1.any():
            _place(result, i1, scale[loc == 0]**n * val[loc == 0])
        if i2.any():
            mom = [mu, mu2, g1, g2]
            idx = [i for i in range(4) if mom[i] is not None]
            if idx:
                reduced = argsreduce(loc != 0, *[mom[i] for i in idx])
                for i, a in zip(idx, reduced, strict=True):
                    mom[i] = a
            mu, mu2, g1, g2 = mom
            args = argsreduce(loc != 0, *shapes, loc, scale, val)
            *shapes, loc, scale, val = args
            res2 = _nm.zeros(loc.shape, dtype="d")
            fac = scale / loc
            coefficient = 1
            for k in range(n):
                valk = _moment_from_stats(k, mu, mu2, g1, g2, self._munp, shapes)
                res2 += coefficient * fac**k * valk
                coefficient = coefficient * (n - k) // (k + 1)
            res2 += fac**n * val
            res2 *= loc**n
            _place(result, i2, res2)
        return result[()]

    def median(self, *args, **kwds):
        """The median."""
        return self.ppf(0.5, *args, **kwds)

    def mean(self, *args, **kwds):
        """The mean."""
        return self.stats(*args, **{**kwds, "moments": "m"})

    def var(self, *args, **kwds):
        """The variance."""
        return self.stats(*args, **{**kwds, "moments": "v"})

    def std(self, *args, **kwds):
        """The standard deviation."""
        return _nm.sqrt(self.stats(*args, **{**kwds, "moments": "v"}))

    def interval(self, confidence, *args, **kwds):
        """The ends of the interval around the median that holds the probability ``confidence``."""
        alpha = _nm.asarray(confidence)
        if _nm.any((alpha > 1) | (alpha < 0)):
            raise ValueError("alpha must be between 0 and 1 inclusive")
        return (self.ppf((1.0 - alpha)/2, *args, **kwds), self.ppf((1.0 + alpha)/2, *args, **kwds))

    def support(self, *args, **kwargs):
        """The least and the greatest value."""
        args, loc, scale = self._parse_args(*args, **kwargs)
        arrs = _nm.broadcast_arrays(*args, loc, scale)
        args, loc, scale = arrs[:-2], arrs[-2], arrs[-1]
        cond = _nm.asarray(self._argcheck(*args) & (scale > 0))
        _a, _b = self._get_support(*args)
        if cond.all():
            return _a * scale + loc, _b * scale + loc
        if cond.ndim == 0:
            return self.badvalue, self.badvalue
        out_a = _nm.asarray(_a, dtype="d") * scale + loc
        out_b = _nm.asarray(_b, dtype="d") * scale + loc
        out_a, out_b = (_nm.array(_nm.broadcast_to(x, cond.shape), dtype="d") for x in (out_a, out_b))
        _place(out_a, ~cond, self.badvalue)
        _place(out_b, ~cond, self.badvalue)
        return out_a, out_b

    def nnlf(self, theta, x):
        """The negative log-likelihood of the data ``x`` for the parameters ``theta``: shapes, location and scale."""
        loc, scale, args = self._unpack_loc_scale(theta)
        if not self._argcheck(*args) or scale <= 0:
            return _nm.inf
        x = (_nm.asarray(x) - loc) / scale
        n_log_scale = len(x) * _nm.log(scale)
        if _nm.any(~self._support_mask(x, *args)):
            return _nm.inf
        return self._nnlf(x, *args) + n_log_scale

    def _nnlf(self, x, *args):
        return -_nm.sum(self._logpxf(x, *args), axis=0)

    def _nlff_and_penalty(self, x, args, log_fitfun):
        """Minus the sum of ``log_fitfun``, with a large penalty for each value that is impossible."""
        cond0 = ~self._support_mask(x, *args)
        n_bad = _nm.count_nonzero(cond0, axis=0)
        if n_bad > 0:
            x = argsreduce(~cond0, x)[0]
        logff = log_fitfun(x, *args)
        finite = _nm.isfinite(logff)
        n_bad += _nm.sum(~finite, axis=0)
        if n_bad > 0:
            return -_nm.sum(logff[finite], axis=0) + n_bad * _nm.log(_XMAX) * 100
        return -_nm.sum(logff, axis=0)

    def _penalized_nnlf(self, theta, x):
        loc, scale, args = self._unpack_loc_scale(theta)
        if not self._argcheck(*args) or scale <= 0:
            return _nm.inf
        x = _nm.asarray((x - loc) / scale)
        return self._nlff_and_penalty(x, args, self._logpxf) + len(x) * _nm.log(scale)

    def _penalized_nlpsf(self, theta, x):
        """The same of the logarithms of the spacings of the distribution function between the data."""
        loc, scale, args = self._unpack_loc_scale(theta)
        if not self._argcheck(*args) or scale <= 0:
            return _nm.inf
        x = (_nm.sort(x) - loc) / scale

        def log_psf(x, *args):
            x, lj = _nm.unique(x, return_counts=True)
            cdf_data = self._cdf(x, *args) if x.size else []
            if not (x.size and 1 - cdf_data[-1] <= 0):
                cdf = _nm.concatenate(([0], cdf_data, [1]))
                lj = _nm.concatenate((lj, [1]))
            else:
                cdf = _nm.concatenate(([0], cdf_data))
            return lj * _nm.log(_nm.diff(cdf) / lj)

        return self._nlff_and_penalty(x, args, log_psf)


class _ShapeInfo:
    """What a fit needs to know about a parameter."""

    def __init__(self, name, integrality=False, domain=(-_nm.inf, _nm.inf), inclusive=(True, True)):
        self.name = name
        self.integrality = integrality
        self.endpoints = domain
        self.inclusive = inclusive
        domain = list(domain)
        if _nm.isfinite(domain[0]) and not inclusive[0]:
            domain[0] = _nm.nextafter(domain[0], _nm.inf)
        if _nm.isfinite(domain[1]) and not inclusive[1]:
            domain[1] = _nm.nextafter(domain[1], -_nm.inf)
        self.domain = domain


def _get_fixed_fit_value(kwds, names):
    """The value of whichever of the keywords that fix a parameter is given."""
    vals = [(name, kwds.pop(name)) for name in names if name in kwds]
    if len(vals) > 1:
        repeated = ", ".join(name for name, _ in vals)
        raise ValueError(f"fit method got multiple keyword arguments to specify the same fixed parameter: {repeated}")
    return vals[0][1] if vals else None


def _fit_determine_optimizer(optimizer):
    if not callable(optimizer) and isinstance(optimizer, str):
        if not optimizer.startswith("fmin_"):
            optimizer = "fmin_" + optimizer
        if optimizer == "fmin_":
            optimizer = "fmin"
        try:
            optimizer = getattr(_optimize, optimizer)
        except AttributeError as e:
            raise ValueError(f"{optimizer} is not a valid optimizer") from e
    return optimizer


class rv_continuous(rv_generic):
    """A continuous distribution. Subclasses define ``_pdf`` or ``_cdf``, and as many of the other private methods
    as they can; the rest is computed from those by integration and root finding.
    """

    def __init__(self, momtype=1, a=None, b=None, xtol=1e-14, badvalue=None, name=None, longname=None, shapes=None,
                 seed=None):
        super().__init__(seed)
        self._ctor_param = dict(  # noqa: C408
            momtype=momtype, a=a, b=b, xtol=xtol, badvalue=badvalue, name=name,
            longname=longname, shapes=shapes, seed=seed)
        if badvalue is None:
            badvalue = _nm.nan
        if name is None:
            name = "Distribution"
        self.badvalue = badvalue
        self.name = name
        self.a = -_nm.inf if a is None else a
        self.b = _nm.inf if b is None else b
        self.xtol = xtol
        self.moment_type = momtype
        self.shapes = shapes
        self._construct_argparser(meths_to_inspect=[self._pdf, self._cdf], locscale_in="loc=0, scale=1",
                                  locscale_out="loc, scale")
        self._attach_methods()
        self._describe(name, longname, "continuous")

    def _attach_methods(self):
        self._attach_argparser_methods()
        self._ppfvec = _nm.vectorize(self._ppf_single, otypes="d")
        self.vecentropy = _nm.vectorize(self._entropy, otypes="d")
        self._cdfvec = _nm.vectorize(self._cdf_single, otypes="d")
        self.generic_moment = _nm.vectorize(self._mom0_sc if self.moment_type == 0 else self._mom1_sc, otypes="d")

    def _updated_ctor_param(self):
        dct = self._ctor_param.copy()
        dct.update(a=self.a, b=self.b, xtol=self.xtol, badvalue=self.badvalue, name=self.name, shapes=self.shapes)
        return dct

    def _ppf_to_solve(self, x, q, *args):
        return self.cdf(x, *args) - q

    def _ppf_single(self, q, *args):
        factor = 10.0
        left, right = self._get_support(*args)
        # Each loop ends: the ends grow to infinity, where the function is not on the wrong side.
        if _nm.isinf(left):
            left = min(-factor, right)
            while self._ppf_to_solve(left, q, *args) > 0.0:
                left, right = left * factor, left
        if _nm.isinf(right):
            right = max(factor, left)
            while self._ppf_to_solve(right, q, *args) < 0.0:
                left, right = right, right * factor
        return _optimize.brentq(self._ppf_to_solve, left, right, args=(q, *args), xtol=self.xtol)

    def _mom_integ0(self, x, m, *args):
        return x**m * self.pdf(x, *args)

    def _mom0_sc(self, m, *args):
        a, b = self._get_support(*args)
        return _integrate.quad(self._mom_integ0, a, b, args=(m, *args))[0]

    def _mom_integ1(self, q, m, *args):
        return (self.ppf(q, *args))**m

    def _mom1_sc(self, m, *args):
        return _integrate.quad(self._mom_integ1, 0, 1, args=(m, *args))[0]

    def _pdf(self, x, *args):
        # A central difference of five points of the distribution function.
        h = 1e-5
        total = 0.0
        for offset, weight in ((-2, 1.0), (-1, -8.0), (1, 8.0), (2, -1.0)):
            total += weight * self._cdf(x + offset * h, *args)
        return total / (12.0 * h)

    def _logpdf(self, x, *args):
        p = self._pdf(x, *args)
        with _nm.errstate(divide="ignore"):
            return _nm.log(p)

    def _logpxf(self, x, *args):
        return self._logpdf(x, *args)

    def _cdf_single(self, x, *args):
        a, _ = self._get_support(*args)
        return _integrate.quad(self._pdf, a, x, args=args)[0]

    def _cdf(self, x, *args):
        return self._cdfvec(x, *args)

    def _logcdf_or_sf(self, x, args, upper):
        """The logarithm of the distribution function, or of its complement, from the smaller of the two."""
        median = self._ppf(0.5, *args)
        x, median, *args = _nm.broadcast_arrays(x, median, *args)
        near, far = (self._sf, self._cdf) if upper else (self._cdf, self._sf)
        small = _nm.asarray(x > median if upper else x < median)
        out = _nm.empty(x.shape)
        with _nm.errstate(divide="ignore"):
            if small.any():
                out[small] = _nm.log(near(x[small], *[a[small] for a in args]))
            if not small.all():
                out[~small] = _nm.log1p(-far(x[~small], *[a[~small] for a in args]))
        return out

    def _logcdf(self, x, *args):
        return self._logcdf_or_sf(x, args, False)

    def _logsf(self, x, *args):
        return self._logcdf_or_sf(x, args, True)

    def _prepared(self, x, args, kwds):
        """The arguments of a function of ``x`` as arrays, with ``x`` in the standard form."""
        args, loc, scale = self._parse_args(*args, **kwds)
        x, loc, scale = _nm.asarray(x), _nm.asarray(loc), _nm.asarray(scale)
        args = tuple(map(_nm.asarray, args))
        dtype = _nm.promote_types(x.dtype, _nm.float64)
        x = _nm.asarray((x - loc) / scale, dtype=dtype)
        return x, args, loc, scale, dtype

    def pdf(self, x, *args, **kwds):
        """The probability density at ``x``."""
        found = self._located("_pdf", x, args, kwds)
        if found is not None:
            return found
        x, args, _, scale, dtype = self._prepared(x, args, kwds)
        cond0 = _nm.asarray(self._argcheck(*args) & (scale > 0))
        cond = _nm.asarray(cond0 & self._support_mask(x, *args) & (scale > 0))
        output = _nm.zeros(cond.shape, dtype)
        _place(output, ~cond0 | _nm.isnan(x), self.badvalue)
        if _nm.any(cond):
            goodargs = argsreduce(cond, *((x, *args, scale)))
            scale, goodargs = goodargs[-1], goodargs[:-1]
            _place(output, cond, self._pdf(*goodargs) / scale)
        return output[()] if output.ndim == 0 else output

    def logpdf(self, x, *args, **kwds):
        """The logarithm of the density at ``x``."""
        found = self._located("_logpdf", x, args, kwds)
        if found is not None:
            return found
        x, args, _, scale, dtype = self._prepared(x, args, kwds)
        cond0 = _nm.asarray(self._argcheck(*args) & (scale > 0))
        cond = _nm.asarray(cond0 & self._support_mask(x, *args) & (scale > 0))
        output = _nm.full(cond.shape, -_nm.inf, dtype=dtype)
        _place(output, ~cond0 | _nm.isnan(x), self.badvalue)
        if _nm.any(cond):
            goodargs = argsreduce(cond, *((x, *args, scale)))
            scale, goodargs = goodargs[-1], goodargs[:-1]
            _place(output, cond, self._logpdf(*goodargs) - _nm.log(scale))
        return output[()] if output.ndim == 0 else output

    def _cumulative(self, x, args, kwds, method, outside, below, above):
        """A distribution function: ``method`` inside the support, ``below`` and ``above`` outside of it."""
        found = self._located(method, x, args, kwds)
        if found is not None:
            return found
        x, args, _, scale, dtype = self._prepared(x, args, kwds)
        a, b = self._get_support(*args)
        cond0 = _nm.asarray(self._argcheck(*args) & (scale > 0))
        cond = _nm.asarray(cond0 & self._open_support_mask(x, *args) & (scale > 0))
        output = _nm.full(cond.shape, outside, dtype=dtype)
        _place(output, ~cond0 | _nm.isnan(x), self.badvalue)
        if above is not None:
            _place(output, cond0 & (x >= _nm.asarray(b)), above)
        if below is not None:
            _place(output, cond0 & (x <= _nm.asarray(a)), below)
        if _nm.any(cond):
            _place(output, cond, getattr(self, method)(*argsreduce(cond, x, *args)))
        return output[()] if output.ndim == 0 else output

    def cdf(self, x, *args, **kwds):
        """The distribution function, ``P(X <= x)``."""
        return self._cumulative(x, args, kwds, "_cdf", 0.0, None, 1.0)

    def logcdf(self, x, *args, **kwds):
        """The logarithm of the distribution function."""
        return self._cumulative(x, args, kwds, "_logcdf", -_nm.inf, None, 0.0)

    def sf(self, x, *args, **kwds):
        """The survival function, ``P(X > x)``."""
        return self._cumulative(x, args, kwds, "_sf", 0.0, 1.0, None)

    def logsf(self, x, *args, **kwds):
        """The logarithm of the survival function."""
        return self._cumulative(x, args, kwds, "_logsf", -_nm.inf, 0.0, None)

    def _inverse(self, q, args, kwds, method, upper):
        found = self._located(method, q, args, kwds)
        if found is not None:
            return found
        args, loc, scale = self._parse_args(*args, **kwds)
        q, loc, scale = _nm.asarray(q), _nm.asarray(loc), _nm.asarray(scale)
        args = tuple(map(_nm.asarray, args))
        a, b = self._get_support(*args)
        cond0 = _nm.asarray(self._argcheck(*args) & (scale > 0) & ~_nm.isnan(loc))
        cond = _nm.asarray(cond0 & (0 < q) & (q < 1))
        output = _nm.full(cond.shape, self.badvalue, dtype="d")
        for end, bound in ((int(upper), a), (int(not upper), b)):
            at_end = _nm.asarray(cond0 & (q == end))
            if _nm.any(at_end):
                at_end = _nm.broadcast_to(at_end, output.shape)
                _place(output, at_end, argsreduce(at_end, _nm.asarray(bound) * scale + loc)[0])
        if _nm.any(cond):
            goodargs = argsreduce(cond, *((q, *args, scale, loc)))
            scale, loc, goodargs = goodargs[-2], goodargs[-1], goodargs[:-2]
            _place(output, cond, getattr(self, method)(*goodargs) * scale + loc)
        return output[()] if output.ndim == 0 else output

    def ppf(self, q, *args, **kwds):
        """The inverse of ``cdf``."""
        return self._inverse(q, args, kwds, "_ppf", False)

    def isf(self, q, *args, **kwds):
        """The inverse of ``sf``."""
        return self._inverse(q, args, kwds, "_isf", True)

    def _unpack_loc_scale(self, theta):
        try:
            return theta[-2], theta[-1], tuple(theta[:-2])
        except IndexError as e:
            raise ValueError("Not enough input arguments.") from e

    def _nnlf_and_penalty(self, x, args):
        if hasattr(x, "num_censored"):
            # A value is in the sum if any of what it may be is in the support.
            a, b = self._get_support(*args)
            exact = x._uncensored[(a < x._uncensored) & (x._uncensored < b)]
            left = x._left[a < x._left]
            right = x._right[x._right < b]
            between = x._interval[(a < x._interval[:, 1]) & (x._interval[:, 0] < b)]
            low, high = between[:, 0], between[:, 1]
            n_bad = len(x) - len(exact) - len(left) - len(right) - len(between)
            # The probability of an interval from the tail that is the smaller there.
            below = self._cdf(low, *args)
            inside = _nm.where(below > 0.5, self._sf(low, *args) - self._sf(high, *args),
                               self._cdf(high, *args) - below)
            with _nm.errstate(divide="ignore", invalid="ignore"):
                terms = [self._logpdf(exact, *args), self._logcdf(left, *args), self._logsf(right, *args),
                         _nm.log(inside)]
        else:
            cond0 = ~self._support_mask(x, *args)
            n_bad = _nm.count_nonzero(cond0)
            if n_bad > 0:
                x = argsreduce(~cond0, x)[0]
            terms = [self._logpdf(x, *args)]
        total = 0.0
        for term in terms:
            part, bad = _sum_finite(term)
            total, n_bad = total + part, n_bad + bad
        return -total + n_bad * _LOGXMAX * 100

    def _penalized_nnlf(self, theta, x):
        """What ``fit`` minimizes: the negative log-likelihood, with penalties for impossible values."""
        loc, scale, args = self._unpack_loc_scale(theta)
        if not self._argcheck(*args) or scale <= 0:
            return _nm.inf
        x = (x - loc) / scale
        # Only the densities, not the probabilities of censored values, are per unit of the scale.
        densities = len(x) - x.num_censored() if hasattr(x, "num_censored") else len(x)
        return self._nnlf_and_penalty(x, args) + densities * _nm.log(scale)

    def _fitstart(self, data, args=None):
        """Where a fit starts from."""
        if args is None:
            args = (1.0,) * self.numargs
        loc, scale = self._fit_loc_scale_support(data, *args)
        return args + (loc, scale)

    def _reduce_func(self, args, kwds, data=None):
        """The free parameters, the function of them to minimize, and how to put the fixed ones back."""
        shapes = []
        if self.shapes:
            shapes = self.shapes.replace(",", " ").split()
            for j, s in enumerate(shapes):
                key = "f" + str(j)
                val = _get_fixed_fit_value(kwds, [key, "f" + s, "fix_" + s])
                if val is not None:
                    kwds[key] = val
        args = list(args)
        count = len(args)
        fixed = []
        x0 = []
        for n, key in enumerate([f"f{n}" for n in range(count - 2)] + ["floc", "fscale"]):
            if key in kwds:
                fixed.append(n)
                args[n] = kwds.pop(key)
            else:
                x0.append(args[n])
        method = kwds.pop("method", "mle").lower()
        if method == "mm":
            exponents = _nm.arange(1, len(shapes) + 3 - len(fixed))[:, None]
            data_moments = _nm.sum(data[None, :]**exponents / len(data), axis=1)

            def objective(theta, x):
                return self._moment_error(theta, x, data_moments)
        elif method == "mle":
            objective = self._penalized_nnlf
        else:
            raise ValueError(f"Method '{method}' not available; must be one of {({'mle', 'mm'})}")
        if not fixed:
            return x0, objective, None, args
        if len(fixed) == count:
            raise ValueError("All parameters fixed. There is nothing to optimize.")

        def restore(args, theta):
            i = 0
            for n in range(count):
                if n not in fixed:
                    args[n] = theta[i]
                    i += 1
            return args

        def func(theta, x):
            return objective(restore(args[:], theta), x)

        return x0, func, restore, args

    def _moment_error(self, theta, x, data_moments):
        loc, scale, args = self._unpack_loc_scale(theta)
        if not self._argcheck(*args) or scale <= 0:
            return _nm.inf
        dist_moments = _nm.array([self.moment(i + 1, *args, loc=loc, scale=scale)
                                  for i in range(len(data_moments))])
        if _nm.any(_nm.isnan(dist_moments)):
            raise ValueError("Method of moments encountered a non-finite distribution moment and cannot continue. "
                             "Consider trying method='MLE'.")
        return (((data_moments - dist_moments) / _nm.maximum(_nm.abs(data_moments), 1e-8))**2).sum()

    def fit(self, data, *args, **kwds):
        """The shape parameters, location and scale that fit ``data`` best, by maximum likelihood (``method="MLE"``)
        or by matching moments (``"MM"``). Positional arguments and ``loc`` and ``scale`` are guesses; ``f0``,
        ``fa``, ``floc``, ``fscale`` and the like fix parameters; ``optimizer`` is ``fmin`` if not given. ``data``
        may be a ``CensoredData``, which only maximum likelihood fits.
        """
        method = kwds.get("method", "mle").lower()
        censored = hasattr(data, "num_censored")
        if censored:
            if method != "mle":
                raise ValueError('For censored data, the method must be "MLE".')
            if data.num_censored() == 0:
                data, censored = data._uncensored, False
        count = len(args)
        if count > self.numargs:
            raise TypeError("Too many input arguments.")
        if not censored:
            data = _nm.asarray(data).ravel()
            if not _nm.isfinite(data).all():
                raise ValueError("The data contains non-finite values.")
        start = [None] * 2
        if count < self.numargs or not ("loc" in kwds and "scale" in kwds):
            start = self._fitstart(_uncensor(data))
            args += start[count:-2]
        loc = kwds.pop("loc", start[-2])
        scale = kwds.pop("scale", start[-1])
        args += (loc, scale)
        x0, func, restore, args = self._reduce_func(args, kwds, data=data)
        optimizer = _fit_determine_optimizer(kwds.pop("optimizer", _optimize.fmin))
        if kwds:
            raise TypeError(f"Unknown arguments: {kwds}.")
        vals = optimizer(func, x0, args=(data,), disp=0)
        obj = func(vals, data)
        if restore is not None:
            vals = restore(args, vals)
        vals = tuple(vals)
        loc, scale, shapes = self._unpack_loc_scale(vals)
        if not (_nm.all(self._argcheck(*shapes)) and scale > 0):
            raise FitError("Optimization converged to parameters that are outside the range allowed by the "
                           "distribution.")
        if method == "mm" and not _nm.isfinite(obj):
            raise FitError("Optimization failed: either a data moment or fitted distribution moment is non-finite.")
        return vals

    def _fit_loc_scale_support(self, data, *args):
        """A location and scale under whose support all of the data is."""
        data = _nm.asarray(data)
        loc_hat, scale_hat = self.fit_loc_scale(data, *args)
        self._argcheck(*args)
        a, b = self._get_support(*args)
        support_width = b - a
        if support_width <= 0:
            return loc_hat, scale_hat
        a_hat = loc_hat + a * scale_hat
        b_hat = loc_hat + b * scale_hat
        data_a, data_b = _nm.min(data), _nm.max(data)
        if a_hat < data_a and data_b < b_hat:
            return loc_hat, scale_hat
        data_width = data_b - data_a
        margin = data_width * 0.1
        if support_width < _nm.inf:
            return (data_a - a) - margin, (data_width + 2 * margin) / support_width
        if a > -_nm.inf:
            return (data_a - a) - margin, 1
        if b < _nm.inf:
            return (data_b - b) + margin, 1
        raise RuntimeError

    def fit_loc_scale(self, data, *args):
        """The location and scale that give the distribution the mean and variance of ``data``."""
        mu, mu2 = self.stats(*args, moments="mv")
        data = _nm.asarray(data)
        muhat = data.mean()
        shat = _nm.sqrt(data.var() / mu2)
        with _nm.errstate(invalid="ignore"):
            lhat = muhat - shat * mu
        if not _nm.isfinite(lhat):
            lhat = 0
        if not (_nm.isfinite(shat) and 0 < shat):
            shat = 1
        return lhat, shat

    def _entropy(self, *args):
        def integrand(x):
            return _sc.entr(self._pdf(x, *args))

        a, b = self._get_support(*args)
        with _nm.errstate(over="ignore"):
            h = _integrate.quad(integrand, a, b)[0]
        if not _nm.isnan(h):
            return h
        low, upp = self.ppf([1e-10, 1.0 - 1e-10], *args)
        return _integrate.quad(integrand, low if _nm.isinf(a) else a, upp if _nm.isinf(b) else b)[0]

    def expect(self, func=None, args=(), loc=0, scale=1, lb=None, ub=None, conditional=False, **kwds):
        """The mean of ``func(x)``, or of ``x``, over ``lb`` to ``ub``, by integration; divided by the probability
        of that interval if ``conditional``. Other keywords go to ``quad``.
        """
        lockwds = {"loc": loc, "scale": scale}
        self._argcheck(*args)
        a, b = self._get_support(*args)
        if func is None:
            def fun(x, *args):
                return x * self.pdf(x, *args, **lockwds)
        else:
            def fun(x, *args):
                return func(x) * self.pdf(x, *args, **lockwds)
        if lb is None:
            lb = loc + a * scale
        if ub is None:
            ub = loc + b * scale
        cdf_bounds = self.cdf([lb, ub], *args, **lockwds)
        invfac = cdf_bounds[1] - cdf_bounds[0]
        kwds["args"] = args
        # The body and the two tails apart, split where 5% of the probability is left.
        inner = cdf_bounds[0] + invfac * _nm.array([0.05, 0.95])
        c, d = loc + self._ppf(inner, *args) * scale
        vals = sum(_integrate.quad(fun, low, high, **kwds)[0] for low, high in ((lb, c), (c, d), (d, ub)))
        if conditional:
            vals /= invfac
        return _nm.array(vals)[()]

    def _param_info(self):
        return self._shape_info() + [_ShapeInfo("loc", False, (-_nm.inf, _nm.inf), (False, False)),
                                     _ShapeInfo("scale", False, (0, _nm.inf), (False, False))]

    def _delta_cdf(self, x1, x2, *args, loc=0, scale=1):
        """``cdf(x2) - cdf(x1)``, from the tail that loses fewer digits."""
        cdf1 = self.cdf(x1, *args, loc=loc, scale=scale)
        result = _nm.where(cdf1 > 0.5,
                           self.sf(x1, *args, loc=loc, scale=scale) - self.sf(x2, *args, loc=loc, scale=scale),
                           self.cdf(x2, *args, loc=loc, scale=scale) - cdf1)
        return result[()] if result.ndim == 0 else result


# Sums over the values of discrete distributions without closed forms.


def _iter_chunked(x0, x1, chunksize=4, inc=1):
    """The values from ``x0`` to before ``x1`` in steps of ``inc``, ``chunksize`` at a time."""
    if inc == 0:
        raise ValueError("Cannot increment by zero.")
    if chunksize <= 0:
        raise ValueError(f"Chunk size must be positive; got {chunksize}.")
    s = 1 if inc > 0 else -1
    stepsize = abs(chunksize * inc)
    x = _nm.asarray(x0).item()
    while (x - x1) * inc < 0:
        step = min(stepsize, abs(x - x1)) * s
        supp = _nm.arange(x, x + step, inc)
        x += step
        yield supp


def _expect(fun, lb, ub, x0, inc, maxcount=1000, tolerance=1e-10, chunksize=32):
    """The sum of ``fun`` over the values from ``lb`` to ``ub``: all at once if they are few, else outwards from
    ``x0`` until the terms are small.
    """
    if (ub - lb) <= chunksize:
        return _nm.sum(fun(_nm.arange(lb, ub + 1, inc)))
    x0 = min(max(x0, lb), ub)
    if x0 + inc == x0 or x0 - inc == x0:
        return _nm.nan  # so far out that whole numbers are not told apart
    count, tot = 0, 0.0
    for x in _iter_chunked(x0, ub + 1, chunksize=chunksize, inc=inc):
        count += x.size
        delta = _nm.sum(fun(x))
        tot += delta
        if abs(delta) < tolerance * x.size:
            break
        if count > maxcount:
            _warnings.warn("expect(): sum did not converge", RuntimeWarning, stacklevel=3)
            return tot
    for x in _iter_chunked(x0 - 1, lb - 1, chunksize=chunksize, inc=-inc):
        count += x.size
        delta = _nm.sum(fun(x))
        tot += delta
        if abs(delta) < tolerance * x.size:
            break
        if count > maxcount:
            _warnings.warn("expect(): sum did not converge", RuntimeWarning, stacklevel=3)
            break
    return tot


def _drv2_moment(self, n, *args):
    def fun(x):
        return _nm.power(x, n) * self._pmf(x, *args)

    a, b = self._get_support(*args)
    return _expect(fun, a, b, self._ppf(0.5, *args), self.inc)


def _drv2_ppfsingle(self, q, *args):
    """The least value whose ``cdf`` reaches ``q``, by bisection."""
    lower, upper = self._get_support(*args)
    a, b = lower, upper
    step = 10
    if _nm.isinf(b):
        b = float(max(100*q, 10))
        while True:
            if b >= upper:
                qb = 1.0
                break
            qb = self._cdf(b, *args)
            if qb >= q:
                break
            b += step
            step *= 2
    else:
        qb = 1.0
    step = 10
    if _nm.isinf(a):
        a = float(min(-100*q, -10))
        while True:
            if a <= lower:
                qa = 0.0
                break
            qa = self._cdf(a, *args)
            if qa <= q:
                break
            a -= step
            step *= 2
    else:
        qa = self._cdf(a, *args)
    if _nm.isinf(a) or _nm.isinf(b):
        raise RuntimeError("Arguments that bracket the requested quantile could not be found.")
    for _ in range(2046):
        if qa == q:
            return a
        if qb == q:
            return b
        if b <= a + 1:
            return a if qa > q else b
        c = int((a + b) / 2.0)
        qc = self._cdf(c, *args)
        if qc < q:
            if a == c:
                raise RuntimeError("updating stopped, endless loop")
            a, qa = c, qc
        elif qc > q:
            if b == c:
                raise RuntimeError("updating stopped, endless loop")
            b, qb = c, qc
        else:
            return c


class rv_discrete(rv_generic):
    """A distribution of whole numbers: a subclass that defines ``_pmf`` or ``_cdf``, or, with
    ``values=(xk, pk)``, the values ``xk`` with the probabilities ``pk``.
    """

    def __new__(cls, a=0, b=_nm.inf, name=None, badvalue=None, moment_tol=1e-8, values=None, inc=1, longname=None,
                shapes=None, seed=None):
        return super().__new__(rv_sample if values is not None else cls)

    def __init__(self, a=0, b=_nm.inf, name=None, badvalue=None, moment_tol=1e-8, values=None, inc=1,
                 longname=None, shapes=None, seed=None):
        super().__init__(seed)
        self._ctor_param = dict(  # noqa: C408
            a=a, b=b, name=name, badvalue=badvalue, moment_tol=moment_tol, values=values, inc=inc,
            longname=longname, shapes=shapes, seed=seed)
        self.badvalue = _nm.nan if badvalue is None else badvalue
        self.a = a
        self.b = b
        self.moment_tol = moment_tol
        self.inc = inc
        self.shapes = shapes
        if values is not None:
            raise ValueError("rv_discrete.__init__(..., values != None, ...)")
        self._construct_argparser(meths_to_inspect=[self._pmf, self._cdf], locscale_in="loc=0",
                                  locscale_out="loc, 1")
        self._attach_methods()
        self.name = "Distribution" if name is None else name
        self._describe(self.name, longname, "discrete")

    def _attach_methods(self):
        self._cdfvec = _nm.vectorize(self._cdf_single, otypes="d")
        self.vecentropy = _nm.vectorize(self._entropy, otypes="d")
        self._attach_argparser_methods()
        self.generic_moment = _nm.vectorize(_functools.partial(_drv2_moment, self), otypes="d")
        self._ppfvec = _nm.vectorize(_functools.partial(_drv2_ppfsingle, self), otypes="d")

    def _updated_ctor_param(self):
        dct = self._ctor_param.copy()
        dct.update(a=self.a, b=self.b, badvalue=self.badvalue, moment_tol=self.moment_tol, inc=self.inc,
                   name=self.name, shapes=self.shapes)
        return dct

    def _nonzero(self, k, *args):
        return _nm.floor(k) == k

    def _pmf(self, k, *args):
        return self._cdf(k, *args) - self._cdf(k - 1, *args)

    def _logpmf(self, k, *args):
        with _nm.errstate(divide="ignore"):
            return _nm.log(self._pmf(k, *args))

    def _logpxf(self, k, *args):
        return self._logpmf(k, *args)

    def _unpack_loc_scale(self, theta):
        try:
            return theta[-1], 1, tuple(theta[:-1])
        except IndexError as e:
            raise ValueError("Not enough input arguments.") from e

    def _cdf_single(self, k, *args):
        a, _ = self._get_support(*args)
        return _nm.sum(self._pmf(_nm.arange(int(a), k + 1), *args), axis=0)

    def _cdf(self, x, *args):
        k = _nm.floor(x).astype(_nm.float64)
        return self._cdfvec(k, *args)

    def rvs(self, *args, **kwargs):
        """Random variates, of the shape ``size``, drawn with ``random_state`` if given."""
        kwargs["discrete"] = True
        return super().rvs(*args, **kwargs)

    def _shifted(self, k, args, kwds):
        args, loc, _ = self._parse_args(*args, **kwds)
        k, loc = _nm.asarray(k), _nm.asarray(loc)
        args = tuple(map(_nm.asarray, args))
        return _nm.asarray(k - loc), args

    def _mass(self, k, args, kwds, method, outside, clip):
        found = self._located(method, k, args, kwds)
        if found is not None:
            return found
        k, args = self._shifted(k, args, kwds)
        a, b = self._get_support(*args)
        cond0 = _nm.asarray(self._argcheck(*args))
        cond1 = (k >= a) & (k <= b)
        if not isinstance(self, rv_sample):
            cond1 = cond1 & self._nonzero(k, *args)
        cond = _nm.asarray(cond0 & cond1)
        output = _nm.full(cond.shape, outside, dtype="d")
        _place(output, ~cond0 | _nm.isnan(k), self.badvalue)
        if _nm.any(cond):
            values = getattr(self, method)(*argsreduce(cond, k, *args))
            _place(output, cond, _nm.clip(values, 0, 1) if clip else values)
        return output[()] if output.ndim == 0 else output

    def pmf(self, k, *args, **kwds):
        """The probability of ``k``."""
        return self._mass(k, args, kwds, "_pmf", 0.0, True)

    def logpmf(self, k, *args, **kwds):
        """The logarithm of the probability of ``k``."""
        return self._mass(k, args, kwds, "_logpmf", -_nm.inf, False)

    def _cumulative(self, k, args, kwds, method, outside, below, above, clip):
        found = self._located(method, k, args, kwds)
        if found is not None:
            return found
        k, args = self._shifted(k, args, kwds)
        a, b = self._get_support(*args)
        cond0 = _nm.asarray(self._argcheck(*args))
        cond = _nm.asarray(cond0 & (k >= a) & (k < b) & _nm.isfinite(k))
        output = _nm.full(cond.shape, outside, dtype="d")
        _place(output, ~cond0 | _nm.isnan(k), self.badvalue)
        if above is not None:
            _place(output, cond0 & ((k >= b) | _nm.isposinf(k)), above)
        if below is not None:
            _place(output, cond0 & ((k < a) | _nm.isneginf(k)), below)
        if _nm.any(cond):
            values = getattr(self, method)(*argsreduce(cond, k, *args))
            _place(output, cond, _nm.clip(values, 0, 1) if clip else values)
        return output[()] if output.ndim == 0 else output

    def cdf(self, k, *args, **kwds):
        """The distribution function, ``P(X <= k)``."""
        return self._cumulative(k, args, kwds, "_cdf", 0.0, None, 1.0, True)

    def logcdf(self, k, *args, **kwds):
        """The logarithm of the distribution function."""
        return self._cumulative(k, args, kwds, "_logcdf", -_nm.inf, None, 0.0, False)

    def sf(self, k, *args, **kwds):
        """The survival function, ``P(X > k)``."""
        return self._cumulative(k, args, kwds, "_sf", 0.0, 1.0, None, True)

    def logsf(self, k, *args, **kwds):
        """The logarithm of the survival function."""
        return self._cumulative(k, args, kwds, "_logsf", -_nm.inf, 0.0, None, False)

    def _inverse(self, q, args, kwds, method, upper):
        found = self._located(method, q, args, kwds)
        if found is not None:
            return found
        args, loc, _ = self._parse_args(*args, **kwds)
        q, loc = _nm.asarray(q), _nm.asarray(loc)
        args = tuple(map(_nm.asarray, args))
        a, b = self._get_support(*args)
        cond0 = _nm.asarray(self._argcheck(*args) & ~_nm.isnan(loc))
        cond = _nm.asarray(cond0 & (q > 0) & (q < 1))
        output = _nm.full(cond.shape, self.badvalue, dtype="d")
        for end, bound in ((int(upper), _nm.asarray(a) - 1), (int(not upper), b)):
            at_end = _nm.asarray(cond0 & (q == end))
            if _nm.any(at_end):
                at_end = _nm.broadcast_to(at_end, output.shape)
                _place(output, at_end, argsreduce(at_end, _nm.asarray(bound) + loc)[0])
        if _nm.any(cond):
            goodargs = argsreduce(cond, *((q, *args, loc)))
            loc, goodargs = goodargs[-1], goodargs[:-1]
            _place(output, cond, getattr(self, method)(*goodargs) + loc)
        return output[()] if output.ndim == 0 else output

    def ppf(self, q, *args, **kwds):
        """The least value whose ``cdf`` reaches ``q``."""
        return self._inverse(q, args, kwds, "_ppf", False)

    def isf(self, q, *args, **kwds):
        """The least value whose ``sf`` is at most ``q``."""
        return self._inverse(q, args, kwds, "_isf", True)

    def _entropy(self, *args):
        a, b = self._get_support(*args)
        return _expect(lambda x: _sc.entr(self._pmf(x, *args)), a, b, self._ppf(0.5, *args), self.inc)

    def expect(self, func=None, args=(), loc=0, lb=None, ub=None, conditional=False, maxcount=1000, tolerance=1e-10,
               chunksize=32):
        """The mean of ``func(k)``, or of ``k``, over ``lb`` to ``ub``, by summation; divided by the probability of
        those values if ``conditional``.
        """
        args, _, _ = self._parse_args(*args)
        if func is None:
            def fun(x):
                return (x + loc) * self._pmf(x, *args)
        else:
            def fun(x):
                return func(x + loc) * self._pmf(x, *args)
        a, b = self._get_support(*args)
        # The bounds of the distribution in standard form.
        lb = a if lb is None else lb - loc
        ub = b if ub is None else ub - loc
        invfac = self.sf(lb - 1, *args) - self.sf(ub, *args) if conditional else 1.0
        if isinstance(self, rv_sample):
            return self._expect(fun, lb, ub) / invfac
        return _expect(fun, lb, ub, self._ppf(0.5, *args), self.inc, maxcount, tolerance, chunksize) / invfac

    def _param_info(self):
        return self._shape_info() + [_ShapeInfo("loc", True, (-_nm.inf, _nm.inf), (False, False))]


class rv_sample(rv_discrete):
    """The distribution of given values with given probabilities."""

    def __init__(self, a=0, b=_nm.inf, name=None, badvalue=None, moment_tol=1e-8, values=None, inc=1,
                 longname=None, shapes=None, seed=None):
        super(rv_discrete, self).__init__(seed)
        if values is None:
            raise ValueError("rv_sample.__init__(..., values=None,...)")
        self._ctor_param = dict(  # noqa: C408
            a=a, b=b, name=name, badvalue=badvalue, moment_tol=moment_tol, values=values, inc=inc,
            longname=longname, shapes=shapes, seed=seed)
        self.badvalue = _nm.nan if badvalue is None else badvalue
        self.moment_tol = moment_tol
        self.inc = inc
        xk, pk = values
        if _nm.shape(xk) != _nm.shape(pk):
            raise ValueError("xk and pk must have the same shape.")
        if _nm.less(pk, 0.0).any():
            raise ValueError("All elements of pk must be non-negative.")
        if not _nm.allclose(_nm.sum(pk), 1):
            raise ValueError("The sum of provided pk is not 1.")
        flat = _nm.ravel(xk)
        if _nm.unique(flat).size != flat.size:
            raise ValueError("xk may not contain duplicate values.")
        order = _nm.argsort(flat)
        self.xk = _nm.take(flat, order, 0)
        self.pk = _nm.take(_nm.ravel(pk), order, 0)
        self.a = self.xk[0]
        self.b = self.xk[-1]
        self.qvals = _nm.cumsum(self.pk, axis=0)
        self.shapes = " "  # no shapes to find by inspection
        self._construct_argparser(meths_to_inspect=[self._pmf], locscale_in="loc=0", locscale_out="loc, 1")
        self._attach_methods()
        self.name = "Distribution" if name is None else name
        self._describe(self.name, longname, "discrete")

    def _attach_methods(self):
        self._attach_argparser_methods()
        self.vecentropy = self._entropy

    def _get_support(self, *args):
        return self.a, self.b

    def _pmf(self, x):
        x = _nm.asarray(x)
        i = _nm.minimum(_nm.searchsorted(self.xk, x), self.xk.size - 1)
        return _nm.where(self.xk[i] == x, self.pk[i], 0.0)

    def _cdf(self, x):
        return self.qvals[_nm.searchsorted(self.xk, x, side="right") - 1]

    def _ppf(self, q):
        i = _nm.searchsorted(self.qvals, q)
        return self.xk[_nm.where(i < self.xk.size, i, 0)]

    def _rvs(self, size=None, random_state=None):
        u = random_state.uniform(size=size)
        if size is None:
            return self._ppf(_nm.array(u, ndmin=1))[0]
        return self._ppf(u)

    def _entropy(self):
        p = self.pk / _nm.sum(self.pk)
        return _nm.sum(_sc.entr(p))

    def generic_moment(self, n):
        n = _nm.asarray(n)
        return _nm.sum(self.xk**n[None, ...] * self.pk, axis=0)

    def _expect(self, fun, lb, ub, *args, **kwds):
        supp = self.xk[(lb <= self.xk) & (self.xk <= ub)]
        return _nm.sum(fun(supp))
