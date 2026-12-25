"""The continuous distributions with closed forms, ``alpha`` to ``halflogistic``. Their functions are in the Rust core;
here are their parameters, their samplers and their own ways to fit, which follow ``_continuous_distns.py`` of SciPy
(see THIRD_PARTY.md).
"""

import numers as _nm

from ... import optimize as _optimize
from ... import special as _sc
from . import _continuous
from ._continuous import (_call_super_mom, _check_fit_input_parameters, _positive, cauchy, gamma,
                          weibull_min)
from ._core import from_core
from ._infrastructure import _ShapeInfo, _skew, rv_continuous

__all__ = ["alpha", "anglit", "arcsine", "betaprime", "bradford", "burr", "burr12", "cosine", "dgamma",
           "dpareto_lognorm", "dweibull", "exponnorm", "exponpow", "exponweib", "fatiguelife", "fisk", "foldcauchy",
           "foldnorm", "genexpon", "genextreme", "gengamma", "genhalflogistic", "genlogistic", "gennorm", "genpareto",
           "gibrat", "gompertz", "halfcauchy", "halfgennorm", "halflogistic", "hypsecant"]

_ZETA3 = 1.2020569031595942854


def _real(name):
    return _ShapeInfo(name, False, (-_nm.inf, _nm.inf), (False, False))


def _from_zero(name):
    return _ShapeInfo(name, False, (0, _nm.inf), (True, False))


class _NoShapes(rv_continuous):
    def _shape_info(self):
        return []


class _OneShape(rv_continuous):
    """One positive shape, called ``_shape``."""

    def _shape_info(self):
        return [_positive(self._shape)]


@from_core("a", without="_entropy")
class alpha_gen(_OneShape):
    """The alpha distribution."""

    _shape = "a"
    _support_mask = rv_continuous._open_support_mask


@from_core()
class anglit_gen(_NoShapes):
    """The anglit distribution."""


@from_core()
class arcsine_gen(_NoShapes):
    """The arcsine distribution."""


@from_core("a b", without="_stats _entropy")
class betaprime_gen(rv_continuous):
    """The beta prime distribution."""

    _support_mask = rv_continuous._open_support_mask

    def _shape_info(self):
        return [_positive("a"), _positive("b")]

    def _rvs(self, a, b, size=None, random_state=None):
        top = gamma.rvs(a, size=size, random_state=random_state)
        return top / gamma.rvs(b, size=size, random_state=random_state)

    def _munp(self, n, a, b):
        a, b = _nm.broadcast_arrays(a, b)
        i = _nm.arange(1.0, int(n) + 1).reshape((-1,) + (1,) * a.ndim)
        with _nm.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return _nm.where(b > n, _nm.prod((a + i - 1) / (b - i), axis=0), _nm.inf)


@from_core("c")
class bradford_gen(_OneShape):
    """The Bradford distribution."""

    _shape = "c"


@from_core("c d", without="_entropy")
class burr_gen(rv_continuous):
    """The Burr distribution of type III."""

    def _shape_info(self):
        return [_positive("c"), _positive("d")]

    def _munp(self, n, c, d):
        n = _nm.asarray(n, dtype=_nm.float64)
        with _nm.errstate(divide="ignore", invalid="ignore"):
            nc = n / _nm.asarray(c, dtype=_nm.float64)
            return _nm.where(c > n, d * _sc.beta(1.0 - nc, d + nc), _nm.nan)


@from_core("c d", without="_stats _entropy")
class burr12_gen(rv_continuous):
    """The Burr distribution of type XII."""

    def _shape_info(self):
        return [_positive("c"), _positive("d")]

    def _munp(self, n, c, d):
        n = _nm.asarray(n, dtype=_nm.float64)
        with _nm.errstate(divide="ignore", invalid="ignore"):
            nc = n / _nm.asarray(c, dtype=_nm.float64)
            return _nm.where(c * d > n, d * _sc.beta(1.0 + nc, d - nc), _nm.nan)


@from_core("c")
class fisk_gen(_OneShape):
    """The log-logistic distribution."""

    _shape = "c"

    def _munp(self, n, c):
        return burr._munp(n, c, 1.0)


@from_core()
class cosine_gen(_NoShapes):
    """The raised cosine distribution."""


@from_core("a")
class dgamma_gen(_OneShape):
    """The double gamma distribution."""

    _shape = "a"

    def _rvs(self, a, size=None, random_state=None):
        u = random_state.uniform(size=size)
        value = gamma.rvs(a, size=size, random_state=random_state)
        return value * _nm.where(u >= 0.5, 1, -1)


@from_core("u s a b", without="_stats _entropy")
class dpareto_lognorm_gen(rv_continuous):
    """The double Pareto lognormal distribution."""

    def _shape_info(self):
        return [_real("u"), _positive("s"), _positive("a"), _positive("b")]

    def _argcheck(self, u, s, a, b):
        return (s > 0) & (a > 0) & (b > 0)

    def _rvs(self, u, s, a, b, size=None, random_state=None):
        normal = random_state.normal(u, s, size=size)
        lower = random_state.standard_exponential(size=size)
        upper = random_state.standard_exponential(size=size)
        return _nm.exp(normal + lower / a - upper / b)

    def _munp(self, n, u, s, a, b):
        k = float(n)
        with _nm.errstate(divide="ignore", invalid="ignore", over="ignore"):
            out = a * b / ((a - k) * (b + k)) * _nm.exp(k * u + k**2 * s**2 / 2)
            return _nm.where(a <= k, _nm.nan, out)


@from_core("c", without="_stats")
class dweibull_gen(_OneShape):
    """The double Weibull distribution."""

    _shape = "c"

    def _rvs(self, c, size=None, random_state=None):
        u = random_state.uniform(size=size)
        value = weibull_min.rvs(c, size=size, random_state=random_state)
        return value * _nm.where(u >= 0.5, 1, -1)

    def _munp(self, n, c):
        return (1 - n % 2) * _sc.gamma(1.0 + 1.0 * n / c)

    def _stats(self, c):
        return 0, None, 0, None


@from_core("K", without="_entropy")
class exponnorm_gen(_OneShape):
    """The exponentially modified normal distribution."""

    _shape = "K"

    def _rvs(self, K, size=None, random_state=None):
        exponential = random_state.standard_exponential(size) * K
        return exponential + random_state.standard_normal(size)


@from_core("b", without="_stats _entropy")
class exponpow_gen(_OneShape):
    """The exponential power distribution."""

    _shape = "b"


@from_core("a c", without="_stats _entropy")
class exponweib_gen(rv_continuous):
    """The exponentiated Weibull distribution."""

    def _shape_info(self):
        return [_positive("a"), _positive("c")]


@from_core("c", without="_entropy")
class fatiguelife_gen(_OneShape):
    """The fatigue life (Birnbaum-Saunders) distribution."""

    _shape = "c"
    _support_mask = rv_continuous._open_support_mask

    def _rvs(self, c, size=None, random_state=None):
        x = 0.5 * c * random_state.standard_normal(size)
        return 1.0 + 2 * x * x + 2 * x * _nm.sqrt(1 + x * x)


@from_core("c", without="_entropy")
class foldcauchy_gen(rv_continuous):
    """The folded Cauchy distribution."""

    def _argcheck(self, c):
        return c >= 0

    def _shape_info(self):
        return [_from_zero("c")]

    def _rvs(self, c, size=None, random_state=None):
        return abs(cauchy.rvs(loc=c, size=size, random_state=random_state))


@from_core("c", without="_entropy")
class foldnorm_gen(foldcauchy_gen):
    """The folded normal distribution."""

    def _rvs(self, c, size=None, random_state=None):
        return abs(random_state.standard_normal(size) + c)


@from_core("c")
class genlogistic_gen(_OneShape):
    """The generalized logistic distribution of type I."""

    _shape = "c"


@from_core("c")
class genpareto_gen(rv_continuous):
    """The generalized Pareto distribution."""

    def _argcheck(self, c):
        return _nm.isfinite(c)

    def _shape_info(self):
        return [_real("c")]

    def _get_support(self, c):
        c = _nm.asarray(c, dtype=_nm.float64)
        with _nm.errstate(divide="ignore"):
            top = _nm.where(c < 0, -1.0 / c, _nm.inf)
        return self.a * _nm.ones_like(c), top

    def _munp(self, n, c):
        c = _nm.asarray(c, dtype=_nm.float64)
        k = _nm.arange(0, n + 1).reshape((-1,) + (1,) * c.ndim)
        with _nm.errstate(divide="ignore", invalid="ignore", over="ignore"):
            terms = _sc.comb(n, k) * (-1.0) ** k / (1.0 - c * k)
            value = _nm.where(c * n < 1, _nm.sum(terms, axis=0) * (-1.0 / c) ** n, _nm.inf)
        return _nm.where(c != 0, value, _sc.gamma(n + 1))


@from_core("a b c", without="_stats _entropy")
class genexpon_gen(rv_continuous):
    """The generalized exponential distribution."""

    def _shape_info(self):
        return [_positive("a"), _positive("b"), _positive("c")]


@from_core("c")
class genextreme_gen(genpareto_gen):
    """The generalized extreme value distribution."""

    def _get_support(self, c):
        c = _nm.asarray(c, dtype=_nm.float64)
        tiny = _nm.finfo(_nm.float64).tiny
        top = _nm.where(c > 0, 1.0 / _nm.maximum(c, tiny), _nm.inf)
        return _nm.where(c < 0, 1.0 / _nm.minimum(c, -tiny), -_nm.inf), top

    def _fitstart(self, data):
        # The sign of the shape from that of the skewness.
        return super()._fitstart(data, args=(0.5 if _skew(data) < 0 else -0.5,))

    def _munp(self, n, c):
        c = _nm.asarray(c, dtype=_nm.float64)
        k = _nm.arange(0, n + 1).reshape((-1,) + (1,) * c.ndim)
        with _nm.errstate(divide="ignore", invalid="ignore", over="ignore"):
            terms = _sc.comb(n, k) * (-1.0) ** k * _sc.gamma(c * k + 1)
            return _nm.where(c * n > -1, _nm.sum(terms, axis=0) / c**n, _nm.inf)


@from_core("a c", without="_stats")
class gengamma_gen(rv_continuous):
    """The generalized gamma distribution."""

    def _argcheck(self, a, c):
        return (a > 0) & (c != 0)

    def _shape_info(self):
        return [_positive("a"), _real("c")]

    def _rvs(self, a, c, size=None, random_state=None):
        return random_state.standard_gamma(a, size=size) ** (1.0 / c)

    def _munp(self, n, a, c):
        return _sc.poch(a, n * 1.0 / c)


@from_core("c", without="_stats")
class genhalflogistic_gen(_OneShape):
    """The generalized half-logistic distribution."""

    _shape = "c"

    def _get_support(self, c):
        return self.a, 1.0 / c


@from_core("beta")
class gennorm_gen(_OneShape):
    """The generalized normal distribution."""

    _shape = "beta"

    def _munp(self, n, beta):
        if n % 2:
            return 0.0
        if n == 0:
            return 1.0
        return _nm.exp(_sc.gammaln((n + 1.0) / beta) - _sc.gammaln(1.0 / beta))

    def _rvs(self, beta, size=None, random_state=None):
        value = _nm.asarray(random_state.gamma(1 / beta, size=size) ** (1 / beta))
        return _nm.where(random_state.random(size=value.shape) < 0.5, -value, value)


@from_core("beta", without="_stats")
class halfgennorm_gen(_OneShape):
    """The upper half of a generalized normal distribution."""

    _shape = "beta"

    def _munp(self, n, beta):
        return _sc.poch(1 / beta, n / beta)


@from_core("c", without="_stats")
class gompertz_gen(_OneShape):
    """The Gompertz (truncated Gumbel) distribution."""

    _shape = "c"


@from_core()
class halfcauchy_gen(_NoShapes):
    """The half-Cauchy distribution."""

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if kwds.pop("superfit", False):
            return super().fit(data, *args, **kwds)
        data, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        lowest = _nm.min(data)
        if floc is not None and lowest < floc:
            raise _continuous.FitDataError("halfcauchy", lower=floc, upper=_nm.inf)
        loc = lowest if floc is None else floc
        if fscale is not None:
            return loc, fscale
        squared = _nm.square(data - loc)

        def excess(scale):
            return 2 * _nm.sum(squared / (scale**2 + squared)) - data.size

        small = _nm.finfo(_nm.float64).tiny ** 0.5
        return loc, _optimize.root_scalar(excess, bracket=(small, _nm.max(data - loc))).root


@from_core(without="_stats")
class halflogistic_gen(_NoShapes):
    """The half-logistic distribution."""

    def _munp(self, n):
        if n < 5:
            return [1, 2 * _nm.log(2), _nm.pi**2 / 3.0, 9 * _ZETA3, 7 * _nm.pi**4 / 15.0][n]
        return 2 * (1 - 2.0 ** (1 - n)) * _sc.gamma(n + 1) * _sc.zeta(n, 1)

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if kwds.pop("superfit", False):
            return super().fit(data, *args, **kwds)
        data, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        lowest = _nm.min(data)
        if floc is not None and lowest < floc:
            raise _continuous.FitDataError("halflogistic", lower=floc, upper=_nm.inf)
        loc = lowest if floc is None else floc
        if fscale is not None:
            return loc, fscale
        # An approximation of the scale, then the fixed point of its likelihood equation.
        n = data.shape[0]
        ordered = _nm.sort(data, axis=0)
        p = _nm.arange(1, n + 1) / (n + 1)
        q = 1 - p
        weight = p - 0.5 * q * (1 + p) * _nm.log((1 + p) / q)
        ordered = ordered - loc
        b = 2 * _nm.sum(weight[1:] * ordered[1:])
        c = 2 * _nm.sum(0.5 * q[1:] * (1 + p[1:]) * ordered[1:] ** 2)
        scale = (b + _nm.sqrt(b**2 + 8 * n * c)) / (4 * n)
        mean = ordered.mean()
        for _ in range(1000):
            new = mean - 2 / n * _nm.sum(ordered * _sc.expit(-ordered / scale))
            done = not abs((scale - new) / scale) > 1e-8
            scale = new
            if done:
                break
        return loc, scale


@from_core()
class hypsecant_gen(_NoShapes):
    """The hyperbolic secant distribution."""


@from_core()
class gibrat_gen(_NoShapes):
    """The Gibrat distribution."""

    _support_mask = rv_continuous._open_support_mask

    def _rvs(self, size=None, random_state=None):
        return _nm.exp(random_state.standard_normal(size))


alpha = alpha_gen(a=0.0, name="alpha")
anglit = anglit_gen(a=-_nm.pi / 4, b=_nm.pi / 4, name="anglit")
arcsine = arcsine_gen(a=0.0, b=1.0, name="arcsine")
betaprime = betaprime_gen(a=0.0, name="betaprime")
bradford = bradford_gen(a=0.0, b=1.0, name="bradford")
burr = burr_gen(a=0.0, name="burr")
burr12 = burr12_gen(a=0.0, name="burr12")
fisk = fisk_gen(a=0.0, name="fisk")
cosine = cosine_gen(a=-_nm.pi, b=_nm.pi, name="cosine")
dgamma = dgamma_gen(name="dgamma")
dpareto_lognorm = dpareto_lognorm_gen(a=0.0, name="dpareto_lognorm")
dweibull = dweibull_gen(name="dweibull")
exponnorm = exponnorm_gen(name="exponnorm")
exponpow = exponpow_gen(a=0.0, name="exponpow")
exponweib = exponweib_gen(a=0.0, name="exponweib")
fatiguelife = fatiguelife_gen(a=0.0, name="fatiguelife")
foldcauchy = foldcauchy_gen(a=0.0, name="foldcauchy")
foldnorm = foldnorm_gen(a=0.0, name="foldnorm")
genlogistic = genlogistic_gen(name="genlogistic")
genpareto = genpareto_gen(a=0.0, name="genpareto")
genexpon = genexpon_gen(a=0.0, name="genexpon")
genextreme = genextreme_gen(name="genextreme")
gengamma = gengamma_gen(a=0.0, name="gengamma")
genhalflogistic = genhalflogistic_gen(a=0.0, name="genhalflogistic")
gennorm = gennorm_gen(name="gennorm")
halfgennorm = halfgennorm_gen(a=0.0, name="halfgennorm")
gompertz = gompertz_gen(a=0.0, name="gompertz")
halfcauchy = halfcauchy_gen(a=0.0, name="halfcauchy")
halflogistic = halflogistic_gen(a=0.0, name="halflogistic")
hypsecant = hypsecant_gen(name="hypsecant")
gibrat = gibrat_gen(a=0.0, name="gibrat")
