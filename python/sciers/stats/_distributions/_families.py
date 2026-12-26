"""The families of random variables that have formulas of their own."""

# ruff: noqa: RUF012
import numers as _nm
from numers import inf

from ... import special
from ._core import call
from ._variable import (
    ContinuousDistribution,
    DiscreteDistribution,
    _apply_where,
    _IntegerInterval,
    _Parameterization,
    _RealInterval,
    _RealParameter,
)


def _binom(method, x, n, p):
    """The method of the binomial distribution of the core."""
    return call("binom", method, x, n, p)


__all__ = ["Binomial", "Logistic", "Normal", "Uniform"]


class Normal(ContinuousDistribution):
    """The normal distribution of mean ``mu`` and standard deviation ``sigma``."""

    _mu_domain = _RealInterval(endpoints=(-inf, inf))
    _sigma_domain = _RealInterval(endpoints=(0, inf))
    _x_support = _RealInterval(endpoints=(-inf, inf))
    _mu_param = _RealParameter("mu", symbol=r"\mu", domain=_mu_domain, typical=(-1, 1))
    _sigma_param = _RealParameter("sigma", symbol=r"\sigma", domain=_sigma_domain, typical=(0.5, 1.5))
    _x_param = _RealParameter("x", domain=_x_support, typical=(-1, 1))
    _parameterizations = [_Parameterization(_mu_param, _sigma_param)]
    _variable = _x_param
    _normalization = 1 / _nm.sqrt(2 * _nm.pi)
    _log_normalization = _nm.log(2 * _nm.pi) / 2

    def __new__(cls, mu=None, sigma=None, **kwargs):
        if mu is None and sigma is None:
            return super().__new__(StandardNormal)
        return super().__new__(cls)

    def __init__(self, *, mu=0.0, sigma=1.0, **kwargs):
        super().__init__(mu=mu, sigma=sigma, **kwargs)

    def _logpdf_formula(self, x, *, mu, sigma, **kwargs):
        return StandardNormal._logpdf_formula(self, (x - mu) / sigma) - _nm.log(sigma)

    def _pdf_formula(self, x, *, mu, sigma, **kwargs):
        return StandardNormal._pdf_formula(self, (x - mu) / sigma) / sigma

    def _logcdf_formula(self, x, *, mu, sigma, **kwargs):
        return StandardNormal._logcdf_formula(self, (x - mu) / sigma)

    def _cdf_formula(self, x, *, mu, sigma, **kwargs):
        return StandardNormal._cdf_formula(self, (x - mu) / sigma)

    def _logccdf_formula(self, x, *, mu, sigma, **kwargs):
        return StandardNormal._logccdf_formula(self, (x - mu) / sigma)

    def _ccdf_formula(self, x, *, mu, sigma, **kwargs):
        return StandardNormal._ccdf_formula(self, (x - mu) / sigma)

    def _icdf_formula(self, x, *, mu, sigma, **kwargs):
        return StandardNormal._icdf_formula(self, x) * sigma + mu

    def _ilogcdf_formula(self, x, *, mu, sigma, **kwargs):
        return StandardNormal._ilogcdf_formula(self, x) * sigma + mu

    def _iccdf_formula(self, x, *, mu, sigma, **kwargs):
        return StandardNormal._iccdf_formula(self, x) * sigma + mu

    def _ilogccdf_formula(self, x, *, mu, sigma, **kwargs):
        return StandardNormal._ilogccdf_formula(self, x) * sigma + mu

    def _entropy_formula(self, *, mu, sigma, **kwargs):
        return StandardNormal._entropy_formula(self) + _nm.log(abs(sigma))

    def _logentropy_formula(self, *, mu, sigma, **kwargs):
        lH0 = StandardNormal._logentropy_formula(self)
        with _nm.errstate(divide="ignore"):
            lls = _nm.log(_nm.log(abs(sigma)) + 0j)
        return special.logsumexp(_nm.broadcast_arrays(lH0, lls), axis=0)

    def _median_formula(self, *, mu, sigma, **kwargs):
        return mu

    def _mode_formula(self, *, mu, sigma, **kwargs):
        return mu

    def _moment_raw_formula(self, order, *, mu, sigma, **kwargs):
        if order == 0:
            return _nm.ones_like(mu)
        elif order == 1:
            return mu
        else:
            return None

    _moment_raw_formula.orders = [0, 1]  # type: ignore[attr-defined]

    def _moment_central_formula(self, order, *, mu, sigma, **kwargs):
        if order == 0:
            return _nm.ones_like(mu)
        elif order % 2:
            return _nm.zeros_like(mu)
        else:
            return sigma**order * special.factorial2(int(order) - 1, exact=True)

    def _lmoment_formula(self, order, *, mu, sigma, **kwargs):
        lscale = sigma / _nm.sqrt(_nm.pi)
        lkurtosis = 30 * _nm.arctan(_nm.sqrt(2)) / _nm.pi - 9
        lmoments = {1: mu, 2: lscale, 3: 0, 4: lkurtosis * lscale}
        return lmoments.get(order, None)

    def _sample_formula(self, full_shape, rng, *, mu, sigma, **kwargs):
        return rng.normal(loc=mu, scale=sigma, size=full_shape)[()]


def _log_diff(log_p, log_q):
    return special.logsumexp([log_p, log_q + _nm.pi * 1j], axis=0)


class StandardNormal(Normal):
    """The normal distribution of mean 0 and standard deviation 1."""

    _x_support = _RealInterval(endpoints=(-inf, inf))
    _x_param = _RealParameter("x", domain=_x_support, typical=(-5, 5))
    _variable = _x_param
    _parameterizations = []
    _normalization = 1 / _nm.sqrt(2 * _nm.pi)
    _log_normalization = _nm.log(2 * _nm.pi) / 2
    mu = _nm.float64(0.0)
    sigma = _nm.float64(1.0)

    def __init__(self, **kwargs):
        ContinuousDistribution.__init__(self, **kwargs)

    def _logpdf_formula(self, x, **kwargs):
        return -(self._log_normalization + x**2 / 2)

    def _pdf_formula(self, x, **kwargs):
        return self._normalization * _nm.exp(-(x**2) / 2)

    def _logcdf_formula(self, x, **kwargs):
        return special.log_ndtr(x)

    def _cdf_formula(self, x, **kwargs):
        return special.ndtr(x)

    def _logccdf_formula(self, x, **kwargs):
        return special.log_ndtr(-x)

    def _ccdf_formula(self, x, **kwargs):
        return special.ndtr(-x)

    def _icdf_formula(self, x, **kwargs):
        return special.ndtri(x)

    def _ilogcdf_formula(self, x, **kwargs):
        return special.ndtri_exp(x)

    def _iccdf_formula(self, x, **kwargs):
        return -special.ndtri(x)

    def _ilogccdf_formula(self, x, **kwargs):
        return -special.ndtri_exp(x)

    def _entropy_formula(self, **kwargs):
        return (1 + _nm.log(2 * _nm.pi)) / 2

    def _logentropy_formula(self, **kwargs):
        return _nm.log1p(_nm.log(2 * _nm.pi)) - _nm.log(2)

    def _median_formula(self, **kwargs):
        return 0

    def _mode_formula(self, **kwargs):
        return 0

    def _moment_raw_formula(self, order, **kwargs):
        raw_moments = {0: 1, 1: 0, 2: 1, 3: 0, 4: 3, 5: 0}
        return raw_moments.get(order, None)

    def _moment_central_formula(self, order, **kwargs):
        return self._moment_raw_formula(order, **kwargs)

    def _moment_standardized_formula(self, order, **kwargs):
        return self._moment_raw_formula(order, **kwargs)

    def _lmoment_formula(self, order, **kwargs):
        return super()._lmoment_formula(order, mu=0.0, sigma=1.0, **kwargs)

    def _sample_formula(self, full_shape, rng, **kwargs):
        return rng.normal(size=full_shape)[()]


class Logistic(ContinuousDistribution):
    """The standard logistic distribution."""

    _x_support = _RealInterval(endpoints=(-inf, inf))
    _variable = _x_param = _RealParameter("x", domain=_x_support, typical=(-9, 9))
    _parameterizations = ()  # type:ignore[assignment]
    _scale = _nm.pi / _nm.sqrt(3)

    def _logpdf_formula(self, x, **kwargs):
        y = -_nm.abs(x)
        return y - 2 * special.log1p(_nm.exp(y))

    def _pdf_formula(self, x, **kwargs):
        return (0.5 / _nm.cosh(x / 2)) ** 2

    def _logcdf_formula(self, x, **kwargs):
        return special.log_expit(x)

    def _cdf_formula(self, x, **kwargs):
        return special.expit(x)

    def _logccdf_formula(self, x, **kwargs):
        return special.log_expit(-x)

    def _ccdf_formula(self, x, **kwargs):
        return special.expit(-x)

    def _icdf_formula(self, x, **kwargs):
        return special.logit(x)

    def _iccdf_formula(self, x, **kwargs):
        return -special.logit(x)

    def _entropy_formula(self, **kwargs):
        return 2.0

    def _logentropy_formula(self, **kwargs):
        return _nm.log(2)

    def _median_formula(self, **kwargs):
        return 0

    def _mode_formula(self, **kwargs):
        return 0

    def _moment_raw_formula(self, order, **kwargs):
        n = int(order)
        if n % 2:
            return 0.0
        return _nm.pi**n * abs((2**n - 2) * float(special.bernoulli(n)[-1]))

    def _moment_central_formula(self, order, **kwargs):
        return self._moment_raw_formula(order, **kwargs)

    def _moment_standardized_formula(self, order, **kwargs):
        return self._moment_raw_formula(order, **kwargs) / self._scale**order

    def _lmoment_formula(self, order, **kwargs):
        lmoments = {1: 0, 2: 1, 3: 0, 4: 1 / 6}
        return lmoments.get(order, None)

    def _sample_formula(self, full_shape, rng, **kwargs):
        return rng.logistic(size=full_shape)[()]


class _LogUniform(ContinuousDistribution):
    _a_domain = _RealInterval(endpoints=(0, inf))
    _b_domain = _RealInterval(endpoints=("a", inf))
    _log_a_domain = _RealInterval(endpoints=(-inf, inf))
    _log_b_domain = _RealInterval(endpoints=("log_a", inf))
    _x_support = _RealInterval(endpoints=("a", "b"), inclusive=(True, True))
    _a_param = _RealParameter("a", domain=_a_domain, typical=(1e-3, 0.9))
    _b_param = _RealParameter("b", domain=_b_domain, typical=(1.1, 1e3))
    _log_a_param = _RealParameter("log_a", symbol=r"\log(a)", domain=_log_a_domain, typical=(-3, -0.1))
    _log_b_param = _RealParameter("log_b", symbol=r"\log(b)", domain=_log_b_domain, typical=(0.1, 3))
    _x_param = _RealParameter("x", domain=_x_support, typical=("a", "b"))
    _b_domain.define_parameters(_a_param)
    _log_b_domain.define_parameters(_log_a_param)
    _x_support.define_parameters(_a_param, _b_param)
    _parameterizations = [_Parameterization(_log_a_param, _log_b_param), _Parameterization(_a_param, _b_param)]
    _variable = _x_param

    def __init__(self, *, a=None, b=None, log_a=None, log_b=None, **kwargs):
        super().__init__(a=a, b=b, log_a=log_a, log_b=log_b, **kwargs)

    def _process_parameters(self, a=None, b=None, log_a=None, log_b=None, **kwargs):
        a = _nm.exp(log_a) if a is None else a
        b = _nm.exp(log_b) if b is None else b
        log_a = _nm.log(a) if log_a is None else log_a
        log_b = _nm.log(b) if log_b is None else log_b
        kwargs.update({"a": a, "b": b, "log_a": log_a, "log_b": log_b})
        return kwargs

    def _pdf_formula(self, x, *, log_a, log_b, **kwargs):
        return ((log_b - log_a) * x) ** -1

    def _moment_raw_formula(self, order, log_a, log_b, **kwargs):
        if order == 0:
            return self._one
        t1 = self._one / (log_b - log_a) / order
        t2 = _nm.real(_nm.exp(_log_diff(order * log_b, order * log_a)))
        return t1 * t2


class Uniform(ContinuousDistribution):
    """The uniform distribution from ``a`` to ``b``."""

    _a_domain = _RealInterval(endpoints=(-inf, inf))
    _b_domain = _RealInterval(endpoints=("a", inf))
    _x_support = _RealInterval(endpoints=("a", "b"), inclusive=(True, True))
    _a_param = _RealParameter("a", domain=_a_domain, typical=(1e-3, 0.9))
    _b_param = _RealParameter("b", domain=_b_domain, typical=(1.1, 1e3))
    _x_param = _RealParameter("x", domain=_x_support, typical=("a", "b"))
    _b_domain.define_parameters(_a_param)
    _x_support.define_parameters(_a_param, _b_param)
    _parameterizations = [_Parameterization(_a_param, _b_param)]
    _variable = _x_param

    def __init__(self, *, a=None, b=None, **kwargs):
        super().__init__(a=a, b=b, **kwargs)

    def _process_parameters(self, a=None, b=None, ab=None, **kwargs):
        ab = b - a
        kwargs.update({"a": a, "b": b, "ab": ab})
        return kwargs

    def _logpdf_formula(self, x, *, ab, **kwargs):
        return _nm.where(_nm.isnan(x), _nm.nan, -_nm.log(ab))

    def _pdf_formula(self, x, *, ab, **kwargs):
        return _nm.where(_nm.isnan(x), _nm.nan, 1 / ab)

    def _logcdf_formula(self, x, *, a, ab, **kwargs):
        with _nm.errstate(divide="ignore"):
            return _nm.log(x - a) - _nm.log(ab)

    def _cdf_formula(self, x, *, a, ab, **kwargs):
        return (x - a) / ab

    def _logccdf_formula(self, x, *, b, ab, **kwargs):
        with _nm.errstate(divide="ignore"):
            return _nm.log(b - x) - _nm.log(ab)

    def _ccdf_formula(self, x, *, b, ab, **kwargs):
        return (b - x) / ab

    def _icdf_formula(self, p, *, a, ab, **kwargs):
        return a + ab * p

    def _iccdf_formula(self, p, *, b, ab, **kwargs):
        return b - ab * p

    def _entropy_formula(self, *, ab, **kwargs):
        return _nm.log(ab)

    def _mode_formula(self, *, a, b, ab, **kwargs):
        return a + 0.5 * ab

    def _median_formula(self, *, a, b, ab, **kwargs):
        return a + 0.5 * ab

    def _moment_raw_formula(self, order, a, b, ab, **kwargs):
        np1 = order + 1
        return (b**np1 - a**np1) / (np1 * ab)

    def _moment_central_formula(self, order, ab, **kwargs):
        return ab**2 / 12 if order == 2 else None

    _moment_central_formula.orders = [2]  # type: ignore[attr-defined]

    def _lmoment_formula(self, order, *, a, b, ab, **kwargs):
        lmoments = {1: 0.5 * (a + b), 2: ab / 6}
        return lmoments.get(order, _nm.zeros_like(ab))

    def _sample_formula(self, full_shape, rng, a, b, ab, **kwargs):
        try:
            return rng.uniform(a, b, size=full_shape)[()]
        except OverflowError:  # happens when there are NaNs
            return rng.uniform(0, 1, size=full_shape) * ab + a


class _Gamma(ContinuousDistribution):
    _a_domain = _RealInterval(endpoints=(0, inf))
    _x_support = _RealInterval(endpoints=(0, inf), inclusive=(False, False))
    _a_param = _RealParameter("a", domain=_a_domain, typical=(0.1, 10))
    _x_param = _RealParameter("x", domain=_x_support, typical=(0.1, 10))
    _parameterizations = [_Parameterization(_a_param)]
    _variable = _x_param

    def _pdf_formula(self, x, *, a, **kwargs):
        return x ** (a - 1) * _nm.exp(-x) / special.gamma(a)


class Binomial(DiscreteDistribution):
    """The number of successes in ``n`` trials, each of probability ``p``."""

    _n_domain = _IntegerInterval(endpoints=(0, inf), inclusive=(False, False))
    _p_domain = _RealInterval(endpoints=(0, 1), inclusive=(False, False))
    _x_support = _IntegerInterval(endpoints=(0, "n"), inclusive=(True, True))
    _n_param = _RealParameter("n", domain=_n_domain, typical=(10, 20))
    _p_param = _RealParameter("p", domain=_p_domain, typical=(0.25, 0.75))
    _x_param = _RealParameter("x", domain=_x_support, typical=(0, 10))
    _parameterizations = [_Parameterization(_n_param, _p_param)]
    _variable = _x_param

    def __init__(self, *, n, p, **kwargs):
        super().__init__(n=n, p=p, **kwargs)

    def _pmf_formula(self, x, *, n, p, **kwargs):
        return _binom("pmf", x, n, p)

    def _logpmf_formula(self, x, *, n, p, **kwargs):
        combiln = special.gammaln(n + 1) - (special.gammaln(x + 1) + special.gammaln(n - x + 1))
        return combiln + special.xlogy(x, p) + special.xlog1py(n - x, -p)

    def _cdf_formula(self, x, *, n, p, **kwargs):
        return _binom("cdf", x, n, p)

    def _logcdf_formula(self, x, *, n, p, **kwargs):
        median = self._icdf_formula(0.5, n=n, p=p)
        return _apply_where(
            x < median,
            (x, n, p),
            lambda *args: _nm.log(_binom("cdf", *args)),
            lambda *args: _nm.log1p(-_binom("sf", *args)),
        )

    def _ccdf_formula(self, x, *, n, p, **kwargs):
        return _binom("sf", x, n, p)

    def _logccdf_formula(self, x, *, n, p, **kwargs):
        median = self._icdf_formula(0.5, n=n, p=p)
        return _apply_where(
            x < median,
            (x, n, p),
            lambda *args: _nm.log1p(-_binom("cdf", *args)),
            lambda *args: _nm.log(_binom("sf", *args)),
        )

    def _icdf_formula(self, x, *, n, p, **kwargs):
        return _binom("ppf", x, n, p)

    def _iccdf_formula(self, x, *, n, p, **kwargs):
        return _binom("isf", x, n, p)

    def _mode_formula(self, *, n, p, **kwargs):
        mode = _nm.floor((n + 1) * p)
        mode = _nm.where(p == 1, mode - 1, mode)
        return mode[()]

    def _moment_raw_formula(self, order, *, n, p, **kwargs):
        if order == 1:
            return n * p
        if order == 2:
            return n * p * (1 - p + n * p)
        return None

    _moment_raw_formula.orders = [1, 2]  # type: ignore[attr-defined]

    def _moment_central_formula(self, order, *, n, p, **kwargs):
        if order == 1:
            return _nm.zeros_like(n)
        if order == 2:
            return n * p * (1 - p)
        if order == 3:
            return n * p * (1 - p) * (1 - 2 * p)
        if order == 4:
            return n * p * (1 - p) * (1 + (3 * n - 6) * p * (1 - p))
        return None

    _moment_central_formula.orders = [1, 2, 3, 4]  # type: ignore[attr-defined]
