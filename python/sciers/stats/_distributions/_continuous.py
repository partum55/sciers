"""The continuous distributions. Their functions are in the Rust core; here are their parameters, their samplers and
their own ways to fit, which follow ``_continuous_distns.py`` of SciPy (see THIRD_PARTY.md).
"""

import math as _math
import warnings as _warnings

import numers as _nm

from ... import optimize as _optimize
from ... import special as _sc
from ._core import call, from_core
from ._infrastructure import FitError, _get_fixed_fit_value, _kurtosis, _ShapeInfo, _skew, rv_continuous

__all__ = ["beta", "cauchy", "chi", "chi2", "erlang", "expon", "f", "gamma", "gumbel_l", "gumbel_r", "halfnorm",
           "invgamma", "laplace", "logistic", "lognorm", "norm", "pareto", "rayleigh", "rv_histogram", "t",
           "truncnorm", "uniform", "weibull_max", "weibull_min"]


def _positive(name):
    return _ShapeInfo(name, False, (0, _nm.inf), (False, False))


class FitDataError(ValueError):
    """Data outside of what the distribution allows."""

    def __init__(self, distr, lower, upper):
        self.args = ((f"Invalid values in `data`.  Maximum likelihood estimation with {distr!r} requires that "
                      f"{lower!r} < (x - loc)/scale  < {upper!r} for each x in `data`."),)


class FitSolverError(FitError):
    """A fit whose equations could not be solved."""

    def __init__(self, mesg):
        emsg = "Solver for the MLE equations failed to converge: "
        self.args = (emsg + mesg.replace("\n", ""),)


def _remove_optimizer_parameters(kwds):
    for key in ("loc", "scale", "optimizer", "method"):
        kwds.pop(key, None)
    if kwds:
        raise TypeError(f"Unknown arguments: {kwds}.")


def _uncensored(data):
    """The array of the data for a fit by formulas, which censored data do not have."""
    if hasattr(data, "num_censored"):
        if data.num_censored() != 0:
            raise NotImplementedError("fit of censored data is not implemented here")
        data = data._uncensored
    data = _nm.asarray(data)
    if not _nm.isfinite(data).all():
        raise ValueError("The data contains non-finite values.")
    return data


def _call_super_mom(fit):
    """For the ``fit`` of a distribution with explicit formulas: the method of moments is that of every distribution."""
    def wrapper(self, data, *args, **kwds):
        censored = hasattr(data, "num_censored")
        if kwds.get("method", "mle").lower() == "mm" or censored and data.num_censored() != 0:
            return super(type(self), self).fit(data, *args, **kwds)
        if censored:
            data = data._uncensored
        return fit(self, data, *args, **kwds)

    wrapper.__name__, wrapper.__doc__ = "fit", rv_continuous.fit.__doc__
    return wrapper


def _check_fit_input_parameters(dist, data, args, kwds):
    """The data, the fixed shapes, the fixed location and the fixed scale."""
    data = _uncensored(data)
    floc = kwds.get("floc")
    fscale = kwds.get("fscale")
    shapes = dist.shapes.replace(",", " ").split() if dist.shapes else []
    fshape_keys, fshapes = [], []
    for j, s in enumerate(shapes):
        key = "f" + str(j)
        val = _get_fixed_fit_value(kwds, [key, "f" + s, "fix_" + s])
        fshape_keys.append(key)
        fshapes.append(val)
        if val is not None:
            kwds[key] = val
    unknown = set(kwds).difference({"loc", "scale", "optimizer", "method", "floc", "fscale", *fshape_keys})
    if unknown:
        raise TypeError(f"Unknown keyword arguments: {unknown}.")
    if len(args) > len(shapes):
        raise TypeError("Too many positional arguments.")
    if all(v is not None for v in (floc, fscale, *fshapes)):
        raise RuntimeError("All parameters fixed. There is nothing to optimize.")
    return (data, *fshapes, floc, fscale)


def _refuse_all_fixed(*fixed):
    if all(v is not None for v in fixed):
        raise ValueError("All parameters fixed. There is nothing to optimize.")


@from_core()
class norm_gen(rv_continuous):
    """The normal distribution, of mean ``loc`` and deviation ``scale``."""

    def _shape_info(self):
        return []

    def _rvs(self, size=None, random_state=None):
        return random_state.standard_normal(size)

    def _munp(self, n):
        # The product of the odd numbers below n, which overflows long before the last term here.
        return _math.prod(range(1, int(min(n, 1000)), 2), start=1.0) if n % 2 == 0 else 0.0

    @_call_super_mom
    def fit(self, data, **kwds):
        floc = kwds.pop("floc", None)
        fscale = kwds.pop("fscale", None)
        _remove_optimizer_parameters(kwds)
        _refuse_all_fixed(floc, fscale)
        data = _uncensored(data)
        loc = data.mean() if floc is None else floc
        scale = _nm.sqrt(((data - loc)**2).mean()) if fscale is None else fscale
        return loc, scale


norm = norm_gen(name="norm")


@from_core()
class expon_gen(rv_continuous):
    """The exponential distribution, of mean ``scale`` above ``loc``."""

    def _shape_info(self):
        return []

    def _rvs(self, size=None, random_state=None):
        return random_state.standard_exponential(size)

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if args:
            raise TypeError("Too many arguments.")
        floc = kwds.pop("floc", None)
        fscale = kwds.pop("fscale", None)
        _remove_optimizer_parameters(kwds)
        _refuse_all_fixed(floc, fscale)
        data = _uncensored(data)
        least = data.min()
        if floc is None:
            loc = least
        else:
            loc = floc
            if least < loc:
                raise FitDataError("expon", lower=floc, upper=_nm.inf)
        scale = data.mean() - loc if fscale is None else fscale
        return float(loc), float(scale)


expon = expon_gen(a=0.0, name="expon")


class _FitUniformFixedScaleDataError(FitDataError):
    def __init__(self, ptp, fscale):
        self.args = (("Invalid values in `data`.  Maximum likelihood estimation with the uniform distribution and "
                      f"fixed scale requires that np.ptp(data) <= fscale, but np.ptp(data) = {ptp} and "
                      f"fscale = {fscale}."),)


@from_core()
class uniform_gen(rv_continuous):
    """The uniform distribution from ``loc`` to ``loc + scale``."""

    def _shape_info(self):
        return []

    def _rvs(self, size=None, random_state=None):
        return random_state.uniform(0.0, 1.0, size)

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if args:
            raise TypeError("Too many arguments.")
        floc = kwds.pop("floc", None)
        fscale = kwds.pop("fscale", None)
        _remove_optimizer_parameters(kwds)
        _refuse_all_fixed(floc, fscale)
        data = _uncensored(data)
        if fscale is None:
            if floc is None:
                loc = data.min()
                scale = _nm.ptp(data)
            else:
                loc = floc
                scale = data.max() - loc
                if data.min() < loc:
                    raise FitDataError("uniform", lower=loc, upper=loc + scale)
        else:
            ptp = _nm.ptp(data)
            if ptp > fscale:
                raise _FitUniformFixedScaleDataError(ptp=ptp, fscale=fscale)
            loc = data.min() - 0.5*(fscale - ptp)
            scale = fscale
        return float(loc), float(scale)


uniform = uniform_gen(a=0.0, b=1.0, name="uniform")


def _beta_mle_a(a, b, n, s1):
    return s1 - n * (-_sc.psi(a + b) + _sc.psi(a))


def _beta_mle_ab(theta, n, s1, s2):
    a, b = theta
    psiab = _sc.psi(a + b)
    return [s1 - n * (-psiab + _sc.psi(a)), s2 - n * (-psiab + _sc.psi(b))]


@from_core("a b")
class beta_gen(rv_continuous):
    """The beta distribution."""

    def _shape_info(self):
        return [_positive("a"), _positive("b")]

    def _rvs(self, a, b, size=None, random_state=None):
        return random_state.beta(a, b, size)

    def _fitstart(self, data):
        g1 = _skew(data)
        g2 = _kurtosis(data)

        def func(x):
            a, b = x
            sk = 2*(b-a)*_nm.sqrt(a + b + 1) / (a + b + 2) / _nm.sqrt(a*b)
            ku = a**3 - a**2*(2*b-1) + b**2*(b+1) - 2*a*b*(b+2)
            ku /= a*b*(a+b+2)*(a+b+3)
            return [sk - g1, ku * 6 - g2]

        a, b = _optimize.fsolve(func, (1.0, 1.0))
        return super()._fitstart(data, args=(a, b))

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        floc = kwds.get("floc")
        fscale = kwds.get("fscale")
        if floc is None or fscale is None:
            return super().fit(data, *args, **kwds)
        kwds.pop("floc", None)
        kwds.pop("fscale", None)
        f0 = _get_fixed_fit_value(kwds, ["f0", "fa", "fix_a"])
        f1 = _get_fixed_fit_value(kwds, ["f1", "fb", "fix_b"])
        _remove_optimizer_parameters(kwds)
        _refuse_all_fixed(f0, f1)
        data = (_nm.ravel(_uncensored(data)) - floc) / fscale
        if _nm.any(data <= 0) or _nm.any(data >= 1):
            raise FitDataError("beta", lower=floc, upper=floc + fscale)
        xbar = data.mean()
        if f0 is not None or f1 is not None:
            # One of the two is fixed; the other solves one equation.
            if f0 is not None:
                b = f0
                data = 1 - data
                xbar = 1 - xbar
            else:
                b = f1
            a = b * xbar / (1 - xbar)
            theta, _, ier, mesg = _optimize.fsolve(_beta_mle_a, a, args=(b, len(data), _nm.log(data).sum()),
                                                   full_output=True)
            if ier != 1:
                raise FitSolverError(mesg=mesg)
            a = theta[0]
            if f0 is not None:
                a, b = b, a
        else:
            s1 = _nm.log(data).sum()
            s2 = _sc.log1p(-data).sum()
            fac = xbar * (1 - xbar) / data.var(ddof=0) - 1
            theta, _, ier, mesg = _optimize.fsolve(_beta_mle_ab, [xbar * fac, (1 - xbar) * fac],
                                                   args=(len(data), s1, s2), full_output=True)
            if ier != 1:
                raise FitSolverError(mesg=mesg)
            a, b = theta
        return a, b, floc, fscale


beta = beta_gen(a=0.0, b=1.0, name="beta")


@from_core()
class cauchy_gen(rv_continuous):
    """The Cauchy distribution."""

    def _shape_info(self):
        return []

    def _fitstart(self, data, args=None):
        p25, p50, p75 = _nm.percentile(data, [25, 50, 75])
        return p50, (p75 - p25)/2


cauchy = cauchy_gen(name="cauchy")


@from_core("df")
class chi2_gen(rv_continuous):
    """The chi-square distribution of ``df`` degrees of freedom."""

    def _shape_info(self):
        return [_positive("df")]

    def _rvs(self, df, size=None, random_state=None):
        return random_state.chisquare(df, size)


chi2 = chi2_gen(a=0.0, name="chi2")


@from_core("df")
class chi_gen(rv_continuous):
    """The chi distribution of ``df`` degrees of freedom."""

    def _shape_info(self):
        return [_positive("df")]

    def _rvs(self, df, size=None, random_state=None):
        return _nm.sqrt(chi2.rvs(df, size=size, random_state=random_state))


chi = chi_gen(a=0.0, name="chi")


@from_core("dfn dfd")
class f_gen(rv_continuous):
    """The F distribution of ``dfn`` and ``dfd`` degrees of freedom."""

    def _shape_info(self):
        return [_positive("dfn"), _positive("dfd")]

    def _rvs(self, dfn, dfd, size=None, random_state=None):
        return random_state.f(dfn, dfd, size)


f = f_gen(a=0.0, name="f")


@from_core("df")
class t_gen(rv_continuous):
    """Student's t distribution of ``df`` degrees of freedom."""

    def _shape_info(self):
        return [_positive("df")]

    def _rvs(self, df, size=None, random_state=None):
        return random_state.standard_t(df, size=size)


t = t_gen(name="t")


def _digammainv(y):
    """The ``x`` with ``digamma(x) = y``."""
    def func(x):
        return _sc.digamma(x) - y

    if y > -0.125:
        x0 = _nm.exp(y) + 0.5
        if y < 10:
            return _optimize.newton(func, x0, tol=1e-10)
    elif y > -3:
        x0 = _nm.exp(y/2.332) + 0.08661
    else:
        x0 = 1.0 / (-y - _nm.euler_gamma)
    value, _, ier, _ = _optimize.fsolve(func, x0, xtol=1e-11, full_output=True)
    if ier != 1:
        raise RuntimeError(f"_digammainv: fsolve failed, y = {y!r}")
    return value[0]


@from_core("a")
class gamma_gen(rv_continuous):
    """The gamma distribution of shape ``a``."""

    def _shape_info(self):
        return [_positive("a")]

    def _rvs(self, a, size=None, random_state=None):
        return random_state.standard_gamma(a, size)

    def _munp(self, n, a):
        return _sc.poch(a, n)

    def _fitstart(self, data):
        sk = _skew(data)
        return super()._fitstart(data, args=(4 / (1e-8 + sk**2),))

    def fit(self, data, *args, **kwds):
        floc = kwds.get("floc")
        method = kwds.get("method", "mle")
        if hasattr(data, "num_censored") or floc is None and method.lower() != "mm":
            return super().fit(data, *args, **kwds)
        kwds.pop("floc", None)
        f0 = _get_fixed_fit_value(kwds, ["f0", "fa", "fix_a"])
        fscale = kwds.pop("fscale", None)
        _remove_optimizer_parameters(kwds)
        _refuse_all_fixed(f0, floc, fscale)
        data = _uncensored(data)
        if method.lower() == "mm":
            m1 = _nm.mean(data)
            m2 = _nm.var(data)
            m3 = _nm.mean((data - m1) ** 3)
            a, loc, scale = f0, floc, fscale
            if a is None and loc is None and scale is None:
                scale = m3 / (2 * m2)
            if loc is None and scale is None:
                scale = _nm.sqrt(m2 / a)
            if a is None and scale is None:
                scale = m2 / (m1 - loc)
            if a is None and loc is None:
                a = m2 / (scale ** 2)
            if a is None:
                a = (m1 - loc) / scale
            if loc is None:
                loc = m1 - a * scale
            if scale is None:
                scale = (m1 - loc) / a
            return a, loc, scale
        if _nm.any(data <= floc):
            raise FitDataError("gamma", lower=floc, upper=_nm.inf)
        if floc != 0:
            data = data - floc
        xbar = data.mean()
        if fscale is None:
            if f0 is not None:
                a = f0
            else:
                s = _nm.log(xbar) - _nm.log(data).mean()
                aest = (3 - s + _nm.sqrt((s-3)**2 + 24*s)) / (12*s)
                a = _optimize.brentq(lambda a: _nm.log(a) - _sc.digamma(a) - s, aest*(1-0.4), aest*(1+0.4), disp=0)
            scale = xbar / a
        else:
            a = _digammainv(_nm.log(data).mean() - _nm.log(fscale))
            scale = fscale
        return a, floc, scale


gamma = gamma_gen(a=0.0, name="gamma")


class erlang_gen(gamma_gen):
    """The Erlang distribution: the gamma distribution of a whole shape ``a``."""

    def _argcheck(self, a):
        if not _nm.all(_nm.floor(a) == a):
            _warnings.warn(f"The shape parameter of the erlang distribution has been given a non-integer value {a!r}.",
                           RuntimeWarning, stacklevel=3)
        return a > 0

    def _shape_info(self):
        return [_ShapeInfo("a", True, (1, _nm.inf), (True, False))]

    def _fitstart(self, data):
        a = int(4.0 / (1e-8 + _skew(data)**2))
        return super(gamma_gen, self)._fitstart(data, args=(a,))

    def fit(self, data, *args, **kwds):
        """As ``rv_continuous.fit``; the shape is whole only if fixed with ``f0``."""
        return super().fit(data, *args, **kwds)


erlang = erlang_gen(a=0.0, name="erlang")


@from_core("a")
class invgamma_gen(rv_continuous):
    """The distribution of the reciprocal of a gamma variable of shape ``a``."""

    _support_mask = rv_continuous._open_support_mask

    def _shape_info(self):
        return [_positive("a")]


invgamma = invgamma_gen(a=0.0, name="invgamma")


@from_core("s")
class lognorm_gen(rv_continuous):
    """The distribution of a variable whose logarithm is normal, of deviation ``s``."""

    _support_mask = rv_continuous._open_support_mask

    def _shape_info(self):
        return [_positive("s")]

    def _rvs(self, s, size=None, random_state=None):
        return _nm.exp(s * random_state.standard_normal(size))

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if kwds.pop("superfit", False):
            return super().fit(data, *args, **kwds)
        data, fshape, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        data_min = _nm.min(data)

        def get_shape_scale(loc):
            lndata = _nm.log(data - loc) if fshape is None or fscale is None else None
            scale = fscale or _nm.exp(lndata.mean())
            shape = fshape or _nm.sqrt(_nm.mean((lndata - _nm.log(scale))**2))
            return shape, scale

        def slope(loc):
            shape, scale = get_shape_scale(loc)
            shifted = data - loc
            return _nm.sum((1 + _nm.log(shifted/scale)/shape**2)/shifted)

        def likelihood(loc):
            shape, scale = get_shape_scale(loc)
            return -self.nnlf((shape, loc, scale), data)

        if floc is None:
            # The root of the slope in the location, below the least of the data. Each search ends, since its end
            # doubles its distance until it is infinite.
            spacing = _nm.spacing(data_min)
            rbrack = data_min - spacing
            slope_right = slope(rbrack)
            likelihood_right = likelihood(rbrack)
            delta = 2 * spacing
            while slope_right >= -1e-6:
                rbrack = data_min - delta
                slope_right = slope(rbrack)
                delta *= 2
            if not (_nm.isfinite(rbrack) and _nm.isfinite(slope_right)):
                return super().fit(data, *args, **kwds)
            lbrack = _nm.minimum(_nm.nextafter(rbrack, -_nm.inf), rbrack - 1)
            slope_left = slope(lbrack)
            delta = 2 * (rbrack - lbrack)
            while (_nm.isfinite(lbrack) and _nm.isfinite(slope_left)
                   and _nm.sign(slope_left) == _nm.sign(slope_right)):
                lbrack = rbrack - delta
                slope_left = slope(lbrack)
                delta *= 2
            if not (_nm.isfinite(lbrack) and _nm.isfinite(slope_left)):
                return super().fit(data, *args, **kwds)
            res = _optimize.root_scalar(slope, bracket=(lbrack, rbrack))
            if not res.converged:
                return super().fit(data, *args, **kwds)
            loc = res.root if likelihood(res.root) > likelihood_right else data_min - spacing
        else:
            if floc >= data_min:
                raise FitDataError("lognorm", lower=0.0, upper=_nm.inf)
            loc = floc
        shape, scale = get_shape_scale(loc)
        if not (self._argcheck(shape) and scale > 0):
            return super().fit(data, *args, **kwds)
        return shape, loc, scale


lognorm = lognorm_gen(a=0.0, name="lognorm")


@from_core("a b")
class truncnorm_gen(rv_continuous):
    """The normal distribution cut to ``[a, b]`` in its standard form."""

    def _argcheck(self, a, b):
        return a < b

    def _shape_info(self):
        return [_ShapeInfo("a", False, (-_nm.inf, _nm.inf), (True, False)),
                _ShapeInfo("b", False, (-_nm.inf, _nm.inf), (False, True))]

    def _fitstart(self, data):
        return super()._fitstart(data, args=(_nm.min(data), _nm.max(data)))

    def _get_support(self, a, b):
        return a, b

    def _munp(self, n, a, b):
        return call("truncnorm", "moment", n, a, b)


truncnorm = truncnorm_gen(name="truncnorm", momtype=1)


@from_core()
class halfnorm_gen(rv_continuous):
    """The normal distribution folded at its mean."""

    def _shape_info(self):
        return []

    def _rvs(self, size=None, random_state=None):
        return abs(random_state.standard_normal(size=size))

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if kwds.pop("superfit", False):
            return super().fit(data, *args, **kwds)
        data, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        data_min = _nm.min(data)
        if floc is not None and data_min < floc:
            raise FitDataError("halfnorm", lower=floc, upper=_nm.inf)
        loc = data_min if floc is None else floc
        scale = _nm.mean((data - loc)**2)**0.5 if fscale is None else fscale
        return loc, scale


halfnorm = halfnorm_gen(a=0.0, name="halfnorm")


@from_core()
class laplace_gen(rv_continuous):
    """The Laplace distribution."""

    def _shape_info(self):
        return []

    def _rvs(self, size=None, random_state=None):
        return random_state.laplace(0, 1, size=size)

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        data, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        if floc is None:
            floc = _nm.median(data)
        if fscale is None:
            fscale = _nm.sum(_nm.abs(data - floc)) / len(data)
        return floc, fscale


laplace = laplace_gen(name="laplace")


@from_core()
class logistic_gen(rv_continuous):
    """The logistic distribution."""

    def _shape_info(self):
        return []

    def _rvs(self, size=None, random_state=None):
        return random_state.logistic(size=size)

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if kwds.pop("superfit", False):
            return super().fit(data, *args, **kwds)
        data, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        n = len(data)
        loc, scale = self._fitstart(data)
        loc, scale = kwds.get("loc", loc), kwds.get("scale", scale)

        def dl_dloc(loc, scale=fscale):
            return _nm.sum(_sc.expit((data - loc) / scale)) - n/2

        def dl_dscale(scale, loc=floc):
            c = (data - loc) / scale
            return _nm.sum(c*_nm.tanh(c/2)) - n

        def func(params):
            loc, scale = params
            return dl_dloc(loc, scale), dl_dscale(scale, loc)

        if fscale is not None and floc is None:
            res = _optimize.root(dl_dloc, (loc,))
            loc, scale = res.x[0], fscale
        elif floc is not None and fscale is None:
            res = _optimize.root(dl_dscale, (scale,))
            scale, loc = res.x[0], floc
        else:
            res = _optimize.root(func, (loc, scale))
            loc, scale = res.x
        return (loc, abs(scale)) if res.success else super().fit(data, *args, **kwds)


logistic = logistic_gen(name="logistic")


def _weibull_skew(c):
    gamma1, gamma2, gamma3 = (_sc.gamma(1 + k/c) for k in (1, 2, 3))
    return (2 * gamma1**3 - 3*gamma1*gamma2 + gamma3) / (gamma2 - gamma1**2)**(3/2)


@from_core("c")
class weibull_min_gen(rv_continuous):
    """Weibull's distribution of minima."""

    def _shape_info(self):
        return [_positive("c")]

    def _munp(self, n, c):
        return _sc.gamma(1.0 + n*1.0/c)

    def fit(self, data, *args, **kwds):
        """As ``rv_continuous.fit``. With ``method="mm"`` fixed parameters are kept and the others match the moments
        that they can.
        """
        if hasattr(data, "num_censored"):
            if data.num_censored() != 0:
                return super().fit(data, *args, **kwds)
            data = data._uncensored
        if kwds.pop("superfit", False):
            return super().fit(data, *args, **kwds)
        data, fc, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        method = kwds.get("method", "mle").lower()
        s = _skew(data)
        max_c = 1e4
        if s < _weibull_skew(max_c) and method != "mm" and fc is None and not args:
            return super().fit(data, *args, **kwds)
        if method == "mm":
            c, loc, scale = None, None, None
        else:
            c = args[0] if args else None
            loc = kwds.pop("loc", None)
            scale = kwds.pop("scale", None)
        if fc is None and c is None:
            c = _optimize.root_scalar(lambda c: _weibull_skew(c) - s, bracket=[0.02, max_c], method="bisect").root
        elif fc is not None:
            c = fc
        if fscale is None and scale is None:
            scale = _nm.sqrt(_nm.var(data) / (_sc.gamma(1 + 2/c) - _sc.gamma(1 + 1/c)**2))
        elif fscale is not None:
            scale = fscale
        if floc is None and loc is None:
            loc = _nm.mean(data) - scale*_sc.gamma(1 + 1/c)
        elif floc is not None:
            loc = floc
        if method == "mm":
            return c, loc, scale
        return super().fit(data, c, loc=loc, scale=scale, **kwds)


weibull_min = weibull_min_gen(a=0.0, name="weibull_min")


@from_core("c")
class weibull_max_gen(rv_continuous):
    """Weibull's distribution of maxima."""

    def _shape_info(self):
        return [_positive("c")]

    def _munp(self, n, c):
        value = _sc.gamma(1.0 + n*1.0/c)
        return -value if int(n) % 2 else value


weibull_max = weibull_max_gen(b=0.0, name="weibull_max")


@from_core("b")
class pareto_gen(rv_continuous):
    """Pareto's distribution."""

    def _shape_info(self):
        return [_positive("b")]

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        data, fshape, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        if floc is not None and _nm.min(data) - floc < (fscale or 0):
            raise FitDataError("pareto", lower=1, upper=_nm.inf)
        ndata = data.shape[0]

        def get_shape(scale, location):
            return ndata / _nm.sum(_nm.log((data - location) / scale))

        if floc is None and fscale is None:
            def fun_to_solve(scale):
                location = _nm.min(data) - scale
                shape = fshape or get_shape(scale, location)
                return (shape + 1) * _nm.sum(1 / (data - location)) - ndata * shape / scale

            def interval_contains_root(lbrack, rbrack):
                return _nm.sign(fun_to_solve(lbrack)) != _nm.sign(fun_to_solve(rbrack))

            brack_start = float(kwds.get("scale", 1))
            lbrack, rbrack = brack_start / 2, brack_start * 2
            while not interval_contains_root(lbrack, rbrack) and (lbrack > 0 or rbrack < _nm.inf):
                lbrack /= 2
                rbrack *= 2
            res = _optimize.root_scalar(fun_to_solve, bracket=[lbrack, rbrack])
            if not res.converged:
                return super().fit(data, **kwds)
            scale = res.root
            loc = _nm.min(data) - scale
            shape = fshape or get_shape(scale, loc)
            if not scale + loc < _nm.min(data):
                scale = _nm.nextafter(_nm.min(data) - loc, 0)
            return shape, loc, scale
        loc = _nm.min(data) - fscale if floc is None else floc
        scale = fscale or _nm.min(data) - loc
        shape = fshape or get_shape(scale, loc)
        return shape, loc, scale


pareto = pareto_gen(a=1.0, name="pareto")


def _left_bracket(fun, rbrack):
    """A point below ``rbrack`` where ``fun`` has the other sign."""
    diff = 1
    lbrack = rbrack - 1
    while _nm.sign(fun(lbrack)) == _nm.sign(fun(rbrack)):
        diff *= 2
        lbrack = rbrack - diff
        if _nm.isinf(lbrack):
            raise FitSolverError("The solver could not find a bracket containing a root to an MLE first order "
                                 "condition.")
    return lbrack


@from_core()
class rayleigh_gen(rv_continuous):
    """Rayleigh's distribution."""

    _support_mask = rv_continuous._open_support_mask

    def _shape_info(self):
        return []

    def _rvs(self, size=None, random_state=None):
        return chi.rvs(2, size=size, random_state=random_state)

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if kwds.pop("superfit", False):
            return super().fit(data, *args, **kwds)
        data, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)

        def scale_mle(loc):
            return (_nm.sum((data - loc) ** 2) / (2 * len(data))) ** 0.5

        def loc_mle(loc):
            xm = data - loc
            return xm.sum() - (xm**2).sum()/(2*len(data))*(1/xm).sum()

        def loc_mle_scale_fixed(loc):
            xm = data - loc
            return xm.sum() - fscale**2 * (1/xm).sum()

        if floc is not None:
            if _nm.any(data - floc <= 0):
                raise FitDataError("rayleigh", lower=1, upper=_nm.inf)
            return floc, scale_mle(floc)
        loc0 = kwds.get("loc")
        if loc0 is None:
            loc0 = self._fitstart(data)[0]
        fun = loc_mle if fscale is None else loc_mle_scale_fixed
        rbrack = _nm.nextafter(_nm.min(data), -_nm.inf)
        res = _optimize.root_scalar(fun, bracket=(_left_bracket(fun, rbrack), rbrack))
        if not res.converged:
            raise FitSolverError(res.flag)
        return res.root, fscale or scale_mle(res.root)


rayleigh = rayleigh_gen(a=0.0, name="rayleigh")


@from_core()
class gumbel_r_gen(rv_continuous):
    """Gumbel's distribution of maxima."""

    def _shape_info(self):
        return []

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        data, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)

        def get_loc_from_scale(scale):
            return -scale * (_sc.logsumexp(-data / scale) - _nm.log(len(data)))

        if fscale is not None:
            return get_loc_from_scale(fscale), fscale
        if floc is not None:
            def func(scale):
                term1 = (floc - data) * _nm.exp((floc - data) / scale) + data
                return term1.sum() - len(data) * (floc + scale)
        else:
            def func(scale):
                logweights = -data / scale
                weights = _nm.exp(logweights - logweights.max())
                return data.mean() - _nm.average(data, weights=weights) - scale

        brack_start = float(kwds.get("scale", 1))
        lbrack, rbrack = brack_start / 2, brack_start * 2
        while _nm.sign(func(lbrack)) == _nm.sign(func(rbrack)) and (lbrack > 0 or rbrack < _nm.inf):
            lbrack /= 2
            rbrack *= 2
        scale = _optimize.root_scalar(func, bracket=(lbrack, rbrack), rtol=1e-14, xtol=1e-14).root
        return floc if floc is not None else get_loc_from_scale(scale), scale


gumbel_r = gumbel_r_gen(name="gumbel_r")


@from_core()
class gumbel_l_gen(rv_continuous):
    """Gumbel's distribution of minima."""

    def _shape_info(self):
        return []

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if kwds.get("floc") is not None:
            kwds["floc"] = -kwds["floc"]
        loc, scale = gumbel_r.fit(-_nm.asarray(data), *args, **kwds)
        return -loc, scale


gumbel_l = gumbel_l_gen(name="gumbel_l")


class rv_histogram(rv_continuous):
    """The distribution of a histogram, ``(counts, edges)`` as ``numers.histogram`` gives it: the density is constant
    in each bin. With ``density=True`` the first of the two is the density in the bins, not the counts in them.
    """

    def __init__(self, histogram, *args, density=None, **kwargs):
        self._histogram = histogram
        self._density = density
        if len(histogram) != 2:
            raise ValueError("Expected length 2 for parameter histogram")
        self._hpdf = _nm.asarray(histogram[0])
        self._hbins = _nm.asarray(histogram[1])
        if len(self._hpdf) + 1 != len(self._hbins):
            raise ValueError("Number of elements in histogram content and histogram boundaries do not match, "
                             "expected n and n+1.")
        self._hbin_widths = self._hbins[1:] - self._hbins[:-1]
        bins_vary = not _nm.allclose(self._hbin_widths, self._hbin_widths[0])
        if density is None and bins_vary:
            _warnings.warn("Bin widths are not constant. Assuming `density=True`.Specify `density` explicitly to "
                           "silence this warning.", RuntimeWarning, stacklevel=2)
        elif not density:
            self._hpdf = self._hpdf / self._hbin_widths
        self._hpdf = self._hpdf / float(_nm.sum(self._hpdf * self._hbin_widths))
        self._hcdf = _nm.cumsum(self._hpdf * self._hbin_widths)
        self._hpdf = _nm.concatenate([[0.0], self._hpdf, [0.0]])
        self._hcdf = _nm.concatenate([[0.0], self._hcdf])
        kwargs["a"] = self.a = self._hbins[0]
        kwargs["b"] = self.b = self._hbins[-1]
        super().__init__(*args, **kwargs)

    def _pdf(self, x):
        return self._hpdf[_nm.searchsorted(self._hbins, x, side="right")]

    def _cdf(self, x):
        return _nm.interp(x, self._hbins, self._hcdf)

    def _ppf(self, x):
        return _nm.interp(x, self._hcdf, self._hbins)

    def _munp(self, n):
        integrals = (self._hbins[1:]**(n+1) - self._hbins[:-1]**(n+1)) / (n+1)
        return _nm.sum(self._hpdf[1:-1] * integrals)

    def _entropy(self):
        hpdf = self._hpdf[1:-1]
        logs = _nm.log(_nm.where(hpdf > 0.0, hpdf, 1.0))
        return -_nm.sum(hpdf * logs * self._hbin_widths)

    def _updated_ctor_param(self):
        dct = super()._updated_ctor_param()
        dct["histogram"] = self._histogram
        dct["density"] = self._density
        return dct
