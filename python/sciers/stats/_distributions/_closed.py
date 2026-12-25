"""The continuous distributions with closed forms, ``invgauss`` to ``wrapcauchy``. Their functions are in the Rust
core; here are their parameters, their samplers and their own ways to fit, which follow ``_continuous_distns.py`` of
SciPy (see THIRD_PARTY.md).
"""

import numers as _nm

from ... import integrate as _integrate
from ... import optimize as _optimize
from ... import special as _sc
from ._continuous import FitDataError, _call_super_mom, _check_fit_input_parameters, _positive, chi, gamma, laplace, \
    pareto
from ._core import from_core
from ._elementary import _from_zero, _NoShapes, _OneShape, _real
from ._infrastructure import _ShapeInfo, rv_continuous

__all__ = ["invgauss", "invweibull", "johnsonsb", "johnsonsu", "kappa3", "kappa4", "laplace_asymmetric", "levy",
           "levy_l", "loggamma", "loglaplace", "loguniform", "lomax", "maxwell", "mielke", "moyal", "nakagami",
           "powerlaw", "powerlognorm", "powernorm", "rdist", "recipinvgauss", "reciprocal", "semicircular",
           "skewcauchy", "trapezoid", "triang", "truncexpon", "truncpareto", "truncweibull_min", "tukeylambda",
           "wald", "wrapcauchy"]


@from_core("mu")
class invgauss_gen(_OneShape):
    """The inverse Gaussian distribution."""

    _shape = "mu"
    _support_mask = rv_continuous._open_support_mask

    def _rvs(self, mu, size=None, random_state=None):
        return random_state.wald(mu, 1.0, size=size)

    def fit(self, data, *args, **kwds):
        method = kwds.get("method", "mle")
        if hasattr(data, "num_censored") or isinstance(self, wald_gen) or method.lower() == "mm":
            return super().fit(data, *args, **kwds)
        data, mu, floc, scale = _check_fit_input_parameters(self, data, args, kwds)
        # The likelihood equations have a solution in closed form only for a fixed location and a free shape.
        if floc is None or mu is not None:
            return super().fit(data, *args, **kwds)
        if _nm.any(data - floc < 0):
            raise FitDataError("invgauss", lower=0, upper=_nm.inf)
        data = data - floc
        mean = _nm.mean(data)
        if scale is None:
            scale = len(data) / _nm.sum(data ** (-1) - mean ** (-1))
        return mean / scale, floc, scale


@from_core()
class wald_gen(invgauss_gen):
    """The inverse Gaussian distribution of mean 1."""

    def _shape_info(self):
        return []

    def _rvs(self, size=None, random_state=None):
        return random_state.wald(1.0, 1.0, size=size)


@from_core("mu", without="_stats _entropy")
class recipinvgauss_gen(_OneShape):
    """The reciprocal inverse Gaussian distribution."""

    _shape = "mu"

    def _rvs(self, mu, size=None, random_state=None):
        return 1.0 / random_state.wald(mu, 1.0, size=size)


@from_core("c", without="_stats")
class invweibull_gen(_OneShape):
    """The inverse Weibull (Frechet) distribution."""

    _shape = "c"
    _support_mask = rv_continuous._open_support_mask

    def _munp(self, n, c):
        return _sc.gamma(1 - n / c)

    def _fitstart(self, data, args=None):
        return super()._fitstart(data, args=(2.0,) if args is None else args)


class _Johnson(rv_continuous):
    def _argcheck(self, a, b):
        return (b > 0) & (a == a)

    def _shape_info(self):
        return [_real("a"), _positive("b")]


@from_core("a b", without="_stats _entropy")
class johnsonsb_gen(_Johnson):
    """Johnson's SB distribution."""

    _support_mask = rv_continuous._open_support_mask


@from_core("a b", without="_entropy")
class johnsonsu_gen(_Johnson):
    """Johnson's SU distribution."""


@from_core("a", without="_stats _entropy")
class kappa3_gen(_OneShape):
    """The kappa distribution of three parameters."""

    _shape = "a"

    # A moment of order `a` or above is not finite: the others are integrals.
    def _stats(self, a):
        return [None if _nm.any(i < a) else _nm.nan for i in range(1, 5)]

    def _mom1_sc(self, m, *args):
        if _nm.any(m >= args[0]):
            return _nm.nan
        return _integrate.quad(self._mom_integ1, 0, 1, args=(m, *args))[0]


@from_core("h k", without="_stats _entropy")
class kappa4_gen(rv_continuous):
    """The kappa distribution of four parameters."""

    def _argcheck(self, h, k):
        return _nm.full(_nm.broadcast_arrays(h, k)[0].shape, True)

    def _shape_info(self):
        return [_real("h"), _real("k")]

    def _get_support(self, h, k):
        h, k = _nm.broadcast_arrays(_nm.asarray(h, dtype=_nm.float64), _nm.asarray(k, dtype=_nm.float64))
        with _nm.errstate(all="ignore"):
            low = _nm.where(h > 0, _nm.where(k == 0, _nm.log(h), -_nm.expm1(-k * _nm.log(h)) / k),
                            _nm.where(k < 0, 1.0 / k, -_nm.inf))
            high = _nm.where(k > 0, 1.0 / k, _nm.inf)
        bad = _nm.isnan(h) | _nm.isnan(k)
        return _nm.where(bad, _nm.nan, low)[()], _nm.where(bad, _nm.nan, high)[()]

    def _get_stats_info(self, h, k):
        # The order from which SciPy takes the moments to be infinite.
        h, k = _nm.asarray(h, dtype=_nm.float64), _nm.asarray(k, dtype=_nm.float64)
        with _nm.errstate(all="ignore"):
            return _nm.where((h < 0) & (k >= 0), _nm.trunc(-1.0 / h * k),
                             _nm.where(k < 0, _nm.trunc(-1.0 / k), 5.0))

    def _stats(self, h, k):
        order = self._get_stats_info(h, k)
        return [None if _nm.any(r < order) else _nm.nan for r in range(1, 5)]

    def _mom1_sc(self, m, *args):
        if m >= self._get_stats_info(args[0], args[1]):
            return _nm.nan
        return _integrate.quad(self._mom_integ1, 0, 1, args=(m, *args))[0]


@from_core("kappa")
class laplace_asymmetric_gen(_OneShape):
    """The asymmetric Laplace distribution."""

    _shape = "kappa"


@from_core(without="_entropy")
class levy_gen(_NoShapes):
    """The Levy distribution."""

    _support_mask = rv_continuous._open_support_mask


@from_core(without="_entropy")
class levy_l_gen(_NoShapes):
    """The left-skewed Levy distribution."""

    _support_mask = rv_continuous._open_support_mask


@from_core("c")
class loggamma_gen(_OneShape):
    """The log-gamma distribution."""

    _shape = "c"

    def _rvs(self, c, size=None, random_state=None):
        # A gamma variable of shape `c + 1` times a power of a uniform one, which does not underflow for small `c`.
        return _nm.log(random_state.gamma(c + 1, size=size)) + _nm.log(random_state.uniform(size=size)) / c


@from_core("c", without="_stats")
class loglaplace_gen(_OneShape):
    """The log-Laplace distribution."""

    _shape = "c"

    def _munp(self, n, c):
        with _nm.errstate(divide="ignore", invalid="ignore"):
            square, order = _nm.asarray(c, dtype=_nm.float64) ** 2, n**2
            return _nm.where(order < square, square / (square - order), _nm.inf)

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        data, fc, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        # For a fixed location the logarithm of the data follows the Laplace distribution.
        if floc is None:
            return super().fit(data, *args, **kwds)
        if _nm.any(data <= floc):
            raise FitDataError("loglaplace", lower=floc, upper=_nm.inf)
        a, b = laplace.fit(_nm.log(data - floc if floc != 0 else data),
                           floc=_nm.log(fscale) if fscale is not None else None,
                           fscale=1 / fc if fc is not None else None, method="mle")
        return 1 / b if fc is None else fc, floc, _nm.exp(a) if fscale is None else fscale


@from_core("c")
class lomax_gen(_OneShape):
    """The Lomax (Pareto type II) distribution."""

    _shape = "c"


@from_core()
class maxwell_gen(_NoShapes):
    """The Maxwell distribution."""

    def _rvs(self, size=None, random_state=None):
        return chi.rvs(3.0, size=size, random_state=random_state)


@from_core("k s", without="_stats _entropy")
class mielke_gen(rv_continuous):
    """Mielke's beta-kappa distribution."""

    def _shape_info(self):
        return [_positive("k"), _positive("s")]

    def _munp(self, n, k, s):
        with _nm.errstate(all="ignore"):
            moment = _sc.gamma((k + n) / s) * _sc.gamma(1 - n / s) / _sc.gamma(k / s)
            return _nm.where(n < s, moment, _nm.inf)


@from_core(without="_entropy")
class moyal_gen(_NoShapes):
    """The Moyal distribution."""

    def _rvs(self, size=None, random_state=None):
        return -_nm.log(gamma.rvs(a=0.5, scale=2, size=size, random_state=random_state))

    def _munp(self, n):
        shift = _nm.log(2) + _nm.euler_gamma
        zeta = _sc.zeta(3)
        if n == 1:
            return shift
        if n == 2:
            return _nm.pi**2 / 2 + shift**2
        if n == 3:
            return 1.5 * _nm.pi**2 * shift + shift**3 + 14 * zeta
        if n == 4:
            return 4 * 14 * zeta * shift + 3 * _nm.pi**2 * shift**2 + shift**4 + 7 * _nm.pi**4 / 4
        return self._mom1_sc(n)


@from_core("nu")
class nakagami_gen(_OneShape):
    """The Nakagami distribution."""

    _shape = "nu"

    def _rvs(self, nu, size=None, random_state=None):
        return _nm.sqrt(random_state.standard_gamma(nu, size=size) / nu)

    def _fitstart(self, data, args=None):
        if hasattr(data, "num_censored"):
            data = data._uncensor()
        if args is None:
            args = (1.0,) * self.numargs
        loc = _nm.min(data)
        return (*args, loc, _nm.sqrt(_nm.sum((data - loc) ** 2) / len(data)))


@from_core("a")
class powerlaw_gen(_OneShape):
    """The power-function distribution."""

    _shape = "a"

    def _support_mask(self, x, a):
        return super()._support_mask(x, a) & ((x != 0) | (a >= 1))

    def _munp(self, n, a):
        return a / (a + n)

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if kwds.pop("superfit", False):
            return super().fit(data, *args, **kwds)
        if len(_nm.unique(data)) == 1:
            return super().fit(data, *args, **kwds)
        data, fshape, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        nllf = self._reduce_func([data, (self._fitstart(data),)], {})[1]
        if floc is not None and (not data.min() > floc or fscale is not None and not data.max() <= floc + fscale):
            raise FitDataError("powerlaw", 0, 1)
        if fscale is not None:
            if fscale <= 0:
                raise ValueError("Negative or zero `fscale` is outside the range allowed by the distribution.")
            if fscale <= _nm.ptp(data):
                raise ValueError("`fscale` must be greater than the range of data.")

        def shape_at(loc, scale):
            return fshape or -len(data) / (_nm.sum(_nm.log(data - loc)) - len(data) * _nm.log(scale))

        if fscale is not None and floc is not None:
            return shape_at(floc, fscale), floc, fscale
        if fscale is not None:
            # The better of the two ends that the location can take.
            ends = [_nm.nextafter(data.min(), -_nm.inf), _nm.nextafter(data.max() - fscale, _nm.inf)]
            low, high = [(shape_at(loc, fscale), loc, fscale) for loc in ends]
            return low if nllf(low, data) < nllf(high, data) else high
        if floc is not None:
            scale = data.max() - floc
            return shape_at(floc, scale), floc, scale

        def below_one():
            loc = _nm.nextafter(data.min(), -_nm.inf)
            tiny = _nm.finfo(_nm.float64).tiny
            if _nm.abs(loc) < tiny:
                loc = _nm.sign(loc) * tiny
            scale = _nm.nextafter(data.max() - loc, _nm.inf)
            return shape_at(loc, scale), loc, scale

        def location_slope(shape, loc):
            return (shape - 1) * _nm.sum(1 / (loc - data))

        def slope_at(loc):
            scale = _nm.nextafter(data.max() - loc, -_nm.inf)
            return location_slope(shape_at(loc, scale), loc)

        def equation(loc):
            scale = _nm.nextafter(data.max() - loc, -_nm.inf)
            shape = shape_at(loc, scale)
            return -data.shape[0] * shape / scale - location_slope(shape, loc)

        def above_one():
            right = _nm.nextafter(data.min(), -_nm.inf)
            step = data.min() - right
            while slope_at(right) > 0 and _nm.isfinite(right):
                right = data.min() - step
                step *= 2
            left, i = right - 1, 1.0
            while _nm.sign(equation(left)) == _nm.sign(equation(right)) and left != -_nm.inf:
                left = data.min() - i
                i *= 2
            root = _optimize.root_scalar(equation, bracket=(left, right))
            loc = _nm.nextafter(root.root, -_nm.inf)
            scale = _nm.nextafter(data.max() - loc, _nm.inf)
            return shape_at(loc, scale), loc, scale

        if fshape is not None:
            return below_one() if fshape <= 1 else above_one()
        low, high = below_one(), above_one()
        nllf_low, nllf_high = self.nnlf(low, data), self.nnlf(high, data)
        if nllf_low <= nllf_high and low[0] <= 1:
            return low
        if nllf_low > nllf_high and high[0] > 1:
            return high
        return super().fit(data, *args, **kwds)


@from_core("c s", without="_stats _entropy")
class powerlognorm_gen(rv_continuous):
    """The power lognormal distribution."""

    _support_mask = rv_continuous._open_support_mask

    def _shape_info(self):
        return [_positive("c"), _positive("s")]


@from_core("c", without="_stats _entropy")
class powernorm_gen(_OneShape):
    """The power normal distribution."""

    _shape = "c"


@from_core("c", without="_stats _entropy")
class rdist_gen(_OneShape):
    """The R distribution: a symmetric beta distribution on [-1, 1]."""

    _shape = "c"

    def _rvs(self, c, size=None, random_state=None):
        return 2 * random_state.beta(c / 2, c / 2, size) - 1

    def _munp(self, n, c):
        return (1 - n % 2) * _sc.beta((n + 1.0) / 2, c / 2.0) / _sc.beta(1.0 / 2, c / 2.0)


@from_core()
class semicircular_gen(_NoShapes):
    """The semicircular distribution."""

    def _rvs(self, size=None, random_state=None):
        radius = _nm.sqrt(random_state.uniform(size=size))
        return radius * _nm.cos(_nm.pi * random_state.uniform(size=size))


@from_core("a", without="_entropy")
class skewcauchy_gen(rv_continuous):
    """The skewed Cauchy distribution."""

    def _argcheck(self, a):
        return _nm.abs(a) < 1

    def _shape_info(self):
        return [_ShapeInfo("a", False, (-1.0, 1.0), (False, False))]

    def _fitstart(self, data):
        if hasattr(data, "num_censored"):
            data = data._uncensor()
        p25, p50, p75 = _nm.percentile(data, [25, 50, 75])
        return 0.0, p50, (p75 - p25) / 2


@from_core("c", without="_stats")
class wrapcauchy_gen(rv_continuous):
    """The wrapped Cauchy distribution."""

    def _argcheck(self, c):
        return (c > 0) & (c < 1)

    def _shape_info(self):
        return [_ShapeInfo("c", False, (0, 1), (False, False))]

    def _fitstart(self, data):
        if hasattr(data, "num_censored"):
            data = data._uncensor()
        return 0.5, _nm.min(data), _nm.ptp(data) / (2 * _nm.pi)

    def rvs(self, *args, **kwds):
        return _nm.mod(super().rvs(*args, **kwds), 2 * _nm.pi)


@from_core("b", without="_stats")
class truncexpon_gen(_OneShape):
    """The truncated exponential distribution."""

    _shape = "b"

    def _get_support(self, b):
        return self.a, b

    def _munp(self, n, b):
        if n == 1:
            return (1 - (b + 1) * _nm.exp(-b)) / -_sc.expm1(-b)
        if n == 2:
            return 2 * (1 - 0.5 * (b * b + 2 * b + 2) * _nm.exp(-b)) / -_sc.expm1(-b)
        return super()._munp(n, b)


@from_core("b c", without="_stats")
class truncpareto_gen(rv_continuous):
    """The upper truncated Pareto distribution."""

    def _shape_info(self):
        return [_real("b"), _ShapeInfo("c", False, (1.0, _nm.inf), (False, False))]

    def _argcheck(self, b, c):
        return (b != 0.0) & (c > 1.0)

    def _get_support(self, b, c):
        return self.a, c

    def _munp(self, n, b, c):
        b, c = _nm.asarray(b, dtype=_nm.float64), _nm.asarray(c, dtype=_nm.float64)
        with _nm.errstate(all="ignore"):
            at_b = b * _nm.log(c) / (1 - 1 / c**b)
            if (b == n).all():
                return at_b
            return _nm.where(b == n, at_b, b / (b - n) * (c**b - c**n) / (c**b - 1))

    def _fitstart(self, data):
        if hasattr(data, "num_censored"):
            data = data._uncensor()
        b, loc, scale = pareto.fit(data)
        return b, (max(data) - loc) / scale, loc, scale

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if kwds.pop("superfit", False):
            return super().fit(data, *args, **kwds)

        def log_mean(x):
            return _nm.mean(_nm.log(x))

        def harm_mean(x):
            return 1 / _nm.mean(1 / x)

        def b_at(c, loc, scale):
            u = (data - loc) / scale
            harm, log = harm_mean(u), log_mean(u)
            quot = (harm - 1) / log
            return (1 - (quot - 1) / (quot - (1 - 1 / c) * harm / _nm.log(c))) / log

        def c_at(loc, scale):
            return (highest - loc) / scale

        def loc_slope(loc, b=None):
            scale = lowest - loc
            c = c_at(loc, scale)
            b = b_at(c, loc, scale) if b is None else b
            harm = harm_mean((data - loc) / scale)
            return 1 - (1 + (c - 1) / (c ** (b + 1) - c)) * (1 - 1 / (b + 1)) * harm

        def fallback():
            return super(truncpareto_gen, self).fit(data, *args, **kwds)

        def bracket(f, right):
            """A left end, below ``right``, where ``f`` has the other sign, or None."""
            left, i = right - 1, 0
            while left > -_nm.inf and f(left) * f(right) >= 0:
                i += 1
                left = right - _nm.power(2.0, i)
            return left if left > -_nm.inf else None

        data, fb, fc, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        lowest, highest = data.min(), data.max()
        below = _nm.nextafter(lowest, -_nm.inf)
        if fc is None and floc is None and fscale is None:
            if fb is None:
                def b_condition(loc):
                    scale = lowest - loc
                    c = c_at(loc, scale)
                    return (1 + 1 / (c - 1)) * _nm.log(c) / harm_mean((data - loc) / scale) - 1

                left = bracket(b_condition, below)
                if left is None:
                    return fallback()
                result = _optimize.root_scalar(b_condition, bracket=(left, below))
                if not result.converged:
                    return fallback()
                right = result.root - 0.001
                left = bracket(loc_slope, right)
                if left is None:
                    return fallback()
                result = _optimize.root_scalar(loc_slope, bracket=(left, right))
                if not result.converged:
                    return fallback()
                loc = result.root
                scale = lowest - loc
                c = c_at(loc, scale)
                b = b_at(c, loc, scale)
                standard = (data - loc) / scale
                if not b < min(1 / log_mean(standard), 1 / (harm_mean(standard) - 1)):
                    return fallback()
            else:
                left = bracket(lambda loc: loc_slope(loc, fb), below)
                if left is None:
                    return fallback()
                result = _optimize.root_scalar(loc_slope, args=(fb,), bracket=(left, below))
                if not result.converged:
                    return fallback()
                loc = result.root
                scale = lowest - loc
                c, b = c_at(loc, scale), fb
        else:
            if floc is not None:
                loc = floc
            elif fscale:
                loc = lowest - fscale
            else:
                loc = (fc * lowest - highest) / (fc - 1)
            scale = fscale or lowest - loc
            c = fc or c_at(loc, scale)
            if floc is not None and lowest - floc < 0:
                raise FitDataError("truncpareto", lower=1, upper=c)
            if fc and floc is not None and fscale and highest > fc * fscale + floc:
                raise FitDataError("truncpareto", lower=1, upper=c_at(loc, scale))
            b = fb
            if fb is None:
                log = log_mean((data - loc) / scale)
                log_c = _nm.log(c)
                if not 2 * log < log_c:
                    return fallback()

                def b_equation(b):
                    return b - _nm.log1p(b * log_c / (1 - b * log)) / log_c

                right = _nm.nextafter(1 / log, 0)
                try:
                    result = _optimize.root_scalar(b_equation, bracket=(1 / log + 1 / (log - log_c), right))
                    if not result.converged:
                        return fallback()
                    b = result.root
                except ValueError:
                    b = right
        if not scale + loc < lowest:
            if fscale:
                loc = _nm.nextafter(loc, -_nm.inf)
            else:
                scale = _nm.nextafter(lowest - loc, 0)
        if not c * scale + loc > highest:
            c = _nm.nextafter(c_at(loc, scale), _nm.inf)
        if not (_nm.all(self._argcheck(b, c)) and scale > 0):
            return fallback()
        params = (b, c, loc, scale)
        if floc is None and fscale is None:
            generic = fallback()
            if self.nnlf(generic, data) < self.nnlf(params, data):
                return generic
        return params


@from_core("c a b", without="_stats _entropy")
class truncweibull_min_gen(rv_continuous):
    """The doubly truncated Weibull minimum distribution."""

    def _argcheck(self, c, a, b):
        return (a >= 0.0) & (b > a) & (c > 0.0)

    def _shape_info(self):
        return [_positive("c"), _from_zero("a"), _positive("b")]

    def _fitstart(self, data):
        return super()._fitstart(data, args=(1, 0, 1))

    def _get_support(self, c, a, b):
        return a, b

    def _munp(self, n, c, a, b):
        order = n / c + 1.0
        mass = _sc.gamma(order) * (_sc.gammainc(order, b**c) - _sc.gammainc(order, a**c))
        return mass / (_nm.exp(-(a**c)) - _nm.exp(-(b**c)))


@from_core("c")
class triang_gen(rv_continuous):
    """The triangular distribution."""

    def _rvs(self, c, size=None, random_state=None):
        return random_state.triangular(0, c, 1, size)

    def _argcheck(self, c):
        return (c >= 0) & (c <= 1)

    def _shape_info(self):
        return [_ShapeInfo("c", False, (0, 1.0), (True, True))]


@from_core("c d", without="_stats")
class trapezoid_gen(rv_continuous):
    """The trapezoidal distribution."""

    def _argcheck(self, c, d):
        return (c >= 0) & (c <= 1) & (d >= 0) & (d <= 1) & (d >= c)

    def _shape_info(self):
        return [_ShapeInfo(name, False, (0, 1.0), (True, True)) for name in ("c", "d")]

    def _munp(self, n, c, d):
        d = _nm.asarray(d, dtype=_nm.float64)
        with _nm.errstate(all="ignore"):
            # `(1 - d^(n + 2)) / (1 - d)`, and its limit at 1.
            top = _nm.where(d == 0.0, 1.0,
                            _nm.where(d == 1.0, n + 2.0, _nm.expm1((n + 2) * _nm.log(d)) / (d - 1.0)))
        return 2.0 / (1.0 + d - c) * (top - c ** (n + 1)) / ((n + 1) * (n + 2))

    def _fitstart(self, data, args=None):
        return super()._fitstart(data, args=(0.33, 0.66) if args is None else args)


@from_core("lam", without="_entropy")
class tukeylambda_gen(rv_continuous):
    """Tukey's lambda distribution."""

    _support_mask = rv_continuous._open_support_mask

    def _argcheck(self, lam):
        return _nm.isfinite(lam)

    def _shape_info(self):
        return [_real("lam")]

    def _get_support(self, lam):
        lam = _nm.asarray(lam, dtype=_nm.float64)
        with _nm.errstate(divide="ignore"):
            top = _nm.where(lam > 0, 1.0 / lam, _nm.inf)[()]
        return -top, top

    def _entropy(self, lam):
        def one(lam):
            return _integrate.quad(lambda p: _nm.log(_nm.power(p, lam - 1) + _nm.power(1 - p, lam - 1)), 0, 1)[0]

        lam = _nm.asarray(lam, dtype=_nm.float64)
        return _nm.asarray([one(v) for v in lam.ravel().tolist()]).reshape(lam.shape)


@from_core("a b", without="_stats")
class reciprocal_gen(rv_continuous):
    """The reciprocal, or log-uniform, distribution."""

    def _argcheck(self, a, b):
        return (a > 0) & (b > a)

    def _shape_info(self):
        return [_positive("a"), _positive("b")]

    def _fitstart(self, data):
        if hasattr(data, "num_censored"):
            data = data._uncensor()
        return super()._fitstart(data, args=(_nm.min(data), _nm.max(data)))

    def _get_support(self, a, b):
        return a, b

    def _munp(self, n, a, b):
        if n == 0:
            return 1.0
        low, high = _nm.log(a), _nm.log(b)
        with _nm.errstate(over="ignore"):
            return _nm.exp(n * high) * -_nm.expm1(n * (low - high)) / n / (high - low)

    def fit(self, data, *args, **kwds):
        # The scale says nothing that the shapes do not, so it stays at 1 unless it is given.
        fscale = kwds.pop("fscale", 1)
        return super().fit(data, *args, fscale=fscale, **kwds)


invgauss = invgauss_gen(a=0.0, name="invgauss")
wald = wald_gen(a=0.0, name="wald")
recipinvgauss = recipinvgauss_gen(a=0.0, name="recipinvgauss")
invweibull = invweibull_gen(a=0, name="invweibull")
johnsonsb = johnsonsb_gen(a=0.0, b=1.0, name="johnsonsb")
johnsonsu = johnsonsu_gen(name="johnsonsu")
kappa3 = kappa3_gen(a=0.0, name="kappa3")
kappa4 = kappa4_gen(name="kappa4")
laplace_asymmetric = laplace_asymmetric_gen(name="laplace_asymmetric")
levy = levy_gen(a=0.0, name="levy")
levy_l = levy_l_gen(b=0.0, name="levy_l")
loggamma = loggamma_gen(name="loggamma")
loglaplace = loglaplace_gen(a=0.0, name="loglaplace")
lomax = lomax_gen(a=0.0, name="lomax")
maxwell = maxwell_gen(a=0.0, name="maxwell")
mielke = mielke_gen(a=0.0, name="mielke")
moyal = moyal_gen(name="moyal")
nakagami = nakagami_gen(a=0.0, name="nakagami")
powerlaw = powerlaw_gen(a=0.0, b=1.0, name="powerlaw")
powerlognorm = powerlognorm_gen(a=0.0, name="powerlognorm")
powernorm = powernorm_gen(name="powernorm")
rdist = rdist_gen(a=-1.0, b=1.0, name="rdist")
semicircular = semicircular_gen(a=-1.0, b=1.0, name="semicircular")
skewcauchy = skewcauchy_gen(name="skewcauchy")
wrapcauchy = wrapcauchy_gen(a=0.0, b=2 * _nm.pi, name="wrapcauchy")
truncexpon = truncexpon_gen(a=0.0, name="truncexpon")
truncpareto = truncpareto_gen(a=1.0, name="truncpareto")
truncweibull_min = truncweibull_min_gen(name="truncweibull_min")
triang = triang_gen(a=0.0, b=1.0, name="triang")
trapezoid = trapezoid_gen(a=0.0, b=1.0, name="trapezoid")
tukeylambda = tukeylambda_gen(name="tukeylambda")
reciprocal = reciprocal_gen(name="reciprocal")
loguniform = reciprocal_gen(name="loguniform")
