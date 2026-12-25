"""``scipy.stats.sampling``: generators of random numbers set up for one distribution."""

import functools as _functools
import itertools
import math as _math
import warnings as _warnings
from collections import namedtuple as _namedtuple

import numers as _nm

from .._sciers import _stats_sampling as _core
from ..optimize import minimize_scalar as _minimize_scalar
from . import qmc as _qmc
from ._distributions._infrastructure import _check_random_state, rv_continuous, rv_discrete, rv_frozen
from ._distributions._sampling import FastGeneratorInversion, RatioUniforms

__all__ = [
    "DiscreteAliasUrn",
    "DiscreteGuideTable",
    "FastGeneratorInversion",
    "NumericalInverseHermite",
    "NumericalInversePolynomial",
    "RatioUniforms",
    "SimpleRatioUniforms",
    "TransformedDensityRejection",
    "UNURANError",
]

UError = _namedtuple("UError", ["max_error", "mean_absolute_error"])

# The most pairs of uniform numbers a rejection method draws at once, and the most rounds without any value accepted.
_CHUNK = 1 << 16
_ROUNDS = 100


class UNURANError(RuntimeError):
    """A method cannot be set up for a distribution, or cannot draw from it."""


def _setup(function, *args):
    """``function(*args)``, with the errors of the core, which start with their code, as ``UNURANError``."""
    try:
        return function(*args)
    except RuntimeError as e:
        code, colon, _ = str(e).partition(" : ")
        if colon and code.isdigit():
            raise UNURANError(str(e)) from None
        raise


class _Frozen:
    """The functions of one float of a frozen distribution."""

    def __init__(self, dist):
        self.dist = dist.dist
        self.args, self.loc, self.scale = dist.dist._parse_args(*dist.args, **dist.kwds)
        self.support = dist.support

    def _of(self, function, x):
        return _nm.asarray(function(_nm.asarray((x - self.loc) / self.scale), *self.args)).item()


class _Continuous(_Frozen):
    def pdf(self, x):
        return max(0.0, self._of(self.dist._pdf, x) / self.scale)

    def logpdf(self, x):
        if self.pdf(x) > 0:
            return self._of(self.dist._logpdf, x) - _math.log(self.scale)
        return -_math.inf

    def cdf(self, x):
        return min(max(self._of(self.dist._cdf, x), 0.0), 1.0)


class _Discrete(_Frozen):
    def __init__(self, dist):
        self.dist = dist.dist
        self.args, self.loc, _ = dist.dist._parse_args(*dist.args, **dist.kwds)
        self.scale = 1
        self.support = dist.support

    def pmf(self, x):
        return max(0.0, self._of(self.dist._pmf, x))


def _unpack(dist):
    if not isinstance(dist, rv_frozen):
        return dist
    if isinstance(dist.dist, rv_continuous):
        return _Continuous(dist)
    if isinstance(dist.dist, rv_discrete):
        return _Discrete(dist)
    raise ValueError("Cannot wrap frozen dist unless it is either continuous or discrete.")


def _required(dist, name):
    if not hasattr(dist, name):
        raise ValueError(f"`{name}` required but not found.")
    return getattr(dist, name)


def _domain(domain, dist, finite=False):
    if domain is None and hasattr(dist, "support"):
        domain = dist.support()
    if domain is None:
        return None
    if any(_math.isnan(x) for x in domain):
        raise ValueError("`domain` must contain only non-nan values.")
    if len(domain) != 2:
        raise ValueError("`domain` must be a length 2 tuple.")
    left, right = (float(x) for x in domain)
    if finite and not (_math.isfinite(left) and _math.isfinite(right)):
        raise ValueError("`domain` must be finite.")
    if not left < right:
        raise UNURANError("17 : domain, left >= right")
    return left, right


def _center(center, mode, domain):
    """``center``, or else ``mode`` or 0, moved into the domain."""
    if mode is not None and not domain[0] <= mode <= domain[1]:
        raise UNURANError("17 : mode not in domain")
    center = float(center if center is not None else mode if mode is not None else 0.0)
    if domain[0] <= center <= domain[1]:
        return center
    _warnings.warn("102 : center moved into domain of distribution", RuntimeWarning, stacklevel=3)
    return min(max(center, domain[0]), domain[1])


class _Method:
    """What the generators share. ``_draw(rng, n)`` gives ``n`` values."""

    _dtype = _nm.float64

    def _start(self, kwargs, random_state):
        self._kwargs = kwargs
        self._rng = _check_random_state(random_state)

    def rvs(self, size=None, random_state=None):
        """Random values of the distribution, of the given shape."""
        rng = self._rng if random_state is None else _check_random_state(random_state)
        shape = () if size is None else (size,) if not _nm.iterable(size) else tuple(size)
        values = self._draw(rng, _math.prod(shape)).astype(self._dtype, copy=False)
        return values[0] if size is None else values.reshape(shape)

    def set_random_state(self, random_state=None):
        """Uses ``random_state`` for the values drawn from now on."""
        self._rng = _check_random_state(random_state)

    def __reduce__(self):
        return _functools.partial(type(self), **self._kwargs), ()


class _Rejection(_Method):
    def _draw(self, rng, n):
        # All of it at first: a size too large for the memory raises before anything is drawn.
        out, have, empty = _nm.empty(n), 0, 0
        while have < n:
            m = min(int((n - have) / self._rate() * 1.05) + 8, _CHUNK)
            u = rng.uniform(size=(m, 2))
            values = _setup(self._gen.draw, self._pdf, u[:, 0], u[:, 1])[:n - have]
            out[have:have + values.size] = values
            have += values.size
            empty = 0 if values.size else empty + 1
            if empty == _ROUNDS:
                raise UNURANError("63 : no value is accepted; the density or its area is wrong")
        return out


class TransformedDensityRejection(_Rejection):
    """Rejection from a hat of tangents of the transformed density, which must be concave: ``log(pdf)`` for ``c = 0``,
    ``-1/sqrt(pdf)`` for ``c = -0.5``. ``dist`` has ``pdf`` and ``dpdf``.
    """

    def __init__(self, dist, *, mode=None, center=None, domain=None, c=-0.5, construction_points=30, use_dars=True,
                 max_squeeze_hat_ratio=0.99, random_state=None):
        kwargs = {"dist": dist, "mode": mode, "center": center, "domain": domain, "c": c,
                  "construction_points": construction_points, "use_dars": use_dars,
                  "max_squeeze_hat_ratio": max_squeeze_hat_ratio, "random_state": random_state}
        dist = _unpack(dist)
        domain = _domain(domain, dist) or (-_math.inf, _math.inf)
        if c not in {-0.5, 0.0}:
            raise ValueError("`c` must either be -0.5 or 0.")
        points, count = None, 0
        if _nm.isscalar(construction_points):
            if construction_points <= 0 or construction_points != int(construction_points):
                raise ValueError("`construction_points` must be a positive integer.")
            count = int(construction_points)
        else:
            points = [float(x) for x in construction_points]
            if not points:
                raise ValueError("`construction_points` must either be a scalar or a non-empty array.")
            if all(_math.isnan(x) for x in points):
                raise UNURANError("50 : bad construction points.")
            if any(b <= a for a, b in itertools.pairwise(points)):
                _warnings.warn("33 : starting points not strictly monotonically increasing", RuntimeWarning,
                               stacklevel=2)
            inside = [x for x in points if domain[0] <= x <= domain[1]]
            if len(inside) < len(points):
                _warnings.warn("50 : starting point out of domain", RuntimeWarning, stacklevel=2)
            points = inside
        self._pdf = _required(dist, "pdf")
        dpdf = _required(dist, "dpdf")
        center = _center(center, mode, domain)
        ratio = float(max_squeeze_hat_ratio) if use_dars else 0.0
        self._gen = _setup(_core.tdr, self._pdf, dpdf, domain, center, c == 0, points, count, ratio)
        self._start(kwargs, random_state)

    def _rate(self):
        return max(self.squeeze_hat_ratio, 0.5)

    @property
    def hat_area(self):
        """The area below the hat."""
        return self._gen.areas[0]

    @property
    def squeeze_area(self):
        """The area below the squeeze."""
        return self._gen.areas[1]

    @property
    def squeeze_hat_ratio(self):
        """The area below the squeeze as a part of that below the hat."""
        hat, squeeze = self._gen.areas
        return squeeze / hat

    def ppf_hat(self, u):
        """The inverse distribution function of the hat."""
        return _inverse(self._gen, u)


class SimpleRatioUniforms(_Rejection):
    """The ratio-of-uniforms method for a density with ``-1/sqrt(pdf)`` concave, of which only ``pdf``, the mode and
    the area below it are needed.
    """

    def __init__(self, dist, *, mode=None, pdf_area=1, domain=None, cdf_at_mode=None, random_state=None):
        kwargs = {"dist": dist, "mode": mode, "pdf_area": pdf_area, "domain": domain, "cdf_at_mode": cdf_at_mode,
                  "random_state": random_state}
        dist = _unpack(dist)
        domain = _domain(domain, dist) or (-_math.inf, _math.inf)
        if pdf_area < 0:
            raise ValueError("`pdf_area` must be > 0")
        self._pdf = _required(dist, "pdf")
        if mode is None:
            bounds = domain if _math.isfinite(domain[1] - domain[0]) else None
            found = _minimize_scalar(lambda x: -float(self._pdf(float(x))), bounds=bounds)
            mode = min(max(float(found.x), domain[0]), domain[1])
        elif not domain[0] <= mode <= domain[1]:
            raise UNURANError("17 : mode not in domain")
        self._gen = _setup(_core.srou, self._pdf, domain, float(mode), float(pdf_area), cdf_at_mode)
        self._half = cdf_at_mode is not None
        self._start(kwargs, random_state)

    def _rate(self):
        return 0.5 if self._half else 0.25


def _inverse(gen, u):
    """``gen.ppf`` of the elements of ``u`` in ``[0, 1]``, NaN for the others."""
    u = _nm.asarray(u, dtype=_nm.float64)
    good = (u >= 0) & (u <= 1)
    out = _nm.full(u.size, _nm.nan)
    if _nm.any(good):
        out[good.ravel()] = gen.ppf(u[good])
    return out.reshape(u.shape)[()]


class _Inversion(_Method):
    def _draw(self, rng, n):
        return self._gen.ppf(_nm.asarray(rng.uniform(size=n)))

    def ppf(self, u):
        """The approximate inverse distribution function."""
        return _inverse(self._gen, u)

    @property
    def intervals(self):
        """The number of intervals of the interpolation."""
        return self._gen.intervals

    def u_error(self, sample_size=100000):
        """The largest and the mean error ``|cdf(ppf(u)) - u|``, of ``sample_size`` values of ``u``."""
        if sample_size < 1000:
            raise ValueError("`sample_size` must be greater than or equal to 1000.")
        if self._cdf is None:
            raise ValueError("Exact CDF required but not found. Reinitialize the generator with a `dist` object that "
                             "contains a `cdf` method to enable the estimation of u-error.")
        u = (_nm.arange(sample_size, dtype=_nm.float64) + 0.5) / sample_size
        x = self._gen.ppf(u)
        error = _nm.abs(_nm.asarray([float(self._cdf(float(value))) for value in x]) - u)
        return UError(float(error.max()), float(error.mean()))

    def qrvs(self, size=None, d=None, qmc_engine=None):
        """The inverse distribution function at the points of a quasi-Monte Carlo engine."""
        if isinstance(qmc_engine, _qmc.QMCEngine):
            if d is not None and qmc_engine.d != d:
                raise ValueError("`d` must be consistent with dimension of `qmc_engine`.")
            d = qmc_engine.d
        elif qmc_engine is None:
            d = 1 if d is None else d
            qmc_engine = _qmc.Halton(d)
        else:
            raise ValueError("`qmc_engine` must be an instance of `scipy.stats.qmc.QMCEngine` or `None`.")
        shape = () if size is None else (size,) if not _nm.iterable(size) else tuple(size)
        n = _math.prod(shape)
        values = self._gen.ppf(_nm.asarray(qmc_engine.random(n)).reshape(n * d))
        if size is None:
            return values.reshape((d,)).squeeze()[()]
        return values.reshape(shape if d == 1 else (*shape, d))


class NumericalInversePolynomial(_Inversion):
    """Inversion by polynomials of degree ``order``, with an error in the probability of at most ``u_resolution``.
    ``dist`` has ``pdf`` or ``logpdf``, and ``cdf`` for ``u_error``.
    """

    def __init__(self, dist, *, mode=None, center=None, domain=None, order=5, u_resolution=1e-10, random_state=None):
        kwargs = {"dist": dist, "mode": mode, "center": center, "domain": domain, "order": order,
                  "u_resolution": u_resolution, "random_state": random_state}
        dist = _unpack(dist)
        domain = _domain(domain, dist) or (-_math.inf, _math.inf)
        if not (3 <= order <= 17 and int(order) == order):
            raise ValueError("`order` must be an integer in the range [3, 17].")
        if not 1e-15 <= u_resolution <= 1e-5:
            raise ValueError("`u_resolution` must be between 1e-15 and 1e-5.")
        log = not hasattr(dist, "pdf")
        if log and not hasattr(dist, "logpdf"):
            raise ValueError("Either of the methods `pdf` or `logpdf` must be specified for the distribution object "
                             "`dist`.")
        self._pdf = dist.logpdf if log else dist.pdf
        self._log = log
        self._cdf = getattr(dist, "cdf", None)
        center = _center(center, mode, domain)
        self._gen = _setup(_core.pinv, self._pdf, log, domain, center, int(order), float(u_resolution))
        self._shift = float(self._pdf(center)) if log else 0.0
        self._start(kwargs, random_state)

    def cdf(self, x):
        """The distribution function, by integration of the density."""
        x = _nm.asarray(x, dtype=_nm.float64)
        pdf = self._pdf
        if self._log:
            shift = self._shift if _math.isfinite(self._shift) else 0.0

            def pdf(at, log=self._pdf):
                return _math.exp(log(at) - shift)

        return _setup(self._gen.cdf, pdf, x.ravel()).reshape(x.shape)[()]


class NumericalInverseHermite(_Inversion):
    """Inversion by Hermite interpolation of degree ``order`` 1, 3 or 5. ``dist`` has ``cdf``, for order 3 and above
    ``pdf``, and for order 5 ``dpdf``.
    """

    def __init__(self, dist, *, domain=None, order=3, u_resolution=1e-12, construction_points=None, random_state=None):
        kwargs = {"dist": dist, "domain": domain, "order": order, "u_resolution": u_resolution,
                  "construction_points": construction_points, "random_state": random_state}
        dist = _unpack(dist)
        domain = _domain(domain, dist) or (-_math.inf, _math.inf)
        if order not in {1, 3, 5}:
            raise ValueError("`order` must be either 1, 3, or 5.")
        u_resolution = float(u_resolution)
        points = [] if construction_points is None else _nm.atleast_1d(
            _nm.asarray(construction_points, dtype=_nm.float64)).ravel().tolist()
        if construction_points is not None and not points:
            raise ValueError("`construction_points` must be a non-empty array.")
        self._cdf = _required(dist, "cdf")
        pdf = getattr(dist, "pdf", None) if order >= 3 else None
        dpdf = getattr(dist, "dpdf", None) if order == 5 else None
        self._gen = _setup(_core.hinv, self._cdf, pdf, dpdf, domain, int(order), u_resolution, points, 100_000)
        if self._gen.short_intervals:
            _warnings.warn("98 : one or more intervals very short; possibly due to numerical problems with a pole or "
                           "very flat tail", RuntimeWarning, stacklevel=2)
        self._start(kwargs, random_state)

    @property
    def midpoint_error(self):
        """The largest error that ``u_error`` finds."""
        return self.u_error()[0]


def _vector(pv):
    pv = _nm.ascontiguousarray(pv, dtype=_nm.float64)
    if pv.size == 0:
        raise ValueError("probability vector must contain at least one element.")
    if pv.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {pv.ndim})")
    if not _nm.isfinite(pv).all():
        raise ValueError("probability vector must contain only finite / non-nan values.")
    if (pv == 0).all():
        raise ValueError("probability vector must contain at least one non-zero value.")
    return pv


def _probabilities(dist, domain):
    """The vector of probabilities of ``dist``, an array or an object with a ``pmf``, and the domain."""
    dist = _unpack(dist)
    domain = _domain(domain, dist, finite=True)
    if domain is None and hasattr(dist, "pmf"):
        raise ValueError("`domain` must be provided when the probability vector is not available.")
    if not hasattr(dist, "pmf"):
        return _vector(dist), domain
    count = int(domain[1] - domain[0]) + 1
    if count > 1 << 27:
        raise MemoryError("the probability vector does not fit in memory")
    values = []
    for i in range(count):
        y = dist.pmf(domain[0] + i)
        if _nm.ndim(y):
            raise ValueError("setting an array element with a sequence.")
        values.append(float(y))
    try:
        return _vector(values), domain
    except ValueError as e:
        raise ValueError(f"PMF returned invalid values: {e}") from None


class _Table(_Method):
    _dtype = _nm.int32

    def _draw(self, rng, n):
        return self._gen.ppf(_nm.asarray(rng.uniform(size=n))) + self._first


class DiscreteAliasUrn(_Table):
    """Walker's alias method for a probability vector, or for ``pmf`` on a finite domain."""

    def __init__(self, dist, *, domain=None, urn_factor=1, random_state=None):
        kwargs = {"dist": dist, "domain": domain, "urn_factor": urn_factor, "random_state": random_state}
        pv, domain = _probabilities(dist, domain)
        if urn_factor < 1:
            _warnings.warn("relative urn size < 1.", RuntimeWarning, stacklevel=2)
        self._gen = _setup(_core.alias, pv.tolist(), float(urn_factor))
        self._first = 0 if domain is None else int(domain[0])
        self._start(kwargs, random_state)


class DiscreteGuideTable(_Table):
    """Inversion with a guide table, for a probability vector or for ``pmf`` on a finite domain."""

    def __init__(self, dist, *, domain=None, guide_factor=1, random_state=None):
        kwargs = {"dist": dist, "domain": domain, "guide_factor": guide_factor, "random_state": random_state}
        pv, domain = _probabilities(dist, domain)
        if guide_factor > 3:
            _warnings.warn("guide_factor sizes larger than 3 are not recommended.", RuntimeWarning, stacklevel=2)
        if guide_factor == 0:
            _warnings.warn("A guide_factor of 0 gives sequential search, which is slow.", RuntimeWarning, stacklevel=2)
        elif guide_factor < 0:
            _warnings.warn("relative table size < 0.", RuntimeWarning, stacklevel=2)
        self._gen = _setup(_core.guide, pv.tolist(), float(guide_factor))
        self._first = 0 if domain is None else int(domain[0])
        self._start(kwargs, random_state)

    def ppf(self, u):
        """The inverse distribution function; one below the first value at 0."""
        u = _nm.asarray(u, dtype=_nm.float64)
        out = _nm.asarray(_inverse(self._gen, u)) + self._first
        return _nm.where(u == 0, self._first - 1.0, out)[()]
