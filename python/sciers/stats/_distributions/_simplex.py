"""The distributions of shares, of counts and of directions: Dirichlet, multinomial, Dirichlet-multinomial,
multivariate hypergeometric, uniform direction, von Mises-Fisher, and normal-inverse-gamma.

Follows ``scipy/stats/_multivariate.py``; see ``crates/sciers/THIRD_PARTY.md``.
"""

import functools
import math

import numers as _nm

from ... import optimize as _optimize
from ... import special as _special
from .._statistics._information import directional_stats
from ._continuous import invgamma, norm
from ._discrete import binom
from ._multivariate import _given, _squeeze_output, multi_rv_frozen, multi_rv_generic

__all__ = ["dirichlet", "dirichlet_multinomial", "multinomial", "multivariate_hypergeom", "normal_inverse_gamma",
           "uniform_direction", "vonmises_fisher"]

_LOG_2PI = math.log(2 * math.pi)


def _dirichlet_check_parameters(alpha):
    alpha = _nm.asarray(alpha)
    if _nm.min(alpha) <= 0:
        raise ValueError("All parameters must be greater than 0")
    if alpha.ndim != 1:
        raise ValueError(f"Parameter vector 'a' must be one dimensional, but a.shape = {alpha.shape}.")
    return alpha


def _dirichlet_check_input(alpha, x):
    """The points ``x`` of the simplex, with the last share added where it is left out."""
    x = _nm.asarray(x)
    if x.shape[0] + 1 != alpha.shape[0] and x.shape[0] != alpha.shape[0]:
        raise ValueError("Vector 'x' must have either the same number of entries as, or one entry fewer than, "
                         f"parameter vector 'a', but alpha.shape = {alpha.shape} and x.shape = {x.shape}.")
    if x.shape[0] != alpha.shape[0]:
        rest = _nm.array([1 - _nm.sum(x, 0)])
        if rest.ndim == 1:
            x = _nm.append(x, rest)
        elif rest.ndim == 2:
            x = _nm.vstack((x, rest))
        else:
            raise ValueError("The input must be one dimensional or a two dimensional matrix containing the entries.")
    if _nm.min(x) < 0:
        raise ValueError("Each entry in 'x' must be greater than or equal to zero.")
    if _nm.max(x) > 1:
        raise ValueError("Each entry in 'x' must be smaller or equal one.")
    small = alpha < 1
    if x.shape != alpha.shape:
        small = _nm.repeat(small, x.shape[-1], axis=-1).reshape(x.shape)
    if _nm.sum(_nm.logical_and(x == 0, small)):
        raise ValueError("Each entry in 'x' must be greater than zero if its alpha is less than one.")
    if (_nm.abs(_nm.sum(x, 0) - 1.0) > 10e-10).any():
        raise ValueError(f"The input vector 'x' must lie within the normal simplex. but np.sum(x, 0) = "
                         f"{_nm.sum(x, 0)}.")
    return x


def _lnB(alpha):
    """The logarithm of the multivariate beta function."""
    return _nm.sum(_special.gammaln(alpha)) - _special.gammaln(_nm.sum(alpha))


class dirichlet_gen(multi_rv_generic):
    """The Dirichlet distribution of concentrations ``alpha``, of shares that add to one. The points are along the
    first axis of ``x``, and the last share may be left out.
    """

    def __call__(self, alpha, seed=None):
        return dirichlet_frozen(alpha, seed=seed)

    def _logpdf(self, x, alpha):
        return -_lnB(alpha) + _nm.sum(_special.xlogy(alpha - 1, x.T).T, 0)

    def logpdf(self, x, alpha):
        """The logarithm of the density at ``x``."""
        alpha = _dirichlet_check_parameters(alpha)
        x = _dirichlet_check_input(alpha, x)
        return _squeeze_output(_nm.asarray(self._logpdf(x, alpha)))

    def pdf(self, x, alpha):
        """The density at ``x``."""
        return _nm.exp(self.logpdf(x, alpha))

    def mean(self, alpha):
        """The mean."""
        alpha = _dirichlet_check_parameters(alpha)
        return _squeeze_output(alpha / _nm.sum(alpha))

    def var(self, alpha):
        """The variances of the shares."""
        alpha = _dirichlet_check_parameters(alpha)
        total = _nm.sum(alpha)
        return _squeeze_output((alpha * (total - alpha)) / ((total * total) * (total + 1)))

    def cov(self, alpha):
        """The covariance matrix."""
        alpha = _dirichlet_check_parameters(alpha)
        total = _nm.sum(alpha)
        a = alpha / total
        return _squeeze_output((_nm.diag(a) - _nm.outer(a, a)) / (total + 1))

    def entropy(self, alpha):
        """The differential entropy."""
        alpha = _dirichlet_check_parameters(alpha)
        total = _nm.sum(alpha)
        out = (_lnB(alpha) + (total - alpha.shape[0]) * _special.psi(total)
               - _nm.sum((alpha - 1) * _special.psi(alpha)))
        return _squeeze_output(_nm.asarray(out))

    def rvs(self, alpha, size=1, random_state=None):
        """Random points of the simplex."""
        alpha = _dirichlet_check_parameters(alpha)
        return self._get_random_state(random_state).dirichlet(alpha, size=size)


dirichlet = dirichlet_gen()


class dirichlet_frozen(multi_rv_frozen):
    def __init__(self, alpha, seed=None):
        self.alpha = _dirichlet_check_parameters(alpha)
        self._dist = dirichlet_gen(seed)

    def logpdf(self, x):
        return self._dist.logpdf(x, self.alpha)

    def pdf(self, x):
        return self._dist.pdf(x, self.alpha)

    def mean(self):
        return self._dist.mean(self.alpha)

    def var(self):
        return self._dist.var(self.alpha)

    def cov(self):
        return self._dist.cov(self.alpha)

    def entropy(self):
        return self._dist.entropy(self.alpha)

    def rvs(self, size=1, random_state=None):
        return self._dist.rvs(self.alpha, size, random_state)


def _replace(result, condition, value):
    """``result`` with ``value`` where ``condition``, which may have more axes than it."""
    result = _nm.asarray(result)
    if condition.ndim != 0:
        result[condition] = value
    elif condition:
        if result.ndim == 0:
            return value
        result[...] = value
    return result


class multinomial_gen(multi_rv_generic):
    """The multinomial distribution of ``n`` trials with the probabilities ``p``. Parameters that are not allowed
    give NaN.
    """

    def __call__(self, n, p, seed=None):
        return multinomial_frozen(n, p, seed)

    def _process_parameters(self, n, p):
        eps = _nm.finfo(_nm.result_type(_nm.asarray(p), _nm.float32)).eps * 10
        p = _nm.array(p, dtype=_nm.float64, copy=True)
        bad = _nm.abs(1 - p.sum(axis=-1)) > eps
        bad |= _nm.any(p < 0, axis=-1)
        bad |= _nm.any(p > 1, axis=-1)
        given = _nm.asarray(n)
        if _nm.issubdtype(given.dtype, _nm.floating) and _nm.any(_nm.abs(given) >= 2.0**63):
            raise OverflowError("Python int too large to convert to C long")
        n = _nm.array(n, dtype=int, copy=True)
        return n, p, (n < 0) | bad

    def _process_quantiles(self, x, n, p):
        counts = _nm.asarray(x, dtype=int)
        if counts.ndim == 0:
            raise ValueError("x must be an array.")
        if counts.size != 0 and counts.shape[-1] != p.shape[-1]:
            raise ValueError(f"Size of each quantile should be size of p: received {counts.shape[-1]}, but expected "
                             f"{p.shape[-1]}.")
        outside = _nm.any(counts != x, axis=-1)
        outside |= _nm.any(counts < 0, axis=-1)
        return counts, outside | (_nm.sum(counts, axis=-1) != n)

    def logpmf(self, x, n, p):
        """The logarithm of the probability of the counts ``x``."""
        n, p, bad = self._process_parameters(n, p)
        x, outside = self._process_quantiles(x, n, p)
        result = _special.gammaln(n + 1.0) + _nm.sum(_special.xlogy(x, p) - _special.gammaln(x + 1.0), axis=-1)
        result = _replace(result, outside | _nm.zeros(bad.shape, dtype=bool), -_nm.inf)
        return _replace(result, bad | _nm.zeros(outside.shape, dtype=bool), _nm.nan)

    def pmf(self, x, n, p):
        """The probability of the counts ``x``."""
        return _nm.exp(self.logpmf(x, n, p))

    def mean(self, n, p):
        """The mean."""
        n, p, bad = self._process_parameters(n, p)
        return _replace(n[..., _nm.newaxis] * p, bad, _nm.nan)

    def cov(self, n, p):
        """The covariance matrix."""
        n, p, bad = self._process_parameters(n, p)
        result = n[..., _nm.newaxis, _nm.newaxis] * _nm.einsum("...j,...k->...jk", -p, p)
        for i in range(p.shape[-1]):
            result[..., i, i] += n * p[..., i]
        return _replace(result, bad, _nm.nan)

    def entropy(self, n, p):
        """The entropy, the sum over the values of each count."""
        n, p, bad = self._process_parameters(n, p)
        x = _nm.arange(1, _nm.max(n) + 1)
        first = n * _nm.sum(_special.entr(p), axis=-1) - _special.gammaln(n + 1.0)
        n = n[..., _nm.newaxis]
        extra = max(p.ndim, n.ndim) - x.ndim + 1
        x = x.reshape(x.shape + (1,) * extra)
        second = _nm.sum(binom.pmf(x, n, p) * _special.gammaln(x + 1.0), axis=(-1, -1 - extra))
        return _replace(first + second, bad, _nm.nan)

    def rvs(self, n, p, size=None, random_state=None):
        """Random counts."""
        n, p, bad = self._process_parameters(n, p)
        if _nm.any(bad):
            raise ValueError("`multinomial.rvs` requires `n > 0`, `(p > 0).all()`, and`p.sum() == 1`.")
        return self._get_random_state(random_state).multinomial(n, p, size)


multinomial = multinomial_gen()


class multinomial_frozen(multi_rv_frozen):
    def __init__(self, n, p, seed=None):
        self._dist = multinomial_gen(seed)
        self.n, self.p, self.npcond = self._dist._process_parameters(n, p)
        self._dist._process_parameters = functools.partial(_given, (self.n, self.p, self.npcond))

    def logpmf(self, x):
        return self._dist.logpmf(x, self.n, self.p)

    def pmf(self, x):
        return self._dist.pmf(x, self.n, self.p)

    def mean(self):
        return self._dist.mean(self.n, self.p)

    def cov(self):
        return self._dist.cov(self.n, self.p)

    def entropy(self):
        return self._dist.entropy(self.n, self.p)

    def rvs(self, size=1, random_state=None):
        return self._dist.rvs(self.n, self.p, size, random_state)


def _log_binomial(n, k):
    """The logarithm of the binomial coefficient."""
    return -_special.betaln(k + 1.0, n - k + 1.0) - _nm.log(n + 1.0)


class multivariate_hypergeom_gen(multi_rv_generic):
    """The multivariate hypergeometric distribution of ``n`` draws from ``m[i]`` things of each kind ``i``.
    Parameters that are not allowed give NaN.
    """

    def __call__(self, m, n, seed=None):
        return multivariate_hypergeom_frozen(m, n, seed=seed)

    def _process_parameters(self, m, n):
        m = _nm.asarray(m)
        n = _nm.asarray(n)
        if m.size == 0:
            m = m.astype(int)
        if n.size == 0:
            n = n.astype(int)
        if not _nm.issubdtype(m.dtype, _nm.integer):
            raise TypeError("'m' must an array of integers.")
        if not _nm.issubdtype(n.dtype, _nm.integer):
            raise TypeError("'n' must an array of integers.")
        if m.ndim == 0:
            raise ValueError("'m' must be an array with at least one dimension.")
        if m.size != 0:
            n = n[..., _nm.newaxis]
        m, n = _nm.broadcast_arrays(m, n)
        if m.size != 0:
            n = n[..., 0]
        negative = m < 0
        M = m.sum(axis=-1)
        outside = (n < 0) | (n > M)
        return M, m, n, negative, outside, _nm.any(negative, axis=-1) | outside

    def _process_quantiles(self, x, M, m, n):
        x = _nm.asarray(x)
        if not _nm.issubdtype(x.dtype, _nm.integer):
            raise TypeError("'x' must an array of integers.")
        if x.ndim == 0:
            raise ValueError("'x' must be an array with at least one dimension.")
        if x.shape[-1] != m.shape[-1]:
            raise ValueError(f"Size of each quantile must be size of 'm': received {x.shape[-1]}, but expected "
                             f"{m.shape[-1]}.")
        if m.size != 0:
            n = n[..., _nm.newaxis]
            M = M[..., _nm.newaxis]
        x, m, n, M = _nm.broadcast_arrays(x, m, n, M)
        if m.size != 0:
            n, M = n[..., 0], M[..., 0]
        outside = (x < 0) | (x > m)
        return x, M, m, n, outside, _nm.any(outside, axis=-1) | (x.sum(axis=-1) != n)

    def _result(self, result, condition, value):
        result = _nm.asarray(result)
        if condition.ndim != 0:
            result[condition] = value
        elif condition:
            return value
        return result[()] if result.ndim == 0 else result

    def logpmf(self, x, m, n):
        """The logarithm of the probability of the counts ``x``."""
        M, m, n, negative, outside, bad = self._process_parameters(m, n)
        x, M, m, n, beyond, beyond_any = self._process_quantiles(x, M, m, n)
        wrong = negative | beyond
        outside = outside | _nm.zeros(n.shape, dtype=bool)
        num = _nm.where(wrong, _nm.nan, _log_binomial(_nm.where(wrong, 0, m), _nm.where(wrong, 0, x)))
        den = _nm.where(outside, _nm.nan, _log_binomial(_nm.where(outside, 0, M), _nm.where(outside, 0, n)))
        result = num.sum(axis=-1) - den
        result = self._result(result, beyond_any | _nm.zeros(bad.shape, dtype=bool), -_nm.inf)
        return self._result(result, bad | _nm.zeros(beyond_any.shape, dtype=bool), _nm.nan)

    def pmf(self, x, m, n):
        """The probability of the counts ``x``."""
        return _nm.exp(self.logpmf(x, m, n))

    def _moments(self, m, n):
        """The total and its divisors, the counts, what is left of the total after ``m`` and after ``n``, and where
        the parameters are not allowed.
        """
        M, m, n, _, _, bad = self._process_parameters(m, n)
        if m.size != 0:
            M, n = M[..., _nm.newaxis], n[..., _nm.newaxis]
        # The differences in integers, which are exact, and the rest in floating point, where products do not overflow.
        M, m, n, without_m, without_n = (_nm.asarray(a, dtype=float) for a in (M, m, n, M - m, M - n))
        # Fewer than two things leave nothing to chance: divide by 1 for 0 there.
        divisors = _nm.where(M == 0, 1.0, M), _nm.where(M == 1, 1.0, M - 1)
        return M, *divisors, m, n, without_m, without_n, bad

    def _spread(self, result, m, bad, axes):
        if m.size != 0:
            bad = bad[(...,) + (_nm.newaxis,) * axes] | _nm.zeros(result.shape, dtype=bool)
        return self._result(result, bad, _nm.nan)

    def mean(self, m, n):
        """The mean."""
        _, by_M, _, m, n, _, _, bad = self._moments(m, n)
        return self._spread(n * (m / by_M), m, bad, 1)

    def var(self, m, n):
        """The variances of the counts."""
        _, by_M, by_less, m, n, without_m, without_n, bad = self._moments(m, n)
        return self._spread(n * m / by_M * without_m / by_M * without_n / by_less, m, bad, 1)

    def cov(self, m, n):
        """The covariance matrix."""
        _, by_M, by_less, m, n, without_m, without_n, bad = self._moments(m, n)
        if m.size != 0:
            by_M, by_less, n, without_n = (a[..., _nm.newaxis] for a in (by_M, by_less, n, without_n))
        output = -n * without_n / by_less * _nm.einsum("...i,...j->...ij", m, m) / (by_M * by_M)
        if m.size != 0:
            by_M, by_less, n, without_n = (a[..., 0, 0] for a in (by_M, by_less, n, without_n))
        for i in range(m.shape[-1]):
            output[..., i, i] = n * without_n * m[..., i] * without_m[..., i] / by_less / (by_M * by_M)
        return self._spread(output, m, bad, 2)

    def rvs(self, m, n, size=None, random_state=None):
        """Random counts, kind by kind from the hypergeometric distribution of what is left."""
        M, m, n, _, _, _ = self._process_parameters(m, n)
        random_state = self._get_random_state(random_state)
        if size is not None and isinstance(size, int):
            size = (size,)
        counts = _nm.empty(m.shape if size is None else size + (m.shape[-1],), dtype=m.dtype)
        rest = M
        for c in range(m.shape[-1] - 1):
            rest = rest - m[..., c]
            none = n == 0
            drawn = random_state.hypergeometric(m[..., c], rest + none, n + none, size=size)
            counts[..., c] = ~none * drawn
            n = n - counts[..., c]
        counts[..., m.shape[-1] - 1] = n
        return counts


multivariate_hypergeom = multivariate_hypergeom_gen()


class multivariate_hypergeom_frozen(multi_rv_frozen):
    def __init__(self, m, n, seed=None):
        self._dist = multivariate_hypergeom_gen(seed)
        parameters = self._dist._process_parameters(m, n)
        self.M, self.m, self.n, self.mcond, self.ncond, self.mncond = parameters
        self._dist._process_parameters = functools.partial(_given, parameters)

    def logpmf(self, x):
        return self._dist.logpmf(x, self.m, self.n)

    def pmf(self, x):
        return self._dist.pmf(x, self.m, self.n)

    def mean(self):
        return self._dist.mean(self.m, self.n)

    def var(self):
        return self._dist.var(self.m, self.n)

    def cov(self):
        return self._dist.cov(self.m, self.n)

    def rvs(self, size=1, random_state=None):
        return self._dist.rvs(self.m, self.n, size=size, random_state=random_state)


def _directions(dim, size, random_state):
    """Unit vectors in every direction alike, ``size`` of them."""
    samples = random_state.standard_normal(_nm.append(size, dim))
    samples /= _nm.linalg.norm(samples, axis=-1, keepdims=True)
    return samples


class uniform_direction_gen(multi_rv_generic):
    """The uniform distribution of directions, the unit vectors of ``dim`` dimensions."""

    def __call__(self, dim=None, seed=None):
        return uniform_direction_frozen(dim, seed=seed)

    def _process_parameters(self, dim):
        if dim is None or not _nm.isscalar(dim) or dim < 1 or dim != int(dim):
            raise ValueError("Dimension of vector must be specified, and must be an integer greater than 0.")
        return int(dim)

    def rvs(self, dim, size=None, random_state=None):
        """Random unit vectors."""
        random_state = self._get_random_state(random_state)
        size = _nm.array([], dtype=int) if size is None else _nm.atleast_1d(size)
        return _directions(self._process_parameters(dim), size, random_state)


uniform_direction = uniform_direction_gen()


class uniform_direction_frozen(multi_rv_frozen):
    def __init__(self, dim=None, seed=None):
        self._dist = uniform_direction_gen(seed)
        self.dim = self._dist._process_parameters(dim)

    def rvs(self, size=None, random_state=None):
        return self._dist.rvs(self.dim, size, random_state)


def _unit(x, message):
    if not _nm.allclose(_nm.linalg.norm(x, axis=-1), 1.0):
        raise ValueError(message)


class vonmises_fisher_gen(multi_rv_generic):
    """The von Mises-Fisher distribution of directions about the unit vector ``mu``, with the concentration
    ``kappa``.
    """

    def __call__(self, mu=None, kappa=1, seed=None):
        return vonmises_fisher_frozen(mu, kappa, seed=seed)

    def _process_parameters(self, mu, kappa):
        mu = _nm.asarray(mu)
        if mu.ndim > 1:
            raise ValueError("'mu' must have one-dimensional shape.")
        _unit(mu, "'mu' must be a unit vector of norm 1.")
        if not mu.size > 1:
            raise ValueError("'mu' must have at least two entries.")
        if not _nm.isscalar(kappa) or kappa < 0:
            raise ValueError("'kappa' must be a positive scalar.")
        if float(kappa) == 0.0:
            raise ValueError("For 'kappa=0' the von Mises-Fisher distribution becomes the uniform distribution on the "
                             "sphere surface. Consider using 'scipy.stats.uniform_direction' instead.")
        return mu.size, mu, kappa

    def _log_norm_factor(self, dim, kappa):
        """The logarithm of the constant of the density, without its ``-kappa``."""
        half = 0.5 * dim
        return 0.5 * (dim - 2) * _nm.log(kappa) - half * _LOG_2PI - _nm.log(_special.ive(half - 1, kappa))

    def _logpdf(self, x, dim, mu, kappa):
        x = _nm.asarray(x)
        if x.shape[-1] != dim:
            raise ValueError("The dimensionality of the last axis of 'x' must match the dimensionality of the von "
                             "Mises Fisher distribution.")
        _unit(x, "'x' must be unit vectors of norm 1 along last dimension.")
        # ``kappa`` times the difference keeps the density near ``mu``, where both are huge.
        return self._log_norm_factor(dim, kappa) + kappa * (_nm.einsum("i,...i->...", mu, x) - 1)

    def logpdf(self, x, mu=None, kappa=1):
        """The logarithm of the density at the unit vectors ``x``."""
        dim, mu, kappa = self._process_parameters(mu, kappa)
        return self._logpdf(x, dim, mu, kappa)

    def pdf(self, x, mu=None, kappa=1):
        """The density at the unit vectors ``x``."""
        return _nm.exp(self.logpdf(x, mu, kappa))

    def _rvs_2d(self, mu, kappa, size, random_state):
        # The sampler of numers does not end for a huge concentration, where the angle is normal.
        narrower = math.sqrt(1e15 / kappa) if kappa > 1e15 else 1.0
        angle = _nm.arctan2(mu[1], mu[0])
        angles = random_state.vonmises(angle, min(kappa, 1e15), size=size)
        if narrower != 1.0:
            angles = angle + (angles - angle) * narrower
        return _nm.stack([_nm.cos(angles), _nm.sin(angles)], axis=-1)

    def _rvs_3d(self, kappa, size, random_state):
        count = 1 if size is None else size
        u = _nm.asarray(random_state.random(count))
        if kappa < 1:
            # The sum below is close to 1.
            x = 1.0 + _nm.log1p((1.0 - u) * math.expm1(-2 * kappa)) / kappa
        else:
            x = 1.0 + _nm.log(u + (1.0 - u) * math.exp(-2 * kappa)) / kappa
        x = _nm.clip(x, -1.0, 1.0)
        across = _nm.sqrt(1.0 - _nm.square(x))
        circle = _directions(2, count, random_state)
        samples = _nm.stack([x, across * circle[..., 0], across * circle[..., 1]], axis=-1)
        return _nm.squeeze(samples) if size is None else samples

    def _rejection_sampling(self, dim, kappa, size, random_state):
        """A. T. A. Wood's (1994) rejection from a beta variable, ``1 - x = b r`` of the cosine ``x``."""
        d = dim - 1
        if size is not None:
            if not _nm.iterable(size):
                size = (size,)
            count = math.prod(int(s) for s in size)
        else:
            count = 1
        b = d / (2 * kappa + math.hypot(2 * kappa, d))
        # kappa times b, which stays finite for any kappa.
        kappa_b = d / (2 + math.hypot(2, d / kappa))
        x = _nm.zeros((count,))
        rest = _nm.zeros((count,))
        accepted = 0
        while accepted < count:
            beta = random_state.beta(d / 2, d / 2, size=count - accepted)
            r = 2 * beta / (1 - (1 - b) * beta)
            u = random_state.random(count - accepted)
            with _nm.errstate(invalid="ignore"):
                keep = (kappa_b * (2 / (1 + b) - r) + d * _nm.log((2 + (1 - b) * r) * (1 + b) / 4)) > _nm.log(u)
            r = r[keep]
            x[accepted:accepted + r.size] = 1 - b * r
            rest[accepted:accepted + r.size] = _nm.sqrt(_nm.maximum(b * r * (2 - b * r), 0))
            accepted += r.size
        across = _directions(d, count, random_state)
        samples = _nm.concatenate([x[..., None], rest[:, None] * across], axis=1)
        return samples.reshape(tuple(size) + (dim,)) if size is not None else _nm.squeeze(samples)

    def _rotate_samples(self, samples, mu, dim):
        """``samples`` about the first axis turned about ``mu``, by the reflection of LAPACK's QR of ``mu``."""
        rotation = _nm.eye(dim)
        norm_of_rest = float(_nm.linalg.norm(mu[1:]))
        if norm_of_rest:
            first = float(mu[0])
            beta = -math.copysign(math.hypot(first, norm_of_rest), first)
            v = _nm.concatenate([[1.0], mu[1:] / (first - beta)])
            rotation -= (beta - first) / beta * _nm.outer(v, v)
        sign = 1 if _nm.allclose(rotation[:, 0], mu) else -1
        return _nm.einsum("ij,...j->...i", rotation, samples) * sign

    def _rvs(self, dim, mu, kappa, size, random_state):
        _nm.empty((*(() if size is None else _nm.atleast_1d(size)), dim))
        if math.isnan(kappa):
            shape = () if size is None else tuple(int(s) for s in _nm.atleast_1d(size))
            return _nm.full((*shape, dim), _nm.nan)
        # The vectors of an infinite concentration are all mu: a huge one is as good.
        kappa = min(float(kappa), 1e300)
        if dim == 2:
            return self._rvs_2d(mu, kappa, size, random_state)
        if dim == 3:
            samples = self._rvs_3d(kappa, size, random_state)
        else:
            samples = self._rejection_sampling(dim, kappa, size, random_state)
        return self._rotate_samples(samples, mu, dim)

    def rvs(self, mu=None, kappa=1, size=1, random_state=None):
        """Random unit vectors."""
        dim, mu, kappa = self._process_parameters(mu, kappa)
        return self._rvs(dim, mu, kappa, size, self._get_random_state(random_state))

    def _entropy(self, dim, kappa):
        half = 0.5 * dim
        if kappa > 1e5 * dim:
            # ``kappa`` times what the ratio of Bessel functions is short of 1, which would cancel.
            short = (dim - 1) / 2 - (dim - 1) * (dim - 3) / (8 * kappa)
        else:
            short = kappa * (1 - _special.ive(half, kappa) / _special.ive(half - 1, kappa))
        return short - self._log_norm_factor(dim, kappa)

    def entropy(self, mu=None, kappa=1):
        """The differential entropy."""
        dim, _, kappa = self._process_parameters(mu, kappa)
        return self._entropy(dim, kappa)

    def fit(self, x):
        """``mu`` and ``kappa`` of largest likelihood for the unit vectors in the rows of ``x``."""
        x = _nm.asarray(x)
        if x.ndim != 2:
            raise ValueError("'x' must be two dimensional.")
        _unit(x, "'x' must be unit vectors of norm 1 along last dimension.")
        half = 0.5 * x.shape[-1]
        statistics = directional_stats(x)
        r = statistics.mean_resultant_length

        def excess(kappa):
            return _special.ive(half, kappa) / _special.ive(half - 1, kappa) - r

        root = _optimize.root_scalar(excess, method="brentq", bracket=(1e-8, 1e9))
        return statistics.mean_direction, root.root


vonmises_fisher = vonmises_fisher_gen()


class vonmises_fisher_frozen(multi_rv_frozen):
    def __init__(self, mu=None, kappa=1, seed=None):
        self._dist = vonmises_fisher_gen(seed)
        self.dim, self.mu, self.kappa = self._dist._process_parameters(mu, kappa)

    def logpdf(self, x):
        return self._dist._logpdf(x, self.dim, self.mu, self.kappa)

    def pdf(self, x):
        return _nm.exp(self.logpdf(x))

    def rvs(self, size=1, random_state=None):
        random_state = self._dist._get_random_state(random_state)
        return self._dist._rvs(self.dim, self.mu, self.kappa, size, random_state)

    def entropy(self):
        return self._dist._entropy(self.dim, self.kappa)


def _dirichlet_multinomial_check_parameters(alpha, n, x=None):
    alpha = _nm.asarray(alpha)
    n = _nm.asarray(n)
    if x is not None:
        try:
            x, alpha = _nm.broadcast_arrays(x, alpha)
        except ValueError as e:
            raise ValueError("`x` and `alpha` must be broadcastable.") from e
        whole = _nm.floor(x)
        if _nm.any(x < 0) or _nm.any(x != whole):
            raise ValueError("`x` must contain only non-negative integers.")
        x = whole
    if _nm.any(alpha <= 0):
        raise ValueError("`alpha` must contain only positive values.")
    whole = _nm.floor(n)
    if _nm.any(n < 0) or _nm.any(n != whole):
        raise ValueError("`n` must be a non-negative integer.")
    n = whole
    total, n = _nm.broadcast_arrays(_nm.sum(alpha, axis=-1), n)
    return (alpha, total, n) if x is None else (alpha, total, n, x)


class dirichlet_multinomial_gen(multi_rv_generic):
    """The Dirichlet-multinomial distribution of ``n`` trials whose probabilities have the Dirichlet distribution of
    ``alpha``.
    """

    def __call__(self, alpha, n, seed=None):
        return dirichlet_multinomial_frozen(alpha, n, seed=seed)

    def logpmf(self, x, alpha, n):
        """The logarithm of the probability of the counts ``x``."""
        a, total, n, x = _dirichlet_multinomial_check_parameters(alpha, n, x)
        lg = _special.loggamma
        out = _nm.asarray(lg(total) + lg(n + 1) - lg(n + total))
        out += (lg(x + a) - (lg(a) + lg(x + 1))).sum(axis=-1)
        out = _nm.where(n != x.sum(axis=-1), -_nm.inf, out)
        return out[()]

    def pmf(self, x, alpha, n):
        """The probability of the counts ``x``."""
        return _nm.exp(self.logpmf(x, alpha, n))

    def mean(self, alpha, n):
        """The mean."""
        a, total, n = _dirichlet_multinomial_check_parameters(alpha, n)
        n, total = n[..., _nm.newaxis], total[..., _nm.newaxis]
        return n * a / total

    def var(self, alpha, n):
        """The variances of the counts."""
        a, total, n = _dirichlet_multinomial_check_parameters(alpha, n)
        n, total = n[..., _nm.newaxis], total[..., _nm.newaxis]
        return n * a / total * (1 - a / total) * (n + total) / (1 + total)

    def cov(self, alpha, n):
        """The covariance matrix."""
        a, total, n = _dirichlet_multinomial_check_parameters(alpha, n)
        var = dirichlet_multinomial.var(a, n)
        n, total = n[..., _nm.newaxis, _nm.newaxis], total[..., _nm.newaxis, _nm.newaxis]
        cov = -n * (a[..., :, _nm.newaxis] * a[..., _nm.newaxis, :]) / total**2 * (n + total) / (1 + total)
        i = _nm.arange(cov.shape[-1])
        cov[..., i, i] = var
        return cov


dirichlet_multinomial = dirichlet_multinomial_gen()


class dirichlet_multinomial_frozen(multi_rv_frozen):
    def __init__(self, alpha, n, seed=None):
        self.alpha, _, self.n = _dirichlet_multinomial_check_parameters(alpha, n)
        self._dist = dirichlet_multinomial_gen(seed)

    def logpmf(self, x):
        return self._dist.logpmf(x, self.alpha, self.n)

    def pmf(self, x):
        return self._dist.pmf(x, self.alpha, self.n)

    def mean(self):
        return self._dist.mean(self.alpha, self.n)

    def var(self):
        return self._dist.var(self.alpha, self.n)

    def cov(self):
        return self._dist.cov(self.alpha, self.n)


def _as_floats(arrays):
    arrays = _nm.broadcast_arrays(*arrays)
    dtype = _nm.result_type(1.0, *(a.dtype for a in arrays))
    return [a.astype(dtype, copy=False) for a in arrays]


class normal_inverse_gamma_gen(multi_rv_generic):
    """The normal-inverse-gamma distribution of a variance ``s2``, inverse gamma of ``a`` and ``b``, and of ``x``,
    normal of mean ``mu`` and variance ``s2 / lmbda``.
    """

    def __call__(self, mu=0, lmbda=1, a=1, b=1, seed=None):
        return normal_inverse_gamma_frozen(mu, lmbda, a, b, seed=seed)

    def _points(self, x, s2, mu, lmbda, a, b):
        args = _as_floats((x, s2, mu, lmbda, a, b))
        lmbda, a, b = args[3:]
        return ~((lmbda > 0) & (a > 0) & (b > 0)), args

    def logpdf(self, x, s2, mu=0, lmbda=1, a=1, b=1):
        """The logarithm of the density at ``x`` and ``s2``."""
        # quadrature asks for one point at a time, and math is many times as fast at it as arrays are
        if (all(isinstance(v, float) for v in (x, s2, mu, lmbda, a, b))
                and s2 > 0 and lmbda > 0 and 0 < a < 1e300 and b > 0):
            d = x - mu
            return _nm.float64(0.5 * (math.log(lmbda) - math.log(2 * math.pi * s2)) + a * math.log(b) - math.lgamma(a)
                               - (a + 1) * math.log(s2) - (2 * b + lmbda * d * d) / (2 * s2))
        invalid, (x, s2, mu, lmbda, a, b) = self._points(x, s2, mu, lmbda, a, b)
        with _nm.errstate(all="ignore"):
            out = _nm.asarray(0.5 * (_nm.log(lmbda) - _nm.log(2 * _nm.pi * s2))
                              + a * _nm.log(b) - _special.gammaln(a).astype(a.dtype) - (a + 1) * _nm.log(s2)
                              - (2 * b + lmbda * (x - mu)**2) / (2 * s2))
        out = _nm.where(s2 <= 0, -_nm.inf, out)
        out = _nm.where(invalid, _nm.nan, out).astype(a.dtype)
        return out[()]

    def pdf(self, x, s2, mu=0, lmbda=1, a=1, b=1):
        """The density at ``x`` and ``s2``."""
        return _nm.exp(self.logpdf(x, s2, mu, lmbda, a, b))

    def _shapes(self, mu, lmbda, a, b):
        mu, lmbda, a, b = _as_floats((mu, lmbda, a, b))
        return ~((lmbda > 0) & (a > 0) & (b > 0)), mu, lmbda, a, b

    def mean(self, mu=0, lmbda=1, a=1, b=1):
        """The means of ``x`` and of ``s2``, NaN where ``a <= 1``."""
        invalid, mu, lmbda, a, b = self._shapes(mu, lmbda, a, b)
        invalid = invalid | ~(a > 1)
        with _nm.errstate(all="ignore"):
            x, s2 = _nm.where(invalid, _nm.nan, mu), _nm.where(invalid, _nm.nan, b / (a - 1))
        return x.astype(a.dtype)[()], s2.astype(a.dtype)[()]

    def var(self, mu=0, lmbda=1, a=1, b=1):
        """The variances of ``x`` and of ``s2``, NaN where ``a <= 1`` and ``a <= 2``."""
        invalid, mu, lmbda, a, b = self._shapes(mu, lmbda, a, b)
        with _nm.errstate(all="ignore"):
            x = _nm.where(invalid | ~(a > 1), _nm.nan, b / ((a - 1) * lmbda))
            s2 = _nm.where(invalid | ~(a > 2), _nm.nan, b**2 / ((a - 1)**2 * (a - 2)))
        return x.astype(a.dtype)[()], s2.astype(a.dtype)[()]

    def rvs(self, mu=0, lmbda=1, a=1, b=1, size=None, random_state=None):
        """Random pairs of ``x`` and ``s2``."""
        random_state = self._get_random_state(random_state)
        s2 = invgamma(a, scale=b).rvs(size=size, random_state=random_state)
        x = norm(loc=mu, scale=(s2 / lmbda)**0.5).rvs(size=size, random_state=random_state)
        dtype = _nm.result_type(1.0, mu, lmbda, a, b)
        return x.astype(dtype), s2.astype(dtype)


normal_inverse_gamma = normal_inverse_gamma_gen()


class normal_inverse_gamma_frozen(multi_rv_frozen):
    def __init__(self, mu=0, lmbda=1, a=1, b=1, seed=None):
        self._dist = normal_inverse_gamma_gen(seed)
        self._shapes = mu, lmbda, a, b

    def logpdf(self, x, s2):
        return self._dist.logpdf(x, s2, *self._shapes)

    def pdf(self, x, s2):
        return self._dist.pdf(x, s2, *self._shapes)

    def mean(self):
        return self._dist.mean(*self._shapes)

    def var(self):
        return self._dist.var(*self._shapes)

    def rvs(self, size=None, random_state=None):
        return self._dist.rvs(*self._shapes, size=size, random_state=random_state)
