"""The multivariate normal and Student's t distributions, and what the multivariate distributions share.

Follows ``scipy/stats/_multivariate.py``; see ``crates/sciers/THIRD_PARTY.md``. The probabilities of boxes are
integrated in ``sciers::stats::distributions::multivariate``.
"""

import math
import types

import numers as _nm

from ... import _sciers
from ... import linalg as _linalg
from ... import special as _special
from . import _covariance
from ._covariance import _eigvalsh_to_eps
from ._infrastructure import _check_random_state

_core = _sciers._stats_distributions

__all__ = ["multivariate_normal", "multivariate_t"]

_LOG_2PI = math.log(2 * math.pi)


def _squeeze_output(out):
    out = out.squeeze()
    if out.ndim == 0:
        out = out[()]
    return out


class _PSD:
    """The factors of a symmetric positive semidefinite matrix ``M``: ``U`` with ``U @ U.T`` its pseudo-inverse,
    its ``rank``, the logarithm ``log_pdet`` of the product of its eigenvalues that are not zero, and ``V``, which
    spans what it takes to zero.
    """

    def __init__(self, M, cond=None, rcond=None, lower=True, check_finite=True, allow_singular=True):
        self._M = _nm.asarray(M)
        s, u = _linalg.eigh(M, lower=lower, check_finite=check_finite)
        eps = _eigvalsh_to_eps(s, cond, rcond)
        if _nm.min(s) < -eps:
            raise ValueError("The input matrix must be symmetric positive semidefinite.")
        kept = s > eps
        d = s[kept]
        if len(d) < len(s) and not allow_singular:
            raise _nm.linalg.LinAlgError("When `allow_singular is False`, the input matrix must be symmetric "
                                         "positive definite.")
        zero = abs(s) <= eps
        inverse = _nm.where(zero, 0.0, 1 / _nm.where(zero, 1.0, s))
        self.eps = 1e3 * eps
        self.V = u[:, ~kept]
        self.rank = len(d)
        self.U = u * _nm.sqrt(inverse)
        self.log_pdet = _nm.sum(_nm.log(d))
        self._pinv = None

    def _support_mask(self, x):
        return _nm.linalg.norm(x @ self.V, axis=-1) < self.eps

    @property
    def pinv(self):
        if self._pinv is None:
            self._pinv = _nm.dot(self.U, self.U.T)
        return self._pinv


class multi_rv_generic:
    """What the multivariate distributions share: a generator of random numbers."""

    def __init__(self, seed=None):
        super().__init__()
        self._random_state = _check_random_state(seed)

    @property
    def random_state(self):
        """The generator that ``rvs`` draws from."""
        return self._random_state

    @random_state.setter
    def random_state(self, seed):
        self._random_state = _check_random_state(seed)

    def _get_random_state(self, random_state):
        return self._random_state if random_state is None else _check_random_state(random_state)


def _given(values, *arguments):
    """``values``, whatever the arguments: what a frozen distribution has in place of checking its parameters
    again. A ``functools.partial`` of it can be pickled.
    """
    return values


class multi_rv_frozen:
    """A multivariate distribution with its parameters."""

    __class_getitem__ = classmethod(types.GenericAlias)

    @property
    def random_state(self):
        return self._dist._random_state

    @random_state.setter
    def random_state(self, seed):
        self._dist._random_state = _check_random_state(seed)


def _marginal_dimensions(dimensions, ndim):
    """The indices of the variables kept of ``ndim``, checked."""
    dims = _nm.atleast_1d(_nm.array(dimensions, copy=True))
    if len(dims) == 0:
        raise ValueError("Cannot marginalize all dimensions.")
    if not _nm.issubdtype(dims.dtype, _nm.integer):
        raise ValueError("Elements of `dimensions` must be integers - the indices of the marginal variables "
                         "being retained.")
    given = dims.copy()
    dims[dims < 0] += ndim
    if len(_nm.unique(dims)) != len(dims):
        raise ValueError("All elements of `dimensions` must be unique.")
    invalid = (dims < 0) | (dims >= ndim)
    if _nm.any(invalid):
        raise ValueError(f"Dimensions {given[invalid]} are invalid for a distribution in {ndim} dimensions.")
    return dims


def _process_quantiles(x, dim):
    """The points ``x`` with the variables along the last axis."""
    x = _nm.asarray(x, dtype=float)
    if x.ndim == 0:
        return x[_nm.newaxis]
    if x.ndim == 1:
        return x[:, _nm.newaxis] if dim == 1 else x[_nm.newaxis, :]
    return x


def _location_and_matrix(dim, location, matrix, names):
    """``location`` as a vector of length ``dim`` and ``matrix`` as a square one; ``names`` are theirs in messages."""
    if dim == 1:
        location = location.reshape(1)
        matrix = matrix.reshape(1, 1)
    if location.ndim != 1 or location.shape[0] != dim:
        raise ValueError(f"Array '{names[0]}' must be a vector of length {dim}.")
    if matrix.ndim == 0:
        matrix = matrix * _nm.eye(dim)
    elif matrix.ndim == 1:
        matrix = _nm.diag(matrix)
    elif matrix.ndim == 2 and matrix.shape != (dim, dim):
        rows, cols = matrix.shape
        if rows != cols:
            raise ValueError(f"Array 'cov' must be square if it is two dimensional, but cov.shape = {matrix.shape}.")
        raise ValueError(f"Dimension mismatch: array 'cov' is of shape {matrix.shape}, but '{names[0]}' is a vector "
                         f"of length {len(location)}.")
    elif matrix.ndim > 2:
        raise ValueError(f"Array 'cov' must be at most two-dimensional, but cov.ndim = {matrix.ndim}")
    return dim, location, matrix


def _box(x, mean, matrix, df, lower_limit, tolerance, points, rng):
    """The probability between ``lower_limit`` and each point of ``x``; where the limit is above the point, the sign
    changes.
    """
    lower = _nm.full(mean.shape, -_nm.inf) if lower_limit is None else lower_limit
    b, a = _nm.broadcast_arrays(x, lower)
    b, a = b - mean, a - mean
    swap = b < a
    signs = (-1.0)**(swap.sum(axis=-1))
    a, b = a.copy(), b.copy()
    a[swap], b[swap] = b[swap], a[swap]
    n = x.shape[-1]
    low = _nm.ascontiguousarray(a.reshape(-1, n), dtype=float)
    high = _nm.ascontiguousarray(b.reshape(-1, n), dtype=float)
    if matrix.shape != (n, n):
        raise ValueError("expected integration boundaries the same dimensions as the covariance matrix")

    def draw(count):
        return _nm.ascontiguousarray(rng.random(size=count), dtype=float)

    matrix = _nm.ascontiguousarray(matrix, dtype=float)
    values = _core.probabilities(matrix, low, high, df, float(tolerance), points, draw)
    return _squeeze_output(values.reshape(b.shape[:-1]) * signs)


def _integer_points(points, default):
    """``maxpts`` as a whole number; ``default`` where none is given."""
    if not points:
        return default
    return 0 if points <= 0 else math.ceil(min(points, 2**62))


class multivariate_normal_gen(multi_rv_generic):
    """The multivariate normal distribution of mean ``mean`` and covariance ``cov``, a number, the diagonal, a
    matrix or a ``Covariance``.

    ``cdf`` and ``logcdf`` in three or more dimensions integrate over random lattices, to the absolute error
    ``abseps`` or until ``maxpts`` points.
    """

    def __call__(self, mean=None, cov=1, allow_singular=False, seed=None, **kwds):
        return multivariate_normal_frozen(mean, cov, allow_singular=allow_singular, seed=seed, **kwds)

    def _process_parameters(self, mean, cov, allow_singular=True):
        """The dimension, the mean and the ``Covariance``."""
        if isinstance(cov, _covariance.Covariance):
            dim = cov.shape[-1]
            mean = _nm.array([0.0]) if mean is None else mean
            try:
                mean = _nm.broadcast_to(mean, dim)
            except ValueError as e:
                raise ValueError(f"`cov` represents a covariance matrix in {dim} dimensions,and so `mean` must be "
                                 f"broadcastable to shape {(dim,)}") from e
            return dim, mean, cov
        dim, mean, cov = self._process_parameters_psd(None, mean, cov)
        return dim, mean, _covariance.CovViaPSD(_PSD(cov, allow_singular=allow_singular))

    def _process_parameters_psd(self, dim, mean, cov):
        if dim is None:
            if mean is None:
                if cov is None:
                    dim = 1
                else:
                    cov = _nm.asarray(cov, dtype=float)
                    dim = 1 if cov.ndim < 2 else cov.shape[0]
            else:
                mean = _nm.asarray(mean, dtype=float)
                dim = mean.size
        elif not _nm.isscalar(dim):
            raise ValueError("Dimension of random variable must be a scalar.")
        mean = _nm.asarray(_nm.zeros(dim) if mean is None else mean, dtype=float)
        cov = _nm.asarray(1.0 if cov is None else cov, dtype=float)
        return _location_and_matrix(dim, mean, cov, ("mean",))

    def _process_quantiles(self, x, dim):
        return _process_quantiles(x, dim)

    def _logpdf(self, x, mean, cov_object):
        maha = _nm.sum(_nm.square(cov_object.whiten(x - mean)), axis=-1)
        # Arithmetic on the scalars of numers costs more than on floats.
        return -0.5 * (float(cov_object.rank) * _LOG_2PI + float(cov_object.log_pdet) + maha)

    def _log_density(self, x, dim, mean, cov_object):
        """The logarithm of the density, ``-inf`` outside the support of a singular covariance."""
        x = self._process_quantiles(x, dim)
        out = _nm.asarray(self._logpdf(x, mean, cov_object))
        if _nm.any(cov_object.rank < dim):
            out = _nm.where(cov_object._support_mask(x - mean), out, -_nm.inf)
        return _squeeze_output(out)

    def logpdf(self, x, mean=None, cov=1, allow_singular=False):
        """The logarithm of the density at ``x``."""
        return self._log_density(x, *self._process_parameters(mean, cov, allow_singular))

    def pdf(self, x, mean=None, cov=1, allow_singular=False):
        """The density at ``x``."""
        return _nm.exp(self.logpdf(x, mean, cov, allow_singular))

    def cdf(self, x, mean=None, cov=1, allow_singular=False, maxpts=None, abseps=1e-5, releps=1e-5, *,
            lower_limit=None, rng=None):
        """The probability that each variable is at most that of ``x``, and above ``lower_limit``."""
        dim, mean, cov_object = self._process_parameters(mean, cov, allow_singular)
        x = self._process_quantiles(x, dim)
        maxpts = _integer_points(maxpts, 1000000 * dim)
        rng = self._get_random_state(rng)
        return _box(x, mean, cov_object.covariance, None, lower_limit, abseps, maxpts, rng)

    def logcdf(self, x, mean=None, cov=1, allow_singular=False, maxpts=None, abseps=1e-5, releps=1e-5, *,
               lower_limit=None, rng=None):
        """The logarithm of ``cdf``."""
        cdf = self.cdf(x, mean, cov, allow_singular, maxpts, abseps, releps, lower_limit=lower_limit, rng=rng)
        return _log_of_probability(cdf)

    def rvs(self, mean=None, cov=1, size=1, random_state=None):
        """Random vectors of the distribution."""
        _, mean, cov_object = self._process_parameters(mean, cov)
        random_state = self._get_random_state(random_state)
        if isinstance(cov_object, _covariance.CovViaPSD):
            return _squeeze_output(random_state.multivariate_normal(mean, cov_object.covariance, size))
        size = size or ()
        if not _nm.iterable(size):
            size = (size,)
        x = random_state.normal(size=tuple(size) + (cov_object.shape[-1],))
        return mean + cov_object.colorize(x)

    def entropy(self, mean=None, cov=1):
        """The differential entropy."""
        _, mean, cov_object = self._process_parameters(mean, cov)
        return 0.5 * (cov_object.rank * (_LOG_2PI + 1) + cov_object.log_pdet)

    def fit(self, x, fix_mean=None, fix_cov=None):
        """The mean and covariance of largest likelihood for the rows of ``x``, keeping what is given."""
        x = _nm.asarray(x)
        if x.ndim != 2:
            raise ValueError("`x` must be two-dimensional.")
        n_vectors, dim = x.shape
        if fix_mean is not None:
            fix_mean = _nm.atleast_1d(fix_mean)
            if fix_mean.shape != (dim,):
                raise ValueError("`fix_mean` must be a one-dimensional array the same length as the dimensionality "
                                 "of the vectors `x`.")
            mean = fix_mean
        else:
            mean = x.mean(axis=0)
        if fix_cov is not None:
            fix_cov = _nm.atleast_2d(fix_cov)
            if fix_cov.shape != (dim, dim):
                raise ValueError("`fix_cov` must be a two-dimensional square array of same side length as the "
                                 "dimensionality of the vectors `x`.")
            s = _linalg.eigh(fix_cov, lower=True, check_finite=True)[0]
            if _nm.min(s) < -_eigvalsh_to_eps(s):
                raise ValueError("`fix_cov` must be symmetric positive semidefinite.")
            cov = fix_cov
        else:
            centered = x - mean
            cov = centered.T @ centered / n_vectors
        return mean, cov

    def marginal(self, dimensions, mean=None, cov=1, allow_singular=False):
        """The distribution of the variables ``dimensions`` alone."""
        n, mean, cov_object = self._process_parameters(mean, cov, allow_singular)
        dims = _marginal_dimensions(dimensions, n)
        cov = cov_object.covariance[_nm.ix_(dims, dims)]
        return multivariate_normal_frozen(mean[dims], cov, allow_singular)


def _log_of_probability(cdf):
    """The logarithm of a probability, complex where the limits were exchanged."""
    cdf = cdf + 0j if _nm.any(cdf < 0) else cdf
    return _nm.log(cdf)


multivariate_normal = multivariate_normal_gen()


class multivariate_normal_frozen(multi_rv_frozen):
    def __init__(self, mean=None, cov=1, allow_singular=False, seed=None, maxpts=None, abseps=1e-5, releps=1e-5):
        self._dist = multivariate_normal_gen(seed)
        self.dim, self.mean, self.cov_object = self._dist._process_parameters(mean, cov, allow_singular)
        self.allow_singular = allow_singular or self.cov_object._allow_singular
        self.maxpts = _integer_points(maxpts, 1000000 * self.dim)
        self.abseps = abseps
        self.releps = releps

    @property
    def cov(self):
        return self.cov_object.covariance

    def logpdf(self, x):
        return self._dist._log_density(x, self.dim, self.mean, self.cov_object)

    def pdf(self, x):
        return _nm.exp(self.logpdf(x))

    def logcdf(self, x, *, lower_limit=None, rng=None):
        return _log_of_probability(self.cdf(x, lower_limit=lower_limit, rng=rng))

    def cdf(self, x, *, lower_limit=None, rng=None):
        x = self._dist._process_quantiles(x, self.dim)
        rng = self._dist._get_random_state(rng)
        return _box(x, self.mean, self.cov_object.covariance, None, lower_limit, self.abseps, self.maxpts, rng)

    def rvs(self, size=1, random_state=None):
        return self._dist.rvs(self.mean, self.cov_object, size, random_state)

    def entropy(self):
        return 0.5 * (self.cov_object.rank * (_LOG_2PI + 1) + self.cov_object.log_pdet)

    def marginal(self, dimensions):
        return self._dist.marginal(dimensions, self.mean, self.cov_object, self.allow_singular)


class multivariate_t_gen(multi_rv_generic):
    """The multivariate Student's t distribution of location ``loc``, shape matrix ``shape`` and ``df`` degrees of
    freedom; with infinite ``df`` it is the normal distribution.

    ``cdf`` integrates over ``maxpts`` points of random lattices.
    """

    def __call__(self, loc=None, shape=1, df=1, allow_singular=False, seed=None):
        if df == _nm.inf:
            return multivariate_normal_frozen(mean=loc, cov=shape, allow_singular=allow_singular, seed=seed)
        return multivariate_t_frozen(loc=loc, shape=shape, df=df, allow_singular=allow_singular, seed=seed)

    def pdf(self, x, loc=None, shape=1, df=1, allow_singular=False):
        """The density at ``x``."""
        dim, loc, shape, df = self._process_parameters(loc, shape, df)
        x = self._process_quantiles(x, dim)
        info = _PSD(shape, allow_singular=allow_singular)
        return _nm.exp(self._logpdf(x, loc, info, df, dim))

    def logpdf(self, x, loc=None, shape=1, df=1):
        """The logarithm of the density at ``x``."""
        dim, loc, shape, df = self._process_parameters(loc, shape, df)
        x = self._process_quantiles(x, dim)
        return self._logpdf(x, loc, _PSD(shape), df, dim)

    def _logpdf(self, x, loc, info, df, dim):
        if df == _nm.inf:
            return _squeeze_output(_nm.asarray(multivariate_normal._logpdf(x, loc, _covariance.CovViaPSD(info))))
        maha = _nm.square(_nm.dot(x - loc, info.U)).sum(axis=-1)
        t = 0.5 * (df + dim)
        # gammaln(t) - gammaln(df / 2), without the digits that the two lose for many degrees of freedom.
        ratio = _special.gammaln(dim / 2) - _special.betaln(df / 2, dim / 2)
        constant = ratio - dim / 2.0 * _nm.log(df * _nm.pi) - 0.5 * info.log_pdet
        return _squeeze_output(_nm.asarray(constant - t * _nm.log1p(maha / df)))

    def _cdf(self, x, loc, shape, df, dim, maxpts=None, lower_limit=None, random_state=None):
        rng = self._get_random_state(random_state)
        x = self._process_quantiles(x, dim)
        if df == _nm.inf:
            points = _integer_points(maxpts, 1000000 * dim)
            return _box(x, loc, shape, None, lower_limit, 1e-5, points, rng)
        points = _integer_points(maxpts, 1000 * dim)
        return _box(x, loc, shape, float(df), lower_limit, 0.0, points, rng)

    def cdf(self, x, loc=None, shape=1, df=1, allow_singular=False, *, maxpts=None, lower_limit=None,
            random_state=None):
        """The probability that each variable is at most that of ``x``, and above ``lower_limit``."""
        dim, loc, shape, df = self._process_parameters(loc, shape, df)
        shape = _PSD(shape, allow_singular=allow_singular)._M
        return self._cdf(x, loc, shape, df, dim, maxpts, lower_limit, random_state)

    def _entropy(self, dim, df=1, shape=1):
        if df == _nm.inf:
            return multivariate_normal(None, cov=shape).entropy()
        shape_term = 0.5 * _PSD(shape).log_pdet
        if df >= dim * 100 * 4 / (math.log(dim) + 1):
            # An expansion in 1/df, where the difference of the two terms below would cancel.
            normal = 0.5 * (_LOG_2PI + 1)
            return (dim * normal + dim / df - dim * (dim - 2) * df**-2.0 / 4 + dim**2 * (dim - 2) * df**-3.0 / 6
                    + dim * (-3 * dim**3 + 8 * dim**2 - 8) * df**-4.0 / 24
                    + dim**2 * (3 * dim**3 - 10 * dim**2 + 16) * df**-5.0 / 30 + shape_term)
        halfsum, half_df = 0.5 * (dim + df), 0.5 * df
        return (-_special.gammaln(halfsum) + _special.gammaln(half_df) + 0.5 * dim * _nm.log(df * _nm.pi)
                + halfsum * (_special.psi(halfsum) - _special.psi(half_df)) + shape_term)

    def entropy(self, loc=None, shape=1, df=1):
        """The differential entropy."""
        dim, _, shape, df = self._process_parameters(None, shape, df)
        return self._entropy(dim, df, shape)

    def rvs(self, loc=None, shape=1, df=1, size=1, random_state=None):
        """Random vectors of the distribution."""
        dim, loc, shape, df = self._process_parameters(loc, shape, df)
        rng = self._get_random_state(random_state)
        x = _nm.ones(size) if _nm.isinf(df) else rng.chisquare(df, size=size) / df
        z = rng.multivariate_normal(_nm.zeros(dim), shape, size=size)
        return _squeeze_output(loc + z / _nm.sqrt(x)[..., None])

    def _process_quantiles(self, x, dim):
        return _process_quantiles(x, dim)

    def _process_parameters(self, loc, shape, df):
        if loc is None:
            shape = _nm.asarray(1.0 if shape is None else shape, dtype=float)
            dim = 1 if shape.ndim < 2 else shape.shape[0]
            loc = _nm.zeros(dim)
        else:
            loc = _nm.asarray(loc, dtype=float)
            dim = loc.size
            shape = _nm.eye(dim) if shape is None else _nm.asarray(shape, dtype=float)
        dim, loc, shape = _location_and_matrix(dim, loc, shape, ("loc",))
        if df is None:
            df = 1
        elif df <= 0:
            raise ValueError("'df' must be greater than zero.")
        elif _nm.isnan(df):
            raise ValueError("'df' is 'nan' but must be greater than zero or 'np.inf'.")
        return dim, loc, shape, df

    def marginal(self, dimensions, loc=None, shape=1, df=1, allow_singular=False):
        """The distribution of the variables ``dimensions`` alone."""
        n, loc, shape, df = self._process_parameters(loc, shape, df)
        dims = _marginal_dimensions(dimensions, n)
        return multivariate_t_frozen(loc[dims], shape[_nm.ix_(dims, dims)], df, allow_singular)


class multivariate_t_frozen(multi_rv_frozen):
    def __init__(self, loc=None, shape=1, df=1, allow_singular=False, seed=None):
        self._dist = multivariate_t_gen(seed)
        self.dim, self.loc, self.shape, self.df = self._dist._process_parameters(loc, shape, df)
        self.shape_info = _PSD(self.shape, allow_singular=allow_singular)
        self.allow_singular = allow_singular

    def logpdf(self, x):
        x = self._dist._process_quantiles(x, self.dim)
        return self._dist._logpdf(x, self.loc, self.shape_info, self.df, self.dim)

    def cdf(self, x, *, maxpts=None, lower_limit=None, random_state=None):
        return self._dist._cdf(x, self.loc, self.shape, self.df, self.dim, maxpts, lower_limit, random_state)

    def pdf(self, x):
        return _nm.exp(self.logpdf(x))

    def rvs(self, size=1, random_state=None):
        return self._dist.rvs(loc=self.loc, shape=self.shape, df=self.df, size=size, random_state=random_state)

    def entropy(self):
        return self._dist._entropy(self.dim, self.df, self.shape)

    def marginal(self, dimensions):
        return self._dist.marginal(dimensions, self.loc, self.shape, self.df, self.allow_singular)


multivariate_t = multivariate_t_gen()
