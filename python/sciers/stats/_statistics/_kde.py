"""Gaussian kernel density estimation.

Follows ``scipy/stats/_kde.py``; see ``crates/sciers/THIRD_PARTY.md``.
"""

import math
import types

import numers as _nm

from ... import linalg as _linalg
from ... import special as _special
from . import _axis

__all__ = ["gaussian_kde"]


class gaussian_kde:
    """An estimate of a density from samples, the columns of ``dataset``: a normal distribution about each, whose
    covariance is that of the data scaled by a bandwidth factor.
    """

    __class_getitem__ = classmethod(types.GenericAlias)

    def __init__(self, dataset, bw_method=None, weights=None):
        self.dataset = _nm.atleast_2d(_nm.asarray(dataset))
        if not self.dataset.size > 1:
            raise ValueError("`dataset` input should have multiple elements.")
        self.d, self.n = self.dataset.shape
        if weights is not None:
            self._weights = _nm.atleast_1d(weights).astype(float)
            self._weights /= self._weights.sum()
            if self.weights.ndim != 1:
                raise ValueError("`weights` input should be one-dimensional.")
            if len(self._weights) != self.n:
                raise ValueError("`weights` input should be of length n")
            self._neff = 1 / _nm.vecdot(self._weights, self._weights)
        if self.d > self.n:
            raise ValueError(
                "Number of dimensions is greater than number of samples. This results in a singular data covariance "
                "matrix, which cannot be treated using the algorithms implemented in `gaussian_kde`. Note that "
                "`gaussian_kde` interprets each *column* of `dataset` to be a point; consider transposing the input "
                "to `dataset`.")
        try:
            self.set_bandwidth(bw_method=bw_method)
        except _nm.linalg.LinAlgError as e:
            raise _linalg.LinAlgError(
                "The data appears to lie in a lower-dimensional subspace of the space in which it is expressed. This "
                "has resulted in a singular data covariance matrix, which cannot be treated using the algorithms "
                "implemented in `gaussian_kde`. Consider performing principal component analysis / dimensionality "
                "reduction and using `gaussian_kde` with the transformed data.") from e

    def _points(self, points):
        points = _nm.atleast_2d(_nm.asarray(points))
        d, m = points.shape
        if d != self.d:
            if d == 1 and m == self.d:
                return points.reshape(self.d, 1)
            raise ValueError(f"points have dimension {d}, dataset has dimension {self.d}")
        return points

    def _estimate(self, points, log):
        points = self._points(points)
        dtype = _nm.result_type(self.covariance.dtype, points.dtype, _nm.float32)
        out = _axis._rs.kernel_estimate(self.dataset.T, self.weights, points.T, self.cho_cov, log)
        return out.astype(dtype)

    def evaluate(self, points):
        """The estimated density at ``points``, whose columns are the points."""
        return self._estimate(points, False)

    __call__ = evaluate

    def pdf(self, x):
        """:meth:`evaluate`."""
        return self.evaluate(x)

    def logpdf(self, x):
        """The logarithm of the estimated density."""
        return self._estimate(x, True)

    def integrate_gaussian(self, mean, cov):
        """The integral of the estimate times the normal density of ``mean`` and ``cov``."""
        mean = _nm.atleast_1d(_nm.squeeze(mean))
        cov = _nm.atleast_2d(cov)
        if mean.shape != (self.d,):
            raise ValueError(f"mean does not have dimension {self.d}")
        if cov.shape != (self.d, self.d):
            raise ValueError(f"covariance does not have dimension {self.d}")
        factor = _linalg.cholesky(self.covariance + cov, lower=True)
        return _axis._rs.kernel_estimate(self.dataset.T, self.weights, mean[None, :], factor, False)[0]

    def integrate_box_1d(self, low, high):
        """The integral of a one-dimensional estimate from ``low`` to ``high``."""
        if self.d != 1:
            raise ValueError("integrate_box_1d() only handles 1D pdfs")
        std = _nm.sqrt(self.covariance).ravel()[0]
        below = _special.ndtr(((high - self.dataset) / std).ravel())
        return _nm.vecdot(self.weights, below - _special.ndtr(((low - self.dataset) / std).ravel()))

    def integrate_box(self, low_bounds, high_bounds, maxpts=None, *, rng=None):
        """The integral over a box. Not implemented yet in more than one dimension."""
        if self.d != 1:
            raise NotImplementedError("integrate_box of more than one dimension is not implemented yet")
        return self.integrate_box_1d(low_bounds, high_bounds)

    def integrate_kde(self, other):
        """The integral of the product of two estimates."""
        if other.d != self.d:
            raise ValueError("KDEs are not the same dimensionality")
        small, large = (other, self) if other.n < self.n else (self, other)
        factor = _linalg.cholesky(small.covariance + large.covariance, lower=True)
        values = _axis._rs.kernel_estimate(large.dataset.T, large.weights, small.dataset.T, factor, False)
        return _nm.vecdot(values, small.weights)

    def resample(self, size=None, seed=None):
        """``size`` new points from the estimate, as columns."""
        if size is None:
            size = int(self.neff)
        if seed is None:
            random = _nm.random.mtrand._rand
        elif isinstance(seed, (int, _nm.integer)):
            random = _nm.random.RandomState(seed)
        else:
            random = seed
        noise = _nm.asarray(random.multivariate_normal(_nm.zeros((self.d,), float), self.covariance, size=size)).T
        indices = _nm.asarray(random.choice(self.n, size=size, p=self.weights))
        return self.dataset[:, indices] + noise

    def scotts_factor(self):
        """Scott's rule, ``neff**(-1 / (d + 4))``."""
        return _nm.power(self.neff, -1.0 / (self.d + 4))

    def silverman_factor(self):
        """Silverman's rule, ``(neff * (d + 2) / 4)**(-1 / (d + 4))``."""
        return _nm.power(self.neff * (self.d + 2.0) / 4.0, -1.0 / (self.d + 4))

    covariance_factor = scotts_factor

    def set_bandwidth(self, bw_method=None):
        """Sets the bandwidth factor: ``'scott'``, ``'silverman'``, a number or a function of the estimate."""
        if bw_method is None:
            pass
        elif isinstance(bw_method, str) and bw_method == "scott":
            self.covariance_factor = self.scotts_factor
        elif isinstance(bw_method, str) and bw_method == "silverman":
            self.covariance_factor = self.silverman_factor
        elif _nm.isscalar(bw_method) and not isinstance(bw_method, str):
            self._bw_method = "use constant"
            self.covariance_factor = lambda: bw_method
        elif callable(bw_method):
            self._bw_method = bw_method
            self.covariance_factor = lambda: self._bw_method(self)
        else:
            raise ValueError("`bw_method` should be 'scott', 'silverman', a scalar or a callable.")
        self._compute_covariance()

    def _data_statistics(self):
        data = self.dataset.astype(_nm.result_type(self.dataset.dtype, _nm.float64))
        return _nm.atleast_2d(_nm.cov(data, rowvar=True, bias=False, aweights=self.weights))

    def _compute_covariance(self):
        self.factor = self.covariance_factor()
        if not hasattr(self, "_data_cho_cov"):
            self._data_covariance = self._data_statistics()
            self._data_cho_cov = _linalg.cholesky(self._data_covariance, lower=True)
        self.covariance = self._data_covariance * self.factor**2
        self.cho_cov = (self._data_cho_cov * self.factor).astype(_nm.float64)
        self.log_det = 2 * _nm.log(_nm.diag(self.cho_cov * math.sqrt(2 * math.pi))).sum()

    @property
    def inv_cov(self):
        self.factor = self.covariance_factor()
        self._data_covariance = self._data_statistics()
        return _linalg.inv(self._data_covariance) / self.factor**2

    def marginal(self, dimensions):
        """The estimate of the distribution of the dimensions ``dimensions`` alone."""
        dims = _nm.array(_nm.atleast_1d(dimensions))
        if dims.dtype.kind not in "iu":
            raise ValueError("Elements of `dimensions` must be integers - the indices of the marginal variables being "
                             "retained.")
        n = len(self.dataset)
        original = dims.copy()
        dims[dims < 0] = n + dims[dims < 0]
        if len(_nm.unique(dims)) != len(dims):
            raise ValueError("All elements of `dimensions` must be unique.")
        invalid = (dims < 0) | (dims >= n)
        if invalid.any():
            raise ValueError(f"Dimensions {original[invalid]} are invalid for a distribution in {n} dimensions.")
        return gaussian_kde(self.dataset[dims], bw_method=self.covariance_factor(), weights=self.weights)

    @property
    def weights(self):
        try:
            return self._weights
        except AttributeError:
            self._weights = _nm.ones(self.n) / self.n
            return self._weights

    @property
    def neff(self):
        try:
            return self._neff
        except AttributeError:
            self._neff = 1 / _nm.vecdot(self.weights, self.weights)
            return self._neff
