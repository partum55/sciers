"""``Covariance``, a covariance matrix in one of the forms in which the normal distribution can use it.

Follows ``scipy/stats/_covariance.py``; see ``crates/sciers/THIRD_PARTY.md``.
"""

import functools
import types

import numers as _nm

from ... import linalg as _linalg

__all__ = ["Covariance"]


def _eigvalsh_to_eps(spectrum, cond=None, rcond=None):
    """The size below which an eigenvalue of ``spectrum`` counts as zero."""
    if rcond is not None:
        cond = rcond
    if cond in [None, -1]:
        kind = spectrum.dtype.char.lower()
        cond = {"f": 1e3, "d": 1e6}[kind] * _nm.finfo(kind).eps
    return cond * _nm.max(abs(spectrum))


def _is_real(a):
    return _nm.issubdtype(a.dtype, _nm.integer) or _nm.issubdtype(a.dtype, _nm.floating)


def _square(a, name):
    a = _nm.atleast_2d(a)
    m, n = a.shape[-2:]
    if m != n or a.ndim != 2 or not _is_real(a):
        raise ValueError(f"The input `{name}` must be a square, two-dimensional array of real numbers.")
    return a


def _vector(a, name):
    a = _nm.atleast_1d(a)
    if a.ndim != 1 or not _is_real(a):
        raise ValueError(f"The input `{name}` must be a one-dimensional array of real numbers.")
    return a


def _scale(x, d):
    """``x`` times the diagonal matrix of ``d``."""
    return x * d if x.ndim < 2 else x * _nm.expand_dims(d, -2)


def _triangular(factor, x, lower):
    """The solutions ``y`` of ``factor y = x`` for the last axis of ``x``."""
    flat = x.T.reshape(x.T.shape[0], -1)
    return _linalg.solve_triangular(factor, flat, lower=lower).reshape(x.T.shape).T


class Covariance:
    """A covariance matrix, made by one of the class methods ``from_diagonal``, ``from_precision``,
    ``from_cholesky`` and ``from_eigendecomposition``.

    ``whiten`` takes the points of a distribution of this covariance to points of uncorrelated variables of variance
    one, and ``colorize`` does the reverse; ``log_pdet`` is the logarithm of the product of the eigenvalues that are
    not zero, ``rank`` their number.
    """

    __class_getitem__ = classmethod(types.GenericAlias)

    def __init__(self):
        raise NotImplementedError("The `Covariance` class cannot be instantiated directly. Please use one of the "
                                  "factory methods (e.g. `Covariance.from_diagonal`).")

    @staticmethod
    def from_diagonal(diagonal):
        """The covariance with the variances ``diagonal`` and no correlations."""
        return CovViaDiagonal(diagonal)

    @staticmethod
    def from_precision(precision, covariance=None):
        """The covariance whose inverse is ``precision``, a positive definite matrix."""
        return CovViaPrecision(precision, covariance)

    @staticmethod
    def from_cholesky(cholesky):
        """The covariance ``L @ L.T`` of the lower triangular ``cholesky``."""
        return CovViaCholesky(cholesky)

    @staticmethod
    def from_eigendecomposition(eigendecomposition):
        """The covariance of the eigenvalues and eigenvectors ``eigendecomposition``."""
        return CovViaEigendecomposition(eigendecomposition)

    def whiten(self, x):
        """The points ``x``, along the last axis, with their covariance taken out of them."""
        return self._whiten(_nm.asarray(x))

    def colorize(self, x):
        """The points ``x`` of uncorrelated variables of variance one, given this covariance."""
        return self._colorize(_nm.asarray(x))

    @property
    def log_pdet(self):
        return _nm.array(self._log_pdet, dtype=float)[()]

    @property
    def rank(self):
        return _nm.array(self._rank, dtype=int)[()]

    @property
    def covariance(self):
        """The matrix itself."""
        return self._covariance

    @property
    def shape(self):
        return self._shape


class CovViaPrecision(Covariance):
    def __init__(self, precision, covariance=None):
        precision = _square(precision, "precision")
        if covariance is not None:
            covariance = _square(covariance, "covariance")
            if precision.shape != covariance.shape:
                raise ValueError("`precision.shape` must equal `covariance.shape`.")
        self._chol_P = _nm.linalg.cholesky(precision)
        self._log_pdet = -2 * _nm.log(_nm.diag(self._chol_P)).sum(axis=-1)
        self._rank = precision.shape[-1]
        self._precision = precision
        self._cov_matrix = covariance
        self._shape = precision.shape
        self._allow_singular = False

    def _whiten(self, x):
        return x @ self._chol_P

    @functools.cached_property
    def _covariance(self):
        if self._cov_matrix is not None:
            return self._cov_matrix
        return _linalg.cho_solve((self._chol_P, True), _nm.eye(self._shape[-1]))

    def _colorize(self, x):
        return _triangular(self._chol_P.T, x, lower=False)


class CovViaDiagonal(Covariance):
    def __init__(self, diagonal):
        diagonal = _vector(diagonal, "diagonal")
        zero = diagonal <= 0
        positive = _nm.array(diagonal, dtype=_nm.float64)
        positive[zero] = 1
        self._log_pdet = _nm.sum(_nm.log(positive), axis=-1)
        reciprocals = 1 / _nm.sqrt(positive)
        reciprocals[zero] = 0
        self._sqrt_diagonal = _nm.sqrt(diagonal)
        self._LP = reciprocals
        self._rank = positive.shape[-1] - zero.sum(axis=-1)
        self._covariance = _nm.diag(diagonal)
        self._i_zero = zero
        self._shape = self._covariance.shape
        self._allow_singular = True

    def _whiten(self, x):
        return _scale(x, self._LP)

    def _colorize(self, x):
        return _scale(x, self._sqrt_diagonal)

    def _support_mask(self, x):
        return ~_nm.any(_scale(x, self._i_zero), axis=-1)


class CovViaCholesky(Covariance):
    def __init__(self, cholesky):
        factor = _square(cholesky, "cholesky")
        self._factor = factor
        self._log_pdet = 2 * _nm.log(_nm.diag(factor)).sum(axis=-1)
        self._rank = factor.shape[-1]
        self._shape = factor.shape
        self._allow_singular = False

    @functools.cached_property
    def _covariance(self):
        return self._factor @ self._factor.T

    def _whiten(self, x):
        return _triangular(self._factor, x, lower=True)

    def _colorize(self, x):
        return x @ self._factor.T


class CovViaEigendecomposition(Covariance):
    def __init__(self, eigendecomposition):
        eigenvalues, eigenvectors = eigendecomposition
        eigenvalues = _vector(eigenvalues, "eigenvalues")
        eigenvectors = _square(eigenvectors, "eigenvectors")
        try:
            eigenvectors, eigenvalues = _nm.broadcast_arrays(eigenvectors, _nm.expand_dims(eigenvalues, -2))
        except ValueError:
            raise ValueError("The shapes of `eigenvalues` and `eigenvectors` must be compatible.") from None
        eigenvalues = eigenvalues[..., 0, :]
        zero = eigenvalues <= 0
        positive = _nm.array(eigenvalues, dtype=_nm.float64)
        positive[zero] = 1
        self._log_pdet = _nm.sum(_nm.log(positive), axis=-1)
        reciprocals = 1 / _nm.sqrt(positive)
        reciprocals[zero] = 0
        self._LP = eigenvectors * reciprocals
        self._LA = eigenvectors * _nm.sqrt(eigenvalues)
        self._rank = positive.shape[-1] - zero.sum(axis=-1)
        self._w = eigenvalues
        self._v = eigenvectors
        self._shape = eigenvectors.shape
        self._null_basis = eigenvectors * zero
        self._eps = _eigvalsh_to_eps(eigenvalues) * 1e3
        self._allow_singular = True

    def _whiten(self, x):
        return x @ self._LP

    def _colorize(self, x):
        return x @ self._LA.T

    @functools.cached_property
    def _covariance(self):
        return (self._v * self._w) @ self._v.T

    def _support_mask(self, x):
        return _nm.linalg.norm(x @ self._null_basis, axis=-1) < self._eps


class CovViaPSD(Covariance):
    """The covariance that a matrix given to a distribution stands for, factored by its eigendecomposition."""

    def __init__(self, psd):
        self._LP = psd.U
        self._log_pdet = psd.log_pdet
        self._rank = psd.rank
        self._covariance = psd._M
        self._shape = psd._M.shape
        self._psd = psd
        self._allow_singular = False

    def _whiten(self, x):
        return x @ self._LP

    def _support_mask(self, x):
        return self._psd._support_mask(x)
