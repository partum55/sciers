"""The distributions of matrices: matrix normal and t, Wishart and inverse Wishart, random orthogonal, unitary and
correlation matrices and random tables.

Follows ``scipy/stats/_multivariate.py`` and ``_rcont/``; see ``crates/sciers/THIRD_PARTY.md``.
"""

import functools
import math

import numers as _nm

from ... import linalg as _linalg
from ... import special as _special
from ._multivariate import _PSD, _core, _given, _squeeze_output, multi_rv_frozen, multi_rv_generic

__all__ = ["invwishart", "matrix_normal", "matrix_t", "ortho_group", "random_correlation", "random_table",
           "special_ortho_group", "unitary_group", "wishart"]

_LOG_2PI = math.log(2 * math.pi)
_LOG_2 = math.log(2)


def _matrices_quantiles(x, dims, message):
    """The matrices ``x``, along the last two axes, at least three of them."""
    x = _nm.asarray(x, dtype=float)
    if x.ndim == 2:
        x = x[_nm.newaxis, :]
    if x.shape[-2:] != dims:
        raise ValueError(message)
    return x


def _row_and_column(mean, row, column, names, flat="two dimensional"):
    """The mean and the two matrices of a distribution of matrices, ``names`` theirs in messages."""
    if mean is not None:
        mean = _nm.asarray(mean, dtype=float)
        if 0 in mean.shape:
            raise ValueError("Array `mean` has invalid shape.")
        if mean.ndim != 2:
            raise ValueError(f"Array `mean` must be {flat}.")
    matrices = []
    for axis, (given, name) in enumerate(zip((row, column), names, strict=True)):
        m = _nm.asarray(given, dtype=float)
        if m.ndim == 0:
            m = m * _nm.eye(1 if mean is None else mean.shape[axis])
        elif m.ndim == 1:
            m = _nm.diag(m)
        # The t distribution has its own order and words of these checks.
        if flat == "2D" and 0 in m.shape:
            raise ValueError(f"Array `{name}` has invalid shape.")
        if m.ndim != 2:
            raise ValueError(f"{'Array ' if flat == '2D' else ''}`{name}` must be a scalar or a 2D array.")
        if m.shape[0] != m.shape[1]:
            raise ValueError(f"Array `{name}` must be square.")
        if m.shape[0] == 0:
            raise ValueError(f"Array `{name}` has invalid shape.")
        matrices.append(m)
    row, column = matrices
    dims = (row.shape[0], column.shape[0])
    if mean is None:
        mean = _nm.zeros(dims)
    for axis, name, what in ((0, names[0], "rows"), (1, names[1], "columns")):
        if mean.shape[axis] != dims[axis]:
            raise ValueError(f"Arrays `mean` and `{name}` must have the same number of {what}.")
    return dims, mean, row, column


def _standard_matrices(dims, size, random_state):
    """``size`` matrices of standard normal numbers, drawn column by column as SciPy draws them."""
    _nm.empty((size, *dims))
    return random_state.standard_normal(size=(dims[1], size, dims[0])).transpose(1, 2, 0)


class matrix_normal_gen(multi_rv_generic):
    """The normal distribution of matrices of mean ``mean``, with the covariance ``rowcov`` among rows and
    ``colcov`` among columns.
    """

    def __call__(self, mean=None, rowcov=1, colcov=1, seed=None):
        return matrix_normal_frozen(mean, rowcov, colcov, seed=seed)

    def _process_parameters(self, mean, rowcov, colcov):
        return _row_and_column(mean, rowcov, colcov, ("rowcov", "colcov"))

    def _process_quantiles(self, X, dims):
        return _matrices_quantiles(X, dims, "The shape of array `X` is not compatible with the distribution "
                                            "parameters.")

    def _logpdf(self, dims, X, mean, rows, columns):
        n, p = dims
        scaled = columns.U.T @ (X - mean).swapaxes(-1, -2) @ rows.U
        maha = _nm.sum(_nm.square(scaled), axis=(-1, -2))
        return -0.5 * (n * p * _LOG_2PI + p * rows.log_pdet + n * columns.log_pdet + maha)

    def logpdf(self, X, mean=None, rowcov=1, colcov=1):
        """The logarithm of the density at the matrices ``X``."""
        dims, mean, rowcov, colcov = self._process_parameters(mean, rowcov, colcov)
        X = self._process_quantiles(X, dims)
        rows, columns = _PSD(rowcov, allow_singular=False), _PSD(colcov, allow_singular=False)
        return _squeeze_output(self._logpdf(dims, X, mean, rows, columns))

    def pdf(self, X, mean=None, rowcov=1, colcov=1):
        """The density at the matrices ``X``."""
        return _nm.exp(self.logpdf(X, mean, rowcov, colcov))

    def rvs(self, mean=None, rowcov=1, colcov=1, size=1, random_state=None):
        """Random matrices of the distribution."""
        size = int(size)
        dims, mean, rowcov, colcov = self._process_parameters(mean, rowcov, colcov)
        rows, columns = _linalg.cholesky(rowcov, lower=True), _linalg.cholesky(colcov, lower=True)
        random_state = self._get_random_state(random_state)
        out = mean + rows @ _standard_matrices(dims, size, random_state) @ columns.T
        return out.reshape(mean.shape) if size == 1 else out

    def entropy(self, rowcov=1, colcov=1):
        """The differential entropy."""
        dims, _, rowcov, colcov = self._process_parameters(None, rowcov, colcov)
        return self._entropy(dims, _PSD(rowcov, allow_singular=False), _PSD(colcov, allow_singular=False))

    def _entropy(self, dims, rows, columns):
        n, p = dims
        return 0.5 * n * p * (1 + _LOG_2PI) + 0.5 * p * rows.log_pdet + 0.5 * n * columns.log_pdet


matrix_normal = matrix_normal_gen()


class matrix_normal_frozen(multi_rv_frozen):
    def __init__(self, mean=None, rowcov=1, colcov=1, seed=None):
        self._dist = matrix_normal_gen(seed)
        self.dims, self.mean, self.rowcov, self.colcov = self._dist._process_parameters(mean, rowcov, colcov)
        self.rowpsd = _PSD(self.rowcov, allow_singular=False)
        self.colpsd = _PSD(self.colcov, allow_singular=False)

    def logpdf(self, X):
        X = self._dist._process_quantiles(X, self.dims)
        return _squeeze_output(self._dist._logpdf(self.dims, X, self.mean, self.rowpsd, self.colpsd))

    def pdf(self, X):
        return _nm.exp(self.logpdf(X))

    def rvs(self, size=1, random_state=None):
        return self._dist.rvs(self.mean, self.rowcov, self.colcov, size, random_state)

    def entropy(self):
        return self._dist._entropy(self.dims, self.rowpsd, self.colpsd)


class matrix_t_gen(multi_rv_generic):
    """Student's t distribution of matrices of location ``mean``, spread ``row_spread`` among rows and
    ``col_spread`` among columns, and ``df`` degrees of freedom.
    """

    def __call__(self, mean=None, row_spread=1, col_spread=1, df=None, seed=None):
        return matrix_t_frozen(mean, row_spread, col_spread, df, seed)

    def _process_parameters(self, mean, row_spread, col_spread, df):
        dims, mean, row_spread, col_spread = _row_and_column(mean, row_spread, col_spread,
                                                             ("row_spread", "col_spread"), "2D")
        if df is None:
            df = 1
        elif not _nm.isscalar(df):
            raise ValueError("Degrees of freedom must be a scalar.")
        elif df <= 0:
            raise ValueError("Degrees of freedom must be positive.")
        return dims, mean, row_spread, col_spread, df

    def _process_quantiles(self, X, dims):
        return _matrices_quantiles(X, dims, "The shape of array `X` is not conformal with the distribution "
                                            "parameters.")

    def _logpdf(self, dims, X, mean, df, rows, columns):
        m, n = dims
        centered = X - mean
        inside = _nm.eye(n) + centered.swapaxes(-1, -2) @ rows.pinv @ centered @ columns.pinv
        logdet = _nm.linalg.slogdet(inside)[1]
        constant = (_special.multigammaln((df + m + n - 1) / 2, n) - _special.multigammaln((df + n - 1) / 2, n)
                    - (m * n / 2) * math.log(math.pi) - (n / 2) * rows.log_pdet - (m / 2) * columns.log_pdet)
        return constant - ((df + m + n - 1) / 2) * logdet

    def logpdf(self, X, mean=None, row_spread=1, col_spread=1, df=1):
        """The logarithm of the density at the matrices ``X``."""
        dims, mean, row_spread, col_spread, df = self._process_parameters(mean, row_spread, col_spread, df)
        X = self._process_quantiles(X, dims)
        rows, columns = _PSD(row_spread, allow_singular=False), _PSD(col_spread, allow_singular=False)
        return _squeeze_output(self._logpdf(dims, X, mean, df, rows, columns))

    def pdf(self, X, mean=None, row_spread=1, col_spread=1, df=1):
        """The density at the matrices ``X``."""
        return _nm.exp(self.logpdf(X, mean, row_spread, col_spread, df))

    def rvs(self, mean=None, row_spread=1, col_spread=1, df=1, size=1, random_state=None):
        """Random matrices of the distribution."""
        size = int(size)
        dims, mean, row_spread, col_spread, df = self._process_parameters(mean, row_spread, col_spread, df)
        random_state = self._get_random_state(random_state)
        normal = _standard_matrices(dims, size, random_state)
        # The smaller of the two matrices is made random, as an inverse Wishart matrix.
        if dims[0] <= dims[1]:
            rows = _cholesky_of_invwishart(df, row_spread, size, random_state)
            columns = _linalg.cholesky(col_spread, lower=True)[_nm.newaxis, ...]
        else:
            rows = _linalg.cholesky(row_spread, lower=True)[_nm.newaxis, ...]
            columns = _cholesky_of_invwishart(df, col_spread, size, random_state)
        out = mean + rows @ normal @ columns.swapaxes(-1, -2)
        return out.reshape(mean.shape) if size == 1 else out


matrix_t = matrix_t_gen()


class matrix_t_frozen(multi_rv_frozen):
    def __init__(self, mean, row_spread, col_spread, df, seed=None):
        self._dist = matrix_t_gen(seed)
        self.dims, self.mean, self.row_spread, self.col_spread, self.df = self._dist._process_parameters(
            mean, row_spread, col_spread, df)
        self.rowpsd = _PSD(self.row_spread, allow_singular=False)
        self.colpsd = _PSD(self.col_spread, allow_singular=False)

    def logpdf(self, X):
        X = self._dist._process_quantiles(X, self.dims)
        out = self._dist._logpdf(self.dims, X, self.mean, self.df, self.rowpsd, self.colpsd)
        return _squeeze_output(out)

    def pdf(self, X):
        return _nm.exp(self.logpdf(X))

    def rvs(self, size=1, random_state=None):
        return self._dist.rvs(self.mean, self.row_spread, self.col_spread, self.df, size, random_state)


def _cholesky_of_invwishart(df, scale, size, random_state):
    samples = invwishart.rvs(df + scale.shape[0] - 1, scale, size, random_state)
    samples = _nm.asarray(samples).reshape((size, *scale.shape))
    factors = _nm.empty_like(samples)
    for i in range(size):
        factors[i] = _linalg.cholesky(samples[i], lower=True, check_finite=False)
    return factors


def _cholesky_logdet(matrix):
    factor = _linalg.cholesky(matrix, lower=True)
    return factor, 2 * _nm.sum(_nm.log(factor.diagonal()))


class wishart_gen(multi_rv_generic):
    """The Wishart distribution of ``df`` degrees of freedom and scale matrix ``scale``. The points are along the
    last axis of ``x``.
    """

    def __call__(self, df=None, scale=None, seed=None):
        return wishart_frozen(df, scale, seed)

    def _process_parameters(self, df, scale):
        scale = _nm.asarray(1.0 if scale is None else scale, dtype=float)
        if scale.ndim == 0:
            scale = scale[_nm.newaxis, _nm.newaxis]
        elif scale.ndim == 1:
            scale = _nm.diag(scale)
        elif scale.ndim == 2 and scale.shape[0] != scale.shape[1]:
            raise ValueError(f"Array 'scale' must be square if it is two dimensional, but scale.scale = "
                             f"{scale.shape}.")
        elif scale.ndim > 2:
            raise ValueError(f"Array 'scale' must be at most two-dimensional, but scale.ndim = {scale.ndim}")
        dim = scale.shape[0]
        if df is None:
            df = dim
        elif not _nm.isscalar(df):
            raise ValueError("Degrees of freedom must be a scalar.")
        elif df <= dim - 1:
            raise ValueError("Degrees of freedom must be greater than the dimension of scale matrix minus 1.")
        return dim, df, scale

    def _process_quantiles(self, x, dim):
        x = _nm.asarray(x, dtype=float)
        if x.ndim == 0:
            x = x * _nm.eye(dim)[:, :, _nm.newaxis]
        if x.ndim == 1:
            x = x[_nm.newaxis, _nm.newaxis, :] if dim == 1 else _nm.diag(x)[:, :, _nm.newaxis]
        elif x.ndim == 2:
            if x.shape[0] != x.shape[1]:
                raise ValueError(f"Quantiles must be square if they are two dimensional, but x.shape = {x.shape}.")
            x = x[:, :, _nm.newaxis]
        elif x.ndim == 3:
            if x.shape[0] != x.shape[1]:
                raise ValueError("Quantiles must be square in the first two dimensions if they are three "
                                 f"dimensional, but x.shape = {x.shape}.")
        elif x.ndim > 3:
            raise ValueError("Quantiles must be at most two-dimensional with an additional dimension for multiple "
                             f"components, but x.ndim = {x.ndim}")
        if x.shape[0:2] != (dim, dim):
            raise ValueError(f"Quantiles have incompatible dimensions: should be {(dim, dim)}, got {x.shape[0:2]}.")
        return x

    def _process_size(self, size):
        size = _nm.asarray(size)
        if size.ndim == 0:
            size = size[_nm.newaxis]
        elif size.ndim > 1:
            raise ValueError("Size must be an integer or tuple of integers; thus must have dimension <= 1. Got "
                             f"size.ndim = {tuple(size)}")
        return math.prod(int(s) for s in size), tuple(int(s) for s in size)

    def _logpdf(self, x, dim, df, scale, log_det_scale, C):
        count = x.shape[-1]
        log_det_x = _nm.empty(count)
        traces = _nm.empty(count)
        for i in range(count):
            log_det_x[i] = _cholesky_logdet(x[:, :, i])[1]
            traces[i] = _linalg.cho_solve((C, True), x[:, :, i]).trace()
        return ((0.5 * (df - dim - 1) * log_det_x - 0.5 * traces)
                - (0.5 * df * dim * _LOG_2 + 0.5 * df * log_det_scale + _special.multigammaln(0.5 * df, dim)))

    def logpdf(self, x, df, scale):
        """The logarithm of the density at the matrices ``x``."""
        dim, df, scale = self._process_parameters(df, scale)
        x = self._process_quantiles(x, dim)
        C, log_det_scale = _cholesky_logdet(scale)
        return _squeeze_output(self._logpdf(x, dim, df, scale, log_det_scale, C))

    def pdf(self, x, df, scale):
        """The density at the matrices ``x``."""
        return _nm.exp(self.logpdf(x, df, scale))

    def _mean(self, dim, df, scale):
        return df * scale

    def _mode(self, dim, df, scale):
        return (df - dim - 1) * scale if df >= dim + 1 else None

    def _var(self, dim, df, scale):
        diagonal = scale.diagonal()
        return (scale**2 + _nm.outer(diagonal, diagonal)) * df

    def _statistic(self, method, df, scale):
        out = method(*self._process_parameters(df, scale))
        return None if out is None else _squeeze_output(out)

    def mean(self, df, scale):
        """The mean."""
        return self._statistic(self._mean, df, scale)

    def mode(self, df, scale):
        """The matrix of largest density, where there is one."""
        return self._statistic(self._mode, df, scale)

    def var(self, df, scale):
        """The variances of the entries."""
        return self._statistic(self._var, df, scale)

    def _standard_rvs(self, n, shape, dim, df, random_state):
        """The lower triangular factors of matrices of unit scale, by Bartlett's decomposition."""
        below = dim * (dim - 1) // 2
        covariances = random_state.normal(size=n * below).reshape(shape + (below,))
        variances = _nm.empty((dim, n))
        for i in range(dim):
            variances[i] = random_state.chisquare(df - (i + 1) + 1, size=n)**0.5
        # In Fortran's order of ``shape``, as SciPy places them.
        variances = variances.reshape((dim,) + shape[::-1]).T
        A = _nm.zeros(shape + (dim, dim))
        rows, cols = _nm.tril_indices(dim, k=-1)
        A[..., rows, cols] = covariances
        diagonal = _nm.arange(dim)
        A[..., diagonal, diagonal] = variances
        return A

    def _rvs(self, n, shape, dim, df, C, random_state):
        random_state = self._get_random_state(random_state)
        factors = C @ self._standard_rvs(n, shape, dim, df, random_state)
        return factors @ factors.swapaxes(-1, -2)

    def rvs(self, df, scale, size=1, random_state=None):
        """Random matrices of the distribution."""
        n, shape = self._process_size(size)
        dim, df, scale = self._process_parameters(df, scale)
        C = _linalg.cholesky(scale, lower=True)
        return _squeeze_output(self._rvs(n, shape, dim, df, C, random_state))

    def _entropy(self, dim, df, log_det_scale):
        digammas = _nm.sum(_special.psi(0.5 * (df - _nm.arange(float(dim)))))
        return (0.5 * (dim + 1) * log_det_scale + 0.5 * dim * (dim + 1) * _LOG_2
                + _special.multigammaln(0.5 * df, dim) - 0.5 * (df - dim - 1) * digammas + 0.5 * df * dim)

    def entropy(self, df, scale):
        """The differential entropy."""
        dim, df, scale = self._process_parameters(df, scale)
        return self._entropy(dim, df, _cholesky_logdet(scale)[1])


wishart = wishart_gen()


class wishart_frozen(multi_rv_frozen):
    _generic = wishart_gen

    def __init__(self, df, scale, seed=None):
        self._dist = self._generic(seed)
        self.dim, self.df, self.scale = self._dist._process_parameters(df, scale)
        self.C, self.log_det_scale = _cholesky_logdet(self.scale)

    def logpdf(self, x):
        x = self._dist._process_quantiles(x, self.dim)
        out = self._dist._logpdf(x, self.dim, self.df, self.scale, self.log_det_scale, self.C)
        return _squeeze_output(out)

    def pdf(self, x):
        return _nm.exp(self.logpdf(x))

    def _statistic(self, method):
        out = method(self.dim, self.df, self.scale)
        return None if out is None else _squeeze_output(out)

    def mean(self):
        return self._statistic(self._dist._mean)

    def mode(self):
        return self._statistic(self._dist._mode)

    def var(self):
        return self._statistic(self._dist._var)

    def rvs(self, size=1, random_state=None):
        n, shape = self._dist._process_size(size)
        return _squeeze_output(self._dist._rvs(n, shape, self.dim, self.df, self.C, random_state))

    def entropy(self):
        return self._dist._entropy(self.dim, self.df, self.log_det_scale)


class invwishart_gen(wishart_gen):
    """The inverse Wishart distribution of ``df`` degrees of freedom and scale matrix ``scale``. The points are
    along the last axis of ``x``.
    """

    def __call__(self, df=None, scale=None, seed=None):
        return invwishart_frozen(df, scale, seed)

    def _logpdf(self, x, dim, df, scale, log_det_scale, C):
        count = x.shape[-1]
        log_det_x = _nm.empty(count)
        traces = _nm.empty(count)
        if dim > 1:
            for i in range(count):
                factor, log_det_x[i] = _cholesky_logdet(x[:, :, i])
                traces[i] = _nm.linalg.norm(_linalg.solve_triangular(factor, C, lower=True))**2
        else:
            # Numbers, not matrices: those that are not positive give NaN.
            log_det_x[:] = _nm.log(x[0, 0])
            traces[:] = C[0, 0]**2 / x[0, 0]
        return ((0.5 * df * log_det_scale - 0.5 * traces)
                - (0.5 * df * dim * _LOG_2 + 0.5 * (df + dim + 1) * log_det_x)
                - _special.multigammaln(0.5 * df, dim))

    def _mean(self, dim, df, scale):
        return scale / (df - dim - 1) if df > dim + 1 else None

    def _mode(self, dim, df, scale):
        return scale / (df + dim + 1)

    def _var(self, dim, df, scale):
        if not df > dim + 3:
            return None
        diagonal = scale.diagonal()
        var = (df - dim + 1) * scale**2 + (df - dim - 1) * _nm.outer(diagonal, diagonal)
        return var / ((df - dim) * (df - dim - 1)**2 * (df - dim - 3))

    def _rvs(self, n, shape, dim, df, C, random_state):
        random_state = self._get_random_state(random_state)
        A = _nm.zeros((*shape, dim, dim))
        rows, cols = _nm.tril_indices(dim, k=-1)
        A[..., rows, cols] = random_state.normal(size=(*shape, dim * (dim - 1) // 2))
        diagonal = _nm.arange(dim)
        A[..., diagonal, diagonal] = random_state.chisquare(df=(df - dim + 1) + diagonal, size=(*shape, dim))**0.5
        # X = L L^T with L A = C.
        C = _nm.broadcast_to(C.T, A.shape)
        # NaN degrees of freedom give NaN matrices.
        factors = _linalg.solve_triangular(A, C, lower=True, trans="T", check_finite=False).swapaxes(-1, -2)
        return factors @ factors.swapaxes(-1, -2)

    def _entropy(self, dim, df, log_det_scale):
        digammas = _nm.sum(_special.psi(0.5 * (df - dim + _nm.arange(1.0, dim + 1))))
        return (_special.multigammaln(0.5 * df, dim) + 0.5 * dim * df + 0.5 * (dim + 1) * (log_det_scale - _LOG_2)
                - 0.5 * (df + dim + 1) * digammas)


invwishart = invwishart_gen()


class invwishart_frozen(wishart_frozen):
    _generic = invwishart_gen


def _whole_dimension(dim, message):
    if dim is None or not _nm.isscalar(dim) or dim < 0 or dim != int(dim):
        raise ValueError(message)
    return int(dim)


def _haar(z):
    """The orthogonal or unitary factor of ``z`` that makes the diagonal of the triangular one positive."""
    q, r = _nm.linalg.qr(z)
    d = r.diagonal(offset=0, axis1=-2, axis2=-1)
    q *= (d / abs(d))[..., _nm.newaxis, :]
    return q


class _group_gen(multi_rv_generic):
    def __call__(self, dim=None, seed=None):
        return self._frozen(type(self), dim, seed)

    def _frozen(self, generic, dim, seed):
        return _group_frozen(generic(seed), dim)

    def _process_parameters(self, dim):
        return _whole_dimension(dim, "Dimension of rotation must be specified,and must be a scalar nonnegative "
                                     "integer.")

    def _shape(self, dim, size):
        dim = self._process_parameters(dim)
        size = int(size)
        size = (size,) if size > 1 else ()
        _nm.empty((*size, dim, dim))
        return (*size, dim, dim)


class _group_frozen(multi_rv_frozen):
    def __init__(self, dist, dim):
        self._dist = dist
        self.dim = dist._process_parameters(dim)

    def rvs(self, size=1, random_state=None):
        return self._dist.rvs(self.dim, size, random_state)


class ortho_group_gen(_group_gen):
    """The uniform (Haar) distribution on the orthogonal matrices of order ``dim``."""

    def rvs(self, dim, size=1, random_state=None):
        """Random orthogonal matrices."""
        random_state = self._get_random_state(random_state)
        shape = self._shape(dim, size)
        return _haar(random_state.normal(size=shape))


ortho_group = ortho_group_gen()


class special_ortho_group_gen(_group_gen):
    """The uniform (Haar) distribution on the rotations of dimension ``dim``."""

    def rvs(self, dim, size=1, random_state=None):
        """Random rotation matrices."""
        random_state = self._get_random_state(random_state)
        q = ortho_group.rvs(dim, size, random_state)
        dets = _nm.linalg.det(q)
        if dim:
            q[..., 0, :] /= dets[..., _nm.newaxis]
        return q


special_ortho_group = special_ortho_group_gen()


class unitary_group_gen(_group_gen):
    """The uniform (Haar) distribution on the unitary matrices of order ``dim``."""

    def rvs(self, dim, size=1, random_state=None):
        """Random unitary matrices."""
        random_state = self._get_random_state(random_state)
        shape = self._shape(dim, size)
        z = 1 / math.sqrt(2) * (random_state.normal(size=shape) + 1j * random_state.normal(size=shape))
        return _haar(z)


unitary_group = unitary_group_gen()


class random_correlation_gen(multi_rv_generic):
    """Random correlation matrices with the eigenvalues ``eigs``, whose sum is their number."""

    def __call__(self, eigs, seed=None, tol=1e-13, diag_tol=1e-7):
        return random_correlation_frozen(eigs, seed=seed, tol=tol, diag_tol=diag_tol)

    def _process_parameters(self, eigs, tol):
        eigs = _nm.asarray(_nm.nan if eigs is None else eigs, dtype=float)
        dim = eigs.size
        if eigs.ndim != 1 or dim <= 1:
            raise ValueError("Array 'eigs' must be a vector of length greater than 1.")
        if _nm.abs(_nm.sum(eigs) - dim) > tol:
            raise ValueError("Sum of eigenvalues must equal dimensionality.")
        if _nm.any(eigs < -tol):
            raise ValueError("All eigenvalues must be non-negative.")
        return dim, eigs

    def _to_corr(self, m):
        """``m``, of trace its order, rotated to a diagonal of ones, in place."""
        if not (m.flags.c_contiguous and m.dtype == _nm.float64 and m.shape[0] == m.shape[1]):
            raise ValueError("a square, C-contiguous float64 matrix is needed")
        m[...] = _core.to_unit_diagonal(m)
        return m

    def rvs(self, eigs, random_state=None, tol=1e-13, diag_tol=1e-7):
        """A random correlation matrix."""
        dim, eigs = self._process_parameters(eigs, tol=tol)
        random_state = self._get_random_state(random_state)
        q = ortho_group.rvs(dim, random_state=random_state)
        m = self._to_corr(_nm.ascontiguousarray((q * eigs) @ q.T))
        if abs(m.diagonal() - 1).max() > diag_tol:
            raise RuntimeError("Failed to generate a valid correlation matrix")
        return m


random_correlation = random_correlation_gen()


class random_correlation_frozen(multi_rv_frozen):
    def __init__(self, eigs, seed=None, tol=1e-13, diag_tol=1e-7):
        self._dist = random_correlation_gen(seed)
        self.tol = tol
        self.diag_tol = diag_tol
        self.eigs = self._dist._process_parameters(eigs, tol=tol)[1]

    def rvs(self, random_state=None):
        return self._dist.rvs(self.eigs, random_state=random_state, tol=self.tol, diag_tol=self.diag_tol)


def _boyett(rows, columns, total, count, random_state):
    """Tables from random pairings of the rows and columns of every one of ``total`` counts, after J. M. Boyett
    (AS 144, 1979).
    """
    nr, nc = len(rows), len(columns)
    tables = _nm.zeros((count, nr, nc), dtype=_nm.int64)
    if nr == 0 or nc == 0 or total == 0:
        return tables
    work = _nm.repeat(_nm.arange(nc), columns)
    first = _nm.repeat(_nm.arange(nr) * nc, rows)
    for i in range(count):
        random_state.shuffle(work)
        tables[i] = _nm.bincount(first + work, minlength=nr * nc).reshape((nr, nc))
    return tables


def _patefield(rows, columns, total, count, random_state):
    """Tables cell by cell, after W. M. Patefield (AS 159, 1981)."""
    bits = getattr(random_state, "_bit_generator", None) or random_state.bit_generator
    state = bits.state

    def draw(size):
        return random_state.random(size)

    tables, used = _core.random_tables([int(r) for r in rows], [int(c) for c in columns], int(count), draw)
    # The numbers came in blocks: leave the generator after those that were used.
    bits.state = state
    if used:
        random_state.random(used)
    return tables


class random_table_gen(multi_rv_generic):
    """The distribution of two-way tables of counts with the sums of rows ``row`` and of columns ``col``, under
    independence of the two ways.
    """

    def __call__(self, row, col, *, seed=None):
        return random_table_frozen(row, col, seed=seed)

    def logpmf(self, x, row, col):
        """The logarithm of the probability of the tables ``x``, along the last two axes."""
        r, c, n = self._process_parameters(row, col)
        x = _nm.asarray(x)
        if x.ndim < 2:
            raise ValueError("`x` must be at least two-dimensional")
        with _nm.errstate(invalid="ignore"):
            if not _nm.issubdtype(x.dtype, _nm.integer) and not _nm.all(x.astype(int) == x):
                raise ValueError("`x` must contain only integral values")
        if _nm.any(x < 0):
            raise ValueError("`x` must contain only non-negative values")
        r2 = _nm.sum(x, axis=-1)
        c2 = _nm.sum(x, axis=-2)
        if r2.shape[-1] != len(r):
            raise ValueError("shape of `x` must agree with `row`")
        if c2.shape[-1] != len(c):
            raise ValueError("shape of `x` must agree with `col`")
        mask = _nm.asarray(_nm.all(r2 == r, axis=-1) & _nm.all(c2 == c, axis=-1))

        def lnfac(k):
            return _special.gammaln(k + 1.0)

        constant = _nm.sum(lnfac(r)) + _nm.sum(lnfac(c)) - lnfac(n)
        res = _nm.where(mask, constant - _nm.sum(lnfac(_nm.abs(x)), axis=(-1, -2)), -_nm.inf)
        return res[()]

    def pmf(self, x, row, col):
        """The probability of the tables ``x``."""
        return _nm.exp(self.logpmf(x, row, col))

    def mean(self, row, col):
        """The mean table."""
        r, c, n = self._process_parameters(row, col)
        with _nm.errstate(invalid="ignore"):
            return _nm.outer(r, c) / n

    def rvs(self, row, col, *, size=None, method=None, random_state=None):
        """Random tables, by ``method`` ``"boyett"``, ``"patefield"`` or the faster of the two."""
        r, c, n = self._process_parameters(row, col)
        count, shape = self._process_size_shape(size, r, c)
        random_state = self._get_random_state(random_state)
        method = self._process_rvs_method(method, r, c, n)
        _nm.empty(shape, dtype=_nm.int64)
        return method(r, c, n, count, random_state).reshape(shape)

    @staticmethod
    def _process_parameters(row, col):
        r = _nm.array(row, dtype=_nm.int64, copy=True)
        c = _nm.array(col, dtype=_nm.int64, copy=True)
        if _nm.ndim(r) != 1:
            raise ValueError("`row` must be one-dimensional")
        if _nm.ndim(c) != 1:
            raise ValueError("`col` must be one-dimensional")
        if _nm.any(r < 0):
            raise ValueError("each element of `row` must be non-negative")
        if _nm.any(c < 0):
            raise ValueError("each element of `col` must be non-negative")
        n = _nm.sum(r)
        if n != _nm.sum(c):
            raise ValueError("sums over `row` and `col` must be equal")
        if not _nm.all(r == _nm.asarray(row)):
            raise ValueError("each element of `row` must be an integer")
        if not _nm.all(c == _nm.asarray(col)):
            raise ValueError("each element of `col` must be an integer")
        return r, c, n

    @staticmethod
    def _process_size_shape(size, r, c):
        shape = (len(r), len(c))
        if size is None:
            return 1, shape
        size = _nm.atleast_1d(size)
        if not _nm.issubdtype(size.dtype, _nm.integer) or _nm.any(size < 0):
            raise ValueError("`size` must be a non-negative integer or `None`")
        size = tuple(int(s) for s in size)
        return math.prod(size), size + shape

    @classmethod
    def _process_rvs_method(cls, method, r, c, n):
        # Boyett's time grows with the total of the counts, Patefield's with the cells.
        default = _patefield if n > math.log(n + 1.0) * len(r) * len(c) else _boyett
        known = {None: default, "boyett": _boyett, "patefield": _patefield}
        try:
            return known[method]
        except KeyError:
            raise ValueError(f"'{method}' not recognized, must be one of {set(known)}") from None


random_table = random_table_gen()


class random_table_frozen(multi_rv_frozen):
    def __init__(self, row, col, *, seed=None):
        self._dist = random_table_gen(seed)
        self._params = self._dist._process_parameters(row, col)
        self._dist._process_parameters = functools.partial(_given, self._params)

    def logpmf(self, x):
        return self._dist.logpmf(x, None, None)

    def pmf(self, x):
        return self._dist.pmf(x, None, None)

    def mean(self):
        return self._dist.mean(None, None)

    def rvs(self, size=None, method=None, random_state=None):
        return self._dist.rvs(None, None, size=size, method=method, random_state=random_state)
