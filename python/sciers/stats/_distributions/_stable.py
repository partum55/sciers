"""The stable distributions and the studentized range. Their densities and distribution functions are in the Rust
core; here are what follows ``_levy_stable/__init__.py`` of SciPy (see THIRD_PARTY.md): the parameterizations, the
sampler and the starting point of a fit, and the moments of the studentized range.
"""

import numers as _nm

from ... import special as _sc
from ._core import call, from_core
from ._infrastructure import _ShapeInfo, rv_continuous, rv_continuous_frozen

__all__ = ["levy_stable", "studentized_range"]

_QUAD_EPS = 1.2e-14


def _interpolate(xs, ys, table, x, y):
    """The bilinear interpolation of ``table``, of a row for each of ``xs``, with ``x`` and ``y`` held to their
    ranges.
    """
    def place(grid, value):
        value = min(max(value, grid[0]), grid[-1])
        i = 0
        while i < len(grid) - 2 and value >= grid[i + 1]:
            i += 1
        return i, (value - grid[i]) / (grid[i + 1] - grid[i])

    (i, s), (j, t) = place(xs, x), place(ys, y)
    return ((1 - s) * ((1 - t) * table[i][j] + t * table[i][j + 1])
            + s * ((1 - t) * table[i + 1][j] + t * table[i + 1][j + 1]))


# The tables of J. H. McCulloch, "Simple consistent estimators of stable distribution parameters" (1986), by which
# the quantiles of a sample give a first estimate.
_NU_ALPHA = [2.439, 2.5, 2.6, 2.7, 2.8, 3, 3.2, 3.5, 4, 5, 6, 8, 10, 15, 25]
_NU_BETA = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1]
# For each nu_alpha, the index at each nu_beta.
_ALPHA_TABLE = [
    [2.000, 2.000, 2.000, 2.000, 2.000, 2.000, 2.000], [1.916, 1.924, 1.924, 1.924, 1.924, 1.924, 1.924],
    [1.808, 1.813, 1.829, 1.829, 1.829, 1.829, 1.829], [1.729, 1.730, 1.737, 1.745, 1.745, 1.745, 1.745],
    [1.664, 1.663, 1.663, 1.668, 1.676, 1.676, 1.676], [1.563, 1.560, 1.553, 1.548, 1.547, 1.547, 1.547],
    [1.484, 1.480, 1.471, 1.460, 1.448, 1.438, 1.438], [1.391, 1.386, 1.378, 1.364, 1.337, 1.318, 1.318],
    [1.279, 1.273, 1.266, 1.250, 1.210, 1.184, 1.150], [1.128, 1.121, 1.114, 1.101, 1.067, 1.027, 0.973],
    [1.029, 1.021, 1.014, 1.004, 0.974, 0.935, 0.874], [0.896, 0.892, 0.884, 0.883, 0.855, 0.823, 0.769],
    [0.818, 0.812, 0.806, 0.801, 0.780, 0.756, 0.691], [0.698, 0.695, 0.692, 0.689, 0.676, 0.656, 0.597],
    [0.593, 0.590, 0.588, 0.586, 0.579, 0.563, 0.513]]
_BETA_TABLE = [
    [0, 2.160, 1.000, 1.000, 1.000, 1.000, 1.000], [0, 1.592, 3.390, 1.000, 1.000, 1.000, 1.000],
    [0, 0.759, 1.800, 1.000, 1.000, 1.000, 1.000], [0, 0.482, 1.048, 1.694, 1.000, 1.000, 1.000],
    [0, 0.360, 0.760, 1.232, 2.229, 1.000, 1.000], [0, 0.253, 0.518, 0.823, 1.575, 1.000, 1.000],
    [0, 0.203, 0.410, 0.632, 1.244, 1.906, 1.000], [0, 0.165, 0.332, 0.499, 0.943, 1.560, 1.000],
    [0, 0.136, 0.271, 0.404, 0.689, 1.230, 2.195], [0, 0.109, 0.216, 0.323, 0.539, 0.827, 1.917],
    [0, 0.096, 0.190, 0.284, 0.472, 0.693, 1.759], [0, 0.082, 0.163, 0.243, 0.412, 0.601, 1.596],
    [0, 0.074, 0.147, 0.220, 0.377, 0.546, 1.482], [0, 0.064, 0.128, 0.191, 0.330, 0.478, 1.362],
    [0, 0.056, 0.112, 0.167, 0.285, 0.428, 1.274]]
_ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2]
_BETAS = [0, 0.25, 0.5, 0.75, 1]
# For each index from 2 down, the values at each skewness.
_NU_C = [
    [1.908, 1.908, 1.908, 1.908, 1.908], [1.914, 1.915, 1.916, 1.918, 1.921], [1.921, 1.922, 1.927, 1.936, 1.947],
    [1.927, 1.930, 1.943, 1.961, 1.987], [1.933, 1.940, 1.962, 1.997, 2.043], [1.939, 1.952, 1.988, 2.045, 2.116],
    [1.946, 1.967, 2.022, 2.106, 2.211], [1.955, 1.984, 2.067, 2.188, 2.333], [1.965, 2.007, 2.125, 2.294, 2.491],
    [1.980, 2.040, 2.205, 2.435, 2.696], [2.000, 2.085, 2.311, 2.624, 2.973], [2.040, 2.149, 2.461, 2.886, 3.356],
    [2.098, 2.244, 2.676, 3.265, 3.912], [2.189, 2.392, 3.004, 3.844, 4.775], [2.337, 2.634, 3.542, 4.808, 6.247],
    [2.588, 3.073, 4.534, 6.636, 9.144]]
_NU_ZETA = [
    [0, 0.000, 0.000, 0.000, 0.000], [0, -0.017, -0.032, -0.049, -0.064], [0, -0.030, -0.061, -0.092, -0.123],
    [0, -0.043, -0.088, -0.132, -0.179], [0, -0.056, -0.111, -0.170, -0.232], [0, -0.066, -0.134, -0.206, -0.283],
    [0, -0.075, -0.154, -0.241, -0.335], [0, -0.084, -0.173, -0.276, -0.390], [0, -0.090, -0.192, -0.310, -0.447],
    [0, -0.095, -0.208, -0.346, -0.508], [0, -0.098, -0.223, -0.380, -0.576], [0, -0.099, -0.237, -0.424, -0.652],
    [0, -0.096, -0.250, -0.469, -0.742], [0, -0.089, -0.262, -0.520, -0.853], [0, -0.078, -0.272, -0.581, -0.997],
    [0, -0.061, -0.279, -0.659, -1.198]]


def _fitstart(data):
    """An estimate of the index, skewness, location and scale in ``S1`` from five quantiles of the data."""
    p05, p25, p50, p75, p95 = _nm.percentile(data, [5, 25, 50, 75, 95]).tolist()
    nu_alpha = (p95 - p05) / (p75 - p25)
    nu_beta = (p95 + p05 - 2 * p50) / (p95 - p05)
    sign = (nu_beta > 0) - (nu_beta < 0)
    if nu_alpha >= 2.439:
        by_beta = list(map(list, zip(*_ALPHA_TABLE)))
        alpha = _interpolate(_NU_BETA, _NU_ALPHA, by_beta, abs(nu_beta), nu_alpha)
        alpha = min(max(alpha, _nm.finfo(_nm.float64).eps), 2.0)
        by_beta = list(map(list, zip(*_BETA_TABLE)))
        beta = sign * _interpolate(_NU_BETA, _NU_ALPHA, by_beta, abs(nu_beta), nu_alpha)
        beta = min(max(beta, -1.0), 1.0)
    else:
        alpha, beta = 2.0, float(sign)
    by_beta = list(map(list, zip(*_NU_C[::-1])))
    scale = (p75 - p25) / _interpolate(_BETAS, _ALPHAS, by_beta, abs(beta), alpha)
    by_beta = list(map(list, zip(*_NU_ZETA[::-1])))
    shift = _interpolate(_BETAS, _ALPHAS, by_beta, abs(beta), alpha)
    zeta = p50 + scale * (shift if beta > 0 else -shift)
    loc = zeta - beta * scale * _nm.tan(_nm.pi * alpha / 2) if alpha != 1 else zeta
    return alpha, beta, loc, scale


class levy_stable_frozen(rv_continuous_frozen):
    """A stable distribution with its shape parameters, location and scale fixed."""

    @property
    def parameterization(self):
        return self.dist.parameterization

    @parameterization.setter
    def parameterization(self, value):
        self.dist.parameterization = value


def _shifted(name):
    """The generic method of that name, at the location that the parameterization ``S1`` gives an index of 1."""
    def method(self, x, *args, **kwds):
        shapes, loc, scale = self._parse_args(*args, **kwds)
        if self._parameterization() == "S1":
            alpha, beta = shapes
            alpha, beta, loc, scale = _nm.broadcast_arrays(alpha, beta, loc, scale)
            with _nm.errstate(divide="ignore", invalid="ignore"):
                loc = _nm.where((alpha == 1) & (scale > 0), loc + 2 * beta * scale * _nm.log(scale) / _nm.pi, loc)
        return getattr(rv_continuous, name)(self, x, *shapes, loc=loc, scale=scale)

    method.__name__, method.__doc__ = name, getattr(rv_continuous, name).__doc__
    return method


class levy_stable_gen(rv_continuous):
    """The stable distributions, in Nolan's parameterization ``S1`` or ``S0``, chosen by ``parameterization``.

    Every value comes from Nolan's integrals. The names ``"dni"``, ``"quadrature"``, ``"zolotarev"``, ``"best"`` and
    ``"fft-simpson"`` of ``pdf_default_method`` and ``cdf_default_method`` are accepted and compute the same values,
    and the other settings of those methods have no effect.
    """

    parameterization = "S1"
    pdf_default_method = "piecewise"
    cdf_default_method = "piecewise"
    quad_eps = _QUAD_EPS
    piecewise_x_tol_near_zeta = 0.005
    piecewise_alpha_tol_near_one = 0.005
    pdf_fft_min_points_threshold = None
    pdf_fft_grid_spacing = 0.001
    pdf_fft_n_points_two_power = None
    pdf_fft_interpolation_level = 3
    pdf_fft_interpolation_degree = 3

    def freeze(self, *args, **kwds):
        frozen = levy_stable_frozen(self, *args, **kwds)
        frozen.parameterization = self.parameterization
        return frozen

    def _argcheck(self, alpha, beta):
        return (alpha > 0) & (alpha <= 2) & (beta <= 1) & (beta >= -1)

    def _shape_info(self):
        return [_ShapeInfo("alpha", False, (0, 2), (False, True)), _ShapeInfo("beta", False, (-1, 1), (True, True))]

    def _parameterization(self):
        if self.parameterization not in ("S0", "S1"):
            raise RuntimeError(f"Parameterization '{self.parameterization}' in supported list: ('S0', 'S1')")
        return self.parameterization

    def _core(self, method, *args):
        name = "levy_stable_s0" if self._parameterization() == "S0" else "levy_stable"
        return call(name, method, *args)

    def _pdf(self, x, alpha, beta):
        return self._core("pdf", x, alpha, beta)

    def _logpdf(self, x, alpha, beta):
        return self._core("logpdf", x, alpha, beta)

    def _cdf(self, x, alpha, beta):
        return self._core("cdf", x, alpha, beta)

    def _sf(self, x, alpha, beta):
        return self._core("sf", x, alpha, beta)

    def _ppf(self, q, alpha, beta):
        return self._core("ppf", q, alpha, beta)

    def _isf(self, q, alpha, beta):
        return self._core("isf", q, alpha, beta)

    pdf, logpdf, cdf, logcdf, sf, logsf, ppf, isf = map(
        _shifted, ["pdf", "logpdf", "cdf", "logcdf", "sf", "logsf", "ppf", "isf"])

    def rvs(self, *args, **kwds):
        drawn = super().rvs(*args, **kwds)
        kwds.pop("discrete", None)
        kwds.pop("random_state", None)
        (alpha, beta), _, scale, _ = self._parse_args_rvs(*args, **kwds)
        # The sampler draws in `S1`; move to the location that the parameterization in use means.
        drawn = _nm.where(alpha == 1.0, drawn + 2 * beta * scale * _nm.log(scale) / _nm.pi, drawn)
        if self._parameterization() == "S0":
            drawn = _nm.where(alpha == 1.0, drawn - 2 * beta * scale * _nm.log(scale) / _nm.pi,
                              drawn - scale * beta * _nm.tan(_nm.pi * alpha / 2.0))
        return drawn[()]

    def _rvs(self, alpha, beta, size=None, random_state=None):
        # The method of Chambers, Mallows and Stuck.
        alpha = _nm.broadcast_to(alpha, size)
        beta = _nm.broadcast_to(beta, size)
        angle = -_nm.pi / 2 + _nm.pi * _nm.asarray(random_state.uniform(size=size))
        weight = _nm.asarray(random_state.standard_exponential(size=size))
        by_alpha, by_beta = alpha * angle, beta * angle
        cosine, tangent = _nm.cos(angle), _nm.tan(angle)
        with _nm.errstate(all="ignore"):
            one = 2 / _nm.pi * ((_nm.pi / 2 + by_beta) * tangent
                                - beta * _nm.log((_nm.pi / 2 * weight * cosine) / (_nm.pi / 2 + by_beta)))
            symmetric = (weight / (cosine / _nm.tan(by_alpha) + _nm.sin(angle))
                         * ((_nm.cos(by_alpha) + _nm.sin(by_alpha) * tangent) / weight) ** (1.0 / alpha))
            slope = beta * _nm.tan(_nm.pi * alpha / 2)
            start = _nm.arctan(slope) / alpha
            skewed = (weight / (cosine / _nm.tan(alpha * (start + angle)) + _nm.sin(angle))
                      * ((_nm.cos(by_alpha) + _nm.sin(by_alpha) * tangent
                          - slope * (_nm.sin(by_alpha) - _nm.cos(by_alpha) * tangent)) / weight) ** (1.0 / alpha))
        return _nm.where(alpha == 1, one, _nm.where(beta == 0, symmetric, skewed))

    def _fitstart(self, data):
        alpha, beta, loc, scale = _fitstart(data)
        if self._parameterization() == "S0":
            if alpha != 1:
                loc = loc + beta * scale * _nm.tan(_nm.pi * alpha / 2.0)
            else:
                loc = loc + 2 * beta * scale * _nm.log(scale) / _nm.pi
        return alpha, beta, loc, scale

    def _stats(self, alpha, beta):
        normal = alpha == 2
        mean = _nm.where(alpha > 1, 0.0, _nm.nan)
        variance = _nm.where(normal, 2.0, _nm.inf)
        higher = _nm.where(normal, 0.0, _nm.nan)
        return mean, variance, higher, higher


@from_core("k df", without="_stats _entropy")
class studentized_range_gen(rv_continuous):
    """The range of ``k`` standard normal variables over an independent estimate of their deviation."""

    def _argcheck(self, k, df):
        return (k > 1) & (df > 0)

    def _shape_info(self):
        return [_ShapeInfo("k", False, (1, _nm.inf), (False, False)),
                _ShapeInfo("df", False, (0, _nm.inf), (False, False))]

    def _fitstart(self, data):
        return super()._fitstart(data, args=(2, 1))

    def _munp(self, n, k, df):
        # `E[Q^n] = E[R^n] E[S^-n]` for the range `R` and the independent scale `S`.
        nodes, weights = _sc.roots_legendre(20)

        def moment(k, df):
            if not n < df:
                return _nm.inf
            edges = _nm.linspace(0.0, 2 * _nm.sqrt(2 * _nm.log(k)) + 14, 17)
            half = (edges[1] - edges[0]) / 2
            points = (edges[:-1][:, None] + half * (1 + nodes[None, :])).ravel()
            tail = call("studentized_range", "sf", points, k, _nm.inf)
            of_range = half * _nm.sum(_nm.tile(weights, 16) * n * points ** (n - 1) * tail)
            if df > 1e8:
                return of_range * (1 + n * (n + 2) / (4 * df))
            return of_range * _nm.exp(n / 2 * _nm.log(df / 2) + _sc.gammaln((df - n) / 2) - _sc.gammaln(df / 2))

        k, df = _nm.broadcast_arrays(_nm.asarray(k, dtype=_nm.float64), _nm.asarray(df, dtype=_nm.float64))
        values = [moment(a, b) for a, b in zip(k.ravel().tolist(), df.ravel().tolist())]
        return _nm.asarray(values).reshape(k.shape)[()]


levy_stable = levy_stable_gen(name="levy_stable")
studentized_range = studentized_range_gen(name="studentized_range", a=0.0)
