"""The rest of ``scipy.stats.mstats``: Harrell and Davis's quantiles and other robust estimates."""

import numers as _nm

from ... import special
from .._distributions import binom
from . import _mstats_basic as basic

__all__ = [
    "compare_medians_ms", "hdmedian", "hdquantiles", "hdquantiles_sd", "idealfourths", "median_cihs", "mjci",
    "mquantiles_cimj", "rsh", "trimmed_mean_ci",
]

_ma = _nm.ma


def _beta_cdf(x, a, b):
    """The distribution function of the beta distribution, NaN unless both of its parameters are positive."""
    if not (a > 0 and b > 0):
        return _nm.full(x.shape, _nm.nan)
    return special.betainc(a, b, x.clip(0.0, 1.0))


def _two_dimensional(data):
    if data.ndim > 2:
        raise ValueError(f"Array 'data' must be at most two dimensional, but got data.ndim = {data.ndim}")


def hdquantiles(data, prob=(0.25, 0.5, 0.75), axis=None, var=False):
    """The quantiles of Harrell and Davis, weighted means of the order statistics, and with ``var`` their variances."""

    def one(data, p, var):
        x = _nm.sort(data.compressed()).reshape(-1)
        n = x.size
        out = _nm.full((2, len(p)), _nm.nan)
        if n < 2:
            return out if var else out[0]
        v = _nm.arange(n + 1) / float(n)
        for i, q in enumerate(p.tolist()):
            weights = _nm.diff(_beta_cdf(v, (n + 1) * q, (n + 1) * (1 - q)))
            mean = _nm.dot(weights, x)
            out[0, i] = mean
            out[1, i] = _nm.dot(weights, (x - mean) ** 2)
        out[0, p == 0] = x[0]
        out[0, p == 1] = x[-1]
        if var:
            out[1, (p == 0) | (p == 1)] = _nm.nan
            return out
        return out[0]

    data = _ma.array(data, copy=False, dtype=_nm.float64)
    p = _nm.atleast_1d(_nm.asarray(prob))
    if axis is None or data.ndim == 1:
        out = one(data, p, var)
    else:
        _two_dimensional(data)
        out = _ma.apply_along_axis(one, axis, data, p, var)
    return _ma.fix_invalid(out, copy=False)


def hdmedian(data, axis=-1, var=False):
    """The median of :func:`hdquantiles`."""
    return hdquantiles(data, [0.5], axis=axis, var=var).squeeze()


def hdquantiles_sd(data, prob=(0.25, 0.5, 0.75), axis=None):
    """The standard errors of :func:`hdquantiles`, by the jackknife."""

    def one(data, p):
        x = _nm.sort(data.compressed())
        n = len(x)
        out = _nm.full(len(p), _nm.nan)
        if n < 2:
            return out
        v = _nm.arange(n) / float(n - 1)
        for i, q in enumerate(p.tolist()):
            weights = _nm.diff(_beta_cdf(v, n * q, n * (1 - q)))
            left_out = _nm.zeros(n)  # the estimate without each value in turn
            left_out[1:] = _nm.cumsum(weights * x[:-1])
            left_out[:-1] += _nm.cumsum((weights * x[1:])[::-1])[::-1]
            out[i] = _nm.sqrt(left_out.var() * (n - 1))
        return out

    data = _ma.array(data, copy=False, dtype=_nm.float64)
    p = _nm.atleast_1d(_nm.asarray(prob))
    if axis is None:
        out = one(data, p)
    else:
        _two_dimensional(data)
        out = _ma.apply_along_axis(one, axis, data, p)
    return _ma.fix_invalid(out, copy=False).ravel()


def trimmed_mean_ci(data, limits=(0.2, 0.2), inclusive=(True, True), alpha=0.05, axis=None):
    """The confidence interval of the trimmed mean, by Tukey and McLaughlin."""
    data = _ma.array(data, copy=False)
    trimmed = basic.trimr(data, limits=limits, inclusive=inclusive, axis=axis)
    mean = trimmed.mean(axis)
    error = basic.trimmed_stde(data, limits=limits, inclusive=inclusive, axis=axis)
    half = special.stdtrit(trimmed.count(axis) - 1, 1 - alpha / 2.0) * error
    return _nm.asarray([_ma.filled(mean - half, _nm.nan), _ma.filled(mean + half, _nm.nan)])


def mjci(data, prob=(0.25, 0.5, 0.75), axis=None):
    """The standard errors of the quantiles, by Maritz and Jarrett."""

    def one(data, p):
        x = _nm.sort(data.compressed())
        n = x.size
        ranks = (p * n + 0.5).astype(int)
        out = _nm.empty(len(p))
        high = _nm.arange(1, n + 1, dtype=_nm.float64) / n
        low = high - 1.0 / n
        for i, m in enumerate(ranks.tolist()):
            weights = _beta_cdf(high, m - 1, n - m) - _beta_cdf(low, m - 1, n - m)
            first = _nm.dot(weights, x)
            out[i] = _nm.sqrt(_nm.maximum(_nm.dot(weights, x ** 2) - first ** 2, 0.0))  # 0 up to rounding
        return out

    data = _ma.array(data, copy=False)
    _two_dimensional(data)
    p = _nm.atleast_1d(_nm.asarray(prob))
    if axis is None:
        return one(data, p)
    return _ma.apply_along_axis(one, axis, data, p)


def mquantiles_cimj(data, prob=(0.25, 0.50, 0.75), alpha=0.05, axis=None):
    """The confidence intervals of the quantiles from the errors of :func:`mjci`."""
    z = special.ndtri(1 - min(alpha, 1 - alpha) / 2.0)
    quantiles = basic.mquantiles(data, prob, alphap=0, betap=0, axis=axis)
    error = mjci(data, prob, axis=axis)
    return (quantiles - z * error, quantiles + z * error)


def median_cihs(data, alpha=0.05, axis=None):
    """The confidence interval of the median, by Hettmansperger and Sheather."""

    def one(data, alpha):
        x = _nm.sort(data.compressed())
        n = len(x)
        alpha = min(alpha, 1 - alpha)

        def coverage(k):
            return binom.cdf(n - k, n, 0.5) - binom.cdf(k - 1, n, 0.5)

        k = max(int(binom.ppf(alpha / 2.0, n, 0.5)), 0)
        covered = coverage(k)
        if covered < 1 - alpha:
            k -= 1
            covered = coverage(k)
        inner = binom.cdf(n - k - 1, n, 0.5) - binom.cdf(k, n, 0.5)
        share = (covered - 1 + alpha) / (covered - inner)
        weight = (n - k) * share / float(k + (n - 2 * k) * share)
        return (weight * x[k] + (1 - weight) * x[k - 1], weight * x[n - k - 1] + (1 - weight) * x[n - k])

    data = _ma.array(data, copy=False)
    if axis is None:
        return one(data, alpha)
    _two_dimensional(data)
    return _ma.apply_along_axis(one, axis, data, alpha)


def compare_medians_ms(group_1, group_2, axis=None):
    """The one-sided p-value that two medians differ, from the errors of McKean and Schrader."""
    difference = abs(_ma.median(group_1, axis=axis) - _ma.median(group_2, axis=axis))
    error_1 = basic.stde_median(group_1, axis=axis)
    error_2 = basic.stde_median(group_2, axis=axis)
    with _nm.errstate(divide="ignore", invalid="ignore"):
        return 1 - special.ndtr(difference / _ma.sqrt(error_1 ** 2 + error_2 ** 2))


def idealfourths(data, axis=None):
    """The ideal fourths, estimates of the lower and upper quartiles."""

    def one(data):
        x = data.compressed()
        n = len(x)
        if n < 3:
            return [_nm.nan, _nm.nan]
        j, h = divmod(n / 4.0 + 5 / 12.0, 1)
        j = int(j)
        k = n - j
        return [(1 - h) * x[j - 1] + h * x[j], (1 - h) * x[k] + h * x[k - 1]]

    data = _ma.sort(_ma.asanyarray(data), axis=axis)
    if axis is None:
        return one(data)
    return _ma.apply_along_axis(one, axis, data)


def rsh(data, points=None):
    """Rosenblatt's shifted histogram estimate of the density at ``points``, by default those of ``data``."""
    data = _ma.array(data, copy=False)
    points = data if points is None else _nm.atleast_1d(_nm.asarray(points))
    if data.ndim != 1:
        raise AttributeError("The input array should be 1D only !")
    n = data.count()
    fourths = idealfourths(data, axis=None)
    h = 1.2 * (fourths[-1] - fourths[0]) / n ** (1.0 / 5)
    above = (data[:, None] <= points[None, :] + h).sum(0)
    below = (data[:, None] < points[None, :] - h).sum(0)
    return (above - below) / (2.0 * n * h)
