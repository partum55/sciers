"""Ranks, quantiles, percentiles and histograms."""

import math
from collections import namedtuple

import numers as _nm

from . import _axis

__all__ = [
    "cumfreq", "estimated_cdf", "percentileofscore", "quantile", "rankdata", "relfreq", "scoreatpercentile",
    "tiecorrect",
]

CumfreqResult = namedtuple("CumfreqResult", ("cumcount", "lowerlimit", "binsize", "extrapoints"))
RelfreqResult = namedtuple("RelfreqResult", ("frequency", "lowerlimit", "binsize", "extrapoints"))

_RANKS = ("average", "min", "max", "dense", "ordinal")


def rankdata(a, method="average", *, axis=None, nan_policy="propagate"):
    """The ranks of the values along ``axis``, from 1; ``method`` says which rank equal values get."""
    if method not in _RANKS:
        raise ValueError(f'unknown method "{method}"')
    x = _nm.asarray(a)
    if axis is None:
        x, axis = x.ravel(), -1
    dtype = _axis.floating(x)
    if x.size == 0:
        return _nm.empty_like(x, dtype=dtype)
    out = _axis.elementwise("rank", _axis.codes(x)[0], [], word=method, axis=axis, nan_policy=nan_policy)[0]
    return out.astype(dtype)


def tiecorrect(rankvals):
    """The factor by which ties lower the variance of rank sums: 1 without ties."""
    x = _nm.asarray(rankvals).ravel()
    return float(_axis.reduce("tiecorrect", [x], axis=None, dtype=_nm.float64)[0][0])


# -- Quantiles ---------------------------------------------------------------------------------------------------------

_HYNDMAN_FAN = ("inverted_cdf", "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf", "hazen",
                "weibull", "linear", "median_unbiased", "normal_unbiased")
_UNWEIGHTED = ("harrell-davis", "_lower", "_midpoint", "_higher", "_nearest", "round_outward", "round_inward",
               "round_nearest")


def _quantiles(name, x, p, weights, method, axis, nan_policy, keepdims):
    """The shared part of ``quantile`` and ``estimated_cdf``, whose arguments are ``p`` or ``y``."""
    # A number of Python takes the precision of ``x``, as in NumPy's operations.
    weak = type(p) in (int, float)
    x, p = _nm.asarray(x), _nm.asarray(p)
    weights = None if weights is None else _nm.asarray(weights)
    if x.dtype.kind not in "iuf":
        raise ValueError("`x` must have real dtype.")
    if name == "quantile" and p.dtype.kind != "f":
        raise ValueError("`p` must have real floating dtype.")
    if name != "quantile" and p.dtype.kind not in "iuf":
        raise ValueError("`y` must have real dtype.")
    if weights is not None and weights.dtype.kind not in "iuf":
        raise ValueError("`weights` must have real dtype.")
    dtype = _axis.floating(x, None if weak else p, weights)
    ndim = max(x.ndim, p.ndim)
    flat = axis is None
    if flat:
        x, p, axis = x.ravel(), p.ravel(), 0
    elif _nm.iterable(axis) or int(axis) != axis:
        raise ValueError("`axis` must be an integer or None.")
    elif axis >= ndim or axis < -ndim:
        raise ValueError("`axis` is not compatible with the shapes of the inputs.")
    axis = int(axis)
    methods = _HYNDMAN_FAN + _UNWEIGHTED if name == "quantile" else _HYNDMAN_FAN
    if method not in methods:
        raise ValueError(f"`method` must be one of {set(methods)}")
    if weights is not None and method in _UNWEIGHTED:
        raise ValueError(f"`method='{method}'` does not support `weights`.")
    nan_policy = _axis.check_nan_policy(nan_policy)
    if keepdims not in (None, True, False):
        raise ValueError("If specified, `keepdims` must be True or False.")
    if nan_policy == "raise" and _nm.isnan(x).any():
        raise ValueError("The input contains nan values")
    n = max(x.ndim, p.ndim, 1)
    x = x.reshape((1,) * (n - x.ndim) + x.shape)
    p = p.reshape((1,) * (n - p.ndim) + p.shape)
    at = axis % n
    if x.shape[at] == 0 and name == "quantile":
        x = _nm.full(x.shape[:at] + (1,) + x.shape[at + 1:], _nm.nan, dtype=dtype)
    count = p.shape[at]
    if keepdims is False and count != 1:
        what = "p" if name == "quantile" else "y"
        raise ValueError(f"`keepdims` may be False only if the length of `{what}` along `axis` is 1.")
    keepdims = count != 1 if keepdims is None else keepdims
    samples = [x, p]
    if weights is not None:
        x, weights = _nm.broadcast_arrays(x, weights)
        samples = [x, weights, p]
    params = (nan_policy == "omit", weights is not None) if name == "quantile" else (nan_policy == "omit",)
    res = _axis.apply(name, samples, params, word=method, axis=at)[0]
    if flat and keepdims:
        res = res.reshape((1,) * (ndim - 1) + res.shape)
        at = -1
    res = _nm.moveaxis(res, -1, at)
    if not keepdims:
        res = _nm.squeeze(res, axis=at)
    return _axis.scalar(res.astype(dtype))


def quantile(x, p, *, method="linear", axis=0, nan_policy="propagate", keepdims=None, weights=None):
    """The quantiles ``p``, from 0 to 1, of the values of ``x`` along ``axis``, by one of the methods of
    ``numpy.quantile``, ``'harrell-davis'`` or one of the three ``'round_*'`` methods for trimming.
    """
    return _quantiles("quantile", x, p, weights, method, axis, nan_policy, keepdims)


def estimated_cdf(x, y, *, method="linear", axis=0, nan_policy="propagate", keepdims=None):
    """The estimate from the sample ``x`` of the cumulative distribution function at ``y``: the inverse of
    :func:`quantile`.
    """
    return _quantiles("estimated_cdf", x, y, None, method, axis, nan_policy, keepdims)


def percentileofscore(a, score, kind="rank", nan_policy="propagate"):
    """The percentage of the values of ``a`` that are below ``score``; ``kind`` says how those equal to it count."""
    a, score = _nm.asarray(a), _nm.asarray(score)
    if a.ndim != 1:
        raise ValueError("`a` must be 1-dimensional.")
    nan_policy = _axis.check_nan_policy(nan_policy)
    n = len(a)
    missing = _nm.isnan(a)
    if nan_policy == "raise" and (missing.any() or _nm.isnan(score).any()):
        raise ValueError("The input contains nan values")
    if missing.any():
        a = a[~missing]
        n = len(a) if nan_policy == "omit" else 0
    if n == 0:
        out = _nm.full(score.shape, _nm.nan, dtype=_nm.float64)
    else:
        if kind not in ("rank", "strict", "weak", "mean"):
            raise ValueError("kind can only be 'rank', 'strict', 'weak' or 'mean'")
        if score.size == 1:  # counting takes less than sorting
            left = _nm.full(score.shape, _nm.count_nonzero(a < score))
            right = _nm.full(score.shape, _nm.count_nonzero(a <= score))
        else:
            a = _nm.sort(a)
            left = _nm.asarray(_nm.searchsorted(a, score, side="left"))
            right = _nm.asarray(_nm.searchsorted(a, score, side="right"))
        if kind == "rank":
            out = (left + right + (left < right)) * (50.0 / n)
        elif kind == "strict":
            out = left * (100.0 / n)
        elif kind == "weak":
            out = right * (100.0 / n)
        else:
            out = (left + right) * (50.0 / n)
        out = _nm.where(_nm.isnan(score), _nm.nan, out)
    return _axis.scalar(_nm.asarray(out))


def scoreatpercentile(a, per, limit=(), interpolation_method="fraction", axis=None):
    """The value at the percentile ``per``, from 0 to 100, of ``a``."""
    a = _nm.asarray(a)
    if a.size == 0:
        if _nm.isscalar(per):
            return _nm.nan
        return _nm.full(_nm.shape(per), _nm.nan, dtype=_nm.float64)
    if limit:
        a = a[(limit[0] <= a) & (a <= limit[1])]
    ordered = _nm.sort(a, axis=axis)
    return _percentile(ordered, per, interpolation_method, 0 if axis is None else axis)


def _percentile(ordered, per, method, axis):
    if not _nm.isscalar(per):
        return _nm.array([_percentile(ordered, i, method, axis) for i in per])
    if not 0 <= per <= 100:
        raise ValueError("percentile must be in the range [0, 100]")
    position = per / 100.0 * (ordered.shape[axis] - 1)
    if int(position) != position:
        if method == "lower":
            position = math.floor(position)
        elif method == "higher":
            position = math.ceil(position)
        elif method != "fraction":
            raise ValueError("interpolation_method can only be 'fraction', 'lower' or 'higher'")
    i = int(position)
    index = [slice(None)] * ordered.ndim
    if i == position:
        index[axis] = slice(i, i + 1)
        return _nm.add.reduce(ordered[tuple(index)], axis=axis) / 1.0
    index[axis] = slice(i, i + 2)
    shape = [1] * ordered.ndim
    shape[axis] = 2
    weights = _nm.array([i + 1 - position, position - i]).reshape(shape)
    return _nm.add.reduce(ordered[tuple(index)] * weights, axis=axis) / weights.sum()


# -- Histograms --------------------------------------------------------------------------------------------------------

def _histogram(a, numbins, limits, weights):
    """The count, or weight, in each bin, the lower limit, the width of the bins, the number of values outside them and
    the total.
    """
    seen = ~_nm.ma.getmaskarray(a).ravel() if _nm.ma.isMaskedArray(a) else slice(None)
    a = _nm.asarray(_nm.ma.getdata(a)).ravel()[seen]
    weights = None if weights is None else _nm.asarray(weights).ravel()[seen]
    if a.dtype.kind == "c" or weights is not None and weights.dtype.kind == "c":
        raise ValueError("`a` and (if specified) `weights` must have real dtype.")
    dtype = _axis.floating(a, weights)
    a = a.astype(dtype)
    if limits is None:
        if a.size == 0:
            limits = (0.0, 1.0)
        else:
            low, high = a.min(), a.max()
            with _nm.errstate(divide="ignore", invalid="ignore"):
                pad = (high - low) / (2.0 * _nm.float64(numbins - 1.0))
            limits = (low - pad, high + pad)
    else:
        if not (_nm.iterable(limits) and len(limits) == 2 and limits[0] < limits[1]):
            raise ValueError("If specified, `defaultreallimits` must be given as an iterable in the order (lower "
                             "limit, upper limit).")
        if weights is not None and (weights < 0).any():
            raise ValueError("All `weights` must be non-negative.")
    edges = _nm.linspace(limits[0], limits[1], numbins + 1, dtype=dtype)
    if weights is None:
        hist = _nm.diff(_nm.searchsorted(_nm.sort(a), edges, side="left"))
        hist[-1] += _nm.count_nonzero(a == edges[-1])
        total = a.size
        outside = a.size - hist.sum()
    else:
        order = _nm.argsort(a)
        weights, a = weights[order], a[order]
        cumulative = _nm.concatenate((_nm.zeros(1, dtype=dtype), _nm.cumsum(weights.astype(dtype))))
        hist = _nm.diff(cumulative[_nm.searchsorted(a, edges, side="left")])
        hist[-1] += weights[a == edges[-1]].sum()
        total = cumulative[-1]
        outside = a.size - _nm.count_nonzero((edges[0] <= a) & (a <= edges[-1]))
    return hist.astype(dtype), dtype.type(limits[0]), edges[1] - edges[0], outside, total


def cumfreq(a, numbins=10, defaultreallimits=None, weights=None):
    """The cumulative histogram of ``a``."""
    hist, lower, width, outside, _ = _histogram(a, numbins, defaultreallimits, weights)
    return CumfreqResult(_nm.cumsum(hist), lower, width, outside)


def relfreq(a, numbins=10, defaultreallimits=None, weights=None):
    """The histogram of ``a`` as shares of the total."""
    hist, lower, width, outside, total = _histogram(a, numbins, defaultreallimits, weights)
    with _nm.errstate(divide="ignore", invalid="ignore"):
        return RelfreqResult(hist / total, lower, width, outside)
