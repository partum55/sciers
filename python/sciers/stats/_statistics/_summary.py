"""Means, moments, the mode, spread, trimmed statistics and z-scores."""

import math
import operator
import warnings
from collections import namedtuple

import numers as _nm

from ... import special as _special
from . import _axis

__all__ = [
    "describe", "expectile", "gmean", "gstd", "gzscore", "hmean", "iqr", "kstat", "kstatvar", "kurtosis", "lmoment",
    "median_abs_deviation", "mode", "moment", "obrientransform", "pmean", "sem", "sigmaclip", "skew", "tmax", "tmean",
    "tmin", "trim1", "trim_mean", "trimboth", "tsem", "tstd", "tvar", "variation", "zmap", "zscore",
]

DescribeResult = namedtuple("DescribeResult", ("nobs", "minmax", "mean", "variance", "skewness", "kurtosis"))
ModeResult = namedtuple("ModeResult", ("mode", "count"))
SigmaclipResult = namedtuple("SigmaclipResult", ("clipped", "lower", "upper"))


def _data(x):
    """An array of at least one dimension, masked if ``x`` is."""
    return x if _nm.ma.isMaskedArray(x) else _nm.atleast_1d(x)


def _one(name, samples, params=(), **kwargs):
    return _axis.reduce(name, samples, params, **kwargs)[0][0]


def _means(name, a, weights, params, axis, dtype, nan_policy, keepdims, negative=None, p=None):
    a = _data(a)
    if dtype is None:
        arrays = [_axis.split_mask(x)[0] for x in (a, weights) if x is not None]
        dtype = _axis.floating(*arrays)
    else:
        dtype = _nm.dtype(dtype)
        a = a.astype(dtype)
        weights = None if weights is None else _data(weights).astype(dtype)
    if negative is not None and (_nm.asarray(_axis.split_mask(a)[0]) < 0).any():
        warnings.warn(f"The {negative} mean is only defined if all elements are non-negative; otherwise, the result "
                      "is NaN.", RuntimeWarning, stacklevel=3)
    return _one(name, [a, weights], params, axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)


def gmean(a, axis=0, dtype=None, weights=None, *, nan_policy="propagate", keepdims=False):
    """The geometric mean of ``a`` along ``axis``, weighted by ``weights``."""
    return _means("gmean", a, weights, (), axis, dtype, nan_policy, keepdims)


def hmean(a, axis=0, dtype=None, *, weights=None, nan_policy="propagate", keepdims=False):
    """The harmonic mean of ``a`` along ``axis``; NaN where a value is negative."""
    return _means("hmean", a, weights, (), axis, dtype, nan_policy, keepdims, negative="harmonic")


def pmean(a, p, *, axis=0, dtype=None, weights=None, nan_policy="propagate", keepdims=False):
    """The power mean of exponent ``p``, ``mean(a**p)**(1/p)``; the geometric mean for ``p = 0``."""
    if not isinstance(p, (int, float, _nm.integer)):
        raise ValueError("Power mean only defined for exponent of type int or float.")  # noqa: TRY004, SciPy's
    if p == 0:
        return gmean(a, axis=axis, dtype=dtype, weights=weights, nan_policy=nan_policy, keepdims=keepdims)
    if math.isinf(p):
        raise NotImplementedError("Power mean only implemented for finite `p`")
    return _means("pmean", a, weights, (p,), axis, dtype, nan_policy, keepdims, negative="power")


def mode(a, axis=0, nan_policy="propagate", keepdims=False):
    """The most frequent value along ``axis``, the smallest of them, and how often it occurs."""
    try:
        data = _axis.split_mask(a)[0]
    except TypeError:
        raise TypeError("Argument `a` is not recognized as numeric. Cannot interpret objects as numbers.") from None
    if data.dtype.kind not in "iufc":
        raise TypeError("Argument `a` is not recognized as numeric. Support for input that cannot be coerced to a "
                        "numeric array was removed in SciPy 1.11.0. Please consider `np.unique`.")
    dtype = data.dtype
    codes, values = _axis.codes(data)
    (value, count), _ = _axis.reduce("mode", [a if values is None else codes], axis=axis, nan_policy=nan_policy,
                                     keepdims=keepdims, dtype=_nm.float64, outputs=2)
    value, count = _nm.asarray(value), _nm.asarray(count)
    # A count of 0 goes with a mode that is NaN for lack of values; as SciPy, it is an integer in arrays.
    lacking = _nm.isnan(count)
    count = _nm.where(lacking, 0, count).astype(_nm.float64 if count.ndim == 0 and lacking else _nm.int64)
    if dtype.kind == "f" or not _nm.isnan(value).any():
        value = value.astype(_nm.int64 if values is not None else dtype)
        if values is not None:
            value = values[value]
    return ModeResult(_axis.scalar(value), _axis.scalar(count))


def moment(a, order=1, axis=0, nan_policy="propagate", *, center=None, keepdims=False, **renamed):
    """The central moment of ``order`` about ``center``, the mean by default; an array of orders gives an array whose
    first axis goes over them.
    """
    if renamed:
        # SciPy's old name of ``order``.
        if set(renamed) != {"moment"}:
            raise TypeError(f"moment() got an unexpected keyword argument {min(renamed)!r}")
        order = renamed["moment"]
    orders = _nm.atleast_1d(order)
    if orders.size == 0 or orders.ndim > 1:
        raise ValueError("`order` must be a scalar or a non-empty 1D array.")
    if not (orders == _nm.round(orders)).all():
        raise ValueError("All elements of `order` must be integral.")
    a = _data(a)
    arrays = [_axis.split_mask(a)[0]] + ([] if center is None else [_nm.asarray(center)])
    dtype = _axis.floating(*arrays)
    if center is not None:
        if _nm.size(center) != 1:
            raise NotImplementedError("an array of centers is not supported")
        center = float(_nm.asarray(center).reshape(()))
    outputs = (len(orders),) if _nm.ndim(order) else 1
    params = [_axis.eps(dtype), _nm.nan if center is None else center, *orders.tolist()]
    result = _one("moment", [a], params, axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype,
                  outputs=outputs)
    if center is not None and math.isnan(center):
        return result * _nm.nan
    return result


def skew(a, axis=0, bias=True, nan_policy="propagate", *, keepdims=False):
    """The skewness, the third central moment over the variance to the power 3/2; corrected for the size of the sample
    if ``bias`` is false. NaN where the values are constant.
    """
    a = _data(a)
    dtype = _axis.floating(_axis.split_mask(a)[0])
    return _one("skew", [a], (_axis.eps(dtype), bool(bias)), axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                dtype=dtype)


def kurtosis(a, axis=0, fisher=True, bias=True, nan_policy="propagate", *, keepdims=False):
    """The kurtosis, the fourth central moment over the variance squared, less 3 if ``fisher``; corrected for the size
    of the sample if ``bias`` is false. NaN where the values are constant.
    """
    a = _data(a)
    dtype = _axis.floating(_axis.split_mask(a)[0])
    return _one("kurtosis", [a], (_axis.eps(dtype), bool(fisher), bool(bias)), axis=axis, nan_policy=nan_policy,
                keepdims=keepdims, dtype=dtype)


def describe(a, axis=0, ddof=1, bias=True, nan_policy="propagate"):
    """The number of values, their smallest and largest, mean, variance, skewness and kurtosis along ``axis``."""
    a, mask = _axis.split_mask(a)
    if mask is not None:
        a = _nm.ma.masked_array(a, mask)
    if axis is None:
        a, axis = a.ravel(), 0
    a = _data(a)
    data = _axis.split_mask(a)[0]
    nan_policy = _axis.check_nan_policy(nan_policy)
    missing = _nm.isnan(data)
    if nan_policy == "raise" and missing.any():
        raise ValueError("The input contains nan values")
    omit = nan_policy == "omit" and bool(missing.any())
    if data.size == 0:
        raise ValueError("The input must not be empty.")
    if omit:
        nobs = (~missing).sum(axis=axis)
        low, high, mean = _nm.nanmin(data, axis=axis), _nm.nanmax(data, axis=axis), _nm.nanmean(data, axis=axis)
    else:
        nobs = _nm.int64(data.shape[axis])
        low, high, mean = data.min(axis=axis), data.max(axis=axis), data.mean(axis=axis)
        low, high, mean = (_axis.scalar(_nm.asarray(x)) for x in (low, high, mean))
    policy = "omit" if omit else "propagate"
    dtype = _axis.floating(data)
    variance = _one("var", [a], (_axis.eps(dtype), ddof), axis=axis, nan_policy=policy, dtype=dtype)
    skewness = skew(a, axis, bias=bias, nan_policy=policy)
    peak = kurtosis(a, axis, bias=bias, nan_policy=policy)
    return DescribeResult(nobs, (low, high), mean, variance, skewness, peak)


def sem(a, axis=0, ddof=1, nan_policy="propagate", *, keepdims=False):
    """The standard error of the mean: the standard deviation over the square root of the number of values."""
    return _one("sem", [_data(a)], (ddof,), axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def variation(a, axis=0, nan_policy="propagate", ddof=0, *, keepdims=False):
    """The coefficient of variation: the standard deviation over the mean."""
    return _one("variation", [_data(a)], (ddof,), axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def kstat(data, n=2, *, axis=None, nan_policy="propagate", keepdims=False):
    """The k-statistic of order ``n`` from 1 to 4, the unbiased estimator of the cumulant."""
    if n > 4 or n < 1:
        raise ValueError("k-statistics only supported for 1<=n<=4")
    return _one("kstat", [_data(data)], (int(n),), axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def kstatvar(data, n=2, *, axis=None, nan_policy="propagate", keepdims=False):
    """The unbiased estimate of the variance of the k-statistic of order ``n``, 1 or 2."""
    if n not in (1, 2):
        raise ValueError("Only n=1 or n=2 supported.")
    return _one("kstatvar", [_data(data)], (int(n),), axis=axis, nan_policy=nan_policy, keepdims=keepdims)


# -- Trimmed statistics ------------------------------------------------------------------------------------------------

def _trimmed(name, a, low, high, include, ddof, axis, nan_policy, keepdims, dtype=None):
    a = _data(a)
    params = (_nm.nan if low is None else low, _nm.nan if high is None else high, bool(include[0]), bool(include[1]),
              ddof)
    (result,), flags = _axis.reduce(name, [a], params, axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                                    dtype=dtype)
    # As SciPy: an error if no value is within the limits, or if a slice has none where omitted NaNs make it take the
    # slices one by one.
    if flags & _axis._OUTSIDE and (not flags & _axis._INSIDE
                                   or nan_policy == "omit" and _nm.isnan(_axis.split_mask(a)[0]).any()):
            raise ValueError("No array values within given limits")
    return result


def _limits(limits):
    return (None, None) if limits is None else limits


def tmean(a, limits=None, inclusive=(True, True), axis=None, *, nan_policy="propagate", keepdims=False):
    """The mean of the values within ``limits``."""
    low, high = _limits(limits)
    return _trimmed("tmean", a, low, high, inclusive, 0, axis, nan_policy, keepdims)


def tvar(a, limits=None, inclusive=(True, True), axis=0, ddof=1, *, nan_policy="propagate", keepdims=False):
    """The variance of the values within ``limits``."""
    low, high = _limits(limits)
    return _trimmed("tvar", a, low, high, inclusive, ddof, axis, nan_policy, keepdims)


def tstd(a, limits=None, inclusive=(True, True), axis=0, ddof=1, *, nan_policy="propagate", keepdims=False):
    """The standard deviation of the values within ``limits``."""
    low, high = _limits(limits)
    return _trimmed("tstd", a, low, high, inclusive, ddof, axis, nan_policy, keepdims)


def tsem(a, limits=None, inclusive=(True, True), axis=0, ddof=1, *, nan_policy="propagate", keepdims=False):
    """The standard error of the mean of the values within ``limits``."""
    low, high = _limits(limits)
    return _trimmed("tsem", a, low, high, inclusive, ddof, axis, nan_policy, keepdims)


def _extreme(name, a, low, high, inclusive, axis, nan_policy, keepdims):
    data = _axis.split_mask(a)[0]
    codes, values = _axis.codes(data) if low is None and high is None else (data, None)
    result = _trimmed(name, a if values is None else codes, low, high, (inclusive, inclusive), 0, axis, nan_policy,
                      keepdims, dtype=_nm.float64 if data.dtype.kind in "biu" else None)
    # Integers stay integers, unless there is a NaN to report.
    if data.dtype.kind in "biu" and not _nm.isnan(result).any():
        result = _nm.asarray(result)
        result = _axis.scalar(result.astype(data.dtype) if values is None else values[result.astype(_nm.int64)])
    return result


def tmin(a, lowerlimit=None, axis=0, inclusive=True, nan_policy="propagate", *, keepdims=False):
    """The smallest value that is at least ``lowerlimit``."""
    return _extreme("tmin", a, lowerlimit, None, inclusive, axis, nan_policy, keepdims)


def tmax(a, upperlimit=None, axis=0, inclusive=True, nan_policy="propagate", *, keepdims=False):
    """The largest value that is at most ``upperlimit``."""
    return _extreme("tmax", a, None, upperlimit, inclusive, axis, nan_policy, keepdims)


def trim_mean(a, proportiontocut, axis=0, *, nan_policy="propagate", keepdims=False):
    """The mean without the ``proportiontocut`` smallest and largest of the values."""
    a = _data(a)
    if proportiontocut < 0 or math.isnan(proportiontocut):
        raise ValueError("`proportiontocut` must be a non-negative number.")
    (result,), flags = _axis.reduce("trim_mean", [a], (proportiontocut,), axis=axis, nan_policy=nan_policy,
                                    keepdims=keepdims)
    if flags & _axis._TOO_BIG:
        raise ValueError("Proportion too big.")
    return result


def _cut(a, axis, low, high):
    """The values of ``a`` from position ``low`` to ``high`` along ``axis``, in the order of a partition."""
    a = _nm.partition(a, (low, high - 1), axis)
    index = [slice(None)] * a.ndim
    index[axis] = slice(low, high)
    return a[tuple(index)]


def trimboth(a, proportiontocut, axis=0):
    """``a`` without the ``proportiontocut`` smallest and largest of its values along ``axis``."""
    a = _nm.asarray(a)
    if a.size == 0:
        return a
    if axis is None:
        a, axis = a.ravel(), 0
    n = a.shape[axis]
    low = int(proportiontocut * n)
    high = n - low
    if low >= high:
        raise ValueError("Proportion too big.")
    return _cut(a, axis, low, high)


def trim1(a, proportiontocut, tail="right", axis=0):
    """``a`` without the ``proportiontocut`` largest of its values along ``axis``, or the smallest for
    ``tail='left'``.
    """
    a = _nm.asarray(a)
    if axis is None:
        a, axis = a.ravel(), 0
    n = a.shape[axis]
    if proportiontocut >= 1:
        return []
    tail = tail.lower()
    if tail not in ("right", "left"):
        raise ValueError("`tail` must be 'right' or 'left'.")
    low = 0 if tail == "right" else int(proportiontocut * n)
    high = n - int(proportiontocut * n) if tail == "right" else n
    return _cut(a, axis, low, high)


def sigmaclip(a, low=4.0, high=4.0, *, nan_policy="propagate"):
    """Drops the values more than ``low`` standard deviations below the mean or ``high`` above it until there are none,
    and gives what is left and the last bounds.
    """
    c = _nm.asarray(a).ravel()
    nan_policy = _axis.check_nan_policy(nan_policy)
    missing = _nm.isnan(c)
    if missing.any():
        if nan_policy == "raise":
            raise ValueError("The input contains nan values")
        if nan_policy == "propagate":
            nan = _axis.floating(c).type(_nm.nan)
            return SigmaclipResult(c[:0], nan, nan)
        c = c[~missing]
    while True:
        std, mean = c.std() if c.size else _nm.nan, c.mean() if c.size else _nm.nan
        lower, upper = mean - std * low, mean + std * high
        size = c.size
        c = c[(c >= lower) & (c <= upper)]
        if c.size == size:
            return SigmaclipResult(c, lower, upper)


# -- z-scores ----------------------------------------------------------------------------------------------------------

def _zmap(scores, compare, axis, ddof, nan_policy, constant):
    arrays = [_axis.split_mask(x)[0] for x in (scores, compare)]
    dtype = _axis.floating(*arrays)
    if axis is not None:
        _axis.check_axis(axis, arrays[1].ndim)
    if axis is not None and arrays[0].ndim != arrays[1].ndim:
        # The mean and deviation of ``compare`` by themselves, broadcast with ``scores`` as arrays are.
        data = _nm.ma.asarray(compare).astype(dtype)
        if _axis.check_nan_policy(nan_policy) == "raise" and _nm.isnan(data).any():
            raise ValueError("The input contains nan values")
        if nan_policy == "omit":
            data = _nm.ma.masked_where(_nm.isnan(data.data), data)
        mean = _nm.ma.getdata(data.mean(axis=axis, keepdims=True))
        deviation = _nm.ma.getdata(data.var(axis=axis, ddof=ddof, keepdims=True)) ** 0.5
        with _nm.errstate(divide="ignore", invalid="ignore"):
            return ((arrays[0].astype(dtype) - mean) / deviation).astype(dtype)
    params = (_axis.eps(dtype), ddof, constant)
    out, axes, flags = _axis.elementwise("zmap", scores, [compare], params, axis=axis, nan_policy=nan_policy)
    if flags & _axis._SMALL:
        _axis.warn_small([compare], axes, nan_policy)
    return out.astype(dtype)


def zscore(a, axis=0, ddof=0, nan_policy="propagate"):
    """``a`` in standard deviations from its mean along ``axis``; NaN where it is constant."""
    return _zmap(a, a, axis, ddof, nan_policy, True)


def zmap(scores, compare, axis=0, ddof=0, nan_policy="propagate"):
    """``scores`` in standard deviations from the mean of ``compare`` along ``axis``."""
    return _zmap(scores, compare, axis, ddof, nan_policy, scores is compare)


def gzscore(a, *, axis=0, ddof=0, nan_policy="propagate"):
    """:func:`zscore` of the logarithms of ``a``."""
    data, mask = _axis.split_mask(a)
    with _nm.errstate(divide="ignore", invalid="ignore"):
        logs = _nm.log(data.astype(_axis.floating(data)))
    return zscore(logs if mask is None else _nm.ma.masked_array(logs, mask), axis=axis, ddof=ddof,
                  nan_policy=nan_policy)


def gstd(a, axis=0, ddof=1, *, keepdims=False, nan_policy="propagate"):
    """The geometric standard deviation: the exponential of the standard deviation of the logarithms."""
    data, mask = _axis.split_mask(a)
    dtype = _axis.floating(data)
    if axis is not None:
        _axis.check_axis(axis, data.ndim)
    with _nm.errstate(divide="ignore", invalid="ignore"):
        logs = _nm.log(data.astype(dtype))
    if mask is not None:
        logs = _nm.ma.masked_array(logs, mask)
    result = _one("var", [_data(logs)], (_axis.eps(dtype), ddof), axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                  dtype=dtype)
    with _nm.errstate(invalid="ignore"):
        result = _nm.exp(result ** 0.5)
    if (data <= 0).any():
        warnings.warn("The geometric standard deviation is only defined if all elements are greater than or equal to "
                      "zero; otherwise, the result is NaN.", RuntimeWarning, stacklevel=2)
    return result


def obrientransform(*samples, nan_policy="propagate"):
    """O'Brien's transformation of every sample, whose means are their variances: a tuple of arrays."""
    nan_policy = _axis.check_nan_policy(nan_policy)
    arrays = [_nm.asarray(x) for x in samples]
    dtype = _axis.floating(*arrays) if arrays else None
    results = []
    for x, a in zip(samples, (x.astype(dtype) for x in arrays)):
        hidden = _nm.ma.getmaskarray(x) if _nm.ma.isMaskedArray(x) else _nm.zeros(a.shape, dtype=bool)
        missing = _nm.isnan(a) & ~hidden
        if nan_policy == "raise" and missing.any():
            raise ValueError("The input contains nan values")
        kept = a[~(hidden | missing)] if nan_policy == "omit" else a[~hidden]
        n = a.size - int(missing.sum()) - int(hidden.sum())
        with _nm.errstate(divide="ignore", invalid="ignore"):
            mean = kept.sum() / kept.size
            total = ((kept - mean) ** 2).sum() / kept.size * n
            result = ((n - 1.5) * n * (a - mean) ** 2 - 0.5 * total) / ((n - 1) * (n - 2))
        results.append(_nm.ma.masked_array(result, hidden) if hidden.any() else result)
    return tuple(results)


# -- Spread ------------------------------------------------------------------------------------------------------------

_INTERPOLATIONS = ("lower", "midpoint", "higher", "nearest")


def iqr(x, axis=None, rng=(25, 75), scale=1.0, nan_policy="propagate", interpolation="linear", keepdims=False):
    """The difference between the percentiles ``rng`` of the values along ``axis``, over ``scale``."""
    if isinstance(scale, str):
        if scale.lower() != "normal":
            raise ValueError(f"{scale} not a valid scale for `iqr`")
        scale = float(2.0 * math.sqrt(2.0) * _special.erfinv(0.5))
    if len(rng) != 2:
        raise TypeError("`rng` must be a two element sequence.")
    if _data(x).dtype.kind == "b":
        raise ValueError("`x` must have real dtype.")
    low, high = float(rng[0]), float(rng[1])
    if math.isnan(low) or math.isnan(high):
        raise ValueError("`rng` must not contain NaNs.")
    low, high = sorted((low / 100, high / 100))
    if low < 0 or high > 1:
        raise ValueError("Elements of `rng` must be in the range [0, 100].")
    if interpolation in _INTERPOLATIONS:
        interpolation = "_" + interpolation
    elif interpolation != "linear":
        methods = ("inverted_cdf", "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf",
                   "hazen", "weibull", "median_unbiased", "normal_unbiased", "harrell-davis")
        if interpolation not in methods:
            raise ValueError(f"`method` must be one of {set(methods)}")
    result = _one("range", [_data(x)], (low, high), word=interpolation, axis=axis, nan_policy=nan_policy,
                  keepdims=keepdims)
    return result if _nm.ndim(scale) == 0 and scale == 1.0 else result / scale


def _deviations(x, axis, center, nan_policy):
    """``|x - center(x)|`` along the last axis, which ``axis`` is moved to."""
    data, mask = _axis.split_mask(x)
    data = _nm.atleast_1d(data).astype(_axis.floating(data))
    if mask is not None:
        data = _nm.where(mask, _nm.nan, data)
        nan_policy = "omit"
    axes = _axis.check_axis(axis, data.ndim)
    if axes is None:
        data = data.ravel()
    else:
        data = _nm.moveaxis(data, axes, tuple(range(-len(axes), 0)))
        data = data.reshape(data.shape[:data.ndim - len(axes)] + (-1,))
    missing = _nm.isnan(data)
    if nan_policy == "raise" and missing.any():
        raise ValueError("The input contains nan values")
    if data.shape[-1] == 0:
        return data, axes
    if nan_policy != "omit" or not missing.any():
        return _nm.abs(data - _nm.expand_dims(center(data, axis=-1), -1)), axes
    out = _nm.full(data.shape, _nm.nan, dtype=data.dtype)
    for i in _nm.ndindex(data.shape[:-1]):
        kept = data[i][~missing[i]]
        if kept.size:
            out[i][:kept.size] = _nm.abs(kept - center(kept, axis=-1))
    return out, axes


def median_abs_deviation(x, axis=0, center=None, scale=1.0, nan_policy="propagate", *, keepdims=False):
    """The median of the distances of the values to their median, or to ``center(x, axis=...)``, over ``scale``."""
    if center is not None and not callable(center):
        raise TypeError(f"The argument 'center' must be callable. The given value {center!r} is not callable.")
    if isinstance(scale, str):
        if scale.lower() != "normal":
            raise ValueError(f"{scale} is not a valid scale value.")
        scale = 0.6744897501960817
    nan_policy = _axis.check_nan_policy(nan_policy)
    if center is None or center is _nm.median:
        result = _one("mad", [_data(x)], axis=axis, nan_policy=nan_policy, keepdims=keepdims)
    else:
        deviations, axes = _deviations(x, axis, center, nan_policy)
        ndim = max(1, _nm.ndim(x))
        result = _one("median", [deviations], axis=-1, nan_policy=nan_policy)
        result = _axis.scalar(_nm.asarray(result).reshape(_axis.kept_shape(_nm.shape(result), axes, ndim, keepdims)))
    return result / scale


def expectile(a, alpha=0.5, *, weights=None, axis=0, nan_policy="propagate", keepdims=False):
    """The expectile of level ``alpha``: the least squares analogue of a quantile, the mean for ``alpha = 0.5``."""
    if alpha < 0 or alpha > 1:
        raise ValueError("The expectile level alpha must be in the range [0, 1].")
    return _one("expectile", [_data(a), weights], (alpha,), axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def lmoment(sample, order=None, *, axis=0, sorted=False, standardize=True, nan_policy="propagate", keepdims=False):
    """The L-moments of ``sample`` of the orders ``order``, 1 to 4 by default, as ratios to the second above the
    second if ``standardize``. An array of orders gives an array whose first axis goes over them.
    """
    try:
        data = _axis.split_mask(sample)[0]
    except TypeError:
        data = None  # objects, which numers does not hold
    if data is None or data.dtype.kind not in "biuf":
        raise ValueError("`sample` must be an array of real numbers.")
    orders = _nm.arange(1, 5) if order is None else _nm.asarray(order)
    if orders.dtype.kind not in "iu" or orders.size == 0 or orders.ndim > 1 or (orders <= 0).any():
        raise ValueError("`order` must be a scalar or a non-empty array of positive integers.")
    if axis is not None and not isinstance(axis, tuple):
        try:
            axis = operator.index(axis)
        except TypeError:
            raise ValueError("`axis` must be an integer.") from None
    for name, value in (("sorted", sorted), ("standardize", standardize)):
        if value not in (True, False):
            raise ValueError(f"`{name}` must be True or False.")
    outputs = (orders.size,) if orders.ndim else 1
    params = [bool(standardize), bool(sorted), *_nm.atleast_1d(orders).tolist()]
    return _one("lmoment", [_data(sample)], params, axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                outputs=outputs)
