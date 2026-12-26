"""Statistics of the values that fall into bins.

Follows ``scipy/stats/_binned_statistic.py``; see ``crates/sciers/THIRD_PARTY.md``.
"""

import operator
import warnings
from collections import namedtuple

import numers as _nm

__all__ = ["binned_statistic", "binned_statistic_2d", "binned_statistic_dd"]

BinnedStatisticResult = namedtuple("BinnedStatisticResult", ("statistic", "bin_edges", "binnumber"))
BinnedStatistic2dResult = namedtuple("BinnedStatistic2dResult", ("statistic", "x_edge", "y_edge", "binnumber"))
BinnedStatisticddResult = namedtuple("BinnedStatisticddResult", ("statistic", "bin_edges", "binnumber"))

_NAMED = ("mean", "median", "count", "sum", "std", "min", "max")


def binned_statistic(x, values, statistic="mean", bins=10, range=None):
    """``statistic`` of the ``values`` whose ``x`` falls in each of the ``bins``."""
    if _nm.iterable(bins) and len(bins) != 1:
        bins = [_nm.asarray(bins, dtype=float)]
    if range is not None and len(range) == 2:
        range = [range]
    result, edges, numbers = binned_statistic_dd([x], values, statistic, bins, range)
    return BinnedStatisticResult(result, edges[0], numbers)


def binned_statistic_2d(x, y, values, statistic="mean", bins=10, range=None, expand_binnumbers=False):
    """``statistic`` of the ``values`` whose ``(x, y)`` falls in each bin of a grid."""
    count = len(bins) if _nm.iterable(bins) else 1
    if count != 1 and count != 2:
        edges = _nm.asarray(bins, dtype=float)
        bins = [edges, edges]
    result, edges, numbers = binned_statistic_dd([x, y], values, statistic, bins, range,
                                                 expand_binnumbers=expand_binnumbers)
    return BinnedStatistic2dResult(result, edges[0], edges[1], numbers)


def binned_statistic_dd(sample, values, statistic="mean", bins=10, range=None, expand_binnumbers=False,
                        binned_statistic_result=None):
    """``statistic`` of the ``values`` whose points of ``sample`` fall in each bin of a grid of any dimension.

    ``statistic`` is one of ``'mean'``, ``'std'``, ``'median'``, ``'count'``, ``'sum'``, ``'min'``, ``'max'``, or a
    function of the values in a bin. ``binned_statistic_result`` reuses the bins of an earlier result.
    """
    if not callable(statistic) and statistic not in _NAMED:
        raise ValueError(f"invalid statistic {statistic!r}")
    try:
        bins = operator.index(bins)
    except TypeError:
        pass
    sample = _nm.asarray(sample) if getattr(sample, "ndim", None) == 2 else _nm.atleast_2d(_nm.asarray(sample)).T
    if _nm.isnan(sample).any():
        raise ValueError("The sample on which `values` is to be binned contains at least one NaN, and the meaning is "
                         "ambiguous. Consider removing or replacing with numerical outliers.")
    length, ndim = sample.shape
    if values is None and statistic == "count":
        values = _nm.zeros(length)
    values = _nm.asarray(values)
    input_shape = list(values.shape)
    values = _nm.atleast_2d(values)
    vdim, vlen = values.shape
    if statistic != "count" and vlen != length:
        raise AttributeError("The number of `values` elements must match the length of each `sample` dimension.")
    if _nm.iterable(bins):
        if len(bins) != ndim:
            raise AttributeError("The dimension of bins must be equal to the dimension of the sample x.")
    else:
        bins = ndim * [bins]
    if binned_statistic_result is None:
        nbin, edges = _bin_edges(sample, bins, range)
        numbers = _bin_numbers(sample, nbin, edges)
    else:
        edges = binned_statistic_result.bin_edges
        nbin = [len(edges[i]) + 1 for i in _builtin_range(ndim)]
        numbers = binned_statistic_result.binnumber
        if numbers.ndim > 1:
            numbers = _nm.ravel_multi_index(tuple(numbers), nbin)
    total = 1
    for n in nbin:
        total *= n
    dtype = _nm.result_type(values.dtype, _nm.float64)
    result = _fill(statistic, numbers, values, total, dtype)
    result = result.reshape([vdim, *nbin])
    result = result[(slice(None),) + ndim * (slice(1, -1),)]
    if expand_binnumbers and ndim > 1:
        numbers = _nm.asarray(_nm.unravel_index(numbers, nbin))
    result = result.reshape(input_shape[:-1] + [n - 2 for n in nbin])
    return BinnedStatisticddResult(result, edges, numbers)


_builtin_range = range


def _count(numbers, total, weights=None):
    """``bincount`` of real or complex weights."""
    if weights is not None and weights.dtype.kind == "c":
        return _count(numbers, total, weights.real) + 1j * _count(numbers, total, weights.imag)
    return _nm.bincount(numbers, weights, minlength=total)


def _fill(statistic, numbers, values, total, dtype):
    """One row per row of ``values``: the statistic of the values of every bin number."""
    vdim = values.shape[0]
    if statistic == "count":
        return _nm.tile(_count(numbers, total).astype(_nm.float64), (vdim, 1))
    result = _nm.full([vdim, total], _nm.nan, dtype=dtype)
    if statistic in ("mean", "std", "sum") or statistic is _nm.mean or statistic is _nm.std or statistic is _nm.sum:
        count = _count(numbers, total)
        used = count.nonzero()[0]
        for row, v in zip(result, values):
            sums = _count(numbers, total, v)
            if statistic == "sum" or statistic is _nm.sum:
                row[:] = sums
            elif statistic == "mean" or statistic is _nm.mean:
                row[used] = sums[used] / count[used]
            else:
                delta = v - sums[numbers] / count[numbers]
                row[used] = _nm.sqrt(_count(numbers, total, (delta * _nm.conj(delta)).real)[used] / count[used])
        return result.real if statistic == "std" or statistic is _nm.std else result
    if statistic == "median" or statistic is _nm.median:
        for row, v in zip(result, values):
            order = _nm.lexsort((v, numbers))
            _, start, count = _nm.unique(numbers[order], return_index=True, return_counts=True)
            middle = start + (count - 1) / 2
            low = v[order][_nm.floor(middle).astype(int)]
            high = v[order][_nm.ceil(middle).astype(int)]
            row[numbers[order][start]] = (low + high) / 2
        return result
    if statistic in ("min", "max") or statistic is _nm.min or statistic is _nm.max:
        lowest = statistic == "min" or statistic is _nm.min
        for row, v in zip(result, values):
            order = _nm.argsort(v)
            if lowest:
                order = order[::-1]
            # The last value written to a bin stays.
            row[numbers[order]] = v[order]
        return result
    with _nm.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            empty = statistic([])
        except Exception:  # noqa: BLE001, whatever it raises for no values
            empty = _nm.nan
    if _nm.asarray(empty).dtype.kind == "c":
        result = result.astype(_nm.complex128)
    result[:] = empty
    order = _nm.argsort(numbers, kind="stable")
    found, start = _nm.unique(numbers[order], return_index=True)
    ends = start.tolist()[1:] + [len(order)]
    for k, v in enumerate(values):
        for number, i, j in zip(found.tolist(), start.tolist(), ends):
            value = statistic(_nm.array(v[order[i:j]]))
            if _nm.asarray(value).dtype.kind == "c" and result.dtype.kind != "c":
                result = result.astype(_nm.complex128)
            result[k, number] = value
    return result


def _bin_edges(sample, bins, range):
    """The number of bins of every dimension, with one below and one above, and their edges."""
    ndim = sample.shape[1]
    dtype = sample.dtype if sample.dtype.kind == "f" else _nm.float64
    if range is None:
        finite = sample.astype(_nm.float64)
        finite[_nm.isinf(finite)] = _nm.nan
        low = _nm.atleast_1d(_nm.nanmin(finite, axis=0)).tolist()
        high = _nm.atleast_1d(_nm.nanmax(finite, axis=0)).tolist()
    else:
        if len(range) != ndim:
            raise ValueError(f"range given for {len(range)} dimensions; {ndim} required")
        for i, (start, stop) in enumerate(range):
            if stop < start:
                where = f"dimension {i + 1} of " if ndim > 1 else ""
                raise ValueError(f"In {where}range, start must be <= stop")
        low = [float(r[0]) for r in range]
        high = [float(r[1]) for r in range]
    nbin, edges = [], []
    for i in _builtin_range(ndim):
        if low[i] == high[i]:
            low[i], high[i] = low[i] - 0.5, high[i] + 0.5
        if _nm.isscalar(bins[i]):
            edges.append(_nm.linspace(low[i], high[i], bins[i] + 1, dtype=dtype))
        else:
            edges.append(_nm.asarray(bins[i], dtype=dtype))
        nbin.append(len(edges[i]) + 1)
    return nbin, edges


def _bin_numbers(sample, nbin, edges):
    """The number of the bin of every point, those outside counting as bins of their own."""
    numbers = []
    for i, e in enumerate(edges):
        column = sample[:, i]
        width = _nm.diff(e).min()
        # The same numbers for edges that increase, sooner; ``digitize`` for the rest.
        found = _nm.searchsorted(e, column, side="right") if width > 0 else _nm.digitize(column, e)
        if width == 0:
            raise ValueError("The smallest edge difference is numerically 0.")
        # A value on the last edge, up to rounding, is in the last bin.
        decimal = int(-_nm.log10(width)) + 6
        on_edge = (column >= e[-1]) & (_nm.around(column, decimal) == _nm.around(e[-1], decimal))
        numbers.append(found - on_edge)
    return _nm.ravel_multi_index(tuple(numbers), nbin)
