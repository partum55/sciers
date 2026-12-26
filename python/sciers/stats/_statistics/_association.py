"""Correlation, association and regression."""

import warnings
from dataclasses import dataclass
from typing import Any

import numers as _nm

from ... import special
from ..._rng import default_rng
from ..._sciers import _stats_statistics as _rs
from . import _axis
from ._order import rankdata
from ._resampling import (
    BootstrapMethod,
    MonteCarloMethod,
    PermutationMethod,
    bootstrap,
    monte_carlo_test,
    permutation_test,
    resampled,
)
from ._result import (
    ConfidenceInterval,
    ConstantInputWarning,
    NearConstantInputWarning,
    SignificanceResult,
    bunch,
    code,
    samples_of,
    significance,
)

__all__ = ["chatterjeexi", "kendalltau", "linregress", "page_trend_test", "pearsonr", "pointbiserialr", "siegelslopes",
           "somersd", "spearmanr", "spearmanrho", "theilslopes", "weightedtau"]

_CONSTANT, _NEARLY, _TIED, _TOO_LARGE = 64, 128, 4, 16
_METHODS = {"auto": 0, "exact": 1, "asymptotic": 2}
_CONSTANT_MESSAGE = "An input array is constant; the correlation coefficient is not defined."

PearsonRResultBase = bunch("PearsonRResultBase", "statistic pvalue")
LinregressResult = bunch("LinregressResult", "slope intercept rvalue pvalue stderr", "intercept_stderr")
TheilslopesResult = bunch("TheilslopesResult", "slope intercept low_slope high_slope")
SiegelslopesResult = bunch("SiegelslopesResult", "slope intercept")
PageTrendTestResult = bunch("PageTrendTestResult", "statistic pvalue method")


@dataclass
class SomersDResult:
    statistic: float
    pvalue: float
    table: Any


class PearsonRResult(PearsonRResultBase):
    """The correlation and its p-value, and a confidence interval of the correlation."""

    def __new__(cls, statistic, pvalue, alternative, n, x=None, y=None, axis=0):
        self = PearsonRResultBase.__new__(cls, statistic, pvalue)
        self._alternative, self._n = alternative, n
        self._x, self._y, self._axis = x, y, axis
        self.correlation = statistic
        return self

    def __reduce__(self):
        return type(self), (self[0], self[1], self._alternative, self._n, self._x, self._y, self._axis)

    def confidence_interval(self, confidence_level=0.95, method=None):
        """The interval of Fisher's transformation, or, with a ``BootstrapMethod``, of the bootstrap."""
        if isinstance(method, BootstrapMethod):
            def statistic(x, y, axis):
                return pearsonr(x, y, axis=axis).statistic

            found = bootstrap((self._x, self._y), statistic, confidence_level=confidence_level, axis=self._axis,
                              paired=True, alternative=self._alternative, **method._asdict())
            # A one-sided interval of the bootstrap is infinite on the other side.
            return ConfidenceInterval(*(_nm.clip(v, -1, 1) for v in found.confidence_interval))
        if method is not None:
            raise ValueError("`method` must be an instance of `BootstrapMethod` or None.")
        if not 0 <= confidence_level <= 1:
            raise ValueError("`confidence_level` must be between 0 and 1.")
        r = _nm.asarray(self.statistic)
        one = _nm.ones_like(r)
        if self._n <= 3:
            return ConfidenceInterval(_axis.scalar(-one), _axis.scalar(one))
        se = (1 / (self._n - 3)) ** 0.5
        with _nm.errstate(divide="ignore"):
            z = _nm.arctanh(r)
        two = self._alternative == "two-sided"
        h = special.ndtri(0.5 + confidence_level / 2 if two else confidence_level) * se
        low = -one if self._alternative == "less" else _nm.tanh(z - h).astype(r.dtype)
        high = one if self._alternative == "greater" else _nm.tanh(z + h).astype(r.dtype)
        return ConfidenceInterval(_axis.scalar(low), _axis.scalar(high))


def pearsonr(x, y, *, alternative="two-sided", method=None, axis=0):
    """Pearson's correlation of ``x`` and ``y`` along ``axis``, and the p-value of no correlation."""
    if _nm.asarray(x).dtype.kind == "c" or _nm.asarray(y).dtype.kind == "c":
        raise ValueError("This function does not support complex data")
    (x, y), dtype = samples_of((x, y))
    if axis is None:
        x, y, axis = x.reshape(-1), y.reshape(-1), -1
    if int(axis) != axis:
        raise ValueError("`axis` must be an integer.")
    axis = int(axis)
    ndim = max(x.ndim, y.ndim, 1)
    x, y = x.reshape((1,) * (ndim - x.ndim) + x.shape), y.reshape((1,) * (ndim - y.ndim) + y.shape)
    n = x.shape[axis]
    try:
        _nm.broadcast_shapes(x.shape, y.shape)
    except ValueError as e:
        raise ValueError("`x` and `y` must be broadcastable.") from e
    if y.shape[axis] != n:
        raise ValueError("`x` and `y` must have the same length along `axis`.")
    if n < 2:
        raise ValueError("`x` and `y` must have length at least 2.")
    if method is not None and not isinstance(method, (PermutationMethod, MonteCarloMethod)):
        raise ValueError("`method` must be an instance of `PermutationMethod`, `MonteCarloMethod`, or None.")
    number = code(alternative)
    (r, p), flags = _axis.reduce("pearson", [x, y], [number, _axis.eps(dtype)], axis=axis, dtype=dtype, outputs=2)
    if flags & _CONSTANT:
        warnings.warn(ConstantInputWarning(_CONSTANT_MESSAGE), stacklevel=2)
    if flags & _NEARLY:
        warnings.warn(NearConstantInputWarning("An input array is nearly constant; the computed correlation "
                                               "coefficient may be inaccurate."), stacklevel=2)
    if method is not None:
        arguments = method._asdict()
        if isinstance(method, PermutationMethod):
            moved = _nm.moveaxis(x, axis, -1)  # as the test moves the observations of ``y``

            def of_y(y, axis):
                return pearsonr(moved, y, axis=axis, alternative=alternative).statistic

            found = permutation_test((y,), of_y, permutation_type="pairings", axis=axis, alternative=alternative,
                                     **arguments)
        else:
            def of_both(x, y, axis):
                return pearsonr(x, y, axis=axis, alternative=alternative).statistic

            rng = arguments.pop("rng")
            if arguments["rvs"] is None:
                rng = default_rng(rng)
                arguments["rvs"] = rng.normal, rng.normal
            found = monte_carlo_test((x, y), statistic=of_both, axis=axis, alternative=alternative, **arguments)
        r, p = found.statistic, found.pvalue
    return PearsonRResult(r, p, alternative, n, x, y, axis)


def pointbiserialr(x, y, *, axis=0, nan_policy="propagate", keepdims=False):
    """Pearson's correlation of a variable of two values with another, and its p-value."""
    (x, y), dtype = samples_of((x, y))
    (r, p), flags = _axis.reduce("pearson", [x, y], [0, _axis.eps(dtype)], axis=axis, nan_policy=nan_policy,
                                 keepdims=keepdims, dtype=dtype, outputs=2)
    if flags & _CONSTANT:
        warnings.warn(ConstantInputWarning(_CONSTANT_MESSAGE), stacklevel=2)
    return significance(r, p)


def spearmanrho(x, y, /, *, alternative="two-sided", method=None, axis=0, nan_policy="propagate", keepdims=False):
    """Spearman's rank correlation of ``x`` and ``y`` along ``axis``, and the p-value of no correlation."""
    if method is not None:
        def run(samples, axis):
            found = pearsonr(*(rankdata(s, axis=axis) for s in samples), method=method, alternative=alternative,
                             axis=axis)
            return found.statistic, found.pvalue

        return SignificanceResult(*resampled(run, (x, y), axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                                             paired=True))
    (x, y), dtype = samples_of((x, y))
    _check_paired_axis(x, y, axis)
    (r, p), flags = _axis.reduce("spearmanrho", [x, y], [code(alternative)], axis=axis, nan_policy=nan_policy,
                                 keepdims=keepdims, dtype=dtype, outputs=2)
    if flags & _CONSTANT:
        warnings.warn(ConstantInputWarning(_CONSTANT_MESSAGE), stacklevel=2)
    return SignificanceResult(r, p)


def spearmanr(a, b=None, axis=0, nan_policy="propagate", alternative="two-sided"):
    """Spearman's rank correlation of two variables, or of every pair of the columns (rows for ``axis=1``) of ``a``."""
    number = code(alternative)
    if axis is not None and axis > 1:
        raise ValueError(f"spearmanr only handles 1-D or 2-D arrays, supplied axis argument {axis}, please use only "
                         "values 0, 1 or None for axis")
    a = _nm.asarray(a)
    if axis is None:
        a, axis, out = a.reshape(-1), None, 0
    else:
        out = axis
    if a.ndim > 2:
        raise ValueError("spearmanr only handles 1-D or 2-D arrays")
    if b is None:
        if a.ndim < 2:
            raise ValueError("`spearmanr` needs at least 2 variables to compare")
    else:
        b = _nm.asarray(b)
        if axis is None:
            b = b.reshape(-1)
        a = _nm.column_stack((a, b)) if out == 0 else _nm.vstack((a, b))
    variables = a.T if out == 0 else a
    n, observations = variables.shape
    nan = float("nan")
    if observations <= 1:
        return significance(nan, nan)
    (r, p), flags = _axis.reduce("spearman", [variables[:, None, :], variables[None, :, :]], [number], axis=-1,
                                 nan_policy=nan_policy, dtype=_nm.float64, outputs=2, warn=False)
    if flags & _CONSTANT:
        warnings.warn(ConstantInputWarning(_CONSTANT_MESSAGE), stacklevel=2)
    if n == 2:
        return significance(r[1, 0], p[1, 0])
    result = SignificanceResult(r, p)
    result.correlation = r
    return result


def kendalltau(x, y, *, nan_policy="propagate", method="auto", variant="b", alternative="two-sided", axis=None,
               keepdims=False):
    """Kendall's tau of ``x`` and ``y``, and the p-value of no association."""
    (x, y), dtype = samples_of((x, y))
    if variant not in ("b", "c"):
        raise ValueError(f"Unknown `variant` '{variant}' specified. `variant` must be 'b' or 'c'.")
    if method not in _METHODS:
        raise ValueError(f"Unknown `method` '{method}' specified.  `method` must be 'auto', 'exact' or 'asymptotic'.")
    params = [code(alternative), _METHODS[method], variant == "c"]
    (tau, p), flags = _axis.reduce("kendall", [x, y], params, axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                                   dtype=dtype, outputs=2)
    if flags & _TIED:
        raise ValueError("Ties found; exact method cannot be used.")
    if flags & _TOO_LARGE:
        raise MemoryError("the samples are too large for the exact distribution")
    return significance(tau, p)


def weightedtau(x, y, rank=True, weigher=None, additive=True, *, axis=None, nan_policy="propagate", keepdims=False):
    """Vigna's weighted tau of ``x`` and ``y``, in which exchanges of important elements count for more.

    ``weigher`` gives the weight of an element of a rank, the most important having rank 0. The ranks are those of
    decreasing ``(x, y)``, averaged with those of ``(y, x)``, if ``rank`` is ``True``; of ``(x, y)`` alone if it is
    ``None``; the positions if it is ``False``; and ``rank`` itself otherwise. The p-value is not defined.
    """
    (x, y), _ = samples_of((x, y))
    ndim = max(x.ndim, y.ndim)
    given = not (rank is True or rank is None)
    if axis is None:
        x, y = x.reshape(-1), y.reshape(-1)
    try:
        shape = _nm.broadcast_shapes(x.shape, y.shape)
    except ValueError as e:
        raise ValueError("Array shapes are incompatible for broadcasting.") from e
    axes = _axis.check_axis(-1 if axis is None else axis, len(shape)) if shape else ()
    n = 1
    for i in axes:
        n *= shape[i]
    if weigher is None:
        def weigher(r):
            return 1 / (1 + r)
    samples = [x, y]
    if given:
        if rank is False:
            rank = _nm.arange(n).reshape([shape[i] if i in axes else 1 for i in range(len(shape))])
        else:
            rank = _nm.asarray(rank)
            if axis is None:
                rank = rank.reshape(-1)
            found = 1
            for i in axes:
                found *= rank.shape[i - len(shape)] if len(shape) - i <= rank.ndim else 1
            if found != n:
                raise ValueError(f"All inputs to `weightedtau` must be of the same size, found x-size {n} and "
                                 f"rank-size {rank.size}")
        samples.append(rank)
    # The weights of the places; the core finds the place of each value of a given ``rank``.
    params = [additive, 2 if given else 1 if rank is None else 0, *(weigher(i) for i in range(n))]
    (tau,), _ = _axis.reduce("weightedtau", samples, params, axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                             dtype=_nm.float64, ndim=ndim)
    return significance(tau, _nm.full_like(tau, _nm.nan)[()] if _nm.ndim(tau) else _nm.float64(_nm.nan))


def chatterjeexi(x, y, *, axis=0, y_continuous=False, method="asymptotic", nan_policy="propagate", keepdims=False):
    """Chatterjee's xi, which measures how much ``y`` is a function of ``x``, and the p-value of independence."""
    if y_continuous not in (True, False):
        raise ValueError("`y_continuous` must be boolean.")
    if isinstance(method, PermutationMethod):
        def run(samples, axis):
            x, y = samples
            fixed = x.reshape((1,) * (y.ndim - x.ndim) + x.shape)

            moved = _nm.moveaxis(fixed, axis, -1)  # as the test moves the observations of ``y``

            def statistic(y, axis):
                return chatterjeexi(moved, y, axis=axis, y_continuous=y_continuous).statistic

            found = permutation_test((y,), statistic, permutation_type="pairings", axis=axis, alternative="greater",
                                     **method._asdict())
            return found.statistic, found.pvalue

        return SignificanceResult(*resampled(run, (x, y), axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                                             paired=True))
    if method != "asymptotic":
        raise ValueError("`method` must be 'asymptotic' or a `PermutationMethod` instance.")
    (x, y), dtype = samples_of((x, y))
    _check_paired_axis(x, y, axis)
    (xi, p), _ = _axis.reduce("chatterjee", [x, y], [y_continuous], axis=axis, nan_policy=nan_policy,
                              keepdims=keepdims, dtype=dtype, outputs=2)
    return SignificanceResult(xi, p)


def somersd(x, y=None, alternative="two-sided"):
    """Somers' D of two rankings ``x`` and ``y``, or of the contingency table ``x``, and the p-value of no association."""
    number = code(alternative)
    x = _nm.asarray(x)
    if x.ndim == 1:
        y = _nm.asarray(y)
        if x.size != y.size:
            raise ValueError("Rankings must be of equal length.")
        rows, i = _nm.unique(x, return_inverse=True)
        columns, j = _nm.unique(y, return_inverse=True)
        table = _nm.zeros((rows.size, columns.size), dtype=_nm.int64)
        _nm.add.at(table, (i.reshape(-1), j.reshape(-1)), 1)
    elif x.ndim == 2:
        if _nm.any(x < 0):
            raise ValueError("All elements of the contingency table must be non-negative.")
        if _nm.any(x != x.astype(_nm.int64)):
            raise ValueError("All elements of the contingency table must be integer.")
        if _nm.count_nonzero(x) < 2:
            raise ValueError("At least two elements of the contingency table must be nonzero.")
        table = x
    else:
        raise ValueError("x must be either a 1D or 2D array")
    d, p = _rs.somers_d(table.astype(_nm.float64).tolist(), number)
    result = SomersDResult(_nm.float64(d), _nm.float64(p), table)
    result.correlation = result.statistic
    return result


def page_trend_test(data, ranked=False, predicted_ranks=None, method="auto"):
    """Page's test that the columns of ``data`` increase in the order ``predicted_ranks``, one row per subject."""
    if method not in ("asymptotic", "exact", "auto"):
        raise ValueError("`method` must be in {'asymptotic', 'exact', 'auto'}")
    ranks = _nm.asarray(0 if data is None else data)
    if ranks.ndim != 2:
        raise ValueError("`data` must be a 2d array.")
    m, n = ranks.shape
    if m < 2 or n < 3:
        raise ValueError("Page's L is only appropriate for data with two or more rows and three or more columns.")
    if _nm.any(_nm.isnan(ranks)):
        raise ValueError("`data` contains NaNs, which cannot be ranked meaningfully")
    if ranked:
        if not (ranks.min() >= 1 and ranks.max() <= n):
            raise ValueError("`data` is not properly ranked. Rank the data or pass `ranked=False`.")
    else:
        from ._order import rankdata

        ranks = rankdata(ranks, axis=-1)
    if predicted_ranks is None:
        predicted_ranks = _nm.arange(1, n + 1)
    else:
        predicted_ranks = _nm.asarray(predicted_ranks)
        if (predicted_ranks.ndim < 1 or len(predicted_ranks) != n
                or set(predicted_ranks.tolist()) != set(range(1, n + 1))):
            raise ValueError(f"`predicted_ranks` must include each integer from 1 to {n} (the number of columns in "
                             "`data`) exactly once.")
    if not isinstance(ranked, bool):
        raise TypeError("`ranked` must be boolean.")
    if method == "auto":
        method = "asymptotic" if n > 8 or (m > 12 and n > 3) or m > 20 else "exact"
    found = _rs.page_trend(ranks.astype(_nm.float64).tolist(), predicted_ranks.astype(_nm.float64).tolist(),
                           method == "exact")
    if found is None:
        raise MemoryError("the data are too large for the exact distribution")
    return PageTrendTestResult(_nm.float64(found[0]), _nm.float64(found[1]), method)


def linregress(x, y, alternative="two-sided", *, axis=0, nan_policy="propagate", keepdims=False):
    """The least squares line through ``x`` and ``y``, with the correlation and the p-value of no slope."""
    (x, y), dtype = samples_of((x, y))
    values, _ = _axis.reduce("linregress", [x, y], [code(alternative), _axis.eps(dtype)], axis=axis,
                             nan_policy=nan_policy, keepdims=keepdims, dtype=dtype, outputs=6)
    return LinregressResult(*values)


def _check_paired_axis(x, y, axis):
    """NumPy's error for an axis that neither sample has."""
    ndim = max(x.ndim, y.ndim, 1)
    if isinstance(axis, int) and not -ndim <= axis < ndim:
        raise _nm.exceptions.AxisError(axis, ndim, "source")


def _positions(y, axis, omit):
    """The default ``x``: the places of the values of ``y`` in their slices, counted after NaNs are left out."""
    data, mask = _axis.split_mask(y)
    if data.ndim == 0:
        return _nm.zeros(())
    axes = list(_axis.check_axis(axis, data.ndim))
    kept = _nm.ones(data.shape, dtype=bool) if mask is None else ~mask
    if omit:
        kept &= ~_nm.isnan(data)
    order = [i for i in range(data.ndim) if i not in axes] + axes
    moved = kept.transpose(order)
    batch = moved.shape[:len(order) - len(axes)]
    n = 1
    for i in axes:
        n *= data.shape[i]
    lanes = moved.reshape((*batch, n))
    return (_nm.cumsum(lanes, axis=-1) - 1).reshape(moved.shape).transpose(sorted(range(len(order)), key=order.__getitem__))


def _slopes(name, y, x, params, axis, nan_policy, keepdims, outputs):
    ndim = None
    if x is None:
        (y,), dtype = samples_of((y,))
        ndim = y.ndim
        if axis is None:
            y = y.reshape(-1)
        x = _positions(y, -1 if axis is None else axis, nan_policy == "omit").astype(dtype)
    else:
        (x, y), dtype = samples_of((x, y))
        if y.size == 1 and x.size > 1:
            # One value of `y` is too few, whatever it would be broadcast to.
            x = x.reshape(-1)[:1]
    values, flags = _axis.reduce(name, [x, y], params, axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                                 dtype=dtype, outputs=outputs, ndim=ndim)
    if flags & _TOO_LARGE:
        raise MemoryError("the samples are too large for all the slopes")
    return values


def theilslopes(y, x=None, alpha=0.95, method="separate", *, axis=None, nan_policy="propagate", keepdims=False):
    """The median of the slopes between all pairs of points, its intercept and a confidence interval of the slope."""
    if method not in ("joint", "separate"):
        raise ValueError(f"method must be either 'joint' or 'separate'. '{method}' is invalid.")
    values = _slopes("theil", y, x, [alpha, method == "separate"], axis, nan_policy, keepdims, 4)
    return TheilslopesResult(*values)


def siegelslopes(y, x=None, method="hierarchical", *, axis=None, nan_policy="propagate", keepdims=False):
    """Siegel's repeated medians: the median, over the points, of the median slope to the others, and its intercept."""
    if method not in ("hierarchical", "separate"):
        raise ValueError(f"method must be either 'hierarchical' or 'separate'. '{method}' is invalid.")
    values = _slopes("siegel", y, x, [method == "separate"], axis, nan_policy, keepdims, 2)
    return SiegelslopesResult(*values)
