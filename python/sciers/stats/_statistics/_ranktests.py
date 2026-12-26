"""Tests by ranks, tests of equal spread and tests of a median or a quantile."""

import warnings

import numers as _nm

from . import _axis
from ._order import rankdata
from ._resampling import PermutationMethod, _broadcast_arrays, permutation_test, resampled
from ._result import SignificanceResult, bunch, code, renamed_method, samples_of

__all__ = ["ansari", "bartlett", "brunnermunzel", "bws_test", "fligner", "friedmanchisquare", "kruskal", "levene",
           "mannwhitneyu", "median_test", "mood", "quantile_test", "ranksums", "wilcoxon"]

_TOO_LARGE, _NO_FREEDOM = 16, 32
_METHODS = {"auto": 0, "exact": 1, "asymptotic": 2}
_ZEROS = {"wilcox": 0, "pratt": 1, "zsplit": 2}
_CENTERS = {"median": 0, "mean": 1, "trimmed": 2}

MannwhitneyuResult = bunch("MannwhitneyuResult", "statistic pvalue")
RanksumsResult = bunch("RanksumsResult", "statistic pvalue")
WilcoxonResult = bunch("WilcoxonResult", "statistic pvalue")
KruskalResult = bunch("KruskalResult", "statistic pvalue")
FriedmanchisquareResult = bunch("FriedmanchisquareResult", "statistic pvalue")
BrunnerMunzelResult = bunch("BrunnerMunzelResult", "statistic pvalue")
AnsariResult = bunch("AnsariResult", "statistic pvalue")
LeveneResult = bunch("LeveneResult", "statistic pvalue")
FlignerResult = bunch("FlignerResult", "statistic pvalue")
BartlettResult = bunch("BartlettResult", "statistic pvalue")
MedianTestResult = bunch("MedianTestResult", "statistic pvalue median table")


def _method(method, name="method"):
    """The number of ``method``."""
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError(f"`{name}` must be one of {{'auto', 'asymptotic', 'exact'}}, or a `PermutationMethod`.")
    return _METHODS[method]


def _test(name, samples, params=(), *, axis=0, nan_policy="propagate", keepdims=False, dtype=None, outputs=2, ndim=None):
    values, flags = _axis.reduce(name, samples, params, axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                                 dtype=dtype, outputs=outputs, ndim=ndim)
    if flags & _TOO_LARGE:
        raise MemoryError("the samples are too large for the exact distribution")
    return values, flags


def mannwhitneyu(x, y, use_continuity=True, alternative="two-sided", axis=0, method="auto", *,
                 nan_policy="propagate", keepdims=False):
    """Mann and Whitney's test that neither of two samples tends to be larger; the statistic is ``U`` of ``x``."""
    if use_continuity not in (True, False):
        raise ValueError("`use_continuity` must be one of {True, False}.")
    alternative = str(alternative).lower()
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("`alternative` must be one of {'two-sided', 'less', 'greater'}.")
    number = code(alternative)
    if isinstance(method, PermutationMethod):
        def run(samples, axis):
            def statistic(x, y, axis):
                return mannwhitneyu(x, y, use_continuity, alternative, axis, "asymptotic").statistic

            result = permutation_test(samples, statistic, axis=axis, alternative=alternative, **method._asdict())
            return result.statistic, result.pvalue

        return MannwhitneyuResult(*resampled(run, (x, y), axis=axis, nan_policy=nan_policy, keepdims=keepdims))
    params = [number, use_continuity, _method(method)]
    (x, y), dtype = samples_of((x, y))
    (u, p, z), _ = _test("mannwhitney", [x, y], params, axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                         dtype=dtype, outputs=3)
    result = MannwhitneyuResult(u, p)
    if method == "asymptotic":
        result.zstatistic = z
    return result


def bws_test(x, y, *, alternative="two-sided", axis=0, method=None):
    """Baumgartner, Weiss and Schindler's test that two samples have one distribution, by permutation of their ranks."""
    x, y = _nm.atleast_1d(_nm.asarray(x)), _nm.atleast_1d(_nm.asarray(y))
    ndim = max(x.ndim, y.ndim)
    if axis is None:
        x, y, axis = x.reshape(-1), y.reshape(-1), 0
    elif hasattr(axis, "__len__") or int(axis) != axis:
        raise ValueError("`axis` must be an integer or None.")
    elif not -ndim <= axis < ndim:
        raise ValueError("`axis` is not compatible with the shapes of the inputs.")
    axis = int(axis)
    x, y = _broadcast_arrays([x, y], axis)
    x, y = _nm.moveaxis(x, axis, -1), _nm.moveaxis(y, axis, -1)
    if x.shape[-1] < 2 or y.shape[-1] < 2:
        raise ValueError("`x` and `y` must contain at least two observations each.")
    ranks = rankdata(_nm.concatenate((x, y), axis=-1), axis=-1).astype(_axis.floating(x, y))
    x, y = (_nm.moveaxis(r, -1, axis) for r in (ranks[..., :x.shape[-1]], ranks[..., x.shape[-1]:]))
    alternative = alternative.lower()
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("`alternative` must be one of {'two-sided', 'less', 'greater'}.")
    method = PermutationMethod() if method is None else method
    if not isinstance(method, PermutationMethod):
        raise ValueError("`method` must be an instance of `scipy.stats.PermutationMethod`")  # noqa: TRY004 - SciPy raises this

    def statistic(x, y, axis):
        x, y = _nm.sort(x, axis=axis), _nm.sort(y, axis=axis)
        n, m = x.shape[axis], y.shape[axis]
        total = []
        for values, size, other in ((x, n, m), (y, m, n)):
            i = _nm.arange(1, size + 1, dtype=values.dtype)
            gap = values - (m + n) / size * i
            square = gap * gap if alternative == "two-sided" else gap * _nm.abs(gap)
            scale = i / (size + 1) * (1 - i / (size + 1)) * other * (m + n) / size
            total.append(1 / size * _nm.sum(square / scale, axis=axis))
        return (total[0] + total[1]) / 2 if alternative == "two-sided" else (total[0] - total[1]) / 2

    return permutation_test((x, y), statistic, axis=axis, alternative="less" if alternative == "less" else "greater",
                            **method._asdict())


def ranksums(x, y, alternative="two-sided", *, axis=0, nan_policy="propagate", keepdims=False):
    """Wilcoxon's rank sum test by its normal limit."""
    number = code(alternative)
    (x, y), dtype = samples_of((x, y))
    (z, p), _ = _test("ranksums", [x, y], [number], axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)
    return RanksumsResult(z, p)


def wilcoxon(x, y=None, zero_method="wilcox", correction=False, alternative="two-sided", method="auto", *, axis=0,
             nan_policy="propagate", keepdims=False, **renamed):
    """Wilcoxon's signed rank test that the differences ``x - y``, or ``x``, are symmetric about 0.

    ``method="auto"`` takes the exact distribution up to 50 differences without ties or zeros, every choice of the
    signs up to 13 with them, and the normal limit otherwise.
    """
    method = renamed_method("wilcoxon", method, renamed)
    if str(zero_method).lower() not in _ZEROS:
        raise ValueError("`zero_method` must be one of {'wilcox', 'pratt', 'zsplit'}.")
    if correction not in (True, False):
        raise ValueError("`correction` must be one of {True, False}.")
    if str(alternative).lower() not in ("two-sided", "less", "greater"):
        raise ValueError("`alternative` must be one of {'two-sided', 'less', 'greater'}.")
    number = code(str(alternative).lower())
    if isinstance(method, PermutationMethod):
        def run(samples, axis):
            if y is None:
                d = samples[0]
            else:
                d = samples[0] - samples[1]
            if d.dtype.kind != "f":
                d = d.astype(_nm.float64)

            def ranks(d, axis):
                return wilcoxon(d, zero_method=zero_method, correction=correction, alternative="greater",
                                method="asymptotic", axis=axis).statistic

            result = permutation_test((d,), ranks, permutation_type="samples", axis=axis,
                                      alternative=str(alternative).lower(), **method._asdict())
            r_plus = result.statistic
            if str(alternative).lower() == "two-sided":
                n = _nm.count_nonzero(d, axis=axis) if str(zero_method).lower() == "wilcox" else d.shape[axis]
                total = n * (n + 1) / 2
                if str(zero_method).lower() == "pratt":
                    zeros = _nm.count_nonzero(d == 0, axis=axis)
                    total = total - zeros * (zeros + 1) / 2
                r_plus = _axis.scalar(_nm.minimum(r_plus, total - r_plus).astype(d.dtype))
            return r_plus, result.pvalue

        samples = (x,) if y is None else (x, y)
        return WilcoxonResult(*resampled(run, samples, axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                                         paired=True))
    if method == "approx":
        method = "asymptotic"
    params = [number, _ZEROS[str(zero_method).lower()], correction, _method(method)]
    ndim = None
    if y is None:
        (d,), dtype = samples_of((x,))
    else:
        (x, y), dtype = samples_of((x, y))
        if axis is None:
            ndim = max(x.ndim, y.ndim)
            x, y = x.reshape(-1), y.reshape(-1)
        try:
            d = x - y
        except ValueError as e:
            raise ValueError("Array shapes are incompatible for broadcasting.") from e
    if d.dtype.kind == "c":
        raise ValueError("`x` (and `y`, if provided) must be an array of real numbers.")
    d = d.astype(dtype)
    (statistic, p, z), _ = _test("wilcoxon", [d], params, axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                                 dtype=dtype, outputs=3, ndim=ndim)
    result = WilcoxonResult(statistic, p)
    if method == "asymptotic":
        result.zstatistic = z
    return result


def kruskal(*samples, nan_policy="propagate", axis=0, keepdims=False):
    """Kruskal and Wallis' test that the groups have the same distribution."""
    if len(samples) < 2:
        raise ValueError("Need at least two groups in stats.kruskal()")
    samples, dtype = samples_of(samples)
    (h, p), _ = _test("kruskal", samples, axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)
    return KruskalResult(h, p)


def friedmanchisquare(*samples, axis=0, nan_policy="propagate", keepdims=False):
    """Friedman's test of repeated measurements: that the treatments have the same distribution."""
    if len(samples) < 3:
        raise ValueError(f"At least 3 samples must be given for Friedman test, got {len(samples)}.")
    samples, dtype = samples_of(samples)
    try:
        if axis is not None:
            _nm.broadcast_shapes(*(s.shape for s in samples))
    except ValueError as e:
        raise ValueError("Array shapes are incompatible for broadcasting.") from e
    (statistic, p), _ = _test("friedman", samples, axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)
    return FriedmanchisquareResult(statistic, p)


def brunnermunzel(x, y, alternative="two-sided", distribution="t", nan_policy="propagate", *, axis=0, keepdims=False):
    """Brunner and Munzel's test that a value of ``x`` is as likely to be larger than one of ``y`` as smaller."""
    number = code(alternative)
    if distribution not in ("t", "normal"):
        raise ValueError("distribution should be 't' or 'normal'")
    (x, y), dtype = samples_of((x, y))
    (w, p), flags = _test("brunnermunzel", [x, y], [number, distribution == "normal"], axis=axis,
                          nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)
    if flags & _NO_FREEDOM:
        warnings.warn("p-value cannot be estimated with `distribution='t' because degrees of freedom parameter is "
                      "undefined (0/0). Try using `distribution='normal'", RuntimeWarning, stacklevel=2)
    if _nm.isinf(w).any():
        warnings.warn("divide by zero encountered in divide", RuntimeWarning, stacklevel=2)
    return BrunnerMunzelResult(w, p)


def ansari(x, y, alternative="two-sided", *, axis=0, method="auto", nan_policy="propagate", keepdims=False):
    """Ansari and Bradley's test that two distributions have the same scale."""
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("'alternative' must be 'two-sided', 'greater', or 'less'.")
    if isinstance(method, PermutationMethod):
        def run(samples, axis):
            def statistic(x, y, axis):
                return ansari(x, y, axis=axis, method="asymptotic").statistic

            # A larger ratio of scales gives a smaller statistic.
            opposite = {"less": "greater", "greater": "less"}.get(alternative, "two-sided")
            result = permutation_test(samples, statistic, axis=axis, alternative=opposite, **method._asdict())
            return result.statistic, result.pvalue

        return AnsariResult(*resampled(run, (x, y), axis=axis, nan_policy=nan_policy, keepdims=keepdims))
    params = [code(alternative), _method(method)]
    (x, y), dtype = samples_of((x, y))
    (statistic, p), _ = _test("ansari", [x, y], params, axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                              dtype=dtype)
    return AnsariResult(statistic, p)


def mood(x, y, axis=0, alternative="two-sided", *, nan_policy="propagate", keepdims=False):
    """Mood's test that two distributions have the same scale."""
    number = code(alternative)
    (x, y), dtype = samples_of((x, y))
    (z, p), _ = _test("mood", [x, y], [number], axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)
    return SignificanceResult(z, p)


def _spread(name, samples, center, proportiontocut, axis, nan_policy, keepdims):
    if center not in _CENTERS:
        raise ValueError("center must be 'mean', 'median' or 'trimmed'.")
    if len(samples) < 2:
        raise ValueError("Must provide at least two samples.")
    if center == "trimmed" and not 0 <= proportiontocut < 0.5:
        raise ValueError("Proportion too big.")
    samples, dtype = samples_of(samples)
    values, _ = _test(name, samples, [_CENTERS[center], proportiontocut], axis=axis, nan_policy=nan_policy,
                      keepdims=keepdims, dtype=dtype)
    return values


def levene(*samples, center="median", proportiontocut=0.05, axis=0, nan_policy="propagate", keepdims=False):
    """Levene's test that the groups have the same variance, on the distances from their centres."""
    return LeveneResult(*_spread("levene", samples, center, proportiontocut, axis, nan_policy, keepdims))


def fligner(*samples, center="median", proportiontocut=0.05, axis=0, nan_policy="propagate", keepdims=False):
    """Fligner and Killeen's test that the groups have the same variance, by ranks."""
    return FlignerResult(*_spread("fligner", samples, center, proportiontocut, axis, nan_policy, keepdims))


def bartlett(*samples, axis=0, nan_policy="propagate", keepdims=False):
    """Bartlett's test that normal groups have the same variance."""
    if len(samples) < 2:
        raise ValueError("Must enter at least two input sample vectors.")
    samples, dtype = samples_of(samples)
    (t, p), _ = _test("bartlett", samples, axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)
    return BartlettResult(t, p)


def median_test(*samples, ties="below", correction=True, lambda_=1, nan_policy="propagate"):
    """Mood's test that the groups have the same median: the chi square test of how many values of each are above
    the median of all.
    """
    if len(samples) < 2:
        raise ValueError("median_test requires two or more samples.")
    if ties not in ("below", "above", "ignore"):
        raise ValueError(f"invalid 'ties' option '{ties}'; 'ties' must be one of: 'below', 'above', 'ignore'")
    data = [_nm.asarray(s) for s in samples]
    for k, d in enumerate(data):
        if d.size == 0:
            raise ValueError(f"Sample {k + 1} is empty. All samples must contain at least one value.")
        if d.ndim != 1:
            raise ValueError(f"Sample {k + 1} has {d.ndim} dimensions. All samples must be one-dimensional sequences.")
    combined = _nm.concatenate(data)
    nan_policy = _axis.check_nan_policy(nan_policy)
    missing = bool(_nm.isnan(combined).any())
    if missing and nan_policy == "raise":
        raise ValueError("The input contains nan values")
    if missing and nan_policy == "propagate":
        nan = _nm.float64(_nm.nan)
        return MedianTestResult(nan, nan, nan, None)
    median = _nm.median(combined[~_nm.isnan(combined)] if missing else combined)
    table = _nm.zeros((2, len(data)), dtype=_nm.int64)
    for k, d in enumerate(data):
        d = d[~_nm.isnan(d)]
        above = int((d > median).sum())
        below = int((d < median).sum())
        equal = d.size - above - below
        table[0, k] = above + (equal if ties == "above" else 0)
        table[1, k] = below + (equal if ties == "below" else 0)
    sums = table.sum(axis=1)
    if sums[0] == 0:
        raise ValueError(f"All values are below the grand median ({median}).")
    if sums[1] == 0:
        raise ValueError(f"All values are above the grand median ({median}).")
    if ties == "ignore":
        empty = _nm.nonzero((table == 0).all(axis=0))[0]
        if len(empty):
            raise ValueError(f"All values in sample {int(empty[0]) + 1} are equal to the grand median ({median!r}), so "
                             "they are ignored, resulting in an empty sample.")
    from ._categorical import chi2_contingency

    result = chi2_contingency(table, correction=correction, lambda_=lambda_)
    return MedianTestResult(result[0], result[1], median, table)


class QuantileTestResult:
    """The statistic, which of the two it is (1: values at most ``q``, 2: values below it) and the p-value of
    :func:`quantile_test`.
    """

    def __init__(self, statistic, statistic_type, pvalue, x, p, alternative, axis, keepdims):
        self.statistic, self.statistic_type, self.pvalue = statistic, statistic_type, pvalue
        self._x, self._p, self._alternative, self._axis, self._keepdims = x, p, alternative, axis, keepdims

    def __repr__(self):
        return (f"QuantileTestResult(statistic={self.statistic!r}, statistic_type={self.statistic_type!r}, "
                f"pvalue={self.pvalue!r})")

    def confidence_interval(self, confidence_level=0.95):
        """The interval of the quantile ``p``, between order statistics."""
        from ._means import ConfidenceInterval

        if confidence_level <= 0 or confidence_level >= 1:
            raise ValueError("`confidence_level` must be a number between 0 and 1.")
        params = [code(self._alternative), confidence_level]
        out, *_ = _axis.apply("quantile_interval", [self._x, self._p], params, axis=self._axis)
        m = out.shape[-1] // 2
        low, high = (_quantiles_of(out[..., i * m:(i + 1) * m], self._axis, self._keepdims) for i in range(2))
        if self._lead:
            low, high = (v.reshape(self._lead + v.shape) for v in (low, high))
        # As SciPy's, NaN where the test is not defined.
        low, high = (_axis.scalar(_nm.where(_nm.isnan(self.statistic), _nm.nan, v).astype(self._x.dtype))
                     for v in (low, high))
        return ConfidenceInterval(low, high)


def _quantiles_of(values, axis, keepdims):
    """``values``, with one for every quantile in the last axis, in the shape of the results."""
    if keepdims:
        return _nm.moveaxis(values, -1, axis)
    return _axis.scalar(values[..., 0])


def quantile_test(x, *, q=0.0, p=0.5, alternative="two-sided", axis=0, keepdims=None):
    """The test that the quantile ``p`` of the distribution of ``x`` is ``q``, and an interval of that quantile."""
    # Python's numbers leave the precision of the data.
    given = [v if type(v) in (int, float) else _nm.asarray(v) for v in (x, q, p)]
    dtype = _nm.result_type(*given)
    dtype = dtype if dtype.kind == "f" else _nm.dtype(_nm.float64)
    x = _nm.atleast_1d(_nm.asarray(x))
    if x.dtype.kind not in "iuf":
        raise ValueError("`x` must be an array of numbers.")
    q, p = _nm.asarray(q), _nm.asarray(p)
    if q.dtype.kind not in "iuf":
        raise ValueError("`q` must be a scalar or array of numbers.")
    if p.dtype.kind != "f":
        raise ValueError("`p` must be a scalar or array of floats.")
    ndim = max(x.ndim, p.ndim, q.ndim)
    flat = axis is None
    if flat:
        x, q, p, axis = x.reshape(-1), q.reshape(-1), p.reshape(-1), 0
    elif _nm.ndim(axis) or int(axis) != axis:
        raise ValueError("`axis` must be an integer or None.")
    elif not -ndim <= axis < ndim:
        raise ValueError("`axis` is not compatible with the shapes of the inputs.")
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("`alternative` must be one of {'two-sided', 'less', 'greater'}")
    number = code(alternative)
    q, p = _nm.broadcast_arrays(q, p)
    inner = 1 if flat else ndim
    axis = int(axis) % inner
    q, p = (v.reshape((1,) * (inner - v.ndim) + v.shape) for v in (q, p))
    # A scalar q or p is one quantile along `axis`, whichever that is.
    m = p.shape[axis]
    if keepdims not in (None, True, False):
        raise ValueError("If specified, `keepdims` must be True or False.")
    if keepdims is False and m != 1:
        raise ValueError("`keepdims` may be False only if `p` and `q` are scalars or the length of `p` and `q` along "
                         "`axis` is 1.")
    keepdims = m != 1 if keepdims is None else keepdims
    x = x.reshape((1,) * (inner - x.ndim) + x.shape).astype(dtype)
    out, *_ = _axis.apply("quantile_test", [x, q, p], [number], axis=axis)
    values = [_quantiles_of(out[..., i * m:(i + 1) * m], axis, keepdims).astype(dtype) for i in range(3)]
    if flat and keepdims:
        values = [v.reshape((1,) * (ndim - 1) + v.shape) for v in values]
    result = QuantileTestResult(*values, x, p, alternative, axis, keepdims)
    result._lead = (1,) * (ndim - 1) if flat and keepdims else ()
    return result
