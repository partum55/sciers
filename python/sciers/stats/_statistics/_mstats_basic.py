"""``scipy.stats.mstats``: statistics of masked arrays, in which what is masked is missing."""

import math
import warnings
from collections import namedtuple

import numers as _nm

from ... import special
from . import _association, _goodness, _order
from ._result import bunch, significance

__all__ = [
    "argstoarray", "brunnermunzel", "count_tied_groups", "describe", "f_oneway", "find_repeats",
    "friedmanchisquare", "kendalltau", "kendalltau_seasonal", "kruskal", "kruskalwallis", "ks_1samp", "ks_2samp",
    "ks_twosamp", "kstest", "kurtosis", "kurtosistest", "linregress", "mannwhitneyu", "meppf", "mode", "moment",
    "mquantiles", "msign", "normaltest", "obrientransform", "pearsonr", "plotting_positions", "pointbiserialr",
    "rankdata", "scoreatpercentile", "sem", "sen_seasonal_slopes", "siegelslopes", "skew", "skewtest", "spearmanr",
    "theilslopes", "tmax", "tmean", "tmin", "trim", "trima", "trimboth", "trimmed_mean", "trimmed_std",
    "trimmed_stde", "trimmed_var", "trimr", "trimtail", "tsem", "ttest_1samp", "ttest_ind", "ttest_onesamp",
    "ttest_rel", "tvar", "variation", "winsorize",
]

_ma = _nm.ma
_masked = _ma.masked

DescribeResult = namedtuple("DescribeResult", "nobs minmax mean variance skewness kurtosis")
F_onewayResult = namedtuple("F_onewayResult", "statistic pvalue")
FriedmanchisquareResult = namedtuple("FriedmanchisquareResult", "statistic pvalue")
BrunnerMunzelResult = namedtuple("BrunnerMunzelResult", "statistic pvalue")
KruskalResult = namedtuple("KruskalResult", "statistic pvalue")
KurtosistestResult = namedtuple("KurtosistestResult", "statistic pvalue")
MannwhitneyuResult = namedtuple("MannwhitneyuResult", "statistic pvalue")
ModeResult = namedtuple("ModeResult", "mode count")
NormaltestResult = namedtuple("NormaltestResult", "statistic pvalue")
PointbiserialrResult = namedtuple("PointbiserialrResult", "correlation pvalue")
SkewtestResult = namedtuple("SkewtestResult", "statistic pvalue")
Ttest_1sampResult = namedtuple("Ttest_1sampResult", "statistic pvalue")
Ttest_indResult = namedtuple("Ttest_indResult", "statistic pvalue")
Ttest_relResult = namedtuple("Ttest_relResult", "statistic pvalue")
SenSeasonalSlopesResult = bunch("SenSeasonalSlopesResult", "intra_slope inter_slope")


def _along(a, axis):
    """``a`` as a masked array and the axis to work along, of the flattened array if ``axis`` is ``None``."""
    a = _ma.asanyarray(a)
    return (_ma.ravel(a), 0) if axis is None else (a, axis)


def _pvalue(z, alternative):
    """The p-value of a statistic with the standard normal distribution."""
    if alternative == "less":
        return special.ndtr(z)
    if alternative == "greater":
        return special.ndtr(-z)
    if alternative == "two-sided":
        return 2 * special.ndtr(-abs(z))
    raise ValueError("`alternative` must be 'less', 'greater', or 'two-sided'.")


def _ttest_finish(df, t, alternative):
    if alternative == "less":
        p = special.stdtr(df, t)
    elif alternative == "greater":
        p = special.stdtr(df, -t)
    elif alternative == "two-sided":
        p = special.stdtr(df, -abs(t)) * 2
    else:
        raise ValueError("alternative must be 'less', 'greater' or 'two-sided'")
    if t.ndim == 0:
        t = t[()]
    if p.ndim == 0:
        p = p[()]
    return t, p


def argstoarray(*args):
    """The sequences ``args`` as the rows of a masked array, the shorter ones and what is not finite masked."""
    if len(args) == 1 and not isinstance(args[0], _nm.ndarray):
        out = _ma.asarray(args[0])
        if out.ndim != 2:
            raise ValueError("The input should be 2D")
    else:
        width = max(len(a) for a in args)
        out = _ma.array(_nm.empty((len(args), width)), mask=True)
        for i, a in enumerate(args):
            out[i, :len(a)] = a
    out[~_nm.isfinite(out.data)] = _masked
    return out


def find_repeats(arr):
    """The values that occur more than once among those of ``arr``, and how often each does."""
    values = _nm.asarray(_ma.compressed(arr), dtype=_nm.float64)
    values, counts = _nm.unique(values, return_counts=True)
    return values[counts > 1], counts[counts > 1]


def count_tied_groups(x, use_missing=False):
    """A dictionary of how many groups of tied values ``x`` has of each size. With ``use_missing``, what is masked is
    one more group.
    """
    missing = int(_ma.getmaskarray(x).sum())
    _, counts = find_repeats(x)
    sizes, groups = _nm.unique(counts, return_counts=True)
    out = dict(zip(sizes.tolist(), groups.tolist()))
    if missing and use_missing:
        out[missing] = out.get(missing, 0) + 1
    return out


def rankdata(data, axis=None, use_missing=False):
    """The ranks of ``data``, ties at their mean. What is masked has rank 0, or with ``use_missing`` the middle rank."""

    def one(data, use_missing=False):
        values = data.compressed()
        n = len(values)
        out = _nm.full(data.size, (n + 1) / 2 if use_missing else 0.0)
        ranks = _nm.empty(n)
        nan = _nm.isnan(values)
        ranks[~nan] = _order.rankdata(values[~nan])
        ranks[nan] = _nm.arange(n - _nm.count_nonzero(nan) + 1, n + 1)
        out[~_ma.getmaskarray(data)] = ranks
        return out

    data = _ma.array(data, copy=False)
    if axis is None:
        out = one(data.ravel(), use_missing)
        return out.reshape(data.shape) if data.ndim > 1 else out
    return _ma.apply_along_axis(one, axis, data, use_missing).data


def mode(a, axis=0):
    """The most frequent value along ``axis``, the smallest of them, and how often it occurs."""
    a, axis = _along(a, axis)

    def one(a):
        values, counts = find_repeats(a)
        if counts.size:
            return values[counts.argmax()], counts.max()
        return (a.min(), 1) if a.count() else (0, 0)

    found = _ma.apply_along_axis(one, axis, a)
    shape = list(a.shape)
    shape[axis] = 1
    index = [slice(None)] * found.ndim
    out = []
    for i in (0, 1):
        index[axis] = i
        out.append(found[tuple(index)].reshape(shape))
    return ModeResult(*out)


def msign(x):
    """The sign of ``x``, 0 where it is masked."""
    return _ma.filled(_nm.sign(x), 0)


def _pairs(x, y):
    """``x`` and ``y`` flattened, and the mask of the pairs in which one of them is missing."""
    x, y = _ma.asanyarray(x), _ma.asanyarray(y)
    if x.size != y.size:
        raise ValueError(f"The size of the input array should match! ({x.size} <> {y.size})")
    x, y = x.ravel(), y.ravel()
    return x, y, _ma.getmaskarray(x) | _ma.getmaskarray(y)


def pearsonr(x, y):
    """Pearson's correlation of the pairs that are whole, and its p-value."""
    x, y, mask = _pairs(x, y)
    if x.size - mask.sum() < 2:
        return _masked, _masked
    return _association.pearsonr(x.data[~mask], y.data[~mask])


def spearmanr(x, y=None, use_ties=True, axis=None, nan_policy="propagate", alternative="two-sided"):
    """Spearman's rank correlation of two variables, or of every two of several, and its p-value."""
    if not use_ties:
        raise ValueError("`use_ties=False` is not supported in SciPy >= 1.2.0")
    x, out_axis = _along(x, axis)
    if y is not None:
        y, _ = _along(y, axis)
        x = _ma.column_stack((x, y)) if out_axis == 0 else _ma.vstack((x, y))
    if out_axis == 1:
        x = x.T
    if nan_policy == "omit":
        x = _ma.masked_invalid(x)

    def two(x):
        mask = _ma.getmaskarray(x).any(axis=1)
        data = x.data[~mask, :]
        if not _nm.any(data):
            return significance(_nm.nan, _nm.nan)
        dof = data.shape[0] - 2
        if dof < 0:
            raise ValueError("The input must have at least 3 entries!")
        ranks = rankdata(data, axis=0)
        rs = _ma.corrcoef(ranks, rowvar=False).data
        with _nm.errstate(divide="ignore", invalid="ignore"):
            t = rs * _nm.sqrt((dof / ((rs + 1.0) * (1.0 - rs))).clip(0))
        t, p = _ttest_finish(dof, t, alternative)
        return significance(rs[1, 0], p[1, 0])

    count = x.shape[1]
    if count == 2:
        return two(x)
    rs = _nm.ones((count, count))
    p = _nm.zeros((count, count))
    for i in range(count - 1):
        for j in range(i + 1, count):
            rs[i, j], p[i, j] = two(x[:, [i, j]])
            rs[j, i], p[j, i] = rs[i, j], p[i, j]
    return significance(rs, p)


def kendalltau(x, y, use_ties=True, use_missing=False, method="auto", alternative="two-sided"):
    """Kendall's tau of the pairs that are whole, and its p-value."""
    x, y, mask = _pairs(x, y)
    n = x.size - int(mask.sum())
    if n < 2:
        return significance(_nm.nan, _nm.nan)
    x, y = _ma.array(x.data, mask=mask), _ma.array(y.data, mask=mask)
    rx, ry = rankdata(x, use_missing=use_missing), rankdata(y, use_missing=use_missing)
    rx, ry = rx[rx != 0], ry[ry != 0]
    order = rx.argsort(kind="stable")
    rx, ry = rx[order], ry[order]
    c = d = 0.0
    for i in range(len(ry) - 1):
        higher = rx[i + 1:] > rx[i]
        c += _nm.count_nonzero(higher & (ry[i + 1:] > ry[i]))
        d += _nm.count_nonzero(higher & (ry[i + 1:] < ry[i]))
    x_ties, y_ties = count_tied_groups(x), count_tied_groups(y)

    def total(ties, f):
        return float(sum(v * f(k) for k, v in ties.items()))

    pairs = n * (n - 1)
    if use_ties:
        denominator = math.sqrt((pairs - total(x_ties, lambda k: k * (k - 1))) / 2.0
                                * ((pairs - total(y_ties, lambda k: k * (k - 1))) / 2.0))
    else:
        denominator = pairs / 2.0
    with _nm.errstate(invalid="ignore"):
        tau = _nm.float64(c - d) / denominator
    tied = bool(x_ties or y_ties)
    if method == "exact" and tied:
        raise ValueError("Ties found, exact method cannot be used.")
    if method == "auto":
        method = "exact" if not tied and (n <= 33 or min(c, pairs / 2.0 - c) <= 1) else "asymptotic"
    if method == "exact":
        p = _association.kendalltau(x.data[~mask], y.data[~mask], method="exact", alternative=alternative).pvalue
    elif method == "asymptotic":
        variance = pairs * (2 * n + 5)
        first = second = 0.0
        if use_ties:
            variance -= total(x_ties, lambda k: k * (k - 1) * (2 * k + 5))
            variance -= total(y_ties, lambda k: k * (k - 1) * (2 * k + 5))
            first = total(x_ties, lambda k: k * (k - 1)) * total(y_ties, lambda k: k * (k - 1)) / (2.0 * pairs)
            if n > 2:
                second = (total(x_ties, lambda k: k * (k - 1) * (k - 2)) * total(y_ties, lambda k: k * (k - 1) * (k - 2))
                          / (9.0 * pairs * (n - 2)))
        variance = variance / 18.0 + first + second
        with _nm.errstate(divide="ignore", invalid="ignore"):
            p = _pvalue(_nm.float64(c - d) / _nm.sqrt(variance), alternative)
    else:
        raise ValueError("Unknown method " + str(method) + " specified, please use auto, exact or asymptotic.")
    return significance(tau, p)


def kendalltau_seasonal(x):
    """Kendall's tau of the trend of each column of ``x``, a season, over its rows, and of all of them."""
    x = _ma.array(x, subok=True, copy=False, ndmin=2)
    n, m = x.shape
    per_season = x.count(0)
    s = sum(msign(x[i:] - x[i]).sum(0) for i in range(n))
    s_total = s.sum()
    count = x.count()
    tied = sum(v * k * (k - 1) for k, v in count_tied_groups(x.compressed()).items())
    total_denominator = math.sqrt(1.0 * count * (count - 1) * (count * (count - 1) - tied)) / 2.0
    ranks = rankdata(x, axis=0, use_missing=True)
    covariance = _nm.empty((m, m))
    denominator = _ma.empty(m)
    for j in range(m):
        column = sum(v * k * (k - 1) for k, v in count_tied_groups(x[:, j].compressed()).items())
        for k in range(j, m):
            together = sum(msign((x[i:, j] - x[i, j]) * (x[i:, k] - x[i, k])).sum() for i in range(n))
            covariance[j, k] = covariance[k, j] = (
                together + 4 * (ranks[:, j] * ranks[:, k]).sum() - n * (per_season[j] + 1) * (per_season[k] + 1)) / 3.0
        pairs = per_season[j] * (per_season[j] - 1)
        denominator[j] = math.sqrt(pairs * (pairs - column)) / 2.0
    variance = covariance.diagonal()
    with _nm.errstate(divide="ignore", invalid="ignore"):
        z = msign(s) * (abs(s) - 1) / _ma.sqrt(variance)
        z_independent = msign(s_total) * (abs(s_total) - 1) / _ma.sqrt(variance.sum())
        z_dependent = msign(s_total) * (abs(s_total) - 1) / _ma.sqrt(covariance.sum())
        return {
            "seasonal tau": s / denominator,
            "global tau": s_total / total_denominator,
            "global tau (alt)": s_total / denominator.sum(),
            "seasonal p-value": special.erfc(abs(z.data) / math.sqrt(2)),
            "global p-value (indep)": special.erfc(abs(z_independent) / math.sqrt(2)),
            "global p-value (dep)": special.erfc(abs(z_dependent) / math.sqrt(2)),
            "chi2 total": (z * z).sum(),
            "chi2 trend": m * z.mean() ** 2,
        }


def pointbiserialr(x, y):
    """The correlation of a variable of two values, ``x``, with a continuous one, and its p-value."""
    x = _ma.fix_invalid(x, copy=True).astype(bool)
    y = _ma.fix_invalid(y, copy=True).astype(float)
    keep = ~(_ma.getmaskarray(x) | _ma.getmaskarray(y))
    x, y = x.data[keep], y[keep]
    n = len(x)
    with _nm.errstate(divide="ignore", invalid="ignore"):
        share = x.sum() / _nm.float64(n)
        spread = y.std()
        spread = _ma.masked_where(~_nm.isfinite(_ma.getdata(spread)), spread)  # one that overflows says nothing
        r = (y[x].mean() - y[~x].mean()) * _nm.sqrt(share * (1 - share)) / spread
        df = n - 2
        t = r * _ma.sqrt(df / (1.0 - r ** 2))
        z = df / (df + t * t)
    return PointbiserialrResult(r, special.betainc(0.5 * df, 0.5, _ma.where(z < 1.0, z, 1.0)))


def linregress(x, y=None):
    """The least-squares line of the points that are whole. Without ``y``, ``x`` holds both."""
    if y is None:
        x = _ma.array(x)
        if x.shape[0] == 2:
            x, y = x
        elif x.shape[1] == 2:
            x, y = x.T
        else:
            raise ValueError("If only `x` is given as input, it has to be of shape (2, N) or (N, 2), provided shape "
                             f"was {x.shape}")
    x, y = _ma.array(x).flatten(), _ma.array(y).flatten()
    if len(x) > 1 and _nm.amax(x.data) == _nm.amin(x.data):
        raise ValueError("Cannot calculate a linear regression if all x values are identical")
    keep = ~(_ma.getmaskarray(x) | _ma.getmaskarray(y))
    if not keep.any():
        return _association.LinregressResult(slope=None, intercept=None, rvalue=None, pvalue=None, stderr=None,
                                             intercept_stderr=None)
    return _association.linregress(x.data[keep], y.data[keep])


def _whole_points(y, x):
    """The coordinates of the points that are whole."""
    y = _ma.asarray(y).ravel()
    x = _ma.arange(len(y), dtype=float) if x is None else _ma.asarray(x).ravel()
    if len(x) != len(y):
        raise ValueError(f"Incompatible lengths ! ({len(y)}<>{len(x)})")
    keep = ~(_ma.getmaskarray(x) | _ma.getmaskarray(y))
    return y.data[keep], x.data[keep].astype(float)


def theilslopes(y, x=None, alpha=0.95, method="separate"):
    """:func:`scipy.stats.theilslopes` of the points that are whole."""
    y, x = _whole_points(y, x)
    if len(x) > 1 and (x == x[0]).all():
        warnings.warn("All `x` coordinates are identical.", RuntimeWarning, stacklevel=2)
    return _association.theilslopes(y, x, alpha, method)


def siegelslopes(y, x=None, method="hierarchical"):
    """:func:`scipy.stats.siegelslopes` of the points that are whole."""
    y, x = _whole_points(y, x)
    return _association.siegelslopes(y, x, method)


def sen_seasonal_slopes(x):
    """The median slope of each column of ``x``, a season, over its rows, and of all of them."""
    x = _ma.array(x, subok=True, copy=False, ndmin=2)
    n, m = x.shape
    if n < 2:
        return SenSeasonalSlopesResult(_ma.array(_nm.empty(m), mask=True), _masked)
    # Taken at once, so that too many rows raise instead of filling the memory bit by bit.
    slopes = _ma.array(_nm.empty((n * (n - 1) // 2, m)), mask=True)
    start = 0
    for i in range(n - 1):
        slopes[start:start + n - 1 - i] = (x[i + 1:] - x[i]) / _nm.arange(1, n - i)[:, None]
        start += n - 1 - i
    return SenSeasonalSlopesResult(_ma.median(slopes, axis=0), _ma.median(slopes, axis=None))


def ttest_1samp(a, popmean, axis=0, alternative="two-sided"):
    """Student's t test of the mean of what is not masked."""
    a, axis = _along(a, axis)
    if a.size == 0:
        return (_nm.nan, _nm.nan)
    x = a.mean(axis=axis)
    v = a.var(axis=axis, ddof=1)
    n = a.count(axis=axis)
    df = _ma.asanyarray(n - 1.0)
    with _nm.errstate(divide="ignore", invalid="ignore"):
        variance = ((n - 1.0) * v) / df
        t = (x - popmean) / _ma.sqrt(variance / n)
    return Ttest_1sampResult(*_ttest_finish(df, t, alternative))


ttest_onesamp = ttest_1samp


def ttest_ind(a, b, axis=0, equal_var=True, alternative="two-sided"):
    """The t test of the means of two independent samples, Welch's without ``equal_var``."""
    a, axis_ = _along(a, axis)
    b, _ = _along(b, axis)
    if a.size == 0 or b.size == 0:
        return Ttest_indResult(_nm.nan, _nm.nan)
    x1, x2 = a.mean(axis_), b.mean(axis_)
    v1, v2 = a.var(axis=axis_, ddof=1), b.var(axis=axis_, ddof=1)
    n1, n2 = a.count(axis_), b.count(axis_)
    with _nm.errstate(divide="ignore", invalid="ignore"):
        if equal_var:
            df = _ma.asanyarray(n1 + n2 - 2.0)
            variance = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
            denominator = _ma.sqrt(variance * (1.0 / n1 + 1.0 / n2))
        else:
            v1, v2 = v1 / n1, v2 / n2
            df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
            df = _nm.where(_nm.isnan(_ma.getdata(df)), 1, _ma.getdata(df))
            denominator = _ma.sqrt(v1 + v2)
        t = (x1 - x2) / denominator
    return Ttest_indResult(*_ttest_finish(df, t, alternative))


def ttest_rel(a, b, axis=0, alternative="two-sided"):
    """The t test of the mean difference of paired samples."""
    a, axis_ = _along(a, axis)
    b, _ = _along(b, axis)
    if len(a) != len(b):
        raise ValueError("unequal length arrays")
    if a.size == 0 or b.size == 0:
        return Ttest_relResult(_nm.nan, _nm.nan)
    n = a.count(axis_)
    df = _ma.asanyarray(n - 1.0)
    d = (a - b).astype("d")
    with _nm.errstate(divide="ignore", invalid="ignore"):
        t = d.mean(axis_) / _ma.sqrt(d.var(axis=axis_, ddof=1) / n)
    return Ttest_relResult(*_ttest_finish(df, t, alternative))


def mannwhitneyu(x, y, use_continuity=True):
    """The Mann-Whitney U test of two independent samples, by the normal distribution."""
    x, y = _ma.asarray(x).compressed(), _ma.asarray(y).compressed()
    ranks = rankdata(_nm.concatenate([x, y]))
    nx, ny = len(x), len(y)
    n = nx + ny
    u = ranks[:nx].sum() - nx * (nx + 1) / 2.0
    u = max(u, nx * ny - u)
    mean = (nx * ny) / 2.0
    variance = (n ** 3 - n) / 12.0
    variance -= sum(v * (k ** 3 - k) for k, v in count_tied_groups(ranks).items()) / 12.0
    with _nm.errstate(divide="ignore", invalid="ignore"):
        variance *= nx * ny / _nm.float64(n * (n - 1))
        z = (u - (0.5 if use_continuity else 0.0) - mean) / _ma.sqrt(variance)
    return MannwhitneyuResult(nx * ny - u, special.erfc(abs(z) / math.sqrt(2)))


def kruskal(*samples):
    """The Kruskal-Wallis H test that independent samples have the same median."""
    data = argstoarray(*samples)
    ranks = _ma.masked_equal(rankdata(data), 0)
    sums = ranks.sum(-1)
    sizes = ranks.count(-1)
    n = ranks.count()
    h = 12.0 / (n * (n + 1)) * (sums ** 2 / sizes).sum() - 3 * (n + 1)
    ties = count_tied_groups(ranks)
    correction = 1.0 - sum(v * (k ** 3 - k) for k, v in ties.items()) / float(n ** 3 - n)
    if correction == 0:
        raise ValueError("All numbers are identical in kruskal")
    h /= correction
    return KruskalResult(h, special.chdtrc(len(data) - 1, h))


kruskalwallis = kruskal


def _named(alternative):
    """An alternative given by its first letter, spelled out."""
    return {"t": "two-sided", "g": "greater", "l": "less"}.get(alternative.lower()[0], alternative)


def _old_name(mode, method):
    """SciPy still takes ``mode`` for ``method``."""
    if mode is None:
        return method
    if method != "auto":
        raise TypeError("got multiple values for argument now known as `method`")
    return mode


def ks_1samp(x, cdf, args=(), alternative="two-sided", method="auto", *, mode=None):
    """:func:`scipy.stats.ks_1samp`, which takes the first letter of the alternative too."""
    return _goodness.ks_1samp(x, cdf, args=args, alternative=_named(alternative), method=_old_name(mode, method))


def ks_2samp(data1, data2, alternative="two-sided", method="auto", *, mode=None):
    """:func:`scipy.stats.ks_2samp`, which takes the first letter of the alternative too."""
    return _goodness.ks_2samp(data1, data2, alternative=_named(alternative), method=_old_name(mode, method))


ks_twosamp = ks_2samp


def kstest(data1, data2, args=(), alternative="two-sided", method="auto", *, mode=None):
    """:func:`scipy.stats.kstest`."""
    return _goodness.kstest(data1, data2, args, alternative=alternative, method=_old_name(mode, method))


def trima(a, limits=None, inclusive=(True, True)):
    """``a`` with what is outside of the ``limits`` masked."""
    a = _ma.asarray(a)
    if limits is None or limits == (None, None):
        return a
    mask = _ma.getmaskarray(a).copy()
    low, high = limits
    if low is not None:
        mask |= a.data < low if inclusive[0] else a.data <= low
    if high is not None:
        mask |= a.data > high if inclusive[1] else a.data >= high
    return _ma.array(a.data, mask=mask)


def _proportions(limits):
    """The proportions to cut from the two ends."""
    if not isinstance(limits, tuple) and isinstance(limits, float):
        limits = (limits, limits)
    for end, limit in zip(("beginning", "end"), limits, strict=True):
        if limit is not None and (limit > 1.0 or limit < 0):
            raise ValueError(f"The proportion to cut from the {end} should be between 0. and 1.(got {limit})")
    return limits


def _cut(n, proportion, inclusive):
    """How many of ``n`` values a proportion is, rounded down with ``inclusive``."""
    if proportion is None:
        return 0
    return int(n * proportion) if inclusive else int(_nm.round(n * proportion))


def _ascending(a):
    """The indices of what is not masked in the 1-D ``a``, in the order of the values."""
    kept = _nm.nonzero(~_ma.getmaskarray(a))[0]
    return kept[a.data[kept].argsort(kind="stable")]


def trimr(a, limits=None, inclusive=(True, True), axis=None):
    """``a`` with the given proportions of its smallest and largest values masked."""
    a = _ma.asarray(a)
    if limits is None:
        return a
    low, high = _proportions(limits)

    def one(a):
        order = _ascending(a)
        n = len(order)
        mask = _ma.getmaskarray(a).copy()
        mask[order[:_cut(n, low, inclusive[0])]] = True
        mask[order[n - _cut(n, high, inclusive[1]):]] = True
        return _ma.array(a.data, mask=mask)

    if axis is None:
        return one(a.ravel()).reshape(a.shape)
    return _ma.apply_along_axis(one, axis, a)


def trim(a, limits=None, inclusive=(True, True), relative=False, axis=None):
    """:func:`trimr` with ``relative``, :func:`trima` without."""
    if relative:
        return trimr(a, limits=limits, inclusive=inclusive, axis=axis)
    return trima(a, limits=limits, inclusive=inclusive)


def trimboth(data, proportiontocut=0.2, inclusive=(True, True), axis=None):
    """``data`` with a proportion of its smallest and of its largest values masked."""
    return trimr(data, limits=(proportiontocut, proportiontocut), inclusive=inclusive, axis=axis)


def trimtail(data, proportiontocut=0.2, tail="left", inclusive=(True, True), axis=None):
    """``data`` with a proportion of the values of one ``tail``, ``"left"`` or ``"right"``, masked."""
    tail = str(tail).lower()[0]
    if tail not in ("l", "r"):
        raise TypeError("The tail argument should be in ('left','right')")
    limits = (proportiontocut, None) if tail == "l" else (None, proportiontocut)
    return trimr(data, limits=limits, axis=axis, inclusive=inclusive)


def _trimmed(a, limits, inclusive, relative, axis):
    if not isinstance(limits, tuple) and isinstance(limits, float):
        limits = (limits, limits)
    return trim(a, limits, inclusive, relative, axis)


def trimmed_mean(a, limits=(0.1, 0.1), inclusive=(1, 1), relative=True, axis=None):
    """The mean of the trimmed values."""
    return _trimmed(a, limits, inclusive, relative, axis).mean(axis=axis)


def trimmed_var(a, limits=(0.1, 0.1), inclusive=(1, 1), relative=True, axis=None, ddof=0):
    """The variance of the trimmed values."""
    return _trimmed(a, limits, inclusive, relative, axis).var(axis=axis, ddof=ddof)


def trimmed_std(a, limits=(0.1, 0.1), inclusive=(1, 1), relative=True, axis=None, ddof=0):
    """The standard deviation of the trimmed values."""
    return _trimmed(a, limits, inclusive, relative, axis).std(axis=axis, ddof=ddof)


def trimmed_stde(a, limits=(0.1, 0.1), inclusive=(1, 1), axis=None):
    """The standard error of the trimmed mean, by Tukey and McLaughlin: from the winsorized values."""
    a = _ma.asarray(a)
    if limits is None:
        return a.std(axis=axis, ddof=1) / _ma.sqrt(a.count(axis))
    low, high = _proportions(limits)

    def one(a):
        values = a.data[_ascending(a)].astype(float)
        n = len(values)
        first = _cut(n, low, inclusive[0])
        end = n - _cut(n, high, inclusive[1])
        if not 0 <= first < end:
            return _masked
        values[:first] = values[first]
        values[end:] = values[end - 1]
        with _nm.errstate(divide="ignore", invalid="ignore"):
            return _ma.divide(values.std(ddof=1), (1 - (low or 0) - (high or 0)) * math.sqrt(n))

    if axis is None:
        return one(a.ravel())
    if a.ndim > 2:
        raise ValueError(f"Array 'a' must be at most two dimensional, but got a.ndim = {a.ndim}")
    return _ma.apply_along_axis(one, axis, a)


def tmean(a, limits=None, inclusive=(True, True), axis=None):
    """The mean of the values within the ``limits``."""
    return trima(a, limits=limits, inclusive=inclusive).mean(axis=axis)


def _within(a, limits, inclusive):
    a = trima(a, limits, inclusive)
    if a.count() == 0:
        raise ValueError("No array values within given limits")
    return a


def tvar(a, limits=None, inclusive=(True, True), axis=0, ddof=1):
    """The variance of the values within the ``limits``, of the flattened array."""
    a = _ma.asanyarray(a).astype(float).ravel()
    if limits is None:
        n = a.count()
        with _nm.errstate(divide="ignore", invalid="ignore"):
            return a.var() * _nm.float64(n) / (n - 1.0)
    return _ma.var(_within(a, limits, inclusive), axis=axis, ddof=ddof)


def tmin(a, lowerlimit=None, axis=0, inclusive=True):
    """The smallest value along ``axis`` that is not below ``lowerlimit``."""
    a, axis = _along(a, axis)
    return _ma.minimum.reduce(trima(a, (lowerlimit, None), (inclusive, False)), axis)


def tmax(a, upperlimit=None, axis=0, inclusive=True):
    """The largest value along ``axis`` that is not above ``upperlimit``."""
    a, axis = _along(a, axis)
    return _ma.maximum.reduce(trima(a, (None, upperlimit), (False, inclusive)), axis)


def tsem(a, limits=None, inclusive=(True, True), axis=0, ddof=1):
    """The standard error of the mean of the values within the ``limits``, of the flattened array."""
    a = _ma.asarray(a).ravel()
    if limits is None:
        return _ma.divide(a.std(axis=axis, ddof=ddof), _ma.sqrt(float(a.count())))
    a = trima(a, limits, inclusive)
    return _nm.sqrt(a.var(axis=axis, ddof=ddof)) / _nm.sqrt(a.count())


def winsorize(a, limits=None, inclusive=(True, True), inplace=False, axis=None, nan_policy="propagate"):
    """``a`` with the given proportions of its smallest and largest values replaced by the nearest of the others."""
    if nan_policy not in ("propagate", "raise", "omit"):
        raise ValueError("nan_policy must be one of {'propagate', 'raise', 'omit'}")
    if nan_policy == "raise":
        data = _nm.asarray(_ma.getdata(a))
        if data.dtype.kind == "f" and _nm.isnan(data).any():
            raise ValueError("The input contains nan values")
    a = _ma.array(a, copy=not inplace)
    if limits is None:
        return a
    low, high = _proportions(limits)

    def one(a):
        order = _ascending(a)
        n = len(order)
        missing = 0
        if nan_policy == "omit":  # they sort last
            missing = int(_nm.isnan(a.data[order]).sum())
        order = order[:n - missing]
        first = _cut(n, low, inclusive[0])
        end = min(n - _cut(n, high, inclusive[1]), len(order))
        if first and len(order):
            first = min(first, len(order) - 1)
            a[order[:first]] = a[order[first]]
        if end > 0:
            a[order[end:]] = a[order[end - 1]]
        return a

    if axis is None:
        return one(a.ravel()).reshape(a.shape)
    return _ma.apply_along_axis(one, axis, a)


def moment(a, moment=1, axis=0):
    """The central moment of the given order, or those of several orders, along ``axis``."""
    a, axis = _along(a, axis)
    if a.size == 0:
        shape = list(a.shape)
        del shape[axis]
        dtype = a.dtype.type if a.dtype.kind in "fc" else _nm.float64
        shape = shape if _nm.isscalar(moment) else [len(moment), *shape]
        if not shape:
            return dtype(_nm.nan)
        return _ma.array(_nm.full(shape, _nm.nan, dtype=dtype))
    if _nm.isscalar(moment):
        return _moment(a, moment, axis)
    mean = a.mean(axis, keepdims=True)
    return _ma.array([_moment(a, order, axis, mean=mean) for order in moment])


def _moment(a, order, axis, *, mean=None):
    if not math.isfinite(order) or order != int(order):
        raise ValueError("All moment parameters must be integers")
    if order in (0, 1):
        shape = list(a.shape)
        del shape[axis]
        dtype = a.dtype.type if a.dtype.kind in "fc" else _nm.float64
        if not shape:
            return dtype(1.0 if order == 0 else 0.0)
        return _ma.ones(shape, dtype=dtype) if order == 0 else _ma.zeros(shape, dtype=dtype)
    mean = a.mean(axis, keepdims=True) if mean is None else mean
    return ((a - mean) ** order).mean(axis)


def variation(a, axis=0, ddof=0):
    """The standard deviation over the mean."""
    a, axis = _along(a, axis)
    return _ma.divide(a.std(axis, ddof=ddof), a.mean(axis))


def _standardized(a, order, axis, bias):
    """The central moment of the given order over the variance to half of it, and where the correction of its bias
    applies: with the number of values and the moments, for the formula.
    """
    a, axis = _along(a, axis)
    mean = a.mean(axis, keepdims=True)
    m2 = _moment(a, 2, axis, mean=mean)
    high = _moment(a, order, axis, mean=mean)
    with _nm.errstate(all="ignore"):
        threshold = (_nm.finfo(m2.dtype).resolution * mean.squeeze(axis)) ** 2
        zero = m2 <= threshold
        values = _ma.where(zero, 0, high / m2 ** (order / 2))
    # Moments that overflow say nothing of the shape.
    values = _ma.masked_where(~_nm.isfinite(_ma.getdata(threshold)), values)
    if bias or zero is _masked or m2 is _masked:
        return values, None
    n = a.count(axis)
    can = ~_ma.filled(zero, True) & (n >= order)
    return values, (can, n, _ma.filled(m2, 1.0), _ma.filled(high, 1.0))


def skew(a, axis=0, bias=True):
    """The skewness along ``axis``, corrected for its bias with ``bias=False``."""
    values, correction = _standardized(a, 3, axis, bias)
    if correction is not None:
        can, n, m2, m3 = correction
        with _nm.errstate(all="ignore"):
            corrected = _nm.sqrt((n - 1.0) * n) / (n - 2.0) * m3 / m2 ** 1.5
        values = _ma.where(can, corrected, values)
    return values


def kurtosis(a, axis=0, fisher=True, bias=True):
    """The kurtosis along ``axis``, less that of the normal distribution with ``fisher``."""
    values, correction = _standardized(a, 4, axis, bias)
    if correction is not None:
        can, n, m2, m4 = correction
        with _nm.errstate(all="ignore"):
            corrected = 1.0 / (n - 2) / (n - 3) * ((n * n - 1.0) * m4 / m2 ** 2.0 - 3 * (n - 1) ** 2.0) + 3.0
        values = _ma.where(can, corrected, values)
    return values - 3 if fisher else values


def describe(a, axis=0, ddof=0, bias=True):
    """The number of values, their extremes, mean, variance, skewness and kurtosis along ``axis``."""
    a, axis = _along(a, axis)
    extremes = (_ma.minimum.reduce(a, axis=axis), _ma.maximum.reduce(a, axis=axis))
    return DescribeResult(a.count(axis), extremes, a.mean(axis), a.var(axis, ddof=ddof), skew(a, axis, bias=bias),
                          kurtosis(a, axis, bias=bias))


def stde_median(data, axis=None):
    """The standard error of the median, by McKean and Schrader."""

    def one(data):
        values = _nm.sort(data.compressed())
        n = len(values)
        z = 2.5758293035489004
        k = int(_nm.round((n + 1) / 2.0 - z * _nm.sqrt(n / 4.0), 0))
        return (values[n - k] - values[k - 1]) / (2.0 * z)

    data = _ma.array(data, copy=False, subok=True)
    if axis is None:
        return one(data)
    if data.ndim > 2:
        raise ValueError(f"Array 'data' must be at most two dimensional, but got data.ndim = {data.ndim}")
    return _ma.apply_along_axis(one, axis, data)


def skewtest(a, axis=0, alternative="two-sided"):
    """D'Agostino's test that the skewness is that of the normal distribution."""
    a, axis = _along(a, axis)
    b2 = skew(a, axis)
    n = a.count(axis)
    if _nm.min(n) < 8:
        raise ValueError(f"skewtest is not valid with less than 8 samples; {_nm.min(n)} samples were given.")
    y = b2 * _ma.sqrt(((n + 1) * (n + 3)) / (6.0 * (n - 2)))
    beta2 = (3.0 * (n * n + 27 * n - 70) * (n + 1) * (n + 3)) / ((n - 2.0) * (n + 5) * (n + 7) * (n + 9))
    w2 = -1 + _ma.sqrt(2 * (beta2 - 1))
    delta = 1 / _ma.sqrt(0.5 * _ma.log(w2))
    alpha = _ma.sqrt(2.0 / (w2 - 1))
    y = _ma.where(y == 0, 1, y)
    z = delta * _ma.log(y / alpha + _ma.sqrt((y / alpha) ** 2 + 1))
    p = _pvalue(z, alternative)
    return SkewtestResult(z[()], p[()])


def kurtosistest(a, axis=0, alternative="two-sided"):
    """The test of Anscombe and Glynn that the kurtosis is that of the normal distribution."""
    a, axis = _along(a, axis)
    n = a.count(axis=axis)
    if _nm.min(n) < 5:
        raise ValueError(f"kurtosistest requires at least 5 observations; {_nm.min(n)} observations were given.")
    if _nm.min(n) < 20:
        warnings.warn(f"kurtosistest only valid for n>=20 ... continuing anyway, n={_nm.min(n)}", stacklevel=2)
    b2 = kurtosis(a, axis, fisher=False)
    expected = 3.0 * (n - 1) / (n + 1)
    variance = 24.0 * n * (n - 2.0) * (n - 3) / ((n + 1) * (n + 1.0) * (n + 3) * (n + 5))
    x = (b2 - expected) / _ma.sqrt(variance)
    root_beta1 = 6.0 * (n * n - 5 * n + 2) / ((n + 7) * (n + 9)) * _nm.sqrt((6.0 * (n + 3) * (n + 5))
                                                                           / (n * (n - 2) * (n - 3)))
    big_a = 6.0 + 8.0 / root_beta1 * (2.0 / root_beta1 + _nm.sqrt(1 + 4.0 / (root_beta1 ** 2)))
    first = 1 - 2.0 / (9.0 * big_a)
    denominator = 1 + x * _ma.sqrt(2 / (big_a - 4.0))
    if _ma.isMaskedArray(denominator):
        denominator[denominator == 0.0] = _masked
    elif denominator == 0.0:
        denominator = _masked
    with _nm.errstate(divide="ignore", invalid="ignore"):
        second = _ma.where(denominator > 0, _ma.power((1 - 2.0 / big_a) / denominator, 1 / 3.0),
                           -_ma.power(-(1 - 2.0 / big_a) / denominator, 1 / 3.0))
    z = (first - second) / _nm.sqrt(2 / (9.0 * big_a))
    p = _pvalue(z, alternative)
    return KurtosistestResult(z[()], p[()])


def normaltest(a, axis=0):
    """D'Agostino and Pearson's test of normality, from the skewness and the kurtosis."""
    a, axis = _along(a, axis)
    s = skewtest(a, axis).statistic
    k = kurtosistest(a, axis).statistic
    k2 = s * s + k * k
    return NormaltestResult(k2, special.chdtrc(2, k2))


def mquantiles(a, prob=(0.25, 0.5, 0.75), alphap=0.4, betap=0.4, axis=None, limit=()):
    """The quantiles of what is not masked and within ``limit``, by the plotting positions of ``alphap`` and
    ``betap``.
    """
    data = _ma.array(a, copy=False)
    if data.ndim > 2:
        raise TypeError("Array should be 2D at most !")
    if limit:
        condition = (limit[0] < data) & (data < limit[1])
        data = _ma.array(data.data, mask=_ma.getmaskarray(data) | ~_ma.filled(condition, True))
    p = _nm.atleast_1d(_nm.asarray(prob))
    m = alphap + p * (1.0 - alphap - betap)

    def one(data):
        x = _nm.sort(data.compressed())
        n = len(x)
        if n == 0:
            return _ma.array(_nm.empty(len(p)), mask=True)
        if n == 1:
            return _ma.array(_nm.resize(x, p.shape))
        aleph = n * p + m
        k = _nm.floor(aleph.clip(1, n - 1)).astype(int)
        gamma = (aleph - k).clip(0, 1)
        return _ma.array((1.0 - gamma) * x[k - 1] + gamma * x[k])

    if axis is None:
        return one(data)
    return _ma.apply_along_axis(one, axis, data)


def scoreatpercentile(data, per, limit=(), alphap=0.4, betap=0.4):
    """The quantile of :func:`mquantiles` at the percentage ``per``, of each column."""
    if per < 0 or per > 100.0:
        raise ValueError(f"The percentile should be between 0. and 100. ! (got {per})")
    return mquantiles(data, prob=[per / 100.0], alphap=alphap, betap=betap, limit=limit, axis=0).squeeze()


def plotting_positions(data, alpha=0.4, beta=0.4):
    """The plotting positions of ``data``, ``(i - alpha) / (n + 1 - alpha - beta)`` for the ``i``-th smallest."""
    data = _ma.array(data, copy=False).ravel()
    order = _ascending(data)
    n = len(order)
    positions = _nm.zeros(data.size)
    positions[order] = (_nm.arange(1, n + 1) - alpha) / (n + 1.0 - alpha - beta)
    return _ma.array(positions, mask=_ma.getmaskarray(data).copy())


meppf = plotting_positions


def obrientransform(*args):
    """O'Brien's transform of each sample, whose means are their variances."""
    data = argstoarray(*args).T
    variance = data.var(axis=0, ddof=1)
    mean = data.mean(0)
    n = data.count(0).astype(float)
    data -= mean
    data **= 2
    data *= (n - 1.5) * n
    data -= 0.5 * variance * (n - 1)
    data /= (n - 1.0) * (n - 2.0)
    if not _ma.allclose(variance, data.mean(0)):
        raise ValueError("Lack of convergence in obrientransform.")
    return data


def sem(a, axis=0, ddof=1):
    """The standard error of the mean along ``axis``."""
    a, axis = _along(a, axis)
    return _ma.divide(a.std(axis=axis, ddof=ddof), _ma.sqrt(a.count(axis=axis)))


def f_oneway(*args):
    """The one-way analysis of variance of independent samples."""
    data = argstoarray(*args)
    groups = len(data)
    n = data.count()
    total = (data ** 2).sum() - (data.sum()) ** 2 / float(n)
    between = (data.count(-1) * (data.mean(-1) - data.mean()) ** 2).sum()
    df_between, df_within = groups - 1, n - groups
    with _nm.errstate(divide="ignore", invalid="ignore"):
        f = (between / _nm.float64(df_between)) / ((total - between) / _nm.float64(df_within))
    return F_onewayResult(f, special.fdtrc(df_between, df_within, f))


def friedmanchisquare(*args):
    """Friedman's test of three or more related samples."""
    data = argstoarray(*args).astype(float)
    k = len(data)
    if k < 3:
        raise ValueError(f"Less than 3 groups ({k}): the Friedman test is NOT appropriate.")
    ranks = rankdata(data, axis=0)
    ranks = ranks[:, ~(ranks == 0).any(axis=0)]  # the whole columns
    n = ranks.shape[1]
    ties = _nm.concatenate([find_repeats(column)[1] for column in ranks.T] or [_nm.empty(0)])
    with _nm.errstate(divide="ignore", invalid="ignore"):
        correction = 1 - (ties ** 3 - ties).sum() / _nm.float64(n * (k ** 3 - k))
        spread = _nm.sum((ranks.sum(-1) - n * (k + 1) / 2.0) ** 2)
        statistic = spread * 12.0 / _nm.float64(n * k * (k + 1)) / correction
    return FriedmanchisquareResult(statistic, special.chdtrc(k - 1, statistic))


def brunnermunzel(x, y, alternative="two-sided", distribution="t"):
    """The Brunner-Munzel test that a value of one sample is as often the larger as that of the other."""
    x, y = _ma.asarray(x).compressed(), _ma.asarray(y).compressed()
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return BrunnerMunzelResult(_nm.nan, _nm.nan)
    ranks = rankdata(_nm.concatenate((x, y)))
    both_x, both_y = ranks[:nx], ranks[nx:]
    own_x, own_y = rankdata(x), rankdata(y)
    mean_x, mean_y = _nm.mean(both_x), _nm.mean(both_y)
    with _nm.errstate(divide="ignore", invalid="ignore"):
        sx = _nm.sum((both_x - own_x - mean_x + _nm.mean(own_x)) ** 2) / _nm.float64(nx - 1)
        sy = _nm.sum((both_y - own_y - mean_y + _nm.mean(own_y)) ** 2) / _nm.float64(ny - 1)
        statistic = nx * ny * (mean_y - mean_x) / ((nx + ny) * _nm.sqrt(nx * sx + ny * sy))
        if distribution == "t":
            df = (nx * sx + ny * sy) ** 2 / ((nx * sx) ** 2 / (nx - 1) + (ny * sy) ** 2 / (ny - 1))
            p = special.stdtr(df, statistic)
        elif distribution == "normal":
            p = special.ndtr(statistic)
        else:
            raise ValueError("distribution should be 't' or 'normal'")
    if alternative == "less":
        p = 1 - p
    elif alternative == "two-sided":
        p = 2 * min(p, 1 - p)
    elif alternative != "greater":
        raise ValueError("alternative should be 'less', 'greater' or 'two-sided'")
    return BrunnerMunzelResult(statistic, p)
