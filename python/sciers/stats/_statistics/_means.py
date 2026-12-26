"""Tests of means, comparisons of several groups and what is made of many p-values."""

import warnings

import numers as _nm

from ... import special
from ..._rng import default_rng
from ..._sciers import _stats_statistics as _rs
from . import _axis
from ._resampling import MonteCarloMethod, PermutationMethod, monte_carlo_test, permutation_test, resampled
from ._result import ConfidenceInterval, SignificanceResult, bunch, code, samples_of

__all__ = ["alexandergovern", "combine_pvalues", "dunnett", "f_oneway", "false_discovery_control", "ttest_1samp",
           "ttest_ind", "ttest_ind_from_stats", "ttest_rel", "tukey_hsd"]

TtestResultBase = bunch("TtestResultBase", "statistic pvalue", "df")
Ttest_indResult = bunch("Ttest_indResult", "statistic pvalue")
F_onewayResult = bunch("F_onewayResult", "statistic pvalue")
AlexanderGovernResult = bunch("AlexanderGovernResult", "statistic pvalue")
_COMBINE = {"fisher": 0, "pearson": 1, "mudholkar_george": 2, "tippett": 3, "stouffer": 4}


class TtestResult(TtestResultBase):
    """``statistic``, ``pvalue`` and ``df`` of a t test, and the confidence interval of what it estimates."""

    def __new__(cls, statistic, pvalue, df, alternative, standard_error, estimate):
        self = TtestResultBase.__new__(cls, statistic, pvalue, df)
        self._alternative, self._standard_error, self._estimate = alternative, standard_error, estimate
        return self

    def __reduce__(self):
        return type(self), (self[0], self[1], self.df, self._alternative, self._standard_error, self._estimate)

    def confidence_interval(self, confidence_level=0.95):
        """The interval of the mean, or of the difference of the means."""
        if confidence_level < 0 or confidence_level > 1:
            raise ValueError("`confidence_level` must be a number between 0 and 1.")
        df = _nm.asarray(self.df)
        dtype = _nm.asarray(self.statistic).dtype
        inf = _nm.full(df.shape, _nm.inf)
        if self._alternative == "less":
            low, high = -inf, special.stdtrit(df, confidence_level)
        elif self._alternative == "greater":
            low, high = special.stdtrit(df, 1 - confidence_level), inf
        else:
            tail = (1 - confidence_level) / 2
            low, high = special.stdtrit(df, tail), special.stdtrit(df, 1 - tail)
        low = _nm.asarray(low * self._standard_error + self._estimate).astype(dtype)
        high = _nm.asarray(high * self._standard_error + self._estimate).astype(dtype)
        return ConfidenceInterval(_axis.scalar(low), _axis.scalar(high))


def _ttest(name, samples, params, alternative, axis, nan_policy, keepdims, dtype, ndim=None):
    values, _ = _axis.reduce(name, samples, params, axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype,
                             outputs=5, ndim=ndim)
    t, p, df, error, estimate = values
    if name == "ttest_1samp" and not _nm.isnan(df).any():
        # As SciPy's, the degrees of freedom of one sample are a count.
        df = _nm.asarray(df).astype(_nm.int64)[()]
    return TtestResult(t, p, df, alternative, error, estimate)


def ttest_1samp(a, popmean, axis=0, nan_policy="propagate", alternative="two-sided", *, keepdims=False):
    """Student's test that the mean of ``a`` along ``axis`` is ``popmean``."""
    (a, popmean), dtype = samples_of((a, popmean))
    number = code(alternative)
    if popmean.ndim < a.ndim:
        popmean = popmean.reshape((1,) * (a.ndim - popmean.ndim) + popmean.shape)
    if axis is None:
        along = popmean.shape
    else:
        along = [popmean.shape[i] for i in _axis.check_axis(axis, max(popmean.ndim, 1)) if popmean.ndim]
    if any(n != 1 for n in along):
        raise ValueError("`popmean.shape[axis]` must equal 1.")
    if popmean.ndim == 0:
        popmean = popmean.reshape(1)
    return _ttest("ttest_1samp", [a, popmean], [number], alternative, axis, nan_policy, keepdims, dtype)


def ttest_rel(a, b, axis=0, nan_policy="propagate", alternative="two-sided", *, keepdims=False):
    """Student's test of paired samples: that the mean of ``a - b`` is 0."""
    (a, b), _ = samples_of((a, b))
    ndim = None
    if axis is None:
        ndim = max(a.ndim, b.ndim)
        a, b = a.reshape(-1), b.reshape(-1)
    _broadcast(a, b)
    d = a - b
    return _ttest("ttest_1samp", [d, _nm.zeros((1,) * max(d.ndim, 1))], [code(alternative)], alternative, axis,
                  nan_policy, keepdims, _axis.floating(d), ndim)


def ttest_ind(a, b, *, axis=0, equal_var=True, nan_policy="propagate", alternative="two-sided", trim=0, method=None,
              keepdims=False):
    """The test that two independent samples have the same mean: Student's, Welch's (``equal_var=False``) or Yuen's
    (``trim > 0``).
    """
    (a, b), dtype = samples_of((a, b))
    number = code(alternative)
    if not 0 <= trim < 0.5:
        raise ValueError("Trimming percentage should be 0 <= `trim` < .5.")
    if method is not None and not isinstance(method, (PermutationMethod, MonteCarloMethod)):
        raise ValueError("`method` must be an instance of `PermutationMethod`, an instance of `MonteCarloMethod`, or "
                         "None (default).")
    result = _ttest("ttest", [a, b], [number, bool(equal_var), trim], alternative, axis, nan_policy, keepdims, dtype)
    if method is None or not _nm.size(a) or not _nm.size(b):
        return result

    def run(samples, axis):
        def statistic(x, y, axis):
            return ttest_ind(x, y, axis=axis, equal_var=equal_var, trim=trim).statistic

        arguments = method._asdict()
        if isinstance(method, PermutationMethod):
            test = permutation_test
        else:
            test = monte_carlo_test
            rng = arguments.pop("rng")
            if arguments["rvs"] is None:  # samples of normal populations
                rng = default_rng(rng)
                arguments["rvs"] = rng.normal, rng.normal
        found = test(samples, statistic=statistic, axis=axis, alternative=alternative, **arguments)
        return found.statistic, found.pvalue

    statistic, p = resampled(run, (a, b), axis=axis, nan_policy=nan_policy, keepdims=keepdims)
    return TtestResult(statistic, p, result.df, result._alternative, result._standard_error, result._estimate)


def ttest_ind_from_stats(mean1, std1, nobs1, mean2, std2, nobs2, equal_var=True, alternative="two-sided"):
    """:func:`ttest_ind` from the means, the standard deviations and the sizes of the two samples."""
    number = code(alternative)
    values = [_nm.asarray(v) for v in (mean1, std1, nobs1, mean2, std2, nobs2)]
    dtype = _axis.floating(*values)
    values = _nm.broadcast_arrays(*values)
    shape = values[0].shape
    t, p = _rs.t_from_stats([v.reshape(-1).astype(_nm.float64).tolist() for v in values], bool(equal_var), number)
    t, p = (_axis.scalar(_nm.asarray(v, dtype=dtype).reshape(shape)) for v in (t, p))
    return Ttest_indResult(t, p)


def _broadcast(*samples):
    """Paired samples are broadcast together, along ``axis`` too."""
    try:
        _nm.broadcast_shapes(*(s.shape for s in samples))
    except ValueError as e:
        raise ValueError("Array shapes are incompatible for broadcasting.") from e


def _groups(samples, what):
    if len(samples) < 2:
        raise TypeError(f"At least two samples are required; got {len(samples)}.")
    return samples_of(samples)


def f_oneway(*samples, axis=0, equal_var=True, nan_policy="propagate", keepdims=False):
    """One-way analysis of variance: that the groups have the same mean; Welch's if not ``equal_var``."""
    samples, dtype = _groups(samples, "f_oneway")
    if not isinstance(equal_var, bool):
        raise TypeError("Expected a boolean value for 'equal_var'")
    short = isinstance(axis, int) and all(s.ndim and -s.ndim <= axis < s.ndim and s.shape[axis] == 1 and s.size
                                          for s in samples)
    if short:
        from ._axis import SmallSampleWarning

        warnings.warn("all input arrays have length 1.  f_oneway requires that at least one input has length greater "
                      "than 1.", SmallSampleWarning, stacklevel=2)
    (f, p), _ = _axis.reduce("oneway", samples, [equal_var], axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                             dtype=dtype, outputs=2, warn=not short)
    return F_onewayResult(f, p)


def alexandergovern(*samples, nan_policy="propagate", axis=0, keepdims=False):
    """The test of Alexander and Govern that the groups have the same mean, whatever their variances."""
    if len(samples) < 2:
        raise TypeError(f"2 or more inputs required, got {len(samples)}")
    samples, dtype = samples_of(samples)
    (a, p), _ = _axis.reduce("alexandergovern", samples, axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                             dtype=dtype, outputs=2)
    return AlexanderGovernResult(a, p)


def _doubles(x):
    if x.dtype.kind == "c":
        raise NotImplementedError("complex data are not supported yet")
    return x.astype(_nm.float64).tolist()


class TukeyHSDResult:
    """The differences of the means of all pairs of groups and their p-values, ``i`` minus ``j`` at ``[i, j]``."""

    def __init__(self, statistic, pvalue, _ntreatments, _df, _stand_err):
        self.statistic, self.pvalue = statistic, pvalue
        self._ntreatments, self._df, self._stand_err = _ntreatments, _df, _stand_err

    def __str__(self):
        interval = self.confidence_interval()
        lines = ["Pairwise Group Comparisons (95.0% Confidence Interval)",
                 "Comparison  Statistic  p-value  Lower CI  Upper CI"]
        for i in range(self._ntreatments):
            for j in range(self._ntreatments):
                if i != j:
                    lines.append(f" ({i} - {j}) {self.statistic[i, j]:>10.3f}{self.pvalue[i, j]:>10.3f}"
                                 f"{interval.low[i, j]:>10.3f}{interval.high[i, j]:>10.3f}")
        return "\n".join(lines) + "\n"

    def confidence_interval(self, confidence_level=0.95):
        """Intervals of all the differences that hold together with the given probability."""
        if not 0 < confidence_level < 1:
            raise ValueError("Confidence level must be between 0 and 1.")
        k = self._ntreatments
        df = _nm.broadcast_to(_nm.asarray(self._df, dtype=_nm.float64), self.statistic.shape)
        q = _rs.studentized_range_isf(1 - confidence_level, k, df.reshape(-1).tolist())
        reach = _nm.asarray(q).reshape(self.statistic.shape) * self._stand_err
        return ConfidenceInterval(self.statistic - reach, self.statistic + reach)


def tukey_hsd(*samples, equal_var=True):
    """Tukey's honestly significant difference of every pair of groups; Games and Howell's if not ``equal_var``."""
    if len(samples) < 2:
        raise ValueError("There must be more than 1 treatment.")
    if not isinstance(equal_var, bool):
        raise TypeError("Expected a boolean value for 'equal_var'")
    samples = [_nm.asarray(x) for x in samples]
    for x in samples:
        if x.ndim != 1:
            raise ValueError("Input samples must be one-dimensional.")
        if x.size <= 1:
            raise ValueError("Input sample size must be greater than one.")
        if _nm.any(_nm.isinf(x)):
            raise ValueError("Input samples must be finite.")
    groups = [_doubles(x) for x in samples]
    k = len(groups)
    difference, error, df, p = (_nm.asarray(v).reshape(k, k) for v in _rs.tukey_hsd(groups, equal_var))
    return TukeyHSDResult(difference, p, k, df, error)


class DunnettResult:
    """The statistic and the p-value of every group against the control."""

    def __init__(self, statistic, pvalue, _alternative, _lambda, _df, _std, _mean_samples, _mean_control, _error):
        self.statistic, self.pvalue = statistic, pvalue
        self._alternative, self._lambda, self._df, self._std = _alternative, _lambda, _df, _std
        self._mean_samples, self._mean_control, self._error = _mean_samples, _mean_control, _error
        self._ci = self._ci_cl = None

    def __str__(self):
        if self._ci is None:
            self.confidence_interval()
        lines = [f"Dunnett's test ({self._ci_cl * 100:.1f}% Confidence Interval)",
                 "Comparison               Statistic  p-value  Lower CI  Upper CI"]
        for i, (s, p) in enumerate(zip(self.statistic, self.pvalue)):
            lines.append(f" (Sample {i} - Control) {s:>10.3f}{p:>10.3f}{self._ci.low[i]:>10.3f}"
                         f"{self._ci.high[i]:>10.3f}")
        return "\n".join(lines) + "\n"

    def confidence_interval(self, confidence_level=0.95):
        """Intervals of the differences of the means from that of the control, kept until another level is asked."""
        if self._ci is not None and confidence_level == self._ci_cl:
            return self._ci
        if not 0 < confidence_level < 1:
            raise ValueError("Confidence level must be between 0 and 1.")
        number = code(self._alternative)
        q = _rs.dunnett_isf(1 - confidence_level, self._lambda, self._df, number)
        difference = self._mean_samples - self._mean_control
        reach = q * self._error
        low, high = difference - reach, difference + reach
        if self._alternative == "greater":
            high = _nm.full_like(difference, _nm.inf)
        elif self._alternative == "less":
            low = _nm.full_like(difference, -_nm.inf)
        self._ci, self._ci_cl = ConfidenceInterval(low, high), confidence_level
        return self._ci


def dunnett(*samples, control, alternative="two-sided", rng=None, random_state=None):
    """Dunnett's test of every group against a control.

    The p-values and the intervals are integrated, not sampled, so ``rng`` and ``random_state`` do nothing.
    """
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("alternative must be 'less', 'greater' or 'two-sided'")
    number = code(alternative)
    samples = [_nm.asarray(x) for x in (*samples, control)]
    if len(samples) < 2:
        raise ValueError("Invalid data: at least one sample is needed")
    for x in samples:
        if x.ndim > 1:
            raise ValueError("Control and samples groups must be 1D arrays")
        if x.size < 1:
            raise ValueError("Control and samples groups must have at least 1 observation")
    *groups, control = (_doubles(x.reshape(-1)) for x in samples)
    statistic, p, difference, error, lambda_, df, std = _rs.dunnett(groups, control, number)
    base = sum(control) / len(control)
    difference = _nm.asarray(difference)
    return DunnettResult(_nm.asarray(statistic), _nm.asarray(p), alternative, lambda_, int(df), _nm.float64(std),
                         difference + base, _nm.float64(base), _nm.asarray(error))


def false_discovery_control(ps, *, axis=0, method="bh"):
    """The p-values adjusted to control the false discovery rate, after Benjamini and Hochberg (``"bh"``) or Benjamini
    and Yekutieli (``"by"``).
    """
    ps = _nm.asarray(ps)
    if ps.dtype.kind not in "iuf":
        raise ValueError("`ps` must contain only real numbers.")
    if not _nm.all(ps == _nm.clip(ps, 0.0, 1.0)):
        raise ValueError("All values in `ps` must lie between 0. and 1.")
    if method.lower() not in ("bh", "by"):
        raise ValueError(f"Unrecognized `method` '{method}'.Method must be one of {{'bh', 'by'}}.")
    if axis is None:
        ps, axis = ps.reshape(-1), 0
    axis = _nm.asarray(axis)[()]
    if not _nm.issubdtype(axis.dtype, _nm.integer) or axis.size != 1:
        raise ValueError("`axis` must be an integer or `None`")
    axis = int(axis)
    if ps.size <= 1 or ps.shape[axis] <= 1:
        return ps[()] if ps.ndim == 0 else ps
    out, *_ = _axis.apply("fdr", [ps], [method.lower() == "by"], axis=axis)
    return _nm.moveaxis(out, -1, axis).astype(_axis.floating(ps))


def combine_pvalues(pvalues, method="fisher", weights=None, *, axis=0, nan_policy="propagate", keepdims=False):
    """One p-value of the p-values of independent tests of the same hypothesis."""
    if method not in _COMBINE:
        raise ValueError(f"Invalid method {method!r}. Valid methods are 'fisher', 'pearson', 'mudholkar_george', "
                         "'tippett', and 'stouffer'")
    samples = [pvalues]
    if weights is not None and method == "stouffer":
        samples.append(weights)
    samples, dtype = samples_of(samples)
    if len(samples) == 2 and axis is not None:
        _broadcast(*samples)
    (s, p), _ = _axis.reduce("combine", samples, [_COMBINE[method]], axis=axis, nan_policy=nan_policy,
                             keepdims=keepdims, dtype=dtype, outputs=2)
    return SignificanceResult(s, p)
