"""Contingency tables, exact tests and tests of counts."""

import numers as _nm

from ..._sciers import _stats_statistics as _rs
from . import _axis
from ._result import SignificanceResult, bunch, code

__all__ = ["barnard_exact", "binomtest", "boschloo_exact", "chi2_contingency", "fisher_exact", "poisson_means_test"]

Chi2ContingencyResult = bunch("Chi2ContingencyResult", "statistic pvalue dof expected_freq")
BarnardExactResult = bunch("BarnardExactResult", "statistic pvalue")
BoschlooExactResult = bunch("BoschlooExactResult", "statistic pvalue")


def chi2_contingency(observed, correction=True, lambda_=None, *, method=None):
    """The chi square test that the dimensions of a contingency table are independent.

    ``correction`` is Yates', for one degree of freedom; ``lambda_`` chooses the power divergence as in
    :func:`power_divergence`.
    """
    from ._goodness import _LAMBDAS

    observed = _nm.asarray(observed)
    if method is not None:
        raise NotImplementedError("resampling methods are not supported yet")
    if isinstance(lambda_, str):
        if lambda_ not in _LAMBDAS:
            names = repr(list(_LAMBDAS))[1:-1]
            raise ValueError(f"invalid string for lambda_: {lambda_!r}. Valid strings are {names}")
        lambda_ = _LAMBDAS[lambda_]
    statistic, p, dof, expected = _rs.chi2_contingency(observed, bool(correction), 1 if lambda_ is None else lambda_)
    return Chi2ContingencyResult(_nm.float64(statistic), _nm.float64(p), dof, expected)


def _table(table, shape_message):
    table = _nm.asarray(table, dtype=_nm.int64)
    if table.shape != (2, 2):
        raise ValueError(shape_message)
    if _nm.any(table < 0):
        raise ValueError("All values in `table` must be nonnegative.")
    return table.tolist()


def fisher_exact(table, alternative=None, *, method=None):
    """Fisher's exact test of a 2 by 2 table: the sample odds ratio and the p-value.

    Larger tables and resampling methods are not supported yet.
    """
    c = _nm.asarray(table, dtype=_nm.int64)
    if c.ndim != 2:
        raise ValueError("The input `table` must have two dimensions.")
    if _nm.any(c < 0):
        raise ValueError("All values in `table` must be nonnegative.")
    if method is not None:
        raise NotImplementedError("resampling methods are not supported yet")
    if c.shape != (2, 2):
        if alternative is not None:
            raise ValueError("`alternative` must be the default (None) unless `table` has shape `(2, 2)` and `method "
                             "is None`.")
        if c.size == 0:
            raise ValueError("`table` must have at least one row and one column.")
        if 1 in c.shape or not _nm.any(c):
            return SignificanceResult(1.0, 1.0)
        raise NotImplementedError("tables larger than 2 by 2 are not supported yet")
    number = code("two-sided" if alternative is None else alternative)
    if _nm.max(c) > 10**15:
        raise MemoryError("the counts are too large to sum over")
    odds, p = _rs.fisher_exact(c.tolist(), number)
    return SignificanceResult(_nm.float64(odds), _nm.float64(p))


def _side(alternative):
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError(f"`alternative` should be one of {{'two-sided', 'less', 'greater'}}, found {alternative!r}")
    return code(alternative)


def barnard_exact(table, alternative="two-sided", pooled=True, n=32):
    """Barnard's unconditional exact test of a 2 by 2 table whose columns are two groups.

    The largest p-value over the probability that the groups share is searched on a grid of at least ``n`` points.
    """
    if n <= 0:
        raise ValueError(f"Number of points `n` must be strictly positive, found {n!r}")
    table = _table(table, "The input `table` must be of shape (2, 2).")
    statistic, p = _rs.unconditional_exact(table, bool(pooled), _side(alternative), int(n))
    return BarnardExactResult(_nm.float64(statistic), _nm.float64(p))


def boschloo_exact(table, alternative="two-sided", n=32):
    """Boschloo's test: Barnard's with the p-value of Fisher's test as statistic."""
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError(f"`alternative` should be one of ('two-sided', 'less', 'greater'), found {alternative!r}")
    if n <= 0:
        raise ValueError(f"Number of points `n` must be strictly positive, found {n!r}")
    table = _table(table, "The input `table` must be of shape (2, 2).")
    statistic, p = _rs.unconditional_exact(table, None, _side(alternative), int(n))
    return BoschlooExactResult(_nm.float64(statistic), _nm.float64(p))


class BinomTestResult:
    """The counts, the estimated proportion and the p-value of :func:`binomtest`."""

    def __init__(self, k, n, alternative, statistic, pvalue):
        self.k, self.n, self.alternative = k, n, alternative
        self.statistic = self.proportion_estimate = statistic
        self.pvalue = pvalue

    def __repr__(self):
        return (f"BinomTestResult(k={self.k}, n={self.n}, alternative={self.alternative!r}, "
                f"statistic={self.statistic}, pvalue={self.pvalue})")

    def proportion_ci(self, confidence_level=0.95, method="exact"):
        """The confidence interval of the proportion: Clopper and Pearson's (``"exact"``), Wilson's (``"wilson"``) or
        Wilson's with a correction for continuity (``"wilsoncc"``).
        """
        from ._means import ConfidenceInterval

        if method not in ("exact", "wilson", "wilsoncc"):
            raise ValueError(f"method ('{method}') must be one of 'exact', 'wilson' or 'wilsoncc'.")
        if not 0 <= confidence_level <= 1:
            raise ValueError(f"confidence_level ({confidence_level}) must be in the interval [0, 1].")
        k, n = _nm.broadcast_arrays(_nm.asarray(self.k, dtype=_nm.float64), _nm.asarray(self.n, dtype=_nm.float64))
        wilson = None if method == "exact" else method == "wilsoncc"
        low, high = _rs.proportion_interval(k.reshape(-1).tolist(), n.reshape(-1).tolist(), confidence_level,
                                            code(self.alternative), wilson)
        dtype = _nm.asarray(self.pvalue).dtype
        low, high = (_axis.scalar(_nm.asarray(v, dtype=dtype).reshape(k.shape)) for v in (low, high))
        return ConfidenceInterval(low, high)


def binomtest(k, n, p=0.5, alternative="two-sided"):
    """The exact test that ``k`` successes in ``n`` trials come from the probability ``p``."""
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError(f"alternative ('{alternative}') not recognized; \nmust be 'two-sided', 'less' or 'greater'")
    values = [_nm.asarray(v) for v in (k, n, p)]
    dtype = _axis.floating(*values)
    k, n, p = (v.astype(_nm.float64) for v in _nm.broadcast_arrays(*values))
    pvalue = _rs.binomial_test(k.reshape(-1).tolist(), n.reshape(-1).tolist(), p.reshape(-1).tolist(),
                               code(alternative))
    pvalue = _nm.asarray(pvalue, dtype=_nm.float64).reshape(k.shape)
    valid = ~_nm.isnan(pvalue)
    k, n = _nm.where(valid, k, _nm.nan), _nm.where(valid, n, _nm.nan)
    with _nm.errstate(invalid="ignore", divide="ignore"):
        statistic = _nm.where(valid, k / n, _nm.nan)
    statistic, pvalue = (_axis.scalar(v.astype(dtype)) for v in (statistic, pvalue))
    if k.ndim == 0:
        k, n = (int(k), int(n)) if valid else (k[()], n[()])
    return BinomTestResult(k, n, alternative, statistic, pvalue)


def poisson_means_test(k1, n1, k2, n2, *, diff=0, alternative="two-sided"):
    """The E-test of Krishnamoorthy and Thomson that the rates ``k1 / n1`` and ``k2 / n2`` of two Poisson processes
    differ by ``diff``.
    """
    if k1 != int(k1) or k2 != int(k2):
        raise TypeError("`k1` and `k2` must be integers.")
    if k1 < 0 or k2 < 0:
        raise ValueError("`k1` and `k2` must be greater than or equal to 0.")
    if n1 <= 0 or n2 <= 0:
        raise ValueError("`n1` and `n2` must be greater than 0.")
    if diff < 0:
        raise ValueError("diff must be greater than or equal to 0.")
    alternative = alternative.lower()
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("Alternative must be one of '{'two-sided', 'less', 'greater'}'.")
    found = _rs.poisson_means_test((float(k1), float(n1)), (float(k2), float(n2)), float(diff), code(alternative))
    if found is None:
        raise MemoryError("the rates are too large to sum over")
    return SignificanceResult(_nm.float64(found[0]), _nm.float64(found[1]))
