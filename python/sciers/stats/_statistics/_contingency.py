"""The rest of ``scipy.stats.contingency``: tables, their margins and measures of association."""

import math
import operator
from dataclasses import dataclass
from typing import Any

import numers as _nm

from ... import special
from ...optimize import brentq
from ...sparse import coo_array
from .._distributions import nchypergeom_fisher
from ._categorical import chi2_contingency
from ._result import ConfidenceInterval, bunch

__all__ = ["association", "crosstab", "expected_freq", "margins", "odds_ratio", "relative_risk"]

CrosstabResult = bunch("CrosstabResult", "elements count")


def margins(a):
    """The sums of ``a`` over all but one of its axes, for every axis, with the other axes of length 1."""
    a = _nm.asarray(a)
    return [a.sum(axis=tuple(j for j in range(a.ndim) if j != k), keepdims=True) if a.ndim > 1 else a.copy()
            for k in range(a.ndim)]


def expected_freq(observed):
    """The frequencies that the margins of ``observed`` give if its axes are independent."""
    observed = _nm.asarray(observed, dtype=_nm.float64)
    sums = margins(observed)
    out = sums[0]
    for s in sums[1:]:
        out = out * s
    return out / observed.sum() ** (observed.ndim - 1)


def crosstab(*args, levels=None, sparse=False):
    """How often each combination of values occurs in the sequences ``args``: the values of each, and the table of
    counts. ``levels`` gives the values to count of each sequence, or ``None`` for those that occur.
    """
    if not args:
        raise TypeError("At least one input sequence is required.")
    n = len(args[0])
    if any(len(a) != n for a in args[1:]):
        raise ValueError("All input sequences must have the same length.")
    if levels is not None and len(levels) != len(args):
        raise ValueError("len(levels) must equal the number of input sequences")
    found, indices, kept = [], [], _nm.ones(n, dtype=bool)
    for given, arg in zip(levels or [None] * len(args), args, strict=True):
        if given is None:
            values, index = _nm.unique(arg, return_inverse=True)
        else:
            equal = _nm.asarray(arg) == _nm.asarray(given).reshape((-1, 1))
            kept = kept & _nm.any(equal, axis=0)
            level, place = _nm.nonzero(equal)
            index = _nm.zeros(n, dtype=_nm.int64)
            index[place] = level
            values = given
        found.append(values)
        indices.append(index.reshape(-1))
    indices = tuple(i[kept] for i in indices)
    if sparse:
        count = coo_array((_nm.ones(len(indices[0]), dtype=_nm.int64), indices))
        count.sum_duplicates()
    else:
        shape = tuple(len(u) for u in found)
        size = math.prod(shape)
        flat = _nm.ravel_multi_index(indices, shape) if len(indices[0]) else indices[0]
        count = _nm.bincount(flat, minlength=size).astype(_nm.int64).reshape(shape)
    return CrosstabResult(tuple(found), count)


def association(observed, method="cramer", correction=False, lambda_=None):
    """The association of the two variables of a table of counts, from 0 to 1: Cramér's ``"cramer"``, Tschuprow's
    ``"tschuprow"`` or Pearson's contingency coefficient ``"pearson"``.
    """
    try:
        table = _nm.asarray(observed)
    except TypeError:  # objects, which numers does not hold
        table = None
    if table is None or table.dtype.kind not in "iu":
        raise ValueError("`observed` must be an integer array.")
    if table.ndim != 2:
        raise ValueError("method only accepts 2d arrays")
    phi2 = chi2_contingency(table, correction=correction, lambda_=lambda_).statistic / table.sum()
    rows, columns = table.shape
    if method == "cramer":
        value = phi2 / min(columns - 1, rows - 1)
    elif method == "tschuprow":
        value = phi2 / math.sqrt((rows - 1) * (columns - 1))
    elif method == "pearson":
        value = phi2 / (1 + phi2)
    else:
        raise ValueError("Invalid argument value: 'method' argument must be 'cramer', 'tschuprow', or 'pearson'")
    return math.sqrt(value)


def _solve(f):
    """The positive root of the increasing function ``f``."""
    value = f(1.0)
    if value == 0:
        return 1.0
    factor = 0.5 if value > 0 else 2.0
    x = factor
    # At most as many steps as there are binary exponents.
    for _ in range(1100):
        if not f(x) * value > 0:
            break
        x *= factor
    return brentq(f, min(x, x / factor), max(x, x / factor), xtol=1e-13)


def _interval(table, kind, level, alternative):
    """The bounds of the odds ratio of a table whose margins are all positive."""
    if kind == "sample":
        with _nm.errstate(divide="ignore", invalid="ignore"):
            log_ratio = _nm.log(_nm.float64(_sample_ratio(table)))
            error = _nm.sqrt((1 / table.astype(_nm.float64)).sum())
            z = special.ndtri(level if alternative != "two-sided" else 0.5 * level + 0.5)
            low = -_nm.inf if alternative == "less" else log_ratio - z * error
            high = _nm.inf if alternative == "greater" else log_ratio + z * error
            return _nm.exp(low), _nm.exp(high)
    x, total, row, column = _parameters(table)
    alpha = 0.5 * (1 - level) if alternative == "two-sided" else 1 - level
    low, high = 0.0, _nm.inf
    if alternative != "less" and _sample_ratio(table) != 0:
        low = _solve(lambda nc: nchypergeom_fisher.sf(x - 1, total, row, column, nc) - alpha)
    if alternative != "greater" and _sample_ratio(table) != _nm.inf:
        high = _solve(lambda nc: alpha - nchypergeom_fisher.cdf(x, total, row, column, nc))
    return low, high


def _sample_ratio(table):
    (a, b), (c, d) = table.tolist()
    if c > 0 and b > 0:
        return a * d / (c * b)
    return _nm.nan if a == 0 or d == 0 else _nm.inf


def _parameters(table):
    """The count of the first cell, and the parameters of its distribution when the margins are given."""
    (a, b), (c, d) = table.tolist()
    return a, a + b + c + d, a + b, a + c


@dataclass
class OddsRatioResult:
    """What :func:`odds_ratio` returns."""

    _table: Any
    _kind: str
    statistic: Any

    def __repr__(self):
        return f"OddsRatioResult(statistic={self.statistic})"

    def confidence_interval(self, confidence_level=0.95, alternative="two-sided"):
        """The interval of the odds ratio."""
        if alternative not in ("two-sided", "less", "greater"):
            raise ValueError("`alternative` must be 'two-sided', 'less' or 'greater'.")
        if confidence_level < 0 or confidence_level > 1:
            raise ValueError("confidence_level must be between 0 and 1")
        table = self._table
        if (table.sum(axis=0) == 0).any() or (table.sum(axis=1) == 0).any():
            return ConfidenceInterval(0, _nm.inf)
        return ConfidenceInterval(*_interval(table, self._kind, confidence_level, alternative))


def odds_ratio(table, *, kind="conditional"):
    """The odds ratio of a 2 by 2 table of counts: ``"conditional"`` on its margins, by maximum likelihood, or that of
    the ``"sample"``.
    """
    if kind not in ("conditional", "sample"):
        raise ValueError("`kind` must be 'conditional' or 'sample'.")
    c = _nm.asarray(table)
    if c.shape != (2, 2):
        raise ValueError(f"Invalid shape {c.shape}. The input `table` must be of shape (2, 2).")
    if c.dtype.kind not in "iu":
        raise ValueError(f"`table` must be an array of integers, but got type {c.dtype}")
    c = c.astype(_nm.int64)
    if _nm.any(c < 0):
        raise ValueError("All values in `table` must be nonnegative.")
    if (c.sum(axis=0) == 0).any() or (c.sum(axis=1) == 0).any():
        return OddsRatioResult(c, kind, _nm.nan)
    if kind == "sample":
        return OddsRatioResult(c, kind, _sample_ratio(c))
    x, total, row, column = _parameters(c)
    low, high = max(0, column - (total - row)), min(row, column)
    if x == low:
        ratio = 0
    elif x == high:
        ratio = _nm.inf
    else:
        ratio = _solve(lambda nc: nchypergeom_fisher.mean(total, row, column, nc) - x)
    return OddsRatioResult(c, kind, ratio)


@dataclass
class RelativeRiskResult:
    """What :func:`relative_risk` returns."""

    relative_risk: float
    exposed_cases: int
    exposed_total: int
    control_cases: int
    control_total: int

    def confidence_interval(self, confidence_level=0.95):
        """The interval of Katz, from the normal distribution of the logarithm."""
        if not 0 <= confidence_level <= 1:
            raise ValueError("confidence_level must be in the interval [0, 1].")
        if self.exposed_cases == 0 and self.control_cases == 0:
            return ConfidenceInterval(_nm.nan, _nm.nan)
        if self.exposed_cases == 0:
            return ConfidenceInterval(0.0, _nm.nan)
        if self.control_cases == 0:
            return ConfidenceInterval(_nm.nan, _nm.inf)
        z = special.ndtri(1 - (1 - confidence_level) / 2)
        delta = z * _nm.sqrt(1 / self.exposed_cases - 1 / self.exposed_total
                             + 1 / self.control_cases - 1 / self.control_total)
        return ConfidenceInterval(self.relative_risk * _nm.exp(-delta), self.relative_risk * _nm.exp(delta))


def _count(n, bound, name):
    message = f"{name} must be an integer not less than {bound}, but got {n!r}"
    try:
        n = operator.index(n)
    except TypeError:
        raise TypeError(message) from None
    if n < bound:
        raise ValueError(message)
    return n


def relative_risk(exposed_cases, exposed_total, control_cases, control_total):
    """The risk of the exposed group over that of the control group."""
    exposed_cases = _count(exposed_cases, 0, "exposed_cases")
    exposed_total = _count(exposed_total, 1, "exposed_total")
    control_cases = _count(control_cases, 0, "control_cases")
    control_total = _count(control_total, 1, "control_total")
    if exposed_cases > exposed_total:
        raise ValueError("exposed_cases must not exceed exposed_total.")
    if control_cases > control_total:
        raise ValueError("control_cases must not exceed control_total.")
    if control_cases == 0:
        risk = _nm.nan if exposed_cases == 0 else _nm.inf
    else:
        risk = (exposed_cases / exposed_total) / (control_cases / control_total)
    return RelativeRiskResult(risk, exposed_cases, exposed_total, control_cases, control_total)
