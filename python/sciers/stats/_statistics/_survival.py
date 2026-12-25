"""Censored data, their empirical distribution and the log-rank test."""

import warnings
from dataclasses import dataclass
from typing import Any

import numers as _nm

from ... import special
from ..._sciers import _stats_statistics as _rs
from ._result import ConfidenceInterval, code

__all__ = ["CensoredData", "ecdf", "logrank"]


def _one_dimension(a, name, allow_inf=False):
    a = _nm.asarray(a, dtype=_nm.float64)
    if a.ndim != 1:
        raise ValueError(f"`{name}` must be a one-dimensional sequence.")
    if _nm.isnan(a).any():
        raise ValueError(f"`{name}` must not contain nan.")
    if not allow_inf and _nm.isinf(a).any():
        raise ValueError(f"`{name}` must contain only finite values.")
    return a


def _split_interval(interval):
    """The rows ``(low, high)`` of ``interval`` as uncensored, left, right and interval censored values."""
    interval = _nm.asarray(interval, dtype=_nm.float64)
    if interval.shape == (0,):
        interval = interval.reshape((0, 2))
    if interval.ndim != 2 or interval.shape[-1] != 2:
        raise ValueError("`interval` must be a two-dimensional array with shape (m, 2), where m is the number of "
                         f"interval-censored values, but got shape {interval.shape}")
    if _nm.isnan(interval).any():
        raise ValueError("`interval` must not contain nan.")
    low, high = interval[:, 0], interval[:, 1]
    if (_nm.isinf(low) & _nm.isinf(high)).any():
        raise ValueError("In each row in `interval`, both values must not be infinite.")
    if (low > high).any():
        raise ValueError("In each row of `interval`, the left value must not exceed the right value.")
    exact, left, right = low == high, _nm.isinf(low), _nm.isinf(high)
    between = _nm.isfinite(low) & _nm.isfinite(high) & ~exact
    return low[exact], high[left], low[right], interval[between]


def _with_flags(x, censored):
    x = _nm.asarray(x)
    if x.ndim != 1:
        raise ValueError("`x` must be one-dimensional.")
    censored = _nm.asarray(censored)
    if censored.ndim != 1:
        raise ValueError("`censored` must be one-dimensional.")
    if (~_nm.isfinite(x)).any():
        raise ValueError("`x` must not contain nan or inf.")
    if censored.size != x.size:
        raise ValueError("`x` and `censored` must have the same length.")
    return x, censored.astype(bool)


class CensoredData:
    """Values of which some are only known to be below (``left``), above (``right``) or within (``interval``) bounds."""

    def __init__(self, uncensored=None, *, left=None, right=None, interval=None):
        uncensored = _one_dimension([] if uncensored is None else uncensored, "uncensored")
        left = _one_dimension([] if left is None else left, "left")
        right = _one_dimension([] if right is None else right, "right")
        exact, below, above, between = _split_interval(_nm.empty((0, 2)) if interval is None else interval)
        self._uncensored = _nm.concatenate((uncensored, exact))
        self._left = _nm.concatenate((left, below))
        self._right = _nm.concatenate((right, above))
        self._interval = between

    def __repr__(self):
        parts = (" ".join(repr(a).split()) for a in (self._uncensored, self._left, self._right, self._interval))
        return "CensoredData(uncensored={}, left={}, right={}, interval={})".format(*parts)

    def __str__(self):
        counts = [(len(self._left), "left"), (len(self._right), "right"), (len(self._interval), "interval")]
        parts = [f"{len(self._uncensored)} not censored"]
        parts += [f"{n} {kind}-censored" for n, kind in counts if n > 0]
        return f"CensoredData({len(self)} values: " + ", ".join(parts) + ")"

    def __sub__(self, other):
        return CensoredData(self._uncensored - other, left=self._left - other, right=self._right - other,
                            interval=self._interval - other)

    def __truediv__(self, other):
        return CensoredData(self._uncensored / other, left=self._left / other, right=self._right / other,
                            interval=self._interval / other)

    def __len__(self):
        return len(self._uncensored) + self.num_censored()

    def num_censored(self):
        return len(self._left) + len(self._right) + len(self._interval)

    @classmethod
    def right_censored(cls, x, censored):
        """``x``, where ``censored`` says which values are only lower bounds."""
        x, censored = _with_flags(x, censored)
        return cls(x[~censored], right=x[censored])

    @classmethod
    def left_censored(cls, x, censored):
        """``x``, where ``censored`` says which values are only upper bounds."""
        x, censored = _with_flags(x, censored)
        return cls(x[~censored], left=x[censored])

    @classmethod
    def interval_censored(cls, low, high):
        """Values between ``low`` and ``high``, which may be equal or infinite."""
        low, high = _one_dimension(low, "low", allow_inf=True), _one_dimension(high, "high", allow_inf=True)
        if len(low) != len(high):
            raise ValueError("`low` and `high` must have the same length.")
        exact, left, right, between = _split_interval(_nm.stack((low, high), axis=1))
        return cls(exact, left=left, right=right, interval=between)


class EmpiricalDistributionFunction:
    """A step function: ``probabilities`` from each of the ``quantiles`` on."""

    def __init__(self, quantiles, probabilities, at_risk, events, kind):
        self.quantiles, self.probabilities = quantiles, probabilities
        self._n, self._d, self._kind = at_risk, events, kind
        self._sf = probabilities if kind == "sf" else 1 - probabilities

    def evaluate(self, x):
        """The function at ``x``."""
        x = _nm.asarray(x, dtype=_nm.float64)
        first = 1.0 if self._kind == "sf" else 0.0
        values = _nm.concatenate((_nm.asarray([first]), self.probabilities))
        found = values[_nm.searchsorted(self.quantiles, x, side="right")]
        return _nm.where(_nm.isnan(x), _nm.nan, found)

    def plot(self, ax=None, **matplotlib_kwargs):
        """Draws the steps with matplotlib."""
        try:
            import matplotlib.pyplot as plt
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("matplotlib must be installed to use method `plot`.") from e
        ax = plt.gca() if ax is None else ax
        beyond = _nm.ptp(self.quantiles) * 0.05
        q = [self.quantiles[0] - beyond, *self.quantiles.tolist(), self.quantiles[-1] + beyond]
        return ax.step(q, self.evaluate(q), **{"where": "post", **matplotlib_kwargs})

    def confidence_interval(self, confidence_level=0.95, *, method="linear"):
        """The functions below and above, by Greenwood's formula (``"linear"``) or its ``"log-log"`` form."""
        if self._n is None:
            raise NotImplementedError("Confidence interval bounds do not implement a `confidence_interval` method.")
        if method.lower() not in ("linear", "log-log"):
            raise ValueError("`method` must be one of {'linear', 'log-log'}.")
        level = _nm.asarray(confidence_level)[()]
        if level.shape or not 0 <= level <= 1:
            raise ValueError("`confidence_level` must be a scalar between 0 and 1.")
        sf, n, d = self._sf, self._n, self._d
        z = special.ndtri(0.5 + level / 2)
        with _nm.errstate(divide="ignore", invalid="ignore"):
            terms = _nm.cumsum(d / (n * (n - d)))
            if method.lower() == "linear":
                reach = z * _nm.sqrt(sf**2 * terms)
                low, high = self.probabilities - reach, self.probabilities + reach
            else:
                reach = z * _nm.sqrt(1 / _nm.log(sf) ** 2 * terms)
                point = _nm.log(-_nm.log(sf))
                low, high = _nm.exp(-_nm.exp(point + reach)), _nm.exp(-_nm.exp(point - reach))
                if self._kind == "cdf":
                    low, high = 1 - high, 1 - low
        if _nm.any(_nm.isnan(low) | _nm.isnan(high)):
            warnings.warn("The confidence interval is undefined at some observations. This is a feature of the "
                          "mathematical formula used, not an error in its implementation.", RuntimeWarning,
                          stacklevel=2)
        return ConfidenceInterval(*(
            EmpiricalDistributionFunction(self.quantiles, _nm.clip(v, 0, 1), None, None, self._kind)
            for v in (low, high)))


@dataclass
class ECDFResult:
    """The empirical cumulative distribution and survival functions of :func:`ecdf`."""

    cdf: Any
    sf: Any


def _censored(sample, name="sample"):
    if isinstance(sample, CensoredData):
        return sample
    try:
        return CensoredData(sample)
    except ValueError as e:
        raise type(e)(str(e).replace("uncensored", name)) from e


def _events_and_censored(sample):
    if len(sample._left) or len(sample._interval):
        raise NotImplementedError("Currently, only uncensored and right-censored data is supported.")
    return sample._uncensored.tolist(), sample._right.tolist()


def ecdf(sample):
    """The empirical distribution of ``sample``, an array or a :class:`CensoredData` censored on the right."""
    sample = _censored(sample)
    if len(sample._left) and not len(sample._right) and not len(sample._uncensored) and not len(sample._interval):
        raise NotImplementedError("Currently, only uncensored and right-censored data is supported.")
    times, cdf, sf, at_risk, events = _rs.survival(*_events_and_censored(sample))
    times, cdf, sf = (_nm.asarray(v, dtype=_nm.float64) for v in (times, cdf, sf))
    at_risk, events = (_nm.asarray(v, dtype=_nm.int64) for v in (at_risk, events))
    return ECDFResult(EmpiricalDistributionFunction(times, cdf, at_risk, events, "cdf"),
                      EmpiricalDistributionFunction(times, sf, at_risk, events, "sf"))


@dataclass
class LogRankResult:
    """What :func:`logrank` returns."""

    statistic: Any
    pvalue: Any


def logrank(x, y, alternative="two-sided"):
    """The log-rank test that the times ``x`` and ``y``, arrays or :class:`CensoredData` censored on the right, have the
    same distribution.
    """
    x, y = _censored(x, "x"), _censored(y, "y")
    z = _rs.logrank(*_events_and_censored(x), *_events_and_censored(y))
    number = code(alternative)
    if number == 0:
        p = 2 * special.ndtr(-abs(z))
    else:
        p = special.ndtr(z if number == 1 else -z)
    return LogRankResult(_nm.float64(z), _nm.float64(p))
