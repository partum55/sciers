"""Censored data, the empirical distribution, the log-rank test and probability plots against SciPy."""

import warnings

import numers as nm
import numpy as np
import pytest
from sciers import stats as O
from scipy import stats as S

T = np.round(np.random.default_rng(1).exponential(5, size=40), 1)
C = np.random.default_rng(2).random(40) < 0.3


def close(ours, theirs, rtol=1e-10, atol=1e-12):
    ours = np.asarray(ours.tolist() if hasattr(ours, "tolist") else ours)
    np.testing.assert_allclose(ours, np.asarray(theirs), rtol=rtol, atol=atol)


@pytest.mark.parametrize("censored", [False, True])
def test_ecdf(censored):
    if censored:
        ours = O.ecdf(O.CensoredData.right_censored(nm.asarray(T), nm.asarray(C)))
        theirs = S.ecdf(S.CensoredData.right_censored(T, C))
    else:
        ours, theirs = O.ecdf(nm.asarray(T)), S.ecdf(T)
    at = np.array([-1.0, 0.0, 2.5, T.max(), 1e9])
    for name in ["cdf", "sf"]:
        a, b = getattr(ours, name), getattr(theirs, name)
        close(a.quantiles, b.quantiles)
        close(a.probabilities, b.probabilities)
        close(a.evaluate(nm.asarray(at)), b.evaluate(at))
        assert nm.isnan(a.evaluate(nm.nan))  # SciPy gives the value of the last step
        for method in ["linear", "log-log"]:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                low, high = a.confidence_interval(0.9, method=method)
                lower, higher = b.confidence_interval(0.9, method=method)
            close(low.probabilities, lower.probabilities)
            close(high.probabilities, higher.probabilities)


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_logrank(alternative):
    x, y = (T[:18], C[:18]), (T[18:], C[18:])
    ours = O.logrank(*(O.CensoredData.right_censored(nm.asarray(t), nm.asarray(c)) for t, c in (x, y)),
                     alternative=alternative)
    theirs = S.logrank(*(S.CensoredData.right_censored(t, c) for t, c in (x, y)), alternative=alternative)
    close(ours.statistic, theirs.statistic)
    close(ours.pvalue, theirs.pvalue)
    close(O.logrank(nm.asarray(T[:9]), nm.asarray(T[9:])).pvalue, S.logrank(T[:9], T[9:]).pvalue)


def test_censored_data():
    low, high = [1, 2, -np.inf, 4], [1, 5, 3, np.inf]
    ours, theirs = O.CensoredData.interval_censored(low, high), S.CensoredData.interval_censored(low, high)
    assert str(ours) == str(theirs)
    assert len(ours) == len(theirs) and ours.num_censored() == theirs.num_censored()
    assert str((ours - 1) / 2) == str((theirs - 1) / 2)
    with pytest.raises(ValueError, match="one-dimensional"):
        O.ecdf(nm.zeros((2, 2)))


def test_probability_plots():
    x = np.random.default_rng(3).gamma(2.0, size=50)
    mine = nm.asarray(x)
    (a, b), line = O.probplot(mine)
    (c, d), theirs = S.probplot(x)
    close(a, c)
    close(b, d)
    close(line, theirs)
    close(O.probplot(mine, sparams=(3.0,), dist="t")[1], S.probplot(x, sparams=(3.0,), dist="t")[1])
    close(O.ppcc_max(mine), S.ppcc_max(x), rtol=1e-6)
    for name, arguments in [("ppcc_plot", (-1, 1)), ("boxcox_normplot", (-2, 2)), ("yeojohnson_normplot", (-2, 2))]:
        ours, expected = getattr(O, name)(mine, *arguments, N=15), getattr(S, name)(x, *arguments, N=15)
        close(ours[0], expected[0])
        close(ours[1], expected[1], rtol=1e-8)
