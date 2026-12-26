"""``fit``, ``goodness_of_fit`` and ``multiscale_graphcorr`` against SciPy."""

import warnings

import numers as nm
import numpy as np
import pytest
from sciers import stats as O
from scipy import stats as S

X = np.random.default_rng(1).normal(3.0, 2.0, size=80)
K = np.random.default_rng(2).poisson(4.0, size=80)


def close(ours, theirs, rtol=1e-8, atol=1e-10):
    ours = np.asarray(ours.tolist() if hasattr(ours, "tolist") else ours)
    np.testing.assert_allclose(ours, np.asarray(theirs), rtol=rtol, atol=atol)


@pytest.mark.parametrize("statistic", ["ad", "ks", "cvm", "filliben"])
def test_goodness_of_fit(statistic):
    ours = O.goodness_of_fit(O.norm, nm.asarray(X), statistic=statistic, n_mc_samples=200, rng=3)
    theirs = S.goodness_of_fit(S.norm, X, statistic=statistic, n_mc_samples=200, rng=3)
    close(ours.statistic, theirs.statistic)
    close(ours.pvalue, theirs.pvalue)
    close(ours.null_distribution, theirs.null_distribution)
    close(ours.fit_result.params, theirs.fit_result.params)


def test_goodness_of_fit_of_other_families():
    data = np.random.default_rng(4).exponential(2.0, size=30)
    arguments = {"known_params": {"loc": 0}, "n_mc_samples": 40, "rng": 1}
    ours = O.goodness_of_fit(O.expon, nm.asarray(data), **arguments)
    theirs = S.goodness_of_fit(S.expon, data, **arguments)
    close(ours.statistic, theirs.statistic)
    close(ours.pvalue, theirs.pvalue)
    # anderson's p-value by simulation
    method = {"n_resamples": 100, "rng": 2}
    ours = O.anderson(nm.asarray(X), method=O.MonteCarloMethod(**method))
    theirs = S.anderson(X, method=S.MonteCarloMethod(**method))
    close(ours.pvalue, theirs.pvalue)


@pytest.mark.parametrize("method", ["mle", "mse"])
def test_fit(method):
    bounds = {"loc": (0, 6), "scale": (0.5, 5)}
    ours = O.fit(O.norm, nm.asarray(X), bounds, method=method)
    theirs = S.fit(S.norm, X, bounds, method=method)
    assert ours.success and theirs.success
    close(ours.params, theirs.params, rtol=1e-4)
    # the search of both is not seeded, and ends within 1e-6 of the least
    close(ours.nllf(), theirs.nllf(), rtol=1e-5)


def test_anderson_weibull():
    data = np.random.default_rng(3).weibull(3.5, 60) + 1
    ours = O.anderson(nm.asarray(data), "weibull_min", method="interpolate")
    theirs = S.anderson(data, "weibull_min", method="interpolate")
    close(ours.statistic, theirs.statistic, rtol=1e-6)
    close(ours.pvalue, theirs.pvalue, rtol=1e-6)
    with pytest.warns(FutureWarning):
        ours, theirs = O.anderson(nm.asarray(data), "weibull_min"), S.anderson(data, "weibull_min")
    close(ours.critical_values, theirs.critical_values)
    close(ours.significance_level, theirs.significance_level)
    close(ours.fit_result.params, theirs.fit_result.params, rtol=1e-5)
    method = O.MonteCarloMethod(n_resamples=20, rng=1)
    assert 0 < O.anderson(nm.asarray(data), "weibull_min", method=method).pvalue <= 1
    with pytest.raises(ValueError, match="converged to a solution"):
        O.anderson(nm.asarray(np.random.default_rng(1).exponential(size=30)), "weibull_min", method="interpolate")


def test_fit_discrete_and_bounds():
    ours = O.fit(O.poisson, nm.asarray(K), [(0, 20)])
    theirs = S.fit(S.poisson, K, [(0, 20)])
    close(ours.params.mu, theirs.params.mu, rtol=1e-4)
    for data, bounds, words in [(X, {"scale": (2, 1)}, "no values"), (X, [(0, 1)] * 3, "may not contain more"),
                                (X.reshape(8, 10), None, "one-dimensional")]:
        with pytest.raises(ValueError, match=words):
            O.fit(O.norm, nm.asarray(data), bounds)


@pytest.mark.parametrize("shape", ["line", "circle", "two samples"])
def test_multiscale_graphcorr(shape):
    rng = np.random.default_rng(5)
    t = rng.uniform(-1, 1, 30)
    if shape == "line":
        x, y = t, t + 0.3 * rng.standard_normal(30)
    elif shape == "circle":
        x, y = np.cos(np.pi * t), np.sin(np.pi * t) + 0.1 * rng.standard_normal(30)
    else:
        x, y = rng.standard_normal((20, 2)), rng.standard_normal((25, 2)) + 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = O.multiscale_graphcorr(nm.asarray(x), nm.asarray(y), reps=100, random_state=6)
        theirs = S.multiscale_graphcorr(x, y, reps=100, random_state=6)
    close(ours.statistic, theirs.statistic)
    close(ours.pvalue, theirs.pvalue)
    close(ours.mgc_dict["mgc_map"], theirs.mgc_dict["mgc_map"])
    close(ours.mgc_dict["opt_scale"], theirs.mgc_dict["opt_scale"])
    close(ours.mgc_dict["null_dist"], theirs.mgc_dict["null_dist"])
