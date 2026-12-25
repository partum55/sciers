"""Bootstrap, permutation and Monte Carlo tests, and the tests of ``scipy.stats`` that take them as ``method``."""

import warnings

import numers as nm
import numpy as np
import pytest
from sciers import stats as O
from scipy import stats as S

X = np.random.default_rng(1).normal(size=12)
Y = np.random.default_rng(2).normal(0.4, 2.0, size=15)
Z = np.random.default_rng(3).normal(size=12)


def close(ours, theirs, rtol=1e-10, atol=1e-12):
    ours = np.asarray(ours.tolist() if hasattr(ours, "tolist") else ours)
    np.testing.assert_allclose(ours, np.asarray(theirs), rtol=rtol, atol=atol)


def pair(x):
    return nm.asarray(x), x


def mean_gap(x, y, axis):
    return x.mean(axis=axis) - y.mean(axis=axis)


@pytest.mark.parametrize("arguments", [
    {}, {"method": "percentile"}, {"method": "basic", "alternative": "less"}, {"batch": 7},
    {"alternative": "greater", "confidence_level": 0.8},
])
def test_bootstrap(arguments):
    found = [m.bootstrap((x, y), mean_gap, n_resamples=300, rng=m_rng, **arguments)
             for m, x, y, m_rng in [(O, nm.asarray(X), nm.asarray(Y), 7), (S, X, Y, 7)]]
    ours, theirs = found
    close(ours.confidence_interval.low, theirs.confidence_interval.low)
    close(ours.confidence_interval.high, theirs.confidence_interval.high)
    close(ours.standard_error, theirs.standard_error)
    close(ours.bootstrap_distribution, theirs.bootstrap_distribution)


def test_bootstrap_paired_and_more():
    ours = O.bootstrap((nm.asarray(X), nm.asarray(Z)), mean_gap, paired=True, n_resamples=200, rng=3)
    theirs = S.bootstrap((X, Z), mean_gap, paired=True, n_resamples=200, rng=3)
    close(ours.confidence_interval.low, theirs.confidence_interval.low)
    again = O.bootstrap((nm.asarray(X), nm.asarray(Z)), mean_gap, paired=True, n_resamples=50, rng=4,
                        bootstrap_result=ours)
    more = S.bootstrap((X, Z), mean_gap, paired=True, n_resamples=50, rng=4, bootstrap_result=theirs)
    close(again.confidence_interval.high, more.confidence_interval.high)
    # A statistic that takes no axis.
    ours = O.bootstrap((nm.asarray(X),), lambda x: nm.median(x), n_resamples=100, random_state=5, method="basic")
    theirs = S.bootstrap((X,), lambda x: np.median(x), n_resamples=100, random_state=5, method="basic")
    close(ours.confidence_interval.low, theirs.confidence_interval.low)


@pytest.mark.parametrize("kind", ["independent", "samples", "pairings"])
@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_permutation(kind, alternative):
    y = Y[:12] if kind != "independent" else Y
    arguments = {"permutation_type": kind, "alternative": alternative, "n_resamples": 200}
    ours = O.permutation_test((nm.asarray(X), nm.asarray(y)), mean_gap, rng=8, **arguments)
    theirs = S.permutation_test((X, y), mean_gap, rng=8, **arguments)
    close(ours.statistic, theirs.statistic)
    close(ours.pvalue, theirs.pvalue)
    close(ours.null_distribution, theirs.null_distribution)


@pytest.mark.parametrize("kind", ["independent", "samples", "pairings"])
def test_permutation_exact(kind):
    x, y = X[:4], Y[:4]
    ours = O.permutation_test((nm.asarray(x), nm.asarray(y)), mean_gap, permutation_type=kind, n_resamples=np.inf)
    theirs = S.permutation_test((x, y), mean_gap, permutation_type=kind, n_resamples=np.inf)
    close(ours.pvalue, theirs.pvalue)
    close(ours.null_distribution, theirs.null_distribution)


def test_monte_carlo():
    draws = [np.random.default_rng(9), np.random.default_rng(9)]
    theirs = S.monte_carlo_test(X, draws[1].standard_normal, np.mean, n_resamples=300, batch=64, vectorized=True)
    mine = nm.random.default_rng(9)
    ours = O.monte_carlo_test(nm.asarray(X), mine.standard_normal, nm.mean, n_resamples=300, batch=64,
                              vectorized=True)
    close(ours.pvalue, theirs.pvalue)
    close(ours.null_distribution, theirs.null_distribution)


def test_power():
    def make(m, rng):
        return m.power(m.ttest_ind, (lambda size: rng.normal(size=size), lambda size: rng.normal(1.0, size=size)),
                       (10, 12), significance=m_significance, n_resamples=200)

    m_significance = 0.05
    close(make(O, nm.random.default_rng(1)).power, make(S, np.random.default_rng(1)).power)


@pytest.mark.parametrize("name,extra", [
    ("mannwhitneyu", {}), ("mannwhitneyu", {"alternative": "less"}),
    ("wilcoxon", {}), ("wilcoxon", {"alternative": "greater", "zero_method": "pratt"}),
    ("ansari", {}), ("ansari", {"alternative": "less"}),
    ("ttest_ind", {}), ("ttest_ind", {"equal_var": False, "trim": 0.1}),
    ("pearsonr", {}), ("pearsonr", {"alternative": "greater"}),
    ("spearmanrho", {}), ("chatterjeexi", {}),
])
def test_permutation_method(name, extra):
    y = Y if name in ("mannwhitneyu", "ansari", "ttest_ind") else Y[:12]
    ours = getattr(O, name)(nm.asarray(X), nm.asarray(y), method=O.PermutationMethod(n_resamples=400, rng=2), **extra)
    theirs = getattr(S, name)(X, y, method=S.PermutationMethod(n_resamples=400, rng=2), **extra)
    close(ours.statistic, theirs.statistic)
    close(ours.pvalue, theirs.pvalue)


@pytest.mark.parametrize("name", ["ttest_ind", "pearsonr", "spearmanrho"])
def test_monte_carlo_method(name):
    y = Y[:12]
    ours = getattr(O, name)(nm.asarray(X), nm.asarray(y), method=O.MonteCarloMethod(n_resamples=400, rng=2))
    theirs = getattr(S, name)(X, y, method=S.MonteCarloMethod(n_resamples=400, rng=2))
    close(ours.statistic, theirs.statistic)
    close(ours.pvalue, theirs.pvalue)


def test_bootstrap_interval_of_pearsonr():
    ours = O.pearsonr(nm.asarray(X), nm.asarray(Z)).confidence_interval(0.9, O.BootstrapMethod(n_resamples=300, rng=1))
    theirs = S.pearsonr(X, Z).confidence_interval(0.9, S.BootstrapMethod(n_resamples=300, rng=1))
    close(ours.low, theirs.low)
    close(ours.high, theirs.high)


def test_anderson_ksamp():
    samples = [X, Y, Z]
    method = {"n_resamples": 200, "rng": 6}
    ours = O.anderson_ksamp([nm.asarray(v) for v in samples], variant="midrank", method=O.PermutationMethod(**method))
    theirs = S.anderson_ksamp(samples, variant="midrank", method=S.PermutationMethod(**method))
    close(ours.statistic, theirs.statistic)
    close(ours.pvalue, theirs.pvalue)


def test_tables():
    table = np.array([[5, 9, 2], [7, 3, 8]])
    method = {"n_resamples": 400, "rng": 5}
    for name, arguments in [("chi2_contingency", {"correction": False}), ("fisher_exact", {})]:
        ours = getattr(O, name)(nm.asarray(table), method=O.PermutationMethod(**method), **arguments)
        theirs = getattr(S, name)(table, method=S.PermutationMethod(**method), **arguments)
        close(ours.statistic, theirs.statistic)
        close(ours.pvalue, theirs.pvalue)
        # The tables of the Monte Carlo test are drawn differently from SciPy's: the p-values agree within their errors.
        ours = getattr(O, name)(nm.asarray(table), method=O.MonteCarloMethod(rng=5), **arguments)
        theirs = getattr(S, name)(table, method=S.MonteCarloMethod(rng=5), **arguments)
        close(ours.statistic, theirs.statistic)
        error = 4 * np.sqrt(theirs.pvalue * (1 - theirs.pvalue) / 9999)
        close(ours.pvalue, theirs.pvalue, rtol=0, atol=2 * error)
    assert O.fisher_exact(nm.asarray(table)).pvalue < 0.1


def test_bws():
    ours = O.bws_test(nm.asarray(X), nm.asarray(Y), method=O.PermutationMethod(n_resamples=300, rng=1))
    theirs = S.bws_test(X, Y, method=S.PermutationMethod(n_resamples=300, rng=1))
    close(ours.statistic, theirs.statistic)
    close(ours.pvalue, theirs.pvalue)


def test_sobol_indices():
    def ishigami(x, m):
        return m.sin(x[0]) + 7 * m.sin(x[1]) ** 2 + 0.1 * x[2] ** 4 * m.sin(x[0])

    ours = O.sobol_indices(func=lambda x: ishigami(x, nm), n=256, dists=[O.uniform(-np.pi, 2 * np.pi)] * 3, rng=1)
    theirs = S.sobol_indices(func=lambda x: ishigami(x, np), n=256, dists=[S.uniform(-np.pi, 2 * np.pi)] * 3, rng=1)
    close(ours.first_order, theirs.first_order)
    close(ours.total_order, theirs.total_order)
    ours = ours.bootstrap(n_resamples=100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = theirs.bootstrap(n_resamples=100)
    # The resamples of the bootstrap come from the global generators, which differ.
    close(ours.first_order.standard_error, theirs.first_order.standard_error, rtol=0.5, atol=0.05)


def test_methods_without_a_generator():
    """A ``MonteCarloMethod`` of its own draws normal samples; an empty sample gives NaN, as without a method."""
    x = nm.arange(8.0)
    method = O.MonteCarloMethod(99)
    assert 0 <= O.ttest_ind(x, x + 3, method=method).pvalue < 0.5
    assert O.pearsonr(x, 2 * x + 1, method=method).pvalue < 0.5
    with pytest.warns(RuntimeWarning, match="too small"):
        assert nm.isnan(O.wilcoxon(nm.asarray([]), method=O.PermutationMethod(20)).pvalue)


def test_paired_samples_along_an_axis():
    x = np.arange(12.0).reshape((2, 6))
    for name in ("pearsonr", "chatterjeexi"):
        ours = getattr(O, name)(nm.asarray(x.tolist()), nm.asarray(x.tolist()), method=O.PermutationMethod(99, rng=1))
        theirs = getattr(S, name)(x, x, method=S.PermutationMethod(99, rng=1))
        np.testing.assert_allclose(np.asarray(ours.pvalue.tolist()), theirs.pvalue)


def test_wilcoxon_of_many_positive_differences():
    """The exact distribution of 2999 differences, whose p-value is below the smallest double."""
    found = O.wilcoxon(nm.arange(1.0, 3000.0), method="exact")
    assert str(float(found.statistic)) == "0.0"
    assert found.pvalue == 0
