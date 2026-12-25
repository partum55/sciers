"""The tests of hypotheses and the measures of association of ``sciers.stats`` against ``scipy.stats``."""

import warnings

import numers as nm
import numpy as np
import pytest
import scipy.stats as S
from sciers import stats as O
from sciers.stats._statistics._axis import SmallSampleWarning
from scipy.stats import contingency

RNG = np.random.default_rng(29)
X = RNG.normal(size=(17, 4))
Y = RNG.normal(0.5, 1.5, size=(17, 4))
Z = RNG.normal(size=(12, 4))
POSITIVE = RNG.gamma(2.0, size=(17, 4))
TIES = RNG.integers(0, 5, (17, 4)).astype(float)
TIES2 = RNG.integers(1, 6, (17, 4)).astype(float)
HOLES = X.copy()
HOLES[RNG.random(X.shape) < 0.15] = np.nan
COUNTS = np.array([[10, 12, 7], [8, 20, 11]])


def into(value):
    return nm.asarray(value) if isinstance(value, np.ndarray) else value


def flat(value):
    """The arrays of a result, one after another, with the attributes that are not in its tuple."""
    if isinstance(value, (tuple, list)):
        out = [a for v in value for a in flat(v)]
    elif hasattr(value, "statistic"):
        out = flat((value.statistic, value.pvalue))
    else:
        out = [np.asarray(value.tolist() if hasattr(value, "tolist") else value, dtype=float)]
    for extra in ("df", "intercept_stderr", "statistic_location", "statistic_sign", "zstatistic"):
        if hasattr(value, extra):
            out += flat(getattr(value, extra))
    return out


def close(ours, theirs, **kwargs):
    mine, reference = flat(ours), flat(theirs)
    assert len(mine) == len(reference)
    for a, b in zip(mine, reference):
        assert a.shape == b.shape, (a.shape, b.shape)
        np.testing.assert_allclose(a, b, **kwargs)


def same(name, *args, rtol=1e-10, atol=1e-13, **kwargs):
    # SciPy counts the Ansari-Bradley distribution in single precision.
    if name == "ansari":
        rtol = 1e-7
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = getattr(S, name)(*args, **kwargs)
        ours = getattr(O, name)(*map(into, args), **{k: into(v) for k, v in kwargs.items()})
    mine, reference = flat(ours), flat(theirs)
    assert len(mine) == len(reference), name
    for a, b in zip(mine, reference):
        assert a.shape == b.shape, (name, a.shape, b.shape)
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=name)
    return ours, theirs


ALTERNATIVES = ["two-sided", "less", "greater"]

# Each along the first axis, the second, both together, and with NaNs omitted.
ONE = [("skewtest", {}), ("kurtosistest", {}), ("normaltest", {}), ("jarque_bera", {}), ("shapiro", {})]
TWO = [
    ("ttest_ind", {}), ("ttest_ind", {"equal_var": False}), ("ttest_ind", {"trim": 0.2}), ("ttest_rel", {}),
    ("f_oneway", {}), ("f_oneway", {"equal_var": False}), ("alexandergovern", {}), ("kruskal", {}),
    ("mannwhitneyu", {}), ("mannwhitneyu", {"method": "exact"}), ("mannwhitneyu", {"method": "asymptotic"}),
    ("ranksums", {}), ("brunnermunzel", {}), ("brunnermunzel", {"distribution": "normal"}), ("ansari", {}),
    ("ansari", {"method": "asymptotic"}), ("mood", {}), ("levene", {}), ("levene", {"center": "trimmed"}),
    ("fligner", {}), ("fligner", {"center": "mean"}), ("bartlett", {}), ("ks_2samp", {}),
    ("ks_2samp", {"method": "asymp"}), ("cramervonmises_2samp", {}), ("cramervonmises_2samp", {"method": "exact"}),
    ("epps_singleton_2samp", {}),
]
PAIRED = [
    ("pearsonr", {}), ("pointbiserialr", {}), ("spearmanrho", {}), ("linregress", {}), ("theilslopes", {}),
    ("theilslopes", {"method": "joint", "alpha": 0.8}), ("siegelslopes", {}), ("siegelslopes", {"method": "separate"}),
    ("kendalltau", {}), ("kendalltau", {"method": "asymptotic", "variant": "c"}), ("weightedtau", {}),
    ("weightedtau", {"rank": None, "additive": False}), ("chatterjeexi", {}),
    ("chatterjeexi", {"y_continuous": True}), ("wilcoxon", {}), ("wilcoxon", {"correction": True,
                                                                             "method": "asymptotic"}),
]


@pytest.mark.parametrize("name, kwargs", ONE)
@pytest.mark.parametrize("axis", [0, 1, None])
def test_one_sample(name, kwargs, axis):
    # With fewer values than a normality test needs, both give NaN.
    same(name, POSITIVE, axis=axis, **kwargs)


@pytest.mark.parametrize("name, kwargs", TWO)
@pytest.mark.parametrize("axis", [0, None])
def test_two_samples(name, kwargs, axis):
    same(name, X, Y, axis=axis, **kwargs)


@pytest.mark.parametrize("name, kwargs", TWO)
def test_two_samples_with_ties_and_nans(name, kwargs):
    if kwargs.get("method") != "exact":
        same(name, TIES, TIES2, axis=0, **kwargs)
    if name != "epps_singleton_2samp":
        same(name, HOLES, Y, axis=0, nan_policy="omit", **kwargs)
    same(name, HOLES, Y, axis=0, **kwargs)


@pytest.mark.parametrize("name, kwargs", PAIRED)
@pytest.mark.parametrize("axis", [0, None])
def test_paired(name, kwargs, axis):
    args = (X, Y + X)
    if name == "weightedtau" or name == "kendalltau":
        same(name, *args, axis=axis, **kwargs)
        same(name, TIES, TIES2, axis=axis, **kwargs)
    elif name == "pointbiserialr":
        same(name, (X > 0).astype(float), Y, axis=axis, **kwargs)
    else:
        same(name, *args, axis=axis, **kwargs)


@pytest.mark.parametrize("name, kwargs", [c for c in PAIRED if c[0] not in ("pearsonr", "chatterjeexi")])
def test_paired_omitting_nan(name, kwargs):
    same(name, HOLES[:, 0], Y[:, 0], nan_policy="omit", **kwargs)


@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_alternatives(alternative):
    a = {"alternative": alternative}
    x, y = X[:, 0], Y[:, 0]
    for name in ["ttest_ind", "ttest_rel", "mannwhitneyu", "ranksums", "brunnermunzel", "ansari", "mood", "ks_2samp",
                 "pearsonr", "spearmanr", "kendalltau", "linregress", "wilcoxon"]:
        same(name, x, y, **a)
    same("mannwhitneyu", x, y, method="asymptotic", **a)
    same("ks_2samp", x, Z[:, 0], **a)
    same("ks_2samp", x, y, method="asymp", **a)
    same("ttest_1samp", X, 0.3, **a)
    same("wilcoxon", x, y, method="asymptotic", correction=True, **a)
    same("mannwhitneyu", x, x, method="asymptotic", **a)
    same("skewtest", X, **a)
    same("kurtosistest", Y, **a)
    same("somersd", COUNTS, **a)
    same("somersd", TIES[:, 0], TIES2[:, 0], **a)
    for counts, p in [((7, 30), 0.4), ((25, 30), 0.4), ((3, 10), 0.3), ((0, 5), 0.5)]:
        ours, theirs = O.binomtest(*counts, p, **a), S.binomtest(*counts, p, **a)
        np.testing.assert_allclose(ours.pvalue, theirs.pvalue, rtol=1e-12)
        for method in ["exact", "wilson", "wilsoncc"]:
            close(tuple(ours.proportion_ci(0.9, method)), tuple(theirs.proportion_ci(0.9, method)), rtol=1e-9)
    for table in ([[8, 2], [1, 5]], [[3, 7], [9, 2]], [[0, 4], [5, 6]], [[20, 30], [31, 19]]):
        table = np.array(table)
        same("fisher_exact", table, **a)
        same("boschloo_exact", table, rtol=1e-6, **a)
        same("barnard_exact", table, rtol=1e-6, **a)
        same("barnard_exact", table, pooled=False, rtol=1e-6, **a)
    same("poisson_means_test", 6, 2.0, 9, 1.5, rtol=1e-7, **a)


def test_t_test_intervals():
    for alternative in ALTERNATIVES:
        ours, theirs = same("ttest_ind", X, Y, equal_var=False, alternative=alternative)
        close(tuple(ours.confidence_interval(0.9)), tuple(theirs.confidence_interval(0.9)), rtol=1e-10)
        ours, theirs = same("pearsonr", X, Y, alternative=alternative)
        close(tuple(ours.confidence_interval(0.9)), tuple(theirs.confidence_interval(0.9)), rtol=1e-10)
    same("ttest_ind_from_stats", np.array([1.0, 2.0]), 1.5, 10, 1.3, np.array([0.5, 2.0]), 12, equal_var=False)


def test_ranks_of_few_and_tied_values():
    d = np.array([1.0, -2.0, 2.0, 3.0, 0.0, 4.0, -1.0, 5.0])
    for zero_method in ["wilcox", "pratt", "zsplit"]:
        same("wilcoxon", d, zero_method=zero_method)
        same("wilcoxon", d, zero_method=zero_method, method="asymptotic")
    same("wilcoxon", X[:, 0])
    same("wilcoxon", np.arange(1.0, 60.0) - 20.5)
    # U of large samples against whole numbers.
    same("mannwhitneyu", np.arange(0.0, 60.0, 2), np.arange(1.0, 100.0, 3) + 0.5, method="exact", rtol=1e-12)
    same("kendalltau", np.arange(40.0), np.arange(40.0) ** 2, method="exact")
    same("kendalltau", X[:, 0], Y[:, 0], method="exact")
    same("friedmanchisquare", X, Y, X + Y)
    same("friedmanchisquare", TIES, TIES2, TIES[::-1], axis=0)
    same("median_test", X[:, 0], Y[:, 0], Z[:, 0])
    same("median_test", TIES[:, 0], TIES2[:, 0], ties="above", correction=False, lambda_="log-likelihood")


def test_matrix_of_rank_correlations():
    same("spearmanr", X)
    same("spearmanr", X.T, axis=1)
    same("spearmanr", X[:, 0], Y[:, 0])
    same("spearmanr", HOLES, nan_policy="omit")
    same("spearmanr", HOLES)


def test_weighted_tau_with_given_ranks():
    x, y = TIES[:, 0], TIES2[:, 0]
    same("weightedtau", x, y, rank=False)
    same("weightedtau", x, y, rank=np.arange(17)[::-1])
    same("weightedtau", x, y, weigher=lambda r: 1 / (1 + r) ** 2)


@pytest.mark.parametrize("method", ["exact", "asymptotic"])
def test_page(method):
    data = np.array([[3, 4, 1, 5], [2, 3, 4, 5], [1, 2, 3, 4], [1, 3, 2, 4], [2, 1, 4, 3]])
    ours = O.page_trend_test(nm.asarray(data), method=method)
    theirs = S.page_trend_test(data, method=method)
    np.testing.assert_allclose([ours.statistic, ours.pvalue], [theirs.statistic, theirs.pvalue], rtol=1e-12)


@pytest.mark.parametrize("alternative", ALTERNATIVES)
@pytest.mark.parametrize("method", ["auto", "exact", "approx", "asymp"])
def test_one_sample_kolmogorov_smirnov(alternative, method):
    for n in [3, 10, 100, 200]:
        x = RNG.normal(0.2, 1.0, n)
        same("ks_1samp", x, _cdf, alternative=alternative, method=method, rtol=1e-9)
    same("kstest", X[:, 0], "norm", alternative=alternative, method=method)


def _cdf(v):
    from scipy.special import ndtr

    return nm.asarray(ndtr(np.asarray(v.tolist()))) if isinstance(v, nm.ndarray) else ndtr(v)


@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_two_sample_kolmogorov_smirnov_of_equal_sizes(alternative):
    for n in [1, 2, 7, 60, 1000]:
        same("ks_2samp", RNG.normal(0.0, 1.0, n), RNG.normal(0.3, 1.0, n), alternative=alternative, method="exact")


@pytest.mark.parametrize("n", [1, 2, 5, 20, 100, 140, 141, 1000, 100_000])
def test_kolmogorov_distribution(n):
    """The exact two-sided distribution, from the smallest distances to the largest."""
    for d in [0.4 / n, 0.7 / n, 1.3 / n, 0.3 / n**0.5, 0.9 / n**0.5, 1.6 / n**0.5, 2.5 / n**0.5, 0.6, 1 - 0.5 / n]:
        if not 0 < d < 1:
            continue
        # A sample whose distribution function is d above the empirical one everywhere it can be.
        values = np.clip(np.arange(1, n + 1) / n - d, 0, 1)
        ours = O.ks_1samp(nm.asarray(values), lambda v: v)
        theirs = S.kstwo.sf(ours.statistic, n)
        np.testing.assert_allclose(ours.pvalue, theirs, rtol=1e-8, atol=1e-15, err_msg=f"{n} {d}")


def test_frequencies():
    f = np.array([16, 18, 16, 14, 12, 12])
    expected = np.array([16, 16, 16, 16, 16, 8])
    for name in ["chisquare", "power_divergence"]:
        same(name, f)
        same(name, f, expected)
        same(name, f, ddof=2)
        same(name, COUNTS, axis=1)
        same(name, COUNTS, axis=None, ddof=np.array([0, 1, 2]))
    for lambda_ in ["log-likelihood", "freeman-tukey", "mod-log-likelihood", "neyman", "cressie-read", 0.3]:
        same("power_divergence", f, expected, lambda_=lambda_)
    with pytest.raises(ValueError, match="sum"):
        O.chisquare(nm.asarray(f), nm.asarray(f + 1))
    for table in (COUNTS, np.array([[8, 2], [1, 5]]), np.arange(1, 25).reshape(2, 3, 4), np.array([[5, 6, 7]])):
        for correction in [True, False]:
            same("chi2_contingency", table, correction=correction)
    close(tuple(O.chi2_contingency(nm.asarray(COUNTS))), tuple(contingency.chi2_contingency(COUNTS)), rtol=1e-12)


def test_cramer_von_mises_and_anderson():
    x = X[:, 0]
    same("cramervonmises", x, "norm")
    same("cramervonmises", x * 2 + 1, "norm", args=(1, 2))
    # SciPy stops the series at terms of 1e-7.
    same("cramervonmises_2samp", x, Y[:, 0], method="asymptotic", atol=1e-6)
    for dist in ["norm", "expon", "logistic", "gumbel_r", "gumbel_l"]:
        for sample in [POSITIVE[:, 0], X[:, 1] * 3 + 10, RNG.gamma(3.0, size=200)]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ours, theirs = O.anderson(nm.asarray(sample), dist), S.anderson(sample, dist)
            np.testing.assert_allclose(ours.statistic, theirs.statistic, rtol=1e-6, err_msg=dist)
            np.testing.assert_allclose(flat(ours.critical_values)[0], theirs.critical_values, rtol=1e-12)
            close(tuple(ours.fit_result.params), tuple(theirs.fit_result.params[-2:]), rtol=1e-5, atol=1e-8)
    for variant in ["midrank", "right", "continuous"]:
        same("anderson_ksamp", [TIES[:, 0], TIES2[:, 0]], variant=variant)
        same("anderson_ksamp", [X[:, 0], Y[:, 0], Z[:, 0]], variant=variant)


@pytest.mark.parametrize("n", [3, 4, 5, 6, 10, 11, 12, 30, 100, 1000, 5000])
def test_shapiro_of_every_size(n):
    for sample in [RNG.normal(size=n), RNG.exponential(size=n), RNG.integers(0, 3, n).astype(float)]:
        if np.ptp(sample) == 0:
            continue
        same("shapiro", sample, rtol=2e-6, atol=1e-12)


def test_quantile_test():
    x = RNG.normal(size=50)
    for alternative in ALTERNATIVES:
        for q, p in [(0.0, 0.5), (0.7, 0.75), (-0.3, np.array([0.1, 0.5, 0.9]))]:
            ours = O.quantile_test(nm.asarray(x), q=q, p=into(p), alternative=alternative)
            theirs = S.quantile_test(x, q=q, p=p, alternative=alternative)
            for name in ["statistic", "statistic_type", "pvalue"]:
                np.testing.assert_allclose(flat(getattr(ours, name)), flat(getattr(theirs, name)), rtol=1e-11)
            close(tuple(ours.confidence_interval(0.9)), tuple(theirs.confidence_interval(0.9)), rtol=1e-12)


@pytest.mark.parametrize("method", ["fisher", "pearson", "mudholkar_george", "tippett", "stouffer"])
def test_combined_and_adjusted_pvalues(method):
    p = RNG.random((7, 3)) * 0.4
    same("combine_pvalues", p, method=method)
    same("combine_pvalues", p, method=method, axis=None)
    if method == "stouffer":
        same("combine_pvalues", p[:, 0], method=method, weights=np.arange(1.0, 8.0))
    for kind in ["bh", "by"]:
        same("false_discovery_control", p, method=kind)
        same("false_discovery_control", p, method=kind, axis=None)


def test_comparisons_of_groups():
    groups = [X[:, 0], Y[:, 0], Z[:, 0], Z[:, 1] + 1]
    for equal_var in [True, False]:
        ours = O.tukey_hsd(*map(nm.asarray, groups), equal_var=equal_var)
        theirs = S.tukey_hsd(*groups, equal_var=equal_var)
        close(ours.statistic, theirs.statistic, rtol=1e-12)
        close(ours.pvalue, theirs.pvalue, rtol=1e-8, atol=1e-10)
        a, b = ours.confidence_interval(0.9), theirs.confidence_interval(0.9)
        close([a.low, a.high], [b.low, b.high], rtol=1e-7)
    for alternative in ALTERNATIVES:
        ours = O.dunnett(*map(nm.asarray, groups[1:]), control=nm.asarray(groups[0]), alternative=alternative)
        theirs = S.dunnett(*groups[1:], control=groups[0], alternative=alternative, rng=1)
        close(ours.statistic, theirs.statistic, rtol=1e-12)
        # SciPy integrates by random points, to about 1e-3.
        close(ours.pvalue, theirs.pvalue, atol=2e-3)
        a, b = ours.confidence_interval(0.95), theirs.confidence_interval(0.95)
        # SciPy gives the infinite bounds as lists.
        close([a.low, a.high], [np.asarray(b.low), np.asarray(b.high)], atol=2e-2)


def test_comparison_of_one_with_control_is_the_t_test():
    a, b = X[:, 0], Y[:, 0]
    for alternative in ALTERNATIVES:
        ours = O.dunnett(nm.asarray(a), control=nm.asarray(b), alternative=alternative)
        t = S.ttest_ind(a, b, alternative=alternative)
        np.testing.assert_allclose(flat(ours.pvalue)[0], t.pvalue, rtol=1e-9)
        # And Tukey's of two groups is the two-sided t test.
    np.testing.assert_allclose(O.tukey_hsd(nm.asarray(a), nm.asarray(b)).pvalue[0, 1], S.ttest_ind(a, b).pvalue,
                               rtol=1e-9)


def test_far_tails():
    """Distances far into the tails keep their relative accuracy."""
    a = np.arange(10.0)
    for shift in [3.0, 30.0, 300.0]:
        b = a * 1.1 + shift * 10
        want = S.ttest_ind(a, b).pvalue
        np.testing.assert_allclose(O.tukey_hsd(nm.asarray(a), nm.asarray(b)).pvalue[0, 1], want, rtol=1e-8)
        np.testing.assert_allclose(O.dunnett(nm.asarray(a), control=nm.asarray(b)).pvalue[0], want, rtol=1e-8)


@pytest.mark.parametrize("name", [c[0] for c in ONE])
def test_nothing_and_little(name):
    for x in [[]] if name == "jarque_bera" else [[], [1.0], [1.0, 2.0]]:
        with pytest.warns(SmallSampleWarning):
            result = getattr(O, name)(nm.asarray(x))
        assert np.isnan(result[0]) and np.isnan(result[1])


def test_constant_inputs():
    c, x = nm.ones(5), nm.arange(5.0)
    for name in ["pearsonr", "spearmanr", "spearmanrho"]:
        with pytest.warns(O.ConstantInputWarning):
            assert np.isnan(getattr(O, name)(c, x)[0])
    with pytest.warns(O.NearConstantInputWarning):
        O.pearsonr(nm.asarray([1.0, 1.0 + 1e-15, 1.0]), nm.arange(3.0))
    same("f_oneway", np.ones(4), np.ones(5))
    same("f_oneway", np.ones(4), np.full(5, 2.0))
    same("linregress", np.arange(5.0), np.ones(5))
    same("ttest_1samp", np.ones(5), 1.0)
    same("kendalltau", np.ones(5), np.arange(5.0))


def test_single_precision():
    x, y = X[:, 0].astype(np.float32), Y[:, 0].astype(np.float32)
    for name in ["pearsonr", "spearmanr", "ttest_ind", "mannwhitneyu", "levene", "linregress", "ks_2samp"]:
        same(name, x, y, rtol=1e-5)
        ours = getattr(O, name)(nm.asarray(x), nm.asarray(y))
        theirs = getattr(S, name)(x, y)
        assert str(np.asarray(ours[0]).dtype) == str(np.asarray(theirs[0]).dtype) or name == "spearmanr", name


def test_refused():
    x = nm.arange(5.0)
    with pytest.raises(NotImplementedError):
        O.pearsonr(x, x, method=S.PermutationMethod())
    with pytest.raises(NotImplementedError):
        O.fisher_exact(nm.asarray([[1, 2, 3], [4, 5, 6]]))
    with pytest.raises(NotImplementedError):
        O.anderson(x, "weibull_min")
    with pytest.raises(MemoryError):
        O.theilslopes(nm.zeros(3_000_000))
    with pytest.raises(MemoryError):
        O.boschloo_exact(nm.asarray([[10**6, 1], [1, 10**6]]))
    with pytest.raises(ValueError, match="alternative"):
        O.ttest_ind(x, x, alternative="more")
