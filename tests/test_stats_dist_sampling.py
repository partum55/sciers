"""``sciers.stats.sampling`` against SciPy and the definitions of its methods."""

import pickle

import numpy as np
import pytest
import scipy.stats as theirs
from sciers import stats
from sciers.stats import sampling
from scipy.stats import sampling as their_sampling

U = np.linspace(1e-6, 1 - 1e-6, 501)


class Normal:
    def pdf(self, x):
        return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)

    def dpdf(self, x):
        return -x * np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)

    def cdf(self, x):
        return theirs.norm.cdf(x)


@pytest.mark.parametrize(("name", "args"), [("norm", ()), ("expon", ()), ("gamma", (3,)), ("cauchy", ()),
                                            ("beta", (2.3, 1.6)), ("t", (2.5,)), ("lognorm", (2,))])
@pytest.mark.parametrize(("method", "bound"), [("NumericalInversePolynomial", 1e-10),
                                               ("NumericalInverseHermite", 1e-12)])
def test_inversion_keeps_its_resolution(name, args, method, bound):
    gen = getattr(sampling, method)(getattr(stats, name)(*args))
    x = np.asarray(gen.ppf(U))
    exact = getattr(theirs, name)(*args)
    assert np.max(np.abs(exact.cdf(x) - U)) <= bound
    assert gen.u_error(1000).max_error <= bound
    assert gen.intervals > 1


def test_inversion_of_a_density_with_poles():
    gen = sampling.NumericalInversePolynomial(stats.beta(0.5, 0.5))
    assert np.max(np.abs(theirs.beta.cdf(np.asarray(gen.ppf(U)), 0.5, 0.5) - U)) < 1e-8


def test_inversion_samples_are_the_ppf_of_uniform_numbers():
    gen = sampling.NumericalInversePolynomial(Normal(), random_state=3)
    u = np.asarray(sampling._check_random_state(3).uniform(size=20))
    np.testing.assert_array_equal(np.asarray(gen.rvs(20)), np.asarray(gen.ppf(u)))
    ends = np.asarray(gen.ppf([0, 1, -0.1, 1.1, np.nan]))
    np.testing.assert_array_equal(ends, [-np.inf, np.inf, np.nan, np.nan, np.nan])
    assert np.ndim(gen.ppf(0.5)) == 0
    assert gen.cdf(0.0) == pytest.approx(0.5, abs=1e-10)


@pytest.mark.parametrize(("method", "kwargs"), [
    ("TransformedDensityRejection", {}),
    ("TransformedDensityRejection", {"c": 0, "construction_points": [-1, 0, 1], "use_dars": False}),
    ("SimpleRatioUniforms", {"mode": 0}),
    ("SimpleRatioUniforms", {"mode": 0, "cdf_at_mode": 0.5}),
    ("NumericalInversePolynomial", {}),
    ("NumericalInverseHermite", {}),
])
def test_samples_of_the_normal_distribution(method, kwargs):
    gen = getattr(sampling, method)(Normal(), random_state=11, **kwargs)
    x = np.asarray(gen.rvs((100, 200)))
    assert x.shape == (100, 200)
    assert theirs.kstest(x.ravel(), "norm").pvalue > 1e-3
    assert np.ndim(gen.rvs()) == 0
    assert np.asarray(gen.rvs(0)).shape == (0,)
    again = pickle.loads(pickle.dumps(gen))
    np.testing.assert_array_equal(np.asarray(again.rvs(5)), np.asarray(getattr(sampling, method)(
        Normal(), random_state=11, **kwargs).rvs(5)))


def test_hat_and_squeeze_of_tdr():
    gen = sampling.TransformedDensityRejection(Normal())
    assert gen.squeeze_area <= 1 <= gen.hat_area
    assert gen.squeeze_hat_ratio >= 0.99
    np.testing.assert_allclose(np.asarray(gen.ppf_hat([0.5])), [0], atol=1e-8)


@pytest.mark.parametrize("method", ["DiscreteAliasUrn", "DiscreteGuideTable"])
def test_discrete_samples(method):
    pv = np.array([0.02, 0.18, 0.0, 0.8])
    gen = getattr(sampling, method)(pv, random_state=5)
    k = np.asarray(gen.rvs(100_000))
    assert k.dtype == np.int32
    counts = np.bincount(k, minlength=4)
    assert counts[2] == 0
    assert theirs.chisquare(counts[[0, 1, 3]], 100_000 * pv[[0, 1, 3]]).pvalue > 1e-3
    frozen = getattr(sampling, method)(stats.binom(10, 0.3), random_state=5)
    assert theirs.chisquare(np.bincount(np.asarray(frozen.rvs(100_000)), minlength=11),
                            100_000 * theirs.binom.pmf(np.arange(11), 10, 0.3), sum_check=False).pvalue > 1e-3


def test_guide_table_ppf():
    u = [0, 0.1, 0.7, 0.999999, 1, -1, 2, np.nan]
    gen = sampling.DiscreteGuideTable(stats.binom(4, 0.1))
    np.testing.assert_array_equal(np.asarray(gen.ppf(u)), theirs.binom(4, 0.1).ppf(u))


@pytest.mark.parametrize(("method", "args", "kwargs"), [
    ("DiscreteAliasUrn", ([],), {}),
    ("DiscreteAliasUrn", ([0.0, 0.0],), {}),
    ("DiscreteGuideTable", ([1.0, np.nan],), {}),
    ("DiscreteGuideTable", ([0.5, -0.5, 1.0],), {}),
    ("NumericalInversePolynomial", (Normal(),), {"order": 2}),
    ("NumericalInversePolynomial", (Normal(),), {"u_resolution": 1e-20}),
    ("NumericalInverseHermite", (Normal(),), {"order": 4}),
    ("NumericalInverseHermite", (Normal(),), {"domain": (1, 1)}),
    ("TransformedDensityRejection", (Normal(),), {"c": 2}),
    ("TransformedDensityRejection", (Normal(),), {"construction_points": []}),
    ("SimpleRatioUniforms", (Normal(),), {"pdf_area": -1}),
    ("SimpleRatioUniforms", (Normal(),), {"mode": 3, "domain": (0, 1)}),
])
def test_refused_like_scipy(method, args, kwargs):
    with pytest.raises(Exception) as expected:
        getattr(their_sampling, method)(*args, **kwargs)
    with pytest.raises(Exception) as found:
        getattr(sampling, method)(*args, **kwargs)
    kinds = {their_sampling.UNURANError: sampling.UNURANError}
    assert issubclass(found.type, kinds.get(expected.type, expected.type))


def test_errors_of_the_callbacks_pass_through():
    class Failing(Normal):
        def pdf(self, x):
            raise ZeroDivisionError("from the density")

    class NotAGoodDensity(Normal):
        def pdf(self, x):
            return -1.0

    for method in ("TransformedDensityRejection", "NumericalInversePolynomial", "SimpleRatioUniforms"):
        with pytest.raises(ZeroDivisionError, match="from the density"):
            getattr(sampling, method)(Failing())
        with pytest.raises((sampling.UNURANError, ValueError)):
            getattr(sampling, method)(NotAGoodDensity())


def test_a_density_that_fails_while_drawing():
    class Bad(Normal):
        def pdf(self, x):
            return super().pdf(x) if abs(x) < 1 else -np.inf

    gen = sampling.SimpleRatioUniforms(Bad(), mode=0, random_state=1)
    with pytest.raises(sampling.UNURANError, match="negative, infinite or NaN"):
        gen.rvs(100)


@pytest.mark.parametrize("method", ["TransformedDensityRejection", "NumericalInversePolynomial"])
def test_a_size_too_large_for_the_memory(method):
    with pytest.raises(MemoryError):
        getattr(sampling, method)(Normal()).rvs(10**15)


def test_fast_generator_inversion():
    gen = sampling.FastGeneratorInversion(stats.gamma(2.5, loc=1, scale=3), random_state=1)
    assert np.max(np.abs(theirs.gamma.cdf(np.asarray(gen.ppf(U)), 2.5, loc=1, scale=3) - U)) < 1e-9
    assert gen.evaluate_error(1000, random_state=2)[0] < 1e-9
    assert np.asarray(gen.rvs((2, 3))).shape == (2, 3)
    assert np.asarray(gen.qrvs(size=4, d=2)).shape == (4, 2)
    gen.loc = 0
    assert gen.support() == (0, np.inf)
    # SciPy adds ``loc`` and ``scale`` twice here.
    gen = sampling.FastGeneratorInversion(stats.beta(2, 3, loc=10, scale=2))
    x = np.asarray(gen.qrvs(200))
    assert 10 <= x.min() < x.max() <= 12
    assert x.mean() == pytest.approx(10.8, abs=0.02)


def test_ratio_of_uniforms():
    bound = np.sqrt(2 / np.e)
    gen = sampling.RatioUniforms(lambda x: np.exp(-x * x / 2), umax=1, vmin=-bound, vmax=bound, random_state=8)
    assert theirs.kstest(np.asarray(gen.rvs(20_000)), "norm").pvalue > 1e-3
    for kwargs in ({"umax": 0, "vmin": -1, "vmax": 1}, {"umax": 1, "vmin": 1, "vmax": 1}):
        with pytest.raises(ValueError, match="must be"):
            sampling.RatioUniforms(np.exp, **kwargs)


def test_distributions_by_name():
    from sciers.stats import distributions
    from scipy.stats import distributions as their_names

    assert sorted(distributions.__all__) == sorted(their_names.__all__)
    assert distributions.norm is stats.norm
    assert distributions.entropy is stats.entropy
    assert isinstance(distributions.norm(), distributions.rv_frozen)
