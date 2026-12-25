"""The classes of random variables against SciPy."""

import numpy as np
import pytest
import sciers.stats as ours

theirs = pytest.importorskip("scipy.stats")

FUNCTIONS = ["pdf", "logpdf", "cdf", "logcdf", "ccdf", "logccdf", "icdf", "iccdf"]
SUMMARIES = ["mean", "variance", "skewness", "kurtosis", "median", "mode", "entropy"]


def close(a, b, rtol=1e-9, atol=1e-12):
    assert np.shape(a) == np.shape(b)
    np.testing.assert_allclose(np.asarray(a), b, rtol=rtol, atol=atol)


def check(X, Y, x=(-1.5, 0.0, 0.3, 1.0, 1.5, 4.0)):
    for name in FUNCTIONS:
        arg = np.asarray([0.01, 0.3, 0.9]) if name in ("icdf", "iccdf") else np.asarray(x)
        arg = arg.reshape(arg.shape + (1,) * np.ndim(Y.mean()))
        with np.errstate(all="ignore"):
            close(getattr(X, name)(arg), getattr(Y, name)(arg))
    for name in SUMMARIES:
        close(getattr(X, name)(), getattr(Y, name)(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("Normal", {}),
        ("Normal", {"mu": [0.0, 2.0], "sigma": 0.5}),
        ("Logistic", {}),
        ("Uniform", {"a": -1.0, "b": [1.0, 3.0]}),
    ],
)
def test_family(name, kwargs):
    check(getattr(ours, name)(**kwargs), getattr(theirs, name)(**kwargs))


def test_binomial():
    X, Y = ours.Binomial(n=10, p=[0.3, 0.8]), theirs.Binomial(n=10, p=[0.3, 0.8])
    k = np.asarray([-1.0, 0.0, 2.0, 3.0, 10.0, 11.0])[:, np.newaxis]
    # Between the integers the distribution function is that of the integer below; SciPy's is not.
    close(X.cdf(2.5), X.cdf(2.0))
    for name in ["pmf", "logpmf", "cdf", "logcdf", "ccdf", "logccdf"]:
        with np.errstate(all="ignore"):
            close(getattr(X, name)(k), getattr(Y, name)(k))
    for name in ["icdf", "iccdf"]:
        p = np.asarray([0.01, 0.5, 0.99])[:, np.newaxis]
        close(getattr(X, name)(p), getattr(Y, name)(p))
    for name in SUMMARIES:
        close(getattr(X, name)(), getattr(Y, name)())


@pytest.mark.parametrize(
    "make",
    [
        lambda s: s.make_distribution(s.gamma)(a=2.5),
        lambda s: s.make_distribution(s.beta)(a=2.0, b=3.0),
        lambda s: 2 * s.Normal() + 1,
        lambda s: s.exp(s.Normal()),
        lambda s: s.abs(s.Normal(mu=1.0, sigma=1.0)),
        lambda s: s.log(s.Uniform(a=1.0, b=3.0)),
        lambda s: s.truncate(s.Normal(), -1.0, 2.0),
        lambda s: s.order_statistic(s.Uniform(a=0.0, b=1.0), r=2, n=5),
        lambda s: 1 / s.Uniform(a=1.0, b=2.0),
        lambda s: s.Uniform(a=-1.0, b=2.0) ** 2,
    ],
)
def test_derived(make):
    X, Y = make(ours), make(theirs)
    x = np.asarray([0.05, 0.6, 1.3])
    for name in ["pdf", "cdf", "ccdf"]:
        close(getattr(X, name)(x), getattr(Y, name)(x), rtol=1e-8)
    close(X.icdf(0.3), Y.icdf(0.3), rtol=1e-8)
    close(X.mean(), Y.mean(), rtol=1e-8)
    close(X.variance(), Y.variance(), rtol=1e-7)


def test_poisson_from_old():
    X = ours.make_distribution(ours.poisson)(mu=2.0)
    Y = theirs.make_distribution(theirs.poisson)(mu=2.0)
    k = np.asarray([0.0, 1.0, 5.0])
    close(X.pmf(k), Y.pmf(k))
    close(X.cdf(k), Y.cdf(k))
    close(X.mean(), Y.mean())


def test_mixture():
    def make(s):
        return s.Mixture([s.Normal(), s.Uniform(a=1.0, b=2.0)], weights=[0.25, 0.75])

    X, Y = make(ours), make(theirs)
    x = np.asarray([-1.0, 1.5, 3.0])
    for name in ["pdf", "cdf", "ccdf"]:
        close(getattr(X, name)(x), getattr(Y, name)(x))
    close(X.icdf(0.5), Y.icdf(0.5))
    for name in ["mean", "variance", "skewness", "entropy"]:
        close(getattr(X, name)(), getattr(Y, name)(), rtol=1e-8)
    assert X.sample((3, 2), rng=1).shape == (3, 2)


def test_samples_and_moments():
    X = ours.Normal(mu=1.0, sigma=2.0)
    sample = np.asarray(X.sample(20000, rng=1234))
    assert abs(sample.mean() - 1.0) < 0.05 and abs(sample.std() - 2.0) < 0.05
    Y = theirs.Normal(mu=1.0, sigma=2.0)
    for order in range(5):
        for kind in ["raw", "central", "standardized"]:
            close(X.moment(order, kind=kind), Y.moment(order, kind=kind))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 0.0, -0.0, 1e-300, 1e300, 1e10])
def test_special_arguments(value):
    for X, Y in [(ours.Normal(), theirs.Normal()), (ours.Uniform(a=0.0, b=1.0), theirs.Uniform(a=0.0, b=1.0))]:
        for name in FUNCTIONS:
            with np.errstate(all="ignore"):
                close(getattr(X, name)(value), getattr(Y, name)(value))


def test_errors():
    with pytest.raises(ValueError, match="parameterization"):
        ours.Uniform(a=1.0)
    with pytest.raises(ValueError, match="not.*ContinuousDistribution|instance"):
        ours.Mixture([ours.Normal(), ours.Binomial(n=2, p=0.5)])
    with pytest.raises(ValueError):
        ours.make_distribution(object())
    invalid = ours.Normal(mu=0.0, sigma=-1.0)
    assert np.isnan(invalid.pdf(0.0)) and np.isnan(invalid.mean())


def test_pmf_of_a_transformed_variable():
    # SciPy raises RecursionError.
    for variable in (ours.truncate(ours.Normal(), -1, 1), ours.abs(ours.Normal()), ours.log(ours.Uniform(a=1.0, b=2.0))):
        assert variable.pmf(0.5) == 0
        assert variable.logpmf(0.5) == -np.inf
