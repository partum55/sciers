"""The descriptive part of ``sciers.stats`` against ``scipy.stats``."""

import warnings

import numers as nm
import numpy as np
import pytest
import scipy.stats as S
from sciers import stats as O
from sciers.stats._statistics._axis import SmallSampleWarning

RNG = np.random.default_rng(23)
X = RNG.gamma(2.0, size=(9, 5)) + 0.1
Y = RNG.gamma(3.0, size=(9, 5)) + 0.1
W = RNG.random((9, 5))
TIES = RNG.integers(0, 4, (9, 5)).astype(float)
HOLES = X.copy()
HOLES[RNG.random(X.shape) < 0.15] = np.nan


def into(value):
    return nm.asarray(value) if isinstance(value, np.ndarray) else value


def flat(value):
    """The arrays of a result, one after another."""
    if isinstance(value, (tuple, list)):
        return [a for v in value for a in flat(v)]
    return [np.asarray(value.tolist() if hasattr(value, "tolist") else value, dtype=float)]


def same(name, *args, rtol=1e-11, atol=1e-13, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = flat(getattr(S, name)(*args, **kwargs))
        ours = flat(getattr(O, name)(*map(into, args), **{k: into(v) for k, v in kwargs.items()}))
    assert len(ours) == len(theirs), name
    for a, b in zip(ours, theirs):
        assert a.shape == b.shape, (name, a.shape, b.shape)
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=name)


ALONG = [
    ("gmean", {}), ("hmean", {}), ("pmean", {"p": 2.5}), ("moment", {"order": 3}), ("skew", {}),
    ("skew", {"bias": False}), ("kurtosis", {}), ("kurtosis", {"fisher": False, "bias": False}), ("kstat", {"n": 3}),
    ("kstatvar", {}), ("variation", {"ddof": 1}), ("sem", {}), ("mode", {}), ("iqr", {}),
    ("iqr", {"rng": (10, 80), "scale": "normal"}), ("median_abs_deviation", {}), ("trim_mean", {"proportiontocut": 0.2}),
    ("tmean", {"limits": (0.5, 4)}), ("tvar", {"limits": (0.5, 4)}), ("tsem", {}), ("expectile", {"alpha": 0.3}),
    ("lmoment", {}), ("circmean", {}), ("circvar", {}), ("circstd", {}), ("entropy", {}), ("differential_entropy", {}),
]
TRANSFORMS = ["zscore", "gzscore", "gstd", "rankdata", "boxcox_llf", "yeojohnson_llf"]


@pytest.mark.parametrize("name, kwargs", ALONG)
@pytest.mark.parametrize("axis", [0, 1, None])
def test_along_an_axis(name, kwargs, axis):
    same(name, X, axis=axis, **kwargs)


@pytest.mark.parametrize("name, kwargs", ALONG)
def test_omitting_nan(name, kwargs):
    same(name, HOLES, axis=0, nan_policy="omit", **kwargs)
    same(name, HOLES, axis=0, **kwargs)
    with pytest.raises(ValueError, match="nan"):
        getattr(O, name)(nm.asarray(HOLES), axis=0, nan_policy="raise", **kwargs)


@pytest.mark.parametrize("name", TRANSFORMS)
@pytest.mark.parametrize("axis", [0, 1, None])
def test_transforms(name, axis):
    args = (0.7, X) if name.endswith("llf") else (X,)
    same(name, *args, axis=axis)


def test_ties_and_weights():
    for name in ("mode", "iqr", "median_abs_deviation", "skew"):
        same(name, TIES, axis=0)
    for method in ("average", "min", "max", "dense", "ordinal"):
        same("rankdata", TIES, method=method, axis=0)
    for name in ("gmean", "hmean", "pmean"):
        extra = (1.5,) if name == "pmean" else ()
        same(name, X, *extra, weights=W, axis=1)
    same("entropy", X, Y, axis=0)
    same("zmap", X[:3], Y, axis=0)
    same("zmap", X, Y[0])
    same("tiecorrect", S.rankdata(TIES[:, 0]))


def test_describe_and_clipping():
    result = O.describe(nm.asarray(X))
    theirs = S.describe(X)
    assert int(result.nobs) == theirs.nobs
    np.testing.assert_allclose(np.asarray(result.variance.tolist()), theirs.variance, rtol=1e-12)
    same("sigmaclip", X, low=1.5, high=1.5)
    for name in ("trimboth", "trim1"):
        ours = np.sort(np.asarray(getattr(O, name)(nm.asarray(X), 0.2).tolist()), axis=0)
        np.testing.assert_array_equal(ours, np.sort(getattr(S, name)(X, 0.2), axis=0))
    same("obrientransform", X[:, 0], Y[:, 0])
    same("tmin", X, 0.5)
    same("tmax", X, 4)


@pytest.mark.parametrize("method", ["linear", "hazen", "weibull", "inverted_cdf", "median_unbiased", "harrell-davis",
                                    "round_nearest", "closest_observation"])
def test_quantiles(method):
    p = np.array([0.0, 0.05, 0.31, 0.5, 0.77, 1.0])
    for data in (X[:, 0], TIES[:, 0], RNG.normal(size=400)):
        same("quantile", data, p, method=method)


def test_order_statistics():
    x = X[:, 0]
    same("percentileofscore", x, x[3], kind="weak")
    same("percentileofscore", TIES[:, 0], 2.0)
    same("scoreatpercentile", X, [10, 50, 90], axis=0)
    same("cumfreq", x, numbins=4)
    same("relfreq", x, numbins=4, defaultreallimits=(0, 5))


@pytest.mark.parametrize("statistic", ["mean", "std", "count", "sum", "median", "min", "max", np.ptp])
def test_binned(statistic):
    x, y, v = X.ravel(), Y.ravel(), W.ravel()
    theirs = S.binned_statistic(x, v, statistic, bins=6)
    ours = O.binned_statistic(nm.asarray(x), nm.asarray(v), statistic if isinstance(statistic, str) else nm.ptp, bins=6)
    for a, b in zip(ours, theirs):
        np.testing.assert_allclose(np.asarray(a.tolist()), b, rtol=1e-12)
    theirs = S.binned_statistic_2d(x, y, v, statistic, bins=[3, 4])
    ours = O.binned_statistic_2d(nm.asarray(x), nm.asarray(y), nm.asarray(v),
                                 statistic if isinstance(statistic, str) else nm.ptp, bins=[3, 4])
    np.testing.assert_allclose(np.asarray(ours.statistic.tolist()), theirs.statistic, rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(ours.binnumber.tolist()), theirs.binnumber)


def test_fitted_transformations():
    x = X.ravel()
    for name in ("boxcox", "yeojohnson"):
        # The likelihood is flat at its top: the parameter is found to about half the digits.
        same(name, x, rtol=1e-6)
        same(f"{name}_normmax", x, rtol=1e-6)
        same(name, x, lmbda=0.3)


def test_distances_and_directions():
    u, v = X[:, 0], Y[:, 0]
    for name in ("wasserstein_distance", "energy_distance"):
        same(name, u, v)
        same(name, u, v, W[:, 0], W[:, 1])
    same("wasserstein_distance_nd", X[:, :2], Y[:, :2], rtol=1e-8)
    ours, theirs = O.directional_stats(nm.asarray(X)), S.directional_stats(X)
    np.testing.assert_allclose(np.asarray(ours.mean_direction.tolist()), theirs.mean_direction, rtol=1e-13)
    np.testing.assert_allclose(float(ours.mean_resultant_length), theirs.mean_resultant_length, rtol=1e-13)


@pytest.mark.parametrize("bw", ["scott", "silverman", 0.4])
def test_gaussian_kde(bw):
    data, points = X[:, :2].T, Y[:, :2].T
    ours, theirs = O.gaussian_kde(nm.asarray(data), bw, nm.asarray(W[:, 0])), S.gaussian_kde(data, bw, W[:, 0])
    for name in ("evaluate", "logpdf"):
        np.testing.assert_allclose(np.asarray(getattr(ours, name)(nm.asarray(points)).tolist()),
                                   getattr(theirs, name)(points), rtol=1e-12)
    mean, cov = nm.asarray([1.0, 2.0]), nm.asarray([[1.0, 0.2], [0.2, 2.0]])
    np.testing.assert_allclose(float(ours.integrate_gaussian(mean, cov)),
                               theirs.integrate_gaussian([1.0, 2.0], [[1.0, 0.2], [0.2, 2.0]]), rtol=1e-12)
    np.testing.assert_allclose(float(ours.integrate_kde(ours)), theirs.integrate_kde(theirs), rtol=1e-12)


@pytest.mark.parametrize("name, kwargs", [("gmean", {}), ("skew", {}), ("mode", {}), ("iqr", {}), ("sem", {}),
                                          ("describe", {}), ("rankdata", {}), ("entropy", {})])
def test_nothing_and_one(name, kwargs):
    for x in (np.array([]), np.array([3.0]), np.array([2.0, 2.0, 2.0]), np.zeros((0, 3))):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                getattr(S, name)(x, **kwargs)
        except ValueError:
            with pytest.raises(ValueError):
                getattr(O, name)(nm.asarray(x), **kwargs)
            continue
        same(name, x, **kwargs)


def test_small_sample_warning():
    with pytest.warns(SmallSampleWarning):
        assert np.isnan(float(O.skew(nm.asarray([]))))


def test_huge_requests_are_refused():
    with pytest.raises(MemoryError):
        O.gaussian_kde(nm.asarray([1.0, 2.0, 4.0])).resample(10**13)


def test_single_precision():
    data = RNG.gamma(2.0, size=20).astype(np.float32)
    for name in ("boxcox_normmax", "yeojohnson_normmax"):
        same(name, data, rtol=1e-6)
    same("boxcox", data, rtol=1e-6)
    assert O.boxcox(nm.asarray(data))[0].dtype == S.boxcox(data)[0].dtype
    for p in (0.3, np.float64(0.3), [0.3, 0.5]):
        ours = O.quantile(nm.asarray(data), into(np.asarray(p)) if not isinstance(p, float) else p)
        assert ours.dtype == S.quantile(data, p).dtype, p


@pytest.mark.parametrize("angles", [[3.0], [3.0, 3.0], [5.0] * 4])
def test_equal_angles_do_not_vary(angles):
    for name in ("circvar", "circstd"):
        assert float(getattr(O, name)(nm.asarray(angles))) == 0.0


def test_directions_of_no_length():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(float(O.directional_stats(nm.zeros((3, 2))).mean_resultant_length))


@pytest.mark.parametrize("alpha", [0.0, 1e-9, 0.01, 0.3, 0.5, 0.97, 1.0])
def test_expectiles(alpha):
    for x in ([3.0], [1.0, 1.0, 1.0], np.arange(100.0) ** 2, np.r_[1e-9, 1e9, -5.0], RNG.standard_normal(1000)):
        ours, theirs = float(O.expectile(nm.asarray(x), alpha)), float(S.expectile(x, alpha))
        assert ours == pytest.approx(theirs, rel=1e-8)
        # The two sides of the equation that it solves.
        if 0.01 <= alpha <= 0.99:
            x = np.asarray(x) - ours
            assert alpha * x[x > 0].sum() == pytest.approx((alpha - 1) * x[x < 0].sum(), rel=1e-10)
