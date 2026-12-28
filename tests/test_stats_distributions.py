"""The distributions of ``sciers.stats`` against those of ``scipy.stats``."""

import pickle
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.stats as st
import scipy.stats as sp

rng = np.random.default_rng(11)


def values(x):
    """A NumPy copy of an array of either library."""
    return np.asarray(x.tolist() if hasattr(x, "tolist") else x, dtype=float)


# Name, shapes and the relative error that is allowed next to SciPy.
CONTINUOUS = [
    ("norm", (), 1e-13), ("expon", (), 1e-13), ("uniform", (), 1e-13), ("cauchy", (), 1e-13),
    ("halfnorm", (), 1e-13), ("laplace", (), 1e-13), ("logistic", (), 1e-13), ("rayleigh", (), 1e-13),
    ("gumbel_r", (), 1e-13), ("gumbel_l", (), 1e-13), ("gamma", (0.3,), 1e-12), ("gamma", (7.5,), 1e-12),
    ("gamma", (400.0,), 1e-11), ("erlang", (3,), 1e-12), ("chi2", (1.0,), 1e-12), ("chi2", (31.0,), 1e-12),
    ("chi", (4.0,), 1e-12), ("t", (1.0,), 1e-12), ("t", (7.3,), 1e-12), ("t", (np.inf,), 1e-12),
    ("invgamma", (2.5,), 1e-12), ("lognorm", (0.8,), 1e-12), ("pareto", (4.6,), 1e-12),
    ("weibull_min", (1.7,), 1e-12), ("weibull_max", (0.6,), 1e-12), ("beta", (0.4, 0.7), 1e-11),
    ("beta", (30.0, 3.0), 1e-11), ("f", (5.0, 12.0), 1e-11), ("truncnorm", (-1.0, 4.0), 1e-11),
    ("truncnorm", (6.0, 9.0), 1e-9),
]
CONTINUOUS += [(name, shapes, 1e-11) for name, shapes in [
    ("alpha", (3.6,)), ("anglit", ()), ("arcsine", ()), ("betaprime", (5.0, 6.0)), ("bradford", (0.3,)),
    ("burr", (10.5, 4.3)), ("burr12", (10.0, 4.0)), ("fisk", (3.1,)), ("cosine", ()), ("dgamma", (1.1,)),
    ("dpareto_lognorm", (3.0, 1.2, 1.5, 2.0)), ("dweibull", (2.07,)), ("exponnorm", (1.5,)), ("exponpow", (2.7,)),
    ("exponweib", (2.9, 1.95)), ("fatiguelife", (29.0,)), ("foldcauchy", (4.7,)), ("foldnorm", (1.95,)),
    ("genlogistic", (0.41,)), ("genpareto", (0.1,)), ("genpareto", (-0.3,)), ("genexpon", (9.1, 16.2, 3.3)),
    ("genextreme", (-0.1,)), ("genextreme", (0.3,)), ("gengamma", (4.4, 3.1)), ("gengamma", (4.4, -3.1)),
    ("genhalflogistic", (0.77,)), ("gennorm", (1.3,)), ("halfgennorm", (0.68,)), ("gompertz", (0.95,)),
    ("halfcauchy", ()), ("halflogistic", ()), ("hypsecant", ()), ("gibrat", ()), ("invgauss", (0.146,)),
    ("wald", ()), ("recipinvgauss", (0.63,)), ("invweibull", (10.6,)), ("johnsonsb", (4.3, 3.2)),
    ("johnsonsu", (2.55, 2.25)), ("kappa3", (1.0,)), ("kappa4", (-0.1, 0.1)), ("kappa4", (0.1, 0.0)),
    ("laplace_asymmetric", (2.0,)), ("levy", ()), ("levy_l", ()), ("loggamma", (0.41,)), ("loglaplace", (3.25,)),
    ("lomax", (1.88,)), ("maxwell", ()), ("mielke", (10.4, 4.6)), ("moyal", ()), ("nakagami", (4.97,)),
    ("powerlaw", (1.66,)), ("powerlognorm", (2.14, 0.45)), ("powernorm", (4.45,)), ("rdist", (1.6,)),
    ("semicircular", ()), ("skewcauchy", (0.5,)), ("wrapcauchy", (0.031,)), ("truncexpon", (4.69,)),
    ("truncpareto", (1.8, 5.3)), ("truncpareto", (-2.0, 5.0)), ("truncweibull_min", (2.5, 0.25, 1.75)),
    ("triang", (0.158,)), ("trapezoid", (0.2, 0.8)), ("tukeylambda", (3.1,)), ("tukeylambda", (-0.1,)),
    ("loguniform", (0.01, 1.25)),
]]
# Those that are series and integrals, where SciPy's own values have fewer digits.
CONTINUOUS += [
    ("argus", (1.0,), 1e-10), ("crystalball", (2.0, 3.0), 1e-11), ("jf_skew_t", (8, 4), 1e-11),
    ("ncx2", (21, 1.06), 1e-10), ("ncf", (27, 27, 0.42), 1e-10), ("nct", (14, 0.24), 1e-10), ("rice", (0.77,), 1e-10),
    ("skewnorm", (4.0,), 1e-10), ("pearson3", (0.1,), 1e-10), ("pearson3", (-2.0,), 1e-10), ("ksone", (1000,), 1e-10),
    ("kstwo", (10,), 1e-10), ("kstwobign", (), 1e-8), ("landau", (), 1e-10), ("irwinhall", (10,), 1e-10),
    ("rel_breitwigner", (36.5,), 1e-10), ("gausshyper", (13.8, 3.12, 2.51, 5.18), 1e-6),
    ("genhyperbolic", (0.5, 1.5, -0.5), 1e-8), ("geninvgauss", (2.3, 1.5), 1e-8), ("norminvgauss", (1.25, 0.5), 1e-6),
]
EXACT_TAILS = {"burr", "fisk", "mielke", "kappa4", "moyal", "tukeylambda", "kstwobign", "landau", "gausshyper",
               "genhyperbolic", "geninvgauss", "norminvgauss", "irwinhall", "ncf", "rice"}
# The moments of these are infinite or undefined, and SciPy integrates them to a number all the same.
NO_MOMENTS = {"alpha", "foldcauchy", "halfcauchy", "levy", "levy_l", "skewcauchy", "kappa3", "lomax", "invweibull",
              "kappa4", "landau", "rel_breitwigner"}
DISCRETE = [
    ("binom", (20, 0.3)), ("binom", (1000, 0.91)), ("bernoulli", (0.2,)), ("betabinom", (30, 2.5, 4.0)),
    ("nbinom", (4.5, 0.3)), ("betanbinom", (7, 6.5, 3.0)), ("geom", (0.02,)), ("hypergeom", (500, 60, 100)),
    ("nhypergeom", (60, 20, 11)), ("logser", (0.6,)), ("poisson", (0.4,)), ("poisson", (250.0,)),
    ("planck", (0.3,)), ("boltzmann", (0.7, 19)), ("randint", (-7, 30)), ("zipf", (2.3,)),
    ("zipfian", (1.2, 300)), ("dlaplace", (0.4,)), ("skellam", (8.0, 3.0)), ("yulesimon", (2.5,)),
    ("nchypergeom_fisher", (140, 80, 60, 0.5)), ("nchypergeom_wallenius", (140, 80, 60, 2.5)),
]


def ids(cases):
    return [f"{c[0]}{c[1]}" for c in cases]


@pytest.mark.parametrize("name, shapes, rtol", CONTINUOUS, ids=ids(CONTINUOUS))
def test_continuous(name, shapes, rtol):
    ours, theirs = getattr(st, name), getattr(sp, name)
    q = np.concatenate([rng.uniform(0, 1, 40), [1e-5, 0.5, 1 - 1e-5]])
    x = theirs.ppf(q, *shapes, loc=1.5, scale=2.0)
    x = np.concatenate([x, [-1e3, 0.0, 1.5, 3.5, 1e3]])
    for method in ["pdf", "logpdf", "cdf", "sf", "logcdf", "logsf"]:
        got = values(getattr(ours, method)(x, *shapes, loc=1.5, scale=2.0))
        want = getattr(theirs, method)(x, *shapes, loc=1.5, scale=2.0)
        # The logarithm of a probability near one is as determined as the probability is.
        if name in EXACT_TAILS:
            # SciPy's far tails of these have fewer digits than ours: see test_far_tails.
            keep = want > -12 if method.startswith("log") else want > 1e-7
            got, want = got[keep], np.asarray(want)[keep]
        # SciPy's integral for the upper tail of geninvgauss is only good to 1e-13.
        atol = 1e-14 if method.startswith("log") or name == "tukeylambda" else 1e-300
        np.testing.assert_allclose(got, want, rtol=rtol * 10, err_msg=method,
                                   atol=3e-13 if name == "geninvgauss" else atol)
    for method in ["ppf", "isf"]:
        got = values(getattr(ours, method)(q, *shapes, loc=1.5, scale=2.0))
        want = getattr(theirs, method)(q, *shapes, loc=1.5, scale=2.0)
        np.testing.assert_allclose(got, want, rtol=max(rtol * 100, 1e-8), atol=1e-12, err_msg=method)
    # The quantile inverts the distribution function, and the two tails add to one.
    np.testing.assert_allclose(values(ours.cdf(ours.ppf(q, *shapes), *shapes)), q, rtol=1e-6, atol=1e-13)
    np.testing.assert_allclose(values(ours.cdf(x, *shapes)) + values(ours.sf(x, *shapes)), 1.0, rtol=1e-13)


@pytest.mark.parametrize("name, shapes", DISCRETE, ids=ids(DISCRETE))
def test_discrete(name, shapes):
    ours, theirs = getattr(st, name), getattr(sp, name)
    q = np.concatenate([rng.uniform(0, 1, 30), [1e-6, 0.5, 1 - 1e-6]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = theirs.ppf(q, *shapes)
        k = np.unique(np.concatenate([k, k + 1, [-3.0, 0.0, 1.0]]))
        for method in ["pmf", "cdf", "sf", "logpmf", "logcdf", "logsf"]:
            got = values(getattr(ours, method)(k, *shapes))
            want = getattr(theirs, method)(k, *shapes)
            # SciPy's far tails of some of these have few correct digits: see the test below.
            keep = ~np.isnan(want) & ((want > -12) if method.startswith("log") else want > 1e-8)
            np.testing.assert_allclose(got[keep], want[keep], rtol=1e-8, atol=1e-10 if "wallenius" in name else 1e-14, err_msg=method)
        for method in ["ppf", "isf"]:
            got = values(getattr(ours, method)(q, *shapes))
            np.testing.assert_array_equal(got, getattr(theirs, method)(q, *shapes), err_msg=method)


def test_where_scipy_is_inexact():
    """The values are those of the definitions, summed with 40 digits."""
    for got, want in [
        (st.nchypergeom_fisher.logsf(47, 140, 80, 60, 0.5), -24.96450252510484),
        (st.nchypergeom_wallenius.sf(59, 140, 80, 60, 2.5), 7.592882665780527e-12),
        (st.zipf.logsf(5192476, 2.3), -20.723265751403904),
        (st.truncnorm.entropy(6, 9), -0.8423826058259509),
        (st.nchypergeom_wallenius.stats(140, 80, 60, 2.5, moments="k"), -0.015934686360862246),
        (st.skellam.logsf(29, 8, 3), -22.22264801754808),
        (st.f.sf(746.61984031, 5, 12, loc=1.5, scale=2), 1.0000000000343377e-12),
    ]:
        assert float(got) == pytest.approx(want, rel=1e-8)
    # Between whole numbers a distribution function has the value of the one below, which SciPy's do not all.
    for name, shapes in [(c[0], c[1]) for c in DISCRETE]:
        d = getattr(st, name)
        low = float(d.support(*shapes)[0])
        low = 0.0 if not np.isfinite(low) else low
        for method in ["cdf", "sf", "logcdf", "logsf"]:
            f = getattr(d, method)
            assert float(f(low + 1.5, *shapes)) == float(f(low + 1, *shapes)), (name, method)
        assert float(d.pmf(low + 1.5, *shapes)) == 0, name
    np.testing.assert_allclose(float(st.truncnorm.cdf(1 + 1e-10, 1, 2)), 1.780438742827994e-10, rtol=1e-6)


@pytest.mark.parametrize("name, shapes", [c[:2] for c in CONTINUOUS] + DISCRETE, ids=ids(CONTINUOUS + DISCRETE))
def test_statistics(name, shapes):
    ours, theirs = getattr(st, name), getattr(sp, name)
    if name in NO_MOMENTS:
        assert [float(v) for v in ours.support(*shapes)] == [float(v) for v in theirs.support(*shapes)]
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Some of SciPy's have fewer digits: see the values below.
        loose = 1e3 if name in ("truncnorm", "nchypergeom_wallenius") else 1
        got, want = ours.stats(*shapes, moments="mvsk"), theirs.stats(*shapes, moments="mvsk")
        for g, w, what in zip(got, want, "mvsk"):
            np.testing.assert_allclose(float(g), w, rtol=1e-7 * loose, atol=1e-7 * loose, err_msg=what)
        np.testing.assert_allclose(float(ours.entropy(*shapes)), theirs.entropy(*shapes), rtol=1e-8 * loose,
                                   atol=1e-9 * loose)
        np.testing.assert_allclose(float(ours.moment(3, *shapes)), theirs.moment(3, *shapes), rtol=1e-7, atol=1e-7)
    assert [float(v) for v in ours.support(*shapes)] == [float(v) for v in theirs.support(*shapes)]


SAMPLED = [c[:2] for c in CONTINUOUS] + [c for c in DISCRETE if not c[0].startswith("nchypergeom")]


@pytest.mark.parametrize("name, shapes", SAMPLED, ids=ids(SAMPLED))
def test_a_seed_gives_scipys_samples(name, shapes):
    for theirs_rng, ours_rng in [(np.random.default_rng(7), nm.random.default_rng(7)),
                                 (np.random.RandomState(7), nm.random.RandomState(7))]:
        want = getattr(sp, name).rvs(*shapes, size=20, random_state=theirs_rng)
        got = getattr(st, name).rvs(*shapes, size=20, random_state=ours_rng)
        np.testing.assert_allclose(values(got), want, rtol=1e-10)
    assert np.ndim(getattr(st, name).rvs(*shapes, random_state=3)) == 0


def test_broadcasting_and_bad_arguments():
    got = st.gamma.cdf([1.0, 2.0], [[1.0], [2.0], [-1.0]], scale=[1.0, 2.0])
    want = sp.gamma.cdf([1.0, 2.0], [[1.0], [2.0], [-1.0]], scale=[1.0, 2.0])
    np.testing.assert_allclose(values(got), want, rtol=1e-14)
    assert np.isnan(st.norm.pdf(0, scale=-1)) and np.isnan(st.binom.pmf(1, -1, 0.5)) and np.isnan(st.norm.cdf(np.nan))
    assert values(st.norm.pdf([])).shape == (0,) and values(st.poisson.pmf([], 2)).shape == (0,)
    assert values(st.norm.rvs(size=0)).shape == (0,)
    with pytest.raises(ValueError, match="Domain error"):
        st.norm.rvs(scale=-1)
    with pytest.raises(TypeError):
        st.gamma.pdf(1.0)


def test_frozen_and_pickled():
    frozen = st.gamma(2.0, loc=1, scale=3)
    assert float(frozen.mean()) == 7.0
    again = pickle.loads(pickle.dumps(frozen))
    assert float(again.cdf(4.0)) == float(frozen.cdf(4.0))
    for name in ["norm", "beta", "binom", "poisson_binom", "nchypergeom_fisher"]:
        d = pickle.loads(pickle.dumps(getattr(st, name)))
        assert d.name == name and d.shapes == getattr(sp, name).shapes


def test_poisson_binom():
    p = rng.uniform(0, 1, 30)
    k = np.arange(-1, 32)
    for method in ["pmf", "cdf", "sf"]:
        np.testing.assert_allclose(values(getattr(st.poisson_binom, method)(k, p)),
                                   getattr(sp.poisson_binom, method)(k, p), atol=1e-13)
    rows = rng.uniform(0, 1, (3, 4))
    np.testing.assert_allclose(values(st.poisson_binom.mean(rows)), sp.poisson_binom.mean(rows))
    np.testing.assert_allclose(values(st.poisson_binom(rows).pmf(2)), sp.poisson_binom(rows).pmf(2))


def test_subclasses():
    class Triangle(st.rv_continuous):
        def _pdf(self, x, c):
            return nm.where(x < c, 2 * x / c, 2 * (1 - x) / (1 - c))

    class Theirs(sp.rv_continuous):
        def _pdf(self, x, c):
            return np.where(x < c, 2 * x / c, 2 * (1 - x) / (1 - c))

    ours, theirs = Triangle(a=0, b=1), Theirs(a=0, b=1)
    assert ours.shapes == "c"
    for method in ["pdf", "cdf", "sf"]:
        np.testing.assert_allclose(values(getattr(ours, method)([0.1, 0.5, 0.9], 0.3)),
                                   getattr(theirs, method)([0.1, 0.5, 0.9], 0.3), rtol=1e-8)
    np.testing.assert_allclose(float(ours.ppf(0.4, 0.3)), theirs.ppf(0.4, 0.3), rtol=1e-8)
    np.testing.assert_allclose(float(ours.var(0.3)), theirs.var(0.3), rtol=1e-8)
    np.testing.assert_allclose(float(ours.entropy(0.3)), theirs.entropy(0.3), rtol=1e-8)
    np.testing.assert_allclose(float(ours.expect(lambda x: x * x, args=(0.3,))),
                               theirs.expect(lambda x: x * x, args=(0.3,)), rtol=1e-8)
    assert 0 < float(ours.rvs(0.3, random_state=1)) < 1

    class Die(st.rv_discrete):
        def _pmf(self, k):
            return nm.full(k.shape, 1 / 6)

    die = Die(a=1, b=6)
    np.testing.assert_allclose(values(die.cdf([1, 3, 6])), [1 / 6, 0.5, 1.0])
    assert float(die.ppf(0.5)) == 3 and float(die.mean()) == pytest.approx(3.5)

    loaded = st.rv_discrete(values=([1, 2, 5], [0.2, 0.3, 0.5]))
    theirs = sp.rv_discrete(values=([1, 2, 5], [0.2, 0.3, 0.5]))
    for method, x in [("pmf", [1, 3, 5]), ("cdf", [0, 2, 9]), ("ppf", [0.1, 0.4, 1.0])]:
        np.testing.assert_allclose(values(getattr(loaded, method)(x)), getattr(theirs, method)(x))
    assert float(loaded.mean()) == theirs.mean() and float(loaded.entropy()) == pytest.approx(theirs.entropy())


def test_histogram():
    data = rng.normal(size=1000)
    histogram = np.histogram(data, bins=30)
    ours = st.rv_histogram(nm.histogram(nm.asarray(data.tolist()), bins=30), density=False)
    theirs = sp.rv_histogram(histogram, density=False)
    x = np.linspace(-4, 4, 41)
    for method in ["pdf", "cdf", "sf"]:
        np.testing.assert_allclose(values(getattr(ours, method)(x)), getattr(theirs, method)(x), atol=1e-12)
    np.testing.assert_allclose(values(ours.ppf([0.01, 0.5, 0.99])), theirs.ppf([0.01, 0.5, 0.99]))
    np.testing.assert_allclose([float(ours.mean()), float(ours.var()), float(ours.entropy())],
                               [theirs.mean(), theirs.var(), theirs.entropy()])


def test_expect():
    for name, shapes in [("norm", ()), ("gamma", (2.0,)), ("poisson", (3.5,)), ("skellam", (3.0, 4.0))]:
        ours, theirs = getattr(st, name), getattr(sp, name)
        got = ours.expect(lambda x: x * x, args=shapes, loc=1, lb=0, ub=8, conditional=True)
        want = theirs.expect(lambda x: x * x, args=shapes, loc=1, lb=0, ub=8, conditional=True)
        np.testing.assert_allclose(float(got), want, rtol=1e-8)


FITTED = [("norm", ()), ("expon", ()), ("uniform", ()), ("gamma", (2.5,)), ("beta", (2.0, 3.0)),
          ("lognorm", (0.6,)), ("weibull_min", (1.8,)), ("gumbel_r", ()), ("gumbel_l", ()), ("halfnorm", ()),
          ("laplace", ()), ("logistic", ()), ("pareto", (2.5,)), ("rayleigh", ()), ("cauchy", ()), ("t", (5.0,)),
          ("truncnorm", (-1.0, 2.0)), ("halfcauchy", ()), ("halflogistic", ()), ("invgauss", (0.5,)),
          ("loglaplace", (3.0,)), ("powerlaw", (1.7,)), ("powerlaw", (0.6,)), ("reciprocal", (0.5, 4.0)),
          ("truncpareto", (1.8, 5.3)), ("genextreme", (-0.1,)), ("nakagami", (2.0,)), ("invweibull", (4.0,)),
          ("trapezoid", (0.2, 0.8)), ("skewcauchy", (0.4,)), ("truncweibull_min", (2.5, 0.25, 1.75))]
# What is fixed for a second fit, of what each distribution allows.
FIXED = [{}, {"floc": 0.0}, {"fscale": 2.0}]


@pytest.mark.parametrize("name, shapes", FITTED, ids=ids(FITTED))
def test_fit(name, shapes):
    ours, theirs = getattr(st, name), getattr(sp, name)
    data = theirs.rvs(*shapes, loc=0.5, scale=2.0, size=300, random_state=np.random.default_rng(3))
    for fixed in FIXED:
        kwds = dict(fixed)
        if kwds.get("floc") == 0.0:
            # The data must be in the support.
            kwds["floc"] = 0.0 if data.min() > 0 else float(data.min()) - 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                want = theirs.fit(data, **kwds)
            except (ValueError, RuntimeError) as error:
                with pytest.raises((ValueError, RuntimeError)) as raised:
                    ours.fit(data.tolist(), **kwds)
                assert type(raised.value).__name__ == type(error).__name__
                continue
            got = ours.fit(data.tolist(), **kwds)
        # Both solve for the least of the same function, which the data may hardly determine.
        ours_value, their_value = theirs.nnlf([float(v) for v in got], data), theirs.nnlf(want, data)
        assert ours_value <= their_value + 1e-6 * abs(their_value), (fixed, got, want)


def test_fit_by_moments():
    data = sp.gamma.rvs(2.0, size=200, random_state=np.random.default_rng(3))
    got = st.gamma.fit(data.tolist(), method="mm")
    np.testing.assert_allclose([float(v) for v in got], sp.gamma.fit(data, method="mm"), rtol=1e-4)


def test_not_yet():
    with pytest.raises(ValueError):
        st.norm.fit([1.0, np.nan])


def test_shapes_far_out():
    """Against sums and integrals with 40 digits or more."""
    np.testing.assert_allclose(values(st.chi.stats(300, moments="k")), 8.374911606132644e-06, rtol=1e-6)
    np.testing.assert_allclose(values(st.truncnorm.stats(30, 40, moments="mvsk")),
                               [30.033259667433676, 0.001103771511890091, 1.993417152142681, 5.947524020636318],
                               rtol=1e-9)
    np.testing.assert_allclose(values(st.truncnorm.stats(1e5, 2e5, moments="v")), 1e-10, rtol=1e-6)
    # Too long to sum on one side of the mean, so the other is summed.
    assert float(st.betabinom.cdf(1, 1e10, 1e-10, 300)) == pytest.approx(0.999999998367338, rel=1e-8)
    assert np.isnan(st.binom.pmf(1, 2.5, 0.5)) and np.isnan(st.binom.logcdf(5, 1, 2))


def test_tails_and_single_points():
    """Against sums with 60 digits."""
    for k, p in [(20, 1e-10), (3, 0.5), (500, 0.999)]:
        got = float(st.logser.sf(k, p))
        direct = -sum(p**j / j for j in range(k + 1, k + 40000)) / np.log1p(-p)
        assert got == pytest.approx(direct, rel=1e-9, abs=0), (k, p)
    assert float(st.logser.isf(1e-300, 1e-10)) == 30
    assert float(st.hypergeom.isf(0.5, 20, 20, 0)) == 0 and float(st.hypergeom.ppf(0.5, 20, 20, 3)) == 3


def test_what_scipys_tests_found():
    assert float(st.beta.pdf(0, 1, 5)) == 5 and float(st.beta.pdf(1, 5, 1)) == 5
    np.testing.assert_allclose(float(st.zipfian.sf(9998, 3.5, 10000)), 1.775352757966365e-14, rtol=1e-14)
    assert float(st.skellam.cdf(0, 1, 4820232647677555.0)) == 1 and float(st.norm.moment(4)) == 3
    with pytest.raises(NotImplementedError):
        st.norm.logcdf(1 + 1e-10j)


@pytest.mark.parametrize("p", [1e-9, 0.001, 0.3, 0.999])
def test_geom_quantiles(p):
    k = np.arange(1.0, 30.0)
    cdf, sf = np.array(st.geom.cdf(nm.asarray(k), p).tolist()), st.geom.sf(nm.asarray(k), p)
    # Where ``cdf`` tells a number from the one before it, and from 1, the quantiles give it back.
    apart = (np.diff(cdf, prepend=0.0) > 1e-15) & (cdf < 1.0)
    np.testing.assert_array_equal(np.array(st.geom.ppf(nm.asarray(cdf), p).tolist())[apart], k[apart])
    np.testing.assert_array_equal(np.array(st.geom.isf(sf, p).tolist())[apart], k[apart])
    assert st.geom.ppf(0.5, 1.0) == st.geom.isf(0.5, 1.0) == 1.0


def test_wallenius_parameters_that_change():
    # The last table is kept; it must not serve other parameters.
    odds = nm.asarray([0.5, 2.0, 0.5, 2.0])
    got = st.nchypergeom_wallenius.pmf(7, 30, 12, 15, odds).tolist()
    ref = sp.nchypergeom_wallenius.pmf(7, 30, 12, 15, np.array(odds.tolist()))
    np.testing.assert_allclose(got, ref, rtol=1e-9)


@pytest.mark.parametrize("name, shapes", [("dlaplace", (0.8,)), ("skellam", (15, 8)),
                                          ("nchypergeom_fisher", (140, 80, 60, 0.5))])
def test_isf_of_a_probability_next_to_1(name, shapes):
    q = [1 - 1e-16, 0.9, 0.5 + 1e-12]
    np.testing.assert_array_equal(getattr(st, name).isf(q, *shapes), getattr(sp, name).isf(q, *shapes))


def test_quantiles_of_exact_probabilities():
    # P(X <= 5) is 638/1024, which the sum that computes it misses by two units of the last place.
    assert st.nbinom.ppf(0.623046875, 5, 0.5) == 5
    assert st.nbinom.isf(1 - 0.623046875, 5, 0.5) == 5


@pytest.mark.parametrize("name", ["gumbel_r", "gumbel_l"])
def test_gumbel_fit_of_one_value(name):
    np.testing.assert_allclose(getattr(st, name).fit([2.0]), getattr(sp, name).fit([2.0]))


@pytest.mark.parametrize("name, shapes", [c[:2] for c in CONTINUOUS], ids=ids(CONTINUOUS))
def test_quantiles_at_the_ends(name, shapes):
    d = getattr(st, name)
    low, high = (float(v) for v in d.support(*shapes))
    q = [0.0, 1e-300, 1e-17, 0.5, 1 - 1e-16, 1.0]
    up, down = values(d.ppf(q, *shapes)), values(d.isf(q, *shapes))
    for quantiles in (up, down):
        assert not np.isnan(quantiles).any()
        assert ((quantiles >= low - 1e-12 * abs(low)) & (quantiles <= high + 1e-12 * abs(high))).all()
    assert up[0] == low and up[-1] == high
    for rising in (up, down[::-1]):
        finite = np.where(np.isfinite(rising), np.abs(rising), 0.0)
        assert (rising[1:] >= rising[:-1] - 1e-9 * finite[1:]).all()


def test_far_tails():
    """Against values with 50 digits, where SciPy subtracts from 1 or takes the logarithm of 0."""
    np.testing.assert_allclose(float(st.fisk.sf(501.5, 3.1)), 4.257553288003811e-09, rtol=1e-12)
    np.testing.assert_allclose(float(st.mielke.sf(501.5, 10.4, 4.6)), 8.570954621889336e-13, rtol=1e-12)
    np.testing.assert_allclose(float(st.moyal.logpdf(-10.0)), -11009.151835936564, rtol=1e-12)
    assert float(st.exponweib.ppf(1 - 1e-16, 2.9, 1.95)) < 10 and float(st.genlogistic.ppf(1e-300, 0.41)) < -1000


def test_von_mises():
    x = np.linspace(-9, 9, 37)
    for kappa in (0.0, 0.5, 4.0, 40.0):
        for method in ("pdf", "cdf"):
            np.testing.assert_allclose(values(getattr(st.vonmises, method)(x, kappa)),
                                       getattr(sp.vonmises, method)(x, kappa), rtol=1e-12, atol=1e-12, err_msg=method)
        q = np.array([0.001, 0.3, 0.5, 0.999])
        np.testing.assert_allclose(values(st.vonmises_line.ppf(q, kappa)), sp.vonmises_line.ppf(q, kappa), rtol=1e-9,
                                   atol=1e-12)
        np.testing.assert_allclose(float(st.vonmises.entropy(kappa)), sp.vonmises.entropy(kappa), rtol=1e-12)
    drawn = st.vonmises.rvs(2.0, loc=1.0, size=20, random_state=nm.random.default_rng(7))
    want = sp.vonmises.rvs(2.0, loc=1.0, size=20, random_state=np.random.default_rng(7))
    np.testing.assert_allclose(values(drawn), want, rtol=1e-12)
    data = sp.vonmises.rvs(3.0, loc=0.5, size=200, random_state=np.random.default_rng(3))
    np.testing.assert_allclose([float(v) for v in st.vonmises.fit(data.tolist())], sp.vonmises.fit(data), rtol=1e-8)


@pytest.mark.parametrize("alpha, beta", [(1.8, -0.5), (1.0, 0.7), (0.6, 0.9), (1.3, 1.0)])
def test_levy_stable(alpha, beta):
    q = np.array([0.05, 0.3, 0.5, 0.95])
    for parameterization in ("S1", "S0"):
        st.levy_stable.parameterization = sp.levy_stable.parameterization = parameterization
        try:
            x = sp.levy_stable.ppf(q, alpha, beta, loc=1.5, scale=2.0)
            for method in ("pdf", "cdf"):
                got = values(getattr(st.levy_stable, method)(x, alpha, beta, loc=1.5, scale=2.0))
                want = getattr(sp.levy_stable, method)(x, alpha, beta, loc=1.5, scale=2.0)
                np.testing.assert_allclose(got, want, rtol=1e-8, err_msg=(method, parameterization))
            # SciPy's quantile of an index of 1 leaves out the shift that its distribution function makes.
            ours = st.levy_stable.ppf(q, alpha, beta, loc=1.5, scale=2.0)
            np.testing.assert_allclose(values(st.levy_stable.cdf(ours, alpha, beta, loc=1.5, scale=2.0)), q, rtol=1e-9)
            drawn = st.levy_stable.rvs(alpha, beta, scale=2.0, size=10, random_state=nm.random.default_rng(7))
            want = sp.levy_stable.rvs(alpha, beta, scale=2.0, size=10, random_state=np.random.default_rng(7))
            np.testing.assert_allclose(values(drawn), want, rtol=1e-10)
        finally:
            st.levy_stable.parameterization = sp.levy_stable.parameterization = "S1"
    frozen = st.levy_stable(alpha, beta)
    assert frozen.parameterization == "S1" and float(frozen.cdf(0.5)) == float(st.levy_stable.cdf(0.5, alpha, beta))


def test_levy_stable_far_tails():
    """SciPy gives 0 and 1 here; the tail is near ``sin(pi a / 2) gamma(a) / pi (1 -+ b) x**-a``."""
    for x, value in [(-300.0, float(st.levy_stable.cdf(-300.0, 1.8, -0.5))),
                     (300.0, float(st.levy_stable.sf(300.0, 1.8, -0.5)))]:
        tail = np.sin(np.pi * 0.9) * 0.9313837709802427 / np.pi * (1.5 if x < 0 else 0.5) * abs(x) ** -1.8
        np.testing.assert_allclose(value, tail, rtol=0.01)


def test_studentized_range():
    x = [0.5, 2.0, 4.0, 8.0]
    for k, df in [(3.0, 10.0), (10.0, 3.0), (2.0, np.inf)]:
        for method in ("pdf", "cdf", "sf"):
            got = values(getattr(st.studentized_range, method)(x, k, df))
            want = getattr(sp.studentized_range, method)(x, k, df)
            np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-10, err_msg=method)
    np.testing.assert_allclose(float(st.studentized_range.ppf(0.95, 3, 10)), 3.8767767, rtol=1e-6)
    np.testing.assert_allclose(float(st.studentized_range.mean(3, 10)), sp.studentized_range.mean(3, 10), rtol=1e-8)


def censored(cls, kind, data):
    """The data with a part of it censored, as a ``CensoredData`` of the class ``cls``."""
    def values(x):
        return x.tolist()

    if kind == "right":
        return cls.right_censored(values(np.minimum(data, 6.0)), values(data > 6.0))
    if kind == "left":
        return cls.left_censored(values(np.maximum(data, 1.0)), values(data < 1.0))
    return cls.interval_censored(values(np.floor(data)), values(np.ceil(data)))


# ``sciers.stats.CensoredData`` comes with the survival functions; the fits take SciPy's alike.
CENSORED = getattr(st, "CensoredData", sp.CensoredData)


@pytest.mark.parametrize("name, shapes", [("norm", ()), ("weibull_min", (1.8,)), ("gamma", (2.5,)),
                                          ("lognorm", (0.6,)), ("expon", ())])
@pytest.mark.parametrize("kind", ["right", "left", "interval"])
def test_censored_fit(name, shapes, kind):
    data = getattr(sp, name).rvs(*shapes, loc=0.5, scale=2.0, size=200, random_state=np.random.default_rng(3))
    kwds = {} if name == "norm" else {"floc": 0.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = getattr(st, name).fit(censored(CENSORED, kind, data), **kwds)
        want = getattr(sp, name).fit(censored(sp.CensoredData, kind, data), **kwds)
    np.testing.assert_allclose([float(v) for v in got], want, rtol=1e-3, atol=1e-3)


def test_censored_fit_of_data_without_censoring():
    data = sp.norm.rvs(size=50, random_state=np.random.default_rng(3))
    got = st.norm.fit(CENSORED(data.tolist()))
    np.testing.assert_allclose([float(v) for v in got], sp.norm.fit(data), rtol=1e-12)
    with pytest.raises(ValueError, match="MLE"):
        st.norm.fit(CENSORED(data.tolist()), method="mm")


def test_tails_and_special_shapes():
    """Values that lose their digits, or their value, unless computed on their own side."""
    np.testing.assert_allclose(st.invgauss.logcdf(0.0005, 1), sp.invgauss.logcdf(0.0005, 1), rtol=1e-12)
    np.testing.assert_allclose(st.invgauss.logsf(0.001, 1), np.log1p(-sp.invgauss.cdf(0.001, 1)), rtol=1e-12)
    # 1 - exp(-13^2 / 1.8e10), the limit for many points.
    np.testing.assert_allclose(st.ksone.cdf(2e-9, 1e9), -np.expm1(-13.0**2 / 1.8e10), rtol=1e-13)
    # The integral of the density to 30 digits; SciPy's own distribution function gives 5.81e-11.
    np.testing.assert_allclose(st.norminvgauss.sf(1500, 0.1, 0.09), 6.354357899116774e-11, rtol=1e-10)
    np.testing.assert_allclose(st.levy_stable.cdf([-1.0, 3.0], 1, 1), st.landau.cdf([-1.0, 3.0]), rtol=0)
    np.testing.assert_allclose(st.levy_stable.pdf(-3.0, 1, -1), st.landau.pdf(3.0), rtol=0)
    np.testing.assert_allclose(st.argus.sf(0.5, 1e-6), 0.75**1.5 * (1 + 0.3 * (0.5e-6)**2), rtol=1e-15)
    # The variance near chi = 0, from the series of the mean.
    np.testing.assert_allclose(st.argus.var(1e-6), sp.argus.var(1e-6), rtol=1e-13)
    assert np.isnan(st.nct.mean(0.9, 0.3))
    assert np.array(st.skewnorm.pdf(0.3, 0)) == np.array(st.norm.pdf(0.3))
    assert st.norminvgauss.isf(st.norminvgauss.sf(0.0, 1, 0.5), 1, 0.5) == 0.0


@pytest.mark.parametrize("kappa", [1e300, np.inf])
def test_von_mises_sample_of_huge_concentration(kappa):
    # The legacy sampler, as NumPy's, draws here without end.
    assert np.abs(np.array(st.vonmises.rvs(kappa, size=5, random_state=1))).max() < 1e-100


@pytest.mark.parametrize("name, args", [("binom", (40, 0.3)), ("zipf", (2.5,)), ("hypergeom", (60, 20, 30))])
def test_many_whole_numbers_as_one_at_a_time(name, args):
    # More elements than values between the least and the greatest are looked up in a table.
    k = np.random.default_rng(0).integers(-3, 50, 400).astype(float)
    for arrays in [k, k + 2.0**53, np.append(k, [np.nan, 4.5]), np.append(k, [np.inf, 1e300]), np.full(20, 7.0)]:
        for method in ["pmf", "logpmf", "cdf", "sf"]:
            f = getattr(getattr(st, name), method)
            np.testing.assert_array_equal(np.asarray(f(arrays, *args)), [float(f(x, *args)) for x in arrays])


def test_argus_variance_of_large_shapes():
    # The first two by mpmath, the last is the leading term.
    chi = [20.5, 99.0, 1e9]
    np.testing.assert_allclose(np.asarray(st.argus.var(chi)), [8.595994653240714e-06, 1.5623277006064666e-08, 1.5e-36], rtol=2e-14)


def test_distribution_functions_next_to_mpmath():
    for name, args, x, value in [
        ("vonmises", (0.01,), -3.0, 0.02231112902359461), ("vonmises", (2.0,), -1.0, 0.11042226304496347),
        ("vonmises", (2.0,), -3.1, 0.0003932261765160266), ("vonmises", (30.0,), -0.2, 0.13808334207034237),
        ("vonmises", (30.0,), -1.5, 5.6734083068591233e-14), ("vonmises", (400.0,), -0.1, 0.022829043464344292),
        ("nct", (5, 1), 0.3, 0.23837455910414587), ("nct", (5, 1), 2.5, 0.8634436555970015),
        ("nct", (30, 0.1), 1.0, 0.8117639058623531), ("nct", (3, 4), 6.0, 0.7088361923334823),
    ]:
        assert float(getattr(st, name).cdf(x, *args)) == pytest.approx(value, rel=2e-14, abs=0), (name, args, x)
