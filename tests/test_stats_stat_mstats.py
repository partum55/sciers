"""``sciers.stats.mstats`` against ``scipy.stats.mstats``."""

import warnings

import numers as nm
import numpy as np
import pytest
from sciers.stats import mstats as O
from scipy.stats import mstats as S

RNG = np.random.default_rng(1234)


def sample(n, ties=False, seed=0):
    rng = np.random.default_rng([n, seed])
    x = rng.integers(0, 6, n).astype(float) if ties else rng.normal(size=n)
    return np.ma.array(x, mask=rng.random(n) < 0.15)


X, Y, Z = sample(40), sample(40, seed=1), sample(40, seed=2)
T, U, V = sample(40, ties=True), sample(40, ties=True, seed=1), sample(40, ties=True, seed=2)
TABLE = np.ma.array(RNG.normal(size=(12, 3)), mask=RNG.random((12, 3)) < 0.1)
GRID = np.ma.array(RNG.integers(0, 5, size=(9, 4)).astype(float), mask=RNG.random((9, 4)) < 0.1)


def theirs(a):
    return a


def ours(a):
    if isinstance(a, np.ma.MaskedArray):
        return nm.ma.array(nm.asarray(a.data), mask=nm.asarray(np.ma.getmaskarray(a)))
    return nm.asarray(a) if isinstance(a, np.ndarray) else a


def plain(x):
    """A result of either library as nested lists and numbers, what is masked as None."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    if isinstance(x, (np.ma.MaskedArray, nm.ma.MaskedArray)):
        values = np.asarray(x.data.tolist() if isinstance(x, nm.ma.MaskedArray) else x.data, dtype=float)
        hidden = x.mask.tolist()
        return np.ma.array(values, mask=hidden).tolist()
    return x.tolist() if hasattr(x, "tolist") else x


def same(a, b, rtol):
    if isinstance(b, dict):
        assert a.keys() == b.keys()
        for k in b:
            same(a[k], b[k], rtol)
    elif isinstance(b, list):
        assert len(a) == len(b), (a, b)
        for u, v in zip(a, b, strict=True):
            same(u, v, rtol)
    elif b is None or a is None:
        assert a is None and b is None, (a, b)
    else:
        assert a == pytest.approx(b, rel=rtol, abs=1e-12, nan_ok=True)


CASES = [
    ("argstoarray", ([1, 2, 3], [4, 5]), {}),
    ("find_repeats", (T,), {}),
    ("count_tied_groups", (T,), {"use_missing": True}),
    ("rankdata", (T,), {}),
    ("rankdata", (GRID,), {"axis": 0, "use_missing": True}),
    ("rankdata", (GRID,), {}),
    ("mode", (GRID,), {}),
    ("mode", (GRID,), {"axis": None}),
    ("msign", (X,), {}),
    ("pearsonr", (X, Y), {}),
    ("spearmanr", (X, Y), {}),
    ("spearmanr", (T, U), {"alternative": "less"}),
    ("spearmanr", (TABLE,), {"axis": 0}),
    ("kendalltau", (X, Y), {}),
    ("kendalltau", (T, U), {}),
    ("kendalltau", (T, U), {"use_ties": False, "alternative": "greater"}),
    ("kendalltau", (T, U), {"use_missing": True}),
    ("kendalltau", (X[:20], Y[:20]), {"method": "exact", "alternative": "less"}),
    ("kendalltau_seasonal", (GRID,), {}),
    ("pointbiserialr", (np.arange(40) % 3 == 0, X), {}),
    ("linregress", (X, Y), {}),
    ("linregress", (np.ma.vstack([X, Y]),), {}),
    ("theilslopes", (X, Y), {}),
    ("theilslopes", (X,), {"method": "joint", "alpha": 0.8}),
    ("siegelslopes", (X, Y), {}),
    ("sen_seasonal_slopes", (GRID,), {}),
    ("ttest_1samp", (X, 0.1), {}),
    ("ttest_1samp", (TABLE, 0.0), {"alternative": "less"}),
    ("ttest_ind", (X, Y), {}),
    ("ttest_ind", (TABLE, TABLE + 1), {"equal_var": False}),
    ("ttest_rel", (X, Y), {"alternative": "greater"}),
    ("mannwhitneyu", (T, U), {}),
    ("mannwhitneyu", (X, Y), {"use_continuity": False}),
    ("kruskal", (T, U, V), {}),
    ("ks_1samp", (X.compressed(), lambda x: 1 / (1 + np.e ** -x)), {"alternative": "g"}),
    ("ks_2samp", (X.compressed(), Y.compressed()), {}),
    ("kstest", (X.compressed(), "norm"), {}),
    ("trima", (T,), {"limits": (1, 4), "inclusive": (False, True)}),
    ("trimr", (X,), {"limits": (0.1, 0.2)}),
    ("trimr", (GRID,), {"limits": (0.1, 0.2), "inclusive": (False, False), "axis": 0}),
    ("trim", (X,), {"limits": (0.2, 0.2), "relative": True}),
    ("trimboth", (X,), {}),
    ("trimtail", (X,), {"tail": "right"}),
    ("trimmed_mean", (X,), {}),
    ("trimmed_var", (X,), {"ddof": 1}),
    ("trimmed_std", (GRID,), {"axis": 0}),
    ("trimmed_stde", (X.compressed(),), {}),
    ("trimmed_stde", (TABLE.data,), {"axis": 0, "limits": (0.2, 0.1)}),
    ("tmean", (X,), {"limits": (-1, 1)}),
    ("tvar", (X,), {}),
    ("tvar", (X,), {"limits": (-1, 1)}),
    ("tmin", (TABLE, -1), {}),
    ("tmax", (TABLE, 1), {"inclusive": False}),
    ("tsem", (X,), {}),
    ("tsem", (X,), {"limits": (-1, 1)}),
    ("winsorize", (X.compressed(),), {"limits": (0.1, 0.2)}),
    ("winsorize", (TABLE.data,), {"limits": 0.2, "axis": 0, "inclusive": (False, False)}),
    ("moment", (TABLE,), {"moment": 3}),
    ("moment", (X,), {"moment": [1, 2, 4]}),
    ("variation", (TABLE,), {}),
    ("skew", (TABLE,), {}),
    ("skew", (X,), {"bias": False}),
    ("kurtosis", (TABLE,), {"bias": False}),
    ("kurtosis", (X,), {"fisher": False}),
    ("describe", (TABLE,), {}),
    ("describe", (X,), {"axis": None, "bias": False, "ddof": 1}),
    ("skewtest", (X,), {}),
    ("skewtest", (TABLE,), {"alternative": "less"}),
    ("kurtosistest", (X,), {}),
    ("normaltest", (X,), {}),
    ("mquantiles", (X,), {}),
    ("mquantiles", (TABLE,), {"axis": 0, "prob": [0.1, 0.9], "limit": (-1, 1)}),
    ("scoreatpercentile", (TABLE, 30), {}),
    ("plotting_positions", (X,), {}),
    ("obrientransform", (X, Y), {}),
    ("sem", (TABLE,), {}),
    ("f_oneway", (X, Y, Z), {}),
    ("friedmanchisquare", (T, U, V), {}),
    ("brunnermunzel", (X, Y), {}),
    ("brunnermunzel", (T, U), {"alternative": "less", "distribution": "normal"}),
    ("hdquantiles", (X,), {"prob": [0, 0.3, 1]}),
    ("hdquantiles", (TABLE,), {"axis": 0, "var": True}),
    ("hdmedian", (X,), {}),
    ("hdquantiles_sd", (X,), {}),
    ("trimmed_mean_ci", (X.compressed(),), {}),
    ("mjci", (X,), {}),
    ("mquantiles_cimj", (X,), {}),
    ("median_cihs", (X,), {}),
    ("compare_medians_ms", (X, Y), {}),
    ("idealfourths", (X,), {}),
    ("rsh", (X,), {"points": [0, 1]}),
    ("rsh", (X,), {}),
    ("gmean", (np.ma.abs(X) + 1,), {}),
    ("hmean", (np.ma.abs(X) + 1,), {}),
    ("zscore", (X,), {}),
    ("zmap", (Y, X), {}),
    ("chisquare", (np.ma.abs(T) + 1,), {}),
]


def call(module, convert, name, args, kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"), nm.errstate(all="ignore"):
            return getattr(module, name)(*[convert(a) for a in args], **{k: convert(v) for k, v in kwargs.items()})


@pytest.mark.parametrize("name,args,kwargs", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_as_scipy(name, args, kwargs):
    same(plain(call(O, ours, name, args, kwargs)), plain(call(S, theirs, name, args, kwargs)), 1e-10)


def test_every_name():
    assert sorted(O.__all__) == sorted(S.__all__)
    assert {c[0] for c in CASES} | {"ks_twosamp", "kruskalwallis", "meppf", "ttest_onesamp"} >= set(S.__all__)


def test_what_is_masked_stays_out():
    """Where SciPy lets masked values into the result."""
    x = nm.ma.array([1.0, 2.0, 3.0, 4.0, 5.0], mask=[0, 0, 0, 0, 1])
    assert O.winsorize(x, (0.25, 0.25)).compressed().tolist() == [2.0, 2.0, 3.0, 3.0]
    assert O.winsorize(x, (0.25, 0.25)).mask.tolist() == [False, False, False, False, True]
    assert O.trimmed_stde(x, (0.2, 0.2)) == O.trimmed_stde(x.compressed(), (0.2, 0.2))
    assert O.tvar(nm.ma.array([1.0, 2.0, 3.0])) == 1.0


def test_edges():
    hidden = nm.ma.array([1.0, 2.0, 3.0], mask=True)
    assert O.pearsonr(hidden, hidden) == (nm.ma.masked, nm.ma.masked)
    assert [v.tolist() for v in O.mode(hidden)] == [[0.0], [0.0]]
    with pytest.warns(RuntimeWarning, match="identical"):
        O.theilslopes([0, 1], [0, 0])


def test_degenerate():
    """Quotients that are not defined are masked, as ``numpy.ma`` has them, and not numbers."""
    huge = nm.arange(25) * 1e300
    with nm.errstate(all="ignore"):
        assert O.skew(huge).mask and O.kurtosis(huge).mask
        assert O.tsem([]) is nm.ma.masked and O.sem([]) is nm.ma.masked
    assert O.mjci([2.0] * 25).tolist() == [0.0, 0.0, 0.0]
    assert O.rankdata(3.0).tolist() == [1.0]
    with pytest.raises(ValueError, match="integers"):
        O.moment([1.0, 2.0], float("inf"))
    assert O.sen_seasonal_slopes([1.0, 2.0]).intra_slope.mask.all()


def test_nan_of_winsorize():
    x = nm.asarray([1.0, float("nan"), 3.0, 2.0, 4.0])
    assert O.winsorize(x, (0.2, 0.2), nan_policy="omit").compressed().tolist()[0] == 2.0
    with pytest.raises(ValueError, match="nan"):
        O.winsorize(x, (0.2, 0.2), nan_policy="raise")
