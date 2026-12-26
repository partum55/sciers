"""The mask of a masked array survives the functions of every element."""

import pickle

import numers as nm
import numpy as np
import pytest
from sciers import special
from sciers import stats as O


def test_mask_is_kept():
    x = nm.ma.array([0.0, 1.0, 2.0], mask=[0, 1, 0])
    for found in (special.erf(x), special.stdtr(nm.asarray([3.0, 4.0, 5.0]), x), special.betainc(2.0, x + 1, 0.5)):
        assert nm.ma.getmaskarray(found).tolist() == [False, True, False]
    assert special.erf(x[1]) is nm.ma.masked
    assert not nm.ma.isMaskedArray(special.erf(nm.asarray([1.0])))


@pytest.mark.parametrize("name, args", [
    ("gmean", ()), ("hmean", ()), ("pmean", (2,)), ("sem", ()), ("zscore", ()), ("iqr", ()), ("variation", ()),
    ("trim_mean", (0.1,)), ("anderson", ()), ("cumfreq", ()), ("relfreq", ()),
])
def test_masked_arrays_of_numpy_and_numers_hide_their_values(name, args):
    seen = [0.3, 0.1, 0.7, 0.45, 0.2, 0.9, 0.55, 0.35]
    data, mask = [*seen, 50.0, 70.0], [False] * len(seen) + [True, True]
    kwargs = {"method": "interpolate"} if name == "anderson" else {}

    def first(result):
        if name.endswith("freq"):
            result = result[0]
        elif name == "anderson":
            result = result.statistic
        elif name == "zscore":
            result = result[: len(seen)]  # the hidden values stay hidden after them
        return np.ravel(np.asarray(result.tolist(), dtype=float))

    expected = first(getattr(O, name)(nm.asarray(seen), *args, **kwargs))
    for x in (np.ma.array(data, mask=mask), nm.ma.array(data, mask=mask)):
        got = first(getattr(O, name)(x, *args, **kwargs))
        np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_obrientransform_leaves_what_is_masked_out():
    seen = [1.0, 2, 4, 8, 9]
    got = O.obrientransform(np.ma.array([*seen, 100.0], mask=[0] * len(seen) + [1]))[0]
    np.testing.assert_allclose(np.asarray(got.compressed().tolist()), np.asarray(O.obrientransform(seen)[0].tolist()))


def test_mstats_of_a_masked_array_that_masks_nothing():
    assert O.mstats.rankdata(np.ma.array([3.0, 1, 2])).tolist() == [3.0, 1.0, 2.0]


def test_wrapped_functions_pickle():
    for function in (O.gmean, O.mstats.gmean, O.mstats.rankdata, O.ttest_ind):
        assert pickle.loads(pickle.dumps(function)) is function


@pytest.mark.parametrize("call", [
    lambda g: O.bootstrap(([1.0, 2, 3, 5],), np.mean, rng=g, n_resamples=30).standard_error,
    lambda g: O.permutation_test(([1.0, 2, 3], [4.0, 5, 9]), lambda x, y: x.mean() - y.mean(), rng=g,
                                 n_resamples=10).pvalue,
    lambda g: O.qmc.Sobol(d=2, rng=g).random(4),
    lambda g: O.Normal().sample((3,), rng=g),
], ids=["bootstrap", "permutation_test", "Sobol", "Normal"])
def test_generator_of_numpy(call):
    """It seeds ours, so the same seed gives the same."""
    one, two = (np.asarray(call(np.random.default_rng(5)).tolist()) for _ in range(2))
    np.testing.assert_array_equal(one, two)
