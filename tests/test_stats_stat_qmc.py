"""``sciers.stats.qmc`` against ``scipy.stats.qmc``: the same points for the same seed."""

import copy
import pickle
import warnings

import numers as nm
import numpy as np
import pytest
from sciers.stats import qmc as O
from scipy.stats import qmc as S


def close(ours, theirs, rtol=1e-12, atol=1e-14):
    np.testing.assert_allclose(np.asarray(ours.tolist()), theirs, rtol=rtol, atol=atol)


@pytest.mark.parametrize("make", [
    lambda m: m.Sobol(3, seed=5),
    lambda m: m.Sobol(3, rng=5),
    lambda m: m.Sobol(40, scramble=False),
    lambda m: m.Sobol(7, bits=64, rng=1),
    lambda m: m.Sobol(5, bits=8, rng=1),
    lambda m: m.Halton(4, seed=2),
    lambda m: m.Halton(30, rng=2),
    lambda m: m.Halton(3, scramble=False),
    lambda m: m.LatinHypercube(3, rng=7),
    lambda m: m.LatinHypercube(3, scramble=False, seed=7),
    lambda m: m.LatinHypercube(2, optimization="random-cd", rng=3),
    lambda m: m.Halton(2, optimization="random-cd", seed=3),
    lambda m: m.PoissonDisk(2, radius=0.2, rng=4),
    lambda m: m.PoissonDisk(3, radius=0.4, hypersphere="surface", rng=4, l_bounds=[-1, 0, 0], u_bounds=[1, 2, 1]),
])
def test_engines(make):
    ours, theirs = make(O), make(S)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in [1, 5, 16]:
            close(ours.random(n), theirs.random(n))
        ours.fast_forward(3)
        if isinstance(theirs, S.Sobol) and theirs.bits > 32:
            theirs.random(3)  # SciPy's fast_forward raises ValueError for 33 bits and more.
        else:
            theirs.fast_forward(3)
        close(ours.random(4), theirs.random(4))
        ours.reset()
        theirs.reset()
        close(ours.random(6), theirs.random(6))
        assert ours.num_generated == theirs.num_generated


def test_more_engines():
    close(O.LatinHypercube(4, strength=2, rng=1).random(9), S.LatinHypercube(4, strength=2, rng=1).random(9))
    close(O.PoissonDisk(2, radius=0.3, rng=1).fill_space(), S.PoissonDisk(2, radius=0.3, rng=1).fill_space())
    close(O.Sobol(3, rng=1).random_base2(4), S.Sobol(3, rng=1).random_base2(4))
    close(O.Sobol(2, rng=1).integers([0, 5], u_bounds=[3, 9], n=8), S.Sobol(2, rng=1).integers([0, 5], u_bounds=[3, 9], n=8))
    for transform in (True, False):
        arguments = {"cov": [[2.0, 0.5], [0.5, 1.0]], "inv_transform": transform, "rng": 8}
        close(O.MultivariateNormalQMC([1.0, -1.0], **arguments).random(8),
              S.MultivariateNormalQMC([1.0, -1.0], **arguments).random(8), rtol=1e-9)
    close(O.MultinomialQMC([0.2, 0.3, 0.5], 64, rng=9).random(3), S.MultinomialQMC([0.2, 0.3, 0.5], 64, rng=9).random(3))


@pytest.mark.parametrize("method", ["CD", "WD", "MD", "L2-star"])
def test_discrepancy(method):
    sample = np.random.default_rng(1).random((37, 4))
    for iterative in (False, True):
        ours = O.discrepancy(nm.asarray(sample), method=method, iterative=iterative, workers=2)
        np.testing.assert_allclose(ours, S.discrepancy(sample, method=method, iterative=iterative), rtol=1e-10)


def test_other_measures():
    sample = np.random.default_rng(2).random((30, 3))
    mine = nm.asarray(sample)
    for method in ["mindist", "mst"]:
        np.testing.assert_allclose(O.geometric_discrepancy(mine, method=method),
                                   S.geometric_discrepancy(sample, method=method), rtol=1e-12)
    new = np.array([0.1, 0.9, 0.5])
    start = S.discrepancy(sample, iterative=True)
    np.testing.assert_allclose(O.update_discrepancy(nm.asarray(new), mine, start),
                               S.update_discrepancy(new, sample, start), rtol=1e-12)
    np.testing.assert_allclose(O.update_discrepancy(nm.asarray(new), mine, start),
                               O.discrepancy(nm.asarray(np.vstack([sample, new]))), rtol=1e-9)
    close(O.scale(mine, -1, [1, 2, 3]), S.scale(sample, -1, [1, 2, 3]))


def test_more_points_than_the_sequence_has():
    with pytest.raises(ValueError, match="At most"):
        O.Sobol(2).random_base2(10**18)


@pytest.mark.parametrize("make", [
    lambda: O.Sobol(3, rng=1), lambda: O.Sobol(3, bits=64, rng=1), lambda: O.Halton(3, rng=1),
    lambda: O.LatinHypercube(3, rng=1), lambda: O.LatinHypercube(3, rng=1, optimization="random-cd"),
    lambda: O.PoissonDisk(2, rng=1), lambda: O.MultivariateNormalQMC([0, 0], rng=1),
    lambda: O.MultinomialQMC([0.5, 0.5], 4, rng=1)])
def test_engines_pickle_and_copy(make):
    """A copy of an engine goes on with the same points."""
    engine = make()
    engine.random(4)
    pickled, copied = pickle.loads(pickle.dumps(engine)), copy.deepcopy(engine)
    expected = engine.random(8).tolist()
    assert pickled.random(8).tolist() == expected
    assert copied.random(8).tolist() == expected
