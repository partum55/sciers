"""``sciers.stats.contingency`` against ``scipy.stats.contingency``."""

import numers as nm
import numpy as np
import pytest
from sciers.stats import contingency as O
from scipy.stats import contingency as S

TABLES = [[[10, 3], [2, 15]], [[0, 5], [7, 3]], [[5, 0], [3, 7]], [[1000, 1], [2, 900]], [[0, 0], [1, 2]]]


def close(ours, theirs, rtol=1e-9):
    ours = np.asarray(ours.tolist() if hasattr(ours, "tolist") else ours)
    np.testing.assert_allclose(ours, np.asarray(theirs), rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("table", TABLES)
@pytest.mark.parametrize("kind", ["conditional", "sample"])
def test_odds_ratio(table, kind):
    ours, theirs = O.odds_ratio(nm.asarray(table), kind=kind), S.odds_ratio(np.asarray(table), kind=kind)
    close(ours.statistic, theirs.statistic)
    for alternative in ["two-sided", "less", "greater"]:
        close(ours.confidence_interval(0.9, alternative), theirs.confidence_interval(0.9, alternative), rtol=1e-7)


@pytest.mark.parametrize("counts", [(27, 122, 44, 487), (0, 5, 3, 9), (3, 9, 0, 5), (0, 4, 0, 6)])
def test_relative_risk(counts):
    ours, theirs = O.relative_risk(*counts), S.relative_risk(*counts)
    close(ours.relative_risk, theirs.relative_risk)
    close(ours.confidence_interval(0.9), theirs.confidence_interval(0.9))


def test_margins_expected_and_association():
    table = np.arange(1, 25).reshape((2, 3, 4))
    for ours, theirs in zip(O.margins(nm.asarray(table.tolist())), S.margins(table), strict=True):
        close(ours, theirs)
    close(O.expected_freq(nm.asarray(table.tolist())), S.expected_freq(table))
    for method in ["cramer", "tschuprow", "pearson"]:
        close(O.association(nm.asarray(table[0].tolist()), method=method), S.association(table[0], method=method))


@pytest.mark.parametrize("levels", [None, [None, [0, 1, 2, 3]], [["b", "a"], [3, 1]]])
@pytest.mark.parametrize("sparse", [False, True])
def test_crosstab(levels, sparse):
    a = ["a", "b", "a", "a", "c", "b"]
    b = [1, 3, 1, 2, 3, 3]
    ours, theirs = O.crosstab(a, b, levels=levels, sparse=sparse), S.crosstab(a, b, levels=levels, sparse=sparse)
    for mine, other in zip(ours.elements, theirs.elements, strict=True):
        assert np.asarray(mine).tolist() == np.asarray(other).tolist()
    count, other = ours.count, theirs.count
    if sparse:
        count, other = count.toarray(), other.toarray()
    assert count.tolist() == other.tolist()


def test_refused():
    with pytest.raises(TypeError):
        O.crosstab()
    with pytest.raises(ValueError, match="same length"):
        O.crosstab([1, 2], [1])
    with pytest.raises(ValueError, match="integers"):
        O.odds_ratio([[1.5, 2], [3, 4]])
    with pytest.raises(TypeError, match="exposed_cases"):
        O.relative_risk(1.5, 2, 1, 2)


def test_crosstab_gives_the_values_as_a_tuple():
    assert type(O.crosstab([1, 2], [3, 4]).elements) is tuple
