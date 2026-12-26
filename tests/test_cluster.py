"""``sciers.cluster`` against ``scipy.cluster``."""

import sys
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.cluster.hierarchy as h
import sciers.cluster.vq as v
import scipy.cluster.hierarchy as sh
import scipy.cluster.vq as sv
from scipy.spatial.distance import pdist

RNG = np.random.default_rng(11)
X = RNG.normal(size=(60, 4))
# Many equal distances, which is where the order of merges shows.
TIES = RNG.integers(0, 4, (50, 2)).astype(float)
METHODS = ["single", "complete", "average", "weighted", "centroid", "median", "ward"]


def close(ours, theirs, tol=1e-12):
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours, theirs, rtol=tol, atol=tol)


def same(ours, theirs):
    ours = np.asarray(ours)
    assert ours.dtype == theirs.dtype
    np.testing.assert_array_equal(ours, theirs)


def path(Z, data):
    """The sum of the distances between neighboring leaves."""
    order = sh.leaves_list(np.asarray(Z))
    return np.linalg.norm(np.diff(np.asarray(data)[order], axis=0), axis=1).sum()


def orders(node):
    """Every order of the leaves that swapping branches gives."""
    if node.is_leaf():
        return [[node.id]]
    left, right = orders(node.left), orders(node.right)
    return [a + b for a in left for b in right] + [b + a for a in left for b in right]


@pytest.mark.parametrize("method", METHODS)
def test_optimal_leaf_ordering_is_optimal(method):
    # SciPy's is not always: it does not trace back the neighbors that give each minimum.
    rng = np.random.default_rng(2)
    for n in range(2, 11):
        data = rng.integers(0, 6, (n, 2)).astype(float)
        Z = h.linkage(data, method)
        least = min(np.linalg.norm(np.diff(data[o], axis=0), axis=1).sum() for o in orders(sh.to_tree(np.asarray(Z))))
        ordered = h.optimal_leaf_ordering(Z, data)
        assert path(ordered, data) <= least + 1e-4
        assert sh.is_isomorphic(sh.fcluster(np.asarray(ordered), 3, "maxclust"),
                                sh.fcluster(np.asarray(Z), 3, "maxclust"))
        close(h.linkage(data, method, optimal_ordering=True), ordered)


@pytest.mark.parametrize("data", [X, TIES, X[:2], X[:3]], ids=["normal", "ties", "two", "three"])
@pytest.mark.parametrize("method", METHODS)
def test_linkage_and_what_reads_it(method, data):
    Z, expected = h.linkage(data, method), sh.linkage(data, method)
    close(Z, expected)
    close(getattr(h, method)(pdist(data)), expected)
    R = sh.inconsistent(expected)
    close(h.inconsistent(Z), R)
    for depth in (0, 1, 5, 1000):
        close(h.inconsistent(Z, depth), sh.inconsistent(expected, depth))
    close(h.cophenet(Z), sh.cophenet(expected))
    close(h.maxdists(Z), sh.maxdists(expected))
    close(h.maxinconsts(Z, R), sh.maxinconsts(expected, R))
    for column in range(4):
        close(h.maxRstat(Z, R, column), sh.maxRstat(expected, R, column))
    same(h.leaves_list(Z), sh.leaves_list(expected))
    ordered = h.optimal_leaf_ordering(Z, data)
    assert path(ordered, data) <= path(sh.optimal_leaf_ordering(expected, data), data) + 1e-4
    assert h.is_valid_linkage(Z) and h.is_monotonic(Z) == sh.is_monotonic(expected)
    assert h.num_obs_linkage(Z) == len(data) and h.correspond(Z, pdist(data))
    close(h.from_mlab_linkage(h.to_mlab_linkage(Z)), expected)


@pytest.mark.parametrize("method", METHODS)
def test_flat_clusters(method):
    Z = sh.linkage(TIES, method)
    monotonic = sh.maxdists(Z)
    for criterion, values in {"inconsistent": [0.0, 0.8, 1.2, 9.0], "distance": [0.0, 1.0, 1.5, 99.0],
                              "maxclust": [1, 2, 3.5, 7, 50, 99]}.items():
        for t in values:
            T = sh.fcluster(Z, t, criterion)
            same(h.fcluster(Z, t, criterion), T)
            nodes, numbers = sh.leaders(Z, T)
            ours = h.leaders(Z, T)
            same(ours[0], nodes)
            same(ours[1], numbers)
    for t in (0.0, 1.0, 1.5):
        same(h.fcluster(Z, t, "monocrit", monocrit=monotonic), sh.fcluster(Z, t, "monocrit", monocrit=monotonic))
    for t in (1, 4, 20):
        same(h.fcluster(Z, t, "maxclust_monocrit", monocrit=monotonic),
             sh.fcluster(Z, t, "maxclust_monocrit", monocrit=monotonic))
    same(h.fclusterdata(TIES, 1.0, method=method), sh.fclusterdata(TIES, 1.0, method=method))
    for kwargs in ({}, {"n_clusters": 4}, {"n_clusters": [1, 7, 0]}, {"n_clusters": 50}, {"height": 1.0}, {"height": [0.0, 99.0]}):
        same(h.cut_tree(Z, **kwargs), sh.cut_tree(Z, **kwargs))


def test_cut_tree_in_any_order():
    # SciPy leaves the column of all singletons zero unless it is the first.
    Z = sh.linkage(X, "average")
    same(h.cut_tree(Z, n_clusters=[1, 60]), np.column_stack([np.zeros(60, int), np.arange(60)]))


def test_tree():
    Z = sh.linkage(X, "average")
    root, nodes = h.to_tree(Z, rd=True)
    theirs, their_nodes = sh.to_tree(Z, rd=True)
    assert root.pre_order() == theirs.pre_order()
    assert [(n.id, n.count, n.dist) for n in nodes] == [(n.id, n.count, n.dist) for n in their_nodes]
    assert root > root.get_left() and not root.is_leaf() and nodes[0].is_leaf()


@pytest.mark.parametrize("kwargs", [
    {}, {"truncate_mode": "lastp", "p": 7, "show_contracted": True}, {"truncate_mode": "level", "p": 2},
    {"truncate_mode": "mtica", "p": 0}, {"count_sort": True}, {"count_sort": "descending"}, {"distance_sort": True},
    {"distance_sort": "descending"}, {"color_threshold": 0}, {"color_threshold": 1.5, "above_threshold_color": "k"},
    {"show_leaf_counts": False, "truncate_mode": "lastp", "p": 5}, {"get_leaves": True, "p": 1000},
    {"labels": [f"p{i}" for i in range(60)]}, {"leaf_label_func": lambda i: f"<{i}>"},
    {"link_color_func": lambda i: f"C{i % 3}"},
])
def test_dendrogram(kwargs):
    Z = sh.linkage(X, "complete")
    assert h.dendrogram(Z, no_plot=True, **kwargs) == sh.dendrogram(Z, no_plot=True, **kwargs)


@pytest.mark.parametrize("orientation", ["top", "bottom", "left", "right"])
def test_dendrogram_plot(orientation):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Z = sh.linkage(X, "ward")
    axes = plt.subplots(2)[1]
    for ax, dendrogram in zip(axes, (h.dendrogram, sh.dendrogram), strict=True):
        dendrogram(Z, truncate_mode="lastp", p=25, orientation=orientation, show_contracted=True, ax=ax)
    ours, theirs = axes
    assert ours.get_xlim() == theirs.get_xlim() and ours.get_ylim() == theirs.get_ylim()
    for axis in ("xaxis", "yaxis"):
        a, b = getattr(ours, axis).get_ticklabels(), getattr(theirs, axis).get_ticklabels()
        assert [(t.get_text(), t.get_size(), t.get_rotation()) for t in a] == [
            (t.get_text(), t.get_size(), t.get_rotation()) for t in b]
    assert len(ours.collections) == len(theirs.collections) and len(ours.artists) == len(theirs.artists)
    plt.close()


def test_dendrogram_without_matplotlib(monkeypatch):
    for name in ("matplotlib", "matplotlib.pylab", "matplotlib.collections", "matplotlib.patches"):
        monkeypatch.setitem(sys.modules, name, None)
    Z = h.linkage(X[:5])
    assert h.dendrogram(Z, no_plot=True)["leaves"]
    with pytest.raises(ImportError, match="no_plot=True"):
        h.dendrogram(Z)


@pytest.mark.parametrize("Z", [
    [[0, 1, 1.0, 2], [2, 3, 1.0, 3]], [[0, -1, 1.0, 2], [2, 3, 1.0, 3]], [[0, 1, -1.0, 2], [2, 3, 1.0, 3]],
    [[0, 1, 1.0, -2], [2, 3, 1.0, 3]], [[0, 1, 1.0, 9], [2, 3, 1.0, 3]], [[0, 3, 1.0, 2], [2, 1, 1.0, 3]],
    [[0, 1, 1.0, 2], [1, 3, 1.0, 3]],
])
def test_is_valid_linkage(Z):
    Z = np.asarray(Z, dtype=float)
    assert h.is_valid_linkage(Z) == sh.is_valid_linkage(Z)
    if not sh.is_valid_linkage(Z):
        with pytest.raises(ValueError) as expected:
            sh.is_valid_linkage(Z, throw=True, name="Z")
        with pytest.raises(ValueError) as raised:
            h.is_valid_linkage(Z, throw=True, name="Z")
        assert str(raised.value) == str(expected.value)
        with pytest.raises(ValueError):
            h.fcluster(Z, 1.0)


def test_is_isomorphic():
    assert h.is_isomorphic([1, 1, 2], [5, 5, 3]) and h.is_isomorphic([], [])
    assert not h.is_isomorphic([1, 2, 3, 4], [5, 6, 5, 6]) and not h.is_isomorphic([1, 1], [1, 2])


def test_disjoint_set():
    ours, theirs = h.DisjointSet(range(9)), sh.DisjointSet(range(9))
    for a, b in RNG.integers(0, 9, (12, 2)).tolist():
        assert ours.merge(a, b) == theirs.merge(a, b)
        assert ours[a] == theirs[a] and ours.subsets() == theirs.subsets() and ours.n_subsets == theirs.n_subsets


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("features", [1, 3, 8])
def test_vq(dtype, features):
    obs = (10 * RNG.normal(size=(40, features))).astype(dtype)
    book = obs[:5]
    for a, b in [(obs, book), (obs[:, 0], book[:, 0])]:
        (code, dist), (their_code, their_dist) = v.vq(a, b), sv.vq(a, b)
        same(code, their_code)
        assert np.asarray(dist).dtype == their_dist.dtype
        close(dist, their_dist, 1e-3 if dtype == np.float32 else 1e-6)
    close(v.whiten(obs), sv.whiten(obs), 1e-6 if dtype == np.float32 else 1e-12)


@pytest.mark.parametrize("seed", [0, 7, 2**70])
@pytest.mark.parametrize("data", [X, X[:, 0], X.astype(np.float32)], ids=["matrix", "vector", "float32"])
def test_kmeans(data, seed):
    for kwargs in ({"rng": seed}, {"seed": seed % 2**32}):
        (book, dist), (their_book, their_dist) = v.kmeans(data, 3, **kwargs), sv.kmeans(data, 3, **kwargs)
        close(book, their_book, 1e-5)
        close(dist, their_dist, 1e-5)
        assert np.asarray(book).dtype == their_book.dtype


@pytest.mark.parametrize("minit", ["random", "points", "++"])
@pytest.mark.parametrize("data", [X, X[:, 0]], ids=["matrix", "vector"])
def test_kmeans2(data, minit):
    for make in (lambda m: {"rng": 3}, lambda m: {"seed": 3}, lambda m: {"rng": m.random.default_rng(3)},
                 lambda m: {"seed": m.random.RandomState(3)}):
        centroid, label = v.kmeans2(data, 4, minit=minit, **make(nm))
        their_centroid, their_label = sv.kmeans2(data, 4, minit=minit, **make(np))
        close(centroid, their_centroid, 1e-10)
        same(label, their_label)
    # NumPy's generators do as well as those of numers.
    close(v.kmeans2(data, 4, minit=minit, rng=np.random.default_rng(3))[0], sv.kmeans2(data, 4, minit=minit, rng=3)[0],
          1e-10)


def test_global_seed():
    nm.random.seed(5)
    np.random.seed(5)
    close(v.kmeans(X, 3)[0], sv.kmeans(X, 3)[0], 1e-10)


def test_kmeans_leaves_the_guess_alone():
    guess = nm.asarray(X[:3].copy())
    book = v.kmeans(X, guess, thresh=np.inf)[0]
    book[0, 0] = 99.0
    np.testing.assert_array_equal(np.asarray(guess), X[:3])


def test_kmeans_empty_cluster():
    obs, book = np.array([[0.0], [1.0]]), np.array([[0.0], [100.0]])
    assert v.kmeans(obs, book)[0].shape == (1, 1)
    with pytest.warns(UserWarning, match="empty"):
        close(v.kmeans2(obs, book, iter=1)[0], [[0.5], [100.0]])
    with pytest.raises(v.ClusterError):
        v.kmeans2(obs, book, missing="raise")


@pytest.mark.parametrize("call", [
    lambda h, v: h.linkage([1.0, np.nan, 2.0]), lambda h, v: h.linkage(np.zeros(0)),
    lambda h, v: h.linkage(np.ones(3), "mean"), lambda h, v: h.linkage(np.ones((3, 2)), "ward", "cityblock"),
    lambda h, v: h.linkage(np.ones((2, 2, 2))), lambda h, v: h.linkage([0.0, 0.0, -1.0], "centroid"),
    lambda h, v: h.fcluster([[0, 1, 1.0, 2]], 1, "nearest"), lambda h, v: h.inconsistent([[0, 1, 1.0, 2]], -1),
    lambda h, v: v.kmeans(X, 0), lambda h, v: v.kmeans(X, 2.5), lambda h, v: v.kmeans(X, 61),
    lambda h, v: v.kmeans(X, 2, iter=0), lambda h, v: v.kmeans2(X, 0), lambda h, v: v.kmeans2(X, 2, minit="best"),
    lambda h, v: v.kmeans2(X, 2, missing="ignore"), lambda h, v: v.kmeans2(X, X[0]),
    lambda h, v: v.vq(X, X[:, :2]), lambda h, v: v.vq([[np.inf]], [[1.0]]),
])
def test_errors(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception) as expected:
            call(sh, sv)
        with pytest.raises(expected.type):
            call(h, v)


@pytest.mark.filterwarnings("ignore:.*will be removed:DeprecationWarning")
def test_py_vq():
    for obs, book in [(X, X[:7]), (X.astype(np.float32), X[:3]), (TIES, TIES[:9]), (X[:, 0], X[:4, 0]),
                      ([[1, 2], [3, 4]], [[1, 1]])]:
        for ours, theirs in zip(v.py_vq(obs, book), sv.py_vq(np.asarray(obs), np.asarray(book)), strict=True):
            close(ours, theirs)
            assert np.asarray(ours).dtype == theirs.dtype
    with pytest.raises(ValueError, match="same rank"):
        v.py_vq(X, X[0])
    with pytest.raises(ValueError, match="infs or NaNs"):
        v.py_vq([[np.nan]], [[1.0]])


def test_py_vq_is_deprecated():
    with pytest.warns(DeprecationWarning, match="vq"):
        v.py_vq(X, X[:2])
