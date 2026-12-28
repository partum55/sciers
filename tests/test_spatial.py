"""``sciers.spatial`` against ``scipy.spatial``."""

import copy
import pickle
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.spatial as ss
import sciers.spatial.distance as sd
import scipy.spatial as sp
import scipy.spatial.distance as spd

RNG = np.random.default_rng(7)
A, B = RNG.normal(size=(23, 5)), RNG.normal(size=(17, 5))
TRUTH = RNG.integers(0, 2, (23, 9)).astype(bool)
W = RNG.uniform(0.1, 2, 5)
METRICS = ["braycurtis", "canberra", "chebyshev", "cityblock", "correlation", "cosine", "dice", "euclidean", "hamming",
           "jaccard", "jensenshannon", "mahalanobis", "minkowski", "rogerstanimoto", "russellrao", "seuclidean",
           "sokalsneath", "sqeuclidean", "yule"]
BOOLEAN = ["dice", "jaccard", "rogerstanimoto", "russellrao", "sokalsneath", "yule", "hamming"]
WEIGHTED = [m for m in METRICS if m not in ("jensenshannon", "mahalanobis", "seuclidean")]


def close(ours, theirs, tol=1e-12):
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours, theirs, rtol=tol, atol=tol)


def data(metric):
    if metric in BOOLEAN:
        return TRUTH, TRUTH[::2]
    if metric == "jensenshannon":
        return abs(A), abs(B)
    return A, B


@pytest.mark.parametrize("metric", METRICS)
def test_pdist_cdist(metric):
    a, b = data(metric)
    close(sd.pdist(a, metric), spd.pdist(a, metric))
    close(sd.cdist(a, b, metric), spd.cdist(a, b, metric))
    # The function of the metric, its name and SciPy's `test_` form agree.
    close(sd.cdist(a, b, getattr(sd, metric)), spd.cdist(a, b, metric), 1e-10)
    close(sd.pdist(a, "test_" + metric), spd.pdist(a, metric), 1e-10)


@pytest.mark.parametrize("metric", WEIGHTED)
def test_weights(metric):
    a, b = data(metric)
    w = RNG.uniform(0.1, 2, a.shape[1])
    close(sd.pdist(a, metric, w=w), spd.pdist(a, metric, w=w))
    close(sd.cdist(a, b, metric, w=w), spd.cdist(a, b, metric, w=w))
    close(getattr(sd, metric)(a[0], a[1], w=w), getattr(spd, metric)(a[0], a[1], w=w))


@pytest.mark.parametrize("metric", METRICS)
def test_pair(metric):
    a, _ = data(metric)
    extra = {"seuclidean": (W,), "mahalanobis": (np.eye(5) + 0.1,)}.get(metric, ())
    close(getattr(sd, metric)(a[0], a[1], *extra), getattr(spd, metric)(a[0], a[1], *extra))


def test_metric_arguments():
    for p in (0.3, 1, 1.5, 2, 3, np.inf):
        close(sd.pdist(A, "minkowski", p=p, w=W), spd.pdist(A, "minkowski", p=p, w=W))
    V, VI = W, np.eye(5) + 0.1
    close(sd.cdist(A, B, "se", V=V), spd.cdist(A, B, "se", V=V))
    close(sd.cdist(A, B, "mah", VI=VI), spd.cdist(A, B, "mah", VI=VI))
    close(sd.jensenshannon(abs(A[:17]), abs(B), base=2, axis=1), spd.jensenshannon(abs(A[:17]), abs(B), base=2, axis=1))
    mine = sd.pdist(A, lambda u, v: nm.sum(u * v))
    close(mine, spd.pdist(A, lambda u, v: np.sum(u * v)))
    out = nm.empty((23, 17))
    assert sd.cdist(A, B, out=out) is out
    close(out, spd.cdist(A, B))


@pytest.mark.parametrize("args", [
    ("cdist", A, B[:, :3]), ("cdist", A[0], B), ("pdist", A[0]), ("pdist", A, "nothing"), ("pdist", A, 3),
    ("pdist", A, "test_cos"), ("pdist", A, "euclidean", {"p": 3}), ("pdist", A, "cosine", {"w": -W}), ("pdist", A, "euclidean", {"w": W[:3]}), ("pdist", A[:4], "mahalanobis"),
    ("pdist", A, "seuclidean", {"V": np.ones((2, 2))}), ("pdist", A * 1j, "euclidean"),
    ("squareform", np.ones(5)), ("squareform", np.arange(9.0).reshape(3, 3)), ("num_obs_y", np.ones(0)),
    ("num_obs_dm", np.ones((2, 3))), ("sokalsneath", np.zeros(3), np.zeros(3)),
])
def test_errors(args):
    name, *args = args
    kwargs = args.pop() if isinstance(args[-1], dict) else {}
    with pytest.raises(Exception) as theirs:
        getattr(spd, name)(*args, **kwargs)
    with pytest.raises(theirs.type):
        getattr(sd, name)(*args, **kwargs)


def test_squareform_and_checks():
    for y in (spd.pdist(A), np.arange(6, dtype=np.int32), np.zeros(0)):
        square = sd.squareform(y)
        close(square, spd.squareform(y))
        assert square.dtype == y.dtype
        if y.size:
            close(sd.squareform(square), y)
    for y in (np.ones(3), np.ones(4), np.ones((3, 3))):
        assert sd.is_valid_y(y) == spd.is_valid_y(y)
    for d in (np.zeros((3, 3)), np.ones((3, 3)), np.triu(np.ones((3, 3)), 1), np.ones(3)):
        for tol in (0.0, 2.0):
            assert sd.is_valid_dm(d, tol=tol) == spd.is_valid_dm(d, tol=tol)
    assert sd.num_obs_y(np.ones(10)) == 5 and sd.num_obs_dm(np.zeros((4, 4))) == 4


def test_large_inputs_run_on_threads():
    a, b = RNG.normal(size=(700, 40)), RNG.normal(size=(500, 40))
    close(sd.cdist(a, b), spd.cdist(a, b))
    close(sd.pdist(a, "cosine"), spd.pdist(a, "cosine"))


def test_directed_hausdorff():
    for u, v in ((A, B), (B, A), (A, A)):
        ours, theirs = sd.directed_hausdorff(u, v), spd.directed_hausdorff(u, v)
        assert ours == pytest.approx(theirs, rel=1e-14)
    # With ties, the order of the search decides, and it is SciPy's.
    u = np.array([[0.0, 0], [1, 0], [0, 1], [1, 1]] * 3)
    for seed in range(5):
        assert sd.directed_hausdorff(u, u + 2, rng=seed) == spd.directed_hausdorff(u, u + 2, rng=seed)
        assert sd.directed_hausdorff(u, u + 2, seed) == spd.directed_hausdorff(u, u + 2, seed)


POINTS = RNG.uniform(0, 1, (400, 3))
GRID = np.array(np.meshgrid(*[np.arange(5.0) / 5] * 3)).reshape(3, -1).T
QUERIES = RNG.uniform(0, 1, (25, 3))


def trees(points, **options):
    return ss.cKDTree(points, **options), sp.cKDTree(points, **options)


def leaves(node, indices):
    """The splits of a tree and the points of every leaf, in any order."""
    if node.split_dim == -1:
        return [sorted(indices[node.start_idx:node.end_idx].tolist())]
    return [(node.split_dim, node.split), *leaves(node.lesser, indices), *leaves(node.greater, indices)]


def rows(found):
    """The entries of a structured array of distances, by pair."""
    order = np.lexsort((np.asarray(found["j"]), np.asarray(found["i"])))
    return [np.asarray(found[field])[order] for field in ("i", "j", "v")]


@pytest.mark.parametrize("options", [
    {}, {"leafsize": 1}, {"balanced_tree": False, "compact_nodes": False}, {"boxsize": 1.0},
    {"leafsize": 3, "boxsize": [1.0, 0.0, 2.0]},
])
@pytest.mark.parametrize("points", [POINTS, GRID, np.repeat(GRID[:3], 30, axis=0)], ids=["random", "grid", "repeated"])
def test_tree(points, options):
    ours, theirs = trees(points, **options)
    # The order within a leaf, and so which of equally near points comes first, may differ.
    assert leaves(ours.tree, ours.indices) == leaves(theirs.tree, theirs.indices)
    assert ours.size == theirs.size
    for p in (1, 1.5, 2, np.inf):
        for k, eps, bound in ((1, 0, np.inf), (7, 0, np.inf), ([2, 5], 0.5, np.inf), (500, 0, 0.3)):
            d, i = ours.query(QUERIES, k, eps=eps, p=p, distance_upper_bound=bound)
            d2, i2 = theirs.query(QUERIES, k, eps=eps, p=p, distance_upper_bound=bound)
            close(d, d2)
            assert i.shape == i2.shape
            if points is POINTS:
                close(i, i2)
        for eps in (0, 0.5):
            found = ours.query_ball_point(QUERIES, 0.3, p=p, eps=eps)
            assert found == theirs.query_ball_point(QUERIES, 0.3, p=p, eps=eps).tolist()
        close(ours.query_ball_point(QUERIES, 0.4, p=p, return_length=True),
              theirs.query_ball_point(QUERIES, 0.4, p=p, return_length=True))
        assert ours.query_pairs(0.2, p=p) == theirs.query_pairs(0.2, p=p)
        pairs = ours.query_pairs(0.2, p=p, eps=0.3, output_type="ndarray")
        reference = theirs.query_pairs(0.2, p=p, eps=0.3, output_type="ndarray")
        assert sorted(pairs.tolist()) == sorted(reference.tolist())

        others, theirs_others = trees(QUERIES, **options)
        assert ours.query_ball_tree(others, 0.3, p=p) == theirs.query_ball_tree(theirs_others, 0.3, p=p)
        found = ours.sparse_distance_matrix(others, 0.3, p=p, output_type="ndarray")
        reference = theirs.sparse_distance_matrix(theirs_others, 0.3, p=p, output_type="ndarray")
        for a, b in zip(rows(found), rows(reference)):
            close(a, b)
        assert ours.sparse_distance_matrix(others, 0.3, p=p, output_type="dict").keys() == set(
            zip(reference["i"].tolist(), reference["j"].tolist()))

        r = [0.1, 0.4, 0.2, 0.4, 3]
        close(ours.count_neighbors(others, r, p=p), theirs.count_neighbors(theirs_others, r, p=p))
        close(ours.count_neighbors(others, sorted(r), p=p, cumulative=False),
              theirs.count_neighbors(theirs_others, sorted(r), p=p, cumulative=False))
        w, w2 = RNG.uniform(size=len(points)), RNG.uniform(size=len(QUERIES))
        for weights in ((w, w2), (None, w2), (w, None)):
            close(ours.count_neighbors(others, r, p=p, weights=weights),
                  theirs.count_neighbors(theirs_others, r, p=p, weights=weights), 1e-10)
    assert ours.count_neighbors(ours, 0.2) == theirs.count_neighbors(theirs, 0.2)


def test_tree_results():
    tree, theirs = ss.KDTree(POINTS), sp.KDTree(POINTS)
    d, i = tree.query(POINTS[3])
    assert (d, int(i)) == (0.0, 3) and isinstance(i, nm.generic)
    assert sorted(tree.query_ball_point(POINTS[3], 0.2)) == sorted(theirs.query_ball_point(POINTS[3], 0.2))
    assert tree.query_ball_point(QUERIES.reshape(5, 5, 3), 0.1) == theirs.query_ball_point(
        QUERIES.reshape(5, 5, 3), 0.1).tolist()
    assert tree.query(QUERIES.reshape(5, 5, 3), 2)[0].shape == (5, 5, 2)
    assert (tree.n, tree.m, tree.leafsize, tree.size) == (theirs.n, theirs.m, theirs.leafsize, theirs.size)
    close(tree.data, POINTS)
    close(tree.maxes, theirs.maxes)
    close(tree.mins, theirs.mins)

    def walk(node):
        if isinstance(node, ss.KDTree.leafnode):
            return list(node.idx)
        assert isinstance(node, ss.KDTree.innernode) and node.children == node.less.children + node.greater.children
        return walk(node.less) + walk(node.greater)

    assert walk(tree.tree) == tree.indices.tolist()
    for again in (pickle.loads(pickle.dumps(tree)), copy.deepcopy(tree)):
        assert isinstance(again, ss.KDTree) and again.leafsize == 10
        close(again.query(QUERIES)[0], tree.query(QUERIES)[0])
    with pytest.raises(ValueError):
        tree.data[0, 0] = 1
    for bad in (lambda: tree.query(POINTS[:, :2]), lambda: tree.query(POINTS, p=0.5),
                lambda: tree.query([np.nan, 0, 0]), lambda: ss.KDTree(POINTS * np.inf),
                lambda: ss.KDTree(POINTS, boxsize=0.5), lambda: ss.KDTree(POINTS, leafsize=0),
                lambda: tree.query_pairs(1, output_type="list")):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(TypeError):
        ss.KDTree(POINTS * 1j)
    empty = ss.KDTree(np.zeros((0, 3)))
    assert empty.query([0, 0, 0]) == (np.inf, 0)


def test_rectangle():
    ours, theirs = ss.Rectangle([1, 2], [0, 5]), sp.Rectangle([1, 2], [0, 5])
    other, theirs_other = ss.Rectangle([4, 4], [3, 3]), sp.Rectangle([4, 4], [3, 3])
    assert ours.volume() == theirs.volume()
    for a, b in zip(ours.split(1, 3), theirs.split(1, 3)):
        close(a.mins, b.mins)
        close(a.maxes, b.maxes)
    for p in (1, 2, np.inf):
        for name in ("min_distance_point", "max_distance_point"):
            close(getattr(ours, name)([3, 1], p), getattr(theirs, name)([3, 1], p))
        for name in ("min_distance_rectangle", "max_distance_rectangle"):
            close(getattr(ours, name)(other, p), getattr(theirs, name)(theirs_other, p))


def test_procrustes():
    other = B[:, :3] @ np.array([[1.0, 2, 0], [0, 1, 0], [1, 0, 1]])
    for ours, theirs in zip(ss.procrustes(A[:17, :3], other), sp.procrustes(A[:17, :3], other)):
        close(ours, theirs)
    for bad in ((A, B), (A[0], A[0]), (np.ones((3, 2)), np.ones((3, 2))), (np.ones((0, 2)), np.ones((0, 2)))):
        with pytest.raises(ValueError):
            ss.procrustes(*bad)


def test_geometric_slerp():
    start, end = (v / np.linalg.norm(v) for v in RNG.normal(size=(2, 4)))
    t = np.linspace(-0.5, 1.5, 9)
    close(ss.geometric_slerp(start, end, t), sp.geometric_slerp(start, end, t))
    close(ss.geometric_slerp(start, end, 0.3), sp.geometric_slerp(start, end, 0.3))
    close(ss.geometric_slerp(start, start, t), sp.geometric_slerp(start, start, t))
    assert ss.geometric_slerp(start, end, []).shape == (0, 4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ss.geometric_slerp([1, 0], [-1, 0], t)
    assert "antipodes" in str(caught[0].message)
    with pytest.raises(ValueError):
        ss.geometric_slerp([2, 0], [1, 0], t)


@pytest.mark.parametrize("n", [1, 2, 15, 16, 17, 70])
def test_square_form(n):
    y = RNG.random(n * (n - 1) // 2)
    for v in (y, y.astype("f4"), np.concatenate((y, y))[::2][:len(y)] if n > 1 else y):
        square = sd.squareform(nm.asarray(v))
        assert square.dtype == v.dtype
        np.testing.assert_array_equal(np.asarray(square), spd.squareform(v))
        np.testing.assert_array_equal(np.asarray(sd.squareform(square)), v)


@pytest.mark.parametrize("metric", ["braycurtis", "canberra", "chebyshev", "hamming", "jaccard", "cityblock", "euclidean"])
@pytest.mark.parametrize("rows", range(1, 10))
def test_special_values_in_rows_taken_together(metric, rows):
    """Rows are taken four at a time; with weights of one, each pair goes alone and must give the same."""
    a = RNG.choice([0.0, 0.0, -0.0, 1.0, -1.5, np.inf, -np.inf, np.nan], (7, 3), p=[0.3, 0.2, 0.1, 0.2, 0.1, 0.04, 0.03, 0.03])
    b = RNG.choice([0.0, 1.0, -1.0, np.inf, np.nan], (rows, 3), p=[0.6, 0.2, 0.1, 0.05, 0.05])
    a[0], b[-1] = 0.0, 0.0  # 0 / 0
    one = np.ones(3)
    np.testing.assert_array_equal(np.asarray(sd.cdist(a, b, metric)), np.asarray(sd.cdist(a, b, metric, w=one)))
    np.testing.assert_array_equal(np.asarray(sd.pdist(b, metric)), np.asarray(sd.pdist(b, metric, w=one)))
    finite, c = np.nan_to_num(a, posinf=3.0, neginf=-3.0), np.nan_to_num(b, posinf=3.0)
    close(sd.cdist(finite, c, metric), spd.cdist(finite, c, metric))
