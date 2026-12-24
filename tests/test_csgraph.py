"""``sciers.sparse.csgraph`` against ``scipy.sparse.csgraph``."""

# `agree` calls its lambdas at once, so they see the variables of their loop.
# ruff: noqa: B023, BLE001

import warnings

import numers as nm
import numpy as np
import pytest
import sciers.sparse as ss
import sciers.sparse.csgraph as ours
import scipy.sparse as sp
import scipy.sparse.csgraph as theirs


def plain(x):
    """A result as NumPy arrays, whichever library made it."""
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    if hasattr(x, "toarray"):
        return [x.format, plain(x.toarray()), x.nnz]
    return x if isinstance(x, str) else np.asarray(x)


def same(a, b):
    a, b = plain(a), plain(b)
    if isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    elif isinstance(a, str) or isinstance(b, str):
        assert str(a) == str(b)
    else:
        assert a.shape == b.shape, (a, b)
        if a.dtype.kind in "iub" and b.dtype.kind in "iub":
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def outcome(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return "ok", f()
        except Exception as e:
            return "error", type(e).__name__


def agree(f, g):
    a, b = outcome(f), outcome(g)
    assert a[0] == b[0], (a, b)
    if a[0] == "ok":
        same(a[1], b[1])
    else:
        assert a[1] == b[1]


def graphs(seed, low=1, high=9, zeros=True, square=True):
    """Random graphs as the three arrays of CSR: any weight, edges of length zero and empty rows included."""
    rng = np.random.default_rng(seed)
    for _ in range(40):
        n = int(rng.integers(1, 9))
        m = n if square else int(rng.integers(1, 9))
        stored = rng.random((n, m)) < rng.choice([0.1, 0.3, 0.7])
        data = rng.integers(low, high, stored.sum()).astype(float)
        if zeros and data.size:
            data[rng.random(data.size) < 0.1] = 0
        rows, cols = np.nonzero(stored)
        indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n))]).astype(np.int32)
        yield rng, (data, cols.astype(np.int32), indptr), (n, m)


def pair(arrays, shape, fmt="csr"):
    a = ss.csr_array(tuple(nm.asarray(v.copy()) for v in arrays), shape=shape)
    b = sp.csr_array(tuple(v.copy() for v in arrays), shape=shape)
    return a.asformat(fmt), b.asformat(fmt)


PATHS = ["dijkstra", "bellman_ford", "johnson", "floyd_warshall", "shortest_path"]


@pytest.mark.parametrize("name", PATHS)
@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("unweighted", [False, True])
def test_shortest_paths(name, directed, unweighted):
    for _, arrays, shape in graphs(1):
        a, b = pair(arrays, shape)
        agree(lambda: getattr(ours, name)(a, directed=directed, unweighted=unweighted, return_predecessors=True),
              lambda: getattr(theirs, name)(b, directed=directed, unweighted=unweighted, return_predecessors=True))


@pytest.mark.parametrize("name", ["bellman_ford", "johnson", "floyd_warshall", "shortest_path"])
@pytest.mark.parametrize("directed", [True, False])
def test_negative_weights(name, directed):
    for _, arrays, shape in graphs(2, low=-2, high=12):
        a, b = pair(arrays, shape)
        agree(lambda: getattr(ours, name)(a, directed=directed, return_predecessors=True),
              lambda: getattr(theirs, name)(b, directed=directed, return_predecessors=True))


@pytest.mark.parametrize("name", PATHS[:3])
def test_from_chosen_sources(name):
    for rng, arrays, shape in graphs(3):
        a, b = pair(arrays, shape, fmt=rng.choice(["csr", "csc", "coo", "lil"]))
        n = shape[0]
        for indices in [int(rng.integers(-n, n)), [0, n - 1, 0], np.arange(n).reshape(1, n)]:
            agree(lambda: getattr(ours, name)(a, indices=indices, return_predecessors=True),
                  lambda: getattr(theirs, name)(b, indices=indices, return_predecessors=True))


@pytest.mark.parametrize("directed", [True, False])
def test_dijkstra_limit_and_nearest_source(directed):
    for rng, arrays, shape in graphs(4):
        a, b = pair(arrays, shape)
        n = shape[0]
        kwargs = {"directed": directed, "indices": [0, int(rng.integers(n))], "return_predecessors": True}
        agree(lambda: ours.dijkstra(a, limit=7, **kwargs), lambda: theirs.dijkstra(b, limit=7, **kwargs))
        agree(lambda: ours.dijkstra(a, min_only=True, **kwargs), lambda: theirs.dijkstra(b, min_only=True, **kwargs))


def test_dijkstra_from_many_sources_on_threads():
    rng = np.random.default_rng(5)
    a = sp.random_array((600, 600), density=0.02, rng=rng, format="csr")
    b = ss.csr_array((nm.asarray(a.data), nm.asarray(a.indices), nm.asarray(a.indptr)), shape=a.shape)
    same(ours.dijkstra(b, return_predecessors=True), theirs.dijkstra(a, return_predecessors=True))


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("low", [0, -2])
def test_yen(directed, low):
    for rng, arrays, shape in graphs(6, low=low, high=9):
        a, b = pair(arrays, shape)
        n = shape[0]
        source, sink = int(rng.integers(n)), int(rng.integers(n))
        if not arrays[0].size:  # SciPy fails on a graph without edges
            assert ours.yen(a, source, sink, 6).size == (source == sink)
            continue
        agree(lambda: ours.yen(a, source, sink, 6, directed=directed, return_predecessors=True),
              lambda: theirs.yen(b, source, sink, 6, directed=directed, return_predecessors=True))


@pytest.mark.parametrize("name", ["breadth_first_order", "depth_first_order", "breadth_first_tree",
                                  "depth_first_tree"])
@pytest.mark.parametrize("directed", [True, False])
def test_traversals(name, directed):
    for rng, arrays, shape in graphs(7):
        a, b = pair(arrays, shape)
        start = int(rng.integers(shape[0]))
        agree(lambda: getattr(ours, name)(a, start, directed=directed),
              lambda: getattr(theirs, name)(b, start, directed=directed))


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("connection", ["weak", "strong"])
def test_connected_components(directed, connection):
    for seed in (8, 9):
        for _, arrays, shape in graphs(seed):
            a, b = pair(arrays, shape)
            agree(lambda: ours.connected_components(a, directed=directed, connection=connection),
                  lambda: theirs.connected_components(b, directed=directed, connection=connection))


def test_long_path_does_not_overflow_the_stack():
    n = 200_000
    a = ss.diags_array(nm.ones(n - 1), offsets=1, format="csr")
    assert ours.connected_components(a, connection="strong")[0] == n
    assert ours.depth_first_order(a, 0)[0].size == n


def test_minimum_spanning_tree():
    for _, arrays, shape in graphs(10, high=4):
        a, b = pair(arrays, shape)
        agree(lambda: ours.minimum_spanning_tree(a), lambda: theirs.minimum_spanning_tree(b))


def cuthill_mckee(g):
    """The reverse Cuthill-McKee order of a symmetric CSR matrix, nodes of equal degree by their number."""
    rows = [g.indices[g.indptr[i]:g.indptr[i + 1]].tolist() for i in range(g.shape[0])]
    degree = [len(row) + (i in row) for i, row in enumerate(rows)]
    order = []
    for seed in sorted(range(len(rows)), key=degree.__getitem__):
        if seed in order:
            continue
        order.append(seed)
        for node in (order[i] for i in range(len(order) - 1, len(rows)) if i < len(order)):
            order += sorted([j for j in rows[node] if j not in order], key=degree.__getitem__)
    return order[::-1]


@pytest.mark.parametrize("symmetric_mode", [True, False])
def test_reverse_cuthill_mckee(symmetric_mode):
    # SciPy's order of nodes of equal degree is that of NumPy's unstable sort, which differs between processors.
    for _, arrays, shape in graphs(11, zeros=False):
        a, b = pair(arrays, shape)
        if symmetric_mode:
            a, b = (a + a.T).tocsr(), (b + b.T).tocsr()
            expected = cuthill_mckee(b)
        else:
            expected = cuthill_mckee((b + b.T).tocsr())
        assert ours.reverse_cuthill_mckee(a, symmetric_mode).tolist() == expected


def test_reverse_cuthill_mckee_without_ties_is_scipys():
    path = sp.csr_array(np.array([[1.0, 1, 0, 0], [1, 1, 1, 1], [0, 1, 1, 1], [0, 1, 1, 0]]))
    a, b = pair((path.data, path.indices, path.indptr), path.shape)
    same(ours.reverse_cuthill_mckee(a, True), theirs.reverse_cuthill_mckee(b, True))


@pytest.mark.parametrize("method", ["dinic", "edmonds_karp"])
def test_maximum_flow(method):
    for rng, (data, indices, indptr), shape in graphs(12):
        a, b = pair((data.astype(np.int32), indices, indptr), shape)
        source, sink = int(rng.integers(shape[0])), int(rng.integers(shape[0]))
        kind = lambda f: (f.flow_value, f.flow)
        agree(lambda: kind(ours.maximum_flow(a, source, sink, method=method)),
              lambda: kind(theirs.maximum_flow(b, source, sink, method=method)))


def test_matchings_and_structural_rank():
    for _, arrays, shape in graphs(13, zeros=False, square=False):
        a, b = pair(arrays, shape)
        for perm_type in ["row", "column"]:
            agree(lambda: ours.maximum_bipartite_matching(a, perm_type),
                  lambda: theirs.maximum_bipartite_matching(b, perm_type))
        agree(lambda: ours.structural_rank(a), lambda: theirs.structural_rank(b))


@pytest.mark.parametrize("maximize", [False, True])
def test_min_weight_full_bipartite_matching(maximize):
    matched = 0
    for seed in (14, 15, 16):
        for _, arrays, shape in graphs(seed, low=-5, high=20, zeros=False, square=False):
            arrays = (np.where(arrays[0] == 0, 1, arrays[0]), *arrays[1:])
            a, b = pair(arrays, shape)
            agree(lambda: ours.min_weight_full_bipartite_matching(a, maximize),
                  lambda: theirs.min_weight_full_bipartite_matching(b, maximize))
            matched += outcome(lambda: theirs.min_weight_full_bipartite_matching(b, maximize))[0] == "ok"
    assert matched > 20


def dense(seed):
    rng = np.random.default_rng(seed)
    for _ in range(25):
        n = int(rng.integers(1, 7))
        g = np.where(rng.random((n, n)) < 0.5, rng.integers(1, 9, (n, n)), 0).astype(float)
        g[rng.random((n, n)) < 0.05] = np.inf
        g[rng.random((n, n)) < 0.05] = np.nan
        yield g


@pytest.mark.parametrize("kind", ["numpy", "numers", "list", "masked"])
def test_dense_graphs(kind):
    make = {"numpy": lambda g: g.copy(), "numers": nm.asarray, "list": lambda g: g.tolist(),
            "masked": lambda g: np.ma.masked_array(g, mask=g == 0)}[kind]  # SciPy fails without a mask array
    for g in dense(17):
        for name in ["dijkstra", "floyd_warshall", "shortest_path", "minimum_spanning_tree"]:
            if name == "minimum_spanning_tree" and kind == "masked":
                continue
            agree(lambda: getattr(ours, name)(make(g)), lambda: getattr(theirs, name)(make(g)))


@pytest.mark.parametrize("null_value", [0, np.nan, np.inf, None, 3])
def test_conversions(null_value):
    for g in dense(18):
        agree(lambda: ours.csgraph_from_dense(g, null_value=null_value),
              lambda: theirs.csgraph_from_dense(g, null_value=null_value))
        a, b = ours.csgraph_from_dense(g), theirs.csgraph_from_dense(g)
        fill = 0 if null_value is None else null_value
        same(ours.csgraph_to_dense(a, null_value=fill), theirs.csgraph_to_dense(b, null_value=fill))
    masked = np.ma.masked_values([[0, 2], [3, 0]], 0)
    same(ours.csgraph_from_masked(masked), theirs.csgraph_from_masked(masked))


@pytest.mark.parametrize("directed", [True, False])
def test_paths_from_predecessors(directed):
    for _, arrays, shape in graphs(19, zeros=False):
        a, b = pair(arrays, shape)
        pred = theirs.shortest_path(b, directed=directed, return_predecessors=True)[1]
        agree(lambda: ours.construct_dist_matrix(a, pred, directed=directed),
              lambda: theirs.construct_dist_matrix(b, pred, directed=directed))
        agree(lambda: ours.reconstruct_path(a, pred[0], directed=directed),
              lambda: theirs.reconstruct_path(b, pred[0], directed=directed))


@pytest.mark.parametrize("normed", [False, True])
@pytest.mark.parametrize("symmetrized", [False, True])
def test_laplacian(normed, symmetrized):
    for _, arrays, shape in graphs(20, low=0):
        for fmt in ["csr", "coo", "dia", "lil", None]:
            a, b = pair(arrays, shape, fmt or "csr")
            if fmt is None:
                a, b = a.toarray(), b.toarray()
            for axis in [False, True]:
                kwargs = {"normed": normed, "return_diag": True, "symmetrized": symmetrized, "use_out_degree": axis}
                agree(lambda: ours.laplacian(a, **kwargs), lambda: theirs.laplacian(b, **kwargs))


def test_empty_graphs():
    for n in [0, 1, 3]:
        a, b = ss.csr_array((n, n)), sp.csr_array((n, n))
        if n == 0:  # SciPy fails to reorder nothing
            assert ours.reverse_cuthill_mckee(a).size == 0
        else:
            agree(lambda: ours.reverse_cuthill_mckee(a), lambda: theirs.reverse_cuthill_mckee(b))
        for name in ["dijkstra", "bellman_ford", "johnson", "floyd_warshall", "shortest_path",
                     "connected_components", "minimum_spanning_tree", "structural_rank",
                     "maximum_bipartite_matching", "min_weight_full_bipartite_matching", "laplacian"]:
            agree(lambda: getattr(ours, name)(a), lambda: getattr(theirs, name)(b))


def test_wrong_input():
    a, b = ss.csr_array((3, 4)), sp.csr_array((3, 4))
    for name in ["dijkstra", "connected_components", "minimum_spanning_tree", "laplacian"]:
        agree(lambda: getattr(ours, name)(a), lambda: getattr(theirs, name)(b))
    a, b = ss.csr_array((3, 3), dtype=nm.int32), sp.csr_array((3, 3), dtype=np.int32)
    for args in [(0, 0), (0, 3), (-1, 1)]:
        agree(lambda: ours.maximum_flow(a, *args), lambda: theirs.maximum_flow(b, *args))
    agree(lambda: ours.dijkstra(a, indices=3), lambda: theirs.dijkstra(b, indices=3))
    agree(lambda: ours.dijkstra(a, limit=-1), lambda: theirs.dijkstra(b, limit=-1))
    agree(lambda: ours.connected_components(a, connection="x"), lambda: theirs.connected_components(b, connection="x"))
    agree(lambda: ours.reverse_cuthill_mckee(a.toarray()), lambda: theirs.reverse_cuthill_mckee(b.toarray()))


def test_repeated_entries():
    """One edge stored several times: added up for weights, and no search runs out of room."""
    indices = nm.asarray(np.concatenate([np.zeros(50), [0, 1, 2], [2, 2, 0]]).astype(np.int32))
    indptr = nm.asarray(np.array([0, 50, 53, 56], dtype=np.int32))
    g = ss.csr_array((nm.ones(56), indices, indptr), shape=(3, 3))
    assert ours.structural_rank(g) == 3
    once = g.copy()
    once.sum_duplicates()
    same(ours.min_weight_full_bipartite_matching(g), ours.min_weight_full_bipartite_matching(once))
    assert ours.depth_first_order(g, 0)[0].tolist() == [0]


@pytest.mark.parametrize("kw", [{"indices": 0}, {}, {"indices": [0, 1], "min_only": True}])
def test_dijkstra_on_a_negative_cycle(kw):
    """SciPy never returns from these."""
    graph = nm.asarray([[0, 1.0, 0], [0, 0, -2], [0.5, 0, 0]])
    with pytest.warns(UserWarning, match="negative weights"), pytest.raises(ours.NegativeCycleError):
        ours.dijkstra(ss.csr_array(graph), **kw)
