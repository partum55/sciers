"""Shortest paths."""

__all__ = ["NegativeCycleError", "bellman_ford", "dijkstra", "floyd_warshall", "johnson", "shortest_path", "yen"]

import warnings

import numers as np

from ..._sciers import _csgraph as _c
from .._base import issparse
from .._sputils import safely_cast_index_arrays
from ._tools import as_masked
from ._validation import validate_graph

DTYPE = np.float64
ITYPE = np.int32


class NegativeCycleError(Exception):
    """
    Negative cycle in graph.

    Parameters
    ----------
    message : str
        Error message.
    """

    def __init__(self, message=''):
        Exception.__init__(self, message)


def _graph(csgraph, unweighted):
    """A CSR graph as the Rust routines take it, with indices that fit ``int32`` as SciPy asks."""
    indices, indptr = safely_cast_index_arrays(csgraph, ITYPE, msg="csgraph")
    data = np.ones(csgraph.data.shape) if unweighted else csgraph.data
    return (csgraph.shape, (1, 1), indptr, indices, data)


def _sources(indices, N):
    """The array of the start nodes, counted from the front."""
    indices[indices < 0] += N
    if np.any(indices < 0) or np.any(indices >= N):
        raise ValueError("indices out of range 0...N")
    return indices.tolist()


def _solved(result):
    if isinstance(result, int):
        raise NegativeCycleError(f"Negative cycle detected on node {result}")
    return result


def _dijkstra(search, *args):
    """A search by Dijkstra's algorithm, which finds a negative cycle where SciPy's never ends."""
    try:
        return search(*args)
    except ValueError as e:
        if "negative length" in str(e):
            raise NegativeCycleError("Negative cycle detected") from None
        raise


def shortest_path(csgraph, method='auto', directed=True, return_predecessors=False, unweighted=False, overwrite=False,
                  indices=None):
    """The shortest paths of a graph, by the method that suits it."""
    # validate here to catch errors early but don't store the result;
    # we'll validate again later
    validate_graph(csgraph, directed, DTYPE, copy_if_dense=(not overwrite), copy_if_sparse=(not overwrite))

    if method == 'auto':
        # guess fastest method based on number of nodes and edges
        N = csgraph.shape[0]
        masked = as_masked(csgraph)
        if issparse(csgraph):
            Nk = csgraph.nnz
            edges = csgraph.data if csgraph.format in ('csr', 'csc', 'coo') else csgraph.tocoo().data
        elif masked is not None:
            Nk = masked.count()
            edges = masked.compressed()
        else:
            dense = np.asarray(csgraph)
            edges = dense[np.isfinite(dense)]
            edges = edges[edges != 0]
            Nk = edges.size

        if indices is not None or Nk < N * N / 4:
            method = 'J' if np.any(edges < 0) else 'D'
        else:
            method = 'FW'

    if method == 'FW':
        if indices is not None:
            raise ValueError("Cannot specify indices with method == 'FW'.")
        return floyd_warshall(csgraph, directed, return_predecessors=return_predecessors, unweighted=unweighted,
                              overwrite=overwrite)

    elif method == 'D':
        return dijkstra(csgraph, directed, return_predecessors=return_predecessors, unweighted=unweighted,
                        indices=indices)

    elif method == 'BF':
        return bellman_ford(csgraph, directed, return_predecessors=return_predecessors, unweighted=unweighted,
                            indices=indices)

    elif method == 'J':
        return johnson(csgraph, directed, return_predecessors=return_predecessors, unweighted=unweighted,
                       indices=indices)

    else:
        raise ValueError(f"unrecognized method '{method}'")


def floyd_warshall(csgraph, directed=True, return_predecessors=False, unweighted=False, overwrite=False):
    """The shortest paths between all nodes, by the Floyd-Warshall algorithm."""
    dist_matrix = validate_graph(csgraph, directed, DTYPE, csr_output=False, copy_if_dense=not overwrite)
    if not issparse(csgraph):
        # for dense array input, zero entries represent non-edge
        dist_matrix[dist_matrix == 0] = np.inf

    if unweighted:
        dist_matrix[~np.isinf(dist_matrix)] = 1

    result, predecessor_matrix = _c.floyd_warshall(dist_matrix, bool(directed), bool(return_predecessors))
    if overwrite:
        dist_matrix[...] = result
        result = dist_matrix

    negative = result.diagonal() < 0
    if np.any(negative):
        raise NegativeCycleError(f"Negative cycle in nodes {np.nonzero(negative)[0]}")

    if return_predecessors:
        return result, predecessor_matrix
    else:
        return result


def dijkstra(csgraph, directed=True, indices=None, return_predecessors=False, unweighted=False, limit=np.inf,
             min_only=False):
    """The shortest paths of a graph with non-negative weights, by Dijkstra's algorithm."""
    csgraph = validate_graph(csgraph, directed, DTYPE, dense_output=False)

    if np.any(csgraph.data < 0):
        warnings.warn("Graph has negative weights: dijkstra will give "
                      "inaccurate results if the graph contains negative "
                      "cycles. Consider johnson or bellman_ford.", stacklevel=2)

    N = csgraph.shape[0]

    if indices is None:
        indices = np.arange(N, dtype=ITYPE)
        return_shape = (N,) if min_only else (N, N)
        sources = indices.tolist()
    else:
        indices = np.array(indices, dtype=ITYPE)
        return_shape = (N,) if min_only else indices.shape + (N,)
        sources = _sources(np.atleast_1d(indices).reshape(-1), N)

    limit = float(limit)
    if limit < 0:
        raise ValueError('limit must be >= 0')

    graph = _graph(csgraph, unweighted)
    if min_only:
        dist_matrix, predecessors, start = _dijkstra(_c.nearest_source, graph, bool(directed), sources, limit)
        if return_predecessors:
            return dist_matrix, predecessors, start
        return dist_matrix

    dist_matrix, predecessors = _dijkstra(_c.dijkstra, graph, bool(directed), sources, limit,
                                          bool(return_predecessors))
    if return_predecessors:
        return dist_matrix.reshape(return_shape), predecessors.reshape(return_shape)
    return dist_matrix.reshape(return_shape)


def bellman_ford(csgraph, directed=True, indices=None, return_predecessors=False, unweighted=False):
    """The shortest paths of a graph without negative cycles, by the Bellman-Ford algorithm."""
    csgraph = validate_graph(csgraph, directed, DTYPE, dense_output=False)

    N = csgraph.shape[0]

    indices = np.arange(N, dtype=ITYPE) if indices is None else np.array(indices, dtype=ITYPE)
    return_shape = indices.shape + (N,)
    sources = _sources(np.atleast_1d(indices).reshape(-1), N)

    graph = _graph(csgraph, unweighted)
    dist_matrix, predecessors = _solved(_c.bellman_ford(graph, bool(directed), sources, bool(return_predecessors)))

    if return_predecessors:
        return dist_matrix.reshape(return_shape), predecessors.reshape(return_shape)
    return dist_matrix.reshape(return_shape)


def johnson(csgraph, directed=True, indices=None, return_predecessors=False, unweighted=False):
    """The shortest paths of a graph without negative cycles, by Johnson's algorithm."""
    # if unweighted, there are no negative weights: we just use dijkstra
    if unweighted:
        return dijkstra(csgraph, directed, indices, return_predecessors, unweighted)

    csgraph = validate_graph(csgraph, directed, DTYPE, dense_output=False)
    N = csgraph.shape[0]

    if indices is None:
        indices = np.arange(N, dtype=ITYPE)
        return_shape = (N, N)
        sources = indices.tolist()
    else:
        indices = np.array(indices, dtype=ITYPE)
        return_shape = indices.shape + (N,)
        sources = _sources(np.atleast_1d(indices).reshape(-1), N)

    graph = _graph(csgraph, False)
    dist_matrix, predecessors = _solved(_c.johnson(graph, bool(directed), sources, bool(return_predecessors)))

    if return_predecessors:
        return dist_matrix.reshape(return_shape), predecessors.reshape(return_shape)
    return dist_matrix.reshape(return_shape)


def yen(csgraph, source, sink, K, *, directed=True, return_predecessors=False, unweighted=False):
    """The ``K`` shortest paths without repeated nodes, by Yen's algorithm."""
    csgraph = validate_graph(csgraph, directed, DTYPE, dense_output=False)

    N = csgraph.shape[0]
    if source < 0 or source >= N or sink < 0 or sink >= N:
        msg = ("For csgraph with shape (N, N), must have 0 <= source < N and "
               f"0 <= sink < N. Got {N=}, {source=}, {sink=}.")
        raise ValueError(msg)
    if K < 0:
        raise ValueError("negative dimensions are not allowed")

    graph = _graph(csgraph, unweighted)
    dist_array, predecessors = _solved(_c.yen(graph, bool(directed), int(source), int(sink), int(K)))

    if return_predecessors:
        return dist_array, predecessors
    return dist_array
