"""Matchings in bipartite graphs."""

__all__ = ["maximum_bipartite_matching", "min_weight_full_bipartite_matching"]

import warnings

import numers as np

from ..._sciers import _csgraph as _c
from .._base import issparse
from .._csr import csr_array
from .._sputils import safely_cast_index_arrays

ITYPE = np.int32


def _check(graph):
    if not issparse(graph):
        raise TypeError("graph must be sparse")
    if graph.format not in ("csr", "csc", "coo"):
        raise TypeError("graph must be in CSC, CSR, or COO format.")


def _structure(graph):
    """A CSR graph as the Rust routines take it, without its values."""
    indices, indptr = safely_cast_index_arrays(graph, ITYPE, msg="csgraph")
    return (graph.shape, (1, 1), indptr, indices, indices)


def maximum_bipartite_matching(graph, perm_type='row'):
    """A maximum matching of a bipartite graph, by the Hopcroft-Karp algorithm."""
    _check(graph)
    x, y = _c.maximum_bipartite_matching(_structure(graph.tocsr()))
    return x if perm_type == 'column' else y


def min_weight_full_bipartite_matching(biadjacency, maximize=False):
    """A full matching of a bipartite graph with the smallest sum of weights, by the LAPJVsp algorithm."""
    _check(biadjacency)

    if not (np.issubdtype(biadjacency.dtype, np.number) or biadjacency.dtype == np.dtype(np.bool_)):
        raise ValueError(f"expected a matrix containing numerical entries, got {biadjacency.dtype}")

    biadjacency = biadjacency.astype(np.float64)

    if maximize:
        biadjacency = -biadjacency

    # Change all infinities to zeros, then remove those zeros, but warn the
    # user if any zeros were present in the first place.
    if not np.all(biadjacency.data):
        warnings.warn('explicit zero weights are removed before matching', stacklevel=2)

    biadjacency.data[biadjacency.data == np.inf] = 0
    biadjacency.eliminate_zeros()

    i, j = biadjacency.shape

    a = np.arange(min(i, j))

    if biadjacency.format not in ("csc", "csr"):
        biadjacency = biadjacency.tocsc(copy=False) if j < i else biadjacency.tocsr(copy=False)

    indices, indptr = safely_cast_index_arrays(biadjacency, ITYPE, msg="csgraph")
    if indices is not biadjacency.indices:
        # create a new object without copying data
        biadjacency = csr_array((biadjacency.data, indices, indptr), shape=biadjacency.shape, dtype=biadjacency.dtype)

    # The algorithm expects more columns than rows in the graph, so
    # we use the transpose if that is not already the case. We also
    # ensure that we have a full matching.
    if j < i:
        biadjacency = biadjacency.T
    if biadjacency.format != "csr":
        biadjacency = biadjacency.tocsr()

    b = _c.min_weight_matching((biadjacency.shape, (1, 1), biadjacency.indptr, biadjacency.indices,
                                biadjacency.data))
    if j < i:
        order = np.argsort(b)
        return (b[order], a[order])
    return (a, b)
