"""Minimum spanning trees."""

__all__ = ["minimum_spanning_tree"]

from ..._sciers import _csgraph as _c
from .._csr import csr_array, csr_matrix
from .._matrix import spmatrix
from .._sputils import safely_cast_index_arrays
from ._validation import DTYPE, ITYPE, validate_graph


def minimum_spanning_tree(csgraph, overwrite=False):
    """The minimum spanning tree of a graph, or forest if it is not connected."""
    csgraph_orig = csgraph
    csgraph = validate_graph(csgraph, True, DTYPE, dense_output=False, copy_if_sparse=not overwrite)
    N = csgraph.shape[0]

    data = csgraph.data
    indices, indptr = safely_cast_index_arrays(csgraph, ITYPE, "csgraph")

    data[...] = _c.minimum_spanning_tree(((N, N), (1, 1), indptr, indices, data))

    kind = csr_matrix if isinstance(csgraph_orig, spmatrix) else csr_array
    sp_tree = kind((data, indices, indptr), shape=(N, N))
    sp_tree.eliminate_zeros()
    return sp_tree
