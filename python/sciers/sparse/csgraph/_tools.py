"""Conversions between the representations of graphs, and paths from predecessors."""

__all__ = ["construct_dist_matrix", "csgraph_from_dense", "csgraph_from_masked", "csgraph_masked_from_dense",
           "csgraph_to_dense", "csgraph_to_masked", "reconstruct_path"]

import numers as np

from ..._sciers import _csgraph as _c
from .._base import issparse
from .._csr import csr_array, csr_matrix
from .._matrix import spmatrix

DTYPE = np.float64
ITYPE = np.int32


def as_masked(x):
    """``x`` as a masked array of numers if it is masked, NumPy's included, else None."""
    if np.ma.isMaskedArray(x):
        return x
    if hasattr(x, "mask") and hasattr(x, "compressed"):
        return np.ma.masked_array(np.asarray(x.data), np.asarray(x.mask))
    return None


def csgraph_from_masked(graph):
    """A CSR graph of the entries of a masked array that are not masked."""
    masked = as_masked(graph)
    graph = np.ma.asarray(graph) if masked is None else masked

    # check that graph is a square matrix
    if graph.ndim != 2:
        raise ValueError("graph should have two dimensions")
    N = graph.shape[0]
    if graph.shape[1] != N:
        raise ValueError("graph should be a square array")

    # construct the csr matrix using graph and mask
    data = np.asarray(graph.compressed(), dtype=DTYPE)
    mask = ~np.ma.getmaskarray(graph)
    indices = np.asarray(np.nonzero(mask)[1], dtype=ITYPE)
    indptr = np.zeros(N + 1, dtype=ITYPE)
    indptr[1:] = mask.sum(1).cumsum()

    return csr_array((data, indices, indptr), (N, N))


def csgraph_masked_from_dense(graph, null_value=0, nan_null=True, infinity_null=True, copy=True):
    """A masked array of the edges of a dense graph."""
    graph = np.array(graph) if copy else np.asarray(graph)

    # check that graph is a square matrix
    if graph.ndim != 2:
        raise ValueError("graph should have two dimensions")
    N = graph.shape[0]
    if graph.shape[1] != N:
        raise ValueError("graph should be a square array")

    # check whether null_value is infinity or NaN
    if null_value is not None:
        null_value = float(null_value)
        if np.isnan(null_value):
            nan_null = True
            null_value = None
        elif np.isinf(null_value):
            infinity_null = True
            null_value = None

    # flag all the null edges
    if null_value is None:
        mask = np.zeros(graph.shape, dtype='bool')
        graph = np.ma.masked_array(graph, mask, copy=False)
    else:
        graph = np.ma.masked_values(graph, null_value, copy=False)

    mask = np.ma.getmaskarray(graph)
    if infinity_null:
        mask = mask | np.isinf(graph.data)
    if nan_null:
        mask = mask | np.isnan(graph.data)
    graph.mask = mask

    return graph


def csgraph_from_dense(graph, null_value=0, nan_null=True, infinity_null=True):
    """A CSR graph of the edges of a dense graph."""
    return csgraph_from_masked(csgraph_masked_from_dense(graph, null_value, nan_null, infinity_null))


def csgraph_to_dense(csgraph, null_value=0):
    """A dense graph of a sparse one, with the smallest of repeated edges."""
    # Allow only csr, lil and csc matrices: other formats when converted to csr
    # combine duplicated edges: we don't want this to happen in the background.
    if not issparse(csgraph):
        raise ValueError("csgraph must be sparse")
    if csgraph.format not in ("lil", "csc", "csr"):
        raise ValueError("csgraph must be lil, csr, or csc format")
    csgraph = csgraph.tocsr()

    if csgraph.shape[1] != csgraph.shape[0]:
        raise ValueError('csgraph should be a square matrix')

    data = np.asarray(csgraph.data, dtype=DTYPE)
    return _c.to_dense((csgraph.shape, (1, 1), csgraph.indptr, csgraph.indices, data), float(null_value))


def csgraph_to_masked(csgraph):
    """A masked array of a sparse graph."""
    return np.ma.masked_invalid(csgraph_to_dense(csgraph, np.nan))


def reconstruct_path(csgraph, predecessors, directed=True):
    """The tree of the edges of ``csgraph`` that ``predecessors`` takes."""
    from ._validation import validate_graph
    csgraph_orig = csgraph
    csgraph = validate_graph(csgraph, directed, dense_output=False)
    predecessors = np.asarray(predecessors)
    if not np.isdtype(predecessors.dtype, "integral"):
        msg = "`predecessors` must be of an integral dtype"
        raise ValueError(msg)

    N = csgraph.shape[0]

    nnull = (predecessors < 0).sum()

    indices = np.argsort(predecessors, kind="stable")[nnull:].astype(ITYPE)
    pind = predecessors[indices]
    indptr = pind.searchsorted(np.arange(N + 1)).astype(ITYPE)

    data = csgraph[pind, indices]
    data = data.toarray().ravel() if issparse(data) else np.asarray(data).ravel()

    if not directed:
        data2 = csgraph[indices, pind]
        data2 = data2.toarray().ravel() if issparse(data2) else np.asarray(data2).ravel()
        data[data == 0] = np.inf
        data2[data2 == 0] = np.inf
        data = np.minimum(data, data2)

    if isinstance(csgraph_orig, spmatrix):
        return csr_matrix((data, indices, indptr), shape=(N, N))
    return csr_array((data, indices, indptr), shape=(N, N))


def construct_dist_matrix(graph, predecessors, directed=True, null_value=np.inf):
    """The lengths of the paths in ``graph`` that ``predecessors`` holds."""
    from ._validation import validate_graph
    graph = validate_graph(graph, directed, dtype=DTYPE, csr_output=False, copy_if_dense=not directed)
    predecessors = np.asarray(predecessors)

    if predecessors.dtype != ITYPE:
        raise TypeError("Type of predecessors array should be np.int32")

    if predecessors.shape != graph.shape:
        raise ValueError("graph and predecessors must have the same shape")

    return _c.construct_dist_matrix(graph, predecessors, bool(directed), float(null_value))
