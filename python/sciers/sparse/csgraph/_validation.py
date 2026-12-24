"""The graph of an argument, as SciPy's ``csgraph`` reads it."""

import numers as np

from .._base import issparse
from ._tools import as_masked, csgraph_from_dense, csgraph_from_masked, csgraph_masked_from_dense, csgraph_to_dense

DTYPE = np.float64
ITYPE = np.int32


def matrix(graph, data=None):
    """``graph``, in CSR, as the Rust routines take it."""
    return (graph.shape, (1, 1), graph.indptr, graph.indices, graph.data if data is None else data)


def validate_graph(csgraph, directed, dtype=DTYPE, csr_output=True, dense_output=True, copy_if_dense=False,
                   copy_if_sparse=False, null_value_in=0, null_value_out=np.inf, infinity_null=True, nan_null=True):
    """Routine for validation and conversion of csgraph inputs"""
    if not (csr_output or dense_output):
        raise ValueError("Internal: dense or csr output must be true")

    # if undirected and csc storage, then transposing in-place
    # is quicker than later converting to csr.
    if (not directed) and issparse(csgraph) and csgraph.format == "csc":
        csgraph = csgraph.T

    masked = as_masked(csgraph)
    if issparse(csgraph):
        if csr_output:
            if csgraph.format == "bsr":
                csgraph = csgraph.tocsr(copy=copy_if_sparse)
                csgraph.eliminate_zeros()
                csgraph = csgraph.astype(dtype, copy=False)
            else:
                csgraph = csgraph.tocsr(copy=copy_if_sparse).astype(dtype, copy=False)
        else:
            csgraph = csgraph_to_dense(csgraph, null_value=null_value_out)
    elif masked is not None:
        if dense_output:
            mask = np.ma.getmaskarray(masked)
            csgraph = np.array(masked.data, dtype=dtype) if copy_if_dense else np.asarray(masked.data, dtype=dtype)
            csgraph[mask] = null_value_out
        else:
            csgraph = csgraph_from_masked(masked)
    else:
        if dense_output:
            csgraph = csgraph_masked_from_dense(csgraph, copy=copy_if_dense, null_value=null_value_in,
                                                nan_null=nan_null, infinity_null=infinity_null)
            mask = np.ma.getmaskarray(csgraph)
            csgraph = np.asarray(csgraph.data, dtype=dtype)
            csgraph[mask] = null_value_out
        else:
            csgraph = csgraph_from_dense(csgraph, null_value=null_value_in, infinity_null=infinity_null,
                                         nan_null=nan_null)

    if csgraph.ndim != 2:
        raise ValueError("compressed-sparse graph must be 2-D")

    if csgraph.shape[0] != csgraph.shape[1]:
        raise ValueError("compressed-sparse graph must be shape (N, N)")

    return csgraph
