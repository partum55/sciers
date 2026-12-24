"""Maximum flow."""

__all__ = ["maximum_flow"]

import numers as np

from ..._sciers import _csgraph as _c
from .._base import issparse
from .._csr import csr_array, csr_matrix
from .._sputils import safely_cast_index_arrays

ITYPE = np.int32


class MaximumFlowResult:
    """Represents the result of a maximum flow calculation.

    Attributes
    ----------
    flow_value : int
        The value of the maximum flow.
    flow : csr_array
        The maximum flow.
    """

    def __init__(self, flow_value, flow):
        self.flow_value = flow_value
        self.flow = flow

    def __repr__(self):
        return f'MaximumFlowResult with value of {self.flow_value}'


def maximum_flow(csgraph, source, sink, *, method='dinic'):
    """A maximum flow from ``source`` to ``sink`` through a graph of integer capacities."""
    csgraph_orig = csgraph
    if not (issparse(csgraph) and csgraph.format == "csr"):
        raise TypeError("graph must be in CSR format")
    if not np.issubdtype(csgraph.dtype, np.integer):
        raise ValueError("graph capacities must be integers")
    elif csgraph.dtype != ITYPE:
        csgraph = csgraph.astype(ITYPE)
    if source == sink:
        raise ValueError("source and sink vertices must differ")
    if csgraph.shape[0] != csgraph.shape[1]:
        raise ValueError("graph must be specified as a square matrix.")
    if source < 0 or source >= csgraph.shape[0]:
        raise ValueError(f'source value ({source}) must be between 0 and {csgraph.shape[0] - 1}')
    if sink < 0 or sink >= csgraph.shape[0]:
        raise ValueError(f'sink value ({sink}) must be between 0 and {csgraph.shape[0] - 1}')
    if method not in ('edmonds_karp', 'dinic'):
        raise ValueError(f'{method} method is not supported yet.')

    indices, indptr = safely_cast_index_arrays(csgraph, idx_dtype=ITYPE, msg="csgraph")
    indptr, indices, flow = _c.maximum_flow((csgraph.shape, (1, 1), indptr, indices, csgraph.data), int(source),
                                            int(sink), method == 'dinic')
    kind = csr_matrix if isinstance(csgraph_orig, csr_matrix) else csr_array
    flow_matrix = kind((flow, indices, indptr), shape=csgraph.shape)

    source_flow = flow[indptr[source]:indptr[source + 1]]
    return MaximumFlowResult(source_flow.sum(), flow_matrix)
