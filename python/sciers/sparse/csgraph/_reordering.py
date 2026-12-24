"""Reorderings and the structural rank."""

__all__ = ["reverse_cuthill_mckee", "structural_rank"]

from warnings import warn

import numers as np

from ..._sciers import _csgraph as _c
from .._base import SparseEfficiencyWarning, issparse
from .._csr import csr_array
from ._matching import maximum_bipartite_matching


def reverse_cuthill_mckee(graph, symmetric_mode=False):
    """The permutation that narrows the band of a sparse matrix, by the reverse Cuthill-McKee algorithm."""
    if not issparse(graph):
        raise TypeError("Input graph must be sparse")
    if graph.format not in ("csc", "csr"):
        raise TypeError('Input must be in CSC or CSR sparse format.')
    nrows = graph.shape[0]
    if not symmetric_mode:
        graph = graph + graph.transpose()
    return _c.reverse_cuthill_mckee(((nrows, graph.shape[1]), (1, 1), graph.indptr, graph.indices, graph.indices))


def structural_rank(graph):
    """The structural rank of a sparse matrix: the size of a maximum matching of its pattern."""
    if not issparse(graph):
        raise TypeError('Input must be sparse')
    if graph.format != "csr":
        if graph.format not in ("csc", "coo"):
            warn('Input matrix should be in CSC, CSR, or COO matrix format', SparseEfficiencyWarning, stacklevel=2)
        graph = csr_array(graph)
    # If A is a tall matrix, then transpose.
    if graph.shape[0] > graph.shape[1]:
        graph = graph.T.tocsr()
    return np.sum(maximum_bipartite_matching(graph) >= 0)
