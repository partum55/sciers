"""Traversals and connected components."""

__all__ = ["breadth_first_order", "breadth_first_tree", "connected_components", "depth_first_order",
           "depth_first_tree"]

import operator

from ..._sciers import _csgraph as _c
from ._tools import reconstruct_path
from ._validation import matrix, validate_graph


def connected_components(csgraph, directed=True, connection='weak', return_labels=True):
    """The number of connected components of a graph, and the component of every node."""
    if connection.lower() not in ['weak', 'strong']:
        raise ValueError("connection must be 'weak' or 'strong'")

    # weak connections <=> components of undirected graph
    if connection.lower() == 'weak':
        directed = False

    csgraph = validate_graph(csgraph, directed, dtype=csgraph.dtype, dense_output=False)

    n_components, labels = _c.connected_components(matrix(csgraph, csgraph.indices), bool(directed))

    if return_labels:
        return n_components, labels
    else:
        return n_components


def breadth_first_tree(csgraph, i_start, directed=True):
    """The tree of a breadth-first search."""
    _node_list, predecessors = breadth_first_order(csgraph, i_start, directed, True)
    return reconstruct_path(csgraph, predecessors, directed)


def depth_first_tree(csgraph, i_start, directed=True):
    """The tree of a depth-first search."""
    _node_list, predecessors = depth_first_order(csgraph, i_start, directed, True)
    return reconstruct_path(csgraph, predecessors, directed)


def _order(search, csgraph, i_start, directed, return_predecessors):
    csgraph = validate_graph(csgraph, directed, dense_output=False)
    i_start = operator.index(i_start)
    if i_start < 0:
        raise OverflowError("can't convert negative value to unsigned int")
    if i_start >= csgraph.shape[0]:
        raise IndexError("i_start is out of range")

    node_list, predecessors = search(matrix(csgraph, csgraph.indices), bool(directed), i_start)

    if return_predecessors:
        return node_list, predecessors
    else:
        return node_list


def breadth_first_order(csgraph, i_start, directed=True, return_predecessors=True):
    """The nodes of a breadth-first search from ``i_start``."""
    return _order(_c.breadth_first_order, csgraph, i_start, directed, return_predecessors)


def depth_first_order(csgraph, i_start, directed=True, return_predecessors=True):
    """The nodes of a depth-first search from ``i_start``."""
    return _order(_c.depth_first_order, csgraph, i_start, directed, return_predecessors)
