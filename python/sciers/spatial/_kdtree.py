"""``KDTree``, ``cKDTree`` and ``Rectangle`` of ``scipy.spatial``.

The tree is built and searched in Rust, on several threads for many query points; ``workers`` is checked and otherwise
ignored. It holds a copy of the data.
"""

import operator as _operator
import os as _os

import numers as _nm

from .._sciers import _spatial
from ..sparse import coo_array, coo_matrix
from ._pairs import minkowski


def _check_workers(workers):
    if workers is None:
        return
    workers = _operator.index(workers)
    if workers == -1:
        if _os.cpu_count() is None:
            raise NotImplementedError("Cannot determine the number of cpus using os.cpu_count(), cannot use -1 for "
                                      "the number of workers")
    elif workers <= 0:
        raise ValueError(f"Invalid number of workers {workers}, must be -1 or > 0")


def _frozen(a):
    a = a.view()
    a.flags.writeable = False
    return a


def _nest(items, shape):
    """The flat list ``items`` as nested lists of the ``shape``."""
    if len(shape) == 1:
        return items
    size = len(items) // shape[0] if shape[0] else 0
    return [_nest(items[i * size:(i + 1) * size], shape[1:]) for i in range(shape[0])]


class cKDTreeNode:
    """A node of ``cKDTree.tree``. Leaves have ``split_dim`` -1 and no ``lesser`` and ``greater``."""

    def __init__(self, tree=None, nodes=None, at=0, level=0):
        self._tree, self._nodes, self.level = tree, nodes, level
        split_dim, split, start, end, self._lesser, self._greater = (
            (-1, 0.0, 0, 0, 0, 0) if nodes is None else nodes[at])
        self.split_dim, self.split, self.start_idx, self.end_idx = split_dim, split, start, end
        self.children = end - start

    @property
    def indices(self):
        return self._tree.indices[self.start_idx:self.end_idx]

    @property
    def data_points(self):
        return _frozen(self._tree.data[self.indices])

    def _child(self, at):
        return None if self.split_dim == -1 else cKDTreeNode(self._tree, self._nodes, at, self.level + 1)

    @property
    def lesser(self):
        return self._child(self._lesser)

    @property
    def greater(self):
        return self._child(self._greater)


class cKDTree:
    """A kd-tree of the ``n`` points in ``m`` dimensions that are the rows of ``data``."""

    def __init__(self, data, leafsize=16, compact_nodes=True, copy_data=False, balanced_tree=True, boxsize=None):
        data = _nm.array(data, order="C", copy=True if copy_data else None, dtype=_nm.float64)
        if data.ndim != 2:
            raise ValueError("data must be of shape (n, m), where there are n points of dimension m")
        leafsize = _operator.index(leafsize)
        if leafsize < 1:
            raise ValueError("leafsize must be at least 1")
        if boxsize is not None:
            boxsize = _nm.broadcast_to(_nm.asarray(boxsize, dtype=_nm.float64), (data.shape[1],)).copy()
        self._tree = _spatial.Tree(data, leafsize, bool(compact_nodes), bool(balanced_tree),
                                   None if boxsize is None else boxsize.tolist())
        self._options = (leafsize, compact_nodes, copy_data, balanced_tree, boxsize)
        self._data = _frozen(data)
        self._leafsize = leafsize
        self._boxsize = None if boxsize is None else _frozen(boxsize)
        self._indices = _frozen(self._tree.indices())
        lowest = data.min(axis=0) if data.shape[0] else _nm.zeros(data.shape[1])
        highest = data.max(axis=0) if data.shape[0] else _nm.zeros(data.shape[1])
        self._mins, self._maxes = _frozen(lowest), _frozen(highest)

    def __getstate__(self):
        return (self._data, *self._options)

    def __setstate__(self, state):
        self.__init__(*state)

    @property
    def data(self):
        return self._data

    @property
    def n(self):
        return self._data.shape[0]

    @property
    def m(self):
        return self._data.shape[1]

    @property
    def leafsize(self):
        return self._leafsize

    @property
    def size(self):
        return self._tree.size()

    @property
    def mins(self):
        return self._mins

    @property
    def maxes(self):
        return self._maxes

    @property
    def indices(self):
        return self._indices

    @property
    def boxsize(self):
        return self._boxsize

    @property
    def tree(self):
        """The root node, for walking the tree in Python."""
        return cKDTreeNode(self, self._tree.nodes())

    def query(self, x, k=1, eps=0.0, p=2.0, distance_upper_bound=_nm.inf, workers=1):
        """``(d, i)``: the distances and positions of the ``k`` nearest points of every point of ``x``. ``k`` is a number
        or a list of the neighbors to return, counted from 1. Missing neighbors are at distance ``inf``, position ``n``.
        """
        x = _nm.asarray(x, dtype=_nm.float64, order="C")
        _check_workers(workers)
        if k is None:
            raise ValueError("k must be an integer or a sequence of integers")
        nearest = False
        if _nm.isscalar(k):
            k = _operator.index(k)
            nearest, k = k == 1, list(range(1, k + 1))
        else:
            k = [_operator.index(i) for i in k]
        if any(i < 1 for i in k):
            raise ValueError("k must be at least 1")
        d, i = self._tree.query(x, k, eps, p, distance_upper_bound)
        if nearest:
            d, i = d[..., 0], i[..., 0]
            if x.ndim == 1:
                return float(d), int(i)
        return d, i

    def query_ball_point(self, x, r, p=2.0, eps=0.0, workers=1, return_sorted=None, return_length=False):
        """The positions of the points within distance ``r`` of each point of ``x``: a list for one point, else lists
        nested like the leading axes of ``x``. With ``return_length``, their numbers only.
        """
        x = _nm.asarray(x, dtype=_nm.float64, order="C")
        r = _nm.asarray(r, dtype=_nm.float64)
        _check_workers(workers)
        if return_length:
            counts = self._tree.count_ball_point(x, r, p, eps)
            return counts.reshape(x.shape[:-1])[()]
        sort = return_sorted or (return_sorted is None and x.ndim > 1)
        found = self._tree.query_ball_point(x, r, p, eps, bool(sort))
        return found[0] if x.ndim == 1 else _nest(found, x.shape[:-1])

    def query_ball_tree(self, other, r, p=2.0, eps=0.0):
        """For every point of this tree, the positions of the points of ``other`` within distance ``r``."""
        return self._tree.query_ball_tree(other._tree, r, p, eps)

    def query_pairs(self, r, p=2.0, eps=0.0, output_type="set"):
        """The pairs ``(i, j)``, ``i < j``, of points within distance ``r`` of each other, as a set of tuples or, with
        ``output_type='ndarray'``, an array of shape ``(pairs, 2)``.
        """
        pairs = self._tree.query_pairs(r, p, eps)
        if output_type == "set":
            return set(map(tuple, pairs.tolist()))
        if output_type == "ndarray":
            return pairs
        raise ValueError("Invalid output type")

    def _weights(self, weights):
        if weights is None:
            return None
        weights = _nm.asarray(weights, dtype=_nm.float64, order="C")
        if len(weights) != self.n:
            raise ValueError("Number of weights differ from the number of data points")
        return weights.tolist()

    def _build_weights(self, weights):
        """The sum of the weights of the points under every node."""
        return self._tree.node_weights(self._weights(weights))

    def count_neighbors(self, other, r, p=2.0, weights=None, cumulative=True):
        """The number of pairs of a point here and one of ``other`` within each distance of ``r``, or, if not
        ``cumulative``, above the distance before and within it. With ``weights``, a pair of them or one array for a tree
        with itself, the products of the weights are summed.
        """
        r = _nm.asarray(r, dtype=_nm.float64, order="C")
        if r.ndim > 1:
            raise ValueError("r must be either a single value or a one-dimensional array of values")
        if weights is None:
            own = theirs = None
        elif isinstance(weights, tuple):
            own, theirs = weights
        else:
            if other is not self:
                raise ValueError("Two different trees are used. Specify weights for both in a tuple.")
            own = theirs = weights
        own, theirs = self._weights(own), other._weights(theirs)
        counts = self._tree.count_neighbors(other._tree, r.reshape(-1).tolist(), p, own, theirs, bool(cumulative))
        if own is None and theirs is None:
            counts = counts.astype(_nm.intp)
        if r.ndim == 0:
            return int(counts[0]) if own is None and theirs is None else float(counts[0])
        return counts

    def sparse_distance_matrix(self, other, max_distance, p=2.0, output_type="dok_matrix"):
        """The distances up to ``max_distance`` between points here and in ``other``: the entry ``(i, j)`` of a sparse
        matrix is the distance from the point ``i`` here to the point ``j`` there.

        ``output_type`` is ``'dok_matrix'``, ``'dok_array'``, ``'coo_matrix'`` or ``'coo_array'`` of ``sciers.sparse``,
        ``'dict'`` from ``(i, j)`` to the distance, or ``'ndarray'``, a structured array with the fields ``i``, ``j`` and
        ``v``.
        """
        i, j, v = self._tree.sparse_distance_matrix(other._tree, max_distance, p)
        if output_type == "dict":
            return dict(zip(zip(i.tolist(), j.tolist()), v.tolist()))
        if output_type == "ndarray":
            result = _nm.zeros(len(v), dtype=[("i", _nm.intp), ("j", _nm.intp), ("v", _nm.float64)])
            result["i"], result["j"], result["v"] = i, j, v
            return result
        if output_type not in ("dok_matrix", "dok_array", "coo_matrix", "coo_array"):
            raise ValueError("Invalid output type")
        kind = coo_array if output_type.endswith("array") else coo_matrix
        result = kind((v, (i.astype(_nm.intp), j.astype(_nm.intp))), shape=(self.n, other.n))
        return result.todok() if output_type.startswith("dok") else result


def _check_real(x):
    if _nm.asarray(x).dtype.kind == "c":
        raise TypeError("KDTree does not work with complex data")


class KDTree(cKDTree):
    """A kd-tree of the ``n`` points in ``m`` dimensions that are the rows of ``data``, for nearest neighbors and balls.
    """

    class node:
        def __init__(self, ckdtree_node=None):
            self._node = cKDTreeNode() if ckdtree_node is None else ckdtree_node

        def __lt__(self, other):
            return id(self) < id(other)

        def __gt__(self, other):
            return id(self) > id(other)

        def __le__(self, other):
            return id(self) <= id(other)

        def __ge__(self, other):
            return id(self) >= id(other)

        def __eq__(self, other):
            return id(self) == id(other)

    class leafnode(node):
        @property
        def idx(self):
            return self._node.indices

        @property
        def children(self):
            return self._node.children

    class innernode(node):
        def __init__(self, ckdtreenode):
            assert isinstance(ckdtreenode, cKDTreeNode)
            super().__init__(ckdtreenode)
            self.less = KDTree._wrap(ckdtreenode.lesser)
            self.greater = KDTree._wrap(ckdtreenode.greater)

        @property
        def split_dim(self):
            return self._node.split_dim

        @property
        def split(self):
            return self._node.split

        @property
        def children(self):
            return self._node.children

    @staticmethod
    def _wrap(node):
        return KDTree.leafnode(node) if node.split_dim == -1 else KDTree.innernode(node)

    def __init__(self, data, leafsize=10, compact_nodes=True, copy_data=False, balanced_tree=True, boxsize=None):
        _check_real(data)
        super().__init__(data, leafsize, compact_nodes, copy_data, balanced_tree, boxsize)

    @property
    def tree(self):
        """The root node, a ``KDTree.innernode`` or ``KDTree.leafnode``."""
        if not hasattr(self, "_root"):
            self._root = KDTree._wrap(super().tree)
        return self._root

    def query(self, x, k=1, eps=0.0, p=2.0, distance_upper_bound=_nm.inf, workers=1):
        _check_real(x)
        d, i = super().query(x, k, eps, p, distance_upper_bound, workers)
        return d, _nm.intp(i) if isinstance(i, int) else i

    def query_ball_point(self, x, r, p=2.0, eps=0.0, workers=1, return_sorted=None, return_length=False):
        _check_real(x)
        return super().query_ball_point(x, r, p, eps, workers, return_sorted, return_length)

    query.__doc__ = cKDTree.query.__doc__
    query_ball_point.__doc__ = cKDTree.query_ball_point.__doc__


class Rectangle:
    """A hyperrectangle, the product of the intervals ``[mins[k], maxes[k]]``."""

    def __init__(self, maxes, mins):
        self.maxes = _nm.maximum(maxes, mins).astype(float)
        self.mins = _nm.minimum(maxes, mins).astype(float)
        self.m, = self.maxes.shape

    def __repr__(self):
        return f"<Rectangle {list(zip(self.mins, self.maxes))}>"

    def volume(self):
        return _nm.prod(self.maxes - self.mins)

    def split(self, d, split):
        """The two rectangles below and above ``split`` along the axis ``d``."""
        maxes, mins = self.maxes.copy(), self.mins.copy()
        maxes[d] = split
        mins[d] = split
        return Rectangle(self.mins, maxes), Rectangle(mins, self.maxes)

    def min_distance_point(self, x, p=2.0):
        x = _nm.asarray(x)
        return minkowski(_nm.maximum(0, _nm.maximum(self.mins - x, x - self.maxes)), 0, p)

    def max_distance_point(self, x, p=2.0):
        x = _nm.asarray(x)
        return minkowski(_nm.maximum(self.maxes - x, x - self.mins), 0, p)

    def min_distance_rectangle(self, other, p=2.0):
        return minkowski(_nm.maximum(0, _nm.maximum(self.mins - other.maxes, other.mins - self.maxes)), 0, p)

    def max_distance_rectangle(self, other, p=2.0):
        return minkowski(_nm.maximum(self.maxes - other.mins, other.maxes - self.mins), 0, p)
