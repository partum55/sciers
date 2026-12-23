"""``scipy.cluster.hierarchy`` on the Rust core.

``linkage`` and the statistics of linkage matrices run in Rust; the trees of ``ClusterNode``, the layout of
``dendrogram`` and ``DisjointSet`` are Python. ``dendrogram`` plots with matplotlib, unless ``no_plot`` is true.
"""

import warnings as _warnings

import numers as _nm

from .._sciers import _cluster
from ..spatial import distance as _distance

__all__ = ["ClusterNode", "ClusterWarning", "DisjointSet", "average", "centroid", "complete", "cophenet", "correspond",
           "cut_tree", "dendrogram", "fcluster", "fclusterdata", "from_mlab_linkage", "inconsistent", "is_isomorphic",
           "is_monotonic", "is_valid_im", "is_valid_linkage", "leaders", "leaves_list", "linkage", "maxRstat",
           "maxdists", "maxinconsts", "median", "num_obs_linkage", "optimal_leaf_ordering", "set_link_color_palette",
           "single", "to_mlab_linkage", "to_tree", "ward", "weighted"]

_METHODS = ("single", "complete", "average", "centroid", "median", "ward", "weighted")
_EUCLIDEAN_METHODS = ("centroid", "median", "ward")


class ClusterWarning(UserWarning):
    pass


# -- Linkage ------------------------------------------------------------------------------------------------------------

def single(y):
    return linkage(y, method="single", metric="euclidean")


def complete(y):
    return linkage(y, method="complete", metric="euclidean")


def average(y):
    return linkage(y, method="average", metric="euclidean")


def weighted(y):
    return linkage(y, method="weighted", metric="euclidean")


def centroid(y):
    return linkage(y, method="centroid", metric="euclidean")


def median(y):
    return linkage(y, method="median", metric="euclidean")


def ward(y):
    return linkage(y, method="ward", metric="euclidean")


def _doubles(x):
    x = _nm.asarray(x, order="C")
    if x.dtype.kind == "c":
        raise TypeError(f"Unsupported dtype {x.dtype}")
    return x.astype(_nm.float64, copy=False)


def _condensed(y, metric):
    """The condensed distances of ``y``, which holds them or the observations."""
    if y.ndim == 1:
        _distance.is_valid_y(y, throw=True, name="y")
    elif y.ndim == 2:
        if (y.shape[0] == y.shape[1] and _nm.allclose(y[_nm.arange(y.shape[0]), _nm.arange(y.shape[0])], 0)
                and (y >= 0).all() and _nm.allclose(y, y.T)):
            _warnings.warn("The symmetric non-negative hollow observation matrix looks suspiciously like an "
                           "uncondensed distance matrix", ClusterWarning, stacklevel=3)
        y = _distance.pdist(y, metric)
    else:
        raise ValueError("`y` must be 1 or 2 dimensional.")
    return y


def linkage(y, method="single", metric="euclidean", optimal_ordering=False):
    """The linkage matrix of hierarchical clustering: ``n - 1`` merges as rows ``[x, y, distance, size]``.

    ``y`` is a condensed distance matrix, or a matrix of ``n`` observations whose distances ``pdist`` takes with
    ``metric``. ``method`` is how the distance to a merged cluster follows from those to its parts: ``"single"``,
    ``"complete"``, ``"average"``, ``"weighted"``, ``"centroid"``, ``"median"`` or ``"ward"``. The last three need
    Euclidean distances. With ``optimal_ordering``, neighboring leaves of the tree are as near as can be.
    """
    y = _doubles(y)
    if method not in _METHODS:
        raise ValueError(f"Invalid method: {method}")
    if method in _EUCLIDEAN_METHODS and metric != "euclidean" and y.ndim == 2:
        raise ValueError(f"`method={method}` requires the distance metric to be Euclidean")
    y = _condensed(y, metric)
    _distance.num_obs_y(y)
    z = _cluster.linkage(y, method)
    return optimal_leaf_ordering(z, y) if optimal_ordering else z


def optimal_leaf_ordering(Z, y, metric="euclidean"):
    """``Z`` with the branches swapped so that the distances between neighboring leaves add up to the least.

    ``y`` is the condensed distance matrix, or the observations.
    """
    Z = _linkage(Z)
    return _cluster.optimal_leaf_ordering(Z, _condensed(_doubles(y), metric))


# -- Checks -------------------------------------------------------------------------------------------------------------

def _report(error, warning, throw):
    """What a validity check does with what is wrong."""
    if throw:
        raise error
    if warning:
        _warnings.warn(f"scipy.cluster: {error}", ClusterWarning, stacklevel=3)
    return False


def is_valid_linkage(Z, warning=False, throw=False, name=None):
    """Whether ``Z`` is a linkage matrix; else ``False``, with a warning or an exception if asked for."""
    Z = _nm.asarray(Z, order="C")
    label = f"{name!r} " if name else ""
    error = None
    if Z.dtype != _nm.float64:
        error = TypeError(f"Linkage matrix {label}must contain doubles.")
    elif Z.ndim != 2:
        error = ValueError(f"Linkage matrix {label}must have shape=2 (i.e. be two-dimensional).")
    elif Z.shape[1] != 4:
        error = ValueError(f"Linkage matrix {label}must have 4 columns.")
    elif Z.shape[0] == 0:
        error = ValueError("Linkage must be computed on at least two observations.")
    else:
        defect = _cluster.linkage_defect(Z)
        if defect is not None:
            error = ValueError(f"Linkage {label}{defect}")
    return True if error is None else _report(error, warning, throw)


def _linkage(Z, name="Z"):
    Z = _nm.asarray(Z, order="C")
    is_valid_linkage(Z, throw=True, name=name)
    return Z


def is_valid_im(R, warning=False, throw=False, name=None):
    """Whether ``R`` is an inconsistency matrix; else ``False``, with a warning or an exception if asked for."""
    R = _nm.asarray(R)
    label = f"{name!r} " if name else ""
    error = None
    if R.dtype != _nm.float64:
        error = TypeError(f"Inconsistency matrix {label}must contain doubles (double).")
    elif R.ndim != 2:
        error = ValueError(f"Inconsistency matrix {label}must have shape=2 (i.e. be two-dimensional).")
    elif R.shape[1] != 4:
        error = ValueError(f"Inconsistency matrix {label}must have 4 columns.")
    elif R.shape[0] < 1:
        error = ValueError(f"Inconsistency matrix {label}must have at least one row.")
    elif (R[:, 0] < 0).any():
        error = ValueError(f"Inconsistency matrix {label} contains negative link height means.")
    elif (R[:, 1] < 0).any():
        error = ValueError(f"Inconsistency matrix {label} contains negative link height standard deviations.")
    elif (R[:, 2] < 0).any():
        error = ValueError(f"Inconsistency matrix {label} contains negative link counts.")
    return True if error is None else _report(error, warning, throw)


def num_obs_linkage(Z):
    """The number of observations of a linkage matrix."""
    return _linkage(Z).shape[0] + 1


def correspond(Z, Y):
    """Whether the linkage matrix ``Z`` and the condensed distance matrix ``Y`` are of as many observations."""
    Z = _linkage(Z, None)
    Y = _nm.asarray(Y)
    _distance.is_valid_y(Y, throw=True)
    return _distance.num_obs_y(Y) == Z.shape[0] + 1


def is_monotonic(Z):
    """Whether no merge is lower than the one before it."""
    Z = _linkage(Z)
    return bool((Z[1:, 2] >= Z[:-1, 2]).all())


def is_isomorphic(T1, T2):
    """Whether two assignments of observations to flat clusters are the same up to the names of the clusters."""
    T1, T2 = _nm.asarray(T1), _nm.asarray(T2)
    if T1.ndim != 1:
        raise ValueError("T1 must be one-dimensional.")
    if T2.ndim != 1:
        raise ValueError("T2 must be one-dimensional.")
    if T1.shape != T2.shape:
        raise ValueError("T1 and T2 must have the same number of elements.")
    first, second = T1.tolist(), T2.tolist()
    return len(set(zip(first, second))) == len(set(first)) == len(set(second))


# -- Statistics and flat clusters ---------------------------------------------------------------------------------------

def inconsistent(Z, d=2):
    """For every merge the mean, standard deviation and number of the heights ``d`` levels down from it, and its
    inconsistency coefficient.
    """
    Z = _linkage(_doubles(Z))
    if d != _nm.floor(d) or d < 0:
        raise ValueError("The second argument d must be a nonnegative integer value.")
    return _cluster.inconsistent(Z, min(int(d), Z.shape[0]))


def cophenet(Z, Y=None):
    """The condensed matrix of the heights at which the pairs of observations are first joined; with the distances
    ``Y``, also its correlation with them, ``(c, d)``.
    """
    Z = _linkage(_doubles(Z))
    heights = _cluster.cophenet(Z)
    if Y is None:
        return heights
    Y = _nm.asarray(Y, order="C")
    _distance.is_valid_y(Y, throw=True, name="Y")
    y, z = Y - Y.mean(), heights - heights.mean()
    return (y * z).sum() / _nm.sqrt((y**2).sum() * (z**2).sum()), heights


def maxdists(Z):
    """The largest height of every merge and the merges below it."""
    return _cluster.maxdists(_linkage(_doubles(Z)))


def _with_statistics(Z, R):
    Z, R = _doubles(Z), _doubles(R)
    is_valid_linkage(Z, throw=True, name="Z")
    is_valid_im(R, throw=True, name="R")
    return Z, R


def _same_rows(Z, R):
    if Z.shape[0] != R.shape[0]:
        raise ValueError("The inconsistency matrix and linkage matrix each have a different number of rows.")


def maxinconsts(Z, R):
    """The largest inconsistency coefficient of every merge and the merges below it."""
    Z, R = _with_statistics(Z, R)
    _same_rows(Z, R)
    return _cluster.max_rstat(Z, R, 3)


def maxRstat(Z, R, i):
    """The largest value in column ``i`` of ``R`` of every merge and the merges below it."""
    Z, R = _with_statistics(Z, R)
    if not isinstance(i, int):
        raise TypeError("The third argument must be an integer.")
    if i < 0 or i > 3:
        raise ValueError("i must be an integer between 0 and 3 inclusive.")
    _same_rows(Z, R)
    return _cluster.max_rstat(Z, R, i)


def fcluster(Z, t, criterion="inconsistent", depth=2, R=None, monocrit=None):
    """The number, from 1, of the flat cluster of every observation.

    ``criterion`` says what ``t`` is: the highest inconsistency coefficient (``"inconsistent"``, with ``depth`` or
    ``R``) or height (``"distance"``) of a merge in a cluster, the largest number of clusters (``"maxclust"``), or the
    same two for the values ``monocrit`` of the merges (``"monocrit"``, ``"maxclust_monocrit"``).
    """
    Z = _linkage(_doubles(Z))
    values = None
    if criterion == "inconsistent":
        if R is None:
            values = inconsistent(Z, depth)
        else:
            values = _doubles(R)
            is_valid_im(values, throw=True, name="R")
    elif criterion in ("monocrit", "maxclust_monocrit"):
        if monocrit is None:
            raise ValueError(f"monocrit must be given for the criterion {criterion}")
        values = _doubles(monocrit)
    elif criterion not in ("distance", "maxclust"):
        raise ValueError(f"Invalid cluster formation criterion: {criterion}")
    return _cluster.fcluster(Z, float(t), criterion, values)


def fclusterdata(X, t, criterion="inconsistent", metric="euclidean", depth=2, method="single", R=None):
    """``fcluster`` of the linkage of the observations ``X``."""
    X = _doubles(X)
    if X.ndim != 2:
        raise TypeError("The observation matrix X must be an n by m array.")
    Z = linkage(_distance.pdist(X, metric=metric), method=method)
    return fcluster(Z, t, criterion=criterion, depth=depth, R=R)


def leaders(Z, T):
    """``(L, M)``: the node ``L[j]`` that heads the flat cluster number ``M[j]`` of the assignment ``T``."""
    Z, T = _doubles(Z), _nm.asarray(T, order="C")
    is_valid_linkage(Z, throw=True, name="Z")
    if T.dtype != _nm.int32:
        raise TypeError("T must be a 1-D array of dtype int32.")
    if T.shape[0] != Z.shape[0] + 1:
        raise ValueError("Mismatch: len(T)!=Z.shape[0] + 1.")
    return _cluster.leaders(Z, T)


def leaves_list(Z):
    """The observations from the left to the right of the tree."""
    return _cluster.leaves_list(_linkage(Z))


def cut_tree(Z, n_clusters=None, height=None):
    """The cluster of every observation (row) after each merge, or at the numbers of clusters ``n_clusters`` or the
    heights ``height`` (columns).
    """
    Z = _nm.asarray(Z, order="C")
    n = num_obs_linkage(Z)
    if height is not None and n_clusters is not None:
        raise ValueError("At least one of either height or n_clusters must be None")
    if height is not None:
        steps = _nm.searchsorted(_nm.sort(Z[:, 2]), _nm.asarray(height))
    elif n_clusters is not None:
        steps = n - _nm.searchsorted(_nm.arange(n), _nm.asarray(n_clusters))
    else:
        steps = _nm.arange(n)
    return _cluster.cut_tree(Z, _nm.atleast_1d(steps).ravel().tolist())


# -- Trees --------------------------------------------------------------------------------------------------------------

class ClusterNode:
    """A node of the tree of a linkage: an observation, or a merge of two nodes at the height ``dist``.

    Nodes compare by ``dist``.
    """

    def __init__(self, id, left=None, right=None, dist=0.0, count=1):
        if id < 0:
            raise ValueError("The id must be non-negative.")
        if dist < 0:
            raise ValueError("The distance must be non-negative.")
        if (left is None) != (right is None):
            raise ValueError("Only full or proper binary trees are permitted.  This node has one child.")
        if count < 1:
            raise ValueError("A cluster must contain at least one original observation.")
        self.id = id
        self.left = left
        self.right = right
        self.dist = dist
        self.count = count if left is None else left.count + right.count

    def _other(self, node):
        if not isinstance(node, ClusterNode):
            raise ValueError(f"Can't compare ClusterNode to type {type(node)}")  # noqa: TRY004, as SciPy does
        return node.dist

    def __lt__(self, node):
        return self.dist < self._other(node)

    def __gt__(self, node):
        return self.dist > self._other(node)

    def __eq__(self, node):
        return self.dist == self._other(node)

    def get_id(self):
        return self.id

    def get_count(self):
        return self.count

    def get_left(self):
        return self.left

    def get_right(self):
        return self.right

    def is_leaf(self):
        return self.left is None

    def pre_order(self, func=(lambda x: x.id)):
        """``func`` of every leaf below the node, from left to right."""
        found, stack = [], [self]
        while stack:
            node = stack.pop()
            if node.is_leaf():
                found.append(func(node))
            else:
                stack += [node.right, node.left]
        return found


def to_tree(Z, rd=False):
    """The root ``ClusterNode`` of a linkage matrix; with ``rd``, also the list of all nodes by their ids."""
    Z = _linkage(Z)
    n = Z.shape[0] + 1
    nodes = [ClusterNode(i) for i in range(n)]
    for i, (a, b, dist, count) in enumerate(Z.tolist()):
        a, b = int(a), int(b)
        for column, child in enumerate((a, b)):
            if child >= i + n:
                raise ValueError("Corrupt matrix Z. Index to derivative cluster is used before it is formed. See row "
                                 f"{child}, column {column}")
        node = ClusterNode(i + n, nodes[a], nodes[b], dist)
        if count != node.count:
            raise ValueError(f"Corrupt matrix Z. The count Z[{i},3] is incorrect.")
        nodes.append(node)
    return (nodes[-1], nodes) if rd else nodes[-1]


def from_mlab_linkage(Z):
    """A linkage matrix from one of MATLAB, whose clusters count from 1 and have no sizes."""
    Z = _nm.asarray(Z, order="C").astype(_nm.float64)
    if Z.shape in ((), (0,)):
        return Z
    if Z.ndim != 2:
        raise ValueError("The linkage array must be rectangular.")
    rows = Z.shape[0]
    if rows == 0:
        return Z
    wrong = "The format of the indices is not 1..N"
    if Z[:, :2].min() != 1.0 and Z[:, :2].max() != 2 * rows:
        raise ValueError(wrong)
    pairs = (Z[:, :2] - 1.0).astype(_nm.int64).tolist()
    n, sizes = rows + 1, []
    for i, pair in enumerate(pairs):
        if not all(0 <= c < n + i for c in pair):
            raise ValueError(wrong)
        sizes.append(sum(1 if c < n else sizes[c - n] for c in pair))
    return _nm.column_stack([Z[:, :2] - 1.0, Z[:, 2:], _nm.asarray(sizes, dtype=_nm.float64)])


def to_mlab_linkage(Z):
    """A linkage matrix as MATLAB has it: the clusters count from 1, and there are no sizes."""
    Z = _nm.asarray(Z).astype(_nm.float64)
    if Z.shape in ((), (0,)):
        return Z
    is_valid_linkage(Z, throw=True, name="Z")
    return _nm.concatenate((Z[:, :2] + 1.0, Z[:, 2:3]), axis=1)


# -- Dendrograms --------------------------------------------------------------------------------------------------------

_DEFAULT_COLORS = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9")
_link_line_colors = list(_DEFAULT_COLORS)


def set_link_color_palette(palette):
    """The colors of the clusters below the color threshold of ``dendrogram``; ``None`` for the default."""
    global _link_line_colors
    if palette is None:
        palette = _DEFAULT_COLORS
    elif not isinstance(palette, list | tuple):
        raise TypeError("palette must be a list or tuple")
    if not all(isinstance(color, str) for color in palette):
        raise TypeError("all palette list elements must be color strings")
    _link_line_colors = palette


def _plot(icoords, dcoords, labels, height, orientation, no_labels, colors, font_size, rotation, marks, ax,
          above_color):
    try:
        if ax is None:
            import matplotlib.pylab
        import matplotlib.collections
        import matplotlib.patches
    except ImportError as e:
        raise ImportError("You must install the matplotlib library to plot the dendrogram. Use no_plot=True to "
                          "calculate the dendrogram without plotting.") from e
    redraw = ax is None
    if redraw:
        ax = matplotlib.pylab.gca()

    width = len(labels) * 10
    depth = height + height * 0.05
    ticks = list(range(5, width + 5, 10))
    vertical = orientation in ("top", "bottom")
    along, across = ("x", "y") if vertical else ("y", "x")
    limit = [depth, 0] if orientation in ("bottom", "left") else [0, depth]
    getattr(ax, f"set_{across}lim")(limit)
    getattr(ax, f"set_{along}lim")([0, width])
    lines = (icoords, dcoords) if vertical else (dcoords, icoords)

    if no_labels:
        getattr(ax, f"set_{along}ticks")([])
        getattr(ax, f"set_{along}ticklabels")([])
    else:
        getattr(ax, f"set_{along}ticks")(ticks)
        side = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}[orientation]
        getattr(ax, f"{along}axis").set_ticks_position(side)
        for line in getattr(ax, f"get_{along}ticklines")():
            line.set_visible(False)
        n = len(labels)
        if font_size is None:
            font_size = float(12 if n <= 20 else 10 if n <= 30 else 8 if n <= 50 else 6 if n <= 85 else 5)
        if rotation is None and vertical:
            rotation = float(0 if n <= 20 else 45 if n <= 40 else 90)
        turned = {} if rotation is None else {"rotation": rotation}
        getattr(ax, f"set_{along}ticklabels")(labels, size=font_size, **turned)

    by_color = {}
    for x, y, color in zip(*lines, colors, strict=True):
        by_color.setdefault(color, []).append(list(zip(x, y, strict=True)))
    # The lines above the threshold come last, on top.
    for color in sorted(by_color, key=lambda c: c == above_color):
        ax.add_collection(matplotlib.collections.LineCollection(by_color[color], colors=(color,)))

    for x, y in marks or ():
        if vertical:
            dot = matplotlib.patches.Ellipse((x, y), width=1.0, height=depth / 100)
        else:
            dot = matplotlib.patches.Ellipse((y, x), width=depth / 100, height=1.0)
        ax.add_artist(dot)
        dot.set_clip_box(ax.bbox)
        dot.set_alpha(0.5)
        dot.set_facecolor("k")

    if redraw:
        matplotlib.pylab.draw_if_interactive()


def _leaves_colors(found):
    colors = [None] * len(found["ivl"])
    for xs, ys, color in zip(found["icoord"], found["dcoord"], found["color_list"], strict=True):
        for x, y in zip(xs, ys, strict=True):
            if y == 0.0 and x % 5 == 0 and x % 2 == 1:
                colors[(int(x) - 5) // 10] = color
    return colors


def dendrogram(Z, p=30, truncate_mode=None, color_threshold=None, get_leaves=True, orientation="top", labels=None,
               count_sort=False, distance_sort=False, show_leaf_counts=True, no_plot=False, no_labels=False,
               leaf_font_size=None, leaf_rotation=None, leaf_label_func=None, show_contracted=False,
               link_color_func=None, ax=None, above_threshold_color="C0"):
    """Draws the tree of a linkage matrix and returns its parts: ``icoord``, ``dcoord``, ``color_list``, ``ivl``,
    ``leaves`` and ``leaves_color_list``.

    The arguments are those of SciPy's ``dendrogram``. With ``no_plot``, matplotlib is not needed.
    """
    Z = _nm.asarray(Z, order="C")
    if orientation not in ("top", "left", "bottom", "right"):
        raise ValueError("orientation must be one of 'top', 'left', 'bottom', or 'right'")
    if labels is not None:
        try:
            count = len(labels)
        except (TypeError, AttributeError):
            count = labels.shape[0]
        if Z.shape[0] + 1 != count:
            raise ValueError("Dimensions of Z and labels must be consistent.")
    is_valid_linkage(Z, throw=True, name="Z")
    n = Z.shape[0] + 1
    if not isinstance(p, int | float):
        raise TypeError("The second argument must be a number")
    p = int(p)
    if truncate_mode not in ("lastp", "mtica", "level", "none", None):
        raise ValueError("Invalid truncation mode.")
    if truncate_mode == "lastp" and (p > n or p == 0):
        p = n
    if truncate_mode == "mtica":
        truncate_mode = "level"
    if truncate_mode == "level" and p <= 0:
        p = _nm.inf
    if color_threshold is None or (isinstance(color_threshold, str) and color_threshold == "default"):
        color_threshold = Z[:, 2].max() * 0.7

    rows = Z.tolist()
    icoords, dcoords, colors, ivl = [], [], [], []
    leaves = [] if get_leaves else None
    marks = [] if show_contracted else None
    color, below = 0, False

    def leaf(i):
        if leaves is not None:
            leaves.append(i)
        if leaf_label_func:
            ivl.append(leaf_label_func(i))
        elif i < n:
            ivl.append(str(i) if labels is None else labels[i - n])
        else:
            ivl.append(f"({int(rows[i - n][3])})" if show_leaf_counts else "")

    def mark(x, i):
        """The heights of the merges hidden in the leaf ``i``."""
        for c in map(int, rows[i - n][:2]):
            if c >= n:
                marks.append((x, rows[c - n][2]))
                mark(x, c)

    def place(i, x, level):
        """Lays out node ``i`` from ``x`` on; gives its position, width, height and largest height below."""
        nonlocal color, below
        hidden = (truncate_mode == "lastp" and n <= i < 2 * n - p) or (
            truncate_mode == "level" and i > n and level > p)
        if hidden or i < n:
            leaf(i)
            if hidden and marks is not None:
                mark(x + 5.0, i)
            return x + 5.0, 10.0, 0.0, rows[i - n][2] if hidden else 0.0

        a, b, h = int(rows[i - n][0]), int(rows[i - n][1]), rows[i - n][2]
        na, da = (rows[a - n][3], rows[a - n][2]) if a >= n else (1, 0.0)
        nb, db = (rows[b - n][3], rows[b - n][2]) if b >= n else (1, 0.0)
        if count_sort == "ascending" or count_sort is True:
            swap = na > nb
        elif count_sort == "descending":
            swap = not na > nb
        elif distance_sort == "ascending" or distance_sort is True:
            swap = da > db
        elif distance_sort == "descending":
            swap = not da > db
        else:
            swap = False
        if swap:
            a, b = b, a

        xa, wa, ha, maxa = place(a, x, level + 1)
        if h >= color_threshold or color_threshold <= 0:
            own = above_threshold_color
            if below:
                color = (color + 1) % len(_link_line_colors)
            below = False
        else:
            below = True
            own = _link_line_colors[color]
        xb, wb, hb, maxb = place(b, x + wa, level + 1)

        icoords.append([xa, xa, xb, xb])
        dcoords.append([ha, h, h, hb])
        if link_color_func is not None:
            own = link_color_func(i)
            if not isinstance(own, str):
                raise TypeError("link_color_func must return a matplotlib color string!")
        colors.append(own)
        return (xa + xb) / 2, wa + wb, h, max(maxa, maxb, h)

    place(2 * n - 2, 0.0, 0)
    found = {"icoord": icoords, "dcoord": dcoords, "ivl": ivl, "leaves": leaves, "color_list": colors}
    if not no_plot:
        _plot(icoords, dcoords, ivl, Z[:, 2].max(), orientation, no_labels, colors, leaf_font_size, leaf_rotation,
              marks, ax, above_threshold_color)
    found["leaves_color_list"] = _leaves_colors(found)
    return found


# -- Disjoint sets ------------------------------------------------------------------------------------------------------

class DisjointSet:
    """Disjoint sets of hashable elements, merged one pair at a time (union-find).

    ``x[a]`` is the root of the set of ``a``. ``merge`` joins the smaller set to the larger, and iteration is in the
    order in which elements were added.
    """

    def __init__(self, elements=None):
        self.n_subsets = 0
        self._sizes = {}
        self._parents = {}
        self._nbrs = {}  # a circular linked list through every subset
        self._indices = {}  # the order of insertion
        if elements is not None:
            for x in elements:
                self.add(x)

    def __iter__(self):
        return iter(self._indices)

    def __len__(self):
        return len(self._indices)

    def __contains__(self, x):
        return x in self._indices

    def __getitem__(self, x):
        if x not in self._indices:
            raise KeyError(x)
        parents = self._parents
        while self._indices[x] != self._indices[parents[x]]:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    def add(self, x):
        """Adds ``x`` as a set of its own, unless it is there."""
        if x in self._indices:
            return
        self._sizes[x] = 1
        self._parents[x] = x
        self._nbrs[x] = x
        self._indices[x] = len(self._indices)
        self.n_subsets += 1

    def merge(self, x, y):
        """Joins the sets of ``x`` and ``y``; ``False`` if they were one."""
        xr, yr = self[x], self[y]
        if self._indices[xr] == self._indices[yr]:
            return False
        sizes = self._sizes
        if (sizes[xr], self._indices[yr]) < (sizes[yr], self._indices[xr]):
            xr, yr = yr, xr
        self._parents[yr] = xr
        sizes[xr] += sizes[yr]
        self._nbrs[xr], self._nbrs[yr] = self._nbrs[yr], self._nbrs[xr]
        self.n_subsets -= 1
        return True

    def connected(self, x, y):
        """Whether ``x`` and ``y`` are in one set."""
        return self._indices[self[x]] == self._indices[self[y]]

    def subset(self, x):
        """The set of ``x``."""
        if x not in self._indices:
            raise KeyError(x)
        found = [x]
        nxt = self._nbrs[x]
        while self._indices[nxt] != self._indices[x]:
            found.append(nxt)
            nxt = self._nbrs[nxt]
        return set(found)

    def subset_size(self, x):
        """``len(subset(x))`` without making the set."""
        return self._sizes[self[x]]

    def subsets(self):
        """All the sets."""
        found, visited = [], set()
        for x in self:
            if x not in visited:
                subset = self.subset(x)
                visited.update(subset)
                found.append(subset)
        return found
