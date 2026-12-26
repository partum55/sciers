"""What SciPy takes from Qhull: ``ConvexHull``, ``Delaunay``, ``Voronoi`` and ``HalfspaceIntersection``.

The hulls and triangulations are computed in Rust with exact signs. That makes most of Qhull's options, which are about
rounding, change nothing.
"""

import re as _re

import numers as _nm

from .._sciers import _hull
from ..sparse.csgraph._tools import as_masked as _as_masked

__all__ = ["ConvexHull", "Delaunay", "HalfspaceIntersection", "QhullError", "Voronoi"]

# Of Qhull's options, those that only choose how it copes with rounding or what it prints.
_NO_EFFECT = _re.compile(r"Q(bb|x|s|v|w|\d+)|Pp")


class QhullError(RuntimeError):
    """A hull or triangulation that does not exist, such as that of points in one hyperplane."""


def _plain(x, what):
    if _as_masked(x) is not None:
        raise ValueError(f"Input {what} cannot be a masked array")
    return x


def _matrix(x, what="points"):
    x = _nm.ascontiguousarray(_plain(x, what), dtype=_nm.float64)
    if x.ndim != 2:
        raise ValueError(f"Input {what} array must have 2 dimensions.")
    return x


def _call(function, *args):
    """``function(*args)``, a failure of the geometry being a :class:`QhullError`."""
    try:
        return function(*args)
    except RuntimeError as e:
        if isinstance(e, NotImplementedError):
            raise
        raise QhullError(str(e)) from None


class _Options:
    """The meaning of Qhull's options. ``taken`` are those that the class has besides ``QJ`` and those without effect."""

    def __init__(self, text, incremental, taken):
        words = text.split()
        if incremental and (bad := [w for w in ("Qbb", "Qbk", "QBk", "QbB", "Qz") if w in words]):
            raise ValueError(f"Qhull options {bad} are incompatible with incremental mode")
        self.joggle = self.point = None
        for word in words:
            if m := _re.fullmatch(r"QJ(\d*\.?\d*(e[-+]?\d+)?)", word):
                self.joggle = float(m[1] or 0)
            elif "QG" in taken and (m := _re.fullmatch(r"QG(-?)(\d+)", word)):
                self.point, self.visible = int(m[2]), not m[1]
            elif word not in taken and not _NO_EFFECT.fullmatch(word):
                raise NotImplementedError(f"the Qhull option {word!r} is not implemented")
        self.words = words


class _Incremental:
    """Points that can be added to, if ``incremental`` was given, until it is closed."""

    _core = None

    def _start(self, points, incremental):
        self._points = points.copy() if incremental else points
        self._incremental = bool(incremental)
        self._core = self._new()
        self._update()

    def close(self):
        """Ends the incremental mode: no more points can be added."""
        self._incremental = False

    def _add(self, points, restart, method):
        if not self._incremental:
            raise RuntimeError("incremental mode not enabled or already closed")
        points = _nm.asarray(points, dtype=_nm.float64)
        if points.ndim != 2 or points.shape[1] != self._points.shape[1]:
            raise ValueError("invalid size for new points array")
        if not points.shape[0]:
            return
        before = self._points
        self._points = _nm.concatenate([before, points])
        try:
            if restart:
                self._core = self._new()
            else:
                _call(getattr(self._core, method), points)
        except BaseException:
            self._points = before
            raise
        self._update()

    def _update(self):
        self.npoints, self.ndim = self._points.shape
        self.min_bound, self.max_bound = self._points.min(axis=0), self._points.max(axis=0)

    def add_points(self, points, restart=False):
        """Adds points, the rows of ``points``, or computes everything again with them if ``restart``.

        Only with ``incremental=True``, and before :meth:`close`.
        """
        self._add(points, restart, "add_points")

    @property
    def points(self):
        """The points, as rows."""
        return self._points

    def __getstate__(self):
        if self._incremental:
            raise TypeError(f"cannot pickle an incremental {type(self).__name__}")
        return {k: v for k, v in vars(self).items() if k != "_core"}

    def __setstate__(self, state):
        vars(self).update(state)
        self._core = self._new()


class ConvexHull(_Incremental):
    """The convex hull of ``points``, the rows of an array of shape ``(npoints, ndim)``.

    ``simplices`` are the vertices of the facets of the hull, with ``neighbors`` opposite them and ``equations`` of the
    outward unit normals and offsets; ``vertices`` are the extreme points, counterclockwise in two dimensions.
    ``volume`` and ``area`` are the area and the perimeter in two dimensions. With the option ``QGn``, ``good`` tells
    which facets the point ``n`` sees, or does not see with ``QG-n``, and that point is not part of the hull. With
    ``Qc``, ``coplanar`` lists the points on the hull that are no vertices, with a facet and its nearest vertex.

    The hull is exact: points off a plane by rounding are not taken for points on it.
    """

    def __init__(self, points, incremental=False, qhull_options=None):
        points = _matrix(points)
        self._options = _Options(qhull_options or "", incremental, ("Qt", "Qc", "QG"))
        self._start(points, incremental)

    def _new(self):
        return _call(_hull.ConvexHull, self._points, self._options.joggle, self._options.point)

    def _update(self):
        core, options = self._core, self._options
        self.simplices, self.neighbors, self.equations = core.simplices(), core.neighbors(), core.equations()
        self.nsimplex = self.simplices.shape[0]
        self.volume, self.area = core.volume_area()
        self.vertices = core.vertices()
        self.coplanar = core.coplanar() if "Qc" in options.words else _nm.zeros((0, 3), dtype=_nm.int32)
        self.good = None
        if options.point is not None:
            seen = core.visible_from(options.point).astype(bool)
            self.good = seen if options.visible else ~seen
        super()._update()


class _Triangulated(_Incremental):
    """What a triangulation and a diagram have in common."""

    def _begin(self, points, furthest_site, incremental, qhull_options, taken):
        points = _matrix(points)
        if qhull_options is None:
            qhull_options = "Qc" if incremental else "Qbb Qc Qz"
        self._options = _Options(qhull_options, incremental, ("Qc", "Qz", "Qu", *taken))
        self.furthest_site = furthest_site
        self._furthest = bool(furthest_site) or "Qu" in self._options.words
        self._start(points, incremental)

    def _new(self):
        return _call(_hull.Delaunay, self._points, self._furthest, self._options.joggle)


class Delaunay(_Triangulated):
    """The Delaunay triangulation of ``points``, the rows of an array of shape ``(npoints, ndim)``.

    ``simplices`` are the vertices of the simplices, counterclockwise in two dimensions, with ``neighbors`` opposite them,
    -1 at the boundary. ``equations`` are the planes of the simplices lifted to the paraboloid
    ``z = paraboloid_scale * |x|**2 + paraboloid_shift``. ``coplanar`` lists the points that are equal to a vertex, with
    a simplex and that vertex. With ``furthest_site``, the spheres of the simplices hold all points instead of none.

    The triangulation is exact: every point but copies of others is a vertex, and points on one sphere are split into
    simplices of which none has volume 0.
    """

    def __init__(self, points, furthest_site=False, incremental=False, qhull_options=None):
        self._begin(points, furthest_site, incremental, qhull_options, ("Qt",))

    def _update(self):
        core, words = self._core, self._options.words
        scaled = "Qbb" in words
        # The point at infinity of "Qz" is a tenth higher than the highest one.
        highest = 1.1 if "Qz" in words and not self._furthest else 1.0
        self.paraboloid_scale, self.paraboloid_shift = core.paraboloid(highest) if scaled else (1.0, 0.0)
        self.simplices, self.neighbors = core.simplices(), core.neighbors()
        self.equations = core.equations(self.paraboloid_scale, self.paraboloid_shift)
        self.nsimplex = self.simplices.shape[0]
        self.good = _nm.ones(self.nsimplex, dtype=_nm.int32)
        self.coplanar = core.equal_points() if "Qc" in words else _nm.zeros((0, 3), dtype=_nm.int32)
        self._transform = self._vertex_to_simplex = self._vertex_neighbor_vertices = None
        super()._update()

    @property
    def transform(self):
        """For each simplex, the matrix ``T`` and the point ``r`` below it such that ``T @ (x - r)`` are the barycentric
        coordinates of ``x`` but the last. NaN for simplices that are nearly flat.
        """
        if self._transform is None:
            self._transform = self._core.transform()
        return self._transform

    @property
    def vertex_to_simplex(self):
        """A simplex of each point. Copies of a point have one of that point's with the option ``Qc``, else -1."""
        if self._vertex_to_simplex is None:
            found = self._core.vertex_to_simplex()
            if "Qc" not in self._options.words:
                found[self._core.equal_points()[:, 0]] = -1
            self._vertex_to_simplex = found
        return self._vertex_to_simplex

    @property
    def vertex_neighbor_vertices(self):
        """``(indptr, indices)``: the neighbors of the vertex ``k`` are ``indices[indptr[k]:indptr[k + 1]]``."""
        if self._vertex_neighbor_vertices is None:
            self._vertex_neighbor_vertices = self._core.vertex_neighbors()
        return self._vertex_neighbor_vertices

    @property
    def convex_hull(self):
        """The vertices of the facets of the convex hull, which are the outer facets of the triangulation."""
        return self._core.convex_hull()

    def _coordinates(self, xi, message):
        xi = _nm.asarray(xi)
        if xi.shape[-1] != self.ndim:
            raise ValueError(message)
        return xi.astype(_nm.float64)

    def find_simplex(self, xi, bruteforce=False, tol=None):
        """The simplex that holds each point of ``xi``, whose last axis has the coordinates; -1 for points outside.

        Points outside whose barycentric coordinates are above ``-tol`` count as inside; it is ``100 * eps`` by default.
        ``bruteforce`` changes nothing.
        """
        xi = self._coordinates(xi, "wrong dimensionality in xi")
        tol = 100 * 2.0**-52 if tol is None else float(tol)
        return self._core.find_simplices(xi.ravel(), tol).reshape(xi.shape[:-1])

    def plane_distance(self, xi):
        """The signed distance of each point of ``xi``, lifted to the paraboloid, from the plane of every simplex."""
        xi = self._coordinates(xi, "xi has different dimensionality than triangulation")
        return self.lift_points(xi) @ self.equations[:, :-1].T + self.equations[:, -1]

    def lift_points(self, x):
        """The points ``x`` with their height on the paraboloid as one more coordinate."""
        x = _nm.asarray(x)
        height = (x**2).sum(axis=-1, keepdims=True) * self.paraboloid_scale + self.paraboloid_shift
        return _nm.concatenate([x, height], axis=-1)


class Voronoi(_Triangulated):
    """The Voronoi diagram of ``points``, the rows of an array of shape ``(npoints, ndim)``.

    ``vertices`` are its vertices, and -1 stands for one at infinity. ``ridge_points`` are the pairs of points whose
    regions share a ridge and ``ridge_vertices`` its vertices, both also as ``ridge_dict``. ``regions[point_region[i]]``
    are the vertices of the region of the point ``i``. With ``furthest_site``, a region is where a point is the furthest.

    Vertices that would only differ by the rounding of the points are one. With the option ``Qz``, a default,
    ``regions`` starts with an empty one for the point at infinity that Qhull adds.
    """

    def __init__(self, points, furthest_site=False, incremental=False, qhull_options=None):
        self._begin(points, furthest_site, incremental, qhull_options, ())

    def _update(self):
        words = self._options.words
        (self.vertices, self.ridge_points, self.ridge_vertices, self.regions,
         self.point_region) = self._core.voronoi()
        if "Qc" in words:
            equal = self._core.equal_points()
            self.point_region[equal[:, 0]] = self.point_region[equal[:, 2]]
        if "Qz" in words and not self._furthest:
            self.regions.insert(0, [])
            self.point_region[self.point_region >= 0] += 1
        self._ridge_dict = None
        super()._update()

    @property
    def ridge_dict(self):
        """The vertices of the ridge of each pair of points."""
        if self._ridge_dict is None:
            self._ridge_dict = dict(zip(map(tuple, self.ridge_points.tolist()), self.ridge_vertices, strict=True))
        return self._ridge_dict


class HalfspaceIntersection(_Incremental):
    """The polytope of the ``x`` with ``A x + b <= 0`` for the rows ``[A, b]`` of ``halfspaces``.

    ``interior_point`` has to be inside, not on the boundary. ``intersections`` are the corners. They are the faces of
    the convex hull of ``dual_points``, one for each halfspace, given by ``dual_facets``, the halfspaces that meet in each
    corner, ``dual_equations``, ``dual_vertices``, ``dual_volume`` and ``dual_area``. With the option ``Qt``, corners
    where more than ``ndim`` planes meet are given several times.
    """

    def __init__(self, halfspaces, interior_point, incremental=False, qhull_options=None):
        halfspaces = _matrix(halfspaces, "halfspaces")
        self.interior_point = _nm.ascontiguousarray(_plain(interior_point, "interior point"), dtype=_nm.float64)
        if self.interior_point.shape != (halfspaces.shape[1] - 1,):
            raise ValueError("Feasible point must be a (ndim-1,) array")
        self._options = _Options(qhull_options or "", incremental, ("Qt",))
        self._start(halfspaces, incremental)

    def _new(self):
        if not self._points.shape[0]:
            raise ValueError("No points given")
        return _call(_hull.Halfspaces, self._points, self.interior_point.tolist(), self._options.joggle,
                     "Qt" not in self._options.words)

    def _update(self):
        core = self._core
        self.dual_facets, self.dual_equations = core.dual_facets(), core.dual_equations()
        self.dual_points, self.intersections = core.dual_points(), core.intersections()
        self.dual_volume, self.dual_area = core.volume_area()
        super()._update()
        self.nineq, self.ndim = self.npoints, self.ndim - 1

    def add_halfspaces(self, halfspaces, restart=False):
        """Adds halfspaces, rows like those given at first, or computes everything again with them if ``restart``.

        Only with ``incremental=True``, and before :meth:`close`. The interior point has to be inside of these too.
        """
        halfspaces = _nm.asarray(halfspaces, dtype=_nm.float64)
        if halfspaces.ndim > 2:
            raise ValueError("`halfspaces` should be provided as a 2D array")
        self._add(_nm.atleast_2d(halfspaces), restart, "add_halfspaces")

    @property
    def halfspaces(self):
        """The halfspaces, as rows."""
        return self._points

    @property
    def dual_vertices(self):
        """The halfspaces that are not redundant, ascending."""
        return _nm.asarray(sorted({v for facet in self.dual_facets for v in facet}), dtype=_nm.int32)
