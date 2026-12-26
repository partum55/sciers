"""``SphericalVoronoi``."""

import numers as _nm

from .._sciers import _hull
from ._qhull import _call

__all__ = ["SphericalVoronoi"]


class SphericalVoronoi:
    """The Voronoi diagram of ``points`` on a sphere of this ``radius`` around ``center``, the origin by default.

    ``regions[i]`` are the ``vertices`` of the region of the point ``i``. The points have to be on the sphere and
    different from each other by ``threshold * radius``.
    """

    def __init__(self, points, radius=1, center=None, threshold=1e-06):
        if radius is None:
            raise ValueError("`radius` is `None`. Please provide a floating point number (i.e. `radius=1`).")
        self.radius = float(radius)
        self.points = _nm.array(points, dtype=_nm.float64)
        if self.points.ndim != 2:
            raise ValueError("Input points array must have 2 dimensions.")
        self._dim = self.points.shape[1]
        self.center = _nm.zeros(self._dim) if center is None else _nm.array(center, dtype=_nm.float64)
        self._threshold = float(threshold)
        self._core = self._new()
        self.vertices = self._core.vertices() + self.center
        self.regions = self._core.regions()
        self._simplices = self._core.simplices()

    def _new(self):
        return _call(_hull.SphericalVoronoi, self.points, self.radius, self.center.tolist(), self._threshold)

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "_core"}

    def __setstate__(self, state):
        vars(self).update(state)
        self._core = self._new()

    def sort_vertices_of_regions(self):
        """Orders the vertices of each region as they come around its point. Only for three dimensions."""
        self._core.sort_regions()
        self.regions[:] = self._core.regions()

    def calculate_areas(self):
        """The areas of the regions in three dimensions. In two dimensions, the lengths of the arcs between neighboring
        points. They sum up to the size of the sphere.
        """
        if self._dim == 3:
            self.sort_vertices_of_regions()
        return self._core.areas()
