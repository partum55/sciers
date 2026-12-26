"""``scipy.spatial`` on the Rust core: distances, kd-trees, transforms, convex hulls, Delaunay triangulations, Voronoi
diagrams, ``procrustes`` and ``geometric_slerp``.
"""

from . import distance, transform
from ._geometry import geometric_slerp, procrustes
from ._kdtree import KDTree, Rectangle, cKDTree
from ._plotutils import convex_hull_plot_2d, delaunay_plot_2d, voronoi_plot_2d
from ._qhull import ConvexHull, Delaunay, HalfspaceIntersection, QhullError, Voronoi
from ._spherical_voronoi import SphericalVoronoi

__all__ = [
    "ConvexHull", "Delaunay", "HalfspaceIntersection", "KDTree", "QhullError", "Rectangle", "SphericalVoronoi", "Voronoi",
    "cKDTree", "convex_hull_plot_2d", "delaunay_plot_2d", "distance", "geometric_slerp", "procrustes", "transform",
    "voronoi_plot_2d",
]
