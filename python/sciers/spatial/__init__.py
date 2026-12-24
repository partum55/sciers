"""``scipy.spatial`` on the Rust core: distances, kd-trees, transforms, ``procrustes`` and ``geometric_slerp``.

The Qhull triangulations and hulls are not implemented.
"""

from . import distance, transform
from ._geometry import geometric_slerp, procrustes
from ._kdtree import KDTree, Rectangle, cKDTree

__all__ = ["KDTree", "Rectangle", "cKDTree", "distance", "geometric_slerp", "procrustes", "transform"]
