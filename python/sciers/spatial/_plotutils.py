"""Plots of hulls, triangulations and diagrams in two dimensions, with Matplotlib."""

import numers as _nm

__all__ = ["convex_hull_plot_2d", "delaunay_plot_2d", "voronoi_plot_2d"]


def _axes(x, ax, what):
    if x.points.shape[1] != 2:
        raise ValueError(f"{what} is not 2-D")
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    return plt.figure().gca()


def _finish(ax, points):
    """Limits a tenth beyond the points. Returns the figure."""
    margin = 0.1 * _nm.ptp(points, axis=0)
    (left, bottom), (right, top) = (points.min(axis=0) - margin).tolist(), (points.max(axis=0) + margin).tolist()
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    return ax.figure


def delaunay_plot_2d(tri, ax=None):
    """Plots a :class:`Delaunay` triangulation in two dimensions on the axes ``ax``, or new ones. Returns the figure."""
    ax = _axes(tri, ax, "Delaunay triangulation")
    x, y = tri.points.T
    ax.plot(x, y, "o")
    ax.triplot(x, y, tri.simplices.copy())
    return _finish(ax, tri.points)


def convex_hull_plot_2d(hull, ax=None):
    """Plots a :class:`ConvexHull` in two dimensions on the axes ``ax``, or new ones. Returns the figure."""
    ax = _axes(hull, ax, "Convex hull")
    from matplotlib.collections import LineCollection

    ax.plot(hull.points[:, 0], hull.points[:, 1], "o")
    ax.add_collection(LineCollection(hull.points[hull.simplices].tolist(), colors="k", linestyle="solid"))
    return _finish(ax, hull.points)


def voronoi_plot_2d(vor, ax=None, **kw):
    """Plots a :class:`Voronoi` diagram in two dimensions on the axes ``ax``, or new ones. Returns the figure.

    ``show_points`` and ``show_vertices`` are true by default; ``line_colors``, ``line_width``, ``line_alpha`` and
    ``point_size`` are passed on. Ridges to infinity are dashed.
    """
    ax = _axes(vor, ax, "Voronoi diagram")
    from matplotlib.collections import LineCollection

    if kw.get("show_points", True):
        ax.plot(vor.points[:, 0], vor.points[:, 1], ".", markersize=kw.get("point_size"))
    if kw.get("show_vertices", True):
        ax.plot(vor.vertices[:, 0], vor.vertices[:, 1], "o")

    center, extent = vor.points.mean(axis=0), _nm.ptp(vor.points, axis=0)
    length = extent.max() * abs(extent.max() / extent.min())
    finite, infinite = [], []
    for pair, ridge in zip(vor.ridge_points, vor.ridge_vertices, strict=True):
        ends = [vor.vertices[i] for i in ridge if i >= 0]
        if len(ends) == len(ridge):
            finite.append([end.tolist() for end in ends])
            continue
        p, q = vor.points[pair[0]], vor.points[pair[1]]
        x, y = ((q - p) / _nm.linalg.norm(q - p)).tolist()
        normal = _nm.asarray([-y, x])
        # Away from the middle of the points; a furthest-site diagram has the ridge on the other side.
        away = _nm.sign(_nm.dot((p + q) / 2 - center, normal)) * (-1 if vor.furthest_site else 1)
        infinite.append([ends[0].tolist(), (ends[0] + away * length * normal).tolist()])
    style = {"colors": kw.get("line_colors", "k"), "lw": kw.get("line_width", 1.0), "alpha": kw.get("line_alpha", 1.0)}
    ax.add_collection(LineCollection(finite, linestyle="solid", **style))
    ax.add_collection(LineCollection(infinite, linestyle="dashed", **style))
    return _finish(ax, vor.points)
