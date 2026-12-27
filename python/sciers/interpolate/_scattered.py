"""Interpolation from scattered points in several dimensions."""

import warnings as _warnings

import numers as _nm

from .._sciers import _interpolate_more
from ..spatial import Delaunay as _Delaunay
from ..spatial import KDTree as _KDTree
from ._base import _coordinates, _numbers, interp1d

__all__ = ["CloughTocher2DInterpolator", "LinearNDInterpolator", "NearestNDInterpolator", "griddata"]


class GradientEstimationWarning(Warning):
    """The gradients of a ``CloughTocher2DInterpolator`` are not as accurate as asked for."""


def _check_tolerance(simplex_tolerance):
    if not simplex_tolerance > 0:
        raise ValueError("simplex_tolerance must be positive")


class _Scattered:
    """Points, moved into a unit cube for ``rescale``, and values at them."""

    def __init__(self, points, values, fill_value, rescale, ndim=None):
        self.tri = points if isinstance(points, _Delaunay) else None
        if self.tri is not None and rescale:
            raise ValueError("Rescaling is not supported when passing a Delaunay triangulation as ``points``.")
        points = _coordinates(points if self.tri is None else self.tri.points).astype(float)
        self.scale = None
        if rescale:
            self.offset, self.scale = points.mean(axis=0), _nm.ptp(points, axis=0)
            self.scale[~(self.scale > 0)] = 1.0
            points = (points - self.offset) / self.scale
        self.points = points
        self._ndim, self._fill = ndim, fill_value
        self._triangulate()
        self.values = None
        if values is not None:
            self._set_values(values, fill_value)

    def _triangulate(self):
        if self.tri is None:
            self.tri = _Delaunay(self.points)

    def _check(self, values):
        if values.shape[:1] != self.points.shape[:1]:
            raise ValueError("different number of values and points")
        if self.points.ndim != 2:
            raise ValueError("invalid shape for input data points")
        if self.points.shape[1] < 2:
            raise ValueError("input data must be at least 2-D")
        if self._ndim not in (None, self.points.shape[1]):
            raise ValueError(f"this mode of interpolation available only for {self._ndim}-D data")
        self.values_shape = values.shape[1:]
        self.is_complex = values.dtype.kind == "c"

    def _set_values(self, values, fill_value=_nm.nan):
        """Other values at the same points."""
        values = _nm.asarray(values)
        self._check(values)
        self.values = _numbers(values).reshape(len(values), -1)
        self.fill_value = (complex if self.is_complex else float)(fill_value)

    def _points_at(self, args):
        xi = _coordinates(args, self.points.shape[1])
        if xi.shape[-1] != self.points.shape[1]:
            raise ValueError("number of dimensions in xi does not match x")
        xi = xi.astype(float)
        return xi if self.scale is None else (xi - self.offset) / self.scale

    def _at(self, args, gradients, simplex_tolerance):
        _check_tolerance(simplex_tolerance)
        xi, fill = self._points_at(args), complex(self.fill_value)
        out = _interpolate_more.scattered(self.tri._core, self.values, gradients, xi.reshape(-1, xi.shape[-1]),
                                          (fill.real, fill.imag), 100 * 2.0**-52 * simplex_tolerance)
        return out.reshape(xi.shape[:-1] + self.values_shape)


class LinearNDInterpolator(_Scattered):
    """Linear interpolation on the simplices of the Delaunay triangulation of ``points``, or of a given ``Delaunay``.

    ``values`` have one entry along their first axis for each point. Points outside the hull get ``fill_value``.
    ``rescale`` makes a cube of the box around the points before they are triangulated.
    """

    def __init__(self, points, values, fill_value=_nm.nan, rescale=False):
        super().__init__(points, _nm.asarray(values), fill_value, rescale)

    def __call__(self, *args, simplex_tolerance=1.0):
        """The values at points: an array with the coordinates along the last axis, or an array for each coordinate.

        ``simplex_tolerance`` multiplies how far, relative to the simplex, a point outside still counts as inside.
        """
        return self._at(args, None, simplex_tolerance)


class CloughTocher2DInterpolator(_Scattered):
    """An interpolant in the plane with a continuous gradient: cubic polynomials on three parts of each triangle of the
    Delaunay triangulation of ``points``, or of a given ``Delaunay``.

    The gradients at the points, ``grad``, are those that bend the interpolant least along the edges, found by at most
    ``maxiter`` iterations up to ``tol``.
    """

    def __init__(self, points, values, fill_value=_nm.nan, tol=1e-6, maxiter=400, rescale=False):
        self._tol, self._maxiter = tol, maxiter
        super().__init__(points, values, fill_value, rescale, 2)

    def _set_values(self, values, fill_value=_nm.nan):
        super()._set_values(values, fill_value)
        self.grad = estimate_gradients_2d_global(self.tri, self.values, self._maxiter, self._tol)

    def __call__(self, *args, simplex_tolerance=1.0):
        """As that of :class:`LinearNDInterpolator`."""
        return self._at(args, self.grad, simplex_tolerance)


def estimate_gradients_2d_global(tri, y, maxiter=400, tol=1e-6):
    """The gradients at the points of ``tri`` of a smooth function with the values ``y``, along a new last axis."""
    y = _numbers(y)
    if y.shape[0] != tri.npoints:
        raise ValueError("'y' has a wrong number of items")
    out, converged = _interpolate_more.estimate_gradients(tri._core, y, max(int(maxiter), 0), float(tol))
    if not converged:
        _warnings.warn("Gradient estimation did not converge, the results may be inaccurate",
                       GradientEstimationWarning, stacklevel=2)
    return out


class NearestNDInterpolator(_Scattered):
    """The value ``y`` of the nearest of the points ``x``. ``tree_options`` go to ``KDTree``."""

    def __init__(self, x, y, rescale=False, tree_options=None):
        super().__init__(x, None, _nm.nan, rescale)
        self.values = _nm.asarray(y)
        self._check(self.values)
        self.tree = _KDTree(self.points, **(tree_options or {}))

    def _triangulate(self):
        pass

    def __call__(self, *args, **query_options):
        """The values at points, given as to :class:`LinearNDInterpolator`. ``query_options`` go to ``KDTree.query``.
        Where that finds no point, the value is NaN."""
        xi = self._points_at(args)
        distance, i = self.tree.query(xi.reshape(-1, xi.shape[-1]), **query_options)
        found = _nm.isfinite(distance)
        out = _nm.full(found.shape + self.values_shape, _nm.nan, dtype=self.values.dtype if self.is_complex else float)
        out[found] = self.values[i[found]]
        return out.reshape(xi.shape[:-1] + self.values_shape)


def griddata(points, values, xi, method="linear", fill_value=_nm.nan, rescale=False, simplex_tolerance=1.0):
    """The values at ``xi`` of a function known at scattered ``points``.

    ``method`` is ``"nearest"``, ``"linear"`` or ``"cubic"``, the last for one or two dimensions. Outside the hull of the
    points there is ``fill_value``, but for ``"nearest"``.
    """
    _check_tolerance(simplex_tolerance)
    points = _coordinates(points)
    ndim = points.shape[-1]
    if ndim == 1 and method in ("nearest", "linear", "cubic"):
        points = points.ravel()
        if isinstance(xi, tuple):
            if len(xi) != 1:
                raise ValueError("invalid number of dimensions in xi")
            xi, = xi
        order = _nm.argsort(points)
        return interp1d(points[order], _nm.asarray(values)[order], kind=method, axis=0, bounds_error=False,
                        fill_value="extrapolate" if method == "nearest" else fill_value)(xi)
    if method == "nearest":
        return NearestNDInterpolator(points, values, rescale=rescale)(xi)
    if method == "linear" or (method == "cubic" and ndim == 2):
        kind = LinearNDInterpolator if method == "linear" else CloughTocher2DInterpolator
        return kind(points, values, fill_value=fill_value, rescale=rescale)(xi, simplex_tolerance=simplex_tolerance)
    raise ValueError(f"Unknown interpolation method {method!r} for {ndim} dimensional data")
