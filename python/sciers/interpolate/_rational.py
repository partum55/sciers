"""Rational functions through given values."""

import warnings as _warnings
from operator import index as _index

import numers as _nm

from .._sciers import _interpolate_more
from ._base import _numbers

__all__ = ["AAA", "FloaterHormannInterpolator"]


class _Rational:
    """The function ``sum(w f / (z - x)) / sum(w / (z - x))``."""

    def __init__(self, x, y, axis=0):
        x, y = _nm.asarray(x), _nm.asarray(y)
        if x.ndim != 1:
            raise ValueError("`x` must be 1-D.")
        if y.ndim < 1:
            raise ValueError("`y` must be at least 1-D.")
        if x.size != y.shape[axis]:
            raise ValueError(f"`x` be of size {y.shape[axis]} but got size {x.size}.")
        if not _nm.isfinite(x).all():
            raise ValueError("`x` must be finite.")
        self._axis = axis
        # Single precision stays that, though everything is computed in double precision.
        self._dtype = _nm.result_type(x, y, 1.0)
        self._weights_dtype = _nm.result_type(x, 1.0)
        y = _nm.moveaxis(y, axis, 0)
        keep = _nm.isfinite(y).reshape(len(y), -1).all(axis=1)
        x, first = _nm.unique(x[keep], return_index=True)
        self._points, self._values = _numbers(x), _numbers(y[keep][first])
        self._keep()

    def _keep(self, *results):
        """Forgets the poles and roots, but for these."""
        self._found = dict(results)

    def _cast(self, x, dtype=None):
        dtype = self._dtype if dtype is None else dtype
        return x.astype(_nm.result_type(dtype, _nm.complex64) if x.dtype.kind == "c" else dtype)

    @property
    def weights(self):
        """The weights of the support points."""
        return self._cast(self._core[2], self._weights_dtype)

    def __call__(self, z):
        """The values at ``z``."""
        z = _nm.asarray(z)
        out = _interpolate_more.rational_evaluate(self._core, _numbers(z))
        out = out.astype(_nm.result_type(z, self._dtype))
        # As in SciPy, all axes of the points together stand in place of the axis of the data.
        return _nm.moveaxis(out, 0, self._axis) if z.ndim else out

    def _find(self, name, f):
        if name not in self._found:
            self._found[name] = f()
        return self._cast(self._found[name])

    def poles(self):
        """The poles."""
        return self._find("poles", lambda: _interpolate_more.rational_poles(self._core))

    def _only_numbers(self, what):
        if self._core[1].ndim > 1:
            raise NotImplementedError(f"{what} not implemented for multi-dimensional data.")

    def residues(self):
        """The residues at the poles."""
        self._only_numbers("Residues")
        self.poles()
        return self._find("residues", lambda: _interpolate_more.rational_residues(self._core, self._found["poles"]))

    def roots(self):
        """Where the function is 0."""
        self._only_numbers("Roots")
        return self._find("roots", lambda: _interpolate_more.rational_roots(self._core))


class AAA(_Rational):
    """The rational function that the AAA algorithm finds for the values ``y`` at real or complex points ``x``.

    It has as few support points as it finds for errors less than ``rtol`` times the largest value, and at most
    ``max_terms``. ``errors`` are the largest ones after each step. Points where the value is not finite are left out.
    ``clean_up`` takes away the poles with a residue next to 0.
    """

    def __init__(self, x, y, *, rtol=None, max_terms=100, clean_up=True, clean_up_tol=1e-13):
        max_terms = _index(max_terms)
        if max_terms < 1:
            raise ValueError("`max_terms` must be an integer value greater than or equal to one.")
        y = _nm.asarray(y)
        if y.ndim != 1:
            raise ValueError("`y` must be 1-D.")
        super().__init__(x, y)
        self._weights_dtype = self._dtype
        if not self._points.size:
            raise ValueError("`y` must have finite values.")
        eps = float(_nm.finfo(self._dtype).eps)
        rtol = eps**0.75 if rtol is None else float(rtol)
        self._core, errors = _interpolate_more.aaa(self._points, self._values, rtol, max_terms)
        self.errors = errors.astype(_nm.finfo(self._dtype).dtype)
        if len(errors) == max_terms:
            _warnings.warn(f"AAA failed to converge within {max_terms} iterations.", RuntimeWarning, stacklevel=2)
        if clean_up:
            self.clean_up(clean_up_tol)

    @property
    def support_points(self):
        """The points where the function has exactly the given values."""
        return self._cast(self._core[0])

    @property
    def support_values(self):
        """The values there."""
        return self._cast(self._core[1])

    def clean_up(self, cleanup_tol=1e-13):
        """Takes away the poles whose residue, relative to the distance to the next point, is less than ``cleanup_tol``
        times the geometric mean of the values. How many these were."""
        core, count = _interpolate_more.rational_clean_up(self._core, self._points, self._values, float(cleanup_tol))
        if count:
            _warnings.warn(f"{count} Froissart doublets detected.", RuntimeWarning, stacklevel=2)
            self._core = core
            self._keep()
        return count


class FloaterHormannInterpolator(_Rational):
    """The rational function through all points that mixes the polynomials through each ``d + 1`` of them. It has no real
    poles. ``axis`` is that of the points in ``values``."""

    def __init__(self, points, values, *, d=3, axis=0):
        d = _index(d)
        if not 0 <= d < len(points):
            raise ValueError("`d` must satisfy 0 <= d < n")
        super().__init__(points, values, axis)
        self._core = _interpolate_more.floater_hormann(self._points, self._values, d)
