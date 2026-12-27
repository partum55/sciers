"""Piecewise polynomials of several variables."""

from operator import index as _index

import numers as _nm

from .._sciers import _interpolate, _interpolate_more
from ._base import _coordinates, _numbers

__all__ = ["NdPPoly"]


class NdPPoly:
    """Polynomials on the boxes between the breakpoints ``x``, an ascending array for each axis.

    The first axes of ``c`` are the powers of the distance from the lower corner, the highest first, one axis of ``c`` for
    each axis of the space. Then come the axes of the boxes.
    """

    def __init__(self, c, x, extrapolate=None):
        self.x = tuple(_nm.asarray(v, dtype=float) for v in x)
        self.c, ndim = _numbers(c), len(self.x)
        self.extrapolate = True if extrapolate is None else bool(extrapolate)
        if any(v.ndim != 1 for v in self.x):
            raise ValueError("x arrays must all be 1-dimensional")
        if any(v.size < 2 for v in self.x):
            raise ValueError("x arrays must all contain at least 2 points")
        if self.c.ndim < 2 * ndim:
            raise ValueError("c must have at least 2*len(x) dimensions")
        if any((v[1:] < v[:-1]).any() for v in self.x):
            raise ValueError("x-coordinates are not in increasing order")
        if any(a != v.size - 1 for a, v in zip(self.c.shape[ndim:2 * ndim], self.x, strict=True)):
            raise ValueError("x and c do not agree on the number of intervals")

    @classmethod
    def construct_fast(cls, c, x, extrapolate=None):
        """The same without checks."""
        self = object.__new__(cls)
        self.c, self.x = c, tuple(x)
        self.extrapolate = True if extrapolate is None else extrapolate
        return self

    def _mode(self, extrapolate):
        return self.extrapolate if extrapolate is None else bool(extrapolate)

    def __call__(self, x, nu=None, extrapolate=None):
        """The values at points, rows of coordinates or an array for each, or the derivatives of the orders ``nu``."""
        ndim = len(self.x)
        x = _coordinates(x)
        nu = [0] * ndim if nu is None else _nm.asarray(nu).tolist()
        if not isinstance(nu, list) or len(nu) != ndim or any(isinstance(n, list) for n in nu):
            raise ValueError("invalid number of derivative orders nu")
        nu = [_index(n) for n in nu]
        if any(n < 0 for n in nu):
            raise ValueError("Order of derivative cannot be negative")
        if x.shape[-1] != ndim:
            raise ValueError("xp has incompatible shape")
        points = x.reshape(-1, ndim).astype(float)
        out = _interpolate_more.nd_ppoly(self.c, list(self.x), points, nu, self._mode(extrapolate))
        return out.reshape(x.shape[:-1] + self.c.shape[2 * ndim:])

    def _along(self, axis):
        """The polynomials of one variable along an axis, as :class:`PPoly` has them."""
        return _nm.moveaxis(self.c, (axis, len(self.x) + axis), (0, 1)), self.x[axis], False

    def derivative(self, nu):
        """The piecewise polynomial that is the derivative of the orders ``nu`` along the axes."""
        out = self.construct_fast(self.c.copy(), self.x, self.extrapolate)
        for axis, n in enumerate(nu):
            if n:
                c = _interpolate.ppoly_derivative(out._along(axis), _index(n))
                out.c = _nm.moveaxis(c, (0, 1), (axis, len(self.x) + axis))
        return out

    def antiderivative(self, nu):
        """The antiderivative of the orders ``nu`` along the axes that is 0 at the first breakpoints."""
        return self.derivative([-_index(n) for n in nu])

    def integrate_1d(self, a, b, axis, extrapolate=None):
        """The integral from ``a`` to ``b`` along an axis: a function of the other variables, or numbers if there are
        none."""
        extrapolate, axis = self._mode(extrapolate), _index(axis) % len(self.x)
        out = _interpolate.ppoly_integrate(self._along(axis), float(a), float(b), extrapolate)
        if len(self.x) == 1:
            return out
        return self.construct_fast(out, self.x[:axis] + self.x[axis + 1:], extrapolate)

    def integrate(self, ranges, extrapolate=None):
        """The integral over the box with these ranges, a pair for each axis."""
        extrapolate = self._mode(extrapolate)
        if not hasattr(ranges, "__len__") or len(ranges) != len(self.x):
            raise ValueError("Range not a sequence of correct length")
        out = self
        for a, b in ranges:
            out = out.integrate_1d(a, b, 0, extrapolate)
        return out
