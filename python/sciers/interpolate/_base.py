"""``scipy.interpolate`` on the Rust core.

Interpolants are objects to call with new points; they hold ``numers.Array`` and give ``numers.Array``.
"""

import math as _math
import warnings as _warnings
from bisect import bisect_right as _bisect_right
from operator import index as _index

import numers as _nm

from .._sciers import _interpolate, _interpolate_more
from ..sparse import csr_array as _csr_array

__all__ = ["Akima1DInterpolator", "BPoly", "BSpline", "BarycentricInterpolator", "CubicHermiteSpline", "CubicSpline",
           "InterpolatedUnivariateSpline", "KroghInterpolator", "LSQUnivariateSpline", "NdBSpline", "PPoly",
           "PchipInterpolator", "RBFInterpolator", "RegularGridInterpolator", "UnivariateSpline",
           "barycentric_interpolate", "insert", "interp1d", "interpn", "krogh_interpolate",
           "make_interp_spline", "make_lsq_spline", "make_smoothing_spline", "pchip_interpolate", "spalde",
           "splantider", "splder", "splev", "splint", "splprep", "splrep", "sproot"]


def _numbers(x, finite=False):
    """An array of ``float`` or ``complex``."""
    x = _nm.asarray(x)
    x = x.astype(complex if x.dtype.kind == "c" else float)
    if finite and not _nm.isfinite(x).all():
        raise ValueError("Array must not contain infs or nans.")
    return x


def _axis_of(axis, ndim):
    axis = _index(axis)
    if not -ndim <= axis < ndim:
        raise _nm.exceptions.AxisError(axis, ndim)
    return axis % ndim


def _mode(extrapolate):
    """``"periodic"`` or whether to extrapolate."""
    return extrapolate if isinstance(extrapolate, str) and extrapolate == "periodic" else bool(extrapolate)


def _put_back(out, nx, axis, lead=0):
    """A result whose axes are ``lead`` ones, those of the points and those of a value, with the axes of the points in
    place of the axis that the data had."""
    if axis == 0:
        return out
    at = lead + nx
    return out.transpose([*range(lead), *range(at, at + axis), *range(lead, at), *range(at + axis, out.ndim)])


def _is_scalar(x):
    return _nm.isscalar(x) or getattr(x, "shape", None) == ()


# Piecewise polynomials


class _Piecewise:
    """Polynomials on the pieces between breakpoints ``x``; ``c`` holds the coefficients along its first axis and the
    pieces along the second."""

    _bernstein = False

    def __init__(self, c, x, extrapolate=None, axis=0):
        c, self.x = _numbers(c), _nm.asarray(x, dtype=float)
        self.extrapolate = True if extrapolate is None else _mode(extrapolate)
        if c.ndim < 2:
            raise ValueError("Coefficients array must be at least 2-dimensional.")
        if not 0 <= axis < c.ndim - 1:
            raise ValueError(f"axis={axis} must be between 0 and {c.ndim - 1}")
        self.axis = axis
        if axis != 0:
            c = _nm.moveaxis(_nm.moveaxis(c, axis + 1, 0), axis + 1, 0)
        self.c = c
        if self.x.ndim != 1:
            raise ValueError("x must be 1-dimensional")
        _interpolate.ppoly_check(self._poly)

    @property
    def _poly(self):
        return self.c, self.x, self._bernstein

    @classmethod
    def construct_fast(cls, c, x, extrapolate=None, axis=0):
        """The same without checks. ``c`` is as in the attribute ``c``, whatever the axis."""
        self = object.__new__(cls)
        self.c, self.x, self.axis = _nm.asarray(c), _nm.asarray(x), axis
        self.extrapolate = True if extrapolate is None else extrapolate
        return self

    def __call__(self, x, nu=0, extrapolate=None):
        """The derivative of order ``nu`` at ``x``."""
        x, nu = _nm.asarray(x), _index(nu)
        if nu < 0:
            raise ValueError("Order of derivative cannot be negative")
        extrapolate = self.extrapolate if extrapolate is None else extrapolate
        out = _interpolate.ppoly_evaluate(self._poly, x, nu, _mode(extrapolate))
        return _put_back(out, x.ndim, self.axis)

    def derivative(self, nu=1):
        """The piecewise polynomial that is the derivative of order ``nu``."""
        c = _interpolate.ppoly_derivative(self._poly, _index(nu)) if nu else self.c.copy()
        # What a periodic function adds up to is not periodic.
        extrapolate = False if nu < 0 and _mode(self.extrapolate) == "periodic" else self.extrapolate
        return self.construct_fast(c, self.x, extrapolate, self.axis)

    def antiderivative(self, nu=1):
        """The antiderivative of order ``nu`` that is 0 at the first breakpoint."""
        return self.derivative(-_index(nu))

    def integrate(self, a, b, extrapolate=None):
        """The integral from ``a`` to ``b``."""
        extrapolate = self.extrapolate if extrapolate is None else extrapolate
        return _interpolate.ppoly_integrate(self._poly, float(a), float(b), _mode(extrapolate))

    def extend(self, c, x):
        """Adds pieces after the last or before the first breakpoint."""
        c, x = _nm.asarray(c), _nm.asarray(x)
        if c.ndim < 2:
            raise ValueError("invalid dimensions for c")
        if x.ndim != 1:
            raise ValueError("invalid dimensions for x")
        if x.shape[0] != c.shape[1]:
            raise ValueError(f"Shapes of x {x.shape} and c {c.shape} are incompatible")
        if c.ndim != self.c.ndim or c.shape[2:] != self.c.shape[2:]:
            raise ValueError(f"Shapes of c {c.shape} and self.c {self.c.shape} are incompatible")
        if c.size == 0:
            return
        dx = _nm.diff(x)
        if not ((dx >= 0).all() or (dx <= 0).all()):
            raise ValueError("`x` is not sorted.")
        up = bool(self.x[-1] >= self.x[0])
        if not (x[-1] >= x[0] if up else x[-1] <= x[0]):
            raise ValueError("`x` is in the different order than `self.x`.")
        if x[0] >= self.x[-1] if up else x[0] <= self.x[-1]:
            first, last, self.x = self.c, c, _nm.concatenate((self.x, x))
        elif x[-1] <= self.x[0] if up else x[-1] >= self.x[0]:
            first, last, self.x = c, self.c, _nm.concatenate((x, self.x))
        else:
            raise ValueError("`x` is neither on the left or on the right from `self.x`.")
        k = max(c.shape[0], self.c.shape[0])

        def filled(c):
            return _nm.concatenate((_nm.zeros((k - c.shape[0], *c.shape[1:])), _numbers(c)))

        self.c = _nm.concatenate((filled(first), filled(last)), axis=1)


class PPoly(_Piecewise):
    """Piecewise polynomials in powers of ``x - x[i]``, the highest first."""

    def solve(self, y=0.0, discontinuity=True, extrapolate=None):
        """Where the polynomials are ``y``. Several of them give nested lists of arrays, as numers has no arrays of
        objects."""
        extrapolate = self.extrapolate if extrapolate is None else extrapolate
        roots = _interpolate.ppoly_solve(self._poly, float(y), bool(discontinuity), bool(extrapolate))
        if self.c.ndim == 2:
            return roots[0]
        for n in self.c.shape[:2:-1]:
            roots = [roots[i:i + n] for i in range(0, len(roots), n)]
        return roots

    def roots(self, discontinuity=True, extrapolate=None):
        """Where the polynomials are 0."""
        return self.solve(0, discontinuity, extrapolate)

    @classmethod
    def from_spline(cls, tck, extrapolate=None):
        """The polynomials of a ``BSpline`` or a tuple ``(t, c, k)``."""
        if isinstance(tck, BSpline):
            extrapolate = tck.extrapolate if extrapolate is None else extrapolate
            tck = tck.tck
        t, c, k = _tck(tck)
        spline = t.tolist(), c, k
        c = [_interpolate.bspline_evaluate(spline, t[:-1], m, True) / _math.factorial(m) for m in range(k, -1, -1)]
        return cls.construct_fast(_nm.stack(c), t, extrapolate)

    @classmethod
    def from_bernstein_basis(cls, bp, extrapolate=None):
        """The same polynomials as those of a ``BPoly``."""
        if not isinstance(bp, BPoly):
            raise TypeError(f".from_bernstein_basis only accepts BPoly instances. Got {type(bp)} instead.")
        extrapolate = bp.extrapolate if extrapolate is None else extrapolate
        return cls.construct_fast(_interpolate.ppoly_convert(bp._poly), bp.x, extrapolate, bp.axis)


class BPoly(_Piecewise):
    """Piecewise polynomials as sums of Bernstein polynomials."""

    _bernstein = True

    def extend(self, c, x):
        c = _nm.asarray(c)
        if c.ndim and c.shape[0]:
            k = max(self.c.shape[0], c.shape[0])
            self.c = self._raise_degree(self.c, k - self.c.shape[0])
            c = self._raise_degree(c, k - c.shape[0])
        super().extend(c, x)

    extend.__doc__ = _Piecewise.extend.__doc__

    @classmethod
    def from_power_basis(cls, pp, extrapolate=None):
        """The same polynomials as those of a ``PPoly``."""
        if not isinstance(pp, PPoly):
            raise TypeError(f".from_power_basis only accepts PPoly instances. Got {type(pp)} instead.")
        extrapolate = pp.extrapolate if extrapolate is None else extrapolate
        return cls.construct_fast(_interpolate.ppoly_convert(pp._poly), pp.x, extrapolate, pp.axis)

    @classmethod
    def from_derivatives(cls, xi, yi, orders=None, extrapolate=None):
        """The polynomials with the values and derivatives ``yi[i]`` at ``xi[i]``."""
        xi = _nm.asarray(xi)
        if len(xi) != len(yi):
            raise ValueError("xi and yi need to have the same length")
        if (_nm.diff(xi) <= 0).any():
            raise ValueError("x coordinates are not in increasing order")
        yi, m = [_nm.asarray(y) for y in yi], len(xi) - 1
        if any(y.ndim == 0 for y in yi):
            raise ValueError("Using a 1-D array for y? Please .reshape(-1, 1).")
        k = max(len(yi[i]) + len(yi[i + 1]) for i in range(m))
        if orders is None:
            orders = [None] * m
        else:
            if _is_scalar(orders):
                orders = [_index(orders)] * m
            k = max(k, *orders)
            if any(o <= 0 for o in orders):
                raise ValueError("Orders must be positive.")
        c = []
        for i, order in enumerate(orders):
            y1, y2 = yi[i], yi[i + 1]
            n1, n2 = len(y1), len(y2)
            if order is not None:
                n = order + 1
                n1 = min(n // 2, len(y1))
                n2 = min(n - n1, len(y2))
                n1 = min(n - n2, len(y2))
                if n1 + n2 != n:
                    raise ValueError(f"Point {xi[i]} has {len(y1)} derivatives, point {xi[i + 1]} has {len(y2)} "
                                     f"derivatives, but order {order} requested")
                if n1 > len(y1):
                    raise ValueError("`order` input incompatible with length y1 or y2.")
            b = cls._construct_from_derivatives(xi[i], xi[i + 1], y1[:n1], y2[:n2])
            c.append(cls._raise_degree(b, max(k - len(b), 0)))
        return cls(_nm.stack(c, axis=1), xi, extrapolate)

    @staticmethod
    def _construct_from_derivatives(xa, xb, ya, yb):
        return _interpolate.from_derivatives(float(xa), float(xb), ya, yb)

    @staticmethod
    def _raise_degree(c, d):
        return _interpolate.raise_degree(c, d) if d else _nm.asarray(c)


def _data(x, y, axis, dydx=None):
    """The points, and values and derivatives with their axis first."""
    x, y = _numbers(x), _numbers(y)
    if x.dtype.kind == "c":
        raise ValueError("`x` must contain real values.")
    if dydx is not None:
        dydx = _numbers(dydx)
        if y.shape != dydx.shape:
            raise ValueError("The shapes of `y` and `dydx` must be identical.")
    if y.ndim == 0:
        raise ValueError("`y` must be at least 1-dimensional.")
    axis %= y.ndim
    if x.ndim != 1:
        raise ValueError("`x` must be 1-dimensional.")
    if x.shape[0] < 2:
        raise ValueError("`x` must contain at least 2 elements.")
    if x.shape[0] != y.shape[axis]:
        raise ValueError(f"The length of `y` along `axis`={axis} doesn't match the length of `x`")
    return x, _nm.moveaxis(y, axis, 0), axis, None if dydx is None else _nm.moveaxis(dydx, axis, 0)


class CubicHermiteSpline(PPoly):
    """Cubics with the values ``y`` and the derivatives ``dydx`` at ``x``."""

    def __init__(self, x, y, dydx, axis=0, extrapolate=None):
        x, y, axis, dydx = _data(x, y, axis, dydx)
        self._set(_interpolate.hermite(x, y, dydx), x, axis, extrapolate)

    def _set(self, c, x, axis, extrapolate):
        self.c, self.x, self.axis = c, x, axis
        self.extrapolate = True if extrapolate is None else _mode(extrapolate)


def _only_real(y, name):
    if y.dtype.kind == "c":
        raise ValueError(f"`{name}` only works with real values for `y`. If you are trying to use the real components of "
                         f"the passed array, use `np.real` on the array before passing to `{name}`.")


class PchipInterpolator(CubicHermiteSpline):
    """Cubics that go up and down only where the data do (Fritsch and Butland)."""

    def __init__(self, x, y, axis=0, extrapolate=None):
        x, y, axis, _ = _data(x, y, axis)
        _only_real(y, "PchipInterpolator")
        self._set(_interpolate.pchip(x, y), x, axis, extrapolate)


class Akima1DInterpolator(CubicHermiteSpline):
    """Cubics that an outlier disturbs only nearby. Does not extrapolate unless asked to."""

    def __init__(self, x, y, axis=0, *, method="akima", extrapolate=None):
        if method not in ("akima", "makima"):
            raise NotImplementedError(f"`method`={method} is unsupported.")
        x, y, axis, _ = _data(x, y, axis)
        _only_real(y, "Akima1DInterpolator")
        extrapolate = False if extrapolate is None else extrapolate
        self._set(_interpolate.akima(x, y, method == "makima"), x, axis, extrapolate)

    def extend(self, c, x, right=True):
        raise NotImplementedError("Extending a 1-D Akima interpolator is not yet implemented")

    @classmethod
    def from_spline(cls, tck, extrapolate=None):
        raise NotImplementedError("This method does not make sense for an Akima interpolator.")

    @classmethod
    def from_bernstein_basis(cls, bp, extrapolate=None):
        raise NotImplementedError("This method does not make sense for an Akima interpolator.")


class CubicSpline(CubicHermiteSpline):
    """Cubics with two continuous derivatives.

    ``bc_type`` is ``"not-a-knot"``, ``"periodic"``, ``"clamped"`` or ``"natural"``, or a pair for the two ends of these
    or of tuples ``(order, value)`` that give the first or second derivative.
    """

    def __init__(self, x, y, axis=0, bc_type="not-a-knot", extrapolate=None):
        x, y, axis, _ = _data(x, y, axis)
        if isinstance(bc_type, str):
            if bc_type == "periodic" and not _nm.allclose(y[0], y[-1], rtol=1e-15, atol=1e-15):
                raise ValueError(f"The first and last `y` point along axis {axis} must be identical (within machine "
                                 "precision) when bc_type='periodic'.")
            bc_type = (bc_type, bc_type)
        elif len(bc_type) != 2:
            raise ValueError("`bc_type` must contain 2 elements to specify start and end conditions.")
        elif any(isinstance(b, str) and b == "periodic" for b in bc_type):
            raise ValueError("'periodic' `bc_type` is defined for both curve ends and cannot be used with other "
                             "boundary conditions.")
        start, end = (self._condition(b, y.shape[1:]) for b in bc_type)
        if extrapolate is None:
            extrapolate = "periodic" if start == "periodic" else True
        self._set(_interpolate.cubic_spline(x, y, start, end), x, axis, extrapolate)

    @staticmethod
    def _condition(bc, shape):
        if isinstance(bc, str):
            if bc in ("clamped", "natural"):
                return 1 if bc == "clamped" else 2, _nm.zeros(shape)
            if bc not in ("not-a-knot", "periodic"):
                raise ValueError(f"bc_type={bc} is not allowed.")
            return bc
        try:
            order, value = bc
        except Exception as e:
            raise ValueError("A specified derivative value must be given in the form (order, value).") from e
        if order not in (1, 2):
            raise ValueError("The specified derivative order must be 1 or 2.")
        value = _nm.asarray(value)
        if value.shape != shape:
            raise ValueError(f"`deriv_value` shape {value.shape} is not the expected one {shape}.")
        return order, value


def pchip_interpolate(xi, yi, x, der=0, axis=0):
    """The values, or the derivatives of the orders ``der``, of a ``PchipInterpolator`` at ``x``."""
    p = PchipInterpolator(xi, yi, axis=axis)
    if _is_scalar(der):
        return p(x, der)
    return [p(x, nu) for nu in der]


# Splines


def _tck(tck):
    t, c, k = tck
    t, c, k = _nm.asarray(t, dtype=float), _numbers(c), _index(k)
    if len(c) < len(t) - k - 1:
        raise ValueError(f"there must be >=n-k-1 coefficients for n={len(t)} knots and the degree k={k}, got {len(c)}")
    return t, c, k


class BSpline:
    """A spline of degree ``k`` with the knots ``t`` and the coefficients ``c``."""

    def __init__(self, t, c, k, extrapolate=True, axis=0):
        t, c, self.k = _nm.asarray(t, dtype=float), _numbers(c), _index(k)
        self.extrapolate = _mode(extrapolate)
        if c.ndim < 1:
            raise ValueError("Coefficients must be at least 1-dimensional.")
        self.axis = _axis_of(axis, c.ndim)
        if self.k < 0:
            raise ValueError("Spline order cannot be negative.")
        self.t, self.c = t, _nm.moveaxis(c, self.axis, 0)
        _interpolate.bspline_check(self.t, self.c, self.k)

    @classmethod
    def construct_fast(cls, t, c, k, extrapolate=True, axis=0):
        """The same without checks. ``c`` is as in the attribute ``c``, whatever the axis."""
        self = object.__new__(cls)
        self.t, self.c, self.k = _nm.asarray(t), _nm.asarray(c), k
        self.extrapolate, self.axis = extrapolate, axis
        return self

    @property
    def tck(self):
        """Knots, coefficients and degree."""
        return self.t, self.c, self.k

    @property
    def _core(self):
        return self.t.tolist(), self.c, self.k

    @classmethod
    def basis_element(cls, t, extrapolate=True):
        """The B-spline with the knots ``t``."""
        t = _nm.asarray(t, dtype=float)
        k = t.shape[0] - 2
        if k < 0:
            raise ValueError("BSpline.basis_element requires at least 2 knots")
        t = _nm.concatenate((_nm.full(k, t[0] - 1), t, _nm.full(k, t[-1] + 1)))
        c = _nm.zeros(t.shape)
        c[k] = 1.0
        return cls.construct_fast(t, c, k, extrapolate)

    @classmethod
    def design_matrix(cls, x, t, k, extrapolate=False):
        """The values at ``x`` of all B-splines with the knots ``t``, a row for each point: a sparse matrix in CSR
        format with the ``k + 1`` values that can be other than zero in each row."""
        k = _index(k)
        if k < 0:
            raise ValueError("Spline order cannot be negative.")
        x, t = _nm.atleast_1d(_numbers(x, True)), _numbers(t, True)
        shape, (indptr, indices, data) = _interpolate.design_matrix(x, t, k, _mode(extrapolate))
        return _csr_array((data, indices, indptr), shape=shape)

    def __call__(self, x, nu=0, extrapolate=None):
        """The derivative of order ``nu`` at ``x``."""
        x, nu = _nm.asarray(x), _index(nu)
        if nu < 0:
            raise ValueError("Order of derivative cannot be negative")
        extrapolate = self.extrapolate if extrapolate is None else extrapolate
        out = _interpolate.bspline_evaluate(self._core, x, nu, _mode(extrapolate))
        return _put_back(out, x.ndim, self.axis)

    def derivative(self, nu=1):
        """The spline that is the derivative of order ``nu``."""
        t, c, k = _interpolate.bspline_derivative(self._core, _index(nu))
        extrapolate = False if nu < 0 and _mode(self.extrapolate) == "periodic" else self.extrapolate
        return self.construct_fast(t, c, k, extrapolate, self.axis)

    def antiderivative(self, nu=1):
        """The antiderivative of order ``nu`` that is 0 at the first knot."""
        return self.derivative(-_index(nu))

    def integrate(self, a, b, extrapolate=None):
        """The integral from ``a`` to ``b``. Without extrapolation the spline counts as 0 outside its knots."""
        extrapolate = self.extrapolate if extrapolate is None else extrapolate
        return _interpolate.bspline_integrate(self._core, float(a), float(b), _mode(extrapolate))

    @classmethod
    def from_power_basis(cls, pp, bc_type="not-a-knot"):
        """The same spline as a ``CubicSpline`` with this ``bc_type``."""
        if not isinstance(pp, CubicSpline):
            raise NotImplementedError(f"Only CubicSpline objects are accepted for now. Got {type(pp)} instead.")
        if bc_type not in ("not-a-knot", "natural", "clamped", "periodic"):
            raise TypeError(f"Unknown boundary condition: {bc_type}")
        x = pp.x
        y = pp(x)
        y = _nm.moveaxis(y, pp.axis, 0)
        # The spline is known by its values, and by its slopes at the ends if there are more knots.
        if bc_type == "periodic":
            s = make_interp_spline(x, y, bc_type="periodic")
        elif bc_type == "not-a-knot":
            s = make_interp_spline(x, y)
        else:
            ends = _nm.moveaxis(pp(x[[0, -1]], 1), pp.axis, 0)
            s = make_interp_spline(x, y, bc_type=([(1, ends[0])], [(1, ends[1])]))
        return cls.construct_fast(s.t, s.c, s.k, pp.extrapolate, pp.axis)

    def insert_knot(self, x, m=1):
        """The same spline with ``m`` more knots at ``x``."""
        x = float(x)
        if x < self.t[self.k] or x > self.t[-self.k - 1]:
            raise ValueError(f"Cannot insert a knot at {x}.")
        if m <= 0:
            raise ValueError(f"`m` must be positive, got m = {m!r}.")
        core = self._core
        for _ in range(m):
            t, c, k = _interpolate.bspline_insert(core, x, _mode(self.extrapolate) == "periodic")
            core = t.tolist(), c, k
        return self.construct_fast(t, c[:len(t) - k - 1 + max(len(self.c) + k + 1 - len(self.t), 0)], k,
                                   self.extrapolate, self.axis)


def _derivatives(deriv, shape):
    """The orders and values of the derivatives at one end."""
    if deriv is None:
        return [], _nm.zeros((0, *shape))
    if isinstance(deriv, str):
        if deriv not in ("clamped", "natural"):
            raise ValueError(f"Unknown boundary condition : {deriv}")
        return [1 if deriv == "clamped" else 2], _nm.zeros((1, *shape))
    try:
        orders, values = zip(*deriv, strict=True)
    except TypeError as e:
        raise ValueError("Derivatives, `bc_type`, should be specified as a pair of iterables of pairs of (order, "
                         "value).") from e
    except ValueError:
        return [], _nm.zeros((0, *shape))
    return [_index(o) for o in orders], _nm.stack([_numbers(v) for v in values]).reshape(-1, *shape)


def make_interp_spline(x, y, k=3, t=None, bc_type=None, axis=0, check_finite=True):
    """The ``BSpline`` of degree ``k`` through the points. ``bc_type`` is ``"not-a-knot"``, ``"periodic"``,
    ``"clamped"``, ``"natural"`` or a pair of lists of ``(order, value)`` of derivatives at the ends."""
    left = right = None
    if isinstance(bc_type, str):
        if bc_type not in ("not-a-knot", "periodic"):
            left = right = bc_type
    elif bc_type is not None:
        try:
            left, right = bc_type
        except TypeError as e:
            raise ValueError(f"Unknown boundary condition: {bc_type}") from e
    x, y = _numbers(x, check_finite), _numbers(y, check_finite)
    axis = _axis_of(axis, y.ndim)
    y, k = _nm.moveaxis(y, axis, 0), _index(k)
    periodic = isinstance(bc_type, str) and bc_type == "periodic"
    if periodic and not _nm.allclose(y[0], y[-1], atol=1e-15):
        raise ValueError("First and last points does not match while periodic case expected")
    if x.size != y.shape[0]:
        raise ValueError(f"Shapes of x {x.shape} and y {y.shape} are incompatible")
    if x.ndim == 1 and (x[1:] == x[:-1]).any():
        raise ValueError("Expect x to not have duplicates")
    if x.ndim != 1 or (x[1:] < x[:-1]).any():
        raise ValueError("Expect x to be a 1D strictly increasing sequence.")
    if k == 0:
        if not (t is None and left is None and right is None):
            raise ValueError("Too much info for k=0: t and bc_type can only be None.")
        return BSpline.construct_fast(_nm.concatenate((x, x[-1:])), y, k, axis=axis)
    if k == 1 and t is None:
        if not (left is None and right is None):
            raise ValueError("Too much info for k=1: bc_type can only be None.")
        return BSpline.construct_fast(_nm.concatenate((x[:1], x, x[-1:])), y, k, axis=axis)
    if k < 0:
        raise ValueError("Expect non-negative k.")
    if periodic:
        if t is not None:
            raise NotImplementedError("For periodic case t is constructed automatically and can not be passed manually")
        t, c, k = _interpolate.periodic_spline(x, y, k)
        return BSpline.construct_fast(t, c, k, "periodic", axis)
    if t is not None:
        t = _numbers(t, check_finite)
    elif left is None and right is None:
        t = _interpolate.not_a_knot(x.tolist(), k)
    else:
        t = _nm.concatenate((_nm.repeat(x[:1], k), x, _nm.repeat(x[-1:], k)))
    if t.ndim != 1 or (t[1:] < t[:-1]).any():
        raise ValueError("Expect t to be a 1-D sorted array_like.")
    if t.size < x.size + k + 1:
        raise ValueError(f"Got {t.size} knots, need at least {x.size + k + 1}.")
    if x[0] < t[k] or x[-1] > t[-k]:
        raise ValueError(f"Out of bounds w/ x = {x}.")
    start, end = _derivatives(left, y.shape[1:]), _derivatives(right, y.shape[1:])
    for (orders, _), at in ((start, x[0]), (end, x[-1])):
        if not all(0 <= o <= k for o in orders):
            raise ValueError(f"Bad boundary conditions at {at}.")
    more, given = t.size - k - 1 - x.size, (len(start[0]), len(end[0]))
    if more != sum(given):
        raise ValueError(f"The number of derivatives at boundaries does not match: expected {more}, got "
                         f"{given[0]}+{given[1]}")
    return BSpline.construct_fast(t, _interpolate.interp_spline(x, y, t, k, start, end), k, axis=axis)


def make_lsq_spline(x, y, t, k=3, w=None, axis=0, check_finite=True, *, method="qr"):
    """The ``BSpline`` with the knots ``t`` that is nearest to the points. Both methods give the same here."""
    x, y, t = _numbers(x, check_finite), _numbers(y, check_finite), _numbers(t, check_finite)
    w = _nm.ones(x.shape) if w is None else _numbers(w, check_finite)
    k, axis = _index(k), _axis_of(axis, y.ndim)
    y = _nm.moveaxis(y, axis, 0)
    if x.ndim != 1:
        raise ValueError("Expect x to be a 1-D sequence.")
    if x.shape[0] < k + 1:
        raise ValueError("Need more x points.")
    if k < 0:
        raise ValueError("Expect non-negative k.")
    if t.ndim != 1 or (t[1:] < t[:-1]).any():
        raise ValueError("Expect t to be a 1D strictly increasing sequence.")
    if x.size != y.shape[0]:
        raise ValueError(f"Shapes of x {x.shape} and y {y.shape} are incompatible")
    if k > 0 and ((x < t[k]) | (x > t[-k])).any():
        raise ValueError(f"Out of bounds w/ x = {x}.")
    if x.size != w.size:
        raise ValueError(f"Shapes of x {x.shape} and w {w.shape} are incompatible")
    if method == "norm-eq" and (x[1:] <= x[:-1]).any():
        raise ValueError("Expect x to be a 1D strictly increasing sequence.")
    if method == "qr" and (x[1:] < x[:-1]).any():
        raise ValueError("Expect x to be a 1D non-decreasing sequence.")
    if method not in ("qr", "norm-eq"):
        raise ValueError(f"Unknown method ={method!r}.")
    return BSpline.construct_fast(t, _interpolate.lsq_spline(x, y, t, k, w), k, axis=axis)


def make_smoothing_spline(x, y, w=None, lam=None, *, axis=0):
    """The cubic spline that weighs its distance to the points against ``lam`` times the integral of the square of its
    second derivative. Without ``lam``, generalized cross-validation chooses it for each column of ``y``."""
    x, y = _nm.asarray(x, dtype=float), _nm.asarray(y, dtype=float)
    if (x[1:] <= x[:-1]).any():
        raise ValueError("``x`` should be an ascending array")
    if x.ndim != 1 or x.shape[0] != y.shape[axis]:
        raise ValueError(f"``x`` should be 1D and x.shape = {x.shape!r} == y.shape = {y.shape!r}")
    w = _nm.ones(x.shape) if w is None else _nm.asarray(w, dtype=float)
    if (w <= 0).any():
        raise ValueError("Invalid vector of weights")
    if x.shape[0] <= 4:
        raise ValueError("``x`` and ``y`` length must be at least 5")
    axis = _axis_of(axis, y.ndim)
    y = _nm.moveaxis(y, axis, 0)
    columns = y.reshape(x.shape[0], -1)
    lam = None if lam is None else float(lam)
    fits = [_interpolate.smoothing_spline(x, columns[:, j], w, lam) for j in range(columns.shape[1])]
    c = _nm.stack([f[1] for f in fits], axis=1)
    return BSpline.construct_fast(fits[0][0], c.reshape(-1, *y.shape[1:]), 3, axis=axis)


# The splines of FITPACK, as tuples of knots, coefficients and degree


def _parametric(c):
    """The coefficients of each coordinate of a curve, or ``None`` for one function."""
    if isinstance(c, _nm.Array) or hasattr(c, "ndim"):
        return list(c) if c.ndim > 1 else None
    return c if len(c) and hasattr(c[0], "__len__") else None


def splrep(x, y, w=None, xb=None, xe=None, k=3, task=0, s=None, t=None, full_output=0, per=0, quiet=1):
    """The spline ``(t, c, k)`` for the points: through them all (``s=0``), as smooth as the sum of squares ``s`` lets it
    be, or the nearest with the inner knots ``t``."""
    x, y = _nm.atleast_1d(_nm.asarray(x, dtype=float)), _nm.atleast_1d(_nm.asarray(y, dtype=float))
    m = len(x)
    if s is None:
        s = 0.0 if w is None else m - _math.sqrt(2 * m)
    w = _nm.ones(m) if w is None else _nm.atleast_1d(_nm.asarray(w, dtype=float))
    if len(w) != m:
        raise TypeError(f"len(w)={len(w)} is not equal to m={m}")
    if m != len(y):
        raise TypeError("Lengths of the first three arguments (x,y,w) must be equal")
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1-dimensional")
    if t is not None:
        task = -1
    tck, fp, ier, _last["splrep"] = _fit(x, y, w, xb, xe, k, task, s, t, per, start=_go_on("splrep", task, k, m))
    return _fitted(tck, tck, fp, ier, full_output, quiet)


def splprep(x, w=None, u=None, ub=None, ue=None, k=3, task=0, s=None, t=None, full_output=0, nest=None, per=0,
            quiet=1):
    """The curve through or near the points with the coordinates ``x``: the spline ``[t, c, k]``, where ``c`` has a list
    for each coordinate, and the parameters ``u`` of the points."""
    x = _nm.stack([_nm.asarray(v, dtype=float) for v in x])
    _, m = x.shape
    if per:
        x[:, -1] = x[:, 0]
    if not 0 < len(x) < 11:
        raise TypeError("0 < idim < 11 must hold")
    w = _nm.ones(m) if w is None else _nm.atleast_1d(_nm.asarray(w, dtype=float))
    if u is None:
        steps = _nm.sqrt((_nm.diff(x, axis=1) ** 2).sum(axis=0))
        u = _nm.concatenate((_nm.zeros(1), _nm.cumsum(steps)))
        if u[-1] == 0:
            raise ValueError("Invalid inputs.")
        u, ub, ue = u / u[-1], 0.0, 1.0
    else:
        u = _nm.asarray(u, dtype=float)
    if len(w) != m or len(u) != m:
        raise TypeError("Mismatch of input dimensions")
    s = m - _math.sqrt(2 * m) if s is None else s
    if t is not None:
        t = _nm.atleast_1d(_nm.asarray(t, dtype=float))
        if task == -1 and len(t) < 2 * k + 2:
            raise TypeError("There must be at least 2*k+2 knots for task=-1")
        t = t[k + 1:len(t) - k - 1] if task == -1 else None
    elif task == -1:
        raise TypeError("Knots must be given for task=-1")
    nest = None if nest is None or nest < 0 else max(nest, 2 * k + 3)
    (t, c, k), fp, ier, _last["splprep"] = _fit(u, x.T, w, ub, ue, k, task, s, t, per, nest,
                                                _go_on("splprep", task, k, m))
    tcku = [t, [c[:len(t) - k - 1, j] for j in range(len(x))], k], u
    return _fitted((t, c, k), tcku, fp, ier, full_output, quiet)


# What ``task=1`` goes on from: the knots of the last call, with its degree and number of points.
_last = {}


def _go_on(name, task, k, m):
    if task != 1:
        return None
    if name not in _last:
        raise TypeError("must call with task=1 only after call with task=0,-1")
    start = _last[name]
    return start[0] if start is not None and start[1:] == (k, m) else None


_MESSAGES = {
    0: "The spline has a residual sum of squares fp such that abs(fp-s)/s<=0.001",
    -1: "The spline is an interpolating spline (fp=0)",
    -2: "The spline is weighted least-squares polynomial of degree k.\nfp gives the upper bound fp0 for the smoothing "
        "factor s",
    1: "The required storage space exceeds the available storage space.\nProbable causes: data (x,y) size is too small "
       "or smoothing parameter\ns is too small (fp>s).",
    2: "A theoretically impossible result was found during the iteration\nprocess for finding a smoothing spline with "
       "fp = s: s too small. (abs(fp-s)/s>0.001)",
    3: "The maximal number of iterations maxit (set to 20 by the program)\nallowed for finding a smoothing spline with "
       "fp=s has been reached: s\ntoo small.\n(abs(fp-s)/s>0.001)",
    5: "No more knots can be added because the additional knot would\ncoincide with an old one: s too small. (fp>s)",
}


def _fitted(tck, result, fp, ier, full_output, quiet):
    if ier <= 0 and not quiet:
        _warnings.warn(f"{_MESSAGES[ier]}\tk={tck[2]} n={len(tck[0])} fp={fp}", RuntimeWarning, stacklevel=3)
    if full_output:
        return result, fp, ier, _MESSAGES[ier]
    if ier > 0:
        _warnings.warn(_MESSAGES[ier], RuntimeWarning, stacklevel=3)
    return result


def _fit(x, y, w, xb, xe, k, task, s, t, per, nest=None, start=None):
    """The spline, the weighted sum of squares of the distances, FITPACK's ``ier`` and what ``task=1`` goes on from.
    ``nest`` is the most knots there may be for ``s > 0``."""
    k, m = _index(k), len(x)
    if not 1 <= k <= 5:
        raise TypeError(f"Given degree of the spline (k={k}) is not supported. (1<=k<=5)")
    if m <= k:
        raise TypeError("m > k must hold")
    if task not in (-1, 0, 1):
        raise TypeError("task must be -1, 0 or 1")
    if task == -1 and t is None:
        raise TypeError("Knots must be given for task=-1")
    if per:
        y = _nm.concatenate((y[:-1], y[:1]))
        xb = xe = None
    xb, xe = float(x[0] if xb is None else xb), float(x[-1] if xe is None else xe)
    steps = _nm.diff(x)
    if (not (xb <= x[0] and x[-1] <= xe and s >= 0) or (steps < 0).any()
            or ((per or (s == 0 and t is None)) and (steps == 0).any()) or (per and (w[:-1] <= 0).any())):
        raise ValueError("Error on input data")
    after = None
    how = (xb, xe), k, 0.0 if t is not None else float(s), bool(per), nest
    try:
        if t is not None:
            t = _nm.asarray(t, dtype=float).ravel()
            t = _nm.concatenate((_nm.full(k + 1, xb), t, _nm.full(k + 1, xe)))
            if per:
                end = len(t) - k - 1
                for j in range(1, k + 1):
                    t[k - j], t[end + j] = t[end - j] - (xe - xb), t[k + j] + (xe - xb)
            _check_knots(x, t, k, per)
            t, c, fp, ier, _ = _interpolate_more.fit_with_knots(x, y, w, t, how)
        elif s > 0:
            t, c, fp, ier, after = _interpolate_more.smooth_fit(x, y, w, how, start)
        elif per:
            t, c, k = _interpolate.periodic_spline(x, y, k)
            fp, ier = 0.0, -1
        else:
            t = _interpolate.not_a_knot(x.tolist(), k)
            t[:k + 1], t[len(t) - k - 1:] = xb, xe
            none = [], _nm.zeros((0, *y.shape[1:]))
            c, fp, ier = _interpolate.interp_spline(x, y, t, k, none, none), 0.0, -1
    except _nm.linalg.LinAlgError as e:  # too few different points
        raise ValueError("Error on input data") from e
    # FITPACK's coefficients are as many as its knots.
    return (t, _nm.concatenate((c, _nm.zeros((k + 1, *c.shape[1:])))), k), fp, ier, after and (after, k, m)


def _check_knots(x, t, k, per=False):
    """That there are points for every B-spline (Schoenberg and Whitney)."""
    n = len(t) - k - 1
    x, t = x.tolist(), t.tolist()
    if per:
        if not (n <= len(x) + k - 1 and all(a < b for a, b in zip(t[k:n], t[k + 1:n + 1], strict=True))
                and _is_covered(x, t, k)):
            raise ValueError("Error on input data")
        return
    ok = n <= len(x) and all(a < b for a, b in zip(t[k:n], t[k + 1:n + 1], strict=True))
    i = 0
    for j in range(n if ok else 0):
        # The first and last point may lie on the ends.
        while i < len(x) and not (t[j] < x[i] or (j == 0 and t[j] <= x[i])):
            i += 1
        ok = ok and i < len(x) and (x[i] < t[j + k + 1] or (j == n - 1 and x[i] <= t[j + k + 1]))
        i += 1
    if not ok:
        raise ValueError("Error on input data")


def _is_covered(x, t, k):
    """Whether, from some point on around the period, each B-spline has a point of its own."""
    m, n, period = len(x) - 1, len(t) - k - 1, t[len(t) - k - 1] - t[k]
    x = x[:m] + [v + period for v in x]
    for first in range(_bisect_right(x, t[k]), 2 * m):
        if x[first] >= t[2 * k + 1]:
            return False
        i = first
        for j in range(k, n):
            i = max(i, _bisect_right(x, t[j]))
            if i >= first + m or x[i] >= t[j + k + 1]:
                break
            i += 1
        else:
            return True
    return False


def splev(x, tck, der=0, ext=0):
    """The derivative of order ``der`` of a spline at ``x``. Outside its knots, ``ext`` asks for extrapolation (0),
    zeros (1), an error (2) or the value at the end (3, only for ``der=0``)."""
    if isinstance(tck, BSpline):
        if tck.c.ndim > 1:
            raise ValueError("Calling splev() with BSpline objects with c.ndim > 1 is not allowed. Use "
                             "BSpline.__call__(x) instead.")
        if ext != 0:
            raise ValueError(f"Extrapolation mode {ext} is not supported by BSpline.")
        return tck(x, der, extrapolate=True)
    t, c, k = tck
    if (several := _parametric(c)) is not None:
        return [splev(x, (t, c, k), der, ext) for c in several]
    if not 0 <= der <= k:
        raise ValueError(f"0<=der={der}<=k={k} must hold")
    if ext not in (0, 1, 2, 3):
        raise ValueError(f"ext = {ext} not in (0, 1, 2, 3) ")
    (t, c, k), x = _tck(tck), _nm.asarray(x, dtype=float)
    low, high = t[k], t[len(t) - k - 1]
    outside = (x < low) | (x > high)
    if ext == 2 and outside.any():
        raise ValueError("Found x value not in the domain")
    if ext == 3 and der == 0:  # FITPACK extrapolates derivatives
        x = _nm.clip(x, low, high)
    y = _interpolate.bspline_evaluate((t.tolist(), c, k), x, der, True)
    return _nm.where(outside, 0.0, y) if ext == 1 else y


def splint(a, b, tck, full_output=0):
    """The integral of a spline from ``a`` to ``b``; it counts as 0 outside its knots."""
    if isinstance(tck, BSpline):
        if tck.c.ndim > 1:
            raise ValueError("Calling splint() with BSpline objects with c.ndim > 1 is not allowed. Use "
                             "BSpline.integrate() instead.")
        return tck.integrate(a, b, extrapolate=False)
    t, c, k = tck
    if (several := _parametric(c)) is not None:
        return [splint(a, b, (t, c, k)) for c in several]
    t, c, k = _tck(tck)
    out = float(_interpolate.bspline_integrate((t.tolist(), c, k), float(a), float(b), False))
    return (out, None) if full_output else out


def splder(tck, n=1):
    """The spline that is the derivative of order ``n``."""
    if isinstance(tck, BSpline):
        return tck.derivative(n)
    t, c, k = _tck(tck)
    return _interpolate.bspline_derivative((t.tolist(), c, k), _index(n))


def splantider(tck, n=1):
    """The spline that is an antiderivative of order ``n``."""
    return tck.antiderivative(n) if isinstance(tck, BSpline) else splder(tck, -_index(n))


def sproot(tck, mest=10):
    """Where a cubic spline is 0, at most ``mest`` places."""
    if isinstance(tck, BSpline):
        if tck.c.ndim > 1:
            raise ValueError("Calling sproot() with BSpline objects with c.ndim > 1 is not allowed.")
        tck = tck.tck
    t, c, k = tck
    if k != 3:
        raise ValueError("sproot works only for cubic (k=3) splines")
    if (several := _parametric(c)) is not None:
        return [sproot((t, c, k), mest) for c in several]
    t, c, k = _tck(tck)
    if len(t) < 8:
        raise TypeError(f"The number of knots {len(t)}>=8")
    if (_nm.diff(t[3:len(t) - 3]) <= 0).any():
        raise TypeError("Invalid input data. t1<=..<=t4<t5<..<tn-3<=..<=tn must hold.")
    spline = PPoly.from_spline((t, c, k))
    spline = PPoly.construct_fast(spline.c[:, 3:len(t) - 4], t[3:len(t) - 3], True)
    # Three more than are asked for, as many as may lie beyond an end.
    roots, low, high = _interpolate.ppoly_solve(spline._poly, 0.0, True, True, max(mest, 0) + 4)[0], t[3], t[len(t) - 4]
    # A root at an end may come out beyond it.
    slack = 1e-14 * (high - low)
    roots = _nm.clip(roots[(roots >= low - slack) & (roots <= high + slack)], low, high)
    if len(roots) > mest:
        _warnings.warn("The number of zeros exceeds mest", RuntimeWarning, stacklevel=2)
    return roots[:mest]


def spalde(x, tck):
    """All derivatives of a spline at ``x``, from order 0 to ``k``."""
    if isinstance(tck, BSpline):
        raise TypeError("spalde does not accept BSpline instances.")
    t, c, k = tck
    if (several := _parametric(c)) is not None:
        return [spalde(x, (t, c, k)) for c in several]
    (t, c, k), x = _tck(tck), _nm.atleast_1d(_nm.asarray(x, dtype=float))
    if ((x < t[k]) | (x > t[len(t) - k - 1])).any():
        raise TypeError("Invalid input data. t(k)<=x<=t(n-k+1) must hold.")
    all_ = _nm.stack([_interpolate.bspline_evaluate((t.tolist(), c, k), x, nu, True) for nu in range(k + 1)], axis=-1)
    return all_[0] if len(x) == 1 else list(all_)


def insert(x, tck, m=1, per=0):
    """The same spline with ``m`` more knots at ``x``."""
    if isinstance(tck, BSpline):
        t, c, k = tck.tck
        spline = BSpline(t, c, k, "periodic" if per else True).insert_knot(x, m)
        return BSpline(spline.t, spline.c, k)
    t, c, k = tck
    if (several := _parametric(c)) is not None:
        out = [insert(x, (t, c, k), m) for c in several]
        return out[0][0], [o[1] for o in out], k
    t, c, k = _tck(tck)
    if not t[k] <= x <= t[len(t) - k - 1]:
        raise ValueError("Invalid input data")
    for _ in range(m):
        t, c, k = _interpolate.bspline_insert((t.tolist(), c, k), float(x), bool(per))
    return t, c, k


_MODES = {0: 0, "extrapolate": 0, 1: 1, "zeros": 1, 2: 2, "raise": 2, 3: 3, "const": 3}


def _ext(ext):
    try:
        return _MODES[ext]
    except KeyError as e:
        raise ValueError(f"Unknown extrapolation mode {ext}.") from e


class UnivariateSpline:
    """A spline near the points, as smooth as the sum of squares ``s`` lets it be."""

    def __init__(self, x, y, w=None, bbox=(None, None), k=3, s=None, ext=0, check_finite=False):
        self._check(x, y, w, bbox, k, s, ext, check_finite)
        self.set_smoothing_factor(s)

    def _check(self, x, y, w, bbox, k, s, ext, check_finite, *, strict=False):
        x, y = (_nm.asarray(v, dtype=float).ravel(order="F") for v in (x, y))
        w = _nm.ones(x.shape) if w is None else _nm.asarray(w, dtype=float).ravel(order="F")
        if check_finite and not all(_nm.isfinite(v).all() for v in (x, y, w)):
            raise ValueError("x and y array must not contain NaNs or infs.")
        if (s is None or s > 0) and not (_nm.diff(x) >= 0).all():
            raise ValueError("x must be increasing if s > 0")
        if (strict or (s is not None and s <= 0)) and not (_nm.diff(x) > 0).all():
            raise ValueError("x must be strictly increasing" if strict else "x must be strictly increasing if s = 0")
        if x.size != y.size:
            raise ValueError("x and y should have a same length")
        if x.size != w.size:
            raise ValueError("x, y, and w should have a same length")
        if not hasattr(bbox, "__len__") or len(bbox) != 2:
            raise ValueError("bbox shape should be (2,)")
        if not 1 <= k <= 5:
            raise ValueError("k should be 1 <= k <= 5")
        if s is not None and not s >= 0:
            raise ValueError("s should be s >= 0.0")
        self.ext = _ext(ext)
        self._points = x, y, w, bbox[0], bbox[1], k
        self._smooth = True

    def _solve(self, s, t=None):
        x, y, w, xb, xe, k = self._points
        try:
            self._eval_args, self._residual, ier, _ = _fit(x, y, w, xb, xe, k, 0, s, t, False)
        except TypeError as e:
            raise ValueError(str(e)) from e
        if ier > 0:
            _warnings.warn(f"\n{_MESSAGES[ier]}", stacklevel=4)

    @classmethod
    def _from_tck(cls, tck, ext=0):
        self = object.__new__(UnivariateSpline)
        self._eval_args, self.ext, self._residual, self._smooth = tuple(tck), ext, None, False
        return self

    def set_smoothing_factor(self, s):
        """Fits again, with another sum of squares."""
        if not self._smooth:
            _warnings.warn("smoothing factor unchanged forLSQ spline with fixed knots", stacklevel=2)
            return
        self._solve(float(len(self._points[0]) if s is None else s))

    def __call__(self, x, nu=0, ext=None):
        """The derivative of order ``nu`` at ``x``."""
        x = _nm.asarray(x)
        if x.size == 0:
            return _nm.zeros(0)
        return splev(x, self._eval_args, nu, self.ext if ext is None else _ext(ext))

    def get_knots(self):
        """The inner knots and one at each end."""
        t, _, k = self._eval_args
        return t[k:len(t) - k]

    def get_coeffs(self):
        """The coefficients."""
        t, c, k = self._eval_args
        return c[:len(t) - k - 1]

    def get_residual(self):
        """The weighted sum of squares of the distances to the points."""
        return self._residual

    def integral(self, a, b):
        """The integral from ``a`` to ``b``; the spline counts as 0 outside its knots."""
        return splint(a, b, self._eval_args)

    def derivatives(self, x):
        """All derivatives at ``x``."""
        return spalde(x, self._eval_args)

    def roots(self):
        """Where a cubic spline is 0."""
        if self._eval_args[2] != 3:
            raise NotImplementedError("finding roots unsupported for non-cubic splines")
        return sproot(self._eval_args, 3 * (len(self._eval_args[0]) - 7))

    def derivative(self, n=1):
        """The spline that is the derivative of order ``n``."""
        # Beyond the ends, what is constant has the derivative 0.
        return self._from_tck(splder(self._eval_args, n), 1 if self.ext == 3 else self.ext)

    def antiderivative(self, n=1):
        """The spline that is an antiderivative of order ``n``."""
        return self._from_tck(splantider(self._eval_args, n), self.ext)


class InterpolatedUnivariateSpline(UnivariateSpline):
    """The spline through all points."""

    def __init__(self, x, y, w=None, bbox=(None, None), k=3, ext=0, check_finite=False):
        self._check(x, y, w, bbox, k, None, ext, check_finite, strict=True)
        self._solve(0.0)


class LSQUnivariateSpline(UnivariateSpline):
    """The spline with the inner knots ``t`` that is nearest to the points."""

    def __init__(self, x, y, t, w=None, bbox=(None, None), k=3, ext=0, check_finite=False):
        self._check(x, y, w, bbox, k, None, ext, check_finite)
        self._smooth = False
        t, x = _nm.asarray(t, dtype=float), self._points[0]
        ends = [x[i] if b is None else b for i, b in zip((0, -1), bbox, strict=True)]
        if not (_nm.diff(_nm.concatenate((_nm.asarray(ends[:1], dtype=float), t, _nm.asarray(ends[1:], dtype=float)))) > 0).all():
            raise ValueError("Interior knots t must satisfy Schoenberg-Whitney conditions")
        try:
            self._solve(0.0, t)
        except ValueError as e:
            raise ValueError("The input parameters have been rejected by fpchec. This means that at least one of the "
                             "conditions on the knots and points is violated.") from e


# One polynomial through all points


class _Interpolator1D:
    """What interpolants with values along any axis share."""

    def _set_values(self, xi, yi, axis):
        yi = _nm.asarray(yi)
        shape = yi.shape or (1,)
        if shape[axis] != len(xi):
            raise ValueError("x and y arrays must be equal in length along interpolation axis.")
        self._y_axis = axis % max(yi.ndim, 1)
        self.dtype = _nm.dtype(complex if yi.dtype.kind == "c" else float)
        yi = _nm.moveaxis(yi.reshape(shape), self._y_axis, 0)
        self._y_extra_shape = yi.shape[1:]
        return yi

    def derivatives(self, x, der=None):
        """The value and the derivatives at ``x``: ``der`` of them, as many as there are points by default."""
        return self._derivatives(_nm.asarray(x), self.n if der is None else _index(der))


class KroghInterpolator(_Interpolator1D):
    """The polynomial through all points. Where one of them repeats, the values are successive derivatives."""

    def __init__(self, xi, yi, axis=0):
        self.xi = _nm.asarray(xi)
        yi = self._set_values(self.xi, yi, axis)
        self.yi = yi.reshape(yi.shape[0], -1)
        self.n, self.r = self.yi.shape
        if (degree := self.xi.size) > 30:
            _warnings.warn(f"{degree} degrees provided, degrees higher than about thirty cause problems with numerical "
                           "instability with 'KroghInterpolator'", stacklevel=2)
        self._c = _interpolate.krogh(self.xi, yi)
        # SciPy's has a row of zeros at the end.
        self.c = _nm.concatenate((self._c.reshape(self.n, self.r), _nm.zeros((1, self.r))))

    def __call__(self, x):
        return self._derivatives(_nm.asarray(x), 1)[0]

    def _derivatives(self, x, count):
        out = _interpolate.krogh_derivatives(self.xi.tolist(), self._c, x, count)
        return _put_back(out, x.ndim, self._y_axis, 1)

    def derivative(self, x, der=1):
        """The derivative of order ``der`` at ``x``."""
        return self._derivatives(_nm.asarray(x), der + 1)[der]


class BarycentricInterpolator(_Interpolator1D):
    """The polynomial through all points, in the barycentric form: new values, and more points, cost little."""

    def __init__(self, xi, yi=None, axis=0, *, wi=None, rng=None, random_state=None):
        self.xi, self._y_axis = _nm.asarray(xi, dtype=float), axis
        self.set_yi(yi, axis)
        self.n = len(self.xi)
        self._unit = float(self.xi.max() - self.xi.min()) / 4 or 1.0
        self.wi = _interpolate.barycentric_weights(self.xi, self._unit) if wi is None else _nm.asarray(wi, dtype=float)

    def set_yi(self, yi, axis=None):
        """Other values at the same points."""
        if yi is None:
            self.yi = None
            return
        self._yi = self._set_values(self.xi, yi, self._y_axis if axis is None else axis)
        self.yi = self._yi.reshape(self._yi.shape[0], -1)
        self.r = self.yi.shape[1]

    def add_xi(self, xi, yi=None):
        """More points, with their values."""
        if yi is not None:
            if self.yi is None:
                raise ValueError("No previous yi value to update!")
            yi = _nm.moveaxis(_nm.asarray(yi), self._y_axis, 0)
            if yi.shape[1:] != self._y_extra_shape:
                extra, axis = self._y_extra_shape, self._y_axis
                raise ValueError(f"Data must be of shape {extra[-axis:]!r} + (N,) + {extra[:-axis]!r}")
            self._yi = _nm.concatenate((self._yi, yi))
            self.yi = self._yi.reshape(self._yi.shape[0], -1)
        elif self.yi is not None:
            raise ValueError("No update to yi provided!")
        self.xi = _nm.concatenate((self.xi, _nm.atleast_1d(_nm.asarray(xi, dtype=float))))
        self.n = len(self.xi)
        self.wi = _interpolate.barycentric_weights(self.xi, self._unit)

    def __call__(self, x):
        return self.derivative(x, 0)

    def derivative(self, x, der=1):
        """The derivative of order ``der`` at ``x``."""
        x = _nm.asarray(x)
        out = _interpolate.barycentric_evaluate((self.xi.tolist(), self.wi.tolist()), self._yi, x, der)
        return _put_back(out, x.ndim, self._y_axis)

    def _derivatives(self, x, count):
        if count == 0:
            return self(x)[None][:0]
        return _nm.stack([self.derivative(x, der) for der in range(count)])


def _interpolated(p, x, der):
    if _is_scalar(der):
        return p(x) if der == 0 else p.derivative(x, der=der)
    return p.derivatives(x, der=max(der) + 1)[_nm.asarray(der)]


def krogh_interpolate(xi, yi, x, der=0, axis=0):
    """The value, or the derivatives of the orders ``der``, of a ``KroghInterpolator`` at ``x``."""
    return _interpolated(KroghInterpolator(xi, yi, axis=axis), x, der)


def barycentric_interpolate(xi, yi, x, axis=0, *, der=0, rng=None):
    """The value, or the derivatives of the orders ``der``, of a ``BarycentricInterpolator`` at ``x``."""
    return _interpolated(BarycentricInterpolator(xi, yi, axis=axis), x, der)


# interp1d


def _is_extrapolate(fill_value):
    return isinstance(fill_value, str) and fill_value == "extrapolate"


def _fill(value, shape, name):
    value = _nm.asarray(value)
    try:
        return _nm.broadcast_to(value, shape)
    except ValueError:
        raise ValueError(f"{name} argument must be able to broadcast up to shape {shape} but had shape "
                         f"{value.shape}") from None


class interp1d:
    """A function through the points, of one of SciPy's older kinds: lines, steps, or splines."""

    def __init__(self, x, y, kind="linear", axis=-1, copy=True, bounds_error=None, fill_value=_nm.nan,
                 assume_sorted=False):
        self.bounds_error, self.copy = bounds_error, copy
        order = {"zero": 0, "slinear": 1, "quadratic": 2, "cubic": 3}.get(kind)
        if order is None and isinstance(kind, int):
            order = kind
        if order is None and kind not in ("linear", "nearest", "nearest-up", "previous", "next"):
            raise NotImplementedError(f"{kind} is unsupported: Use fitpack routines for other types.")
        x, y = _nm.array(x, copy=bool(copy) or None), _nm.array(y, copy=bool(copy) or None)
        if x.ndim != 1:
            raise ValueError("the x array must have exactly one dimension.")
        if y.ndim == 0:
            raise ValueError("the y array must have at least one dimension.")
        if y.shape[axis] != len(x):
            raise ValueError("x and y arrays must be equal in length along interpolation axis.")
        if not assume_sorted and not (x[1:] >= x[:-1]).all():
            order_of_x = _nm.argsort(x, kind="stable")
            x, y = x[order_of_x], _nm.take(y, order_of_x, axis=axis)
        self.x, self.y = x, y if y.dtype.kind in "fc" else y.astype(float)
        self.axis = self._y_axis = axis % y.ndim
        self.dtype = _nm.dtype(complex if y.dtype.kind == "c" else float)
        self._y = _nm.moveaxis(self.y, self.axis, 0)
        self._spline, self._nan, least = None, False, 1
        self._kind = kind if order is None else "spline"
        if order is None:
            if _is_extrapolate(fill_value) and kind in ("previous", "next"):
                # There is no point before the first, and none after the last.
                self._may_extrapolate()
                fill_value = (_nm.nan, self._y[-1]) if kind == "previous" else (self._y[0], _nm.nan)
        else:
            least, xx, yy = order + 1, self.x, self._y
            if order > 1:
                bad = _nm.isnan(xx)
                if bad.all():
                    raise ValueError("`x` array is all-nan")
                if bad.any():
                    xx, self._nan = _nm.linspace(_nm.nanmin(xx), _nm.nanmax(xx), len(xx)), True
                if _nm.isnan(yy).any():
                    yy, self._nan = _nm.ones_like(yy), True
            if len(self.x) >= least:
                self._spline = make_interp_spline(xx, yy, k=order, check_finite=False)
        if len(self.x) < least:
            raise ValueError(f"x and y arrays must have at least {least} entries")
        self.fill_value = fill_value

    @property
    def fill_value(self):
        """What there is outside the points: values, one before and one after them, or ``"extrapolate"``."""
        return self._fill_value

    @fill_value.setter
    def fill_value(self, fill_value):
        self._extrapolate = _is_extrapolate(fill_value)
        if self._extrapolate:
            self._may_extrapolate()
        else:
            shape = self._y.shape[1:] or (1,)
            if isinstance(fill_value, tuple) and len(fill_value) == 2:
                names = "fill_value (below)", "fill_value (above)"
                ends = [_fill(v, shape, name) for v, name in zip(fill_value, names, strict=True)]
            else:
                ends = [_fill(fill_value, shape, "fill_value")] * 2
            self._ends = [e.reshape(self._y.shape[1:]) for e in ends]
            if self.bounds_error is None:
                self.bounds_error = True
        self._fill_value = fill_value

    def _may_extrapolate(self):
        if self.bounds_error:
            raise ValueError("Cannot extrapolate and raise at the same time.")
        self.bounds_error = False

    def __call__(self, x):
        x = _nm.asarray(x)
        flat = x.ravel().astype(float)
        if self._spline is None:
            out = _interpolate.lookup(self.x, self._y, flat, self._kind)
            # Steps have the type of the values, and lines that of all that goes into them.
            into = [v.dtype if v.dtype.kind in "fc" else flat.dtype for v in (x, self.x)]
            out = out.astype(_nm.result_type(*into, self.y.dtype) if self._kind == "linear" else self.y.dtype)
        else:
            out = _nm.full((flat.size, *self._y.shape[1:]), _nm.nan) if self._nan else self._spline(flat)
        if not self._extrapolate:
            sides = ((flat < self.x[0], "below", "minimum", self.x[0]), (flat > self.x[-1], "above", "maximum", self.x[-1]))
            for (outside, side, end, limit), fill in zip(sides, self._ends, strict=True):
                if not outside.any():
                    continue
                if self.bounds_error:
                    raise ValueError(f"A value ({flat[outside][0]}) in x_new is {side} the interpolation range's {end} "
                                     f"value ({limit}).")
                if fill.dtype.kind == "c" and out.dtype.kind != "c":
                    out = out.astype(complex)
                out[outside] = fill
        return _put_back(out.reshape(x.shape + self._y.shape[1:]), x.ndim, self.axis)


# Grids


def _coordinates(points, ndim=None):
    """Points as rows of coordinates: from such an array, or a tuple with an array for each coordinate."""
    if isinstance(points, tuple) and len(points) == 1:
        points = points[0]
    if isinstance(points, tuple):
        return _nm.stack(_nm.broadcast_arrays(*map(_nm.asarray, points)), axis=-1)
    points = _nm.asarray(points)
    return points.reshape(-1, 1 if ndim is None else ndim) if points.ndim == 1 else points


_DEGREES = {"slinear": 1, "cubic": 3, "quintic": 5, "pchip": 3, "slinear_legacy": 1, "cubic_legacy": 3,
            "quintic_legacy": 5}


class RegularGridInterpolator:
    """Interpolation from values on a rectangular grid with the coordinates ``points`` along its axes.

    The splines are solved for directly, so ``solver`` and ``solver_args`` have no effect.
    """

    _SPLINES = ("slinear", "cubic", "quintic")
    _ALL_METHODS = ("linear", "nearest", *_DEGREES)

    def __init__(self, points, values, method="linear", bounds_error=True, fill_value=_nm.nan, *, solver=None,
                 solver_args=None):
        self._check_method(method)
        if method in _DEGREES:
            self._check_lengths(points, method)
        if method not in self._SPLINES and (solver is not None or solver_args):
            raise ValueError(f"method ={method!r} does not accept the 'solver' argument. Got  solver = {solver!r} and "
                             f"with arguments {solver_args}.")
        self.method, self.bounds_error = method, bounds_error
        grid, down = [], []
        for i, p in enumerate(points):
            p = _nm.asarray(p, dtype=float)
            if not (p[1:] > p[:-1]).all():
                if not (p[1:] < p[:-1]).all():
                    raise ValueError(f"The points in dimension {i} must be strictly ascending or descending")
                down.append(i)
                p = _nm.flip(p)
            grid.append(p)
        values = _nm.asarray(values)
        if values.dtype.kind not in "fc":
            values = values.astype(float)
        if len(grid) > values.ndim:
            raise ValueError(f"There are {len(grid)} point arrays, but values has {values.ndim} dimensions")
        for i, p in enumerate(grid):
            if p.ndim != 1:
                raise ValueError(f"The points in dimension {i} must be 1-dimensional")
            if values.shape[i] != len(p):
                raise ValueError(f"There are {len(p)} points and {values.shape[i]} values in dimension {i}")
        if fill_value is not None and not _nm.can_cast(_nm.asarray(fill_value).dtype, values.dtype, "same_kind"):
            raise ValueError("fill_value must be either 'None' or of a type compatible with values")
        self.grid, self.fill_value = tuple(grid), fill_value
        self.values = _nm.flip(values, axis=tuple(down)) if down else values
        if method == "pchip" and values.dtype.kind == "c":
            raise ValueError("`PchipInterpolator` only works with real values. If you are trying to use the real "
                             "components of the passed array, use `np.real` on the array before passing to "
                             "`RegularGridInterpolator`.")
        self._splines = {}
        if method in self._SPLINES:
            self._spline(method)

    def _check_method(self, method):
        if method not in self._ALL_METHODS:
            raise ValueError(f"Method '{method}' is not defined")

    def _check_lengths(self, points, method):
        k = _DEGREES[method]
        for i, p in enumerate(points):
            if (n := len(_nm.atleast_1d(p))) <= k:
                raise ValueError(f"There are {n} points in dimension {i}, but method {method} requires at least  {k + 1} "
                                 "points per dimension.")

    def _spline(self, method):
        k = [_DEGREES[method]] * len(self.grid)
        if k[0] not in self._splines:
            t, c = _interpolate.grid_spline(list(self.grid), self.values, k)
            self._splines[k[0]] = NdBSpline(tuple(t), c, k)
        return self._splines[k[0]]

    def __call__(self, xi, method=None, *, nu=None):
        """The values at the points ``xi``: rows of coordinates, or a tuple of an array for each coordinate."""
        method = self.method if method is None else method
        self._check_method(method)
        if nu is not None and method not in self._SPLINES:
            raise ValueError(f"Can only compute derivatives for methods {set(self._SPLINES)}, got method ={method!r}.")
        ndim = len(self.grid)
        xi = _coordinates(xi, ndim)
        if xi.shape[-1] != ndim:
            raise ValueError(f"The requested sample points xi have dimension {xi.shape[-1]} but this "
                             f"RegularGridInterpolator has dimension {ndim}")
        shape, xi = xi.shape, xi.reshape(-1, ndim).astype(float)
        nans = _nm.isnan(xi).any(axis=-1)
        outside = _nm.zeros(len(xi), dtype=bool)
        for i, p in enumerate(self.grid):
            if self.bounds_error and not ((p[0] <= xi[:, i]) & (xi[:, i] <= p[-1])).all():
                raise ValueError(f"One of the requested xi is out of bounds in dimension {i}")
            outside |= (xi[:, i] < p[0]) | (xi[:, i] > p[-1])
        if method in ("linear", "nearest", "pchip"):
            if method == "pchip":
                self._check_lengths(self.grid, method)
            out = _interpolate.grid_interpolate(list(self.grid), self.values, xi, method)
            if method == "nearest":
                out = out.astype(self.values.dtype)
        else:
            self._check_lengths(self.grid, method)
            out = self._spline(method)(xi, nu=nu)
        if not self.bounds_error and self.fill_value is not None:
            out[outside] = self.fill_value
        if nans.any():
            out[nans] = _nm.nan
        return out.reshape(shape[:-1] + self.values.shape[ndim:])


def interpn(points, values, xi, method="linear", bounds_error=True, fill_value=_nm.nan):
    """The values at ``xi`` of a ``RegularGridInterpolator``."""
    if method == "splinef2d":
        return _spline_2d(points, values, xi, bounds_error, fill_value)
    if method not in RegularGridInterpolator._ALL_METHODS:
        raise ValueError("interpn only understands the methods 'linear', 'nearest', 'slinear', 'cubic', 'quintic', "
                         f"'pchip', and 'splinef2d'. You provided {method}.")
    xi, ndim = _coordinates(xi, len(points)), len(points)
    if xi.shape[-1] != ndim:
        raise ValueError(f"The requested sample points xi have dimension {xi.shape[-1]}, but this "
                         f"RegularGridInterpolator has dimension {ndim}")
    return RegularGridInterpolator(points, values, method=method, bounds_error=bounds_error, fill_value=fill_value)(xi)


def _spline_2d(points, values, xi, bounds_error, fill_value):
    from ._surfaces import RectBivariateSpline

    values = _nm.asarray(values)
    if values.ndim > 2:
        raise ValueError("The method splinef2d can only be used for 2-dimensional input data")
    if values.dtype.kind == "c":
        raise ValueError("The method splinef2d does not support complex values")
    if not bounds_error and fill_value is None:
        raise ValueError("The method splinef2d does not support extrapolation.")
    if len(points) != 2:
        raise ValueError(f"There are {len(points)} point arrays, but values has {values.ndim} dimensions")
    xi = _coordinates(xi, 2)
    if xi.shape[-1] != 2:
        raise ValueError(f"The requested sample points xi have dimension {xi.shape[-1]}, but this RegularGridInterpolator "
                         "has dimension 2")
    grid = [_nm.asarray(p, dtype=float) for p in points]
    inside = _nm.ones(xi.shape[:-1], dtype=bool)
    for i, p in enumerate(grid):
        within = (p[0] <= xi[..., i]) & (xi[..., i] <= p[-1])
        if bounds_error and not within.all():
            raise ValueError(f"One of the requested xi is out of bounds in dimension {i}")
        inside &= within
    out = _nm.full(inside.shape, fill_value, dtype=float)
    out[inside] = RectBivariateSpline(*grid, values).ev(xi[..., 0][inside], xi[..., 1][inside])
    return out


class NdBSpline:
    """A sum of products of B-splines, one for each axis, with the knots ``t`` and the degrees ``k``."""

    def __init__(self, t, c, k, *, extrapolate=None):
        if not isinstance(t, tuple):
            raise ValueError(f"Expect `t` to be a tuple of array-likes. Got {t} instead.")  # noqa: TRY004
        ndim = len(t)
        self.k = tuple(_index(d) for d in k) if hasattr(k, "__len__") else (_index(k),) * ndim
        if len(self.k) != ndim:
            raise ValueError(f"len(t) = {ndim} != len(k) = {len(self.k)!r}.")
        self.t = tuple(_nm.asarray(a, dtype=float) for a in t)
        self.extrapolate = True if extrapolate is None else bool(extrapolate)
        self.c = _numbers(c)
        if self.c.ndim < ndim:
            raise ValueError(f"Coefficients must be at least {ndim}-dimensional.")
        for d, (knots, degree) in enumerate(zip(self.t, self.k, strict=True)):
            if degree < 0:
                raise ValueError(f"Spline degree in dimension {d} cannot be negative.")
            if knots.ndim != 1:
                raise ValueError(f"Knot vector in dimension {d} must be one-dimensional.")
            if len(knots) < 2 * degree + 2:
                raise ValueError(f"Need at least {2 * degree + 2} knots for degree {degree} in dimension {d}.")
            if (_nm.diff(knots) < 0).any():
                raise ValueError(f"Knots in dimension {d} must be in a non-decreasing order.")
            if knots[degree] == knots[len(knots) - degree - 1]:
                raise ValueError(f"Need at least two internal knots in dimension {d}.")
            if not _nm.isfinite(knots).all():
                raise ValueError(f"Knots in dimension {d} should not have nans or infs.")
            if self.c.shape[d] != (n := len(knots) - degree - 1):
                raise ValueError(f"Knots, coefficients and degree in dimension {d} are inconsistent: got "
                                 f"{self.c.shape[d]} coefficients for {len(knots)} knots, need at least {n} for "
                                 f"k={degree}.")

    def _orders(self, nu, message):
        nu = _nm.asarray(nu)
        if nu.ndim != 1 or len(nu) != len(self.t):
            raise ValueError(f"invalid number of derivative orders nu = {nu!r} for ndim = {len(self.t)}.")
        if (nu < 0).any():
            raise ValueError(f"{message} must be positive, got nu = {nu!r}")
        return [int(n) for n in nu]

    def __call__(self, xi, *, nu=None, extrapolate=None):
        """The values at the points ``xi``, rows of coordinates, or the derivatives of the orders ``nu`` along the
        axes."""
        nu = [0] * len(self.t) if nu is None else self._orders(nu, "derivatives")
        xi = _nm.asarray(xi, dtype=float)
        if xi.shape[-1] != len(self.t):
            raise ValueError(f"Shapes: xi.shape={xi.shape} and ndim={len(self.t)}")
        extrapolate = self.extrapolate if extrapolate is None else bool(extrapolate)
        spline = [t.tolist() for t in self.t], self.c, list(self.k)
        out = _interpolate.nd_evaluate(spline, xi.reshape(-1, len(self.t)), nu, extrapolate)
        return out.reshape(xi.shape[:-1] + self.c.shape[len(self.t):])

    def derivative(self, nu):
        """The spline that is the derivative of the orders ``nu`` along the axes."""
        t, c, k = list(self.t), self.c, list(self.k)
        for axis, n in enumerate(self._orders(nu, "derivative orders")):
            if n > k[axis]:
                c, n = _nm.zeros_like(c), k[axis]
            if n:
                one = BSpline.construct_fast(t[axis], _nm.moveaxis(c, axis, 0), k[axis]).derivative(n)
                t[axis], k[axis] = one.t, one.k
                c = _nm.moveaxis(one.c[:len(one.t) - one.k - 1], 0, axis)
        return NdBSpline(tuple(t), c, k, extrapolate=self.extrapolate)

    @classmethod
    def design_matrix(cls, xvals, t, k, extrapolate=True):
        """The values at ``xvals`` of all products of B-splines, a row for each point: a sparse matrix in CSR
        format."""
        xvals = _nm.asarray(xvals, dtype=float)
        if xvals.ndim != 2:
            raise ValueError("`xvals` must be a 2-dimensional array.")
        if len(t) != xvals.shape[-1]:
            raise ValueError(f"Data and knots are inconsistent: len(t) = {len(t)} for  ndim = {xvals.shape[-1]!r}.")
        k = [_index(d) for d in k] if hasattr(k, "__len__") else [_index(k)] * len(t)
        # The values of each row, their columns, and how many columns there are.
        n = len(xvals)
        values, columns, width = _nm.ones((n, 1)), _nm.zeros((n, 1), dtype=_nm.int64), 1
        for d, (knots, degree) in enumerate(zip(t, k, strict=True)):
            one = BSpline.design_matrix(xvals[:, d], knots, degree, extrapolate)
            entries = (n, degree + 1)
            values = (values[:, :, None] * one.data.reshape(entries)[:, None, :]).reshape(n, -1)
            # ``int64`` on both sides: ``numers`` adds mixed types slowly.
            theirs = one.indices.astype(_nm.int64).reshape(entries)
            columns = columns[:, :, None] * one.shape[1] + theirs[:, None, :]
            columns, width = columns.reshape(n, -1), width * one.shape[1]
        indptr = _nm.arange(n + 1, dtype=_nm.int64) * values.shape[1]
        return _csr_array((values.ravel(), columns.ravel(), indptr), shape=(n, width))


# Radial basis functions

_KERNELS = {"linear": 0, "thin_plate_spline": 1, "cubic": 1, "quintic": 2, "multiquadric": 0,
            "inverse_multiquadric": -1, "inverse_quadratic": -1, "gaussian": -1}
_SCALE_INVARIANT = ("linear", "thin_plate_spline", "cubic", "quintic")


class RBFInterpolator:
    """Interpolation of the values ``d`` at the scattered points ``y`` with radial basis functions."""

    def __init__(self, y, d, neighbors=None, smoothing=0.0, kernel="thin_plate_spline", epsilon=None, degree=None):
        y, d = _nm.asarray(y, dtype=float), _numbers(d)
        if y.ndim != 2:
            raise ValueError("`y` must be a 2-dimensional array.")
        n, ndim = y.shape
        if d.shape[0] != n:
            raise ValueError(f"Expected the first axis of `d` to have length {n}.")
        smoothing = _nm.asarray(smoothing, dtype=float)
        if smoothing.ndim == 0:
            smoothing = _nm.full(n, smoothing)
        elif smoothing.shape != (n,):
            raise ValueError(f"Expected `smoothing` to be a scalar or have shape ({n},).")
        kernel = kernel.lower()
        if kernel not in _KERNELS:
            raise ValueError(f"`kernel` must be one of {set(_KERNELS)}.")
        if epsilon is None:
            if kernel not in _SCALE_INVARIANT:
                raise ValueError(f"`epsilon` must be specified if `kernel` is not one of {set(_SCALE_INVARIANT)}.")
            epsilon = 1.0
        least = _KERNELS[kernel]
        degree = max(least, 0) if degree is None else int(degree)
        if degree < -1:
            raise ValueError("`degree` must be at least -1.")
        if -1 < degree < least:
            _warnings.warn(f"`degree` should not be below {least} except -1 when `kernel` is '{kernel}'.The interpolant "
                           "may not be uniquely solvable, and the smoothing parameter may have an unintuitive effect.",
                           UserWarning, stacklevel=2)
        self.y, self.d, self.smoothing, self.kernel, self.epsilon = y, d, smoothing, kernel, float(epsilon)
        self.neighbors = None if neighbors is None else int(min(neighbors, n))
        self.degree = degree
        self.powers = _nm.asarray(_interpolate.monomials(ndim, None if degree < 0 else degree), dtype=int).reshape(-1, ndim)
        self._fit()

    def _fit(self):
        # Complex values are two columns of real ones.
        d = self.d.reshape(self.d.shape[0], -1)
        columns = _nm.concatenate((d.real, d.imag), axis=1) if d.dtype.kind == "c" else d
        self._core = _interpolate.Rbf(self.y, columns, self.smoothing.tolist(), self.kernel, self.epsilon,
                                      None if self.degree < 0 else self.degree, self.neighbors)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_core"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._fit()

    def __call__(self, x):
        """The values at the points ``x``, rows of coordinates."""
        x = _nm.asarray(x, dtype=float)
        out = self._core.evaluate(x)
        if self.d.dtype.kind == "c":
            half = out.shape[1] // 2
            out = out[:, :half] + 1j * out[:, half:]
        return out.reshape(len(x), *self.d.shape[1:])
