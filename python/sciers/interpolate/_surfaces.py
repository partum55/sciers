"""The splines of two variables of FITPACK: on a rectangle and on a sphere, for scattered points and for grids."""

import math as _math
import warnings as _warnings
from operator import index as _index

import numers as _nm

from .._sciers import _interpolate_more
from ._base import NdBSpline

__all__ = ["BivariateSpline", "LSQBivariateSpline", "LSQSphereBivariateSpline", "RectBivariateSpline",
           "RectSphereBivariateSpline", "SmoothBivariateSpline", "SmoothSphereBivariateSpline", "bisplev", "bisplrep"]

_MESSAGES = {
    1: "The required storage space exceeds the available storage space: nxest\nor nyest too small, or s too small.\n"
       "The spline is the weighted least-squares one with the knots found so far.",
    2: "A theoretically impossible result was found during the iteration\nprocess for finding a smoothing spline with "
       "fp = s: s too small or\nbadly chosen eps.\nWeighted sum of squared residuals does not satisfy abs(fp-s)/s < tol.",
    3: "the maximal number of iterations maxit (set to 20 by the program)\nallowed for finding a smoothing spline with "
       "fp=s has been reached:\ns too small.\nWeighted sum of squared residuals does not satisfy abs(fp-s)/s < tol.\n"
       "Try increasing maxit by passing it as a keyword argument.",
    4: "No more knots can be added because the number of b-spline coefficients\n(nx-kx-1)*(ny-ky-1) already exceeds the "
       "number of data points m:\neither s or m too small.\n"
       "The spline is the weighted least-squares one with the knots found so far.",
    5: "No more knots can be added because the additional knot would (quasi)\ncoincide with an old one: s too small or "
       "too large a weight to an\ninaccurate data point.\n"
       "The spline is the weighted least-squares one with the knots found so far.",
    -3: "The coefficients of the spline returned have been computed as the\nminimal norm least-squares solution of a "
        "(numerically) rank deficient\nsystem (deficiency={}). If deficiency is large, the results may be\ninaccurate. "
        "Deficiency may strongly depend on the value of eps.",
}


def _flat(x):
    return _nm.asarray(x, dtype=float).ravel()


def _sizes(tck):
    return len(tck[0]) - tck[3] - 1, len(tck[1]) - tck[4] - 1


def _box(bbox):
    if len(bbox) != 4 or getattr(bbox, "ndim", 1) != 1:
        raise ValueError("bbox shape should be (4,)")
    return list(bbox)


def _ends(x, bounds):
    """The bounds, where not given those of the points."""
    low, high = bounds
    if not len(x):
        raise ValueError("Error on input data")
    return float(x.min() if low is None else low), float(x.max() if high is None else high)


class _Bivariate:
    """A sum of products of B-splines of two variables: ``tck`` are the knots of both and the coefficients."""

    @classmethod
    def _from_tck(cls, tck):
        if len(tck) != 5:
            raise ValueError("tck should be a 5 element tuple of tx, ty, c, kx, ky")
        self = object.__new__(cls)
        self.tck, self.degrees = tuple(tck[:3]), tuple(tck[3:])
        return self

    def _set(self, fit, k):
        """Takes what a fit gives. Its number ``ier``."""
        tx, ty, c, self.fp, ier, _ = fit
        self.tck, self.degrees = (tx, ty, c), k
        return ier

    def get_residual(self):
        """The weighted sum of squares of the distances to the points."""
        return self.fp

    def get_knots(self):
        """The knots of both variables, with those at the ends."""
        return self.tck[:2]

    def get_coeffs(self):
        """The coefficients, in one row."""
        return self.tck[2]

    def __call__(self, x, y, dx=0, dy=0, grid=True):
        """The derivatives of the orders ``dx`` and ``dy``: on the grid of ``x`` and ``y``, which ascend, or at the points
        that they give together. Outside of the rectangle there are the values at its edge."""
        x, y = _nm.asarray(x, dtype=float), _nm.asarray(y, dtype=float)
        if grid:
            x, y = x.ravel(), y.ravel()
            for name, v in (("x", x), ("y", y)):
                if x.size and y.size and not (_nm.diff(v) >= 0).all():
                    raise ValueError(f"{name} must be strictly increasing when `grid` is True")
            shape = (x.size, y.size)
        else:
            x, y = _nm.broadcast_arrays(x, y)
            shape = x.shape
        if not x.size or not y.size:
            return _nm.zeros(shape)
        if not (0 <= dx < self.degrees[0] and 0 <= dy < self.degrees[1]) and (dx or dy):
            raise ValueError(f"Error code returned by {'parder' if grid else 'pardeu'}: 10")
        of = self.partial_derivative(_index(dx), _index(dy))
        out = _interpolate_more.surface_values((*of.tck, *of.degrees), x.ravel(), y.ravel(), (0, 0), bool(grid))
        return out.reshape(shape)

    def partial_derivative(self, dx, dy):
        """The spline that is the derivative of the orders ``dx`` and ``dy``."""
        if dx == 0 and dy == 0:
            return self
        if not (dx >= 0 and dy >= 0):
            raise ValueError("order of derivative must be positive or zero")
        if not (dx < self.degrees[0] and dy < self.degrees[1]):
            raise ValueError("order of derivative must be less than degree of spline")
        tck = (*self.tck, *self.degrees)
        out = NdBSpline(tck[:2], tck[2].reshape(_sizes(tck)), self.degrees).derivative((dx, dy))
        return _Derived._from_tck((*out.t, out.c.ravel(), *out.k))


class BivariateSpline(_Bivariate):
    """What the splines on a rectangle have in common."""

    def ev(self, xi, yi, dx=0, dy=0):
        """The derivatives of the orders ``dx`` and ``dy`` at points."""
        return self(xi, yi, dx=dx, dy=dy, grid=False)

    def integral(self, xa, xb, ya, yb):
        """The integral over the rectangle ``[xa, xb] x [ya, yb]``. The spline counts as 0 outside of its own."""
        return _interpolate_more.surface_integral((*self.tck, *self.degrees), (xa, xb), (ya, yb))


class _Derived(_Bivariate):
    """A derivative, which has no data."""

    @property
    def fp(self):
        raise AttributeError('attribute "fp" is unavailable: this spline is the derivative of another one')

    def get_residual(self):
        raise AttributeError('method "get_residual" is unavailable: this spline is the derivative of another one')


def _scattered(x, y, z, w, k, eps):
    x, y, z = _flat(x), _flat(y), _flat(z)
    if not x.size == y.size == z.size:
        raise ValueError("x, y, and z should have a same length")
    w = _nm.ones(x.shape) if w is None else _flat(w)
    if x.size != w.size:
        raise ValueError("x, y, z, and w should have a same length")
    if not (w >= 0).all():
        raise ValueError("w should be positive")
    if eps is not None and not 0 < eps < 1:
        raise ValueError("eps should be between (0, 1)")
    if x.size < (k[0] + 1) * (k[1] + 1):
        raise ValueError("The length of x, y and z should be at least (kx+1) * (ky+1)")
    return x, y, z, w


def _warn(ier, tck, k, stacklevel=3):
    if ier < -2:
        nx, ny = _sizes((*tck, *k))
        _warnings.warn("\n" + _MESSAGES[-3].format(nx * ny + ier), stacklevel=stacklevel)
    elif ier > 0:
        _warnings.warn("\n" + _MESSAGES[ier], stacklevel=stacklevel)


class SmoothBivariateSpline(BivariateSpline):
    """A spline near the points ``(x, y, z)``, as smooth as the weighted sum of squares ``s`` lets it be. ``s`` is the
    number of points if not given, and ``bbox`` the rectangle."""

    def __init__(self, x, y, z, w=None, bbox=(None,) * 4, kx=3, ky=3, s=None, eps=1e-16):
        k = kx, ky
        x, y, z, w = points = _scattered(x, y, z, w, k, eps)
        bbox = _box(bbox)
        if s is not None and not s >= 0:
            raise ValueError("s should be s >= 0.0")
        more = int(_math.sqrt(x.size / 2))
        most = [max(d + 1 + more, 2 * (d + 1)) for d in k]
        how = None, float(x.size if s is None else s), 0.0, most
        ier = self._set(_interpolate_more.surface_fit(points, [_ends(x, bbox[:2]), _ends(y, bbox[2:])], k, how, eps), k)
        _warn(ier, self.tck, k)


class LSQBivariateSpline(BivariateSpline):
    """The spline with the inner knots ``tx`` and ``ty`` that is nearest to the points ``(x, y, z)``."""

    def __init__(self, x, y, z, tx, ty, w=None, bbox=(None,) * 4, kx=3, ky=3, eps=None):
        k = kx, ky
        points = _scattered(x, y, z, w, k, eps)
        bbox, inner = _box(bbox), (_flat(tx), _flat(ty))
        size = max(2 * d + 2 + len(t) for t, d in zip(inner, k, strict=True))
        ranges, knots = [], []
        for v, t, d, (low, high) in zip(points, inner, k, (bbox[:2], bbox[2:]), strict=False):
            # Without bounds, the rectangle has the points, the knots and, as in SciPy, 0 inside.
            a, b = min(0.0, *t.tolist()), max(0.0, *t.tolist())
            if low is None:
                low = float(v.min())
                low = low if a > low else a - (b - a) / size
            if high is None:
                high = float(v.max())
                high = high if b < high else b + (b - a) / size
            low, high = float(low), float(high)
            ranges.append((low, high))
            knots.append(_nm.concatenate((_nm.full(d + 1, low), t, _nm.full(d + 1, high))))
        how = tuple(knots), None, 0.0, (0, 0)
        ier = self._set(_interpolate_more.surface_fit(points, ranges, k, how, 1e-16 if eps is None else eps), k)
        _warn(ier, self.tck, k)


def _raise(ier):
    if ier > 0:
        raise ValueError("\n" + _MESSAGES[ier])


class RectBivariateSpline(BivariateSpline):
    """A spline for the values ``z`` on the grid of ``x`` and ``y``: through all of them, or as smooth as the sum of
    squares ``s`` lets it be. ``bbox`` is the rectangle."""

    def __init__(self, x, y, z, bbox=(None,) * 4, kx=3, ky=3, s=0, maxit=20):
        x, y, z, k = _flat(x), _flat(y), _nm.asarray(z, dtype=float), (kx, ky)
        for name, v in (("x", x), ("y", y)):
            if not (_nm.diff(v) > 0).all():
                raise ValueError(f"{name} must be strictly increasing")
        for axis, (name, v) in enumerate((("x", x), ("y", y))):
            if z.ndim != 2 or v.size != z.shape[axis]:
                raise ValueError(f"{name} dimension of z must have same number of elements as {name}")
        bbox = _box(bbox)
        if not s >= 0:
            raise ValueError("s should be s >= 0.0")
        most = [v.size + d + 1 for v, d in zip((x, y), k, strict=True)]
        ranges = [_ends(x, bbox[:2]), _ends(y, bbox[2:])]
        _raise(self._set(_interpolate_more.grid_fit(x, y, z, ranges, k, float(s), most, max(_index(maxit), 1)), k))


class SphereBivariateSpline(_Bivariate):
    """What the splines on the sphere have in common: they are functions of the colatitude ``theta``, from 0 to pi, and of
    the longitude ``phi``."""

    _low, _high = 0.0, 2 * _math.pi

    def __call__(self, theta, phi, dtheta=0, dphi=0, grid=True):
        """The derivatives of the orders ``dtheta`` and ``dphi``, on a grid or at points."""
        theta, phi = _nm.asarray(theta, dtype=float), _nm.asarray(phi, dtype=float)
        if theta.size and (theta.min() < 0 or theta.max() > _math.pi):
            raise ValueError("requested theta out of bounds.")
        if phi.size and (phi.min() < self._low or phi.max() > self._high):
            raise ValueError("requested phi out of bounds.")
        return super().__call__(theta, phi, dx=dtheta, dy=dphi, grid=grid)

    def ev(self, theta, phi, dtheta=0, dphi=0):
        """The derivatives of the orders ``dtheta`` and ``dphi`` at points."""
        return self(theta, phi, dtheta=dtheta, dphi=dphi, grid=False)


def _on_sphere(theta, phi, r, w, eps):
    theta, phi, r = _flat(theta), _flat(phi), _flat(r)
    if not ((theta >= 0) & (theta <= _math.pi)).all():
        raise ValueError("theta should be between [0, pi]")
    if not ((phi >= 0) & (phi <= 2 * _math.pi)).all():
        raise ValueError("phi should be between [0, 2pi]")
    w = _nm.ones(theta.shape) if w is None else _flat(w)
    if not (w >= 0).all():
        raise ValueError("w should be positive")
    if not 0 < eps < 1:
        raise ValueError("eps should be between (0, 1)")
    return theta, phi, r, w


class SmoothSphereBivariateSpline(SphereBivariateSpline):
    """A spline near the values ``r`` at points of the sphere, as smooth as the weighted sum of squares ``s`` lets it
    be."""

    def __init__(self, theta, phi, r, w=None, s=0.0, eps=1e-16):
        points = _on_sphere(theta, phi, r, w, eps)
        if not s >= 0:
            raise ValueError("s should be positive")
        most = 8 + int(_math.sqrt(len(points[0]) / 2))
        how = None, float(s), 0.0, (most, most)
        ier = self._set(_interpolate_more.surface_fit(points, None, (3, 3), how, eps), (3, 3))
        if ier < -2:
            raise ValueError("\n" + _MESSAGES[-3].format(_deficiency(self.tck, ier)))
        _raise(ier)


def _deficiency(tck, ier):
    return 6 + (len(tck[0]) - 8) * (len(tck[1]) - 7) + ier


class LSQSphereBivariateSpline(SphereBivariateSpline):
    """The spline with the inner knots ``tt`` and ``tp`` that is nearest to the values ``r`` at points of the sphere."""

    def __init__(self, theta, phi, r, tt, tp, w=None, eps=1e-16):
        tt, tp = _flat(tt), _flat(tp)
        points = _on_sphere(theta, phi, r, w, eps)
        if not ((tt > 0) & (tt < _math.pi)).all():
            raise ValueError("tt should be between (0, pi)")
        if not ((tp > 0) & (tp < 2 * _math.pi)).all():
            raise ValueError("tp should be between (0, 2pi)")
        self._set(_interpolate_more.surface_fit(points, None, (3, 3), ((tt, tp), None, 0.0, (0, 0)), eps), (3, 3))


def _pair(x):
    return tuple(x) if hasattr(x, "__len__") else (x, x)


class RectSphereBivariateSpline(SphereBivariateSpline):
    """A spline for the values ``r`` on a grid of colatitudes ``u``, without the poles, and longitudes ``v``: through all
    of them, or as smooth as the sum of squares ``s`` lets it be.

    For both poles or for each of them, ``pole_continuity`` asks for a continuous gradient, ``pole_values`` are the values,
    which the spline has exactly for ``pole_exact``, and ``pole_flat`` asks for a gradient of 0.
    """

    _low, _high = -_math.inf, _math.inf

    def __init__(self, u, v, r, s=0.0, pole_continuity=False, pole_values=None, pole_exact=False, pole_flat=False):
        u, v, r = _flat(u), _flat(v), _nm.asarray(r, dtype=float)
        values, smooth, exact, flat = map(_pair, (pole_values, pole_continuity, pole_exact, pole_flat))
        if not (u.size and v.size) or not (u[0] > 0 and u[-1] < _math.pi):
            raise ValueError("u should be between (0, pi)")
        if not -_math.pi <= v[0] < _math.pi:
            raise ValueError("v[0] should be between [-pi, pi)")
        if not v[-1] <= v[0] + 2 * _math.pi:
            raise ValueError("v[-1] should be v[0] + 2pi or less ")
        for name, x in (("u", u), ("v", v)):
            if not (_nm.diff(x) > 0).all():
                raise ValueError(f"{name} must be strictly increasing")
        for axis, (name, x) in enumerate((("u", u), ("v", v))):
            if r.ndim != 2 or x.size != r.shape[axis]:
                raise ValueError(f"{name} dimension of r must have same number of elements as {name}")
        if any(f and not c for f, c in zip(flat, smooth, strict=True)):
            raise ValueError("if pole_continuity is False, so must be pole_flat")
        if not s >= 0:
            raise ValueError("s should be positive")
        poles = [(None if x is None else float(x), x is not None and bool(e), bool(c), bool(f))
                 for x, e, c, f in zip(values, exact, smooth, flat, strict=True)]
        most = [max(u.size + 6 + sum(map(bool, smooth)), 8 + int(_math.sqrt(u.size / 2))),
                max(v.size + 7, 8 + int(_math.sqrt(v.size / 2)))]
        _raise(self._set(_interpolate_more.sphere_grid_fit(u, v, r, poles, float(s), most), (3, 3)))
        self.v0 = v[0]


# What ``bisplrep`` goes on from for ``task=1``: the knots, degrees, number of points and sum of squares of the polynomial.
_last = []


def bisplrep(x, y, z, w=None, xb=None, xe=None, yb=None, ye=None, kx=3, ky=3, task=0, s=None, eps=1e-16, tx=None,
             ty=None, full_output=0, nxest=None, nyest=None, quiet=1):
    """The spline ``[tx, ty, c, kx, ky]`` for scattered points: as smooth as the weighted sum of squares ``s`` lets it be
    (``task=0``, or ``task=1`` to go on from the knots of the last call), or the nearest with all the knots ``tx`` and
    ``ty`` (``task=-1``)."""
    x, y, z = _flat(x), _flat(y), _flat(z)
    k, m = (kx, ky), len(x)
    if not m == len(y) == len(z):
        raise TypeError("len(x)==len(y)==len(z) must hold.")
    w = _nm.ones(m) if w is None else _flat(w)
    if len(w) != m:
        raise TypeError(f"len(w)={len(w)} is not equal to m={m}")
    if not -1 <= task <= 1:
        raise TypeError("task must be -1, 0 or 1")
    if not all(1 <= d <= 5 for d in k):
        raise TypeError(f"Given degree of the spline (kx,ky={kx},{ky}) is not supported. (1<=k<=5)")
    if m < (kx + 1) * (ky + 1):
        raise TypeError("m >= (kx+1)(ky+1) must hold")
    s = m - _math.sqrt(2 * m) if s is None else float(s)
    ranges = [_ends(x, (xb, xe)), _ends(y, (yb, ye))]
    if task == -1:
        knots = []
        for name, t, d, (low, high) in zip("xy", (tx, ty), k, ranges, strict=True):
            if t is None:
                raise TypeError(f"Knots_{name} must be given for task=-1")
            t = _flat(t).copy()
            if len(t) < 2 * d + 2:
                raise TypeError(f"There must be at least 2*k{name}+2 knots_{name} for task=-1")
            t[:d + 1], t[len(t) - d - 1:] = low, high
            knots.append(t)
        how = tuple(knots), None, 0.0, (0, 0)
    else:
        more = int(_math.sqrt(3 * m)) if s == 0 else int(_math.sqrt(m / 2))
        most = [d + more if s == 0 else max(d + more if n is None else n, 2 * d + 3)
                for n, d in zip((nxest, nyest), k, strict=True)]
        start, polynomial = None, 0.0
        if task == 1:
            if not _last:
                raise TypeError("must call with task=1 only after call with task=0,-1")
            before, k_before, m_before, sum_before = _last[0]
            if (k_before, m_before) == (k, m) and not _math.isnan(sum_before):
                start, polynomial = before, sum_before
        how = start, s, polynomial, most
    tx, ty, c, fp, ier, polynomial = _interpolate_more.surface_fit((x, y, z, w), ranges, k, how, eps)
    _last[:] = [((tx, ty), k, m, polynomial)]
    tck = [tx, ty, c, kx, ky]
    message = _BISPLREP[max(ier, -3)]
    sizes = f"kx,ky={kx},{ky} nx,ny={len(tx)},{len(ty)} m={m} fp={fp} s={s}"
    if ier <= 0 and not quiet:
        _warnings.warn(f"{message}\t{sizes}", RuntimeWarning, stacklevel=2)
    if full_output:
        return tck, fp, ier, message
    if ier > 0:
        _warnings.warn(f"{message}\n\t{sizes}", RuntimeWarning, stacklevel=2)
    return tck


_BISPLREP = {
    0: "The spline has a residual sum of squares fp such that abs(fp-s)/s<=0.001",
    -1: "The spline is an interpolating spline (fp=0)",
    -2: "The spline is weighted least-squares polynomial of degree kx and ky.\nfp gives the upper bound fp0 for the "
        "smoothing factor s",
    -3: "Warning. The coefficients of the spline have been computed as the\nminimal norm least-squares solution of a rank "
        "deficient system.",
    **{ier: _MESSAGES[ier] for ier in range(1, 6)},
}


def bisplev(x, y, tck, dx=0, dy=0):
    """The derivatives of the orders ``dx`` and ``dy`` of a spline of ``bisplrep`` on the grid of ``x`` and ``y``, which
    ascend. Axes of length 1 are left out."""
    tx, ty, c, kx, ky = tck
    for name, d, k in (("x", dx, kx), ("y", dy, ky)):
        if not 0 <= d < k:
            raise ValueError(f"0 <= d{name} = {d} < k{name} = {k} must hold")
    x, y = (_nm.atleast_1d(_nm.asarray(v, dtype=float)) for v in (x, y))
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("First two entries should be rank-1 arrays.")
    if not (x.size and y.size and (_nm.diff(x) >= 0).all() and (_nm.diff(y) >= 0).all()):
        raise ValueError("Invalid input data")
    tck = _flat(tx), _flat(ty), _flat(c), _index(kx), _index(ky)
    z = _interpolate_more.surface_values(tck, x, y, (_index(dx), _index(dy)), True)
    if len(x) > 1:
        return z
    return z[0] if len(y) > 1 else z[0, 0]
