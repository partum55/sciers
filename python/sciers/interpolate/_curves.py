"""Smoothing splines as ``BSpline`` objects, with knots chosen as FITPACK does."""

import warnings as _warnings
from operator import index as _index

import numers as _nm

from .._sciers import _interpolate, _interpolate_more
from ._base import _MESSAGES, BSpline, _check_knots, make_interp_spline

__all__ = ["generate_knots", "make_splprep", "make_splrep"]


def _is_periodic(bc_type):
    if bc_type not in (None, "not-a-knot", "periodic"):
        raise ValueError("Only 'not-a-knot' and 'periodic' boundary conditions are recognised, found "
                         f"{bc_type}")
    return bc_type == "periodic"


def _checked(x, y, w, k, s, xb, xe, nest, periodic, ndim):
    """The data as arrays, and what the fits in Rust take."""
    x, y, k = _nm.asarray(x, dtype=float), _nm.asarray(y, dtype=float), _index(k)
    if y.ndim not in ndim:
        raise ValueError(f"y.ndim = {y.ndim} not supported (must be {' or '.join(map(str, ndim))}).")
    if w is None:
        w = _nm.ones(x.shape)
    else:
        w = _nm.asarray(w, dtype=float)
        if w.ndim != 1:
            raise ValueError(f"w.ndim = {w.ndim} not implemented yet.")
        if (w < 0).any():
            raise ValueError("Weights must be non-negative")
        if w.sum() == 0:
            raise ValueError("All weights are zero.")
    if w.shape[0] != x.shape[0]:
        raise ValueError(f"Weights is incompatible: w.shape ={w.shape} != {x.shape}.")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"Data is incompatible: x.shape = {x.shape} and y.shape = {y.shape}.")
    if x.ndim != 1 or not (x[1:] >= x[:-1]).all():
        raise ValueError("Expect `x` to be an ordered 1D sequence.")
    if not s >= 0:
        raise ValueError(f"`s` must be non-negative. Got s = {s}")
    if x.size < (2 if periodic else k + 1):
        raise ValueError(f"Need more points for a spline of degree {k}, got {x.size}.")
    if nest is not None and nest < 2 * (k + 1):
        raise ValueError(f"`nest` too small: nest = {nest} < 2*(k+1) = {2 * (k + 1)}.")
    if periodic and not _nm.allclose(y[0], y[-1], atol=1e-15):
        raise ValueError("First and last points does not match which is required for `bc_type='periodic'`.")
    ends = float(x[0] if xb is None or periodic else xb), float(x[-1] if xe is None or periodic else xe)
    return x, y, w, (ends, k, float(s), periodic, nest)


def generate_knots(x, y, *, w=None, xb=None, xe=None, k=3, s=0, nest=None, bc_type=None):
    """The sets of knots that the search for a smoothing spline tries, one after the other; the last one lets the sum of
    squares get to ``s``. For ``s=0`` these are the knots of the spline through all points."""
    periodic = _is_periodic(bc_type)
    if s == 0:
        if nest is not None or w is not None:
            raise ValueError("s == 0 is interpolation only")
        x = _nm.asarray(x)
        # The points themselves are the knots for odd degrees.
        dtype = x.dtype if k % 2 and x.dtype.kind in "iuf" else float
        x = x.astype(float)
        if periodic and k > 1:
            yield _interpolate.periodic_spline(x, _nm.zeros(x.shape), k)[0]
        else:
            yield _nm.asarray(_interpolate.not_a_knot(x.tolist(), k)).astype(dtype)
        return
    x, y, w, how = _checked(x, y, w, k, s, xb, xe, nest, periodic, (1, 2))
    yield from _interpolate_more.knot_sets(x, y, w, how)


def _smooth(x, y, w, k, s, xb, xe, t, nest, periodic, ndim):
    """The knots and coefficients."""
    x, y, w, how = _checked(x, y, w, k, s, xb, xe, nest, periodic, ndim)
    if t is None:
        t = _interpolate_more.knot_sets(x, y, w, how)[-1]
    else:
        if nest is not None:
            raise ValueError("Either supply `t` or `nest`.")
        t = _nm.asarray(t, dtype=float)
        if t.ndim != 1 or t.size < 2 * k + 2 or not (t[1:] >= t[:-1]).all():
            raise ValueError("Expect `t` to be an ordered 1D sequence of at least 2*(k+1) knots.")
        _check_knots(x, t, k, periodic)
        if not (t[k] <= x[0] and x[-1] <= t[t.size - k - 1]):
            raise ValueError("Out of bounds: the points are not between the knots.")
    try:
        t, c, _, ier, _ = _interpolate_more.fit_with_knots(x, y, w, t, how)
    except _nm.linalg.LinAlgError as e:
        raise ValueError("The points do not determine the spline with these knots.") from e
    if ier > 0:
        _warnings.warn(_MESSAGES[ier], RuntimeWarning, stacklevel=3)
    return t, c


def make_splrep(x, y, *, w=None, xb=None, xe=None, k=3, s=0, t=None, nest=None, bc_type=None):
    """The ``BSpline`` for a function: through all points for ``s=0``, or as smooth as the weighted sum of squares ``s``
    lets it be, with the knots ``t`` or the last ones of :func:`generate_knots`."""
    periodic = _is_periodic(bc_type)
    if s == 0:
        if t is not None or w is not None or nest is not None:
            raise ValueError("s==0 is for interpolation only")
        return make_interp_spline(x, y, k=k, bc_type=bc_type)
    t, c = _smooth(x, y, w, k, s, xb, xe, t, nest, periodic, (1,))
    return BSpline.construct_fast(t, c, k, "periodic" if periodic else True)


def make_splprep(x, *, w=None, u=None, ub=None, ue=None, k=3, s=0, t=None, nest=None, bc_type=None):
    """The ``BSpline`` for a curve through or near the points with the coordinates ``x``, and the parameters ``u`` of the
    points, without which they are the length of the way along the points."""
    periodic = _is_periodic(bc_type)
    x = _nm.stack([_nm.asarray(v, dtype=float) for v in x], axis=1)
    if u is None:
        steps = _nm.sqrt((_nm.diff(x, axis=0) ** 2).sum(axis=1))
        u = _nm.concatenate((_nm.zeros(1), _nm.cumsum(steps)))
        if not u[-1] > 0:
            raise ValueError("The points must not all be the same.")
        u = u / u[-1]
    if s == 0:
        if t is not None or w is not None or nest is not None:
            raise ValueError("s==0 is for interpolation only")
        return make_interp_spline(u, x.T, k=k, bc_type=bc_type, axis=1), u
    t, c = _smooth(u, x, w, k, s, ub, ue, t, nest, periodic, (2,))
    return BSpline.construct_fast(t, c, k, "periodic" if periodic else True, 1), _nm.asarray(u)
