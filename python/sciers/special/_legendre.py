"""Legendre functions and spherical harmonics."""

import numers as _nm

from .._sciers import _special
from ._base import _arrays, _call, _elementwise

__all__ = ["assoc_legendre_p", "assoc_legendre_p_all", "legendre_p", "legendre_p_all", "lpmv", "lqmn", "lqn",
           "sph_harm_y", "sph_harm_y_all", "sph_legendre_p", "sph_legendre_p_all"]

lpmv = _elementwise("lpmv", "m v x", "The function of Ferrers ``P_v^m(x)`` of a whole order ``m``, ``|x| <= 1``.")


def _whole(x, name):
    x = _nm.asarray(x)
    if x.dtype.kind not in "iub":
        raise TypeError(f"{name} takes integers for its degree and order")
    return x.astype(_nm.float64)


def _order(diff_n):
    if int(diff_n) != diff_n or diff_n < 0:
        raise ValueError(f"diff_n must be a non-negative integer, received: {diff_n}.")
    if diff_n > 2:
        raise ValueError(f"diff_n is currently only implemented for orders 0, 1, and 2, received: {diff_n}.")
    return int(diff_n)


def _jet(name, diff_n, z, *whole, **fixed):
    """The values and derivatives up to ``diff_n``, on a new first axis. ``whole`` are degrees and orders."""
    diff_n = _order(diff_n)
    z = _nm.asarray(z)
    if z.dtype.kind in "iub":
        z = z.astype(_nm.float64)
    out = _special.call(name, _arrays(name, [*whole, z, *fixed.values()], False, name != "sph_legendre_p"))
    return _nm.stack(out[:diff_n + 1])


def _plain(*args):
    """Whether all are arrays or numbers that are real, and no masked arrays or other subclasses."""
    return all(type(a) in (float, int) or type(a) is _nm.Array and a.dtype.kind in "fiub" for a in args)


def legendre_p(n, z, *, diff_n=0):
    """The polynomial of Legendre ``P_n(z)`` and ``diff_n`` derivatives of it."""
    if type(diff_n) is int and diff_n == 0 and _plain(z):
        return _nm.asarray(_call("legendre_p_value", _whole(n, "legendre_p"), z))[None]
    return _jet("legendre_p", diff_n, z, _whole(n, "legendre_p"))


def assoc_legendre_p(n, m, z, *, branch_cut=2, norm=False, diff_n=0):
    """The associated function of Legendre ``P_n^m(z)``, normalized if ``norm``, and ``diff_n`` derivatives of it."""
    n, m = _whole(n, "assoc_legendre_p"), _whole(m, "assoc_legendre_p")
    return _jet("assoc_legendre_p", diff_n, z, n, m, branch_cut=branch_cut, norm=norm)


def sph_legendre_p(n, m, theta, *, diff_n=0):
    """The normalized ``P_n^m(cos(theta))`` of the spherical harmonics, and ``diff_n`` derivatives in ``theta``."""
    return _jet("sph_legendre_p", diff_n, theta, _whole(n, "sph_legendre_p"), _whole(m, "sph_legendre_p"))


def _harmonic(n, m, theta, phi, diff_n):
    """``y[i, j]``: the derivative of order ``i`` in ``theta`` and ``j`` in ``phi``, on the last two axes."""
    m = _nm.asarray(m)
    p = sph_legendre_p(n, m, theta, diff_n=diff_n)
    phi = _nm.asarray(phi)
    wave = _nm.exp(1j * m * phi)
    rows = [_nm.stack(_nm.broadcast_arrays(*[p[i] * (1j * m) ** j * wave for j in range(diff_n + 1)]), axis=-1)
            for i in range(diff_n + 1)]
    y = _nm.stack(rows, axis=-2)
    if p.dtype == _nm.float32 and phi.dtype in (_nm.float16, _nm.float32):
        y = y.astype(_nm.complex64)
    return y


def _parts(y, diff_n):
    """The value, and the gradient and Hessian that ``diff_n`` asks for."""
    value = y[..., 0, 0][()]
    if diff_n == 0:
        return value
    gradient = _nm.stack([y[..., 1, 0], y[..., 0, 1]], axis=-1)
    if diff_n == 1:
        return value, gradient
    hessian = _nm.stack([_nm.stack([y[..., 2, 0], y[..., 1, 1]], axis=-1),
                         _nm.stack([y[..., 1, 1], y[..., 0, 2]], axis=-1)], axis=-2)
    return value, gradient, hessian


def sph_harm_y(n, m, theta, phi, *, diff_n=0):
    """The spherical harmonic ``Y_n^m(theta, phi)``, and with ``diff_n`` its gradient and Hessian."""
    diff_n = _order(diff_n)
    if diff_n == 0 and _plain(theta, phi):
        return _call("sph_harm_y", _whole(n, "sph_legendre_p"), _whole(m, "sph_legendre_p"), theta, phi)
    return _parts(_harmonic(n, m, theta, phi, diff_n), diff_n)


def _bound(x, name):
    if int(x) != x or x < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return int(x)


def _degrees(n, ndim):
    """``0..n`` as the first axis before ``ndim`` others."""
    return _nm.arange(n + 1).reshape((n + 1,) + (1,) * ndim)


def _orders(m, ndim):
    """``0..m, -m..-1`` as an axis before ``ndim`` others."""
    m = abs(m)
    return _nm.concatenate([_nm.arange(m + 1), _nm.arange(-m, 0)]).reshape((2 * m + 1,) + (1,) * ndim)


def _room(*shape):
    """Raises MemoryError for a table that does not fit, before the recurrences start."""
    _nm.empty(shape, dtype=_nm.complex128)


def legendre_p_all(n, z, *, diff_n=0):
    """``legendre_p`` of all degrees up to ``n``."""
    n, z = _bound(n, "n"), _nm.asarray(z)
    _room(n + 1, *z.shape)
    # ponytail: every degree recurs from the start, O(n^2) per point; one pass in Rust if n grows large.
    return legendre_p(_degrees(n, z.ndim), z, diff_n=diff_n)


def assoc_legendre_p_all(n, m, z, *, branch_cut=2, norm=False, diff_n=0):
    """``assoc_legendre_p`` of all degrees up to ``n`` and orders up to ``m``, negative ones from the end."""
    n, m, z = _bound(n, "n"), _bound(m, "m"), _nm.asarray(z)
    branch_cut = _nm.asarray(branch_cut)
    shape = _nm.broadcast_shapes(z.shape, branch_cut.shape)
    _room(n + 1, 2 * m + 1, *shape)
    degrees = _degrees(n, len(shape) + 1)
    return assoc_legendre_p(degrees, _orders(m, len(shape)), z, branch_cut=branch_cut, norm=norm, diff_n=diff_n)


def sph_legendre_p_all(n, m, theta, *, diff_n=0):
    """``sph_legendre_p`` of all degrees up to ``n`` and orders up to ``m``, negative ones from the end."""
    n, m, theta = _bound(n, "n"), abs(int(m)), _nm.asarray(theta)
    _room(n + 1, 2 * m + 1, *theta.shape)
    return sph_legendre_p(_degrees(n, theta.ndim + 1), _orders(m, theta.ndim), theta, diff_n=diff_n)


def sph_harm_y_all(n, m, theta, phi, *, diff_n=0):
    """``sph_harm_y`` of all degrees up to ``n`` and orders up to ``m``, negative ones from the end."""
    n, m, diff_n = _bound(n, "n"), abs(int(m)), _order(diff_n)
    theta, phi = _nm.broadcast_arrays(_nm.asarray(theta), _nm.asarray(phi))
    _room(n + 1, 2 * m + 1, *theta.shape, 9)
    y = _harmonic(_degrees(n, theta.ndim + 1), _orders(m, theta.ndim), theta, phi, diff_n)
    return _parts(y, diff_n)


def _second_kind(m, n, z):
    z = _nm.asarray(z)
    real = z.dtype.kind != "c"
    flat = z.ravel()
    if real:
        flat = flat.astype(_nm.float64)
    _room(m + 1, n + 1, flat.size)
    out = []
    for values in _special.lqmn(m, n, flat):
        values = _nm.moveaxis(values.reshape((flat.size, m + 1, n + 1)), 0, -1).reshape((m + 1, n + 1) + z.shape)
        if real:
            values = values.real.copy()
        if z.dtype in (_nm.float16, _nm.float32, _nm.complex64):
            values = values.astype(_nm.float32 if real else _nm.complex64)
        out.append(values)
    return out


def lqn(n, z):
    """The functions of Legendre of the second kind ``Q_0(z)`` to ``Q_n(z)``, and their derivatives."""
    n = _bound(n, "n")
    q, d = _second_kind(0, n, z)
    return q[0], d[0]


def lqmn(m, n, z):
    """The associated functions of the second kind ``Q_n^m(z)`` up to ``m`` and ``n``, and their derivatives."""
    if not _nm.isscalar(m) or m < 0:
        raise ValueError("m must be a non-negative integer.")
    if not _nm.isscalar(n) or n < 0:
        raise ValueError("n must be a non-negative integer.")
    return tuple(_second_kind(int(m), int(n), z))
