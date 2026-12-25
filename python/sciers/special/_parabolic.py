"""Parabolic cylinder functions."""

import numers as _nm

from .._sciers import _special
from ._base import _elementwise
from ._bessel import _room

__all__ = ["pbdn_seq", "pbdv", "pbdv_seq", "pbvv", "pbvv_seq", "pbwa"]

pbdv = _elementwise("pbdv", "v x", "``D_v(x)`` of the parabolic cylinder and its derivative.", results=2)
pbvv = _elementwise("pbvv", "v x", "``V_v(x)`` of the parabolic cylinder and its derivative.", results=2)
pbwa = _elementwise("pbwa", "a x", "``W(a, x)`` of the parabolic cylinder and its derivative, ``|a|, |x| <= 5``.",
                    results=2)


def _scalars(v, x):
    if not (_nm.isscalar(v) and _nm.isscalar(x)):
        raise ValueError("arguments must be scalars.")


def _sequence(function, v, x, lowest):
    """The values and derivatives of the orders that differ from ``v`` by whole numbers, from the smallest on.

    Which orders these are follows ``scipy.special``, also for negative ``v``.
    """
    n = int(v)
    top = (n if n > lowest else 1) + (v - n)
    start = top - int(top)
    orders = start + _nm.arange(_room(max(int(top), 1) + 1), dtype=_nm.float64)
    values, slopes = function(orders, float(x))
    return values, slopes


def pbdv_seq(v, x):
    """``D_u(x)`` and derivatives for the orders ``u`` from the fraction of ``v`` up to ``v``."""
    _scalars(v, x)
    return _sequence(pbdv, v, x, 0)


def pbvv_seq(v, x):
    """``V_u(x)`` and derivatives for the orders ``u`` from the fraction of ``v`` up to ``v``."""
    _scalars(v, x)
    return _sequence(pbvv, v, x, 1)


def pbdn_seq(n, z):
    """``D_0(z)`` to ``D_n(z)``, or to ``D_-|n|(z)``, and their derivatives, of a complex ``z``."""
    _scalars(n, z)
    if _nm.floor(n) != n:
        raise ValueError("n must be an integer.")
    n = int(n)
    if abs(n) <= 1:
        n = 1
    _room(abs(n) + 2)
    z = complex(z)
    return _special.pbdn(n, z.real, z.imag)
