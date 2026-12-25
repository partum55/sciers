"""Spheroidal wave functions."""

import numers as _nm

from .._sciers import _special
from ._base import _elementwise

__all__ = ["obl_ang1", "obl_ang1_cv", "obl_cv", "obl_cv_seq", "obl_rad1", "obl_rad1_cv", "obl_rad2",
           "obl_rad2_cv", "pro_ang1", "pro_ang1_cv", "pro_cv", "pro_cv_seq", "pro_rad1", "pro_rad1_cv",
           "pro_rad2", "pro_rad2_cv"]

pro_cv = _elementwise("pro_cv", "m n c", "The characteristic value of the prolate functions.")
pro_ang1 = _elementwise("pro_ang1", "m n c x",
                         "The prolate angular function of the first kind and its derivative.", results=2)
pro_ang1_cv = _elementwise("pro_ang1_cv", "m n c cv x",
                            "The prolate angular function of the first kind and its derivative of a known characteristic value.", results=2)
pro_rad1 = _elementwise("pro_rad1", "m n c x",
                         "The prolate radial function of the first kind and its derivative.", results=2)
pro_rad1_cv = _elementwise("pro_rad1_cv", "m n c cv x",
                            "The prolate radial function of the first kind and its derivative of a known characteristic value.", results=2)
pro_rad2 = _elementwise("pro_rad2", "m n c x",
                         "The prolate radial function of the second kind and its derivative.", results=2)
pro_rad2_cv = _elementwise("pro_rad2_cv", "m n c cv x",
                            "The prolate radial function of the second kind and its derivative of a known characteristic value.", results=2)
obl_cv = _elementwise("obl_cv", "m n c", "The characteristic value of the oblate functions.")
obl_ang1 = _elementwise("obl_ang1", "m n c x",
                         "The oblate angular function of the first kind and its derivative.", results=2)
obl_ang1_cv = _elementwise("obl_ang1_cv", "m n c cv x",
                            "The oblate angular function of the first kind and its derivative of a known characteristic value.", results=2)
obl_rad1 = _elementwise("obl_rad1", "m n c x",
                         "The oblate radial function of the first kind and its derivative.", results=2)
obl_rad1_cv = _elementwise("obl_rad1_cv", "m n c cv x",
                            "The oblate radial function of the first kind and its derivative of a known characteristic value.", results=2)
obl_rad2 = _elementwise("obl_rad2", "m n c x",
                         "The oblate radial function of the second kind and its derivative.", results=2)
obl_rad2_cv = _elementwise("obl_rad2_cv", "m n c cv x",
                            "The oblate radial function of the second kind and its derivative of a known characteristic value.", results=2)


def _sequence(prolate, m, n, c):
    """The characteristic values of the degrees ``m`` to ``n``."""
    if not (_nm.isscalar(m) and _nm.isscalar(n) and _nm.isscalar(c)):
        raise ValueError("Arguments must be scalars.")
    if not (m == _nm.floor(m) and n == _nm.floor(n)) or m < 0 or n < m:
        raise ValueError("Modes must be integers.")
    if n - m > 199:
        raise ValueError("Difference between n and m is too large.")
    return _special.spheroidal_cv_seq(prolate, float(m), float(n), float(c))


def pro_cv_seq(m, n, c):
    """The characteristic values of the prolate functions of the degrees ``m`` to ``n``."""
    return _sequence(True, m, n, c)


def obl_cv_seq(m, n, c):
    """The characteristic values of the oblate functions of the degrees ``m`` to ``n``."""
    return _sequence(False, m, n, c)
