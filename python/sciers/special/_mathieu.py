"""Mathieu functions."""

import warnings as _warnings

import numers as _nm

from .._sciers import _special
from ._base import _elementwise

__all__ = ["mathieu_a", "mathieu_b", "mathieu_cem", "mathieu_even_coef", "mathieu_modcem1", "mathieu_modcem2",
           "mathieu_modsem1", "mathieu_modsem2", "mathieu_odd_coef", "mathieu_sem"]

mathieu_a = _elementwise("mathieu_a", "m q", "The characteristic value of ``ce_m``.")
mathieu_b = _elementwise("mathieu_b", "m q", "The characteristic value of ``se_m``.")
mathieu_cem = _elementwise("mathieu_cem", "m q x", "``ce_m(x, q)`` and its derivative, ``x`` in degrees.", results=2)
mathieu_sem = _elementwise("mathieu_sem", "m q x", "``se_m(x, q)`` and its derivative, ``x`` in degrees.", results=2)
mathieu_modcem1 = _elementwise("mathieu_modcem1", "m q x", "The even modified function of the first kind.",
                               results=2)
mathieu_modcem2 = _elementwise("mathieu_modcem2", "m q x", "The even modified function of the second kind.",
                               results=2)
mathieu_modsem1 = _elementwise("mathieu_modsem1", "m q x", "The odd modified function of the first kind.",
                               results=2)
mathieu_modsem2 = _elementwise("mathieu_modsem2", "m q x", "The odd modified function of the second kind.",
                               results=2)


def _coefficients(m, q, even):
    """As many coefficients as ``scipy.special`` gives for this ``m`` and ``q``."""
    if not (_nm.isscalar(m) and _nm.isscalar(q)):
        raise ValueError("m and q must be scalars.")
    if not q >= 0:
        raise ValueError("q >=0")
    if not (m >= (0 if even else 1) and m == _nm.floor(m)):
        raise ValueError("m must be an integer >=0." if even else "m must be an integer > 0")
    q = float(q)
    root = q**0.5
    if q <= 1:
        predicted = 7.5 + 56.1 * root - 134.7 * q + 90.7 * root * q
    else:
        predicted = 17.0 + 3.1 * root - 0.126 * q + 0.0037 * root * q
    predicted += 0.5 * m
    if predicted > 251:
        _warnings.warn("Too many predicted coefficients.", RuntimeWarning, stacklevel=3)
    count = int(min(max(predicted, 0), 251))
    return _special.mathieu_coef(even, int(m), q, count)


def mathieu_even_coef(m, q):
    """The Fourier coefficients of ``ce_m(x, q)``."""
    return _coefficients(m, q, True)


def mathieu_odd_coef(m, q):
    """The Fourier coefficients of ``se_m(x, q)``."""
    return _coefficients(m, q, False)
