"""Ellipsoidal (Lame) harmonics."""

from ._base import _elementwise

__all__ = ["ellip_harm", "ellip_harm_2", "ellip_normal"]

_harmonic = _elementwise("ellip_harm", "h2 k2 n p s signm signn", "The Lame function of the first kind.")
ellip_harm_2 = _elementwise("ellip_harm_2", "h2 k2 n p s", "The Lame function of the second kind, ``s**2 >= k2``.")
ellip_normal = _elementwise("ellip_normal", "h2 k2 n p", "The normalization of the Lame functions.")


def ellip_harm(h2, k2, n, p, s, signm=1, signn=1):
    """The Lame function of the first kind ``E^p_n(s)``."""
    return _harmonic(h2, k2, n, p, s, signm, signn)
