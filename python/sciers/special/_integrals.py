"""Faddeeva's function and the Voigt profile, Fresnel integrals, hyperbolic integrals and Spence's function."""

import numers as _nm

from .._sciers import _special
from ._base import _elementwise
from ._bessel import _room

__all__ = ["erf_zeros", "fresnel", "fresnel_zeros", "fresnelc_zeros", "fresnels_zeros", "modfresnelm",
           "modfresnelp", "shichi", "spence", "voigt_profile", "wofz"]

wofz = _elementwise("wofz", "z", "The function of Faddeeva, ``exp(-z**2) * erfc(-1j * z)``.", takes_complex=True)
voigt_profile = _elementwise("voigt_profile", "x sigma gamma",
                             "The profile of Voigt, a normal density of deviation ``sigma`` spread by a Cauchy one of "
                             "half width ``gamma``.")
spence = _elementwise("spence", "z", "The function of Spence, the integral of ``log(t) / (1 - t)`` from 1 to ``z``.",
                      takes_complex=True)
shichi = _elementwise("shichi", "x", "The hyperbolic sine and cosine integrals.", takes_complex=True, results=2)
fresnel = _elementwise("fresnel", "z", "The Fresnel integrals ``S(z)`` and ``C(z)``.", takes_complex=True, results=2)
modfresnelp = _elementwise("modfresnelp", "x", "The integral of ``exp(1j * t**2)`` from ``x`` to infinity, and it "
                           "times ``exp(-1j * (x**2 + pi / 4)) / sqrt(pi)``.", results=2)
modfresnelm = _elementwise("modfresnelm", "x", "The conjugates of ``modfresnelp(x)``.", results=2)


def _zeros(kind, nt):
    if _nm.ndim(nt) or int(nt) != nt or nt <= 0:
        raise ValueError("Argument must be positive scalar integer.")
    return _special.complex_zeros(kind, _room(int(nt)))


def erf_zeros(nt):
    """The first ``nt`` zeros of ``erf`` in the first quadrant."""
    return _zeros("erf", nt)


def fresnelc_zeros(nt):
    """The first ``nt`` zeros of the Fresnel integral ``C`` in the first quadrant."""
    return _zeros("fresnelc", nt)


def fresnels_zeros(nt):
    """The first ``nt`` zeros of the Fresnel integral ``S`` in the first quadrant."""
    return _zeros("fresnels", nt)


def fresnel_zeros(nt):
    """``fresnels_zeros(nt), fresnelc_zeros(nt)``."""
    return _zeros("fresnels", nt), _zeros("fresnelc", nt)
