"""The hypergeometric functions, Wright's Bessel function and the Wright omega function."""

from ._base import _elementwise

__all__ = ["hyp0f1", "hyp1f1", "hyp2f1", "hyperu", "log_wright_bessel", "wright_bessel", "wrightomega"]

hyp0f1 = _elementwise("hyp0f1", "v z", "The limit function ``0F1(; v; z)``.", True, takes_complex=True, order=True)
hyp1f1 = _elementwise("hyp1f1", "a b z", "Kummer's confluent hypergeometric function ``1F1(a; b; z)``.", True,
                      takes_complex=True, order=2)
hyp2f1 = _elementwise("hyp2f1", "a b c z", "The hypergeometric function ``2F1(a, b; c; z)`` of Gauss.", True,
                      takes_complex=True, order=3)
hyperu = _elementwise("hyperu", "a b x", "Tricomi's confluent hypergeometric function ``U(a, b, x)``, ``x >= 0``.")
wright_bessel = _elementwise("wright_bessel", "a b x", "``sum x**k / (k! * gamma(a * k + b))`` for ``a, b, x >= 0``.")
log_wright_bessel = _elementwise("log_wright_bessel", "a b x", "The logarithm of ``wright_bessel``.")
wrightomega = _elementwise("wrightomega", "z", "The Wright omega function, the ``w`` with ``w + log(w) = z``.", True,
                           takes_complex=True)
