"""Bessel and Hankel functions, Airy, Kelvin and Struve functions, their derivatives, zeros and integrals."""

import math as _math
import operator as _operator
import warnings as _warnings

import numers as _nm

from .._sciers import _special
from ._base import _call, _elementwise, iv, jv, kv, yv

__all__ = ["ai_zeros", "airy", "airye", "bei", "bei_zeros", "beip", "beip_zeros", "ber", "ber_zeros", "berp",
           "berp_zeros", "besselpoly", "bi_zeros", "h1vp", "h2vp", "hankel1", "hankel1e", "hankel2", "hankel2e",
           "it2i0k0", "it2j0y0", "it2struve0", "itairy", "iti0k0", "itj0y0", "itmodstruve0", "itstruve0", "ivp",
           "jn", "jn_zeros", "jnjnp_zeros", "jnp_zeros", "jnyn_zeros", "jve", "jvp", "kei", "kei_zeros", "keip",
           "keip_zeros", "kelvin", "kelvin_zeros", "ker", "ker_zeros", "kerp", "kerp_zeros", "kn", "kvp", "lmbda",
           "modstruve", "riccati_jn", "riccati_yn", "spherical_in", "spherical_jn", "spherical_kn", "spherical_yn",
           "struve", "y0_zeros", "y1_zeros", "y1p_zeros", "yn", "yn_zeros", "ynp_zeros", "yve", "yvp"]


def _of_order(name, args, doc):
    return _elementwise(name, args, doc, takes_complex=True, order=True)


jn = jv
jve = _of_order("jve", "v z", "``jv(v, z) * exp(-abs(z.imag))``.")
yve = _of_order("yve", "v z", "``yv(v, z) * exp(-abs(z.imag))``.")
hankel1 = _of_order("hankel1", "v z", "The function of Hankel of the first kind, ``jv + 1j * yv``.")
hankel1e = _of_order("hankel1e", "v z", "``hankel1(v, z) * exp(-1j * z)``.")
hankel2 = _of_order("hankel2", "v z", "The function of Hankel of the second kind, ``jv - 1j * yv``.")
hankel2e = _of_order("hankel2e", "v z", "``hankel2(v, z) * exp(1j * z)``.")
airy = _elementwise("airy", "z", "The functions of Airy and their derivatives, ``Ai, Ai', Bi, Bi'``.",
                    takes_complex=True, results=4)
airye = _elementwise("airye", "z", "``airy(z)``, each scaled by an exponential that keeps it of moderate size.",
                     takes_complex=True, results=4)


def _whole_order(name, n, x):
    """``n`` cut to a whole number, with SciPy's warning if that changed it."""
    if type(n) is int and type(x) is _nm.Array and x.dtype == _nm.float64:
        return n
    n = _nm.asarray(n)
    if n.dtype.kind == "c" or _nm.result_type(x).kind == "c":
        raise TypeError(f"{name} is not defined for complex numbers")
    if n.dtype.kind == "f" and (_nm.isfinite(n) & (n != _nm.trunc(n))).any():
        _warnings.warn("floating point number truncated to an integer", RuntimeWarning, stacklevel=3)
        n = _nm.trunc(n)
    return n


def yn(n, x, out=None):
    """The Bessel function of the second kind of whole order ``n``."""
    return _call("yv", _whole_order("yn", n, x), x, out=out)


def kn(n, x, out=None):
    """The modified Bessel function of the second kind of whole order ``n``."""
    return _call("kv", _whole_order("kn", n, x), x, out=out)


def _spherical(name, n, z, derivative):
    n = _nm.asarray(n).astype(_nm.int64)
    return _call(name + "_d" if derivative else name, n, z, takes_complex=True)


def spherical_jn(n, z, derivative=False):
    """The spherical Bessel function of the first kind, or its derivative."""
    return _spherical("spherical_jn", n, z, derivative)


def spherical_yn(n, z, derivative=False):
    """The spherical Bessel function of the second kind, or its derivative."""
    return _spherical("spherical_yn", n, z, derivative)


def spherical_in(n, z, derivative=False):
    """The modified spherical Bessel function of the first kind, or its derivative."""
    return _spherical("spherical_in", n, z, derivative)


def spherical_kn(n, z, derivative=False):
    """The modified spherical Bessel function of the second kind, or its derivative."""
    return _spherical("spherical_kn", n, z, derivative)


ber = _elementwise("ber", "x", "The Kelvin function ``ber``.")
bei = _elementwise("bei", "x", "The Kelvin function ``bei``.")
ker = _elementwise("ker", "x", "The Kelvin function ``ker``.")
kei = _elementwise("kei", "x", "The Kelvin function ``kei``.")
berp = _elementwise("berp", "x", "The derivative of ``ber``.")
beip = _elementwise("beip", "x", "The derivative of ``bei``.")
kerp = _elementwise("kerp", "x", "The derivative of ``ker``.")
keip = _elementwise("keip", "x", "The derivative of ``kei``.")
kelvin = _elementwise("kelvin", "x", "``ber + 1j * bei``, ``ker + 1j * kei`` and their derivatives.", results=4)

struve = _elementwise("struve", "v x", "The function of Struve ``H_v``.")
modstruve = _elementwise("modstruve", "v x", "The modified function of Struve ``L_v``.")
besselpoly = _elementwise("besselpoly", "a lmb nu", "The integral of ``x**lmb * jv(nu, 2 * a * x)`` over ``[0, 1]``.")

itj0y0 = _elementwise("itj0y0", "x", "The integrals of ``j0`` and ``y0`` from 0 to ``x``.", results=2)
it2j0y0 = _elementwise("it2j0y0", "x", "The integrals of ``(1 - j0(t)) / t`` from 0 to ``x`` and of ``y0(t) / t`` "
                       "from ``x`` to infinity.", results=2)
iti0k0 = _elementwise("iti0k0", "x", "The integrals of ``i0`` and ``k0`` from 0 to ``x``.", results=2)
it2i0k0 = _elementwise("it2i0k0", "x", "The integrals of ``(i0(t) - 1) / t`` from 0 to ``x`` and of ``k0(t) / t`` "
                       "from ``x`` to infinity.", results=2)
itstruve0 = _elementwise("itstruve0", "x", "The integral of ``struve(0, t)`` from 0 to ``x``.")
it2struve0 = _elementwise("it2struve0", "x", "The integral of ``struve(0, t) / t`` from ``x`` to infinity.")
itmodstruve0 = _elementwise("itmodstruve0", "x", "The integral of ``modstruve(0, t)`` from 0 to ``x``.")
itairy = _elementwise("itairy", "x", "The integrals from 0 to ``x`` of ``Ai(t)``, ``Bi(t)``, ``Ai(-t)`` and "
                      "``Bi(-t)``.", results=4)


def _count(n, name, strict=True):
    """A whole number of 0 or more."""
    try:
        if not strict and n == int(n):
            n = int(n)
        n = _operator.index(n)
    except (ValueError, TypeError) as error:
        raise error.__class__(f"{name} must be a non-negative integer") from error
    if n < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return n


def _derivative(f, v, z, n, phase):
    """The ``n``-th derivative of ``f`` in ``z`` from its values of other orders (Abramowitz and Stegun 9.1.31)."""
    n = _count(n, "n")
    if n == 0:
        return f(v, z)
    v = _nm.asarray(v)
    p, s = 1.0, f(v - n, z)
    for i in range(1, n + 1):
        p = phase * (p * (n - i + 1)) / i
        s = s + p * f(v - n + i * 2, z)
    return s / 2.0 ** n


def jvp(v, z, n=1):
    """The ``n``-th derivative of ``jv`` in ``z``."""
    return _derivative(jv, v, z, n, -1)


def yvp(v, z, n=1):
    """The ``n``-th derivative of ``yv`` in ``z``."""
    return _derivative(yv, v, z, n, -1)


def ivp(v, z, n=1):
    """The ``n``-th derivative of ``iv`` in ``z``."""
    return _derivative(iv, v, z, n, 1)


def kvp(v, z, n=1):
    """The ``n``-th derivative of ``kv`` in ``z``."""
    return (-1) ** _count(n, "n") * _derivative(kv, v, z, n, 1)


def h1vp(v, z, n=1):
    """The ``n``-th derivative of ``hankel1`` in ``z``."""
    return _derivative(hankel1, v, z, n, -1)


def h2vp(v, z, n=1):
    """The ``n``-th derivative of ``hankel2`` in ``z``."""
    return _derivative(hankel2, v, z, n, -1)


def _riccati(f, before, n, x):
    """``x * f(k, x)`` and its derivative, ``x * f(k - 1, x) - k * f(k, x)``; ``before`` is ``x * f(-1, x)``."""
    if _nm.ndim(n) or _nm.ndim(x):
        raise ValueError("arguments must be scalars.")
    n = _count(n, "n", strict=False)
    orders = _nm.arange(n + 1)
    value = f(orders, x)
    slope = -orders * value
    slope[0] = before
    slope[1:] += x * value[:-1]
    return x * value, slope


def riccati_jn(n, x):
    """The functions ``x * spherical_jn(k, x)`` of Riccati and Bessel for ``k`` up to ``n``, and their derivatives."""
    return _riccati(spherical_jn, _math.cos(x), n, x)


def riccati_yn(n, x):
    """The functions ``x * spherical_yn(k, x)`` of Riccati and Bessel for ``k`` up to ``n``, and their derivatives."""
    if not _nm.ndim(x) and abs(x) < 1e-60:
        n = _count(n, "n", strict=False)
        value, slope = _nm.full(n + 1, -_nm.inf), _nm.full(n + 1, _nm.inf)
        value[0], slope[0] = -1.0, 0.0
        return value, slope
    return _riccati(spherical_yn, _math.sin(x), n, x)


def lmbda(v, x):
    """``gamma(v + 1) * (2 / x)**v * jv(v, x)`` and its derivative, for the orders from ``v - floor(v)`` to ``v``."""
    if _nm.ndim(v) or _nm.ndim(x):
        raise ValueError("arguments must be scalars.")
    if v < 0:
        raise ValueError("argument must be > 0.")
    n = int(v)
    x = float(x)
    orders = _nm.arange(n + 2) + (v - n)
    values = _nm.empty(n + 2)
    z = abs(x)
    for i, order in enumerate(orders.tolist()):
        if z * z < 4 * (order + 1):
            # The power series, whose terms only fall here.
            total = term = 1.0
            for k in range(1, 60):
                term *= -0.25 * z * z / (k * (order + k))
                total += term
                if abs(term) < 1e-17:
                    break
            values[i] = total
        else:
            values[i] = _nm.exp(_call("gammaln", order + 1) - order * _nm.log(z / 2)) * jv(order, z)
    slopes = -x / (2 * (orders[:n + 1] + 1)) * values[1:]
    return values[:n + 1], slopes


def _room(count):
    """``count``, if there is memory for so many zeros: the core would end the process where there is not."""
    _nm.empty(count, dtype=_nm.complex128)  # raises MemoryError, as SciPy does
    return count


def _positive(nt):
    if _nm.ndim(nt) or int(nt) != nt or nt <= 0:
        raise ValueError("Arguments must be scalar positive integer.")
    return _room(int(nt))


def jnyn_zeros(n, nt):
    """The first ``nt`` zeros of ``Jn``, ``Jn'``, ``Yn`` and ``Yn'``."""
    if _nm.ndim(n) or _nm.ndim(nt):
        raise ValueError("Arguments must be scalars.")
    if int(n) != n or int(nt) != nt:
        raise ValueError("Arguments must be integers.")
    if nt <= 0:
        raise ValueError("nt > 0")
    n, nt = abs(int(n)), _room(int(nt))
    return tuple(_special.real_zeros(kind, n, nt) for kind in ("j", "jp", "y", "yp"))


def _zeros_of(kind, n, nt):
    if _nm.ndim(n) or _nm.ndim(nt) or int(n) != n or int(nt) != nt or nt <= 0:
        raise ValueError("Arguments must be integers, and nt > 0.")
    return _special.real_zeros(kind, abs(int(n)), _room(int(nt)))


def jn_zeros(n, nt):
    """The first ``nt`` positive zeros of ``Jn``."""
    return _zeros_of("j", n, nt)


def jnp_zeros(n, nt):
    """The first ``nt`` positive zeros of ``Jn'``."""
    return _zeros_of("jp", n, nt)


def yn_zeros(n, nt):
    """The first ``nt`` positive zeros of ``Yn``."""
    return _zeros_of("y", n, nt)


def ynp_zeros(n, nt):
    """The first ``nt`` positive zeros of ``Yn'``."""
    return _zeros_of("yp", n, nt)


def jnjnp_zeros(nt):
    """The ``nt`` smallest zeros of all ``Jn`` and ``Jn'``: the zeros, ``n``, their numbers, and 0 or 1 for ``Jn'``."""
    if _nm.ndim(nt) or int(nt) != nt or nt > 1200:
        raise ValueError("Number must be integer <= 1200.")
    return _special.jnjnp_zeros(int(nt))


def _y_zeros(kind, real, value, nt, complex):
    nt = _positive(nt)
    if complex:
        zeros = _special.complex_zeros(kind, nt)
    else:
        zeros = _special.real_zeros(real, 1.0 if kind != "y0" else 0.0, nt).astype(_nm.complex128)
    return zeros, yv(value, zeros)


def y0_zeros(nt, complex=False):
    """The first ``nt`` zeros ``z`` of ``Y0``, or those of the left half plane, and ``Y1(z)``."""
    return _y_zeros("y0", "y", 1.0, nt, complex)


def y1_zeros(nt, complex=False):
    """The first ``nt`` zeros ``z`` of ``Y1``, or those of the left half plane, and ``Y0(z)``."""
    return _y_zeros("y1", "y", 0.0, nt, complex)


def y1p_zeros(nt, complex=False):
    """The first ``nt`` zeros ``z`` of ``Y1'``, or those of the upper half plane, and ``Y1(z)``."""
    return _y_zeros("y1p", "yp", 1.0, nt, complex)


def _airy_zeros(function, nt):
    nt = _positive(nt)
    (zeros, slope), (flat, value) = _special.airy_zeros(function, nt), _special.airy_zeros(function + 1, nt)
    return zeros, flat, value, slope


def ai_zeros(nt):
    """The first ``nt`` zeros ``a`` of ``Ai`` and ``a'`` of ``Ai'``, ``Ai(a')`` and ``Ai'(a)``."""
    return _airy_zeros(0, nt)


def bi_zeros(nt):
    """The first ``nt`` zeros ``b`` of ``Bi`` and ``b'`` of ``Bi'``, ``Bi(b')`` and ``Bi'(b)``."""
    return _airy_zeros(2, nt)


def _kelvin_zeros(kind, nt):
    return _special.real_zeros(kind, 0.0, _positive(nt))


def ber_zeros(nt):
    """The first ``nt`` zeros of ``ber``."""
    return _kelvin_zeros("ber", nt)


def bei_zeros(nt):
    """The first ``nt`` zeros of ``bei``."""
    return _kelvin_zeros("bei", nt)


def ker_zeros(nt):
    """The first ``nt`` zeros of ``ker``."""
    return _kelvin_zeros("ker", nt)


def kei_zeros(nt):
    """The first ``nt`` zeros of ``kei``."""
    return _kelvin_zeros("kei", nt)


def berp_zeros(nt):
    """The first ``nt`` zeros of ``berp``."""
    return _kelvin_zeros("berp", nt)


def beip_zeros(nt):
    """The first ``nt`` zeros of ``beip``."""
    return _kelvin_zeros("beip", nt)


def kerp_zeros(nt):
    """The first ``nt`` zeros of ``kerp``."""
    return _kelvin_zeros("kerp", nt)


def keip_zeros(nt):
    """The first ``nt`` zeros of ``keip``."""
    return _kelvin_zeros("keip", nt)


def kelvin_zeros(nt):
    """The first ``nt`` zeros of each Kelvin function: ``ber, bei, ker, kei, berp, beip, kerp, keip``."""
    return tuple(_kelvin_zeros(kind, nt) for kind in ("ber", "bei", "ker", "kei", "berp", "beip", "kerp", "keip"))
