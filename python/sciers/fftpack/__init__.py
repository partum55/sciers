"""``scipy.fftpack``: the older interface to the discrete Fourier transforms, and pseudo-differential operators.

The transforms are those of :mod:`sciers.fft`, but for :func:`rfft` and :func:`irfft`, whose spectra are real numbers in
FFTPACK's order. ``overwrite_x`` changes nothing. The operators take a sequence over one period, by default 2 pi.
"""

import operator as _operator

import numers as _nm

from .. import fft as _fft
from .._sciers import _fftpack
from ..fft import fftfreq, fftshift, ifftshift

__all__ = ["cc_diff", "cs_diff", "dct", "dctn", "diff", "dst", "dstn", "fft", "fft2", "fftfreq", "fftn", "fftshift",
           "hilbert", "idct", "idctn", "idst", "idstn", "ifft", "ifft2", "ifftn", "ifftshift", "ihilbert", "irfft",
           "itilbert", "next_fast_len", "rfft", "rfftfreq", "sc_diff", "shift", "ss_diff", "tilbert"]


# Fourier transforms.


def fft(x, n=None, axis=-1, overwrite_x=False):
    """The discrete Fourier transform along ``axis``, of ``x`` cut or padded with zeros to ``n``."""
    return _fft.fft(x, n, axis)


def ifft(x, n=None, axis=-1, overwrite_x=False):
    """The inverse of :func:`fft`."""
    return _fft.ifft(x, n, axis)


def _packed(f, x, n, axis):
    x, _ = _fft._start(x, None, None)
    _fft._real(x)
    return f(x, _fft._points(x, n, axis), axis)


def rfft(x, n=None, axis=-1, overwrite_x=False):
    """The transform of real numbers as as many real numbers.

    First the term of frequency 0, then the real and the imaginary part of those of frequencies 1, 2, and so on; if ``n``
    is even, the last, which is real, has one number.
    """
    return _packed(_fftpack.rfft, x, n, axis)


def irfft(x, n=None, axis=-1, overwrite_x=False):
    """The inverse of :func:`rfft`, of ``x`` in its order cut or padded with zeros to ``n``."""
    return _packed(_fftpack.irfft, x, n, axis)


def _shape(x, shape, axes):
    """Without ``axes`` the shape has to be one of all axes, unlike that of ``sciers.fft``."""
    if shape is not None and axes is None:
        shape = _fft._integers(shape, "shape")
        if len(shape) != _nm.ndim(x):
            raise ValueError("when given, axes and shape arguments have to be of the same length")
    return shape


def fftn(x, shape=None, axes=None, overwrite_x=False):
    """:func:`fft` over ``axes``, by default all of them, each of the length in ``shape``; -1 leaves a length."""
    return _fft.fftn(x, _shape(x, shape, axes), axes)


def ifftn(x, shape=None, axes=None, overwrite_x=False):
    """The inverse of :func:`fftn`."""
    return _fft.ifftn(x, _shape(x, shape, axes), axes)


def fft2(x, shape=None, axes=(-2, -1), overwrite_x=False):
    """:func:`fftn` over two axes."""
    return fftn(x, shape, axes)


def ifft2(x, shape=None, axes=(-2, -1), overwrite_x=False):
    """:func:`ifftn` over two axes."""
    return ifftn(x, shape, axes)


# Cosine and sine transforms. The inverse ones are the transforms of the inverse type, so they are not normalized.

_INVERSE = {2: 3, 3: 2}


def dct(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False):
    """The discrete cosine transform of type 1, 2, 3 or 4 along ``axis``, of ``x`` cut or padded with zeros to ``n``.

    ``norm="ortho"`` makes it orthogonal.
    """
    return _fft.dct(x, type, n, axis, norm)


def idct(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False):
    """The inverse of :func:`dct` with ``norm="ortho"``, else up to a factor: ``2 * n``, or ``2 * (n - 1)`` for type 1."""
    return _fft.dct(x, _INVERSE.get(type, type), n, axis, norm)


def dst(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False):
    """The discrete sine transform, with the arguments of :func:`dct`."""
    return _fft.dst(x, type, n, axis, norm)


def idst(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False):
    """The inverse of :func:`dst` with ``norm="ortho"``, else up to a factor: ``2 * n``, or ``2 * (n + 1)`` for type 1."""
    return _fft.dst(x, _INVERSE.get(type, type), n, axis, norm)


def dctn(x, type=2, shape=None, axes=None, norm=None, overwrite_x=False):
    """:func:`dct` over ``axes``, by default all of them, each of the length in ``shape``."""
    return _fft.dctn(x, type, _shape(x, shape, axes), axes, norm)


def idctn(x, type=2, shape=None, axes=None, norm=None, overwrite_x=False):
    """:func:`idct` over ``axes``."""
    return _fft.dctn(x, _INVERSE.get(type, type), _shape(x, shape, axes), axes, norm)


def dstn(x, type=2, shape=None, axes=None, norm=None, overwrite_x=False):
    """:func:`dst` over ``axes``, by default all of them, each of the length in ``shape``."""
    return _fft.dstn(x, type, _shape(x, shape, axes), axes, norm)


def idstn(x, type=2, shape=None, axes=None, norm=None, overwrite_x=False):
    """:func:`idst` over ``axes``."""
    return _fft.dstn(x, _INVERSE.get(type, type), _shape(x, shape, axes), axes, norm)


# Frequencies and lengths.


def rfftfreq(n, d=1.0):
    """The frequencies of the terms of :func:`rfft` of ``n`` numbers spaced by ``d``."""
    n = _operator.index(n)
    if n < 0:
        raise ValueError(f"n = {n} is not valid. n must be a nonnegative integer.")
    return _fftpack.rfftfreq(n, d)


def next_fast_len(target):
    """The smallest length from ``target`` on with no prime factor above 5."""
    return _fft.next_fast_len(target, True)


# Operators on periodic sequences, which multiply the Fourier coefficient of each frequency k by something.


def _period(period):
    return 2 * _nm.pi if period is None else period


def diff(x, order=1, period=None):
    """The derivative of ``order`` of a periodic sequence, or its integral if ``order`` is negative.

    The mean of the result is 0, and the term of the highest frequency of an even length is dropped.
    """
    x = _nm.asarray(x)
    order = _operator.index(order)
    return _fftpack.diff(x, order, _period(period)) if order else x


def tilbert(x, h, period=None):
    """The ``h``-Tilbert transform of a periodic sequence: coefficients times ``1j / tanh(k * h * 2 * pi / period)``."""
    return _fftpack.operator("tilbert", _nm.asarray(x), h, _period(period))


def itilbert(x, h, period=None):
    """The inverse of :func:`tilbert`: coefficients times ``-1j * tanh(k * h * 2 * pi / period)``."""
    return _fftpack.operator("itilbert", _nm.asarray(x), h, _period(period))


def hilbert(x):
    """The Hilbert transform of a periodic sequence: coefficients times ``1j * sign(k)``.

    It has the other sign than most definitions, among them that of :func:`sciers.signal.hilbert`.
    """
    return _fftpack.hilbert(_nm.asarray(x))


def ihilbert(x):
    """The inverse of :func:`hilbert`."""
    return _fftpack.ihilbert(_nm.asarray(x))


def cs_diff(x, a, b, period=None):
    """Coefficients times ``-1j * cosh(k * a * 2 * pi / period) / sinh(k * b * 2 * pi / period)``, and 0 at ``k = 0``."""
    return _fftpack.operator2("cs", _nm.asarray(x), a, b, _period(period))


def sc_diff(x, a, b, period=None):
    """Coefficients times ``1j * sinh(k * a * 2 * pi / period) / cosh(k * b * 2 * pi / period)``, and 0 at ``k = 0``."""
    return _fftpack.operator2("sc", _nm.asarray(x), a, b, _period(period))


def ss_diff(x, a, b, period=None):
    """Coefficients times ``sinh(k * a * 2 * pi / period) / sinh(k * b * 2 * pi / period)``, and ``a / b`` at ``k = 0``."""
    return _fftpack.operator2("ss", _nm.asarray(x), a, b, _period(period))


def cc_diff(x, a, b, period=None):
    """Coefficients times ``cosh(k * a * 2 * pi / period) / cosh(k * b * 2 * pi / period)``."""
    return _fftpack.operator2("cc", _nm.asarray(x), a, b, _period(period))


def shift(x, a, period=None):
    """``x(u + a)`` for the periodic sequence ``x(u)``: coefficients times ``exp(1j * k * a * 2 * pi / period)``."""
    return _fftpack.operator("shift", _nm.asarray(x), a, _period(period))
