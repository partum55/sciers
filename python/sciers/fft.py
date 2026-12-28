"""``scipy.fft`` on the Rust core.

The complex, real and Hermitian transforms are those of ``numers.fft``. ``float32`` and ``complex64`` stay in single
precision, and ``float16`` counts as ``float32``. ``workers`` is checked and changes nothing, ``overwrite_x`` changes
nothing, and ``plan`` is not supported, as in SciPy.
"""

import contextlib as _contextlib
import functools as _functools
import operator as _operator
import os as _os
import sys as _sys
import threading as _threading
import warnings as _warnings

import numers as _nm

from ._sciers import _fft

__all__ = ["dct", "dctn", "dst", "dstn", "fft", "fft2", "fftfreq", "fftn", "fftshift", "fht", "fhtoffset",
           "get_workers", "hfft", "hfft2", "hfftn", "idct", "idctn", "idst", "idstn", "ifft", "ifft2", "ifftn",
           "ifftshift", "ifht", "ihfft", "ihfft2", "ihfftn", "irfft", "irfft2", "irfftn", "next_fast_len",
           "prev_fast_len", "register_backend", "rfft", "rfft2", "rfftfreq", "rfftn", "set_backend",
           "set_global_backend", "set_workers", "skip_backend"]

_CPUS = _os.cpu_count()
_config = _threading.local()


# Workers.


def get_workers():
    """The default ``workers`` of the current thread."""
    return getattr(_config, "workers", 1)


def _workers(workers):
    if workers is None:
        return get_workers()
    if workers < 0:
        if workers < -_CPUS:
            raise ValueError(f"workers value out of range; got {workers}, must not be less than {-_CPUS}")
        return workers + 1 + _CPUS
    if workers == 0:
        raise ValueError("workers must not be zero")
    return workers


@_contextlib.contextmanager
def set_workers(workers):
    """Sets the default ``workers`` within a ``with`` block. The transforms of sciers do not use it."""
    old = get_workers()
    _config.workers = _workers(_operator.index(workers))
    try:
        yield
    finally:
        _config.workers = old


# Arguments.


def _start(x, norm, workers, plan=None):
    """``x`` as an array of floats or complex numbers, and the name of the norm."""
    if plan is not None:
        raise NotImplementedError("Passing a precomputed plan is not yet supported by scipy.fft functions")
    x = _nm.asarray(x)
    if x.dtype == _nm.float16:
        x = x.astype(_nm.float32)
    elif x.dtype.kind not in "fc":
        x = x.astype(_nm.float64)
    if norm is None:
        norm = "backward"
    elif norm not in ("backward", "ortho", "forward"):
        raise ValueError(f'Invalid norm value {norm!r}, should be "backward", "ortho" or "forward"')
    _workers(workers)
    return x, norm


def _real(x):
    if x.dtype.kind == "c":
        raise TypeError("x must be a real sequence")


def _points(x, n, axis):
    """The length of a transform along ``axis``."""
    points = x.shape[axis] if n is None else n
    if points < 1:
        raise ValueError(f"invalid number of data points ({points}) specified")
    return points


def _integers(x, name):
    try:
        return [_operator.index(x)]
    except TypeError:
        pass
    try:
        return [_operator.index(a) for a in x]
    except TypeError as e:
        raise ValueError(f"{name} must be a scalar or iterable of integers") from e


def _shape_and_axes(x, s, axes):
    """The lengths of an n-dimensional transform, and its axes."""
    no_axes = axes is None
    if not no_axes:
        axes = [a + x.ndim if a < 0 else a for a in _integers(axes, "axes")]
        if any(not 0 <= a < x.ndim for a in axes):
            raise ValueError("axes exceeds dimensionality of input")
        if len(set(axes)) != len(axes):
            raise ValueError("all axes must be unique")
    if s is not None:
        s = _integers(s, "shape")
        if axes and len(axes) != len(s):
            raise ValueError("when given, axes and shape arguments have to be of the same length")
        if no_axes:
            if len(s) > x.ndim:
                raise ValueError("shape requires more axes than are present")
            axes = range(x.ndim - len(s), x.ndim)
        s = [x.shape[a] if n == -1 else n for n, a in zip(s, axes, strict=False)]
    elif no_axes:
        s, axes = list(x.shape), range(x.ndim)
    else:
        s = [x.shape[a] for a in axes]
    if any(n < 1 for n in s):
        raise ValueError(f"invalid number of data points ({s}) specified")
    return s, list(axes)


def _some(axes):
    if not axes:
        raise ValueError("at least 1 axis must be transformed")


# Fourier transforms.


def fft(x, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """The discrete Fourier transform along ``axis``, of ``x`` cut or padded with zeros to ``n``."""
    x, norm = _start(x, norm, workers, plan)
    _points(x, n, axis)
    return _nm.fft.fft(x, n, axis, norm)


def ifft(x, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """The inverse of :func:`fft`."""
    x, norm = _start(x, norm, workers, plan)
    _points(x, n, axis)
    return _nm.fft.ifft(x, n, axis, norm)


def rfft(x, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """The first ``n // 2 + 1`` terms of the transform of real numbers."""
    x, norm = _start(x, norm, workers, plan)
    _real(x)
    _points(x, n, axis)
    return _nm.fft.rfft(x, n, axis, norm)


def ihfft(x, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """The inverse of :func:`hfft`."""
    x, norm = _start(x, norm, workers, plan)
    _real(x)
    _points(x, n, axis)
    return _nm.fft.ihfft(x, n, axis, norm)


def _to_real(f, x, n, axis, norm, workers, plan):
    x, norm = _start(x, norm, workers, plan)
    if n is None:
        n = (x.shape[axis] - 1) * 2
    if n < 1:
        raise ValueError(f"Invalid number of data points ({n}) specified")
    return f(x, n, axis, norm)


def irfft(x, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """The inverse of :func:`rfft`: ``n`` real numbers, by default twice the length of ``x`` less 2."""
    return _to_real(_nm.fft.irfft, x, n, axis, norm, workers, plan)


def hfft(x, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """The transform of a sequence with Hermitian symmetry, given by its first half, which is real."""
    return _to_real(_nm.fft.hfft, x, n, axis, norm, workers, plan)


def fftn(x, s=None, axes=None, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """:func:`fft` over ``axes``, by default all of them, each of the length in ``s``."""
    x, norm = _start(x, norm, workers, plan)
    s, axes = _shape_and_axes(x, s, axes)
    return _nm.fft.fftn(x, s, axes, norm) if axes else x


def ifftn(x, s=None, axes=None, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """The inverse of :func:`fftn`."""
    x, norm = _start(x, norm, workers, plan)
    s, axes = _shape_and_axes(x, s, axes)
    return _nm.fft.ifftn(x, s, axes, norm) if axes else x


def rfftn(x, s=None, axes=None, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """:func:`rfft` along the last of ``axes`` and :func:`fft` along the others."""
    x, norm = _start(x, norm, workers, plan)
    _real(x)
    s, axes = _shape_and_axes(x, s, axes)
    _some(axes)
    return _nm.fft.rfftn(x, s, axes, norm)


def ihfftn(x, s=None, axes=None, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """The inverse of :func:`hfftn`."""
    x, norm = _start(x, norm, workers, plan)
    _real(x)
    s, axes = _shape_and_axes(x, s, axes)
    _some(axes)
    return _fft.ihfftn(x, s, axes, norm)


def _to_real_n(f, x, s, axes, norm, workers, plan):
    x, norm = _start(x, norm, workers, plan)
    default = s is None
    s, axes = _shape_and_axes(x, s, axes)
    _some(axes)
    if default:
        s[-1] = max(2 * (x.shape[axes[-1]] - 1), 1)
    return f(x, s, axes, norm)


def irfftn(x, s=None, axes=None, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """The inverse of :func:`rfftn`."""
    return _to_real_n(_nm.fft.irfftn, x, s, axes, norm, workers, plan)


def hfftn(x, s=None, axes=None, norm=None, overwrite_x=False, workers=None, *, plan=None):
    """:func:`hfft` over several axes."""
    return _to_real_n(_fft.hfftn, x, s, axes, norm, workers, plan)


def fft2(x, s=None, axes=(-2, -1), norm=None, overwrite_x=False, workers=None, *, plan=None):
    """:func:`fftn` over two axes."""
    return fftn(x, s, axes, norm, overwrite_x, workers, plan=plan)


def ifft2(x, s=None, axes=(-2, -1), norm=None, overwrite_x=False, workers=None, *, plan=None):
    """:func:`ifftn` over two axes."""
    return ifftn(x, s, axes, norm, overwrite_x, workers, plan=plan)


def rfft2(x, s=None, axes=(-2, -1), norm=None, overwrite_x=False, workers=None, *, plan=None):
    """:func:`rfftn` over two axes."""
    return rfftn(x, s, axes, norm, overwrite_x, workers, plan=plan)


def irfft2(x, s=None, axes=(-2, -1), norm=None, overwrite_x=False, workers=None, *, plan=None):
    """:func:`irfftn` over two axes."""
    return irfftn(x, s, axes, norm, overwrite_x, workers, plan=plan)


def hfft2(x, s=None, axes=(-2, -1), norm=None, overwrite_x=False, workers=None, *, plan=None):
    """:func:`hfftn` over two axes."""
    return hfftn(x, s, axes, norm, overwrite_x, workers, plan=plan)


def ihfft2(x, s=None, axes=(-2, -1), norm=None, overwrite_x=False, workers=None, *, plan=None):
    """:func:`ihfftn` over two axes."""
    return ihfftn(x, s, axes, norm, overwrite_x, workers, plan=plan)


# Cosine and sine transforms.


def _r2r(sine, inverse, x, type, s, axes, norm, workers, orthogonalize):
    if type not in (1, 2, 3, 4):
        raise ValueError(f"invalid {'DST' if sine else 'DCT'} type")
    if type == 1 and not sine and min(s) < 2:
        raise ValueError("DCT-I needs at least 2 points along each transformed axis")
    if orthogonalize is not None:
        orthogonalize = bool(orthogonalize)
    return _fft.r2r(x, sine, inverse, type, s, axes, norm, orthogonalize)


def _r2r_1d(sine, inverse, x, type, n, axis, norm, workers, orthogonalize):
    x, norm = _start(x, norm, workers)
    return _r2r(sine, inverse, x, type, [_points(x, n, axis)], [axis], norm, workers, orthogonalize)


def _r2r_nd(sine, inverse, x, type, s, axes, norm, workers, orthogonalize):
    x, norm = _start(x, norm, workers)
    s, axes = _shape_and_axes(x, s, axes)
    return _r2r(sine, inverse, x, type, s, axes, norm, workers, orthogonalize) if axes else x


def dct(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, orthogonalize=None):
    """The discrete cosine transform of type 1, 2, 3 or 4 along ``axis``, of ``x`` cut or padded with zeros to ``n``.

    ``orthogonalize`` makes the matrix of the transform orthogonal, up to its scale; by default with
    ``norm="ortho"`` only.
    """
    return _r2r_1d(False, False, x, type, n, axis, norm, workers, orthogonalize)


def idct(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, orthogonalize=None):
    """The inverse of :func:`dct`."""
    return _r2r_1d(False, True, x, type, n, axis, norm, workers, orthogonalize)


def dst(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, orthogonalize=None):
    """The discrete sine transform, with the arguments of :func:`dct`."""
    return _r2r_1d(True, False, x, type, n, axis, norm, workers, orthogonalize)


def idst(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, orthogonalize=None):
    """The inverse of :func:`dst`."""
    return _r2r_1d(True, True, x, type, n, axis, norm, workers, orthogonalize)


def dctn(x, type=2, s=None, axes=None, norm=None, overwrite_x=False, workers=None, *, orthogonalize=None):
    """:func:`dct` over ``axes``, by default all of them, each of the length in ``s``."""
    return _r2r_nd(False, False, x, type, s, axes, norm, workers, orthogonalize)


def idctn(x, type=2, s=None, axes=None, norm=None, overwrite_x=False, workers=None, orthogonalize=None):
    """The inverse of :func:`dctn`."""
    return _r2r_nd(False, True, x, type, s, axes, norm, workers, orthogonalize)


def dstn(x, type=2, s=None, axes=None, norm=None, overwrite_x=False, workers=None, orthogonalize=None):
    """:func:`dst` over ``axes``, by default all of them, each of the length in ``s``."""
    return _r2r_nd(True, False, x, type, s, axes, norm, workers, orthogonalize)


def idstn(x, type=2, s=None, axes=None, norm=None, overwrite_x=False, workers=None, orthogonalize=None):
    """The inverse of :func:`dstn`."""
    return _r2r_nd(True, True, x, type, s, axes, norm, workers, orthogonalize)


# The fast Hankel transform.


def _hankel(a, dln, mu, offset, bias, inverse):
    a = _nm.asarray(a)
    if _fft.fht_is_singular(mu, bias, inverse):
        which = "inverse transform" if inverse else "transform"
        _warnings.warn(f"singular {which}; consider changing the bias", stacklevel=3)
    return _fft.fht(a, dln, mu, offset, bias, inverse)


def fht(a, dln, mu, offset=0.0, bias=0.0):
    """The fast Hankel transform of order ``mu`` along the last axis of ``a``.

    ``a`` is periodic and spaced by ``dln`` in the logarithm. ``offset`` shifts the logarithm of the output's
    spacing, and ``bias`` is the exponent of a power law that is taken out before and put back after.
    """
    return _hankel(a, dln, mu, offset, bias, False)


def ifht(A, dln, mu, offset=0.0, bias=0.0):
    """The inverse of :func:`fht`."""
    return _hankel(A, dln, mu, offset, bias, True)


def fhtoffset(dln, mu, initial=0.0, bias=0.0):
    """The offset near ``initial`` with which :func:`fht` rings least."""
    return _fft.fhtoffset(dln, mu, initial, bias)


# Frequencies and lengths.


def _frequencies(f, n, d, xp, device):
    if device not in (None, "cpu"):
        raise ValueError(f"unsupported device: {device!r}")
    r = f(n, d)
    return r if xp is None else xp.asarray(r)


def fftfreq(n, d=1.0, *, xp=None, device=None):
    """The frequencies of the terms of :func:`fft` of ``n`` numbers spaced by ``d``, as an array of ``xp``."""
    return _frequencies(_nm.fft.fftfreq, n, d, xp, device)


def rfftfreq(n, d=1.0, *, xp=None, device=None):
    """The frequencies of the terms of :func:`rfft`."""
    return _frequencies(_nm.fft.rfftfreq, n, d, xp, device)


def fftshift(x, axes=None):
    """Moves the zero frequency to the middle of ``axes``."""
    return _nm.fft.fftshift(x, axes)


def ifftshift(x, axes=None):
    """The inverse of :func:`fftshift`."""
    return _nm.fft.ifftshift(x, axes)


# As in SciPy, which remembers the last ones.
_next_fast_len = _functools.lru_cache(_fft.next_fast_len)
_prev_fast_len = _functools.lru_cache(_fft.prev_fast_len)


def _target(target):
    target = _operator.index(target)
    if target < 0:
        raise ValueError("Target length must be positive")
    if target - 1 > (2 * _sys.maxsize + 1) // 11:
        raise ValueError(f"Target length is too large to perform an FFT: {target}")
    return target


def next_fast_len(target, real=False):
    """The smallest length from ``target`` on with no prime factor above 11, or above 5 if ``real``."""
    return _next_fast_len(_target(target), bool(real))


def prev_fast_len(target, real=False):
    """The largest length up to ``target`` with no prime factor above 11, or above 5 if ``real``."""
    return _prev_fast_len(_target(target), bool(real))


# Backends. There is one, which SciPy calls "scipy": the functions here.


def _built_in(backend):
    if isinstance(backend, str):
        if backend != "scipy":
            raise ValueError(f"Unknown backend {backend}")
    elif getattr(backend, "__ua_domain__", None) != "numpy.scipy.fft":
        raise ValueError('Backend does not implement "numpy.scipy.fft"')
    else:
        raise NotImplementedError("sciers.fft has no backends but its own")


def set_backend(backend, coerce=False, only=False):
    """A ``with`` block for the backend ``"scipy"``, the only one there is."""
    _built_in(backend)
    return _contextlib.nullcontext()


def set_global_backend(backend, coerce=False, only=False, try_last=False):
    """Accepts ``"scipy"``, the only backend there is."""
    _built_in(backend)


def register_backend(backend):
    """Accepts ``"scipy"``, the only backend there is."""
    _built_in(backend)


def skip_backend(backend):
    """Raises: without the only backend there would be none."""
    _built_in(backend)
    raise NotImplementedError("sciers.fft has no backends but its own, which cannot be skipped")
