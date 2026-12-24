"""The basic tools of ``sciers.signal``: windows, convolution, filtering by neighbourhoods and resampling."""

import math as _math
import numbers as _numbers
import operator as _operator
import timeit as _timeit
import warnings as _warnings

import numers as _nm

from .._sciers import _signal
from ..fft import _shape_and_axes
from .windows import get_window

__all__ = ["choose_conv_method", "convolve", "convolve2d", "correlate", "correlate2d", "correlation_lags",
           "deconvolve", "detrend", "envelope", "fftconvolve", "get_window", "hilbert", "hilbert2", "medfilt",
           "medfilt2d", "oaconvolve", "order_filter", "resample", "resample_poly", "upfirdn", "wiener"]

_MODES = ("full", "same", "valid")
_BOUNDARIES = {"fill": "fill", "pad": "fill", "wrap": "wrap", "circular": "wrap", "symm": "symm",
               "symmetric": "symm", "reflect": "reflect"}
_EXTENSIONS = ["constant", "wrap", "edge", "smooth", "symmetric", "reflect", "antisymmetric", "antireflect", "line"]
_BACKGROUNDS = ["mean", "median", "minimum", "maximum"]


def _check_mode(mode):
    if mode not in _MODES:
        raise ValueError("Acceptable mode flags are 'valid', 'same', or 'full'.")


# Convolution and correlation.


def choose_conv_method(in1, in2, mode="full", measure=False):
    """``"direct"`` or ``"fft"``, whichever is expected to be faster. With ``measure``, both are timed, and the times
    returned too.
    """
    in1, in2 = _nm.asarray(in1), _nm.asarray(in2)
    if measure:
        times = {m: min(_timeit.repeat(lambda m=m: convolve(in1, in2, mode=mode, method=m), number=1, repeat=3))
                 for m in ("fft", "direct")}
        return min(times, key=times.get), times
    if mode not in _MODES:
        raise ValueError(f"Acceptable mode flags are 'valid', 'same', or 'full', not mode={mode}")
    return _signal.choose_conv_method(in1, in2, mode)


def _sum(function, in1, in2, mode, method):
    """``function``, which is ``convolve`` or ``correlate`` of the core."""
    if method == "auto":
        method = choose_conv_method(in1, in2, mode)
    if method not in ("direct", "fft"):
        raise ValueError("Acceptable method flags are 'auto', 'direct', or 'fft'.")
    if mode not in _MODES:
        raise ValueError("acceptable mode flags are 'valid', 'same', or 'full'")
    out = function(in1, in2, mode, method)
    if method == "fft" and out.size and not _nm.isfinite(out.reshape(-1)[0]):
        _warnings.warn("Use of fft convolution on input with NAN or inf results in NAN or inf output. Consider "
                       "using method='direct' instead.", category=RuntimeWarning, stacklevel=3)
    return out[()] if out.ndim == 0 else out


def convolve(in1, in2, mode="full", method="auto"):
    """The convolution of two arrays of the same number of dimensions, by sums or by Fourier transforms."""
    in1, in2 = _nm.asarray(in1), _nm.asarray(in2)
    if in1.ndim != in2.ndim:
        raise ValueError("volume and kernel should have the same dimensionality")
    return _sum(_signal.convolve, in1, in2, mode, method)


def correlate(in1, in2, mode="full", method="auto"):
    """The cross-correlation of two arrays of the same number of dimensions."""
    in1, in2 = _nm.asarray(in1), _nm.asarray(in2)
    if in1.ndim != in2.ndim:
        raise ValueError("in1 and in2 should have the same dimensionality")
    if in1.ndim:
        _check_mode(mode)
    return _sum(_signal.correlate, in1, in2, mode, method)


def correlation_lags(in1_len, in2_len, mode="full"):
    """The lag of every element of :func:`correlate` of one-dimensional arrays of these lengths."""
    if mode == "full":
        return _nm.arange(-in2_len + 1, in1_len)
    if mode == "same":
        lags = _nm.arange(-in2_len + 1, in1_len)
        mid, bound = lags.size // 2, in1_len // 2
        return lags[mid - bound:mid + bound + in1_len % 2]
    if mode == "valid":
        bound = in1_len - in2_len
        return _nm.arange(bound + 1) if bound >= 0 else _nm.arange(bound, 1)
    raise ValueError(f"Mode {mode} is invalid")


def _by_transforms(in1, in2, mode, axes, overlap_add):
    in1, in2 = _nm.asarray(in1), _nm.asarray(in2)
    if in1.ndim == in2.ndim == 0:
        return (in1 * in2)[()]
    if in1.ndim != in2.ndim:
        raise ValueError("in1 and in2 should have the same dimensionality")
    if in1.size == 0 or in2.size == 0:
        return _nm.zeros(0)
    if axes is not None:
        _, axes = _shape_and_axes(in1, None, axes)
        if not axes:
            raise ValueError("when provided, axes cannot be empty")
    if mode not in _MODES:
        raise ValueError("acceptable mode flags are 'valid', 'same', or 'full'")
    return _signal.fftconvolve(in1, in2, mode, axes, overlap_add)


def fftconvolve(in1, in2, mode="full", axes=None):
    """The convolution of two arrays over ``axes``, by Fourier transforms."""
    return _by_transforms(in1, in2, mode, axes, False)


def oaconvolve(in1, in2, mode="full", axes=None):
    """As :func:`fftconvolve`, by the overlap-add method, faster when one array is much longer than the other."""
    return _by_transforms(in1, in2, mode, axes, True)


def _sum2d(name, in1, in2, mode, boundary, fillvalue):
    in1, in2 = _nm.asarray(in1), _nm.asarray(in2)
    if not in1.ndim == in2.ndim == 2:
        raise ValueError(f"{name} inputs must both be 2-D arrays")
    _check_mode(mode)
    if boundary not in _BOUNDARIES:
        raise ValueError("Acceptable boundary flags are 'fill', 'circular' (or 'wrap'), and 'symmetric' (or 'symm').")
    boundary = _BOUNDARIES[boundary]
    if boundary == "reflect":
        raise ValueError("Incorrect boundary value.")
    fill = _nm.zeros(1)
    if boundary == "fill":
        fill = _nm.asarray(fillvalue)
        if fill.size == 0:
            raise ValueError("`fillvalue` cannot be an empty array.")
        if fill.size != 1:
            raise ValueError("`fillvalue` must be scalar or an array with one element.")
        dtype = _nm.result_type(in1, in2)
        if fill.dtype.kind == "c" and dtype.kind != "c":
            raise ValueError("could not cast `fillvalue` directly to the output type (it was first converted to "
                             "complex).")
        fill = fill.reshape(1).astype(dtype)
    return _signal.convolve2d(in1, in2, mode, boundary, fill, name == "correlate2d")


def convolve2d(in1, in2, mode="full", boundary="fill", fillvalue=0):
    """The convolution of two-dimensional arrays, with a choice of what lies beyond the edges of the first."""
    return _sum2d("convolve2d", in1, in2, mode, boundary, fillvalue)


def correlate2d(in1, in2, mode="full", boundary="fill", fillvalue=0):
    """The cross-correlation of two-dimensional arrays, with a choice of what lies beyond the edges of the first."""
    return _sum2d("correlate2d", in1, in2, mode, boundary, fillvalue)


def deconvolve(signal, divisor):
    """The quotient and the remainder of ``signal`` by ``divisor``, as polynomials."""
    num, den = _nm.asarray(signal), _nm.asarray(divisor)
    num, den = num.reshape(1) if num.ndim == 0 else num, den.reshape(1) if den.ndim == 0 else den
    if not (num.ndim == 1 and num.size > 0):
        raise ValueError(f"Parameter signal must be non-empty 1d array, but its shape is {num.shape}!")
    if not (den.ndim == 1 and den.size > 0):
        raise ValueError(f"Parameter divisor must be non-empty 1d array, but its shape is {den.shape}!")
    if den.size > num.size:
        return [], num
    return _signal.deconvolve(num, den)


# Filters of neighbourhoods.


def _ranked(x, name):
    x = _nm.asarray(x)
    if not (x.dtype.kind in "iu" or x.dtype in (_nm.float32, _nm.float64)):
        raise ValueError(f"dtype={x.dtype} is not supported by {name}")
    return x


def _sizes(size, ndim):
    """A window size for every dimension."""
    if size is None:
        return [3] * ndim
    size = _nm.asarray(size)
    return [_operator.index(size[()])] * ndim if size.ndim == 0 else [_operator.index(n) for n in size]


def _odd(sizes):
    if any(n < 1 or n % 2 != 1 for n in sizes):
        raise ValueError("Each element of kernel_size should be odd.")


def order_filter(a, domain, rank):
    """Every element of ``a`` replaced by the element of ``rank`` among those of ``a`` where ``domain``, centred on it,
    is not zero.
    """
    domain = _nm.asarray(domain)
    if any(n % 2 != 1 for n in domain.shape):
        raise ValueError("Each dimension of domain argument should have an odd number of elements.")
    return _signal.order_filter(_ranked(a, "order_filter"), domain, _operator.index(rank))


def medfilt(volume, kernel_size=None):
    """The median filter, with zeros beyond the edges."""
    volume = _nm.asarray(volume)
    if volume.ndim == 0:
        volume = volume.reshape(1)
    volume = _ranked(volume, "medfilt")
    sizes = _sizes(kernel_size, volume.ndim)
    _odd(sizes)
    if any(k > n for k, n in zip(sizes, volume.shape, strict=False)):
        _warnings.warn("kernel_size exceeds volume extent: the volume will be zero-padded.", stacklevel=2)
    return _signal.medfilt(volume, sizes)


def medfilt2d(input, kernel_size=3):
    """The median filter of a two-dimensional array, with zeros beyond the edges."""
    image = _nm.asarray(input)
    if image.dtype not in (_nm.uint8, _nm.float32, _nm.float64):
        return medfilt(image, kernel_size)
    sizes = _sizes(kernel_size, 2)
    _odd(sizes)
    if image.ndim != 2 or len(sizes) != 2:
        raise ValueError("medfilt2d takes a 2-D array and a size of two numbers")
    return _signal.medfilt(image, sizes)


def wiener(im, mysize=None, noise=None):
    """The filter of Wiener, with the mean and the variance of the neighbourhood of every element."""
    im = _nm.asarray(im)
    sizes = _sizes(mysize, im.ndim)
    return _signal.wiener(im, sizes, None if noise is None else _nm.asarray(noise))


# Resampling.


def upfirdn(h, x, up=1, down=1, axis=-1, mode="constant", cval=0):
    """Upsamples by ``up``, applies the FIR filter ``h`` and downsamples by ``down``, along ``axis``."""
    h, x = _nm.asarray(h), _nm.asarray(x)
    if h.ndim != 1 or h.size == 0:
        raise ValueError("h must be 1-D with non-zero length")
    up, down = int(up), int(down)
    if up < 1 or down < 1:
        raise ValueError("Both up and down must be >= 1")
    mode = mode.lower()
    if mode not in _EXTENSIONS:
        raise ValueError(f"Unknown mode: {mode}")
    cval = complex(cval)
    return _signal.upfirdn(h, x, up, down, axis, mode, (cval.real, cval.imag))


def resample_poly(x, up, down, axis=0, window=("kaiser", 5.0), padtype="constant", cval=None):
    """``x`` at ``up / down`` times its rate along ``axis``, by polyphase filtering with a low-pass filter."""
    x = _nm.asarray(x)
    if up != int(up):
        raise ValueError("up must be an integer")
    if down != int(down):
        raise ValueError("down must be an integer")
    up, down = int(up), int(down)
    if up < 1 or down < 1:
        raise ValueError("up and down must be >= 1")
    if cval is not None and padtype != "constant":
        raise ValueError("cval has no effect when padtype is ", padtype)
    g = _math.gcd(up, down)
    up, down = up // g, down // g
    if up == down == 1:
        return x.copy()
    if isinstance(window, list) or hasattr(window, "shape"):
        h = _nm.asarray(window)
        if h.ndim > 1:
            raise ValueError("window must be 1-D")
    else:
        rate = max(up, down)
        h = _signal.low_pass(get_window(window, 20 * rate + 1, fftbins=False), 1.0 / rate)
        if x.dtype.kind in "fc":
            h = h.astype(x.dtype)
    if padtype not in _BACKGROUNDS + _EXTENSIONS:
        raise ValueError("padtype must be one of: maximum, mean, median, minimum, " + ", ".join(_EXTENSIONS))
    cval = complex(0 if cval is None else cval)
    return _signal.resample_poly(x, up, down, axis, h, padtype, (cval.real, cval.imag))


def resample(x, num, t=None, axis=0, window=None, domain="time"):
    """``num`` samples of the periodic signal ``x`` along ``axis``, by way of its Fourier transform. With the times
    ``t`` of the samples, also those of the results.
    """
    if domain not in ("time", "freq"):
        raise ValueError(f"Parameter {domain=} not in ('time', 'freq')!")
    x = _nm.asarray(x)
    if x.ndim == 1:
        axis = 0
    n = x.shape[axis]
    num = _operator.index(num)
    if window is None:
        w = None
    elif callable(window):
        w = _nm.asarray(window(_nm.fft.fftfreq(n)))
    elif hasattr(window, "shape"):
        if window.shape != (n,):
            raise ValueError(f"{window.shape=} != ({n},), i.e., window length is not equal to number of frequency "
                             "bins!")
        w = _nm.asarray(window)
    else:
        w = _nm.fft.fftshift(get_window(window, n))
    out = _signal.resample(x, num, axis, w, domain == "freq")
    if t is None:
        return out
    return out, t[0] + (t[1] - t[0]) * (n / num) * _nm.arange(num)


# Trends and the analytic signal.


def detrend(data, axis=-1, type="linear", bp=0, overwrite_data=False):
    """``data`` without its mean, or without its line of least squares between the breakpoints ``bp``, along
    ``axis``. ``data`` is not written to.
    """
    if type not in ("linear", "l", "constant", "c"):
        raise ValueError("Trend type must be 'linear' or 'constant'.")
    data = _nm.asarray(data)
    if type in ("constant", "c"):
        return _signal.detrend(data, axis, False, [])
    breaks = [_operator.index(b) for b in _nm.asarray(bp).reshape(-1)]
    if any(not 0 <= b <= data.shape[axis] for b in breaks):
        raise ValueError("Breakpoints must be less than length of data along given axis.")
    return _signal.detrend(data, axis, True, breaks)


def hilbert(x, N=None, axis=-1):
    """The analytic signal of ``x`` along ``axis``; its imaginary part is the Hilbert transform."""
    x = _nm.asarray(x)
    if x.dtype.kind == "c":
        raise ValueError("x must be real.")
    if N is None:
        N = x.shape[axis]
    if N <= 0:
        raise ValueError("N must be positive.")
    return _signal.hilbert(x, N, axis)


def hilbert2(x, N=None, axes=(-2, -1)):
    """The analytic signal of ``x`` over two axes, with its spectrum in one orthant."""
    x = _nm.asarray(x)
    if x.dtype.kind == "c":
        raise ValueError("x must be real.")
    if len(axes) != 2:
        raise ValueError("axes must be a tuple of length 2")
    if axes[0] == axes[1]:
        raise ValueError("axes must contain 2 distinct axes")
    if isinstance(N, _numbers.Integral):
        if N <= 0:
            raise ValueError("N must be positive.")
        N = (N, N)
    elif N is not None and (len(N) != 2 or any(n <= 0 for n in N)):
        raise ValueError("When given as a tuple, N must hold exactly two positive integers")
    return _signal.hilbert2(x, None if N is None else tuple(N), tuple(axes))


def envelope(z, bp_in=(1, None), *, n_out=None, squared=False, residual="lowpass", axis=-1):
    """The envelope of the part of ``z`` within the band ``bp_in`` of frequency bins along ``axis``, and, unless
    ``residual`` is None, what lies beyond the band.
    """
    z = _nm.asarray(z)
    if not -z.ndim <= axis < z.ndim:
        raise ValueError(f"Invalid parameter {axis=} for {z.shape=}!")
    n = z.shape[axis]
    if not n > 0:
        raise ValueError(f"z.shape[axis] not > 0 for {z.shape=}, {axis=}!")
    if len(bp_in) != 2 or not all(isinstance(b, int) or b is None for b in bp_in):
        raise ValueError(f"{bp_in=} isn't a 2-tuple of type (int | None, int | None)!")
    if not (n_out is None or isinstance(n_out, int) and n_out > 0):
        raise ValueError(f"{n_out=} is not a positive integer or None!")
    if residual not in ("lowpass", "all", None):
        raise ValueError(f"{residual=} not in ['lowpass', 'all', None]!")
    low, high = -(n // 2) if bp_in[0] is None else bp_in[0], (n + 1) // 2 if bp_in[1] is None else bp_in[1]
    if not -n // 2 <= low < high <= (n + 1) // 2:
        raise ValueError("`-n//2 <= bp_in[0] < bp_in[1] <= (n+1)//2` does not hold "
                         f"for n={z.shape[axis]=} and {bp_in=}!")
    envelope, rest = _signal.envelope(z, low, high, n_out, bool(squared), residual, axis)
    return envelope if rest is None else _nm.stack((envelope, rest), axis=0)
