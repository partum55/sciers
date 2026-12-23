"""Spectra, peaks and waveforms of ``sciers.signal``."""

import cmath as _cmath
import math as _math
import numbers as _numbers
import operator as _operator
import sys as _sys
import warnings as _warnings

import numers as _nm

from .._sciers import _signal

__all__ = ["CZT", "ZoomFFT", "argrelextrema", "argrelmax", "argrelmin", "chirp", "czt", "czt_points", "find_peaks",
           "find_peaks_cwt", "gausspulse", "lombscargle", "max_len_seq", "peak_prominences", "peak_widths", "sawtooth",
           "square", "sweep_poly", "unit_impulse", "vectorstrength", "zoom_fft"]


# Peaks.


class PeakPropertyWarning(RuntimeWarning):
    """A property of a peak has an unexpected value."""


def _warn(zero_prominence=False, zero_width=False):
    for zero, what in ((zero_prominence, "prominence"), (zero_width, "width")):
        if zero:
            _warnings.warn(f"some peaks have a {what} of 0", PeakPropertyWarning, stacklevel=3)


def _samples(x):
    x = _nm.asarray(x)
    if x.ndim != 1:
        raise ValueError("`x` must be a 1-D array")
    return x.astype(_nm.float64)


def _peaks(peaks, size):
    peaks = _nm.asarray(peaks)
    if peaks.size == 0:
        peaks = _nm.zeros(peaks.shape, _nm.int64)
    if peaks.dtype.kind not in "biu" or peaks.dtype == _nm.uint64:
        raise TypeError("cannot safely cast `peaks` to dtype('intp')")
    if peaks.ndim != 1:
        raise ValueError("`peaks` must be a 1-D array")
    peaks = peaks.tolist()
    for peak in peaks:
        if not 0 <= peak < size:
            raise ValueError(f"peak {int(peak)} is not a valid index for `x`")
    return [int(peak) for peak in peaks]


def _wlen(wlen):
    if wlen is None:
        return None
    if not 1 < wlen:
        raise ValueError(f"`wlen` must be larger than 1, was {wlen}")
    if isinstance(wlen, float):
        wlen = _sys.maxsize if wlen == _math.inf else _math.ceil(wlen)
    return min(int(wlen), _sys.maxsize)


def peak_prominences(x, peaks, wlen=None):
    """The prominences of the peaks of ``x``, and their left and right bases."""
    x = _samples(x)
    out = _signal.peak_prominences(x, _peaks(peaks, x.size), _wlen(wlen))
    _warn(zero_prominence=0 in out[0].tolist())
    return out


def peak_widths(x, peaks, rel_height=0.5, prominence_data=None, wlen=None):
    """The widths of the peaks of ``x`` at ``rel_height`` of their prominences, the heights at which they are taken,
    and where on the left and right the signal crosses these.
    """
    x = _samples(x)
    peaks = _peaks(peaks, x.size)
    if prominence_data is None:
        prominence_data = peak_prominences(x, peaks, wlen)
    prominences, left, right = prominence_data
    if prominences is None or left is None or right is None:
        raise TypeError("prominence_data must not be None")
    data = [_nm.asarray(v).tolist() for v in (prominences, left, right)]
    if any(i < 0 for side in data[1:] for i in side):
        raise ValueError("prominence data is invalid for peak: a base is negative")
    out = _signal.peak_widths(x, peaks, float(rel_height), tuple(data), None)
    _warn(zero_width=0 in out[0].tolist())
    return out


def find_peaks(x, height=None, threshold=None, distance=None, prominence=None, width=None, wlen=None, rel_height=0.5,
               plateau_size=None):
    """The local maxima of the 1-D ``x`` that meet the conditions, and a dict of their properties."""
    x = _samples(x)
    if distance is not None and distance < 1:
        raise ValueError("`distance` must be greater or equal to 1")

    def bounds(interval):
        if interval is None:
            return None
        try:
            low, high = interval
        except (TypeError, ValueError):
            low, high = interval, None
        for bound, side in ((low, "lower"), (high, "upper")):
            if getattr(bound, "ndim", 0) and bound.size != x.size:
                raise ValueError(f"array size of {side} interval border must match x")
        return low, high

    wlen = _wlen(wlen) if prominence is not None or width is not None else None
    peaks, properties, zero_prominence, zero_width = _signal.find_peaks(
        x, bounds(height), bounds(threshold), None if distance is None else float(distance), bounds(prominence),
        bounds(width), wlen, float(rel_height), bounds(plateau_size))
    _warn(zero_prominence, zero_width)
    return peaks, properties


def argrelextrema(data, comparator, axis=0, order=1, mode="clip"):
    """The positions of the elements of ``data`` for which ``comparator`` holds against all ``order`` neighbours on
    both sides along ``axis``.
    """
    if int(order) != order or order < 1:
        raise ValueError("Order must be an int >= 1")
    data = _nm.asarray(data)
    data.shape[axis]  # an IndexError for an axis that is not there, as in SciPy
    if mode == "raise":
        raise IndexError("index out of bounds")
    if mode not in ("clip", "wrap"):
        raise ValueError(f"clipmode must be one of 'clip', 'raise', or 'wrap' (got {mode!r})")
    order = min(int(order), _sys.maxsize)
    return tuple(_signal.argrelextrema(data, comparator, _operator.index(axis), order, mode == "wrap"))


def argrelmin(data, axis=0, order=1, mode="clip"):
    """The strict relative minima of ``data``."""
    return argrelextrema(data, _nm.less, axis, order, mode)


def argrelmax(data, axis=0, order=1, mode="clip"):
    """The strict relative maxima of ``data``."""
    return argrelextrema(data, _nm.greater, axis, order, mode)


def find_peaks_cwt(vector, widths, wavelet=None, max_distances=None, gap_thresh=None, min_length=None, min_snr=1,
                   noise_perc=10, window_size=None):
    """The peaks of the 1-D ``vector`` that show through a continuous wavelet transform at enough of the widths."""
    vector = _nm.asarray(vector)
    if vector.dtype.kind == "c":
        raise NotImplementedError("find_peaks_cwt of complex data is not supported")
    widths = _nm.asarray(widths).astype(_nm.float64).reshape(-1).tolist()
    if wavelet is not None and _nm.asarray(wavelet(1, widths[0])).dtype.kind == "c":
        raise NotImplementedError("find_peaks_cwt with a complex wavelet is not supported")
    if max_distances is not None:
        max_distances = _nm.asarray(max_distances).astype(_nm.float64).tolist()

    def number(x):
        return None if x is None else float(x)

    return _signal.find_peaks_cwt(vector.astype(_nm.float64), widths, wavelet, max_distances, number(gap_thresh),
                                  number(min_length), float(min_snr), float(noise_perc), number(window_size))


# Waveforms.


def _scalar(x):
    """A scalar for an array of no dimensions, as NumPy's functions give."""
    return x[()] if x.ndim == 0 else x


_METHODS = {"linear": ("linear", "lin", "li"), "quadratic": ("quadratic", "quad", "q"),
            "logarithmic": ("logarithmic", "log", "lo"), "hyperbolic": ("hyperbolic", "hyp")}


def chirp(t, f0, t1, f1, method="linear", phi=0, vertex_zero=True, *, complex=False):
    """A cosine, or with ``complex`` a complex exponential, whose frequency sweeps from ``f0`` at time 0 to ``f1`` at
    time ``t1``, at the times ``t``. ``phi`` is in degrees.
    """
    kind = next((name for name, spellings in _METHODS.items() if method in spellings), None)
    if kind is None:
        raise ValueError("method must be 'linear', 'quadratic', 'logarithmic', or 'hyperbolic', but a value of "
                         f"{method!r} was given.")
    return _scalar(_signal.chirp(t, float(f0), float(t1), float(f1), kind, bool(vertex_zero), float(phi),
                                 bool(complex)))


def _shape_parameter(t, p):
    t = _nm.asarray(t)
    # A Python number takes the precision of `t`.
    if type(p) in (int, float):
        p = _nm.asarray(p, t.dtype if t.dtype.kind == "f" else _nm.float64)
    return t, p


def sawtooth(t, width=1.0):
    """A sawtooth, or with ``width`` below 1 a triangle wave, of period 2 pi."""
    return _signal.sawtooth(*_shape_parameter(t, width))


def square(t, duty=0.5):
    """A square wave of period 2 pi, which is 1 for ``duty`` of each period."""
    return _signal.square(*_shape_parameter(t, duty))


def gausspulse(t, fc=1000, bw=0.5, bwr=-6, tpr=-60, retquad=False, retenv=False):
    """A sinusoid in a Gaussian envelope, or for ``t="cutoff"`` the time at which the envelope is ``tpr`` dB down."""
    if isinstance(t, str):
        if t != "cutoff":
            raise ValueError("If `t` is a string, it must be 'cutoff'")
        return _nm.float64(_signal.gausspulse_cutoff(float(fc), float(bw), float(bwr), float(tpr)))
    in_phase, quadrature, envelope = map(_scalar, _signal.gausspulse(t, float(fc), float(bw), float(bwr)))
    out = (in_phase,) + ((quadrature,) if retquad else ()) + ((envelope,) if retenv else ())
    return out if len(out) > 1 else in_phase


def sweep_poly(t, poly, phi=0):
    """A cosine whose frequency is the polynomial ``poly`` of the time. ``phi`` is in degrees."""
    poly = _nm.asarray(getattr(poly, "coeffs", poly))  # also a numpy.poly1d
    if poly.ndim > 1:
        raise ValueError("poly must be 1-D")
    return _scalar(_signal.sweep_poly(t, poly, float(phi)))


def unit_impulse(shape, idx=None, dtype=float):
    """Zeros of ``shape`` with a 1 at ``idx``: by default the first element, for ``"mid"`` the middle one."""
    out = _nm.zeros(shape, dtype)
    if idx is None:
        idx = (0,) * out.ndim
    elif isinstance(idx, str) and idx == "mid":
        idx = tuple(n // 2 for n in out.shape)
    elif not hasattr(idx, "__iter__"):
        idx = (idx,) * out.ndim
    out[idx] = 1
    return out


def max_len_seq(nbits, state=None, length=None, taps=None):
    """A maximum length sequence of a shift register of ``nbits`` bits, and the state of the register afterwards."""
    if taps is None:
        if nbits not in range(2, 33):
            raise ValueError("nbits must be between 2 and 32 if taps is None")
    else:
        taps = [int(tap) for tap in _nm.asarray(taps).reshape(-1).tolist()]
        if not taps or min(taps) < 0 or max(taps) > nbits:
            raise ValueError("taps must be non-empty with values between zero and nbits (inclusive)")
    nbits = _operator.index(nbits)
    if length is not None:
        length = int(length)
        if length < 0:
            raise ValueError("length must be greater than or equal to 0")
    if state is not None:
        state = _nm.asarray(state).astype(bool)
        if state.ndim != 1 or state.size != nbits:
            raise ValueError("state must be a 1-D array of size nbits")
        state = state.tolist()
    return _signal.max_len_seq(nbits, state, length, taps)


def vectorstrength(events, period):
    """The strength and phase of the synchronization of ``events`` with each ``period``."""
    strength, phase = _signal.vectorstrength(events, period)
    return _scalar(strength), _scalar(phase)


# The chirp z-transform.


def _sizes(n, m):
    if n < 1 or not isinstance(n, _numbers.Integral):
        raise ValueError(f"Invalid number of CZT data points ({n}) specified. n must be positive and integer type.")
    if m is None:
        return n
    if m < 1 or not isinstance(m, _numbers.Integral):
        raise ValueError(f"Invalid number of CZT output points ({m}) specified. m must be positive and integer type.")
    return m


def _parts(z):
    z = complex(z)
    return z.real, z.imag


def czt_points(m, w=None, a=1+0j):
    """The points ``a * w**-k`` of the z-plane at which a chirp z-transform is taken."""
    m = _sizes(1, m)
    out = _signal.czt_points(int(m), None if w is None else _parts(w), _parts(a))
    real = w is not None and not any(isinstance(z, complex) for z in (w, a))
    return out.real.copy() if real else out


class CZT:
    """A chirp z-transform of ``n`` points into ``m``, made once for many inputs."""

    def __init__(self, n, m=None, w=None, a=1+0j):
        m = _sizes(n, m)
        self._args = n, m, w, a
        self.n, self.m, self.a = n, m, 1.0 * a
        self.w = _cmath.exp(-2j * _math.pi / m) if w is None else 1.0 * w
        self._plan = _signal.czt_plan(int(n), int(m), None if w is None else _parts(w), _parts(a))

    def __call__(self, x, *, axis=-1):
        x = _nm.asarray(x)
        if x.shape[axis] != self.n:
            raise ValueError(f"CZT defined for length {self.n}, not {x.shape[axis]}")
        return self._plan.apply(x, axis)

    def points(self):
        """The points at which the transform is taken."""
        return czt_points(self.m, self.w, self.a)

    def __reduce__(self):
        return type(self), self._args


class ZoomFFT(CZT):
    """The discrete Fourier transform of ``n`` points on ``m`` frequencies of the band ``fn``."""

    def __init__(self, n, fn, m=None, *, fs=2, endpoint=False):
        m = _sizes(n, m)
        band = _nm.asarray(fn)
        if band.size == 2:
            f1, f2 = band.tolist()
        elif band.size == 1:
            f1, f2 = 0.0, band.reshape(-1).tolist()[0]
        else:
            raise ValueError("fn must be a scalar or 2-length sequence")
        self.f1, self.f2, self.fs = f1, f2, fs
        self._args = n, fn, m, fs, endpoint
        scale = (f2 - f1) * m / (fs * (m - 1)) if endpoint else (f2 - f1) / fs
        self.n, self.m = n, m
        self.w = _cmath.exp(-2j * _math.pi / m * scale)
        self.a = _cmath.exp(2j * _math.pi * f1 / fs)
        self._plan = _signal.zoom_plan(int(n), int(m), (float(f1), float(f2)), float(fs), bool(endpoint))

    def __reduce__(self):
        n, fn, m, fs, endpoint = self._args
        return _zoom, (type(self), n, fn, m, fs, endpoint)


def _zoom(cls, n, fn, m, fs, endpoint):
    return cls(n, fn, m, fs=fs, endpoint=endpoint)


def czt(x, m=None, w=None, a=1+0j, *, axis=-1):
    """The chirp z-transform of ``x`` along ``axis``."""
    x = _nm.asarray(x)
    return CZT(x.shape[axis], m=m, w=w, a=a)(x, axis=axis)


def zoom_fft(x, fn, m=None, *, fs=2, endpoint=False, axis=-1):
    """The discrete Fourier transform of ``x`` along ``axis`` on ``m`` frequencies of the band ``fn``."""
    x = _nm.asarray(x)
    return ZoomFFT(x.shape[axis], fn, m=m, fs=fs, endpoint=endpoint)(x, axis=axis)


# Periodograms.


_UNSET = object()


def lombscargle(x, y, freqs, *args, precenter=_UNSET, normalize=False, weights=None, floating_mean=False):
    """The generalized Lomb-Scargle periodogram of the values ``y`` at the times ``x``, at the angular frequencies
    ``freqs``.
    """
    if args:
        if len(args) > 4:
            raise TypeError(f"lombscargle() takes at most 7 arguments ({len(args) + 3} given)")
        _warnings.warn("You are passing as positional arguments. Please change your invocation to use keyword "
                       "arguments. From SciPy 1.19.0, passing these as positional arguments will result in an error.",
                       DeprecationWarning, stacklevel=2)
        rest = [precenter, normalize, weights, floating_mean]
        precenter, normalize, weights, floating_mean = [*args, *rest[len(args):]]

    x, y, freqs = (_nm.asarray(v).astype(_nm.float64) for v in (x, y, freqs))
    weights = _nm.ones_like(y) if weights is None else _nm.asarray(weights).astype(_nm.float64)
    if not (x.ndim == 1 and x.size > 0 and x.shape == y.shape == weights.shape):
        raise ValueError("Parameters x, y, weights must be 1-D arrays of equal non-zero length!")
    if not (freqs.ndim == 1 and freqs.size > 0):
        raise ValueError("Parameter freqs must be a 1-D array of non-zero length!")
    if isinstance(normalize, bool):
        normalize = "normalize" if normalize else "power"
    if normalize not in ["power", "normalize", "amplitude"]:
        raise ValueError("Normalize must be: False (or 'power'), True (or 'normalize'), or 'amplitude'.")
    if precenter is not _UNSET:
        _warnings.warn("Use of parameter 'precenter' is deprecated as of SciPy 1.17.0 and will be removed in 1.19.0. "
                       "Please leave 'precenter' unspecified. Passing True to 'precenter' can be exactly substituted "
                       "by passing 'y = (y - y.mean())' into the input. Consider setting `floating_mean` to True "
                       "instead.", DeprecationWarning, stacklevel=2)
        if precenter:
            y = y - y.mean()
    out = _signal.lombscargle(x, y, freqs, weights, bool(floating_mean), normalize)
    return out.reshape(()) if freqs.size == 1 else out
