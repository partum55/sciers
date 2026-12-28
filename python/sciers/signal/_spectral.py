"""Spectra, short-time transforms, peaks and waveforms of ``sciers.signal``."""

import cmath as _cmath
import math as _math
import numbers as _numbers
import operator as _operator
import sys as _sys
import types as _types
import warnings as _warnings

import numers as _nm

from .._sciers import _signal
from .windows import get_window as _get_window

__all__ = ["CZT", "ShortTimeFFT", "ZoomFFT", "argrelextrema", "argrelmax", "argrelmin", "check_COLA", "check_NOLA",
           "chirp", "closest_STFT_dual_window", "coherence", "csd", "czt", "czt_points", "find_peaks",
           "find_peaks_cwt", "gausspulse", "istft", "lombscargle", "max_len_seq", "peak_prominences", "peak_widths",
           "periodogram", "sawtooth", "spectrogram", "square", "stft", "sweep_poly", "unit_impulse",
           "vectorstrength", "welch", "zoom_fft"]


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
    peaks = peaks.astype(_nm.int64, copy=False)
    if peaks.size and not 0 <= peaks.min() <= peaks.max() < size:
        peak = next(peak for peak in peaks.tolist() if not 0 <= peak < size)
        raise ValueError(f"peak {peak} is not a valid index for `x`")
    return peaks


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
    _warn(zero_prominence=bool((out[0] == 0).any()))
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
    data = [_nm.asarray(v) for v in (prominences, left, right)]
    if any(side.size and side.min() < 0 for side in data[1:]):
        raise ValueError("prominence data is invalid for peak: a base is negative")
    out = _signal.peak_widths(x, peaks, float(rel_height), tuple(data), None)
    _warn(zero_width=bool((out[0] == 0).any()))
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


# Short-time transforms.

_PADDINGS = ("zeros", "edge", "even", "odd")
_FFT_MODES = ("twosided", "centered", "onesided", "onesided2X")
_UNREACHABLE = "This code line should never run! Please file a bug."


def _finite(a):
    return bool(_nm.isfinite(a).all())


def _is_int(n):
    return hasattr(n, "__index__")


def _check_invertible(win, hop):
    if hop <= len(win) and win.dtype.kind in "iu":
        raise ValueError(f"Parameter 'win' cannot be of integer type, but win.dtype={win.dtype!r} => "
                         "STFT not invertible!")


def _dual_window(win, hop):
    _check_invertible(win, hop)
    return _signal.dual_window(win, hop)


def closest_STFT_dual_window(win, hop, desired_dual=None, *, scaled=True):
    """The dual window of ``win`` for slices ``hop`` apart that is closest to ``desired_dual`` (a rectangle by
    default) times a factor, and that factor, which is 1 if not ``scaled``.
    """
    win = _nm.asarray(win)
    desired_dual = _nm.ones_like(win) if desired_dual is None else _nm.asarray(desired_dual)
    if not (win.ndim == 1 and win.shape == desired_dual.shape):
        raise ValueError("Parameters `win` and `desired_dual` are not 1d arrays of equal length "
                         f"(win.shape={win.shape!r}, desired_dual.shape={desired_dual.shape!r})!")
    if not _finite(win):
        raise ValueError("Parameter win must have finite entries!")
    if not _finite(desired_dual):
        raise ValueError("Parameter desired_dual must have finite entries!")
    if not (_is_int(hop) and 1 <= hop <= len(win)):
        raise ValueError(f"Parameter hop={hop!r} is not an integer between 1 and len(win)={len(win)!r}!")
    _check_invertible(win, hop)
    dual, (re, im) = _signal.closest_dual_window(win, hop, desired_dual, scaled)
    if not scaled:
        return dual, 1.0
    return dual, complex(re, im) if "c" in (win.dtype.kind, desired_dual.dtype.kind) else re


class ShortTimeFFT:
    """The short-time Fourier transform with the window ``win``, moved by ``hop`` samples, and its inverse.

    ``fft_mode`` is "onesided", "onesided2X", "twosided" or "centered", ``mfft`` the length of the transforms,
    ``scale_to`` None, "magnitude" or "psd", and ``phase_shift`` the sample from the middle of a slice that the
    phases refer to, or None.
    """

    __class_getitem__ = classmethod(_types.GenericAlias)

    _fft_mode = "onesided"
    _phase_shift = 0
    _scaling = None
    _dual_win = None

    def __init__(self, win, hop, fs, *, fft_mode="onesided", mfft=None, dual_win=None, scale_to=None,
                 phase_shift=0):
        win = _nm.array(win)
        if not (win.ndim == 1 and win.size > 0):
            raise ValueError(f"Parameter win must be 1d, but win.shape={win.shape!r}!")
        if not _finite(win):
            raise ValueError("Parameter win must have finite entries!")
        if not (_is_int(hop) and hop >= 1):
            raise ValueError(f"Parameter hop={hop!r} is not an integer >= 1!")
        win.setflags(write=False)
        self._win, self._hop, self.fs = win, hop, fs
        self.mfft = len(win) if mfft is None else mfft
        if dual_win is not None:
            dual_win = _nm.array(dual_win)
            if dual_win.shape != win.shape:
                raise ValueError(f"dual_win.shape={dual_win.shape!r} must equal win.shape={win.shape!r}!")
            if not _finite(dual_win):
                raise ValueError("Parameter dual_win must be a finite array!")
            dual_win.setflags(write=False)
        self._dual_win = dual_win
        if scale_to is not None:
            self.scale_to(scale_to)
        self.fft_mode, self.phase_shift = fft_mode, phase_shift

    @classmethod
    def from_dual(cls, dual_win, hop, fs, *, fft_mode="onesided", mfft=None, scale_to=None, phase_shift=0):
        """With the window whose canonical dual is ``dual_win``."""
        dual_win = _nm.asarray(dual_win)
        return cls(_dual_window(dual_win, hop), hop, fs, fft_mode=fft_mode, mfft=mfft, dual_win=dual_win,
                   scale_to=scale_to, phase_shift=phase_shift)

    @classmethod
    def from_window(cls, win_param, fs, nperseg, noverlap, *, symmetric_win=False, fft_mode="onesided", mfft=None,
                    scale_to=None, phase_shift=0):
        """With the window of :func:`get_window` of ``nperseg`` numbers, for slices that share ``noverlap``."""
        win = _get_window(win_param, nperseg, fftbins=not symmetric_win)
        return cls(win, nperseg - noverlap, fs, fft_mode=fft_mode, mfft=mfft, scale_to=scale_to,
                   phase_shift=phase_shift)

    @classmethod
    def from_win_equals_dual(cls, desired_win, hop, fs, *, fft_mode="onesided", mfft=None, scale_to=None,
                             phase_shift=0):
        """With a window close to ``desired_win`` that is its own dual, or its dual up to a factor."""
        desired_win = _nm.asarray(desired_win)
        if not (desired_win.ndim == 1 and desired_win.size > 0):
            raise ValueError(f"Parameter desired_win is not 1d, but desired_win.shape={desired_win.shape!r}!")
        if desired_win.dtype.kind in "iu":
            raise ValueError("Parameter desired_win cannot be of integer type, but "
                             f"desired_win.dtype={desired_win.dtype!r} => cast to float | complex ")
        if not _finite(desired_win):
            raise ValueError("Parameter desired_win must have finite entries!")
        if not (_is_int(hop) and 1 <= hop <= len(desired_win)):
            raise ValueError(f"Parameter hop={hop!r} is not an integer between 1 and "
                             f"len(desired_win)={len(desired_win)!r}!")
        if scale_to not in ["magnitude", "psd", "unitary", None]:
            raise ValueError(f"Parameter scale_to={scale_to!r} not in ['magnitude', 'psd', 'unitary', None]!")
        mfft = len(desired_win) if mfft is None else mfft
        factor = _math.sqrt(mfft) if scale_to == "unitary" else 1
        win = _signal.window_equals_dual(desired_win, hop)
        stft = cls(win / factor, hop, fs, fft_mode=fft_mode, mfft=mfft, dual_win=win * factor,
                   phase_shift=phase_shift, scale_to=None if scale_to == "unitary" else scale_to)
        if scale_to == "unitary":
            stft._scaling = scale_to
        return stft

    def _spec(self, dual=None):
        """The parameters as the core takes them."""
        if self._fft_mode not in _FFT_MODES:
            raise RuntimeError(f"self.fft_mode={self._fft_mode!r} not in {_FFT_MODES}!")
        if self._hop < 1:
            raise RuntimeError(_UNREACHABLE)
        return (self._win, dual, self._hop, self._fs, self._fft_mode, self._mfft, self._phase_shift,
                self._scaling)

    # Parameters.

    @property
    def win(self):
        return self._win

    @property
    def hop(self):
        return self._hop

    @property
    def T(self):
        return 1 / self._fs

    @T.setter
    def T(self, v):
        if not v > 0:
            raise ValueError(f"Sampling interval T={v} must be positive!")
        self._fs = 1 / v

    @property
    def fs(self):
        return self._fs

    @fs.setter
    def fs(self, v):
        if not v > 0:
            raise ValueError(f"Sampling frequency fs={v} must be positive!")
        self._fs = v

    @property
    def fft_mode(self):
        return self._fft_mode

    @fft_mode.setter
    def fft_mode(self, t):
        if t not in _FFT_MODES:
            raise ValueError(f"fft_mode='{t}' not in {_FFT_MODES}!")
        if t in ("onesided", "onesided2X") and self._win.dtype.kind == "c":
            raise ValueError(f"One-sided spectra, i.e., fft_mode='{t}', are not allowed for complex-valued "
                             "windows!")
        if t == "onesided2X" and self.scaling is None:
            raise ValueError(f"For scaling is None, fft_mode='{t}' is invalid!"
                             "Do scale_to('psd') or scale_to('magnitude')!")
        self._fft_mode = t

    @property
    def mfft(self):
        return self._mfft

    @mfft.setter
    def mfft(self, n_):
        if not n_ >= self.m_num:
            raise ValueError(f"Attribute mfft={n_} needs to be at least the window length m_num={self.m_num}!")
        self._mfft = n_

    @property
    def scaling(self):
        return self._scaling

    def scale_to(self, scaling):
        """Scales the window for "magnitude" or "psd" spectra."""
        if scaling not in (values := {"magnitude", "psd"}):
            raise ValueError(f"scaling={scaling!r} not in {values}!")
        if self._scaling == scaling:
            return
        factor = self.fac_psd if scaling == "psd" else self.fac_magnitude
        self._win = self._win * factor
        self._win.setflags(write=False)
        if self._dual_win is not None:
            self._dual_win = self._dual_win / factor
            self._dual_win.setflags(write=False)
        self._scaling = scaling

    @property
    def phase_shift(self):
        return self._phase_shift

    @phase_shift.setter
    def phase_shift(self, v):
        if v is not None:
            if not _is_int(v):
                raise ValueError(f"phase_shift={v} has the unit samples. Hence it needs to be an int or it may "
                                 "be None!")
            if not -self.mfft < v < self.mfft:
                raise ValueError(f"-mfft < phase_shift < mfft does not hold for mfft={self.mfft}, phase_shift={v}!")
        self._phase_shift = v

    @property
    def dual_win(self):
        if self._dual_win is None:
            dual = _dual_window(self._win, self._hop)
            dual.setflags(write=False)
            self._dual_win = dual
        return self._dual_win

    @property
    def invertible(self):
        try:
            return len(self.dual_win) > 0
        except ValueError:
            return False

    @property
    def fac_magnitude(self):
        return 1 if self.scaling == "magnitude" else _signal.stft_factor(self._spec(), "magnitude")

    @property
    def fac_psd(self):
        return 1 if self.scaling == "psd" else _signal.stft_factor(self._spec(), "psd")

    # Slices and frequencies.

    @property
    def m_num(self):
        return len(self.win)

    @property
    def m_num_mid(self):
        return self.m_num // 2

    def _length(self, n):
        if not n >= (least := self.m_num - self.m_num_mid):
            raise ValueError(f"Parameter n must be >= ceil(m_num/2) = {least}!")
        return n

    def _border(self, which, n=0):
        return _signal.stft_border(self._spec(), which, n)

    @property
    def k_min(self):
        return self._border("pre")[0]

    @property
    def p_min(self):
        return self._border("pre")[1]

    def _post_padding(self, n):
        return self._border("post", self._length(n))

    def k_max(self, n):
        return self._post_padding(n)[0]

    def p_max(self, n):
        return self._post_padding(n)[1]

    def p_num(self, n):
        return self.p_max(n) - self.p_min

    @property
    def lower_border_end(self):
        return self._border("lower")

    def upper_border_begin(self, n):
        return self._border("upper", self._length(n))

    @property
    def delta_t(self):
        return self.T * self.hop

    def p_range(self, n, p0=None, p1=None):
        """The slices from ``p0`` to ``p1``, by default all of those of a signal of ``n`` samples."""
        p_min, p_max = self.p_min, self.p_max(n)
        p0_ = p_min if p0 is None else p0
        p1_ = p_max if p1 is None else p1
        if not p_min <= p0_ < p1_ <= p_max:
            raise ValueError(f"Invalid Parameter p0={p0!r}, p1={p1!r}, i.e., self.p_min={p_min!r} <= p0 < p1 <= "
                             f"p_max={p_max!r} does not hold for signal length n={n!r}!")
        return p0_, p1_

    def t(self, n, p0=None, p1=None, k_offset=0):
        """The times of the slices of a signal of ``n`` samples."""
        if not (_is_int(n) and n > 0):
            raise ValueError(f"Parameter n={n!r} is not a positive integer!")
        p0, p1 = self.p_range(n, p0, p1)
        return _signal.stft_t(self._spec(), n, p0, p1, k_offset)

    def nearest_k_p(self, k, left=True):
        """The multiple of ``hop`` next to the sample ``k``."""
        p, remainder = divmod(k, self.hop)
        if remainder == 0:
            return k
        return p * self.hop if left else (p + 1) * self.hop

    @property
    def delta_f(self):
        return 1 / (self.mfft * self.T)

    @property
    def f_pts(self):
        return self.mfft // 2 + 1 if self.onesided_fft else self.mfft

    @property
    def onesided_fft(self):
        return self.fft_mode in ("onesided", "onesided2X")

    @property
    def f(self):
        return _signal.stft_f(self._spec())

    def extent(self, n, axes_seq="tf", center_bins=False):
        """The limits of a plot of the transform of a signal of ``n`` samples."""
        if axes_seq not in ("tf", "ft"):
            raise ValueError(f"Parameter axes_seq={axes_seq!r} not in ['tf', 'ft']!")
        if self.onesided_fft:
            q0, q1 = 0, self.f_pts
        elif self.fft_mode == "centered":
            q0, q1 = -(self.mfft // 2), (self.mfft + 1) // 2
        else:
            raise ValueError(f"Attribute fft_mode={self.fft_mode} must be in ['centered', 'onesided', 'onesided2X']")
        p0, p1 = self.p_min, self.p_max(n)
        shift = 0.5 if center_bins else 0
        t0, t1 = self.delta_t * (p0 - shift), self.delta_t * (p1 - shift)
        f0, f1 = self.delta_f * (q0 - shift), self.delta_f * (q1 - shift)
        return (t0, t1, f0, f1) if axes_seq == "tf" else (f0, f1, t0, t1)

    # Transforms.

    def _x_slices(self, x, k_off, p0, p1, padding):
        if padding not in _PADDINGS:
            raise ValueError(f"Parameter padding={padding!r} not in {_PADDINGS}!")
        slices = _signal.stft_segments(self._spec(), x, p0, p1, k_off, padding)
        for p in range(p1 - p0):
            yield slices[..., p, :]

    def _fft_func(self, x):
        return _signal.stft_fft(self._spec(), x)

    def _ifft_func(self, X):
        return _signal.stft_ifft(self._spec(), X)

    def stft(self, x, p0=None, p1=None, *, k_offset=0, padding="zeros", axis=-1):
        """The transform of ``x`` along ``axis``: the frequencies take its place, and the slices are a new last
        axis.
        """
        return self.stft_detrend(x, None, p0, p1, k_offset=k_offset, padding=padding, axis=axis)

    def stft_detrend(self, x, detr, p0=None, p1=None, *, k_offset=0, padding="zeros", axis=-1):
        """:meth:`stft` of slices from which ``detr`` ("constant", "linear" or a function of a slice) has removed
        the trend.
        """
        x = _nm.asarray(x)
        if self.onesided_fft and x.dtype.kind == "c":
            raise ValueError(f"Complex-valued `x` not allowed for self.fft_mode={self.fft_mode!r}'! Set property "
                             "`fft_mode` to 'twosided' or 'centered'.")
        detr = _per_slice(detr)
        n = x.shape[axis]
        if not n >= (least := self.m_num - self.m_num_mid):
            what = f"len(x)={len(x)!r}" if x.ndim == 1 else f"of axis={axis!r} of {x.shape}"
            raise ValueError(f"{what} must be >= ceil(m_num/2) = {least}!")
        p0, p1 = self.p_range(n, p0, p1)
        if padding not in _PADDINGS:
            raise ValueError(f"Parameter padding={padding!r} not in {_PADDINGS}!")
        return _signal.stft_forward(self._spec(), x, detr, p0, p1, k_offset, padding, axis)

    def spectrogram(self, x, y=None, detr=None, *, p0=None, p1=None, k_offset=0, padding="zeros", axis=-1):
        """The squared moduli of :meth:`stft_detrend` of ``x``, or with ``y`` its products with the conjugate of
        that of ``y``.
        """
        def transform(x):
            return self.stft_detrend(x, detr, p0, p1, k_offset=k_offset, padding=padding, axis=axis)

        first = transform(x)
        if y is None or y is x:
            return first.real**2 + first.imag**2
        return first * transform(y).conj()

    def istft(self, S, k0=0, k1=None, *, f_axis=-2, t_axis=-1):
        """The samples ``k0`` to ``k1`` of the signal whose transform ``S`` is."""
        S = _nm.asarray(S)
        if f_axis == t_axis:
            raise ValueError(f"f_axis={f_axis!r} may not be equal to t_axis={t_axis!r}!")
        if S.shape[f_axis] != self.f_pts:
            raise ValueError(f"S.shape[f_axis]={S.shape[f_axis]!r} must be equal to self.f_pts={self.f_pts!r} "
                             f"(S.shape={S.shape!r})!")
        least = self.m_num - self.m_num_mid
        if not S.shape[t_axis] >= (slices := self.p_num(least)):
            raise ValueError(f"S.shape[t_axis]={S.shape[t_axis]!r} needs to have at least {slices} slices "
                             f"(S.shape={S.shape!r})!")
        k_max = (S.shape[t_axis] + self.p_min - 1) * self.hop + least
        k1 = k_max if k1 is None else k1
        if not self.k_min <= k0 < k1 <= k_max:
            raise ValueError(f"(self.k_min={self.k_min!r}) <= (k0={k0!r}) < (k1={k1!r}) <= (k_max={k_max!r}) "
                             "is false!")
        if not k1 - k0 >= least:
            raise ValueError(f"(k1={k1!r}) - (k0={k0!r}) = {k1 - k0} has to be at least the half the window "
                             f"length {least}!")
        return _signal.stft_inverse(self._spec(self.dual_win), S, k0, k1, f_axis, t_axis)


# The spectra of segments.


def _per_slice(detr):
    """``detr`` as the core takes it: a function of one slice is applied to each."""
    if detr is None or isinstance(detr, str):
        return detr
    if not callable(detr):
        raise ValueError(f"Parameter detr={detr!r} is not a str, function or None!")  # noqa: TRY004, as SciPy
    return lambda slices: _nm.stack([detr(slices[..., p, :]) for p in range(slices.shape[-2])], axis=-2)


def _check_fs(fs):
    if not fs > 0:
        raise ValueError(f"Sampling frequency fs={fs} must be positive!")


def periodogram(x, fs=1.0, window="boxcar", nfft=None, detrend="constant", return_onesided=True, scaling="density",
                axis=-1):
    """The frequencies and the power spectral density, or power spectrum, of ``x`` along ``axis``."""
    x = _nm.asarray(x)
    if x.size == 0:
        return _nm.empty(x.shape), _nm.empty(x.shape)
    if window is None:
        window = "boxcar"
    if nfft is None or nfft >= x.shape[axis]:
        nperseg = x.shape[axis]
    else:
        index = [slice(None)] * x.ndim
        index[axis] = slice(None, nfft)
        x = x[tuple(index)]
        nperseg, nfft = nfft, None
    if hasattr(window, "size") and window.size != nperseg:
        raise ValueError("the size of the window must be the same size of the input on the specified axis")
    return welch(x, fs, window, nperseg, 0, nfft, detrend, return_onesided, scaling, axis)


def welch(x, fs=1.0, window="hann_periodic", nperseg=None, noverlap=None, nfft=None, detrend="constant",
          return_onesided=True, scaling="density", axis=-1, average="mean"):
    """The frequencies and the power spectral density, or power spectrum, of ``x`` by Welch's method: the average
    of the periodograms of overlapping segments.
    """
    f, pxx = csd(x, x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, average)
    return f, pxx.real


def csd(x, y, fs=1.0, window="hann_periodic", nperseg=None, noverlap=None, nfft=None, detrend="constant",
        return_onesided=True, scaling="density", axis=-1, average="mean"):
    """The frequencies and the cross spectral density of ``x`` and ``y`` by Welch's method."""
    same, axis = y is x, int(axis)
    x = _nm.asarray(x)
    if same:
        y = x
        if x.size == 0:
            return _nm.empty(x.shape), _nm.empty(x.shape)
    else:
        y = _nm.asarray(y)
        outer = [list(a.shape) for a in (x, y)]
        for shape in outer:
            shape.pop(axis)
        try:
            outer = _nm.broadcast_shapes(*outer)
        except ValueError as error:
            raise ValueError("x and y cannot be broadcast together.") from error
        if x.size == 0 or y.size == 0:
            empty = _nm.moveaxis(_nm.empty((*outer, min(x.shape[axis], y.shape[axis]))), -1, axis)
            return empty, empty
    n = max(x.shape[axis], y.shape[axis])
    if isinstance(window, str | tuple):
        nperseg = int(nperseg) if nperseg is not None else 256
        if nperseg < 1:
            raise ValueError(f"Parameter nperseg={nperseg!r} is not a positive integer!")
        if n < nperseg:
            _warnings.warn(f"nperseg={nperseg!r} is greater than signal length max(len(x), len(y)) = {n}, "
                           f"using nperseg = {n}", stacklevel=3)
            nperseg = n
        win = _get_window(window, nperseg)
    else:
        win = _nm.asarray(window)
        if nperseg is None:
            nperseg = len(win)
    if nperseg != len(win):
        raise ValueError(f"nperseg={nperseg!r} does not equal len(win)={len(win)!r}")
    nfft = int(nfft) if nfft is not None else nperseg
    if nfft < nperseg:
        raise ValueError(f"nfft={nfft!r} must be greater than or equal to nperseg={nperseg!r}!")
    noverlap = int(noverlap) if noverlap is not None else nperseg // 2
    if noverlap >= nperseg:
        raise ValueError(f"noverlap={noverlap!r} must be less than nperseg={nperseg!r}!")
    onesided = bool(return_onesided) and x.dtype.kind != "c"
    if onesided and y.dtype.kind == "c":
        raise ValueError("Complex-valued `y` needs `return_onesided=False`.")
    if scaling not in (scales := {"spectrum": "magnitude", "density": "psd"}):
        raise ValueError(f"Parameter scaling={scaling!r} not in {scales}!")
    _check_fs(fs)
    if (n - noverlap) // (nperseg - noverlap) > 1 and average not in ("median", "mean"):
        raise ValueError(f"Parameter average={average!r} must be 'median' or 'mean'!")
    detr = _per_slice(None if detrend is False else detrend)
    return _signal.csd(x, None if same else y, fs, (win, noverlap, nfft, onesided, scaling, axis),
                       average == "median", detr)


def coherence(x, y, fs=1.0, window="hann_periodic", nperseg=None, noverlap=None, nfft=None, detrend="constant",
              axis=-1):
    """The frequencies and the squared coherence of ``x`` and ``y``."""
    options = {"fs": fs, "window": window, "nperseg": nperseg, "noverlap": noverlap, "nfft": nfft,
               "detrend": detrend, "axis": axis}
    f, pxx = welch(x, **options)
    _, pyy = welch(y, **options)
    _, pxy = csd(x, y, **options)
    return f, _nm.abs(pxy) ** 2 / pxx / pyy


def _triage_segments(window, nperseg, input_length, stacklevel=4):
    if isinstance(window, str | tuple):
        if nperseg is None:
            nperseg = 256
        if nperseg > input_length:
            _warnings.warn(f"nperseg = {nperseg:d} is greater than input length  = {input_length:d}, using "
                           f"nperseg = {input_length:d}", stacklevel=stacklevel)
            nperseg = input_length
        return _get_window(window, nperseg), nperseg
    win = _nm.asarray(window)
    if win.ndim != 1:
        raise ValueError("window must be 1-D")
    if input_length < win.shape[-1]:
        raise ValueError("window is longer than input signal")
    if nperseg is None:
        nperseg = win.shape[0]
    elif nperseg != win.shape[0]:
        raise ValueError("value specified for nperseg is different from length of window")
    return win, nperseg


def _segmented(x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis):
    """The segments and the detrending of ``stft`` and ``spectrogram``, as the core takes them."""
    if nperseg is not None:
        nperseg = int(nperseg)
        if nperseg < 1:
            raise ValueError("nperseg must be a positive integer")
    win, nperseg = _triage_segments(window, nperseg, x.shape[axis])
    if nfft is None:
        nfft = nperseg
    elif nfft < nperseg:
        raise ValueError("nfft must be greater than or equal to nperseg.")
    else:
        nfft = int(nfft)
    noverlap = nperseg // 2 if noverlap is None else int(noverlap)
    if noverlap >= nperseg:
        raise ValueError("noverlap must be less than nperseg.")
    if scaling not in ("density", "spectrum"):
        raise ValueError(f"Unknown scaling: {scaling!r}")
    onesided = bool(return_onesided)
    if onesided and x.dtype.kind == "c":
        _warnings.warn("Input data is complex, switching to return_onesided=False", stacklevel=3)
        onesided = False
    if not detrend:
        detr = None
    elif not callable(detrend) or axis == -1:
        detr = detrend
    else:
        def detr(slices):
            return _nm.moveaxis(detrend(_nm.moveaxis(slices, -1, axis)), axis, -1)
    return (win, noverlap, nfft, onesided, scaling, axis), detr


def spectrogram(x, fs=1.0, window=("tukey_periodic", 0.25), nperseg=None, noverlap=None, nfft=None,
                detrend="constant", return_onesided=True, scaling="density", axis=-1, mode="psd"):
    """The frequencies, the times of the segments of ``x``, and their spectra: power spectral densities
    ("psd"), transforms ("complex"), their "magnitude", "angle" or unwrapped "phase".
    """
    modes = ["psd", "complex", "magnitude", "angle", "phase"]
    if mode not in modes:
        raise ValueError(f"unknown value for mode {mode}, must be one of {modes}")
    x, axis = _nm.asarray(x), int(axis)
    if x.size == 0:
        return _nm.empty(x.shape), _nm.empty(x.shape), _nm.empty(x.shape)
    win, nperseg = _triage_segments(window, nperseg, x.shape[axis], stacklevel=3)
    if noverlap is None:
        noverlap = nperseg // 8
    segments, detr = _segmented(x, fs, win, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis)
    return _signal.spectrogram(x, fs, segments, mode, detr)


def stft(x, fs=1.0, window="hann_periodic", nperseg=256, noverlap=None, nfft=None, detrend=False,
         return_onesided=True, boundary="zeros", padded=True, axis=-1, scaling="spectrum"):
    """The frequencies, the times of the segments and the short-time Fourier transform of ``x``, as
    :class:`ShortTimeFFT` replaces it.
    """
    if scaling == "psd":
        scaling = "density"
    elif scaling != "spectrum":
        raise ValueError(f"Parameter scaling={scaling!r} not in ['spectrum', 'psd']!")
    boundaries = ["even", "odd", "constant", "zeros", None]
    if boundary not in boundaries:
        raise ValueError(f"Unknown boundary option '{boundary}', must be one of: {boundaries}")
    x, axis = _nm.asarray(x), int(axis)
    if x.size == 0:
        return _nm.empty(x.shape), _nm.empty(x.shape), _nm.empty(x.shape)
    segments, detr = _segmented(x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis)
    return _signal.stft_segmented(x, fs, segments, boundary, bool(padded), detr)


def istft(Zxx, fs=1.0, window="hann_periodic", nperseg=None, noverlap=None, nfft=None, input_onesided=True,
          boundary=True, time_axis=-1, freq_axis=-2, scaling="spectrum"):
    """The times and the signal whose :func:`stft` ``Zxx`` is."""
    Zxx = _nm.asarray(Zxx)
    freq_axis, time_axis = int(freq_axis), int(time_axis)
    if Zxx.ndim < 2:
        raise ValueError("Input stft must be at least 2d!")
    if freq_axis == time_axis:
        raise ValueError("Must specify differing time and frequency axes!")
    n_default = 2 * (Zxx.shape[freq_axis] - 1) if input_onesided else Zxx.shape[freq_axis]
    if nperseg is None:
        nperseg = n_default
    else:
        nperseg = int(nperseg)
        if nperseg < 1:
            raise ValueError("nperseg must be a positive integer")
    if nfft is None:
        nfft = nperseg if input_onesided and nperseg == n_default + 1 else n_default
    elif nfft < nperseg:
        raise ValueError("nfft must be greater than or equal to nperseg.")
    else:
        nfft = int(nfft)
    noverlap = nperseg // 2 if noverlap is None else int(noverlap)
    if noverlap >= nperseg:
        raise ValueError("noverlap must be less than nperseg.")
    win = _window_of(window, nperseg, f"window must have length of {nperseg}")
    if scaling not in ("spectrum", "psd"):
        raise ValueError(f"Parameter scaling={scaling!r} not in ['spectrum', 'psd']!")
    x, invertible = _signal.istft_segmented(Zxx, fs, (win, noverlap, nfft, bool(input_onesided), scaling, -1),
                                            bool(boundary), time_axis, freq_axis)
    if not invertible:
        _warnings.warn("NOLA condition failed, STFT may not be invertible."
                       + ("" if boundary else " Possibly due to missing boundary"), stacklevel=2)
    # SciPy takes the length of the first axis, also when that is not the time.
    return _nm.arange(x.shape[0]) / float(fs), x


def _window_of(window, nperseg, wrong_length):
    if isinstance(window, str) or type(window) is tuple:
        return _get_window(window, nperseg)
    win = _nm.asarray(window)
    if win.ndim != 1:
        raise ValueError("window must be 1-D")
    if win.shape[0] != nperseg:
        raise ValueError(wrong_length)
    return win


def _overlapping(window, nperseg, noverlap):
    nperseg = int(nperseg)
    if nperseg < 1:
        raise ValueError("nperseg must be a positive integer")
    if noverlap >= nperseg:
        raise ValueError("noverlap must be less than nperseg.")
    noverlap = int(noverlap)
    if noverlap < 0:
        raise ValueError("noverlap must be a nonnegative integer")
    return _window_of(window, nperseg, "window must have length of nperseg"), noverlap


def check_COLA(window, nperseg, noverlap, tol=1e-10):
    """Whether windows of segments that share ``noverlap`` samples add up to a constant."""
    return _signal.check_cola(*_overlapping(window, nperseg, noverlap), tol)


def check_NOLA(window, nperseg, noverlap, tol=1e-10):
    """Whether the squares of windows of segments that share ``noverlap`` samples add up to more than ``tol``
    everywhere.
    """
    return _signal.check_nola(*_overlapping(window, nperseg, noverlap), tol)
