"""FIR filter design."""

import math as _math
import operator as _operator
import warnings as _warnings

import numers as _nm

from .._sciers import _signal
from ._filters_common import atleast_1d as _atleast_1d
from ._filters_common import validate_fs as _validate_fs
from .windows import get_window

__all__ = ["firls", "firwin", "firwin2", "firwin_2d", "kaiser_atten", "kaiser_beta", "kaiserord", "minimum_phase",
           "remez"]


def kaiser_beta(a):
    """The ``beta`` of a Kaiser window for an attenuation of ``a`` dB."""
    return _signal.kaiser_beta(a)


def kaiser_atten(numtaps, width):
    """The attenuation of a Kaiser filter of ``numtaps`` taps and a transition of ``width``."""
    return 2.285 * (numtaps - 1) * _math.pi * width + 7.95


def kaiserord(ripple, width):
    """The number of taps and the ``beta`` of a Kaiser filter."""
    return _signal.kaiserord(ripple, width)


def firwin(numtaps, cutoff, *, width=None, window="hamming", pass_zero=True, scale=True, fs=None):
    """A linear phase FIR filter by the window method."""
    fs = _validate_fs(fs, allow_none=True)
    nyq = 0.5 * (2 if fs is None else fs)
    cutoff = _atleast_1d(_nm.asarray(cutoff, dtype=_nm.float64)) / float(nyq)
    if cutoff.ndim > 1:
        raise ValueError("The cutoff argument must be at most one-dimensional.")
    if cutoff.size == 0:
        raise ValueError("At least one cutoff frequency must be given.")
    if _nm.min(cutoff) <= 0 or _nm.max(cutoff) >= 1:
        raise ValueError("Invalid cutoff frequency: frequencies must be greater than 0 and less than fs/2.")
    if _nm.any(cutoff[1:] - cutoff[:-1] <= 0):
        raise ValueError("Invalid cutoff frequencies: the frequencies must be strictly increasing.")
    if width is not None:
        window = ("kaiser", kaiser_beta(kaiser_atten(numtaps, float(width) / nyq)))
    if isinstance(pass_zero, str):
        if pass_zero in ("bandstop", "lowpass"):
            if pass_zero == "lowpass" and cutoff.size != 1:
                raise ValueError(f'cutoff must have one element if pass_zero=="lowpass", got {cutoff.shape}')
            if pass_zero == "bandstop" and cutoff.size <= 1:
                raise ValueError(f'cutoff must have at least two elements if pass_zero=="bandstop", got {cutoff.shape}')
            pass_zero = True
        elif pass_zero in ("bandpass", "highpass"):
            if pass_zero == "highpass" and cutoff.size != 1:
                raise ValueError(f'cutoff must have one element if pass_zero=="highpass", got {cutoff.shape}')
            if pass_zero == "bandpass" and cutoff.size <= 1:
                raise ValueError(f'cutoff must have at least two elements if pass_zero=="bandpass", got {cutoff.shape}')
            pass_zero = False
    if not (pass_zero is True or pass_zero is False):
        raise ValueError(f"Parameter pass_zero={pass_zero!r} not in (True, False, 'bandpass', 'lowpass', 'highpass', "
                         "'bandstop')")
    if (cutoff.size % 2 == 0) == pass_zero and numtaps % 2 == 0:
        raise ValueError("A filter with an even number of coefficients must have zero response at the Nyquist "
                         "frequency.")
    win = get_window(window, numtaps, fftbins=False)
    return _signal.firwin(win, [float(c) for c in cutoff], pass_zero, bool(scale))


def firwin2(numtaps, freq, gain, *, nfreqs=None, window="hamming", antisymmetric=False, fs=None):
    """A linear phase FIR filter with the given gains at the given frequencies."""
    freq, gain = _nm.asarray(freq, dtype=_nm.float64), _nm.asarray(gain, dtype=_nm.float64)
    fs = _validate_fs(fs, allow_none=True)
    nyq = 0.5 * (2 if fs is None else fs)
    if freq.shape[0] != gain.shape[0]:
        raise ValueError("freq and gain must be of same length.")
    if nfreqs is not None and numtaps >= nfreqs:
        raise ValueError(f"ntaps must be less than nfreqs, but firwin2 was called with ntaps={numtaps} and "
                         f"nfreqs={nfreqs}")
    if freq[0] != 0 or freq[-1] != nyq:
        raise ValueError("freq must start with 0 and end with fs/2.")
    d = freq[1:] - freq[:-1]
    if _nm.any(d < 0):
        raise ValueError("The values in freq must be nondecreasing.")
    if _nm.any(d[:-1] + d[1:] == 0):
        raise ValueError("A value in freq must not occur more than twice.")
    if freq[1] == 0:
        raise ValueError("Value 0 must not be repeated in freq")
    if freq[-2] == nyq:
        raise ValueError("Value fs/2 must not be repeated in freq")
    if antisymmetric:
        ftype = 4 if numtaps % 2 == 0 else 3
    else:
        ftype = 2 if numtaps % 2 == 0 else 1
    if ftype == 2 and gain[-1] != 0.0:
        raise ValueError("A Type II filter must have zero gain at the Nyquist frequency.")
    if ftype == 3 and (gain[0] != 0.0 or gain[-1] != 0.0):
        raise ValueError("A Type III filter must have zero gain at zero and Nyquist frequencies.")
    if ftype == 4 and gain[0] != 0.0:
        raise ValueError("A Type IV filter must have zero gain at zero frequency.")
    if nfreqs is None:
        nfreqs = 1 + 2 ** int(_math.ceil(_math.log(numtaps, 2)))
    if _nm.any(d == 0):
        freq = freq.copy()
        eps = _nm.finfo(_nm.float64).eps * nyq
        for k in range(freq.shape[0] - 1):
            if freq[k] == freq[k + 1]:
                freq[k] = freq[k] - eps
                freq[k + 1] = freq[k + 1] + eps
        d = freq[1:] - freq[:-1]
        if _nm.any(d <= 0):
            raise ValueError(f"freq cannot contain numbers that are too close (within eps * (fs/2): {eps}) to a "
                             "repeated value")
    win = None if window is None else get_window(window, numtaps, fftbins=False)
    return _signal.firwin2(_operator.index(numtaps), freq, gain, _operator.index(nfreqs), win, bool(antisymmetric),
                           nyq)


def remez(numtaps, bands, desired, *, weight=None, type="bandpass", maxiter=25, grid_density=16, fs=None):
    """The FIR filter with the smallest largest error, by the Remez exchange of Parks and McClellan."""
    bands, desired = _nm.asarray(bands, dtype=_nm.float64), _nm.asarray(desired, dtype=_nm.float64)
    fs = _validate_fs(fs, allow_none=True)
    fs = 1.0 if fs is None else fs
    if type not in ("bandpass", "differentiator", "hilbert"):
        raise ValueError("Type must be 'bandpass', 'differentiator', or 'hilbert'")
    weight = _nm.ones(desired.shape) if weight is None else _nm.asarray(weight, dtype=_nm.float64)
    return _signal.remez(_operator.index(numtaps), bands / fs, desired, weight, type, maxiter, grid_density)


def firls(numtaps, bands, desired, *, weight=None, fs=None):
    """The FIR filter with the least squared error."""
    fs = _validate_fs(fs, allow_none=True)
    nyq = float(0.5 * (2 if fs is None else fs))
    numtaps = int(numtaps)
    if numtaps % 2 == 0 or numtaps < 1:
        raise ValueError("numtaps must be odd and >= 1")
    if nyq <= 0:
        raise ValueError(f"nyq must be positive, got {nyq} <= 0.")
    bands = _nm.asarray(bands, dtype=_nm.float64).reshape(-1) / nyq
    if bands.size % 2 != 0:
        raise ValueError("bands must contain frequency pairs.")
    if _nm.any(bands < 0) or _nm.any(bands > 1):
        raise ValueError("bands must be between 0 and 1 relative to Nyquist")
    bands = bands.reshape(-1, 2)
    desired = _nm.asarray(desired, dtype=_nm.float64).reshape(-1)
    if bands.size != desired.size:
        raise ValueError(f"desired must have one entry per frequency, got {desired.size} gains for {bands.size} "
                         "frequencies.")
    desired = desired.reshape(-1, 2)
    if _nm.any(_nm.diff(bands) <= 0) or _nm.any(_nm.diff(bands[:, 0]) < 0):
        raise ValueError("bands must be monotonically nondecreasing and have width > 0.")
    if _nm.any(bands[:-1, 1] > bands[1:, 0]):
        raise ValueError("bands must not overlap.")
    if _nm.any(desired < 0):
        raise ValueError("desired must be non-negative.")
    weight = _nm.ones(len(desired)) if weight is None else _nm.asarray(weight, dtype=_nm.float64).reshape(-1)
    if len(weight) != len(desired):
        raise ValueError(f"weight must be the same size as the number of band pairs ({len(bands)}).")
    if _nm.any(weight < 0):
        raise ValueError("weight must be non-negative.")
    return _signal.firls(numtaps, [float(v) for v in bands.reshape(-1)], [float(v) for v in desired.reshape(-1)],
                         [float(v) for v in weight])


def minimum_phase(h, method="homomorphic", n_fft=None, *, half=True):
    """A filter of minimum phase from a linear phase one."""
    h = _nm.asarray(h)
    if h.dtype.kind == "c":
        raise ValueError("Complex filters not supported")
    if h.ndim != 1 or h.shape[0] <= 2:
        raise ValueError("h must be 1-D and at least 2 samples long")
    n_half = h.shape[0] // 2
    if not _nm.any(_nm.flip(h[-n_half:]) - h[:n_half] <= 1e-8 + 1e-6 * _nm.abs(h[:n_half])):
        _warnings.warn("h does not appear to by symmetric, conversion may fail", RuntimeWarning, stacklevel=2)
    if not isinstance(method, str) or method not in ("homomorphic", "hilbert"):
        raise ValueError(f'method must be "homomorphic" or "hilbert", got {method!r}')
    if method == "hilbert" and not half:
        raise ValueError("`half=False` is only supported when `method='homomorphic'`")
    if n_fft is None:
        n_fft = 2 ** int(_math.ceil(_math.log2(2 * (h.shape[0] - 1) / 0.01)))
    n_fft = int(n_fft)
    if n_fft < h.shape[0]:
        raise ValueError(f"n_fft must be at least len(h)=={len(h)}")
    return _signal.minimum_phase(h, method == "hilbert", n_fft, bool(half))


def firwin_2d(hsize, window, *, fc=None, fs=2, circular=False, pass_zero=True, scale=True):
    """A two-dimensional FIR filter by the window method."""
    if len(hsize) != 2:
        raise ValueError("hsize must be a 2-element tuple or list")
    if circular:
        if fc is None:
            raise ValueError("Cutoff frequency `fc` must be provided when `circular` is True")
        taps = firwin(max(hsize) * 8, cutoff=fc, window=window, fs=fs)
        return _signal.firwin_2d_circular(taps, hsize[0], hsize[1])
    if len(window) != 2:
        raise ValueError("window must be a 2-element tuple or list")
    row = firwin(hsize[0], cutoff=fc, window=window[0], fs=fs)
    col = firwin(hsize[1], cutoff=fc, window=window[1], fs=fs)
    return _nm.outer(row, col)
