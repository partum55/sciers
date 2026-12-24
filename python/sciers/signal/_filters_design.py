"""IIR filter design, frequency responses, conversions between the forms of a filter and partial fractions."""

import math as _math
import operator as _operator
import warnings as _warnings

import numers as _nm

from .._sciers import _signal
from ._filters_common import atleast_1d as _atleast_1d
from ._filters_common import floating as _floating
from ._filters_common import is_int as _is_int
from ._filters_common import placed as _placed
from ._filters_common import validate_fs as _validate_fs

__all__ = ["BadCoefficients", "band_stop_obj", "bessel", "besselap", "bilinear", "bilinear_zpk", "buttap", "butter",
           "buttord", "cheb1ap", "cheb1ord", "cheb2ap", "cheb2ord", "cheby1", "cheby2", "ellip", "ellipap",
           "ellipord", "findfreqs", "freqs", "freqs_zpk", "freqz", "freqz_sos", "freqz_zpk", "gammatone",
           "group_delay", "iircomb", "iirdesign", "iirfilter", "iirnotch", "iirpeak", "invres", "invresz", "lp2bp",
           "lp2bp_zpk", "lp2bs", "lp2bs_zpk", "lp2hp", "lp2hp_zpk", "lp2lp", "lp2lp_zpk", "normalize", "residue",
           "residuez", "sos2tf", "sos2zpk", "sosfreqz", "tf2sos", "tf2zpk", "unique_roots", "zpk2sos", "zpk2tf"]


class BadCoefficients(UserWarning):
    """A warning about badly conditioned filter coefficients."""


def _order(N):
    if abs(int(N)) != N:
        raise ValueError("Filter order must be a nonnegative integer")
    return int(N)


def _k(k):
    """A gain as the two numbers that the core takes."""
    k = complex(_nm.asarray(k).reshape(-1)[0]) if hasattr(k, "shape") else complex(k)
    return k.real, k.imag


def _real(roots):
    """Roots without imaginary parts, as real numbers."""
    return roots if _nm.any(roots.imag != 0) else roots.real.copy()


def _zpk(out):
    """The result of the core."""
    z, p, (re, im) = out
    return z, p, (re if im == 0 else complex(re, im))


# Analog prototypes.


def buttap(N, *, xp=None, device=None):
    """Zeros, poles and gain of the analog prototype of a Butterworth filter of order ``N``."""
    _, p, k = _zpk(_signal.buttap(_order(N)))
    return _placed(_nm.zeros(0), xp, device), _placed(p, xp, device), k


def cheb1ap(N, rp, *, xp=None, device=None):
    """The analog prototype of a Chebyshev filter of type I with ``rp`` dB of ripple."""
    _, p, k = _zpk(_signal.cheb1ap(_order(N), rp))
    return _placed(_nm.zeros(0), xp, device), _placed(p, xp, device), k


def cheb2ap(N, rs, *, xp=None, device=None):
    """The analog prototype of a Chebyshev filter of type II with ``rs`` dB of attenuation."""
    z, p, k = _zpk(_signal.cheb2ap(_order(N), rs))
    return _placed(z, xp, device), _placed(p, xp, device), k


def ellipap(N, rp, rs, *, xp=None, device=None):
    """The analog prototype of an elliptic filter."""
    z, p, k = _zpk(_signal.ellipap(_order(N), rp, rs))
    return _placed(z, xp, device), _placed(p, xp, device), k


def besselap(N, norm="phase", *, xp=None, device=None):
    """The analog prototype of a Bessel filter."""
    N = _order(N)
    _, p, k = _zpk(_signal.besselap(N, norm if N else "phase"))
    return _placed(_nm.zeros(0), xp, device), _placed(p, xp, device), k


# Transforms.


def _transform_zpk(name, z, p, k, wo=1.0, bw=1.0, band=False):
    z, p = _floating(_atleast_1d(z)), _floating(_atleast_1d(p))
    real = [not band and v.dtype.kind != "c" for v in (z, p)]
    single = all(v.dtype in (_nm.float32, _nm.complex64) for v in (z, p))
    z, p, k = _zpk(_signal.transform_zpk(name, z, p, _k(k), wo, bw))
    z, p = (_real(v) if r else v for v, r in zip((z, p), real))
    if single:
        z, p = (v.astype(_nm.complex64 if v.dtype.kind == "c" else _nm.float32) for v in (z, p))
    return z, p, k


def bilinear_zpk(z, p, k, fs):
    """The digital filter of an analog one at the sample rate ``fs``, by Tustin's method."""
    return _transform_zpk("bilinear", z, p, k, _validate_fs(fs, allow_none=False))


def lp2lp_zpk(z, p, k, wo=1.0):
    """A low-pass prototype with its cutoff moved to ``wo``."""
    return _transform_zpk("lp2lp", z, p, k, float(wo))


def lp2hp_zpk(z, p, k, wo=1.0):
    """The high-pass filter of a low-pass prototype."""
    return _transform_zpk("lp2hp", z, p, k, float(wo))


def lp2bp_zpk(z, p, k, wo=1.0, bw=1.0):
    """The band-pass filter of a low-pass prototype."""
    return _transform_zpk("lp2bp", z, p, k, float(wo), float(bw), band=True)


def lp2bs_zpk(z, p, k, wo=1.0, bw=1.0):
    """The band-stop filter of a low-pass prototype."""
    return _transform_zpk("lp2bs", z, p, k, float(wo), float(bw), band=True)


def _align_nums(b):
    """Numerators of different lengths, in the rows of an array."""
    try:
        return _nm.asarray(b)
    except (TypeError, ValueError):
        nums = [_atleast_1d(num) for num in b]
        width = max(num.size for num in nums)
        out = _nm.zeros((len(nums), width))
        for i, num in enumerate(nums):
            out[i, width - num.size:] = num
        return out


def normalize(b, a):
    """Coefficients divided so that ``a[0]`` is 1, without leading zeros."""
    a = _atleast_1d(a)
    b = _atleast_1d(_align_nums(b))
    if a.ndim != 1:
        raise ValueError("Denominator polynomial must be rank-1 array.")
    if b.ndim > 2:
        raise ValueError("Numerator polynomial must be rank-1 or rank-2 array.")
    num, den, dropped = _signal.normalize(b, a)
    if dropped:
        _warnings.warn("Badly conditioned filter coefficients (numerator): the results may be meaningless",
                       BadCoefficients, stacklevel=2)
    return num, den


def _transform_tf(name, b, a, wo=1.0, bw=1.0):
    b, a = _atleast_1d(b), _atleast_1d(a)
    num, den = _signal.transform_tf(name, b, a, wo, bw)
    return normalize(num, den)


def _frequency(wo):
    try:
        return float(wo)
    except TypeError:
        return float(wo[0])


def lp2lp(b, a, wo=1.0):
    """A low-pass prototype with its cutoff moved to ``wo``."""
    return _transform_tf("lp2lp", b, a, _frequency(wo))


def lp2hp(b, a, wo=1.0):
    """The high-pass filter of a low-pass prototype."""
    return _transform_tf("lp2hp", b, a, _frequency(wo))


def lp2bp(b, a, wo=1.0, bw=1.0):
    """The band-pass filter of a low-pass prototype."""
    return _transform_tf("lp2bp", b, a, float(wo), float(bw))


def lp2bs(b, a, wo=1.0, bw=1.0):
    """The band-stop filter of a low-pass prototype."""
    return _transform_tf("lp2bs", b, a, float(wo), float(bw))


def bilinear(b, a, fs=1.0):
    """The digital filter of an analog one at the sample rate ``fs``, by Tustin's method."""
    b, a = _atleast_1d(b), _atleast_1d(a)
    if a.ndim != 1:
        raise ValueError(f"Parameter a is not a 1d array since a.shape={a.shape}")
    if b.ndim != 1:
        raise ValueError(f"Parameter b is not a 1d array since b.shape={b.shape}")
    return _transform_tf("bilinear", b, a, _validate_fs(fs, allow_none=False))


# Forms of a filter.


def tf2zpk(b, a):
    """Zeros, poles and gain of a transfer function."""
    b, a = normalize(b, a)
    z, p, k = _zpk(_signal.tf2zpk(b, a))
    return z, p, (b[0] if b.ndim == 1 and b.size else k)


def zpk2tf(z, p, k):
    """The coefficients of a filter of these zeros, poles and gain."""
    z, p = _atleast_1d(z), _atleast_1d(p)
    k = _atleast_1d(k)
    if z.ndim > 2 or p.ndim > 1:
        raise ValueError("p must be 1-D and z 1-D or 2-D")
    return _signal.zpk2tf(z, p, k)


def tf2sos(b, a, pairing=None, *, analog=False):
    """The second-order sections of a transfer function."""
    return zpk2sos(*tf2zpk(b, a), pairing=pairing, analog=analog)


def sos2tf(sos):
    """The transfer function of second-order sections."""
    return _signal.sos2tf(_nm.asarray(sos))


def sos2zpk(sos):
    """Zeros, poles and gain of second-order sections."""
    sos = _nm.asarray(sos)
    if sos.ndim == 2 and sos.shape[1] == 6:
        for row in sos:  # warns of sections that are badly conditioned
            normalize(row[:3], row[3:])
    return _zpk(_signal.sos2zpk(sos))


def zpk2sos(z, p, k, pairing=None, *, analog=False):
    """The second-order sections of a filter of these zeros, poles and gain."""
    z, p = _atleast_1d(z), _atleast_1d(p)
    if pairing is None:
        pairing = "minimal" if analog else "nearest"
    if pairing not in ("nearest", "keep_odd", "minimal"):
        raise ValueError(f"pairing must be one of ['nearest', 'keep_odd', 'minimal'], not {pairing}")
    if analog and pairing != "minimal":
        raise ValueError('for analog zpk2sos conversion, pairing must be "minimal"')
    return _signal.zpk2sos(z, p, _k(k), pairing, bool(analog))


# IIR design.

_FILTERS = {"butter": "butter", "butterworth": "butter", "cauer": "ellip", "elliptic": "ellip", "ellip": "ellip",
            "bessel": "phase", "bessel_phase": "phase", "bessel_delay": "delay", "bessel_mag": "mag",
            "cheby1": "cheby1", "chebyshev1": "cheby1", "chebyshevi": "cheby1", "cheby2": "cheby2",
            "chebyshev2": "cheby2", "chebyshevii": "cheby2"}
_BANDS = {"band": "bandpass", "bandpass": "bandpass", "pass": "bandpass", "bp": "bandpass", "bs": "bandstop",
          "bandstop": "bandstop", "bands": "bandstop", "stop": "bandstop", "l": "lowpass", "low": "lowpass",
          "lowpass": "lowpass", "lp": "lowpass", "high": "highpass", "highpass": "highpass", "h": "highpass",
          "hp": "highpass"}


def iirfilter(N, Wn, rp=None, rs=None, btype="band", analog=False, ftype="butter", output="ba", fs=None):
    """An IIR filter of order ``N`` with the critical frequencies ``Wn``."""
    Wn = _atleast_1d(_nm.asarray(Wn, dtype=_nm.float64))
    fs = _validate_fs(fs, allow_none=True)
    ftype, btype, output = (x.lower() for x in (ftype, btype, output))
    if fs is not None:
        if analog:
            raise ValueError("fs cannot be specified for an analog filter")
        Wn = Wn / (fs / 2)
    if _nm.any(Wn <= 0):
        raise ValueError("filter critical frequencies must be greater than 0")
    if Wn.size > 1 and not Wn[0] < Wn[1]:
        raise ValueError("Wn[0] must be less than Wn[1]")
    if btype not in _BANDS:
        raise ValueError(f"'{btype}' is an invalid bandtype for filter.")
    btype = _BANDS[btype]
    if ftype not in _FILTERS:
        raise ValueError(f"'{ftype}' is not a valid basic IIR filter.")
    family = _FILTERS[ftype]
    if output not in ("ba", "zpk", "sos"):
        raise ValueError(f"'{output}' is not a valid output form.")
    if rp is not None and rp < 0:
        raise ValueError("passband ripple (rp) must be positive")
    if rs is not None and rs < 0:
        raise ValueError("stopband attenuation (rs) must be positive")
    N = _order(N)
    if family == "cheby1" and rp is None:
        raise ValueError("passband ripple (rp) must be provided to design a Chebyshev I filter.")
    if family == "cheby2" and rs is None:
        raise ValueError("stopband attenuation (rs) must be provided to design a Chebyshev II filter.")
    if family == "ellip" and (rs is None or rp is None):
        raise ValueError("Both rp and rs must be provided to design an elliptic filter.")
    if not analog and _nm.any(Wn >= 1):
        if fs is not None:
            raise ValueError(f"Digital filter critical frequencies must be 0 < Wn < fs/2 (fs={fs} -> fs/2={fs / 2})")
        raise ValueError("Digital filter critical frequencies must be 0 < Wn < 1")
    if btype in ("lowpass", "highpass") and Wn.size != 1:
        raise ValueError("Must specify a single critical frequency Wn for lowpass or highpass filter")
    z, p, k = _zpk(_signal.iirfilter(N, btype, [float(w) for w in Wn.reshape(-1)], family,
                                     0.0 if rp is None else float(rp), 0.0 if rs is None else float(rs),
                                     bool(analog)))
    # The zeros of these are all on the axis or at infinity.
    if btype in ("lowpass", "highpass") and family not in ("cheby2", "ellip"):
        z = _real(z)
    if output == "zpk":
        return z, p, k
    if output == "ba":
        return zpk2tf(z, p, k)
    return zpk2sos(z, p, k, analog=analog)


def butter(N, Wn, btype="low", analog=False, output="ba", fs=None):
    """A Butterworth filter."""
    return iirfilter(N, Wn, btype=btype, analog=analog, output=output, ftype="butter", fs=fs)


def cheby1(N, rp, Wn, btype="low", analog=False, output="ba", fs=None):
    """A Chebyshev filter of type I."""
    return iirfilter(N, Wn, rp=rp, btype=btype, analog=analog, output=output, ftype="cheby1", fs=fs)


def cheby2(N, rs, Wn, btype="low", analog=False, output="ba", fs=None):
    """A Chebyshev filter of type II."""
    return iirfilter(N, Wn, rs=rs, btype=btype, analog=analog, output=output, ftype="cheby2", fs=fs)


def ellip(N, rp, rs, Wn, btype="low", analog=False, output="ba", fs=None):
    """An elliptic filter."""
    return iirfilter(N, Wn, rs=rs, rp=rp, btype=btype, analog=analog, output=output, ftype="elliptic", fs=fs)


def bessel(N, Wn, btype="low", analog=False, output="ba", norm="phase", fs=None):
    """A Bessel filter."""
    return iirfilter(N, Wn, btype=btype, analog=analog, output=output, ftype="bessel_" + norm, fs=fs)


def _validate_gpass_gstop(gpass, gstop):
    if gpass <= 0.0:
        raise ValueError("gpass should be larger than 0.0")
    if gstop <= 0.0:
        raise ValueError("gstop should be larger than 0.0")
    if gpass > gstop:
        raise ValueError("gpass should be smaller than gstop")


def band_stop_obj(wp, ind, passb, stopb, gpass, gstop, type):
    """The order that a band-stop filter needs with the edge ``ind`` of its passband at ``wp``."""
    _validate_gpass_gstop(gpass, gstop)
    if type not in ("butter", "cheby", "ellip"):
        raise ValueError(f"Incorrect type: {type}")
    passb, stopb = ([float(v) for v in _nm.asarray(x).reshape(-1)] for x in (passb, stopb))
    wp = float(_nm.asarray(wp).reshape(-1)[0])
    return _signal.band_stop_obj(wp, ind, passb, stopb, gpass, gstop, type)


def _select(kind, wp, ws, gpass, gstop, analog, fs):
    _validate_gpass_gstop(gpass, gstop)
    fs = _validate_fs(fs, allow_none=True)
    wp, ws = _floating(_atleast_1d(wp)), _floating(_atleast_1d(ws))
    if fs is not None:
        if analog:
            raise ValueError("fs cannot be specified for an analog filter")
        wp, ws = 2 * wp / fs, 2 * ws / fs
    order, wn = _signal.filter_order(kind, [float(w) for w in wp.reshape(-1)], [float(w) for w in ws.reshape(-1)],
                                     gpass, gstop, bool(analog))
    wn = _nm.asarray(wn)
    if fs is not None:
        wn = wn * fs / 2
    return order, wn[0] if wn.size == 1 else wn


def buttord(wp, ws, gpass, gstop, analog=False, fs=None):
    """The order and the natural frequency of a Butterworth filter."""
    order, wn = _select("butter", wp, ws, gpass, gstop, analog, fs)
    if order == 0:
        _warnings.warn("Order is zero...check input parameters.", RuntimeWarning, stacklevel=2)
    return order, wn


def cheb1ord(wp, ws, gpass, gstop, analog=False, fs=None):
    """The order and the natural frequency of a Chebyshev filter of type I."""
    return _select("cheby1", wp, ws, gpass, gstop, analog, fs)


def cheb2ord(wp, ws, gpass, gstop, analog=False, fs=None):
    """The order and the natural frequency of a Chebyshev filter of type II."""
    return _select("cheby2", wp, ws, gpass, gstop, analog, fs)


def ellipord(wp, ws, gpass, gstop, analog=False, fs=None):
    """The order and the natural frequency of an elliptic filter."""
    return _select("ellip", wp, ws, gpass, gstop, analog, fs)


_ORDERS = {"butter": buttord, "butterworth": buttord, "cauer": ellipord, "elliptic": ellipord, "ellip": ellipord,
           "cheby1": cheb1ord, "chebyshev1": cheb1ord, "chebyshevi": cheb1ord, "cheby2": cheb2ord,
           "chebyshev2": cheb2ord, "chebyshevii": cheb2ord}


def iirdesign(wp, ws, gpass, gstop, analog=False, ftype="ellip", output="ba", fs=None):
    """The IIR filter of the lowest order that loses at most ``gpass`` dB in the passband and at least ``gstop`` dB
    in the stopband.
    """
    wp, ws = _atleast_1d(wp), _atleast_1d(ws)
    if ftype not in _FILTERS:
        raise ValueError(f"Invalid IIR filter type: {ftype}")
    if ftype not in _ORDERS:
        raise ValueError(f"{ftype} does not have order selection. Use iirfilter function.")
    _validate_gpass_gstop(gpass, gstop)
    fs = _validate_fs(fs, allow_none=True)
    if wp.shape[0] != ws.shape[0] or wp.shape not in [(1,), (2,)]:
        raise ValueError("wp and ws must have one or two elements each, and the same shape, got "
                         f"{wp.shape} and {ws.shape}")
    if _nm.any(wp <= 0) or _nm.any(ws <= 0):
        raise ValueError("Values for wp, ws must be greater than 0")
    if not analog:
        if fs is None:
            if _nm.any(wp >= 1) or _nm.any(ws >= 1):
                raise ValueError("Values for wp, ws must be less than 1")
        elif _nm.any(wp >= fs / 2) or _nm.any(ws >= fs / 2):
            raise ValueError(f"Values for wp, ws must be less than fs/2 (fs={fs} -> fs/2={fs / 2})")
    if wp.shape[0] == 2 and not (ws[0] < wp[0] and wp[1] < ws[1] or wp[0] < ws[0] and ws[1] < wp[1]):
        raise ValueError("Passband must lie strictly inside stopband or vice versa")
    band_type = 2 * (wp.shape[0] - 1) + 1
    if wp[0] >= ws[0]:
        band_type += 1
    btype = {1: "lowpass", 2: "highpass", 3: "bandstop", 4: "bandpass"}[band_type]
    N, Wn = _ORDERS[ftype](wp, ws, gpass, gstop, analog=analog, fs=fs)
    return iirfilter(N, Wn, rp=gpass, rs=gstop, analog=analog, btype=btype, ftype=ftype, output=output, fs=fs)


def _notch(w0, Q, peak, fs, xp, device):
    fs = _validate_fs(fs, allow_none=False)
    b, a = _signal.iirnotch(2 * float(w0) / fs, float(Q), peak)
    return _placed(b, xp, device), _placed(a, xp, device)


def iirnotch(w0, Q, fs=2.0, *, xp=None, device=None):
    """A second-order filter that removes the frequency ``w0``."""
    return _notch(w0, Q, False, fs, xp, device)


def iirpeak(w0, Q, fs=2.0, *, xp=None, device=None):
    """A second-order filter that keeps the frequency ``w0`` only."""
    return _notch(w0, Q, True, fs, xp, device)


def iircomb(w0, Q, ftype="notch", fs=2.0, *, pass_zero=False, xp=None, device=None):
    """Notches, or peaks, at the multiples of the frequency ``w0``."""
    w0, Q = float(w0), float(Q)
    fs = _validate_fs(fs, allow_none=False)
    ftype = ftype.lower()
    if not 0 < w0 < fs / 2:
        raise ValueError(f"w0 must be between 0 and {fs / 2} (Nyquist), but given {w0}.")
    if ftype not in ("notch", "peak"):
        raise ValueError("ftype must be either notch or peak.")
    N = round(fs / w0)
    if abs(w0 - fs / N) / fs > 1e-14:
        raise ValueError("fs must be divisible by w0.")
    b, a = _signal.iircomb(N, 2 * _math.pi * w0 / fs, Q, ftype == "peak", bool(pass_zero))
    return _placed(b, xp, device), _placed(a, xp, device)


def gammatone(freq, ftype, order=None, numtaps=None, fs=None, *, xp=None, device=None):
    """A gammatone filter about ``freq``, a model of the ear."""
    freq = float(freq)
    fs = _validate_fs(2 if fs is None else fs, allow_none=False)
    ftype = ftype.lower()
    if not 0 < freq < fs / 2:
        raise ValueError(f"The frequency must be between 0 and {fs / 2} (Nyquist), but given {freq}.")
    if ftype not in ("fir", "iir"):
        raise ValueError("ftype must be either fir or iir.")
    if ftype == "fir":
        order = 4 if order is None else _operator.index(order)
        numtaps = max(int(fs * 0.015), 15) if numtaps is None else _operator.index(numtaps)
        if not 0 < order <= 24:
            raise ValueError("Invalid order: order must be > 0 and <= 24.")
        b, a = _signal.gammatone_fir(freq, order, numtaps, fs)
    else:
        if order is not None:
            _warnings.warn("order is not used for IIR gammatone filter.", stacklevel=2)
        if numtaps is not None:
            _warnings.warn("numtaps is not used for IIR gammatone filter.", stacklevel=2)
        b, a = _signal.gammatone_iir(freq, fs)
    return _placed(b, xp, device), _placed(a, xp, device)


# Frequency responses.


def findfreqs(num, den, N, kind="ba"):
    """``N`` frequencies, spaced in their logarithm, around those where an analog filter changes."""
    if kind not in ("ba", "zp"):
        raise ValueError("input must be one of {'ba', 'zp'}")
    return _signal.findfreqs(_atleast_1d(num), _atleast_1d(den), _operator.index(N), kind == "zp")


def freqs(b, a, worN=200, plot=None):
    """The frequencies and the response of an analog filter."""
    b, a = _atleast_1d(b), _atleast_1d(a)
    if worN is None:
        w = findfreqs(b, a, 200)
    elif _is_int(worN):
        w = findfreqs(b, a, worN)
    else:
        w = _atleast_1d(worN)
    h = _signal.freqs(b, a, w)
    if plot is not None:
        plot(w, h)
    return w, h


def freqs_zpk(z, p, k, worN=200):
    """As :func:`freqs`, of zeros, poles and gain."""
    z, p = _atleast_1d(z), _atleast_1d(p)
    k = _atleast_1d(k)
    if k.size > 1:
        raise ValueError("k must be a single scalar gain")
    if worN is None:
        w = findfreqs(z, p, 200, kind="zp")
    elif _is_int(worN):
        w = findfreqs(z, p, worN, kind="zp")
    else:
        w = _atleast_1d(worN)
    return w, _signal.response_zpk(z, p, k, 1j * w)


def freqz(b, a=1, worN=512, whole=False, plot=None, fs=2 * _math.pi, include_nyquist=False):
    """The frequencies and the response of a digital filter."""
    b, a = _atleast_1d(b), _atleast_1d(a)
    if a.dtype.kind in "iu":
        a = a.astype(_nm.float64)
    single = _nm.result_type(b, a) in (_nm.float32, _nm.complex64)
    fs = _validate_fs(fs, allow_none=False)
    if worN is None:
        worN = 512
    if _is_int(worN):
        N = _operator.index(worN)
        if N < 0:
            raise ValueError(f"worN must be nonnegative, got {N}")
        last = 2 * _math.pi if whole else _math.pi
        w = _nm.linspace(0, last, N, endpoint=include_nyquist and not whole, dtype=_nm.float32 if single else None)
    else:
        if isinstance(worN, complex):
            worN = worN.real
        w = _floating(_atleast_1d(worN))
        if w.dtype.kind == "c":
            w = w.real
        w = 2 * _math.pi * w / fs
    h = _signal.freqz(b, a, w)
    w = w * (fs / (2 * _math.pi))
    if plot is not None:
        plot(w, h)
    return w, h


def freqz_zpk(z, p, k, worN=512, whole=False, fs=2 * _math.pi):
    """As :func:`freqz`, of zeros, poles and gain."""
    z, p = _atleast_1d(z), _atleast_1d(p)
    single = _nm.result_type(z, p) in (_nm.float32, _nm.complex64)
    dtype = _nm.float32 if single else _nm.float64
    fs = _validate_fs(fs, allow_none=False)
    last = 2 * _math.pi if whole else _math.pi
    if worN is None:
        worN = 512
    if _is_int(worN):
        w = _nm.linspace(0, last, _operator.index(worN), endpoint=False, dtype=dtype)
    else:
        w = 2 * _math.pi * _floating(_atleast_1d(worN)) / fs
    h = _signal.response_zpk(z, p, _atleast_1d(k), _nm.exp(1j * w))
    return w * (fs / (2 * _math.pi)), h


def freqz_sos(sos, worN=512, whole=False, fs=2 * _math.pi):
    """As :func:`freqz`, of second-order sections."""
    fs = _validate_fs(fs, allow_none=False)
    sos = _nm.asarray(sos)
    if sos.ndim < 2:
        sos = sos.reshape(1, -1)
    if sos.ndim != 2:
        raise ValueError("sos array must be 2D")
    if sos.shape[1] != 6:
        raise ValueError("sos array must be shape (n_sections, 6)")
    if not _nm.all(sos[:, 3] == 1):
        raise ValueError("sos[:, 3] should be all ones")
    if sos.shape[0] == 0:
        raise ValueError("Cannot compute frequencies with no sections")
    h = 1.0
    for row in sos:
        w, one = freqz(row[:3], row[3:], worN=worN, whole=whole, fs=fs)
        h = one * h
    return w, h


def sosfreqz(*args, **kwargs):
    """The older name of :func:`freqz_sos`."""
    return freqz_sos(*args, **kwargs)


def group_delay(system, w=512, whole=False, fs=2 * _math.pi):
    """The frequencies and the group delay of a digital filter ``(b, a)``."""
    b, a = map(_atleast_1d, system)
    if w is None:
        w = 512
    fs = _validate_fs(fs, allow_none=False)
    if _is_int(w):
        w = _nm.linspace(0, (2 if whole else 1) * _math.pi, _operator.index(w), endpoint=False)
    else:
        w = 2 * _math.pi * _floating(_atleast_1d(w)) / fs
    delay, singular, near = _signal.group_delay(b, a, w)

    def listed(at):
        return ", ".join(f"{float(w[i]):.3f}" for i in at)

    if singular:
        _warnings.warn(f"The group delay is singular at frequencies [{listed(singular)}], setting to 0", stacklevel=2)
    elif near:
        _warnings.warn(f"The filter's denominator is extremely small at frequencies [{listed(near)}], around which a "
                       "singularity may be present", stacklevel=2)
    return w * (fs / (2 * _math.pi)), delay


# Partial fractions.

_RTYPES = ("max", "maximum", "min", "minimum", "avg", "mean")


def unique_roots(p, tol=1e-3, rtype="min"):
    """The roots ``p`` with those closer than ``tol`` made one, and how many each stands for."""
    unique, multiplicity = _signal.unique_roots(_atleast_1d(p).reshape(-1), tol, rtype)
    return unique, _nm.asarray(multiplicity, dtype=_nm.int64)


def residue(b, a, tol=1e-3, rtype="avg"):
    """The partial fraction expansion of ``b(s) / a(s)``."""
    return _signal.residue(_atleast_1d(b), _atleast_1d(a), tol, rtype, False)


def residuez(b, a, tol=1e-3, rtype="avg"):
    """The partial fraction expansion of ``b(z) / a(z)`` in powers of ``z**-1``."""
    return _signal.residue(_atleast_1d(b), _atleast_1d(a), tol, rtype, True)


def _invres(r, p, k, tol, rtype, inverse):
    if rtype not in _RTYPES:
        raise ValueError("`rtype` must be one of {'max', 'maximum', 'min', 'minimum', 'avg', 'mean'}")
    return _signal.invres(_atleast_1d(r), _atleast_1d(p), _atleast_1d(k), tol, inverse)


def invres(r, p, k, tol=1e-3, rtype="avg"):
    """The ``b`` and ``a`` of a partial fraction expansion of :func:`residue`."""
    return _invres(r, p, k, tol, rtype, False)


def invresz(r, p, k, tol=1e-3, rtype="avg"):
    """The ``b`` and ``a`` of a partial fraction expansion of :func:`residuez`."""
    return _invres(r, p, k, tol, rtype, True)
