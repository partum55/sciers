"""The spectra, peaks and waveforms of ``sciers.signal`` against ``scipy.signal``."""

import copy
import pickle
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.signal as ss
import scipy.signal as sp

RNG = np.random.default_rng(3)
NOISE = RNG.normal(size=400)
STEPS = RNG.integers(0, 4, 300).astype(float)  # plateaus and ties
T = np.linspace(-3, 7, 101)


def close(ours, theirs, tol=1e-12):
    if isinstance(theirs, dict):
        assert list(ours) == list(theirs)
        ours, theirs = tuple(ours.values()), tuple(theirs.values())
    if isinstance(theirs, tuple | list):
        assert len(ours) == len(theirs)
        for a, b in zip(ours, theirs, strict=True):
            close(a, b, tol)
        return
    a, b = np.asarray(ours), np.asarray(theirs)
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol)


def both(name, *args, tol=1e-12, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        close(getattr(ss, name)(*args, **kwargs), getattr(sp, name)(*args, **kwargs), tol)


PEAKS = [{}, {"height": 0}, {"height": (None, 1)}, {"threshold": (0.1, 2)}, {"distance": 7.5}, {"prominence": 1},
         {"width": (2, 20), "rel_height": 0.8}, {"wlen": 9.5, "prominence": (None, None), "width": 0},
         {"plateau_size": (1, 2)}, {"height": np.sin(np.arange(400)), "distance": 3, "prominence": 0.5, "width": 1}]


@pytest.mark.parametrize("conditions", PEAKS)
def test_find_peaks(conditions):
    both("find_peaks", NOISE, **conditions)
    if "height" not in conditions or np.ndim(conditions["height"]) == 0:
        both("find_peaks", STEPS, **{k: v for k, v in conditions.items() if k != "distance"})


def test_prominences_and_widths():
    peaks = sp.find_peaks(NOISE)[0]
    for wlen in (None, 11):
        both("peak_prominences", NOISE, peaks, wlen)
        both("peak_widths", NOISE, peaks, 0.7, wlen=wlen)
    both("peak_widths", NOISE, peaks, prominence_data=sp.peak_prominences(NOISE, peaks))
    with pytest.warns(ss._spectral.PeakPropertyWarning, match="prominence of 0"):
        ss.peak_prominences([1, 0, 2], [1])
    with pytest.raises(ValueError, match="peak -1 is not a valid index"):
        ss.peak_prominences(NOISE, [-1])
    with pytest.raises(TypeError, match="cannot safely cast"):
        ss.peak_widths(NOISE, [1.5])


@pytest.mark.parametrize("name", ["argrelmin", "argrelmax"])
@pytest.mark.parametrize("mode", ["clip", "wrap"])
def test_argrel(name, mode):
    data = RNG.integers(0, 9, (7, 8, 3))
    for axis, order in ((0, 1), (1, 2), (-1, 1)):
        both(name, data, axis=axis, order=order, mode=mode)
    both("argrelextrema", STEPS, np.greater_equal, order=2, mode=mode)


def test_argrelextrema_errors():
    with pytest.raises(ZeroDivisionError):
        ss.argrelextrema(NOISE, lambda a, b: 1 / 0)
    with pytest.raises(ValueError, match="Order"):
        ss.argrelmax(NOISE, order=0)


def test_find_peaks_cwt():
    x = np.exp(-((np.arange(500) - np.array([[60], [200], [390]])) / 9) ** 2).sum(0) + 0.05 * NOISE[:1].repeat(500)
    x += 0.02 * RNG.normal(size=500)
    both("find_peaks_cwt", x, np.arange(1, 20))
    both("find_peaks_cwt", x, [2.5, 4.0, 8.0], min_snr=0.5, window_size=30, noise_perc=25)
    both("find_peaks_cwt", x, np.arange(2, 9), wavelet=lambda n, w: np.hanning(int(n)), gap_thresh=2)
    with pytest.raises(NotImplementedError):
        ss.find_peaks_cwt(x, [3], wavelet=lambda n, w: np.ones(int(n), complex))


@pytest.mark.parametrize("method", ["linear", "quadratic", "logarithmic", "hyperbolic"])
def test_chirp(method):
    for dtype in (np.float64, np.float32):
        t = T.astype(dtype)
        for f1, vertex_zero, complex_ in ((7, True, False), (7, False, True), (2, True, False)):
            both("chirp", t, 2, 5, f1, method=method, phi=30, vertex_zero=vertex_zero, complex=complex_,
                 tol=1e-12 if dtype == np.float64 else 1e-3)  # SciPy computes the phase of float32 times in float32
    both("chirp", 0.5, 2, 5, 7, method=method)


@pytest.mark.parametrize("name", ["sawtooth", "square"])
def test_periodic(name):
    for dtype in (np.float64, np.float32, np.int64):
        t = (7 * T).astype(dtype)
        for p in (0, 0.3, 1, 1.5):
            both(name, t, p)
    both(name, T, np.linspace(0, 1, T.size))


def test_other_waveforms():
    both("gausspulse", T / 3, fc=2, retquad=True, retenv=True)
    both("gausspulse", T / 3, fc=2, retenv=True)
    assert ss.gausspulse("cutoff", fc=5) == sp.gausspulse("cutoff", fc=5)
    both("sweep_poly", T, [0.025, -0.36, 1.25, 2.0], phi=10)
    both("sweep_poly", T, np.poly1d([1.0, 0.0, 1.0]))
    for args in ((7,), (7, 2), (7, "mid"), ((3, 4), (1, 2)), ((4, 4), "mid"), ((3, 3), 2)):
        both("unit_impulse", *args)
    both("unit_impulse", 5, 3, dtype=int)


@pytest.mark.parametrize("nbits", [2, 5, 8, 13])
def test_max_len_seq(nbits):
    both("max_len_seq", nbits)
    both("max_len_seq", nbits, state=[1] + [0] * (nbits - 1), length=3 * nbits + 1)
    both("max_len_seq", nbits, taps=[1, 1, nbits], length=40)


def test_vectorstrength():
    events = RNG.uniform(0, 30, 50)
    both("vectorstrength", events, 2.5)
    both("vectorstrength", events, [1.0, 2.0, 7.5])
    with pytest.raises(ValueError, match="periods must be positive"):
        ss.vectorstrength(events, 0)


@pytest.mark.parametrize("m", [None, 5, 97])
@pytest.mark.parametrize(("w", "a"), [(None, 1), (None, 0.9j), (0.999 + 0.045j, 1.1)])
def test_czt(m, w, a):
    x = RNG.normal(size=(3, 40, 2)) + 1j * RNG.normal(size=(3, 40, 2))
    both("czt", x, m=m, w=w, a=a, axis=1, tol=1e-9)
    both("czt_points", m or 8, w=w, a=a)


def test_zoom_fft():
    x = RNG.normal(size=(2, 90))
    both("zoom_fft", x, 0.7, tol=1e-9)
    both("zoom_fft", x, [0.2, 0.9], m=31, fs=3, endpoint=True, tol=1e-9)
    for transform in (ss.CZT(90, 7), ss.ZoomFFT(90, [0.1, 0.4], 7)):
        for other in (copy.copy(transform), pickle.loads(pickle.dumps(transform))):
            close(other(x), np.asarray(transform(x)))
        close(transform.points(), np.asarray(ss.czt_points(7, transform.w, transform.a)))
    with pytest.raises(ValueError, match="CZT defined for length 90"):
        transform(x[:, :5])
    assert ss.czt(nm.zeros((0, 4))).shape == (0, 4)


@pytest.mark.parametrize("normalize", [False, True, "amplitude"])
@pytest.mark.parametrize("floating_mean", [False, True])
def test_lombscargle(normalize, floating_mean):
    t = np.sort(RNG.uniform(0, 20, 120))
    y = 2 * np.sin(3 * t + 1) + 0.5 + RNG.normal(size=120)
    freqs = np.linspace(0.1, 9, 700)  # enough for several threads
    kwargs = {"normalize": normalize, "floating_mean": floating_mean, "tol": 1e-9}
    both("lombscargle", t, y, freqs, **kwargs)
    both("lombscargle", t, y, freqs[:1], weights=RNG.uniform(0, 1, 120), **kwargs)


# The spectra of segments, and short-time transforms.

SIGNAL = RNG.normal(size=(2, 300))
OTHER = RNG.normal(size=260)
COMPLEX = RNG.normal(size=200) + 1j * RNG.normal(size=200)

WELCH = [{}, {"nperseg": 64}, {"nperseg": 63, "noverlap": 10, "nfft": 128}, {"window": ("tukey", 0.25), "nperseg": 50},
         {"window": np.hamming(33), "scaling": "spectrum"}, {"nperseg": 64, "average": "median"},
         {"nperseg": 64, "detrend": False, "return_onesided": False}, {"nperseg": 75, "detrend": "linear"},
         {"nperseg": 64, "detrend": lambda d: d - d[..., :1], "fs": 10.0}, {"nperseg": 1000},
         {"nperseg": 32, "noverlap": -7}]


@pytest.mark.parametrize("options", WELCH)
def test_welch_and_csd(options):
    both("welch", SIGNAL, tol=1e-11, **options)
    both("welch", SIGNAL.T, axis=0, tol=1e-11, **options)
    both("csd", SIGNAL, SIGNAL[0, ::-1], tol=1e-11, **options)
    both("csd", SIGNAL[0], OTHER, tol=1e-11, **options)
    both("welch", COMPLEX, tol=1e-11, **options)


def test_welch_dtypes_and_empty():
    for x in (SIGNAL[0].astype(np.float32), COMPLEX.astype(np.complex64), np.arange(40)):
        both("welch", x, nperseg=16, tol=1e-5)
        both("csd", x, x[::-1], nperseg=16, tol=1e-5)
    both("welch", np.zeros((3, 0)))
    both("csd", np.zeros(0), np.ones(4))


@pytest.mark.parametrize("options", [{}, {"window": "hann", "nfft": 512}, {"nfft": 100, "scaling": "spectrum"},
                                     {"detrend": False, "fs": 5.0}])
def test_periodogram(options):
    both("periodogram", SIGNAL, tol=1e-11, **options)


def test_coherence():
    both("coherence", SIGNAL[0], OTHER, nperseg=64, tol=1e-10)
    both("coherence", SIGNAL[0], SIGNAL[1], fs=3.0, tol=1e-10)


@pytest.mark.parametrize("mode", ["psd", "complex", "magnitude", "angle", "phase"])
def test_spectrogram(mode):
    both("spectrogram", SIGNAL, mode=mode, tol=1e-10)
    both("spectrogram", SIGNAL.T, mode=mode, axis=0, nperseg=64, nfft=96, tol=1e-10)


STFT = [{}, {"nperseg": 64, "noverlap": 48}, {"nperseg": 63, "nfft": 80, "boundary": "even", "padded": False},
        {"nperseg": 32, "boundary": "odd", "scaling": "psd", "fs": 4.0}, {"boundary": "constant", "nperseg": 40},
        {"boundary": None, "detrend": "constant", "nperseg": 32},
        {"nperseg": 32, "detrend": lambda d: d - d[..., :1]}, {"nperseg": 32, "return_onesided": False},
        {"nperseg": 32, "noverlap": -5}]


@pytest.mark.parametrize("options", STFT)
def test_stft_and_istft(options):
    both("stft", SIGNAL, tol=1e-11, **options)
    both("stft", SIGNAL.T, axis=0, tol=1e-11, **options)
    _, _, z = sp.stft(SIGNAL, **options)
    inverse = {k: options[k] for k in ("fs", "nperseg", "noverlap", "nfft", "scaling") if k in options}
    inverse["input_onesided"] = options.get("return_onesided", True)
    inverse["boundary"] = options.get("boundary", "zeros") is not None
    both("istft", z, tol=1e-11, **inverse)
    both("istft", z[0].T, time_axis=0, freq_axis=1, tol=1e-11, **inverse)


def test_istft_warns_of_nola():
    z = sp.stft(SIGNAL[0], noverlap=0)[2]
    with pytest.warns(UserWarning, match="NOLA condition failed"):
        ss.istft(z, noverlap=0)


@pytest.mark.parametrize("window, nperseg, noverlap", [("boxcar", 10, 0), ("hann", 256, 128), ("hann", 256, 37),
                                                       (("tukey", 0.5), 101, 30), ("bartlett", 51, 26),
                                                       (np.ones(9), 9, 4)])
def test_check_cola_nola(window, nperseg, noverlap):
    assert ss.check_COLA(window, nperseg, noverlap) == sp.check_COLA(window, nperseg, noverlap)
    assert ss.check_NOLA(window, nperseg, noverlap) == sp.check_NOLA(window, nperseg, noverlap)


HANN = sp.get_window("hann", 16)


def stfts(*args, **kwargs):
    return ss.ShortTimeFFT(*args, **kwargs), sp.ShortTimeFFT(*args, **kwargs)


@pytest.mark.parametrize("options", [{}, {"mfft": 24, "scale_to": "magnitude"}, {"fft_mode": "twosided"},
                                     {"fft_mode": "centered", "mfft": 17, "phase_shift": None},
                                     {"fft_mode": "onesided2X", "scale_to": "psd", "phase_shift": -3}])
@pytest.mark.parametrize("hop", [3, 8])
def test_short_time_fft(options, hop):
    ours, theirs = stfts(HANN, hop, 8.0, **options)
    close(ours.win, theirs.win)
    close(ours.dual_win, theirs.dual_win)
    for name in ("k_min", "p_min", "lower_border_end", "f_pts", "delta_t", "delta_f", "fac_magnitude", "fac_psd"):
        np.testing.assert_allclose(getattr(ours, name), getattr(theirs, name), rtol=1e-14, err_msg=name)
    for name in ("k_max", "p_max", "upper_border_begin"):
        assert getattr(ours, name)(101) == getattr(theirs, name)(101), name
    close(ours.f, theirs.f)
    close(ours.t(101), theirs.t(101))
    for padding in ("zeros", "edge", "even", "odd"):
        close(ours.stft(SIGNAL[:, :101], padding=padding), theirs.stft(SIGNAL[:, :101], padding=padding), 1e-11)
    z = theirs.stft(SIGNAL.T, axis=0)
    close(ours.stft(SIGNAL.T, axis=0), z, 1e-11)
    close(ours.istft(z, k1=300, f_axis=0, t_axis=2), theirs.istft(z, k1=300, f_axis=0, t_axis=2), 1e-11)
    close(ours.istft(z[:, 0], 5, 60), theirs.istft(z[:, 0], 5, 60), 1e-11)
    close(ours.spectrogram(SIGNAL), theirs.spectrogram(SIGNAL), 1e-11)
    close(ours.spectrogram(SIGNAL[0], SIGNAL[1], "linear", p0=1, p1=20, k_offset=2),
          theirs.spectrogram(SIGNAL[0], SIGNAL[1], "linear", p0=1, p1=20, k_offset=2), 1e-11)
    close(ours.stft_detrend(SIGNAL, lambda d: d - d.mean()), theirs.stft_detrend(SIGNAL, lambda d: d - d.mean()),
          1e-11)


def test_short_time_fft_constructors():
    for name, args in (("from_window", ("hamming", 2.0, 32, 20)), ("from_dual", (HANN, 4, 2.0)),
                       ("from_win_equals_dual", (HANN, 4, 2.0))):
        ours, theirs = (getattr(c, name)(*args) for c in (ss.ShortTimeFFT, sp.ShortTimeFFT))
        close(ours.win, theirs.win)
        close(ours.dual_win, theirs.dual_win)
        assert ours.hop == theirs.hop
    ours, theirs = (c.from_win_equals_dual(HANN, 4, 2.0, scale_to="unitary") for c in (ss.ShortTimeFFT,
                                                                                      sp.ShortTimeFFT))
    close(ours.win, theirs.win)
    assert ours.scaling == theirs.scaling == "unitary"
    for scaled in (True, False):
        close(ss.closest_STFT_dual_window(HANN, 4, scaled=scaled),
              sp.closest_STFT_dual_window(HANN, 4, scaled=scaled))


def test_short_time_fft_refuses():
    with pytest.raises(ValueError, match="hop=0"):
        ss.ShortTimeFFT(HANN, 0, 1.0)
    with pytest.raises(ValueError, match="not invertible"):
        ss.ShortTimeFFT(HANN, 16, 1.0).istft(np.zeros((9, 4), complex))
    with pytest.raises(ValueError, match="Complex-valued"):
        ss.ShortTimeFFT(HANN, 4, 1.0).stft(COMPLEX)


def test_prominences_with_nan_and_bad_peaks():
    x = STEPS.copy()
    x[[40, 41, 170]] = np.nan
    peaks = sp.argrelmax(x)[0]
    for wlen in (None, 2, 7, 50):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a, b = ss.peak_prominences(x, peaks, wlen), sp.peak_prominences(x, peaks, wlen)
            close(a, b)
            close(ss.peak_widths(x, peaks, 0.4, a), sp.peak_widths(x, peaks, 0.4, b))
    for bad in ([300], [5, -1, 400]):
        with pytest.raises(ValueError, match=f"peak {bad[0] if bad[0] > 200 else -1} is not a valid index"):
            ss.peak_prominences(x, bad)
