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
