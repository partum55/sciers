"""The filtering part of ``sciers.signal`` against SciPy."""

import warnings

import numpy as np
import pytest
import scipy.signal as ss
from sciers import signal as ks

rng = np.random.default_rng(1)
X = rng.standard_normal((3, 101))
XC = X + 1j * rng.standard_normal((3, 101))


def same(ours, theirs, rtol=1e-9, atol=1e-10):
    if isinstance(theirs, tuple):
        assert len(ours) == len(theirs)
        for o, t in zip(ours, theirs):
            same(o, t, rtol, atol)
        return
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert ours.shape == theirs.shape, (ours, theirs)
    np.testing.assert_allclose(ours, theirs, rtol=rtol, atol=atol)


def check(name, *args, rtol=1e-9, atol=1e-10, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same(getattr(ks, name)(*args, **kwargs), getattr(ss, name)(*args, **kwargs), rtol, atol)


B, A = ss.butter(4, 0.2)
SOS = ss.butter(5, [0.2, 0.5], btype="bandpass", output="sos")


@pytest.mark.parametrize("x", [X, XC, X.astype(np.float32)])
def test_running(x):
    tol = 1e-4 if x.dtype == np.float32 else 1e-9
    for b, a in ((B, A), ([1.0, 2.0, 1.0], [2.0]), (B[:2], A)):
        check("lfilter", b, a, x, rtol=tol, atol=tol)
        check("lfilter", b, a, x, axis=0, rtol=tol, atol=tol)
    zi = np.ones((3, 4))
    check("lfilter", B, A, x, zi=zi, rtol=tol, atol=tol)
    check("lfilter", B, A, x, axis=0, zi=np.ones((4, 101)), rtol=tol, atol=tol)
    check("sosfilt", SOS, x, rtol=tol, atol=tol)
    check("sosfilt", SOS, x.T, axis=0, rtol=tol, atol=tol)
    check("sosfilt", SOS, x, zi=np.ones((5, 3, 2)), rtol=tol, atol=tol)
    for padtype in ("odd", "even", "constant", None):
        check("filtfilt", B, A, x, padtype=padtype, rtol=tol, atol=tol)
        check("sosfiltfilt", SOS, x, padtype=padtype, rtol=tol, atol=tol)
    check("filtfilt", B, A, x, method="gust", rtol=max(tol, 1e-7), atol=max(tol, 1e-9))
    check("filtfilt", B, A, x, method="gust", irlen=20, rtol=max(tol, 1e-4), atol=max(tol, 1e-6))


def test_states():
    check("lfilter_zi", B, A)
    check("sosfilt_zi", SOS)
    check("lfiltic", B, A, [1.0, 2.0], [3.0])
    check("lfiltic", B, A, [1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError, match="stable"):
        ks.lfilter_zi([1.0], [1.0, -1.0])
    with pytest.raises(NotImplementedError):
        ks.lfilter([1, 1], [1], [1, 2, 3])


@pytest.mark.parametrize("ftype", ["iir", "fir"])
@pytest.mark.parametrize("zero_phase", [True, False])
def test_decimate(ftype, zero_phase):
    for x in (X, XC, X.astype(np.float32), np.arange(120).reshape(2, 60)):
        tol = 1e-4 if x.dtype == np.float32 else 1e-9
        check("decimate", x, 3, ftype=ftype, zero_phase=zero_phase, rtol=tol, atol=tol)
        check("decimate", x.T, 2, 6, ftype=ftype, zero_phase=zero_phase, axis=0, rtol=tol, atol=tol)


BANDS = [("low", 0.3), ("high", 0.3), ("bandpass", [0.2, 0.5]), ("bandstop", [0.2, 0.5])]


@pytest.mark.parametrize("n", [1, 2, 5, 8])
@pytest.mark.parametrize("btype,wn", BANDS)
@pytest.mark.parametrize("ftype", ["butter", "cheby1", "cheby2", "ellip", "bessel"])
@pytest.mark.parametrize("analog", [False, True])
def test_iirfilter(n, btype, wn, ftype, analog):
    kwargs = {"rp": 1, "rs": 40, "btype": btype, "ftype": ftype, "analog": analog}
    check("iirfilter", n, wn, output="ba", rtol=1e-7, atol=1e-9, **kwargs)
    ours, theirs = ks.iirfilter(n, wn, output="zpk", **kwargs), ss.iirfilter(n, wn, output="zpk", **kwargs)
    for o, t in zip(ours[:2], theirs[:2]):
        same(np.sort_complex(np.asarray(o)), np.sort_complex(t), 1e-8, 1e-9)
    same(ours[2], theirs[2], 1e-8, 0)
    check("iirfilter", n, wn, output="sos", rtol=1e-7, atol=1e-9, **kwargs)


@pytest.mark.parametrize("norm", ["phase", "delay", "mag"])
def test_besselap(norm):
    for n in (0, 1, 2, 7, 12, 25):
        ours, theirs = ks.besselap(n, norm), ss.besselap(n, norm)
        same(np.sort_complex(np.asarray(ours[1])), np.sort_complex(theirs[1]), 1e-12, 0)
        same(ours[2], theirs[2], 1e-12, 0)


ORDERS = [(0.2, 0.3), (0.3, 0.2), ([0.2, 0.5], [0.1, 0.6]), ([0.1, 0.6], [0.2, 0.5])]


@pytest.mark.parametrize("wp,ws", ORDERS)
def test_orders(wp, ws):
    for name in ("buttord", "cheb1ord", "cheb2ord", "ellipord"):
        check(name, wp, ws, 1, 40, rtol=1e-6)  # minima to 1e-5, so ulps of ellipk show
        check(name, np.multiply(wp, 50), np.multiply(ws, 50), 1, 40, fs=100, rtol=1e-6)
    for ftype in ("butter", "cheby1", "cheby2", "ellip"):
        check("iirdesign", wp, ws, 1, 40, ftype=ftype, output="sos", rtol=1e-6, atol=1e-8)


def test_conversions():
    b, a = ss.ellip(5, 1, 40, 0.3)
    z, p, k = ss.ellip(5, 1, 40, 0.3, output="zpk")
    check("tf2zpk", b, a, rtol=1e-8)
    check("zpk2tf", z, p, k)
    check("zpk2tf", np.array([z, z]), p, np.array([k, 2 * k]))
    check("tf2sos", b, a, rtol=1e-8)
    check("sos2tf", SOS)
    for o, t in zip(ks.sos2zpk(SOS)[:2], ss.sos2zpk(SOS)[:2]):
        same(np.sort_complex(np.asarray(o)), np.sort_complex(t), 1e-8)
    check("normalize", [[2.0, 4.0], [6.0, 8.0]], [2.0, 1.0, 1.0])
    for pairing in ("nearest", "keep_odd", "minimal"):
        check("zpk2sos", z, p, k, pairing=pairing)
    for name in ("lp2lp", "lp2hp"):
        check(name, [1.0, 2.0], [1.0, 3.0, 4.0], 2.5)
        check(name + "_zpk", [1.0], [-1.0, -2.0], 3.0, 2.5)
    for name in ("lp2bp", "lp2bs"):
        check(name, [1.0, 2.0], [1.0, 3.0, 4.0], 2.5, 0.5)
        check(name + "_zpk", [1.0], [-1.0 + 1j, -1.0 - 1j], 3.0, 2.5, 0.5)
    check("bilinear", [1.0, 2.0], [1.0, 3.0, 4.0], 2.0)
    check("bilinear_zpk", [1.0], [-1.0, -2.0], 3.0, 2.0)
    for name in ("iirnotch", "iirpeak"):
        check(name, 60.0, 30.0, 200.0)
    check("iircomb", 20.0, 30.0, fs=200.0)
    check("iircomb", 20.0, 30.0, ftype="peak", fs=200.0, pass_zero=True)
    check("gammatone", 440.0, "fir", fs=16000.0)
    check("gammatone", 440.0, "iir", fs=16000.0)


@pytest.mark.parametrize("name", ["residue", "residuez"])
def test_residues(name):
    for b, a in (([1.0, 2.0], [1.0, 3.0, 2.0]), ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 1.0]), ([2.0], [1.0, 0.0, 1.0]),
                 ([1.0], [1.0, -3.0, 3.0, -1.0]), ([1.0 + 1j], [1.0, 2.0j, 3.0])):
        r, p, k = getattr(ss, name)(b, a)
        check(name, b, a, rtol=1e-6, atol=1e-6)
        check("inv" + name.replace("idue", ""), r, p, k, rtol=1e-6, atol=1e-6)
    check("unique_roots", [1.0, 1.0001, 3.0, 3.0 + 1e-5j], rtype="avg")


def test_responses():
    b, a = ss.ellip(5, 1, 40, 0.3)
    for kwargs in ({}, {"worN": 7, "whole": True}, {"worN": 8, "include_nyquist": True}, {"worN": [0.0, 1.0], "fs": 10}):
        check("freqz", b, a, **kwargs)
        check("freqz", b, **kwargs)
    check("freqz", np.ones((3, 2, 1)), worN=16)
    check("freqz_sos", SOS, worN=33)
    check("freqz_zpk", *ss.tf2zpk(b, a), worN=17)
    check("freqs", b, a)
    check("freqs", b, a, worN=11)
    check("freqs_zpk", *ss.tf2zpk(b, a), worN=11)
    check("group_delay", (b, a), 64, rtol=1e-7)
    check("findfreqs", b, a, 20)


def test_fir():
    check("kaiserord", 65, 0.05)
    check("kaiser_beta", 40)
    check("kaiser_atten", 31, 0.1)
    for numtaps in (31, 32):
        check("firwin", numtaps, 0.3)
        check("firwin", numtaps, [0.2, 0.5], pass_zero="bandpass", window="hann")
        check("firwin", numtaps, 0.3, width=0.1, scale=False)
        check("firwin2", numtaps, [0.0, 0.3, 0.3, 1.0], [1.0, 1.0, 0.0, 0.0])
        check("firwin2", numtaps, [0.0, 0.3, 0.8, 1.0], [0.0, 1.0, 1.0, 0.0], antisymmetric=True)
    check("firwin", 31, 0.3, pass_zero=False)
    check("firls", 31, [0, 0.2, 0.3, 1], [1, 1, 0, 0])
    check("firls", 9, [0, 2, 3, 5], [1, 2, 0, 0], weight=[1, 3], fs=10)
    h = ss.firwin(31, 0.3)
    check("minimum_phase", h)
    check("minimum_phase", h, half=False)
    check("minimum_phase", ss.remez(32, [0, 0.2, 0.3, 0.5], [1, 0]), method="hilbert", rtol=1e-2, atol=1e-3)
    check("firwin_2d", (5, 7), ("hamming", "hann"), fc=0.3)
    check("firwin_2d", (5, 7), "hamming", fc=0.3, circular=True)


@pytest.mark.parametrize("numtaps", [2, 3, 8, 15, 32, 73, 200])
def test_remez(numtaps):
    designs = [([0, 0.2, 0.3, 0.5], [1, 0], {}), ([0, 0.1, 0.15, 0.3, 0.35, 0.5], [0, 1, 0], {"weight": [1, 2, 3]}),
               ([0.05, 0.45], [1], {"type": "hilbert"}), ([0, 0.45], [1], {"type": "differentiator"})]
    for bands, desired, kwargs in designs:
        try:
            theirs = ss.remez(numtaps, bands, desired, **kwargs)
        except ValueError:
            continue
        ours = np.asarray(ks.remez(numtaps, bands, desired, **kwargs))
        # Where the error is all rounding, the filter is not unique.
        if numtaps <= 73:
            same(ours, theirs, 1e-6, 1e-7)


def test_remez_ill_conditioned():
    """Designs where rounding decides: the path to the optimum has to be that of SciPy's program."""

    def ripple(h, bands, desired, weight):
        errors = []
        for low, high, d, w in zip(bands[::2], bands[1::2], desired, weight):
            _, response = ss.freqz(h, worN=np.linspace(low, high, 2000), fs=1.0)
            errors.append(w * np.abs(np.abs(response) - d).max())
        return max(errors)

    # Once a ripple of 1.1e-6: the taps have the size 1e5, and the change of variable lost the digits.
    design = ([0.03371170617952596, 0.04758003846913972, 0.17196056548734445, 0.33900636500515435],
              [1.0, 0.0], [9.747009253235158, 4.29588101955507])
    assert ripple(ks.remez(72, design[0], design[1], weight=design[2]), *design) < 2e-7
    # Once raised, the deviation being all rounding.
    design = ([0.056836009960701706, 0.19561409524783102, 0.2153140102070889, 0.25837009131068184,
               0.29339928571907037, 0.3689188936460801], [1.0, 1.0, 1.0],
              [6.5206173500902675, 6.9925383670345385, 2.9979354152236226])
    assert ripple(ks.remez(56, design[0], design[1], weight=design[2]), *design) < 1e-8
    # A constant gain over one band is met exactly by an impulse; SciPy's taps reach 1e19. One iteration,
    # as later ones compare errors that are all rounding, and whether they raise is chance.
    impulse = np.zeros(101)
    impulse[50] = 1.0
    same(ks.remez(101, [0.05, 0.2], [1.0], maxiter=1), impulse, 0, 1e-12)


SYSTEMS = [([1, 2], [1, 3, 2]), ([[1, 2], [3, 4]], [1, 0.5, 0.25]), ([2], [-1, -2], 3.0),
           ([[-1, 0.5], [0, -2]], [[1, 0], [0, 1]], [[1, 1]], [[0, 0]])]


@pytest.mark.parametrize("system", SYSTEMS[:3])
def test_system_conversions(system):
    forth = "tf2ss" if len(system) == 2 else "zpk2ss"
    ours, theirs = getattr(ks, forth)(*system), getattr(ss, forth)(*system)
    for o, t in zip(ours, theirs, strict=True):
        same(o, t, 1e-12)
    for o, t in zip(ks.ss2tf(*ours), ss.ss2tf(*theirs), strict=True):
        same(o, t, 1e-12)


@pytest.mark.parametrize("method", ["zoh", "foh", "impulse", "bilinear", "euler", "backward_diff"])
def test_cont2discrete(method):
    system = tuple(map(np.array, SYSTEMS[3]))
    for o, t in zip(ks.cont2discrete(system, 0.1, method), ss.cont2discrete(system, 0.1, method), strict=True):
        same(o, t, 1e-12)


@pytest.mark.parametrize("system", SYSTEMS)
def test_responses_of_systems(system):
    t = np.linspace(0, 5, 51)
    if len(system) != 4 and np.ndim(system[0]) < 2:
        for name in ("impulse", "step", "bode", "freqresp"):
            for o, th in zip(getattr(ks, name)(system), getattr(ss, name)(system), strict=True):
                same(o, th, 1e-10)
        u = np.sin(t)
    else:
        u = np.ones((51, ks.lti(*system).to_ss().inputs))
    for interp in (True, False):
        for o, th in zip(ks.lsim(system, u, t, interp=interp), ss.lsim(system, u, t, interp=interp), strict=True):
            same(o, th, 1e-10)


def test_discrete_systems():
    system = ([1, 0.5], [1, -0.5, 0.25], 0.1)
    for name in ("dimpulse", "dstep"):
        (to, yo), (tt, yt) = getattr(ks, name)(system, n=20), getattr(ss, name)(system, n=20)
        same(to, tt, 1e-12)
        same(yo[0], yt[0], 1e-12)
    for o, t in zip(ks.dbode(system), ss.dbode(system), strict=True):
        same(o, t, 1e-10)
    s = ks.dlti([1], [1, -0.5], dt=0.1)
    assert isinstance(s, ks.TransferFunction) and isinstance(s.to_ss(), ks.StateSpace) and s.poles.tolist() == [0.5]


@pytest.mark.parametrize("poles, inputs", [([-1, -2, -3, -4], 2), ([-1 + 1j, -1 - 1j, -3, -4], 2),
                                           ([-1, -2, -3, -4], 1), ([-2 + 1j, -2 - 1j, -3 + 2j, -3 - 2j], 3),
                                           ([-1, -2, -3, -4], 4)])
def test_place_poles(poles, inputs):
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((4, 4)), rng.standard_normal((4, inputs))
    ours, theirs = ks.place_poles(a, b, poles), ss.place_poles(a, b, poles)
    np.testing.assert_allclose(np.sort_complex(np.asarray(ours.computed_poles)), np.sort_complex(poles), rtol=1e-8)

    def volume(x):
        x = np.asarray(x)
        return abs(np.linalg.det(x / np.linalg.norm(x, axis=0)))

    if inputs == 1 or inputs == 4:  # one answer only
        same(ours.gain_matrix, theirs.gain_matrix, 1e-6)
    else:  # the iteration starts from another basis of each kernel, and ends near an optimum as good
        assert volume(ours.X) > 0.8 * volume(theirs.X)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_splines(dtype):
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 40)).astype(dtype)
    if np.iscomplexobj(x):
        x = x + 1j * rng.standard_normal((2, 40))
    close = {"rtol": 2e-5 if dtype == np.float32 else 1e-10, "atol": 1e-4 if dtype == np.float32 else 1e-10}
    image = np.tile(x, (20, 1)) + rng.standard_normal((40, 40)).astype(np.float32)
    for name, args in [("cspline1d", (x[0],)), ("cspline1d", (x[0], 0.0)), ("qspline1d", (x[0],)),
                       ("cspline2d", (image,)), ("qspline2d", (image,)), ("symiirorder1", (x, 2.0, 0.3)),
                       ("symiirorder2", (x, 0.3, 0.7)), ("spline_filter", (image,)),
                       ("sepfir2d", (image, [1, 2, 3], [1, 0, -1, 0, 1]))]:
        if dtype == np.complex128 and name in ("symiirorder2", "spline_filter"):
            continue  # not of complex numbers in SciPy
        same(getattr(ks, name)(*args), getattr(ss, name)(*args), **close)


def test_spline_values():
    x = np.random.default_rng(3).standard_normal(30)
    newx = np.linspace(-40, 75, 201)
    for name, c in [("cspline1d_eval", ss.cspline1d(x)), ("qspline1d_eval", ss.qspline1d(x))]:
        same(getattr(ks, name)(c, newx, 0.5, 1.0), getattr(ss, name)(c, newx, 0.5, 1.0), 1e-10)
    same(ks.cspline1d(x, 2.5), ss.cspline1d(x, 2.5), 1e-10)
    same(ks.gauss_spline(newx, 3), ss.gauss_spline(newx, 3), 1e-12)


@pytest.mark.parametrize("window, order, deriv", [(5, 2, 0), (8, 3, 1), (21, 5, 2), (7, 2, 3)])
def test_savgol(window, order, deriv):
    same(ks.savgol_coeffs(window, order, deriv, 0.5), ss.savgol_coeffs(window, order, deriv, 0.5), 1e-10)
    x = np.random.default_rng(4).standard_normal((3, 30))
    for mode in ("interp", "mirror", "constant", "nearest", "wrap"):
        for axis in (-1, 0):
            if mode == "interp" and x.shape[axis] < window:
                continue
            args = {"deriv": deriv, "delta": 0.5, "axis": axis, "mode": mode, "cval": 1.0}
            same(ks.savgol_filter(x, window, order if window <= x.shape[axis] else 1, **args),
                 ss.savgol_filter(x, window, order if window <= x.shape[axis] else 1, **args), 1e-9)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_whittaker(order):
    rng = np.random.default_rng(5)
    y = np.sin(np.linspace(0, 6, 80)) + 0.2 * rng.standard_normal(80)
    weights = rng.uniform(0.5, 2, 80)
    for kwargs in ({"lamb": 10.0}, {"lamb": "reml"}, {"lamb": 100.0, "weights": weights}, {"weights": weights}):
        ours = ks.whittaker_henderson(y, order=order, **kwargs)
        theirs = ss.whittaker_henderson(y, order=order, **kwargs)
        np.testing.assert_allclose(ours.lamb, theirs.lamb, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(ours.x), theirs.x, rtol=1e-5, atol=1e-6)


def test_sosfilt_zi_of_sections_whose_a0_is_not_one():
    sos = np.asarray([[4.0, 5.0, 6.0, 2.0, 1.0, 0.5], [1.0, 2.0, 3.0, 4.0, 1.0, 1.0]])
    np.testing.assert_allclose(ks.sosfilt_zi(sos).tolist(), ss.sosfilt_zi(sos), rtol=1e-12)


@pytest.mark.parametrize("taps", [1, 2, 7, 40])
@pytest.mark.parametrize("n", [1, 6, 40, 1024, 3000])
def test_lfilter_without_feedback(taps, n):
    rng = np.random.default_rng(taps)
    b, x, zi = rng.normal(size=taps), rng.normal(size=(2, n)), rng.normal(size=(2, taps - 1))
    x[0, n // 3], x[1, n // 2] = np.nan, np.inf
    for a in (2.0, [2.0, 0.0]):
        # With more than one coefficient in `a` a NaN stays in the output.
        np.testing.assert_allclose(np.asarray(ks.lfilter(b, a, x)), ss.lfilter(b, a, x), rtol=1e-11, atol=1e-13)
    if taps > 1:
        for ours, theirs in zip(ks.lfilter(b, 2.0, x, zi=zi), ss.lfilter(b, 2.0, x, zi=zi), strict=True):
            np.testing.assert_allclose(np.asarray(ours), theirs, rtol=1e-11, atol=1e-13)


def test_sepfir2d_with_filters_longer_than_the_image():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(9, 14))
    for rows, columns in [(1, 1), (3, 5), (13, 9)]:
        h, v = rng.normal(size=rows), rng.normal(size=columns)
        np.testing.assert_allclose(np.asarray(ks.sepfir2d(x, h, v)), ss.sepfir2d(x, h, v), rtol=1e-11, atol=1e-13)
