"""The windows, convolutions, filters of neighbourhoods and resampling of ``sciers.signal`` against SciPy."""

import inspect
import warnings

import numpy as np
import pytest
import sciers.signal as so
import sciers.signal.windows as sow
import scipy.signal as sp
import scipy.signal.windows as spw

rng = np.random.default_rng(5)


def close(ours, theirs, tol=1e-12, dtype=True):
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert ours.shape == theirs.shape
    if dtype:
        assert ours.dtype == theirs.dtype
    if theirs.size:
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=tol * max(1, np.abs(theirs).max()))


def random(shape, dtype):
    x = rng.standard_normal(shape) * 10
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def test_names_and_signatures():
    for ours, theirs in [(so._base, sp), (sow, spw)]:
        for name in ours.__all__:
            a, b = (inspect.signature(getattr(m, name)).parameters.values() for m in (ours, theirs))
            assert [(p.name, p.kind, p.default) for p in a] == [(p.name, p.kind, p.default) for p in b], name
    assert set(sow.__all__) == set(spw.__all__)


PARAMETERS = {
    "tukey": [(), (0.0,), (0.3,), (1.0,)],
    "kaiser": [(0.0,), (8.6,)],
    "kaiser_bessel_derived": [(4.0,)],
    "gaussian": [(3.0,)],
    "general_gaussian": [(1.5, 4.0)],
    "general_hamming": [(0.7,)],
    "general_cosine": [([0.3, 0.5, 0.2],)],
    "chebwin": [(50.0,), (100.0,)],
    "exponential": [(), (None, 3.0)],
    "taylor": [(), (6, 40, False)],
    "dpss": [(2.5,), (3.0, 4)],
}


@pytest.mark.parametrize("name", [n for n in sow.__all__ if n != "get_window"])
def test_windows(name):
    for args in PARAMETERS.get(name, [()]):
        for M in [0, 1, 2, 3, 8, 9, 64, 101]:
            for sym in [True, False]:
                kw = {"sym": sym}
                if name == "kaiser_bessel_derived" and (not sym or M % 2):
                    continue
                if name == "dpss" and 1 < M <= 2 * args[0]:  # NW must be less than M / 2
                    continue
                close(getattr(sow, name)(M, *args, **kw), getattr(spw, name)(M, *args, **kw), 1e-9)


def test_dpss_options():
    for norm in [2, "approximate", "subsample"]:
        for M in [31, 32, 200]:
            ours, a = sow.dpss(M, 3, 5, norm=norm, return_ratios=True)
            theirs, b = spw.dpss(M, 3, 5, norm=norm, return_ratios=True)
            close(ours, theirs, 1e-9)
            close(a, b, 1e-9)


def test_get_window():
    for window in ["hann", "hann_symmetric", ("kaiser", 4.0), 4.0, ("general_cosine", [1, 0.5]), ("dpss", 3),
                   ("exponential", None, 2.0), ("tukey_periodic", 0.2), "taylor", ("chebwin", 80)]:
        for fftbins in [True, False]:
            close(so.get_window(window, 24, fftbins), sp.get_window(window, 24, fftbins), 1e-9)
    for window in ["nope", "kaiser", ("hann", 1), (1, 2), [1]]:
        with pytest.raises(ValueError):
            so.get_window(window, 8)


SHAPES = [((8,), (3,)), ((3,), (8,)), ((20,), (20,)), ((500,), (31,)), ((6, 7), (3, 2)), ((5, 4, 6), (2, 3, 2)),
          ((40, 50), (9, 4))]
DTYPES = [np.float64, np.float32, np.complex128, np.complex64, np.int32, np.uint8]


@pytest.mark.parametrize("shapes", SHAPES, ids=str)
@pytest.mark.parametrize("dtype", DTYPES)
def test_convolve_and_correlate(shapes, dtype):
    x, h = (np.abs(random(s, dtype)) if dtype == np.uint8 else random(s, dtype) for s in shapes)
    tol = 2e-5 if dtype in (np.float32, np.complex64) else 1e-11
    for mode in ["full", "same", "valid"]:
        for name in ["convolve", "correlate"]:
            for method in ["direct", "fft", "auto"]:
                try:
                    theirs = getattr(sp, name)(x, h, mode, method)
                except ValueError:
                    with pytest.raises(ValueError):
                        getattr(so, name)(x, h, mode, method)
                    continue
                close(getattr(so, name)(x, h, mode, method), theirs, tol)
        for name in ["fftconvolve", "oaconvolve"]:
            try:
                theirs = getattr(sp, name)(x, h, mode)
            except ValueError:
                with pytest.raises(ValueError):
                    getattr(so, name)(x, h, mode)
                continue
            close(getattr(so, name)(x, h, mode), theirs, tol)


def test_axes():
    x, h = random((6, 7, 30), float), random((6, 3, 4), float)
    for name in ["fftconvolve", "oaconvolve"]:
        for mode in ["full", "same"]:
            for axes, b in [(1, h[:, :, :1] * np.ones((1, 1, 30))), ([1, 2], h), (-1, h[:, :1] * np.ones((1, 7, 1)))]:
                close(getattr(so, name)(x, b, mode, axes), getattr(sp, name)(x, b, mode, axes), 1e-11)


@pytest.mark.parametrize("dtype", DTYPES)
def test_2d(dtype):
    x, h = np.abs(random((7, 9), float)).astype(dtype), np.abs(random((4, 3), float)).astype(dtype)
    if np.dtype(dtype).kind == "c":
        x, h = random((7, 9), dtype), random((4, 3), dtype)
    tol = 2e-6 if dtype in (np.float32, np.complex64) else 1e-12
    for a, b in [(x, h), (h, x), (x, x)]:
        for mode in ["full", "same", "valid"]:
            for boundary in ["fill", "wrap", "symm"]:
                for name in ["convolve2d", "correlate2d"]:
                    try:
                        theirs = getattr(sp, name)(a, b, mode, boundary, 2)
                    except ValueError:
                        with pytest.raises(ValueError):
                            getattr(so, name)(a, b, mode, boundary, 2)
                        continue
                    close(getattr(so, name)(a, b, mode, boundary, 2), theirs, tol)


def test_lags_method_deconvolve():
    for mode in ["full", "same", "valid"]:
        for n, m in [(7, 3), (3, 7), (6, 6)]:
            close(so.correlation_lags(n, m, mode), sp.correlation_lags(n, m, mode), dtype=False)
    assert so.choose_conv_method(np.ones(10000), np.ones(5000)) == "fft"
    assert so.choose_conv_method(np.ones(5), np.ones(3)) == "direct"
    num, den = random(12, float), random(4, float)
    for a, b in zip(so.deconvolve(num, den), sp.deconvolve(num, den), strict=True):
        close(a, b, 1e-10)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int16, np.uint8, np.complex128])
def test_detrend(dtype):
    x = random((4, 21), dtype)
    tol = 2e-5 if dtype == np.float32 else 1e-12
    for kw in [{"type": "constant"}, {}, {"bp": [5, 12]}, {"axis": 0}, {"bp": 2, "axis": 0}]:
        close(so.detrend(x, **kw), sp.detrend(x, **kw), tol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32])
def test_analytic(dtype):
    x = random((5, 12), dtype)
    tol = 2e-6 if dtype == np.float32 else 1e-12
    for kw in [{}, {"N": 9}, {"N": 16, "axis": 0}]:
        close(so.hilbert(x, **kw), sp.hilbert(x, **kw), tol)
    for kw in [{}, {"N": 7}, {"N": (8, 15)}]:
        close(so.hilbert2(x, **kw), sp.hilbert2(x, **kw), tol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128, np.complex64])
@pytest.mark.parametrize("n", [16, 17])
def test_envelope(n, dtype):
    z = random((3, n), dtype)
    tol = 2e-6 if dtype in (np.float32, np.complex64) else 1e-12
    for bp_in in [(1, None), (None, None), (2, 6), (-4, 5), (-6, -2), (0, 4)]:
        for n_out in [None, 12, 13, 30]:
            for residual in ["lowpass", "all", None]:
                kw = {"bp_in": bp_in, "n_out": n_out, "residual": residual}
                close(so.envelope(z, **kw), sp.envelope(z, **kw), tol)
    close(so.envelope(z.T, axis=0, squared=True), sp.envelope(z.T, axis=0, squared=True), tol * 10)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int16, np.uint8])
def test_rank_filters(dtype):
    x = np.abs(random((9, 11), float)).astype(dtype)
    domain = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    for rank in [0, 2, 4, -1]:
        close(so.order_filter(x, domain, rank), sp.order_filter(x, domain, rank))
    for size in [None, 3, 5, [3, 5]]:
        close(so.medfilt(x, size), sp.medfilt(x, size))
        close(so.medfilt2d(x, size or 3), sp.medfilt2d(x, size or 3))
    close(so.medfilt(x[0], 5), sp.medfilt(x[0], 5))


def test_wiener():
    x = random((12, 13), float)
    for kw in [{}, {"mysize": 5}, {"mysize": (3, 5), "noise": 2.0}]:
        close(so.wiener(x, **kw), sp.wiener(x, **kw), 1e-11)


@pytest.mark.parametrize("mode", ["constant", "symmetric", "reflect", "edge", "wrap", "smooth", "antisymmetric",
                                  "antireflect", "line"])
def test_upfirdn(mode):
    for dtype in [np.float64, np.float32, np.complex128]:
        x, h = random((3, 11), dtype), random(7, float).astype(np.dtype(dtype).char.lower())
        tol = 2e-6 if dtype == np.float32 else 1e-12
        for up, down in [(1, 1), (3, 1), (1, 4), (5, 3)]:
            close(so.upfirdn(h, x, up, down, mode=mode, cval=1.5), sp.upfirdn(h, x, up, down, mode=mode, cval=1.5),
                  tol)
        close(so.upfirdn(h, x.T, 2, 3, axis=0, mode=mode), sp.upfirdn(h, x.T, 2, 3, axis=0, mode=mode), tol)
        long = random(200, dtype)
        close(so.upfirdn(h, long, 3, 2, mode=mode), sp.upfirdn(h, long, 3, 2, mode=mode), tol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128, np.complex64, np.int32])
def test_resample(dtype):
    x = random((3, 20), dtype)
    tol = 2e-6 if dtype in (np.float32, np.complex64) else 1e-12
    for num in [7, 8, 20, 31, 40]:
        freq = [{"axis": 1, "domain": "freq"}] if dtype != np.int32 else []  # SciPy fails on integers
        for kw in [{"axis": 1}, {"axis": 1, "window": "hann"}, *freq]:
            close(so.resample(x, num, **kw), sp.resample(x, num, **kw), tol)
    t = np.linspace(0, 1, 20)
    for a, b in zip(so.resample(x[0], 9, t), sp.resample(x[0], 9, t), strict=True):
        close(a, b, tol)


@pytest.mark.parametrize("padtype", ["constant", "mean", "median", "minimum", "maximum", "line", "edge", "reflect"])
def test_resample_poly(padtype):
    for dtype in [np.float64, np.float32, np.complex128, np.int16]:
        x = random((2, 25), dtype)
        tol = 2e-6 if dtype == np.float32 else 1e-12
        for up, down in [(2, 1), (1, 3), (7, 5), (4, 4)]:
            for window in [("kaiser", 5.0), "hann", np.array([0.25, 0.5, 0.25])]:
                kw = {"axis": 1, "window": window, "padtype": padtype}
                close(so.resample_poly(x, up, down, **kw), sp.resample_poly(x, up, down, **kw), tol)


def test_warnings():
    for name, args in [("medfilt", (np.ones(3), 5)), ("chebwin", (8, 20))]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            getattr(so if name == "medfilt" else sow, name)(*args)
        assert len(caught) == 1
