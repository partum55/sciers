"""``sciers.fftpack`` against ``scipy.fftpack``."""

import inspect

import numpy as np
import pytest
import sciers.fftpack as so
import scipy.fftpack as sp

rng = np.random.default_rng(5)
REAL = rng.standard_normal((4, 5, 6))
COMPLEX = REAL + 1j * rng.standard_normal((4, 5, 6))
TYPES = [np.float16, np.float32, np.float64, np.complex64, np.complex128, np.int32, np.bool_]
PSEUDO = [("diff", ()), ("diff", (2,)), ("diff", (3, 5.0)), ("diff", (-1,)), ("diff", (-2, -3.0)), ("diff", (0,)),
          ("tilbert", (0.4,)), ("tilbert", (-2, 3.0)), ("itilbert", (0.4,)), ("itilbert", (1, 3.0)), ("hilbert", ()),
          ("ihilbert", ()), ("cs_diff", (0.1, 0.3)), ("cs_diff", (1, -2, 9.0)), ("sc_diff", (0.1, 0.3)),
          ("sc_diff", (-1, 2, 9.0)), ("ss_diff", (0.1, 0.3)), ("ss_diff", (-1, 2, 9.0)), ("cc_diff", (0.1, 0.3)),
          ("cc_diff", (0, 2, 9.0)), ("shift", (0.7,)), ("shift", (-1, 3.0))]


def close(ours, theirs, tol=1e-12):
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert (ours.shape, ours.dtype) == (theirs.shape, theirs.dtype)
    if ours.dtype in (np.float32, np.complex64):
        tol = max(tol, 1e-5)
    if theirs.size:
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=tol * max(1, np.abs(theirs).max()))


def test_names_and_signatures():
    assert so.__all__ == sorted(sp.__all__)
    for name in set(so.__all__) - {"fftfreq", "fftshift", "ifftshift"}:
        ours, theirs = (inspect.signature(getattr(m, name)).parameters.values() for m in (so, sp))
        theirs = [p for p in theirs if p.name != "_cache"]
        assert [(p.name, p.kind, p.default) for p in ours] == [(p.name, p.kind, p.default) for p in theirs], name


@pytest.mark.parametrize("name", ["fft", "ifft", "rfft", "irfft"])
@pytest.mark.parametrize("dtype", TYPES)
def test_one_axis(name, dtype):
    x = COMPLEX.astype(dtype) if dtype in (np.complex64, np.complex128) else REAL.astype(dtype)
    if name in ("rfft", "irfft") and x.dtype.kind == "c":
        with pytest.raises(TypeError, match="must be a real sequence"):
            getattr(so, name)(x)
        return
    for kw in [{}, *({"n": n, "axis": axis} for n in (1, 2, 3, 4, 7, 8) for axis in (0, 1, -1))]:
        close(getattr(so, name)(x, **kw), getattr(sp, name)(x, **kw))


def test_packed_edges():
    for n in range(1, 9):
        x = REAL.ravel()[:n]
        close(so.irfft(so.rfft(x)), x)
        close(so.rfft(x[:, None], axis=0), sp.rfft(x[:, None], axis=0))
    for name in ("rfft", "irfft"):
        ours, theirs = getattr(so, name), getattr(sp, name)
        close(ours([], 4), theirs([], 4))
        close(ours(np.empty((0, 3))), theirs(np.empty((0, 3))))
        close(ours(REAL.T[::2, ::-1]), theirs(REAL.T[::2, ::-1]))
        for bad in [([],), ([1, 2], 0), ([1, 2], -3)]:
            with pytest.raises(ValueError, match="invalid number of data points"):
                ours(*bad)


@pytest.mark.parametrize("name", ["fftn", "ifftn", "fft2", "ifft2", "dctn", "idctn", "dstn", "idstn"])
def test_several_axes(name):
    ours, theirs = getattr(so, name), getattr(sp, name)
    cases = [{}, {"axes": (0, 2)}, {"shape": (3, 9), "axes": (2, 0)}, {"shape": (-1, 3), "axes": (0, 1)}]
    if not name.endswith("2"):
        cases += [{"shape": (3, 7, -1)}, {"axes": 1}, {"axes": ()}, {"shape": 4, "axes": 1}]
    for x in (REAL, COMPLEX):
        for kw in cases:
            close(ours(x, **kw), theirs(x, **kw))
    if not name.endswith("2"):  # unlike in ``fft``
        with pytest.raises(ValueError, match="axes and shape arguments have to be of the same length"):
            ours(REAL, shape=(3, 4))


@pytest.mark.parametrize("name", ["dct", "idct", "dst", "idst"])
@pytest.mark.parametrize("type", [1, 2, 3, 4])
@pytest.mark.parametrize("norm", [None, "ortho"])
def test_cosine_and_sine(name, type, norm):
    for x in (REAL, REAL.astype(np.float32), COMPLEX):
        for kw in ({}, {"n": 3, "axis": 0}, {"n": 9, "axis": 1}):
            close(getattr(so, name)(x, type, norm=norm, **kw), getattr(sp, name)(x, type, norm=norm, **kw))
    with pytest.raises(ValueError, match="type"):
        getattr(so, name)(REAL, 5)


def test_frequencies():
    for n in (0, 1, 2, 7, 8):
        for d in (1.0, 0.25, -3):
            close(so.rfftfreq(n, d), sp.rfftfreq(n, d))
    close(so.fftfreq(7, 0.5), sp.fftfreq(7, 0.5))
    close(so.fftshift(REAL, 1), sp.fftshift(REAL, 1))
    close(so.ifftshift(REAL), sp.ifftshift(REAL))
    with pytest.raises(ValueError, match="nonnegative"):
        so.rfftfreq(-1)
    with pytest.raises(TypeError):
        so.rfftfreq(2.5)
    assert [so.next_fast_len(n) for n in range(1, 2000)] == [sp.next_fast_len(n) for n in range(1, 2000)]


@pytest.mark.parametrize(("name", "args"), PSEUDO)
def test_operators(name, args):
    ours, theirs = getattr(so, name), getattr(sp, name)
    for n in (1, 2, 3, 8, 9, 64):
        x = rng.standard_normal(n)
        cases = [x, x + 1j * x[::-1] ** 2, x.astype(np.float32)]
        if name == "shift" and n % 2 == 0:  # see ``test_shift_of_the_highest_frequency``
            x -= (-1) ** np.arange(n) * (x @ (-1) ** np.arange(n)) / n
            cases = [x, x * (1 + 1j)]
        for y in cases:
            close(ours(y, *args), theirs(y, *args), 1e-9)
    expected = [1, 2, 4] if args == (0,) else theirs(np.array([1.0, 2, 4]), *args)  # SciPy refuses integers in a list
    close(ours([1, 2, 4], *args), expected)
    if name != "diff" or args != (0,):
        for bad in (REAL, [], 1.0):
            with pytest.raises(ValueError, match="1-dimensional|data points"):
                ours(bad, *args)


def test_shift_of_the_highest_frequency():
    """``cos(n / 2 * u)`` shifted by ``a`` is ``cos(n / 2 * a)`` times itself at the samples. SciPy adds a sine."""
    n, a = 8, 0.3
    u = 2 * np.pi * np.arange(n) / n
    close(so.shift(np.cos(n / 2 * u), a), np.cos(n / 2 * (u + a)))


def test_large_parameters():
    """The ratios of hyperbolic functions are right where the functions themselves overflow."""
    x = rng.standard_normal(4097)
    k = np.arange(1, 2049)
    y = np.fft.rfft(np.asarray(so.cs_diff(x, 1, 1.001)))[1:] / np.fft.rfft(x)[1:]
    np.testing.assert_allclose(y, -1j * np.exp(-0.001 * k) * (1 + np.exp(-2.0 * k)) / (1 - np.exp(-2.002 * k)),
                               rtol=1e-9)


def test_errors():
    with pytest.raises(ValueError, match="period"):
        so.diff([1.0, 2.0], period=0)
    with pytest.raises(TypeError):
        so.diff([1.0, 2.0], 0.5)
