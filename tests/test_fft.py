"""``sciers.fft`` against ``scipy.fft``."""

import inspect
import os
import warnings

import numpy as np
import pytest
import sciers.fft as so
import scipy.fft as sp

rng = np.random.default_rng(3)
REAL = rng.standard_normal((5, 6, 7))
COMPLEX = REAL + 1j * rng.standard_normal((5, 6, 7))
NORMS = [None, "backward", "ortho", "forward"]
ONE = ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft"]
MANY = ["fft2", "ifft2", "fftn", "ifftn", "rfft2", "irfft2", "rfftn", "irfftn", "hfft2", "ihfft2", "hfftn", "ihfftn"]
REAL_ONLY = {"rfft", "ihfft", "rfft2", "rfftn", "ihfft2", "ihfftn"}


def close(ours, theirs, tol=1e-12):
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert ours.shape == theirs.shape
    assert ours.dtype == theirs.dtype
    if theirs.size:
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=tol * max(1, np.abs(theirs).max()))


def test_names_and_signatures():
    assert so.__all__ == sorted(sp.__all__)
    for name in so.__all__:
        ours, theirs = (inspect.signature(getattr(m, name)).parameters.values() for m in (so, sp))
        assert [(p.name, p.kind, p.default) for p in ours] == [(p.name, p.kind, p.default) for p in theirs], name


@pytest.mark.parametrize("name", ONE)
@pytest.mark.parametrize("norm", NORMS)
def test_one_axis(name, norm):
    for x in [REAL, REAL.astype(np.float32), COMPLEX, COMPLEX.astype(np.complex64), REAL.astype(np.int16)]:
        if name in REAL_ONLY and np.iscomplexobj(x):
            continue
        for kw in [{}, {"n": 3, "axis": 0}, {"n": 12, "axis": 1}, {"n": 1}]:
            tol = 1e-6 if x.dtype in (np.float32, np.complex64) else 1e-12
            close(getattr(so, name)(x, norm=norm, **kw), getattr(sp, name)(x, norm=norm, **kw), tol)


@pytest.mark.parametrize("name", MANY)
@pytest.mark.parametrize("norm", NORMS)
def test_several_axes(name, norm):
    x = REAL if name in REAL_ONLY else COMPLEX
    cases = [{}, {"axes": (0, 2)}, {"s": (4, 9)}, {"s": (-1, 3), "axes": (2, 0)}]
    if not name.endswith("2"):
        cases += [{"axes": 1}, {"s": 4}]
    for kw in cases:
        close(getattr(so, name)(x, norm=norm, **kw), getattr(sp, name)(x, norm=norm, **kw))


@pytest.mark.parametrize("name", ["dct", "idct", "dst", "idst"])
@pytest.mark.parametrize("type", [1, 2, 3, 4])
def test_cosine_and_sine(name, type):
    ours, theirs = getattr(so, name), getattr(sp, name)
    for n in [2, 3, 8, 9, 17]:
        x = rng.standard_normal((3, n))
        for norm in NORMS:
            for orthogonalize in [None, False, True]:
                kw = {"type": type, "norm": norm, "orthogonalize": orthogonalize}
                close(ours(x, **kw), theirs(x, **kw))
                close(ours(x.T, axis=0, n=5, **kw), theirs(x.T, axis=0, n=5, **kw))
    for x in [REAL.astype(np.float32), COMPLEX, COMPLEX.astype(np.complex64), REAL.astype(np.float16)]:
        tol = 1e-6 if x.dtype in (np.float32, np.complex64, np.float16) else 1e-12
        close(ours(x, type, axis=1), theirs(x, type, axis=1), tol)


@pytest.mark.parametrize("name", ["dctn", "idctn", "dstn", "idstn"])
@pytest.mark.parametrize("type", [1, 2, 3, 4])
def test_cosine_and_sine_several_axes(name, type):
    for norm in NORMS:
        for kw in [{}, {"axes": 1}, {"axes": (2, 0)}, {"s": (4, 9)}, {"s": (-1, 3), "axes": (0, 1)}]:
            for x in [REAL, COMPLEX]:
                close(getattr(so, name)(x, type, norm=norm, **kw), getattr(sp, name)(x, type, norm=norm, **kw))
    assert so.dctn(REAL, axes=[]).shape == REAL.shape


@pytest.mark.parametrize("n", [1, 2, 63, 64])
@pytest.mark.parametrize("bias", [0.0, 0.3, -0.7])
def test_hankel(n, bias):
    a = rng.standard_normal((2, n))
    for dln, mu, offset in [(0.1, 0.3, 0.0), (0.02, -2.7, 1.0), (0.4, 25.0, -0.5), (0.3, -31.5, 0.2)]:
        kw = {"dln": dln, "mu": mu, "bias": bias}
        np.testing.assert_allclose(so.fhtoffset(initial=offset, **kw), sp.fhtoffset(initial=offset, **kw), atol=1e-11)
        close(so.fht(a, offset=offset, **kw), sp.fht(a, offset=offset, **kw), 1e-9)
        close(so.ifht(a, offset=offset, **kw), sp.ifht(a, offset=offset, **kw), 1e-9)
    close(so.fht(a.astype(np.float32), 0.1, 0.5, bias=bias), sp.fht(a.astype(np.float32), 0.1, 0.5, bias=bias), 1e-5)


@pytest.mark.parametrize("mu, bias", [(-4.0, 1.0), (-3.5, 0.5), (-2.5, 0.5)])
def test_hankel_at_poles(mu, bias):
    a = rng.standard_normal(16)
    for name in ["fht", "ifht"]:
        results = []
        for m in (so, sp):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                results.append((getattr(m, name)(a, 0.2, mu, bias=bias), [str(w.message) for w in caught]))
        close(results[0][0], results[1][0], 1e-10)
        assert results[0][1] == results[1][1]


def test_frequencies_and_shifts():
    for n in [1, 4, 9]:
        close(so.fftfreq(n, 0.3), sp.fftfreq(n, 0.3))
        close(so.rfftfreq(n, 0.3), sp.rfftfreq(n, 0.3))
    assert type(so.fftfreq(4, xp=np)) is np.ndarray
    for axes in [None, 0, (0, 2)]:
        close(so.fftshift(COMPLEX, axes), sp.fftshift(COMPLEX, axes))
        close(so.ifftshift(COMPLEX, axes), sp.ifftshift(COMPLEX, axes))


def test_fast_lengths():
    for n in [*range(2000), 10**6 + 1, 7222041363087361, 2**58 - 1]:
        for real in [False, True]:
            assert so.next_fast_len(n, real) == sp.next_fast_len(n, real), (n, real)
            assert so.prev_fast_len(n, real) == sp.prev_fast_len(n, real), (n, real)


def test_workers():
    assert so.get_workers() == 1
    with so.set_workers(-1):
        assert so.get_workers() == os.cpu_count()
        close(so.fft(REAL, workers=2), sp.fft(REAL))
    assert so.get_workers() == 1


def test_backends():
    with so.set_backend("scipy"):
        pass
    so.register_backend("scipy")
    so.set_global_backend("scipy")

    class Other:
        __ua_domain__ = "numpy.scipy.fft"

    for f, backend in [(so.set_backend, Other), (so.register_backend, Other), (so.skip_backend, "scipy")]:
        with pytest.raises(NotImplementedError):
            f(backend)
    with pytest.raises(ValueError, match="Unknown backend"):
        so.set_backend("fftw")


@pytest.mark.parametrize("name, args, kwargs", [
    ("fft", ([],), {}), ("fft", ([1, 2],), {"n": 0}), ("fft", ([1, 2],), {"norm": "no"}), ("rfft", ([1j],), {}),
    ("irfft", ([1],), {}), ("fftn", (REAL,), {"axes": (0, 0)}), ("fftn", (REAL,), {"axes": 3}),
    ("fftn", (REAL,), {"s": (1, 1), "axes": 0}), ("fftn", (REAL,), {"s": 0}), ("rfftn", (REAL,), {"axes": []}),
    ("dct", ([1.0, 2.0],), {"type": 5}), ("dst", ([1.0, 2.0],), {"n": 0}), ("fft", ([1.0],), {"workers": 0}),
    ("fft", ([1.0],), {"plan": 1}), ("next_fast_len", (-1,), {}), ("next_fast_len", (1.5,), {}),
])
def test_errors(name, args, kwargs):
    with pytest.raises(Exception) as theirs:
        getattr(sp, name)(*args, **kwargs)
    with pytest.raises(theirs.type) as ours:
        getattr(so, name)(*args, **kwargs)
    assert str(ours.value) == str(theirs.value)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 9, 63, 64, 1000, 1009])
@pytest.mark.parametrize("dtype, tol", [("f8", 1e-13), ("f4", 5e-6), ("c16", 1e-13), ("c8", 5e-6)])
def test_cosine_and_sine_of_every_kind_of_length(n, dtype, tol):
    rng = np.random.default_rng(n)
    x = rng.standard_normal((3, n)) + (1j * rng.standard_normal((3, n)) if dtype[0] == "c" else 0)
    x = x.astype(dtype)
    for name in ["dct", "dst", "idct", "idst"]:
        for kind in range(2 if n == 1 else 1, 5):
            want = getattr(sp, name)(x, kind)
            got = np.asarray(getattr(so, name)(x, kind))
            assert got.dtype == want.dtype
            np.testing.assert_allclose(got, want, rtol=0, atol=tol * abs(want).max())
