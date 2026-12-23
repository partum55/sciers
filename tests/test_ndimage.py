"""``sciers.ndimage`` against ``scipy.ndimage``, values and dtypes."""

import warnings

import numpy as np
import pytest
import sciers.ndimage as ours
import scipy.ndimage as theirs

rng = np.random.default_rng(11)

MODES = ["reflect", "constant", "nearest", "mirror", "wrap", "grid-constant", "grid-wrap"]
DTYPES = [np.float64, np.float32, np.uint8, np.int16, np.int64, np.uint64, bool]


def image(shape, dtype=np.float64):
    x = rng.uniform(-20, 100, shape)
    if np.dtype(dtype).kind in "ub":
        x = np.abs(x)
    if dtype is bool:
        return x > 40
    return x.astype(dtype)


def same(a, b, rtol=0.0, atol=0.0):
    """Equal values, dtypes and shapes; lists and tuples element by element."""
    if isinstance(b, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            same(x, y, rtol, atol)
    elif isinstance(b, slice) or b is None:
        assert a == b
    else:
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape
        assert a.dtype == b.dtype
        if rtol or atol:
            np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
        else:
            np.testing.assert_array_equal(a, b)


def check(name, x, *args, rtol=0.0, atol=0.0, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = getattr(theirs, name)(x, *args, **kwargs)
        got = getattr(ours, name)(x, *args, **kwargs)
    same(got, want, rtol, atol)


# Filters


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_filters_of_lines(mode, dtype):
    x = image((5, 7), dtype)
    for size, origin in [(1, 0), (2, -1), (3, 1), (4, 0), (13, 0), (20, 3)]:
        kwargs = {"mode": mode, "cval": 3.0, "origin": origin, "axis": 0}
        weights = rng.uniform(-1, 1, size)
        for w in [weights, weights + weights[::-1], weights - weights[::-1]]:
            check("correlate1d", x.astype(float) if dtype is bool else x, w, **kwargs)
        check("convolve1d", x, weights, mode=mode, cval=3.0, output=np.float64)
        check("uniform_filter1d", x, size, **kwargs)
        check("minimum_filter1d", x, size, **kwargs)
        check("maximum_filter1d", x, size, **kwargs)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_filters_with_windows(mode, dtype):
    x = image((5, 6), dtype)
    footprint = np.array([[1, 0, 1], [1, 1, 1], [0, 1, 0]], bool)
    weights = rng.uniform(-1, 1, (3, 4))
    kwargs = {"mode": mode, "cval": 2.0}
    check("correlate", x, weights, **kwargs)
    check("convolve", x, weights, origin=(0, -1), **kwargs)
    for name in ["minimum_filter", "maximum_filter"]:
        check(name, x, footprint=footprint, **kwargs)
        check(name, x, 3, **kwargs)
    check("median_filter", x, 3, **kwargs)
    check("median_filter", x, footprint=footprint, origin=1, **kwargs)
    check("rank_filter", x, 2, footprint=footprint, **kwargs)
    check("percentile_filter", x, 30, size=(9, 2), **kwargs)
    check("generic_filter", x, np.ptp if dtype is not bool else np.sum, footprint=footprint, **kwargs)


@pytest.mark.parametrize("size", [3, 4, 9, 20])
@pytest.mark.parametrize("mode", MODES)
def test_rank_filter_of_one_axis(size, mode):
    for dtype in [np.float64, np.int64, np.uint8]:
        x = image(8, dtype)
        check("median_filter", x, size, mode=mode, cval=7.0)
    check("median_filter", image(30), footprint=[1, 0, 0, 1, 1], mode=mode)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.uint8, np.int32, np.complex128])
def test_smoothing_and_derivatives(dtype):
    x = image((9, 11), np.float64 if dtype == np.complex128 else dtype)
    if dtype == np.complex128:
        x = x + 1j * image((9, 11))
    rtol = 1e-13
    for order in range(4):
        check("gaussian_filter1d", x, 1.7, order=order, rtol=rtol, atol=1e-10)
    check("gaussian_filter", x, (1.0, 2.5), mode=["wrap", "mirror"], rtol=rtol)
    check("gaussian_filter", x, 0, output=np.complex64 if dtype == np.complex128 else np.float32)
    check("uniform_filter", x, (3, 4), rtol=rtol)
    for name in ["prewitt", "sobel", "laplace"]:
        check(name, x)
    check("gaussian_laplace", x, 1.3, rtol=rtol, atol=1e-10)
    check("gaussian_gradient_magnitude", x, 1.3, rtol=rtol)
    same(ours.generic_gradient_magnitude(x, ours.sobel), theirs.generic_gradient_magnitude(x, theirs.sobel), rtol)


def test_constant_image_stays_in_integers():
    x = np.full((20, 20), 7, np.uint8)
    for sigma in [0.5, 1, 2.5, 4]:
        check("gaussian_filter", x, sigma)
    check("uniform_filter", x, 7)


def test_complex_weights():
    x = image((6, 6)) + 1j * image((6, 6))
    w = rng.uniform(size=(3, 3)) + 1j * rng.uniform(size=(3, 3))
    for data in [x, x.real]:
        check("correlate", data, w, rtol=1e-14)
        check("convolve1d", data, w[0], rtol=1e-14)


def test_generic_filter1d():
    def function(line, out, factor, add=0):
        out[:] = factor * (line[:-2] + line[2:]) + add

    check("generic_filter1d", image((4, 5)), function, 3, extra_arguments=(2,), extra_keywords={"add": 1})


@pytest.mark.parametrize("kwargs", [{}, {"mode": "constant", "cval": 1.0}, {"mode": "valid"},
                                    {"axes": 1}, {"batch_memory": 600}])
def test_vectorized_filter(kwargs):
    size = 3 if "axes" in kwargs else (3, 2)
    check("vectorized_filter", image((6, 7)), np.mean, size=size, rtol=1e-14, **kwargs)


def test_output_and_axes():
    x = image((4, 5, 6))
    for name in ["gaussian_filter", "uniform_filter", "median_filter", "minimum_filter"]:
        check(name, x, 3, axes=(2, 0), rtol=1e-13)
    out = np.zeros(x.shape, np.float32)
    assert ours.gaussian_filter(x, 1.0, output=out) is out
    same(out, theirs.gaussian_filter(x, 1.0, output=np.float32))
    y = x.copy()
    ours.correlate(y, np.ones((3, 3, 3)), output=y)
    same(y, theirs.correlate(x, np.ones((3, 3, 3))))


def test_errors():
    x = image((4, 4))
    with pytest.raises(RuntimeError):
        ours.correlate1d(x, [1.0], mode="nothing")
    with pytest.raises(ValueError):
        ours.uniform_filter1d(x, 3, origin=2)
    with pytest.raises(TypeError):
        ours.median_filter(x + 1j, 3)
    with pytest.raises(ZeroDivisionError):
        ours.generic_filter(x, lambda v: 1 / 0, 3)
    with pytest.raises(RuntimeError):
        ours.rank_filter(x, 9, 3)
