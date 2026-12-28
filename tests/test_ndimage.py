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


# Morphology


@pytest.mark.parametrize("kwargs", [{}, {"iterations": 3}, {"iterations": -1}, {"border_value": 1},
                                    {"origin": 1, "iterations": 2}, {"brute_force": True, "iterations": 3},
                                    {"structure": [[0, 1, 1], [1, 0, 0], [0, 1, 0]], "iterations": 3},
                                    {"structure": np.ones((2, 4)), "origin": (-1, 1)}])
@pytest.mark.parametrize("name", ["binary_erosion", "binary_dilation", "binary_opening", "binary_closing"])
def test_binary_morphology(name, kwargs):
    x = image((12, 13), bool)
    check(name, x, **kwargs)
    check(name, x, mask=image((12, 13), bool), **kwargs)


def test_binary_others():
    x = image((15, 15), bool)
    for name in ["binary_hit_or_miss", "binary_propagation", "binary_fill_holes"]:
        check(name, x)
        check(name, x.astype(np.int16))
    structure = theirs.generate_binary_structure(2, 1)
    same(ours.generate_binary_structure(3, 2), theirs.generate_binary_structure(3, 2))
    same(ours.iterate_structure(structure, 3, 1), theirs.iterate_structure(structure, 3, 1))


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.uint8, np.int16, bool])
def test_grey_morphology(dtype):
    x = image((8, 9), dtype)
    structure = rng.uniform(-30, 30, (3, 3))
    names = ["grey_erosion", "grey_dilation", "grey_opening", "grey_closing", "morphological_gradient",
             "morphological_laplace", "white_tophat", "black_tophat"]
    for name in names:
        boolean_difference = dtype is bool and name in ["morphological_gradient", "morphological_laplace"]
        if boolean_difference:
            continue
        check(name, x, size=3)
        check(name, x, footprint=np.ones((2, 3), bool), mode="mirror")
        if dtype is not bool:
            check(name, x, structure=structure, mode="constant", cval=-3.0)


@pytest.mark.parametrize("sampling", [None, (1.5, 0.5, 2.0)])
def test_distance_transforms(sampling):
    x = image((6, 7, 5), bool) | image((6, 7, 5), bool)
    check("distance_transform_edt", x, sampling=sampling, return_indices=True)
    check("distance_transform_bf", x, sampling=sampling, return_indices=True)
    for metric in ["taxicab", "chessboard"]:
        check("distance_transform_bf", x, metric, return_indices=True)
        check("distance_transform_cdt", x, metric, return_indices=True)
    d = np.zeros(x.shape)
    assert ours.distance_transform_edt(x, distances=d) is None
    same(d, theirs.distance_transform_edt(x))


# Regions and measurements


@pytest.mark.parametrize("structure", [None, np.ones((3, 3))])
def test_label(structure):
    x = image((20, 25), bool)
    check("label", x, structure)
    for name in ["find_objects"]:
        labels = theirs.label(x, structure)[0]
        assert ours.find_objects(labels) == theirs.find_objects(labels)
        assert ours.find_objects(labels, 3) == theirs.find_objects(labels, 3)
    out = np.zeros(x.shape, np.int8)
    assert ours.label(x, output=out) == theirs.label(x)[1]
    same(out, theirs.label(x, output=np.int8)[0])
    with pytest.raises(RuntimeError, match="bit-depth"):
        ours.label(x, output=bool)


def test_value_indices():
    x = rng.integers(-3, 4, (6, 7)).astype(np.int16)
    for ignore in [None, 0]:
        got, want = ours.value_indices(x, ignore_value=ignore), theirs.value_indices(x, ignore_value=ignore)
        assert sorted(int(k) for k in got) == sorted(int(k) for k in want)
        for key in want:
            same(got[int(key)], want[key])


MEASUREMENTS = ["sum_labels", "mean", "variance", "standard_deviation", "minimum", "maximum", "median",
                "minimum_position", "maximum_position", "extrema", "center_of_mass"]


@pytest.mark.parametrize("name", MEASUREMENTS)
@pytest.mark.parametrize("dtype", [np.float64, np.uint8, np.int64])
def test_measurements(name, dtype):
    # Without ties: which of equal extremes SciPy gives depends on its unstable sort.
    x = rng.permutation(30).reshape(5, 6).astype(dtype)
    labels = rng.integers(0, 4, x.shape)
    for args in [(), (labels,), (labels, 2), (labels, [3, 1, 7]), (labels.astype(float), np.array([2.0, 1.0]))]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = getattr(theirs, name)(x, *args)
            got = getattr(ours, name)(x, *args)
        for a, b in zip(got, want, strict=True) if name == "extrema" else [(got, want)]:
            np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-14, err_msg=f"{args}")
        if name in ["sum_labels", "minimum", "maximum", "median"]:
            assert np.asarray(got).dtype == np.asarray(want).dtype


def test_labeled_comprehension_and_histogram():
    x, labels = image((5, 6)), rng.integers(0, 4, (5, 6))
    for func, positions in [(np.max, False), (lambda v, p: v.sum() + p.sum(), True)]:
        args = (x, labels, [3, 0, 9], func, float, -1.0, positions)
        # The sums are of numers and of NumPy, in other orders.
        same(ours.labeled_comprehension(*args), theirs.labeled_comprehension(*args), rtol=1e-14)
    same(ours.histogram(x, 0, 100, 5), theirs.histogram(x, 0, 100, 5))
    got, want = ours.histogram(x, 0, 100, 5, labels, [1, 2]), theirs.histogram(x, 0, 100, 5, labels, [1, 2])
    for a, b in zip(got, want, strict=True):
        same(a, b)


@pytest.mark.parametrize("structure", [None, np.ones((3, 3))])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_watershed(dtype, structure):
    x = rng.integers(0, 5, (9, 11)).astype(dtype)
    markers = np.zeros(x.shape, np.int16)
    markers[1, 1], markers[7, 8], markers[4, 5], markers[0, 10] = 1, 2, 3, -1
    check("watershed_ift", x, markers, structure=structure)


# Interpolation

SPLINE_MODES = ["constant", "nearest", "mirror", "reflect", "wrap", "grid-constant", "grid-wrap"]


@pytest.mark.parametrize("mode", SPLINE_MODES)
@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_interpolation(order, mode):
    x = image((7, 9))
    at = rng.uniform(-12, 20, (2, 40))
    kwargs = {"order": order, "mode": mode, "cval": -2.0}
    check("map_coordinates", x, at, rtol=1e-12, atol=1e-10, **kwargs)
    check("spline_filter1d", x, max(order, 2), 0, mode=mode, rtol=1e-12, atol=1e-10)
    check("shift", x, (1.7, -8.3), rtol=1e-12, atol=1e-10, **kwargs)
    check("zoom", x, (1.6, 0.5), rtol=1e-12, atol=1e-10, grid_mode=mode.startswith("grid"), **kwargs)
    check("affine_transform", x, [[0.8, -0.3], [0.4, 1.1]], (2.0, -1.0), (6, 5), rtol=1e-12, atol=1e-10, **kwargs)
    check("affine_transform", x, [1.3, 0.6], (-2.5, 0.25), rtol=1e-12, atol=1e-10, **kwargs)


@pytest.mark.parametrize("dtype", [np.float32, np.uint8, np.int16, bool, np.complex64, np.complex128])
def test_interpolation_dtypes(dtype):
    x = image((8, 8), dtype)
    close = {"rtol": 1e-6, "atol": 1e-4} if dtype in (np.float32, np.complex64) else {"rtol": 1e-12, "atol": 1e-10}
    check("shift", x, 0.3, **close)
    check("zoom", x, 2.5, order=1, **close)
    check("spline_filter", x, **close)
    for angle, reshape in [(90, True), (33, True), (200, False)]:
        check("rotate", image((5, 6, 2), dtype), angle, reshape=reshape, **close)


def test_geometric_transform():
    x = image((6, 7))

    def mapping(at, down, *, across):
        return at[0] - down, at[1] / across

    check("geometric_transform", x, mapping, (4, 5), extra_arguments=(0.5,), extra_keywords={"across": 1.5},
          rtol=1e-12)
    out = np.zeros((4, 5))
    assert ours.geometric_transform(x, mapping, output=out, output_shape=(4, 5), extra_arguments=(1,),
                                    extra_keywords={"across": 2}) is out
    with pytest.raises(ZeroDivisionError):
        ours.geometric_transform(x, lambda at: 1 / 0)


# Filters of Fourier transforms


@pytest.mark.parametrize("name", ["fourier_gaussian", "fourier_uniform", "fourier_ellipsoid", "fourier_shift"])
@pytest.mark.parametrize("shape", [(9,), (8, 7), (4, 5, 6)])
def test_fourier(name, shape):
    for dtype in [np.complex128, np.complex64, np.float64, np.float32]:
        x = image(shape, dtype)
        close = {"rtol": 1e-6, "atol": 1e-4} if dtype in (np.float32, np.complex64) else {"rtol": 1e-12, "atol": 1e-12}
        check(name, x, 2.5, **close)
        check(name, x, [1.5] * len(shape), n=2 * shape[-1] - 1, axis=-1, **close)


def test_edges():
    x = image((5, 6))
    for mode in ["nearest", "grid-constant"]:
        check("map_coordinates", x, [[np.nan, 1e12], [1.0, -1e12]], mode=mode, order=0)
    check("histogram", x > 50, 0, 100, 4)
    for module in [ours, theirs]:
        with pytest.raises(IndexError):
            module.binary_erosion(x > 50, origin=7)
        with pytest.raises((NotImplementedError, ValueError, TypeError)):
            module.generic_filter(x, object(), 3)


@pytest.mark.parametrize("dtype", ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"])
def test_interpolation_without_a_filter_of_any_layout(dtype):
    """Contiguous elements are read in place, others from a copy."""
    rng = np.random.default_rng(1)
    x = (rng.random((20, 21)) * 100).astype(dtype)
    at = rng.random((2, 200)) * 26 - 3
    for a in [x, x.T, x[::2, ::-1]]:
        for order, prefilter in [(0, True), (1, True), (3, False)]:
            want = theirs.map_coordinates(a, at, order=order, prefilter=prefilter, mode="nearest")
            got = np.asarray(ours.map_coordinates(a, at, order=order, prefilter=prefilter, mode="nearest"))
            np.testing.assert_allclose(got, want, rtol=1e-5 if dtype == "f4" else 1e-12)


def test_constant_around_booleans():
    x = np.random.default_rng(1).random((20, 21)) > 0.5
    at = np.random.default_rng(2).random((2, 200)) * 26 - 3
    want = theirs.map_coordinates(x, at, output="f8", mode="grid-constant", cval=2)
    got = np.asarray(ours.map_coordinates(x, at, output="f8", mode="grid-constant", cval=2))
    np.testing.assert_allclose(got, want, atol=1e-12)


# Large enough for the threads, and for each way to share out the lines.
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.uint8, np.int16])
@pytest.mark.parametrize("shape", [(40_003,), (211, 197), (3, 129, 101), (37, 41, 29)])
@pytest.mark.parametrize("mode", ["reflect", "constant", "wrap"])
def test_large_filters_of_one_axis(dtype, shape, mode):
    x = image(shape, dtype)
    for axis in range(len(shape)):
        for name, arg in (("maximum_filter1d", 5), ("minimum_filter1d", 4), ("maximum_filter1d", 23),
                          ("uniform_filter1d", 6), ("correlate1d", [1.0, 2.5, -0.5])):
            for origin in (0, -1):
                args = {"axis": axis, "mode": mode, "cval": 3.5, "origin": origin}
                same(getattr(ours, name)(x, arg, **args), getattr(theirs, name)(x, arg, **args), 1e-12, 1e-9)
        for order in (2, 3):
            a, b = (f.spline_filter1d(x, order, axis, np.float64) for f in (ours, theirs))
            same(a, b, 1e-12, 1e-11)


@pytest.mark.parametrize("size", [2, 5, 8, 9, 40])
def test_extremes_of_ties_and_nan(size):
    x = rng.integers(-1, 2, 300) * 0.0  # zeros of both signs
    x[100:200] = rng.integers(0, 3, 100)
    y = np.where(rng.random(300) < 0.02, np.nan, x)
    for v in (x, y, x.reshape(20, 15), y.reshape(20, 15)):
        for name in ("maximum_filter1d", "minimum_filter1d"):
            a, b = np.asarray(getattr(ours, name)(v, size, axis=0)), getattr(theirs, name)(v, size, axis=0)
            same(a, b)
            assert (np.signbit(a) == np.signbit(b)).all()


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.uint8])
def test_large_windows_and_transforms(dtype):
    x, footprint = image((211, 197), dtype), rng.random((3, 5)) < 0.6
    same(ours.maximum_filter(x, footprint=footprint), theirs.maximum_filter(x, footprint=footprint))
    same(ours.correlate(x, footprint * 1.5), theirs.correlate(x, footprint * 1.5), 1e-6)
    same(ours.median_filter(x, footprint=footprint), theirs.median_filter(x, footprint=footprint))
    for mode in MODES:
        for order in (0, 1, 3):
            args = {"order": order, "mode": mode, "cval": 2.5, "output": np.float64}
            same(ours.rotate(x, 31.0, **args), theirs.rotate(x, 31.0, **args), 1e-11, 1e-10)
            same(ours.shift(x, (1.0, -2.0), **args), theirs.shift(x, (1.0, -2.0), **args), 1e-11, 1e-10)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int64, np.uint64])
@pytest.mark.parametrize("scale", [1, 10**7])
def test_values_far_apart_and_close(dtype, scale):
    labels = rng.integers(-3 * (np.dtype(dtype).kind == "i"), 6, (6, 7, 5)) * (scale if np.dtype(dtype).itemsize == 8 else 1)
    labels = labels.astype(dtype)
    for ignore in (None, scale if labels.max() > 100 else 1, 99):
        a, b = ours.value_indices(labels, ignore_value=ignore), theirs.value_indices(labels, ignore_value=ignore)
        assert list(map(int, a)) == list(map(int, b))
        same(list(a.values()), list(b.values()))
    x = image(labels.shape)
    for index in (np.unique(labels), np.array([4, 0, 4, 99, 1]), np.array([], dtype=int), 1):
        for name in ("sum_labels", "variance", "mean"):
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                a, b = (np.asarray(getattr(f, name)(x, labels, index)) for f in (ours, theirs))
            np.testing.assert_allclose(a, b, rtol=1e-11)


def test_objects():
    for shape in ((), (0,), (7,), (4, 5), (3, 4, 5), (3, 0, 2)):
        labels = rng.integers(-1, 7, shape)
        if labels.size:
            assert ours.find_objects(labels) == theirs.find_objects(labels)
        assert ours.find_objects(labels, 3) == theirs.find_objects(labels, 3)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int16])
def test_histogram_bins(dtype):
    x = image((60, 50), dtype)
    for low, high in ((-3, 80), (0.1, 0.7), (5, 5), (7, 3)):
        found = []
        for f in (ours, theirs):
            try:
                found.append(np.asarray(f.histogram(x, low, high, 7)))
            except ValueError:
                found.append(None)
        assert (found[0] is None) == (found[1] is None)
        if found[0] is not None:
            np.testing.assert_array_equal(*found)


@pytest.mark.parametrize("shape", [(70,), (1, 40), (40, 1), (13, 21), (5, 6, 7), (0, 3)])
def test_neighbours_of_any_shape(shape):
    n = len(shape)
    on = rng.random(shape) > 0.45
    half = rng.random((3,) * n) > 0.5
    symmetric = half | half[(slice(None, None, -1),) * n]
    for structure in [ours.generate_binary_structure(n, k) for k in range(1, n + 1)] + [symmetric]:
        check("label", on, np.asarray(structure))
        if on.size:
            check("distance_transform_cdt", on, np.asarray(structure), return_indices=True)
    if not on.size:
        return
    check("distance_transform_cdt", on, half, return_indices=True)
    mask = rng.random(shape) > 0.2
    for name in ["binary_erosion", "binary_dilation"]:
        for size in [(3,) * n, (2,) * n, (1,) * (n - 1) + (5,)]:
            for center in [True, False]:
                structure = rng.random(size) > 0.4
                structure[tuple(k // 2 for k in size)] = center
                structure.flat[0] = True
                for iterations in [1, 2, 4]:
                    for kwargs in [{}, {"mask": mask}, {"border_value": 1, "origin": (0,) * (n - 1) + (-1,)}]:
                        check(name, on, structure, iterations, output=np.uint8, **kwargs)


def test_many_regions_that_join_late():
    x = np.zeros((41, 60), bool)
    x[:, ::2] = True
    x[-1] = True
    x[3, 5:9] = False
    check("label", x)
    check("label", x[::-1])


@pytest.mark.parametrize("order", range(6))
def test_map_coordinates_beyond_every_integer(order):
    data = np.arange(12.0).reshape(3, 4)
    for far in (np.inf, -np.inf, np.nan, 2.0**64, -(2.0**64), 1e300):
        at = np.indices(data.shape).astype(float)
        at[0, 1, 1] = at[1, 2, 2] = far
        got = np.asarray(ours.map_coordinates(data, at, order=order))
        np.testing.assert_allclose(got, theirs.map_coordinates(data, at, order=order), atol=1e-12)
