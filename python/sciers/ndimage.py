"""``scipy.ndimage`` on the Rust core.

Arrays go in as anything that ``numers.asarray`` takes, and results are ``numers.Array``.
"""

import math as _math
import numbers as _numbers
import warnings as _warnings
from itertools import product as _product
from operator import index as _index

import numers as _nm

from ._sciers import _ndimage

__all__ = ["affine_transform", "binary_closing", "binary_dilation", "binary_erosion", "binary_fill_holes",
           "binary_hit_or_miss", "binary_opening", "binary_propagation", "black_tophat", "center_of_mass", "convolve",
           "convolve1d", "correlate", "correlate1d", "distance_transform_bf", "distance_transform_cdt",
           "distance_transform_edt", "extrema", "find_objects", "fourier_ellipsoid", "fourier_gaussian",
           "fourier_shift", "fourier_uniform", "gaussian_filter", "gaussian_filter1d", "gaussian_gradient_magnitude",
           "gaussian_laplace", "generate_binary_structure", "generic_filter", "generic_filter1d",
           "generic_gradient_magnitude", "generic_laplace", "geometric_transform", "grey_closing", "grey_dilation",
           "grey_erosion", "grey_opening", "histogram", "iterate_structure", "label", "labeled_comprehension",
           "laplace", "map_coordinates", "maximum", "maximum_filter", "maximum_filter1d", "maximum_position", "mean",
           "median", "median_filter", "minimum", "minimum_filter", "minimum_filter1d", "minimum_position",
           "morphological_gradient", "morphological_laplace", "percentile_filter", "prewitt", "rank_filter", "rotate",
           "shift", "sobel", "spline_filter", "spline_filter1d", "standard_deviation", "sum", "sum_labels",
           "uniform_filter", "uniform_filter1d", "value_indices", "variance", "vectorized_filter", "watershed_ift",
           "white_tophat", "zoom"]

# Arguments

_MODES = ("reflect", "grid-mirror", "constant", "nearest", "mirror", "wrap", "grid-constant", "grid-wrap")


def _mode(mode):
    if not isinstance(mode, str) or mode not in _MODES:
        raise RuntimeError("boundary mode not supported")
    return mode


def _is_scalar(x):
    return isinstance(x, (str, _numbers.Number))


def _iterable(x):
    try:
        iter(x)
    except TypeError:
        return False
    return True


def _python_function(f):
    """Refuses a ``LowLevelCallable`` and the capsule in it."""
    if type(f).__name__ in ("LowLevelCallable", "PyCapsule"):
        raise NotImplementedError("LowLevelCallable is not supported; pass a Python function")


def _is_array(x):
    """Whether ``x`` is an array to write into, not a dtype or its name."""
    return not isinstance(x, type) and hasattr(x, "__setitem__") and hasattr(x, "shape")


def _normalize_sequence(x, rank):
    """``x`` once for each of ``rank`` axes."""
    if not isinstance(x, str) and _iterable(x):
        x = list(x)
        if len(x) != rank:
            raise RuntimeError("sequence argument must have length equal to input rank")
        return x
    return [x] * rank


def _axis(axis, ndim):
    axis = _index(axis)
    if not -ndim <= axis < ndim:
        raise _nm.exceptions.AxisError(axis, ndim)
    return axis % ndim


def _check_axes(axes, ndim):
    if axes is None:
        return tuple(range(ndim))
    if _is_scalar(axes):
        axes = (_index(axes),)
    elif _iterable(axes):
        axes = tuple(_index(ax) for ax in axes)
        for ax in axes:
            if ax < -ndim or ax > ndim - 1:
                raise ValueError(f"specified axis: {ax} is out of range")
        axes = tuple(ax % ndim for ax in axes)
    else:
        raise ValueError("axes must be an integer, iterable of integers, or None")
    if len(set(axes)) != len(axes):
        raise ValueError("axes must be unique")
    return axes


def _complex_of(dtype):
    return _nm.result_type(dtype, _nm.complex64)


def _get_output(output, input, shape=None, complex_output=False):
    """The dtype of the result, and the array that it goes into if one was given."""
    shape = input.shape if shape is None else tuple(shape)
    if output is None:
        return (_complex_of(input.dtype) if complex_output else input.dtype), None
    if isinstance(output, str):
        dtype = _nm.dtype(output)
        if complex_output and dtype.kind != "c":
            raise RuntimeError("output must have complex dtype")
        if dtype.kind not in "iufc":
            raise RuntimeError("output must have numeric dtype")
        return dtype, None
    if not _is_array(output):
        dtype = _nm.dtype(output)
        if complex_output and dtype.kind != "c":
            _warnings.warn("promoting specified output dtype to complex", stacklevel=3)
            dtype = _complex_of(dtype)
        return dtype, None
    if tuple(output.shape) != shape:
        raise RuntimeError("output shape not correct")
    dtype = _nm.dtype(output.dtype)
    if complex_output and dtype.kind != "c":
        raise RuntimeError("output must have complex dtype")
    return dtype, output


def _store(result, output):
    if output is None:
        return result
    output[...] = result
    return output


def _copy(input, output):
    """``input`` as the result of a filter that changes nothing."""
    dtype, target = _get_output(output, input, complex_output=input.dtype.kind == "c")
    return _store(input.astype(dtype, casting="unsafe"), target)


def _zeros(output, input):
    """The array to write into: the one that was given, or a new one."""
    dtype, target = _get_output(output, input)
    return _nm.zeros(input.shape, dtype) if target is None else target


def _join(re, im, dtype):
    out = _nm.empty(re.shape, dtype)
    out.real[...] = re
    out.imag[...] = im
    return out


# Filters of one axis


def _by_parts(filter_, input, weights, output, cval, **kwargs):
    """A linear filter of complex numbers as those of their parts."""
    dtype, target = _get_output(output, input, complex_output=True)
    part = _nm.float32 if dtype == _nm.complex64 else _nm.float64
    complex_cval = isinstance(cval, complex) or getattr(getattr(cval, "dtype", None), "kind", None) == "c"
    cre, cim = (complex(cval).real, complex(cval).imag) if complex_cval else (cval, 0.0)

    def run(x, w, c, o=part):
        return filter_(x, w, output=o, cval=c, **kwargs)

    if input.dtype.kind == "c" and weights.dtype.kind == "c":
        re = run(input.real, weights.real, cre)
        re -= run(input.imag, weights.imag, cim, None)
        im = run(input.real, weights.imag, cre)
        im += run(input.imag, weights.real, cim, None)
    elif input.dtype.kind == "c":
        re, im = run(input.real, weights, cre), run(input.imag, weights, cim)
    else:
        if complex_cval:
            raise ValueError("Cannot provide a complex-valued cval when the input is real.")
        re, im = run(input, weights.real, cval), run(input, weights.imag, cval)
    return _store(_join(re, im, dtype), target)


def correlate1d(input, weights, axis=-1, output=None, mode="reflect", cval=0.0, origin=0):
    input, weights = _nm.asarray(input), _nm.asarray(weights)
    if input.dtype.kind == "c" or weights.dtype.kind == "c":
        if weights.dtype.kind == "c":
            weights = weights.conj().astype(_nm.complex128)
        return _by_parts(correlate1d, input, weights, output, cval, axis=axis, mode=mode, origin=origin)
    dtype, target = _get_output(output, input)
    weights = weights.astype(_nm.float64)
    if weights.ndim != 1 or weights.shape[0] < 1:
        raise RuntimeError("no filter weights given")
    axis = _axis(axis, input.ndim)
    if origin < -(len(weights) // 2) or origin > (len(weights) - 1) // 2:
        raise ValueError("Invalid origin; origin must satisfy -(len(weights) // 2) <= origin <= (len(weights)-1) // 2")
    result = _ndimage.correlate1d(input, weights.tolist(), axis, _mode(mode), cval, origin, dtype.name)
    return _store(result, target)


def convolve1d(input, weights, axis=-1, output=None, mode="reflect", cval=0.0, origin=0):
    weights = _nm.asarray(weights)[::-1]
    origin = -origin
    if not weights.shape[0] & 1:
        origin -= 1
    if weights.dtype.kind == "c":
        weights = weights.conj()
    return correlate1d(input, weights, axis, output, mode, cval, origin)


def _gaussian_kernel1d(sigma, order, radius):
    if order < 0:
        raise ValueError("order must be non-negative")
    return _ndimage.gaussian_kernel1d(sigma, _index(order), radius)


def gaussian_filter1d(input, sigma, axis=-1, order=0, output=None, mode="reflect", cval=0.0, truncate=4.0, *,
                      radius=None):
    sigma = float(sigma)
    lw = int(truncate * sigma + 0.5) if radius is None else radius
    if not isinstance(lw, _numbers.Integral) or lw < 0:
        raise ValueError("Radius must be a nonnegative integer.")
    weights = _gaussian_kernel1d(sigma, order, int(lw))[::-1]
    return correlate1d(input, weights, axis, output, mode, cval, 0)


def gaussian_filter(input, sigma, order=0, output=None, mode="reflect", cval=0.0, truncate=4.0, *, radius=None,
                    axes=None):
    input = _nm.asarray(input)
    dtype, target = _get_output(output, input)
    axes = _check_axes(axes, input.ndim)
    n = len(axes)
    steps = [step for step in zip(axes, _normalize_sequence(sigma, n), _normalize_sequence(order, n),
                                  _normalize_sequence(mode, n), _normalize_sequence(radius, n), strict=True)
             if step[1] > 1e-15]
    if not steps:
        return _copy(input, output)
    for ax, sd, derivative, how, reach in steps:
        input = gaussian_filter1d(input, sd, ax, derivative, dtype, how, cval, truncate, radius=reach)
    return _store(input, target)


def uniform_filter1d(input, size, axis=-1, output=None, mode="reflect", cval=0.0, origin=0):
    input = _nm.asarray(input)
    axis = _axis(axis, input.ndim)
    if size < 1:
        raise RuntimeError("incorrect filter size")
    dtype, target = _get_output(output, input, complex_output=input.dtype.kind == "c")
    if size // 2 + origin < 0 or size // 2 + origin >= size:
        raise ValueError("invalid origin")
    mode = _mode(mode)
    if input.dtype.kind != "c":
        return _store(_ndimage.uniform_filter1d(input, size, axis, mode, cval, origin, dtype.name), target)
    part = "float32" if dtype == _nm.complex64 else "float64"
    cval = complex(cval)
    re = _ndimage.uniform_filter1d(input.real, size, axis, mode, cval.real, origin, part)
    im = _ndimage.uniform_filter1d(input.imag, size, axis, mode, cval.imag, origin, part)
    return _store(_join(re, im, dtype), target)


def uniform_filter(input, size=3, output=None, mode="reflect", cval=0.0, origin=0, *, axes=None):
    input = _nm.asarray(input)
    dtype, target = _get_output(output, input, complex_output=input.dtype.kind == "c")
    axes = _check_axes(axes, input.ndim)
    n = len(axes)
    steps = [step for step in zip(axes, _normalize_sequence(size, n), _normalize_sequence(origin, n),
                                  _normalize_sequence(mode, n), strict=True)
             if step[1] > 1]
    if not steps:
        return _copy(input, output)
    for ax, width, shift, how in steps:
        input = uniform_filter1d(input, int(width), ax, dtype, how, cval, shift)
    return _store(input, target)


def _extremum1d(input, size, axis, output, mode, cval, origin, minimum):
    input = _nm.asarray(input)
    if input.dtype.kind == "c":
        raise TypeError("Complex type not supported")
    axis = _axis(axis, input.ndim)
    if size < 1:
        raise RuntimeError("incorrect filter size")
    dtype, target = _get_output(output, input)
    if size // 2 + origin < 0 or size // 2 + origin >= size:
        raise ValueError("invalid origin")
    result = _ndimage.extremum_filter1d(input, size, axis, _mode(mode), cval, origin, dtype.name, minimum)
    return _store(result, target)


def minimum_filter1d(input, size, axis=-1, output=None, mode="reflect", cval=0.0, origin=0):
    return _extremum1d(input, size, axis, output, mode, cval, origin, True)


def maximum_filter1d(input, size, axis=-1, output=None, mode="reflect", cval=0.0, origin=0):
    return _extremum1d(input, size, axis, output, mode, cval, origin, False)


def generic_filter1d(input, function, filter_size, axis=-1, output=None, mode="reflect", cval=0.0, origin=0,
                     extra_arguments=(), extra_keywords=None):
    _python_function(function)
    input = _nm.asarray(input)
    if input.dtype.kind == "c":
        raise TypeError("Complex type not supported")
    dtype, target = _get_output(output, input)
    if filter_size < 1:
        raise RuntimeError("invalid filter size")
    axis = _axis(axis, input.ndim)
    if filter_size // 2 + origin < 0 or filter_size // 2 + origin >= filter_size:
        raise ValueError("invalid origin")
    result = _ndimage.generic_filter1d(input, function, filter_size, axis, _mode(mode), cval, origin, dtype.name,
                                       extra_arguments, {} if extra_keywords is None else extra_keywords)
    return _store(result, target)


# Derivatives


def _difference(input, axis, output, mode, cval, smooth):
    input = _nm.asarray(input)
    axis = _axis(axis, input.ndim)
    dtype, target = _get_output(output, input)
    modes = _normalize_sequence(mode, input.ndim)
    result = correlate1d(input, [-1, 0, 1], axis, dtype, modes[axis], cval, 0)
    for other in range(input.ndim):
        if other != axis:
            result = correlate1d(result, smooth, other, dtype, modes[other], cval, 0)
    return _store(result, target)


def prewitt(input, axis=-1, output=None, mode="reflect", cval=0.0):
    return _difference(input, axis, output, mode, cval, [1, 1, 1])


def sobel(input, axis=-1, output=None, mode="reflect", cval=0.0):
    return _difference(input, axis, output, mode, cval, [1, 2, 1])


def generic_laplace(input, derivative2, output=None, mode="reflect", cval=0.0, extra_arguments=(),
                    extra_keywords=None, *, axes=None):
    extra_keywords = {} if extra_keywords is None else extra_keywords
    input = _nm.asarray(input)
    output = _zeros(output, input)
    axes = _check_axes(axes, input.ndim)
    if not axes:
        output[...] = input
        return output
    modes = _normalize_sequence(mode, len(axes))
    derivative2(input, axes[0], output, modes[0], cval, *extra_arguments, **extra_keywords)
    for axis, how in zip(axes[1:], modes[1:], strict=True):
        output += derivative2(input, axis, output.dtype, how, cval, *extra_arguments, **extra_keywords)
    return output


def laplace(input, output=None, mode="reflect", cval=0.0, *, axes=None):
    def derivative2(input, axis, output, mode, cval):
        return correlate1d(input, [1, -2, 1], axis, output, mode, cval, 0)

    return generic_laplace(input, derivative2, output, mode, cval, axes=axes)


def gaussian_laplace(input, sigma, output=None, mode="reflect", cval=0.0, *, axes=None, **kwargs):
    input = _nm.asarray(input)

    def derivative2(input, axis, output, mode, cval, sigma, **kwargs):
        order = [0] * input.ndim
        order[axis] = 2
        return gaussian_filter(input, sigma, order, output, mode, cval, **kwargs)

    axes = _check_axes(axes, input.ndim)
    sigma = _normalize_sequence(sigma, len(axes))
    if len(axes) < input.ndim:
        sigma = _spread(sigma, axes, input.ndim, 0)
    return generic_laplace(input, derivative2, output, mode, cval, extra_arguments=(sigma,), extra_keywords=kwargs,
                           axes=axes)


def generic_gradient_magnitude(input, derivative, output=None, mode="reflect", cval=0.0, extra_arguments=(),
                               extra_keywords=None, *, axes=None):
    extra_keywords = {} if extra_keywords is None else extra_keywords
    input = _nm.asarray(input)
    output = _zeros(output, input)
    axes = _check_axes(axes, input.ndim)
    if not axes:
        output[...] = input
        return output
    modes = _normalize_sequence(mode, len(axes))
    derivative(input, axes[0], output, modes[0], cval, *extra_arguments, **extra_keywords)
    output[...] = _nm.asarray(output) * _nm.asarray(output)
    for axis, how in zip(axes[1:], modes[1:], strict=True):
        part = derivative(input, axis, output.dtype, how, cval, *extra_arguments, **extra_keywords)
        output += part * part
    output[...] = _nm.sqrt(_nm.asarray(output))
    return output


def gaussian_gradient_magnitude(input, sigma, output=None, mode="reflect", cval=0.0, *, axes=None, **kwargs):
    input = _nm.asarray(input)

    def derivative(input, axis, output, mode, cval, sigma, **kwargs):
        order = [0] * input.ndim
        order[axis] = 1
        return gaussian_filter(input, sigma, order, output, mode, cval, **kwargs)

    return generic_gradient_magnitude(input, derivative, output, mode, cval, extra_arguments=(sigma,),
                                      extra_keywords=kwargs, axes=axes)


# Filters with a window of several axes


def _spread(values, axes, ndim, rest):
    """``values`` of ``axes`` among those of ``ndim`` axes, the others being ``rest``."""
    out = [rest] * ndim
    for value, axis in zip(values, axes, strict=False):
        out[axis] = value
    return out


def _expand_origin(ndim, axes, origin):
    origins = _normalize_sequence(origin, len(axes))
    return _spread(origins, axes, ndim, 0) if len(axes) < ndim else origins


def _expand_footprint(ndim, axes, footprint, name="footprint"):
    if len(axes) < ndim:
        if footprint.ndim != len(axes):
            raise RuntimeError(f"{name}.ndim ({footprint.ndim}) must match len(axes) ({len(axes)})")
        footprint = _nm.expand_dims(footprint, tuple(ax for ax in range(ndim) if ax not in axes))
    return footprint


def _reverse(a):
    return a[(slice(None, None, -1),) * a.ndim]


def _correlate_or_convolve(input, weights, output, mode, cval, origin, convolution, axes):
    input, weights = _nm.asarray(input), _nm.asarray(weights)
    if input.dtype.kind == "c" or weights.dtype.kind == "c":
        if weights.dtype.kind == "c" and not convolution:
            weights = weights.conj()
        return _by_parts(_correlate_or_convolve, input, weights, output, cval, mode=mode, origin=origin,
                         convolution=convolution, axes=axes)
    axes = _check_axes(axes, input.ndim)
    weights = _expand_footprint(input.ndim, axes, weights.astype(_nm.float64), "weights")
    origins = _expand_origin(input.ndim, axes, origin)
    shape = [n for n in weights.shape if n > 0]
    if len(shape) != input.ndim:
        raise RuntimeError(f"weights.ndim ({len(shape)}) must match len(axes) ({len(axes)})")
    if convolution:
        weights = _reverse(weights)
        origins = [-o - (not n & 1) for o, n in zip(origins, weights.shape, strict=True)]
    for o, n in zip(origins, shape, strict=True):
        if o < -(n // 2) or o > (n - 1) // 2:
            raise ValueError("Invalid origin; origin must satisfy "
                             "-(weights.shape[k] // 2) <= origin[k] <= (weights.shape[k]-1) // 2")
    dtype, target = _get_output(output, input)
    if not isinstance(mode, str) and _iterable(mode):
        raise RuntimeError("A sequence of modes is not supported")
    result = _ndimage.correlate(input, weights, origins, _mode(mode), cval, dtype.name)
    return _store(result, target)


def correlate(input, weights, output=None, mode="reflect", cval=0.0, origin=0, *, axes=None):
    return _correlate_or_convolve(input, weights, output, mode, cval, origin, False, axes)


def convolve(input, weights, output=None, mode="reflect", cval=0.0, origin=0, *, axes=None):
    return _correlate_or_convolve(input, weights, output, mode, cval, origin, True, axes)


def _min_or_max_filter(input, size, footprint, structure, output, mode, cval, origin, minimum, axes=None):
    if size is not None and footprint is not None:
        _warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=3)
    separable = False
    if structure is None:
        if footprint is None:
            if size is None:
                raise RuntimeError("no footprint provided")
            separable = True
        else:
            footprint = _nm.asarray(footprint, dtype=bool)
            if not footprint.any():
                raise ValueError("All-zero footprint is not supported.")
            if footprint.all():
                size, footprint, separable = footprint.shape, None, True
    else:
        structure = _nm.asarray(structure, dtype=_nm.float64)
        footprint = _nm.ones(structure.shape, bool) if footprint is None else _nm.asarray(footprint, dtype=bool)
    input = _nm.asarray(input)
    if input.dtype.kind == "c":
        raise TypeError("Complex type not supported")
    dtype, target = _get_output(output, input)
    axes = _check_axes(axes, input.ndim)
    n = len(axes)
    if separable:
        steps = [step for step in zip(axes, _normalize_sequence(size, n), _normalize_sequence(origin, n),
                                      _normalize_sequence(mode, n), strict=True)
                 if step[1] > 1]
        if not steps:
            return _copy(input, output)
        for ax, width, shift, how in steps:
            input = _extremum1d(input, int(width), ax, dtype, how, cval, shift, minimum)
        return _store(input, target)
    footprint = _expand_footprint(input.ndim, axes, footprint)
    origins = _expand_origin(input.ndim, axes, origin)
    shape = [n for n in footprint.shape if n > 0]
    if len(shape) != input.ndim:
        raise RuntimeError(f"footprint.ndim ({footprint.ndim}) must match len(axes) ({len(axes)})")
    for o, length in zip(origins, shape, strict=True):
        if length // 2 + o < 0 or length // 2 + o >= length:
            raise ValueError("invalid origin")
    if structure is not None:
        if structure.ndim != len(axes):
            raise RuntimeError("structure array has incorrect shape")
        if len(axes) != input.ndim:
            structure = _nm.expand_dims(structure, tuple(ax for ax in range(input.ndim) if ax not in axes))
    if not isinstance(mode, str) and _iterable(mode):
        raise RuntimeError("A sequence of modes is not supported for non-separable footprints")
    result = _ndimage.extremum_filter(input, footprint, structure, origins, _mode(mode), cval, dtype.name, minimum)
    return _store(result, target)


def minimum_filter(input, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0, *, axes=None):
    return _min_or_max_filter(input, size, footprint, None, output, mode, cval, origin, True, axes)


def maximum_filter(input, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0, *, axes=None):
    return _min_or_max_filter(input, size, footprint, None, output, mode, cval, origin, False, axes)


def _footprint_of(input, size, footprint, output, origin, axes):
    """The footprint and the origins of a filter with a window, of all the axes of ``input``."""
    if size is not None and footprint is not None:
        _warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=3)
    if input.dtype.kind == "c":
        raise TypeError("Complex type not supported")
    axes = _check_axes(axes, input.ndim)
    if footprint is None:
        if size is None:
            raise RuntimeError("no footprint or filter size provided")
        footprint = _nm.ones(tuple(_normalize_sequence(size, len(axes))), dtype=bool)
    else:
        footprint = _nm.asarray(footprint, dtype=bool)
    footprint = _expand_footprint(input.ndim, axes, footprint)
    origins = _expand_origin(input.ndim, axes, origin)
    shape = [n for n in footprint.shape if n > 0]
    if len(shape) != input.ndim:
        raise RuntimeError(f"footprint.ndim ({footprint.ndim}) must match len(axes) ({len(axes)})")
    for o, length in zip(origins, shape, strict=True):
        if length // 2 + o < 0 or length // 2 + o >= length:
            raise ValueError("invalid origin")
    return footprint, origins, axes


def _rank(input, rank, size, footprint, output, mode, cval, origin, operation, axes):
    input = _nm.asarray(input)
    footprint, origins, axes = _footprint_of(input, size, footprint, output, origin, axes)
    if not isinstance(mode, str) and _iterable(mode):
        mode = _spread(_normalize_sequence(mode, len(axes)), axes, input.ndim, "constant")
    count = int(footprint.sum())
    if operation == "median":
        rank = count // 2
    elif operation == "percentile":
        percentile = rank
        if percentile < 0.0:
            percentile += 100.0
        if percentile < 0 or percentile > 100:
            raise RuntimeError("invalid percentile")
        rank = count - 1 if percentile == 100.0 else int(float(count) * percentile / 100.0)
    if rank < 0:
        rank += count
    if rank < 0 or rank >= count:
        raise RuntimeError("rank not within filter footprint size")
    if rank == 0 or rank == count - 1:
        return _min_or_max_filter(input, None, footprint, None, output, mode, cval, origins, rank == 0)
    dtype, target = _get_output(output, input)
    if not isinstance(mode, str) and _iterable(mode):
        raise RuntimeError("A sequence of modes is not supported by non-separable rank filters")
    result = _ndimage.rank_filter(input, footprint, int(rank), origins, _mode(mode), cval, dtype.name)
    return _store(result, target)


def rank_filter(input, rank, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0, *,
                axes=None):
    return _rank(input, _index(rank), size, footprint, output, mode, cval, origin, "rank", axes)


def median_filter(input, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0, *, axes=None):
    return _rank(input, 0, size, footprint, output, mode, cval, origin, "median", axes)


def percentile_filter(input, percentile, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0,
                      *, axes=None):
    return _rank(input, percentile, size, footprint, output, mode, cval, origin, "percentile", axes)


def generic_filter(input, function, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0,
                   extra_arguments=(), extra_keywords=None, *, axes=None):
    _python_function(function)
    input = _nm.asarray(input)
    footprint, origins, _ = _footprint_of(input, size, footprint, output, origin, axes)
    dtype, target = _get_output(output, input)
    result = _ndimage.generic_filter(input, function, footprint, origins, _mode(mode), cval, dtype.name,
                                     extra_arguments, {} if extra_keywords is None else extra_keywords)
    return _store(result, target)


def _windows(x, size):
    """The windows of ``size`` over the last axes of ``x``, as new axes at the end."""
    n = len(size)
    index = [slice(None)] * (x.ndim - n)
    for k, (length, window) in enumerate(zip(x.shape[x.ndim - n:], size, strict=True)):
        starts, within = [1] * (2 * n), [1] * (2 * n)
        starts[k], within[n + k] = length - window + 1, window
        index.append(_nm.arange(length - window + 1).reshape(starts) + _nm.arange(window).reshape(within))
    return x[tuple(index)]


def vectorized_filter(input, function, *, size=None, footprint=None, output=None, mode="reflect", cval=None,
                      origin=None, axes=None, batch_memory=2**30):
    input = _nm.asarray(input)
    if not callable(function):
        raise ValueError("`function` must be a callable.")  # noqa: TRY004 - as SciPy
    if size is None and footprint is None:
        raise ValueError("Either `size` or `footprint` must be provided.")
    if size is not None and footprint is not None:
        raise ValueError("Either `size` or `footprint` may be provided, not both.")
    if axes is None:
        axes = tuple(range(-input.ndim, 0))
    elif _is_scalar(axes):
        axes = (axes,)
    n = len(axes)
    batch = input.ndim - n
    if n > input.ndim:
        raise ValueError("The length of `axes` may not exceed the dimensionality of `input`(`input.ndim`).")
    footprinted = function
    if size is not None:
        size = (size,) * n if _is_scalar(size) else tuple(size)
        if not all(isinstance(i, _numbers.Integral) and i > 0 for i in size):
            raise ValueError("All elements of `size` must be positive integers.")
    else:
        footprint = _nm.asarray(footprint, dtype=bool)
        size = footprint.shape

        def footprinted(view, *args, axis=-1, **kwargs):
            return function(view[..., footprint], *args, axis=-1, **kwargs)

    if n != len(size):
        raise ValueError("`axes` must be compatible with the dimensionality of the window specified by `size` or "
                         "`footprint`.")
    if origin is None:
        origin = (0,) * n
    else:
        origin = (origin,) * n if _is_scalar(origin) else tuple(origin)
        if not all(isinstance(i, _numbers.Integral) for i in origin):
            raise ValueError("All elements of `origin` must be integers.")
        if len(origin) != n:
            raise ValueError("`origin` must be an integer or tuple of integers with length equal to the number of "
                             "axes.")
    valid = {"reflect", "constant", "nearest", "mirror", "wrap", "grid-mirror", "grid-constant", "grid-wrap", "valid"}
    if mode not in valid:
        raise ValueError(f"`mode` must be one of {valid}.")
    mode = {"nearest": "edge", "reflect": "symmetric", "mirror": "reflect", "grid-mirror": "reflect",
            "grid-constant": "constant", "grid-wrap": "wrap"}.get(mode, mode)
    if mode == "valid" and any(origin):
        raise ValueError("`mode='valid'` is incompatible with use of `origin`.")
    if cval is None:
        cval = 0.0
    elif mode != "constant":
        raise ValueError("Use of `cval` is compatible only with `mode='constant'`.")
    if _nm.asarray(cval).dtype.kind not in "iufc":
        raise ValueError("`cval` must include only numbers.")
    memory = _nm.asarray(batch_memory)
    if memory.ndim != 0 or memory.dtype.kind not in "iufc" or memory <= 0:
        raise ValueError("`batch_memory` must be positive number.")

    working = tuple(range(-n, 0))
    moved = _nm.moveaxis(input, axes, working)
    out = None if output is None else _nm.moveaxis(output, axes, working)
    if moved.size == 0:
        return input
    if input.ndim == 0 and not size:
        return _nm.asarray(footprinted(input if footprint is None else input[footprint], axis=()))
    if mode != "valid":
        kwargs = {"constant_values": cval} if mode == "constant" else {}
        borders = tuple((i // 2 + j, (i - 1) // 2 - j) for i, j in zip(size, origin, strict=True))
        moved = _nm.pad(moved, ((0, 0),) * batch + borders, mode=mode, **kwargs)
    shape = moved.shape[:batch] + tuple(length - w + 1 for length, w in zip(moved.shape[batch:], size, strict=True))

    def apply(part):
        return footprinted(_windows(part, size), axis=working)

    if not working:
        result = footprinted(moved, axis=working)
    else:
        chunk = _math.prod(shape[1:]) * _math.prod(size) * moved.dtype.itemsize
        step = min(shape[0], batch_memory // chunk)
        if step < 1:
            raise ValueError("`batch_memory` is insufficient for minimum chunk size.")
        if step == shape[0]:
            result = apply(moved)
        else:
            parts = []
            step = int(step)
            for start in range(0, shape[0], step):
                stop = min(start + step, shape[0])
                # The rows of the first axis that the windows of these rows read.
                reach = size[0] - 1 if batch == 0 else 0
                parts.append(apply(moved[start:stop + reach]))
            result = _nm.concatenate(parts, axis=0)
    if out is not None:
        out[...] = result
        result = out
    return _nm.moveaxis(result, working, axes)


# Binary morphology


def generate_binary_structure(rank, connectivity):
    if rank < 1:
        return _nm.asarray(True)
    return _ndimage.generate_binary_structure(rank, int(max(connectivity, 1)))


def iterate_structure(structure, iterations, origin=None):
    structure = _nm.asarray(structure)
    if iterations < 2:
        return structure.copy()
    more = iterations - 1
    shape = [n + more * (n - 1) for n in structure.shape]
    start = [more * (n // 2) for n in structure.shape]
    out = _nm.zeros(shape, bool)
    out[tuple(slice(a, a + n) for a, n in zip(start, structure.shape, strict=True))] = structure != 0
    out = binary_dilation(out, structure, iterations=more)
    if origin is None:
        return out
    return out, [iterations * o for o in _normalize_sequence(origin, structure.ndim)]


def _binary(input, structure, iterations, mask, output, border_value, origin, dilate, axes):
    try:
        iterations = _index(iterations)
    except TypeError as e:
        raise TypeError("iterations parameter should be an integer") from e
    input = _nm.asarray(input)
    if input.dtype.kind == "c":
        raise TypeError("Complex type not supported")
    axes = _check_axes(axes, input.ndim)
    if structure is None:
        structure = generate_binary_structure(len(axes), 1)
    else:
        structure = _nm.asarray(structure, dtype=bool)
    if input.ndim > len(axes):
        structure = _expand_footprint(input.ndim, axes, structure, name="structure")
    if structure.ndim != input.ndim:
        raise RuntimeError("structure and input must have same dimensionality")
    if structure.size < 1:
        raise RuntimeError("structure must not be empty")
    if mask is not None:
        mask = _nm.asarray(mask)
        if mask.shape != input.shape:
            raise RuntimeError("mask and input must have equal sizes")
    origins = _expand_origin(input.ndim, axes, _normalize_sequence(origin, len(axes)))
    for o, n in zip(origins, structure.shape, strict=True):
        # SciPy looks up the element at the shifted centre of the structure.
        if (-o - (n % 2 == 0) if dilate else o) + n // 2 >= n:
            raise IndexError("origin is outside the structure")
    target = output if _is_array(output) else None
    if target is None:
        dtype, _ = _get_output(bool, input)
    else:
        if _nm.dtype(target.dtype).kind == "c":
            raise TypeError("Complex output type not supported")
        dtype, _ = _get_output(target, input)
    result = _ndimage.binary_morphology(input, structure, mask, iterations, bool(border_value), origins, dilate,
                                        dtype.name)
    return _store(result, target)


def binary_erosion(input, structure=None, iterations=1, mask=None, output=None, border_value=0, origin=0,
                   brute_force=False, *, axes=None):
    return _binary(input, structure, iterations, mask, output, border_value, origin, False, axes)


def binary_dilation(input, structure=None, iterations=1, mask=None, output=None, border_value=0, origin=0,
                    brute_force=False, *, axes=None):
    return _binary(input, structure, iterations, mask, output, border_value, origin, True, axes)


def binary_opening(input, structure=None, iterations=1, output=None, origin=0, mask=None, border_value=0,
                   brute_force=False, *, axes=None):
    input = _nm.asarray(input)
    axes = _check_axes(axes, input.ndim)
    if structure is None:
        structure = generate_binary_structure(len(axes), 1)
    tmp = binary_erosion(input, structure, iterations, mask, None, border_value, origin, brute_force, axes=axes)
    return binary_dilation(tmp, structure, iterations, mask, output, border_value, origin, brute_force, axes=axes)


def binary_closing(input, structure=None, iterations=1, output=None, origin=0, mask=None, border_value=0,
                   brute_force=False, *, axes=None):
    input = _nm.asarray(input)
    axes = _check_axes(axes, input.ndim)
    if structure is None:
        structure = generate_binary_structure(len(axes), 1)
    tmp = binary_dilation(input, structure, iterations, mask, None, border_value, origin, brute_force, axes=axes)
    return binary_erosion(tmp, structure, iterations, mask, output, border_value, origin, brute_force, axes=axes)


def binary_hit_or_miss(input, structure1=None, structure2=None, output=None, origin1=0, origin2=None, *, axes=None):
    input = _nm.asarray(input)
    axes = _check_axes(axes, input.ndim)
    structure1 = generate_binary_structure(len(axes), 1) if structure1 is None else _nm.asarray(structure1)
    if structure2 is None:
        structure2 = _nm.logical_not(structure1)
    origin1 = _normalize_sequence(origin1, len(axes))
    origin2 = origin1 if origin2 is None else _normalize_sequence(origin2, len(axes))
    if input.dtype.kind == "c":
        raise TypeError("Complex type not supported")
    hit = _binary(input, structure1, 1, None, None, 0, origin1, False, axes)
    miss = _binary(_nm.logical_not(input), structure2, 1, None, None, 1, origin2, False, axes)
    result = _nm.logical_and(hit, miss)
    if _is_array(output):
        output[...] = result
        return None
    return result


def binary_propagation(input, structure=None, mask=None, output=None, border_value=0, origin=0, *, axes=None):
    return binary_dilation(input, structure, -1, mask, output, border_value, origin, axes=axes)


def binary_fill_holes(input, structure=None, output=None, origin=0, *, axes=None):
    input = _nm.asarray(input)
    mask = _nm.logical_not(input)
    holes = binary_dilation(_nm.zeros(mask.shape, bool), structure, -1, mask, None, 1, origin, axes=axes)
    result = _nm.logical_not(holes)
    if _is_array(output):
        output[...] = result
        return None
    return result


# Grey morphology


def grey_erosion(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0, *,
                 axes=None):
    if size is None and footprint is None and structure is None:
        raise ValueError("size, footprint, or structure must be specified")
    return _min_or_max_filter(input, size, footprint, structure, output, mode, cval, origin, True, axes)


def grey_dilation(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0, *,
                  axes=None):
    if size is None and footprint is None and structure is None:
        raise ValueError("size, footprint, or structure must be specified")
    if structure is not None:
        structure = _reverse(_nm.asarray(structure))
    if footprint is not None:
        footprint = _reverse(_nm.asarray(footprint))
    input = _nm.asarray(input)
    axes = _check_axes(axes, input.ndim)
    origin = _normalize_sequence(origin, len(axes))
    for i in range(len(origin)):
        origin[i] = -origin[i]
        if footprint is not None:
            length = footprint.shape[i]
        elif structure is not None:
            length = structure.shape[i]
        else:
            length = size if _is_scalar(size) else size[i]
        if not length & 1:
            origin[i] -= 1
    return _min_or_max_filter(input, size, footprint, structure, output, mode, cval, origin, False, axes)


def _warn_size(size, footprint):
    if size is not None and footprint is not None:
        _warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=3)


def _chain(first, second, input, size, footprint, structure, output, mode, cval, origin, axes):
    input = _nm.asarray(input)
    between = None
    if input.dtype.kind == "b":
        # SciPy adds the structure to the bytes of booleans and keeps what comes out between the two passes.
        between = _nm.uint8
        output = bool if output is None else output
    tmp = first(input, size, footprint, structure, between, mode, cval, origin, axes=axes)
    return second(tmp, size, footprint, structure, output, mode, cval, origin, axes=axes)


def grey_opening(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0, *,
                 axes=None):
    _warn_size(size, footprint)
    return _chain(grey_erosion, grey_dilation, input, size, footprint, structure, output, mode, cval, origin, axes)


def grey_closing(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0, *,
                 axes=None):
    _warn_size(size, footprint)
    return _chain(grey_dilation, grey_erosion, input, size, footprint, structure, output, mode, cval, origin, axes)


def morphological_gradient(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0,
                           origin=0, *, axes=None):
    high = grey_dilation(input, size, footprint, structure, None, mode, cval, origin, axes=axes)
    low = grey_erosion(input, size, footprint, structure, output, mode, cval, origin, axes=axes)
    if _is_array(output):
        low[...] = high - _nm.asarray(low)
        return low
    return high - low


def morphological_laplace(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0,
                          origin=0, *, axes=None):
    input = _nm.asarray(input)
    high = grey_dilation(input, size, footprint, structure, None, mode, cval, origin, axes=axes)
    low = grey_erosion(input, size, footprint, structure, output, mode, cval, origin, axes=axes)
    result = (high + _nm.asarray(low) - input - input).astype(low.dtype.name, casting="unsafe")
    if _is_array(output):
        output[...] = result
        return output
    return result


def _tophat(input, size, footprint, structure, output, mode, cval, origin, axes, first, second, sign):
    input = _nm.asarray(input)
    _warn_size(size, footprint)
    tmp = _chain(first, second, input, size, footprint, structure, output, mode, cval, origin, axes)
    values = _nm.asarray(tmp)
    if input.dtype.kind == "b" and values.dtype.kind == "b":
        tmp[...] = input ^ values
    else:
        tmp[...] = input - values if sign > 0 else values - input
    return tmp


def white_tophat(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0, *,
                 axes=None):
    return _tophat(input, size, footprint, structure, output, mode, cval, origin, axes, grey_erosion, grey_dilation, 1)


def black_tophat(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0, *,
                 axes=None):
    return _tophat(input, size, footprint, structure, output, mode, cval, origin, axes, grey_dilation, grey_erosion, -1)


# Distance transforms


def _check_distance_arguments(distances, indices, return_distances, return_indices):
    errors = []
    if not return_distances and not return_indices:
        errors.append("at least one of return_distances/return_indices must be True")
    if _is_array(distances) and not return_distances:
        errors.append("return_distances must be True if distances is supplied")
    if _is_array(indices) and not return_indices:
        errors.append("return_indices must be True if indices is supplied")
    if errors:
        raise RuntimeError(", ".join(errors))


def _check_array(array, dtype, shape, name, error=RuntimeError):
    if _nm.dtype(array.dtype) != dtype:
        raise error(f"{name} array must be {_nm.dtype(dtype).name}")
    if tuple(array.shape) != tuple(shape):
        raise error(f"{name} array has wrong shape")


def _distance_results(found, wanted):
    """What of ``(distances, indices)`` to return, having stored those that were given."""
    out = []
    for value, (asked, given) in zip(found, wanted, strict=True):
        if _is_array(given):
            given[...] = value
        elif asked:
            out.append(value)
    if len(out) == 2:
        return tuple(out)
    return out[0] if out else None


def distance_transform_bf(input, metric="euclidean", sampling=None, return_distances=True, return_indices=False,
                          distances=None, indices=None):
    _check_distance_arguments(distances, indices, return_distances, return_indices)
    input = _nm.asarray(input)
    metric = metric.lower()
    if metric not in ("euclidean", "taxicab", "cityblock", "manhattan", "chessboard"):
        raise RuntimeError("distance metric not supported")
    if sampling is not None:
        sampling = [float(s) for s in _normalize_sequence(sampling, input.ndim)]
    if _is_array(distances):
        _check_array(distances, _nm.float64 if metric == "euclidean" else _nm.uint32, input.shape, "distances")
    if _is_array(indices):
        _check_array(indices, _nm.int32, (input.ndim, *input.shape), "indices")
    found = _ndimage.distance_transform_bf(input, metric, sampling)
    return _distance_results(found, [(return_distances, distances), (return_indices, indices)])


def distance_transform_cdt(input, metric="chessboard", return_distances=True, return_indices=False, distances=None,
                           indices=None):
    _check_distance_arguments(distances, indices, return_distances, return_indices)
    input = _nm.asarray(input)
    if isinstance(metric, str):
        if metric in ["taxicab", "cityblock", "manhattan"]:
            metric = generate_binary_structure(input.ndim, 1)
        elif metric == "chessboard":
            metric = generate_binary_structure(input.ndim, input.ndim)
        else:
            raise ValueError("invalid metric provided")
    else:
        try:
            metric = _nm.asarray(metric)
        except Exception as e:
            raise ValueError("invalid metric provided") from e
        if any(n != 3 for n in metric.shape):
            raise ValueError("metric sizes must be equal to 3")
        # As SciPy, which reads the bytes of the array as booleans, whatever its type: a metric of floating point ones
        # joins nothing.
        read = list(memoryview(metric.copy()).cast("B")[:metric.size])
        metric = _nm.asarray(read, dtype=bool).reshape(metric.shape)
    if _is_array(distances):
        _check_array(distances, _nm.int32, input.shape, "distances", ValueError)
    if _is_array(indices):
        _check_array(indices, _nm.int32, (input.ndim, *input.shape), "indices", ValueError)
    found = _ndimage.distance_transform_cdt(input, metric)
    return _distance_results(found, [(return_distances, distances), (return_indices, indices)])


def distance_transform_edt(input, sampling=None, return_distances=True, return_indices=False, distances=None,
                           indices=None):
    _check_distance_arguments(distances, indices, return_distances, return_indices)
    input = _nm.atleast_1d(_nm.asarray(input) != 0)
    if sampling is not None:
        sampling = [float(s) for s in _normalize_sequence(sampling, input.ndim)]
    if _is_array(indices):
        _check_array(indices, _nm.int32, (input.ndim, *input.shape), "indices")
    if _is_array(distances):
        _check_array(distances, _nm.float64, input.shape, "distances")
    found = _ndimage.distance_transform_edt(input, sampling)
    return _distance_results(found, [(return_distances, distances), (return_indices, indices)])


# Regions


def label(input, structure=None, output=None):
    input = _nm.asarray(input)
    if input.dtype.kind == "c":
        raise TypeError("Complex type not supported")
    if structure is None:
        structure = generate_binary_structure(input.ndim, 1)
    structure = _nm.asarray(structure, dtype=bool)
    if structure.ndim != input.ndim:
        raise RuntimeError("structure and input must have equal rank")
    if any(n != 3 for n in structure.shape):
        raise ValueError("structure dimensions must be equal to 3")
    given = _is_array(output)
    if given and tuple(output.shape) != input.shape:
        raise ValueError("output shape not correct")
    if input.ndim == 0:
        count = 1 if input != 0 else 0
        labels = _nm.asarray(count, dtype=_nm.int32)
    else:
        labels, count = _ndimage.label(input, structure)
    if given:
        output[...] = labels
        written = _nm.asarray(output)
    elif output is not None:
        written = output = labels.astype(_nm.dtype(output), casting="unsafe")
    else:
        written = output = labels
    if written is not labels and not (written == labels).all():
        raise RuntimeError("insufficient bit-depth in requested output type")
    return count if given else (output, count)


def find_objects(input, max_label=0):
    input = _nm.asarray(input)
    if input.dtype.kind == "c":
        raise TypeError("Complex type not supported")
    if max_label < 1:
        max_label = input.max()
        max_label = int(max_label) if input.dtype.kind == "b" else max_label
    found = _ndimage.find_objects(input, max(_index(max_label), 0))
    return [None if box is None else tuple(slice(*ends) for ends in box) for box in found]


def value_indices(arr, *, ignore_value=None):
    arr = _nm.asarray(arr)
    if ignore_value is not None:
        ignore_value = int(ignore_value)
        if arr.dtype.kind in "iu":
            limits = _nm.iinfo(arr.dtype)
            if not limits.min <= ignore_value <= limits.max:
                raise OverflowError(f"Python integer {ignore_value} out of bounds for {arr.dtype.name}")
    values, indices = _ndimage.value_indices(arr, ignore_value)
    return {values[i]: tuple(axes) for i, axes in enumerate(indices)}


# Measurements


def labeled_comprehension(input, labels, index, func, out_dtype, default, pass_positions=False):
    as_scalar = _is_scalar(index)
    input = _nm.asarray(input)
    positions = _nm.arange(input.size).reshape(input.shape) if pass_positions else None
    if labels is None:
        if index is not None:
            raise ValueError("index without defined labels")
        if not pass_positions:
            return func(input.ravel())
        return func(input.ravel(), positions.ravel())
    labels = _nm.asarray(labels)
    try:
        input, labels = _nm.broadcast_arrays(input, labels)
    except ValueError as e:
        raise ValueError("input and labels must have the same shape (excepting dimensions with width 1)") from e
    if index is None:
        mask = labels > 0
        if not pass_positions:
            return func(input[mask])
        return func(input[mask], positions[mask])
    index = _nm.atleast_1d(index)
    if _nm.any(index.astype(labels.dtype).astype(index.dtype) != index):
        raise ValueError(f"Cannot convert index values from <{index.dtype}> to <{labels.dtype}> (labels' type) "
                         "without loss of precision")
    index = index.astype(labels.dtype)
    values = input.ravel()
    wanted = index.ravel()
    groups = _ndimage.label_positions(labels, wanted)
    objects = out_dtype is object or out_dtype == "O"
    if objects:
        out = [default] * len(groups)
    else:
        out = _nm.empty(wanted.shape, out_dtype)
        out[...] = _nm.nan if default is None and out.dtype.kind == "f" else default
    # In the order of the labels, as SciPy calls the function.
    for i in _nm.argsort(wanted, kind="stable").tolist():
        where = groups[i]
        if where.size:
            out[i] = func(values[where], where) if pass_positions else func(values[where])
    if not objects:
        out = out.reshape(index.shape)
    return out[0] if as_scalar else out


def _by_label(labels, index, input):
    """``input`` and ``labels`` of one shape, and what of them ``index`` picks; None for groups."""
    labels = _nm.asarray(labels)
    input, labels = _nm.broadcast_arrays(input, labels)
    if index is None:
        return input, labels, labels > 0
    if _is_scalar(index):
        return input, labels, labels == index
    return input, labels, None


def _stats(input, labels=None, index=None, centered=False):
    def single(values):
        if not centered:
            return values.size, values.sum()
        moved = values - values.mean()
        return values.size, values.sum(), (moved * moved.conjugate()).sum()

    input = _nm.asarray(input)
    if labels is None:
        return single(input)
    input, labels, mask = _by_label(labels, index, input)
    if mask is not None:
        return single(input[mask])
    index = _nm.asarray(index)
    found = _ndimage.label_sums(input, labels, index.ravel(), centered)
    return tuple(x.reshape(index.shape) for x in found[:3 if centered else 2])


def sum_labels(input, labels=None, index=None):
    return _stats(input, labels, index)[1]


def sum(input, labels=None, index=None):
    return sum_labels(input, labels, index)


def mean(input, labels=None, index=None):
    count, total = _stats(input, labels, index)
    return total / _nm.asarray(count).astype(_nm.float64)


def variance(input, labels=None, index=None):
    count, _, squares = _stats(input, labels, index, centered=True)
    return squares / _nm.asarray(count).astype(_nm.float64)


def standard_deviation(input, labels=None, index=None):
    return _nm.sqrt(variance(input, labels, index))


def _select(input, labels, index, *what):
    """For each of ``what``, "min", "min_position", "max", "max_position" or "median", that of the input or of its
    labelled parts."""
    input = _nm.asarray(input)
    positions = _nm.arange(input.size).reshape(input.shape)

    def single(values, positions):
        result = []
        for name in what:
            if name == "median":
                result.append(_nm.median(values))
                continue
            extreme = values.min() if name.startswith("min") else values.max()
            result.append(positions[values == extreme][0] if name.endswith("position") else extreme)
        return result

    if labels is None:
        return single(input, positions)
    input, labels, mask = _by_label(labels, index, input)
    if mask is not None:
        return single(input[mask], positions.reshape(input.shape)[mask])
    index = _nm.asarray(index)
    found, first = _ndimage.grouped_order(input, labels, index.ravel())
    found = dict(zip(("min", "max", "low", "high"), (x.reshape(index.shape) for x in found), strict=True))
    values = input.ravel()

    def at(where, missing):
        out = _nm.asarray(values[_nm.where(where < 0, missing, where)])
        return out

    result = []
    for name in what:
        if name == "median":
            # For a label that is not there SciPy gives the smallest element of the first one.
            low, high = at(found["low"], first or 0), at(found["high"], first or 0)
            if low.dtype.kind in "iub":
                low, high = low.astype(_nm.float64), high.astype(_nm.float64)
            result.append((low + high) / 2.0)
        elif name.endswith("position"):
            where = found[name[:3]]
            result.append(_nm.where(where < 0, 0, where))
        else:
            where = found[name]
            out = _nm.asarray(values[_nm.where(where < 0, 0, where)])
            result.append(_nm.where(where < 0, _nm.zeros((), out.dtype), out))
    return result


def minimum(input, labels=None, index=None):
    return _select(input, labels, index, "min")[0]


def maximum(input, labels=None, index=None):
    return _select(input, labels, index, "max")[0]


def median(input, labels=None, index=None):
    return _select(input, labels, index, "median")[0]


def _coordinates(position, shape):
    """The coordinates of the element at ``position``, or of each of an array of positions."""
    steps = [_math.prod(shape[i + 1:]) for i in range(len(shape))]

    def one(p):
        return tuple((p // s) % n for s, n in zip(steps, shape, strict=True))

    if _is_scalar(position) or position.ndim == 0:
        return one(int(position))
    return [one(p) for p in position.ravel().tolist()]


def minimum_position(input, labels=None, index=None):
    return _coordinates(_select(input, labels, index, "min_position")[0], _nm.asarray(input).shape)


def maximum_position(input, labels=None, index=None):
    return _coordinates(_select(input, labels, index, "max_position")[0], _nm.asarray(input).shape)


def extrema(input, labels=None, index=None):
    shape = _nm.asarray(input).shape
    low, high, low_at, high_at = _select(input, labels, index, "min", "max", "min_position", "max_position")
    return low, high, _coordinates(low_at, shape), _coordinates(high_at, shape)


def center_of_mass(input, labels=None, index=None):
    input = _nm.asarray(input)
    total = sum_labels(input, labels, index)
    grid = _nm.indices(input.shape)
    results = [sum_labels(input * grid[d].astype(_nm.float64), labels, index) / total for d in range(input.ndim)]
    if index is None or _is_scalar(index) or labels is None:
        return tuple(results)
    return [tuple(v) for v in _nm.stack(results).T]


def histogram(input, min, max, bins, labels=None, index=None):
    how = (bins, (min, max)) if min < max else (_nm.linspace(min, max, bins + 1),)

    def count(values):
        return _nm.histogram(values.astype(_nm.uint8) if values.dtype.kind == "b" else values, *how)[0]

    return labeled_comprehension(input, labels, index, count, object, None, pass_positions=False)


def watershed_ift(input, markers, structure=None, output=None):
    input = _nm.asarray(input)
    if input.dtype.name not in ("uint8", "uint16"):
        raise TypeError("only 8 and 16 unsigned inputs are supported")
    if structure is None:
        structure = generate_binary_structure(input.ndim, 1)
    structure = _nm.asarray(structure, dtype=bool)
    if structure.ndim != input.ndim:
        raise RuntimeError("structure and input must have equal rank")
    if any(n != 3 for n in structure.shape):
        raise RuntimeError("structure dimensions must be equal to 3")
    markers = _nm.asarray(markers)
    if input.shape != markers.shape:
        raise RuntimeError("input and markers must have equal shape")
    if markers.dtype.kind != "i":
        raise RuntimeError("marker should be of integer type")
    target = output if _is_array(output) else None
    if target is None:
        dtype = markers.dtype
    else:
        dtype, _ = _get_output(target, input)
        if dtype.kind != "i":
            raise RuntimeError("output should be of integer type")
    return _store(_ndimage.watershed_ift(input, markers, structure, dtype.name), target)


# Interpolation


def _check_order(order, least=0):
    if order < least or order > 5:
        raise RuntimeError("spline order not supported")


def _split(run, input, cval, dtype, target):
    """A real transform of each part of complex numbers, into one array."""
    part = _nm.dtype("float32" if dtype == _nm.complex64 else "float64")
    cval = complex(cval)
    return _store(_join(run(input.real, part, cval.real), run(input.imag, part, cval.imag), dtype), target)


def spline_filter1d(input, order=3, axis=-1, output=_nm.float64, mode="mirror"):
    _check_order(order)
    input = _nm.asarray(input)
    complex_output = input.dtype.kind == "c"
    dtype, target = _get_output(output, input, complex_output=complex_output)
    if complex_output:
        return _split(lambda x, part, _: spline_filter1d(x, order, axis, part, mode), input, 0, dtype, target)
    if order in [0, 1]:
        return _store(input.astype(dtype, casting="unsafe"), target)
    result = _ndimage.spline_filter1d(input, order, _axis(axis, input.ndim), _mode(mode), dtype.name)
    return _store(result, target)


def spline_filter(input, order=3, output=_nm.float64, mode="mirror"):
    _check_order(order, 2)
    input = _nm.asarray(input)
    complex_output = input.dtype.kind == "c"
    dtype, target = _get_output(output, input, complex_output=complex_output)
    if complex_output:
        return _split(lambda x, part, _: spline_filter(x, order, part, mode), input, 0, dtype, target)
    return _store(_ndimage.spline_filter(input, order, _mode(mode), dtype.name), target)


def geometric_transform(input, mapping, output_shape=None, output=None, order=3, mode="constant", cval=0.0,
                        prefilter=True, extra_arguments=(), extra_keywords=None):
    _check_order(order)
    input = _nm.asarray(input)
    output_shape = input.shape if output_shape is None else tuple(output_shape)
    if input.ndim < 1 or len(output_shape) < 1:
        raise RuntimeError("input and output rank must be > 0")
    _python_function(mapping)
    keywords = {} if extra_keywords is None else extra_keywords
    complex_output = input.dtype.kind == "c"
    dtype, target = _get_output(output, input, output_shape, complex_output)

    def run(x, o, c):
        return _ndimage.geometric_transform(x, mapping, output_shape, order, _mode(mode), c, bool(prefilter), o.name,
                                            tuple(extra_arguments), keywords)

    if complex_output:
        return _split(run, input, cval, dtype, target)
    return _store(run(input, dtype, cval), target)


def map_coordinates(input, coordinates, output=None, order=3, mode="constant", cval=0.0, prefilter=True):
    _check_order(order)
    input, coordinates = _nm.asarray(input), _nm.asarray(coordinates)
    if coordinates.dtype.kind == "c":
        raise TypeError("Complex type not supported")
    output_shape = coordinates.shape[1:]
    if input.ndim < 1 or len(output_shape) < 1:
        raise RuntimeError("input and output rank must be > 0")
    if coordinates.shape[0] != input.ndim:
        raise RuntimeError("invalid shape for coordinate array")
    complex_output = input.dtype.kind == "c"
    dtype, target = _get_output(output, input, output_shape, complex_output)

    def run(x, o, c):
        return _ndimage.map_coordinates(x, coordinates, order, _mode(mode), c, bool(prefilter), o.name)

    if complex_output:
        return _split(run, input, cval, dtype, target)
    return _store(run(input, dtype, cval), target)


def affine_transform(input, matrix, offset=0.0, output_shape=None, output=None, order=3, mode="constant", cval=0.0,
                     prefilter=True):
    _check_order(order)
    input = _nm.asarray(input)
    if output_shape is None:
        output_shape = output.shape if _is_array(output) else input.shape
    output_shape = tuple(output_shape)
    if input.ndim < 1 or len(output_shape) < 1:
        raise RuntimeError("input and output rank must be > 0")
    complex_output = input.dtype.kind == "c"
    dtype, target = _get_output(output, input, output_shape, complex_output)
    matrix = _nm.asarray(matrix, dtype=_nm.float64)
    ndim = input.ndim
    if matrix.ndim not in [1, 2] or matrix.shape[0] < 1:
        raise RuntimeError("no proper affine matrix provided")
    if matrix.ndim == 2 and matrix.shape[1] == ndim + 1 and matrix.shape[0] in [ndim, ndim + 1]:
        if matrix.shape[0] == ndim + 1:
            expected = [0] * ndim + [1]
            if not _nm.all(matrix[ndim] == _nm.asarray(expected)):
                raise ValueError(f"Expected homogeneous transformation matrix with shape {matrix.shape} for image "
                                 f"shape {input.shape}, but bottom row was not equal to {expected}")
        offset = matrix[:ndim, ndim]
        matrix = matrix[:ndim, :ndim]
    if matrix.shape[0] != ndim:
        raise RuntimeError("affine matrix has wrong number of rows")
    if matrix.ndim == 2 and matrix.shape[1] != len(output_shape):
        raise RuntimeError("affine matrix has wrong number of columns")
    offset = _nm.asarray(_normalize_sequence(offset, ndim), dtype=_nm.float64)
    if offset.ndim != 1 or offset.shape[0] < 1:
        raise RuntimeError("no proper offset provided")
    offset = offset.tolist()
    diagonal = matrix.ndim == 1
    matrix = matrix.ravel().tolist()
    if diagonal:
        shifts = [o / m if m else _math.copysign(_math.inf, o) if o else _math.nan
                  for o, m in zip(offset, matrix, strict=True)]

    def run(x, o, c):
        rest = (order, _mode(mode), c, bool(prefilter), o.name)
        if diagonal:
            return _ndimage.zoom_shift(x, matrix, shifts, False, output_shape, *rest)
        return _ndimage.affine_transform(x, matrix, offset, output_shape, *rest)

    if complex_output:
        return _split(run, input, cval, dtype, target)
    return _store(run(input, dtype, cval), target)


def _zoom_shift(input, zoom, shift, grid_mode, dtype, target, order, mode, cval, prefilter):
    shape = input.shape if target is None else target.shape

    def run(x, o, c):
        return _ndimage.zoom_shift(x, zoom, shift, grid_mode, tuple(shape), order, _mode(mode), c, bool(prefilter),
                                   o.name)

    if input.dtype.kind == "c":
        return _split(run, input, cval, dtype, target)
    return _store(run(input, dtype, cval), target)


def shift(input, shift, output=None, order=3, mode="constant", cval=0.0, prefilter=True):
    _check_order(order)
    input = _nm.asarray(input)
    if input.ndim < 1:
        raise RuntimeError("input and output rank must be > 0")
    dtype, target = _get_output(output, input, complex_output=input.dtype.kind == "c")
    back = [-float(s) for s in _normalize_sequence(shift, input.ndim)]
    return _zoom_shift(input, [1.0] * input.ndim, back, False, dtype, target, order, mode, cval, prefilter)


def zoom(input, zoom, output=None, order=3, mode="constant", cval=0.0, prefilter=True, *, grid_mode=False):
    _check_order(order)
    input = _nm.asarray(input)
    if input.ndim < 1:
        raise RuntimeError("input and output rank must be > 0")
    zoom = _normalize_sequence(zoom, input.ndim)
    output_shape = tuple(round(float(n * z)) for n, z in zip(input.shape, zoom, strict=True))
    if any(n < 0 for n in output_shape):
        raise ValueError("negative dimensions are not allowed")
    complex_output = input.dtype.kind == "c"
    dtype, target = _get_output(output, input, output_shape, complex_output)
    if all(z == 1 for z in zoom) and prefilter:
        return _store(input.astype(dtype, casting="unsafe"), target)
    if grid_mode and mode in ("constant", "wrap"):
        _warnings.warn(f"It is recommended to use mode = grid-{mode} instead of {mode} when grid_mode is True.",
                       stacklevel=2)
    off = 0 if grid_mode else 1
    factors = [(n - off) / (m - off) if m != off else 1.0 for n, m in zip(input.shape, output_shape, strict=True)]
    shape = output_shape

    def run(x, o, c):
        return _ndimage.zoom_shift(x, factors, [0.0] * input.ndim, bool(grid_mode), shape, order, _mode(mode), c,
                                   bool(prefilter), o.name)

    if complex_output:
        return _split(run, input, cval, dtype, target)
    return _store(run(input, dtype, cval), target)


def _cos_sin(degrees):
    """The cosine and sine of an angle in degrees, exact at right angles."""
    if degrees % 90 == 0:
        return [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][int(degrees % 360) // 90]
    radians = _math.radians(degrees)
    return _math.cos(radians), _math.sin(radians)


def rotate(input, angle, axes=(1, 0), reshape=True, output=None, order=3, mode="constant", cval=0.0, prefilter=True):
    input = _nm.asarray(input)
    ndim = input.ndim
    if ndim < 2:
        raise ValueError("input array should be at least 2D")
    axes = list(axes)
    if len(axes) != 2:
        raise ValueError("axes should contain exactly two values")
    if not all(float(ax).is_integer() for ax in axes):
        raise ValueError("axes should contain only integer values")
    axes = [int(ax) + ndim if ax < 0 else int(ax) for ax in axes]
    if not all(0 <= ax < ndim for ax in axes):
        raise ValueError("invalid rotation plane specified")
    axes.sort()
    c, s = _cos_sin(float(angle))
    plane = [input.shape[ax] for ax in axes]
    if reshape:
        iy, ix = plane
        corners = [(0, 0), (0, ix), (iy, 0), (iy, ix)]
        rows = [[c * y + s * x for y, x in corners], [-s * y + c * x for y, x in corners]]
        out_plane = [int(max(row) - min(row) + 0.5) for row in rows]
    else:
        out_plane = plane
    half = [(n - 1) / 2 for n in out_plane]
    centre = [c * half[0] + s * half[1], -s * half[0] + c * half[1]]
    offset = [(n - 1) / 2 - o for n, o in zip(plane, centre, strict=True)]
    output_shape = list(input.shape)
    for ax, n in zip(axes, out_plane, strict=True):
        output_shape[ax] = n
    output_shape = tuple(output_shape)
    complex_output = input.dtype.kind == "c"
    dtype, target = _get_output(output, input, output_shape, complex_output)
    result = _nm.empty(output_shape, dtype) if target is None else target
    matrix = [[c, s], [-s, c]]
    # Each plane of the rotation is transformed by itself.
    others = [range(1)] if ndim == 2 else [[slice(None)] if ax in axes else range(n)
                                           for ax, n in enumerate(input.shape)]
    for where in _product(*others):
        at = ... if ndim == 2 else where
        plane_of = result[at]
        affine_transform(input[at], matrix, offset, tuple(out_plane), plane_of, order, mode, cval, prefilter)
        if ndim > 2:
            result[at] = plane_of
    return result


# Filters of Fourier transforms


def _fourier_output(output, input, kept, default):
    """The dtype of the result of a filter of a transform, and the array that was given for it."""
    if output is None:
        return (input.dtype if input.dtype.name in kept else _nm.dtype(default)), None
    if not _is_array(output):
        dtype = _nm.dtype(output)
        if dtype.name not in ("complex64", "complex128", *kept):
            raise RuntimeError("output type not supported")
        return dtype, None
    if tuple(output.shape) != input.shape:
        raise RuntimeError("output shape not correct")
    return _nm.dtype(output.dtype), output


def _fourier(kernel, input, sizes, n, axis, output):
    input = _nm.asarray(input)
    if kernel == "ellipsoid" and input.ndim > 3:
        raise NotImplementedError("Only 1d, 2d and 3d inputs are supported")
    dtype, target = _fourier_output(output, input, ("complex64", "complex128", "float32"), "float64")
    if kernel == "ellipsoid" and input.size == 0:
        return _nm.zeros(input.shape, dtype) if target is None else target
    axis = _axis(axis, input.ndim)
    sizes = [float(s) for s in _normalize_sequence(sizes, input.ndim)]
    result = _ndimage.fourier_filter(input, kernel, sizes, n if n >= 0 else None, axis, dtype.name)
    return _store(result, target)


def fourier_gaussian(input, sigma, n=-1, axis=-1, output=None):
    return _fourier("gaussian", input, sigma, n, axis, output)


def fourier_uniform(input, size, n=-1, axis=-1, output=None):
    return _fourier("uniform", input, size, n, axis, output)


def fourier_ellipsoid(input, size, n=-1, axis=-1, output=None):
    return _fourier("ellipsoid", input, size, n, axis, output)


def fourier_shift(input, shift, n=-1, axis=-1, output=None):
    input = _nm.asarray(input)
    dtype, target = _fourier_output(output, input, ("complex64", "complex128"), "complex128")
    axis = _axis(axis, input.ndim)
    shifts = [float(s) for s in _normalize_sequence(shift, input.ndim)]
    result = _ndimage.fourier_shift(input, shifts, n if n >= 0 else None, axis, dtype.name)
    return _store(result, target)
