"""``scipy.ndimage`` on the Rust core.

Arrays go in as anything that ``numers.asarray`` takes, and results are ``numers.Array``.
"""

import math as _math
import numbers as _numbers
import warnings as _warnings
from operator import index as _index

import numers as _nm

from ._sciers import _ndimage

__all__ = ["convolve", "convolve1d", "correlate", "correlate1d", "gaussian_filter", "gaussian_filter1d",
           "gaussian_gradient_magnitude", "gaussian_laplace", "generic_filter", "generic_filter1d",
           "generic_gradient_magnitude", "generic_laplace", "laplace", "maximum_filter", "maximum_filter1d",
           "median_filter", "minimum_filter", "minimum_filter1d", "percentile_filter", "prewitt", "rank_filter",
           "sobel", "uniform_filter", "uniform_filter1d", "vectorized_filter"]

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
