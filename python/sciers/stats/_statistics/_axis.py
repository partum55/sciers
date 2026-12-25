"""How the reductions of ``scipy.stats`` take ``axis``, ``nan_policy``, ``keepdims``, masked arrays and dtypes, written
once: :func:`reduce` for a statistic of the Rust core, and the helpers around it for what is computed here.
"""

import warnings

import numers as _nm

from ..._sciers import _stats_statistics as _rs

__all__: list[str] = []

_SMALL, _PRECISION, _OUTSIDE, _INSIDE, _TOO_BIG = 1, 2, 4, 8, 16


class SmallSampleWarning(RuntimeWarning):
    """A sample is too small for a statistic, which is NaN for it."""


_TOO_SMALL = {
    (False, False): "One or more sample arguments is too small; all returned values will be NaN. "
                    "See documentation for sample size requirements.",
    (False, True): "After omitting NaNs, one or more sample arguments is too small; all returned values will be NaN. "
                   "See documentation for sample size requirements.",
    (True, False): "All axis-slices of one or more sample arguments are too small; all elements of returned arrays will "
                   "be NaN. See documentation for sample size requirements.",
    (True, True): "After omitting NaNs, one or more axis-slices of one or more sample arguments is too small; "
                  "corresponding elements of returned arrays will be NaN. See documentation for sample size "
                  "requirements.",
}
_PRECISION_LOSS = ("Precision loss occurred in moment calculation due to catastrophic cancellation. This occurs when "
                   "the data are nearly identical. Results may be unreliable.")


def split_mask(x):
    """``x`` as an array, and the mask of a masked array that hides something, else ``None``."""
    if _nm.ma.isMaskedArray(x):
        mask = _nm.ma.getmaskarray(x)
        return _nm.asarray(x.data), mask if mask.any() else None
    return _nm.asarray(x), None


def floating(*arrays):
    """The dtype of the results for these arrays: integers and booleans compute in ``float64``."""
    dtypes = [_nm.asarray(a).dtype for a in arrays if a is not None]
    dtype = dtypes[0] if len(dtypes) == 1 else _nm.result_type(*dtypes)
    if dtype.kind == "f":
        return dtype
    if dtype.kind in "US":
        raise TypeError(f"could not convert string to float: data of dtype {dtype} are not supported")
    if dtype.kind == "c":
        raise NotImplementedError("complex data are not supported yet")
    if dtype.kind not in "biu":
        raise TypeError(f"data of dtype {dtype} are not supported")
    return _nm.dtype(_nm.float64)


def eps(dtype):
    """The precision of a floating dtype."""
    return float(_nm.finfo(dtype).eps)


def codes(x):
    """``x`` as the core can compare it: itself and ``None``, or, for integers too large for ``float64``, the places
    of its values among all of them, and those values.
    """
    if x.dtype.kind in "iu" and x.dtype.itemsize == 8 and x.size and max(abs(int(x.max())), abs(int(x.min()))) > 2**53:
        values, inverse = _nm.unique(x, return_inverse=True)
        return inverse.reshape(x.shape), values
    return x, None


def check_nan_policy(nan_policy):
    if nan_policy is None:
        return "propagate"
    if nan_policy not in ("propagate", "omit", "raise"):
        raise ValueError("nan_policy must be one of {None, 'propagate', 'raise', 'omit'}.")
    return nan_policy


def check_axis(axis, ndim):
    """``axis`` as a tuple of the axes of an array of ``ndim`` dimensions, or ``None``."""
    if axis is None:
        return None
    axes = []
    for a in axis if isinstance(axis, (tuple, list)) else (axis,):
        try:
            i = int(a)
        except (TypeError, ValueError, OverflowError):
            i = None
        if i is None or i != a:
            raise _nm.exceptions.AxisError("`axis` must be an integer, a tuple of integers, or `None`.")
        if not -ndim <= i < ndim:
            raise _nm.exceptions.AxisError(f"`axis` is out of bounds for array of dimension {ndim}")
        axes.append(i % ndim)
    if len(set(axes)) != len(axes):
        raise _nm.exceptions.AxisError("`axis` must contain only distinct elements")
    return tuple(axes)


def kept_shape(shape, axes, ndim, keepdims):
    """The shape of a reduction, whose results for the slices have ``shape``."""
    if not keepdims:
        return shape
    if axes is None:
        return (1,) * ndim
    rest = iter(shape)
    return tuple(1 if i in axes else next(rest) for i in range(ndim))


def scalar(x):
    """A 0-d array as a number."""
    return x[()] if x.ndim == 0 else x


def apply(name, samples, params=(), *, word="", axis=0, nan_policy="propagate"):
    """The statistic ``name`` of the Rust core of every slice of ``samples``: an array with one more axis for its
    results, the axes reduced (``None`` for all), the dimensions of the samples and the flags.
    """
    nan_policy = check_nan_policy(nan_policy)
    pairs = [split_mask(x) for x in samples]
    data = [_nm.atleast_1d(x) for x, _ in pairs]
    masks = [None if m is None else _nm.atleast_1d(m) for _, m in pairs]
    for x in data:
        if x.dtype.kind == "c":
            raise NotImplementedError("complex data are not supported yet")
        if x.dtype.kind not in "biuf":
            raise TypeError(f"data of dtype {x.dtype} are not supported")
    ndim = max(x.ndim for x in data)
    axes = check_axis(axis, ndim)
    out, flags = _rs.reduce(name, [float(p) for p in params], word, data, masks, None if axes is None else list(axes),
                            nan_policy)
    if flags & _PRECISION:
        warnings.warn(_PRECISION_LOSS, RuntimeWarning, stacklevel=4)
    return out, axes, ndim, flags


def warn_small(samples, axes, nan_policy, stacklevel=4):
    nd = axes is not None and max(_nm.ndim(x) for x in samples) > 1
    omitted = nan_policy == "omit" and any(_nm.isnan(_nm.asarray(x, dtype=float)).any() for x in samples)
    warnings.warn(_TOO_SMALL[nd, omitted], SmallSampleWarning, stacklevel=stacklevel)


def reduce(name, samples, params=(), *, word="", axis=0, nan_policy="propagate", keepdims=False, dtype=None,
           outputs=1, warn=True, ndim=None):
    """:func:`apply` for a statistic of ``outputs`` numbers, with each of them shaped as SciPy gives it: a list of
    numbers or arrays, and the flags. A number of outputs of ``(k,)`` gives one array whose first axis has ``k``.
    """
    samples = [x for x in samples if x is not None]
    if dtype is None:
        dtype = floating(*(split_mask(x)[0] for x in samples))
    if axis is None:
        # Every sample is flattened by itself, then paired ones are broadcast, as by SciPy.
        ndim = ndim or max(_nm.ndim(x) for x in samples)
        samples = [x.reshape(-1) for x in samples]
        out, _, _, flags = apply(name, samples, params, word=word, axis=0, nan_policy=nan_policy)
        axes = None
    else:
        out, axes, ndim, flags = apply(name, samples, params, word=word, axis=axis, nan_policy=nan_policy)
    if flags & _SMALL and warn:
        warn_small(samples, axes, nan_policy)
    shape = kept_shape(out.shape[:-1], axes, ndim, keepdims)
    if isinstance(outputs, tuple):
        out = _nm.moveaxis(out, -1, 0).reshape(outputs + shape).astype(dtype)
        return [out], flags
    return [scalar(out[..., i].reshape(shape).astype(dtype)) for i in range(outputs)], flags


def elementwise(name, scores, others, params=(), *, word="", axis=0, nan_policy="propagate"):
    """:func:`apply` for a statistic that has a result for every value of ``scores``: an array of their shape,
    broadcast with ``others`` across the axes that are not reduced; and the axes and flags.
    """
    data, mask = split_mask(scores)
    data = _nm.atleast_1d(data)
    out, axes, ndim, flags = apply(name, [scores, *others], params, word=word, axis=axis, nan_policy=nan_policy)
    shape = (1,) * (ndim - data.ndim) + data.shape
    if axes is None:
        out = out.reshape(_nm.shape(scores))
    else:
        out = out.reshape(out.shape[:-1] + tuple(shape[i] for i in axes))
        out = _nm.moveaxis(out, tuple(range(-len(axes), 0)), axes)
    if mask is not None:
        out = _nm.ma.masked_array(out, _nm.broadcast_to(mask, out.shape))
    return out, axes, flags
