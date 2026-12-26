"""What ``integrate.tanhsinh``, ``integrate.nsum``, ``optimize.elementwise`` and ``differentiate`` share: the first
call of the function, which sets the shape and dtype, and the calls that the Rust core makes.
"""

import numers as _nm

_COUNTS = "status", "nit", "nfev", "maxlevel"


def float_dtype(*values):
    """The floating point dtype of ``values`` together, ``float64`` for integers. A Python number does not widen the
    dtype of an array.
    """
    dtype = _nm.result_type(*[v if type(v) in (bool, int, float, complex) else _nm.asarray(v) for v in values])
    return dtype if _nm.issubdtype(dtype, _nm.inexact) else _nm.dtype("float64")


def is_real(a):
    return _nm.issubdtype(a.dtype, _nm.floating) or _nm.issubdtype(a.dtype, _nm.integer)


def promote(*values):
    """The arrays of ``values``, broadcast together and floating point."""
    dtype = float_dtype(*values)
    try:
        arrays = _nm.broadcast_arrays(*[_nm.asarray(v) for v in values])
    except ValueError as e:
        raise ValueError("Array shapes are incompatible for broadcasting.") from e
    return [a.astype(dtype) for a in arrays]


def numbers(values):
    """``values`` as an array of numbers, ``None`` if one is not a number."""
    try:
        array = _nm.asarray(values)
    except (TypeError, ValueError):
        return None
    return array if _nm.issubdtype(array.dtype, _nm.number) else None


def as_args(args):
    return args if _nm.iterable(args) else (args,)


class Function:
    """A function of ``x`` and arrays of parameters as the core calls it: ``call(problems, x)``.

    ``xs`` are the points at which the function is evaluated first: the values there set ``shape`` and ``dtype``,
    and are given to the core when it asks for them.
    """

    def __init__(self, func, xs, args, kwargs=None, complex_ok=False, preserve_shape=None):
        args = tuple(args)
        if kwargs is not None:
            names, inner = tuple(kwargs), func
            args = (*args, *kwargs.values())

            def func(x, *args):
                cut = len(args) - len(names)
                return inner(x, *args[:cut], **dict(zip(names, args[cut:], strict=True)))

        dtype = float_dtype(*xs)
        xs = [_nm.asarray(x) for x in xs]
        arrays = _nm.broadcast_arrays(*xs, *[_nm.asarray(a) for a in args])
        xs = [_nm.asarray(x, dtype=dtype) for x in arrays[:len(xs)]]
        args = arrays[len(xs):]
        fs = [_nm.asarray(func(x, *args)) for x in xs]
        shape, values_shape = xs[0].shape, fs[0].shape
        if preserve_shape:
            inner_shaped, leading = func, (0,) * (len(values_shape) - len(shape))

            def func(x, *args):
                return inner_shaped(x[leading], *args)

            shape = _nm.broadcast_shapes(values_shape, shape)
            xs = [_nm.broadcast_to(x, shape) for x in xs]
            args = [_nm.broadcast_to(a, shape) for a in args]
        if not all(f.shape == shape for f in fs):
            message = "The shape of the array returned by `func` must be the same as the broadcasted shape of `x` " \
                      "and all other `args`."
            if preserve_shape is not None:
                message = f"When `preserve_shape=False`, {message.lower()}"
            raise ValueError(message)
        dtype = _nm.result_type(*[f.dtype for f in fs], dtype)
        if not _nm.issubdtype(dtype, _nm.inexact):
            dtype = _nm.dtype("float64")
        if not complex_ok and not _nm.issubdtype(dtype, _nm.floating):
            raise ValueError("Abscissae and function output must be real numbers.")
        self.func, self.shape, self.dtype, self.preserve_shape = func, shape, dtype, preserve_shape
        self.finfo = _nm.finfo(dtype)
        # The dtypes of the numbers that the core takes and gives.
        self.single = bool(self.finfo.eps > 1e-10)
        self.out = "complex128" if complex_ok else "float64"
        self.xs = [_nm.asarray(x, dtype=dtype).ravel() for x in xs]
        self.first = [_nm.asarray(f, dtype=self.out).ravel() for f in fs]
        self.args = [_nm.asarray(a).ravel().copy() for a in args]

    def take_first(self):
        """The first points as the core takes them."""
        return [_nm.asarray(x.real if x.dtype.kind == "c" else x, dtype="float64").copy() for x in self.xs]

    def flat(self, value):
        """``value``, a number or an array, for each problem."""
        value = _nm.asarray(value)
        return _nm.broadcast_to(value, self.shape).ravel().copy()

    def __call__(self, which, x):
        if self.first:
            return self.first.pop(0)
        x = x.astype(self.dtype)
        if self.preserve_shape:
            # The core gives the points of every problem.
            columns = 1 if x.ndim == 1 else x.shape[1]
            args = [a[:, _nm.newaxis] for a in self.args]
            values = self.func(x.reshape((*self.shape, columns)), *args)
            values = _nm.asarray(values, dtype=self.dtype).reshape(x.shape)
        else:
            args = [a[which] for a in self.args]
            if x.ndim > 1:
                args = [a[:, _nm.newaxis] for a in args]
            values = _nm.asarray(self.func(x, *args), dtype=self.dtype)
        return _nm.ascontiguousarray(values.astype(self.out)).ravel()


def monitor(callback, result):
    """The monitor of the core for the ``callback`` of a solver, which may raise ``StopIteration``."""
    if callback is None:
        return None

    def see(found):
        try:
            callback(result(found))
        except StopIteration:
            return True
        return False

    return see


def shaped(found, function, keys, shape=None):
    """The arrays of the core in the shape and dtype of the problems, under the names ``keys``, a dict from the
    names of the result to those of the core.
    """
    # ``optimize`` imports this module.
    from .optimize._base import OptimizeResult

    shape = function.shape if shape is None else shape
    result = OptimizeResult(success=(found["status"] == 0).reshape(shape)[()])
    for name, key in keys.items():
        value = found[key]
        if name not in _COUNTS:
            dtype = function.dtype
            if value.dtype.kind == "c":
                if dtype.kind != "c" and not _nm.any(value.imag != 0):
                    value = value.real
                else:
                    dtype = _nm.result_type(dtype, "complex64")
            value = value.astype(dtype)
        result[name] = value.reshape(shape)[()]
    return result
