"""Running filters along an axis: ``lfilter``, ``sosfilt``, forwards and backwards, and ``decimate``."""

import operator as _operator

import numers as _nm

from .._sciers import _signal
from ._filters_common import atleast_1d as _atleast_1d

__all__ = ["decimate", "filtfilt", "lfilter", "lfilter_zi", "lfiltic", "sosfilt", "sosfilt_zi", "sosfiltfilt"]


def _supported(*arrays):
    """The dtype of a filter, which is a floating one."""
    dtype = _nm.result_type(*arrays)
    if dtype.kind not in "fc" or dtype == _nm.float16:
        raise NotImplementedError(f"Parameter's dtypes produced result type '{dtype}', which is not supported!")
    return dtype


def _convertible(*arrays):
    """``numers`` holds no extended precision and no objects, so such arrays cannot even be converted."""
    for array in arrays:
        dtype = getattr(array, "dtype", None)
        if getattr(dtype, "char", None) in ("g", "G", "O"):
            raise NotImplementedError(f"Parameter's dtypes produced result type '{dtype}', which is not supported!")


def _validate_x(x):
    x = _nm.asarray(x)
    if x.ndim == 0:
        raise ValueError("x must be at least 1-D")
    return x


def _validate_sos(sos):
    sos = _nm.asarray(sos)
    if sos.ndim < 2:
        sos = sos.reshape(1, -1)
    if sos.ndim != 2:
        raise ValueError("sos array must be 2D")
    if sos.shape[1] != 6:
        raise ValueError("sos array must be shape (n_sections, 6)")
    if not _nm.all(sos[:, 3] == 1):
        raise ValueError("sos[:, 3] should be all ones")
    return sos, sos.shape[0]


def lfilter(b, a, x, axis=-1, zi=None):
    """``x`` through the IIR or FIR filter with numerator ``b`` and denominator ``a``, along ``axis``. With the initial
    state ``zi``, also the final one.
    """
    _convertible(b, a, x, zi)
    b, a, x = _atleast_1d(b), _atleast_1d(a), _nm.asarray(x)
    if not (b.ndim == 1 and b.size > 0):
        raise ValueError(f"Parameter b is not a non-empty 1d array, since b.shape={b.shape}!")
    if not (a.ndim == 1 and a.size > 0):
        raise ValueError(f"Parameter a is not a non-empty 1d array, since a.shape={a.shape}!")
    x = _validate_x(x)
    inputs = [b, a, x]
    if zi is not None:
        zi = _nm.asarray(zi)
        if zi.ndim != x.ndim:
            raise ValueError(f"Dimensions of parameters x and zi must match, but x.ndim={x.ndim}, zi.ndim={zi.ndim}!")
        inputs.append(zi)
    _supported(*inputs)
    y, zf = _signal.lfilter(b, a, x, axis, zi)
    return y if zi is None else (y, zf)


def lfiltic(b, a, y, x=None):
    """The initial state of :func:`lfilter` after the outputs ``y`` and the inputs ``x``, latest first."""
    _convertible(b, a, y, x)
    a, b = _atleast_1d(a), _atleast_1d(b)
    if a.ndim > 1:
        raise ValueError("Filter coefficients `a` must be 1-D.")
    if b.ndim > 1:
        raise ValueError("Filter coefficients `b` must be 1-D.")
    if a.size == 0:
        raise ValueError("There must be at least one `a` coefficient.")
    return _signal.lfiltic(b, a, _nm.asarray(y), None if x is None else _nm.asarray(x))


def lfilter_zi(b, a):
    """The state of :func:`lfilter` in the steady response to a step."""
    b, a = _atleast_1d(b), _atleast_1d(a)
    if not (b.ndim == a.ndim == 1):
        raise ValueError(f"Numerator `b` and Denominator `a` must be 1-D arrays, but b.shape = {b.shape}, "
                         f"a.shape = {a.shape}!")
    return _signal.lfilter_zi(b, a)


def sosfilt_zi(sos):
    """The state of :func:`sosfilt` in the steady response to a step."""
    sos = _nm.asarray(sos)
    if sos.ndim != 2 or sos.shape[1] != 6:
        raise ValueError("sos must be shape (n_sections, 6)")
    return _signal.sosfilt_zi(sos)


def sosfilt(sos, x, axis=-1, zi=None):
    """``x`` through the second-order sections ``sos`` along ``axis``. With the initial state ``zi``, also the final
    one.
    """
    x = _validate_x(x)
    sos, n_sections = _validate_sos(sos)
    inputs = [sos, x]
    if zi is not None:
        zi = _nm.asarray(zi)
        inputs.append(zi)
    _supported(*inputs)
    shape = list(x.shape)
    shape[axis] = 2
    shape = (n_sections, *shape)
    if zi is not None and zi.shape != shape:
        raise ValueError(f"Invalid zi shape. With axis={axis!r}, an input with shape {x.shape!r}, and an sos array "
                         f"with {n_sections} sections, zi must have shape {shape!r}, got {zi.shape!r}.")
    y, zf = _signal.sosfilt(sos, x, axis, zi)
    return y if zi is None else (y, zf)


def _check_padtype(padtype):
    if padtype not in ("even", "odd", "constant", None):
        raise ValueError(f"Unknown value '{padtype}' given to padtype. padtype must be 'even', 'odd', 'constant', or "
                         "None.")


def filtfilt(b, a, x, axis=-1, padtype="odd", padlen=None, method="pad", irlen=None):
    """``x`` through the filter forwards and then backwards, so that its phase is kept."""
    b, a, x = _atleast_1d(b), _atleast_1d(a), _validate_x(x)
    if method not in ("pad", "gust"):
        raise ValueError("method must be 'pad' or 'gust'.")
    _supported(*(v if v.dtype.kind in "fc" else v.astype(_nm.float64) for v in (b, a, x)))
    if method == "gust":
        return _signal.filtfilt_gust(b, a, x, axis, None if irlen is None else _operator.index(irlen))[0]
    _check_padtype(padtype)
    if padlen is not None:
        padlen = max(_operator.index(padlen), 0)
    return _signal.filtfilt(b, a, x, axis, padtype, padlen)


def sosfiltfilt(sos, x, axis=-1, padtype="odd", padlen=None):
    """As :func:`filtfilt`, with second-order sections."""
    sos, _ = _validate_sos(sos)
    x = _validate_x(x)
    _check_padtype(padtype)
    if padlen is not None:
        padlen = max(_operator.index(padlen), 0)
    return _signal.sosfiltfilt(sos, x, axis, padtype, padlen)


def decimate(x, q, n=None, ftype="iir", axis=-1, zero_phase=True):
    """Every ``q``-th element of ``x`` along ``axis``, after a low-pass filter against aliasing: ``ftype`` is
    ``"iir"``, ``"fir"`` or a ``dlti``, of order ``n``.
    """
    x = _nm.asarray(x)
    q = _operator.index(q)
    if n is not None:
        n = _operator.index(n)
    b = a = None
    if isinstance(ftype, str):
        if ftype not in ("iir", "fir"):
            raise ValueError("invalid ftype")
        kind = ftype
    else:
        from ._filters_lti import dlti

        if not isinstance(ftype, dlti):
            raise ValueError("invalid ftype")  # noqa: TRY004, as SciPy
        system = ftype._as_zpk()
        if system.poles.shape[0] == 0:
            system = ftype._as_tf()
            kind, b = "taps", system.num / system.den
        elif _nm.iscomplexobj(system.poles) and _nm.any(system.poles.imag != 0) and not _paired(system.poles) or \
                _nm.iscomplexobj(system.gain) and _nm.any(_nm.asarray(system.gain).imag != 0):
            system = ftype._as_tf()
            kind, b, a = "ba", system.num, system.den
        else:
            from ._filters_design import zpk2sos

            kind, b = "sos", zpk2sos(system.zeros, system.poles, system.gain)
    return _signal.decimate(x, q, kind, n, b, a, axis, bool(zero_phase))


def _paired(roots):
    """Whether complex ``roots`` come in pairs of conjugates."""
    return _nm.array_equal(_nm.sort_complex(roots), _nm.sort_complex(roots.conj()))
