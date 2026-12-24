"""B-splines on equally spaced points, and the Savitzky-Golay and Whittaker-Henderson smoothers."""

import math as _math
import operator as _operator
import warnings as _warnings

import numers as _nm

from .._sciers import _signal
from ._filters_common import placed as _placed

__all__ = ["cspline1d", "cspline1d_eval", "cspline2d", "gauss_spline", "qspline1d", "qspline1d_eval", "qspline2d",
           "savgol_coeffs", "savgol_filter", "sepfir2d", "spline_filter", "symiirorder1", "symiirorder2",
           "whittaker_henderson"]


def sepfir2d(input, hrow, hcol):
    """A 2-D array convolved along its rows with ``hrow`` and along its columns with ``hcol``, mirrored at the edges."""
    input, hrow, hcol = _nm.asarray(input), _nm.asarray(hrow), _nm.asarray(hcol)
    for array, ndim in ((input, 2), (hrow, 1), (hcol, 1)):
        if array.ndim != ndim:
            raise ValueError("object too deep for desired array" if array.ndim > ndim
                             else "object of too small depth for desired array")
    input = input.astype(_nm.result_type(input.dtype, _nm.float32))
    return _signal.sepfir2d(input, hrow, hcol)


def _pair(z):
    z = complex(z)
    return z.real, z.imag


def symiirorder1(signal, c0, z1, precision=-1.0):
    """A symmetric IIR filter of first order along the last axis of a signal mirrored at its ends."""
    return _signal.symiirorder1(_nm.asarray(signal), _pair(c0), _pair(z1), float(precision))


def symiirorder2(input, r, omega, precision=-1.0):
    """A symmetric IIR filter of second order along the last axis of a signal mirrored at its ends."""
    return _signal.symiirorder2(_nm.asarray(input), float(r), float(omega), float(precision))


def cspline2d(signal, lamb=0.0, precision=-1.0):
    """The coefficients of the cubic spline through a 2-D signal."""
    return _signal.cspline2d(_nm.asarray(signal), float(lamb), float(precision))


def qspline2d(signal, lamb=0.0, precision=-1.0):
    """The coefficients of the quadratic spline through a 2-D signal."""
    return _signal.qspline2d(_nm.asarray(signal), float(lamb), float(precision))


def cspline1d(signal, lamb=0.0):
    """The coefficients of the cubic spline through a 1-D signal, smoothed by ``lamb``."""
    return _signal.cspline1d(_nm.asarray(signal), float(lamb))


def qspline1d(signal, lamb=0.0):
    """The coefficients of the quadratic spline through a 1-D signal."""
    if lamb != 0.0:
        raise ValueError("Smoothing quadratic splines not supported yet.")
    return _signal.qspline1d(_nm.asarray(signal))


def cspline1d_eval(cj, newx, dx=1.0, x0=0):
    """The cubic spline with coefficients ``cj`` at ``newx``."""
    return _signal.spline_eval(_nm.asarray(cj), _nm.asarray(newx), float(dx), float(x0), True)


def qspline1d_eval(cj, newx, dx=1.0, x0=0):
    """The quadratic spline with coefficients ``cj`` at ``newx``."""
    return _signal.spline_eval(_nm.asarray(cj), _nm.asarray(newx), float(dx), float(x0), False)


def gauss_spline(x, n):
    """The Gaussian that approximates the B-spline of order ``n``."""
    x = _nm.asarray(x)
    y = _signal.gauss_spline(x, _operator.index(n))
    return y.astype(x.dtype) if x.dtype.kind == "f" else y


def spline_filter(Iin, lmbda=5.0):
    """A 2-D array smoothed by its cubic spline."""
    Iin = _nm.asarray(Iin)
    intype = Iin.dtype
    if intype not in (_nm.float32, _nm.float64, _nm.complex64, _nm.complex128):
        raise TypeError(f"Invalid data type for Iin: Iin.dtype = {intype!r}")
    hcol = _nm.asarray([1.0, 4.0, 1.0], _nm.float32) / 6.0
    if intype == _nm.complex128:
        Iin = Iin.astype(_nm.complex64)
    return sepfir2d(cspline2d(Iin, lmbda), hcol, hcol).astype(intype)


def savgol_coeffs(window_length, polyorder, deriv=0, delta=1.0, pos=None, use="conv", *, xp=None, device=None):
    """The weights of a Savitzky-Golay filter."""
    if use not in ("conv", "dot"):
        raise ValueError("`use` must be 'conv' or 'dot'")
    coeffs = _signal.savgol_coeffs(_operator.index(window_length), _operator.index(polyorder), _operator.index(deriv),
                                   float(delta), None if pos is None else float(pos), use == "conv")
    return _placed(coeffs, xp, device)


def savgol_filter(x, window_length, polyorder, deriv=0, delta=1.0, axis=-1, mode="interp", cval=0.0):
    """``x`` smoothed by a Savitzky-Golay filter along ``axis``."""
    if mode not in ("mirror", "constant", "nearest", "interp", "wrap"):
        raise ValueError("mode must be 'mirror', 'constant', 'nearest' 'wrap' or 'interp'.")
    x = _nm.asarray(x)
    if not -x.ndim <= axis < x.ndim:
        raise ValueError(f"axis {axis} is out of bounds for {x.ndim} dimensions")
    return _signal.savgol_filter(x, _operator.index(window_length), _operator.index(polyorder), _operator.index(deriv),
                                 float(delta), axis % x.ndim, mode, float(cval))


class _Smoothed(dict):
    """The result of :func:`whittaker_henderson`, with the entries as attributes too."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def whittaker_henderson(signal, *, lamb="reml", order=2, weights=None):
    """``signal`` smoothed with a penalty on its differences of order ``order``, weighted by ``lamb``."""
    if not hasattr(order, "__index__"):
        raise TypeError("order must be an integer.")
    order = _operator.index(order)
    if order < 1:
        raise ValueError(f"order must be an integer not less than 1; got {order}")
    signal = _nm.asarray(signal)
    if signal.ndim != 1:
        raise ValueError(f"Input array signal must be of shape (n,); got {signal.shape}")
    if signal.shape[0] < order + 1:
        raise ValueError(f"Input array signal must be at least of shape ({order + 1},); got {signal.shape[0]}.")
    if weights is None:
        if not _nm.all(_nm.isfinite(signal)):
            raise ValueError("Input array signal must be finite.")
    else:
        weights = _nm.asarray(weights)
        if weights.shape != signal.shape:
            raise ValueError("Input array weights must have the same shape as the signal array.")
        if not _nm.all(_nm.isfinite(weights)):
            raise ValueError("Input array weights must be finite.")
        mask = ~_nm.isfinite(signal)
        if _nm.any(mask):
            if not _nm.all(weights[mask] == 0):
                raise ValueError("Input array weights must be zero for all non-finite elements of signal.")
            signal = _nm.nan_to_num(signal)
    message = f"Parameter lamb must be string 'reml' or a non-negative float; got lamb={lamb!r}."
    if isinstance(lamb, str):
        if lamb != "reml":
            raise ValueError(message)
        penalty = None
    else:
        penalty = float(lamb)
        if penalty < 0 or _math.isnan(penalty):
            raise ValueError(message)
    x, penalty, unstable = _signal.whittaker_henderson(signal, penalty, order, weights)
    if unstable:
        _warnings.warn("The linear solver in Whittaker-Henderson smoothing detected a numerical instability. This is "
                       f"likely due to a very large value of lamb={penalty}"
                       + ("" if weights is None else " or due to the weights") + ". As Whittaker-Henderson approaches "
                       "a polynomial of degree 'order - 1' for large lamb, this polynomial (via least squares) is "
                       "returned.", UserWarning, stacklevel=2)
    return _Smoothed(x=x, lamb=penalty)
