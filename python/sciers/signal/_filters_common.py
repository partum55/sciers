"""What the filtering modules of ``sciers.signal`` share."""

import numbers as _numbers

import numers as _nm


def validate_fs(fs, allow_none=True):
    if fs is None:
        if not allow_none:
            raise ValueError("Sampling frequency can not be none.")
        return None
    if not isinstance(fs, (_numbers.Number, _nm.generic)):
        raise ValueError("Sampling frequency fs must be a single scalar.")  # noqa: TRY004, as SciPy
    return float(fs)


def atleast_1d(x):
    x = _nm.asarray(x)
    return x.reshape(1) if x.ndim == 0 else x


def is_int(x):
    """Whether ``x`` is one integer, such as a number of frequencies."""
    if x is None or (getattr(x, "ndim", 0) != 0):
        return False
    return hasattr(x, "__index__") or (hasattr(x, "dtype") and x.dtype.kind in "iu")


def floating(x):
    """``x`` as an array of inexact numbers."""
    x = _nm.asarray(x)
    return x if x.dtype.kind in "fc" else x.astype(_nm.float64)


def placed(x, xp, device):
    """A result in the array library ``xp``."""
    if xp is None:
        if device not in (None, "cpu"):
            raise ValueError(f"Unsupported device {device!r}")
        return x
    return xp.asarray(x) if device is None else xp.asarray(x, device=device)
