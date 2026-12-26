"""``scipy.constants``: physical and mathematical constants, and conversions of units.

The constants and the table of CODATA (NIST, https://physics.nist.gov/cuu/Constants/, edition of 2022) are those of the
Rust crate.
"""

import warnings as _warnings

import numers as _nm

from .._sciers import _constants

_NAMED = _constants.named()
_NAMED.update({k: int(v) for k, v in _NAMED.items() if k.endswith("bi")})  # SciPy's binary prefixes are integers
globals().update(_NAMED)

__all__ = ["ConstantWarning", "convert_temperature", "find", "lambda2nu", "nu2lambda", "physical_constants",
           "precision", "unit", "value"]
__all__ += list(_NAMED)

_TABLE = _constants.codata()
_CURRENT = sorted(name for name, _, current, _ in _TABLE if current)
_WITHDRAWN = {name for name, _, _, withdrawn in _TABLE if withdrawn}
# ``(value, unit, uncertainty)`` of all of them by name.
physical_constants = {name: constant for name, constant, _, _ in _TABLE}


class ConstantWarning(DeprecationWarning):
    """The constant is not in the current edition of CODATA."""


def _constant(key):
    if key in _WITHDRAWN:
        _warnings.warn(f"Constant '{key}' is not in current CODATA 2022 data set", ConstantWarning, stacklevel=3)
    return physical_constants[key]


def value(key):
    """The value of the constant that CODATA calls ``key``."""
    return _constant(key)[0]


def unit(key):
    """The unit of the constant that CODATA calls ``key``, such as ``"J K^-1"``."""
    return _constant(key)[1]


def precision(key):
    """The standard uncertainty of the constant that CODATA calls ``key``, relative to its value."""
    constant = _constant(key)
    return constant[2] / constant[0]


def find(sub=None, disp=False):
    """The sorted names of the current constants that contain ``sub`` in any case, or all. ``disp`` prints them instead."""
    found = [name for name in _CURRENT if sub is None or sub.lower() in name.lower()]
    if not disp:
        return found
    for name in found:
        print(name)


# To kelvin, and from it.
_SCALES = {
    "celsius": (lambda t: t + 273.15, lambda t: t - 273.15),
    "kelvin": (lambda t: t, lambda t: t),
    "fahrenheit": (lambda t: (t - 32) * 5 / 9 + 273.15, lambda t: (t - 273.15) * 9 / 5 + 32),
    "rankine": (lambda t: t * 5 / 9, lambda t: t * 9 / 5),
}
_SCALES.update({name[0]: scale for name, scale in _SCALES.items()})


def convert_temperature(val, old_scale, new_scale):
    """Temperatures of one scale in another: Celsius, Kelvin, Fahrenheit or Rankine, or the first letter, in any case."""
    val = _nm.asarray(val)
    for name, scale in (("old_scale", old_scale), ("new_scale", new_scale)):
        if scale.lower() not in _SCALES:
            raise NotImplementedError(f"{name}={scale!r} is unsupported: supported scales are Celsius, Kelvin, "
                                      "Fahrenheit, and Rankine")
    return _SCALES[new_scale.lower()][1](_SCALES[old_scale.lower()][0](val))


def lambda2nu(lambda_):
    """The frequencies of light of the wavelengths ``lambda_`` in vacuum."""
    return _NAMED["c"] / _nm.asarray(lambda_)


def nu2lambda(nu):
    """The wavelengths in vacuum of light of the frequencies ``nu``."""
    return _NAMED["c"] / _nm.asarray(nu)
