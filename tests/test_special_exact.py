"""The functions of ``sciers.special`` that are fitted by polynomials next to mpmath: every formula, both sides of every
switch between formulas, and the largest error allowed in units of the last place."""

import math

import numers as nm
import numpy as np
import pytest
import sciers.special as so

try:
    import mpmath as mp
except ImportError:
    mp = None

# Where a formula of some function ends.
SWITCHES = [0.25, 0.3, 0.5, 0.84375, 1, 1.25, 1.5, 2, 2.5, 1 / 0.35, 4, 5, 6, 7, 8, 11, 20, 60, 143]
near = [s * (1 + k * 2.0**-52) for s in SWITCHES for k in (-2, -1, 0, 1, 2)]
rng = np.random.default_rng(8)
X = np.concatenate([near, 10 ** rng.uniform(-300, -1, 20), 10 ** rng.uniform(-3, 0, 60), rng.uniform(0, 20, 200)])
LARGE = np.concatenate([X, rng.uniform(20, 170, 60)])


def minus(x):
    return np.concatenate([x, -x])


NO_POLES = minus(LARGE[(LARGE < 165) & (LARGE != np.floor(LARGE))])


def wave(x):
    """The amplitude of ``J`` and ``Y``, next to whose zeros the error is absolute."""
    x = np.abs(x)
    return np.where(x > 0.5, np.sqrt(2 / np.pi / np.maximum(x, 1)), 0)


def scaled(k):
    return lambda x: mp.exp(x) * mp.besselk(k, x)


# Name, reference, arguments, units in the last place, and the size next to zeros.
CASES = [] if mp is None else [
    ("erf", mp.erf, minus(X), 2),
    ("erfc", mp.erfc, np.concatenate([X, -X, rng.uniform(20, 26, 50)]), 4),
    ("erfcx", lambda x: mp.exp(x * x) * mp.erfc(x), minus(X), 5),
    ("erfi", mp.erfi, minus(X), 9),
    ("dawsn", lambda x: mp.sqrt(mp.pi) / 2 * mp.exp(-x * x) * mp.erfi(x), minus(LARGE), 9),
    ("ndtr", mp.ncdf, np.concatenate([X[X < 8], -LARGE[LARGE < 37]]), 5),
    ("log_ndtr", lambda x: mp.log(mp.ncdf(x)), np.concatenate([X[X < 8], -LARGE]), 5),
    ("j0", lambda x: mp.besselj(0, x), minus(LARGE), 5, wave),
    ("j1", lambda x: mp.besselj(1, x), LARGE, 5, wave),
    ("y0", lambda x: mp.bessely(0, x), LARGE, 5, wave),
    ("y1", lambda x: mp.bessely(1, x), LARGE, 5, wave),
    ("i0", lambda x: mp.besseli(0, x), minus(LARGE), 4),
    ("i1", lambda x: mp.besseli(1, x), minus(LARGE), 4),
    ("i0e", lambda x: mp.exp(-abs(x)) * mp.besseli(0, x), minus(LARGE), 5),
    ("i1e", lambda x: mp.exp(-abs(x)) * mp.besseli(1, x), minus(LARGE), 5),
    ("k0", lambda x: mp.besselk(0, x), LARGE, 7),
    ("k1", lambda x: mp.besselk(1, x), LARGE, 6),
    ("k0e", scaled(0), LARGE, 7),
    ("k1e", scaled(1), LARGE, 6),
    ("gamma", mp.gamma, NO_POLES, 7),
    ("rgamma", mp.rgamma, NO_POLES, 7),
    ("gammaln", lambda x: mp.log(abs(mp.gamma(x))), LARGE, 5),
    ("zeta", mp.zeta, LARGE[LARGE > 1.001], 3),
    ("ndtri_exp", lambda y: y, -LARGE[LARGE > 5], 3),
]


@pytest.mark.skipif(mp is None, reason="needs mpmath")
@pytest.mark.parametrize("case", CASES, ids=lambda c: c[0])
def test_fitted_functions_keep_their_digits(case):
    name, reference, x, limit, *size = case
    y = np.asarray(getattr(so, name)(nm.asarray(x)))
    with mp.workdps(40):
        if name == "ndtri_exp":  # by the inverse: its derivative is about 1 / |x|
            back = [mp.log(mp.ncdf(mp.mpf(float(v)))) - mp.mpf(float(a)) for a, v in zip(x, y, strict=True)]
            errors = np.array([float(b) for b in back]) / np.abs(y)
            assert np.max(np.abs(errors) / np.spacing(np.abs(y))) < limit
            return
        exact = [reference(mp.mpf(float(a))) for a in x]
        values = np.array([float(e) for e in exact])
        errors = np.array([float(mp.mpf(float(v)) - e) if math.isfinite(v) else 0.0 for v, e in zip(y, exact, strict=True)])
    inside = np.isfinite(values) & (np.abs(values) > 1e-300)
    assert np.all(np.isfinite(y[inside]))
    np.testing.assert_array_equal(y[np.isinf(values)], values[np.isinf(values)])
    unit = np.spacing(np.maximum(np.abs(values), size[0](x) if size else 0))
    worst = np.argmax(np.where(inside, np.abs(errors) / unit, 0))
    assert abs(errors[worst]) / unit[worst] < limit, x[worst]


def test_special_values_of_fitted_functions():
    inf, nan = math.inf, math.nan
    x = nm.asarray([0.0, -0.0, inf, -inf, nan, 5e-324, 1e308])
    table = {
        "erf": [0, -0.0, 1, -1, nan, 5e-324, 1],
        "erfc": [1, 1, 0, 2, nan, 1, 0],
        "dawsn": [0, -0.0, 0, -0.0, nan, 5e-324, 5e-309],
        "erfi": [0, -0.0, inf, -inf, nan, 5e-324, inf],
        "j0": [1, 1, 0, 0, nan, 1, None],
        "y0": [-inf, -inf, 0, nan, nan, None, None],
        "y1": [-inf, -inf, 0, nan, nan, -inf, None],
        "i0": [1, 1, inf, inf, nan, 1, inf],
        "i1": [0, 0, inf, -inf, nan, 0, inf],
        "k0": [inf, inf, 0, nan, nan, None, 0],
        "k1": [inf, inf, 0, nan, nan, inf, 0],
        "i0e": [1, 1, 0, 0, nan, 1, None],
        "gamma": [inf, -inf, inf, nan, nan, inf, inf],
    }
    for name, expected in table.items():
        y = np.asarray(getattr(so, name)(x))
        for a, b, at in zip(y, expected, np.asarray(x), strict=True):
            assert b is None or a == b or math.isnan(a) and math.isnan(b), (name, at, a, b)
