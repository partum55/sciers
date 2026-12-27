"""The functions of ``sciers.special`` that are fitted by polynomials next to mpmath: every formula, both sides of every
switch between formulas, and the largest error allowed in units of the last place."""

import functools
import math

import numers as nm
import numpy as np
import pytest
import sciers.special as so
import scipy.special as sc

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


def ends_of(function):
    """The values at the smallest and the largest numbers, both zeros, the infinities and NaN."""
    tiny, large = 5e-324, np.finfo(float).max
    x = nm.asarray([tiny, -tiny, 1e-300, large, -large, 0.0, -0.0, math.inf, -math.inf, math.nan])
    values = function(x)
    return [np.asarray(v) for v in (values if isinstance(values, tuple) else (values,))]


LARGE_WAVE = [4.1869868495853732e-155, 4.2287458488299952e-155]  # |cos| and |sin| parts at the largest number
FLAT = 2.9754474593158995e-155  # 1 / sqrt(2 pi x) there
FALL = 9.3476438793292450e-155  # sqrt(pi / (2 x))
P, Q = LARGE_WAVE
INF, NAN = math.inf, math.nan
# By mpmath. SciPy gives the same, but NaN at the infinities (0 or infinite here), for `iv` at the largest number and
# for `k1` at the smallest, and loses `y1` and `jv` at the largest.
ENDS = {
    "j0": [1, 1, 1, -P, -P, 1, 1, 0, 0, NAN],
    "j1": [0, -0.0, 5e-301, Q, -Q, 0, -0.0, 0, -0.0, NAN],
    "y0": [-473.99907342300426, NAN, -439.83516362276532, Q, NAN, -INF, -INF, 0, NAN, NAN],
    "y1": [-INF, NAN, -6.366197723675814e299, P, NAN, -INF, -INF, 0, NAN, NAN],
    "i0": [1, 1, 1, INF, INF, 1, 1, INF, INF, NAN],
    "i1": [0, -0.0, 5e-301, INF, -INF, 0, 0.0, INF, -INF, NAN],
    "i0e": [1, 1, 1, FLAT, FLAT, 1, 1, 0, 0, NAN],
    "i1e": [0, -0.0, 5e-301, FLAT, -FLAT, 0, 0.0, 0, -0.0, NAN],
    "k0": [744.5560034370394, NAN, 690.8914594138721, 0, NAN, INF, INF, 0, NAN, NAN],
    "k0e": [744.5560034370394, NAN, 690.8914594138721, FALL, NAN, INF, INF, 0, NAN, NAN],
    "k1": [INF, NAN, 1e300, 0, NAN, INF, INF, 0, NAN, NAN],
    "k1e": [INF, NAN, 1e300, FALL, NAN, INF, INF, 0, NAN, NAN],
}


@pytest.mark.parametrize("name", ENDS)
def test_bessel_functions_at_the_ends_of_the_numbers(name):
    (values,), expected = ends_of(getattr(so, name)), np.array(ENDS[name], float)
    # One smallest number: half of it is a tie.
    np.testing.assert_allclose(values, expected, rtol=1e-13, atol=5e-324)
    known = ~np.isnan(expected)
    np.testing.assert_array_equal(np.signbit(values[known]), np.signbit(expected[known]))


@pytest.mark.parametrize("order", [2, 5, 20])
def test_whole_orders_at_the_ends_of_the_numbers(order):
    odd = -1 if order % 2 else 1
    j = {2: P, 5: Q, 20: -P}[order]
    expected = {
        "jv": [0, 0, 0, j, odd * j, 0, 0, 0, 0, NAN],
        "iv": [0, 0, 0, INF, odd * INF, 0, 0, INF, odd * INF, NAN],
        "ive": [0, 0, 0, FLAT, odd * FLAT, 0, 0, 0, 0, NAN],
        "kv": [INF, NAN, INF, 0, NAN, INF, INF, 0, NAN, NAN],
    }
    for name, values in expected.items():
        (got,) = ends_of(functools.partial(getattr(so, name), order))
        np.testing.assert_allclose(got, values, rtol=1e-13, err_msg=name)


@pytest.mark.parametrize("name", ["airy", "airye"])
def test_airy_functions_at_the_ends_of_the_numbers(name):
    for ours, theirs in zip(ends_of(getattr(so, name)), ends_of(lambda x: getattr(sc, name)(np.asarray(x))), strict=True):
        np.testing.assert_allclose(ours, theirs, rtol=1e-13)


@pytest.mark.parametrize("order", [0, 1, 2, 30])
def test_parabolic_cylinder_functions_far_out_are_zero(order):
    for x in (1e5, 1e100, np.finfo(float).max):
        assert np.all(np.asarray(so.pbdv(order, nm.asarray([x, -x]))) == 0)
