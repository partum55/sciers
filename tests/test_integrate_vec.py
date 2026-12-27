"""``quad_vec``, ``cubature``, ``lebedev_rule`` and the weights of ``quad``, against SciPy and exact integrals."""

import math
import subprocess
import sys
from multiprocessing.dummy import Pool

import numpy as np
import pytest
import sciers.integrate as si
import scipy.integrate as sp
import scipy.special

INF = math.inf
RATES = np.arange(1.0, 6.0)

# quad_vec.

SMOOTH = {"finite": (lambda x: np.sin(RATES * x), 0, 3), "backward": (lambda x: np.sin(RATES * x), 3, 0),
          "line": (lambda x: np.exp(-x * x * RATES), -INF, INF), "up": (lambda x: np.exp(-x * RATES), 2, INF),
          "down": (lambda x: np.exp(x * RATES), -INF, 2), "scalar": (lambda x: x**2, 0, 1),
          "matrix": (lambda x: np.outer(RATES, RATES) * x**3, -1, 2), "complex": (lambda x: np.exp(1j * RATES * x), 0, 10),
          "empty interval": (lambda x: RATES * x, 1, 1), "nan": (lambda x: RATES * math.nan, 0, 1)}


@pytest.mark.parametrize("name", SMOOTH)
@pytest.mark.parametrize("rule", [None, "gk15", "trapezoid"])
@pytest.mark.parametrize("norm", ["2", "max", lambda x: float(np.abs(np.asarray(x)).sum())])
def test_quad_vec(name, rule, norm):
    f, a, b = SMOOTH[name]
    kw = {"norm": norm, "quadrature": rule, "full_output": True, "limit": 300,
          "epsrel": 1e-4 if rule == "trapezoid" else 1e-8}
    (y, e, info), (want, error, theirs) = si.quad_vec(f, a, b, **kw), sp.quad_vec(f, a, b, **kw)
    assert np.shape(y) == np.shape(want)
    np.testing.assert_allclose(np.asarray(y), want, atol=max(1e-13, 4 * error))
    assert e == pytest.approx(error, rel=0.1, abs=1e-13, nan_ok=True)
    assert (info.success, info.status, info.message) == (theirs.success, theirs.status, theirs.message)
    assert np.shape(info.intervals) == theirs.intervals.shape
    assert np.shape(info.integrals) == theirs.integrals.shape
    if name != "empty interval":  # where SciPy counts points at one place once
        assert abs(info.neval - theirs.neval) <= 10


def test_quad_vec_points():
    def f(x):
        assert x != 0.3
        return np.array([abs(x - 0.3) ** -0.5, float(x > 0.3)])

    exact = [2 * math.sqrt(0.3) + 2 * math.sqrt(0.7), 0.7]
    for a, b, sign in ((0, 1, 1), (1, 0, -1)):
        y, _ = si.quad_vec(f, a, b, points=[0.3, 0.3, 5], epsrel=1e-4)
        np.testing.assert_allclose(np.asarray(y), np.array(exact) * sign, rtol=1e-4)


def power(x, k):
    return x**k


def test_workers():
    exact = si.quad_vec(power, 0, 1, args=(3,))[0]
    with Pool(3) as pool:
        for workers in (map, pool.map, 2):
            assert si.quad_vec(power, 0, 1, args=(3,), workers=workers)[0] == pytest.approx(exact)
        r = si.cubature(lambda x, k: x[:, 0] ** k, [0], [1], args=(3,), workers=pool.map)
        assert float(r.estimate) == pytest.approx(0.25)


def test_quad_vec_problems():
    with pytest.raises(ValueError, match="norm"):
        si.quad_vec(lambda x: x, 0, 1, norm="l5")
    with pytest.raises(ValueError):
        si.quad_vec(lambda x: x, 0, 1, quadrature="no")
    with pytest.raises(ZeroDivisionError):
        si.quad_vec(lambda x: 1 / 0, 0, 1)
    with pytest.raises(ValueError):
        si.quad_vec(lambda x: np.ones(3 if x < 0.3 else 2), 0, 1)
    with pytest.raises((TypeError, ValueError)):
        si.quad_vec(lambda x: "no", 0, 1)
    y, _ = si.quad_vec(lambda x: si.quad_vec(lambda y: x * y, 0, x)[0], 0, 1)
    assert y == pytest.approx(1 / 8)


# cubature.

def bell(x):
    return np.exp(-np.sum(np.asarray(x) ** 2, axis=-1))


BOXES = {"finite": (bell, [0, 0], [1, 2]), "backward": (bell, [1, 0], [0, 2]), "plane": (bell, [-INF, -INF], [INF, INF]),
         "mixed": (bell, [1, -INF], [INF, 1]), "cube": (bell, [0, 0, 0], [1, 1, 1]),
         "arrays": (lambda x: np.cos(np.asarray(x[:, :1]) * RATES) * np.asarray(x[:, 1:]), [0, 0], [1, 2]),
         "float32": (bell, np.zeros(2, "f4"), np.ones(2, "f4")), "one": (lambda x: np.sin(np.asarray(x)), [0], [3])}


@pytest.mark.parametrize("name", BOXES)
@pytest.mark.parametrize("rule", ["gk21", "gk15", "genz-malik"])
def test_cubature(name, rule):
    f, a, b = BOXES[name]
    kw = {"rule": rule, "rtol": 1e-3 if name == "float32" else 1e-7, "max_subdivisions": 200}
    if rule == "genz-malik" and name == "one":
        for m in (si, sp):
            with pytest.raises(ValueError, match="only defined for ndim >= 2"):
                m.cubature(f, a, b, **kw)
        return
    r, want = si.cubature(f, a, b, **kw), sp.cubature(f, a, b, **kw)
    assert (r.status, r.subdivisions, len(r.regions)) == (want.status, want.subdivisions, len(want.regions))
    assert np.asarray(r.estimate).dtype == want.estimate.dtype
    tol = 1e-5 if name == "float32" else 1e-10
    np.testing.assert_allclose(np.asarray(r.estimate), want.estimate, rtol=tol)
    assert np.shape(r.error) == np.shape(want.error)
    assert np.shape(r.regions[0].a) == np.shape(want.regions[0].a)


def test_cubature_where_scipy_is_wrong():
    # SciPy integrates f(-x) here.
    r = si.cubature(lambda x: np.exp(np.asarray(x[:, 0])), [-INF], [0])
    assert float(r.estimate) == pytest.approx(1)
    # And says that these have converged.
    for bad in (math.nan, INF):
        assert si.cubature(lambda x, bad=bad: np.asarray(x[:, 0]) * bad, [0], [1]).status == "not_converged"
    # And drops the imaginary part.
    r = si.cubature(lambda x: np.exp(1j * np.asarray(x[:, 0])), [0], [math.pi])
    assert complex(r.estimate) == pytest.approx(2j)


def test_cubature_points():
    r = si.cubature(lambda x: np.abs(np.asarray(x[:, 0]) - 0.3) ** -0.5, [0], [1], points=[[0.3]], rtol=1e-4)
    assert r.status == "converged"
    assert float(r.estimate) == pytest.approx(2 * math.sqrt(0.3) + 2 * math.sqrt(0.7), rel=1e-4)


def test_cubature_problems():
    with pytest.raises(ValueError, match="unknown rule"):
        si.cubature(bell, [0], [1], rule="no")
    with pytest.raises(NotImplementedError, match="rule"):
        si.cubature(bell, [0], [1], rule=object())
    with pytest.raises(ValueError):
        si.cubature(bell, [[0]], [[1]])
    with pytest.raises(ValueError):
        si.cubature(bell, [], [])
    with pytest.raises(TypeError):
        si.cubature(bell, [0], [1j])
    with pytest.raises(ZeroDivisionError):
        si.cubature(lambda x: 1 / 0, [0], [1])
    for wrong in (lambda x: np.ones(3), lambda x: 1.0):
        with pytest.raises(ValueError):
            si.cubature(wrong, [0], [1])
    # 21**12 points for each box.
    with pytest.raises((ValueError, MemoryError)):
        si.cubature(bell, [0] * 12, [1] * 12)


# lebedev_rule.

ORDERS = [*range(3, 32, 2), *range(35, 132, 6)]


def test_lebedev():
    """All monomials up to the order, against the integrals over the sphere in closed form."""
    def exact(a, b, c):
        if a % 2 or b % 2 or c % 2:
            return 0.0
        half = [(p + 1) / 2 for p in (a, b, c)]
        return 2 * math.exp(sum(map(math.lgamma, half)) - math.lgamma(sum(half)))

    rng = np.random.default_rng(3)
    for n in ORDERS:
        x, w = map(np.asarray, si.lebedev_rule(n))
        theirs = sp.lebedev_rule(n)
        np.testing.assert_allclose(x, theirs[0], atol=2e-15)
        np.testing.assert_allclose(w, theirs[1], rtol=1e-14)
        np.testing.assert_allclose((x**2).sum(0), 1, atol=1e-13)
        for _ in range(20):
            a = int(rng.integers(n + 1))
            b = int(rng.integers(n - a + 1))
            c = int(rng.integers(n - a - b + 1))
            assert w @ (x[0] ** a * x[1] ** b * x[2] ** c) == pytest.approx(exact(a, b, c), abs=1e-12)
    for n in (4, 33, -1, 133):
        with pytest.raises(NotImplementedError, match="not available"):
            si.lebedev_rule(n)
    with pytest.raises(TypeError):
        si.lebedev_rule("3")


# quad with weights.

FUNCTIONS = {"smooth": lambda x: math.exp(-0.3 * abs(x)), "rational": lambda x: 1 / (1 + x * x),
             "log": lambda x: math.log(abs(x - 0.3)) if x != 0.3 else 0.0, "fast": lambda x: math.cos(50 * x),
             "step": lambda x: float(x > 0.37), "peak": lambda x: 1 / (1e-4 + (x - 0.4) ** 2), "nan": lambda x: math.nan}


def same(f, a, b, **kw):
    kw["full_output"] = True
    r, want = si.quad(f, a, b, **kw), sp.quad(f, a, b, **kw)
    assert r[0] == pytest.approx(want[0], rel=1e-9, abs=1e-9, nan_ok=True)
    assert len(r) == len(want)
    if not math.isnan(want[0]):  # which SciPy calls a roundoff error earlier for some weights
        assert r[2]["neval"] == want[2]["neval"]
    assert set(r[2]) == set(want[2])
    for key, value in want[2].items():
        assert np.shape(r[2][key]) == np.shape(value), key


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", FUNCTIONS)
def test_weights(name):
    f = FUNCTIONS[name]
    for weight in ("cos", "sin"):
        for w in (0.01, 1, -3, 25, 1e4):
            for a, b in ((0, 1), (1, 0), (-2, 3)):
                same(f, a, b, weight=weight, wvar=w)
        for w in (0.5, 1, -3, 25):
            for a, b in ((0, INF), (-INF, 1), (INF, 0)) if name in ("smooth", "rational") else ():
                same(f, a, b, weight=weight, wvar=w)
    for weight in ("alg", "alg-loga", "alg-logb", "alg-log"):
        for powers in ((0, 0), (-0.5, 0), (0, -0.5), (-0.9, 0.7), (2, 3)):
            same(f, -2, 3, weight=weight, wvar=powers)
    for c in (0.5, -1, 0.999):
        same(f, 0, 1, weight="cauchy", wvar=c)


def test_weights_exact():
    def one(x):
        return 1.0

    # Oscillating, some with a singularity at the end or slow decay.
    for w in (1.0, 30.0, 1000.0):
        assert si.quad(math.exp, 0, 1, weight="cos", wvar=w)[0] == pytest.approx(
            (math.e * (math.cos(w) + w * math.sin(w)) - 1) / (1 + w * w), abs=1e-9)
        assert si.quad(lambda x: x**-0.5 if x else 0.0, 0, INF, weight="cos", wvar=w)[0] == pytest.approx(
            math.sqrt(math.pi / (2 * w)), abs=1e-7)
    s, c = scipy.special.sici(1)
    assert si.quad(lambda x: 1 / x, 1, INF, weight="sin", wvar=1)[0] == pytest.approx(math.pi / 2 - s, abs=1e-8)
    assert si.quad(lambda x: 1 / x, 1, INF, weight="cos", wvar=1)[0] == pytest.approx(-c, abs=1e-8)
    # Frequency 0: SciPy starts at 0 instead of 2.
    assert si.quad(lambda x: math.exp(-x), 2, INF, weight="cos", wvar=0)[0] == pytest.approx(math.exp(-2))
    # The beta function, and its derivatives.
    for p, q in ((-0.5, -0.5), (-0.99, 2), (3, -0.2)):
        beta = scipy.special.beta(p + 1, q + 1)
        assert si.quad(one, 0, 1, weight="alg", wvar=(p, q))[0] == pytest.approx(beta)
        digamma = scipy.special.digamma
        assert si.quad(one, 0, 1, weight="alg-loga", wvar=(p, q))[0] == pytest.approx(
            beta * (digamma(p + 1) - digamma(p + q + 2)))
        assert si.quad(one, 0, 1, weight="alg-logb", wvar=(p, q))[0] == pytest.approx(
            beta * (digamma(q + 1) - digamma(p + q + 2)))
    assert si.quad(one, 0, 3, weight="cauchy", wvar=1)[0] == pytest.approx(math.log(2))


def test_moments():
    f, g = FUNCTIONS["log"], FUNCTIONS["rational"]
    info = si.quad(f, 0, 1, weight="cos", wvar=200, full_output=1)[2]
    theirs = sp.quad(f, 0, 1, weight="cos", wvar=200, full_output=1)[2]
    k = theirs["momcom"]
    assert info["momcom"] == k > 2
    np.testing.assert_allclose(np.asarray(info["chebmo"])[:, :k], theirs["chebmo"][:, :k], atol=1e-12)
    again = si.quad(g, 0, 1, weight="cos", wvar=200, wopts=(k, info["chebmo"]))[0]
    assert again == pytest.approx(si.quad(g, 0, 1, weight="cos", wvar=200)[0], rel=1e-12)


def test_weight_problems():
    def f(x):
        return 1.0

    for a, b, kw in ((0, 1, {"weight": "no", "wvar": 1}), (0, 1, {"weight": "cos", "wvar": 30, "maxp1": 0}),
                     (0, 1, {"weight": "cos", "wvar": 1, "limit": 0}), (-INF, INF, {"weight": "cos", "wvar": 1}),
                     (0, INF, {"weight": "cos", "wvar": 1, "limlst": 2}), (0, INF, {"weight": "sin", "wvar": 1, "epsabs": 0}),
                     (0, INF, {"weight": "cauchy", "wvar": 1}), (0, 1, {"weight": "alg", "wvar": (-1.5, 0)}),
                     (0, 1, {"weight": "cauchy", "wvar": 1}), (0, 1, {"weight": "cos", "wvar": 1, "epsabs": 0, "epsrel": 0})):
        for m in (si, sp):
            with pytest.raises(ValueError):
                m.quad(f, a, b, **kw)
    with pytest.raises(ZeroDivisionError):
        si.quad(lambda x: 1 / 0, 0, INF, weight="cos", wvar=1)
    with pytest.warns(si.IntegrationWarning, match="Break points"):
        si.quad(f, 0, 1, weight="cos", wvar=1, points=[0.5])
    with pytest.warns(si.IntegrationWarning, match="cycles allowed"):
        si.quad(lambda x: x, 0, INF, weight="cos", wvar=1, limlst=5)


GRID = r"""
import itertools, math, warnings
import sciers.integrate as si
warnings.simplefilter("ignore")
bad = [0.0, -1.0, math.nan, math.inf, -math.inf, 1e-310, 1e308]
fs = [lambda x: 1.0, lambda x: math.nan, lambda x: math.inf, lambda x: 1e308, lambda x: 1e-310]
def attempt(call):
    try: call()
    except (ValueError, OverflowError, TypeError, MemoryError, ZeroDivisionError): pass
for a, b, f in itertools.product([0.0, *bad], [1.0, *bad], fs):
    attempt(lambda: si.quad_vec(f, a, b, limit=50))
    attempt(lambda: si.cubature(lambda x: x[:, 0] * 0 + f(0), [a], [b], max_subdivisions=50))
    attempt(lambda: si.cubature(lambda x: x[:, 0] * 0 + f(0), [a], [b], max_subdivisions=50, points=[[0.5]]))
    for w in (1.0, math.nan):
        for name in ("cos", "sin", "cauchy"): attempt(lambda: si.quad(f, a, b, weight=name, wvar=w))
        attempt(lambda: si.quad(f, a, b, weight="alg-log", wvar=(w, 0)))
for w, f in itertools.product(bad, fs):
    for name in ("cos", "sin", "cauchy"):
        for b in (1, math.inf): attempt(lambda: si.quad(f, 0, b, weight=name, wvar=w))
    attempt(lambda: si.quad(f, 0, 1, weight="alg", wvar=(w, 0)))
    attempt(lambda: si.quad(f, 0, 1, weight="alg-log", wvar=(0, w)))
attempt(lambda: si.quad(fs[0], 0, 1, weight="cos", wvar=1, limit=2**62))
attempt(lambda: si.quad_vec(fs[0], 0, 1, limit=2**70))
"""


def test_special_values_end():
    subprocess.run([sys.executable, "-c", GRID], check=True, timeout=60)
