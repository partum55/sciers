"""``sciers.special`` against ``scipy.special``."""

import cmath
import math

import numers as nm
import numpy as np
import pytest
import sciers.special as so
import scipy.special as sp

rng = np.random.default_rng(5)
N = 400


def uniform(a, b):
    return rng.uniform(a, b, N)


def scales(a, b):
    """Numbers of all sizes from ``10**a`` to ``10**b``."""
    return 10 ** rng.uniform(a, b, N)


def both(x):
    return x * rng.choice([-1, 1], N)


def whole(a, b):
    return rng.integers(a, b, N)


P = np.concatenate([rng.uniform(0, 1, N // 2), 10 ** rng.uniform(-30, 0, N // 2)])

# Name, arguments and the relative error that is allowed next to SciPy, whose own can be the larger one.
CASES = [
    ("gamma", [uniform(-20, 171)], 2e-14), ("gammaln", [scales(-10, 10)], 1e-13), ("rgamma", [uniform(-20, 170)], 2e-14),
    ("gammasgn", [uniform(-20, 20)], 0), ("loggamma", [scales(-10, 10)], 1e-13), ("digamma", [scales(-8, 8)], 1e-13),
    ("psi", [scales(-8, 8)], 1e-13), ("polygamma", [whole(0, 10), scales(-3, 3)], 1e-12),
    ("zeta", [uniform(1.01, 40), scales(-2, 4)], 1e-12), ("zeta", [uniform(-20, 40)], 1e-12),
    ("zetac", [uniform(-20, 40)], 1e-12), ("beta", [scales(-5, 1.5), scales(-5, 1.5)], 1e-12),
    ("betaln", [scales(-1, 3), scales(-1, 3)], 1e-10), ("binom", [uniform(0, 60), uniform(-3, 40)], 1e-10),
    ("poch", [uniform(0.1, 30), uniform(0, 30)], 1e-12), ("gammainc", [scales(-2, 5), scales(-2, 2)], 1e-11),
    ("gammaincc", [scales(-2, 2), scales(-2, 2)], 1e-11), ("gammaincinv", [scales(-1, 4), P], 1e-11),
    ("gammainccinv", [scales(-1, 4), P], 1e-11), ("betainc", [scales(-2, 2), scales(-2, 2), uniform(0, 1)], 1e-11),
    ("betaincc", [scales(-2, 2), scales(-2, 2), uniform(0, 1)], 1e-11),
    ("betaincinv", [scales(-0.5, 2), scales(-0.5, 2), P], 1e-10),
    ("betainccinv", [scales(-0.5, 2), scales(-0.5, 2), P], 1e-10), ("erf", [both(scales(-8, 1))], 1e-14),
    ("erfc", [uniform(-5, 26)], 1e-12), ("erfcx", [uniform(-20, 100)], 1e-12), ("erfi", [uniform(-26, 26)], 1e-12),
    ("erfinv", [uniform(-1, 1)], 1e-13), ("erfcinv", [2 * P], 1e-13), ("dawsn", [both(scales(-8, 4))], 1e-13),
    ("ndtr", [uniform(-37, 8)], 1e-11), ("log_ndtr", [uniform(-100, 20)], 1e-11), ("ndtri", [P], 1e-13),
    ("ndtri_exp", [-scales(-10, 10)], 1e-12), ("expit", [uniform(-700, 700)], 1e-14), ("logit", [P], 1e-12),
    ("log_expit", [uniform(-700, 700)], 1e-14), ("xlogy", [scales(-3, 3), scales(-3, 3)], 1e-14),
    ("xlog1py", [scales(-3, 3), scales(-3, 3)], 1e-14), ("entr", [uniform(0, 5)], 1e-14),
    ("rel_entr", [scales(-2, 2), scales(-2, 2)], 1e-13), ("kl_div", [scales(-2, 2), scales(-2, 2)], 1e-9),
    ("exprel", [both(scales(-12, 2.8))], 1e-14), ("huber", [scales(-1, 1), both(scales(-1, 1))], 1e-14),
    ("boxcox", [scales(-2, 2), uniform(-3, 3)], 1e-12), ("inv_boxcox", [uniform(0, 3), uniform(0, 3)], 1e-12),
    ("stdtr", [scales(-1, 3), both(scales(-2, 2))], 1e-11), ("stdtrit", [scales(0, 3), P], 1e-10),
    ("chdtr", [scales(-1, 3), scales(-1, 3)], 1e-11), ("chdtrc", [scales(-1, 3), scales(-1, 2.5)], 1e-11),
    ("chdtri", [scales(-0.5, 3), P], 1e-11), ("gdtr", [scales(-1, 1), scales(-1, 1), scales(-1, 1)], 1e-11),
    ("gdtrc", [scales(-1, 1), scales(-1, 1), scales(-1, 1)], 1e-11),
    ("fdtr", [scales(-1, 2), scales(-1, 2), scales(-2, 2)], 1e-11),
    ("fdtrc", [scales(-1, 2), scales(-1, 2), scales(-2, 2)], 1e-11),
    ("fdtri", [scales(0, 2), scales(0, 2), uniform(0.01, 0.99)], 1e-10),
    ("bdtr", [whole(0, 20), whole(20, 60), uniform(0, 1)], 1e-10),
    ("bdtrc", [whole(0, 20), whole(20, 60), uniform(0, 1)], 1e-10),
    ("bdtri", [whole(0, 20), whole(20, 60), uniform(0.01, 0.99)], 1e-10),
    ("pdtr", [whole(0, 40), scales(-1, 2)], 1e-11), ("pdtrc", [whole(0, 40), scales(-1, 2)], 1e-11),
    ("pdtri", [whole(0, 40), uniform(0.01, 0.99)], 1e-11), ("nbdtr", [whole(0, 40), whole(1, 40), uniform(0, 1)], 1e-10),
    ("nbdtrc", [whole(0, 40), whole(1, 40), uniform(0, 1)], 1e-10),
    ("nbdtri", [whole(0, 40), whole(1, 40), uniform(0.01, 0.99)], 1e-10),
    ("k0", [scales(-5, 2.8)], 1e-13), ("k0e", [scales(-5, 5)], 1e-13), ("k1", [scales(-5, 2.8)], 1e-13),
    ("k1e", [scales(-5, 5)], 1e-13), ("i0", [both(scales(-5, 2.8))], 1e-13), ("i0e", [both(scales(-5, 5))], 1e-13),
    ("i1", [both(scales(-5, 2.8))], 1e-13), ("i1e", [both(scales(-5, 5))], 1e-13),
    ("iv", [uniform(0, 60), scales(-2, 2.5)], 1e-12), ("ive", [uniform(-10, 60), scales(-2, 4)], 1e-11),
    ("kv", [uniform(-60, 60), scales(-2, 2.5)], 1e-12), ("kve", [uniform(-60, 60), scales(-2, 4)], 1e-12),
    ("ellipk", [np.concatenate([uniform(0, 1), -scales(-5, 8)])], 1e-14), ("ellipkm1", [scales(-30, 0)], 1e-14),
    ("ellipe", [np.concatenate([uniform(0, 1), -scales(-5, 8)])], 1e-14),
    ("expn", [whole(0, 50), scales(-4, 2)], 1e-13), ("exp1", [scales(-8, 2.5)], 1e-13),
    ("expi", [both(scales(-5, 2.5))], 1e-12),
]


@pytest.mark.parametrize(("name", "args", "rtol"), CASES, ids=[f"{c[0]}-{len(c[1])}" for c in CASES])
def test_dense(name, args, rtol):
    ours = getattr(so, name)(*map(nm.asarray, args))
    assert isinstance(ours, nm.Array) and ours.dtype == nm.float64
    np.testing.assert_allclose(np.asarray(ours), getattr(sp, name)(*args), rtol=rtol, atol=1e-290)


@pytest.mark.parametrize("name", ["j0", "j1", "y0", "y1"])
def test_bessel_near_roots(name):
    # Errors are small next to the size of the oscillation, not next to a value near a root.
    x = uniform(1, 80)
    size = np.sqrt(2 / (np.pi * x))
    error = np.abs(np.asarray(getattr(so, name)(x)) - getattr(sp, name)(x))
    assert (error / size).max() < 1e-14


@pytest.mark.parametrize("name", ["jv", "yv"])
def test_bessel_of_real_order(name):
    v, x = np.concatenate([uniform(-10, 60), whole(-10, 60)]), np.concatenate([scales(-2, 3), uniform(0, 80)])
    ours, theirs = np.asarray(getattr(so, name)(v, x)), getattr(sp, name)(v, x)
    size = np.maximum(np.abs(theirs), np.where(np.abs(v) < x, np.sqrt(2 / (np.pi * x)), 0))
    keep = np.isfinite(theirs) & (size > 1e-290)
    assert (np.abs(ours - theirs)[keep] / size[keep]).max() < 1e-11


POLYNOMIALS = {
    "eval_legendre": [], "eval_chebyt": [], "eval_chebyu": [], "eval_chebyc": [], "eval_chebys": [],
    "eval_sh_legendre": [], "eval_sh_chebyt": [], "eval_sh_chebyu": [], "eval_hermite": [], "eval_hermitenorm": [],
    "eval_laguerre": [], "eval_genlaguerre": [1.5], "eval_gegenbauer": [0.7], "eval_jacobi": [0.3, 1.2],
    "eval_sh_jacobi": [2.5, 1.2],
}


@pytest.mark.parametrize("name", POLYNOMIALS)
def test_polynomials(name):
    n, x = np.arange(12)[:, None], np.linspace(-1, 1.5, 31)
    ours, theirs = getattr(so, name)(n, *POLYNOMIALS[name], x), getattr(sp, name)(n, *POLYNOMIALS[name], x)
    size = np.abs(theirs).max(axis=1, keepdims=True)
    np.testing.assert_allclose(np.asarray(ours) / size, theirs / size, atol=1e-13)


RULES = {
    "roots_legendre": [], "roots_sh_legendre": [], "roots_chebyt": [], "roots_chebyu": [], "roots_chebyc": [],
    "roots_chebys": [], "roots_sh_chebyt": [], "roots_sh_chebyu": [], "roots_hermite": [], "roots_hermitenorm": [],
    "roots_laguerre": [], "roots_genlaguerre": [0.5], "roots_gegenbauer": [1.3], "roots_jacobi": [0.4, -0.3],
    "roots_sh_jacobi": [2.0, 1.5],
}


@pytest.mark.parametrize("name", RULES)
def test_quadrature(name):
    ours, theirs = getattr(so, name), getattr(sp, name)
    for n in (1, 2, 5, 40):
        x, w, mu = ours(n, *RULES[name], mu=True)
        x2, w2, mu2 = theirs(n, *RULES[name], mu=True)
        np.testing.assert_allclose(np.asarray(x), x2, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(np.asarray(w), w2, rtol=1e-10)
        assert mu == pytest.approx(mu2, rel=1e-13)
        assert len(ours(n, *RULES[name])) == 2
    for n in (0, -1, 2.5):
        with pytest.raises(ValueError, match="n must be a positive integer"):
            ours(n, *RULES[name])


def test_sici_and_lambertw():
    x = np.concatenate([both(scales(-8, 4)), [0, np.inf, -np.inf, np.nan]])
    for a, b in zip(so.sici(x), sp.sici(x), strict=True):
        ok = np.isfinite(b)
        np.testing.assert_allclose(np.asarray(a)[ok], b[ok], rtol=1e-11, atol=1e-15)
    assert float(so.sici(np.inf)[0]) == math.pi / 2
    z = both(scales(-5, 5)) + 1j * both(scales(-5, 5))
    for k in (-2, -1, 0, 1):
        np.testing.assert_allclose(np.asarray(so.lambertw(z, k)), sp.lambertw(z, k), rtol=1e-13)
    real = np.array([-0.3678794, -0.3, -0.01, 0, 1, 1e10, 1e300, np.inf, np.nan])
    for k in (-1, 0):
        np.testing.assert_allclose(np.asarray(so.lambertw(real, k)), sp.lambertw(real, k), rtol=1e-9)


ONE = [c[0] for c in CASES if len(c[1]) == 1 and c[0] != "zeta"]


@pytest.mark.parametrize("name", ONE)
def test_special_arguments(name):
    x = np.array([np.nan, 0.0, -0.0, 1, -1, 2, -2, 0.5, -0.5, 1e-300, 1e300, -1e300])
    np.testing.assert_allclose(np.asarray(getattr(so, name)(x)), getattr(sp, name)(x), rtol=1e-12, atol=1e-290)


@pytest.mark.parametrize("name", [n for n in so.__all__ if isinstance(getattr(sp, n), np.ufunc)])
def test_nan(name):
    y = getattr(so, name)(*[np.nan] * getattr(sp, name).nin)
    assert all(cmath.isnan(v) for v in (y if isinstance(y, tuple) else [y]))


def test_infinities():
    inf = math.inf
    for name, x, y in (("gamma", inf, inf), ("gammaln", inf, inf), ("digamma", inf, inf), ("erf", -inf, -1.0),
                       ("erfc", inf, 0.0), ("erfcx", inf, 0.0), ("erfi", -inf, -inf), ("ndtr", -inf, 0.0),
                       ("log_ndtr", -inf, -inf), ("j0", inf, 0.0), ("k0", inf, 0.0), ("i0", inf, inf), ("i0e", inf, 0.0),
                       ("exp1", inf, 0.0), ("expi", inf, inf), ("expit", inf, 1.0), ("ellipk", 1.0, inf)):
        assert float(getattr(so, name)(x)) == y, name


def test_dtypes_and_shapes():
    x = nm.asarray([0.5, 2.0], dtype=nm.float32)
    assert so.gamma(x).dtype == nm.float32
    assert so.gammainc(x, 2.0).dtype == nm.float32
    assert so.gammainc(x, nm.ones(2)).dtype == nm.float64
    assert so.gamma([1, 2, 3]).dtype == nm.float64
    assert so.gamma(nm.asarray([1, 2], dtype=nm.int8)).dtype == nm.float64
    assert so.lambertw(x).dtype == nm.complex64
    assert so.betainc(nm.ones((3, 1, 1)), nm.ones((4, 1)), nm.ones(5) / 2).shape == (3, 4, 5)
    assert so.gamma(nm.zeros((0, 3))).shape == (0, 3)
    assert isinstance(so.gamma(4), nm.float64)
    with pytest.raises(ValueError, match="broadcast"):
        so.beta([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(TypeError, match="takes 2 positional arguments but 1 were given"):
        so.beta(1)
    out = nm.empty(2)
    assert so.gamma([3.0, 4.0], out=out) is out and out.tolist() == [2, 6]
    assert so.zeta([2.0, 4.0], 1, out).tolist() == pytest.approx([math.pi**2 / 6, math.pi**4 / 90])


def test_complex_arguments():
    for f in (so.zeta,):
        with pytest.raises(NotImplementedError, match="complex"):
            f([1j])
    with pytest.raises(TypeError, match="complex"):
        so.gammaln([1j])


def test_logsumexp():
    a = rng.normal(size=(3, 4, 5)) * 100
    b = rng.normal(size=(4, 1))
    for options in ({}, {"axis": 1}, {"axis": (0, -1)}, {"axis": 2, "keepdims": True}, {"axis": (1, 2), "b": b},
                    {"axis": 0, "b": b, "return_sign": True}, {"b": b, "keepdims": True, "return_sign": True}):
        ours, theirs = so.logsumexp(a, **options), sp.logsumexp(a, **options)
        if "return_sign" not in options:
            ours, theirs = [ours], [theirs]
        for x, y in zip(ours, theirs, strict=True):
            assert nm.shape(x) == np.shape(y)
            np.testing.assert_allclose(np.asarray(x), y, rtol=1e-12)
    assert so.logsumexp([1000.0, 1000.0]) == 1000 + math.log(2)
    assert so.logsumexp([]) == -math.inf
    assert so.logsumexp([-math.inf, -math.inf]) == -math.inf
    assert math.isnan(so.logsumexp([0.0, math.nan]))
    assert so.logsumexp(nm.ones(3, dtype=nm.float32)).dtype == nm.float32


def test_softmax():
    x = rng.normal(size=(3, 4, 5)) * 50
    for name in ("softmax", "log_softmax"):
        for axis in (None, 0, -1, (0, 2)):
            ours, theirs = getattr(so, name)(x, axis=axis), getattr(sp, name)(x, axis=axis)
            assert ours.shape == x.shape
            np.testing.assert_allclose(np.asarray(ours), theirs, rtol=1e-12, atol=1e-300)


def test_counting():
    for f in ("comb", "perm"):
        ours, theirs = getattr(so, f), getattr(sp, f)
        n, k = np.arange(-1, 30)[:, None], np.arange(-1, 30)
        np.testing.assert_allclose(np.asarray(ours(n, k)), theirs(n, k), rtol=1e-13)
        for a, b in ((100, 50), (5, 7), (5, 0), (-3, 2), (0, 0)):
            assert ours(a, b, exact=True) == theirs(a, b, exact=True)
        with pytest.raises(ValueError, match="Non-integer"):
            ours(3.5, 2, exact=True)
    np.testing.assert_allclose(np.asarray(so.comb(n, k, repetition=True)), sp.comb(n, k, repetition=True), rtol=1e-12)
    assert so.comb(10, 3, exact=True, repetition=True) == 220


def test_factorial():
    n = np.array([-3, 0, 1, 5, 20])
    np.testing.assert_array_equal(np.asarray(so.factorial(n)), sp.factorial(n))
    np.testing.assert_array_equal(np.asarray(so.factorial(n, exact=True)), sp.factorial(n, exact=True))
    assert so.factorial(50, exact=True) == math.factorial(50)
    assert so.factorial(2.5) == pytest.approx(sp.factorial(2.5), rel=1e-14)
    assert so.factorial(-2, exact=True) == 0
    with pytest.raises(ValueError, match="only supports integers"):
        so.factorial(2.5, exact=True)
    with pytest.raises(NotImplementedError):
        so.factorial(25 * n, exact=True)
    with pytest.raises(NotImplementedError):
        so.factorial(2, extend="complex")


def test_stub_matches():
    import ast
    import pathlib

    names = set()
    for path in pathlib.Path(so.__file__).parent.glob("*.pyi"):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                names.add(node.name)
            elif isinstance(node, ast.AnnAssign):
                names.add(node.target.id)
    assert set(so.__all__) == names
    assert all(getattr(so, name).__doc__ for name in so.__all__)


@pytest.mark.parametrize("a, b", [
    ([1j, 1 + 2j, -3.0], None), ([1000 + 1j, 1000 - 2j], None), ([0j, 1e-20j - 40], None), ([1 + 1j, 2], [1j, -1.0]),
    ([1 + 1j, 2 + 1j], [0, 0]), ([-np.inf, 1j], None), ([[1j, 2], [3, 4j]], None), ([np.inf, 1j], None),
    ([complex(np.inf, 1.0), 2.0], None),
])
def test_logsumexp_of_complex_numbers(a, b):
    a = np.asarray(a, dtype=complex)
    b = None if b is None else np.asarray(b)
    for kw in ({}, {"axis": 0}, {"keepdims": True}):
        np.testing.assert_allclose(so.logsumexp(a, b=b, **kw), sp.logsumexp(a, b=b, **kw), rtol=1e-12, atol=1e-15)
        for mine, theirs in zip(so.logsumexp(a, b=b, return_sign=True, **kw), sp.logsumexp(a, b=b, return_sign=True, **kw)):
            np.testing.assert_allclose(mine, theirs, rtol=1e-12, atol=1e-15)
    empty = [np.zeros(0), np.zeros(0, complex)]
    assert so.logsumexp(empty, axis=0).dtype == sp.logsumexp(empty, axis=0).dtype


def test_lambertw_left_of_the_branch_point():
    """Between -1 and -1/e the principal branch is complex; a real start never leaves the real axis."""
    x = np.linspace(-20, 1, 2101)
    nm.testing.assert_allclose(so.lambertw(nm.asarray(x)), nm.asarray(sp.lambertw(x)), rtol=1e-12)


@pytest.mark.parametrize("a, b, c, x", [(-1.8, 1.0, -1.8, 1.5), (2.0, -1.5, -1.5, 3.0), (0.5, 2.0, 0.5, 3.0),
                                        (-2.5, 3.0, -2.5, 1.5), (0.5, 0.3, 0.5, 2.0),
                                        (1.0, 0.5, 1.0, 1.5), (2.0, 3.0, 2.0, np.inf)])
def test_hyp2f1_beyond_one_with_c_of_a_or_b(a, b, c, x):
    nm.testing.assert_allclose(so.hyp2f1(a, b, c, x), sp.hyp2f1(a, b, c, x), rtol=1e-14)


@pytest.mark.parametrize("a, b", [(-100.3, -100.3), (-120.5, -60.25), (-150.2, -30.7), (-169.5, -169.5), (-90.1, -80.2),
                                  (-200.5, -0.5)])
def test_beta_of_two_far_below_zero(a, b):
    """``1 / gamma(a + b)`` leaves the range of numbers where the gamma of each does not."""
    nm.testing.assert_allclose(so.beta(a, b), sp.beta(a, b), rtol=1e-11)


@pytest.mark.parametrize("a", [1e-3, 1e-8, 1e-12, 1e-16])
def test_hyp1f1_next_to_a_of_zero(a):
    """The part of the asymptotic expansion that is about 1 counts next to the other."""
    x = np.asarray([20.0, 35.0, 50.0, 100.0])
    nm.testing.assert_allclose(so.hyp1f1(a, 3.32, nm.asarray(x)), nm.asarray(sp.hyp1f1(a, 3.32, x)), rtol=1e-12)


@pytest.mark.parametrize("x", [-0.99, -0.7, -0.1, 0.3, 0.999])
def test_polynomials_of_a_high_degree_with_a_fraction(x):
    n = np.asarray([5.5, 70.5, 100.5, 474.2])
    angle = math.acos(x)
    nm.testing.assert_allclose(so.eval_chebyt(nm.asarray(n), x), nm.asarray(np.cos(n * angle)), rtol=1e-11)
    nm.testing.assert_allclose(so.eval_chebyu(nm.asarray(n), x), nm.asarray(np.sin((n + 1) * angle) / math.sin(angle)),
                               rtol=1e-11)


@pytest.mark.parametrize("n, x, exact", [
    (60.5, 0.7, -0.09921826111700681),
    (50.5, -0.7, 0.11553208993036385),
    (400.5, -0.3, -0.03681963083735257),
])
def test_legendre_of_a_high_degree_with_a_fraction(n, x, exact):
    nm.testing.assert_allclose(so.eval_legendre(n, x), exact, rtol=1e-11)
