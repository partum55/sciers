"""The distributions, elementary and elliptic functions, combinatorics and ``errstate`` of ``sciers.special``."""

import copy
import math
import pickle
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.special as so
import scipy.special as sp

rng = np.random.default_rng(11)
N = 200


def uniform(a, b):
    return rng.uniform(a, b, N)


def scales(a, b):
    """Numbers of all sizes from ``10**a`` to ``10**b``."""
    return 10 ** rng.uniform(a, b, N)


def both(x):
    return x * rng.choice([-1, 1], N)


def whole(a, b):
    return rng.integers(a, b, N).astype(float)


def arrays(x):
    return x if isinstance(x, tuple) else (x,)


P = np.concatenate([rng.uniform(0, 1, N // 2), 10 ** rng.uniform(-8, 0, N // 2)])

# Name, arguments and the relative error that is allowed next to SciPy, whose own can be the larger one.
CASES = [
    ("cbrt", [both(scales(-300, 300))], 1e-15), ("exp2", [uniform(-1000, 1000)], 1e-13),
    ("exp10", [uniform(-300, 300)], 1e-13), ("expm1", [both(scales(-12, 2.8))], 1e-15),
    ("log1p", [np.concatenate([scales(-12, 12)[: N // 2], -uniform(0, 1)[: N // 2]])], 1e-15),
    ("cosm1", [uniform(-0.7, 0.7)], 1e-14), ("sindg", [uniform(-1000, 1000)], 1e-14),
    ("cosdg", [uniform(-1000, 1000)], 1e-14), ("tandg", [uniform(-89, 89)], 1e-14),
    ("cotdg", [uniform(1, 179)], 1e-14), ("radian", [whole(-90, 90), whole(0, 60), uniform(0, 60)], 1e-15),
    ("round", [uniform(-100, 100)], 0), ("sinc", [uniform(-20, 20)], 1e-13), ("softplus", [uniform(-700, 700)], 1e-15),
    ("diric", [uniform(-20, 20), whole(1, 20)], 1e-12), ("boxcox1p", [scales(-12, 3), uniform(-3, 3)], 1e-14),
    ("inv_boxcox1p", [uniform(0, 3), uniform(0.1, 3)], 1e-14),
    ("pseudo_huber", [scales(-3, 3), both(scales(-3, 3))], 1e-13), ("powm1", [scales(-3, 3), uniform(-20, 20)], 1e-14),
    ("agm", [scales(-100, 100), scales(-100, 100)], 1e-14), ("ellipj", [uniform(-10, 10), uniform(0, 1)], 1e-12),
    ("ellipkinc", [uniform(-6, 6), uniform(-30, 1)], 1e-13), ("ellipeinc", [uniform(-6, 6), uniform(-30, 1)], 1e-13),
    ("elliprc", [scales(-5, 5), both(scales(-5, 5))], 1e-13), ("elliprd", [scales(-5, 5)] * 3, 1e-13),
    ("elliprf", [scales(-5, 5), scales(-5, 5), scales(-5, 5)], 1e-13),
    ("elliprg", [scales(-5, 5), scales(-5, 5), scales(-5, 5)], 1e-13),
    ("elliprj", [scales(-3, 3), scales(-3, 3), scales(-3, 3), scales(-3, 3)], 1e-12),
    ("kolmogorov", [uniform(0, 8)], 1e-14), ("kolmogi", [P], 1e-12),
    ("smirnov", [whole(1, 200), uniform(0, 1)], 1e-11), ("smirnovi", [whole(1, 100), P], 1e-11),
    ("owens_t", [uniform(-8, 8), both(scales(-3, 3))], 1e-12), ("tklmbda", [uniform(-5, 5), uniform(-2, 2)], 1e-9),
    ("chndtr", [scales(-1, 2), scales(-1, 2), scales(-2, 1.5)], 1e-11),
    ("chndtrix", [uniform(0.01, 0.99), scales(-1, 2), scales(-2, 2)], 1e-9),
    ("chndtridf", [uniform(1, 50), uniform(0.01, 0.99), uniform(0, 1)], 1e-9),
    ("chndtrinc", [uniform(20, 50), uniform(1, 5), uniform(0.01, 0.9)], 1e-9),
    ("ncfdtr", [scales(-1, 2), scales(-1, 2), scales(-2, 1.5), scales(-1, 1)], 1e-10),
    ("ncfdtri", [scales(0, 2), scales(0, 2), scales(-2, 1.5), uniform(0.01, 0.99)], 1e-8),
    ("nctdtr", [scales(-0.5, 2), uniform(-5, 5), uniform(-5, 5)], 1e-10),
    ("nctdtrit", [scales(0, 2), uniform(-5, 5), uniform(0.01, 0.99)], 1e-9),
    ("btdtria", [uniform(0.01, 0.99), scales(-1, 1.5), uniform(0.05, 0.95)], 1e-8),
    ("btdtrib", [scales(-1, 1.5), uniform(0.01, 0.99), uniform(0.05, 0.95)], 1e-8),
    ("bdtrik", [uniform(0.05, 0.95), whole(5, 60), uniform(0.05, 0.95)], 1e-9),
    ("bdtrin", [whole(1, 30), uniform(0.05, 0.95), uniform(0.05, 0.95)], 1e-9),
    ("nbdtrik", [uniform(0.05, 0.95), whole(1, 60), uniform(0.05, 0.95)], 1e-9),
    ("nbdtrin", [whole(1, 30), uniform(0.05, 0.95), uniform(0.05, 0.95)], 1e-9),
    ("gdtria", [P, scales(-1, 2), scales(-2, 2)], 1e-11), ("gdtrix", [scales(-2, 2), scales(-1, 2), P], 1e-11),
    ("gdtrib", [scales(-1, 1), uniform(0.01, 0.99), scales(-1, 1)], 1e-10), ("pdtrik", [P, scales(0, 3)], 1e-10),
    ("chdtriv", [uniform(0.01, 0.99), scales(-1, 2)], 1e-10),
    ("nrdtrimn", [uniform(0.001, 0.999), scales(-2, 2), both(scales(-2, 2))], 1e-12),
    ("nrdtrisd", [both(scales(-2, 2)), uniform(0.001, 0.999), both(scales(-2, 2))], 1e-12),
]


@pytest.mark.parametrize(("name", "args", "rtol"), CASES, ids=[c[0] for c in CASES])
def test_values(name, args, rtol):
    ours = arrays(getattr(so, name)(*map(nm.asarray, args)))
    theirs = arrays(getattr(sp, name)(*args))
    for o, t in zip(ours, theirs, strict=True):
        assert isinstance(o, nm.Array) and o.dtype == nm.float64
        o = np.asarray(o)
        # SciPy gives NaN for some far tails of the noncentral distributions that have values.
        keep = np.isfinite(t)
        assert keep.sum() > N // 2
        # The small tails of SciPy's `nctdtr` are only right to about 1e-15.
        np.testing.assert_allclose(o[keep], t[keep], rtol=rtol, atol=1e-14 if name == "nctdtr" else 1e-290)


# The function solved, the inverse, where its value goes among the arguments, and arguments for which the answer is
# unique.
INVERSES = [
    ("chndtr", "chndtrix", 0, [scales(0, 2), scales(-1, 2), scales(-2, 2)]),
    ("chndtr", "chndtridf", 1, [uniform(1, 50), uniform(1, 40), uniform(0, 3)]),
    ("chndtr", "chndtrinc", 2, [uniform(5, 60), uniform(1, 5), uniform(0, 30)]),
    ("ncfdtr", "ncfdtri", 3, [scales(0, 2), scales(0, 2), scales(-2, 1.5), scales(-1, 1)]),
    ("ncfdtr", "ncfdtrinc", 2, [uniform(1, 30), uniform(1, 30), uniform(0, 20), uniform(0.5, 5)]),
    ("nctdtr", "nctdtrit", 2, [scales(0, 2), uniform(-5, 5), uniform(-4, 6)]),
    ("nctdtr", "nctdtrinc", 1, [scales(0, 2), uniform(-5, 5), uniform(-4, 4)]),
]


def solved_arguments(forward, inverse, where, args):
    """The arguments of an inverse: those of ``forward`` with the one solved for replaced by the value."""
    value = np.asarray(getattr(so, forward)(*args))
    rest = [a for i, a in enumerate(args) if i != where]
    order = {"chndtrix": lambda a, b: [value, a, b], "chndtridf": lambda a, b: [a, value, b],
             "chndtrinc": lambda a, b: [a, b, value], "ncfdtri": lambda a, b, c: [a, b, c, value],
             "ncfdtrinc": lambda a, b, c: [a, b, value, c], "nctdtrit": lambda a, b: [a, b, value],
             "nctdtrinc": lambda a, b: [a, value, b]}
    return order[inverse](*rest), value


@pytest.mark.parametrize(("forward", "inverse", "where", "args"), INVERSES, ids=[i[1] for i in INVERSES])
def test_inverses_invert(forward, inverse, where, args):
    into, value = solved_arguments(forward, inverse, where, args)
    found = np.asarray(getattr(so, inverse)(*into))
    keep = (value > 1e-8) & (value < 1 - 1e-8)
    assert keep.sum() > N // 4
    again = np.array(args)
    again[where] = found
    np.testing.assert_allclose(np.asarray(getattr(so, forward)(*again))[keep], value[keep], rtol=1e-8, atol=1e-12)


def test_values_scipy_does_not_get_right():
    # Made with mpmath at 30 digits.
    np.testing.assert_allclose(float(so.chndtr(0.06803697941167917, 4.562927026646242, 218.45090607107886)),
                               1.6719504572168e-51, rtol=1e-11)
    np.testing.assert_allclose(float(so.elliprj(1e-300, 1e-300, 1, 2.5)), 414.428918625182226, rtol=1e-13)
    np.testing.assert_allclose(float(so.nctdtr(26.393992933545608, 4.803338925385418, -4.093946788921642)),
                               1.4568654765e-15, rtol=1e-9)
    # The function rises and falls, so that there is no root by the values at the ends of the search.
    dfd = float(so.ncfdtridfd(3.587874153685479, 0.8752157758925446, 3.601431451950545, 4.519583181727152))
    np.testing.assert_allclose(float(so.ncfdtr(3.587874153685479, dfd, 3.601431451950545, 4.519583181727152)),
                               0.8752157758925446, rtol=1e-9)


def test_tails_and_extremes():
    assert float(so.chndtr(1, 1, 1e-300)) == pytest.approx(float(sp.chndtr(1, 1, 1e-300)), rel=1e-14)
    assert float(so.nctdtr(1, 1e-300, 1)) == pytest.approx(0.75, rel=1e-14)
    # A large noncentrality is near the normal limit.
    assert float(so.chndtr(2e8, 1, 2e8)) == pytest.approx(0.5, abs=1e-3)
    for p, k, z in [(0, 1, 1e300), (1, 1, 1e300), (1, 2, 1e150)]:
        assert float(so.elliprj(p, k, 1, z)) == pytest.approx(float(sp.elliprj(p, k, 1, z)), rel=1e-12)


EDGES = [0.0, 0.5, 1.0, -1.0, 2.0, np.inf, -np.inf, np.nan]


@pytest.mark.parametrize("name", [
    "agm", "boxcox1p", "cbrt", "cosdg", "cosm1", "cotdg", "exp10", "exp2", "expm1", "inv_boxcox1p", "log1p",
    "pseudo_huber", "radian", "round", "sindg", "tandg", "kolmogorov", "kolmogi", "ellipkinc", "ellipeinc",
])
def test_edges_as_scipy(name):
    f, g = getattr(so, name), getattr(sp, name)
    args = [x.ravel() for x in np.meshgrid(*[EDGES] * g.nin)]
    np.testing.assert_allclose(np.asarray(f(*args)), g(*args), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("name", ["cbrt", "expm1", "agm", "ellipj", "kolmogorov", "chndtr", "nctdtrit", "elliprj"])
def test_dtypes_shapes_and_out(name):
    f, g = getattr(so, name), getattr(sp, name)
    single = [np.full((2, 1), 0.5, np.float32)] + [np.full(3, 0.25, np.float32)] * (g.nin - 1)
    for o, t in zip(arrays(f(*single)), arrays(g(*single)), strict=True):
        assert o.dtype == nm.float32 and o.shape == t.shape
        np.testing.assert_allclose(np.asarray(o), t, rtol=1e-5)
    assert all(o.shape == (0,) for o in arrays(f(*[np.zeros(0)] * g.nin)))
    assert all(isinstance(o, float) for o in arrays(f(*[0.5] * g.nin)))
    out = tuple(nm.zeros(3) for _ in range(g.nout))
    got = f(*[np.full(3, 0.5)] * g.nin, out=out if g.nout > 1 else out[0])
    assert all(a is b for a, b in zip(arrays(got), out, strict=True))


@pytest.mark.parametrize(("name", "nin"), [("expm1", 1), ("log1p", 1), ("elliprc", 2), ("elliprd", 3),
                                           ("elliprf", 3), ("elliprg", 3), ("elliprj", 4)])
def test_complex(name, nin):
    z = [(rng.standard_normal(N) + 1j * rng.standard_normal(N)) * scales(-3, 3) for _ in range(nin)]
    if name.startswith("expm1"):
        z = [z[0] / 100]
    ours, theirs = getattr(so, name)(*z), getattr(sp, name)(*z)
    assert ours.dtype == nm.complex128
    # SciPy has no value for some arguments of `elliprj`, and neither do we.
    np.testing.assert_allclose(np.asarray(ours), theirs, rtol=1e-12)
    single = [x.astype(np.complex64) for x in z]
    assert getattr(so, name)(*single).dtype == nm.complex64


def test_functions_of_real_numbers_refuse_complex_ones():
    for name in ("exp2", "cbrt", "kolmogorov"):
        with pytest.raises(TypeError):
            getattr(so, name)(1j)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 20, 21, 100])
def test_bernoulli_and_euler(n):
    np.testing.assert_allclose(np.asarray(so.bernoulli(n)), sp.bernoulli(n), rtol=1e-11)
    np.testing.assert_allclose(np.asarray(so.euler(n)), sp.euler(n), rtol=1e-13)
    with pytest.raises(ValueError, match="non-negative integer"):
        so.bernoulli(-1)


def test_stirling2():
    n, k = np.arange(0, 80)[:, None], np.arange(0, 12)
    np.testing.assert_allclose(np.asarray(so.stirling2(n, k)), sp.stirling2(n, k), rtol=1e-10)
    assert so.stirling2(200, 100, exact=True) == sp.stirling2(200, 100, exact=True)
    np.testing.assert_array_equal(np.asarray(so.stirling2(n[:20], k, exact=True)),
                                  sp.stirling2(n[:20], k, exact=True).astype(np.int64))
    with pytest.raises(TypeError, match="only integers"):
        so.stirling2(2.0, 1)
    with pytest.raises(NotImplementedError):
        so.stirling2(np.array([100]), 50, exact=True)


@pytest.mark.parametrize("exact", [False, True])
def test_factorials(exact):
    n = np.arange(-3, 19)
    np.testing.assert_allclose(np.asarray(so.factorial2(n, exact=exact)), sp.factorial2(n, exact=exact), rtol=1e-14)
    for k in (1, 3, 7):
        np.testing.assert_allclose(np.asarray(so.factorialk(n, k, exact=exact)), sp.factorialk(n, k, exact=exact),
                                   rtol=1e-14)
    assert so.factorial2(300, exact=True) == sp.factorial2(300, exact=True)
    assert so.factorialk(50, 7, exact=exact) == pytest.approx(sp.factorialk(50, 7, exact=exact), rel=1e-14)


@pytest.mark.parametrize(("call", "error"), [
    (lambda s: s.factorial2(2.5), ValueError), (lambda s: s.factorialk(3, 0), ValueError),
    (lambda s: s.factorialk(3, 1.5), ValueError), (lambda s: s.factorial2(3, extend="other"), ValueError),
    (lambda s: s.factorial2(3, exact=True, extend="complex"), ValueError),
    (lambda s: s.multigammaln(1, 4), ValueError), (lambda s: s.multigammaln(5, 1.5), ValueError),
])
def test_refusals(call, error):
    with pytest.raises(error):
        call(sp)
    with pytest.raises(error):
        call(so)


def test_multigammaln():
    a = np.array([3.0, 10.0, 100.0])
    np.testing.assert_allclose(np.asarray(so.multigammaln(a, 4)), sp.multigammaln(a, 4), rtol=1e-14)


# A call and the kind of error it makes.
ERRORS = [
    ("gamma", (-1.0,), "singular", "singularity"),
    ("digamma", (0.0,), "singular", "singularity"), ("ndtri", (2.0,), "domain", "domain error"),
    ("elliprf", (-1.0, 1.0, 1.0), "domain", "domain error"), ("k0", (0.0,), "singular", "singularity"),
    ("sindg", (1e15,), "no_result", "no result obtained"), ("chndtr", (-1.0, 1.0, 1.0), "domain", "domain error"),
    ("powm1", (-1.0, 0.5), "domain", "domain error"), ("powm1", (10.0, 400.0), "overflow", "overflow"),
    ("lambertw", (0.0, 1), "singular", "singularity"),
]


@pytest.mark.parametrize(("name", "args", "kind", "words"), ERRORS, ids=[f"{e[0]}-{e[2]}" for e in ERRORS])
def test_errors(name, args, kind, words):
    for module in (sp, so):
        f = getattr(module, name)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            f(*args)
            with module.errstate(**{kind: "raise"}), pytest.raises(module.SpecialFunctionError, match=words):
                f(*args)
        with module.errstate(all="warn"), pytest.warns(module.SpecialFunctionWarning, match=words):
            f(*args)


def test_seterr_and_errstate():
    start = so.geterr()
    assert start == sp.geterr()
    old = so.seterr(all="raise", singular="warn")
    try:
        assert old == start
        assert so.geterr()["singular"] == "warn" and so.geterr()["domain"] == "raise"
    finally:
        so.seterr(**old)
    assert so.geterr() == start

    @so.errstate(domain="raise")
    def decorated():
        return so.ndtri(2)

    with pytest.raises(so.SpecialFunctionError):
        decorated()
    assert math.isnan(so.ndtri(2))
    for bad in ({"nothing": "raise"}, {"all": "nothing"}):
        with pytest.raises(KeyError):
            so.seterr(**bad)
    assert so.geterr() == start
    # NaN in gives NaN out, and no error.
    with so.errstate(all="raise"):
        for name in ("gamma", "ndtri", "chndtr", "elliprf", "cbrt"):
            f = getattr(so, name)
            assert math.isnan(f(*[np.nan] * getattr(sp, name).nin))


def test_noncentral_tiny_and_far():
    # A tiny number of degrees of freedom, and terms so far out that the sum could not move.
    np.testing.assert_allclose(so.chndtr(100.0, 1e-300, 100.0), sp.chndtr(100.0, 1e-300, 100.0), rtol=1e-12)
    assert so.chndtr(1e300, 1.0, 1e-250) == 1.0
    so.ncfdtrinc(1.0, np.inf, 0.5, 1e300)


def test_functions_are_objects():
    f = so.log1p
    assert f.__name__ == "log1p" and f.__module__ == "sciers.special" and f.__doc__
    assert pickle.loads(pickle.dumps(f)) is f is copy.deepcopy(f)
    out = nm.zeros(2)
    assert f(nm.asarray([0.0, 1.0]), out=out) is out and out[1] == math.log(2)
    with pytest.raises(TypeError):
        f()
    with pytest.raises(TypeError):
        f(1.0, wrong=2)


def test_values_next_to_mpmath():
    # Of new ways to compute them.
    for f, args, value in [
        (so.mathieu_a, (0, 5), -5.800046020851508), (so.mathieu_a, (3, -20), 1.1607056791652275),
        (so.mathieu_a, (8, 300), -50.03504215334528), (so.mathieu_b, (1, 5), -5.790080598637771),
        (so.mathieu_b, (4, -20), 15.493977576989293), (so.mathieu_b, (9, 300), -50.03504215334482),
        (so.ellipk, (0.5,), 1.8540746773013719), (so.ellipk, (0.999,), 4.841132560550297),
        (so.ellipk, (-3.0,), 1.0782578237498217), (so.ellipe, (0.5,), 1.3506438810476755),
        (so.ellipe, (0.999,), 1.0021707908344453), (so.ellipe, (-3.0,), 2.422112055136919),
        (so.ndtr, (-19.2560450184074,), 6.2807243194509885e-83), (so.ndtr, (-1.63217130700789,), 0.05132170173316003),
        (so.ndtr, (-1.3,), 0.09680048458561033),
    ]:
        assert float(f(*args)) == pytest.approx(value, rel=1e-13 if "mathieu" in f.__name__ else 2e-15, abs=0), f


@pytest.mark.parametrize("name", ["ellipk", "ellipkm1", "ellipe"])
def test_elliptic_integrals_at_the_ends(name):
    x = np.array([math.nan, math.inf, -math.inf, 0.0, -0.0, 1.0, 2.0, -1.0, 1e300, -1e300, 5e-324, 1 - 2**-53])
    np.testing.assert_allclose(np.asarray(getattr(so, name)(nm.asarray(x))), getattr(sp, name)(x), rtol=1e-14)


def test_comb_and_perm_of_all_kinds():
    n = np.array([5.0, 5.0, 5.0, -2.0, 3.0, 0.0, 6.5, math.nan, 7.0])
    k = np.array([2.0, 6.0, -1.0, 1.0, 3.0, 0.0, 2.5, 1.0, math.nan])
    for name in ("comb", "perm"):
        ours, theirs = getattr(so, name)(nm.asarray(n), nm.asarray(k)), getattr(sp, name)(n, k)
        np.testing.assert_allclose(np.asarray(ours), theirs, rtol=1e-14)
        assert getattr(so, name)(nm.asarray(n, dtype="f4"), 2).dtype == nm.float32
        assert isinstance(getattr(so, name)(5, 2), nm.float64)


def test_signs_of_gamma():
    x = np.array([-0.5, -1.5, -2.5, -3.0, -1e6 - 0.5, -1e17, 0.0, -0.0, 2.0, math.inf, -math.inf, math.nan])
    np.testing.assert_array_equal(np.asarray(so.gammasgn(nm.asarray(x))), sp.gammasgn(x))


def test_nctdtr_where_sums_cancel():
    # mpmath's.
    for df, nc, t, value in [(5.0, 1.0, -0.5, 0.07230224347690406),
                             (5.0, 1.0, -3.0, 0.0014335969988769964),
                             (30.0, 2.0, -2.0, 5.608072265085029e-05),
                             (4.0, 0.01, -8.0, 0.0006482694727055081)]:
        assert float(so.nctdtr(df, nc, t)) == pytest.approx(value, rel=1e-13, abs=0)
