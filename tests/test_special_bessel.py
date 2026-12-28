"""Bessel and related functions, and the complex gamma, error and exponential integrals, against SciPy.

Where SciPy is inexact or wrong the values are those of mpmath, and the note says which.
"""

import math
import warnings

import numers as nm
import numpy as np
import pytest
import scipy.special as sp
from sciers import special as so

RADII = [1e-300, 1e-8, 1e-3, 0.3, 0.9, 1.5, 2.5, 5, 8, 12, 17, 22, 30, 50, 90, 200, 600]
ANGLES = [0, 1e-12, 0.1, 0.7, 1.3, math.pi / 2 - 1e-9, math.pi / 2, 2.2, 2.9, math.pi - 1e-10, math.pi]
# The complex plane, near both axes and on both sides of the cut.
Z = np.array([complex(-r, 0.0 * s) if a == math.pi else complex(0.0 if a == math.pi / 2 else r * math.cos(a),
                                                                s * r * math.sin(a))
              for r in RADII for a in ANGLES for s in (1, -1)])
X = np.concatenate([[0.0], RADII, np.negative(RADII), np.linspace(-40, 40, 321)])
ORDERS = [0, 0.3, 0.5, 1, 2.5, 3, 10, 30.7, -0.5, -1, -2.5, -10]
BIG_ORDERS = [100, 300]


def close(ours, theirs, rtol=1e-12, atol=1e-280):
    """Equal to ``rtol`` in the sense of complex numbers, and not finite in the same places."""
    ours = np.asarray(ours.tolist() if hasattr(ours, "tolist") else ours)
    theirs = np.asarray(theirs.tolist() if hasattr(theirs, "tolist") else theirs)
    assert ours.shape == theirs.shape
    finite = np.isfinite(theirs)
    np.testing.assert_array_equal(np.isfinite(ours), finite)
    with np.errstate(invalid="ignore"):
        bad = finite & (np.abs(ours - theirs) > rtol * np.abs(theirs) + atol)
    assert not bad.any(), (np.argwhere(bad)[:5].tolist(), ours[bad][:5], theirs[bad][:5])


def both(name, *args, rtol=1e-12):
    ours = getattr(so, name)(*[nm.asarray(a) for a in args])
    theirs = getattr(sp, name)(*args)
    if isinstance(theirs, tuple):
        for a, b in zip(ours, theirs, strict=True):
            close(a, b, rtol)
    else:
        close(ours, theirs, rtol)


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


@pytest.mark.parametrize("name", ["jv", "yv", "iv", "kv", "jve", "yve", "ive", "kve", "hankel1", "hankel1e",
                                  "hankel2", "hankel2e"])
def test_bessel(name):
    both(name, np.repeat(np.array(ORDERS, float), Z.size), np.tile(Z, len(ORDERS)), rtol=2e-12)


@pytest.mark.parametrize("name", ["jv", "yv", "iv", "kv"])
def test_bessel_of_large_order(name):
    both(name, np.repeat(np.array(BIG_ORDERS, float), Z.size), np.tile(Z, len(BIG_ORDERS)), rtol=2e-12)


def test_scaled_of_large_order():
    # SciPy's scaled functions of orders above 86 lose everything far from the origin; these are mpmath's.
    z = -776.7665321196724 + 191.39946337118593j
    close(so.yve(100, z), -0.0002470514493212581 - 0.003146262773618769j)
    z = -200 - 2.0000026147743403e-08j
    close(so.hankel1e(100, z), -0.03867199454773634 - 0.053635985242428526j)
    close(so.kve(100, 600j), so.kv(100, 600j) * complex(math.cos(600), math.sin(600)))
    for v in BIG_ORDERS:
        a, plain = so.jve(v, nm.asarray(Z)), so.jv(v, nm.asarray(Z))
        a, plain = np.array(a.tolist()), np.array(plain.tolist())
        finite = np.isfinite(plain)
        close(a[finite], plain[finite] * np.exp(-np.abs(Z.imag[finite])))


@pytest.mark.parametrize("name", ["airy", "airye"])
def test_airy(name):
    both(name, Z)
    # SciPy takes real arguments by another algorithm, which differs most near the zeros.
    both(name, X, rtol=3e-12)


@pytest.mark.parametrize("name", ["spherical_jn", "spherical_yn", "spherical_in", "spherical_kn"])
@pytest.mark.parametrize("derivative", [False, True])
def test_spherical(name, derivative):
    n = np.array([0, 1, 2, 3, 7, 20, 60])
    for z in (Z[np.abs(Z) > 1e-50], X[(np.abs(X) > 1e-50) | (X == 0)]):
        orders, points = np.repeat(n, z.size), np.tile(z, n.size)
        ours = getattr(so, name)(nm.asarray(orders), nm.asarray(points), derivative)
        close(ours, getattr(sp, name)(orders, points, derivative), rtol=4e-12)
    # SciPy gives 0 for the functions i_n of tiny arguments.
    close(so.spherical_in(2, 1e-100), 1e-200 / 15)
    assert so.spherical_in(0, 1e-300) == 1


@pytest.mark.parametrize("name", ["gamma", "loggamma", "rgamma", "digamma", "psi", "spence", "erf", "erfc", "erfcx",
                                  "erfi", "dawsn", "ndtr", "wofz", "exp1", "expi"])
def test_complex(name):
    grid = [complex(x, y) for x in np.linspace(-20, 20, 81) for y in (0.0, -0.0, 1e-8, 0.3, -3, 9, -26)]
    z = np.concatenate([Z, grid])
    if name == "gamma":
        # SciPy's overflow on the real axis has a zero imaginary part.
        z = z[z.real < 170]
    if name == "expi":
        z = z[np.abs(z) < 700]
    both(name, z)


@pytest.mark.parametrize("name", ["sici", "shichi"])
def test_two_integrals(name):
    both(name, Z[np.abs(Z) < 700])
    if name == "shichi":
        both(name, X)


def test_log_ndtr():
    # Where the result is near 0 both cancel, to about 1e-7 of it.
    both("log_ndtr", Z, rtol=1e-6)
    both("log_ndtr", X)


def test_voigt_profile():
    x = np.array([-40.0, -1, 0, 1e-8, 0.3, 1, 5, 40, 1e10])
    width = np.array([0, 1e-300, 1e-8, 0.1, 1, 30, 1e10])
    a, b, c = (g.ravel() for g in np.meshgrid(x, width, width))
    both("voigt_profile", a, b, c)


def test_fresnel():
    both("fresnel", X)
    z = Z[np.abs(Z) < 1.6]
    both("fresnel", z)
    # SciPy's complex Fresnel integrals are wrong away from the origin: at real z they are not its real ones.
    close(so.fresnel(4 + 0j), sp.fresnel(4.0))
    s, c = so.fresnel(nm.asarray(Z[np.abs(Z) < 20]))
    s1, c1 = so.fresnel(nm.asarray(-Z[np.abs(Z) < 20]))
    close(s1, -np.array(s.tolist()))
    close(c1, -np.array(c.tolist()))


@pytest.mark.parametrize("name", ["modfresnelp", "modfresnelm"])
def test_modfresnel(name):
    x = np.concatenate([[0.0], np.linspace(1e-3, 20, 101)])
    both(name, x, rtol=1e-11)
    # For negative x SciPy's integral has a wrong imaginary part; this is mpmath's.
    f, _ = getattr(so, name)(-1.8)
    sign = 1 if name == "modfresnelp" else -1
    close(f, 1.2620224997800265 + sign * 1.5201377384362842j)


@pytest.mark.parametrize("name, v", [(n, v) for n in ("struve", "modstruve")
                                     for v in (-3.5, -2, -1, -0.5, 0, 0.5, 1, 1.7, 3, 15.3, 40)])
def test_struve(name, v):
    x = np.array([0, 1e-8, 0.3, 1, 5, 12, 19, 30, 70, 150, 600, -3, -20, np.nan])
    both(name, np.full(x.size, float(v)), x)


def test_besselpoly():
    a, lmb, nu = (g.ravel() for g in np.meshgrid([-3, -0.5, 0, 0.3, 1, 4], [-0.5, 0, 1, 2.5], [-3, -0.5, 0, 1, 2.5]))
    both("besselpoly", a, lmb, nu, rtol=1e-11)


@pytest.mark.parametrize("name, rtol", [("itj0y0", 1e-5), ("it2j0y0", 1e-5), ("iti0k0", 1e-6), ("itstruve0", 1e-6),
                                        ("it2struve0", 1e-6), ("itmodstruve0", 1e-6), ("itairy", 1e-4)])
def test_integrals(name, rtol):
    # SciPy's integrals are this inexact, and worse beyond these limits.
    x = np.linspace(0.05, {"itairy": 3, "itstruve0": 5}.get(name, 18), 97)
    both(name, x, rtol=rtol)
    both(name, -x[x < 5], rtol=rtol)


def test_it2i0k0():
    x = np.linspace(0.05, 12, 97)
    both("it2i0k0", x, rtol=1e-5)


def test_integrals_where_scipy_is_wrong():
    # mpmath's.
    close(so.itairy(8.7)[0], 0.3333333313263712, 1e-13)
    close(so.itstruve0(40.0), 3.1484176274471856, 1e-13)
    close(so.it2i0k0(40.0)[0], 387326525512364.5, 1e-13)
    assert so.it2i0k0(600.0)[1] == pytest.approx(2.2540891120301469e-265, rel=1e-12, abs=0)


@pytest.mark.parametrize("x, values", [
    (2.5, [1.46798094456826, -0.024802926097310104, 0.6450916398256809, 0.051582293265462945, 4.148130325613177,
           1.5163738485223075, 0.9528591094304133, 0.016908714771081107, 1.4034274084126852, 0.29714401979971194]),
    (6.0, [0.7062212235503532, -0.12595061285798928, 1.7252503881049717, 0.013109094911263091, 76.0464197021886,
           1.5696345532693743, 14.872102450301313, 0.00016996642667271107, 1.8314833477725305, 0.11833664178101617]),
    (30.0, [0.8842490888254749, 0.08822971194803665, 3.289016676983789, -0.0030602912082254062, 795538858184.7236,
            1.5707963267948757, 27486628817.36698, 6.780268362546424e-16, 3.0625892611016425, 0.018152554625687087])])
def test_integrals_next_to_mpmath(x, values):
    ours = [*so.itj0y0(x), *so.it2j0y0(x), *so.iti0k0(x), *so.it2i0k0(x), so.itstruve0(x), so.it2struve0(x)]
    np.testing.assert_allclose([float(v) for v in ours], values, rtol=4e-15, atol=2e-17)


def test_kelvin():
    x = np.concatenate([np.linspace(1e-3, 5, 51), [20.0, 40.0]])
    for name in ["ber", "bei", "ker", "kei", "berp", "beip", "kerp", "keip"]:
        both(name, x, rtol=1e-8)
    both("kelvin", -x, rtol=1e-8)
    # mpmath's: SciPy is exact to about 1e-9 only near 10, and keip of small x not at all.
    close(so.ber(10.0), 138.84046594163266, 1e-14)
    close(so.keip(1e-8), 9.51830612980539e-08, 1e-7)


def test_whole_orders():
    n = np.repeat([-3, -2, -1, 0, 1, 2, 3, 10, 50], 7)
    x = np.tile([1e-8, 0.5, 2.0, 10.0, 100.0, 1e4, -1.0], 9)
    both("yn", n, x)
    both("kn", n, x)
    both("jn", n.astype(float), x)
    with pytest.warns(RuntimeWarning, match="truncated"):
        assert so.yn(1.5, 2.0) == so.yv(1, 2.0)


@pytest.mark.parametrize("name", ["jvp", "yvp", "ivp", "kvp", "h1vp", "h2vp"])
def test_derivatives(name):
    x = np.array([0.3, 1, 2.5, 7, 30, -1, -4.5])
    for v in (0, 1, 2.5, -3):
        for n in (0, 1, 2, 5):
            for a in (x, x + 0.7j):
                close(getattr(so, name)(v, nm.asarray(a), n), getattr(sp, name)(v, a, n))


def test_riccati():
    for n in (0, 1, 2, 10):
        # SciPy gives 0 for some of the functions of x below about 0.01.
        for x in (0.0, 0.1, 0.5, 2.0, 50.0, -1.0):
            close(so.riccati_jn(n, x)[0], sp.riccati_jn(n, x)[0])
            close(so.riccati_jn(n, x)[1], sp.riccati_jn(n, x)[1])
            if x > 0:
                close(so.riccati_yn(n, x)[0], sp.riccati_yn(n, x)[0])
                close(so.riccati_yn(n, x)[1], sp.riccati_yn(n, x)[1], rtol=1e-12)
    value, slope = so.riccati_yn(2, 0.0)
    assert value.tolist() == [-1, -math.inf, -math.inf] and slope.tolist() == [0, math.inf, math.inf]


def test_lmbda():
    for v in (0, 0.3, 1, 2, 2.5, 7, 10.5, 40):
        for x in (1e-8, 0.5, 2.0, 10.0, 50.0):
            for a, b in zip(so.lmbda(v, x), sp.lmbda(v, x), strict=True):
                close(a, b, rtol=1e-11)
        # SciPy's is wrong at 0 for whole v and has the slope of negative x with a wrong sign otherwise.
        value, slope = so.lmbda(v, 0.0)
        assert set(value.tolist()) == {1.0} and set(slope.tolist()) == {0.0}
        for a, b in zip(so.lmbda(v, -2.0), so.lmbda(v, 2.0), strict=True):
            close(a, b if a[0] == b[0] else -np.array(b.tolist()))


def test_bessel_zeros():
    for n in (0, 1, 2, 5, 25, -3):
        for a, b in zip(so.jnyn_zeros(n, 30), sp.jnyn_zeros(n, 30), strict=True):
            close(a, b)
    for name in ("jn_zeros", "jnp_zeros", "yn_zeros", "ynp_zeros"):
        close(getattr(so, name)(4, 7), getattr(sp, name)(4, 7))
    ours, theirs = so.jnjnp_zeros(300), sp.jnjnp_zeros(300)
    for a, b in zip(ours, theirs, strict=True):
        close(a, b)


@pytest.mark.parametrize("name", ["y0_zeros", "y1_zeros", "y1p_zeros"])
@pytest.mark.parametrize("complex_", [False, True])
def test_y_zeros(name, complex_):
    for a, b in zip(getattr(so, name)(30, complex_), getattr(sp, name)(30, complex_), strict=True):
        close(a, b, rtol=1e-8)


@pytest.mark.parametrize("name", ["ai_zeros", "bi_zeros", "kelvin_zeros", "erf_zeros", "fresnel_zeros",
                                  "fresnelc_zeros", "fresnels_zeros", "ber_zeros", "bei_zeros", "ker_zeros",
                                  "kei_zeros", "berp_zeros", "beip_zeros", "kerp_zeros", "keip_zeros"])
def test_zeros(name):
    for nt in (1, 3, 20):
        ours, theirs = getattr(so, name)(nt), getattr(sp, name)(nt)
        if not isinstance(theirs, tuple):
            ours, theirs = [ours], [theirs]
        for a, b in zip(ours, theirs, strict=True):
            close(a, b, rtol=2e-10)


def test_dtypes():
    f32, c64 = nm.float32, nm.complex64
    assert so.jv(f32(1), f32(2)).dtype == f32 and so.hankel1(f32(1), f32(2)).dtype == c64
    assert so.airy(c64(1j))[0].dtype == c64 and so.wofz(f32(1)).dtype == c64
    assert so.gamma(nm.asarray([1j])).dtype == nm.complex128
    assert so.jn is so.jv


def test_errors():
    for name in ("jv", "hankel1", "airy", "kv"):
        args = [1j, 1.0] if name != "airy" else []
        if args:
            with pytest.raises(TypeError, match="real order"):
                getattr(so, name)(*args)
    for f in (so.kelvin, so.ber, so.itj0y0, so.modfresnelp):
        with pytest.raises(TypeError, match="complex"):
            f(1j)
    with pytest.raises(TypeError, match="complex"):
        so.yn(1, 1j)
    for f in (so.ai_zeros, so.ber_zeros, so.erf_zeros, so.y0_zeros):
        for nt in (0, -1, 1.5):
            with pytest.raises(ValueError):
                f(nt)
    with pytest.raises(ValueError):
        so.jnjnp_zeros(1201)
    with pytest.raises(ValueError):
        so.jvp(1, 1.0, -1)
    with pytest.raises(ValueError):
        so.lmbda(-1, 1.0)
    out = nm.empty(2, dtype=nm.complex128)
    assert so.jv(1, [1j, 2j], out=out) is out


@pytest.mark.parametrize("name", ["ai_zeros", "erf_zeros", "fresnel_zeros", "kelvin_zeros", "y0_zeros"])
def test_more_zeros_than_memory_holds(name):
    with pytest.raises(MemoryError):
        getattr(so, name)(10**13)
