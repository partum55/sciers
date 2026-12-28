"""Hypergeometric functions, orthogonal polynomials and the functions built on them, against SciPy.

Where SciPy is inexact or wrong the values are those of mpmath, and the note says which.
"""

import math

import numers as nm
import numpy as np
import pytest
import scipy.special as sp
from sciers import special as so


def close(ours, theirs, rtol=1e-11, atol=1e-13):
    ours = np.asarray(ours.tolist() if hasattr(ours, "tolist") else ours)
    theirs = np.asarray(theirs.tolist() if hasattr(theirs, "tolist") else theirs)
    np.testing.assert_allclose(ours, theirs, rtol=rtol, atol=atol, equal_nan=True)


def both(name, *args, **tol):
    close(getattr(so, name)(*[nm.asarray(a) for a in args]), getattr(sp, name)(*args), **tol)


rng = np.random.default_rng(0)
A, B, C = rng.uniform(-4, 6, (3, 200))
X = rng.uniform(-8, 8, 200)
Z = rng.uniform(-3, 3, 200) + 1j * rng.uniform(-3, 3, 200)


def test_confluent():
    for x in (X, Z, np.abs(X)):
        both("hyp0f1", np.abs(A) + 0.1, x)
    for x in (X, np.abs(X)):
        both("hyp1f1", A, np.abs(B) + 0.1, x, rtol=1e-10)
    both("hyperu", np.abs(A) + 1, B, np.abs(X) + 0.1, rtol=2e-7)  # SciPy is within 1.3e-7 here
    # Against mpmath.
    close(so.hyperu(1.4037715471578398, -2.6106832087980245, 7.302160193797079), 0.031003735616981595, rtol=1e-12)
    # Against mpmath: SciPy loses digits of these.
    close(so.hyp1f1(2.5, 1.5, 3 + 40j), -439.2807044353476 - 312.32358131760276j, rtol=1e-12)
    close(so.hyperu(-17.00830195939053, -8.64562682896257, 0.5636562126694515), 1598350258.2100823, rtol=1e-11)


def test_gauss():
    both("hyp2f1", A, B, C, np.minimum(X / 8, 0.95), rtol=1e-9)
    both("hyp2f1", A, B, C, -np.abs(X) * 10, rtol=1e-8)
    both("hyp2f1", A, B, C, Z, rtol=1e-8)
    # The degenerate cases: whole differences of the parameters, and the points e^{+-i pi / 3}.
    for args in [(1, 1, 2, -20.0), (0.5, 1.5, 4.0, 0.999), (2, 3, 5, 0.5 + 0.866j), (1, 2, 3, 5 + 0j),
                 (1, 2, 3, complex(5, -0.0)), (0.5, 1.2, 3.0, 1.2 + 0j)]:
        both("hyp2f1", *args, rtol=1e-10)
    assert so.hyp2f1(1, 2, 2.5, 1.5) == np.inf
    assert so.hyp2f1(1, 2, -3, 0.5) == np.inf
    close(so.hyp2f1(-3, 2, -4, 3.0), sp.hyp2f1(-3, 2, -4, 3.0))


def test_wright():
    a, b = np.abs(A), np.abs(B)
    both("wright_bessel", a, b, np.abs(X), rtol=1e-10)
    both("log_wright_bessel", a, b, np.abs(X) * 100, rtol=1e-9)
    both("wrightomega", X * 10)
    both("wrightomega", Z * 3)
    for y in (np.pi, -np.pi):
        both("wrightomega", complex(-1, y), atol=1e-7)
        both("wrightomega", complex(-5, y))


ROOTS = ["p_roots", "t_roots", "u_roots", "c_roots", "s_roots", "l_roots", "h_roots", "he_roots", "ps_roots",
         "ts_roots", "us_roots"]
CLASSES = [("legendre", ()), ("chebyt", ()), ("chebyu", ()), ("chebyc", ()), ("chebys", ()), ("laguerre", ()),
           ("hermite", ()), ("hermitenorm", ()), ("sh_legendre", ()), ("sh_chebyt", ()), ("sh_chebyu", ()),
           ("jacobi", (0.5, 1.5)), ("genlaguerre", (1.5,)), ("gegenbauer", (1.5,)), ("sh_jacobi", (4, 3))]


@pytest.mark.parametrize("name", ROOTS)
def test_roots_names(name):
    for ours, theirs in zip(getattr(so, name)(7), getattr(sp, name)(7)):
        close(ours, theirs)


@pytest.mark.parametrize("name,args", CLASSES)
def test_classes(name, args):
    x = np.linspace(-0.9, 0.9, 7)
    for n in (0, 1, 5):
        for monic in (False, True):
            ours, theirs = (getattr(m, name)(n, *args, monic=monic) for m in (so, sp))
            close(ours.coeffs, theirs.coeffs, rtol=1e-10, atol=1e-10)
            close(ours(nm.asarray(x)), theirs(x), rtol=1e-10, atol=1e-10)
            close(ours.weights, theirs.weights, rtol=1e-10, atol=1e-10)
            close(ours.normcoef, theirs.normcoef)
    with pytest.raises(ValueError):
        getattr(so, name)(-1, *args)
    with pytest.raises(MemoryError):
        getattr(so, name)(10**15, *args)


def test_fractional_degrees():
    n = rng.uniform(-3, 8, 200)
    x = rng.uniform(-0.9, 3, 200)
    for name in ["eval_legendre", "eval_chebyt", "eval_chebyu", "eval_chebyc", "eval_chebys", "eval_sh_legendre",
                 "eval_sh_chebyt", "eval_sh_chebyu", "eval_laguerre"]:
        both(name, n, x, rtol=1e-9)
        both(name, n, Z, rtol=1e-9)
        both(name, np.round(np.abs(n)), Z, rtol=1e-9)
    both("eval_genlaguerre", n, 1.5, x, rtol=1e-9)
    both("eval_gegenbauer", n, 1.5, x, rtol=1e-9)
    both("eval_jacobi", n, 0.5, 1.5, x, rtol=1e-9)
    both("eval_jacobi", n, 0.5, 1.5, Z, rtol=1e-9)
    both("eval_sh_jacobi", np.abs(n), 4.0, 3.0, np.abs(x), rtol=2e-7)  # ours is that of mpmath
    close(so.assoc_laguerre(nm.asarray(x), 3, 0.5), sp.assoc_laguerre(x, 3, 0.5))


def test_large_quadrature_takes_little_memory():
    x, _w = so.roots_legendre(3000)
    close(x, sp.roots_legendre(3000)[0])
    with pytest.raises(MemoryError):
        so.roots_legendre(10**15)


def same(name, *args, rtol=1e-10, **options):
    """Every array of the result, and its shape and dtype."""
    ours = getattr(so, name)(*args, **options)
    theirs = getattr(sp, name)(*args, **options)
    if not isinstance(theirs, tuple):
        ours, theirs = (ours,), (theirs,)
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        a, b = np.asarray(a), np.asarray(b)
        assert (a.shape, a.dtype) == (b.shape, b.dtype)
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-10, equal_nan=True)


INSIDE = np.array([-1, -0.9999, -0.5, 0, 0.3, 0.99999, 1.0])
PLANE = np.concatenate([Z[:8], [1j, -1j, 0j, 1.5 + 0j]])
THETA = np.array([0.0, 0.3, 2.0, np.pi, -1.2, 4.5])


@pytest.mark.parametrize("diff_n", [0, 1, 2])
def test_legendre_polynomials(diff_n):
    theta = nm.asarray(THETA)
    for theirs_q in (INSIDE, PLANE):
        q = nm.asarray(theirs_q)
        for n in (0, 1, 2, 7):
            # SciPy's `legendre_p` takes no complex numbers; its `legendre_p_all` does.
            ours, theirs = so.legendre_p(n, q, diff_n=diff_n), sp.legendre_p_all(n, theirs_q, diff_n=diff_n)[:, n]
            close(ours, theirs, rtol=1e-10, atol=1e-10)
        close(so.legendre_p_all(5, q, diff_n=diff_n), sp.legendre_p_all(5, theirs_q, diff_n=diff_n), 1e-10, 1e-10)
        for branch_cut in (2, 3):
            # The real numbers of the cut's own interval; outside it both give NaN, for other derivatives.
            part = theirs_q if theirs_q.dtype.kind == "c" or branch_cut == 2 else np.array([-3.0, -1.0, 1.0, 1.5])
            for norm in (False, True):
                close(so.assoc_legendre_p_all(4, 3, nm.asarray(part), branch_cut=branch_cut, norm=norm, diff_n=diff_n),
                      sp.assoc_legendre_p_all(4, 3, part, branch_cut=branch_cut, norm=norm,
                                              diff_n=diff_n), 1e-10, 1e-10)
    close(so.sph_legendre_p_all(4, 3, theta, diff_n=diff_n), sp.sph_legendre_p_all(4, 3, THETA, diff_n=diff_n),
          1e-10, 1e-10)
    for name, args in [("sph_harm_y", (3, -2)), ("sph_harm_y_all", (4, 3))]:
        ours = getattr(so, name)(*args, theta, 0.7, diff_n=diff_n)
        theirs = getattr(sp, name)(*args, THETA, 0.7, diff_n=diff_n)
        for a, b in zip(*[(r,) if diff_n == 0 else r for r in (ours, theirs)]):
            close(a, b, 1e-10, 1e-10)
            assert a.shape == b.shape


def test_second_kind():
    # Not below -1, where SciPy recurs forwards and loses digits, and not on the unit circle, where its `lqmn` of
    # complex numbers is infinite.
    plane = np.array([v for v in PLANE[:-1] if abs(abs(v) - 1) > 1e-9])
    for q in (np.array([-0.5, 0.3, 0.99999, 1.00005, 1.05, 1.5, 10.0]), plane, np.array(0.5), np.array(2j)):
        for n in (0, 1, 5, 10):
            for a, b in zip(so.lqn(n, nm.asarray(q)), sp.lqn(n, q)):
                close(a, b, rtol=1e-8, atol=1e-10)
            for m in (0, 2, 4):
                for a, b in zip(so.lqmn(m, n, nm.asarray(q)), sp.lqmn(m, n, q)):
                    assert a.shape == b.shape
                    close(a, b, rtol=1e-8, atol=1e-10)


def test_second_kind_below_minus_one():
    # `Q_n(-x) = (-1)^(n+1) Q_n(x)`.
    q, d = so.lqn(10, 3.0)
    mirrored = so.lqn(10, -3.0)
    sign = (-1.0) ** np.arange(11)
    close(mirrored[0], -sign * np.asarray(q), rtol=1e-13, atol=0)
    close(mirrored[1], sign * np.asarray(d), rtol=1e-13, atol=0)


def test_ferrers():
    x = np.array([-0.99, -0.5, 0, 0.3, 0.9, 0.9999, 1.0, 1.5])
    for m in range(-4, 5):
        for v in (0, 1, 5, 0.5, -0.3, -2.7, 3.3, 12.25, 30.5):
            close(so.lpmv(m, v, nm.asarray(x)), sp.lpmv(m, v, x), rtol=1e-8, atol=1e-10)


def test_legendre_errors():
    with pytest.raises(ValueError, match="diff_n"):
        so.legendre_p(2, 0.5, diff_n=3)
    with pytest.raises(ValueError):
        so.lqn(-1, 0.5)
    for call in (lambda: so.legendre_p_all(10**15, 0.5), lambda: so.lqmn(10**9, 10**9, 0.5),
                 lambda: so.sph_harm_y_all(10**9, 10**9, 0.5, 0.5)):
        with pytest.raises((MemoryError, ValueError)):
            call()
    assert np.isnan(so.legendre_p(10**12, 0.5))
    assert np.isnan(so.lpmv(1, 1e12, 0.5))


def test_parabolic_cylinder():
    v, x = rng.uniform(-10, 10, 200), rng.uniform(-5, 5, 200)
    for name in ("pbdv", "pbvv"):
        for q in (x, np.round(x)):
            for ours, theirs in zip(getattr(so, name)(nm.asarray(np.round(v)), nm.asarray(q)),
                                    getattr(sp, name)(np.round(v), q)):
                close(ours, theirs, rtol=1e-7, atol=1e-12)
    # Against mpmath: SciPy loses digits or has no value here.
    close(so.pbdv(2.5, -6.0)[0], -52.762671012174404, rtol=1e-11)
    a = rng.uniform(-3, 3, 200)
    for ours, theirs in zip(so.pbwa(nm.asarray(a), nm.asarray(x)), sp.pbwa(a, x)):
        close(ours, theirs, rtol=1e-9)
    assert np.isnan(so.pbwa(6.0, 1.0)[0])


@pytest.mark.parametrize("v", [3.5, -3.5, 0.5, -0.5, 0, 1, -3, 2, 4.25])
def test_parabolic_sequences(v):
    for name in ("pbdv_seq", "pbvv_seq"):
        ours, theirs = getattr(so, name)(v, 1.3), getattr(sp, name)(v, 1.3)
        close(ours[0], theirs[0], rtol=1e-10)
        # SciPy leaves the last derivative 0 for some negative `v`.
        close(ours[1][:1], theirs[1][:1], rtol=1e-10)


def test_parabolic_complex_sequences():
    for z in (1.3 + 0j, -0.7 + 2j, 2 + 1j, 0.05 + 3j, 6 + 2j):
        # SciPy's values of a positive `n` are wrong for complex `z`: `D_0(2 + 1j)` comes out real.
        for n in (0, 1, 2, 5, -1) if z.imag == 0 else ():
            ours, theirs = so.pbdn_seq(n, z), sp.pbdn_seq(n, z)
            close(ours[0], theirs[0], rtol=1e-9)
            close(ours[1], theirs[1], rtol=1e-9)
        d, slopes = (np.asarray(a) for a in so.pbdn_seq(6, z))
        close(d[0], np.exp(-z * z / 4), rtol=1e-13, atol=0)
        for k in range(1, 6):
            close(d[k + 1], z * d[k] - k * d[k - 1], rtol=1e-11, atol=0)
            close(slopes[k], k * d[k - 1] - z / 2 * d[k], rtol=1e-11, atol=0)
        # SciPy's values of a negative `n` are wrong for complex `z`: against `D_-1` of erfc and the recurrence.
        d = np.asarray(so.pbdn_seq(-6, z)[0])
        assert len(d) == 7
        close(d[1], np.sqrt(np.pi / 2) * np.exp(z * z / 4) * sp.erfc(z / np.sqrt(2)), rtol=1e-11, atol=0)
        for k in range(1, 6):
            close(z * d[k] + k * d[k + 1], d[k - 1], rtol=1e-11, atol=0)
    with pytest.raises(ValueError):
        so.pbdn_seq(1.5, 1j)
    for call in (lambda: so.pbdn_seq(10**15, 1j), lambda: so.pbdv_seq(1e15, 1.0)):
        with pytest.raises((MemoryError, ValueError)):
            call()


def test_mathieu():
    m = rng.integers(0, 12, 100).astype(float)
    x = rng.uniform(-200, 400, 100)
    for q in (rng.uniform(0, 5, 100), rng.uniform(-10, 0, 100)):
        for name in ("mathieu_a", "mathieu_b"):
            close(getattr(so, name)(nm.asarray(m), nm.asarray(q)), getattr(sp, name)(m, q), rtol=1e-8, atol=1e-10)
        for name in ("mathieu_cem", "mathieu_sem"):
            ours = getattr(so, name)(nm.asarray(m), nm.asarray(q), nm.asarray(x))
            for a, b in zip(ours, getattr(sp, name)(m, q, x)):
                close(a, b, rtol=1e-7, atol=1e-8)
    q, x = rng.uniform(0.01, 5, 100), rng.uniform(0, 1.5, 100)
    for name in ("mathieu_modcem1", "mathieu_modcem2", "mathieu_modsem1", "mathieu_modsem2"):
        order = np.maximum(m % 8, 1)
        ours = getattr(so, name)(nm.asarray(order), nm.asarray(q), nm.asarray(x))
        for a, b in zip(ours, getattr(sp, name)(order, q, x)):
            close(a, b, rtol=1e-6, atol=1e-8)
    # SciPy gives `a_4` here for `a_6`.
    close(so.mathieu_a(6, 25.313740062177104), 49.27917882312198, rtol=1e-12)


@pytest.mark.parametrize("q", [0, 0.5, 1, 5, 30, 200])
def test_mathieu_coefficients(q):
    for m in (0, 1, 2, 3, 7, 8):
        close(so.mathieu_even_coef(m, q), sp.mathieu_even_coef(m, q), rtol=1e-7, atol=1e-9)
        if m:
            close(so.mathieu_odd_coef(m, q), sp.mathieu_odd_coef(m, q), rtol=1e-7, atol=1e-9)
    with pytest.raises(ValueError):
        so.mathieu_even_coef(1, -1.0)
    with pytest.raises(ValueError):
        so.mathieu_odd_coef(0, 1.0)


@pytest.mark.parametrize("side", ["pro", "obl"])
def test_spheroidal(side):
    m = rng.integers(0, 5, 60).astype(float)
    n = m + rng.integers(0, 6, 60)
    c = rng.uniform(0.1, 5, 60)
    x = rng.uniform(1.05, 4, 60) if side == "pro" else rng.uniform(0, 4, 60)

    def both(name, *args, rtol=1e-8):
        ours = getattr(so, f"{side}_{name}")(*(nm.asarray(a) for a in args))
        theirs = getattr(sp, f"{side}_{name}")(*args)
        for a, b in zip(*((v,) if not isinstance(v, tuple) else v for v in (ours, theirs))):
            close(a, b, rtol=rtol, atol=1e-10)

    both("cv", m, n, c)
    cv = getattr(sp, f"{side}_cv")(m, n, c)
    both("ang1", m, n, c, x / 4.5)
    both("ang1_cv", m, n, c, cv, x / 4.5)
    both("rad1", m, n, c, x, rtol=1e-6)
    both("rad1_cv", m, n, c, cv, x, rtol=1e-6)
    for args in ((0, 5, 2.0), (2, 9, 5.0), (3, 3, 1.0)):
        close(getattr(so, f"{side}_cv_seq")(*args), getattr(sp, f"{side}_cv_seq")(*args), rtol=1e-10)
    # SciPy's second kind is often wrong, so against the Wronskian `1 / (c (x^2 -+ 1))`.
    first = [np.asarray(a) for a in getattr(so, f"{side}_rad1")(*(nm.asarray(a) for a in (m, n, c, x)))]
    second = [np.asarray(a) for a in getattr(so, f"{side}_rad2")(*(nm.asarray(a) for a in (m, n, c, x)))]
    weight = c * (x * x - (1 if side == "pro" else -1))
    close((first[0] * second[1] - first[1] * second[0]) * weight, np.ones(60), rtol=1e-8, atol=0)
    values = getattr(so, f"{side}_rad2_cv")(*(nm.asarray(a) for a in (m, n, c, cv, x)))
    close(values[0], second[0], rtol=1e-8)
    with pytest.raises(ValueError):
        getattr(so, f"{side}_cv_seq")(0, 200, 1.0)


def test_ellipsoidal():
    for n in range(5):
        for p in range(1, 2 * n + 2):
            close(so.ellip_harm(5, 8, n, p, 2.5, 1, -1), sp.ellip_harm(5, 8, n, p, 2.5, 1, -1), rtol=1e-10)
            close(so.ellip_harm_2(5, 8, n, p, 3.5), sp.ellip_harm_2(5, 8, n, p, 3.5), rtol=1e-9, atol=0)
            close(so.ellip_normal(5, 8, n, p), sp.ellip_normal(5, 8, n, p), rtol=1e-8, atol=0)
    close(so.ellip_harm(5, 8, 2, 1, nm.asarray([1.0, 2.5])), sp.ellip_harm(5, 8, 2, 1, [1.0, 2.5]), rtol=1e-10)
    assert np.isnan(so.ellip_harm(5, 8, 2, 9, 2.5))
    assert np.isnan(so.ellip_harm(8, 5, 3, 2, 2.5))


def test_found_by_scipys_tests():
    assert so.hyp1f1(-2, -2, 1) == 2.5 and so.hyp1f1(-1, 1, 1) == 0
    assert np.isinf(so.hyp1f1(-2, -2, 1 + 1j)) and np.isinf(sp.hyp1f1(-2, -2, 1 + 1j))
    assert so.hyp2f1(0.5, 0.2, -10, 0) == 1 and np.isnan(so.hyp2f1(np.inf, 1, 3, 4))
    close(so.hyp0f1([0.5, 1.5, 2.5], [0, 1, 0.5]), sp.hyp0f1([0.5, 1.5, 2.5], [0, 1, 0.5]))
    # Cancellation: polynomials of high degree, and sums at 1 whose gamma functions overflow.
    for args in ((10, -900, 10.5, 0.99), (10, -900, -10.5, 0.99), (-100, 120, 0.5, 0.5),
                 (-200, 300, 1.5, 0.8)):
        close(so.hyp2f1(*args), sp.hyp2f1(*args), rtol=1e-9, atol=0)
    close(so.hyp2f1(-101.2, -400.4, -172.1, 1.0), 2.2253618341394838e37, rtol=1e-11, atol=0)
    close(so.hyp2f1(290.2, 321.5, 700.1, 1.0), 1.3396562400934e117, rtol=1e-11, atol=0)
    close(so.hyp2f1(-102.1, -20.3, -80.8, -2.0), 1.6856616151203115e35, rtol=1e-9, atol=0)
    close(so.hyp1f1(-300, 0.5, 100.0), sp.hyp1f1(-300, 0.5, 100.0), rtol=1e-9, atol=0)


@pytest.mark.parametrize("degree", [1e10, 1e300, np.inf])
def test_eval_of_a_huge_degree_ends(degree):
    for value in (so.eval_legendre(degree, 0.5), so.eval_jacobi(degree, 1, 1, 0.5), so.eval_chebyt(degree, 0.5),
                  so.eval_chebyu(degree, 0.5), so.eval_hermite(degree, 0.5), so.eval_genlaguerre(degree, 1, 0.5),
                  so.eval_gegenbauer(degree, 1, 0.5), so.eval_laguerre(degree, 0.5)):
        assert np.isnan(value)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 9, 16, 33, 150])
def test_points_are_exact_for_polynomials(n):
    x, w = (np.asarray(v) for v in so.roots_legendre(n))
    np.testing.assert_array_equal(x, -x[::-1])
    np.testing.assert_array_equal(w, w[::-1])
    for k in range(0, 2 * n, 2):
        assert (w * x**k).sum() == pytest.approx(2 / (k + 1), rel=1e-12)
    x, w = (np.asarray(v) for v in so.roots_hermite(n))
    for k in range(0, min(2 * n, 12), 2):
        assert (w * x**k).sum() == pytest.approx(math.gamma((k + 1) / 2), rel=1e-12)
    x, w = (np.asarray(v) for v in so.roots_jacobi(n, 0.5, 1.5))
    assert (w * x).sum() == pytest.approx(math.pi / 8, rel=1e-12)


def test_hyp2f1_where_terms_cancel():
    # mpmath's. The two terms of the formula about 1 cancel.
    assert float(so.hyp2f1(6.3627, 3.7559, 11.028, 0.82726)) == pytest.approx(19.342772460911664, rel=2e-14)


def test_hyp2f1_where_the_series_cancels_too():
    # mpmath's.
    for a, b, c, z, value in [
        (16.25, 4.25, 2.5, (0.4931034482758623 - 0.7965517241379311j), (38.41207903409937 - 30.510151276075792j)),
        (
            8.0,
            1.0272592605282642,
            -7.949900487447654,
            (0.4931034482758623 - 0.7965517241379311j),
            (1679024.1647997478 - 2748129.775857212j),
        ),
    ]:
        assert abs(complex(so.hyp2f1(a, b, c, z)) - value) <= 1e-13 * abs(value)


def test_hyp2f1_of_vast_numbers():
    assert float(so.hyp2f1(-3.0, 2e300, 1e300, -5e9)) == pytest.approx(1.0000000003e30, rel=1e-14)


def test_hyp1f1_of_large_whole_parameters():
    # The series of these loses all of its digits.
    for a, b, x, want in (
        (1000, 1, -2, 0.02449576461950027),
        (500, 1, -2, 0.03377962739497627),
        (3000, 2, -5, -2.754119324766695e-05),
        (9000, 3, -1, -7.035570150832322e-06),
        (1000, 1, (-2+0.5j), (-88.19829242719412+1005.2394193506708j)),
    ):
        close(so.hyp1f1(a, b, x), want, rtol=1e-10, atol=0)
