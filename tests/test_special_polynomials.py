"""Hypergeometric functions, orthogonal polynomials and the functions built on them, against SciPy.

Where SciPy is inexact or wrong the values are those of mpmath, and the note says which.
"""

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
