"""``solve_bvp`` against SciPy and exact solutions."""

import math

import numpy as np
import pytest
import sciers.integrate as si
import scipy.integrate as sp


def both(*args, **kwargs):
    r, want = si.solve_bvp(*args, **kwargs), sp.solve_bvp(*args, **kwargs)
    assert (r.status, r.success, r.niter, len(r.x)) == (want.status, want.success, want.niter, len(want.x))
    if want.success:
        np.testing.assert_allclose(np.asarray(r.x), want.x, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(r.y), want.y, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(np.asarray(r.rms_residuals), want.rms_residuals, rtol=1e-3, atol=1e-8)
        t = np.linspace(want.x[0], want.x[-1], 31)
        np.testing.assert_allclose(np.asarray(r.sol(t)), want.sol(t), rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(np.asarray(r.sol(t, 1)), want.sol(t, 1), rtol=1e-5, atol=1e-5)
    return r


@pytest.mark.parametrize("eps", [1, 1e-2, 1e-4, 1e-6])
def test_layers(eps):
    """``eps y'' = y`` with 1 at both ends."""
    def fun(x, y):
        return np.vstack([y[1], y[0] / eps])

    x = np.linspace(0, 1, 11)
    r = both(fun, lambda a, b: np.array([a[0] - 1, b[0] - 1]), x, np.zeros((2, 11)), tol=1e-6, max_nodes=20000)
    assert r.success
    t, w = np.linspace(0, 1, 201), 1 / math.sqrt(eps)
    exact = (np.exp(-t * w) + np.exp((t - 1) * w)) / (1 + math.exp(-w))
    np.testing.assert_allclose(np.asarray(r.sol(t)[0]), exact, atol=1e-5)


@pytest.mark.parametrize("jac", [False, True])
def test_parameter(jac):
    """An eigenvalue: ``y'' = -k**2 y``."""
    def fun(x, y, p):
        return np.vstack([y[1], -p[0] ** 2 * y[0]])

    def bc(a, b, p):
        return np.array([a[0], b[0], a[1] - p[0]])

    def fun_jac(x, y, p):
        dy, dp = np.zeros((2, 2, x.size)), np.zeros((2, 1, x.size))
        dy[0, 1], dy[1, 0], dp[1, 0] = 1, -p[0] ** 2, -2 * p[0] * np.asarray(y[0])
        return dy, dp

    def bc_jac(a, b, p):
        return np.array([[1, 0], [0, 0], [0, 1.0]]), np.array([[0, 0], [1.0, 0], [0, 0]]), np.array([[0], [0], [-1.0]])

    x = np.linspace(0, 1, 5)
    y = np.zeros((2, 5))
    y[0, 1], y[0, 3] = 1, -1
    r = both(fun, bc, x, y, p=[6], tol=1e-6, **({"fun_jac": fun_jac, "bc_jac": bc_jac} if jac else {}))
    assert float(r.p[0]) == pytest.approx(2 * math.pi, abs=1e-6)


def test_singular_term():
    """Emden's equation."""
    x = np.linspace(0, 1, 5)
    r = both(lambda x, y: np.vstack([y[1], -(np.asarray(y[0]) ** 5)]), lambda a, b: np.array([a[1], b[0] - math.sqrt(0.75)]), x,
             np.ones((2, 5)) * [[1], [0]], S=[[0, 0], [0, -2]], tol=1e-7)
    np.testing.assert_allclose(np.asarray(r.y[0]), (1 + np.asarray(r.x) ** 2 / 3) ** -0.5, atol=1e-6)


def test_complex():
    x = np.linspace(0, 1, 5)
    r = both(lambda x, y: np.vstack([y[1], 2j * np.asarray(y[0])]), lambda a, b: np.array([a[0] - 1, b[0]]), x,
             np.zeros((2, 5), complex), tol=1e-7)
    w = np.sqrt(2j)
    t = np.asarray(r.x)
    np.testing.assert_allclose(np.asarray(r.y[0]), np.sinh(w * (1 - t)) / np.sinh(w), atol=1e-6)


def test_failures():
    x, y = np.linspace(0, 1, 5), np.zeros((2, 5))

    def bc(a, b):
        return np.array([a[0], b[0] - 1])

    assert both(lambda x, y: np.vstack([y[1], np.exp(50 * np.asarray(x))]), bc, x, y, tol=1e-9, max_nodes=20).status == 1
    assert both(lambda x, y: np.vstack([y[1], y[0] * np.nan]), bc, x, y).status == 2
    assert both(lambda x, y: np.vstack([y[1], y[0]]), lambda a, b: np.array([a[0], a[0]]), x, y).status == 2
    for m in (si, sp):
        for args in ((x[::-1], y), (x, y[:, :4]), (x[:, None], y), (x, y[0])):
            with pytest.raises(ValueError):
                m.solve_bvp(lambda x, y: y, bc, *args)
        with pytest.raises(ValueError, match="`fun` return is expected to have shape"):
            m.solve_bvp(lambda x, y: y[0], bc, x, y)
        with pytest.raises(ValueError, match="`bc` return is expected to have shape"):
            m.solve_bvp(lambda x, y: y, lambda a, b: a[:1], x, y)
        with pytest.raises(ZeroDivisionError):
            m.solve_bvp(lambda x, y: 1 / 0, bc, x, y)


def test_verbose(capsys):
    def solve(m, verbose):
        m.solve_bvp(lambda x, y: np.vstack([y[1], -np.exp(np.asarray(y[0]))]), lambda a, b: np.array([a[0], b[0]]),
                    np.linspace(0, 1, 5), np.zeros((2, 5)), verbose=verbose)
        return [line.split()[0] for line in capsys.readouterr().out.splitlines() if line]

    for verbose in (0, 1, 2):
        assert solve(si, verbose) == solve(sp, verbose)


def test_many_equations():
    n = 40
    x = np.linspace(0, 1, 11)

    def fun(x, y):
        return np.vstack([y[n:], -np.exp(np.asarray(y[:n]))])

    r = both(fun, lambda a, b: np.concatenate([a[:n], b[:n]]), x, np.zeros((2 * n, 11)))
    assert np.ptp(np.asarray(r.y[:n]), axis=0).max() < 1e-10


def test_reentrancy():
    x = np.linspace(0, 1, 5)

    def fun(x, y):
        inner = si.solve_bvp(lambda x, y: np.vstack([y[1], 0 * y[0]]), lambda a, b: np.array([a[0], b[0] - 1]),
                             np.linspace(0, 1, 3), np.zeros((2, 3)))
        return np.vstack([y[1], np.asarray(inner.sol(x)[0])])

    r = si.solve_bvp(fun, lambda a, b: np.array([a[0], b[0]]), x, np.zeros((2, 5)))
    assert float(r.sol(0.5)[0]) == pytest.approx((0.125 - 0.5) / 6, abs=1e-6)
