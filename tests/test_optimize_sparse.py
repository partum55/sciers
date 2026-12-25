"""Sparse Jacobians, linear operators and ``lsmr`` in the least squares functions, against SciPy."""

import numpy as np
import pytest
import sciers.optimize as so
import sciers.sparse as ss
import sciers.sparse.linalg as ssl
import scipy.optimize as sp
import scipy.sparse as sps
import scipy.sparse.linalg as spl

N = 30


def broyden(x):
    """Broyden's tridiagonal function, for sciers and numpy alike."""
    x = np.asarray(x)
    f = (3 - x) * x + 1
    f[1:] -= x[:-1]
    f[:-1] -= 2 * x[1:]
    return f


def diagonals(x):
    x = np.asarray(x)
    return np.diag(3 - 2 * x) + np.diag(np.full(x.size - 1, -1.0), -1) + np.diag(np.full(x.size - 1, -2.0), 1)


def pattern():
    return np.abs(np.subtract.outer(np.arange(N), np.arange(N))) <= 1


# What to pass as ``jac`` or ``jac_sparsity``: for sciers, and for SciPy.
KINDS = {
    "matrix": ({"jac": lambda x: ss.csr_array(diagonals(x))}, {"jac": lambda x: sps.csr_array(diagonals(x))}),
    "operator": ({"jac": lambda x: ssl.aslinearoperator(diagonals(x))},
                 {"jac": lambda x: spl.aslinearoperator(diagonals(x))}),
    "structure": ({"jac_sparsity": ss.csr_array(pattern().astype(float))}, {"jac_sparsity": sps.csr_array(pattern())}),
    "structure, 3-point": ({"jac": "3-point", "jac_sparsity": pattern()}, {"jac": "3-point", "jac_sparsity": pattern()}),
    "dense": ({"tr_solver": "lsmr"}, {"tr_solver": "lsmr"}),
}


def dense(j):
    if hasattr(j, "toarray"):
        return np.asarray(j.toarray())
    if hasattr(j, "matmat"):
        return np.asarray(j.matmat(np.eye(j.shape[1])))
    return np.asarray(j)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("options", [
    {}, {"bounds": (-2.0, 1.0)}, {"bounds": (-0.55, np.inf)}, {"loss": "soft_l1", "f_scale": 0.3},
    {"loss": "cauchy", "bounds": (-2.0, 0.0)}, {"x_scale": "jac"}, {"tr_options": {"regularize": False}},
    {"tr_options": {"damp": 0.1, "maxiter": 5}}, {"max_nfev": 3},
])
def test_least_squares(kind, options):
    if kind == "operator" and "x_scale" in options:
        for g in (so, sp):
            with pytest.raises(ValueError, match="x_scale='jac' can't be used"):
                g.least_squares(broyden, -np.ones(N), jac=KINDS[kind][g is sp]["jac"], x_scale="jac")
        return
    x0 = np.linspace(-0.5, -0.1, N)
    ours, theirs = KINDS[kind]
    r, r2 = so.least_squares(broyden, x0, **ours, **options), sp.least_squares(broyden, x0, **theirs, **options)
    # Where the steps end is sensitive to rounding, in SciPy alone already: 25 or 27 calls by the kernels of its BLAS.
    assert r.status == r2.status
    assert abs(r.nfev - r2.nfev) <= 2
    assert r.cost == pytest.approx(r2.cost, rel=1e-6, abs=1e-12)
    np.testing.assert_allclose(np.asarray(r.x), r2.x, atol=1e-4)
    np.testing.assert_allclose(dense(r.jac), dense(r2.jac), atol=1e-3)
    np.testing.assert_allclose(np.asarray(r.grad), r2.grad, atol=1e-3)
    np.testing.assert_array_equal(np.asarray(r.active_mask), r2.active_mask)
    if kind in ("matrix", "structure", "structure, 3-point"):
        assert ss.issparse(r.jac)
    if kind == "operator":
        assert isinstance(r.jac, ssl.LinearOperator)
        v = np.arange(N, dtype=float)
        np.testing.assert_allclose(np.asarray(r.jac.rmatvec(v)), r2.jac.rmatvec(v), atol=1e-4)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("options", [{}, {"bounds": (-0.55, np.inf)}, {"loss": "soft_l1", "bounds": (-2.0, 0.0)}])
def test_least_squares_takes_scipys_steps(kind, options):
    # With the Cauchy loss SciPy goes elsewhere for a start moved by 1e-14, so it is not here.
    x0 = np.linspace(-0.5, -0.1, N)
    for steps in (2, 5):
        r, r2 = (g.least_squares(broyden, x0, max_nfev=steps, **KINDS[kind][g is sp], **options) for g in (so, sp))
        assert (r.status, r.nfev, r.njev) == (r2.status, r2.nfev, r2.njev)
        np.testing.assert_allclose(np.asarray(r.x), r2.x, atol=1e-7)


def test_least_squares_large():
    """A size that only sparse code manages."""
    n = 20_000
    i = np.arange(n)
    rows, cols = np.r_[i, i[1:], i[:-1]], np.r_[i, i[:-1], i[1:]]
    structure = ss.csr_array((np.ones(rows.size), (rows, cols)), shape=(n, n))
    r = so.least_squares(broyden, -np.ones(n), jac_sparsity=structure)
    assert r.cost < 1e-12
    assert r.jac.nnz == 3 * n - 2


def test_one_variable():
    r = so.least_squares(lambda x: np.asarray(x) - 3, [1.0], tr_solver="lsmr", bounds=(0, 2))
    assert r.x.tolist() == pytest.approx([2.0])


def test_least_squares_errors():
    x0 = -np.ones(N)
    structure = pattern()
    for match, kw, mine, theirs in [
        ("tr_solver='exact' is incompatible", {"tr_solver": "exact"}, structure, structure),
        ("`jac_sparsity` has wrong shape", {}, structure[:3], structure[:3]),
        ("does not support `jac_sparsity`", {"method": "lm"}, structure, structure),
    ]:
        for g, s in ((so, mine), (sp, theirs)):
            with pytest.raises(ValueError, match=match):
                g.least_squares(broyden, x0, jac_sparsity=s, **kw)
    for g, matrix in ((so, ss.csr_array), (sp, sps.csr_array)):
        def jac(x, matrix=matrix):
            return matrix(diagonals(x))

        with pytest.raises(ValueError, match="works only with dense"):
            g.least_squares(broyden, x0, jac=jac, tr_solver="exact")
        with pytest.raises(ValueError, match="works only with dense"):
            g.least_squares(broyden, x0, jac=jac, method="lm")
        with pytest.raises(ValueError, match="wrong shape"):
            g.least_squares(broyden, x0, jac=lambda x, matrix=matrix: matrix(diagonals(x)[:3]))
        with pytest.raises(TypeError):
            g.least_squares(broyden, x0, jac=jac, tr_options={"tol": 1e-10})

    def fail(x):
        raise KeyError("from the operator")

    with pytest.raises(KeyError, match="from the operator"):
        so.least_squares(broyden, x0, jac=lambda x: ssl.LinearOperator((N, N), matvec=fail, rmatvec=fail, dtype=float))


T = np.linspace(0, 3, 40)
Y = 2.5 * np.exp(-1.3 * T) + 0.5 + 0.02 * np.sin(17 * T)


def test_curve_fit():
    def model(t, a, b, c):
        return a * np.exp(-b * np.asarray(t)) + c

    for kw in ({"method": "trf", "tr_solver": "lsmr"}, {"bounds": (0, 10), "tr_solver": "lsmr",
                                                        "tr_options": {"atol": 1e-10, "btol": 1e-10}}):
        (p, c), (p2, c2) = (g.curve_fit(model, T, Y, **kw) for g in (so, sp))
        np.testing.assert_allclose(np.asarray(p), p2, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(c), c2, rtol=1e-3)
    for g, matrix in ((so, ss.csr_array), (sp, sps.csr_array)):
        for kw in ({"jac": lambda t, a, b, c, matrix=matrix: matrix(np.ones((T.size, 3)))},
                   {"jac_sparsity": np.ones((T.size, 3))}):
            with pytest.raises(ValueError):
                g.curve_fit(model, T, Y, method="trf", **kw)


def system(m=60, n=25, seed=3):
    a = sps.random_array((m, n), density=0.2, rng=np.random.default_rng(seed), format="csr") + sps.eye_array(m, n)
    b = np.random.default_rng(seed + 1).standard_normal(m)
    return a.toarray(), b


@pytest.mark.parametrize("kind", ["sparse", "csc", "operator", "dense"])
@pytest.mark.parametrize("options", [
    {}, {"bounds": (-0.1, 0.1)}, {"bounds": (0, np.inf), "lsmr_tol": "auto"}, {"bounds": (-0.2, 0.3), "lsmr_tol": 1e-12},
    {"bounds": (0.05, 1), "lsmr_maxiter": 4, "max_iter": 7},
])
def test_lsq_linear(kind, options):
    a, b = system()
    ours = {"sparse": ss.csr_array(a), "csc": ss.csc_array(a), "operator": ssl.aslinearoperator(a), "dense": a}[kind]
    theirs = {"sparse": sps.csr_array(a), "csc": sps.csc_array(a), "operator": spl.aslinearoperator(a), "dense": a}[kind]
    if kind == "dense":
        options = options | {"lsq_solver": "lsmr"}
    r, r2 = so.lsq_linear(ours, b, **options), sp.lsq_linear(theirs, b, **options)
    assert r.status == r2.status
    assert r.cost == pytest.approx(r2.cost, rel=1e-6)
    np.testing.assert_allclose(np.asarray(r.x), r2.x, atol=1e-5)
    np.testing.assert_allclose(np.asarray(r.fun), r2.fun, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(r.active_mask), r2.active_mask)
    u, u2 = r.unbounded_sol, r2.unbounded_sol
    assert len(u) == len(u2) == 8
    assert u[1:3] == u2[1:3]
    np.testing.assert_allclose(np.asarray(u[0]), u2[0], atol=1e-8)
    # The estimates of the norm and the condition of `A` lose digits as LSMR converges.
    np.testing.assert_allclose([u[3], u[7]], [u2[3], u2[7]], rtol=1e-6)
    np.testing.assert_allclose(u[5:7], u2[5:7], rtol=0.1)


def test_lsq_linear_errors():
    a, b = system()
    for g, matrix in ((so, ss.csr_array), (sp, sps.csr_array)):
        with pytest.raises(ValueError, match="can't be used with `A` being"):
            g.lsq_linear(matrix(a), b, method="bvls")
        with pytest.raises(ValueError, match="`exact` solver can't be used"):
            g.lsq_linear(matrix(a), b, lsq_solver="exact")
        with pytest.raises(ValueError, match="Inconsistent shapes"):
            g.lsq_linear(matrix(a), b[:3])
