"""``minimize(method='trust-constr')`` against SciPy's."""

import warnings

import numers as nm
import numpy as np
import pytest
import sciers.optimize as so
import sciers.sparse
import scipy.optimize as sp
import scipy.sparse

COUNTS = ["status", "nit", "nfev", "njev", "nhev", "cg_niter", "cg_stop_cond",
          "constr_nfev", "constr_njev", "constr_nhev"]


def wrap(lib):
    """What a user's function gives back for the library that calls it."""
    return np.asarray if lib is sp else (lambda a: nm.asarray(np.asarray(a, dtype=float)))


def rosen(x):
    return float(sp.rosen(np.asarray(x)))


def problem(lib, name):
    w, n = wrap(lib), np.asarray
    der = lambda x: w(sp.rosen_der(n(x)))
    hes = lambda x: w(sp.rosen_hess(n(x)))
    curve = lambda x: w([n(x)[0] ** 2 + n(x)[1], n(x)[0] ** 2 - n(x)[1]])
    curve_jac = lambda x: w([[2 * n(x)[0], 1], [2 * n(x)[0], -1]])
    curve_hess = lambda x, v: w((n(v)[0] + n(v)[1]) * np.array([[2.0, 0], [0, 0]]))
    line = lib.LinearConstraint(w([[2.0, 1.0]]), 1.0, 1.0)
    x0 = w([0.5, 0.0])
    nl = lambda **more: lib.NonlinearConstraint(curve, -np.inf, 1, **more)
    if name == "everything":
        return {"x0": x0, "jac": der, "hess": hes, "bounds": lib.Bounds(w([0, -0.5]), w([1.0, 2.0])),
                    "constraints": [lib.LinearConstraint(w([[1.0, 2.0]]), -np.inf, 1.0),
                                 nl(jac=curve_jac, hess=curve_hess), line]}
    if name == "equality":
        return {"x0": x0, "jac": der, "hess": hes, "constraints": [line]}
    if name == "circle":
        circle = lambda x: w([n(x)[0] ** 2 + n(x)[1] ** 2 - 1])
        return {"x0": x0, "jac": der, "constraints": lib.NonlinearConstraint(circle, 0, 0)}
    if name == "free":
        return {"x0": w([-1.2, 1.0, 0.5]), "jac": der, "hess": hes}
    if name == "kept inside":
        return {"x0": w([-1.2, 0.5, 0.5]), "jac": der, "hess": hes, "bounds": lib.Bounds(-2.0, 0.8, keep_feasible=True)}
    if name == "differences":
        return {"x0": x0, "jac": der, "hess": "2-point", "constraints": nl()}
    if name == "three points":
        return {"x0": x0, "jac": der, "hess": "3-point", "constraints": nl(jac=curve_jac, hess="3-point")}
    if name == "products":
        return {"x0": x0, "jac": der, "hessp": lambda x, p: w(sp.rosen_hess_prod(n(x), n(p))),
                    "constraints": nl(jac=curve_jac, keep_feasible=True)}
    if name == "svd":
        return {"x0": x0, "jac": der, "hess": hes, "constraints": [line],
                "options": {"factorization_method": "SVDFactorization"}}
    if name == "dependent":
        A = w([[2.0, 1.0], [4.0, 2.0]])
        return {"x0": x0, "jac": der, "hess": hes, "constraints": lib.LinearConstraint(A, [1.0, 2.0], [1.0, 2.0])}
    if name == "sparse bounds":
        return {"x0": w(np.zeros(30)), "jac": der, "bounds": lib.Bounds(-0.5, 0.5)}
    raise KeyError(name)


def solve(lib, name, **more):
    kwargs = problem(lib, name)
    x0 = kwargs.pop("x0")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lib.minimize(rosen, x0, method="trust-constr", **kwargs, **more)


@pytest.mark.parametrize("name", ["everything", "equality", "circle", "free", "kept inside", "differences",
                                  "three points", "products", "svd", "dependent", "sparse bounds"])
def test_takes_the_steps_of_scipy(name):
    theirs, ours = solve(sp, name), solve(so, name)
    for key in COUNTS:
        assert np.array_equal(np.ravel(ours[key]), np.ravel(theirs[key])), key
    np.testing.assert_allclose(np.asarray(ours.x), theirs.x, rtol=1e-9, atol=1e-12)
    for a, b in zip(ours.v, theirs.v, strict=True):
        np.testing.assert_allclose(np.asarray(a), b, rtol=1e-5, atol=1e-7)
    for a, b in zip(ours.jac, theirs.jac, strict=True):
        dense = lambda m: np.asarray(m.toarray() if hasattr(m, "toarray") else m)
        np.testing.assert_allclose(dense(a), dense(b), rtol=1e-6, atol=1e-9)
    assert ours.message == theirs.message
    assert ours.method == theirs.method


@pytest.mark.parametrize("sparse", [False, True])
def test_minimum_with_many_constraints(sparse):
    """Where rounding leads the steps apart, the minimum is what is compared."""
    n = 30
    A = scipy.sparse.diags_array([np.ones(n - 1), -np.ones(n - 1)], offsets=[0, 1], shape=(n - 1, n)).tocsr()
    given = sciers.sparse.csr_array(A.toarray()) if sparse else A.toarray()
    theirs = sp.minimize(sp.rosen, np.linspace(-1, 1, n), method="trust-constr", jac=sp.rosen_der, hess=sp.rosen_hess,
                         constraints=sp.LinearConstraint(A if sparse else A.toarray(), -0.1, 0.1))
    ours = so.minimize(so.rosen, nm.linspace(-1, 1, n), method="trust-constr", jac=so.rosen_der,
                       hess=lambda x: nm.asarray(sp.rosen_hess(np.asarray(x))),
                       constraints=so.LinearConstraint(given, -0.1, 0.1))
    assert ours.success and ours.constr_violation <= 1e-8
    np.testing.assert_allclose(np.asarray(ours.x), theirs.x, atol=1e-6)


@pytest.mark.parametrize("hess", [None, "BFGS", "SR1"])
def test_strategies_and_sparsity(hess):
    pattern = np.eye(5, 6) + np.eye(5, 6, 1)
    def solve(lib):
        w = wrap(lib)
        con = lib.NonlinearConstraint(lambda x: w(np.asarray(x)[1:] * np.asarray(x)[:-1]), -0.5, 0.5,
                                      finite_diff_jac_sparsity=w(pattern),
                                      hess=None if hess is None else getattr(lib, hess)())
        r = lib.minimize(rosen, w(np.linspace(-1, 1, 6)), method="trust-constr",
                         jac=lambda x: w(sp.rosen_der(np.asarray(x))), constraints=con)
        assert r.success
        return np.asarray(r.x)

    found = [solve(sp), solve(so)]
    np.testing.assert_allclose(found[1], found[0], atol=1e-5)


@pytest.mark.parametrize("signature", ["x, state", "intermediate_result"])
def test_callback(signature):
    seen = []
    for lib in (sp, so):
        if signature == "x, state":
            def callback(x, state):
                return state.nit == 4
        else:
            def callback(intermediate_result):
                if intermediate_result.nit == 4:
                    raise StopIteration
        r = solve(lib, "equality", callback=callback)
        seen.append((r.status, r.nit, r.success, r.message))
    assert seen[0] == seen[1] == (3, 4, False, "`callback` raised `StopIteration`.")


@pytest.mark.parametrize("name", ["equality", "everything", "free"])
@pytest.mark.parametrize("verbose", [1, 2, 3])
def test_reports(name, verbose, capsys):
    text = []
    for lib in (sp, so):
        kwargs = problem(lib, name)
        x0 = kwargs.pop("x0")
        kwargs.setdefault("options", {})["verbose"] = verbose
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lib.minimize(rosen, x0, method="trust-constr", **kwargs)
        lines = capsys.readouterr().out.splitlines()
        # The optimality of the last rows is rounding, and the time is what it is.
        lines = [line.split("|")[:6] if "|" in line else line.split(", optimality")[0] for line in lines]
        text.append(lines)
    assert text[0] == text[1]


@pytest.mark.parametrize("kwargs, error", [
    ({"hess": "cs"}, NotImplementedError),
    ({"hess": 1}, ValueError),
    ({"options": {"unknown": 1}}, TypeError),
    ({"bounds": [(1, 0), (0, 1)]}, ValueError),
    ({"bounds": [(0, 1)] * 3}, ValueError),
    ({"constraints": [{"fun": lambda x: x}]}, KeyError),
    ({"constraints": [{"type": "le", "fun": lambda x: x}]}, ValueError),
    ({"constraints": [3]}, ValueError),
])
def test_errors(kwargs, error):
    with pytest.raises(error):
        so.minimize(rosen, nm.asarray([0.5, 0.0]), method="trust-constr", **kwargs)


def test_infeasible_start_and_more_equalities_than_variables():
    x0 = nm.asarray([2.0, 2.0])
    with pytest.raises(ValueError, match="infeasible"):
        so.minimize(rosen, x0, method="trust-constr", bounds=so.Bounds(0, 1, keep_feasible=True))
    A = nm.asarray([[1.0, 0], [0, 1], [1, 1]])
    with pytest.raises(ValueError, match="expected square matrix"):
        so.minimize(rosen, x0, method="trust-constr", constraints=so.LinearConstraint(A, 0, 0))


def test_an_exception_of_a_function_comes_through():
    class Mine(Exception):
        pass

    def fail(*args):
        raise Mine

    x0 = nm.asarray([0.5, 0.0])
    with pytest.raises(Mine):
        so.minimize(fail, x0, method="trust-constr")
    with pytest.raises(Mine):
        so.minimize(rosen, x0, method="trust-constr", constraints=so.NonlinearConstraint(fail, 0, 1))
    with pytest.raises(Mine):
        so.minimize(rosen, x0, method="trust-constr", callback=fail)
