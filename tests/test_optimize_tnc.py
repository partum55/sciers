"""``minimize(method='TNC')`` and ``fmin_tnc`` against SciPy, call for call."""

import math

import numers as nm
import numpy as np
import pytest
import sciers.optimize as oo
import scipy.optimize as so


def plain(x):
    return [float(v) for v in x.tolist()]


def quadratic(x):
    return sum((i + 1) * (v - 0.3 * i)**2 for i, v in enumerate(x))


def quadratic_gradient(x):
    return [2 * (i + 1) * (v - 0.3 * i) for i, v in enumerate(x)]


def rosenbrock(x):
    return sum(100 * (x[i + 1] - x[i]**2)**2 + (1 - x[i])**2 for i in range(len(x) - 1))


def rosenbrock_gradient(x):
    g = [0.0] * len(x)
    for i in range(len(x) - 1):
        g[i] += -400 * x[i] * (x[i + 1] - x[i]**2) - 2 * (1 - x[i])
        g[i + 1] += 200 * (x[i + 1] - x[i]**2)
    return g


def solve(lib, f, g, x0, **kwargs):
    xp = np if lib is so else nm
    seen = []

    def fun(x):
        seen.append(plain(x))
        return f(plain(x))

    jac = None if g is None else (lambda x: xp.asarray(g(plain(x))))
    return lib.minimize(fun, x0, method="TNC", jac=jac, **kwargs), seen


CASES = {
    "rosenbrock": (rosenbrock, rosenbrock_gradient, [-1.2, 1.0], {}),
    "differences": (rosenbrock, None, [-1.2, 1.0], {}),
    "eight": (rosenbrock, rosenbrock_gradient, [-1.2, 1.0] * 4, {}),
    "thirty": (rosenbrock, rosenbrock_gradient, [1.3, 0.7, 0.8, 1.9, 1.2] * 6, {"options": {"maxfun": 2000}}),
    "box": (rosenbrock, rosenbrock_gradient, [-0.4] * 5, {"bounds": [(-0.5, 0.7)] * 5}),
    "box with differences": (rosenbrock, None, [-0.4] * 5, {"bounds": [(-0.5, 0.7)] * 5}),
    "fixed": (quadratic, quadratic_gradient, [1.0, 2, 3, 4], {"bounds": [(-5, 5), (0.5, 0.5), (-5, 5), (2, 2)]}),
    "fixed with differences": (quadratic, None, [1.0, 2, 3, 4], {"bounds": [(-5, 5), (0.5, 0.5), (-5, 5), (2, 2)]}),
    "maxfun": (rosenbrock, rosenbrock_gradient, [-1.2, 1.0], {"options": {"maxfun": 7}}),
    "no inner iterations": (rosenbrock, rosenbrock_gradient, [-1.2, 1.0], {"options": {"maxCGit": 0, "maxfun": 90}}),
    "five inner iterations": (rosenbrock, rosenbrock_gradient, [-1.2, 1.0] * 3, {"options": {"maxCGit": 5}}),
    "settings": (rosenbrock, rosenbrock_gradient, [-1.2, 1.0], {"options": {
        "ftol": 1e-2, "xtol": 1e-12, "gtol": 1e-12, "eta": 0.8, "stepmx": 0.5, "rescale": 0.1, "minfev": -1}}),
    "tol": (rosenbrock, rosenbrock_gradient, [-1.2, 1.0], {"tol": 1e-3}),
    "linear": (lambda x: x[0] + 2 * x[1], lambda x: [1.0, 2.0], [0.5, 0.5], {"bounds": [(0, 1)] * 2}),
    "unbounded": (lambda x: x[0] + 2 * x[1], lambda x: [1.0, 2.0], [0.5, 0.5], {}),
    "nan": (lambda x: math.nan, lambda x: [math.nan] * 2, [0.5, 0.5], {}),
    "inf": (lambda x: math.inf, lambda x: [math.inf] * 2, [0.5, 0.5], {}),
    "tiny": (quadratic, quadratic_gradient, [1e-300, -0.0], {}),
    "wrong gradient": (quadratic, lambda x: [-v for v in quadratic_gradient(x)], [1.0, 2], {}),
}


def assert_same(ours, theirs):
    (b, sb), (a, sa) = ours, theirs
    assert (b.nfev, b.status, b.success, b.message) == (a.nfev, a.status, a.success, a.message)
    assert b.nit == a.nit
    np.testing.assert_allclose(sb, sa, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(b.x.tolist(), a.x, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(b.jac.tolist(), a.jac, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", CASES)
def test_same_calls(name):
    f, g, x0, kwargs = CASES[name]
    assert_same(solve(oo, f, g, x0, **kwargs), solve(so, f, g, x0, **kwargs))


@pytest.mark.parametrize("options", [
    {"scale": [2.0, 3.0], "offset": [0.5, 0.5]},
    {"scale": [1.0, 0.0]},
])
def test_scale_and_offset(options):
    options = {k: np.array(v) for k, v in options.items()}
    args = rosenbrock, rosenbrock_gradient, [-1.2, 1.0]
    assert_same(solve(oo, *args, options=options), solve(so, *args, options=options))


@pytest.mark.parametrize("seed", range(20))
def test_random_problems(seed):
    r = np.random.default_rng(seed)
    n = int(r.integers(1, 12))
    a, b = r.standard_normal((n + 2, n)), r.standard_normal(n + 2)

    def f(x):
        return float(((a @ x - b)**2).sum() + 0.1 * (np.array(x)**4).sum())

    def g(x):
        return (2 * a.T @ (a @ x - b) + 0.4 * np.array(x)**3).tolist()

    lb, ub = -r.random(n) - 0.2, r.random(n) + 0.2
    if seed % 2:
        lb[r.random(n) < 0.3] = -np.inf
    x0 = np.clip(2 * r.standard_normal(n), lb, ub).tolist()
    args = f, g, x0
    kwargs = {"bounds": list(zip(lb.tolist(), ub.tolist()))} if seed % 3 else {}
    assert_same(solve(oo, *args, **kwargs), solve(so, *args, **kwargs))


def test_start_outside_the_bounds():
    args = quadratic, quadratic_gradient, [5.0, 5.0, 5.0]
    (b, sb), (a, sa) = solve(oo, *args, bounds=[(0, 1)] * 3), solve(so, *args, bounds=[(0, 1)] * 3)
    # SciPy asks at the start as given first; we do not.
    np.testing.assert_allclose(sb, sa[1:], rtol=1e-7, atol=1e-7)
    assert b.status == a.status and b.fun == pytest.approx(a.fun, abs=1e-8)


def test_all_variables_fixed():
    result = oo.minimize(lambda x: quadratic(plain(x)), [1.0, 2.0], method="TNC", bounds=[(1, 1), (2, 2)])
    assert result.success and result.x.tolist() == [1.0, 2.0] and result.nfev == 1
    x, _, status = oo.fmin_tnc(lambda x: quadratic(plain(x)), [1.0, 2.0], approx_grad=True,
                                  bounds=[(1, 1), (2, 2)], disp=0)
    assert (x.tolist(), status) == ([1.0, 2.0], 5)


@pytest.mark.parametrize("how", ["pair", "fprime", "approx_grad"])
def test_fmin_tnc(how):
    results = []
    for lib, xp in ((so, np), (oo, nm)):
        def f(x, shift):
            return quadratic([v - shift for v in plain(x)])

        def g(x, shift, xp=xp):
            return xp.asarray(quadratic_gradient([v - shift for v in plain(x)]))

        def both(x, shift):
            return f(x, shift), g(x, shift)

        kwargs = {"pair": {}, "fprime": {"fprime": g}, "approx_grad": {"approx_grad": True}}[how]
        results.append(lib.fmin_tnc(both if how == "pair" else f, [1.0, 2.0, 3.0], args=(0.1,), disp=0, **kwargs))
    (xa, na, ra), (xb, nb, rb) = results
    assert (nb, rb) == (na, ra)
    np.testing.assert_allclose(xb.tolist(), xa, atol=1e-7)


def test_printed(capfd):
    oo.minimize(lambda x: quadratic(plain(x)), [1.0, 1.0], method="TNC", options={"disp": True})
    printed = capfd.readouterr().err
    assert "  NIT   NF   F " in printed and "tnc: " in printed and "E+00" in printed
    oo.minimize(lambda x: quadratic(plain(x)), [1.0, 1.0], method="TNC")
    assert capfd.readouterr().err == ""


def test_callback():
    seen = []
    result = oo.minimize(lambda x: quadratic(plain(x)), [1.0, 1.0], method="TNC",
                         bounds=[(None, None), (0.7, 0.7)], callback=lambda x: seen.append(plain(x)))
    # All the variables, the fixed one too.
    assert seen and all(x[1] == 0.7 for x in seen) and len(seen) == result.nit

    def stop(x):
        raise StopIteration

    for lib in (so, oo):
        with pytest.raises(StopIteration):
            lib.minimize(lambda x: quadratic(plain(x)), [1.0, 1.0], method="TNC", callback=stop)


@pytest.mark.parametrize("call, error", [
    (lambda lib: lib.minimize(sum, [1.0], method="TNC", bounds=[(1, 0)]), ValueError),
    (lambda lib: lib.minimize(sum, [1.0], method="TNC", jac=lambda x: [1.0, 2.0]), ValueError),
    (lambda lib: lib.minimize(sum, [1.0], method="TNC", callback=3), TypeError),
    (lambda lib: lib.minimize(sum, [1.0], method="TNC", bounds=[(0, 1)] * 2), ValueError),
])
def test_errors(call, error):
    for lib in (so, oo):
        with pytest.raises(error):
            call(lib)


def test_exception_of_the_function():
    def f(x):
        raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        oo.minimize(f, [1.0], method="TNC")
