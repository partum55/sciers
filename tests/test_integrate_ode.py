"""``odeint``, ``ode``, ``complex_ode``, ``LSODA`` and solvers of your own, against SciPy and tight references."""

import math
import subprocess
import sys

import numpy as np
import pytest
import sciers.integrate as si
import scipy.integrate as sp
import scipy.linalg
from sciers.sparse import csc_array

# Problems with solutions to 12 digits: each from Radau of SciPy with rtol=1e-12, or in closed form.


def robertson(t, y):
    a, b, c = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
    return [-a + b, a - b - c, c]


def robertson_jac(t, y):
    return [[-0.04, 1e4 * y[2], 1e4 * y[1]], [0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1]], [0, 6e7 * y[1], 0]]


def pol(mu):
    return lambda t, y: [y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]]


def hires(t, y):
    a, b, c, d, e, f, g, h = y
    s = 280 * f * h - 1.81 * g
    return [-1.71 * a + 0.43 * b + 8.32 * c + 0.0007, 1.71 * a - 8.75 * b, -10.03 * c + 0.43 * d + 0.035 * e,
            8.32 * b + 1.71 * c - 1.12 * d, -1.745 * e + 0.43 * f + 0.43 * g,
            -280 * f * h + 0.69 * d + 1.71 * e - 0.43 * f + 0.69 * g, s, -s]


STIFF = {"robertson": (robertson, [1.0, 0, 0], 40.0, 1e-10), "pol 1e3": (pol(1e3), [2.0, 0], 500.0, 1e-9),
         "pol 1e6": (pol(1e6), [2.0, 0], 5e5, 1e-9), "hires": (hires, [1.0, 0, 0, 0, 0, 0, 0, 0.0057], 321.8122, 1e-9)}


@pytest.fixture(scope="module")
def references():
    return {k: sp.solve_ivp(f, (0, t), y0, method="Radau", rtol=1e-12, atol=1e-15).y[:, -1]
            for k, (f, y0, t, _) in STIFF.items()}


class Count:
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, *args):
        self.n += 1
        return self.f(*args)


def error(y, reference, rtol, atol):
    return np.abs((np.asarray(y) - reference) / (atol + rtol * np.abs(reference))).max()


@pytest.mark.parametrize("name", STIFF)
@pytest.mark.parametrize("way", ["odeint", "LSODA", "vode", "ode lsoda", "zvode"])
def test_stiff(references, name, way):
    f, y0, t, atol = STIFF[name]
    rtol = 1e-7

    def run(m):
        g = Count(f)
        if way == "odeint":
            y, info = m.odeint(g, y0, [0, t], tfirst=True, rtol=rtol, atol=atol, mxstep=20000, full_output=True)
            assert info["message"] == "Integration successful."
            assert info["nfe"][-1] == g.n
            return y[-1], g.n
        if way == "LSODA":
            r = m.solve_ivp(g, (0, t), y0, method="LSODA", rtol=rtol, atol=atol)
            assert r.success
            return r.y[:, -1], g.n
        kind = way.split()[-1]
        r = m.ode(g).set_integrator(kind, rtol=rtol, atol=atol, nsteps=20000, **({} if kind == "lsoda" else {"method": "bdf", "with_jacobian": True}))
        r.set_initial_value(y0, 0)
        y = np.array(r.integrate(t))
        assert r.successful()
        return y.real, g.n

    y, n = run(si)
    assert error(y, references[name], rtol, atol) < 200
    # SciPy's vode takes hundreds of times too many steps here; its zvode is the same method.
    if way != "vode":
        want, calls = run(sp)
        assert error(y, references[name], rtol, atol) < 5 * error(want, references[name], rtol, atol) + 10
        assert n < 1.3 * calls


@pytest.mark.parametrize("name", ["vode", "zvode", "lsoda", "dopri5", "dop853"])
@pytest.mark.parametrize("back", [False, True])
def test_smooth(name, back):
    def f(t, y, w):
        return [w * y[1], -w * y[0]]

    def run(m, ts):
        g = Count(f)
        r = m.ode(g).set_integrator(name, rtol=1e-8, atol=1e-10).set_f_params(3.0).set_initial_value([0, 1], 0)
        ys = [np.array(r.integrate(-t if back else t)) for t in ts]
        assert r.successful()
        assert r.t == (-5 if back else 5)
        return np.array(ys), g.n

    # SciPy's dopri5 and dop853 fail if t does not change.
    (y, n), (want, calls) = run(si, (1.0, 2.0, 5.0)), run(sp, (1.0, 2.0, 5.0))
    np.testing.assert_array_equal(run(si, (1.0, 2.0, 2.0, 5.0))[0][[0, 1, 3]], y)
    t = np.array([1, 2, 5]) * (-3 if back else 3)
    np.testing.assert_allclose(y, np.stack([np.sin(t), np.cos(t)], 1), atol=2e-6)
    np.testing.assert_allclose(y, want, atol=1e-6)
    assert abs(n - calls) <= 0.1 * calls


def test_odeint_against_scipy():
    def f(y, t, k):
        return [-k * y[0], k * y[0] - y[1]]

    def jac(y, t, k):
        return [[-k, 0], [k, -1]]

    def jac_columns(y, t, k):
        return [[-k, k], [0, -1]]

    ts = np.linspace(0, 5, 11)
    for kw in ({}, {"Dfun": jac}, {"Dfun": jac_columns, "col_deriv": True}, {"ml": 1, "mu": 0}, {"tcrit": [2.2]},
               {"h0": 1e-3, "hmax": 0.1}, {"mxordn": 3, "mxords": 2}, {"rtol": 1e-10, "atol": [1e-12, 1e-11]}):
        y, info = si.odeint(f, [1, 0], ts, args=(30.0,), full_output=True, **kw)
        want, theirs = sp.odeint(f, [1, 0], ts, args=(30.0,), full_output=True, **kw)
        np.testing.assert_allclose(np.asarray(y), want, atol=2e-6)
        assert set(info) == set(theirs)
        for key in ("nst", "nfe", "nje", "tcur", "tolsf", "tsw", "hu", "nqu", "mused"):
            assert np.asarray(info[key]).shape == theirs[key].shape
            assert np.asarray(info[key]).dtype == theirs[key].dtype
        assert info["nfe"][-1] <= 1.2 * theirs["nfe"][-1]


@pytest.mark.parametrize("ts", [[0, 1, 1, 1, 2], [2, 1, 0], [1, 1], [3], []])
def test_odeint_times(ts):
    def f(y, t):
        return -y * t

    if not ts:
        for m in (si, sp):
            assert np.asarray(m.odeint(f, 1.0, ts)).shape == (0, 1)
        return
    y = np.asarray(si.odeint(f, 1.0, ts, rtol=1e-9, atol=1e-11))
    np.testing.assert_allclose(y[:, 0], np.exp((ts[0] ** 2 - np.square(ts)) / 2), rtol=1e-6)


def test_odeint_problems():
    with pytest.warns(si.ODEintWarning, match="Excess work"):
        y = si.odeint(lambda y, t: -y, 1.0, [0, 1, 100], mxstep=3)
    assert np.isnan(np.asarray(y)[-1, 0])
    with pytest.raises(ValueError, match="monotonically"):
        si.odeint(lambda y, t: -y, 1.0, [0, 2, 1])
    for wrong in (lambda y, t: [1, 2, 3], lambda y, t: 1.0):
        with pytest.raises(RuntimeError):
            si.odeint(wrong, [1.0, 2.0], [0, 1])
    with pytest.raises((TypeError, ValueError)):
        si.odeint(lambda y, t: "no", 1.0, [0, 1])
    with pytest.raises(ZeroDivisionError):
        si.odeint(lambda y, t: 1 / 0, 1.0, [0, 1])
    with pytest.warns(si.ODEintWarning):
        si.odeint(lambda y, t: y * math.nan, 1.0, [0, 1])
    # y' = y**2 has a pole at 1.
    with pytest.warns(si.ODEintWarning):
        si.odeint(lambda y, t: y * y, 1.0, [0, 2])


def tridiagonal(n):
    """Heat on ``n`` points, whose highest frequencies are stiff."""
    def f(t, y):
        z = np.concatenate([[0.0], np.asarray(y), [0.0]])
        return z[:-2] - 2 * z[1:-1] + z[2:]

    def band(t, y):
        ab = np.ones((3, n))
        ab[1] = -2
        return ab

    return f, band


def test_thousand_equations():
    n = 1000
    f, band = tridiagonal(n)
    y0 = np.sin(np.arange(1, n + 1) * np.pi / (n + 1)) + np.sin(np.arange(1, n + 1) * np.pi * 300 / (n + 1))
    exact = sum(math.exp(-2 * (1 - math.cos(k * math.pi / (n + 1))) * 20) * np.sin(np.arange(1, n + 1) * np.pi * k / (n + 1))
                for k in (1, 300))
    y = si.odeint(f, y0, [0, 20], tfirst=True, ml=1, mu=1, rtol=1e-7, atol=1e-9)[-1]
    np.testing.assert_allclose(np.asarray(y), exact, atol=1e-5)
    y = si.solve_ivp(f, (0, 20), y0, method="LSODA", lband=1, uband=1, jac=band, rtol=1e-7, atol=1e-9).y[:, -1]
    np.testing.assert_allclose(np.asarray(y), exact, atol=1e-5)
    for name in ("vode", "lsoda"):
        kw = {"method": "bdf"} if name == "vode" else {}
        r = si.ode(f, band).set_integrator(name, lband=1, uband=1, rtol=1e-7, atol=1e-9, with_jacobian=True, **kw)
        np.testing.assert_allclose(np.asarray(r.set_initial_value(y0).integrate(20)), exact, atol=1e-5)
        assert r.successful()


@pytest.mark.parametrize("name", ["vode", "zvode", "lsoda"])
def test_objects_do_not_disturb_each_other(name):
    def f(t, y, w):
        return [w * y[1], -w * y[0]]

    def make(w):
        return si.ode(f).set_integrator(name, rtol=1e-9, atol=1e-11).set_f_params(w).set_initial_value([0, 1])

    solvers = [make(w) for w in (1.0, 2.0, 3.0)]
    alone = [[np.asarray(r.integrate(t)) for t in (1, 2, 3)] for r in solvers]
    solvers = [make(w) for w in (1.0, 2.0, 3.0)]
    together = [[np.asarray(r.integrate(t)) for r in solvers] for t in (1, 2, 3)]
    assert np.array_equal(np.array(alone), np.swapaxes(np.array(together), 0, 1))


def test_a_solver_within_a_solver():
    def inner(t):
        return float(si.odeint(lambda y, s: -y, 1.0, [0, t], rtol=1e-10, atol=1e-12)[-1, 0])

    for name in ("vode", "lsoda", "dopri5"):
        r = si.ode(lambda t, y: [inner(t)]).set_integrator(name, rtol=1e-8, atol=1e-10).set_initial_value([0.0])
        assert r.integrate(2)[0] == pytest.approx(1 - math.exp(-2), abs=1e-6)
    # The object's own integrate from its function ends as an error, or at least ends.
    r = si.ode(lambda t, y: r.integrate(t + 1)).set_integrator("lsoda").set_initial_value([1.0])
    with pytest.raises((RuntimeError, RecursionError)):
        r.integrate(1)


@pytest.mark.parametrize("name", ["vode", "zvode", "lsoda", "dopri5", "dop853"])
def test_bad_functions(name):
    def solve(f, **kw):
        r = si.ode(f).set_integrator(name, **kw).set_initial_value([1.0, 2.0])
        with pytest.warns(UserWarning) if kw.get("quiet", True) else pytest.raises(BaseException):
            r.integrate(1)
        return r

    for f, kind in ((lambda t, y: 1 / 0, ZeroDivisionError), (lambda t, y: [1.0], (ValueError, RuntimeError)),
                    (lambda t, y: [1.0, 2, 3], (ValueError, RuntimeError)), (lambda t, y: "no", (TypeError, ValueError))):
        r = si.ode(f).set_integrator(name).set_initial_value([1.0, 2.0])
        with pytest.raises(kind):
            r.integrate(1)
    r = solve(lambda t, y: [math.nan, 1.0])
    assert not r.successful()
    r = si.ode(lambda t, y: [-1e3 * y[0], y[1]]).set_integrator(name, nsteps=2).set_initial_value([1.0, 2.0])
    with pytest.warns(UserWarning):
        r.integrate(1)
    assert not r.successful()
    assert r.get_return_code() < 0


@pytest.mark.parametrize("name", ["vode", "zvode", "lsoda"])
def test_step_and_relax(name):
    for kw in ({"step": True}, {"relax": True}):
        r = si.ode(lambda t, y: -y).set_integrator(name, rtol=1e-8, atol=1e-10).set_initial_value(1.0)
        ts = []
        while r.t < 2 and len(ts) < 10000:
            r.integrate(2, **kw)
            assert r.y[0] == pytest.approx(math.exp(-r.t), abs=1e-6)
            ts.append(r.t)
        assert r.t >= 2
        assert (len(ts) > 5) == ("step" in kw)


@pytest.mark.parametrize("name", ["dopri5", "dop853"])
def test_solout(name):
    def run(m):
        seen = []
        r = m.ode(lambda t, y: [y[1], -y[0]]).set_integrator(name)

        def solout(t, y):
            seen.append((t, *map(float, y)))
            return -1 if t > 2 else 0

        r.set_solout(solout)
        r.set_initial_value([0, 1])
        r.integrate(10)
        assert r.successful()
        assert r.get_return_code() == 2
        return seen

    np.testing.assert_allclose(run(si), run(sp), rtol=1e-9, atol=1e-12)


def test_complex():
    for name in ("vode", "lsoda", "dopri5", "dop853"):
        r = si.complex_ode(lambda t, y, w: 1j * w * y).set_integrator(name, rtol=1e-9, atol=1e-11).set_f_params(2.0)
        r.set_initial_value([1 + 1j])
        assert r.integrate(3)[0] == pytest.approx((1 + 1j) * np.exp(6j), abs=1e-6)
    r = si.ode(lambda t, y: 1j * y).set_integrator("zvode", rtol=1e-9, atol=1e-11).set_initial_value([1 + 1j])
    assert r.integrate(3)[0] == pytest.approx((1 + 1j) * np.exp(3j), abs=1e-6)


@pytest.mark.parametrize("back", [False, True])
def test_lsoda_events_and_dense(back):
    span = (5.0, 0.0) if back else (0.0, 5.0)

    def height(t, y):
        return y[0] - 0.5

    height.terminal = 2
    r, want = (m.solve_ivp(lambda t, y: [y[1], -y[0]], span, [math.sin(span[0]), math.cos(span[0])], method="LSODA",
                           rtol=1e-9, atol=1e-11, events=height, dense_output=True) for m in (si, sp))
    assert r.status == want.status == 1
    np.testing.assert_allclose(np.asarray(r.t_events[0]), want.t_events[0], rtol=1e-7)
    np.testing.assert_allclose(np.sin(np.asarray(r.t_events[0])), 0.5, atol=1e-7)
    t = np.linspace(r.t[0], r.t[-1], 101)
    np.testing.assert_allclose(np.asarray(r.sol(t)), [np.sin(t), np.cos(t)], atol=1e-6)


def test_lsoda_options():
    f, band = tridiagonal(5)
    full = np.diag([-2.0] * 5) + np.diag([1.0] * 4, 1) + np.diag([1.0] * 4, -1)
    y = np.asarray(si.solve_ivp(f, (0, 3), np.ones(5), method="LSODA", rtol=1e-9, atol=1e-11).y[:, -1])
    for kw in ({"jac": lambda t, y: full}, {"lband": 1, "uband": 1}, {"jac": band, "lband": 1, "uband": 1},
               {"first_step": 1e-3, "max_step": 0.1}, {"min_step": 1e-9}):
        r = si.solve_ivp(f, (0, 3), np.ones(5), method="LSODA", rtol=1e-9, atol=1e-11, **kw)
        np.testing.assert_allclose(np.asarray(r.y[:, -1]), y, atol=1e-7)
    r = si.solve_ivp(f, (0, 0), np.ones(5), method="LSODA")
    assert r.success


class Euler(si.OdeSolver):
    """The shortest solver of one's own, which takes no notice of tolerances."""

    def __init__(self, fun, t0, y0, t_bound, vectorized, h=0.01, **extraneous):
        super().__init__(fun, t0, y0, t_bound, vectorized)
        self.h = h

    def _step_impl(self):
        if not math.isfinite(float(self.y[0])):
            return False, "not finite"
        self.y_old = self.y
        t = self.t + self.direction * min(self.h, abs(self.t_bound - self.t))
        self.y = self.y + (t - self.t) * self.fun(self.t, self.y)
        self.t = t
        return True, None

    def _dense_output_impl(self):
        return Line(self.t_old, self.t, self.y_old, self.y)


class Line(si.DenseOutput):
    def __init__(self, t_old, t, y_old, y):
        super().__init__(t_old, t)
        self.y_old, self.y = y_old, y

    def _call_impl(self, t):
        s = (t - self.t_old) / (self.t - self.t_old)
        if s.ndim == 0:
            return self.y_old + s * (self.y - self.y_old)
        return self.y_old[:, None] + s * (self.y - self.y_old)[:, None]


def test_own_solver():
    def half(t, y):
        return y[0] - 0.5

    r = si.solve_ivp(lambda t, y: -y, (0, 2), [1.0], method=Euler, events=half, dense_output=True, h=1e-3)
    assert r.success
    assert 2001 <= len(r.t) <= 2002  # for rounding
    assert r.nfev == len(r.t) - 1
    assert r.y[0, -1] == pytest.approx(math.exp(-2), abs=1e-3)
    assert float(r.t_events[0][0]) == pytest.approx(math.log(2), abs=1e-3)
    assert float(r.sol(1.0)[0]) == pytest.approx(math.exp(-1), abs=1e-3)
    r = si.solve_ivp(lambda t, y: -y, (2, 0), [1.0], method=Euler, t_eval=[2, 1, 0], h=1e-3)
    np.testing.assert_allclose(np.asarray(r.y[0]), np.exp([0, 1, 2]), rtol=2e-3)
    r = si.solve_ivp(lambda t, y: y * math.nan, (0, 1), [1.0], method=Euler)
    assert (r.status, r.message) == (-1, "not finite")
    with pytest.raises(ValueError, match="method"):
        si.solve_ivp(lambda t, y: -y, (0, 1), [1.0], method=int)


GRID = r"""
import itertools, math, warnings
import sciers.integrate as si
warnings.simplefilter("ignore")
bad = [0.0, -1.0, math.nan, math.inf, 1e-310, 1e308]
fine = (RuntimeError, ValueError, TypeError, OverflowError, MemoryError, ZeroDivisionError)
def f(t, y): return [-y[0], y[0] * y[1]]
def attempt(call):
    try: call()
    except fine: pass
for v, key in itertools.product(bad, ("t", "y", "rtol", "atol", "h0", "hmax", "hmin", "tcrit")):
    kw, t, y = {}, [0, 1], [1.0, 0.5]
    if key == "t": t = [0, v]
    elif key == "y": y = [1.0, v]
    elif key == "tcrit": kw = {"tcrit": [v]}
    else: kw = {key: v}
    attempt(lambda: si.odeint(f, y, t, tfirst=True, **kw))
for v, name in itertools.product(bad, ("vode", "zvode", "lsoda", "dopri5", "dop853")):
    for key in ("t", "y", "rtol", "atol", "first_step", "max_step"):
        t, y, kw = 1.0, [1.0, 0.5], {}
        if key == "t": t = v
        elif key == "y": y = [1.0, v]
        else: kw = {key: v}
        attempt(lambda: si.ode(f).set_integrator(name, **kw).set_initial_value(y, 0).integrate(t))
for v, key in itertools.product(bad, ("t", "y", "rtol", "atol", "first_step", "max_step", "min_step")):
    t, y, kw = 1.0, [1.0, 0.5], {}
    if key == "t": t = v
    elif key == "y": y = [1.0, v]
    else: kw = {key: v}
    if (key, v) == ("t", math.inf) or v == 1e308 and key == "t": continue  # goes on for ever, as in SciPy
    attempt(lambda: si.solve_ivp(f, (0, t), y, method="LSODA", **kw))
"""


def test_special_values_end():
    subprocess.run([sys.executable, "-c", GRID], check=True, timeout=60)


def test_sparse_jacobian():
    for m in (si, sp):
        with pytest.raises(ValueError, match="setting an array element with a sequence"):
            m.solve_ivp(lambda t, y: -1e3 * y, (0, 1), [1.0, 1], method="LSODA", jac=lambda t, y: csc_array(np.eye(2)))


@pytest.mark.parametrize("view", [np.asfortranarray, lambda a: np.repeat(a, 2, 0)[::2], lambda a: a.astype(int), lambda a: a.tolist()])
def test_layouts_of_jacobians(view):
    """Of all layouts and types that a function may give."""
    a = np.array([[-300.0, 2], [1, -1]])
    b = np.array([[0, 2.0], [-300, -1], [1, 0]])
    exact = scipy.linalg.expm(a) @ [1, 1]
    for name in ("vode", "zvode", "lsoda"):
        for jac, band in ((view(a), {}), (view(b), {"lband": 1, "uband": 1})):
            kw = {} if name == "lsoda" else {"method": "bdf"}
            r = si.ode(lambda t, y: a @ np.asarray(y), lambda t, y, jac=jac: jac)
            r.set_integrator(name, rtol=1e-8, atol=1e-10, nsteps=5000, **band, **kw).set_initial_value([1.0, 1])
            np.testing.assert_allclose(np.asarray(r.integrate(1)), exact, atol=1e-5)


def test_complex_values_for_real_y():
    """The imaginary part is not dropped in silence, neither of the function nor of its Jacobian."""
    def f(t, y):
        return [1j * y[0]]

    def real(t, y):
        return [-y[0]]

    for method in ("RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"):
        with pytest.raises(TypeError, match="complex"):
            si.solve_ivp(f, (0, 1), [1.0], method=method)
    with pytest.raises(TypeError, match="complex"):
        si.solve_ivp(real, (0, 1), [1.0], method="Radau", jac=lambda t, y: [[1j]])
    with pytest.raises(TypeError, match="complex"):
        si.odeint(f, [1.0], [0, 1], tfirst=True)
    for name in ("vode", "lsoda", "dopri5", "dop853"):
        with pytest.raises(TypeError, match="complex"):
            si.ode(f).set_integrator(name).set_initial_value([1.0], 0).integrate(1)
    with pytest.raises(TypeError, match="complex"):
        si.solve_bvp(lambda x, y: 1j * y, lambda a, b: a - 1, [0, 1], [[1.0, 1]])
    for name in ("zvode", "dopri5"):
        r = (si.ode if name == "zvode" else si.complex_ode)(f).set_integrator(name, rtol=1e-9, atol=1e-9)
        r = r.set_initial_value([1.0], 0) or r
        np.testing.assert_allclose(np.asarray(r.integrate(1)), np.exp([1j]), atol=1e-6)
