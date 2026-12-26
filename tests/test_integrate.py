"""``sciers.integrate`` against ``scipy.integrate``."""

import math
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.integrate as si
import scipy.integrate as sp

INF = math.inf
RNG = np.random.default_rng(7)


def same(a, b, rtol=1e-12, atol=1e-13):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


# Samples.


@pytest.mark.parametrize("name", ["trapezoid", "cumulative_trapezoid", "simpson", "cumulative_simpson"])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 9])
@pytest.mark.parametrize("dtype", ["f8", "f4", "c16", "i8"])
def test_samples(name, n, dtype):
    y = (RNG.normal(size=(3, n, 2)) * 9 + (4j * RNG.normal(size=(3, n, 2)) if dtype == "c16" else 0)).astype(dtype)
    f, g = getattr(si, name), getattr(sp, name)
    x = np.sort(RNG.normal(size=n))
    each = np.sort(RNG.normal(size=(3, n, 2)), axis=1)
    for kw in ({}, {"dx": 0.3}, {"x": x}, {"x": each}):
        if name == "cumulative_simpson" and n == 1:
            continue
        got, want = f(y, axis=1, **kw), g(y, axis=1, **kw)
        assert isinstance(got, nm.Array)
        if name == "cumulative_simpson" and "x" not in kw:
            # SciPy gives float64 here, but only for three samples or more.
            want = want.astype(got.dtype.str)
        same(got, want, rtol=1e-5 if dtype == "f4" else 1e-10, atol=1e-5 if dtype == "f4" else 1e-12)
    line = y[0, :, 0]
    if name != "cumulative_simpson" or n > 1:
        same(f(line, x=x), g(line, x=x), rtol=1e-5 if dtype == "f4" else 1e-10, atol=1e-5)


def test_cumulative_from():
    y = RNG.normal(size=(4, 6))
    same(si.cumulative_trapezoid(y, axis=0, initial=0), sp.cumulative_trapezoid(y, axis=0, initial=0))
    same(si.cumulative_simpson(y, axis=0, initial=2.0), sp.cumulative_simpson(y, axis=0, initial=2.0))
    dx, start = np.abs(RNG.normal(size=(1, 6))), RNG.normal(size=(1, 6))
    same(si.cumulative_simpson(y, axis=0, dx=dx, initial=start), sp.cumulative_simpson(y, axis=0, dx=dx, initial=start))


def test_sample_errors():
    y = np.arange(5.0)
    for m in (sp, si):
        with pytest.raises(ValueError, match="`initial` must be `None` or `0`"):
            m.cumulative_trapezoid(y, initial=1)
        with pytest.raises(ValueError, match="At least one point is required"):
            m.cumulative_trapezoid([])
        with pytest.raises(ValueError, match="length of x along axis must be the same as y"):
            m.simpson(y, x=np.arange(4.0))
        with pytest.raises(ValueError, match="shape of x must be 1-D or the same as y"):
            m.simpson(y, x=np.ones((1, 5)))
        with pytest.raises(ValueError, match="must be strictly increasing"):
            m.cumulative_simpson(y, x=np.zeros(5))
        with pytest.raises(ValueError, match="shape of `x` must be the same"):
            m.cumulative_simpson(y, x=np.arange(4.0))
        with pytest.raises(ValueError, match="`dx` must either be a scalar"):
            m.cumulative_simpson(y, dx=np.ones(5))
        with pytest.raises(ValueError, match="one plus a non-negative power of 2"):
            m.romb(np.ones(4))


def test_romb(capsys):
    x = np.linspace(0, 2, 17)
    y = np.stack([np.exp(-x), np.cos(x), x**3])
    same(si.romb(y, dx=x[1]), sp.romb(y, dx=x[1]))
    same(si.romb(y.T, dx=x[1], axis=0), sp.romb(y.T, dx=x[1], axis=0))
    same(si.romb(y * 1j, dx=x[1]), sp.romb(y * 1j, dx=x[1]))
    si.romb(y[0], dx=x[1], show=True)
    assert "Richardson Extrapolation Table" in capsys.readouterr().out


def test_fixed_rules():
    for n in (1, 2, 5, 12, 41):
        got, none = si.fixed_quad(lambda x: x**7 + 1, 0.5, 3, n=n)
        assert none is None
        assert float(got) == pytest.approx(float(sp.fixed_quad(lambda x: x**7 + 1, 0.5, 3, n=n)[0]), rel=1e-13)
    several = si.fixed_quad(lambda x, a: nm.stack([x, a * x]), 0, 2, args=(3,))[0]
    same(several, [2.0, 6.0])
    with pytest.raises(ValueError, match="finite limits"):
        si.fixed_quad(lambda x: x, 0, INF)
    for rn in [1, 2, 5, 10, 14, 15, 17, [0, 1, 2, 3], [0, 0.6, 2], [0, 0.9, 2.2, 3.1, 4]]:
        (w, e), (w2, e2) = si.newton_cotes(rn), sp.newton_cotes(rn if isinstance(rn, int) else np.asarray(rn))
        same(w, w2, rtol=1e-7)
        assert e == pytest.approx(e2, rel=1e-3)
    with pytest.raises(ValueError, match="must start at 0"):
        si.newton_cotes([0.1, 1])


# Functions.

INTEGRALS = [
    (math.sin, 0, 1, {}),
    (math.exp, 1, -2, {}),
    (lambda x: math.sqrt(x), 0, 1, {}),
    (lambda x: math.log(x), 0, 1, {}),
    (lambda x: 1 / math.sqrt(x), 0, 1, {"epsabs": 1e-11, "epsrel": 1e-11}),
    (lambda x: abs(x - 0.3) ** 0.5, 0, 1, {}),
    (lambda x: abs(x - 0.3) ** -0.5, 0, 1, {"limit": 200}),
    (lambda x: math.cos(50 * x) * x, 0, 7, {}),
    (lambda x: math.cos(100 * math.sin(x)), 0, math.pi, {"limit": 100}),
    (lambda x: float(x > 0.337), 0, 1, {}),
    (lambda x: 0.0, 0, 1, {}),
    (lambda x: 1 / x, 1e-9, 1, {"limit": 5}),
    (lambda x: 1 / x, 0, 1, {}),
    (lambda x: 1 / abs(x - 1 / 3), 0, 1, {}),
    (lambda x: math.sin(1 / x) / x if x else 0, 0, 1, {"limit": 80}),
    (lambda x: math.exp(-x * x), -INF, INF, {}),
    (lambda x: math.exp(-x), 0, INF, {}),
    (lambda x: math.exp(x), -INF, 1, {}),
    (lambda x: math.exp(x), 1, -INF, {}),
    (lambda x: 1 / (1 + x), 0, INF, {}),
    (lambda x: math.sin(x) / x, 1, INF, {}),
    (lambda x: math.log(x) / (1 + 100 * x * x), 0, INF, {"epsrel": 1e-3}),
    (lambda x: 1 / math.sqrt(abs(x)) / (1 + x * x), -INF, INF, {"limit": 99}),
    (lambda x: abs(x - 0.3) ** 0.5, 0, 1, {"points": [0.3]}),
    (lambda x: 1 / math.sqrt(abs((x - 1) * (x - 2))), 0, 3, {"points": [2, 1, 1, 5], "limit": 100}),
    (lambda x: x**3 * math.log(abs((x * x - 1) * (x * x - 2))), 0, 3, {"points": [1, math.sqrt(2)], "epsabs": 0}),
    (lambda x: math.floor(x), 3.5, 0, {"points": [1, 2, 3]}),
    (lambda x: math.sin(1 / (x - 0.4)) if x != 0.4 else 0, 0, 1, {"points": [0.4], "limit": 30}),
]


@pytest.mark.parametrize("i", range(len(INTEGRALS)))
def test_quad(i):
    f, a, b, kw = INTEGRALS[i]
    got, want = si.quad(f, a, b, full_output=1, **kw), sp.quad(f, a, b, full_output=1, **kw)
    assert len(got) == len(want)
    assert got[0] == pytest.approx(want[0], rel=1e-9, abs=1e-13)
    assert got[1] == pytest.approx(want[1], rel=1e-2, abs=1e-12)
    assert got[3:] == want[3:]
    ours, theirs = got[2], want[2]
    assert set(ours) == set(theirs)
    n = theirs["last"]
    assert (ours["neval"], ours["last"]) == (theirs["neval"], n)
    if n:
        assert ours["alist"].shape == theirs["alist"].shape
        same(np.sort(ours["alist"][:n]), np.sort(theirs["alist"][:n]))
        same(np.sort(ours["blist"][:n]), np.sort(theirs["blist"][:n]))
    if "pts" in theirs:
        same(ours["pts"], theirs["pts"])


def test_quad_warns():
    with pytest.warns(si.IntegrationWarning, match="maximum number of subdivisions"):
        si.quad(lambda x: 1 / x, 1e-9, 1, limit=5)
    with pytest.warns(si.IntegrationWarning, match="probably divergent"):
        si.quad(lambda x: x**-1.5, 0, 1)
    with pytest.warns(si.IntegrationWarning, match="Extremely bad integrand"):
        si.quad(lambda x: 1 / abs(x - 1 / 3), 0, 1)


def test_quad_arguments():
    assert si.quad(lambda x, a, b: a * x + b, 0, 2, args=(3, 1))[0] == pytest.approx(8)
    assert si.quad(lambda x, a: a, 0, 2, 5)[0] == pytest.approx(10)
    assert si.quad(math.sin, 2, 2) == (0.0, 0.0)
    value, error, info = si.quad(math.sin, 2, 2, full_output=1)
    assert (value, error, info["neval"], info["last"]) == (0, 0, 0, 0)
    assert np.isnan(np.asarray(info["alist"])).all()
    got = si.quad(lambda x: complex(x, x * x), 0, 3, complex_func=True)
    assert got[0] == pytest.approx(4.5 + 9j)
    assert set(si.quad(lambda x: complex(x, 1), 0, 3, complex_func=True, full_output=1)[2]) == {"real", "imag"}
    # An array with one element is a number, and so is one of NumPy.
    assert si.quad(lambda x: np.asarray([x]), 0, 1)[0] == pytest.approx(0.5)
    assert si.quad(np.sin, 0, 1)[0] == pytest.approx(1 - math.cos(1))


def test_quad_errors():
    for m in (sp, si):
        with pytest.raises(ZeroDivisionError):
            m.quad(lambda x: 1 / 0, 0, 1)
        with pytest.raises(ValueError, match="'epsrel' must be greater"):
            m.quad(math.sin, 0, 1, epsabs=0, epsrel=1e-15)
        with pytest.raises(ValueError, match="at least one subinterval"):
            m.quad(math.sin, 0, 1, limit=0)
        with pytest.raises(ValueError, match="cannot be used with break points"):
            m.quad(math.sin, 0, INF, points=[1])
        with pytest.raises(ValueError, match="must be less than subinterval limit"):
            m.quad(math.sin, 0, 1, points=[0.1, 0.2, 0.3], limit=3)
    with pytest.raises(NotImplementedError, match="weight"):
        si.quad(math.sin, 0, 1, weight="cos", wvar=2)


def test_several_variables():
    cases = [
        ("dblquad", (lambda y, x: x * y * y, 0, 2, lambda x: 0, lambda x: x)),
        ("dblquad", (lambda y, x, a: a * math.exp(-x * x - y * y), -INF, INF, -INF, INF, (3,))),
        ("tplquad", (lambda z, y, x: x + y * z, 1, 2, lambda x: x, lambda x: 2 * x, lambda x, y: x - y, lambda x, y: x + y)),
        ("tplquad", (lambda z, y, x, t: x + t * z, 1, 2, 0, 1, 0, lambda x, y: y, (2.5,))),
    ]
    for name, args in cases:
        got, want = getattr(si, name)(*args), getattr(sp, name)(*args)
        assert got[0] == pytest.approx(want[0], rel=1e-10)
        assert got[1] == pytest.approx(want[1], rel=1e-2, abs=1e-13)

    def f(x0, x1, x2):
        return x0 * x0 + x1 * x2 + (1 if x0 - 0.2 * x2 - 0.5 > 0 else 0)

    ranges = [[0, 1], lambda x2: [0, 1 + x2], (0.1, 0.8)]
    opts = [lambda x1, x2: {"points": [0.2 * x2 + 0.5]}, {}, {"epsabs": 1e-6}]
    got, want = (m.nquad(f, ranges, opts=opts, full_output=True) for m in (si, sp))
    assert got[0] == pytest.approx(want[0], rel=1e-10)
    assert got[2] == want[2]


# Differential equations.


def decay(t, y):
    return [-0.5 * y[0]]


def pendulum(t, y):
    return [y[1], -math.sin(float(y[0])) - 0.1 * float(y[1])]


def rational(t, y):
    return [y[1] / t, y[1] * (y[0] + 2 * y[1] - 1) / (t * (y[0] - 1))]


def van_der_pol(t, y):
    return [y[1], 50 * ((1 - y[0] ** 2) * y[1]) - y[0]]


def robertson(t, y):
    a, b, c = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
    return [-a + b, a - b - c, c]


def swirl(t, y):
    return [(0.3j - 0.1) * y[0] + y[1], -y[0] * t]


PROBLEMS = {
    "decay": (decay, (0, 8), [2.0, ]),
    "pendulum": (pendulum, (0, 20), [1.0, 0.5]),
    "backwards": (rational, (9, 5), [1 / 3, 2 / 9]),
    "van der pol": (van_der_pol, (0, 60), [2.0, 0.0]),
    "robertson": (robertson, (0, 1e3), [1.0, 0.0, 0.0]),
    "complex": (swirl, (0, 4), [1 + 1j, 0.5]),
}
METHODS = ["RK23", "RK45", "DOP853", "Radau", "BDF"]


def both(f, span, y0, events=None, tol=1e-6, **kw):
    """The results of sciers and of SciPy, which must take the same steps.

    Their length depends on error estimates that are mostly rounding if the tolerance is small, so that a change of the
    last bit of ``y0`` moves the steps of SciPy itself by up to 1e-2; ``tol`` allows for that.
    """
    got = si.solve_ivp(f, span, y0, events=events, **kw)
    want = sp.solve_ivp(f, span, y0, events=events, **kw)
    for key in ("status", "message", "success", "nfev", "njev", "nlu"):
        assert got[key] == want[key], key
    same(got.t, want.t, rtol=tol, atol=tol)
    if tol > 1e-3:
        return got, want
    same(got.y, want.y, rtol=tol, atol=tol)
    if events is not None:
        for a, b in zip(got.t_events + got.y_events, want.t_events + want.y_events, strict=True):
            same(a, b, rtol=tol, atol=tol)
    if kw.get("dense_output"):
        t = np.linspace(*span, 23)
        same(got.sol(t), want.sol(t), rtol=tol, atol=tol)
        same(got.sol(t[::-1]), want.sol(t[::-1]), rtol=tol, atol=tol)
        same(got.sol(t[3]), want.sol(t[3]), rtol=tol, atol=tol)
    return got, want


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", PROBLEMS)
@pytest.mark.parametrize("rtol", [1e-3, 1e-7])
def test_ivp(method, name, rtol):
    f, span, y0 = PROBLEMS[name]
    if name == "complex" and method == "Radau":
        with pytest.raises(ValueError, match="complex"):
            si.solve_ivp(f, span, y0, method=method)
        return
    if name == "robertson" and method not in ("Radau", "BDF"):
        span = (0, 0.05)
    tol = 1e-4
    if name == "van der pol" and rtol < 1e-3:
        span, tol = (0, 0.5), 1e-2
    both(f, span, y0, method=method, rtol=rtol, atol=rtol * 1e-3, dense_output=True, tol=tol)
    both(f, span, y0, method=method, rtol=rtol, t_eval=np.linspace(*span, 11), max_step=abs(span[1] - span[0]) / 9.5,
         tol=tol)
    if rtol == 1e-3:
        both(f, span, y0, method=method, first_step=0.01, t_eval=np.linspace(*span, 7)[1:4], dense_output=True, tol=tol)


@pytest.mark.parametrize("method", ["Radau", "BDF"])
def test_ivp_jacobian(method):
    a = np.array([[-3.0, 1.0, 0.0], [2.0, -90.0, 4.0], [0.0, 1.0, -0.2]])
    span, y0 = (0, 5), [1.0, 2.0, 3.0]
    both(lambda t, y: a @ np.asarray(y), span, y0, method=method, jac=a)
    both(lambda t, y: a @ np.asarray(y), span, y0, method=method, jac=lambda t, y: a)
    both(lambda t, y: a @ np.asarray(y), span, y0, method=method, vectorized=True)
    both(lambda t, y, k: k * (a @ np.asarray(y)), span, y0, method=method, jac=lambda t, y, k: k * a, args=(0.5,))
    for m in (sp, si):
        with pytest.raises(ValueError, match="`jac` is expected to have shape"):
            m.solve_ivp(lambda t, y: a @ np.asarray(y), span, y0, method=method, jac=a[:2])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("back", [False, True])
def test_ivp_events(method, back):
    def event(index, value, terminal=None, direction=0):
        def f(t, y):
            return y[index] - value

        f.terminal, f.direction = terminal, direction
        return f

    span = (15, 0) if back else (0, 15)
    several = [event(0, 0), event(0, 0.3, direction=1), event(1, 0, direction=-1)]
    for dense_output in (False, True):
        kw = {"method": method, "dense_output": dense_output, "tol": 1e-3}
        both(pendulum, span, [1.0, 0.0], events=several, **kw)
        got, _ = both(pendulum, span, [1.0, 0.0], events=[*several, event(0, 0, terminal=2)], **kw)
        assert got.status == 1
        both(pendulum, span, [1.0, 0.0], events=event(0, 0, terminal=True), t_eval=np.linspace(*span, 90), **kw)


@pytest.mark.parametrize("method", METHODS)
def test_solver_classes(method):
    ours, theirs = (getattr(m, method)(pendulum, 0, [1.0, 0.5], 3, rtol=1e-5) for m in (si, sp))
    assert ours.step_size is None
    with pytest.raises(RuntimeError, match="after a successful step"):
        ours.dense_output()
    while theirs.status == "running":
        assert ours.step() is theirs.step() is None
        for key in ("status", "nfev", "njev", "nlu", "n", "direction", "t_bound"):
            assert getattr(ours, key) == getattr(theirs, key), key
        assert ours.t == pytest.approx(theirs.t, rel=1e-6)
        assert ours.step_size == pytest.approx(theirs.step_size, rel=1e-5)
        same(ours.y, theirs.y, rtol=1e-6)
        between = (theirs.t + theirs.t_old) / 2
        same(ours.dense_output()(between), theirs.dense_output()(between), rtol=1e-6)
    with pytest.raises(RuntimeError, match="Attempt to step"):
        ours.step()


def test_ivp_failure():
    def blow_up(t, y):
        return y * y

    for method in METHODS:
        for m in (sp, si):
            r = m.solve_ivp(blow_up, (0, 3), [1.0], method=method, rtol=1e-6)
            assert r.status == -1
            assert not r.success
            assert "spacing between numbers" in r.message
            assert float(r.t[-1]) == pytest.approx(1, abs=1e-3)


def test_ivp_small():
    for method in METHODS:
        both(lambda t, y: [], (0, 3), [], method=method, dense_output=True)
        both(decay, (2, 2), [1.0], method=method, dense_output=True)
        both(lambda t, y: np.zeros(3), (0, 10), np.ones(3), method=method, rtol=1e-5)


def test_ivp_arguments():
    r = si.solve_ivp(lambda t, y, a, b: a * y + b, (0, 1), [1, 2], args=(-1, 0.5), rtol=1e-9)
    want = 0.5 + (np.array([1, 2]) - 0.5) * math.exp(-1)
    np.testing.assert_allclose(np.asarray(r.y)[:, -1], want, rtol=1e-6)
    # What a function does to its arguments changes nothing.

    def rude(t, y):
        f = -y
        y[:] = 99
        return f

    def event(t, y):
        g = float(y[0]) - 0.5
        y[:] = 99
        return g

    r = si.solve_ivp(rude, (0, 1), [1.0], events=event, rtol=1e-8)
    assert float(r.y[0, -1]) == pytest.approx(math.exp(-1), rel=1e-6)
    assert float(r.t_events[0][0]) == pytest.approx(math.log(2), rel=1e-6)
    both(pendulum, (0, 5), [1.0, 0.0], rtol=[1e-3, 1e-6], atol=[1e-5, 1e-6])


def test_ivp_errors():
    for m in (sp, si):
        with pytest.raises(ValueError, match="`method` must be one of"):
            m.solve_ivp(decay, (0, 1), [1.0], method="euler")
        with pytest.raises(ValueError, match="not within `t_span`"):
            m.solve_ivp(decay, (0, 1), [1.0], t_eval=[0, 2])
        with pytest.raises(ValueError, match="not properly sorted"):
            m.solve_ivp(decay, (0, 1), [1.0], t_eval=[0.5, 0.2])
        with pytest.raises(ValueError, match="must be 1-dimensional"):
            m.solve_ivp(decay, (0, 1), [[1.0]])
        with pytest.raises(ValueError, match="must be finite"):
            m.solve_ivp(decay, (0, 1), [math.nan])
        with pytest.raises(ValueError, match="`first_step` must be positive"):
            m.solve_ivp(decay, (0, 1), [1.0], first_step=-1)
        with pytest.raises(ValueError, match="`first_step` exceeds bounds"):
            m.solve_ivp(decay, (0, 1), [1.0], first_step=5)
        with pytest.raises(ValueError, match="`max_step` must be positive"):
            m.solve_ivp(decay, (0, 1), [1.0], max_step=0)
        with pytest.raises(ValueError, match="`atol` has wrong shape"):
            m.solve_ivp(decay, (0, 1), [1.0], atol=[1, 2])
        with pytest.raises(ValueError, match="`atol` must be positive"):
            m.solve_ivp(decay, (0, 1), [1.0], atol=-1)
        with pytest.raises(ZeroDivisionError):
            m.solve_ivp(lambda t, y: 1 / 0, (0, 1), [1.0])
        with pytest.raises(TypeError, match="cannot be unpacked"):
            m.solve_ivp(decay, (0, 1), [1.0], args=3)
        with pytest.warns(UserWarning, match="have no effect for a chosen solver: `jac`"):
            m.solve_ivp(decay, (0, 1), [1.0], jac=1)
        with pytest.warns(UserWarning, match="element of `rtol` is too small"):
            m.solve_ivp(decay, (0, 1), [1.0], rtol=1e-20)
    with pytest.raises(NotImplementedError, match="LSODA"):
        si.solve_ivp(decay, (0, 1), [1.0], method="LSODA")


def test_results_are_ours():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = si.solve_ivp(decay, (0, 1), [1.0], dense_output=True, events=lambda t, y: y[0] - 0.9)
    for x in (r.t, r.y, r.t_events[0], r.y_events[0], r.sol(0.5), r.sol([0.1, 0.2]), r.sol.ts):
        assert isinstance(x, nm.Array)


def test_trapezoid_leaves_out_the_hidden_steps():
    values, hidden = np.arange(13.0) ** 2, np.arange(13) % 5 == 4
    y = nm.ma.array(values.tolist(), mask=hidden.tolist())
    theirs = np.ma.array(values, mask=hidden)
    x = nm.arange(13.0) / 2
    assert float(si.trapezoid(y)) == sp.trapezoid(theirs)
    assert float(si.trapezoid(y, x)) == sp.trapezoid(theirs, np.arange(13.0) / 2)
    assert float(si.trapezoid(y, dx=0.5)) == sp.trapezoid(theirs, dx=0.5)
    assert float(si.trapezoid(nm.asarray(values.tolist()), nm.ma.array(np.arange(13.0).tolist(), mask=hidden.tolist()))) \
        == sp.trapezoid(values, np.ma.array(np.arange(13.0), mask=hidden))
    rows = si.trapezoid(nm.ma.stack([y, y]).T, axis=0)
    nm.testing.assert_allclose(rows, nm.asarray([sp.trapezoid(theirs)] * 2))
