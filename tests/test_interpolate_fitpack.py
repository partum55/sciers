"""The splines of FITPACK of one and two variables that choose their knots, against ``scipy.interpolate``."""

import os
import pathlib
import pickle
import subprocess
import sys
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.interpolate as si
import scipy.interpolate as sp

RNG = np.random.default_rng(0)
X, Y = RNG.random((2, 200))
Z = np.sin(4 * X) * np.cos(3 * Y) + 0.05 * RNG.normal(size=200)
GX, GY = np.sort(RNG.random(30)), np.sort(RNG.random(25))
GRID = np.sin(5 * GX)[:, None] * np.cos(4 * GY) + 0.02 * RNG.normal(size=(30, 25))
THETA, PHI = np.arccos(RNG.uniform(-1, 1, 200)), RNG.uniform(0, 2 * np.pi, 200)
R = (np.cos(THETA) + 0.5 * np.sin(THETA) * np.cos(PHI) + 0.3 * np.sin(2 * PHI) * np.sin(THETA) ** 2
     + 0.02 * RNG.normal(size=200))
T = np.linspace(0, 2 * np.pi, 60)
WAVE = np.sin(T) + 0.1 * RNG.normal(size=60)
WAVE[-1] = WAVE[0]


def close(ours, theirs, tol=1e-6):
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours, theirs, rtol=tol, atol=tol)


def quiet(f, *args, **kwargs):
    """The result and the kinds of warnings."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = f(*args, **kwargs)
    return out, [w.category for w in seen]


def both(name, *args, **kwargs):
    ours, theirs = (quiet(getattr(m, name), *args, **kwargs) for m in (si, sp))
    assert ours[1] == theirs[1]
    return ours[0], theirs[0]


def same_error(f):
    with pytest.raises(Exception) as theirs:
        f(sp)
    with pytest.raises(theirs.type) as ours:
        f(si)
    return str(ours.value), str(theirs.value)


def check(a, b, x, y, tol=1e-6):
    """That two surfaces agree, with all that they give."""
    for ours, theirs in zip(a.get_knots(), b.get_knots(), strict=True):
        close(ours, theirs, tol)
    close(a.get_coeffs(), b.get_coeffs(), 100 * tol)
    close(a.get_residual(), b.get_residual(), tol)
    assert a.degrees == b.degrees
    # Outside too.
    gx, gy = np.sort(np.append(x[:9], [-0.2, 1.1] if x.max() < 2 else [])), np.sort(y[:7])
    close(a(gx, gy), b(gx, gy), tol)
    close(a.ev(x[:12], y[:12]), b.ev(x[:12], y[:12]), tol)
    close(a(x[:4, None], y[:5], grid=False), b(x[:4, None], y[:5], grid=False), tol)
    for d in ((1, 0), (0, 1), (2, 1)):
        if d[0] < a.degrees[0] and d[1] < a.degrees[1]:
            names = {"dx": d[0], "dy": d[1]} if hasattr(a, "integral") else {"dtheta": d[0], "dphi": d[1]}
            close(a(gx, gy, **names), b(gx, gy, **names), 1000 * tol)
            p, q = a.partial_derivative(*d), b.partial_derivative(*d)
            close(p.get_coeffs(), q.get_coeffs(), 1e4 * tol)
            close(p(gx, gy), q(gx, gy), 1e4 * tol)
            with pytest.raises(AttributeError):
                p.get_residual()
    if hasattr(a, "integral"):
        for box in ((0.1, 0.8, 0.2, 0.9), (-1, 2, -1, 2), (0.5, 0.2, 0, 1)):
            close(a.integral(*box), b.integral(*box), tol)


@pytest.mark.parametrize("s", [0.01, 0.3, 0.5, 1, 10, 200, None])
def test_smooth_surface(s):
    check(*both("SmoothBivariateSpline", X, Y, Z, s=s), X, Y)


@pytest.mark.parametrize(("kx", "ky"), [(1, 1), (2, 3), (5, 4), (1, 3)])
def test_degrees_of_surfaces(kx, ky):
    w = RNG.uniform(0.5, 2, 200)
    check(*both("SmoothBivariateSpline", X, Y, Z, w, [-0.1, 1.1, 0, 1], kx, ky, 0.6), X, Y)
    check(*both("LSQBivariateSpline", X, Y, Z, [0.4], [0.3, 0.6], w, [0, 1, 0, 1], kx, ky), X, Y)
    for s in (0, 0.2, 0.3):
        check(*both("RectBivariateSpline", GX, GY, GRID, kx=kx, ky=ky, s=s), X, Y)


def test_deficient_surfaces():
    """Panels without points: the smallest coefficients."""
    x, y = X * 0.5, Y
    check(*both("LSQBivariateSpline", x, y, Z, [0.3, 0.7, 0.8], [0.5], bbox=[0, 1, 0, 1]), X, Y)
    # Without bounds the rectangle comes from the knots.
    check(*both("LSQBivariateSpline", x + 1, y + 1, Z, [1.3, 1.45], [1.5]), X + 1, Y + 1, 1e-4)
    line = np.linspace(0, 1, 50)
    a, b = both("SmoothBivariateSpline", line, line, line**2, s=1e-3)
    close(a.ev(line, line), b.ev(line, line), 1e-3)


@pytest.mark.parametrize("s", [0, 0.01, 0.1, 0.25, 0.3, 1, 100])
def test_grids(s):
    check(*both("RectBivariateSpline", GX, GY, GRID, s=s), X, Y)
    check(*both("RectBivariateSpline", GX, GY, GRID, [-0.5, 1.5, 0, 1], s=s), X, Y)


@pytest.mark.parametrize("s", [0.05, 0.07, 0.1, 1, 10, 100, 1000])
def test_sphere(s):
    check(*both("SmoothSphereBivariateSpline", THETA, PHI, R, s=s), THETA, PHI, 1e-5)


def test_sphere_with_knots():
    a, b = both("LSQSphereBivariateSpline", THETA, PHI, R, [1, 2], [1.5, 3, 4.5])
    check(a, b, THETA, PHI)
    # One value at each pole, and derivatives that go on through it.
    phi = np.linspace(0, 2 * np.pi, 9)
    assert np.ptp(np.asarray(a(0, phi))) < 1e-12
    assert np.ptp(np.asarray(a(np.pi, phi))) < 1e-12
    slopes = np.asarray(a(0, phi, dtheta=1))[0]
    assert np.abs(slopes[:4] + slopes[4:8]).max() < 0.02


POLES = [{}, {"pole_continuity": True}, {"pole_continuity": (True, False), "pole_values": (1.0, -1.0)},
         {"pole_continuity": True, "pole_values": (1.0, -1.0), "pole_exact": True},
         {"pole_continuity": True, "pole_values": (1.0, None), "pole_flat": True}, {"pole_values": 0.5, "pole_exact": (True, False)}]
SPHERE = """
import pickle, sys
import scipy.interpolate as sp
calls = pickle.load(sys.stdin.buffer)
out = [sp.RectSphereBivariateSpline(*args, **kwargs) for args, kwargs in calls]
sys.stdout.buffer.write(pickle.dumps(out))
"""


def scipy_spheres(calls):
    # SciPy 1.18 reads memory that it has not set: many of its calls give NaN or another spline in a process that has used
    # its memory before. The C library sets it to 0 for this variable.
    done = subprocess.run([sys.executable, "-c", SPHERE], input=pickle.dumps(calls), capture_output=True, check=True,
                          env={**os.environ, "MALLOC_PERTURB_": "255"}, cwd=pathlib.Path(__file__).parent)
    return pickle.loads(done.stdout)


def test_grids_on_the_sphere():
    u, v = np.linspace(0, np.pi, 12)[1:-1], np.linspace(0, 2 * np.pi, 15)[:-1]
    calls = []
    for noise in RNG.normal(size=(5, 10, 14)):
        r = np.cos(u)[:, None] + 0.5 * np.sin(u)[:, None] * np.cos(v) + 0.01 * noise
        calls += [((u, v, r), {"s": s, **poles}) for s in (0, 0.005, 0.01, 0.02, 0.1, 1, 100) for poles in POLES]
    never = 0
    for call, b in zip(calls, scipy_spheres(calls), strict=True):
        args, kwargs = call
        a = si.RectSphereBivariateSpline(*args, **kwargs)
        # SciPy now and then reads memory that was never set, and then ignores ``s``; it has to agree in one of a few runs.
        for attempt in range(6):
            try:
                check(a, b, THETA, PHI, 1e-4)
                break
            except AssertionError:
                if attempt == 5:
                    # On some machines it always does. What it ignored, ours has to keep to.
                    never += 1
                    assert b.get_residual() == 0 < kwargs["s"] and a.get_residual() <= 1.001 * kwargs["s"]
                    break
                b = scipy_spheres([call])[0]
        if kwargs.get("pole_exact") is True:
            close(a(0, v), np.ones((1, 14)))
    assert never < len(calls) / 2


def test_surface_errors():
    grid = np.ones((6, 6))
    x = np.arange(6.0)
    for f in (lambda m: m.SmoothBivariateSpline(X, Y, Z[1:]), lambda m: m.SmoothBivariateSpline(X, Y, Z, w=-Z),
              lambda m: m.SmoothBivariateSpline(X[:9], Y[:9], Z[:9]), lambda m: m.SmoothBivariateSpline(X, Y, Z, s=-1),
              lambda m: m.SmoothBivariateSpline(X, Y, Z, bbox=[0, 1]), lambda m: m.SmoothBivariateSpline(X, Y, Z, eps=0),
              lambda m: m.RectBivariateSpline(x[::-1], x, grid), lambda m: m.RectBivariateSpline(x, x, grid[1:]),
              lambda m: m.RectBivariateSpline(x, x, grid, s=-1), lambda m: m.RectBivariateSpline(x, x, grid)(x[::-1], x),
              lambda m: m.RectBivariateSpline(x, x, grid).partial_derivative(3, 0),
              lambda m: m.RectBivariateSpline(x, x, grid)(1, 1, dx=3),
              lambda m: m.SmoothSphereBivariateSpline(-THETA, PHI, R), lambda m: m.SmoothSphereBivariateSpline(THETA, PHI, R, s=-1),
              lambda m: m.LSQSphereBivariateSpline(THETA, PHI, R, [4], [1]),
              lambda m: m.RectSphereBivariateSpline([0, 1], [0, 1], grid[:2, :2]),
              lambda m: m.RectSphereBivariateSpline([1, 2], [0, 1], grid[:2, :2], pole_flat=True)):
        ours, theirs = same_error(f)
        assert ours == theirs
    # What SciPy lets through with a warning, or as numbers without a sense.
    for bad in (np.nan, np.inf):
        z = GRID.copy()
        z[3, 4] = bad
        with pytest.raises(ValueError):
            si.RectBivariateSpline(GX, GY, z)
        with pytest.raises(ValueError):
            si.SmoothBivariateSpline(X, Y, np.append(Z[1:], bad))
    with pytest.raises(ValueError):
        si.SmoothBivariateSpline(X, Y, Z, w=np.arange(200) > 5)
    with pytest.raises(MemoryError):
        si.RectBivariateSpline(x, x, grid)(np.linspace(0, 1, 10**7), np.linspace(0, 1, 10**7))
    a = si.RectBivariateSpline(x, x, grid)
    assert a([], x).shape == (0, 6)
    assert a([], [], grid=False).shape == (0,)
    assert np.isnan(np.asarray(a(np.nan, 1, grid=False)))


def test_bisplrep():
    def check(ours, theirs, tol=1e-6):
        for a, b in zip(ours[0], theirs[0], strict=True):
            close(a, b, tol)
        close(ours[1], theirs[1], tol)
        assert ours[2] == theirs[2]

    for kwargs in ({}, {"s": 0.5}, {"s": 1, "kx": 2, "ky": 4}, {"s": 0.3, "nxest": 10, "nyest": 10}, {"s": 0, "kx": 1, "ky": 1}):
        check(*both("bisplrep", X, Y, Z, full_output=1, **kwargs), 1e-3 if kwargs.get("s") == 0 else 1e-5)
    t = np.r_[[0] * 4, 0.5, [1] * 4]
    # SciPy 1.18 raises an error or crashes for ``task=-1``, so this is against its class.
    ours = si.bisplrep(X, Y, Z, xb=0, xe=1, yb=0, ye=1, task=-1, tx=t, ty=t, full_output=1)
    lsq = sp.LSQBivariateSpline(X, Y, Z, [0.5], [0.5], bbox=[0, 1, 0, 1])
    close(ours[0][2], lsq.get_coeffs())
    close(ours[1], lsq.get_residual())
    theirs = [[t, t, lsq.get_coeffs(), 3, 3]]
    for args in ((GX, GY), (0.5, GY), (GX, 0.5), (0.5, 0.5)):
        close(si.bisplev(*args, ours[0]), sp.bisplev(*args, theirs[0]))
        close(si.bisplev(*args, ours[0], 1, 2), sp.bisplev(*args, theirs[0], 1, 2), 1e-4)
    # From the knots of the call before, which SciPy 1.18 cannot.
    first = si.bisplrep(X, Y, Z, s=1)
    second, fp, ier, _ = si.bisplrep(X, Y, Z, s=0.5, task=1, full_output=1)
    assert ier == 0
    assert abs(fp - 0.5) < 6e-4
    assert set(first[0].tolist()) <= set(second[0].tolist())
    for f in (lambda m: m.bisplrep(X, Y, Z[1:]), lambda m: m.bisplrep(X, Y, Z, task=-1), lambda m: m.bisplrep(X, Y, Z, kx=6),
              lambda m: m.bisplev(0, 0, theirs[0], dx=3), lambda m: m.bisplev([1, 0], 0, theirs[0])):
        same_error(f)


def check_spline(ours, theirs, tol=1e-6):
    (a, *rest), (b, *others) = ours, theirs
    if len(rest) and isinstance(a[0], list):  # with parameters
        close(a[1], b[1])
        a, b = a[0], b[0]
        a, b = (a[0], np.stack([np.asarray(c) for c in a[1]])), (b[0], np.stack(b[1]))
    close(a[0], b[0], tol)
    close(a[1], b[1], 100 * tol)
    close(rest[0], others[0], tol)
    assert rest[1] == others[1]


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_periodic_fits(k):
    for s in (0, 1e-3, 0.1, 0.4, 0.5, 1, 5, 100):
        check_spline(*both("splrep", T, WAVE, per=1, k=k, s=s, full_output=1))
        curve = [WAVE, np.cos(T)]
        check_spline(*both("splprep", curve, per=1, k=k, s=s, full_output=1))
        check_spline(*both("splprep", curve, w=RNG.uniform(0.5, 2, 60), per=1, k=k, s=s, nest=30, full_output=1))
    for t in ([1, 2, 4], [3], np.arange(0.5, 6, 0.7)):
        check_spline(*both("splrep", T, WAVE, per=1, k=k, t=t, full_output=1))
    (t, c, _), fp, _, _ = si.splrep(T, WAVE, per=1, k=k, s=0.5, full_output=1)
    ends = [np.asarray(si.splev([T[0], T[-1]], (t, c, k), der)) for der in range(k)]
    assert max(abs(a - b) for a, b in ends) < 1e-9 * max(np.abs(ends).max(), 1)
    assert abs(((np.asarray(si.splev(T[:-1], (t, c, k))) - WAVE[:-1]) ** 2).sum() - fp) < 1e-9


def test_task_1():
    """Goes on from the knots of the call before. SciPy 1.18 raises ``UnboundLocalError``."""
    for per in (0, 1):
        a = si.splrep(T, WAVE, s=1, per=per)
        b, fp, ier, _ = si.splrep(T, WAVE, s=0.3, per=per, task=1, full_output=1)
        assert ier == 0
        assert abs(fp - 0.3) < 4e-4
        assert set(a[0][4:-4].tolist()) <= set(b[0].tolist())
        (a, _), (b, _) = si.splprep([WAVE, T % 6], s=1, per=per), si.splprep([WAVE, T % 6], s=0.5, per=per, task=1)
        assert len(b[0]) >= len(a[0])
    # With other data it starts anew.
    a, b = si.splrep(T[:40], WAVE[:40], s=0.3, task=1), si.splrep(T[:40], WAVE[:40], s=0.3)
    close(a[0], b[0])


def test_nest():
    check_spline(*both("splprep", [WAVE, np.cos(T)], s=1e-3, nest=12, full_output=1))
    check_spline(*both("splprep", [WAVE, np.cos(T)], s=0.1, nest=0, full_output=1))
    both("splprep", [WAVE, np.cos(T)], s=1e-3, nest=12)


@pytest.mark.parametrize("bc_type", [None, "periodic"])
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_make_splrep(k, bc_type):
    how = {"k": k, "bc_type": bc_type}
    w = RNG.uniform(0.5, 2, 60)
    w[-1] = w[0]
    for s in (0, 1e-3, 0.1, 0.4, 1, 100):
        for more in ({}, {"w": w}, {"nest": 15}) if s else ({},):
            # SciPy 1.18 stops at ``nest`` knots before it makes those outside repeat, which gives a jump at the ends.
            jump = bc_type is not None and more == {"nest": 15}
            (a, seen), (b, theirs) = (quiet(m.make_splrep, T, WAVE, s=s, **how, **more) for m in (si, sp))
            assert jump or seen == theirs
            assert a.extrapolate == b.extrapolate
            inner = slice(k, -k) if jump else slice(None)
            close(a.t[inner], b.t[inner])
            if jump:
                for nu in range(k):
                    close(a(T[0], nu), a(T[-1], nu))
            else:
                close(a.c, b.c, 1e-4)
            a, b = ([np.asarray(t) for t in m.generate_knots(T, WAVE, s=s, **how, **more)] for m in (si, sp))
            assert len(a) == len(b)
            for t, u in zip(a, b, strict=True):
                close(t[inner], u[inner])
        (a, u), (b, v) = both("make_splprep", [WAVE, np.cos(T)], s=s, **how)
        close(u, v)
        close(a.t, b.t)
        close(a.c, b.c, 1e-4)
        close(a(0.3), b(0.3))
        assert (a.axis, a.extrapolate) == (b.axis, b.extrapolate)
    t = np.asarray(si.make_splrep(T, WAVE, s=0.4, **how).t)
    a, b = both("make_splrep", T, WAVE, s=0.6, t=t, **how)
    close(a.c, b.c, 1e-4)


def test_make_splrep_errors():
    for f in (lambda m: m.make_splrep(T, WAVE, s=0, nest=9), lambda m: m.make_splrep(T, WAVE, s=1, nest=5),
              lambda m: m.make_splrep(T, WAVE, s=-1), lambda m: m.make_splrep(T, WAVE, s=1, w=-T),
              lambda m: m.make_splrep(T, WAVE, s=1, w=T * 0), lambda m: m.make_splrep(T[::-1], WAVE, s=1),
              lambda m: m.make_splrep(T, WAVE[1:], s=1), lambda m: m.make_splrep(T, T, s=1, bc_type="periodic"),
              lambda m: m.make_splrep(T, WAVE, s=1, bc_type="natural"), lambda m: list(m.generate_knots(T, WAVE, s=0, nest=9)),
              lambda m: m.make_splrep(T, WAVE, s=1, t=[0, 1, 2]), lambda m: m.make_splrep(T, WAVE * np.nan, s=1),
              lambda m: m.make_splrep(T, WAVE, s=1, t=np.zeros(10))):
        same_error(f)


def test_splinef2d():
    xi = RNG.uniform(-0.2, 1.2, (4, 5, 2))
    grid = np.linspace(0, 1, 9), np.linspace(0, 1, 7)
    v = np.sin(np.add.outer(*grid))
    a, b = both("interpn", grid, v, xi, "splinef2d", bounds_error=False, fill_value=-7)
    close(a, b)
    for f in (lambda m: m.interpn(grid, v, xi, "splinef2d"), lambda m: m.interpn(grid, v[..., None], xi, "splinef2d"),
              lambda m: m.interpn(grid, v, xi, "splinef2d", False, None)):
        same_error(f)


def test_types_and_order():
    x, y, z = (a.astype(np.float32) for a in (X, Y, Z))
    a = si.SmoothBivariateSpline(x, y, z, s=0.5)
    assert a(GX, GY).dtype == nm.float64
    # The order of scattered points does not matter.
    i = RNG.permutation(200)
    close(a(GX, GY), si.SmoothBivariateSpline(x[i], y[i], z[i], s=0.5)(GX, GY), 1e-6)
    # Copies count as weights do.
    twice = np.append(np.arange(200), np.arange(200))
    b = si.SmoothBivariateSpline(x[twice], y[twice], z[twice], s=1.0)
    close(a(GX, GY), b(GX, GY), 1e-2)
