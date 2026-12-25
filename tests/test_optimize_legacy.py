"""The ``fmin`` family, the functions of one variable, ``line_search``, ``rosen_hess`` and ``show_options``."""

import warnings

import numers as nm
import numpy as np
import pytest
import sciers.optimize as ours
import scipy.optimize as theirs

X0 = [1.3, 0.7, 0.8, 1.9, 1.2]


def close(a, b):
    if isinstance(b, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            close(x, y)
    elif b is None or isinstance(b, str):
        assert a == b
    else:
        np.testing.assert_allclose(np.asarray(a.todense() if hasattr(a, "todense") else a), b, rtol=1e-5, atol=1e-5)


def both(run):
    a, b = run(ours), run(theirs)
    close(a, b)


@pytest.mark.parametrize("full_output", [0, 1])
@pytest.mark.parametrize("name", ["fmin", "fmin_powell", "fmin_bfgs", "fmin_cg", "fmin_ncg"])
def test_fmin(name, full_output):
    def run(m):
        extra = (m.rosen_der,) if name in ("fmin_bfgs", "fmin_cg", "fmin_ncg") else ()
        out = getattr(m, name)(m.rosen, X0, *extra, full_output=full_output, disp=0)
        # Newton-CG counts the gradients of its products otherwise than SciPy.
        return out[:3] if name == "fmin_ncg" and full_output else out

    both(run)


def test_fmin_prints_and_keeps_the_points(capsys):
    x, points = ours.fmin(lambda x: (x[0] - 1) ** 2, [0.0], retall=1)
    assert abs(x[0] - 1) < 1e-4 and len(points) > 2
    assert "terminated successfully" in capsys.readouterr().out


@pytest.mark.parametrize("kwargs", [{}, {"approx_grad": 1, "bounds": [(0, 2)] * 5}])
def test_fmin_l_bfgs_b(kwargs):
    both(lambda m: m.fmin_l_bfgs_b(m.rosen, X0, None if kwargs else m.rosen_der, **kwargs)[:2])


def test_fmin_slsqp():
    both(lambda m: m.fmin_slsqp(m.rosen, X0, ieqcons=[lambda x: 3 - x[0]], f_eqcons=lambda x: [x[1] - 1],
                                full_output=1, iprint=0)[:2])
    both(lambda m: m.fmin_slsqp(m.rosen, X0, bounds=[(0, 0.5)] * 5, iprint=0))
    bounds = [(-np.inf, np.inf), (np.array([2]), np.array([3]))]
    x = ours.fmin_slsqp(lambda z: z @ z, [2.5, 2.5], bounds=bounds, iprint=0)
    np.testing.assert_allclose(np.asarray(x), [0, 2], atol=1e-6)


def curve(x):
    return (x - 1.5) ** 2 * (x + 1) ** 2 + x


@pytest.mark.parametrize("full_output", [0, 1])
def test_scalar(full_output):
    both(lambda m: m.fminbound(curve, 0, 3, full_output=full_output))
    both(lambda m: m.brent(curve, full_output=full_output))
    both(lambda m: m.golden(curve, full_output=full_output))
    both(lambda m: m.brent(curve, brack=(0, 1, 3), full_output=full_output))


def test_scalar_errors():
    for name in ("brent", "golden"):
        with pytest.raises(RuntimeError, match="without finding a valid bracket"):
            getattr(ours, name)(lambda x: x * x if -1 < x < 1 else 100.0, brack=(-1, 1))
    with pytest.raises(ValueError, match="tolerance"):
        ours.brent(curve, tol=-1)
    with pytest.raises(ValueError, match="finite scalars"):
        ours.fminbound(curve, 0, np.inf)
    with pytest.raises(ValueError, match="exceeds"):
        ours.fminbound(curve, 3, 0)


def quadratic(x):
    return float(x @ x)


def gradient(x):
    return 2 * x


@pytest.mark.parametrize("kwargs", [
    {}, {"c2": 0.1}, {"pk": [-100.0, -90.0]}, {"pk": [-0.01, -0.01]}, {"pk": [1.0, 1.0]},
    {"amax": 0.01, "pk": [-0.1, -0.1]}, {"old_fval": 6.13, "old_old_fval": 7.0},
    {"extra_condition": lambda a, x, f, g: a < 0.5, "pk": [-3.0, -3.0]}, {"pk": [-1e-20, -1e-20]}, {"maxiter": 0},
    {"c1": 0.3, "c2": 0.4},
])
def test_line_search(kwargs):
    def run(m):
        given = dict(kwargs)
        array = np.asarray if m is theirs else nm.asarray
        pk = array(given.pop("pk", [-1.0, -1.0]))
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            found = m.line_search(quadratic, gradient, array([1.8, 1.7]), pk, **given)
        return (*found, len(raised))

    both(run)


def test_line_search_errors():
    with pytest.raises(ValueError, match="'c1' and 'c2'"):
        ours.line_search(quadratic, gradient, nm.ones(2), -nm.ones(2), c1=0.9, c2=0.1)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_line_search_ends(value):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours.line_search(lambda x: value, gradient, nm.ones(2), -nm.ones(2))
        ours.line_search(quadratic, lambda x: x * value, nm.ones(2), -nm.ones(2))


@pytest.mark.parametrize("x", [X0, [1, 2, 3], [0.5, 2.0]])
def test_rosen_hessian(x):
    both(lambda m: m.rosen_hess(x))
    both(lambda m: m.rosen_hess_prod(x, list(range(len(x)))))


def test_show_options(capsys):
    assert "xatol" in ours.show_options("minimize", "nelder-mead", disp=False)
    assert ours.show_options("root") is None and "df-sane" in capsys.readouterr().out
    assert ours.show_options(disp=False)
    with pytest.raises(ValueError, match="Unknown solver"):
        ours.show_options("nothing")
    with pytest.raises(ValueError, match="Unknown method"):
        ours.show_options("minimize", "nothing")
