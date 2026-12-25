"""The Broyden family, ``newton_krylov``, ``df-sane``, ``toms748``, ``fixed_point`` and ``newton``, against SciPy."""

import numers as nm
import numpy as np
import pytest
import sciers.optimize as ours
import scipy.optimize as theirs

LARGE = ["broyden1", "broyden2", "anderson", "linearmixing", "diagbroyden", "excitingmixing", "krylov", "df-sane"]


def coupled(x, m):
    """A small nonlinear system, for NumPy and for numers."""
    return x + 0.1 * m.roll(x, 1) + 0.05 * x**3 - 1


@pytest.mark.parametrize("method", LARGE)
def test_root_matches_scipy(method):
    x0 = [0.0, 0.1, -0.2, 0.3, 0.0]
    a = ours.root(lambda x: coupled(x, nm), x0, method=method)
    b = theirs.root(lambda x: coupled(x, np), x0, method=method)
    # The two with a constant or a tuned diagonal do not converge here, in SciPy either.
    assert a.success == b.success == (method not in ("linearmixing", "excitingmixing"))
    assert (a.nit, a.nfev) == (b.nit, b.nfev)
    np.testing.assert_allclose(np.asarray(a.x), b.x, rtol=1e-7)


@pytest.mark.parametrize("name", ["broyden1", "broyden2", "anderson", "newton_krylov"])
@pytest.mark.parametrize("line_search", ["armijo", "wolfe", None])
def test_complex_systems(name, line_search):
    a = np.array([[3, 1j, 0], [0.5, 4, 1], [0, -1j, 5]])
    b = np.array([1, 2j, 3 - 1j])
    x = getattr(ours, name)(lambda x: nm.asarray(a) @ x - nm.asarray(b), [0j, 0j, 0j], line_search=line_search,
                            f_tol=1e-10)
    np.testing.assert_allclose(a @ np.asarray(x), b, atol=1e-9)


@pytest.mark.parametrize("reduction", ["restart", "simple", ("svd", 2)])
def test_low_rank(reduction):
    f = lambda m: lambda x: coupled(x, m)
    x0 = np.linspace(0, 1, 12)
    a = ours.broyden2(f(nm), x0.tolist(), reduction_method=reduction, max_rank=4)
    b = theirs.broyden2(f(np), x0, reduction_method=reduction, max_rank=4)
    np.testing.assert_allclose(np.asarray(a), b, rtol=1e-4)


@pytest.mark.parametrize("method", ["lgmres", "gmres", "bicgstab", "cgs", "minres", "tfqmr"])
def test_krylov_methods_and_preconditioner(method):
    x0 = [0.0] * 20
    m = ours.InverseJacobian(ours.BroydenFirst(alpha=-1.0))
    for inner in (None, m):
        x = ours.newton_krylov(lambda x: coupled(x, nm), x0, method=method, inner_M=inner, f_tol=1e-8)
        assert float(abs(coupled(x, nm)).max()) <= 1e-8


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("method", LARGE)
def test_no_success_without_numbers(method, value):
    if method == "krylov":
        with pytest.raises(ValueError, match="infs or NaNs"):
            ours.root(lambda x: x * value, [1.0, 2.0], method=method)
    else:
        assert not ours.root(lambda x: x * value, [1.0, 2.0], method=method).success


def test_toms748():
    for f, a, b in [(lambda x: x**3 - 2, 0, 5), (lambda x: np.cos(x) - x, -3, 3), (lambda x: (x - 1) ** 7, 0, 5),
                    (lambda x: np.arctan(x - 0.3), -1e8, 1e8)]:
        for k in (1, 2, 3):
            mine = ours.toms748(f, a, b, k=k, full_output=True)[1]
            other = theirs.toms748(f, a, b, k=k, full_output=True)[1]
            assert (mine.root, mine.iterations, mine.function_calls) == (other.root, other.iterations,
                                                                        other.function_calls)
    with pytest.raises(ValueError, match="NaN"):
        ours.toms748(lambda x: float("nan"), 0, 1)
    with pytest.raises(ValueError, match="different signs"):
        ours.toms748(lambda x: 1.0, 0, 1)


def test_fixed_point():
    f = lambda x, c, m: m.sqrt(c / (x + 2))
    for method in ("del2", "iteration"):
        a = ours.fixed_point(f, [1.2, 1.3], args=(nm.asarray([10.0, 12.0]), nm), method=method)
        b = theirs.fixed_point(f, [1.2, 1.3], args=(np.array([10.0, 12.0]), np), method=method)
        np.testing.assert_allclose(np.asarray(a), b, rtol=1e-12)
    with pytest.raises(RuntimeError, match="Failed to converge"):
        ours.fixed_point(lambda x: x + 1, 1.0, method="iteration", maxiter=20)
    with pytest.raises(RuntimeError, match="Failed to converge"):
        ours.fixed_point(lambda x: x * float("nan"), 1.0, maxiter=20)


@pytest.mark.parametrize("derivatives", [0, 1, 2])
def test_newton_arrays_and_complex(derivatives):
    def functions(c):
        return [lambda x: x**3 - c, lambda x: 3 * x**2, lambda x: 6 * x][:derivatives + 1]

    c = [1.0, 8.0, -27.0, 5.0]
    for x0 in ([1.5, 1.5, -2.0, 1.0], [1.5 + 1j, 1.5, -2.0, 1j]):
        a = ours.newton(*functions(nm.asarray(c))[:1], x0, *functions(nm.asarray(c))[1:2],
                        fprime2=functions(c)[2] if derivatives == 2 else None)
        b = theirs.newton(*functions(np.array(c))[:1], x0, *functions(np.array(c))[1:2],
                          fprime2=functions(c)[2] if derivatives == 2 else None)
        np.testing.assert_allclose(np.asarray(a), b, rtol=1e-9)
    for start in (1j, -2 + 0.5j):
        f = functions(-8.0)
        kwargs = {"fprime2": f[2]} if derivatives == 2 else {}
        a = ours.newton(f[0], start, *f[1:2], full_output=True, **kwargs)[1]
        b = theirs.newton(f[0], start, *f[1:2], full_output=True, **kwargs)[1]
        assert (a.iterations, a.function_calls) == (b.iterations, b.function_calls)
        assert abs(a.root - b.root) < 1e-9
    # A real start and complex values.
    np.testing.assert_allclose(ours.newton(lambda x: x - 2j, 1.0), 2j)


def test_newton_array_failures():
    with pytest.raises(RuntimeError, match="all failed"):
        ours.newton(lambda x: x * float("nan"), [1.0, 2.0])
    with pytest.warns(RuntimeWarning, match="some failed"):
        _, converged, _ = ours.newton(lambda x: x**2 - nm.asarray([4.0, float("nan")]), [1.0, 1.0],
                                      lambda x: 2 * x, full_output=True)
    assert converged.tolist() == [True, False]
    with pytest.warns(RuntimeWarning, match="derivatives were zero"):
        ours.newton(lambda x: x * 0 + 1, [1.0, 2.0], lambda x: x * 0)
