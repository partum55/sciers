//! `sciers._sciers._interpolate`: what `sciers/interpolate.py` calls. Piecewise polynomials come
//! as their coefficients and breakpoints, splines as their knots, coefficients and degree.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::interpolate::{
    self, BSpline, Barycentric, Basis, Boundary, Derivatives, Extrapolate, GridMethod, Kernel,
    Krogh, Lookup, NdSpline, PPoly, RbfOptions,
};

use crate::bridge::{Arg, Floats, to_python};
use crate::error::to_py;
use crate::sparse::{Arrays, arrays as sparse_arrays};

type Object<'py> = PyResult<Bound<'py, PyAny>>;
type Tck<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, usize)>;

/// Runs `f` without the GIL.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> numers::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

fn array(py: Python<'_>, f: impl FnOnce() -> numers::Result<Array> + Send) -> Object<'_> {
    to_python(py, run(py, f)?)
}

fn vector(py: Python<'_>, x: Vec<f64>) -> Object<'_> {
    let n = x.len();
    to_python(py, Array::from_vec(x, &[n]).map_err(|e| to_py(py, e))?)
}

fn tck(py: Python<'_>, s: BSpline) -> Tck<'_> {
    Ok((vector(py, s.t)?, to_python(py, s.c)?, s.k))
}

fn unknown(what: &str, name: &str) -> PyErr {
    PyValueError::new_err(format!("unknown {what}: {name}"))
}

/// `True`, `False` or `"periodic"`.
struct Mode(Extrapolate);

impl<'py> FromPyObject<'_, 'py> for Mode {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if obj.extract::<&str>().is_ok_and(|s| s == "periodic") {
            return Ok(Mode(Extrapolate::Periodic));
        }
        Ok(Mode(match obj.is_truthy()? {
            true => Extrapolate::Yes,
            false => Extrapolate::No,
        }))
    }
}

/// `(coefficients, breakpoints, whether they are of Bernstein polynomials)`.
#[derive(FromPyObject)]
struct Poly(Arg, Arg, bool);

impl Poly {
    fn get(self) -> PPoly {
        PPoly {
            c: self.0.0,
            x: self.1.0,
            basis: match self.2 {
                true => Basis::Bernstein,
                false => Basis::Power,
            },
        }
    }
}

#[pyfunction]
fn ppoly_check(py: Python<'_>, p: Poly) -> PyResult<()> {
    let p = p.get();
    run(py, || PPoly::new(p.c, p.x, p.basis).map(|_| ()))
}

#[pyfunction]
fn ppoly_evaluate<'py>(
    py: Python<'py>,
    p: Poly,
    at: Arg,
    nu: usize,
    extrapolate: Mode,
) -> Object<'py> {
    let p = p.get();
    array(py, || p.evaluate(&at.0, nu, extrapolate.0))
}

/// The coefficients of the derivative of order `nu`, or of an antiderivative for a negative one.
#[pyfunction]
fn ppoly_derivative(py: Python<'_>, p: Poly, nu: isize) -> Object<'_> {
    let p = p.get();
    let n = nu.unsigned_abs();
    array(py, || {
        Ok(if nu < 0 {
            p.antiderivative(n)?
        } else {
            p.derivative(n)?
        }
        .c)
    })
}

#[pyfunction]
fn ppoly_integrate(py: Python<'_>, p: Poly, a: f64, b: f64, extrapolate: Mode) -> Object<'_> {
    let p = p.get();
    array(py, || p.integrate(a, b, extrapolate.0))
}

#[pyfunction]
#[pyo3(signature = (p, y, discontinuity, extrapolate, enough=None))]
fn ppoly_solve(
    py: Python<'_>,
    p: Poly,
    y: f64,
    discontinuity: bool,
    extrapolate: bool,
    enough: Option<usize>,
) -> PyResult<Vec<Bound<'_, PyAny>>> {
    let p = p.get();
    let enough = enough.unwrap_or(usize::MAX);
    let roots = run(py, || p.solve_first(y, discontinuity, extrapolate, enough))?;
    roots.into_iter().map(|r| vector(py, r)).collect()
}

/// The coefficients in the other basis.
#[pyfunction]
fn ppoly_convert(py: Python<'_>, p: Poly) -> Object<'_> {
    let p = p.get();
    array(py, || {
        Ok(match p.basis {
            Basis::Power => p.to_bernstein()?.c,
            Basis::Bernstein => p.to_power()?.c,
        })
    })
}

#[pyfunction]
fn raise_degree(py: Python<'_>, c: Arg, by: usize) -> Object<'_> {
    array(py, || interpolate::raise_degree(&c.0, by))
}

#[pyfunction]
fn from_derivatives(py: Python<'_>, a: f64, b: f64, ya: Arg, yb: Arg) -> Object<'_> {
    array(py, || interpolate::from_derivatives(a, b, &ya.0, &yb.0))
}

#[pyfunction]
fn hermite(py: Python<'_>, x: Arg, y: Arg, dydx: Arg) -> Object<'_> {
    array(py, || Ok(interpolate::hermite(&x.0, &y.0, &dydx.0)?.c))
}

#[pyfunction]
fn pchip(py: Python<'_>, x: Arg, y: Arg) -> Object<'_> {
    array(py, || Ok(interpolate::pchip(&x.0, &y.0)?.c))
}

#[pyfunction]
fn akima(py: Python<'_>, x: Arg, y: Arg, modified: bool) -> Object<'_> {
    array(py, || Ok(interpolate::akima(&x.0, &y.0, modified)?.c))
}

/// `start` and `end` are `"not-a-knot"`, `"periodic"` or the order and value of a derivative.
#[pyfunction]
fn cubic_spline<'py>(
    py: Python<'py>,
    x: Arg,
    y: Arg,
    start: &Bound<'py, PyAny>,
    end: &Bound<'py, PyAny>,
) -> Object<'py> {
    let boundary = |b: &Bound<'py, PyAny>| {
        Ok::<_, PyErr>(match b.extract::<&str>() {
            Ok("not-a-knot") => Boundary::NotAKnot,
            Ok("periodic") => Boundary::Periodic,
            Ok(name) => return Err(unknown("boundary condition", name)),
            Err(_) => match b.extract::<(usize, Arg)>()? {
                (1, v) => Boundary::First(v.0),
                (_, v) => Boundary::Second(v.0),
            },
        })
    };
    let (start, end) = (boundary(start)?, boundary(end)?);
    array(py, || {
        Ok(interpolate::cubic_spline(&x.0, &y.0, start, end)?.c)
    })
}

/// `(knots, coefficients, degree)`.
#[derive(FromPyObject)]
struct Spline(Floats, Arg, usize);

impl Spline {
    fn get(self) -> BSpline {
        BSpline {
            t: self.0.0,
            c: self.1.0,
            k: self.2,
        }
    }
}

#[pyfunction]
fn bspline_check(py: Python<'_>, t: Arg, c: Arg, k: usize) -> PyResult<()> {
    run(py, || BSpline::new(&t.0, c.0, k).map(|_| ()))
}

#[pyfunction]
fn bspline_evaluate(
    py: Python<'_>,
    s: Spline,
    at: Arg,
    nu: usize,
    extrapolate: Mode,
) -> Object<'_> {
    let s = s.get();
    array(py, || s.evaluate(&at.0, nu, extrapolate.0))
}

#[pyfunction]
fn bspline_derivative(py: Python<'_>, s: Spline, nu: isize) -> Tck<'_> {
    let s = s.get();
    let n = nu.unsigned_abs();
    let s = run(py, || {
        if nu < 0 {
            s.antiderivative(n)
        } else {
            s.derivative(n)
        }
    })?;
    tck(py, s)
}

#[pyfunction]
fn bspline_integrate(py: Python<'_>, s: Spline, a: f64, b: f64, extrapolate: Mode) -> Object<'_> {
    let s = s.get();
    array(py, || s.integrate(a, b, extrapolate.0))
}

#[pyfunction]
fn bspline_insert(py: Python<'_>, s: Spline, x: f64, periodic: bool) -> Tck<'_> {
    let s = s.get();
    let s = run(py, || s.insert_knot(x, periodic))?;
    tck(py, s)
}

/// All derivatives at each point, for real coefficients on one axis.
#[pyfunction]
fn bspline_derivatives<'py>(py: Python<'py>, s: Spline, at: Arg) -> Object<'py> {
    let s = s.get();
    array(py, || s.all_derivatives(&at.0))
}

#[pyfunction]
fn bspline_roots(py: Python<'_>, s: Spline, enough: usize) -> Object<'_> {
    let s = s.get();
    let roots = run(py, || s.roots(enough))?;
    vector(py, roots)
}

/// The knots and the coefficients, as many as knots, of the spline through all points.
#[pyfunction]
fn spline_through(
    py: Python<'_>,
    x: Arg,
    y: Arg,
    k: usize,
    ends: (f64, f64),
) -> PyResult<(Bound<'_, PyAny>, Bound<'_, PyAny>)> {
    let s = run(py, || interpolate::spline_through(&x.0, &y.0, k, ends))?;
    Ok((vector(py, s.t)?, to_python(py, s.c)?))
}

#[pyfunction]
fn design_matrix(
    py: Python<'_>,
    x: Arg,
    t: Arg,
    k: usize,
    extrapolate: Mode,
) -> PyResult<((usize, usize), Arrays<'_>)> {
    let m = interpolate::design_matrix(&x.0, &t.0, k, extrapolate.0).map_err(|e| to_py(py, e))?;
    Ok((m.shape(), sparse_arrays(py, m)?))
}

#[pyfunction]
fn not_a_knot(py: Python<'_>, x: Floats, k: usize) -> Object<'_> {
    let x = x.0;
    if x.is_empty() {
        return Err(PyValueError::new_err("no points"));
    }
    vector(py, interpolate::not_a_knot(&x, k))
}

/// The coefficients. `start` and `end` are the orders and the values of derivatives.
#[pyfunction]
fn interp_spline(
    py: Python<'_>,
    x: Arg,
    y: Arg,
    t: Arg,
    k: usize,
    start: (Vec<usize>, Arg),
    end: (Vec<usize>, Arg),
) -> Object<'_> {
    let derivatives = |d: (Vec<usize>, Arg)| Derivatives {
        orders: d.0,
        values: d.1.0,
    };
    let (start, end) = (derivatives(start), derivatives(end));
    array(py, || {
        Ok(interpolate::interp_spline(&x.0, &y.0, &t.0, k, &start, &end)?.c)
    })
}

#[pyfunction]
fn periodic_spline(py: Python<'_>, x: Arg, y: Arg, k: usize) -> Tck<'_> {
    let s = run(py, || interpolate::periodic_spline(&x.0, &y.0, k))?;
    tck(py, s)
}

#[pyfunction]
fn lsq_spline(py: Python<'_>, x: Arg, y: Arg, t: Arg, k: usize, w: Arg) -> Object<'_> {
    array(py, || {
        Ok(interpolate::lsq_spline(&x.0, &y.0, &t.0, k, &w.0)?.c)
    })
}

#[pyfunction]
fn smoothing_spline(py: Python<'_>, x: Arg, y: Arg, w: Arg, lam: Option<f64>) -> Tck<'_> {
    let s = run(py, || interpolate::smoothing_spline(&x.0, &y.0, &w.0, lam))?;
    tck(py, s)
}

#[pyfunction]
fn krogh(py: Python<'_>, xi: Arg, yi: Arg) -> Object<'_> {
    array(py, || Ok(Krogh::new(&xi.0, &yi.0)?.c))
}

#[pyfunction]
fn krogh_derivatives(py: Python<'_>, xi: Floats, c: Arg, at: Arg, count: usize) -> Object<'_> {
    array(py, || Krogh { xi: xi.0, c: c.0 }.derivatives(&at.0, count))
}

#[pyfunction]
fn barycentric_weights(py: Python<'_>, xi: Arg, unit: f64) -> Object<'_> {
    let b = run(py, || Barycentric::new(&xi.0, unit))?;
    vector(py, b.wi)
}

#[pyfunction]
fn barycentric_evaluate(
    py: Python<'_>,
    points: (Floats, Floats),
    yi: Arg,
    at: Arg,
    nu: usize,
) -> Object<'_> {
    let (Floats(xi), Floats(wi)) = points;
    array(py, || Barycentric { xi, wi }.evaluate(&yi.0, &at.0, nu))
}

#[pyfunction]
fn lookup<'py>(py: Python<'py>, x: Arg, y: Arg, at: Arg, kind: &str) -> Object<'py> {
    let kind = match kind {
        "linear" => Lookup::Linear,
        "nearest" => Lookup::Nearest,
        "nearest-up" => Lookup::NearestUp,
        "previous" => Lookup::Previous,
        "next" => Lookup::Next,
        _ => return Err(unknown("kind", kind)),
    };
    array(py, || interpolate::lookup(&x.0, &y.0, &at.0, kind))
}

fn arrays(points: Vec<Arg>) -> Vec<Array> {
    points.into_iter().map(|p| p.0).collect()
}

#[pyfunction]
fn grid_interpolate<'py>(
    py: Python<'py>,
    points: Vec<Arg>,
    values: Arg,
    xi: Arg,
    method: &str,
) -> Object<'py> {
    let method = match method {
        "linear" => GridMethod::Linear,
        "nearest" => GridMethod::Nearest,
        "pchip" => GridMethod::Pchip,
        _ => return Err(unknown("method", method)),
    };
    let points = arrays(points);
    array(py, || {
        interpolate::grid_interpolate(&points, &values.0, &xi.0, method)
    })
}

/// The knots along each axis and the coefficients.
#[pyfunction]
fn grid_spline<'py>(
    py: Python<'py>,
    points: Vec<Arg>,
    values: Arg,
    k: Vec<usize>,
) -> PyResult<(Vec<Bound<'py, PyAny>>, Bound<'py, PyAny>)> {
    let points = arrays(points);
    let s = run(py, || interpolate::grid_spline(&points, &values.0, &k))?;
    let t =
        s.t.into_iter()
            .map(|t| vector(py, t))
            .collect::<PyResult<_>>()?;
    Ok((t, to_python(py, s.c)?))
}

#[pyfunction]
fn nd_evaluate<'py>(
    py: Python<'py>,
    spline: (Vec<Floats>, Arg, Vec<usize>),
    xi: Arg,
    nu: Vec<usize>,
    extrapolate: bool,
) -> Object<'py> {
    let (t, c, k) = spline;
    let t = t.into_iter().map(|t| t.0).collect();
    array(py, || {
        NdSpline { t, c: c.0, k }.evaluate(&xi.0, &nu, extrapolate)
    })
}

#[pyfunction]
fn monomials(n: usize, degree: Option<usize>) -> Vec<Vec<usize>> {
    interpolate::monomials(n, degree)
}

/// The system of `RBFInterpolator`, solved.
#[pyclass(frozen)]
struct Rbf(interpolate::Rbf);

#[pymethods]
impl Rbf {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        y: Arg,
        d: Arg,
        smoothing: Floats,
        kernel: &str,
        epsilon: f64,
        degree: Option<usize>,
        neighbors: Option<usize>,
    ) -> PyResult<Self> {
        let kernel = match kernel {
            "linear" => Kernel::Linear,
            "thin_plate_spline" => Kernel::ThinPlateSpline,
            "cubic" => Kernel::Cubic,
            "quintic" => Kernel::Quintic,
            "multiquadric" => Kernel::Multiquadric,
            "inverse_multiquadric" => Kernel::InverseMultiquadric,
            "inverse_quadratic" => Kernel::InverseQuadratic,
            "gaussian" => Kernel::Gaussian,
            _ => return Err(unknown("kernel", kernel)),
        };
        let options = RbfOptions {
            kernel,
            epsilon,
            degree,
            neighbors,
        };
        run(py, || {
            interpolate::Rbf::new(&y.0, &d.0, &smoothing.0, options)
        })
        .map(Rbf)
    }

    fn evaluate<'py>(&self, py: Python<'py>, x: Arg) -> Object<'py> {
        array(py, || self.0.evaluate(&x.0))
    }
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_interpolate")?;
    m.add_class::<Rbf>()?;
    m.add_function(wrap_pyfunction!(akima, &m)?)?;
    m.add_function(wrap_pyfunction!(barycentric_evaluate, &m)?)?;
    m.add_function(wrap_pyfunction!(barycentric_weights, &m)?)?;
    m.add_function(wrap_pyfunction!(bspline_check, &m)?)?;
    m.add_function(wrap_pyfunction!(bspline_derivative, &m)?)?;
    m.add_function(wrap_pyfunction!(bspline_derivatives, &m)?)?;
    m.add_function(wrap_pyfunction!(bspline_evaluate, &m)?)?;
    m.add_function(wrap_pyfunction!(bspline_insert, &m)?)?;
    m.add_function(wrap_pyfunction!(bspline_integrate, &m)?)?;
    m.add_function(wrap_pyfunction!(bspline_roots, &m)?)?;
    m.add_function(wrap_pyfunction!(cubic_spline, &m)?)?;
    m.add_function(wrap_pyfunction!(design_matrix, &m)?)?;
    m.add_function(wrap_pyfunction!(from_derivatives, &m)?)?;
    m.add_function(wrap_pyfunction!(grid_interpolate, &m)?)?;
    m.add_function(wrap_pyfunction!(grid_spline, &m)?)?;
    m.add_function(wrap_pyfunction!(hermite, &m)?)?;
    m.add_function(wrap_pyfunction!(interp_spline, &m)?)?;
    m.add_function(wrap_pyfunction!(krogh, &m)?)?;
    m.add_function(wrap_pyfunction!(krogh_derivatives, &m)?)?;
    m.add_function(wrap_pyfunction!(lookup, &m)?)?;
    m.add_function(wrap_pyfunction!(lsq_spline, &m)?)?;
    m.add_function(wrap_pyfunction!(monomials, &m)?)?;
    m.add_function(wrap_pyfunction!(nd_evaluate, &m)?)?;
    m.add_function(wrap_pyfunction!(not_a_knot, &m)?)?;
    m.add_function(wrap_pyfunction!(pchip, &m)?)?;
    m.add_function(wrap_pyfunction!(periodic_spline, &m)?)?;
    m.add_function(wrap_pyfunction!(ppoly_check, &m)?)?;
    m.add_function(wrap_pyfunction!(ppoly_convert, &m)?)?;
    m.add_function(wrap_pyfunction!(ppoly_derivative, &m)?)?;
    m.add_function(wrap_pyfunction!(ppoly_evaluate, &m)?)?;
    m.add_function(wrap_pyfunction!(ppoly_integrate, &m)?)?;
    m.add_function(wrap_pyfunction!(ppoly_solve, &m)?)?;
    m.add_function(wrap_pyfunction!(raise_degree, &m)?)?;
    m.add_function(wrap_pyfunction!(smoothing_spline, &m)?)?;
    m.add_function(wrap_pyfunction!(spline_through, &m)?)?;
    Ok(m)
}
