//! `sciers._sciers._interpolate_more`: scattered points, splines of two variables, smoothing splines with chosen knots and
//! rational functions, for the private modules of `sciers/interpolate`.

use numers::{Array, Complex};
use pyo3::prelude::*;
use sciers::interpolate::{
    self, FitStart, NdPPoly, Points, Pole, Rational, SmoothFit, SmoothOptions, Surface, SurfaceFit,
    SurfaceKnots,
};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;
use crate::spatial_hull::Delaunay;

type Object<'py> = PyResult<Bound<'py, PyAny>>;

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

/// The elements of an array of real numbers.
fn floats(x: &Array) -> numers::Result<Vec<f64>> {
    Ok(x.astype(<f64 as numers::dtype::Item>::DTYPE)?
        .to_vec::<f64>()
        .expect("cast to it"))
}

/// Linear interpolation, or Clough-Tocher with gradients. `fill` is a complex number.
#[pyfunction]
fn scattered<'py>(
    py: Python<'py>,
    tri: PyRef<'py, Delaunay>,
    values: Arg,
    gradients: Option<Arg>,
    at: Arg,
    fill: (f64, f64),
    tolerance: f64,
) -> Object<'py> {
    let (tri, fill) = (&tri.0, Complex::new(fill.0, fill.1));
    array(py, || {
        let f = interpolate::Scattered::new(tri, &values.0)?;
        match gradients {
            Some(g) => f.clough_tocher(&g.0, &at.0, fill, tolerance),
            None => f.linear(&at.0, fill, tolerance),
        }
    })
}

#[pyfunction]
fn estimate_gradients<'py>(
    py: Python<'py>,
    tri: PyRef<'py, Delaunay>,
    values: Arg,
    max_iter: usize,
    tol: f64,
) -> PyResult<(Bound<'py, PyAny>, bool)> {
    let tri = &tri.0;
    let (g, converged) = run(py, || {
        interpolate::estimate_gradients(tri, &values.0, max_iter, tol)
    })?;
    Ok((to_python(py, g)?, converged))
}

/// `(knots, sum of squares of the polynomial, that before the last knots, how many these were)`.
type Start = (Vec<f64>, f64, f64, usize);

type Smooth<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    f64,
    i64,
    Option<Start>,
);

fn smooth(py: Python<'_>, fit: SmoothFit) -> PyResult<Smooth<'_>> {
    let start = (fit.start).map(|s| (s.t, s.polynomial, s.before, s.plus));
    let (t, c) = (vector(py, fit.spline.t)?, to_python(py, fit.spline.c)?);
    Ok((t, c, fit.residual, fit.status.code(), start))
}

/// `(ends, degree, sum of squares, whether periodic, most knots)`.
type Options = ((f64, f64), usize, f64, bool, Option<usize>);

fn options((ends, k, s, periodic, most): Options) -> SmoothOptions {
    SmoothOptions {
        ends,
        k,
        s,
        periodic,
        most,
    }
}

/// The spline, the sum of squares, FITPACK's number for how the search ended, and what to go on from.
#[pyfunction]
fn smooth_fit<'py>(
    py: Python<'py>,
    x: Arg,
    y: Arg,
    w: Arg,
    how: Options,
    start: Option<Start>,
) -> PyResult<Smooth<'py>> {
    let start = start.map(|(t, polynomial, before, plus)| FitStart {
        t,
        polynomial,
        before,
        plus,
    });
    let how = options(how);
    let fit = run(py, || {
        interpolate::smooth_fit(&x.0, &y.0, &w.0, &how, start)
    })?;
    smooth(py, fit)
}

#[pyfunction]
fn fit_with_knots<'py>(
    py: Python<'py>,
    x: Arg,
    y: Arg,
    w: Arg,
    t: Arg,
    how: Options,
) -> PyResult<Smooth<'py>> {
    let how = options(how);
    let fit = run(py, || {
        interpolate::fit_with_knots(&x.0, &y.0, &w.0, floats(&t.0)?, &how)
    })?;
    smooth(py, fit)
}

#[pyfunction]
fn knot_sets<'py>(
    py: Python<'py>,
    x: Arg,
    y: Arg,
    w: Arg,
    how: Options,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let how = options(how);
    let sets = run(py, || interpolate::knot_sets(&x.0, &y.0, &w.0, &how))?;
    sets.into_iter().map(|t| vector(py, t)).collect()
}

/// `(knots, knots, coefficients, sum of squares, FITPACK's number, sum of squares of the polynomial)`.
type Fitted<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    f64,
    i64,
    f64,
);

fn fitted(py: Python<'_>, fit: SurfaceFit) -> PyResult<Fitted<'_>> {
    let [tx, ty] = fit.surface.t;
    Ok((
        vector(py, tx)?,
        vector(py, ty)?,
        vector(py, fit.surface.c)?,
        fit.residual,
        fit.status.code(),
        fit.polynomial,
    ))
}

type Ranges = [(f64, f64); 2];

/// `(knots, knots, sum of squares, most knots)`: given knots without a sum of squares, or ones to start from with that of
/// the polynomial.
type Knots = (Option<(Arg, Arg)>, Option<f64>, f64, [usize; 2]);

fn knots((t, s, polynomial, most): Knots) -> numers::Result<SurfaceKnots> {
    let t = match t {
        Some((x, y)) => Some([floats(&x.0)?, floats(&y.0)?]),
        None => None,
    };
    Ok(match (s, t) {
        (None, Some(t)) => SurfaceKnots::Given(t),
        (s, t) => SurfaceKnots::Smooth {
            s: s.unwrap_or(0.0),
            most,
            start: t.map(|t| (t, polynomial)),
        },
    })
}

/// On a rectangle, or without one on the sphere.
#[pyfunction]
fn surface_fit<'py>(
    py: Python<'py>,
    points: [Arg; 4],
    ranges: Option<Ranges>,
    k: [usize; 2],
    how: Knots,
    eps: f64,
) -> PyResult<Fitted<'py>> {
    let fit = run(py, || {
        let [x, y, z, w] = &points;
        let (x, y, z, w) = (floats(&x.0)?, floats(&y.0)?, floats(&z.0)?, floats(&w.0)?);
        let points = Points {
            x: &x,
            y: &y,
            z: &z,
            w: &w,
        };
        let how = knots(how)?;
        match ranges {
            Some(ranges) => interpolate::surface_fit(points, ranges, k, how, eps),
            None => interpolate::sphere_fit(points, how, eps),
        }
    })?;
    fitted(py, fit)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn grid_fit<'py>(
    py: Python<'py>,
    x: Arg,
    y: Arg,
    z: Arg,
    ranges: Ranges,
    k: [usize; 2],
    s: f64,
    most: [usize; 2],
    max_iter: usize,
) -> PyResult<Fitted<'py>> {
    let fit = run(py, || {
        let (x, y, z) = (floats(&x.0)?, floats(&y.0)?, floats(&z.0)?);
        interpolate::grid_fit([&x, &y], &z, ranges, k, s, most, max_iter)
    })?;
    fitted(py, fit)
}

/// `poles` are `(value, exact, continuous gradient, gradient of 0)`.
#[pyfunction]
fn sphere_grid_fit<'py>(
    py: Python<'py>,
    u: Arg,
    v: Arg,
    r: Arg,
    poles: [(Option<f64>, bool, bool, bool); 2],
    s: f64,
    most: [usize; 2],
) -> PyResult<Fitted<'py>> {
    let poles = poles.map(|(value, exact, smooth, flat)| Pole {
        value,
        exact,
        smooth,
        flat,
    });
    let fit = run(py, || {
        let (u, v, r) = (floats(&u.0)?, floats(&v.0)?, floats(&r.0)?);
        interpolate::sphere_grid_fit([&u, &v], &r, poles, s, most)
    })?;
    fitted(py, fit)
}

/// `(knots, knots, coefficients, degree, degree)`.
type Tck = (Arg, Arg, Arg, usize, usize);

fn surface((tx, ty, c, kx, ky): &Tck) -> numers::Result<Surface> {
    Surface::new([floats(&tx.0)?, floats(&ty.0)?], floats(&c.0)?, [*kx, *ky])
}

/// The derivatives of the orders `nu` on the grid of `x` and `y`, or at the points that are their pairs.
#[pyfunction]
fn surface_values<'py>(
    py: Python<'py>,
    tck: Tck,
    x: Arg,
    y: Arg,
    nu: [usize; 2],
    grid: bool,
) -> Object<'py> {
    array(py, || {
        let (f, x, y) = (surface(&tck)?, floats(&x.0)?, floats(&y.0)?);
        match grid {
            true => Array::from_vec(f.on_grid(&x, &y, nu)?, &[x.len(), y.len()]),
            false => Array::from_vec(f.at(&x, &y, nu), &[x.len()]),
        }
    })
}

#[pyfunction]
fn surface_integral(py: Python<'_>, tck: Tck, x: (f64, f64), y: (f64, f64)) -> PyResult<f64> {
    run(py, || surface(&tck)?.integral(x, y))
}

/// `(support points, values, weights)`.
type Barycentric<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

fn barycentric(py: Python<'_>, r: Rational) -> PyResult<Barycentric<'_>> {
    Ok((
        to_python(py, r.points)?,
        to_python(py, r.values)?,
        to_python(py, r.weights)?,
    ))
}

type Parts = (Arg, Arg, Arg);

fn rational((points, values, weights): Parts) -> Rational {
    Rational {
        points: points.0,
        values: values.0,
        weights: weights.0,
    }
}

/// The function and the largest error after each step.
#[pyfunction]
fn aaa<'py>(
    py: Python<'py>,
    x: Arg,
    y: Arg,
    rtol: f64,
    max_terms: usize,
) -> PyResult<(Barycentric<'py>, Bound<'py, PyAny>)> {
    let fit = run(py, || interpolate::aaa(&x.0, &y.0, rtol, max_terms))?;
    Ok((barycentric(py, fit.function)?, vector(py, fit.errors)?))
}

#[pyfunction]
fn floater_hormann<'py>(py: Python<'py>, x: Arg, y: Arg, d: usize) -> PyResult<Barycentric<'py>> {
    let r = run(py, || interpolate::floater_hormann(&x.0, y.0, d))?;
    barycentric(py, r)
}

#[pyfunction]
fn rational_evaluate<'py>(py: Python<'py>, r: Parts, at: Arg) -> Object<'py> {
    array(py, || rational(r).evaluate(&at.0))
}

#[pyfunction]
fn rational_poles(py: Python<'_>, r: Parts) -> Object<'_> {
    array(py, || rational(r).poles())
}

#[pyfunction]
fn rational_roots(py: Python<'_>, r: Parts) -> Object<'_> {
    array(py, || rational(r).roots())
}

#[pyfunction]
fn rational_residues<'py>(py: Python<'py>, r: Parts, poles: Arg) -> Object<'py> {
    array(py, || rational(r).residues(&poles.0))
}

#[pyfunction]
fn rational_clean_up<'py>(
    py: Python<'py>,
    r: Parts,
    x: Arg,
    y: Arg,
    tol: f64,
) -> PyResult<(Barycentric<'py>, usize)> {
    let (r, count) = run(py, || rational(r).clean_up(&x.0, &y.0, tol))?;
    Ok((barycentric(py, r)?, count))
}

#[pyfunction]
fn nd_ppoly<'py>(
    py: Python<'py>,
    c: Arg,
    x: Vec<Arg>,
    at: Arg,
    nu: Vec<usize>,
    extrapolate: bool,
) -> Object<'py> {
    let p = NdPPoly {
        c: c.0,
        x: x.into_iter().map(|x| x.0).collect(),
    };
    array(py, || p.evaluate(&at.0, &nu, extrapolate))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_interpolate_more")?;
    m.add_function(wrap_pyfunction!(scattered, &m)?)?;
    m.add_function(wrap_pyfunction!(estimate_gradients, &m)?)?;
    m.add_function(wrap_pyfunction!(smooth_fit, &m)?)?;
    m.add_function(wrap_pyfunction!(fit_with_knots, &m)?)?;
    m.add_function(wrap_pyfunction!(knot_sets, &m)?)?;
    m.add_function(wrap_pyfunction!(surface_fit, &m)?)?;
    m.add_function(wrap_pyfunction!(grid_fit, &m)?)?;
    m.add_function(wrap_pyfunction!(sphere_grid_fit, &m)?)?;
    m.add_function(wrap_pyfunction!(surface_values, &m)?)?;
    m.add_function(wrap_pyfunction!(surface_integral, &m)?)?;
    m.add_function(wrap_pyfunction!(aaa, &m)?)?;
    m.add_function(wrap_pyfunction!(floater_hormann, &m)?)?;
    m.add_function(wrap_pyfunction!(rational_evaluate, &m)?)?;
    m.add_function(wrap_pyfunction!(rational_poles, &m)?)?;
    m.add_function(wrap_pyfunction!(rational_roots, &m)?)?;
    m.add_function(wrap_pyfunction!(rational_residues, &m)?)?;
    m.add_function(wrap_pyfunction!(rational_clean_up, &m)?)?;
    m.add_function(wrap_pyfunction!(nd_ppoly, &m)?)?;
    Ok(m)
}
