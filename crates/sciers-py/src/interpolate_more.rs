//! `sciers._sciers._interpolate_more`: scattered points, splines of two variables, smoothing splines with chosen knots and
//! rational functions, for the private modules of `sciers/interpolate`.

use numers::{Array, Complex};
use pyo3::prelude::*;
use sciers::interpolate;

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

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_interpolate_more")?;
    m.add_function(wrap_pyfunction!(scattered, &m)?)?;
    m.add_function(wrap_pyfunction!(estimate_gradients, &m)?)?;
    Ok(m)
}
