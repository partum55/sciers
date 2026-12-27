//! `sciers._sciers._lapack`: what `sciers/linalg/_f2py.py` calls for LAPACK.

use pyo3::prelude::*;
use pyo3::types::PyComplex;
use sciers::linalg::lapack;

use crate::blas::run;
use crate::bridge::Arg;

/// Name, family and letter of the element type of every function.
#[pyfunction]
fn names() -> Vec<(String, &'static str, char)> {
    lapack::names().collect()
}

/// The function `name` on checked arguments: see `sciers::linalg::lapack::call`.
#[pyfunction]
fn call<'py>(
    py: Python<'py>,
    name: &str,
    ints: Vec<i64>,
    scalars: Vec<Bound<'py, PyComplex>>,
    arrays: Vec<Option<Arg>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    run(py, lapack::call, name, &ints, &scalars, &arrays)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_lapack")?;
    m.add_function(wrap_pyfunction!(names, &m)?)?;
    m.add_function(wrap_pyfunction!(call, &m)?)?;
    Ok(m)
}
