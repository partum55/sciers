//! `sciers._sciers._blas`: what `sciers/linalg/_f2py.py` calls for BLAS.

use numers::{Array, Complex};
use pyo3::prelude::*;
use pyo3::types::PyComplex;
use sciers::linalg::blas::{self, Value};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

/// Name, family and letter of the element type of every function.
#[pyfunction]
fn names() -> Vec<(&'static str, &'static str, char)> {
    blas::names().collect()
}

/// The function `name` on checked arguments: see `sciers::linalg::blas::call`.
#[pyfunction]
fn call<'py>(
    py: Python<'py>,
    name: &str,
    ints: Vec<i64>,
    scalars: Vec<Bound<'py, PyComplex>>,
    arrays: Vec<Option<Arg>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let scalars: Vec<_> = scalars
        .iter()
        .map(|x| Complex::new(x.real(), x.imag()))
        .collect();
    let arrays: Vec<Option<&Array>> = arrays.iter().map(|a| a.as_ref().map(|a| &a.0)).collect();
    let results = py
        .detach(|| blas::call(name, &ints, &scalars, &arrays))
        .map_err(|e| to_py(py, e))?;
    results
        .into_iter()
        .map(|x| match x {
            Value::Array(a) => to_python(py, a),
            Value::Real(x) => Ok(x.into_pyobject(py)?.into_any()),
            Value::Complex(x) => Ok(PyComplex::from_doubles(py, x.re, x.im).into_any()),
            Value::Index(i) => Ok(i.into_pyobject(py)?.into_any()),
            _ => unreachable!("BLAS gives no other results"),
        })
        .collect()
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_blas")?;
    m.add_function(wrap_pyfunction!(names, &m)?)?;
    m.add_function(wrap_pyfunction!(call, &m)?)?;
    Ok(m)
}
