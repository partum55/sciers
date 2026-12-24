//! The part of `sciers._sciers._optimize` for assignments, isotonic regression and linear programs.

use pyo3::prelude::*;
use sciers::optimize;

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Arrays<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

#[pyfunction]
fn linear_sum_assignment(py: Python<'_>, cost: Arg, maximize: bool) -> Arrays<'_> {
    let (rows, columns) = py
        .detach(|| optimize::linear_sum_assignment(&cost.0, maximize))
        .map_err(|e| to_py(py, e))?;
    Ok((to_python(py, rows)?, to_python(py, columns)?))
}

#[pyfunction]
fn isotonic_regression<'py>(
    py: Python<'py>,
    y: Arg,
    weights: Option<Arg>,
    increasing: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let weights = weights.map(|w| w.0);
    let fit = optimize::isotonic_regression(&y.0, weights.as_ref(), increasing)
        .map_err(|e| to_py(py, e))?;
    Ok((
        to_python(py, fit.x)?,
        to_python(py, fit.weights)?,
        to_python(py, fit.blocks)?,
    ))
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(linear_sum_assignment, m)?)?;
    m.add_function(wrap_pyfunction!(isotonic_regression, m)?)?;
    Ok(())
}
