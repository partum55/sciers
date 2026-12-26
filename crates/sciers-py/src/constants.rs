//! `sciers._sciers._constants`: what `sciers/constants/__init__.py` calls.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use sciers::constants::{self, Status};

/// The named constants of `scipy.constants`.
#[pyfunction]
fn named(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let all = PyDict::new(py);
    for (name, value) in constants::NAMED {
        all.set_item(name, value)?;
    }
    Ok(all)
}

type Constant = (&'static str, (f64, &'static str, f64), bool, bool);

/// The name, value, unit and uncertainty of each of CODATA's constants, whether it is current, and
/// whether it is withdrawn.
#[pyfunction]
fn codata() -> Vec<Constant> {
    constants::physical_constants()
        .map(|c| {
            (
                c.name,
                (c.value, c.unit, c.uncertainty),
                c.status == Status::Current,
                matches!(c.status, Status::Withdrawn(_)),
            )
        })
        .collect()
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_constants")?;
    m.add_function(wrap_pyfunction!(named, &m)?)?;
    m.add_function(wrap_pyfunction!(codata, &m)?)?;
    Ok(m)
}
