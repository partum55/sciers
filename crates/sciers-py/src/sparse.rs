//! `sciers._sciers._sparse`: what `sciers/sparse` calls.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_sparse")
}
