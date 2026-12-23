//! `sciers._sciers._spatial`: what `sciers/spatial` calls.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_spatial")
}
