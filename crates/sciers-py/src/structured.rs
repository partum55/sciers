//! `sciers._sciers._structured`: what `sciers/linalg/_structured.py` calls.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_structured")
}
