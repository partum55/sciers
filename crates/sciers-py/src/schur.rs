//! `sciers._sciers._schur`: what `sciers/linalg/_schur.py` calls.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_schur")
}
