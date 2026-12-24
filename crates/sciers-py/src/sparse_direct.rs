//! `sciers._sciers._sparse_direct`: what `sciers/sparse/linalg/_direct.py` calls.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_sparse_direct")
}
