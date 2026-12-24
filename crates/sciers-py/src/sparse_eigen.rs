//! `sciers._sciers._sparse_eigen`: what `sciers/sparse/linalg/_eigen.py` calls.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_sparse_eigen")
}
