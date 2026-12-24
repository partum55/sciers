//! `sciers._sciers._sparse_iterative`: what `sciers/sparse/linalg/_iterative.py` calls.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_sparse_iterative")
}
