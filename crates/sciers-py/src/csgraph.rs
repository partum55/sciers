//! `sciers._sciers._csgraph`: what `sciers/sparse/csgraph` calls.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_csgraph")
}
