//! `sciers._sciers._cluster`: what `sciers/cluster` calls.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_cluster")
}
