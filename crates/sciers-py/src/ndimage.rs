//! `sciers._sciers._ndimage`: what `sciers/ndimage` calls.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_ndimage")
}
