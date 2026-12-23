//! `sciers._sciers._fft`: what `sciers/fft` calls.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_fft")
}
