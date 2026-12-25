//! The statistics and tests of `scipy.stats`.

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::new(py, "_stats_statistics")
}
