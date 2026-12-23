//! `sciers._sciers._signal`: what `sciers/signal` calls.

mod base;
mod filters;
mod spectral;

use pyo3::prelude::*;

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_signal")?;
    base::add(&m)?;
    filters::add(&m)?;
    spectral::add(&m)?;
    Ok(m)
}
