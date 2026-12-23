//! `sciers._sciers._fft`: what `sciers/fft.py` calls, besides `numers.fft`.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::fft::{self, Norm};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;

fn norm(name: &str) -> PyResult<Norm> {
    match name {
        "backward" => Ok(Norm::Backward),
        "ortho" => Ok(Norm::Ortho),
        "forward" => Ok(Norm::Forward),
        _ => Err(PyValueError::new_err(format!("Invalid norm value {name}"))),
    }
}

/// Runs `f` without the GIL.
fn run(py: Python<'_>, f: impl FnOnce() -> numers::Result<Array> + Send) -> Object<'_> {
    to_python(py, py.detach(f).map_err(|e| to_py(py, e))?)
}

/// The cosine or, with `sine`, sine transform of type `kind` over `axes`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn r2r<'py>(
    py: Python<'py>,
    x: Arg,
    sine: bool,
    inverse: bool,
    kind: u8,
    s: Option<Vec<usize>>,
    axes: Vec<isize>,
    norm_name: &str,
    orthogonalize: Option<bool>,
) -> Object<'py> {
    let norm = norm(norm_name)?;
    let f = match (sine, inverse) {
        (false, false) => fft::dctn,
        (false, true) => fft::idctn,
        (true, false) => fft::dstn,
        (true, true) => fft::idstn,
    };
    run(py, || {
        f(&x.0, kind, s.as_deref(), Some(&axes), norm, orthogonalize)
    })
}

#[pyfunction]
fn hfftn<'py>(
    py: Python<'py>,
    x: Arg,
    s: Vec<usize>,
    axes: Vec<isize>,
    norm_name: &str,
) -> Object<'py> {
    let norm = norm(norm_name)?;
    run(py, || fft::hfftn(&x.0, Some(&s), Some(&axes), norm))
}

#[pyfunction]
fn ihfftn<'py>(
    py: Python<'py>,
    x: Arg,
    s: Vec<usize>,
    axes: Vec<isize>,
    norm_name: &str,
) -> Object<'py> {
    let norm = norm(norm_name)?;
    run(py, || fft::ihfftn(&x.0, Some(&s), Some(&axes), norm))
}

#[pyfunction]
fn next_fast_len(target: usize, real: bool) -> usize {
    fft::next_fast_len(target, real)
}

#[pyfunction]
fn prev_fast_len(target: usize, real: bool) -> usize {
    fft::prev_fast_len(target, real)
}

#[pyfunction]
fn fht<'py>(
    py: Python<'py>,
    a: Arg,
    dln: f64,
    mu: f64,
    offset: f64,
    bias: f64,
    inverse: bool,
) -> Object<'py> {
    let f = if inverse { fft::ifht } else { fft::fht };
    run(py, || f(&a.0, dln, mu, offset, bias))
}

#[pyfunction]
fn fhtoffset(dln: f64, mu: f64, initial: f64, bias: f64) -> f64 {
    fft::fhtoffset(dln, mu, initial, bias)
}

#[pyfunction]
fn fht_is_singular(mu: f64, bias: f64, inverse: bool) -> bool {
    fft::fht_is_singular(mu, bias, inverse)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_fft")?;
    m.add_function(wrap_pyfunction!(r2r, &m)?)?;
    m.add_function(wrap_pyfunction!(hfftn, &m)?)?;
    m.add_function(wrap_pyfunction!(ihfftn, &m)?)?;
    m.add_function(wrap_pyfunction!(next_fast_len, &m)?)?;
    m.add_function(wrap_pyfunction!(prev_fast_len, &m)?)?;
    m.add_function(wrap_pyfunction!(fht, &m)?)?;
    m.add_function(wrap_pyfunction!(fhtoffset, &m)?)?;
    m.add_function(wrap_pyfunction!(fht_is_singular, &m)?)?;
    Ok(m)
}
