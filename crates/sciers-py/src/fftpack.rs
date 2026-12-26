//! `sciers._sciers._fftpack`: what `sciers/fftpack/__init__.py` calls, besides `sciers.fft`.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::fftpack;

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;

/// Runs `f` without the GIL.
fn run(py: Python<'_>, f: impl FnOnce() -> numers::Result<Array> + Send) -> Object<'_> {
    to_python(py, py.detach(f).map_err(|e| to_py(py, e))?)
}

#[pyfunction]
fn rfft(py: Python<'_>, x: Arg, n: Option<usize>, axis: isize) -> Object<'_> {
    run(py, || fftpack::rfft(&x.0, n, axis))
}

#[pyfunction]
fn irfft(py: Python<'_>, x: Arg, n: Option<usize>, axis: isize) -> Object<'_> {
    run(py, || fftpack::irfft(&x.0, n, axis))
}

#[pyfunction]
fn rfftfreq(py: Python<'_>, n: usize, d: f64) -> Object<'_> {
    run(py, || fftpack::rfftfreq(n, d))
}

#[pyfunction]
fn diff(py: Python<'_>, x: Arg, order: i64, period: f64) -> Object<'_> {
    run(py, || fftpack::diff(&x.0, order, period))
}

#[pyfunction]
fn hilbert(py: Python<'_>, x: Arg) -> Object<'_> {
    run(py, || fftpack::hilbert(&x.0))
}

#[pyfunction]
fn ihilbert(py: Python<'_>, x: Arg) -> Object<'_> {
    run(py, || fftpack::ihilbert(&x.0))
}

/// The operators with one parameter.
#[pyfunction]
fn operator<'py>(py: Python<'py>, name: &str, x: Arg, a: f64, period: f64) -> Object<'py> {
    let f = match name {
        "tilbert" => fftpack::tilbert,
        "itilbert" => fftpack::itilbert,
        "shift" => fftpack::shift,
        _ => return Err(PyValueError::new_err(format!("no operator {name}"))),
    };
    run(py, || f(&x.0, a, period))
}

/// The operators with two parameters.
#[pyfunction]
fn operator2<'py>(py: Python<'py>, name: &str, x: Arg, a: f64, b: f64, period: f64) -> Object<'py> {
    let f = match name {
        "cs" => fftpack::cs_diff,
        "sc" => fftpack::sc_diff,
        "ss" => fftpack::ss_diff,
        "cc" => fftpack::cc_diff,
        _ => return Err(PyValueError::new_err(format!("no operator {name}"))),
    };
    run(py, || f(&x.0, a, b, period))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_fftpack")?;
    m.add_function(wrap_pyfunction!(rfft, &m)?)?;
    m.add_function(wrap_pyfunction!(irfft, &m)?)?;
    m.add_function(wrap_pyfunction!(rfftfreq, &m)?)?;
    m.add_function(wrap_pyfunction!(diff, &m)?)?;
    m.add_function(wrap_pyfunction!(hilbert, &m)?)?;
    m.add_function(wrap_pyfunction!(ihilbert, &m)?)?;
    m.add_function(wrap_pyfunction!(operator, &m)?)?;
    m.add_function(wrap_pyfunction!(operator2, &m)?)?;
    Ok(m)
}
