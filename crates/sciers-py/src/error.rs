//! `numers::Error` as Python exceptions.

use numers::Error;
use pyo3::exceptions::{
    PyMemoryError, PyNotImplementedError, PyOverflowError, PyRuntimeError, PyTypeError,
    PyValueError,
};
use pyo3::prelude::*;

/// The exception for `e`. Linear algebra errors are `numers.linalg.LinAlgError`.
pub fn to_py(py: Python<'_>, e: Error) -> PyErr {
    let msg = e.to_string();
    match e {
        Error::LinAlg(_) | Error::Singular | Error::NotPositiveDefinite | Error::NoConvergence => {
            let class = py
                .import("numers.linalg")
                .and_then(|m| m.getattr("LinAlgError"));
            match class.and_then(|c| c.call1((msg,))) {
                Ok(e) => PyErr::from_value(e),
                Err(e) => e,
            }
        }
        Error::Type(_)
        | Error::Promotion(_)
        | Error::UnsupportedDType { .. }
        | Error::IncompatibleDType { .. }
        | Error::CastError { .. } => PyTypeError::new_err(msg),
        Error::NotImplemented(_) | Error::NotYet { .. } => PyNotImplementedError::new_err(msg),
        Error::Overflow | Error::Bounds(_) => PyOverflowError::new_err(msg),
        Error::Runtime(_) => PyRuntimeError::new_err(msg),
        Error::Memory(_) => PyMemoryError::new_err(msg),
        _ => PyValueError::new_err(msg),
    }
}
