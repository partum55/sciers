//! Python functions as the closures that the core calls.

use std::cell::RefCell;

use numers::{Array, Error};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyList};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

/// Calls Python functions from the core, and keeps the exception that one raises.
pub struct Caller<'py> {
    py: Python<'py>,
    raised: RefCell<Option<PyErr>>,
}

impl<'py> Caller<'py> {
    pub fn new(py: Python<'py>) -> Self {
        Caller {
            py,
            raised: RefCell::new(None),
        }
    }

    /// An exception as an error that ends the call into the core.
    pub fn keep<T>(&self, r: PyResult<T>) -> numers::Result<T> {
        r.map_err(|e| {
            *self.raised.borrow_mut() = Some(e);
            Error::Runtime("a Python function raised an exception".into())
        })
    }

    /// The result of the core, or the exception that ended it.
    pub fn finish<T>(self, r: numers::Result<T>) -> PyResult<T> {
        r.map_err(|e| self.raised.take().unwrap_or_else(|| to_py(self.py, e)))
    }

    pub fn number(&self, f: &Bound<'py, PyAny>, x: f64) -> numers::Result<f64> {
        self.keep(f.call1((x,)).and_then(|y| to_number(&y)))
    }

    pub fn scalar(&self, f: &Bound<'py, PyAny>, x: &Array) -> numers::Result<f64> {
        let call = || to_number(&f.call1((to_python(self.py, x.clone())?,))?);
        self.keep(call())
    }

    pub fn vector(&self, f: &Bound<'py, PyAny>, x: &Array) -> numers::Result<Array> {
        let call = || {
            let y = f.call1((to_python(self.py, x.clone())?,))?;
            Ok(y.extract::<Arg>()?.0)
        };
        self.keep(call())
    }

    /// The product of the Hessian at `x` with `p`.
    pub fn product(&self, f: &Bound<'py, PyAny>, x: &Array, p: &Array) -> numers::Result<Array> {
        let call = || {
            let (x, p) = (x.clone(), p.clone());
            let y = f.call1((to_python(self.py, x)?, to_python(self.py, p)?))?;
            Ok(y.extract::<Arg>()?.0)
        };
        self.keep(call())
    }

    pub fn stop(&self, f: &Bound<'py, PyAny>, x: &Array, y: f64) -> numers::Result<bool> {
        let call = || f.call1((to_python(self.py, x.clone())?, y))?.is_truthy();
        self.keep(call())
    }
}

/// `f`, a value of a function of `y`, which may be complex only if `y` is: else half of it would be lost.
pub fn as_real_as(f: Array, y: &Array) -> PyResult<Array> {
    if f.dtype().is_complex() && !y.dtype().is_complex() {
        return Err(PyTypeError::new_err(
            "the function returned complex values for real `y`; make the initial `y` complex",
        ));
    }
    Ok(f)
}

/// The values of a function as an array. Lists of floats, those of numers as well, are what such
/// functions mostly give, and take much longer by way of `asarray`.
pub fn values(y: &Bound<'_, PyAny>) -> PyResult<Array> {
    if let Ok(list) = y.cast_exact::<PyList>()
        && list
            .get_item(0)
            .is_ok_and(|x| x.is_instance_of::<PyFloat>())
        && let Ok(x) = list.extract::<Vec<f64>>()
    {
        let n = x.len();
        return Array::from_vec(x, &[n]).map_err(|e| to_py(y.py(), e));
    }
    Ok(y.extract::<Arg>()?.0)
}

/// A float, also from an array with one element.
pub fn to_number(y: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(y) = y.extract::<f64>() {
        return Ok(y);
    }
    let wrong = || {
        PyValueError::new_err(
            "The user-provided objective function must return a scalar value. It must be real.",
        )
    };
    let y = y.extract::<Arg>().map_err(|_| wrong())?.0;
    match y.len() == 1 && !y.dtype().is_complex() {
        true => Ok(y
            .item_flat(0)
            .ok()
            .and_then(|y| y.to_f64())
            .ok_or_else(wrong)?),
        false => Err(wrong()),
    }
}
