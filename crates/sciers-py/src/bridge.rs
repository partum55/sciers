//! `numers.Array` objects as arrays of the numers crate and back: see `numers-pyo3`.

pub use numers_pyo3::{Arg, to_python};
use pyo3::prelude::*;
use pyo3::types::PyList;

/// Numbers in a row: from an array all at once, else one by one from any sequence of numbers.
pub struct Floats(pub Vec<f64>);

impl<'py> FromPyObject<'_, 'py> for Floats {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if !obj.is_instance_of::<PyList>()
            && let Ok(a) = obj.extract::<Arg>()
            && a.0.ndim() == 1
            && let Some(x) = a.0.to_vec::<f64>()
        {
            return Ok(Floats(x));
        }
        obj.extract().map(Floats)
    }
}
