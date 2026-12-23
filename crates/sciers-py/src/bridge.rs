//! `numers.Array` objects as [`Array`]s and back, without copying either way.
//!
//! The Python package numers is a library of its own, with its own copy of the numers crate, so
//! its objects cannot be opened here. Both sides speak the buffer protocol (PEP 3118) instead.
//! This is the only module with `unsafe`.

use std::ffi::{CString, c_int};
use std::ptr::{self, NonNull};
use std::sync::Arc;

use numers::{Array, DType, Order, Storage};
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyBufferError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

use crate::error::to_py;

/// `numers.asarray`.
fn asarray(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static ASARRAY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    ASARRAY
        .get_or_try_init(py, || Ok(py.import("numers")?.getattr("asarray")?.unbind()))
        .map(|f| f.bind(py))
}

/// An argument that `numers.asarray` takes: an array of numers or NumPy, a list, a number.
pub struct Arg(pub Array);

impl<'py> FromPyObject<'_, 'py> for Arg {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let array = asarray(obj.py())?.call1((obj,))?;
        from_buffer(&array).map(Arg)
    }
}

/// An array on the memory of the `numers.Array` `obj`.
fn from_buffer(obj: &Bound<'_, PyAny>) -> PyResult<Array> {
    let py = obj.py();
    let name: String = obj.getattr("dtype")?.getattr("str")?.extract()?;
    let dtype = DType::parse(&name)
        .ok()
        .filter(|d| d.is_numeric() || d.is_bool())
        .ok_or_else(|| PyTypeError::new_err(format!("unsupported dtype: {name}")))?;
    let buf = PyUntypedBuffer::get(obj)?;
    if buf.item_size() != dtype.size() || buf.suboffsets().is_some() {
        return Err(PyBufferError::new_err("unexpected layout of the buffer"));
    }
    let (shape, strides) = (buf.shape().to_vec(), buf.strides().to_vec());
    let err = |e| to_py(py, e);
    if shape.contains(&0) {
        return Array::zeros(dtype, &shape, Order::C).map_err(err);
    }
    // The bytes that the elements span, from the lowest address on.
    let (mut low, mut high) = (0isize, 0isize);
    for (&n, &s) in shape.iter().zip(&strides) {
        let end = (n as isize - 1) * s;
        if end < 0 { low += end } else { high += end }
    }
    let len = (high - low) as usize + dtype.size();
    let start = NonNull::new(buf.buf_ptr().cast::<u8>().wrapping_offset(low))
        .ok_or_else(|| PyBufferError::new_err("the buffer has a null pointer"))?;
    // SAFETY: the exporter promises that the elements, which are `len` bytes from `start` at
    // most, are initialized and stay in place as long as `buf` lives. The array is read-only.
    let storage = Arc::new(unsafe { Storage::foreign(start, len, Box::new(buf)) });
    let offset = low.unsigned_abs();
    match Array::new(storage.clone(), offset, dtype, &shape, &strides, false) {
        Ok(a) => Ok(a),
        // Elements at odd addresses, which numers allows in Python only: a copy has none.
        Err(_)
            if !(start.as_ptr() as usize + offset).is_multiple_of(dtype.align())
                || strides.iter().any(|s| s % dtype.align() as isize != 0) =>
        {
            from_buffer(&obj.call_method0("copy")?)
        }
        Err(e) => Err(err(e)),
    }
}

/// The owner of a result while `numers.Array` objects look at its memory.
#[pyclass(frozen, module = "sciers._sciers")]
struct Owner {
    array: Array,
    shape: Vec<ffi::Py_ssize_t>,
    strides: Vec<ffi::Py_ssize_t>,
    format: CString,
}

#[pymethods]
impl Owner {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let has = |want: c_int| flags & want == want;
        let this = slf.get();
        // Results are C-contiguous and writeable, so only a consumer that insists on Fortran
        // order is refused.
        if has(ffi::PyBUF_F_CONTIGUOUS) && !this.array.is_f_contiguous() {
            return Err(PyBufferError::new_err(
                "the array is not Fortran contiguous",
            ));
        }
        let or_null = |on: bool, v: &Vec<ffi::Py_ssize_t>| match on {
            true => v.as_ptr().cast_mut(),
            false => ptr::null_mut(),
        };
        // SAFETY: CPython gives a Py_buffer to fill. All its pointers go to memory that `slf`
        // owns and never changes or moves, and `obj` takes a new reference to `slf`.
        unsafe {
            let v = &mut *view;
            v.buf = this.array.as_ptr().cast();
            v.len = this.array.nbytes() as ffi::Py_ssize_t;
            v.itemsize = this.array.itemsize() as ffi::Py_ssize_t;
            v.readonly = 0;
            v.ndim = this.array.ndim() as c_int;
            v.format = match has(ffi::PyBUF_FORMAT) {
                true => this.format.as_ptr().cast_mut(),
                false => ptr::null_mut(),
            };
            v.shape = or_null(has(ffi::PyBUF_ND), &this.shape);
            v.strides = or_null(has(ffi::PyBUF_STRIDES), &this.strides);
            v.suboffsets = ptr::null_mut();
            v.internal = ptr::null_mut();
            v.obj = slf.into_any().into_ptr();
        }
        Ok(())
    }
}

/// `array` as a `numers.Array`. It must be a fresh result: contiguous, and not used elsewhere.
pub fn to_python(py: Python<'_>, array: Array) -> PyResult<Bound<'_, PyAny>> {
    debug_assert!(array.is_c_contiguous() && array.is_writeable());
    let format = array
        .dtype()
        .buffer_format()
        .ok_or_else(|| PyTypeError::new_err(format!("no buffers of {}", array.dtype())))?
        .to_owned();
    let owner = Owner {
        shape: array.shape().iter().map(|&n| n as _).collect(),
        strides: array.strides().to_vec(),
        format,
        array,
    };
    asarray(py)?.call1((Bound::new(py, owner)?,))
}
