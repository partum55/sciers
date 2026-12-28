//! `sciers._sciers._blas`: what `sciers/linalg/_f2py.py` calls for BLAS.

use numers::{Array, Complex, DType};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyTuple};
use sciers::linalg::blas::{self, Routine, Value};
use sciers::linalg::lapack;

use crate::bridge::{Arg, to_python};
use crate::error::to_py;
use crate::special::{is_array, number};

/// Name, family and letter of the element type of every function.
#[pyfunction]
fn names() -> Vec<(&'static str, &'static str, char)> {
    blas::names().collect()
}

/// The function `name` on checked arguments: see `sciers::linalg::blas::call`.
#[pyfunction]
fn call<'py>(
    py: Python<'py>,
    name: &str,
    ints: Vec<i64>,
    scalars: Vec<Bound<'py, PyComplex>>,
    arrays: Vec<Option<Arg>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    run(py, blas::call, name, &ints, &scalars, &arrays)
}

/// `call` of BLAS or LAPACK.
type Call = fn(&str, &[i64], &[Complex<f64>], &[Option<&Array>]) -> sciers::Result<Vec<Value>>;

/// The results of `f`, without the lock of the interpreter while it computes.
pub fn run<'py>(
    py: Python<'py>,
    f: Call,
    name: &str,
    ints: &[i64],
    scalars: &[Bound<'py, PyComplex>],
    arrays: &[Option<Arg>],
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let scalars: Vec<_> = scalars
        .iter()
        .map(|x| Complex::new(x.real(), x.imag()))
        .collect();
    let arrays: Vec<Option<&Array>> = arrays.iter().map(|a| a.as_ref().map(|a| &a.0)).collect();
    let results = py
        .detach(|| f(name, ints, &scalars, &arrays))
        .map_err(|e| to_py(py, e))?;
    results.into_iter().map(|x| give(py, x)).collect()
}

fn give(py: Python<'_>, x: Value) -> PyResult<Bound<'_, PyAny>> {
    match x {
        Value::Array(a) => to_python(py, a),
        Value::Real(x) => Ok(x.into_pyobject(py)?.into_any()),
        Value::Complex(x) => Ok(PyComplex::from_doubles(py, x.re, x.im).into_any()),
        Value::Index(i) => Ok(i.into_pyobject(py)?.into_any()),
        _ => unreachable!("BLAS and LAPACK give no other results"),
    }
}

/// A function of BLAS or LAPACK for the arguments that need no care.
#[pyclass(frozen)]
struct Quick(Library);

enum Library {
    Blas(Routine),
    /// With whether arrays of integers have 32 bits.
    Lapack(lapack::Routine, bool),
}

#[pymethods]
impl Quick {
    #[staticmethod]
    fn blas(name: &str) -> Option<Self> {
        Routine::named(name).map(|f| Quick(Library::Blas(f)))
    }

    /// `None` for the functions that no arguments are plain enough for.
    #[staticmethod]
    fn lapack(name: &str, narrow: bool) -> Option<Self> {
        let routine = lapack::Routine::named(name).filter(lapack::Routine::is_plain)?;
        Some(Quick(Library::Lapack(routine, narrow)))
    }

    /// The results for numbers and then plain arrays of the type of the function, with the defaults
    /// for all else, or `None`: see `Routine::plain`.
    fn call<'py>(&self, args: &Bound<'py, PyTuple>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = args.py();
        let (mut scalars, mut arrays) = (Vec::new(), Vec::new());
        for a in args.iter_borrowed() {
            if is_array(&a)? {
                arrays.push(a.extract::<Arg>()?.0);
            } else if let (true, Some((x, _))) = (arrays.is_empty(), number(&a)?) {
                scalars.push(Complex::new(x, 0.0));
            } else {
                return Ok(None);
            }
        }
        let arrays: Vec<&Array> = arrays.iter().collect();
        // Letting other threads run costs as much as a few elements do.
        let plain = || match self.0 {
            Library::Blas(f) => f.plain(&scalars, &arrays),
            Library::Lapack(f, _) if scalars.is_empty() => f.plain(&arrays),
            Library::Lapack(..) => Ok(None),
        };
        let r = match arrays.iter().all(|a| a.len() < 100) {
            true => plain(),
            false => py.detach(plain),
        };
        let Some(mut out) = r.map_err(|e| to_py(py, e))? else {
            return Ok(None);
        };
        if let Library::Lapack(_, true) = self.0 {
            for x in &mut out {
                if let Value::Array(a) = x
                    && a.dtype() == DType::I64
                {
                    *x = Value::Array(a.astype(DType::I32).map_err(|e| to_py(py, e))?);
                }
            }
        }
        Ok(Some(if out.len() == 1 {
            give(py, out.remove(0))?
        } else {
            let out = out.into_iter().map(|x| give(py, x));
            PyTuple::new(py, out.collect::<PyResult<Vec<_>>>()?)?.into_any()
        }))
    }
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_blas")?;
    m.add_class::<Quick>()?;
    m.add_function(wrap_pyfunction!(names, &m)?)?;
    m.add_function(wrap_pyfunction!(call, &m)?)?;
    Ok(m)
}
