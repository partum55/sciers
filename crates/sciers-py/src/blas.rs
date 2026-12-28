//! `sciers._sciers._blas`: what `sciers/linalg/_f2py.py` calls for BLAS.

use numers::{Array, Complex, DType};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyComplex, PyDict, PyInt, PyString, PyTuple};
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

/// A function of BLAS or LAPACK: the class that `Routine` of `sciers/linalg/_f2py.py` extends.
///
/// Arguments that need no care go straight to the core; all others to `_family` in Python.
#[pyclass(frozen, subclass)]
struct Quick {
    library: Library,
    /// The names of the arguments.
    names: Py<PyTuple>,
}

enum Library {
    Blas(Routine),
    /// With whether arrays of integers have 32 bits.
    Lapack(lapack::Routine, bool),
    /// No arguments are plain enough.
    None,
}

#[pymethods]
impl Quick {
    #[new]
    fn new(name: &str, blas: bool, narrow: bool, names: Py<PyTuple>) -> Self {
        let library = match blas {
            true => Routine::named(name).map(Library::Blas),
            false => lapack::Routine::named(name)
                .filter(lapack::Routine::is_plain)
                .map(|f| Library::Lapack(f, narrow)),
        };
        Quick {
            library: library.unwrap_or(Library::None),
            names,
        }
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Some(out) = slf.get().plain(args, kwargs)? {
            return Ok(out);
        }
        let all: Vec<_> = [slf.as_any().clone()].into_iter().chain(args).collect();
        let family = slf.getattr(intern!(slf.py(), "_family"))?;
        family.call(PyTuple::new(slf.py(), all)?, kwargs)
    }
}

impl Quick {
    /// The results for numbers and plain arrays of the type of the function in the usual order, with
    /// `lower` or the defaults for all else, or `None`: see `Routine::plain`.
    fn plain<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = args.py();
        if let Library::None = self.library {
            return Ok(None);
        }
        let mut lower = None;
        for (key, value) in kwargs.into_iter().flatten() {
            let key = key.cast::<PyString>()?;
            let flag =
                value.is_exact_instance_of::<PyBool>() || value.is_exact_instance_of::<PyInt>();
            match key.to_str()? {
                // Any integer is a flag for these, and none of them matters.
                name if flag
                    && name.starts_with("overwrite_")
                    && self.names.bind(py).contains(key)? => {}
                "lower" if flag => match value.extract::<i64>() {
                    Ok(x @ (0 | 1)) => lower = Some(x),
                    _ => return Ok(None),
                },
                _ => return Ok(None),
            }
        }
        let (mut scalars, mut arrays) = (Vec::new(), Vec::new());
        // How many arrays there are before the numbers.
        let mut before = 0;
        for a in args.iter_borrowed() {
            if is_array(&a)? {
                arrays.push(a.extract::<Arg>()?.0);
            } else if let Some((x, _)) = number(&a)? {
                if scalars.is_empty() {
                    before = arrays.len();
                }
                if before != arrays.len() {
                    return Ok(None);
                }
                scalars.push(Complex::new(x, 0.0));
            } else {
                return Ok(None);
            }
        }
        let arrays: Vec<&Array> = arrays.iter().collect();
        // Letting other threads run costs as much as a few elements do.
        let plain = || match self.library {
            Library::Blas(f) if before == if f.family == "rot" { 2 } else { 0 } => {
                f.plain_with(&scalars, &arrays, lower)
            }
            Library::Lapack(f, _) if before == 0 => f.plain_with(&scalars, &arrays, lower),
            _ => Ok(None),
        };
        let r = match arrays.iter().all(|a| a.len() < 100) {
            true => plain(),
            false => py.detach(plain),
        };
        let Some(mut out) = r.map_err(|e| to_py(py, e))? else {
            return Ok(None);
        };
        if let Library::Lapack(_, true) = self.library {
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
