//! `sciers._sciers._special`: what `sciers/special.py` calls.

use numers::{Array, Error};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use sciers::special::{self, Family, Function};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Out<'py> = PyResult<Bound<'py, PyAny>>;
type Pair<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

fn pair<'py>(py: Python<'py>, r: numers::Result<(Array, Array)>) -> Pair<'py> {
    let (a, b) = r.map_err(|e| to_py(py, e))?;
    Ok((to_python(py, a)?, to_python(py, b)?))
}

/// The function of that name, of every element of arrays that are broadcast together: an array,
/// or a tuple of them if it has several results.
#[pyfunction]
fn call<'py>(py: Python<'py>, name: &str, args: Vec<Arg>) -> Out<'py> {
    let args: Vec<&Array> = args.iter().map(|a| &a.0).collect();
    let r = py.detach(|| {
        let f = match args.iter().any(|a| a.dtype().is_complex()) {
            true => Function::named_complex(name),
            false => Function::named(name),
        };
        match f {
            Some(f) => f.call_all(&args),
            None => Err(Error::Value(format!("there is no function {name}"))),
        }
    });
    let mut out = r.map_err(|e| to_py(py, e))?;
    if out.len() == 1 {
        return to_python(py, out.remove(0));
    }
    let out = out.into_iter().map(|a| to_python(py, a));
    Ok(PyTuple::new(py, out.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

/// The kinds of errors that SciPy reports for these values, as names and words.
#[pyfunction]
fn errors(
    py: Python<'_>,
    name: &str,
    args: Vec<Arg>,
    result: Arg,
) -> PyResult<Vec<(&'static str, &'static str)>> {
    let args: Vec<&Array> = args.iter().map(|a| &a.0).collect();
    let r = py.detach(|| special::errors(name, &args, &result.0));
    let found = r.map_err(|e| to_py(py, e))?;
    Ok(found.into_iter().map(|e| (e.name(), e.message())).collect())
}

/// The numbers of Bernoulli, or of Euler.
#[pyfunction]
fn numbers(py: Python<'_>, n: usize, euler: bool) -> Out<'_> {
    let f = if euler {
        special::euler
    } else {
        special::bernoulli
    };
    let values = py.detach(|| f(n));
    let len = values.len();
    to_python(
        py,
        Array::from_vec(values, &[len]).map_err(|e| to_py(py, e))?,
    )
}

#[pyfunction]
fn lambertw(py: Python<'_>, z: Arg, k: Arg) -> Out<'_> {
    let r = py.detach(|| special::lambertw(&z.0, &k.0));
    to_python(py, r.map_err(|e| to_py(py, e))?)
}

#[pyfunction]
fn logsumexp(py: Python<'_>, a: Arg, axes: Option<Vec<isize>>, b: Option<Arg>) -> Pair<'_> {
    let r = py.detach(|| special::logsumexp(&a.0, axes.as_deref(), b.as_ref().map(|b| &b.0)));
    pair(py, r)
}

#[pyfunction]
fn softmax(py: Python<'_>, x: Arg, axes: Option<Vec<isize>>, log: bool) -> Out<'_> {
    let f = if log {
        special::log_softmax
    } else {
        special::softmax
    };
    let r = py.detach(|| f(&x.0, axes.as_deref()));
    to_python(py, r.map_err(|e| to_py(py, e))?)
}

/// The points and weights of Gauss's quadrature on a family, and the integral of its weight.
#[pyfunction]
fn gauss_points<'py>(
    py: Python<'py>,
    family: &str,
    n: usize,
    a: f64,
    b: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, f64)> {
    let family = match family {
        "legendre" => Family::Legendre,
        "chebyt" => Family::ChebyshevT,
        "chebyu" => Family::ChebyshevU,
        "jacobi" => Family::Jacobi(a, b),
        "laguerre" => Family::Laguerre(a),
        "hermite" => Family::Hermite,
        _ => Family::HermiteNorm,
    };
    let r = py.detach(|| special::gauss_points(family, n));
    let (x, w, total) = r.map_err(|e| to_py(py, e))?;
    Ok((to_python(py, x)?, to_python(py, w)?, total))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_special")?;
    m.add_function(wrap_pyfunction!(call, &m)?)?;
    m.add_function(wrap_pyfunction!(lambertw, &m)?)?;
    m.add_function(wrap_pyfunction!(errors, &m)?)?;
    m.add_function(wrap_pyfunction!(numbers, &m)?)?;
    m.add_function(wrap_pyfunction!(logsumexp, &m)?)?;
    m.add_function(wrap_pyfunction!(softmax, &m)?)?;
    m.add_function(wrap_pyfunction!(gauss_points, &m)?)?;
    Ok(m)
}
