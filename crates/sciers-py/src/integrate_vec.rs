//! `sciers._sciers._integrate_vec`: `quad_vec` and `cubature`.

use numers::Array;
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use sciers::integrate::{
    self, CubatureOptions, CubatureRule, Norm, QuadVecOptions, VecRule, VecStatus,
};

use crate::bridge::{Arg, to_python};
use crate::caller::{Caller, to_number};
use crate::error::to_py;

/// `f` of each of the arguments, by a function as Python's `map` if there is one.
fn each<'py>(
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    mapper: Option<&Bound<'py, PyAny>>,
    args: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>,
) -> PyResult<Vec<Array>> {
    let array = |y: Bound<'py, PyAny>| Ok(y.extract::<Arg>()?.0);
    match mapper {
        None => args.map(|x| array(f.call1((x?,))?)).collect(),
        Some(mapper) => {
            let args = args.collect::<PyResult<Vec<_>>>()?;
            let found = mapper.call1((f, PyList::new(py, args)?))?;
            found.try_iter()?.map(|y| array(y?)).collect()
        }
    }
}

/// A dict with the integral, its error, how it ended, and the intervals.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn quad_vec<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: f64,
    b: f64,
    epsabs: f64,
    epsrel: f64,
    norm: Option<Bound<'py, PyAny>>,
    max: bool,
    cache_size: f64,
    limit: usize,
    mapper: Option<Bound<'py, PyAny>>,
    points: Vec<f64>,
    rule: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let caller = Caller::new(py);
    let mut own = |x: &Array| {
        let norm = norm.as_ref().expect("only called if there is one");
        let call = || to_number(&norm.call1((to_python(py, x.clone())?,))?);
        caller.keep(call())
    };
    let options = QuadVecOptions {
        epsabs,
        epsrel,
        norm: match (norm.is_some(), max) {
            (true, _) => Norm::Own(&mut own),
            (_, true) => Norm::Max,
            _ => Norm::Two,
        },
        limit,
        points,
        rule: match rule {
            None => None,
            Some("gk21") => Some(VecRule::GaussKronrod21),
            Some("gk15") => Some(VecRule::GaussKronrod15),
            Some("trapezoid") => Some(VecRule::Trapezoid),
            Some(name) => {
                return Err(PyValueError::new_err(format!(
                    "unknown quadrature '{name}'"
                )));
            }
        },
        cache_size,
        // Enough points for some workers, and few enough to hold.
        batch: if mapper.is_some() { 8 } else { 1 },
    };
    let mut call = |xs: &[f64]| {
        let xs = xs.iter().map(|x| Ok(x.into_pyobject(py)?.into_any()));
        caller.keep(each(py, &f, mapper.as_ref(), xs))
    };
    let r = integrate::quad_vec(&mut call, a, b, options);
    let r = caller.finish(r)?;
    let d = PyDict::new(py);
    d.set_item("value", to_python(py, r.value)?)?;
    d.set_item("error", r.error)?;
    d.set_item("neval", r.neval)?;
    let status = match r.status {
        VecStatus::Converged => 0,
        VecStatus::Limit => 1,
        VecStatus::Roundoff => 2,
        VecStatus::NotFinite => 3,
    };
    d.set_item("status", status)?;
    d.set_item("intervals", r.intervals)?;
    d.set_item("integrals", to_python(py, r.integrals)?)?;
    d.set_item("errors", r.errors)?;
    Ok(d)
}

/// A region: `(estimate, error, a, b)`.
type Region<'py> = [Bound<'py, PyAny>; 4];

/// The integral, its error, whether it converged, the subdivisions, and the regions.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cubature<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: Arg,
    b: Arg,
    rule: &str,
    rtol: f64,
    atol: f64,
    max_subdivisions: Option<usize>,
    mapper: Option<Bound<'py, PyAny>>,
    points: Vec<Vec<f64>>,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    bool,
    usize,
    Vec<Region<'py>>,
)> {
    let caller = Caller::new(py);
    let options = CubatureOptions {
        rule: match rule {
            "gauss-kronrod" | "gk21" => CubatureRule::GaussKronrod21,
            "gk15" => CubatureRule::GaussKronrod15,
            "genz-malik" => CubatureRule::GenzMalik,
            _ => return Err(PyValueError::new_err(format!("unknown rule {rule}"))),
        },
        rtol,
        atol,
        max_subdivisions,
        points,
    };
    let mut call = |xs: &[Array]| {
        let xs = xs.iter().map(|x| to_python(py, x.clone()));
        caller.keep(each(py, &f, mapper.as_ref(), xs))
    };
    let r = integrate::cubature(&mut call, &a.0, &b.0, &options);
    let r = caller.finish(r)?;
    let regions = r.regions.into_iter().map(|r| {
        Ok([
            to_python(py, r.estimate)?,
            to_python(py, r.error)?,
            to_python(py, r.a)?,
            to_python(py, r.b)?,
        ])
    });
    Ok((
        to_python(py, r.estimate)?,
        to_python(py, r.error)?,
        r.converged,
        r.subdivisions,
        regions.collect::<PyResult<_>>()?,
    ))
}

/// The points of a rule on the sphere, as `(3, n)`, and their weights.
#[pyfunction]
fn lebedev_rule(py: Python<'_>, n: i64) -> PyResult<(Bound<'_, PyAny>, Bound<'_, PyAny>)> {
    let (x, w) = integrate::lebedev_rule(n).map_err(|e| match e {
        numers::Error::Value(message) => PyNotImplementedError::new_err(message),
        e => to_py(py, e),
    })?;
    Ok((to_python(py, x)?, to_python(py, w)?))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_integrate_vec")?;
    m.add_function(wrap_pyfunction!(quad_vec, &m)?)?;
    m.add_function(wrap_pyfunction!(cubature, &m)?)?;
    m.add_function(wrap_pyfunction!(lebedev_rule, &m)?)?;
    Ok(m)
}
