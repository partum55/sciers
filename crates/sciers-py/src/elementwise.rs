//! `sciers._sciers._elementwise`: what `sciers/_elementwise.py` calls, for `integrate.tanhsinh`
//! and `nsum`, `optimize.elementwise` and `differentiate`.
//!
//! A function of the core is `f(problems, x)`: the indices of the problems that go on and a row
//! of points for each, one dimensional if a row is one point. A monitor gets a dict of all the
//! results and stops with `True`.

use numers::{Array, Complex, Error, Item, Result};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sciers::differentiate::{Derivative, DerivativeOptions, derivative};
use sciers::elementwise::Precision;
use sciers::integrate::{Integral, NsumOptions, Sum, TanhSinhOptions, nsum, tanhsinh};
use sciers::optimize::elementwise::{
    Minimum, MinimumTolerances, Root, RootTolerances, Search, bracket_minimum, bracket_root,
    find_minimum, find_root,
};

use crate::bridge::{Arg, to_python};
use crate::caller::Caller;
use crate::error::to_py;

type Out<'py> = PyResult<Bound<'py, PyDict>>;

fn precision(single: bool) -> Precision {
    if single {
        Precision::SINGLE
    } else {
        Precision::DOUBLE
    }
}

/// The values of the Python function `f` at the rows `x` of the problems `which`.
fn batch<T: Item>(
    caller: &Caller<'_>,
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    which: &[usize],
    x: &[f64],
) -> Result<Vec<T>> {
    let columns = x.len().checked_div(which.len()).unwrap_or(0);
    let shape: &[usize] = match columns {
        1 => &[which.len()],
        _ => &[which.len(), columns],
    };
    let which: Vec<i64> = which.iter().map(|&i| i as i64).collect();
    let which = Array::from_vec(which, &[shape[0]])?;
    let x = Array::from_vec(x.to_vec(), shape)?;
    let call = || {
        let y = f.call1((to_python(py, which)?, to_python(py, x)?))?;
        Ok(y.extract::<Arg>()?.0)
    };
    let y = caller.keep(call())?;
    y.to_vec::<T>()
        .ok_or_else(|| Error::Type("the values of the function have another dtype".into()))
}

fn put<'py, T: Item>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    name: &str,
    v: Vec<T>,
) -> PyResult<()> {
    let len = v.len();
    let a = Array::from_vec(v, &[len]).map_err(|e| to_py(py, e))?;
    d.set_item(name, to_python(py, a)?)
}

/// A dict of an array for each field.
macro_rules! dict {
    ($py:expr, $results:expr, $($name:literal: $value:expr),+ $(,)?) => {{
        let d = PyDict::new($py);
        $( put($py, &d, $name, $results.iter().map($value).collect())?; )+
        Ok(d)
    }};
}

fn integrals<'py>(py: Python<'py>, r: &[Integral]) -> Out<'py> {
    dict!(py, r, "integral": |r| r.integral, "error": |r| r.error, "status": |r| r.status,
          "nfev": |r| r.nfev as i32, "maxlevel": |r| r.maxlevel as i32)
}

fn roots<'py>(py: Python<'py>, r: &[Root]) -> Out<'py> {
    dict!(py, r, "x": |r| r.x, "f_x": |r| r.f, "xl": |r| r.left, "fl": |r| r.f_left,
          "xr": |r| r.right, "fr": |r| r.f_right, "status": |r| r.status,
          "nit": |r| r.nit as i32, "nfev": |r| r.nfev as i32)
}

fn minima<'py>(py: Python<'py>, r: &[Minimum]) -> Out<'py> {
    dict!(py, r, "x": |r| r.x, "f_x": |r| r.f, "xm": |r| r.x, "fm": |r| r.f, "xl": |r| r.left, "fl": |r| r.f_left,
          "xr": |r| r.right, "fr": |r| r.f_right, "status": |r| r.status,
          "nit": |r| r.nit as i32, "nfev": |r| r.nfev as i32)
}

fn derivatives<'py>(py: Python<'py>, r: &[Derivative]) -> Out<'py> {
    dict!(py, r, "df": |r| r.df, "error": |r| r.error, "status": |r| r.status,
          "nit": |r| r.nit as i32, "nfev": |r| r.nfev as i32)
}

/// The monitor of the core that calls the Python one.
fn watch<R>(
    caller: &Caller<'_>,
    monitor: &Bound<'_, PyAny>,
    results: PyResult<Bound<'_, PyDict>>,
    _: &[R],
) -> Result<bool> {
    let results = caller.keep(results)?;
    caller.keep(monitor.call1((results,)).and_then(|x| x.is_truthy()))
}

#[pyfunction]
#[pyo3(name = "tanhsinh")]
#[allow(clippy::too_many_arguments)]
fn py_tanhsinh<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: Vec<f64>,
    b: Vec<f64>,
    log: bool,
    minlevel: usize,
    maxlevel: usize,
    atol: Option<f64>,
    rtol: Option<f64>,
    single: bool,
    every: bool,
    monitor: Option<Bound<'py, PyAny>>,
) -> Out<'py> {
    let options = TanhSinhOptions {
        log,
        minlevel,
        maxlevel,
        atol,
        rtol,
        precision: precision(single),
        every,
    };
    let caller = Caller::new(py);
    let mut f = |which: &[usize], x: &[f64]| batch::<Complex<f64>>(&caller, py, &f, which, x);
    let mut see = monitor
        .as_ref()
        .map(|m| |r: &[Integral]| watch(&caller, m, integrals(py, r), r));
    let see = see
        .as_mut()
        .map(|s| s as &mut dyn FnMut(&[Integral]) -> Result<bool>);
    let r = tanhsinh(&mut f, &a, &b, &options, see);
    integrals(py, &caller.finish(r)?)
}

#[pyfunction]
#[pyo3(name = "nsum")]
#[allow(clippy::too_many_arguments)]
fn py_nsum<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: Vec<f64>,
    b: Vec<f64>,
    step: Vec<f64>,
    log: bool,
    maxterms: usize,
    atol: Option<f64>,
    rtol: Option<f64>,
    single: bool,
) -> Out<'py> {
    let options = NsumOptions {
        log,
        maxterms,
        atol,
        rtol,
        precision: precision(single),
    };
    let caller = Caller::new(py);
    let mut f = |which: &[usize], x: &[f64]| batch::<f64>(&caller, py, &f, which, x);
    let r = nsum(&mut f, &a, &b, &step, &options);
    let r: Vec<Sum> = caller.finish(r)?;
    dict!(py, r, "sum": |r| r.sum, "error": |r| r.error, "status": |r| r.status,
          "nfev": |r| r.nfev as i32)
}

#[pyfunction]
#[pyo3(name = "find_root")]
#[allow(clippy::too_many_arguments)]
fn py_find_root<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: Vec<f64>,
    b: Vec<f64>,
    tolerances: [f64; 4],
    single: bool,
    maxiter: Option<usize>,
    monitor: Option<Bound<'py, PyAny>>,
) -> Out<'py> {
    let [xatol, xrtol, fatol, frtol] = tolerances;
    let tolerances = RootTolerances {
        xatol,
        xrtol,
        fatol,
        frtol,
    };
    let caller = Caller::new(py);
    let mut f = |which: &[usize], x: &[f64]| batch::<f64>(&caller, py, &f, which, x);
    let mut see = monitor
        .as_ref()
        .map(|m| |r: &[Root]| watch(&caller, m, roots(py, r), r));
    let see = see
        .as_mut()
        .map(|s| s as &mut dyn FnMut(&[Root]) -> Result<bool>);
    let r = find_root(&mut f, &a, &b, &tolerances, precision(single), maxiter, see);
    roots(py, &caller.finish(r)?)
}

#[pyfunction]
#[pyo3(name = "find_minimum")]
#[allow(clippy::too_many_arguments)]
fn py_find_minimum<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: Vec<f64>,
    m: Vec<f64>,
    b: Vec<f64>,
    tolerances: [f64; 4],
    single: bool,
    maxiter: usize,
    monitor: Option<Bound<'py, PyAny>>,
) -> Out<'py> {
    let [xatol, xrtol, fatol, frtol] = tolerances;
    let tolerances = MinimumTolerances {
        xatol,
        xrtol,
        fatol,
        frtol,
    };
    let caller = Caller::new(py);
    let mut f = |which: &[usize], x: &[f64]| batch::<f64>(&caller, py, &f, which, x);
    let mut see = monitor
        .as_ref()
        .map(|mon| |r: &[Minimum]| watch(&caller, mon, minima(py, r), r));
    let see = see
        .as_mut()
        .map(|s| s as &mut dyn FnMut(&[Minimum]) -> Result<bool>);
    let r = find_minimum(
        &mut f,
        &a,
        &m,
        &b,
        &tolerances,
        precision(single),
        maxiter,
        see,
    );
    minima(py, &caller.finish(r)?)
}

#[pyfunction]
#[pyo3(name = "bracket_root")]
#[allow(clippy::too_many_arguments)]
fn py_bracket_root<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    left: Vec<f64>,
    right: Vec<f64>,
    min: Vec<f64>,
    max: Vec<f64>,
    factor: Vec<f64>,
    single: bool,
    maxiter: usize,
) -> Out<'py> {
    let search = Search {
        min: &min,
        max: &max,
        factor: &factor,
        maxiter,
        precision: precision(single),
    };
    let caller = Caller::new(py);
    let mut f = |which: &[usize], x: &[f64]| batch::<f64>(&caller, py, &f, which, x);
    let r = bracket_root(&mut f, &left, &right, &search);
    let r = caller.finish(r)?;
    dict!(py, r, "xl": |r| r.left, "fl": |r| r.f_left, "xr": |r| r.right, "fr": |r| r.f_right,
          "status": |r| r.status, "nit": |r| r.nit as i32, "nfev": |r| r.nfev as i32)
}

#[pyfunction]
#[pyo3(name = "bracket_minimum")]
#[allow(clippy::too_many_arguments)]
fn py_bracket_minimum<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    left: Vec<f64>,
    middle: Vec<f64>,
    right: Vec<f64>,
    min: Vec<f64>,
    max: Vec<f64>,
    factor: Vec<f64>,
    single: bool,
    maxiter: usize,
) -> Out<'py> {
    let search = Search {
        min: &min,
        max: &max,
        factor: &factor,
        maxiter,
        precision: precision(single),
    };
    let caller = Caller::new(py);
    let mut f = |which: &[usize], x: &[f64]| batch::<f64>(&caller, py, &f, which, x);
    let r = bracket_minimum(&mut f, &left, &middle, &right, &search);
    let r = caller.finish(r)?;
    dict!(py, r, "xl": |r| r.left, "fl": |r| r.f_left, "xm": |r| r.middle, "fm": |r| r.f_middle,
          "xr": |r| r.right, "fr": |r| r.f_right, "status": |r| r.status,
          "nit": |r| r.nit as i32, "nfev": |r| r.nfev as i32)
}

#[pyfunction]
#[pyo3(name = "derivative")]
#[allow(clippy::too_many_arguments)]
fn py_derivative<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x: Vec<f64>,
    initial_step: Vec<f64>,
    direction: Vec<f64>,
    atol: Option<f64>,
    rtol: Option<f64>,
    maxiter: usize,
    order: usize,
    step_factor: f64,
    single: bool,
    every: bool,
    monitor: Option<Bound<'py, PyAny>>,
) -> Out<'py> {
    let options = DerivativeOptions {
        atol,
        rtol,
        maxiter,
        order,
        step_factor,
        precision: precision(single),
        every,
    };
    let caller = Caller::new(py);
    let mut f = |which: &[usize], x: &[f64]| batch::<f64>(&caller, py, &f, which, x);
    let mut see = monitor
        .as_ref()
        .map(|m| |r: &[Derivative]| watch(&caller, m, derivatives(py, r), r));
    let see = see
        .as_mut()
        .map(|s| s as &mut dyn FnMut(&[Derivative]) -> Result<bool>);
    let r = derivative(&mut f, &x, &initial_step, &direction, &options, see);
    derivatives(py, &caller.finish(r)?)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_elementwise")?;
    m.add_function(wrap_pyfunction!(py_tanhsinh, &m)?)?;
    m.add_function(wrap_pyfunction!(py_nsum, &m)?)?;
    m.add_function(wrap_pyfunction!(py_find_root, &m)?)?;
    m.add_function(wrap_pyfunction!(py_find_minimum, &m)?)?;
    m.add_function(wrap_pyfunction!(py_bracket_root, &m)?)?;
    m.add_function(wrap_pyfunction!(py_bracket_minimum, &m)?)?;
    m.add_function(wrap_pyfunction!(py_derivative, &m)?)?;
    Ok(m)
}
