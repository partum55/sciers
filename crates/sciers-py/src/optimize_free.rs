//! The methods of `minimize` that take no derivatives: COBYLA and COBYQA.

use numers::Array;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sciers::optimize::{
    Bounds, CobylaIterate, CobylaOptions, CobyqaOptions, LinearIntervals, LinearRows,
    NonlinearInterval, cobyla, cobyqa,
};

use crate::bridge::{Arg, to_python};
use crate::caller::Caller;
use crate::optimize::Dict;

/// `A` with a row for each constraint, and `b`.
type Rows = (Vec<Vec<f64>>, Vec<f64>);

fn rows((a, b): Rows) -> LinearRows {
    LinearRows { a, b }
}

/// `calc(x)` gives the function and the values of `c(x) <= 0`.
#[pyfunction]
#[pyo3(name = "cobyla")]
#[allow(clippy::too_many_arguments)]
fn linear_models<'py>(
    py: Python<'py>,
    calc: Bound<'py, PyAny>,
    x0: Arg,
    inequalities: Rows,
    equalities: Rows,
    limits: Option<(Vec<f64>, Vec<f64>)>,
    callback: Option<Bound<'py, PyAny>>,
    rhobeg: f64,
    rhoend: f64,
    maxfun: usize,
    ctol: f64,
    ftarget: f64,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let mut calc = |x: &Array| {
        let call = || {
            let y = calc.call1((to_python(py, x.clone())?,))?;
            let (f, c): (f64, Arg) = y.extract()?;
            Ok((f, c.0))
        };
        caller.keep(call())
    };
    let mut stop = |i: &CobylaIterate| {
        let call = || {
            let Some(callback) = &callback else {
                return Ok(false);
            };
            let x = to_python(py, i.x.clone())?;
            callback
                .call1((x, i.fun, i.nfev, i.nit, i.violation))?
                .is_truthy()
        };
        caller.keep(call())
    };
    let options = CobylaOptions {
        rhobeg,
        rhoend,
        maxfun,
        ctol,
        ftarget,
    };
    let bounds = limits.map(|(lower, upper)| Bounds { lower, upper });
    let r = cobyla(
        &mut calc,
        &x0.0,
        &rows(inequalities),
        &rows(equalities),
        bounds.as_ref(),
        options,
        Some(&mut stop),
    );
    let r = caller.finish(r)?;
    let d = PyDict::new(py);
    d.set_item("x", to_python(py, r.x)?)?;
    d.set_item("fun", r.fun)?;
    d.set_item("maxcv", r.violation)?;
    d.set_item("nfev", r.nfev)?;
    d.set_item("status", r.status as i32)?;
    Ok(d)
}

/// `linear` is `(A, lb, ub)` and `nonlinear` `(fun, lb, ub)` for each constraint.
#[pyfunction]
#[pyo3(name = "cobyqa")]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn quadratic_models<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x0: Arg,
    linear: Vec<(Vec<Vec<f64>>, Vec<f64>, Vec<f64>)>,
    nonlinear: Vec<(Bound<'py, PyAny>, Vec<f64>, Vec<f64>)>,
    limits: Option<(Vec<f64>, Vec<f64>)>,
    callback: Option<Bound<'py, PyAny>>,
    rhobeg: f64,
    rhoend: f64,
    maxfev: Option<usize>,
    maxiter: Option<usize>,
    target: f64,
    feasibility_tol: f64,
    scale: bool,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let linear: Vec<_> = linear
        .into_iter()
        .map(|(a, lower, upper)| LinearIntervals { a, lower, upper })
        .collect();
    let mut functions: Vec<_> = nonlinear
        .iter()
        .map(|(fun, _, _)| {
            let caller = &caller;
            move |x: &Array| caller.vector(fun, x)
        })
        .collect();
    let mut constraints: Vec<_> = functions
        .iter_mut()
        .zip(&nonlinear)
        .map(|(fun, (_, lower, upper))| NonlinearInterval {
            fun,
            lower: lower.clone(),
            upper: upper.clone(),
        })
        .collect();
    let mut f = |x: &Array| caller.scalar(&f, x);
    let mut stop = |x: &Array, y: f64| match &callback {
        Some(callback) => caller.stop(callback, x, y),
        None => Ok(false),
    };
    let options = CobyqaOptions {
        rhobeg,
        rhoend,
        maxfev,
        maxiter,
        target,
        feasibility_tol,
        scale,
    };
    let bounds = limits.map(|(lower, upper)| Bounds { lower, upper });
    let r = cobyqa(
        &mut f,
        &x0.0,
        &linear,
        &mut constraints,
        bounds.as_ref(),
        options,
        callback.is_some().then_some(&mut stop as _),
    );
    drop(constraints);
    drop(functions);
    let r = caller.finish(r)?;
    let d = PyDict::new(py);
    d.set_item("x", to_python(py, r.x)?)?;
    d.set_item("fun", r.fun)?;
    d.set_item("maxcv", r.violation)?;
    d.set_item("nfev", r.nfev)?;
    d.set_item("nit", r.nit)?;
    d.set_item("status", r.status as i32)?;
    d.set_item("success", r.success)?;
    Ok(d)
}

pub(crate) fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(linear_models, m)?)?;
    m.add_function(wrap_pyfunction!(quadratic_models, m)?)?;
    Ok(())
}
