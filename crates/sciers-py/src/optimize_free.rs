//! The methods of `minimize` that take no derivatives: COBYLA.

use numers::Array;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sciers::optimize::{Bounds, CobylaIterate, CobylaOptions, LinearRows, cobyla};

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

pub(crate) fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(linear_models, m)?)?;
    Ok(())
}
