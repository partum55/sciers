//! `sciers._sciers._integrate_bvp`: `solve_bvp`.

use numers::Array;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use sciers::integrate::{self, BcJac, Bvp, BvpIteration, BvpJac, BvpOptions, BvpStatus};

use crate::bridge::{Arg, to_python};
use crate::caller::{Caller, as_real_as};

/// Calls `f` with two arrays, and with the parameters if there are any.
fn call<'py>(
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    a: &Array,
    b: &Array,
    p: &Array,
) -> PyResult<Bound<'py, PyAny>> {
    let mut args = vec![to_python(py, a.clone())?, to_python(py, b.clone())?];
    if !p.is_empty() {
        args.push(to_python(py, p.clone())?);
    }
    f.call1(PyTuple::new(py, args)?)
}

/// A dict with the solution. `watch` gets `(iteration, residual, bc_residual, nodes, added)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn solve_bvp<'py>(
    py: Python<'py>,
    fun: Bound<'py, PyAny>,
    bc: Bound<'py, PyAny>,
    x: Arg,
    y: Arg,
    p: Arg,
    singular: Option<Arg>,
    fun_jac: Option<Bound<'py, PyAny>>,
    bc_jac: Option<Bound<'py, PyAny>>,
    tol: f64,
    bc_tol: Option<f64>,
    max_nodes: usize,
    watch: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let caller = Caller::new(py);
    let array = |f: &Bound<'py, PyAny>, a: &Array, b: &Array, p: &Array| {
        caller.keep(call(py, f, a, b, p).and_then(|r| as_real_as(r.extract::<Arg>()?.0, b)))
    };
    let mut f = |a: &Array, b: &Array, p: &Array| array(&fun, a, b, p);
    let mut ends = |a: &Array, b: &Array, p: &Array| array(&bc, a, b, p);
    let mut f_jac = |a: &Array, b: &Array, p: &Array| {
        let jac = fun_jac.as_ref().expect("only called if given");
        let get = || {
            let r = call(py, jac, a, b, p)?;
            if p.is_empty() {
                return Ok((as_real_as(r.extract::<Arg>()?.0, b)?, None));
            }
            let (dy, dp): (Arg, Arg) = r.extract()?;
            Ok((as_real_as(dy.0, b)?, Some(as_real_as(dp.0, b)?)))
        };
        caller.keep(get())
    };
    let mut ends_jac = |a: &Array, b: &Array, p: &Array| {
        let jac = bc_jac.as_ref().expect("only called if given");
        let get = || {
            let r = call(py, jac, a, b, p)?;
            if p.is_empty() {
                let (da, db): (Arg, Arg) = r.extract()?;
                return Ok((as_real_as(da.0, b)?, as_real_as(db.0, b)?, None));
            }
            let (da, db, dp): (Arg, Arg, Arg) = r.extract()?;
            Ok((
                as_real_as(da.0, b)?,
                as_real_as(db.0, b)?,
                Some(as_real_as(dp.0, b)?),
            ))
        };
        caller.keep(get())
    };
    let problem = Bvp {
        fun: &mut f,
        bc: &mut ends,
        fun_jac: fun_jac.is_some().then_some(&mut f_jac as BvpJac<'_>),
        bc_jac: bc_jac.is_some().then_some(&mut ends_jac as BcJac<'_>),
        singular: singular.as_ref().map(|s| &s.0),
    };
    let options = BvpOptions {
        tol,
        bc_tol,
        max_nodes,
    };
    let mut raised = None;
    let mut tell = |i: &BvpIteration| {
        let args = (i.iteration, i.residual, i.bc_residual, i.nodes, i.added);
        if let Some(Err(e)) = watch.as_ref().map(|w| w.call1(args)) {
            raised.get_or_insert(e);
        }
    };
    let r = integrate::solve_bvp(problem, &x.0, &y.0, &p.0, &options, Some(&mut tell));
    let r = caller.finish(r)?;
    if let Some(e) = raised {
        return Err(e);
    }
    let d = PyDict::new(py);
    d.set_item("x", to_python(py, r.x)?)?;
    d.set_item("y", to_python(py, r.y)?)?;
    d.set_item("yp", to_python(py, r.yp)?)?;
    d.set_item("p", to_python(py, r.p)?)?;
    d.set_item("c", to_python(py, r.sol.c)?)?;
    d.set_item("rms_residuals", to_python(py, r.residuals)?)?;
    d.set_item("niter", r.last.iteration)?;
    d.set_item("residual", r.last.residual)?;
    d.set_item("bc_residual", r.last.bc_residual)?;
    let status = match r.status {
        BvpStatus::Converged => 0,
        BvpStatus::TooManyNodes => 1,
        BvpStatus::Singular => 2,
        BvpStatus::BoundaryResidual => 3,
    };
    d.set_item("status", status)?;
    Ok(d)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_integrate_bvp")?;
    m.add_function(wrap_pyfunction!(solve_bvp, &m)?)?;
    Ok(m)
}
