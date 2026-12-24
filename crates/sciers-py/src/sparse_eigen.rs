//! `sciers._sciers._sparse_eigen`: what `sciers/sparse/linalg/_eigen.py` calls.

use numers::{Complex, Result};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::sparse::linalg::{
    self, EigenOptions, LobpcgOptions, Part, ShiftMode, SvdSolver, SvdsOptions, Which,
};

use crate::bridge::{Arg, to_python};
use crate::caller::Caller;
use crate::sparse_iterative::{Operator, as_dyn};

fn optional<'py>(py: Python<'py>, a: Option<numers::Array>) -> PyResult<Option<Bound<'py, PyAny>>> {
    a.map(|a| to_python(py, a)).transpose()
}

/// `which` of `eigs` and `eigsh`.
fn which_of(which: &str) -> PyResult<Which> {
    Ok(match which {
        "LM" => Which::LargestMagnitude,
        "SM" => Which::SmallestMagnitude,
        "LA" | "LR" => Which::LargestReal,
        "SA" | "SR" => Which::SmallestReal,
        "LI" => Which::LargestImaginary,
        "SI" => Which::SmallestImaginary,
        "BE" => Which::BothEnds,
        _ => return Err(PyValueError::new_err(format!("unknown which: {which}"))),
    })
}

/// `(values, vectors, converged, iterations)`.
type Found<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>, bool, usize);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn eigen<'py>(
    py: Python<'py>,
    symmetric: bool,
    a: Bound<'py, PyAny>,
    k: usize,
    which: &str,
    m: Option<Bound<'py, PyAny>>,
    solve: Option<Bound<'py, PyAny>>,
    sigma: Option<(f64, f64)>,
    mode: &str,
    imaginary: bool,
    v0: Option<Arg>,
    ncv: Option<usize>,
    maxiter: Option<usize>,
    tol: f64,
    values_only: bool,
) -> PyResult<Found<'py>> {
    let which = which_of(which)?;
    let mode = match mode {
        "buckling" => ShiftMode::Buckling,
        "cayley" => ShiftMode::Cayley,
        _ => ShiftMode::Normal,
    };
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        let m = Operator::optional(m.as_ref(), &caller)?;
        let solve = Operator::optional(solve.as_ref(), &caller)?;
        let options = EigenOptions {
            which,
            mass: as_dyn(&m),
            solve: as_dyn(&solve),
            sigma: sigma.map(|(re, im)| Complex { re, im }),
            mode,
            part: if imaginary {
                Part::Imaginary
            } else {
                Part::Real
            },
            v0: v0.map(|v| v.0),
            ncv,
            maxiter,
            tol,
            values_only,
        };
        match symmetric {
            true => linalg::eigsh(&a, k, options),
            false => linalg::eigs(&a, k, options),
        }
    };
    let found = caller.finish(found)?;
    Ok((
        to_python(py, found.values)?,
        optional(py, found.vectors)?,
        found.converged,
        found.iterations,
    ))
}

/// `(values, vectors, lambda history, residual history, warnings)`.
type Block<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
    Vec<String>,
);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lobpcg<'py>(
    py: Python<'py>,
    a: Bound<'py, PyAny>,
    x: Arg,
    b: Option<Bound<'py, PyAny>>,
    m: Option<Bound<'py, PyAny>>,
    y: Option<Arg>,
    tol: Option<f64>,
    maxiter: Option<usize>,
    largest: bool,
    restart_control: i32,
    log: Option<Bound<'py, PyAny>>,
) -> PyResult<Block<'py>> {
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        let b = Operator::optional(b.as_ref(), &caller)?;
        let m = Operator::optional(m.as_ref(), &caller)?;
        let mut log = log.map(|f| {
            let caller = &caller;
            move |line: &str| -> Result<()> { caller.keep(f.call1((line,)).map(drop)) }
        });
        let options = LobpcgOptions {
            b: as_dyn(&b),
            m: as_dyn(&m),
            y: y.map(|y| y.0),
            tol,
            maxiter,
            largest,
            restart_control,
            log: log
                .as_mut()
                .map(|f| f as &mut dyn FnMut(&str) -> Result<()>),
        };
        linalg::lobpcg(&a, &x.0, options)
    };
    let found = caller.finish(found)?;
    Ok((
        to_python(py, found.values)?,
        to_python(py, found.vectors)?,
        found.lambda_history,
        found.residual_history,
        found.warnings,
    ))
}

/// `(u, s, vh, converged, warnings)`.
type Singular<'py> = (
    Option<Bound<'py, PyAny>>,
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
    bool,
    Vec<String>,
);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn svds<'py>(
    py: Python<'py>,
    a: Bound<'py, PyAny>,
    k: usize,
    smallest: bool,
    solver: &str,
    ncv: Option<usize>,
    tol: f64,
    v0: Option<Arg>,
    maxiter: Option<usize>,
    no_u: bool,
    no_vh: bool,
) -> PyResult<Singular<'py>> {
    let solver = match solver {
        "lobpcg" => SvdSolver::Lobpcg,
        "propack" => SvdSolver::Propack,
        _ => SvdSolver::Arpack,
    };
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        let options = SvdsOptions {
            smallest,
            solver,
            ncv,
            tol,
            v0: v0.map(|v| v.0),
            maxiter,
            no_u,
            no_vh,
        };
        linalg::svds(&a, k, options)
    };
    let found = caller.finish(found)?;
    Ok((
        optional(py, found.u)?,
        to_python(py, found.s)?,
        optional(py, found.vh)?,
        found.converged,
        found.warnings,
    ))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_sparse_eigen")?;
    m.add_function(wrap_pyfunction!(eigen, &m)?)?;
    m.add_function(wrap_pyfunction!(lobpcg, &m)?)?;
    m.add_function(wrap_pyfunction!(svds, &m)?)?;
    Ok(m)
}
