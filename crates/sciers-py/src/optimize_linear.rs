//! The part of `sciers._sciers._optimize` for assignments, isotonic regression and linear programs.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use sciers::optimize::{
    self, Bounds, FaqOptions, FaqStart, Integrality, LinearProgram, MixedOptions, ProgramOptions,
    ProgramStatus,
};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;
use crate::sparse::Matrix;

type Arrays<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

#[pyfunction]
fn linear_sum_assignment(py: Python<'_>, cost: Arg, maximize: bool) -> Arrays<'_> {
    let (rows, columns) = py
        .detach(|| optimize::linear_sum_assignment(&cost.0, maximize))
        .map_err(|e| to_py(py, e))?;
    Ok((to_python(py, rows)?, to_python(py, columns)?))
}

#[pyfunction]
fn isotonic_regression<'py>(
    py: Python<'py>,
    y: Arg,
    weights: Option<Arg>,
    increasing: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let weights = weights.map(|w| w.0);
    let fit = optimize::isotonic_regression(&y.0, weights.as_ref(), increasing)
        .map_err(|e| to_py(py, e))?;
    Ok((
        to_python(py, fit.x)?,
        to_python(py, fit.weights)?,
        to_python(py, fit.blocks)?,
    ))
}

type Found<'py> = PyResult<(Bound<'py, PyAny>, usize)>;

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn quadratic_assignment_faq<'py>(
    py: Python<'py>,
    a: Arg,
    b: Arg,
    maximize: bool,
    partial_match: Vec<(usize, usize)>,
    start: Option<Arg>,
    random: bool,
    order: Option<Vec<usize>>,
    max_iterations: usize,
    tolerance: f64,
) -> Found<'py> {
    let options = FaqOptions {
        maximize,
        partial_match,
        start: match start {
            None => FaqStart::Barycenter,
            Some(k) if random => FaqStart::Random(k.0),
            Some(p) => FaqStart::Given(p.0),
        },
        order,
        max_iterations,
        tolerance,
    };
    let found = py
        .detach(|| optimize::quadratic_assignment_faq(&a.0, &b.0, &options))
        .map_err(|e| to_py(py, e))?;
    Ok((to_python(py, found.col_ind)?, found.iterations))
}

#[pyfunction]
fn quadratic_assignment_2opt<'py>(
    py: Python<'py>,
    a: Arg,
    b: Arg,
    start: Vec<usize>,
    fixed: Vec<bool>,
    maximize: bool,
) -> Found<'py> {
    let found = py
        .detach(|| optimize::quadratic_assignment_2opt(&a.0, &b.0, &start, &fixed, maximize))
        .map_err(|e| to_py(py, e))?;
    Ok((to_python(py, found.col_ind)?, found.iterations))
}

/// `(row_lower, row_upper, lower, upper)`.
type Limits = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn program(cost: Vec<f64>, matrix: Matrix, limits: Limits) -> LinearProgram {
    let (row_lower, row_upper, lower, upper) = limits;
    LinearProgram {
        cost,
        matrix: matrix.0,
        row_lower,
        row_upper,
        bounds: Bounds { lower, upper },
    }
}

fn status(status: ProgramStatus) -> &'static str {
    match status {
        ProgramStatus::Optimal => "optimal",
        ProgramStatus::IterationLimit => "iterations",
        ProgramStatus::TimeLimit => "time",
        ProgramStatus::NodeLimit => "nodes",
        ProgramStatus::Infeasible => "infeasible",
        ProgramStatus::Unbounded => "unbounded",
        ProgramStatus::UnboundedOrInfeasible => "unbounded or infeasible",
        ProgramStatus::Numerical => "numerical",
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn linprog<'py>(
    py: Python<'py>,
    cost: Vec<f64>,
    matrix: Matrix,
    limits: Limits,
    max_iterations: Option<usize>,
    time_limit: Option<f64>,
    presolve: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let program = program(cost, matrix, limits);
    let options = ProgramOptions {
        max_iterations,
        time_limit,
        presolve,
    };
    let s = py
        .detach(|| optimize::linprog(&program, &options))
        .map_err(|e| to_py(py, e))?;
    let d = PyDict::new(py);
    d.set_item("status", status(s.status))?;
    d.set_item("x", to_python(py, s.x)?)?;
    d.set_item("fun", s.objective)?;
    d.set_item("row_value", to_python(py, s.row_value)?)?;
    d.set_item("row_dual", to_python(py, s.row_dual)?)?;
    d.set_item("lower_dual", to_python(py, s.lower_dual)?)?;
    d.set_item("upper_dual", to_python(py, s.upper_dual)?)?;
    d.set_item("nit", s.iterations)?;
    Ok(d)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn milp<'py>(
    py: Python<'py>,
    cost: Vec<f64>,
    matrix: Matrix,
    limits: Limits,
    integrality: Vec<u8>,
    node_limit: Option<usize>,
    time_limit: Option<f64>,
    relative_gap: f64,
    presolve: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let program = program(cost, matrix, limits);
    let kinds: Vec<Integrality> = integrality
        .iter()
        .map(|&k| match k {
            0 => Integrality::Continuous,
            1 => Integrality::Integer,
            2 => Integrality::SemiContinuous,
            _ => Integrality::SemiInteger,
        })
        .collect();
    let options = MixedOptions {
        node_limit,
        time_limit,
        relative_gap,
        presolve,
    };
    let s = py
        .detach(|| optimize::milp(&program, &kinds, &options))
        .map_err(|e| to_py(py, e))?;
    let d = PyDict::new(py);
    d.set_item("status", status(s.status))?;
    d.set_item("x", s.x.map(|x| to_python(py, x)).transpose()?)?;
    d.set_item("fun", s.objective)?;
    d.set_item("mip_node_count", s.nodes)?;
    d.set_item("mip_dual_bound", s.dual_bound)?;
    d.set_item("mip_gap", s.gap)?;
    d.set_item("nit", s.iterations)?;
    Ok(d)
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(linear_sum_assignment, m)?)?;
    m.add_function(wrap_pyfunction!(isotonic_regression, m)?)?;
    m.add_function(wrap_pyfunction!(quadratic_assignment_faq, m)?)?;
    m.add_function(wrap_pyfunction!(quadratic_assignment_2opt, m)?)?;
    m.add_function(wrap_pyfunction!(linprog, m)?)?;
    m.add_function(wrap_pyfunction!(milp, m)?)?;
    Ok(())
}
