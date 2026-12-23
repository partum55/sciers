//! `sciers._sciers._linalg`: what `sciers/linalg.py` calls.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::linalg::{self, Solution, SolveOptions, Structure, Trans};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;

/// Runs `f` without the GIL, after looking for infinities and NaNs in `inputs` if `check`.
fn run<T: Send>(
    py: Python<'_>,
    check: bool,
    inputs: &[&Array],
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> PyResult<T> {
    py.detach(|| {
        if check {
            inputs.iter().try_for_each(|a| linalg::check_finite(a))?;
        }
        f()
    })
    .map_err(|e| to_py(py, e))
}

fn structure(name: Option<&str>) -> PyResult<Option<Structure>> {
    Ok(Some(match name {
        None => return Ok(None),
        Some("general" | "gen") => Structure::General,
        Some("diagonal") => Structure::Diagonal,
        Some("tridiagonal") => Structure::Tridiagonal,
        Some("banded") => Structure::Banded,
        Some("upper triangular") => Structure::UpperTriangular,
        Some("lower triangular") => Structure::LowerTriangular,
        Some("positive definite" | "pos") => Structure::PositiveDefinite,
        Some("symmetric" | "sym") => Structure::Symmetric,
        Some("hermitian" | "her") => Structure::Hermitian,
        Some(name) => {
            return Err(PyValueError::new_err(format!(
                "{name} is not a recognized matrix structure"
            )));
        }
    }))
}

/// 0, 1, 2 or `'N'`, `'T'`, `'C'`.
struct TransArg(Trans);

impl<'py> FromPyObject<'_, 'py> for TransArg {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let name: String = obj.str()?.extract()?;
        Ok(TransArg(match name.as_str() {
            "0" | "N" => Trans::No,
            "1" | "T" => Trans::Transpose,
            "2" | "C" => Trans::Adjoint,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "trans must be 0, 1, 2, 'N', 'T' or 'C', not {name}"
                )));
            }
        }))
    }
}

/// The result, and the number and `rcond` of the first ill-conditioned matrix.
type Solved<'py> = (Bound<'py, PyAny>, Option<(usize, f64)>);

fn solved(py: Python<'_>, s: Solution) -> PyResult<Solved<'_>> {
    let ill = s.ill_conditioned.map(|i| (i, s.rcond[i]));
    Ok((to_python(py, s.x)?, ill))
}

#[pyfunction]
fn solve<'py>(
    py: Python<'py>,
    a: Arg,
    b: Arg,
    lower: bool,
    check_finite: bool,
    assume_a: Option<&str>,
    transposed: bool,
) -> PyResult<Solved<'py>> {
    let options = SolveOptions {
        structure: structure(assume_a)?,
        lower,
        trans: if transposed {
            Trans::Transpose
        } else {
            Trans::No
        },
    };
    let s = run(py, check_finite, &[&a.0, &b.0], || {
        linalg::solve_with(&a.0, &b.0, options)
    })?;
    solved(py, s)
}

#[pyfunction]
fn inv<'py>(
    py: Python<'py>,
    a: Arg,
    lower: bool,
    check_finite: bool,
    assume_a: Option<&str>,
) -> PyResult<Solved<'py>> {
    let options = SolveOptions {
        structure: structure(assume_a)?,
        lower,
        ..Default::default()
    };
    let s = run(py, check_finite, &[&a.0], || {
        linalg::inv_with(&a.0, options)
    })?;
    solved(py, s)
}

#[pyfunction]
fn det<'py>(py: Python<'py>, a: Arg, check_finite: bool) -> Object<'py> {
    to_python(py, run(py, check_finite, &[&a.0], || linalg::det(&a.0))?)
}

#[pyfunction]
fn lu<'py>(py: Python<'py>, a: Arg, check_finite: bool) -> PyResult<[Bound<'py, PyAny>; 3]> {
    let f = run(py, check_finite, &[&a.0], || linalg::lu(&a.0))?;
    Ok([
        to_python(py, f.p)?,
        to_python(py, f.l)?,
        to_python(py, f.u)?,
    ])
}

#[pyfunction]
fn lu_factor<'py>(
    py: Python<'py>,
    a: Arg,
    check_finite: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Option<usize>)> {
    let f = run(py, check_finite, &[&a.0], || linalg::lu_factor(&a.0))?;
    Ok((to_python(py, f.lu)?, to_python(py, f.piv)?, f.zero_pivot))
}

#[pyfunction]
fn lu_solve<'py>(
    py: Python<'py>,
    lu: Arg,
    piv: Arg,
    b: Arg,
    trans: TransArg,
    check_finite: bool,
) -> Object<'py> {
    let x = run(py, check_finite, &[&lu.0, &b.0], || {
        linalg::lu_solve(&lu.0, &piv.0, &b.0, trans.0)
    })?;
    to_python(py, x)
}

#[pyfunction]
fn solve_triangular<'py>(
    py: Python<'py>,
    a: Arg,
    b: Arg,
    trans: TransArg,
    lower: bool,
    unit_diagonal: bool,
    check_finite: bool,
) -> Object<'py> {
    let x = run(py, check_finite, &[&a.0, &b.0], || {
        linalg::solve_triangular(&a.0, &b.0, trans.0, lower, unit_diagonal)
    })?;
    to_python(py, x)
}

#[pyfunction]
fn solve_banded<'py>(
    py: Python<'py>,
    l_and_u: (usize, usize),
    ab: Arg,
    b: Arg,
    check_finite: bool,
) -> Object<'py> {
    let x = run(py, check_finite, &[&ab.0, &b.0], || {
        linalg::solve_banded(l_and_u, &ab.0, &b.0)
    })?;
    to_python(py, x)
}

#[pyfunction]
fn cholesky<'py>(
    py: Python<'py>,
    a: Arg,
    lower: bool,
    clean: bool,
    check_finite: bool,
) -> Object<'py> {
    let c = run(py, check_finite, &[&a.0], || match clean {
        true => linalg::cholesky(&a.0, lower),
        false => linalg::cho_factor(&a.0, lower),
    })?;
    to_python(py, c)
}

#[pyfunction]
fn cho_solve<'py>(py: Python<'py>, c: Arg, lower: bool, b: Arg, check_finite: bool) -> Object<'py> {
    let x = run(py, check_finite, &[&c.0, &b.0], || {
        linalg::cho_solve(&c.0, lower, &b.0)
    })?;
    to_python(py, x)
}

#[pyfunction]
fn expm<'py>(py: Python<'py>, a: Arg) -> Object<'py> {
    to_python(py, run(py, false, &[], || linalg::expm(&a.0))?)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_linalg")?;
    m.add_function(wrap_pyfunction!(solve, &m)?)?;
    m.add_function(wrap_pyfunction!(inv, &m)?)?;
    m.add_function(wrap_pyfunction!(det, &m)?)?;
    m.add_function(wrap_pyfunction!(lu, &m)?)?;
    m.add_function(wrap_pyfunction!(lu_factor, &m)?)?;
    m.add_function(wrap_pyfunction!(lu_solve, &m)?)?;
    m.add_function(wrap_pyfunction!(solve_triangular, &m)?)?;
    m.add_function(wrap_pyfunction!(solve_banded, &m)?)?;
    m.add_function(wrap_pyfunction!(cholesky, &m)?)?;
    m.add_function(wrap_pyfunction!(cho_solve, &m)?)?;
    m.add_function(wrap_pyfunction!(expm, &m)?)?;
    Ok(m)
}
