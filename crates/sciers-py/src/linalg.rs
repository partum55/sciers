//! `sciers._sciers._linalg`: what `sciers/linalg.py` calls.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::linalg::{
    self, EighOptions, Problem, QrOptions, Solution, SolveOptions, Structure, Subset, Trans,
};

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

/// Some of these results, and `None` for the others.
fn optional(py: Python<'_>, a: Option<Array>) -> PyResult<Option<Bound<'_, PyAny>>> {
    a.map(|a| to_python(py, a)).transpose()
}

#[pyfunction]
fn check_finite(py: Python<'_>, a: Arg) -> PyResult<()> {
    run(py, true, &[&a.0], || Ok(()))
}

#[pyfunction]
fn qr<'py>(
    py: Python<'py>,
    a: Arg,
    r_only: bool,
    economic: bool,
    pivoting: bool,
    check_finite: bool,
) -> PyResult<[Option<Bound<'py, PyAny>>; 3]> {
    let options = QrOptions {
        r_only,
        economic,
        pivoting,
    };
    let f = run(py, check_finite, &[&a.0], || linalg::qr_with(&a.0, options))?;
    Ok([
        optional(py, f.q)?,
        optional(py, Some(f.r))?,
        optional(py, f.p)?,
    ])
}

#[pyfunction]
fn svd<'py>(
    py: Python<'py>,
    a: Arg,
    full_matrices: bool,
    check_finite: bool,
) -> PyResult<[Bound<'py, PyAny>; 3]> {
    let (u, s, vh) = run(py, check_finite, &[&a.0], || {
        linalg::svd(&a.0, full_matrices)
    })?;
    Ok([to_python(py, u)?, to_python(py, s)?, to_python(py, vh)?])
}

#[pyfunction]
fn svdvals<'py>(py: Python<'py>, a: Arg, check_finite: bool) -> Object<'py> {
    to_python(
        py,
        run(py, check_finite, &[&a.0], || linalg::svdvals(&a.0))?,
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn eigh<'py>(
    py: Python<'py>,
    a: Arg,
    b: Option<Arg>,
    lower: bool,
    values_only: bool,
    problem: i64,
    check_finite: bool,
    by_index: Option<(i64, i64)>,
    by_value: Option<(f64, f64)>,
) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyAny>>)> {
    let problem = match problem {
        1 => Problem::AvBv,
        2 => Problem::ABv,
        3 => Problem::BAv,
        _ => {
            return Err(PyValueError::new_err(
                "\"type\" keyword only accepts 1, 2, and 3.",
            ));
        }
    };
    let subset = match (by_index, by_value) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "Either index or value subset can be requested.",
            ));
        }
        (Some((lo, hi)), None) => match (usize::try_from(lo), usize::try_from(hi)) {
            (Ok(lo), Ok(hi)) => Subset::Index(lo, hi),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Requested eigenvalue indices are not valid: start={lo}, end={hi}"
                )));
            }
        },
        (None, Some((lo, hi))) => Subset::Value(lo, hi),
        (None, None) => Subset::All,
    };
    let options = EighOptions {
        lower,
        values_only,
        problem,
        subset,
    };
    let b = b.map(|b| b.0);
    let inputs: Vec<&Array> = [Some(&a.0), b.as_ref()].into_iter().flatten().collect();
    let e = run(py, check_finite, &inputs, || {
        linalg::eigh_with(&a.0, b.as_ref(), options)
    })?;
    Ok((to_python(py, e.w)?, optional(py, e.v)?))
}

#[pyfunction]
fn eig<'py>(
    py: Python<'py>,
    a: Arg,
    left: bool,
    right: bool,
    check_finite: bool,
) -> PyResult<[Option<Bound<'py, PyAny>>; 3]> {
    let e = run(py, check_finite, &[&a.0], || linalg::eig(&a.0, left, right))?;
    Ok([
        optional(py, Some(e.w))?,
        optional(py, e.vl)?,
        optional(py, e.vr)?,
    ])
}

#[pyfunction]
fn lstsq<'py>(
    py: Python<'py>,
    a: Arg,
    b: Arg,
    cond: Option<f64>,
    check_finite: bool,
) -> PyResult<[Bound<'py, PyAny>; 4]> {
    let f = run(py, check_finite, &[&a.0, &b.0], || {
        linalg::lstsq(&a.0, &b.0, cond)
    })?;
    Ok([
        to_python(py, f.x)?,
        to_python(py, f.residuals)?,
        to_python(py, f.rank)?,
        to_python(py, f.s)?,
    ])
}

/// `hermitian` is the triangle to read (`True` for the lower one) if the matrix is Hermitian.
#[pyfunction]
fn pinv<'py>(
    py: Python<'py>,
    a: Arg,
    atol: Option<f64>,
    rtol: Option<f64>,
    hermitian: Option<bool>,
    check_finite: bool,
) -> PyResult<[Bound<'py, PyAny>; 2]> {
    let (x, rank) = run(py, check_finite, &[&a.0], || match hermitian {
        Some(lower) => linalg::pinvh(&a.0, atol, rtol, lower),
        None => linalg::pinv(&a.0, atol, rtol),
    })?;
    Ok([to_python(py, x)?, to_python(py, rank)?])
}

#[pyfunction]
fn basis<'py>(
    py: Python<'py>,
    a: Arg,
    rcond: Option<f64>,
    null: bool,
    check_finite: bool,
) -> Object<'py> {
    let q = run(py, check_finite, &[&a.0], || match null {
        true => linalg::null_space(&a.0, rcond),
        false => linalg::orth(&a.0, rcond),
    })?;
    to_python(py, q)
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
    m.add_function(wrap_pyfunction!(check_finite, &m)?)?;
    m.add_function(wrap_pyfunction!(qr, &m)?)?;
    m.add_function(wrap_pyfunction!(svd, &m)?)?;
    m.add_function(wrap_pyfunction!(svdvals, &m)?)?;
    m.add_function(wrap_pyfunction!(eigh, &m)?)?;
    m.add_function(wrap_pyfunction!(eig, &m)?)?;
    m.add_function(wrap_pyfunction!(lstsq, &m)?)?;
    m.add_function(wrap_pyfunction!(pinv, &m)?)?;
    m.add_function(wrap_pyfunction!(basis, &m)?)?;
    Ok(m)
}
