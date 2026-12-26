//! `sciers._sciers._schur`: what `sciers/linalg/_schur.py` calls.

use numers::{Array, Complex};
use pyo3::prelude::*;
use sciers::linalg;

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;
type Objects<'py, const N: usize> = PyResult<[Bound<'py, PyAny>; N]>;
type Optional<'py> = Option<Bound<'py, PyAny>>;

/// Runs `f` without the GIL.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> numers::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

fn one<'py>(py: Python<'py>, f: impl FnOnce() -> numers::Result<Array> + Send) -> Object<'py> {
    to_python(py, run(py, f)?)
}

fn two<'py>(
    py: Python<'py>,
    f: impl FnOnce() -> numers::Result<(Array, Array)> + Send,
) -> Objects<'py, 2> {
    let (a, b) = run(py, f)?;
    Ok([to_python(py, a)?, to_python(py, b)?])
}

/// Keeps the exception that a call of Python raised, for `raise` to give it out.
fn keep<T>(raised: &mut Option<PyErr>, result: PyResult<T>) -> numers::Result<T> {
    result.map_err(|e| {
        *raised = Some(e);
        numers::Error::Value("the callback raised".into())
    })
}

/// The exception of the callback if there is one, else that of `result`.
fn raise<T>(py: Python<'_>, raised: Option<PyErr>, result: numers::Result<T>) -> PyResult<T> {
    match raised {
        Some(e) => Err(e),
        None => result.map_err(|e| to_py(py, e)),
    }
}

#[pyfunction]
fn hessenberg(py: Python<'_>, a: Arg, calc_q: bool) -> PyResult<(Bound<'_, PyAny>, Optional<'_>)> {
    let (h, q) = run(py, || linalg::hessenberg(&a.0, calc_q))?;
    let q = q.map(|q| to_python(py, q)).transpose()?;
    Ok((to_python(py, h)?, q))
}

/// `select` takes the eigenvalues as an array and gives a list of booleans.
#[pyfunction]
fn schur<'py>(
    py: Python<'py>,
    a: Arg,
    select: Optional<'py>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, usize)> {
    let s = match select {
        None => run(py, || linalg::schur(&a.0, None))?,
        Some(select) => {
            let mut raised = None;
            let mut choose = |w: &[Complex<f64>]| {
                let w = Array::from_vec(w.to_vec(), &[w.len()])?;
                let answer = to_python(py, w)
                    .and_then(|w| select.call1((w,)))
                    .and_then(|a| a.extract::<Vec<bool>>());
                keep(&mut raised, answer)
            };
            let s = linalg::schur(&a.0, Some(&mut choose));
            raise(py, raised, s)?
        }
    };
    Ok((to_python(py, s.t)?, to_python(py, s.z)?, s.sdim))
}

#[pyfunction]
fn rsf2csf<'py>(py: Python<'py>, t: Arg, z: Arg) -> Objects<'py, 2> {
    two(py, || linalg::rsf2csf(&t.0, &z.0))
}

#[pyfunction]
fn cdf2rdf<'py>(py: Python<'py>, w: Arg, v: Arg) -> Objects<'py, 2> {
    two(py, || linalg::cdf2rdf(&w.0, &v.0))
}

#[pyfunction]
fn qz<'py>(py: Python<'py>, a: Arg, b: Arg) -> Objects<'py, 4> {
    let f = run(py, || linalg::qz(&a.0, &b.0))?;
    Ok([
        to_python(py, f.aa)?,
        to_python(py, f.bb)?,
        to_python(py, f.q)?,
        to_python(py, f.z)?,
    ])
}

/// `select` takes `alpha` and `beta` and gives a list of booleans.
#[pyfunction]
fn ordqz<'py>(py: Python<'py>, a: Arg, b: Arg, select: Bound<'py, PyAny>) -> Objects<'py, 6> {
    let mut raised = None;
    let out = linalg::ordqz(&a.0, &b.0, |alpha, beta| {
        let answer = to_python(py, alpha.clone())
            .and_then(|alpha| select.call1((alpha, to_python(py, beta.clone())?)))
            .and_then(|a| a.extract::<Vec<bool>>());
        keep(&mut raised, answer)
    });
    let (f, alpha, beta) = raise(py, raised, out)?;
    Ok([
        to_python(py, f.aa)?,
        to_python(py, f.bb)?,
        to_python(py, alpha)?,
        to_python(py, beta)?,
        to_python(py, f.q)?,
        to_python(py, f.z)?,
    ])
}

#[pyfunction]
fn eig_generalized<'py>(
    py: Python<'py>,
    a: Arg,
    b: Arg,
    left: bool,
    right: bool,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Optional<'py>,
    Optional<'py>,
)> {
    let e = run(py, || linalg::eig_generalized(&a.0, &b.0, left, right))?;
    let vl = e.vl.map(|v| to_python(py, v)).transpose()?;
    let vr = e.vr.map(|v| to_python(py, v)).transpose()?;
    Ok((to_python(py, e.alpha)?, to_python(py, e.beta)?, vl, vr))
}

#[pyfunction]
fn solve_sylvester<'py>(py: Python<'py>, a: Arg, b: Arg, q: Arg) -> Object<'py> {
    one(py, || linalg::solve_sylvester(&a.0, &b.0, &q.0))
}

#[pyfunction]
fn solve_continuous_lyapunov<'py>(
    py: Python<'py>,
    a: Arg,
    q: Arg,
) -> PyResult<(Bound<'py, PyAny>, bool)> {
    let (x, perturbed) = run(py, || linalg::solve_continuous_lyapunov(&a.0, &q.0))?;
    Ok((to_python(py, x)?, perturbed))
}

#[pyfunction]
fn solve_discrete_lyapunov<'py>(py: Python<'py>, a: Arg, q: Arg, bilinear: bool) -> Object<'py> {
    one(py, || linalg::solve_discrete_lyapunov(&a.0, &q.0, bilinear))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn solve_are<'py>(
    py: Python<'py>,
    discrete: bool,
    a: Arg,
    b: Arg,
    q: Arg,
    r: Arg,
    e: Option<Arg>,
    s: Option<Arg>,
    balanced: bool,
) -> Object<'py> {
    let (e, s) = (e.map(|e| e.0), s.map(|s| s.0));
    let solve = match discrete {
        true => linalg::solve_discrete_are,
        false => linalg::solve_continuous_are,
    };
    one(py, || {
        solve(&a.0, &b.0, &q.0, &r.0, e.as_ref(), s.as_ref(), balanced)
    })
}

#[pyfunction]
fn sqrtm(py: Python<'_>, a: Arg) -> PyResult<(Bound<'_, PyAny>, bool, bool)> {
    let out = run(py, || linalg::sqrtm(&a.0))?;
    Ok((to_python(py, out.x)?, out.singular, out.ill_conditioned))
}

#[pyfunction]
fn logm(py: Python<'_>, a: Arg) -> PyResult<(Bound<'_, PyAny>, bool, bool, f64)> {
    let out = run(py, || linalg::logm(&a.0))?;
    Ok((
        to_python(py, out.x)?,
        out.singular,
        out.nearly_singular,
        out.error,
    ))
}

#[pyfunction]
fn funm<'py>(py: Python<'py>, a: Arg, f: Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, f64)> {
    let mut raised = None;
    let out = linalg::funm(&a.0, |w| {
        let values = to_python(py, w.clone())
            .and_then(|w| f.call1((w,)))
            .and_then(|y| Ok(y.extract::<Arg>()?.0));
        keep(&mut raised, values)
    });
    let (x, error) = raise(py, raised, out)?;
    Ok((to_python(py, x)?, error))
}

#[pyfunction]
fn signm(py: Python<'_>, a: Arg) -> PyResult<(Bound<'_, PyAny>, f64)> {
    let (x, error) = run(py, || linalg::signm(&a.0))?;
    Ok((to_python(py, x)?, error))
}

#[pyfunction]
fn fractional_matrix_power<'py>(py: Python<'py>, a: Arg, t: f64) -> Object<'py> {
    one(py, || linalg::fractional_matrix_power(&a.0, t))
}

#[pyfunction]
fn expm_frechet<'py>(py: Python<'py>, a: Arg, e: Arg, block_enlarge: bool) -> Objects<'py, 2> {
    two(py, || linalg::expm_frechet(&a.0, &e.0, block_enlarge))
}

/// Functions of one matrix that give one array.
macro_rules! functions {
    ($($name:ident),+) => {$(
        #[pyfunction]
        fn $name<'py>(py: Python<'py>, a: Arg) -> Object<'py> {
            one(py, || linalg::$name(&a.0))
        }
    )+};
}

functions!(expm_cond, cosm, sinm, tanm, coshm, sinhm, tanhm);

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_schur")?;
    macro_rules! add {
        ($($name:ident),+) => {$( m.add_function(wrap_pyfunction!($name, &m)?)?; )+};
    }
    add!(
        hessenberg,
        schur,
        rsf2csf,
        cdf2rdf,
        qz,
        ordqz,
        eig_generalized,
        solve_sylvester,
        solve_continuous_lyapunov,
        solve_discrete_lyapunov,
        solve_are,
        sqrtm,
        logm,
        funm,
        signm,
        fractional_matrix_power,
        expm_frechet,
        expm_cond,
        cosm,
        sinm,
        tanm,
        coshm,
        sinhm,
        tanhm
    );
    Ok(m)
}
