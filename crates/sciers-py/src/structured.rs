//! `sciers._sciers._structured`: what `sciers/linalg/_structured.py` calls.

use numers::Array;
use pyo3::prelude::*;
use sciers::linalg::{self, ConvolutionMode, DftScale, PascalKind, Subset};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;
type Objects<'py, const N: usize> = PyResult<[Bound<'py, PyAny>; N]>;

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

fn optional(py: Python<'_>, a: Option<Array>) -> PyResult<Option<Bound<'_, PyAny>>> {
    a.map(|a| to_python(py, a)).transpose()
}

/// Functions of arrays that give one array.
macro_rules! arrays {
    ($($name:ident($($a:ident),+);)+) => {$(
        #[pyfunction]
        fn $name<'py>(py: Python<'py>, $($a: Arg),+) -> Object<'py> {
            one(py, || linalg::$name($(&$a.0),+))
        }
    )+};
}

arrays! {
    toeplitz(c, r);
    hankel(c, r);
    circulant(c);
    leslie(f, s);
    companion(a);
    fiedler(a);
    fiedler_companion(a);
    khatri_rao(a, b);
    matmul_toeplitz(c, r, x);
    solve_toeplitz(c, r, b);
    subspace_angles(a, b);
}

fn pascal_kind(name: &str) -> PascalKind {
    match name {
        "lower" => PascalKind::Lower,
        "upper" => PascalKind::Upper,
        _ => PascalKind::Symmetric,
    }
}

#[pyfunction]
fn convolution_matrix<'py>(py: Python<'py>, a: Arg, n: usize, mode: &str) -> Object<'py> {
    let mode = match mode {
        "same" => ConvolutionMode::Same,
        "valid" => ConvolutionMode::Valid,
        _ => ConvolutionMode::Full,
    };
    one(py, || linalg::convolution_matrix(&a.0, n, mode))
}

#[pyfunction]
fn block_diag<'py>(py: Python<'py>, arrays: Vec<Arg>) -> Object<'py> {
    let arrays: Vec<&Array> = arrays.iter().map(|a| &a.0).collect();
    one(py, || linalg::block_diag(&arrays))
}

#[pyfunction]
fn hadamard(py: Python<'_>, n: usize) -> Object<'_> {
    one(py, || linalg::hadamard(n))
}

#[pyfunction]
fn helmert(py: Python<'_>, n: usize, full: bool) -> Object<'_> {
    one(py, || linalg::helmert(n, full))
}

#[pyfunction]
fn hilbert(py: Python<'_>, n: usize) -> Object<'_> {
    one(py, || linalg::hilbert(n))
}

#[pyfunction]
fn invhilbert(py: Python<'_>, n: usize, exact: bool) -> Object<'_> {
    one(py, || linalg::invhilbert(n, exact))
}

#[pyfunction]
fn pascal<'py>(py: Python<'py>, n: usize, kind: &str, exact: bool) -> Object<'py> {
    let kind = pascal_kind(kind);
    one(py, || linalg::pascal(n, kind, exact))
}

#[pyfunction]
fn invpascal<'py>(py: Python<'py>, n: usize, kind: &str, exact: bool) -> Object<'py> {
    let kind = pascal_kind(kind);
    one(py, || linalg::invpascal(n, kind, exact))
}

#[pyfunction]
fn dft<'py>(py: Python<'py>, n: usize, scale: Option<&str>) -> Object<'py> {
    let scale = match scale {
        Some("sqrtn") => DftScale::SqrtN,
        Some("n") => DftScale::N,
        _ => DftScale::None,
    };
    one(py, || linalg::dft(n, scale))
}

#[pyfunction]
fn count_sketch<'py>(
    py: Python<'py>,
    a: Arg,
    targets: Arg,
    signs: Arg,
    rows: usize,
) -> Object<'py> {
    one(py, || {
        linalg::count_sketch(&a.0, &targets.0, &signs.0, rows)
    })
}

#[pyfunction]
fn bandwidth(py: Python<'_>, a: Arg) -> PyResult<(usize, usize)> {
    run(py, || linalg::bandwidth(&a.0))
}

#[pyfunction]
fn issymmetric(py: Python<'_>, a: Arg, atol: f64, rtol: f64) -> PyResult<bool> {
    run(py, || linalg::issymmetric(&a.0, atol, rtol))
}

#[pyfunction]
fn ishermitian(py: Python<'_>, a: Arg, atol: f64, rtol: f64) -> PyResult<bool> {
    run(py, || linalg::ishermitian(&a.0, atol, rtol))
}

#[pyfunction]
fn cholesky_banded(py: Python<'_>, ab: Arg, lower: bool) -> Object<'_> {
    one(py, || linalg::cholesky_banded(&ab.0, lower))
}

#[pyfunction]
fn cho_solve_banded<'py>(py: Python<'py>, cb: Arg, lower: bool, b: Arg) -> Object<'py> {
    one(py, || linalg::cho_solve_banded(&cb.0, lower, &b.0))
}

#[pyfunction]
fn solveh_banded<'py>(py: Python<'py>, ab: Arg, b: Arg, lower: bool) -> Object<'py> {
    one(py, || linalg::solveh_banded(&ab.0, &b.0, lower))
}

#[pyfunction]
fn solve_circulant<'py>(
    py: Python<'py>,
    c: Arg,
    b: Arg,
    least_squares: bool,
    tol: Option<Arg>,
) -> Object<'py> {
    let tol = tol.map(|t| t.0);
    one(py, || {
        linalg::solve_circulant(&c.0, &b.0, least_squares, tol.as_ref())
    })
}

fn subset(by_index: Option<(usize, usize)>, by_value: Option<(f64, f64)>) -> Subset {
    match (by_index, by_value) {
        (Some((lo, hi)), _) => Subset::Index(lo, hi),
        (None, Some((lo, hi))) => Subset::Value(lo, hi),
        (None, None) => Subset::All,
    }
}

type Eigen<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>);

fn eigen(py: Python<'_>, e: linalg::Eigh) -> PyResult<Eigen<'_>> {
    Ok((to_python(py, e.w)?, optional(py, e.v)?))
}

#[pyfunction]
fn eig_banded<'py>(
    py: Python<'py>,
    a_band: Arg,
    lower: bool,
    vectors: bool,
    by_index: Option<(usize, usize)>,
    by_value: Option<(f64, f64)>,
) -> PyResult<Eigen<'py>> {
    let subset = subset(by_index, by_value);
    let e = run(py, || linalg::eig_banded(&a_band.0, lower, vectors, subset))?;
    eigen(py, e)
}

#[pyfunction]
fn eigh_tridiagonal<'py>(
    py: Python<'py>,
    d: Arg,
    e: Arg,
    vectors: bool,
    by_index: Option<(usize, usize)>,
    by_value: Option<(f64, f64)>,
) -> PyResult<Eigen<'py>> {
    let subset = subset(by_index, by_value);
    let out = run(py, || linalg::eigh_tridiagonal(&d.0, &e.0, vectors, subset))?;
    eigen(py, out)
}

#[pyfunction]
fn ldl<'py>(py: Python<'py>, a: Arg, lower: bool, hermitian: bool) -> Objects<'py, 3> {
    let f = run(py, || linalg::ldl(&a.0, lower, hermitian))?;
    Ok([
        to_python(py, f.lu)?,
        to_python(py, f.d)?,
        to_python(py, f.perm)?,
    ])
}

#[pyfunction]
fn polar(py: Python<'_>, a: Arg, left: bool) -> Objects<'_, 2> {
    two(py, || linalg::polar(&a.0, left))
}

#[pyfunction]
fn rq(py: Python<'_>, a: Arg, economic: bool) -> Objects<'_, 2> {
    two(py, || linalg::rq(&a.0, economic))
}

#[pyfunction]
fn qr_multiply<'py>(
    py: Python<'py>,
    a: Arg,
    c: Arg,
    left: bool,
    pivoting: bool,
    conjugate: bool,
    whole: bool,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let (cq, r, p) = run(py, || {
        linalg::qr_multiply(&a.0, &c.0, left, pivoting, conjugate, whole)
    })?;
    [Some(cq), Some(r), p]
        .into_iter()
        .flatten()
        .map(|a| to_python(py, a))
        .collect()
}

#[pyfunction]
fn cossin<'py>(
    py: Python<'py>,
    x11: Arg,
    x12: Arg,
    x21: Arg,
    x22: Arg,
    swap_sign: bool,
) -> Objects<'py, 6> {
    let f = run(py, || {
        linalg::cossin(&x11.0, &x12.0, &x21.0, &x22.0, swap_sign)
    })?;
    Ok([
        to_python(py, f.u1)?,
        to_python(py, f.u2)?,
        to_python(py, f.theta)?,
        to_python(py, f.v1h)?,
        to_python(py, f.v2h)?,
        to_python(py, f.cs)?,
    ])
}

#[pyfunction]
fn diagsvd(py: Python<'_>, s: Arg, m: usize, n: usize) -> Object<'_> {
    one(py, || linalg::diagsvd(&s.0, m, n))
}

#[pyfunction]
fn orthogonal_procrustes<'py>(py: Python<'py>, a: Arg, b: Arg) -> Objects<'py, 2> {
    two(py, || linalg::orthogonal_procrustes(&a.0, &b.0))
}

#[pyfunction]
fn matrix_balance<'py>(py: Python<'py>, a: Arg, permute: bool, scale: bool) -> Objects<'py, 3> {
    let (b, d, perm) = run(py, || linalg::matrix_balance(&a.0, permute, scale))?;
    Ok([to_python(py, b)?, to_python(py, d)?, to_python(py, perm)?])
}

#[pyfunction]
fn qr_insert_rows<'py>(py: Python<'py>, q: Arg, r: Arg, u: Arg, k: usize) -> Objects<'py, 2> {
    two(py, || linalg::qr_insert_rows(&q.0, &r.0, &u.0, k))
}

#[pyfunction]
fn qr_insert_cols<'py>(
    py: Python<'py>,
    q: Arg,
    r: Arg,
    u: Arg,
    k: usize,
    rcond: Option<f64>,
) -> Objects<'py, 2> {
    two(py, || linalg::qr_insert_cols(&q.0, &r.0, &u.0, k, rcond))
}

#[pyfunction]
fn qr_delete_rows<'py>(py: Python<'py>, q: Arg, r: Arg, k: usize, p: usize) -> Objects<'py, 2> {
    two(py, || linalg::qr_delete_rows(&q.0, &r.0, k, p))
}

#[pyfunction]
fn qr_delete_cols<'py>(py: Python<'py>, q: Arg, r: Arg, k: usize, p: usize) -> Objects<'py, 2> {
    two(py, || linalg::qr_delete_cols(&q.0, &r.0, k, p))
}

#[pyfunction]
fn qr_update<'py>(py: Python<'py>, q: Arg, r: Arg, u: Arg, v: Arg) -> Objects<'py, 2> {
    two(py, || linalg::qr_update(&q.0, &r.0, &u.0, &v.0))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_structured")?;
    macro_rules! add {
        ($($name:ident),+) => {$( m.add_function(wrap_pyfunction!($name, &m)?)?; )+};
    }
    add!(
        toeplitz,
        hankel,
        circulant,
        leslie,
        companion,
        fiedler,
        fiedler_companion,
        khatri_rao,
        matmul_toeplitz,
        solve_toeplitz,
        subspace_angles,
        convolution_matrix,
        block_diag,
        hadamard,
        helmert,
        hilbert,
        invhilbert,
        pascal,
        invpascal,
        dft,
        count_sketch,
        bandwidth,
        issymmetric,
        ishermitian,
        cholesky_banded,
        cho_solve_banded,
        solveh_banded,
        solve_circulant,
        eig_banded,
        eigh_tridiagonal,
        ldl,
        polar,
        rq,
        qr_multiply,
        cossin,
        diagsvd,
        orthogonal_procrustes,
        matrix_balance,
        qr_insert_rows,
        qr_insert_cols,
        qr_delete_rows,
        qr_delete_cols,
        qr_update
    );
    Ok(m)
}
