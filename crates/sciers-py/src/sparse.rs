//! `sciers._sciers._sparse`: what `sciers/sparse` calls.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::sparse::{self, BinOp, Compressed, Coo, Diagonals};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;

/// Runs `f` without the GIL.
pub(crate) fn run<T: Send>(
    py: Python<'_>,
    f: impl FnOnce() -> numers::Result<T> + Send,
) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

/// The three arrays of a compressed matrix: `indptr`, `indices` and `data`.
pub(crate) type Arrays<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

pub(crate) fn arrays(py: Python<'_>, m: Compressed) -> PyResult<Arrays<'_>> {
    let (p, j, x) = m.into_parts();
    Ok((to_python(py, p)?, to_python(py, j)?, to_python(py, x)?))
}

/// A matrix as Python passes it: its shape, the size of its blocks and its arrays.
pub(crate) struct Matrix(pub(crate) Compressed);

impl<'py> FromPyObject<'_, 'py> for Matrix {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        type Parts = ((usize, usize), (usize, usize), Arg, Arg, Arg);
        let ((rows, cols), block, p, j, x): Parts = obj.extract()?;
        Compressed::blocked(rows, cols, block, &p.0, &j.0, &x.0)
            .map(Matrix)
            .map_err(|e| to_py(obj.py(), e))
    }
}

#[pyfunction]
fn matmul_dense<'py>(py: Python<'py>, a: Matrix, x: Arg, transpose: bool) -> Object<'py> {
    let y = run(py, || match transpose {
        true => a.0.transpose_matmul_dense(&x.0),
        false => a.0.matmul_dense(&x.0),
    })?;
    to_python(py, y)
}

#[pyfunction]
fn matmul_size(py: Python<'_>, a: Matrix, b: Matrix) -> PyResult<usize> {
    run(py, || a.0.matmul_size(&b.0))
}

#[pyfunction]
fn matmul<'py>(py: Python<'py>, a: Matrix, b: Matrix, size: usize) -> PyResult<Arrays<'py>> {
    arrays(py, run(py, || a.0.matmul_sized(&b.0, size))?)
}

#[pyfunction]
fn binop<'py>(py: Python<'py>, a: Matrix, b: Matrix, op: &str) -> PyResult<Arrays<'py>> {
    let op = match op {
        "plus" => BinOp::Add,
        "minus" => BinOp::Sub,
        "elmul" => BinOp::Mul,
        "eldiv" => BinOp::Div,
        "maximum" => BinOp::Max,
        "minimum" => BinOp::Min,
        "ne" => BinOp::Ne,
        "lt" => BinOp::Lt,
        "gt" => BinOp::Gt,
        "le" => BinOp::Le,
        "ge" => BinOp::Ge,
        _ => return Err(PyValueError::new_err(format!("unknown operation {op}"))),
    };
    arrays(py, run(py, || a.0.binop(&b.0, op))?)
}

macro_rules! unary {
    ($($name:ident),*) => {$(
        #[pyfunction]
        fn $name<'py>(py: Python<'py>, a: Matrix) -> PyResult<Arrays<'py>> {
            arrays(py, run(py, || a.0.$name())?)
        }
    )*};
}
unary!(
    sort_indices,
    sum_duplicates,
    eliminate_zeros,
    transposed,
    unblocked
);

#[pyfunction]
fn has_sorted_indices(py: Python<'_>, a: Matrix) -> PyResult<bool> {
    run(py, || a.0.has_sorted_indices())
}

#[pyfunction]
fn has_canonical_format(py: Python<'_>, a: Matrix) -> PyResult<bool> {
    run(py, || a.0.has_canonical_format())
}

#[pyfunction]
fn to_dense<'py>(py: Python<'py>, a: Matrix) -> Object<'py> {
    to_python(py, run(py, || a.0.to_dense())?)
}

#[pyfunction]
fn diagonal<'py>(py: Python<'py>, a: Matrix, k: i64) -> Object<'py> {
    to_python(py, run(py, || a.0.diagonal(k))?)
}

#[pyfunction]
fn submatrix<'py>(
    py: Python<'py>,
    a: Matrix,
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
) -> PyResult<Arrays<'py>> {
    arrays(py, run(py, || a.0.submatrix(r0, r1, c0, c1))?)
}

#[pyfunction]
fn select_rows<'py>(py: Python<'py>, a: Matrix, rows: Arg) -> PyResult<Arrays<'py>> {
    arrays(py, run(py, || a.0.select_rows(&rows.0))?)
}

#[pyfunction]
fn select_columns<'py>(py: Python<'py>, a: Matrix, cols: Arg) -> PyResult<Arrays<'py>> {
    arrays(py, run(py, || a.0.select_columns(&cols.0))?)
}

#[pyfunction]
fn sample_values<'py>(py: Python<'py>, a: Matrix, i: Arg, j: Arg) -> Object<'py> {
    to_python(py, run(py, || a.0.sample_values(&i.0, &j.0))?)
}

#[pyfunction]
fn sample_offsets<'py>(
    py: Python<'py>,
    a: Matrix,
    i: Arg,
    j: Arg,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let found = run(py, || a.0.sample_offsets(&i.0, &j.0))?;
    found.map(|f| to_python(py, f)).transpose()
}

#[pyfunction]
fn count_blocks(py: Python<'_>, a: Matrix, block: (usize, usize)) -> PyResult<usize> {
    run(py, || a.0.count_blocks(block))
}

#[pyfunction]
fn to_blocks<'py>(py: Python<'py>, a: Matrix, block: (usize, usize)) -> PyResult<Arrays<'py>> {
    arrays(py, run(py, || a.0.to_blocks(block))?)
}

#[pyfunction]
fn hstack<'py>(py: Python<'py>, blocks: Vec<Matrix>) -> PyResult<Arrays<'py>> {
    let blocks: Vec<Compressed> = blocks.into_iter().map(|b| b.0).collect();
    arrays(py, run(py, || Compressed::hstack(&blocks))?)
}

#[pyfunction]
fn expand_pointers<'py>(py: Python<'py>, indptr: Arg) -> Object<'py> {
    to_python(py, run(py, || sparse::expand_pointers(&indptr.0))?)
}

fn coo(shape: &[usize], coords: Vec<Arg>, data: &Arg) -> numers::Result<Coo> {
    let coords: Vec<Array> = coords.into_iter().map(|c| c.0).collect();
    Coo::new(shape, &coords, &data.0)
}

#[pyfunction]
fn coo_to_compressed<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    row: Arg,
    col: Arg,
    data: Arg,
) -> PyResult<Arrays<'py>> {
    let m = run(py, || {
        Compressed::from_coordinates(rows, cols, &row.0, &col.0, &data.0)
    })?;
    arrays(py, m)
}

#[pyfunction]
fn coo_to_dense<'py>(
    py: Python<'py>,
    shape: Vec<usize>,
    coords: Vec<Arg>,
    data: Arg,
) -> Object<'py> {
    let y = run(py, || coo(&shape, coords, &data)?.to_dense())?;
    to_python(py, y)
}

#[pyfunction]
fn coo_matmul_dense<'py>(
    py: Python<'py>,
    shape: Vec<usize>,
    coords: Vec<Arg>,
    data: Arg,
    x: Arg,
) -> Object<'py> {
    let y = run(py, || coo(&shape, coords, &data)?.matmul_dense(&x.0))?;
    to_python(py, y)
}

/// A matrix by its diagonals: its shape, `offsets` and `data`.
struct Dia(Diagonals);

impl<'py> FromPyObject<'_, 'py> for Dia {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let ((rows, cols), offsets, data): ((usize, usize), Arg, Arg) = obj.extract()?;
        Diagonals::new(rows, cols, &offsets.0, &data.0)
            .map(Dia)
            .map_err(|e| to_py(obj.py(), e))
    }
}

#[pyfunction]
fn dia_matmul_dense<'py>(py: Python<'py>, a: Dia, x: Arg) -> Object<'py> {
    to_python(py, run(py, || a.0.matmul_dense(&x.0))?)
}

/// The offsets and diagonals of a product.
#[pyfunction]
fn dia_matmul<'py>(
    py: Python<'py>,
    a: Dia,
    b: Dia,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let c = run(py, || a.0.matmul(&b.0))?;
    Ok((
        to_python(py, c.offsets().clone())?,
        to_python(py, c.data().clone())?,
    ))
}

#[pyfunction]
fn dia_to_compressed<'py>(py: Python<'py>, a: Dia) -> PyResult<Arrays<'py>> {
    arrays(py, run(py, || a.0.to_compressed())?)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_sparse")?;
    macro_rules! add {
        ($($f:ident),*) => {$( m.add_function(wrap_pyfunction!($f, &m)?)?; )*};
    }
    add!(
        matmul_dense,
        matmul_size,
        matmul,
        binop,
        sort_indices,
        sum_duplicates,
        eliminate_zeros,
        transposed,
        unblocked,
        has_sorted_indices,
        has_canonical_format,
        to_dense,
        diagonal,
        submatrix,
        select_rows,
        select_columns,
        sample_values,
        sample_offsets,
        count_blocks,
        to_blocks,
        hstack,
        expand_pointers,
        coo_to_compressed,
        coo_to_dense,
        coo_matmul_dense,
        dia_matmul_dense,
        dia_matmul,
        dia_to_compressed
    );
    Ok(m)
}
