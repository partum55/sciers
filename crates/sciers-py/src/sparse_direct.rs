//! `sciers._sciers._sparse_direct`: what `sciers/sparse/linalg/_direct.py` calls.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::sparse::Compressed;
use sciers::sparse::linalg::{ColumnOrder, Dropping, LuOptions, SparseLu, Trans, solve_triangular};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;

/// The three arrays of a compressed matrix: `indptr`, `indices` and `data`.
type Arrays<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

/// Runs `f` without the GIL.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> numers::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

/// A square matrix of order `n` from its three arrays. Those of compressed columns are those of the transpose.
fn square(n: usize, p: &Arg, j: &Arg, x: &Arg) -> numers::Result<Compressed> {
    Compressed::new(n, n, &p.0, &j.0, &x.0)
}

fn arrays(py: Python<'_>, m: Compressed) -> PyResult<Arrays<'_>> {
    let (p, j, x): (Array, Array, Array) = m.into_parts();
    Ok((to_python(py, p)?, to_python(py, j)?, to_python(py, x)?))
}

/// The factors of a matrix.
#[pyclass(frozen, module = "sciers._sciers")]
struct Lu(SparseLu);

#[pymethods]
impl Lu {
    fn solve<'py>(&self, py: Python<'py>, b: Arg, trans: &str) -> Object<'py> {
        let trans = match trans {
            "N" | "n" => Trans::No,
            "T" | "t" => Trans::Transpose,
            "H" | "h" => Trans::Adjoint,
            _ => return Err(PyValueError::new_err("trans must be N, T, or H")),
        };
        to_python(py, run(py, || self.0.solve(&b.0, trans))?)
    }

    #[getter]
    fn nnz(&self) -> usize {
        self.0.nnz()
    }

    fn perm_r<'py>(&self, py: Python<'py>) -> Object<'py> {
        to_python(py, run(py, || self.0.perm_r())?)
    }

    fn perm_c<'py>(&self, py: Python<'py>) -> Object<'py> {
        to_python(py, run(py, || self.0.perm_c())?)
    }

    /// `L` in compressed columns.
    fn l<'py>(&self, py: Python<'py>) -> PyResult<Arrays<'py>> {
        arrays(py, run(py, || self.0.l_transposed())?)
    }

    /// `U` in compressed columns.
    fn u<'py>(&self, py: Python<'py>) -> PyResult<Arrays<'py>> {
        arrays(py, run(py, || self.0.u_transposed())?)
    }
}

/// How an incomplete factorization drops: the tolerance, the fill factor, and whether it bounds each column and the
/// total.
type Drop = Option<(f64, f64, bool, bool)>;

/// Factorizes the matrix with these arrays in compressed columns. `order` is SciPy's `permc_spec` in capitals.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn splu(
    py: Python<'_>,
    n: usize,
    indptr: Arg,
    indices: Arg,
    data: Arg,
    order: &str,
    diag_pivot_thresh: f64,
    drop: Drop,
) -> PyResult<Lu> {
    let column_order = match order {
        "NATURAL" => ColumnOrder::Natural,
        "MMD_ATA" => ColumnOrder::MmdAtA,
        "MMD_AT_PLUS_A" => ColumnOrder::MmdAtPlusA,
        "COLAMD" => ColumnOrder::Colamd,
        _ => {
            return Err(PyValueError::new_err(
                "invalid value for 'ColPerm' parameter",
            ));
        }
    };
    let options = LuOptions {
        column_order,
        diag_pivot_thresh,
        drop: drop.map(|(tol, fill_factor, per_column, in_total)| Dropping {
            tol,
            fill_factor,
            per_column,
            in_total,
        }),
    };
    run(py, || {
        SparseLu::of_transpose(&square(n, &indptr, &indices, &data)?, &options)
    })
    .map(Lu)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn triangular<'py>(
    py: Python<'py>,
    n: usize,
    indptr: Arg,
    indices: Arg,
    data: Arg,
    b: Arg,
    transpose: bool,
    lower: bool,
    unit_diagonal: bool,
) -> Object<'py> {
    let x = run(py, || {
        let a = square(n, &indptr, &indices, &data)?;
        solve_triangular(&a, &b.0, transpose, lower, unit_diagonal)
    })?;
    to_python(py, x)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_sparse_direct")?;
    m.add_class::<Lu>()?;
    m.add_function(wrap_pyfunction!(splu, &m)?)?;
    m.add_function(wrap_pyfunction!(triangular, &m)?)?;
    Ok(m)
}
