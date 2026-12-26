//! `sciers._sciers._io`: what `sciers/io/_matrix_market.py` calls.

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use sciers::io::matrix_market::{self, Header, Matrix, Options, Symmetry};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;
use crate::sparse::run;

/// The numbers of rows, columns and entries, the format, field and symmetry.
type Info = (
    usize,
    usize,
    usize,
    &'static str,
    &'static str,
    &'static str,
);

fn info(h: &Header) -> Info {
    let names = (h.format.name(), h.field.name(), h.symmetry.name());
    (h.rows, h.cols, h.entries, names.0, names.1, names.2)
}

/// What the header, which `text` starts with, says.
#[pyfunction]
fn mm_header(py: Python<'_>, mut text: &[u8]) -> PyResult<Info> {
    let h = Header::read(&mut text).map_err(|e| to_py(py, e))?;
    Ok(info(&h))
}

/// The arrays of the matrix in `text`: that of a dense one, or the rows, columns and values.
#[pyfunction]
fn mm_read<'py>(py: Python<'py>, text: &[u8]) -> PyResult<(Info, Vec<Bound<'py, PyAny>>)> {
    let (h, matrix) = run(py, || matrix_market::read(text))?;
    let arrays = match matrix {
        Matrix::Array(a) => vec![a],
        Matrix::Coordinate { row, col, data, .. } => vec![row, col, data],
    };
    let arrays = arrays.into_iter().map(|a| to_python(py, a));
    Ok((info(&h), arrays.collect::<PyResult<_>>()?))
}

/// The text of a dense matrix, or of a sparse one if there is a shape.
#[pyfunction]
fn mm_write<'py>(
    py: Python<'py>,
    data: Arg,
    coordinates: Option<((usize, usize), Arg, Arg)>,
    symmetry: &str,
    comment: &str,
    precision: Option<usize>,
    pattern: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let matrix = match coordinates {
        None => Matrix::Array(data.0),
        Some((shape, row, col)) => Matrix::Coordinate {
            shape,
            row: row.0,
            col: col.0,
            data: data.0,
        },
    };
    let options = Options {
        comment,
        symmetry: Symmetry::parse(symmetry).unwrap_or_default(),
        precision,
        pattern,
    };
    let text = run(py, || {
        let mut out = Vec::new();
        matrix_market::write(&mut out, &matrix, &options).map(|()| out)
    })?;
    Ok(PyBytes::new(py, &text))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_io")?;
    m.add_function(wrap_pyfunction!(mm_header, &m)?)?;
    m.add_function(wrap_pyfunction!(mm_read, &m)?)?;
    m.add_function(wrap_pyfunction!(mm_write, &m)?)?;
    Ok(m)
}
