//! `sciers._sciers._interpolative`: what `sciers/linalg/interpolative.py` calls.

use numers::Array;
use pyo3::prelude::*;
use sciers::linalg::interpolative::{self, Mixing, Rank};

use crate::bridge::{Arg, to_python};
use crate::caller::Caller;
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;

/// `(idx, proj)` to the rank `k`, or to the relative precision `eps`.
#[pyfunction]
fn interp_decomp<'py>(
    py: Python<'py>,
    a: Arg,
    k: Option<usize>,
    eps: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let rank = k.map_or(Rank::Within(eps), Rank::Exactly);
    let id = py
        .detach(|| interpolative::interp_decomp(&a.0, rank))
        .map_err(|e| to_py(py, e))?;
    Ok((to_python(py, id.idx)?, to_python(py, id.proj)?))
}

#[pyfunction]
fn interp_matrix(py: Python<'_>, idx: Arg, proj: Arg) -> Object<'_> {
    let p = interpolative::interp_matrix(&idx.0, &proj.0).map_err(|e| to_py(py, e))?;
    to_python(py, p)
}

#[pyfunction]
fn id_to_svd<'py>(
    py: Python<'py>,
    b: Arg,
    idx: Arg,
    proj: Arg,
) -> PyResult<[Bound<'py, PyAny>; 3]> {
    let (u, s, v) = py
        .detach(|| interpolative::id_to_svd(&b.0, &idx.0, &proj.0))
        .map_err(|e| to_py(py, e))?;
    Ok([to_python(py, u)?, to_python(py, s)?, to_python(py, v)?])
}

/// The rank of a random transform of `a`, which is `None` if it is nearly full, and the transform.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn estimate_rank<'py>(
    py: Python<'py>,
    a: Arg,
    eps: f64,
    rotations: Vec<[f64; 2]>,
    phases: Vec<[f64; 2]>,
    shuffles: Vec<usize>,
    rows: Vec<usize>,
    order: Vec<usize>,
) -> PyResult<(Option<usize>, Bound<'py, PyAny>)> {
    let mixing = Mixing {
        rotations: &rotations,
        phases: &phases,
        shuffles: &shuffles,
        rows: &rows,
        order: &order,
    };
    let (rank, sketch) = py
        .detach(|| {
            let sketch = interpolative::sketch(&a.0, mixing)?;
            Ok((interpolative::estimate_rank(&sketch, eps)?, sketch))
        })
        .map_err(|e| to_py(py, e))?;
    Ok((rank, to_python(py, sketch)?))
}

#[pyfunction]
fn row_space<'py>(
    py: Python<'py>,
    n: usize,
    most: usize,
    eps: f64,
    sample: Bound<'py, PyAny>,
) -> Object<'py> {
    let caller = Caller::new(py);
    let mut next = || -> numers::Result<Array> {
        caller.keep(sample.call0().and_then(|y| Ok(y.extract::<Arg>()?.0)))
    };
    let rows = interpolative::row_space(n, most, eps, &mut next);
    to_python(py, caller.finish(rows)?)
}

#[pyfunction]
fn estimate_spectral_norm<'py>(
    py: Python<'py>,
    v: Arg,
    its: usize,
    apply: Bound<'py, PyAny>,
) -> PyResult<f64> {
    let caller = Caller::new(py);
    let norm = interpolative::estimate_spectral_norm(&v.0, its, &mut |v| caller.vector(&apply, v));
    caller.finish(norm)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_interpolative")?;
    m.add_function(wrap_pyfunction!(interp_decomp, &m)?)?;
    m.add_function(wrap_pyfunction!(interp_matrix, &m)?)?;
    m.add_function(wrap_pyfunction!(id_to_svd, &m)?)?;
    m.add_function(wrap_pyfunction!(estimate_rank, &m)?)?;
    m.add_function(wrap_pyfunction!(row_space, &m)?)?;
    m.add_function(wrap_pyfunction!(estimate_spectral_norm, &m)?)?;
    Ok(m)
}
