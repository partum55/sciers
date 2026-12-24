//! `sciers._sciers._cluster`: what `sciers/cluster` calls. Arguments are checked in Python.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::cluster::hierarchy::{self, Criterion, Method};
use sciers::cluster::vq;

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;
type Pair<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

/// Runs `f` without the GIL.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> numers::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

fn array(py: Python<'_>, f: impl FnOnce() -> numers::Result<Array> + Send) -> Object<'_> {
    to_python(py, run(py, f)?)
}

fn pair(py: Python<'_>, f: impl FnOnce() -> numers::Result<(Array, Array)> + Send) -> Pair<'_> {
    let (a, b) = run(py, f)?;
    Ok((to_python(py, a)?, to_python(py, b)?))
}

#[pyfunction]
fn linkage<'py>(py: Python<'py>, y: Arg, method: &str) -> Object<'py> {
    let method = Method::from_name(method)
        .ok_or_else(|| PyValueError::new_err(format!("Invalid method: {method}")))?;
    array(py, || hierarchy::linkage(&y.0, method))
}

#[pyfunction]
fn linkage_defect(py: Python<'_>, z: Arg) -> PyResult<Option<&'static str>> {
    run(py, || hierarchy::linkage_defect(&z.0))
}

/// `values` is the inconsistency matrix or the criterion of each merge, as `criterion` needs.
#[pyfunction]
fn fcluster<'py>(
    py: Python<'py>,
    z: Arg,
    t: f64,
    criterion: &str,
    values: Option<Arg>,
) -> Object<'py> {
    let values = values.map(|v| v.0);
    let criterion = match (criterion, &values) {
        ("inconsistent", Some(r)) => Criterion::Inconsistent(r),
        ("distance", _) => Criterion::Distance,
        ("maxclust", _) => Criterion::Maxclust,
        ("monocrit", Some(x)) => Criterion::Monocrit(x),
        ("maxclust_monocrit", Some(x)) => Criterion::MaxclustMonocrit(x),
        _ => {
            return Err(PyValueError::new_err(format!(
                "Invalid cluster formation criterion: {criterion}"
            )));
        }
    };
    array(py, || hierarchy::fcluster(&z.0, t, criterion))
}

#[pyfunction]
fn inconsistent(py: Python<'_>, z: Arg, depth: usize) -> Object<'_> {
    array(py, || hierarchy::inconsistent(&z.0, depth))
}

#[pyfunction]
fn cophenet(py: Python<'_>, z: Arg) -> Object<'_> {
    array(py, || hierarchy::cophenet(&z.0))
}

#[pyfunction]
fn maxdists(py: Python<'_>, z: Arg) -> Object<'_> {
    array(py, || hierarchy::maxdists(&z.0))
}

#[pyfunction]
fn max_rstat(py: Python<'_>, z: Arg, r: Arg, column: usize) -> Object<'_> {
    array(py, || hierarchy::max_rstat(&z.0, &r.0, column))
}

#[pyfunction]
fn leaves_list(py: Python<'_>, z: Arg) -> Object<'_> {
    array(py, || hierarchy::leaves_list(&z.0))
}

#[pyfunction]
fn leaders(py: Python<'_>, z: Arg, t: Arg) -> Pair<'_> {
    pair(py, || hierarchy::leaders(&z.0, &t.0))
}

#[pyfunction]
fn cut_tree(py: Python<'_>, z: Arg, steps: Vec<usize>) -> Object<'_> {
    array(py, || hierarchy::cut_tree(&z.0, &steps))
}

#[pyfunction]
fn optimal_leaf_ordering(py: Python<'_>, z: Arg, y: Arg) -> Object<'_> {
    array(py, || hierarchy::optimal_leaf_ordering(&z.0, &y.0))
}

#[pyfunction]
fn quantize(py: Python<'_>, obs: Arg, code_book: Arg) -> Pair<'_> {
    pair(py, || vq::vq(&obs.0, &code_book.0))
}

#[pyfunction]
fn update_cluster_means(py: Python<'_>, obs: Arg, labels: Arg, codes: usize) -> Pair<'_> {
    pair(py, || vq::update_cluster_means(&obs.0, &labels.0, codes))
}

#[pyfunction]
fn kmeans(py: Python<'_>, obs: Arg, guess: Arg, thresh: f64) -> Pair<'_> {
    pair(py, || vq::kmeans(&obs.0, &guess.0, thresh))
}

#[pyfunction]
fn whiten(py: Python<'_>, obs: Arg) -> PyResult<(Bound<'_, PyAny>, bool)> {
    let (x, constant) = run(py, || vq::whiten(&obs.0))?;
    Ok((to_python(py, x)?, constant))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_cluster")?;
    macro_rules! add {
        ($($f:ident),*) => {
            $(m.add_function(wrap_pyfunction!($f, &m)?)?;)*
        };
    }
    add!(
        linkage,
        linkage_defect,
        fcluster,
        inconsistent,
        cophenet,
        maxdists,
        max_rstat
    );
    add!(leaves_list, leaders, cut_tree, optimal_leaf_ordering);
    add!(quantize, update_cluster_means, kmeans, whiten);
    Ok(m)
}
