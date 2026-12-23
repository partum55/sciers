//! `sciers._sciers._spatial`: what `sciers/spatial` calls. Arguments are checked in Python.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::spatial::distance::{self, Metric};
use sciers::spatial::{self, KdTree, KdTreeOptions, Search};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;
type Objects<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)>;

/// Runs `f` without the GIL.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> numers::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

fn array(py: Python<'_>, f: impl FnOnce() -> numers::Result<Array> + Send) -> Object<'_> {
    to_python(py, run(py, f)?)
}

fn vector<T: numers::dtype::Item>(py: Python<'_>, x: Vec<T>) -> Object<'_> {
    let n = x.len();
    to_python(py, Array::from_vec(x, &[n]).map_err(|e| to_py(py, e))?)
}

/// The metric of a name, with its order or its matrix.
fn metric<'a>(name: &str, p: f64, given: Option<&'a Array>) -> PyResult<Metric<'a>> {
    Ok(
        match Metric::from_name(name)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown Distance Metric: {name}")))?
        {
            Metric::Minkowski(_) => Metric::Minkowski(p),
            Metric::Seuclidean(_) => Metric::Seuclidean(given),
            Metric::Mahalanobis(_) => Metric::Mahalanobis(given),
            other => other,
        },
    )
}

#[pyfunction]
fn pdist<'py>(
    py: Python<'py>,
    x: Arg,
    name: &str,
    w: Option<Arg>,
    p: f64,
    given: Option<Arg>,
) -> Object<'py> {
    let given = given.map(|a| a.0);
    let metric = metric(name, p, given.as_ref())?;
    let w = w.map(|w| w.0);
    array(py, || distance::pdist(&x.0, metric, w.as_ref()))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cdist<'py>(
    py: Python<'py>,
    xa: Arg,
    xb: Arg,
    name: &str,
    w: Option<Arg>,
    p: f64,
    given: Option<Arg>,
) -> Object<'py> {
    let given = given.map(|a| a.0);
    let metric = metric(name, p, given.as_ref())?;
    let w = w.map(|w| w.0);
    array(py, || distance::cdist(&xa.0, &xb.0, metric, w.as_ref()))
}

#[pyfunction]
fn variance(py: Python<'_>, x: Arg) -> Object<'_> {
    array(py, || distance::variance(&x.0))
}

#[pyfunction]
fn inverse_covariance(py: Python<'_>, x: Arg) -> Object<'_> {
    array(py, || distance::inverse_covariance(&x.0))
}

#[pyfunction]
fn squareform(py: Python<'_>, x: Arg) -> Object<'_> {
    array(py, || distance::squareform(&x.0))
}

#[pyfunction]
fn directed_hausdorff(py: Python<'_>, u: Arg, v: Arg) -> PyResult<(f64, usize, usize)> {
    run(py, || distance::directed_hausdorff(&u.0, &v.0))
}

#[pyfunction]
fn procrustes(py: Python<'_>, a: Arg, b: Arg) -> PyResult<(Py<PyAny>, Py<PyAny>, f64)> {
    let (a, b, disparity) = run(py, || spatial::procrustes(&a.0, &b.0))?;
    Ok((
        to_python(py, a)?.unbind(),
        to_python(py, b)?.unbind(),
        disparity,
    ))
}

#[pyfunction]
fn geometric_slerp<'py>(py: Python<'py>, start: Arg, end: Arg, t: Vec<f64>) -> Object<'py> {
    array(py, || spatial::geometric_slerp(&start.0, &end.0, &t))
}

/// A node as `(split_dim or -1, split, start, end, lesser, greater)`.
type Node = (isize, f64, usize, usize, usize, usize);

#[pyclass(frozen, module = "sciers._sciers")]
struct Tree(KdTree);

#[pymethods]
impl Tree {
    #[new]
    fn new(
        py: Python<'_>,
        data: Arg,
        leafsize: usize,
        compact_nodes: bool,
        balanced_tree: bool,
        boxsize: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let options = KdTreeOptions {
            leafsize,
            compact_nodes,
            balanced_tree,
            boxsize,
        };
        run(py, || KdTree::new(&data.0, &options)).map(Tree)
    }

    fn size(&self) -> usize {
        self.0.nodes().len()
    }

    fn indices<'py>(&self, py: Python<'py>) -> Object<'py> {
        vector(py, self.0.indices().iter().map(|&i| i as i64).collect())
    }

    fn nodes(&self) -> Vec<Node> {
        let node = |n: &spatial::Node| {
            let axis = n.split_dim.map_or(-1, |d| d as isize);
            (axis, n.split, n.start, n.end, n.lesser, n.greater)
        };
        self.0.nodes().iter().map(node).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn query<'py>(
        &self,
        py: Python<'py>,
        x: Arg,
        k: Vec<usize>,
        eps: f64,
        p: f64,
        bound: f64,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (d, i) = run(py, || self.0.query(&x.0, &k, bound, Search { p, eps }))?;
        Ok((to_python(py, d)?, to_python(py, i)?))
    }

    #[allow(clippy::too_many_arguments)]
    fn query_ball_point(
        &self,
        py: Python<'_>,
        x: Arg,
        r: Arg,
        p: f64,
        eps: f64,
        sort: bool,
    ) -> PyResult<Vec<Vec<usize>>> {
        run(py, || {
            self.0.query_ball_point(&x.0, &r.0, Search { p, eps }, sort)
        })
    }

    fn count_ball_point<'py>(
        &self,
        py: Python<'py>,
        x: Arg,
        r: Arg,
        p: f64,
        eps: f64,
    ) -> Object<'py> {
        let n = run(py, || {
            self.0.count_ball_point(&x.0, &r.0, Search { p, eps })
        })?;
        vector(py, n.into_iter().map(|n| n as i64).collect())
    }

    fn query_ball_tree(
        &self,
        py: Python<'_>,
        other: &Tree,
        r: f64,
        p: f64,
        eps: f64,
    ) -> PyResult<Vec<Vec<usize>>> {
        run(py, || {
            self.0.query_ball_tree(&other.0, r, Search { p, eps })
        })
    }

    /// The pairs as an array of shape `(pairs, 2)`.
    fn query_pairs<'py>(&self, py: Python<'py>, r: f64, p: f64, eps: f64) -> Object<'py> {
        array(py, || {
            let pairs = self.0.query_pairs(r, Search { p, eps })?;
            let flat = pairs.iter().flat_map(|&(i, j)| [i as i64, j as i64]);
            Array::from_vec(flat.collect(), &[pairs.len(), 2])
        })
    }

    fn node_weights<'py>(&self, py: Python<'py>, weights: Vec<f64>) -> Object<'py> {
        vector(py, run(py, || self.0.node_weights(&weights))?)
    }

    #[allow(clippy::too_many_arguments)]
    fn count_neighbors<'py>(
        &self,
        py: Python<'py>,
        other: &Tree,
        r: Vec<f64>,
        p: f64,
        own: Option<Vec<f64>>,
        theirs: Option<Vec<f64>>,
        cumulative: bool,
    ) -> Object<'py> {
        let counts = run(py, || {
            let weights = [own.as_deref(), theirs.as_deref()];
            self.0.count_neighbors(&other.0, &r, p, weights, cumulative)
        })?;
        vector(py, counts)
    }

    fn sparse_distance_matrix<'py>(
        &self,
        py: Python<'py>,
        other: &Tree,
        max_distance: f64,
        p: f64,
    ) -> Objects<'py> {
        let found = run(py, || {
            self.0.sparse_distance_matrix(&other.0, max_distance, p)
        })?;
        Ok((
            vector(py, found.iter().map(|f| f.0 as i64).collect())?,
            vector(py, found.iter().map(|f| f.1 as i64).collect())?,
            vector(py, found.iter().map(|f| f.2).collect())?,
        ))
    }
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_spatial")?;
    m.add_class::<Tree>()?;
    m.add_function(wrap_pyfunction!(pdist, &m)?)?;
    m.add_function(wrap_pyfunction!(cdist, &m)?)?;
    m.add_function(wrap_pyfunction!(variance, &m)?)?;
    m.add_function(wrap_pyfunction!(inverse_covariance, &m)?)?;
    m.add_function(wrap_pyfunction!(squareform, &m)?)?;
    m.add_function(wrap_pyfunction!(directed_hausdorff, &m)?)?;
    m.add_function(wrap_pyfunction!(procrustes, &m)?)?;
    m.add_function(wrap_pyfunction!(geometric_slerp, &m)?)?;
    Ok(m)
}
