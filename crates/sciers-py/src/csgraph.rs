//! `sciers._sciers._csgraph`: what `sciers/sparse/csgraph` calls. Matrices come as in [`crate::sparse`].

use pyo3::prelude::*;
use sciers::sparse::csgraph::{self, FlowMethod, Solved};

use crate::bridge::{Arg, to_python};
use crate::sparse::{Arrays, Matrix, arrays, run};

type Object<'py> = PyResult<Bound<'py, PyAny>>;

/// Distances and, if they were asked for, predecessors.
type Paths<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>);

fn paths(py: Python<'_>, p: csgraph::Paths) -> PyResult<Paths<'_>> {
    let predecessors = p.predecessors.map(|p| to_python(py, p)).transpose()?;
    Ok((to_python(py, p.distances)?, predecessors))
}

/// The paths, or the node of a negative cycle.
fn solved(py: Python<'_>, s: Solved) -> Object<'_> {
    match s {
        Solved::Paths(p) => Ok(paths(py, p)?.into_pyobject(py)?.into_any()),
        Solved::NegativeCycle(node) => Ok(node.into_pyobject(py)?.into_any()),
    }
}

#[pyfunction]
fn dijkstra<'py>(
    py: Python<'py>,
    graph: Matrix,
    directed: bool,
    sources: Vec<usize>,
    limit: f64,
    predecessors: bool,
) -> PyResult<Paths<'py>> {
    let p = run(py, || {
        csgraph::dijkstra(&graph.0, directed, &sources, limit, predecessors)
    })?;
    paths(py, p)
}

#[pyfunction]
fn nearest_source<'py>(
    py: Python<'py>,
    graph: Matrix,
    directed: bool,
    sources: Vec<usize>,
    limit: f64,
) -> PyResult<Arrays<'py>> {
    let [d, p, s] = run(py, || {
        csgraph::nearest_source(&graph.0, directed, &sources, limit)
    })?;
    Ok((to_python(py, d)?, to_python(py, p)?, to_python(py, s)?))
}

#[pyfunction]
fn bellman_ford<'py>(
    py: Python<'py>,
    graph: Matrix,
    directed: bool,
    sources: Vec<usize>,
    predecessors: bool,
) -> Object<'py> {
    let s = run(py, || {
        csgraph::bellman_ford(&graph.0, directed, &sources, predecessors)
    })?;
    solved(py, s)
}

#[pyfunction]
fn johnson<'py>(
    py: Python<'py>,
    graph: Matrix,
    directed: bool,
    sources: Vec<usize>,
    predecessors: bool,
) -> Object<'py> {
    let s = run(py, || {
        csgraph::johnson(&graph.0, directed, &sources, predecessors)
    })?;
    solved(py, s)
}

#[pyfunction]
fn yen<'py>(
    py: Python<'py>,
    graph: Matrix,
    directed: bool,
    source: usize,
    sink: usize,
    count: usize,
) -> Object<'py> {
    let s = run(py, || csgraph::yen(&graph.0, directed, source, sink, count))?;
    solved(py, s)
}

#[pyfunction]
fn floyd_warshall<'py>(
    py: Python<'py>,
    graph: Arg,
    directed: bool,
    predecessors: bool,
) -> PyResult<Paths<'py>> {
    let (d, p) = run(py, || {
        csgraph::floyd_warshall(&graph.0, directed, predecessors)
    })?;
    let p = p.map(|p| to_python(py, p)).transpose()?;
    Ok((to_python(py, d)?, p))
}

macro_rules! order {
    ($($name:ident),*) => {$(
        #[pyfunction]
        fn $name<'py>(
            py: Python<'py>,
            graph: Matrix,
            directed: bool,
            start: usize,
        ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
            let (order, pred) = run(py, || csgraph::$name(&graph.0, directed, start))?;
            Ok((to_python(py, order)?, to_python(py, pred)?))
        }
    )*};
}
order!(breadth_first_order, depth_first_order);

#[pyfunction]
fn connected_components<'py>(
    py: Python<'py>,
    graph: Matrix,
    strong: bool,
) -> PyResult<(usize, Bound<'py, PyAny>)> {
    let (count, labels) = run(py, || csgraph::connected_components(&graph.0, strong))?;
    Ok((count, to_python(py, labels)?))
}

#[pyfunction]
fn minimum_spanning_tree<'py>(py: Python<'py>, graph: Matrix) -> Object<'py> {
    to_python(py, run(py, || csgraph::minimum_spanning_tree(&graph.0))?)
}

#[pyfunction]
fn reverse_cuthill_mckee<'py>(py: Python<'py>, graph: Matrix) -> Object<'py> {
    to_python(py, run(py, || csgraph::reverse_cuthill_mckee(&graph.0))?)
}

#[pyfunction]
fn maximum_bipartite_matching<'py>(
    py: Python<'py>,
    graph: Matrix,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (x, y) = run(py, || csgraph::maximum_bipartite_matching(&graph.0))?;
    Ok((to_python(py, x)?, to_python(py, y)?))
}

#[pyfunction]
fn min_weight_matching<'py>(py: Python<'py>, graph: Matrix) -> Object<'py> {
    to_python(py, run(py, || csgraph::min_weight_matching(&graph.0))?)
}

#[pyfunction]
fn maximum_flow<'py>(
    py: Python<'py>,
    graph: Matrix,
    source: usize,
    sink: usize,
    dinic: bool,
) -> PyResult<Arrays<'py>> {
    let method = match dinic {
        true => FlowMethod::Dinic,
        false => FlowMethod::EdmondsKarp,
    };
    let flow = run(py, || csgraph::maximum_flow(&graph.0, source, sink, method))?;
    arrays(py, flow)
}

#[pyfunction]
fn to_dense<'py>(py: Python<'py>, graph: Matrix, null: f64) -> Object<'py> {
    to_python(py, run(py, || csgraph::to_dense(&graph.0, null))?)
}

#[pyfunction]
fn construct_dist_matrix<'py>(
    py: Python<'py>,
    graph: Arg,
    predecessors: Arg,
    directed: bool,
    null: f64,
) -> Object<'py> {
    let d = run(py, || {
        csgraph::construct_dist_matrix(&graph.0, &predecessors.0, directed, null)
    })?;
    to_python(py, d)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_csgraph")?;
    macro_rules! add {
        ($($f:ident),*) => {$( m.add_function(wrap_pyfunction!($f, &m)?)?; )*};
    }
    add!(
        dijkstra,
        nearest_source,
        bellman_ford,
        johnson,
        yen,
        floyd_warshall,
        breadth_first_order,
        depth_first_order,
        connected_components,
        minimum_spanning_tree,
        reverse_cuthill_mckee,
        maximum_bipartite_matching,
        min_weight_matching,
        maximum_flow,
        to_dense,
        construct_dist_matrix
    );
    Ok(m)
}
