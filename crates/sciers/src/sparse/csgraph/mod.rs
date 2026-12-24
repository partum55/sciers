//! Graphs given as sparse matrices: `scipy.sparse.csgraph`.
//!
//! A graph of `n` nodes is a square [`Compressed`] matrix in CSR: a stored entry `(i, j)` is an edge from `i` to `j`,
//! and its value the weight. An undirected graph may store an edge in either direction, or in both, in which case the
//! smaller weight counts.
//!
//! ```
//! use sciers::{Array, sparse::Compressed, sparse::csgraph};
//!
//! // 0 -> 1 costs 4, 0 -> 2 costs 1, 2 -> 1 costs 2.
//! let indptr = Array::from_vec(vec![0_i32, 2, 2, 3], &[4])?;
//! let indices = Array::from_vec(vec![1_i32, 2, 1], &[3])?;
//! let weights = Array::from_vec(vec![4.0_f64, 1.0, 2.0], &[3])?;
//! let graph = Compressed::new(3, 3, &indptr, &indices, &weights)?;
//!
//! let paths = csgraph::dijkstra(&graph, true, &[0], f64::INFINITY, true)?;
//! assert_eq!(paths.distances.to_vec::<f64>(), Some(vec![0.0, 3.0, 1.0]));
//! assert_eq!(paths.predecessors.unwrap().to_vec::<i32>(), Some(vec![-9999, 2, 0]));
//! # Ok::<(), sciers::Error>(())
//! ```

use std::ops::Range;

use numers::{Array, DType, Error, Result};

use super::Compressed;
use super::value::{elements, with_index};

mod flow;
mod matching;
mod paths;
mod traversal;
mod tree;

pub use flow::{FlowMethod, maximum_flow};
pub use matching::{maximum_bipartite_matching, min_weight_matching};
pub use paths::{
    Paths, Solved, bellman_ford, dijkstra, floyd_warshall, johnson, nearest_source, yen,
};
pub use traversal::{breadth_first_order, connected_components, depth_first_order};
pub use tree::{minimum_spanning_tree, reverse_cuthill_mckee};

/// What stands for "no node" in predecessors.
pub const NO_NODE: i32 = -9999;

/// The rows of a sparse matrix as lists of neighbours.
struct Graph {
    indptr: Vec<usize>,
    indices: Vec<usize>,
    /// Empty when only the structure was asked for.
    weights: Vec<f64>,
}

impl Graph {
    /// The edges of a matrix, without their weights.
    fn structure(m: &Compressed) -> Result<Graph> {
        if m.block() != (1, 1) {
            return Err(Error::Value(
                "csgraph needs a matrix in CSR, not in blocks".into(),
            ));
        }
        let (indptr, indices) = with_index!(m.indptr().dtype(), I => {
            let p: Vec<usize> = elements::<I>(m.indptr())?.iter().map(|&v| v as usize).collect();
            let nnz = p[p.len() - 1];
            (p, elements::<I>(m.indices())?[..nnz].iter().map(|&v| v as usize).collect())
        });
        Ok(Graph {
            indptr,
            indices,
            weights: Vec::new(),
        })
    }

    /// The edges of a square matrix.
    fn square(m: &Compressed) -> Result<Graph> {
        square(m)?;
        Graph::structure(m)
    }

    /// The edges of a square matrix with their weights in double precision.
    fn weighted(m: &Compressed) -> Result<Graph> {
        let mut graph = Graph::square(m)?;
        graph.weights = elements::<f64>(m.data())?[..graph.indices.len()].to_vec();
        Ok(graph)
    }

    fn nodes(&self) -> usize {
        self.indptr.len() - 1
    }

    fn row(&self, i: usize) -> Range<usize> {
        self.indptr[i]..self.indptr[i + 1]
    }
}

fn square(m: &Compressed) -> Result<usize> {
    let (rows, cols) = m.shape();
    if rows != cols {
        return Err(Error::Value(
            "compressed-sparse graph must be shape (N, N)".into(),
        ));
    }
    if rows > i32::MAX as usize {
        return Err(Error::Value("csgraph has too many nodes for int32".into()));
    }
    Ok(rows)
}

/// Checks that all of `nodes` are below `n`.
fn known(nodes: &[usize], n: usize) -> Result<()> {
    match nodes.iter().all(|&i| i < n) {
        true => Ok(()),
        false => Err(Error::Value("node out of range".into())),
    }
}

/// The graph as a dense matrix of `n` by `n` in double precision: the smallest of repeated edges, infinity for edges
/// that are not numbers below it, and `null` where there is no edge.
pub fn to_dense(graph: &Compressed, null: f64) -> Result<Array> {
    let g = Graph::weighted(graph)?;
    let n = g.nodes();
    let mut out = vec![f64::INFINITY; n * n];
    let mut stored = vec![false; n * n];
    for i in 0..n {
        for k in g.row(i) {
            let at = i * n + g.indices[k];
            stored[at] = true;
            if g.weights[k] < out[at] {
                out[at] = g.weights[k];
            }
        }
    }
    for (x, stored) in out.iter_mut().zip(stored) {
        if !stored {
            *x = null;
        }
    }
    Array::from_vec(out, &[n, n])
}

/// The lengths of the paths that `predecessors` holds, row `i` from node `i`, in the dense matrix `graph`, where an
/// undirected graph takes the smaller of the two directions. `null` stands for pairs without a path.
pub fn construct_dist_matrix(
    graph: &Array,
    predecessors: &Array,
    directed: bool,
    null: f64,
) -> Result<Array> {
    let n = order(graph)?;
    if predecessors.shape() != graph.shape() || predecessors.dtype() != DType::I32 {
        return Err(Error::Value(
            "graph and predecessors must have the same shape".into(),
        ));
    }
    let mut g = elements::<f64>(graph)?.into_owned();
    let pred = elements::<i32>(predecessors)?;
    if !directed {
        undirected(&mut g, n);
    }
    let mut dist = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let (mut at, mut steps) = (j, 0);
            while at != i {
                let from = pred[i * n + at];
                if from == NO_NODE {
                    break;
                }
                // A path without a repeated node has fewer than `n` edges.
                let Some(from) = usize::try_from(from).ok().filter(|&f| f < n && steps < n) else {
                    return Err(Error::Value("predecessors do not describe paths".into()));
                };
                dist[i * n + j] += g[from * n + at];
                (at, steps) = (from, steps + 1);
            }
            if steps == 0 && i != j {
                dist[i * n + j] = null;
            }
        }
    }
    Array::from_vec(dist, &[n, n])
}

fn order(a: &Array) -> Result<usize> {
    match a.shape() {
        &[n, m] if n == m => Ok(n),
        _ => Err(Error::Value("graph should be a square array".into())),
    }
}

/// Makes a dense graph symmetric, taking the smaller weight of the two directions.
fn undirected(g: &mut [f64], n: usize) {
    for i in 0..n {
        for j in i + 1..n {
            if g[j * n + i] <= g[i * n + j] {
                g[i * n + j] = g[j * n + i];
            } else {
                g[j * n + i] = g[i * n + j];
            }
        }
    }
}
