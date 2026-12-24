//! Spanning trees and reordering, after `_min_spanning_tree.pyx` (Jake Vanderplas) and `_reordering.pyx` (Paul
//! Nation, from QuTiP) of `scipy/sparse/csgraph`.

use numers::{Array, Result};

use super::Graph;
use crate::sparse::Compressed;
use crate::sparse::value::{array, with_index};

/// The root of the tree of `node`.
fn root(parent: &[usize], mut node: usize) -> usize {
    while parent[node] != node {
        node = parent[node];
    }
    node
}

/// The weights of the graph with zeros at the edges that are not in its minimum spanning forest, which Kruskal's
/// algorithm finds. Edges count in either direction, and of equally heavy ones the first is taken first.
pub fn minimum_spanning_tree(graph: &Compressed) -> Result<Array> {
    let g = Graph::weighted(graph)?;
    let n = g.nodes();
    let mut weights = g.weights.clone();
    let mut row_of = vec![0; weights.len()];
    for i in 0..n {
        row_of[g.row(i)].fill(i);
    }
    let mut order: Vec<usize> = (0..weights.len()).collect();
    // NumPy's order: not-a-number comes last.
    order.sort_by(|&a, &b| {
        let (x, y) = (g.weights[a], g.weights[b]);
        x.partial_cmp(&y)
            .unwrap_or_else(|| x.is_nan().cmp(&y.is_nan()))
    });
    let mut parent: Vec<usize> = (0..n).collect();
    let mut rank = vec![0_u32; n];
    let mut left = n.saturating_sub(1);
    for &edge in &order {
        if left == 0 {
            weights[edge] = 0.0;
            continue;
        }
        let (a, b) = (row_of[edge], g.indices[edge]);
        let (ra, rb) = (root(&parent, a), root(&parent, b));
        for (node, r) in [(a, ra), (b, rb)] {
            let mut at = node;
            while parent[at] != r {
                at = std::mem::replace(&mut parent[at], r);
            }
        }
        if ra == rb {
            weights[edge] = 0.0;
        } else {
            left -= 1;
            if rank[ra] > rank[rb] {
                parent[rb] = ra;
            } else if rank[ra] < rank[rb] {
                parent[ra] = rb;
            } else {
                parent[rb] = ra;
                rank[ra] += 1;
            }
        }
    }
    array(weights)
}

/// The reverse Cuthill-McKee ordering of a graph whose structure is symmetric, of the dtype of its indices.
pub fn reverse_cuthill_mckee(graph: &Compressed) -> Result<Array> {
    let g = Graph::square(graph)?;
    let n = g.nodes();
    // The number of neighbours, where a node that is its own counts twice.
    let degree: Vec<usize> = (0..n)
        .map(|i| g.row(i).len() + usize::from(g.indices[g.row(i)].contains(&i)))
        .collect();
    let mut seeds: Vec<usize> = (0..n).collect();
    seeds.sort_by_key(|&i| degree[i]);
    let mut seen = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for &seed in &seeds {
        if seen[seed] {
            continue;
        }
        seen[seed] = true;
        order.push(seed);
        let mut at = order.len() - 1;
        while at < order.len() {
            let node = order[at];
            let found = order.len();
            for &to in &g.indices[g.row(node)] {
                if !seen[to] {
                    seen[to] = true;
                    order.push(to);
                }
            }
            order[found..].sort_by_key(|&i| degree[i]);
            at += 1;
        }
    }
    order.reverse();
    with_index!(graph.indptr().dtype(), I => array(order.into_iter().map(|i| i as I).collect::<Vec<I>>()))
}
