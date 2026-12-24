//! Traversals and connected components, after `scipy/sparse/csgraph/_traversal.pyx`. The strongly connected
//! components are by Tarjan's algorithm without recursion, as Sebastiano Vigna wrote it there.

use numers::{Array, Result};

use super::{Graph, NO_NODE, known};
use crate::sparse::Compressed;
use crate::sparse::value::array;

/// The graph, and its transpose if it is undirected.
fn both(graph: &Compressed, directed: bool) -> Result<Vec<Graph>> {
    let mut graphs = vec![Graph::square(graph)?];
    if !directed {
        graphs.push(Graph::square(&graph.transposed()?)?);
    }
    Ok(graphs)
}

/// The nodes that can be reached from `start`, nearest first, and the node before each node in that search, both
/// `int32`. Nodes without one have [`NO_NODE`].
pub fn breadth_first_order(
    graph: &Compressed,
    directed: bool,
    start: usize,
) -> Result<(Array, Array)> {
    let graphs = both(graph, directed)?;
    let n = graphs[0].nodes();
    known(&[start], n)?;
    let mut order = Vec::with_capacity(n);
    let mut pred = vec![NO_NODE; n];
    order.push(start as i32);
    let mut at = 0;
    while at < order.len() {
        let node = order[at] as usize;
        for g in &graphs {
            for &to in &g.indices[g.row(node)] {
                if to != start && pred[to] == NO_NODE {
                    order.push(to as i32);
                    pred[to] = node as i32;
                }
            }
        }
        at += 1;
    }
    Ok((array(order)?, array(pred)?))
}

/// The nodes that can be reached from `start` in the order of a depth-first search, and the node before each, as
/// [`breadth_first_order`].
pub fn depth_first_order(
    graph: &Compressed,
    directed: bool,
    start: usize,
) -> Result<(Array, Array)> {
    let graphs = both(graph, directed)?;
    let n = graphs[0].nodes();
    known(&[start], n)?;
    let mut order = Vec::with_capacity(n);
    let mut pred = vec![NO_NODE; n];
    let mut seen = vec![false; n];
    // How far each row of each graph has been looked at: entries before that stay seen.
    let mut next: Vec<Vec<usize>> = graphs.iter().map(|g| g.indptr[..n].to_vec()).collect();
    let mut path = vec![start];
    order.push(start as i32);
    seen[start] = true;
    while let Some(&node) = path.last() {
        let child = graphs.iter().zip(&mut next).find_map(|(g, next)| {
            while next[node] < g.indptr[node + 1] {
                let to = g.indices[next[node]];
                next[node] += 1;
                if !seen[to] {
                    return Some(to);
                }
            }
            None
        });
        match child {
            Some(to) => {
                path.push(to);
                order.push(to as i32);
                pred[to] = node as i32;
                seen[to] = true;
            }
            None => {
                path.pop();
            }
        }
        if order.len() == n {
            break;
        }
    }
    Ok((array(order)?, array(pred)?))
}

/// The number of connected components, and for every node the `int32` number of its component. With `strong`, two
/// nodes are connected if each can be reached from the other; else edges count in either direction.
pub fn connected_components(graph: &Compressed, strong: bool) -> Result<(usize, Array)> {
    let (count, labels) = match strong {
        true => strongly(&Graph::square(graph)?),
        false => weakly(&both(graph, false)?),
    };
    Ok((count, array(labels)?))
}

fn weakly(graphs: &[Graph]) -> (usize, Vec<i32>) {
    let mut labels = vec![-1; graphs[0].nodes()];
    let mut stack = Vec::new();
    // Marks the nodes that are on the stack or labelled.
    let mut seen = vec![false; labels.len()];
    let mut count = 0;
    for v in 0..labels.len() {
        if seen[v] {
            continue;
        }
        seen[v] = true;
        stack.push(v);
        while let Some(v) = stack.pop() {
            labels[v] = count as i32;
            for g in graphs {
                for &w in &g.indices[g.row(v)] {
                    if !seen[w] {
                        seen[w] = true;
                        stack.push(w);
                    }
                }
            }
        }
        count += 1;
    }
    (count, labels)
}

/// Tarjan's algorithm with timestamps that count down. While a node is open, its label is the highest timestamp that
/// it can reach, which is at least the number of nodes less its own; a finished node has the number of its component,
/// which is smaller.
fn strongly(g: &Graph) -> (usize, Vec<i32>) {
    let n = g.nodes();
    let mut labels = vec![0_i32; n];
    let mut count = 0_usize;
    let mut time = n as i32;
    let mut next: Vec<Option<usize>> = vec![None; n];
    // The nodes of the path of the search, and whether each may still be the first of its component.
    let mut path: Vec<(usize, bool)> = Vec::new();
    let mut waiting: Vec<usize> = Vec::new();
    for start in 0..n {
        if next[start].is_some() {
            continue;
        }
        let root_time = time;
        path.push((start, true));
        labels[start] = time;
        time -= 1;
        next[start] = Some(g.indptr[start]);
        while let Some(&(v, first)) = path.last() {
            let at = next[v].expect("visited");
            if at < g.indptr[v + 1] {
                let w = g.indices[at];
                next[v] = Some(at + 1);
                if next[w].is_none() {
                    path.push((w, true));
                    labels[w] = time;
                    time -= 1;
                    next[w] = Some(g.indptr[w]);
                } else if labels[v] < labels[w] {
                    path.last_mut().expect("not empty").1 = false;
                    labels[v] = labels[w];
                    // All nodes are visited and reach the root: the rest is one component.
                    if labels[v] == root_time && time == 0 {
                        labels[v] = count as i32;
                        for &u in &waiting {
                            labels[u] = count as i32;
                        }
                        for &(u, _) in &path[..path.len() - 1] {
                            labels[u] = count as i32;
                        }
                        return (count + 1, labels);
                    }
                }
                continue;
            }
            path.pop();
            if first {
                while let Some(&top) = waiting.last() {
                    if labels[v] < labels[top] {
                        break;
                    }
                    labels[top] = count as i32;
                    waiting.pop();
                    time += 1;
                }
                labels[v] = count as i32;
                time += 1;
                count += 1;
            } else {
                waiting.push(v);
                if let Some(parent) = path.last_mut()
                    && labels[parent.0] < labels[v]
                {
                    parent.1 = false;
                    labels[parent.0] = labels[v];
                }
            }
        }
    }
    (count, labels)
}
