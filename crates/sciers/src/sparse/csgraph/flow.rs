//! Maximum flow, after `scipy/sparse/csgraph/_flow.pyx`. Capacities and flows are `int32`, as there.

use numers::{Error, Result};

use super::{Graph, known, square};
use crate::sparse::Compressed;
use crate::sparse::value::{array, elements};

/// How augmenting paths are found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowMethod {
    EdmondsKarp,
    Dinic,
}

/// The graph with the reverse of every edge added with capacity zero where it is missing, rows sorted.
struct Residual {
    g: Graph,
    capacity: Vec<i32>,
    /// The edge back of every edge.
    back: Vec<usize>,
}

fn residual(capacities: &Compressed) -> Result<Residual> {
    let n = square(capacities)?;
    let sorted = match capacities.has_sorted_indices()? {
        true => capacities.clone(),
        false => capacities.sort_indices()?,
    };
    let a = Graph::square(&sorted)?;
    let at = Graph::square(&sorted.transposed()?)?;
    let values = elements::<i32>(sorted.data())?;
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(2 * a.indices.len());
    let mut capacity = Vec::with_capacity(2 * a.indices.len());
    indptr.push(0);
    for i in 0..n {
        let (mut p, mut q) = (a.row(i), at.row(i));
        while !p.is_empty() || !q.is_empty() {
            let own = !p.is_empty() && (q.is_empty() || a.indices[p.start] <= at.indices[q.start]);
            let reverse =
                !q.is_empty() && (p.is_empty() || at.indices[q.start] <= a.indices[p.start]);
            if own {
                indices.push(a.indices[p.start]);
                capacity.push(values[p.start]);
                p.start += 1;
            } else {
                indices.push(at.indices[q.start]);
                capacity.push(0);
            }
            if reverse {
                q.start += 1;
            }
        }
        indptr.push(indices.len());
    }
    if indices.len() > i32::MAX as usize {
        return Err(Error::Value("csgraph has too many edges for int32".into()));
    }
    let g = Graph {
        indptr,
        indices,
        weights: Vec::new(),
    };
    // The edges of the transpose in order are those into each node in turn, so the sorted rows line up.
    let mut free = g.indptr[..n].to_vec();
    let mut back = vec![0; g.indices.len()];
    for i in 0..n {
        for e in g.row(i) {
            let to = g.indices[e];
            back[e] = free[to];
            free[to] += 1;
        }
    }
    Ok(Residual { g, capacity, back })
}

fn edmonds_karp(r: &Residual, source: usize, sink: usize) -> Vec<i32> {
    let g = &r.g;
    let n = g.nodes();
    let mut tails = vec![0; g.indices.len()];
    for i in 0..n {
        tails[g.row(i)].fill(i);
    }
    let mut flow = vec![0_i32; g.indices.len()];
    let mut queue = Vec::with_capacity(n);
    let mut pred = vec![None; n];
    loop {
        pred.fill(None);
        queue.clear();
        queue.push(source);
        let mut start = 0;
        'search: while start < queue.len() {
            let at = queue[start];
            start += 1;
            for e in g.row(at) {
                let to = g.indices[e];
                if pred[to].is_none() && to != source && r.capacity[e] > flow[e] {
                    pred[to] = Some(e);
                    if to == sink {
                        break 'search;
                    }
                    queue.push(to);
                }
            }
        }
        if pred[sink].is_none() {
            return flow;
        }
        let mut room = i32::MAX;
        let mut at = sink;
        while at != source {
            let e = pred[at].expect("on the path");
            room = room.min(r.capacity[e].wrapping_sub(flow[e]));
            at = tails[e];
        }
        let mut at = sink;
        while at != source {
            let e = pred[at].expect("on the path");
            flow[e] = flow[e].wrapping_add(room);
            flow[r.back[e]] = flow[r.back[e]].wrapping_sub(room);
            at = tails[e];
        }
    }
}

fn dinic(r: &Residual, source: usize, sink: usize) -> Vec<i32> {
    let g = &r.g;
    let n = g.nodes();
    let mut capacity = r.capacity.clone();
    let mut flow = vec![0_i32; g.indices.len()];
    let mut level = vec![usize::MAX; n];
    let mut next = vec![0; n];
    let mut queue = Vec::with_capacity(n);
    // The nodes of the path, each with the most that can reach it.
    let mut path: Vec<(usize, i32)> = Vec::with_capacity(n);
    loop {
        // The distance of every node from the source over edges with room.
        level.fill(usize::MAX);
        level[source] = 0;
        queue.clear();
        queue.push(source);
        let mut start = 0;
        while start < queue.len() && queue[start] != sink {
            let at = queue[start];
            start += 1;
            for e in g.row(at) {
                let to = g.indices[e];
                if capacity[e] > 0 && level[to] == usize::MAX {
                    level[to] = level[at] + 1;
                    queue.push(to);
                }
            }
        }
        if level[sink] == usize::MAX {
            return flow;
        }
        next.copy_from_slice(&g.indptr[..n]);
        // Paths that go one level further with every edge, until there is none.
        'paths: loop {
            path.clear();
            path.push((source, i32::MAX));
            loop {
                let (mut at, room) = *path.last().expect("not empty");
                let e = next[at];
                let to = g.indices[e];
                if capacity[e] > 0 && level[to] == level[at] + 1 {
                    let room = room.min(capacity[e]);
                    if to != sink {
                        path.push((to, room));
                        continue;
                    }
                    for &(node, _) in &path {
                        let e = next[node];
                        capacity[e] = capacity[e].wrapping_sub(room);
                        capacity[r.back[e]] = capacity[r.back[e]].wrapping_add(room);
                        flow[e] = flow[e].wrapping_add(room);
                        flow[r.back[e]] = flow[r.back[e]].wrapping_sub(room);
                    }
                    break;
                }
                while next[at] == g.indptr[at + 1] - 1 {
                    path.pop();
                    match path.last() {
                        Some(&(before, _)) => at = before,
                        None => break 'paths,
                    }
                }
                next[at] += 1;
            }
        }
    }
}

/// A maximum flow from `source` to `sink` through a graph whose weights are capacities, as a matrix with an entry
/// for every edge and its reverse.
pub fn maximum_flow(
    capacities: &Compressed,
    source: usize,
    sink: usize,
    method: FlowMethod,
) -> Result<Compressed> {
    let n = square(capacities)?;
    known(&[source, sink], n)?;
    if source == sink {
        return Err(Error::Value("source and sink vertices must differ".into()));
    }
    let r = residual(capacities)?;
    let flow = match method {
        FlowMethod::EdmondsKarp => edmonds_karp(&r, source, sink),
        FlowMethod::Dinic => dinic(&r, source, sink),
    };
    let indptr: Vec<i32> = r.g.indptr.iter().map(|&p| p as i32).collect();
    let indices: Vec<i32> = r.g.indices.iter().map(|&j| j as i32).collect();
    Compressed::new(n, n, &array(indptr)?, &array(indices)?, &array(flow)?)
}
