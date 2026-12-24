//! Shortest paths, after `scipy/sparse/csgraph/_shortest_path.pyx`.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use numers::{Array, Error, Result};

use super::{Graph, NO_NODE, known, order, undirected};
use crate::par;
use crate::sparse::Compressed;
use crate::sparse::value::elements;

/// What Bellman-Ford allows as an error of rounding before it calls a cycle negative.
const EPS: f64 = 1e-15;

/// The shortest paths from several sources.
#[derive(Clone, Debug)]
pub struct Paths {
    /// Lengths, one row for every source; infinity where there is no path.
    pub distances: Array,
    /// The node before each node on its path, `int32`, [`NO_NODE`] where there is none. Absent if not asked for.
    pub predecessors: Option<Array>,
}

/// The outcome of a search that accepts negative weights.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // made once a call, never stored
pub enum Solved {
    Paths(Paths),
    /// There are no shortest paths, because a cycle has negative length; with a node that shows it.
    NegativeCycle(usize),
}

const NEGATIVE_CYCLE: &str = "there are no shortest paths: a cycle has negative length";

/// A distance in the heap.
#[derive(Clone, Copy, PartialEq)]
struct Distance(f64);

impl Eq for Distance {}

impl PartialOrd for Distance {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Distance {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Nodes to visit, nearest first and, as in SciPy, the higher of two that are equally near.
type Heap = BinaryHeap<(Reverse<Distance>, usize)>;

/// Dijkstra's algorithm from the `starts` together, over the edges of every graph of `graphs`. `pred` and `from` are
/// filled if they are not empty. With negative weights the search would go round a negative cycle for ever; a path of
/// `n` edges shows that there is one.
fn search(
    graphs: &[&Graph],
    starts: &[usize],
    limit: f64,
    dist: &mut [f64],
    pred: &mut [i32],
    from: &mut [i32],
    heap: &mut Heap,
) -> Result<()> {
    heap.clear();
    // How many edges the path to each node has, only where a cycle can be negative.
    let negative = graphs.iter().any(|g| g.weights.iter().any(|&w| w < 0.0));
    let mut hops = vec![0_usize; if negative { dist.len() } else { 0 }];
    for &s in starts {
        dist[s] = 0.0;
        heap.push((Reverse(Distance(0.0)), s));
        if !from.is_empty() {
            from[s] = s as i32;
        }
    }
    while let Some((Reverse(Distance(d)), v)) = heap.pop() {
        // Pushed again with a shorter distance, and already visited with it.
        if dist[v] < d {
            continue;
        }
        for g in graphs {
            for k in g.row(v) {
                let (to, next) = (g.indices[k], d + g.weights[k]);
                if next <= limit && dist[to] > next {
                    if negative {
                        hops[to] = hops[v] + 1;
                        if hops[to] >= dist.len() {
                            return Err(Error::Value(NEGATIVE_CYCLE.into()));
                        }
                    }
                    dist[to] = next;
                    heap.push((Reverse(Distance(next)), to));
                    if !pred.is_empty() {
                        pred[to] = v as i32;
                    }
                    if !from.is_empty() {
                        from[to] = from[v];
                    }
                }
            }
        }
    }
    Ok(())
}

/// The rows of distances and predecessors of a search from every source on its own, on several threads.
fn search_each(
    graphs: &[&Graph],
    sources: &[usize],
    limit: f64,
    predecessors: bool,
) -> Result<Paths> {
    let n = graphs[0].nodes();
    let k = sources.len();
    let mut dist = vec![f64::INFINITY; k * n];
    let mut pred = vec![NO_NODE; if predecessors { k * n } else { 0 }];
    if n > 0 {
        let mut pred_rows = pred.chunks_mut(n);
        let rows: Vec<_> = sources
            .iter()
            .zip(dist.chunks_mut(n))
            .map(|(&s, d)| (s, d, pred_rows.next().unwrap_or_default()))
            .collect();
        let work = k.saturating_mul(n + graphs[0].indices.len());
        let cycle = AtomicBool::new(false);
        par::for_each(rows, work, |_, (s, dist, pred)| {
            if search(graphs, &[s], limit, dist, pred, &mut [], &mut Heap::new()).is_err() {
                cycle.store(true, Relaxed);
            }
        });
        if cycle.into_inner() {
            return Err(Error::Value(NEGATIVE_CYCLE.into()));
        }
    }
    Ok(Paths {
        distances: Array::from_vec(dist, &[k, n])?,
        predecessors: predecessors
            .then(|| Array::from_vec(pred, &[k, n]))
            .transpose()?,
    })
}

/// The graph, and its transpose if it is undirected.
fn both(graph: &Compressed, directed: bool) -> Result<(Graph, Option<Graph>)> {
    let g = Graph::weighted(graph)?;
    let back = match directed {
        true => None,
        false => Some(Graph::weighted(&graph.transposed()?)?),
    };
    Ok((g, back))
}

fn list<'a>(g: &'a Graph, back: &'a Option<Graph>) -> Vec<&'a Graph> {
    std::iter::once(g).chain(back.as_ref()).collect()
}

/// Dijkstra's algorithm from each of `sources`, for paths not longer than `limit`. Weights must not be negative, or
/// lengths can be wrong; a negative cycle that is reached is an error.
pub fn dijkstra(
    graph: &Compressed,
    directed: bool,
    sources: &[usize],
    limit: f64,
    predecessors: bool,
) -> Result<Paths> {
    let (g, back) = both(graph, directed)?;
    known(sources, g.nodes())?;
    search_each(&list(&g, &back), sources, limit, predecessors)
}

/// For every node the distance to the nearest of `sources`, the node before it on that path, and that source. The
/// last two are `int32`, [`NO_NODE`] for nodes that are not reached.
pub fn nearest_source(
    graph: &Compressed,
    directed: bool,
    sources: &[usize],
    limit: f64,
) -> Result<[Array; 3]> {
    let (g, back) = both(graph, directed)?;
    let n = g.nodes();
    known(sources, n)?;
    let mut dist = vec![f64::INFINITY; n];
    let mut pred = vec![NO_NODE; n];
    let mut from = vec![NO_NODE; n];
    search(
        &list(&g, &back),
        sources,
        limit,
        &mut dist,
        &mut pred,
        &mut from,
        &mut Heap::new(),
    )?;
    Ok([
        Array::from_vec(dist, &[n])?,
        Array::from_vec(pred, &[n])?,
        Array::from_vec(from, &[n])?,
    ])
}

/// Relaxes every edge once, in both directions if the graph is undirected; whether a distance changed.
fn relax(g: &Graph, directed: bool, dist: &mut [f64], pred: &mut [i32]) -> bool {
    let mut changed = false;
    for j in 0..g.nodes() {
        let mut d1 = dist[j];
        for k in g.row(j) {
            let (to, w) = (g.indices[k], g.weights[k]);
            let mut d2 = dist[to];
            if d1 + w < d2 {
                d2 = d1 + w;
                dist[to] = d2;
                changed = true;
                if !pred.is_empty() {
                    pred[to] = j as i32;
                }
            }
            if !directed && d2 + w < d1 {
                d1 = d2 + w;
                dist[j] = d1;
                changed = true;
                if !pred.is_empty() {
                    pred[j] = to as i32;
                }
            }
        }
    }
    changed
}

/// The first node with an edge that could still shorten a path.
fn still_shorter(g: &Graph, directed: bool, dist: &[f64]) -> Option<usize> {
    (0..g.nodes()).find(|&j| {
        g.row(j).any(|k| {
            let (d1, d2, w) = (dist[j], dist[g.indices[k]], g.weights[k]);
            match directed {
                true => d1 + w + EPS < d2,
                false => (d2 - d1).abs() > w + EPS,
            }
        })
    })
}

/// The Bellman-Ford algorithm from each of `sources`.
pub fn bellman_ford(
    graph: &Compressed,
    directed: bool,
    sources: &[usize],
    predecessors: bool,
) -> Result<Solved> {
    let g = Graph::weighted(graph)?;
    let (n, k) = (g.nodes(), sources.len());
    known(sources, n)?;
    let mut dist = vec![f64::INFINITY; k * n];
    let mut pred = vec![NO_NODE; if predecessors { k * n } else { 0 }];
    for (i, &s) in sources.iter().enumerate() {
        let dist = &mut dist[i * n..(i + 1) * n];
        let pred = match predecessors {
            true => &mut pred[i * n..(i + 1) * n],
            false => &mut [],
        };
        dist[s] = 0.0;
        // `n - 1` passes are enough, and once one changes nothing the rest would not either.
        for _ in 1..n {
            if !relax(&g, directed, dist, pred) {
                break;
            }
        }
        if still_shorter(&g, directed, dist).is_some() {
            return Ok(Solved::NegativeCycle(s));
        }
    }
    Ok(Solved::Paths(Paths {
        distances: Array::from_vec(dist, &[k, n])?,
        predecessors: predecessors
            .then(|| Array::from_vec(pred, &[k, n]))
            .transpose()?,
    }))
}

/// The distances from a node that has an edge of length zero to every node, which make all weights non-negative.
fn potentials(g: &Graph, directed: bool) -> std::result::Result<Vec<f64>, usize> {
    let mut h = vec![0.0; g.nodes()];
    for _ in 0..g.nodes() {
        if !relax(g, directed, &mut h, &mut []) {
            break;
        }
    }
    match still_shorter(g, directed, &h) {
        Some(node) => Err(node),
        None => Ok(h),
    }
}

/// Adds `h[u] - h[v]` to the weight of every edge from `u` to `v`.
fn reweight(g: &mut Graph, h: &[f64]) {
    for (u, &from) in h.iter().enumerate() {
        for k in g.row(u) {
            g.weights[k] += from;
            g.weights[k] -= h[g.indices[k]];
        }
    }
}

/// The transposed graph with these weights, which come from reweighting the graph by `h`.
fn reweighted_back(graph: &Compressed, g: &Graph, h: &[f64]) -> Result<Graph> {
    let (n, n2) = graph.shape();
    let data = Array::from_vec(g.weights.clone(), &[g.weights.len()])?;
    let indices = graph.indices().slice(0, 0, 1, g.weights.len())?;
    let forward = Compressed::new(n, n2, graph.indptr(), &indices, &data)?;
    let mut back = Graph::weighted(&forward.transposed()?)?;
    reweight(&mut back, h);
    Ok(back)
}

/// Johnson's algorithm from each of `sources`: Bellman-Ford once, then Dijkstra.
pub fn johnson(
    graph: &Compressed,
    directed: bool,
    sources: &[usize],
    predecessors: bool,
) -> Result<Solved> {
    let mut g = Graph::weighted(graph)?;
    let n = g.nodes();
    known(sources, n)?;
    let h = match potentials(&g, directed) {
        Ok(h) => h,
        Err(node) => return Ok(Solved::NegativeCycle(node)),
    };
    reweight(&mut g, &h);
    let back = match directed {
        true => None,
        false => Some(reweighted_back(graph, &g, &h)?),
    };
    let mut paths = search_each(&list(&g, &back), sources, f64::INFINITY, predecessors)?;
    let mut dist = elements::<f64>(&paths.distances)?.into_owned();
    if n > 0 {
        for (row, &s) in dist.chunks_mut(n).zip(sources) {
            for (d, &h_to) in row.iter_mut().zip(&h) {
                *d += h_to;
                *d -= h[s];
            }
        }
    }
    paths.distances = Array::from_vec(dist, &[sources.len(), n])?;
    Ok(Solved::Paths(paths))
}

/// The Floyd-Warshall algorithm on a dense graph of `n` by `n`, where infinity stands for no edge. Gives the
/// distances and predecessors between all pairs. A negative number on the diagonal of the distances shows a negative
/// cycle.
pub fn floyd_warshall(
    graph: &Array,
    directed: bool,
    predecessors: bool,
) -> Result<(Array, Option<Array>)> {
    let n = order(graph)?;
    let mut dist = elements::<f64>(graph)?.into_owned();
    for i in 0..n {
        dist[i * n + i] = 0.0;
    }
    if !directed {
        undirected(&mut dist, n);
    }
    let mut pred = vec![NO_NODE; if predecessors { n * n } else { 0 }];
    for (at, p) in pred.iter_mut().enumerate() {
        let (i, j) = (at / n, at % n);
        if i != j && !dist[at].is_infinite() {
            *p = i as i32;
        }
    }
    // Copies of row `k`, which its own round does not change, so that the loops over the other rows use vector units.
    let mut via = vec![0.0; n];
    let mut via_pred = vec![NO_NODE; if predecessors { n } else { 0 }];
    for k in 0..n {
        via.copy_from_slice(&dist[k * n..(k + 1) * n]);
        if predecessors {
            via_pred.copy_from_slice(&pred[k * n..(k + 1) * n]);
        }
        for i in 0..n {
            let to_k = dist[i * n + k];
            if i == k || to_k == f64::INFINITY {
                continue;
            }
            let row = &mut dist[i * n..(i + 1) * n];
            if predecessors {
                let pred = &mut pred[i * n..(i + 1) * n];
                for (((d, p), &rest), &before) in row.iter_mut().zip(pred).zip(&via).zip(&via_pred)
                {
                    let through = to_k + rest;
                    if through < *d {
                        (*d, *p) = (through, before);
                    }
                }
            } else {
                for (d, &rest) in row.iter_mut().zip(&via) {
                    let through = to_k + rest;
                    *d = if through < *d { through } else { *d };
                }
            }
        }
    }
    Ok((
        Array::from_vec(dist, &[n, n])?,
        predecessors
            .then(|| Array::from_vec(pred, &[n, n]))
            .transpose()?,
    ))
}

/// A path that Yen's algorithm may take next: its length, its nodes from the sink to the source, and the node where
/// it leaves the path it comes from.
type Candidate = (f64, Vec<usize>, usize);

/// The `count` shortest paths without repeated nodes from `source` to `sink`, by Yen's algorithm. Gives as many as
/// there are: their lengths, and for each a row of predecessors.
pub fn yen(
    graph: &Compressed,
    directed: bool,
    source: usize,
    sink: usize,
    count: usize,
) -> Result<Solved> {
    let mut g = Graph::weighted(graph)?;
    let n = g.nodes();
    known(&[source, sink], n)?;
    let negative = g.weights.iter().any(|&w| w < 0.0);
    let h = match negative {
        true => match potentials(&g, directed) {
            Ok(h) => Some(h),
            Err(node) => return Ok(Solved::NegativeCycle(node)),
        },
        false => None,
    };
    if let Some(h) = &h {
        reweight(&mut g, h);
    }
    let mut back = match (directed, &h) {
        (true, _) => None,
        (false, Some(h)) => Some(reweighted_back(graph, &g, h)?),
        (false, None) => Some(Graph::weighted(&graph.transposed()?)?),
    };
    if count
        .checked_mul(n)
        .is_none_or(|size| size > isize::MAX as usize / 4)
    {
        return Err(Error::Value("too many paths asked for".into()));
    }
    let mut lengths = Vec::new();
    let mut paths: Vec<i32> = Vec::new();

    let mut heap = Heap::new();
    let mut dist = vec![f64::INFINITY; n];
    let mut pred = vec![NO_NODE; n];
    search(
        &list(&g, &back),
        &[source],
        f64::INFINITY,
        &mut dist,
        &mut pred,
        &mut [],
        &mut heap,
    )?;
    if count > 0 && dist[sink] != f64::INFINITY {
        lengths.push(dist[sink]);
        paths.resize(n, NO_NODE);
        let mut node = sink as i32;
        while node != NO_NODE {
            paths[node as usize] = pred[node as usize];
            node = pred[node as usize];
        }
    }

    // The weights that the search changes, to put them back.
    let original = g.weights.clone();
    let original_back = back.as_ref().map(|b| b.weights.clone());
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut first_spur = source;
    while !lengths.is_empty() && lengths.len() < count {
        let k = lengths.len();
        // How many candidates are still of use.
        let room = count - (k - 1);
        let last = &paths[(k - 1) * n..k * n];
        let mut spur = sink;
        let mut root_length = lengths[k - 1];
        while spur != first_spur {
            let before = last[spur] as usize;
            let mut edge = g
                .row(before)
                .find(|&i| g.indices[i] == spur)
                .map_or(f64::INFINITY, |i| g.weights[i]);
            if let Some(b) = &back
                && let Some(i) = b
                    .row(before)
                    .find(|&i| b.indices[i] == spur && b.weights[i] < edge)
            {
                edge = b.weights[i];
            }
            if edge == f64::INFINITY {
                return Err(Error::Value(format!(
                    "No edge between nodes {before} and {spur}"
                )));
            }
            root_length -= edge;
            spur = before;

            // Drop the next edge of every found path that has the same way to the spur node.
            for found in paths.chunks(n) {
                let mut node = spur;
                while found[node] == last[node] {
                    if node == source {
                        for g in std::iter::once(&mut g).chain(back.as_mut()) {
                            for i in g.row(spur) {
                                if found[g.indices[i]] == spur as i32 {
                                    g.weights[i] = f64::INFINITY;
                                }
                            }
                        }
                        break;
                    }
                    node = found[node] as usize;
                }
            }
            // Drop the nodes of that way, but for the spur node, so that no path returns to them.
            let mut node = last[spur];
            while node != NO_NODE {
                for g in std::iter::once(&mut g).chain(back.as_mut()) {
                    let row = g.row(node as usize);
                    g.weights[row].fill(f64::INFINITY);
                }
                node = last[node as usize];
            }

            pred.fill(NO_NODE);
            dist.fill(f64::INFINITY);
            dist[source] = 0.0;
            search(
                &list(&g, &back),
                &[spur],
                f64::INFINITY,
                &mut dist,
                &mut pred,
                &mut [],
                &mut heap,
            )?;
            let total = dist[sink] + root_length;
            if total != f64::INFINITY
                && (candidates.len() < room || candidates.last().is_some_and(|c| total < c.0))
            {
                let mut path = Vec::new();
                let mut node = sink as i32;
                while node != spur as i32 {
                    path.push(node as usize);
                    node = pred[node as usize];
                }
                while node != NO_NODE {
                    path.push(node as usize);
                    node = last[node as usize];
                }
                let at = candidates.partition_point(|c| c.0 < total);
                candidates.insert(at, (total, path, spur));
                candidates.truncate(room);
            }

            let mut node = spur as i32;
            while node != NO_NODE {
                let row = g.row(node as usize);
                g.weights[row.clone()].copy_from_slice(&original[row]);
                if let (Some(b), Some(original)) = (&mut back, &original_back) {
                    let row = b.row(node as usize);
                    b.weights[row.clone()].copy_from_slice(&original[row]);
                }
                node = last[node as usize];
            }
        }
        if candidates.is_empty() {
            break;
        }
        let (length, path, spur) = candidates.remove(0);
        lengths.push(length);
        paths.resize((k + 1) * n, NO_NODE);
        for step in path.windows(2) {
            paths[k * n + step[0]] = step[1] as i32;
        }
        first_spur = spur;
    }

    if let Some(h) = &h {
        for length in &mut lengths {
            *length += h[sink] - h[source];
        }
    }
    let found = lengths.len();
    Ok(Solved::Paths(Paths {
        distances: Array::from_vec(lengths, &[found])?,
        predecessors: Some(Array::from_vec(paths, &[found, n])?),
    }))
}
