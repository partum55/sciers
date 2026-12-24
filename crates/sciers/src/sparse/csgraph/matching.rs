//! Matchings in bipartite graphs, after `scipy/sparse/csgraph/_matching.pyx`. The minimum weight matching there is a
//! port of `LAPJVS.P` by Anton Volgenant (BSD-3): see `THIRD_PARTY.md`.

use numers::{Array, Error, Result};

use super::Graph;
use crate::sparse::Compressed;
use crate::sparse::value::array;

/// No partner, or no node.
const NONE: usize = usize::MAX;

fn partners(of: Vec<usize>) -> Result<Array> {
    array(
        of.into_iter()
            .map(|j| if j == NONE { -1 } else { j as i32 })
            .collect::<Vec<i32>>(),
    )
}

fn sides(graph: &Compressed) -> Result<(Graph, usize, usize)> {
    let (rows, cols) = graph.shape();
    if rows.max(cols) >= i32::MAX as usize {
        return Err(Error::Value("csgraph has too many nodes for int32".into()));
    }
    Ok((Graph::structure(graph)?, rows, cols))
}

/// The algorithm of Hopcroft and Karp: the column of every row and the row of every column, or [`NONE`].
fn hopcroft_karp(g: &Graph, rows: usize, cols: usize) -> (Vec<usize>, Vec<usize>) {
    // Nodes are kept in 32 bits: the search jumps all over these arrays, and `sides` has checked that they fit.
    const FREE: u32 = u32::MAX;
    const FAR: u32 = u32::MAX;
    let mut x = vec![FREE; rows];
    // Unmatched columns are matched with one extra row, `rows`.
    let mut y = vec![rows as u32; cols];
    let mut dist = vec![0; rows + 1];
    let mut queue = vec![0; rows + 1];
    // Holds a row once for every edge that led to it, so more than all rows if edges are repeated.
    let mut stack = Vec::new();
    let mut parents = vec![0; rows];
    loop {
        // Breadth first from the unmatched rows, over paths that alternate.
        let (mut head, mut tail) = (0, 0);
        for v in 0..rows {
            if x[v] == FREE {
                dist[v] = 0;
                queue[tail] = v as u32;
                tail += 1;
            } else {
                dist[v] = FAR;
            }
        }
        dist[rows] = FAR;
        while head < tail {
            let v = queue[head] as usize;
            head += 1;
            if dist[v] < dist[rows] {
                for &u in &g.indices[g.row(v)] {
                    let next = y[u] as usize;
                    if dist[next] == FAR {
                        dist[next] = dist[v] + 1;
                        queue[tail] = next as u32;
                        tail += 1;
                    }
                }
            }
        }
        if dist[rows] == FAR {
            break;
        }
        // Depth first from every unmatched row, along the layers.
        for w in 0..rows {
            if x[w] != FREE {
                continue;
            }
            let mut done = false;
            stack.clear();
            stack.push(w as u32);
            while !done && let Some(v) = stack.pop() {
                let mut v = v as usize;
                for k in g.row(v) {
                    let mut u = g.indices[k];
                    let next = y[u] as usize;
                    // A row that is used up has no next layer.
                    if dist[v].checked_add(1) != Some(dist[next]) {
                        continue;
                    }
                    if next == rows {
                        done = true;
                        loop {
                            // A row is on one path only in one round.
                            dist[v] = FAR;
                            let before = x[v] as usize;
                            y[u] = v as u32;
                            x[v] = u as u32;
                            u = before;
                            if v == w {
                                break;
                            }
                            v = parents[v] as usize;
                        }
                        break;
                    }
                    stack.push(next as u32);
                    parents[next] = v as u32;
                }
            }
        }
    }
    let x = x.iter().map(|&j| if j == FREE { NONE } else { j as usize });
    let y = y
        .iter()
        .map(|&i| if i as usize == rows { NONE } else { i as usize });
    (x.collect(), y.collect())
}

/// Whether a row has two entries in the same column.
fn repeats(g: &Graph, rows: usize, cols: usize) -> bool {
    let mut last = vec![NONE; cols];
    (0..rows).any(|i| {
        g.row(i)
            .any(|k| std::mem::replace(&mut last[g.indices[k]], i) == i)
    })
}

/// A largest set of edges of a bipartite graph without common ends, whose rows are one side and columns the other:
/// the `int32` column of every row and row of every column, -1 where there is none.
pub fn maximum_bipartite_matching(graph: &Compressed) -> Result<(Array, Array)> {
    let (g, rows, cols) = sides(graph)?;
    let (x, y) = hopcroft_karp(&g, rows, cols);
    Ok((partners(x)?, partners(y)?))
}

fn infeasible() -> Error {
    Error::Value("no full matching exists".into())
}

/// The state of `LAPJVsp`, whose names these are.
struct Lapjv<'a> {
    g: &'a Graph,
    /// The prices of the columns.
    v: Vec<f64>,
    /// The column of every row, and the row of every column.
    x: Vec<usize>,
    y: Vec<usize>,
    /// The distances of the columns from the row that is being assigned, the columns that are settled, the row before
    /// each, and the columns still to do.
    d: Vec<f64>,
    ok: Vec<bool>,
    lab: Vec<usize>,
    todo: Vec<usize>,
    /// The end of the columns to scan in `todo`.
    end: usize,
}

impl Lapjv<'_> {
    fn update_dual(&mut self, last: usize, smallest: f64) {
        for k in last..self.v.len() {
            let j = self.todo[k];
            self.v[j] += self.d[j] - smallest;
        }
    }

    /// Flips the path that ends in the free column `j` and starts in the row `first`.
    fn assign(&mut self, mut j: usize, first: usize) {
        loop {
            let i = self.lab[j];
            self.y[j] = i;
            std::mem::swap(&mut j, &mut self.x[i]);
            if i == first {
                return;
            }
        }
    }

    /// Assigns the row `first` along a shortest augmenting path.
    fn augment(&mut self, first: usize) -> Result<()> {
        let g = self.g;
        let n = self.v.len();
        self.d.fill(f64::INFINITY);
        self.ok.fill(false);
        let mut smallest = f64::INFINITY;
        for t in g.row(first) {
            let j = g.indices[t];
            let dj = g.weights[t] - self.v[j];
            self.d[j] = dj;
            self.lab[j] = first;
            if dj <= smallest {
                if dj < smallest {
                    self.end = 0;
                    smallest = dj;
                }
                *self.todo.get_mut(self.end).ok_or_else(infeasible)? = j;
                self.end += 1;
            }
        }
        for h in 0..self.end {
            let j = self.todo[h];
            if self.y[j] == NONE {
                self.assign(j, first);
                return Ok(());
            }
            self.ok[j] = true;
        }
        // Settled columns fill `todo` from the end; `level` is where those of the last distance begin.
        let (mut scanned, mut level) = (n, n);
        loop {
            if self.end == 0 || scanned == 0 {
                return Err(infeasible());
            }
            self.end -= 1;
            let j0 = self.todo[self.end];
            let i = self.y[j0];
            scanned -= 1;
            self.todo[scanned] = j0;
            let tp = g
                .row(i)
                .find(|&t| g.indices[t] == j0)
                .ok_or_else(infeasible)?;
            let h = g.weights[tp] - self.v[j0] - smallest;
            for t in g.row(i) {
                let j = g.indices[t];
                if self.ok[j] {
                    continue;
                }
                let vj = g.weights[t] - self.v[j] - h;
                if vj < self.d[j] {
                    self.d[j] = vj;
                    self.lab[j] = i;
                    if vj == smallest {
                        if self.y[j] == NONE {
                            self.update_dual(level, smallest);
                            self.assign(j, first);
                            return Ok(());
                        }
                        self.todo[self.end] = j;
                        self.end += 1;
                        self.ok[j] = true;
                    }
                }
            }
            if self.end == 0 {
                // Nothing left at this distance: go on with the next one.
                smallest = f64::INFINITY;
                level = scanned;
                for j in 0..n {
                    if self.d[j] != f64::INFINITY && self.d[j] <= smallest && !self.ok[j] {
                        if self.d[j] < smallest {
                            self.end = 0;
                            smallest = self.d[j];
                        }
                        self.todo[self.end] = j;
                        self.end += 1;
                    }
                }
                for h in 0..self.end {
                    let j = self.todo[h];
                    if self.y[j] == NONE {
                        self.update_dual(level, smallest);
                        self.assign(j, first);
                        return Ok(());
                    }
                    self.ok[j] = true;
                }
            }
        }
    }
}

/// The column of every row in a matching of all rows with the smallest sum of weights, `int32`. There must be no more
/// rows than columns, and every row must be matchable. Entries of the same position are added up.
pub fn min_weight_matching(graph: &Compressed) -> Result<Array> {
    let (mut g, rows, cols) = sides(graph)?;
    // The search counts on a column at most once in a row.
    if repeats(&g, rows, cols) {
        return min_weight_matching(&graph.sum_duplicates()?);
    }
    g.weights = crate::sparse::value::elements::<f64>(graph.data())?[..g.indices.len()].to_vec();
    if rows > cols || hopcroft_karp(&g, rows, cols).0.contains(&NONE) {
        return Err(infeasible());
    }
    let mut s = Lapjv {
        g: &g,
        v: vec![0.0; cols],
        x: vec![NONE; rows],
        y: vec![NONE; cols],
        d: vec![0.0; cols],
        ok: vec![false; cols],
        lab: vec![0; cols],
        todo: vec![0; cols],
        end: 0,
    };
    let mut free: Vec<usize> = (0..rows).collect();
    if rows == cols {
        // Column reduction: every column takes its cheapest row.
        s.v.fill(f64::INFINITY);
        for i in 0..rows {
            for t in g.row(i) {
                let j = g.indices[t];
                if g.weights[t] < s.v[j] {
                    s.v[j] = g.weights[t];
                    s.y[j] = i;
                }
            }
        }
        let mut several = vec![false; rows];
        for j in (0..cols).rev() {
            let i = s.y[j];
            if i == NONE {
                return Err(infeasible());
            }
            if s.x[i] == NONE {
                s.x[i] = j;
            } else {
                s.y[j] = NONE;
                several[i] = true;
            }
        }
        // Reduction transfer.
        let mut count = 0;
        for i in 0..rows {
            if several[i] {
                continue;
            }
            let own = s.x[i];
            if own == NONE {
                free[count] = i;
                count += 1;
                continue;
            }
            let mut smallest = f64::INFINITY;
            for t in g.row(i) {
                let j = g.indices[t];
                if j != own && g.weights[t] - s.v[j] < smallest {
                    smallest = g.weights[t] - s.v[j];
                }
            }
            let t = g
                .row(i)
                .find(|&t| g.indices[t] == own)
                .ok_or_else(infeasible)?;
            s.v[own] = g.weights[t] - smallest;
        }
        // Augmenting row reduction, twice.
        for _ in 0..2 {
            let (mut h, total) = (0, count);
            count = 0;
            while h < total {
                let i = free[h];
                h += 1;
                let (mut first, mut second) = (NONE, NONE);
                let (mut v0, mut vj) = (f64::INFINITY, f64::INFINITY);
                for t in g.row(i) {
                    let j = g.indices[t];
                    let dj = g.weights[t] - s.v[j];
                    if dj < vj {
                        if dj >= v0 {
                            vj = dj;
                            second = j;
                        } else {
                            vj = v0;
                            v0 = dj;
                            second = first;
                            first = j;
                        }
                    }
                }
                if first == NONE {
                    return Err(infeasible());
                }
                let mut other = s.y[first];
                if v0 < vj {
                    s.v[first] += v0 - vj;
                } else if other != NONE {
                    first = second;
                    other = *s.y.get(first).ok_or_else(infeasible)?;
                }
                s.x[i] = first;
                *s.y.get_mut(first).ok_or_else(infeasible)? = i;
                if other != NONE {
                    if v0 < vj {
                        h -= 1;
                        free[h] = other;
                    } else {
                        free[count] = other;
                        count += 1;
                    }
                }
            }
        }
        free.truncate(count);
    }
    for i in free {
        s.augment(i)?;
    }
    partners(s.x)
}
