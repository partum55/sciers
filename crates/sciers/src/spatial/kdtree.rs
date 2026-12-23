//! The kd-tree of `scipy/spatial/ckdtree`: construction, nearest neighbors and balls.
//!
//! Distances are kept as their `p`-th power (the largest difference for an infinite `p`), and the
//! searches are written for `P` = 1, 2, 3 (infinite) and 0 (any other `p`), and for periodic
//! boxes `B`.

use numers::{Array, Error, Result};

use super::distance::{Rows, real};

/// A node of a [`KdTree`]. The points under it are `indices()[start..end]`.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    /// The axis that splits the node, `None` for a leaf.
    pub split_dim: Option<usize>,
    /// Points below it along the axis are in `lesser`, the others in `greater`.
    pub split: f64,
    pub start: usize,
    pub end: usize,
    /// The position of the child in `nodes()`, 0 for a leaf.
    pub lesser: usize,
    pub greater: usize,
}

/// How a [`KdTree`] is built.
#[derive(Clone, Debug)]
pub struct KdTreeOptions {
    /// Nodes of this many points or less are searched by brute force.
    pub leafsize: usize,
    /// Shrink every node to the points in it.
    pub compact_nodes: bool,
    /// Split at the median, not at the middle of the node.
    pub balanced_tree: bool,
    /// The size of a periodic box for every axis; 0 for an axis that is not periodic.
    pub boxsize: Option<Vec<f64>>,
}

impl Default for KdTreeOptions {
    fn default() -> Self {
        KdTreeOptions {
            leafsize: 16,
            compact_nodes: true,
            balanced_tree: true,
            boxsize: None,
        }
    }
}

/// Which distance a search is in, and how exact it is.
#[derive(Clone, Copy, Debug)]
pub struct Search {
    /// The order of the Minkowski norm, from 1 to infinity.
    pub p: f64,
    /// Branches that could only hold points nearer than the found ones by less than the factor
    /// `1 + eps` are not searched.
    pub eps: f64,
}

impl Default for Search {
    fn default() -> Self {
        Search { p: 2.0, eps: 0.0 }
    }
}

impl Search {
    /// A distance as the searches keep it.
    pub(super) fn raise(&self, d: f64) -> f64 {
        if self.p == 2.0 {
            d * d
        } else if !self.p.is_infinite() && !d.is_infinite() {
            d.powf(self.p)
        } else {
            d
        }
    }

    /// `1 / (1 + eps)`, raised in the same way.
    pub(super) fn factor(&self) -> f64 {
        let f = 1.0 + self.eps;
        if self.p == 2.0 {
            1.0 / (f * f)
        } else if self.eps == 0.0 {
            1.0
        } else if self.p.is_infinite() {
            1.0 / f
        } else {
            1.0 / f.powf(self.p)
        }
    }

    pub(super) fn kind(&self) -> u8 {
        if self.p == 2.0 {
            2
        } else if self.p == 1.0 {
            1
        } else if self.p.is_infinite() {
            3
        } else {
            0
        }
    }
}

/// Runs `$body` with the constants `$P` and `$B` for the distance and the tree.
macro_rules! dispatch {
    ($tree:expr, $search:expr, $P:ident, $B:ident => $body:expr) => {{
        macro_rules! arm {
            ($p:literal, $b:literal) => {{
                const $P: u8 = $p;
                const $B: bool = $b;
                $body
            }};
        }
        match ($search.kind(), $tree.boxsize.is_some()) {
            (1, false) => arm!(1, false),
            (2, false) => arm!(2, false),
            (3, false) => arm!(3, false),
            (_, false) => arm!(0, false),
            (1, true) => arm!(1, true),
            (2, true) => arm!(2, true),
            (3, true) => arm!(3, true),
            (_, true) => arm!(0, true),
        }
    }};
}
pub(super) use dispatch;

/// The term of one axis.
#[inline]
pub(super) fn term<const P: u8>(s: f64, p: f64) -> f64 {
    match P {
        1 | 3 => s,
        2 => s * s,
        _ => s.powf(p),
    }
}

/// The terms of two axes together.
#[inline]
pub(super) fn combine<const P: u8>(a: f64, b: f64) -> f64 {
    if P == 3 { a.max(b) } else { a + b }
}

/// A hyperrectangle.
#[derive(Clone)]
pub(super) struct Rect {
    pub mins: Vec<f64>,
    pub maxes: Vec<f64>,
}

/// `x` moved into the periodic box of size `full`.
fn wrap_position(x: f64, full: f64) -> f64 {
    if full <= 0.0 {
        return x;
    }
    let mut y = x - (x / full).floor() * full;
    while y >= full {
        y -= full;
    }
    while y < 0.0 {
        y += full;
    }
    y
}

/// The nearest and farthest distance along one axis of two intervals in a periodic box, from the
/// signed distances of their opposite edges.
fn periodic_interval(min: f64, max: f64, full: f64) -> (f64, f64) {
    let half = 0.5 * full;
    if full <= 0.0 {
        return if max <= 0.0 || min >= 0.0 {
            let (a, b) = (min.abs(), max.abs());
            (a.min(b), a.max(b))
        } else {
            (0.0, min.abs().max(max.abs()))
        };
    }
    if max <= 0.0 || min >= 0.0 {
        let (a, b) = (min.abs(), max.abs());
        let (min, max) = (a.min(b), a.max(b));
        if max < half {
            (min, max)
        } else if min > half {
            (full - max, full - min)
        } else {
            (min.min(full - max), half)
        }
    } else {
        (0.0, max.max(-min).min(half))
    }
}

/// The points that a search of a ball finds.
pub(super) trait Sink {
    fn add(&mut self, i: usize);
}

impl Sink for Vec<usize> {
    fn add(&mut self, i: usize) {
        self.push(i);
    }
}

impl Sink for usize {
    fn add(&mut self, _: usize) {
        *self += 1;
    }
}

/// A binary heap with the smallest priority on top, which orders equal ones as SciPy's does.
struct Heap<T>(Vec<(f64, T)>);

impl<T: Copy> Heap<T> {
    fn push(&mut self, priority: f64, value: T) {
        let mut i = self.0.len();
        self.0.push((priority, value));
        while i > 0 && self.0[i].0 < self.0[(i - 1) / 2].0 {
            self.0.swap(i, (i - 1) / 2);
            i = (i - 1) / 2;
        }
    }

    fn pop(&mut self) -> Option<(f64, T)> {
        if self.0.is_empty() {
            return None;
        }
        let top = self.0.swap_remove(0);
        let n = self.0.len();
        let (mut i, mut j, mut k) = (0, 1, 2);
        while (j < n && self.0[i].0 > self.0[j].0) || (k < n && self.0[i].0 > self.0[k].0) {
            let l = if k < n && self.0[j].0 > self.0[k].0 {
                k
            } else {
                j
            };
            self.0.swap(l, i);
            (i, j, k) = (l, 2 * l + 1, 2 * l + 2);
        }
        Some(top)
    }
}

/// A node that a search has still to visit.
#[derive(Clone, Copy)]
struct Visit {
    node: usize,
    /// The distance from the point to the node.
    min: f64,
    /// Where the distances along the axes are in the arena, followed, in a periodic box, by the
    /// maxima and minima of the node.
    at: usize,
}

/// A kd-tree of points, as `scipy.spatial.KDTree`.
#[derive(Clone, Debug)]
pub struct KdTree {
    pub(super) data: Vec<f64>,
    pub(super) n: usize,
    pub(super) m: usize,
    leafsize: usize,
    pub(super) indices: Vec<usize>,
    mins: Vec<f64>,
    maxes: Vec<f64>,
    pub(super) nodes: Vec<Node>,
    pub(super) boxsize: Option<Vec<f64>>,
}

/// Moves the indices for which `below` holds to the front, and gives their number.
fn partition(v: &mut [usize], below: impl Fn(usize) -> bool) -> usize {
    let (mut i, mut j) = (0, v.len());
    loop {
        while i < j && below(v[i]) {
            i += 1;
        }
        while i < j && !below(v[j - 1]) {
            j -= 1;
        }
        if i >= j {
            return i;
        }
        v.swap(i, j - 1);
        i += 1;
        j -= 1;
    }
}

impl KdTree {
    /// The tree of the rows of `data`, which must be finite.
    pub fn new(data: &Array, options: &KdTreeOptions) -> Result<Self> {
        if data.ndim() != 2 {
            return Err(Error::Value(
                "data must be of shape (n, m), where there are n points of dimension m".into(),
            ));
        }
        let Rows { data, rows, cols } = Rows::new(data)?;
        if !data.iter().all(|x| x.is_finite()) {
            return Err(Error::Value(
                "data must be finite, check for nan or inf values".into(),
            ));
        }
        if options.leafsize < 1 {
            return Err(Error::Value("leafsize must be at least 1".into()));
        }
        if let Some(size) = &options.boxsize {
            if size.len() != cols {
                return Err(Error::Value("boxsize must have one size per axis".into()));
            }
            for (i, &x) in data.iter().enumerate() {
                let full = size[i % cols];
                if full > 0.0 && x >= full {
                    return Err(Error::Value(
                        "Some input data are greater than the size of the periodic box.".into(),
                    ));
                }
                if full > 0.0 && x < 0.0 {
                    return Err(Error::Value(
                        "Negative input data are outside of the periodic box.".into(),
                    ));
                }
            }
        }
        let mut tree = KdTree {
            data,
            n: rows,
            m: cols,
            leafsize: options.leafsize,
            indices: (0..rows).collect(),
            mins: vec![0.0; cols],
            maxes: vec![0.0; cols],
            nodes: Vec::new(),
            boxsize: options.boxsize.clone(),
        };
        let (maxes, mins) = tree.bounds(0, rows);
        (tree.maxes, tree.mins) = (maxes.clone(), mins.clone());
        tree.build(
            0,
            rows,
            maxes,
            mins,
            options.balanced_tree,
            options.compact_nodes,
        );
        Ok(tree)
    }

    /// The maxima and minima of the points `indices[start..end]`, zeros if there are none.
    fn bounds(&self, start: usize, end: usize) -> (Vec<f64>, Vec<f64>) {
        let Some(&first) = self.indices[start..end].first() else {
            return (vec![0.0; self.m], vec![0.0; self.m]);
        };
        let mut maxes = self.point(first).to_vec();
        let mut mins = maxes.clone();
        for &i in &self.indices[start + 1..end] {
            for (k, &x) in self.point(i).iter().enumerate() {
                maxes[k] = maxes[k].max(x);
                mins[k] = mins[k].min(x);
            }
        }
        (maxes, mins)
    }

    /// Adds the node of `indices[start..end]` and those under it, and gives its position.
    fn build(
        &mut self,
        start: usize,
        end: usize,
        mut maxes: Vec<f64>,
        mut mins: Vec<f64>,
        median: bool,
        compact: bool,
    ) -> usize {
        let at = self.nodes.len();
        self.nodes.push(Node {
            split_dim: None,
            split: 0.0,
            start,
            end,
            lesser: 0,
            greater: 0,
        });
        if end - start <= self.leafsize {
            return at;
        }
        if compact {
            (maxes, mins) = self.bounds(start, end);
        }
        // The axis along which the points are spread the most.
        let (mut d, mut size) = (0, 0.0);
        for k in 0..self.m {
            if maxes[k] - mins[k] > size {
                (d, size) = (k, maxes[k] - mins[k]);
            }
        }
        if self.m == 0 || maxes[d] == mins[d] {
            return at; // all points are the same
        }

        let (data, m) = (&self.data, self.m);
        let x = |i: usize| data[i * m + d];
        let cmp = |a: &usize, b: &usize| x(*a).partial_cmp(&x(*b)).expect("finite data");
        let points = &mut self.indices[start..end];
        let (mut split, mut p) = if median {
            let mid = points.len() / 2;
            points.select_nth_unstable_by(mid, cmp);
            let split = x(points[mid]);
            (split, partition(&mut points[..mid], |i| x(i) < split))
        } else {
            let split = (maxes[d] + mins[d]) / 2.0;
            (split, partition(points, |i| x(i) < split))
        };
        // Slide the split if one side is empty.
        if p == 0 {
            let lowest = points.iter().copied().min_by(cmp).expect("points");
            split = x(lowest).next_up();
            p = partition(points, |i| x(i) < split);
        } else if p == points.len() {
            let highest = points.iter().copied().max_by(cmp).expect("points");
            split = x(highest);
            p = partition(points, |i| x(i) < split);
        }
        if p == 0 || p == points.len() {
            // All points are equal along this axis: its bounds were not theirs. Try again.
            let fixed = x(points[0]);
            self.nodes.pop();
            (maxes[d], mins[d]) = (fixed, fixed);
            return self.build(start, end, maxes, mins, median, compact);
        }
        let p = start + p;

        let (lesser, greater) = if compact {
            // The children find their own bounds.
            let lesser = self.build(start, p, Vec::new(), Vec::new(), median, compact);
            let greater = self.build(p, end, Vec::new(), Vec::new(), median, compact);
            (lesser, greater)
        } else {
            let mut below = maxes.clone();
            below[d] = split;
            let mut above = mins.clone();
            above[d] = split;
            let lesser = self.build(start, p, below, mins, median, compact);
            let greater = self.build(p, end, maxes, above, median, compact);
            (lesser, greater)
        };
        let node = &mut self.nodes[at];
        node.split_dim = Some(d);
        node.split = split;
        node.lesser = lesser;
        node.greater = greater;
        at
    }

    /// The number of points.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The dimension of the points.
    pub fn m(&self) -> usize {
        self.m
    }

    pub fn leafsize(&self) -> usize {
        self.leafsize
    }

    /// The positions of the points in the data, in the order of the leaves.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// The smallest value of every axis.
    pub fn mins(&self) -> &[f64] {
        &self.mins
    }

    /// The largest value of every axis.
    pub fn maxes(&self) -> &[f64] {
        &self.maxes
    }

    /// The nodes, of which the first is the root.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub(super) fn point(&self, i: usize) -> &[f64] {
        &self.data[i * self.m..][..self.m]
    }

    pub(super) fn rect(&self) -> Rect {
        Rect {
            mins: self.mins.clone(),
            maxes: self.maxes.clone(),
        }
    }

    fn size(&self, k: usize) -> f64 {
        self.boxsize.as_ref().map_or(0.0, |b| b[k])
    }

    /// The query point moved into the periodic box.
    fn wrap(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(k, &x)| wrap_position(x, self.size(k)))
            .collect()
    }

    /// The distance of two points along the axis `k`.
    #[inline]
    fn point_1d<const B: bool>(&self, x: &[f64], y: &[f64], k: usize) -> f64 {
        let d = x[k] - y[k];
        if !B {
            return d.abs();
        }
        let full = self.size(k);
        let half = 0.5 * full;
        if d < -half {
            (full + d).abs()
        } else if d > half {
            (d - full).abs()
        } else {
            d.abs()
        }
    }

    /// The nearest distance along the axis `k` of a coordinate to the interval of a node.
    #[inline]
    fn side<const B: bool>(&self, x: f64, min: f64, max: f64, k: usize) -> f64 {
        let full = self.size(k);
        if !B || full <= 0.0 {
            return (x - max).max(min - x).max(0.0);
        }
        let (tmax, tmin) = (x - max, x - min);
        if tmax < 0.0 && tmin > 0.0 {
            return 0.0;
        }
        let (a, b) = (tmin.abs(), tmax.abs());
        let (near, far) = (a.min(b), a.max(b));
        if far < 0.5 * full {
            near
        } else if near > 0.5 * full {
            full - far
        } else {
            near.min(full - far)
        }
    }

    /// The distance of two points, raised. Larger than `bound`, it may be any number above it.
    #[inline]
    pub(super) fn distance<const P: u8, const B: bool>(
        &self,
        x: &[f64],
        y: &[f64],
        p: f64,
        bound: f64,
    ) -> f64 {
        if P == 2 && !B {
            // In four sums, which the compiler vectorizes and which round as SciPy's do.
            let ((a, x), (b, y)) = (x.as_chunks::<4>(), y.as_chunks::<4>());
            let mut sums = [0.0; 4];
            for (u, v) in a.iter().zip(b) {
                for k in 0..4 {
                    sums[k] += (u[k] - v[k]) * (u[k] - v[k]);
                }
            }
            let s = sums[0] + sums[1] + sums[2] + sums[3];
            return x.iter().zip(y).fold(s, |s, (u, v)| s + (u - v) * (u - v));
        }
        let mut r = 0.0;
        for k in 0..self.m {
            r = combine::<P>(r, term::<P>(self.point_1d::<B>(x, y, k), p));
            if r > bound {
                return r;
            }
        }
        r
    }

    /// The nearest and farthest distance of two hyperrectangles along the axis `k`.
    #[inline]
    fn interval<const B: bool>(&self, a: &Rect, b: &Rect, k: usize) -> (f64, f64) {
        let (min, max) = (a.mins[k] - b.maxes[k], a.maxes[k] - b.mins[k]);
        if B {
            periodic_interval(min, max, self.size(k))
        } else {
            (
                min.max(b.mins[k] - a.maxes[k]).max(0.0),
                max.max(b.maxes[k] - a.mins[k]),
            )
        }
    }

    /// The nearest and farthest distance of two hyperrectangles, raised.
    pub(super) fn rects<const P: u8, const B: bool>(
        &self,
        a: &Rect,
        b: &Rect,
        p: f64,
    ) -> (f64, f64) {
        (0..self.m).fold((0.0, 0.0), |(min, max), k| {
            let (lo, hi) = self.interval::<B>(a, b, k);
            (
                combine::<P>(min, term::<P>(lo, p)),
                combine::<P>(max, term::<P>(hi, p)),
            )
        })
    }

    /// The part of the axis `k` in [`Self::rects`]; for an infinite `p`, all of it.
    pub(super) fn part<const P: u8, const B: bool>(
        &self,
        a: &Rect,
        b: &Rect,
        k: usize,
        p: f64,
    ) -> (f64, f64) {
        if P == 3 {
            return self.rects::<P, B>(a, b, p);
        }
        let (lo, hi) = self.interval::<B>(a, b, k);
        (term::<P>(lo, p), term::<P>(hi, p))
    }

    /// The points of the array of shape `(..., m)`, and the leading axes.
    fn points(&self, x: &Array) -> Result<(Vec<f64>, Vec<usize>)> {
        let Some((&last, lead)) = x.shape().split_last().filter(|(l, _)| **l == self.m) else {
            let shape: Vec<String> = x.shape().iter().map(ToString::to_string).collect();
            let comma = if shape.len() == 1 { "," } else { "" };
            return Err(Error::Value(format!(
                "x must consist of vectors of length {} but has shape ({}{comma})",
                self.m,
                shape.join(", ")
            )));
        };
        debug_assert_eq!(last, self.m);
        let data = real(x)?;
        if !data.iter().all(|x| x.is_finite()) {
            return Err(Error::Value(
                "'x' must be finite, check for nan or inf values".into(),
            ));
        }
        Ok((data, lead.to_vec()))
    }

    /// The nearest neighbors of every point of `x`, of shape `(..., m)`: the distances and the
    /// positions in the data of the `k`-th nearest ones, counted from 1, both of shape
    /// `(..., k.len())`. Only neighbors nearer than `bound` count; a missing one has an infinite
    /// distance and the position `n`.
    pub fn query(
        &self,
        x: &Array,
        k: &[usize],
        bound: f64,
        search: Search,
    ) -> Result<(Array, Array)> {
        let (x, mut shape) = self.points(x)?;
        if search.p.is_nan() || search.p < 1.0 {
            return Err(Error::Value(
                "Only p-norms with 1<=p<=infinity permitted".into(),
            ));
        }
        if k.is_empty() || k.contains(&0) {
            return Err(Error::Value("k must be at least 1".into()));
        }
        let queries: usize = shape.iter().product();
        let len = queries.checked_mul(k.len()).ok_or(Error::Overflow)?;
        let mut dd = vec![f64::INFINITY; len];
        let mut ii = vec![self.n as i64; len];
        let rows: Vec<_> = dd.chunks_mut(k.len()).zip(ii.chunks_mut(k.len())).collect();
        // A search visits some leaves: more work than one operation per point.
        let work = queries.saturating_mul(512);
        dispatch!(self, search, P, B => super::for_each(rows, work, |i, (dd, ii)| {
            let x = &x[i * self.m..][..self.m];
            let x = if B { self.wrap(x) } else { x.to_vec() };
            self.nearest::<P, B>(&x, k, bound, search, dd, ii);
        }));
        shape.push(k.len());
        Ok((Array::from_vec(dd, &shape)?, Array::from_vec(ii, &shape)?))
    }

    /// The neighbors of one point.
    fn nearest<const P: u8, const B: bool>(
        &self,
        x: &[f64],
        k: &[usize],
        bound: f64,
        search: Search,
        dd: &mut [f64],
        ii: &mut [i64],
    ) {
        let (p, m) = (search.p, self.m);
        let kmax = k.iter().copied().max().expect("not empty");
        let factor = search.factor();
        let mut bound = search.raise(bound);
        let width = if B { 3 * m } else { m };

        // Nodes to visit, and the neighbors found so far with the farthest on top.
        let mut queue = Heap(Vec::with_capacity(12));
        let mut found = Heap(Vec::with_capacity(kmax.min(self.n)));
        let mut arena = vec![0.0; width];
        if B {
            arena[m..2 * m].copy_from_slice(&self.maxes);
            arena[2 * m..].copy_from_slice(&self.mins);
        }
        let mut here = Visit {
            node: 0,
            min: 0.0,
            at: 0,
        };
        for k in 0..m {
            let d = term::<P>(self.side::<B>(x[k], self.mins[k], self.maxes[k], k), p);
            here.min = combine::<P>(here.min, d);
            arena[k] = d;
        }

        // The distance of a node whose distance along the axis `d` grows to `side`.
        let update = |arena: &mut [f64], v: &mut Visit, d: usize, side: f64| {
            v.min = if P == 3 {
                v.min.max(side)
            } else {
                v.min + (side - arena[v.at + d])
            };
            arena[v.at + d] = side;
        };

        loop {
            let node = self.nodes[here.node];
            let Some(d) = node.split_dim else {
                for &i in &self.indices[node.start..node.end] {
                    let dist = self.distance::<P, B>(self.point(i), x, p, bound);
                    if dist < bound {
                        if found.0.len() == kmax {
                            found.pop();
                        }
                        found.push(-dist, i);
                        if found.0.len() == kmax {
                            bound = -found.0[0].0;
                        }
                    }
                }
                match queue.pop() {
                    Some((_, next)) => here = next,
                    None => break,
                }
                continue;
            };
            // The nearest node is too far: so are all.
            if here.min > bound * factor {
                break;
            }
            let split = node.split;
            let mut far = Visit {
                at: arena.len(),
                ..here
            };
            arena.extend_from_within(here.at..here.at + width);
            if B {
                // Either child may be the nearer one.
                arena[here.at + m + d] = split;
                here.node = node.lesser;
                let (min, max) = (arena[here.at + 2 * m + d], split);
                let side = term::<P>(self.side::<B>(x[d], min, max, d), p);
                update(&mut arena, &mut here, d, side);
                arena[far.at + 2 * m + d] = split;
                far.node = node.greater;
                let (min, max) = (split, arena[far.at + m + d]);
                let side = term::<P>(self.side::<B>(x[d], min, max, d), p);
                update(&mut arena, &mut far, d, side);
            } else {
                let side = if x[d] < split {
                    (here.node, far.node) = (node.lesser, node.greater);
                    split - x[d]
                } else {
                    (here.node, far.node) = (node.greater, node.lesser);
                    x[d] - split
                };
                update(&mut arena, &mut far, d, term::<P>(side, p));
            }
            if here.min > far.min {
                std::mem::swap(&mut here, &mut far);
            }
            if far.min <= bound * factor {
                queue.push(far.min, far);
            }
        }

        let mut sorted = vec![(0.0, 0); found.0.len()];
        for slot in sorted.iter_mut().rev() {
            *slot = found.pop().expect("one per slot");
        }
        for (out, &k) in k.iter().enumerate() {
            if let Some(&(d, i)) = sorted.get(k - 1) {
                ii[out] = i as i64;
                dd[out] = match P {
                    2 => (-d).sqrt(),
                    1 | 3 => -d,
                    _ => (-d).powf(1.0 / p),
                };
            }
        }
    }

    /// The positions of the points within distance `r` of every point of `x`, of shape `(..., m)`,
    /// in the order of the leading axes. `r` is broadcast to those axes. `sort` sorts them.
    pub fn query_ball_point(
        &self,
        x: &Array,
        r: &Array,
        search: Search,
        sort: bool,
    ) -> Result<Vec<Vec<usize>>> {
        let mut found: Vec<Vec<usize>> = self.balls(x, r, search)?;
        if sort {
            found.iter_mut().for_each(|f| f.sort_unstable());
        }
        Ok(found)
    }

    /// [`Self::query_ball_point`] with the numbers of points only.
    pub fn count_ball_point(&self, x: &Array, r: &Array, search: Search) -> Result<Vec<usize>> {
        self.balls(x, r, search)
    }

    fn balls<S: Sink + Default + Send + Clone>(
        &self,
        x: &Array,
        r: &Array,
        search: Search,
    ) -> Result<Vec<S>> {
        let (x, shape) = self.points(x)?;
        let queries: usize = shape.iter().product();
        let r = real(&r.broadcast_to(&shape)?)?;
        let mut found = vec![S::default(); queries];
        let slots: Vec<_> = found.iter_mut().map(|s| (s, Ok(()))).collect();
        let mut slots = slots;
        let work = queries.saturating_mul(512);
        dispatch!(self, search, P, B => super::for_each(slots.iter_mut().collect(), work, |i, slot| {
            let x = &x[i * self.m..][..self.m];
            let x = if B { self.wrap(x) } else { x.to_vec() };
            slot.1 = self.ball::<P, B, S>(x, r[i], search, slot.0);
        }));
        for (_, result) in slots {
            result?;
        }
        Ok(found)
    }

    fn ball<const P: u8, const B: bool, S: Sink>(
        &self,
        x: Vec<f64>,
        r: f64,
        search: Search,
        found: &mut S,
    ) -> Result<()> {
        let point = Rect {
            mins: x.clone(),
            maxes: x,
        };
        let mut tracker = super::pairs::Tracker::<P, B>::new(self, point, self.rect(), search, r)?;
        self.ball_node(0, &mut tracker, found);
        Ok(())
    }

    fn ball_node<const P: u8, const B: bool, S: Sink>(
        &self,
        at: usize,
        t: &mut super::pairs::Tracker<P, B>,
        found: &mut S,
    ) {
        if t.min > t.bound * t.factor {
            return;
        }
        let node = self.nodes[at];
        if t.max < t.bound / t.factor {
            // The whole node is inside.
            for &i in &self.indices[node.start..node.end] {
                found.add(i);
            }
        } else if node.split_dim.is_none() {
            for &i in &self.indices[node.start..node.end] {
                if self.distance::<P, B>(self.point(i), &t.first.mins, t.p, t.bound) <= t.bound {
                    found.add(i);
                }
            }
        } else {
            t.push_lesser(1, &node);
            self.ball_node(node.lesser, t, found);
            t.pop();
            t.push_greater(1, &node);
            self.ball_node(node.greater, t, found);
            t.pop();
        }
    }
}
