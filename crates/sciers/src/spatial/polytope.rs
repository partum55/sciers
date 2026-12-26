//! The boundary of a convex hull as simplices, and how points are added to it.
//!
//! This is the algorithm of C. B. Barber, D. P. Dobkin and H. Huhdanpaa, "The Quickhull Algorithm for Convex Hulls", ACM
//! Transactions on Mathematical Software 22 (1996): a new point replaces the facets that it sees by a cone from it to
//! their horizon. Where the paper merges facets to cope with rounding, the signs here are exact: they come from doubles
//! with a bound for the error, and from [`super::exact`] where the bound does not decide.
//!
//! A Delaunay triangulation in `d` dimensions is the lower hull of the points lifted to the paraboloid `z = |x|^2` in `d + 1`
//! dimensions. The squares are exact too, and a vertex at infinity in the direction of `z`, [`INFINITE`], takes the place
//! of the upper hull: its facets stand on the facets of the convex hull of the points.
//!
//! Points on the plane of a facet are decided as if points were moved by infinitely small distances, so every facet is a
//! proper simplex. For hulls each new point moves inwards, and does not see a facet that it is on the plane of. Points on
//! the paraboloid, where every one is a vertex, move down, each by much more than those of a lower index: a triangulation
//! does not depend on the order in which points are added. The point at infinity moves outwards more than any other, so
//! that no facet but its own is vertical.

use numers::{Error, Result};

use super::exact::{Rows, normal, sign};

/// The vertex at infinity of lifted points.
pub(super) const INFINITE: u32 = u32::MAX;
const NONE: u32 = u32::MAX;
/// The mark of facets that are gone.
const DEAD: u32 = u32::MAX;

/// The most vertices of a facet.
pub(super) const MAX_WIDTH: usize = 16;

/// Half the distance from 1 to the next double.
const UNIT: f64 = f64::EPSILON / 2.0;
/// More than the products of numbers below 1 can lose by underflow.
const TINY: f64 = 1e-290;

/// The coordinates of a point as given, and scaled by the powers of two of a [`Polytope`].
#[derive(Clone, Copy)]
pub(super) struct Query {
    raw: [f64; MAX_WIDTH],
    x: [f64; MAX_WIDTH],
    /// The index of the point, 0 if it is not one of the hull.
    index: u32,
}

/// Where a point is in a triangulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    /// In this simplex, or on its boundary.
    Inside(usize),
    /// Beyond the ridge of this infinite facet.
    Outside(usize),
}

#[derive(Clone)]
pub(super) struct Polytope {
    /// The dimension of the points.
    pub dim: usize,
    /// The number of vertices of a facet: `dim`, or one more for lifted points.
    pub width: usize,
    /// The sign of the paraboloid, 0 for no lifting.
    pub lift: f64,
    /// The points as given.
    pub raw: Vec<f64>,
    /// The points times `2^-exponents`, which are at most 1.
    pub x: Vec<f64>,
    pub exponents: Vec<i32>,
    /// The vertices of facets, ordered so that [`Polytope::value`] is positive outside.
    pub verts: Vec<u32>,
    /// The facet opposite each vertex.
    pub neigh: Vec<u32>,
    /// The normal of each facet, and what bounds the error of each component.
    plane: Vec<f64>,
    mark: Vec<u32>,
    stamp: u32,
    free: Vec<u32>,
    /// The factor of the bound of the error.
    slack: f64,
    // Of the last insertion.
    seen: Vec<u32>,
    made: Vec<u32>,
    horizon: Vec<(u32, u32)>,
    /// The facet from which the search for the next point starts.
    last: usize,
}

/// `x * 2^e`.
pub(super) fn ldexp(x: f64, e: i32) -> f64 {
    let e = e.clamp(-2200, 2200);
    let third = e / 3;
    x * 2_f64.powi(third) * 2_f64.powi(third) * 2_f64.powi(e - 2 * third)
}

/// `e` such that `x` is in `[2^(e-1), 2^e)`, 0 for 0.
fn exponent(x: f64) -> i32 {
    if x == 0.0 {
        return 0;
    }
    let normal = |x: f64| (x.to_bits() >> 52 & 0x7ff) as i32 - 1022;
    if x < f64::MIN_POSITIVE {
        normal(x * 2_f64.powi(100)) - 100
    } else {
        normal(x)
    }
}

/// The largest exponent of each coordinate.
fn exponents(raw: &[f64], dim: usize) -> Vec<i32> {
    let mut largest = vec![0.0_f64; dim];
    for p in raw.chunks_exact(dim) {
        for (l, x) in largest.iter_mut().zip(p) {
            *l = l.max(x.abs());
        }
    }
    largest.into_iter().map(exponent).collect()
}

fn scaled(raw: &[f64], exponents: &[i32]) -> Vec<f64> {
    let by: Vec<f64> = exponents.iter().map(|&e| ldexp(1.0, -e)).collect();
    if by.iter().all(|b| b.is_normal()) {
        return raw
            .chunks_exact(by.len())
            .flat_map(|p| p.iter().zip(&by).map(|(x, b)| x * b))
            .collect();
    }
    raw.chunks_exact(by.len())
        .flat_map(|p| p.iter().zip(exponents).map(|(&x, &e)| ldexp(x, -e)))
        .collect()
}

/// `dim + 1` of the `points` that are far from being in one hyperplane. An error if there are none.
fn first_simplex(raw: &[f64], dim: usize, points: &[u32]) -> Result<Vec<u32>> {
    let too_few = |n| {
        Error::Runtime(format!(
            "not enough points ({n}) to construct an initial simplex (need {})",
            dim + 1
        ))
    };
    if points.len() <= dim {
        return Err(too_few(points.len()));
    }
    let mut largest = vec![0.0_f64; dim];
    let at = |i: u32| &raw[i as usize * dim..(i as usize + 1) * dim];
    for &i in points {
        for (l, x) in largest.iter_mut().zip(at(i)) {
            *l = l.max(x.abs());
        }
    }
    let shifts: Vec<i32> = largest.into_iter().map(exponent).collect();
    let y = |i: u32| -> Vec<f64> {
        at(i)
            .iter()
            .zip(&shifts)
            .map(|(&x, &e)| ldexp(x, -e))
            .collect()
    };
    let y: Vec<f64> = points.iter().flat_map(|&i| y(i)).collect();
    let row = |i: usize| &y[i * dim..(i + 1) * dim];
    let first = (0..points.len()).min_by(|&i, &j| {
        row(i)
            .partial_cmp(row(j))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut chosen = vec![first.unwrap_or(0)];
    let origin = row(chosen[0]).to_vec();
    let mut axes: Vec<Vec<f64>> = Vec::new();
    let mut rest = vec![0.0; dim];
    let tolerance = 16.0 * dim as f64 * UNIT;
    for _ in 0..dim {
        let mut best = (0.0, 0, Vec::new());
        for i in 0..points.len() {
            for ((r, a), b) in rest.iter_mut().zip(row(i)).zip(&origin) {
                *r = a - b;
            }
            for axis in &axes {
                let along: f64 = rest.iter().zip(axis).map(|(r, a)| r * a).sum();
                rest.iter_mut().zip(axis).for_each(|(r, a)| *r -= along * a);
            }
            let distance = rest.iter().map(|r| r * r).sum::<f64>();
            if distance > best.0 {
                best = (distance, i, rest.clone());
            }
        }
        let (length, i, mut axis) = (best.0.sqrt(), best.1, best.2);
        if length.is_nan() || length <= tolerance {
            return Err(Error::Runtime(
                "the initial simplex is flat: the points are in a hyperplane, up to rounding"
                    .into(),
            ));
        }
        axis.iter_mut().for_each(|a| *a /= length);
        axes.push(axis);
        chosen.push(i);
    }
    Ok(chosen.into_iter().map(|i| points[i]).collect())
}

impl Polytope {
    /// The hull of `first`, `dim + 1` points that are not in one hyperplane.
    fn new(raw: Vec<f64>, dim: usize, lift: f64, first: &[u32]) -> Self {
        let width = dim + usize::from(lift != 0.0);
        let w = width as f64;
        let mut hull = Polytope {
            dim,
            width,
            lift,
            raw,
            x: Vec::new(),
            exponents: Vec::new(),
            verts: Vec::new(),
            neigh: Vec::new(),
            plane: Vec::new(),
            mark: Vec::new(),
            stamp: 0,
            free: Vec::new(),
            // Each of `width` levels of an expansion adds an error for the product, for each addition and for
            // the element, which has that of a difference or of a sum of squares; twice that, to be safe.
            slack: (w * w + 7.0 * w + 8.0) * UNIT,
            seen: Vec::new(),
            made: Vec::new(),
            horizon: Vec::new(),
            last: 0,
        };
        hull.scale();
        let mut all = first.to_vec();
        if lift != 0.0 {
            all.push(INFINITE);
        }
        for left_out in 0..=width {
            let others = |i: &usize| *i != left_out;
            hull.verts
                .extend((0..=width).filter(others).map(|i| all[i]));
            hull.neigh
                .extend((0..=width).filter(others).map(|i| i as u32));
            hull.mark.push(0);
        }
        hull.plane = vec![0.0; 2 * width * (width + 1)];
        // The vertex left out is inside. Going round, that changes the sign of the determinant each time.
        let outside = hull.exact(&hull.verts[..width], &hull.query(all[0]));
        for f in 0..=width {
            if (outside > 0) == (f % 2 == 0) {
                hull.verts.swap(f * width, f * width + 1);
                hull.neigh.swap(f * width, f * width + 1);
            }
            hull.set_plane(f);
        }
        hull
    }

    /// The convex hull of the `points`.
    pub fn hull(raw: Vec<f64>, dim: usize, points: &[u32]) -> Result<Self> {
        let first = first_simplex(&raw, dim, points)?;
        let mut hull = Self::new(raw, dim, 0.0, &first);
        hull.grow(points);
        Ok(hull)
    }

    /// The Delaunay triangulation of all the points, the furthest-site one for a negative `lift`. Gives the points that are
    /// not vertices because they are equal to one, with that one.
    pub fn delaunay(raw: Vec<f64>, dim: usize, lift: f64) -> Result<(Self, Vec<(u32, u32)>)> {
        let points: Vec<u32> = (0..(raw.len() / dim) as u32).collect();
        let first = first_simplex(&raw, dim, &points)?;
        let mut hull = Self::new(raw, dim, lift, &first);
        let rest: Vec<u32> = points.into_iter().filter(|p| !first.contains(p)).collect();
        let equal = hull.insert_all(rest);
        Ok((hull, equal))
    }

    /// Chooses the powers of two that scale the points to at most 1: one for all axes if they are lifted.
    fn scale(&mut self) {
        self.exponents = exponents(&self.raw, self.dim);
        if self.lift != 0.0 {
            // An axis of zeros has the exponent 0, which is of no interest.
            let largest = self.raw.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
            self.exponents.fill(exponent(largest));
        }
        self.x = scaled(&self.raw, &self.exponents);
    }

    /// Appends points, that are not on the hull yet.
    pub fn append(&mut self, raw: &[f64]) {
        self.raw.extend_from_slice(raw);
        let before = self.exponents.clone();
        self.scale();
        if self.exponents != before {
            (0..self.mark.len())
                .filter(|&f| self.mark[f] != DEAD)
                .collect::<Vec<_>>()
                .into_iter()
                .for_each(|f| self.set_plane(f));
        }
    }

    pub fn len(&self) -> usize {
        self.raw.len() / self.dim
    }

    pub fn facets(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.mark.len()).filter(|&f| self.mark[f] != DEAD)
    }

    pub fn vertices(&self, f: usize) -> &[u32] {
        &self.verts[f * self.width..(f + 1) * self.width]
    }

    pub fn neighbors(&self, f: usize) -> &[u32] {
        &self.neigh[f * self.width..(f + 1) * self.width]
    }

    pub fn is_infinite(&self, f: usize) -> bool {
        self.vertices(f).contains(&INFINITE)
    }

    /// The position of `v` in the vertices of `f`.
    pub fn slot(&self, f: usize, v: u32) -> usize {
        self.vertices(f).iter().position(|&u| u == v).unwrap_or(0)
    }

    /// The vertex of the facet `g` that is not one of its neighbor `f`.
    pub fn apex(&self, g: usize, f: usize) -> u32 {
        let slot = self
            .neighbors(g)
            .iter()
            .position(|&n| n as usize == f)
            .unwrap_or(0);
        self.vertices(g)[slot]
    }

    /// The facets around a face of the vertices `fixed`, two less than a facet has, in order.
    pub fn around(&self, first: usize, fixed: &[u32]) -> Vec<usize> {
        let mut others = self
            .vertices(first)
            .iter()
            .copied()
            .filter(|v| !fixed.contains(v));
        let (mut out, mut stays) = (others.next().unwrap_or(0), others.next().unwrap_or(0));
        let (mut f, mut facets) = (first, vec![first]);
        loop {
            let g = self.neighbors(f)[self.slot(f, out)] as usize;
            if g == first || facets.len() > self.mark.len() {
                return facets;
            }
            (out, stays) = (stays, self.apex(g, f));
            facets.push(g);
            f = g;
        }
    }

    fn scaled(&self, p: u32) -> &[f64] {
        &self.x[p as usize * self.dim..(p as usize + 1) * self.dim]
    }

    pub fn point(&self, p: u32) -> &[f64] {
        &self.raw[p as usize * self.dim..(p as usize + 1) * self.dim]
    }

    pub fn query(&self, p: u32) -> Query {
        let mut q = Query {
            raw: [0.0; MAX_WIDTH],
            x: [0.0; MAX_WIDTH],
            index: p,
        };
        q.raw[..self.dim].copy_from_slice(self.point(p));
        q.x[..self.dim].copy_from_slice(self.scaled(p));
        q
    }

    /// A point that need not be one of the hull.
    pub fn outer_query(&self, point: &[f64]) -> Query {
        let mut q = Query {
            raw: [0.0; MAX_WIDTH],
            x: [0.0; MAX_WIDTH],
            index: 0,
        };
        q.raw[..self.dim].copy_from_slice(point);
        for ((x, &p), &e) in q.x.iter_mut().zip(point).zip(&self.exponents) {
            *x = ldexp(p, -e);
        }
        q
    }

    /// The exact side of `p` for a facet of these vertices: 1 if it sees it.
    fn exact(&self, verts: &[u32], p: &Query) -> i32 {
        let b = usize::from(verts[0] == INFINITE);
        let mut rows: Vec<Option<&[f64]>> = Vec::with_capacity(verts.len());
        rows.extend(
            verts
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != b)
                .map(|(_, &v)| (v != INFINITE).then(|| self.point(v))),
        );
        rows.push(Some(&p.raw[..self.dim]));
        let s = sign(&Rows {
            base: self.point(verts[b]),
            rows: &rows,
            lift: self.lift,
        });
        if b == 1 { s } else { -s }
    }

    /// Computes the normal of a facet: the minors of its edges from its first finite vertex.
    fn set_plane(&mut self, f: usize) {
        let w = self.width;
        // By sets of columns, a minor of the first rows and the same with absolute values.
        let mut few = [[1.0; 2]; 128];
        let mut many = Vec::new();
        let minors: &mut [[f64; 2]] = if w <= 7 {
            &mut few[..1 << w]
        } else {
            many.resize(1 << w, [1.0; 2]);
            &mut many
        };
        let verts = &self.verts[f * w..(f + 1) * w];
        let b = usize::from(verts[0] == INFINITE);
        let base = self.scaled(verts[b]);
        let mut a = [[0.0; MAX_WIDTH]; MAX_WIDTH];
        for (row, &v) in a.iter_mut().zip(
            verts
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != b)
                .map(|(_, v)| v),
        ) {
            if v == INFINITE {
                row[self.dim] = 1.0;
                continue;
            }
            let mut norm = 0.0;
            for ((r, x), y) in row.iter_mut().zip(self.scaled(v)).zip(base) {
                *r = x - y;
                norm += *r * *r;
            }
            if self.lift != 0.0 {
                row[self.dim] = self.lift * norm;
            }
        }
        // Known lengths make the loop much faster.
        if let Ok(minors) = <&mut [_; 8]>::try_from(&mut *minors) {
            expand(&a, minors);
        } else if let Ok(minors) = <&mut [_; 16]>::try_from(&mut *minors) {
            expand(&a, minors);
        } else if let Ok(minors) = <&mut [_; 32]>::try_from(&mut *minors) {
            expand(&a, minors);
        } else if let Ok(minors) = <&mut [_; 64]>::try_from(&mut *minors) {
            expand(&a, minors);
        } else if let Ok(minors) = <&mut [_; 128]>::try_from(&mut *minors) {
            expand(&a, minors);
        } else {
            expand(&a, minors);
        }
        let mut plus = if (w + b) % 2 == 0 { 1.0 } else { -1.0 };
        let (n, bounds) = self.plane[2 * f * w..2 * (f + 1) * w].split_at_mut(w);
        for j in 0..w {
            let [minor, size] = minors[(minors.len() - 1) ^ 1 << j];
            (n[j], bounds[j]) = (plus * minor, size);
            plus = -plus;
        }
    }

    /// How far `p` is outside of a facet, in some unit, and the bound of the error in units of `slack`.
    #[inline]
    pub fn value(&self, f: usize, p: &Query) -> (f64, f64) {
        let w = self.width;
        let first = self.verts[f * w];
        let base = self.scaled(if first == INFINITE {
            self.verts[f * w + 1]
        } else {
            first
        });
        let (n, bounds) = self.plane[2 * f * w..2 * (f + 1) * w].split_at(w);
        let (mut sum, mut size, mut norm) = (0.0, 0.0, 0.0);
        for j in 0..self.dim {
            let d = p.x[j] - base[j];
            sum += n[j] * d;
            size += bounds[j] * d.abs();
            norm += d * d;
        }
        if self.lift != 0.0 {
            sum += n[w - 1] * self.lift * norm;
            size += bounds[w - 1] * norm;
        }
        (sum, size)
    }

    /// The exact sign of [`Polytope::value`].
    fn side(&self, f: usize, p: &Query) -> i32 {
        let (value, size) = self.value(f, p);
        let bound = self.slack * size + TINY;
        if value > bound {
            1
        } else if value < -bound {
            -1
        } else {
            self.exact(self.vertices(f), p)
        }
    }

    /// Whether a new point `p` sees a facet; see the head of the module for points on its plane.
    pub fn sees(&self, p: &Query, f: usize) -> bool {
        match self.side(f, p) {
            0 if self.lift == 0.0 => false,
            // A point on the wall under a ridge is in the circumsphere of the ridge or not, as the simplex tells.
            0 => match self.vertices(f).iter().position(|&v| v == INFINITE) {
                Some(slot) => {
                    let g = self.neighbors(f)[slot] as usize;
                    match self.side(g, p) {
                        0 => self.sees_moved(g, p),
                        side => side > 0,
                    }
                }
                None => self.sees_moved(f, p),
            },
            side => side > 0,
        }
    }

    /// Whether a point on the sphere of the simplex `f` is in it after the points moved down: of those involved, only the
    /// one that moved the most counts.
    fn sees_moved(&self, f: usize, p: &Query) -> bool {
        let mut slots: [usize; MAX_WIDTH] = std::array::from_fn(|k| k);
        let (slots, verts) = (&mut slots[..self.width], self.vertices(f));
        slots.sort_unstable_by_key(|&k| std::cmp::Reverse(verts[k]));
        for &k in slots.iter().take_while(|&&k| verts[k] > p.index) {
            // The plane goes down with its vertex on the side of that, and up beyond.
            match self.beyond(f, k, p) {
                0 => {}
                side => return side < 0,
            }
        }
        true
    }

    fn new_facet(&mut self) -> usize {
        if let Some(f) = self.free.pop() {
            self.mark[f as usize] = 0;
            return f as usize;
        }
        let (f, w) = (self.mark.len(), self.width);
        self.mark.push(0);
        self.verts.resize((f + 1) * w, 0);
        self.neigh.resize((f + 1) * w, NONE);
        self.plane.resize((f + 1) * 2 * w, 0.0);
        f
    }

    /// Adds the point `p`, which sees the facet `start`. `seen` and `made` are then the facets that are gone and new.
    fn insert(&mut self, p: u32, start: usize) {
        let (q, w) = (self.query(p), self.width);
        if self.stamp >= u32::MAX - 4 {
            self.stamp = 0;
            self.mark
                .iter_mut()
                .filter(|m| **m != DEAD)
                .for_each(|m| *m = 0);
        }
        self.stamp += 2;
        let (visible, hidden) = (self.stamp, self.stamp + 1);
        let (mut seen, mut made) = (
            std::mem::take(&mut self.seen),
            std::mem::take(&mut self.made),
        );
        let mut horizon = std::mem::take(&mut self.horizon);
        seen.clear();
        made.clear();
        horizon.clear();
        self.mark[start] = visible;
        seen.push(start as u32);
        let mut next = 0;
        while next < seen.len() {
            let f = seen[next] as usize;
            next += 1;
            for i in 0..w {
                let g = self.neigh[f * w + i] as usize;
                if self.mark[g] == visible {
                    continue;
                }
                if self.mark[g] != hidden && self.sees(&q, g) {
                    self.mark[g] = visible;
                    seen.push(g as u32);
                } else {
                    self.mark[g] = hidden;
                    horizon.push((f as u32, i as u32));
                }
            }
        }
        for &(f, i) in &horizon {
            let (f, i) = (f as usize, i as usize);
            let n = self.new_facet();
            made.push(n as u32);
            self.verts.copy_within(f * w..(f + 1) * w, n * w);
            self.verts[n * w + i] = p;
            self.neigh[n * w..(n + 1) * w].fill(NONE);
            let g = self.neigh[f * w + i] as usize;
            self.neigh[n * w + i] = g as u32;
            let back = self
                .neighbors(g)
                .iter()
                .position(|&h| h as usize == f)
                .unwrap_or(0);
            self.neigh[g * w + back] = n as u32;
            self.neigh[f * w + i] = n as u32;
            self.set_plane(n);
        }
        // Two new facets meet in `p` and a face of the horizon: turn about it, through the facets that are seen.
        for (&(f, i), &n) in horizon.iter().zip(&made) {
            let (f, i, n) = (f as usize, i as usize, n as usize);
            for s in (0..w).filter(|&s| s != i) {
                if self.neigh[n * w + s] != NONE {
                    continue;
                }
                let (mut current, mut out, mut stays) = (f, s, self.verts[f * w + i]);
                loop {
                    let h = self.neigh[current * w + out] as usize;
                    if self.mark[h] != visible {
                        self.neigh[n * w + s] = h as u32;
                        let back = self.slot(h, stays);
                        self.neigh[h * w + back] = n as u32;
                        break;
                    }
                    out = self.slot(h, stays);
                    stays = self.apex(h, current);
                    current = h;
                }
            }
        }
        for &f in &seen {
            self.mark[f as usize] = DEAD;
        }
        self.free.extend_from_slice(&seen);
        (self.seen, self.made, self.horizon) = (seen, made, horizon);
    }

    /// Adds those of the `points` that are outside of the hull, the furthest from a facet first.
    pub fn grow(&mut self, points: &[u32]) {
        // The points outside of each facet as a chain, the furthest first.
        let mut next = vec![NONE; self.len()];
        let mut chains = vec![(NONE, 0.0_f64); self.mark.len()];
        let mut waiting = std::collections::VecDeque::new();
        let mut loose: Vec<u32> = points.to_vec();
        let mut targets: Vec<u32> = self.facets().map(|f| f as u32).collect();
        loop {
            for &p in &loose {
                let q = self.query(p);
                for &f in &targets {
                    let f = f as usize;
                    let (value, size) = self.value(f, &q);
                    let bound = self.slack * size + TINY;
                    if value > bound || (value >= -bound && self.exact(self.vertices(f), &q) > 0) {
                        let (head, far) = &mut chains[f];
                        if *head == NONE || value > *far {
                            next[p as usize] = std::mem::replace(head, p);
                            *far = value;
                        } else {
                            next[p as usize] = std::mem::replace(&mut next[*head as usize], p);
                        }
                        break;
                    }
                }
            }
            waiting.extend(
                targets
                    .iter()
                    .copied()
                    .filter(|&f| chains[f as usize].0 != NONE),
            );
            let Some(f) = waiting.pop_front() else {
                break;
            };
            loose.clear();
            targets.clear();
            let p = chains[f as usize].0;
            if self.mark[f as usize] == DEAD || p == NONE {
                continue;
            }
            self.insert(p, f as usize);
            for &g in &self.seen {
                let mut at = std::mem::replace(&mut chains[g as usize], (NONE, 0.0)).0;
                while at != NONE {
                    if at != p {
                        loose.push(at);
                    }
                    at = next[at as usize];
                }
            }
            chains.resize(self.mark.len(), (NONE, 0.0));
            targets.extend_from_slice(&self.made);
        }
        self.drop_vertices_on_facets();
    }

    /// Facets in one group with those whose plane they share, as `same` tells of two neighbors: the smallest facet of the
    /// group of each.
    pub fn groups(&self, same: impl Fn(usize, usize) -> bool) -> Vec<u32> {
        fn root(group: &mut [u32], mut f: usize) -> usize {
            while group[f] as usize != f {
                group[f] = group[group[f] as usize];
                f = group[f] as usize;
            }
            f
        }
        let mut group: Vec<u32> = (0..self.mark.len() as u32).collect();
        for f in self.facets() {
            for &g in self.neighbors(f) {
                let g = g as usize;
                if f < g && same(f, g) {
                    let (a, b) = (root(&mut group, f), root(&mut group, g));
                    group[a.max(b)] = a.min(b) as u32;
                }
            }
        }
        for f in 0..group.len() {
            group[f] = root(&mut group, f) as u32;
        }
        group
    }

    /// Vertices that later points left inside a face of the hull are no vertices of it: builds the hull again without them.
    fn drop_vertices_on_facets(&mut self) {
        let flat = |f: usize, g: usize| self.side(f, &self.query(self.apex(g, f))) == 0;
        if !self.facets().any(|f| {
            self.neighbors(f)
                .iter()
                .any(|&g| f < g as usize && flat(f, g as usize))
        }) {
            return;
        }
        let group = self.groups(flat);
        let mut faces: Vec<usize> = self.facets().collect();
        faces.sort_unstable_by_key(|&f| (group[f], f));
        let mut inner = std::collections::HashSet::new();
        for face in faces
            .chunk_by(|&f, &g| group[f] == group[g])
            .filter(|face| face.len() > 1)
        {
            let mut verts: Vec<u32> = face
                .iter()
                .flat_map(|&f| self.vertices(f))
                .copied()
                .collect();
            verts.sort_unstable();
            verts.dedup();
            // The face seen along an axis that is not in its plane is a polytope of one dimension less.
            let n = self.raw_normal(face[0]);
            let size = |j: usize| ldexp(n[j].abs(), self.exponents[j]);
            let axis = (0..self.dim).max_by(|&i, &j| size(i).total_cmp(&size(j)));
            let axis = axis.unwrap_or(0);
            let flat: Vec<f64> = verts
                .iter()
                .flat_map(|&v| {
                    self.point(v)
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != axis)
                        .map(|(_, x)| *x)
                })
                .collect();
            let first: Vec<u32> = self
                .vertices(face[0])
                .iter()
                .map(|v| verts.binary_search(v).unwrap_or(0) as u32)
                .collect();
            let extreme = extremes(flat, self.dim - 1, &first);
            inner.extend(
                verts
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !extreme.contains(&(*i as u32)))
                    .map(|(_, &v)| v),
            );
        }
        if inner.is_empty() {
            return;
        }
        let mut verts: Vec<u32> = self
            .facets()
            .flat_map(|f| self.vertices(f))
            .copied()
            .filter(|v| !inner.contains(v))
            .collect();
        verts.sort_unstable();
        verts.dedup();
        // Never flat, unless the whole hull nearly is.
        let Ok(first) = first_simplex(&self.raw, self.dim, &verts) else {
            return;
        };
        *self = Self::new(std::mem::take(&mut self.raw), self.dim, 0.0, &first);
        self.grow(&verts);
    }

    /// The normal of a facet, of the scaled points: its length is `(width - 1)!` times the size of the facet.
    pub fn scaled_normal(&self, f: usize) -> &[f64] {
        &self.plane[2 * f * self.width..(2 * f + 1) * self.width]
    }

    /// The outward normal of a facet in the units of the points, times some positive number: from the doubles if they are
    /// good to 12 digits, else from the exact minors.
    pub fn raw_normal(&self, f: usize) -> Vec<f64> {
        let w = self.width;
        let (n, bounds) = self.plane[2 * f * w..2 * (f + 1) * w].split_at(w);
        let norm = n.iter().map(|x| x * x).sum::<f64>().sqrt();
        let worst = bounds.iter().fold(0.0_f64, |a, &b| a.max(b));
        if self.slack * worst + TINY < 1e-12 * norm {
            let shift = self.exponents.iter().copied().min().unwrap_or(0);
            let unit = |j: usize| {
                if j < self.dim {
                    shift - self.exponents[j]
                } else {
                    -self.exponents[0]
                }
            };
            return n
                .iter()
                .enumerate()
                .map(|(j, x)| ldexp(x / norm, unit(j)))
                .collect();
        }
        let verts = self.vertices(f);
        let b = usize::from(verts[0] == INFINITE);
        let rows: Vec<Option<&[f64]>> = (verts.iter().enumerate())
            .filter(|(i, _)| *i != b)
            .map(|(_, &v)| (v != INFINITE).then(|| self.point(v)))
            .collect();
        let mut n = normal(&Rows {
            base: self.point(verts[b]),
            rows: &rows,
            lift: self.lift,
        });
        n.iter_mut()
            .enumerate()
            .filter(|(j, _)| (w + b + j) % 2 == 1)
            .for_each(|(_, x)| *x = -*x);
        n
    }

    /// The simplex that a point is in, from where the last search ended. Goes to a neighbor whenever the point is beyond
    /// the ridge to it, which ends in a Delaunay triangulation. A point beyond the ridge to an infinite facet by less than
    /// `tolerance`, relative to the height of the simplex, counts as being on it.
    pub fn locate(&self, q: &Query, start: usize, tolerance: f64) -> Place {
        let w = self.width;
        let mut f = start;
        let (mut from, mut turn) = (NONE as usize, 0);
        'walk: for _ in 0..=self.mark.len() {
            turn = (turn + 1) % w;
            for k in 0..w {
                let k = (k + turn) % w;
                let g = self.neigh[f * w + k] as usize;
                if g == from || self.beyond(f, k, q) != -1 {
                    continue;
                }
                if self.is_infinite(g) {
                    if tolerance > 0.0 && self.barycentric(f, k, q) >= -tolerance {
                        continue;
                    }
                    return Place::Outside(g);
                }
                (from, f) = (f, g);
                continue 'walk;
            }
            break;
        }
        Place::Inside(f)
    }

    /// The determinant of the edges from another vertex to `q` and to the other vertices of the simplex `f` but `k`, in the
    /// space that is not lifted: positive on the side of `k`. With the bound of its error.
    fn beyond_value(&self, f: usize, k: usize, q: &Query) -> (f64, f64) {
        let (w, d) = (self.width, self.dim);
        let verts = self.vertices(f);
        let b = usize::from(k == 0);
        let base = self.scaled(verts[b]);
        let mut a = [[0.0; MAX_WIDTH]; MAX_WIDTH];
        let others = verts
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != b && *i != k)
            .map(|(_, &v)| self.scaled(v));
        for (row, v) in a.iter_mut().zip(others.chain([&q.x[..d]])) {
            for ((r, x), y) in row.iter_mut().zip(v).zip(base) {
                *r = x - y;
            }
        }
        let (det, size) = match d {
            2 => {
                let (x, y) = (a[0][0] * a[1][1], a[0][1] * a[1][0]);
                (x - y, x.abs() + y.abs())
            }
            3 => {
                let [r, s, t, ..] = &a;
                let mut sum = (0.0, 0.0);
                for (i, j, l) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
                    let (x, y) = (r[i] * s[j], r[j] * s[i]);
                    sum.0 += t[l] * (x - y);
                    sum.1 += t[l].abs() * (x.abs() + y.abs());
                }
                sum
            }
            _ => {
                let mut minors = vec![(1.0, 1.0); 1 << d];
                for set in 1..minors.len() {
                    let row = &a[set.count_ones() as usize - 1];
                    let (mut sum, mut left, mut plus) = ((0.0, 0.0), set, 1.0);
                    while left != 0 {
                        let column = left.ilog2() as usize;
                        left ^= 1 << column;
                        let (minor, size) = minors[set ^ 1 << column];
                        sum.0 += plus * row[column] * minor;
                        sum.1 += row[column].abs() * size;
                        plus = -plus;
                    }
                    minors[set] = sum;
                }
                minors[minors.len() - 1]
            }
        };
        // Of the facet with infinity in place of `k`, expanded along the row of infinity.
        let row = if k == 0 { 0 } else { k - 1 };
        (if (b + row + w) % 2 == 0 { det } else { -det }, size)
    }

    /// 1 if `q` is on the same side of the ridge opposite the vertex at `k` of the simplex `f`, -1 beyond, 0 on it.
    fn beyond(&self, f: usize, k: usize, q: &Query) -> i32 {
        let (value, size) = self.beyond_value(f, k, q);
        let bound = self.slack * size + TINY;
        if value > bound {
            return 1;
        }
        if value < -bound {
            return -1;
        }
        let mut verts = [0; MAX_WIDTH];
        verts[..self.width].copy_from_slice(self.vertices(f));
        verts[k] = INFINITE;
        self.exact(&verts[..self.width], q)
    }

    /// The barycentric coordinate of `q` for the vertex at `k` of the simplex `f`.
    pub fn barycentric(&self, f: usize, k: usize, q: &Query) -> f64 {
        self.beyond_value(f, k, q).0 / self.beyond_value(f, k, &self.query(self.vertices(f)[k])).0
    }

    /// Adds points to a triangulation, near ones after each other. Gives those equal to a vertex, with that vertex.
    pub fn insert_all(&mut self, mut points: Vec<u32>) -> Vec<(u32, u32)> {
        let mut equal = Vec::new();
        if points.len() > 64 {
            // In rounds of twice as many points each, drawn at random, so that no order of the input is bad.
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            for i in (1..points.len()).rev() {
                points.swap(i, (random(&mut state) % (i as u64 + 1)) as usize);
            }
            let keys = curve_keys(&self.x, self.dim);
            let mut end = points.len();
            while end > 64 {
                let start = end / 4;
                points[start..end].sort_unstable_by_key(|&p| (keys[p as usize], p));
                end = start;
            }
        }
        if !self.mark.get(self.last).is_some_and(|&m| m != DEAD) || self.is_infinite(self.last) {
            let finite = self.facets().find(|&f| !self.is_infinite(f));
            self.last = finite.unwrap_or(0);
        }
        for p in points {
            let q = self.query(p);
            let start = match self.locate(&q, self.last, 0.0) {
                Place::Inside(f) => {
                    self.last = f;
                    if let Some(&v) = self
                        .vertices(f)
                        .iter()
                        .find(|&&v| self.point(v) == self.point(p))
                    {
                        equal.push((p, v));
                        continue;
                    }
                    // No point inside the others has any of them nearest as its furthest site.
                    if self.lift < 0.0 {
                        continue;
                    }
                    f
                }
                Place::Outside(f) => f,
            };
            self.insert(p, start);
            self.last = self
                .made
                .iter()
                .map(|&f| f as usize)
                .find(|&f| !self.is_infinite(f))
                .unwrap_or(0);
        }
        equal
    }

    /// Numbers the facets anew without gaps, the finite ones first, and gives the number of those.
    pub fn compact(&mut self) -> usize {
        let w = self.width;
        let (infinite, mut order): (Vec<usize>, Vec<usize>) =
            self.facets().partition(|&f| self.is_infinite(f));
        let finite = order.len();
        order.extend(infinite);
        let mut new = vec![NONE; self.mark.len()];
        for (i, &f) in order.iter().enumerate() {
            new[f] = i as u32;
        }
        self.plane = order
            .iter()
            .flat_map(|&f| &self.plane[2 * f * w..2 * (f + 1) * w])
            .copied()
            .collect();
        self.verts = order
            .iter()
            .flat_map(|&f| &self.verts[f * w..(f + 1) * w])
            .copied()
            .collect();
        self.neigh = order
            .iter()
            .flat_map(|&f| &self.neigh[f * w..(f + 1) * w])
            .map(|&g| new[g as usize])
            .collect();
        self.mark = vec![0; order.len()];
        (self.stamp, self.last) = (0, 0);
        self.free.clear();
        finite
    }

    /// The points of a hull that are not in a ball inside of it: all that can be on it, and few others if the hull is round.
    pub fn outside_ball(&self) -> Vec<u32> {
        let (d, count) = (self.dim, self.verts.len() as f64);
        let mut center = Query {
            raw: [0.0; MAX_WIDTH],
            x: [0.0; MAX_WIDTH],
            index: 0,
        };
        for &v in &self.verts {
            for (c, x) in center.x.iter_mut().zip(self.scaled(v)) {
                *c += x / count;
            }
        }
        let depth = |f: usize| {
            let n = self
                .scaled_normal(f)
                .iter()
                .fold(0.0_f64, |a, x| a.hypot(*x));
            // No ball if a facet is so flat that it has no normal.
            if n > 0.0 {
                -self.value(f, &center).0 / n
            } else {
                0.0
            }
        };
        let radius = self.facets().map(depth).fold(f64::INFINITY, f64::min) * 0.999;
        let far = |p: &u32| {
            let offset = self.scaled(*p).iter().zip(&center.x[..d]);
            let r = offset.map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
            r >= radius
        };
        (0..self.len() as u32).filter(far).collect()
    }

    /// Whether the facets `f` and `g` are in one plane if the coordinates are only good to rounding.
    pub fn nearly_flat(&self, f: usize, g: usize) -> bool {
        self.nearly_on(f, self.apex(g, f)) && self.nearly_on(g, self.apex(f, g))
    }

    pub fn nearly_on(&self, f: usize, v: u32) -> bool {
        let w = self.width;
        let q = self.query(v);
        let (value, size) = self.value(f, &q);
        let n = &self.plane[2 * f * w..(2 * f + 1) * w];
        let first = self.verts[f * w];
        let base = self.scaled(if first == INFINITE {
            self.verts[f * w + 1]
        } else {
            first
        });
        let mut moved: f64 = n[..self.dim].iter().map(|x| x.abs()).sum();
        if self.lift != 0.0 {
            moved += 2.0
                * n[w - 1].abs()
                * q.x[..self.dim]
                    .iter()
                    .zip(base)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>();
        }
        value.abs() <= 8.0 * w as f64 * UNIT * (size + moved)
    }
}

/// Fills in the minors of the first rows of `a` for all but the last of the sets of columns, and the same with absolute
/// values.
#[inline(always)]
fn expand(a: &[[f64; MAX_WIDTH]; MAX_WIDTH], minors: &mut [[f64; 2]]) {
    for set in 1..minors.len() - 1 {
        let row = &a[(set.count_ones() as usize - 1) % MAX_WIDTH];
        let (mut sum, mut left) = ([0.0; 2], set);
        while left != 0 {
            // From the lowest column, so that the highest one has the sign `+`.
            let column = left.trailing_zeros() as usize;
            left &= left - 1;
            let (minor, x) = (minors[set & !(1 << column)], row[column % MAX_WIDTH]);
            sum = [x * minor[0] - sum[0], x.abs() * minor[1] + sum[1]];
        }
        minors[set] = sum;
    }
}

/// The vertices of the hull of points of which `first` are not in one hyperplane.
fn extremes(raw: Vec<f64>, dim: usize, first: &[u32]) -> Vec<u32> {
    let all: Vec<u32> = (0..(raw.len() / dim) as u32).collect();
    if dim == 1 {
        let by = |i: &&u32, j: &&u32| raw[**i as usize].total_cmp(&raw[**j as usize]);
        return all
            .iter()
            .min_by(by)
            .into_iter()
            .chain(all.iter().max_by(by))
            .copied()
            .collect();
    }
    let mut hull = Polytope::new(raw, dim, 0.0, first);
    hull.grow(&all);
    let mut verts: Vec<u32> = hull
        .facets()
        .flat_map(|f| hull.vertices(f))
        .copied()
        .collect();
    verts.sort_unstable();
    verts.dedup();
    verts
}

/// The next number of the generator SplitMix64 of S. Vigna, which is in the public domain.
pub(super) fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ z >> 31
}

/// The position of each point on a curve that fills space, so that near positions are near points (Z-order).
pub(super) fn curve_keys(x: &[f64], dim: usize) -> Vec<u64> {
    let bits = (63 / dim).min(20);
    let mut lowest = vec![f64::INFINITY; dim];
    let mut highest = vec![f64::NEG_INFINITY; dim];
    for p in x.chunks_exact(dim) {
        for (j, &v) in p.iter().enumerate() {
            (lowest[j], highest[j]) = (lowest[j].min(v), highest[j].max(v));
        }
    }
    let range = lowest
        .iter()
        .zip(&highest)
        .map(|(a, b)| b - a)
        .fold(0.0, f64::max);
    let factor = (1_u64 << bits) as f64 / range.max(f64::MIN_POSITIVE);
    x.chunks_exact(dim)
        .map(|p| {
            let mut key = 0;
            for (j, &v) in p.iter().enumerate() {
                let cell = (((v - lowest[j]) * factor) as u64).min((1 << bits) - 1);
                for bit in 0..bits {
                    key |= (cell >> bit & 1) << (bit * dim + j);
                }
            }
            key
        })
        .collect()
}
