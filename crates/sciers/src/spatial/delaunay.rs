//! Delaunay triangulations and Voronoi diagrams.

use std::sync::OnceLock;

use numers::{Array, Result};

use super::distance::Rows;
use super::hull::{finite_points, joggle, more_points};
use super::polytope::{INFINITE, MAX_WIDTH, Place, Polytope, curve_keys};

/// The Delaunay triangulation of points in 2 to 15 dimensions: the simplices that have no point inside of their spheres. Or
/// the furthest-site one, whose simplices have no point outside of their spheres.
///
/// It is exactly that of the points as they are. Every point is a vertex but for copies of other points and, in the
/// furthest-site one, points that are not extreme. Points on one sphere are split into simplices in one of the possible
/// ways, none of which has volume 0.
///
/// ```
/// use sciers::Array;
/// use sciers::spatial::Delaunay;
///
/// let points = Array::from_vec(vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.1], &[4, 2])?;
/// let tri = Delaunay::new(&points, false, None)?;
/// assert_eq!(tri.len(), 2);
/// let mut start = 0;
/// let i = tri.locate(&[0.2, 0.1], &mut start, 1e-13).unwrap();
/// let mut c = [0.0; 3];
/// tri.barycentric(i, &[0.2, 0.1], &mut c);
/// assert!(c.iter().all(|&c| c > 0.0) && (c.iter().sum::<f64>() - 1.0).abs() < 1e-15);
/// // No simplex holds a point outside.
/// assert_eq!(tri.locate(&[2.0, 0.1], &mut start, 1e-13), None);
/// # Ok::<(), sciers::Error>(())
/// ```
#[derive(Clone)]
pub struct Delaunay {
    hull: Polytope,
    joggle: Option<f64>,
    /// The number of simplices, which are the first facets.
    simplices: Vec<i32>,
    neighbors: Vec<i32>,
    equal: Vec<(u32, u32)>,
    bounds: (Vec<f64>, Vec<f64>),
    transform: OnceLock<Vec<f64>>,
    vertex_neighbors: OnceLock<(Vec<i32>, Vec<i32>)>,
    vertex_to_simplex: OnceLock<Vec<i32>>,
}

impl Delaunay {
    /// The triangulation of the rows of `points`. An error if they are in a hyperplane, up to rounding. `joggled` moves every
    /// coordinate at random by at most that, or by an amount well above rounding for 0.
    pub fn new(points: &Array, furthest_site: bool, joggled: Option<f64>) -> Result<Self> {
        let Rows { mut data, cols, .. } = finite_points(points, MAX_WIDTH - 1)?;
        if let Some(size) = joggled {
            joggle(&mut data, cols, size);
        }
        let (hull, equal) = Polytope::delaunay(data, cols, if furthest_site { -1.0 } else { 1.0 })?;
        let mut out = Delaunay {
            hull,
            joggle: joggled,
            simplices: Vec::new(),
            neighbors: Vec::new(),
            equal,
            bounds: (Vec::new(), Vec::new()),
            transform: OnceLock::new(),
            vertex_neighbors: OnceLock::new(),
            vertex_to_simplex: OnceLock::new(),
        };
        out.finish();
        Ok(out)
    }

    /// Adds the rows of `points`. The simplices are numbered anew.
    pub fn add_points(&mut self, points: &Array) -> Result<()> {
        let mut points = more_points(points, self.dim())?;
        if let Some(size) = self.joggle {
            joggle(&mut points.data, points.cols, size);
        }
        let before = self.npoints() as u32;
        self.hull.append(&points.data);
        self.equal.extend(
            self.hull
                .insert_all((before..self.hull.len() as u32).collect()),
        );
        self.finish();
        Ok(())
    }

    fn finish(&mut self) {
        let n = self.hull.compact() * self.hull.width;
        self.simplices = self.hull.verts[..n].iter().map(|&v| v as i32).collect();
        let count = (n / self.hull.width) as u32;
        self.neighbors = self.hull.neigh[..n]
            .iter()
            .map(|&f| if f < count { f as i32 } else { -1 })
            .collect();
        let fold = |start: f64, f: fn(f64, f64) -> f64| {
            let rows = self.hull.raw.chunks_exact(self.hull.dim);
            rows.fold(vec![start; self.hull.dim], |a, p| {
                a.iter().zip(p).map(|(&a, &b)| f(a, b)).collect()
            })
        };
        self.bounds = (
            fold(f64::INFINITY, f64::min),
            fold(f64::NEG_INFINITY, f64::max),
        );
        self.transform = OnceLock::new();
        self.vertex_neighbors = OnceLock::new();
        self.vertex_to_simplex = OnceLock::new();
        // A furthest-site triangulation can lose the vertex that a point is a copy of.
        if self.hull.lift < 0.0 {
            let at = self.vertex_to_simplex().to_vec();
            self.equal.retain(|&(_, v)| at[v as usize] != -1);
            self.vertex_to_simplex = OnceLock::new();
        }
    }

    /// The dimension of the points.
    pub fn dim(&self) -> usize {
        self.hull.dim
    }

    pub fn npoints(&self) -> usize {
        self.hull.len()
    }

    /// The points, as moved by `joggle`.
    pub fn points(&self) -> &[f64] {
        &self.hull.raw
    }

    /// The number of simplices, which is never 0.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.simplices.len() / (self.dim() + 1)
    }

    /// The `dim + 1` vertices of each simplex, all of one orientation: counterclockwise in two dimensions.
    pub fn simplices(&self) -> &[i32] {
        &self.simplices
    }

    /// The simplex opposite each vertex of the simplices, -1 for none.
    pub fn neighbors(&self) -> &[i32] {
        &self.neighbors
    }

    /// The points that are not vertices because they are equal to one, with that vertex.
    pub fn equal_points(&self) -> &[(u32, u32)] {
        &self.equal
    }

    /// The least and the largest of each coordinate.
    pub fn bounds(&self) -> (&[f64], &[f64]) {
        (&self.bounds.0, &self.bounds.1)
    }

    /// A simplex of each point, or of the vertex that it is equal to. -1 for points that are not in the triangulation.
    pub fn vertex_to_simplex(&self) -> &[i32] {
        self.vertex_to_simplex.get_or_init(|| {
            let mut at = vec![-1; self.npoints()];
            for (i, &v) in self.simplices.iter().enumerate().rev() {
                at[v as usize] = (i / (self.dim() + 1)) as i32;
            }
            for &(p, v) in &self.equal {
                at[p as usize] = at[v as usize];
            }
            at
        })
    }

    /// The vertices that share an edge with each vertex, as `(starts, vertices)`: those of `k` are
    /// `vertices[starts[k]..starts[k + 1]]`, ascending.
    pub fn vertex_neighbors(&self) -> (&[i32], &[i32]) {
        let (starts, vertices) = self.vertex_neighbors.get_or_init(|| {
            let mut near: Vec<Vec<i32>> = vec![Vec::new(); self.npoints()];
            for simplex in self.simplices.chunks_exact(self.dim() + 1) {
                for &v in simplex {
                    near[v as usize].extend(simplex.iter().filter(|&&u| u != v));
                }
            }
            let (mut starts, mut vertices) = (vec![0], Vec::new());
            for mut near in near {
                near.sort_unstable();
                near.dedup();
                vertices.extend(near);
                starts.push(vertices.len() as i32);
            }
            (starts, vertices)
        });
        (starts, vertices)
    }

    /// The facets of the convex hull, `dim` vertices each.
    pub fn convex_hull(&self) -> Vec<i32> {
        let w = self.dim() + 1;
        let outer = (0..self.neighbors.len()).filter(|&i| self.neighbors[i] == -1);
        outer
            .flat_map(|i| {
                (i / w * w..(i / w + 1) * w)
                    .filter(move |&j| j != i)
                    .map(|j| self.simplices[j])
            })
            .collect()
    }

    /// For each simplex the inverse of the matrix of its edges from the last vertex, and that vertex: `(dim + 1) * dim`
    /// numbers `T` and `r` with the barycentric coordinates `T (x - r)` of `x`. NaN where the simplex is so flat that less
    /// than three digits would be right.
    pub fn transform(&self) -> &[f64] {
        self.transform.get_or_init(|| {
            let d = self.dim();
            let mut out = Vec::with_capacity(self.len() * d * (d + 1));
            for simplex in self.simplices.chunks_exact(d + 1) {
                let last = self.hull.point(simplex[d] as u32);
                let mut edges = vec![0.0; d * d];
                for (j, &v) in simplex[..d].iter().enumerate() {
                    for (i, (a, b)) in self.hull.point(v as u32).iter().zip(last).enumerate() {
                        edges[i * d + j] = a - b;
                    }
                }
                let at = out.len();
                match inverse(edges, d) {
                    Some(inverse) => {
                        out.extend(inverse);
                        out.extend_from_slice(last);
                    }
                    None => out.resize(at + d * (d + 1), f64::NAN),
                }
            }
            out
        })
    }

    /// The barycentric coordinates of `x` in the simplex `i`, also of one that is nearly flat.
    pub fn barycentric(&self, i: usize, x: &[f64], c: &mut [f64]) {
        let d = self.dim();
        let transform = &self.transform()[i * d * (d + 1)..(i + 1) * d * (d + 1)];
        if transform[0].is_nan() {
            let q = self.hull.outer_query(x);
            (0..=d).for_each(|k| c[k] = self.hull.barycentric(i, k, &q));
            return;
        }
        let (rows, r) = transform.split_at(d * d);
        for (c, row) in c.iter_mut().zip(rows.chunks_exact(d)) {
            *c = row
                .iter()
                .zip(x)
                .zip(r)
                .map(|((t, x), r)| t * (x - r))
                .sum();
        }
        c[d] = 1.0 - c[..d].iter().sum::<f64>();
    }

    /// The simplex that holds `x`, `None` outside of all or for a NaN. The search goes through the simplices from `start`,
    /// which becomes the last of them: the next point is best a near one. Points outside whose barycentric coordinates are
    /// above `-tolerance` count as inside.
    ///
    /// A simplex that is so flat that [`Delaunay::transform`] is NaN is only given if none of its neighbors has `x` within
    /// the square root of `tolerance`.
    pub fn locate(&self, x: &[f64], start: &mut usize, tolerance: f64) -> Option<usize> {
        let inside = |((x, a), b): ((&f64, &f64), &f64)| *x >= a - tolerance && *x <= b + tolerance;
        if !x.iter().zip(&self.bounds.0).zip(&self.bounds.1).all(inside) {
            return None;
        }
        let q = self.hull.outer_query(x);
        let from = if *start < self.len() { *start } else { 0 };
        let i = match self.hull.locate(&q, from, tolerance) {
            Place::Inside(i) => i,
            Place::Outside(f) => {
                *start = self.hull.neighbors(f)[self.hull.slot(f, INFINITE)] as usize;
                return None;
            }
        };
        *start = i;
        let (d, transform) = (self.dim(), self.transform());
        let flat = |i: usize| transform[i * d * (d + 1)].is_nan();
        if flat(i) {
            let holds = |&g: &i32| {
                let slack = |k: usize| {
                    if self.neighbors[g as usize * (d + 1) + k] == i as i32 {
                        tolerance.sqrt()
                    } else {
                        tolerance
                    }
                };
                g >= 0
                    && !flat(g as usize)
                    && (0..=d).all(|k| self.hull.barycentric(g as usize, k, &q) >= -slack(k))
            };
            if let Some(&g) = self.neighbors[i * (d + 1)..(i + 1) * (d + 1)]
                .iter()
                .find(|g| holds(g))
            {
                return Some(g as usize);
            }
        }
        Some(i)
    }

    /// [`Delaunay::locate`] for many points, the rows of `x`, with -1 for `None`.
    pub fn find_simplices(&self, x: &[f64], tolerance: f64) -> Vec<i32> {
        let d = self.dim();
        let mut out = vec![-1; x.len() / d];
        let mut order: Vec<u32> = (0..out.len() as u32).collect();
        if order.len() > 32 {
            let keys = curve_keys(x, d);
            order.sort_unstable_by_key(|&i| (keys[i as usize], i));
        }
        let mut start = 0;
        for i in order {
            let i = i as usize;
            if let Some(f) = self.locate(&x[i * d..(i + 1) * d], &mut start, tolerance) {
                out[i] = f as i32;
            }
        }
        out
    }

    /// The scale `s` and the shift `t` of the paraboloid `s |x|^2 + t` that has the heights of the points between 0 and the
    /// largest coordinate, `highest` times the largest height being the top. 1 and 0 if all heights are the same.
    pub fn paraboloid(&self, highest: f64) -> (f64, f64) {
        let norms = self
            .points()
            .chunks_exact(self.dim())
            .map(|p| p.iter().map(|x| x * x).sum::<f64>());
        let (low, high) = norms.fold((f64::INFINITY, 0.0_f64), |(a, b), x| (a.min(x), b.max(x)));
        let largest = self.points().iter().fold(0.0_f64, |a, x| a.max(x.abs()));
        let scale = largest / (high * highest - low);
        if scale.is_finite() && scale > 0.0 {
            (scale, -low * scale)
        } else {
            (1.0, 0.0)
        }
    }

    /// For each simplex the unit normal and the offset, `dim + 2` numbers, of the plane of its vertices lifted to the
    /// paraboloid `scale |x|^2 + shift`, the normal outwards.
    pub fn equations(&self, scale: f64, shift: f64) -> Vec<f64> {
        let d = self.dim();
        let mut out = Vec::with_capacity(self.len() * (d + 2));
        for f in 0..self.len() {
            // The plane `n (x - v) + m |x - v|^2`, written in `x` and `z = scale |x|^2 + shift`.
            let mut n = self.hull.raw_normal(f);
            let v = self.hull.point(self.hull.vertices(f)[0]);
            let m = n[d] * self.hull.lift;
            let mut offset = 0.0;
            for (n, v) in n.iter_mut().zip(v) {
                offset += v * (m * v - *n);
                *n -= 2.0 * m * v;
            }
            n[d] = m / scale;
            n.push(offset - m * shift / scale);
            let norm = n[..=d].iter().fold(0.0_f64, |a, x| a.hypot(*x));
            out.extend(n.iter().map(|x| x / norm));
        }
        out
    }

    /// The Voronoi diagram of the same points.
    pub fn voronoi(&self) -> Voronoi {
        Voronoi::new(&self.hull, &self.equal)
    }
}

/// The inverse of a matrix, `None` if the reciprocal of its condition number is below 1000 units of rounding.
fn inverse(mut a: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    let norm = |a: &[f64]| {
        (0..n)
            .map(|j| (0..n).map(|i| a[i * n + j].abs()).sum::<f64>())
            .fold(0.0, f64::max)
    };
    let size = norm(&a);
    let mut b = vec![0.0; n * n];
    (0..n).for_each(|i| b[i * n + i] = 1.0);
    for k in 0..n {
        let pivot = (k..n).max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))?;
        let by = a[pivot * n + k];
        if by == 0.0 {
            return None;
        }
        for j in 0..n {
            a.swap(k * n + j, pivot * n + j);
            b.swap(k * n + j, pivot * n + j);
        }
        (0..n).for_each(|j| (a[k * n + j], b[k * n + j]) = (a[k * n + j] / by, b[k * n + j] / by));
        for i in (0..n).filter(|&i| i != k) {
            let by = a[i * n + k];
            for j in 0..n {
                a[i * n + j] -= by * a[k * n + j];
                b[i * n + j] -= by * b[k * n + j];
            }
        }
    }
    // Products of the norms themselves could overflow.
    let reciprocal = 1.0 / size / norm(&b);
    (reciprocal >= 1000.0 * f64::EPSILON).then_some(b)
}

/// A Voronoi diagram: for each point the region that is nearer to it than to all others, or further for the furthest-site one.
///
/// Vertices that are one up to the rounding of the points are one, and so are infinity and vertices that are only at a finite
/// distance because of rounding.
#[derive(Clone, Debug)]
pub struct Voronoi {
    /// The dimension of the points.
    pub dim: usize,
    /// The coordinates of the vertices, `dim` each.
    pub vertices: Vec<f64>,
    /// The two points whose regions meet in each ridge.
    pub ridge_points: Vec<[i32; 2]>,
    /// The vertices of each ridge, -1 for one at infinity: around it in three dimensions, else ascending.
    pub ridge_vertices: Vec<Vec<i32>>,
    /// The vertices of each region, -1 for one at infinity: around it in two dimensions, else ascending. The regions of
    /// points that have none in a furthest-site diagram are empty.
    pub regions: Vec<Vec<i32>>,
    /// The region of each point, -1 for points equal to another one.
    pub point_region: Vec<i64>,
}

impl Voronoi {
    fn new(hull: &Polytope, equal: &[(u32, u32)]) -> Self {
        let (d, w) = (hull.dim, hull.width);
        let infinite: Vec<bool> = hull.facets().map(|f| hull.is_infinite(f)).collect();
        let group = hull.groups(|f, g| match (infinite[f], infinite[g]) {
            // A simplex without height at the boundary has its center at infinity.
            (true, false) => hull.nearly_on(f, hull.apex(g, f)),
            (false, true) => hull.nearly_on(g, hull.apex(f, g)),
            _ => hull.nearly_flat(f, g),
        });
        // The cells: the points and facets of each group.
        let mut cells: Vec<(Vec<u32>, Vec<u32>)> = vec![(Vec::new(), Vec::new()); group.len()];
        for (f, &g) in group.iter().enumerate() {
            let cell = &mut cells[g as usize];
            cell.0.extend_from_slice(hull.vertices(f));
            cell.1.push(f as u32);
        }
        for (points, _) in &mut cells {
            points.sort_unstable();
            points.dedup();
        }
        let mut order: Vec<u32> = (0..cells.len() as u32)
            .filter(|&g| cells[g as usize].0.last().is_some_and(|&v| v != INFINITE))
            .collect();
        order.sort_unstable_by(|&a, &b| cells[a as usize].0.cmp(&cells[b as usize].0));
        let mut number = vec![-1; cells.len()];
        let mut vertices = Vec::with_capacity(order.len() * d);
        for (i, &g) in order.iter().enumerate() {
            number[g as usize] = i as i32;
            // The center of the largest simplex.
            let facets = cells[g as usize].1.iter().map(|&f| f as usize);
            let volume = |f: usize| hull.scaled_normal(f)[d].abs();
            let f = facets
                .max_by(|&f, &g| volume(f).total_cmp(&volume(g)))
                .unwrap_or(0);
            let n = hull.raw_normal(f);
            let v = hull.point(hull.vertices(f)[0]);
            vertices.extend(
                v.iter()
                    .zip(&n)
                    .map(|(v, n_j)| v - n_j / (2.0 * hull.lift * n[d])),
            );
        }
        let vertex = |f: usize| number[group[f] as usize];

        // The edges of the simplices with all their facets.
        let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(infinite.len() * w * (w - 1) / 2);
        for f in hull.facets() {
            let verts = hull.vertices(f);
            for (i, &a) in verts.iter().enumerate() {
                for &b in &verts[i + 1..] {
                    if a != INFINITE && b != INFINITE {
                        edges.push((a.min(b), a.max(b), f as u32));
                    }
                }
            }
        }
        edges.sort_unstable();
        let (mut ridge_points, mut ridge_vertices) = (Vec::new(), Vec::new());
        for star in edges.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
            let (a, b, first) = star[0];
            let mut around: Vec<u32> = star.iter().map(|e| group[e.2 as usize]).collect();
            around.sort_unstable();
            around.dedup();
            // Only a real ridge if the cells about it have no other point in common; else a diagonal of a face.
            let mut common = cells[around[0] as usize]
                .0
                .iter()
                .filter(|&&v| v != a && v != b && v != INFINITE);
            if common.any(|v| {
                around[1..]
                    .iter()
                    .all(|&g| cells[g as usize].0.binary_search(v).is_ok())
            }) {
                continue;
            }
            let mut ridge: Vec<i32> = if d == 3 {
                hull.around(first as usize, &[a, b])
                    .into_iter()
                    .map(vertex)
                    .collect()
            } else {
                around.iter().map(|&g| number[g as usize]).collect()
            };
            tidy(&mut ridge, d == 3);
            if ridge != [-1] {
                ridge_points.push([a as i32, b as i32]);
                ridge_vertices.push(ridge);
            }
        }

        let mut facets_of: Vec<Vec<u32>> = vec![Vec::new(); hull.len()];
        for f in hull.facets() {
            for &v in hull.vertices(f).iter().filter(|&&v| v != INFINITE) {
                facets_of[v as usize].push(f as u32);
            }
        }
        let mut point_region = vec![-1; hull.len()];
        let copies: std::collections::HashSet<u32> = equal.iter().map(|e| e.0).collect();
        let mut regions = Vec::new();
        for (p, facets) in facets_of.iter().enumerate() {
            if copies.contains(&(p as u32)) {
                continue;
            }
            let mut region: Vec<i32> = match facets.first() {
                Some(&f) if d == 2 => hull
                    .around(f as usize, &[p as u32])
                    .into_iter()
                    .map(vertex)
                    .collect(),
                _ => facets.iter().map(|&f| vertex(f as usize)).collect(),
            };
            tidy(&mut region, d == 2);
            if d == 2 {
                start_well(&mut region);
            }
            if region == [-1] {
                region.clear();
            }
            point_region[p] = regions.len() as i64;
            regions.push(region);
        }
        Voronoi {
            dim: d,
            vertices,
            ridge_points,
            ridge_vertices,
            regions,
            point_region,
        }
    }

    /// The mean of the vertices of the region of each point, without those at infinity: `dim` coordinates each, NaN if there
    /// are none.
    pub fn region_means(&self) -> Vec<f64> {
        let mean = |&region: &i64| {
            let region = usize::try_from(region).map_or(&[][..], |r| &self.regions[r]);
            let finite: Vec<usize> = region
                .iter()
                .filter_map(|&v| usize::try_from(v).ok())
                .collect();
            (0..self.dim).map(move |j| {
                finite
                    .iter()
                    .map(|v| self.vertices[v * self.dim + j])
                    .sum::<f64>()
                    / finite.len() as f64
            })
        };
        self.point_region.iter().flat_map(mean).collect()
    }
}

/// Leaves out repetitions: of neighbors in a `cyclic` order, else of any, and sorts then.
fn tidy(x: &mut Vec<i32>, cyclic: bool) {
    if !cyclic {
        x.sort_unstable();
    }
    x.dedup();
    if cyclic && x.len() > 1 && x.first() == x.last() {
        x.pop();
    }
}

/// Turns a cycle to a form that does not depend on where and how it began: infinity comes second, or the least first, and then
/// the lesser of its neighbors.
fn start_well(x: &mut [i32]) {
    let n = x.len();
    let Some(least) = (0..n).min_by_key(|&i| x[i]).filter(|_| n > 2) else {
        return;
    };
    x.rotate_left(least);
    if x[0] == -1 {
        if x[n - 1] < x[1] {
            x[1..].reverse();
        }
        x.rotate_right(1);
    } else if x[n - 1] < x[1] {
        x[1..].reverse();
    }
}
