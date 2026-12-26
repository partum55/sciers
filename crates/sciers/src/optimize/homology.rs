//! SHGO, the simplicial homology global optimization of Endres, Sandrock and Focke: the box is covered by a complex of
//! simplices that is refined step by step, and a local search starts at each vertex that is below all its neighbours.
//! Follows `scipy/optimize/_shgo.py` and its complex. The vertices are those of the box and its parts, or sampled points in
//! a Delaunay triangulation.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use numers::Result;

use crate::optimize::Bounds;
use crate::optimize::vector::{array, elements, value};
use crate::optimize::{Derivative, LimitedMemory, lbfgsb};
use crate::spatial::Delaunay;

/// Settings of [`shgo`]; the defaults are SciPy's.
#[derive(Clone, Copy, Debug)]
pub struct ShgoOptions {
    /// Vertices that each iteration adds; `None` for all that halve the whole box once more.
    pub points: Option<usize>,
    /// The number of iterations.
    pub iterations: Option<usize>,
    /// The most iterations.
    pub max_iterations: Option<usize>,
    /// Stop after this many evaluations of the objective at vertices.
    pub max_evaluations: Option<usize>,
    /// Stop after this many vertices.
    pub max_points: Option<usize>,
    /// Stop after this long.
    pub max_time: Option<Duration>,
    /// Stop when this value is reached within `f_tol`, relative where it is not zero.
    pub f_min: Option<f64>,
    /// See `f_min`.
    pub f_tol: f64,
    /// Stop when an iteration finds at most this many new local minima.
    pub min_homology_growth: Option<i64>,
    /// Search from the minima of the complex after each iteration, or only after the last one.
    pub minimize_every_iteration: bool,
    /// The most local searches in one pass through the minima, after the first; zero for all of them.
    pub local_iterations: usize,
    /// Take the vertices from [`Shgo::sample`] and not from halving the box.
    pub sampled: bool,
}

impl Default for ShgoOptions {
    fn default() -> Self {
        ShgoOptions {
            points: Some(100),
            iterations: Some(1),
            max_iterations: None,
            max_evaluations: None,
            max_points: None,
            max_time: None,
            f_min: None,
            f_tol: 1e-4,
            min_homology_growth: None,
            minimize_every_iteration: true,
            local_iterations: 0,
            sampled: false,
        }
    }
}

/// The problem of [`shgo`].
pub trait Shgo {
    /// The objective at new vertices; `None` where the constraints do not hold.
    fn values(&mut self, points: &[Vec<f64>]) -> Result<Vec<Option<f64>>>;

    /// The points to triangulate with [`ShgoOptions::sampled`]: `count` new ones within the bounds, and the minima `found`
    /// so far. In later iterations as many of them as there were before are passed over. Points where the constraints do
    /// not hold may be left out.
    fn sample(&mut self, count: usize, found: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        let _ = (count, found);
        Err(numers::Error::NotImplemented(
            "`Shgo::sample` of this problem",
        ))
    }

    /// A local search from `x`, a vertex, within `bounds`, which end at its neighbours unless the vertices are sampled: the
    /// point and the value found.
    /// L-BFGS-B unless given; constraints need a search of your own.
    fn minimize(&mut self, x: &[f64], bounds: &Bounds) -> Result<(Vec<f64>, f64)> {
        let options = LimitedMemory {
            bounds: Some(bounds.clone()),
            ..LimitedMemory::default()
        };
        let mut f = |x: &numers::Array| {
            let y = self.values(&[elements(x)?])?;
            Ok(y.first().copied().flatten().unwrap_or(f64::INFINITY))
        };
        let m = lbfgsb(&mut f, &array(x), Derivative::default(), options, None)?;
        Ok((elements(&m.x)?, m.fun))
    }
}

impl<F: FnMut(&[f64]) -> Result<f64>> Shgo for F {
    fn values(&mut self, points: &[Vec<f64>]) -> Result<Vec<Option<f64>>> {
        points.iter().map(|x| self(x).map(Some)).collect()
    }
}

/// Why [`shgo`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShgoStop {
    /// A stopping rule of [`ShgoOptions`] held.
    Done,
    /// No new vertex can be added.
    Exhausted,
    /// Without a limit of iterations, points or time, after 100000 vertices.
    TooManyPoints,
}

/// The result of [`shgo`].
#[derive(Clone, Debug)]
pub struct Homology {
    /// The local minima found with their values, the least first.
    pub minima: Vec<(Vec<f64>, f64)>,
    /// The vertex with the least value: where to look if there are no minima. `None` if no value is finite.
    pub lowest: Option<(Vec<f64>, f64)>,
    /// Iterations.
    pub nit: usize,
    /// Evaluations of the objective at vertices.
    pub nfev: usize,
    /// The vertices asked for so far, as SciPy counts them.
    pub points: usize,
    /// Why it ended.
    pub stop: ShgoStop,
}

/// A vertex of the complex and its neighbours.
struct Vertex {
    x: Vec<f64>,
    f: f64,
    near: BTreeSet<usize>,
}

/// The complex: vertices, edges, and what is left to refine.
struct Complex {
    lower: Vec<f64>,
    upper: Vec<f64>,
    vertices: Vec<Vertex>,
    index: HashMap<Vec<u64>, usize>,
    /// Vertices with values.
    valued: usize,
    /// Vertices whose neighbours have changed since they were last compared.
    touched: BTreeSet<usize>,
    /// Boxes to halve, each as its two opposite corners. The first box is the whole one, once it is complete.
    cells: VecDeque<(Vec<f64>, Vec<f64>)>,
    complete: bool,
    /// The number of vertices to stop at.
    target: usize,
}

/// `-0.0` and `0.0` are one vertex.
fn key(x: &[f64]) -> Vec<u64> {
    x.iter().map(|&v| (v + 0.0).to_bits()).collect()
}

fn midpoint(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&a, &b)| (b - a) / 2.0 + a).collect()
}

impl Complex {
    fn vertex(&mut self, x: &[f64]) -> usize {
        let k = key(x);
        if let Some(&i) = self.index.get(&k) {
            return i;
        }
        let i = self.vertices.len();
        self.vertices.push(Vertex {
            x: x.to_vec(),
            f: f64::INFINITY,
            near: BTreeSet::new(),
        });
        self.index.insert(k, i);
        self.touched.insert(i);
        i
    }

    fn connect(&mut self, a: usize, b: usize) {
        if a != b && self.vertices[a].near.insert(b) {
            self.vertices[b].near.insert(a);
            self.touched.extend([a, b]);
        }
    }

    fn disconnect(&mut self, a: usize, b: usize) {
        if self.vertices[a].near.remove(&b) {
            self.vertices[b].near.remove(&a);
            self.touched.extend([a, b]);
        }
    }

    /// `None` when there are vertices enough: the work stops here and is run again, to no effect up to here, when more
    /// are wanted.
    fn pause(&self) -> Option<()> {
        (self.vertices.len() < self.target).then_some(())
    }

    /// The vertex that has the coordinate `axis` of the upper corner.
    fn raised(&mut self, v: usize, axis: usize) -> usize {
        let mut x = self.vertices[v].x.clone();
        x[axis] = self.upper[axis];
        self.vertex(&x)
    }

    /// The corners and the center of the box, and the edges of its triangulation, one vertex at a time.
    fn triangulate(&mut self) -> Option<()> {
        let (low, high) = (self.lower.clone(), self.upper.clone());
        let n = low.len();
        let origin = self.vertex(&low);
        self.pause()?;
        let supremum = self.vertex(&high);
        self.connect(supremum, origin);
        self.pause()?;
        let first = self.raised(origin, 0);
        self.connect(origin, first);
        self.pause()?;
        // For each axis so far, the vertices at the lower and at the upper end.
        let mut below = vec![vec![origin]];
        let mut above = vec![vec![first]];
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for axis in 1..n {
            below.push(Vec::new());
            above.push(Vec::new());
            let (old_below, old_above) = (below.clone(), above.clone());
            for j in 0..axis {
                for (&v, &u) in old_below[j].iter().zip(&old_above[j]) {
                    let v_up = self.raised(v, axis);
                    self.connect(v, v_up);
                    self.pause()?;
                    let u_up = self.raised(u, axis);
                    self.connect(u, u_up);
                    self.connect(v_up, u_up);
                    self.connect(v, u_up);
                    pairs.push((v, u_up));
                    below[axis].extend([v, u]);
                    above[axis].extend([v_up, u_up]);
                    below[j].push(v_up);
                    above[j].push(u_up);
                    self.pause()?;
                }
            }
            for k in 0..pairs.len() {
                let (p, q) = pairs[k];
                let p_up = self.raised(p, axis);
                let q_up = self.raised(q, axis);
                self.connect(p, q_up);
                self.connect(p_up, q_up);
                pairs.push((p, q_up));
                pairs.push((p_up, q_up));
            }
        }
        // The center takes the place of the main diagonal.
        self.disconnect(origin, supremum);
        let center = self.vertex(&midpoint(&low, &high));
        self.connect(center, origin);
        self.connect(center, supremum);
        for v in self.vertices[origin].near.clone() {
            self.connect(v, center);
        }
        self.pause()
    }

    /// The point of the box `(origin, far)` whose coordinates are those of `origin`, the middle or `far`, by `digits`.
    fn lattice(origin: &[f64], mid: &[f64], far: &[f64], digits: &[u8]) -> Vec<f64> {
        digits
            .iter()
            .enumerate()
            .map(|(i, &d)| [origin[i], mid[i], far[i]][usize::from(d)])
            .collect()
    }

    /// Cuts the box `(origin, far)` into halves along each axis. Each part runs from the center of the box to one of
    /// its corners and is triangulated like the whole box.
    fn halve(&mut self, origin: &[f64], far: &[f64]) -> Option<()> {
        let n = origin.len();
        let mid = midpoint(origin, far);
        let center = self.vertex(&mid);
        // First the centers of the parts, which lie all over the box.
        let mut bits = vec![0u8; n];
        loop {
            let corner: Vec<u8> = bits.iter().map(|&b| 2 * b).collect();
            let far_corner = Self::lattice(origin, &mid, far, &corner);
            let corner = self.vertex(&far_corner);
            let inner = self.vertex(&midpoint(&mid, &far_corner));
            self.disconnect(center, corner);
            self.connect(inner, center);
            self.connect(inner, corner);
            self.pause()?;
            if !next_digits(&mut bits, 2) {
                break;
            }
        }
        // Then the points of the edges, faces and so on: fewest middles first.
        for middles in 1..n {
            let mut digits = vec![0u8; n];
            loop {
                if digits.iter().filter(|&&d| d == 1).count() == middles {
                    let p = self.vertex(&Self::lattice(origin, &mid, far, &digits));
                    let end = |to: u8| -> Vec<u8> {
                        digits
                            .iter()
                            .map(|&d| if d == 1 { to } else { d })
                            .collect()
                    };
                    let ends = [end(0), end(2)]
                        .map(|e| self.vertex(&Self::lattice(origin, &mid, far, &e)));
                    self.disconnect(ends[0], ends[1]);
                    self.connect_within(p, origin, &mid, far, &digits);
                    self.join_centers(p, &mid, far, origin, &digits);
                    self.pause()?;
                }
                if !next_digits(&mut digits, 3) {
                    break;
                }
            }
        }
        Some(())
    }

    /// Joins `p` to the centers of the parts that it lies in.
    fn join_centers(&mut self, p: usize, mid: &[f64], far: &[f64], origin: &[f64], digits: &[u8]) {
        let free: Vec<usize> = (0..digits.len()).filter(|&i| digits[i] == 1).collect();
        let mut corner: Vec<u8> = digits.iter().map(|&d| if d == 1 { 0 } else { d }).collect();
        let mut choice = vec![0u8; free.len()];
        loop {
            for (&i, &c) in free.iter().zip(&choice) {
                corner[i] = 2 * c;
            }
            let center = midpoint(mid, &Self::lattice(origin, mid, far, &corner));
            if let Some(&q) = self.index.get(&key(&center)) {
                self.connect(p, q);
            }
            if !next_digits(&mut choice, 2) {
                break;
            }
        }
    }

    /// Joins `p` to the vertices that share a part of the box with it and lie in one line of its triangulation: those
    /// whose set of coordinates off the middle contains that of `p` or is contained in it.
    fn connect_within(
        &mut self,
        p: usize,
        origin: &[f64],
        mid: &[f64],
        far: &[f64],
        digits: &[u8],
    ) {
        let (middles, fixed): (Vec<usize>, Vec<usize>) =
            (0..digits.len()).partition(|&i| digits[i] == 1);
        let mut other = digits.to_vec();
        // Those that move some middles of `p` to an end.
        let mut choice = vec![0u8; middles.len()];
        loop {
            for (&i, &c) in middles.iter().zip(&choice) {
                other[i] = [1, 0, 2][usize::from(c)];
            }
            self.join(p, origin, mid, far, &other);
            if !next_digits(&mut choice, 3) {
                break;
            }
        }
        // Those that move some ends of `p` to the middle.
        other.copy_from_slice(digits);
        let mut choice = vec![0u8; fixed.len()];
        loop {
            for (&i, &c) in fixed.iter().zip(&choice) {
                other[i] = if c == 1 { 1 } else { digits[i] };
            }
            self.join(p, origin, mid, far, &other);
            if !next_digits(&mut choice, 2) {
                break;
            }
        }
    }

    fn join(&mut self, p: usize, origin: &[f64], mid: &[f64], far: &[f64], digits: &[u8]) {
        if let Some(&q) = self
            .index
            .get(&key(&Self::lattice(origin, mid, far, digits)))
        {
            self.connect(p, q);
        }
    }

    /// Adds vertices until there are `target` of them or nothing is left to halve.
    fn refine(&mut self, target: usize) {
        self.target = target;
        while self.vertices.len() < target {
            if !self.complete {
                if self.triangulate().is_none() {
                    break;
                }
                self.complete = true;
                self.cells
                    .push_back((self.lower.clone(), self.upper.clone()));
                continue;
            }
            let Some((origin, far)) = self.cells.front().cloned() else {
                break;
            };
            if self.halve(&origin, &far).is_none() {
                break;
            }
            self.finish(&origin, &far);
        }
    }

    /// Replaces the first box by its parts.
    fn finish(&mut self, origin: &[f64], far: &[f64]) {
        self.cells.pop_front();
        let mid = midpoint(origin, far);
        let mut bits = vec![0u8; origin.len()];
        loop {
            // A flat box has fewer parts, and one as thin as the floating-point numbers allow has none.
            let distinct = (0..bits.len()).all(|i| bits[i] == 0 || origin[i] != far[i]);
            let corner: Vec<f64> = (0..bits.len())
                .map(|i| if bits[i] == 1 { far[i] } else { origin[i] })
                .collect();
            let middle = midpoint(&mid, &corner);
            if distinct && (0..bits.len()).any(|i| middle[i] != mid[i] && middle[i] != corner[i]) {
                self.cells.push_back((mid.clone(), corner));
            }
            if !next_digits(&mut bits, 2) {
                break;
            }
        }
    }

    /// Halves every box once, or triangulates the whole one.
    fn refine_all(&mut self) {
        self.target = usize::MAX;
        if !self.complete {
            // Without a target there is nothing to pause at.
            let _ = self.triangulate();
            self.complete = true;
            self.cells
                .push_back((self.lower.clone(), self.upper.clone()));
            return;
        }
        for _ in 0..self.cells.len() {
            let (origin, far) = self.cells[0].clone();
            let _ = self.halve(&origin, &far);
            self.finish(&origin, &far);
        }
    }
}

/// The state of a search.
struct Search<'a> {
    problem: &'a mut dyn Shgo,
    options: ShgoOptions,
    complex: Complex,
    /// The vertices below all their neighbours.
    minimizers: BTreeSet<usize>,
    lowest: Option<usize>,
    /// The point and value of the local search from each vertex that has had one.
    found: HashMap<usize, (Vec<f64>, f64)>,
    solutions: HashSet<Vec<u64>>,
    minima: Vec<(Vec<f64>, f64)>,
    nfev: usize,
    points: usize,
    nit: usize,
    /// The triangulation of the sampled points, and how many there were.
    sampled: (Option<Delaunay>, usize),
    /// The number of minima when their growth was last looked at.
    homology: usize,
    stop: bool,
    started: Instant,
}

impl Search<'_> {
    /// Samples more points and joins those that share a simplex.
    fn sample(&mut self, more: usize) -> Result<()> {
        self.points = self.points.saturating_add(more);
        let found: Vec<Vec<f64>> = self.minima.iter().map(|m| m.0.clone()).collect();
        let points = self.problem.sample(self.points, &found)?;
        let n = self.complex.lower.len();
        if points.iter().any(|p| p.len() != n) {
            return Err(value(
                "sampled points need one coordinate for each variable",
            ));
        }
        let before = std::mem::replace(&mut self.sampled.1, points.len());
        if n == 1 {
            let mut x = points.concat();
            x.sort_by(f64::total_cmp);
            for pair in x.windows(2) {
                let [a, b] = [0, 1].map(|i| self.complex.vertex(&pair[i..=i]));
                self.complex.connect(a, b);
            }
            return Ok(());
        }
        let rows = |p: &[Vec<f64>]| numers::Array::from_vec(p.concat(), &[p.len(), n]);
        match &mut self.sampled.0 {
            Some(tri) if before < points.len() => tri.add_points(&rows(&points[before..])?)?,
            Some(_) => return Ok(()),
            None if points.len() <= n + 1 => return Ok(()),
            None => self.sampled.0 = Some(Delaunay::new(&rows(&points)?, false, None)?),
        }
        if let Some(tri) = &self.sampled.0 {
            let vertices: Vec<usize> = (tri.simplices().iter())
                .map(|&v| {
                    self.complex
                        .vertex(&tri.points()[v as usize * n..(v as usize + 1) * n])
                })
                .collect();
            for simplex in vertices.chunks_exact(n + 1) {
                for (i, &a) in simplex.iter().enumerate() {
                    simplex[i + 1..]
                        .iter()
                        .for_each(|&b| self.complex.connect(a, b));
                }
            }
        }
        Ok(())
    }

    /// Gives the new vertices their values and compares those whose neighbours changed.
    fn evaluate(&mut self) -> Result<()> {
        let (start, end) = (self.complex.valued, self.complex.vertices.len());
        if start < end {
            let new: Vec<Vec<f64>> = self.complex.vertices[start..]
                .iter()
                .map(|v| v.x.clone())
                .collect();
            let values = self.problem.values(&new)?;
            if values.len() != new.len() {
                return Err(value("one value is needed for each point"));
            }
            for (i, y) in (start..end).zip(values) {
                self.nfev += usize::from(y.is_some());
                // NaN and no value are never the least.
                let y = y.filter(|y| !y.is_nan()).unwrap_or(f64::INFINITY);
                self.complex.vertices[i].f = y;
                if y < self
                    .lowest
                    .map_or(f64::INFINITY, |l| self.complex.vertices[l].f)
                {
                    self.lowest = Some(i);
                }
            }
            self.complex.valued = end;
        }
        let vertices = &self.complex.vertices;
        for i in std::mem::take(&mut self.complex.touched) {
            if (vertices[i].near.iter()).all(|&n| vertices[i].f < vertices[n].f) {
                self.minimizers.insert(i);
            } else {
                self.minimizers.remove(&i);
            }
        }
        Ok(())
    }

    fn stopping_criteria(&mut self) {
        let o = &self.options;
        let reached = |limit: Option<usize>, count: usize| limit.is_some_and(|l| count >= l);
        let mut stop = reached(o.iterations, self.nit)
            || reached(o.max_iterations, self.nit)
            || reached(o.max_evaluations, self.nfev)
            || reached(o.max_points, self.points)
            || o.max_time.is_some_and(|t| self.started.elapsed() >= t);
        if let Some(f_min) = o.f_min {
            let vertex = self
                .lowest
                .map_or(f64::INFINITY, |l| self.complex.vertices[l].f);
            let lowest = self.minima.iter().fold(vertex, |a, m| a.min(m.1));
            if lowest < f64::INFINITY {
                stop |= if f_min == 0.0 {
                    lowest <= o.f_tol
                } else {
                    lowest <= f_min || (lowest - f_min) / f_min.abs() <= o.f_tol
                };
            }
        }
        if let Some(growth) = o.min_homology_growth
            && !self.minima.is_empty()
        {
            stop |= (self.minima.len() - self.homology) as i64 <= growth;
            self.homology = self.minima.len();
        }
        self.stop |= stop;
    }

    /// The local search from the vertex `v`, within the box that its neighbours make; the point found.
    fn search(&mut self, v: usize) -> Result<Vec<f64>> {
        if let Some((x, _)) = self.found.get(&v) {
            return Ok(x.clone());
        }
        let vertex = &self.complex.vertices[v];
        let mut bounds = Bounds {
            lower: self.complex.lower.clone(),
            upper: self.complex.upper.clone(),
        };
        let near = vertex.near.iter().filter(|_| !self.options.sampled);
        for &n in near {
            for (i, (&a, &b)) in self.complex.vertices[n].x.iter().zip(&vertex.x).enumerate() {
                if a < b && a > bounds.lower[i] {
                    bounds.lower[i] = a;
                }
                if a > b && a < bounds.upper[i] {
                    bounds.upper[i] = a;
                }
            }
        }
        let start = vertex.x.clone();
        let (x, fun) = self.problem.minimize(&start, &bounds)?;
        self.solutions.insert(key(&x));
        self.minima.push((x.clone(), fun));
        self.found.insert(v, (x.clone(), fun));
        Ok(x)
    }

    /// Local searches from the minimizers of the complex: first from the lowest, then each time from the one farthest
    /// from the minimum found last.
    fn find_minima(&mut self) -> Result<()> {
        let vertices = &self.complex.vertices;
        let mut pool: Vec<usize> = (self.minimizers.iter().copied())
            .filter(|&v| !self.solutions.contains(&key(&vertices[v].x)))
            .collect();
        pool.sort_by(|&a, &b| vertices[a].f.total_cmp(&vertices[b].f));
        if pool.is_empty() {
            return Ok(());
        }
        let mut at = self.search(pool.remove(0))?;
        let mut left = self.options.local_iterations;
        loop {
            self.stopping_criteria();
            if left > 0 {
                left -= 1;
                if left == 0 {
                    break;
                }
            }
            let distance = |v: usize| -> f64 {
                (self.complex.vertices[v].x.iter().zip(&at))
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum()
            };
            let farthest =
                (pool.iter().enumerate()).max_by(|a, b| distance(*a.1).total_cmp(&distance(*b.1)));
            let Some((k, _)) = farthest else { break };
            at = self.search(pool.remove(k))?;
        }
        Ok(())
    }
}

/// The local and the global minima of `problem` within `bounds`, by simplicial homology global optimization. Infinite
/// bounds are taken as `1e50` of their sign.
///
/// ```
/// use sciers::optimize::{Bounds, ShgoOptions, shgo};
///
/// let bounds = Bounds { lower: vec![-2.0, -2.0], upper: vec![3.0, 3.0] };
/// let mut sphere = |x: &[f64]| Ok((x[0] - 1.0).powi(2) + x[1] * x[1]);
/// let found = shgo(&mut sphere, &bounds, &ShgoOptions::default())?;
/// assert!(found.minima[0].1 < 1e-8);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn shgo(problem: &mut dyn Shgo, bounds: &Bounds, options: &ShgoOptions) -> Result<Homology> {
    let n = bounds.lower.len();
    if n == 0 || bounds.upper.len() != n {
        return Err(value(
            "bounds are needed, a lower and an upper one for each variable",
        ));
    }
    let limit = |v: f64, other: f64| if v.is_finite() { v } else { other };
    let lower: Vec<f64> = bounds.lower.iter().map(|&v| limit(v, -1e50)).collect();
    let upper: Vec<f64> = bounds.upper.iter().map(|&v| limit(v, 1e50)).collect();
    if lower.iter().zip(&upper).any(|(l, u)| l > u) {
        return Err(value("Error: lb > ub in bounds"));
    }
    // The edges of the whole box are about 3^n.
    if !options.sampled && n > 16 && options.points.is_none_or(|p| p >= 1usize << n.min(62)) {
        return Err(value(
            "too many variables to triangulate the whole box: give fewer points than 2^n",
        ));
    }
    let mut search = Search {
        problem,
        options: *options,
        complex: Complex {
            lower,
            upper,
            vertices: Vec::new(),
            index: HashMap::new(),
            valued: 0,
            touched: BTreeSet::new(),
            cells: VecDeque::new(),
            complete: false,
            target: 0,
        },
        minimizers: BTreeSet::new(),
        lowest: None,
        found: HashMap::new(),
        solutions: HashSet::new(),
        minima: Vec::new(),
        nfev: 0,
        points: 0,
        nit: 0,
        sampled: (None, 0),
        homology: 0,
        stop: false,
        started: Instant::now(),
    };
    let unbounded = options.iterations.is_none()
        && options.max_iterations.is_none()
        && options.max_points.is_none()
        && options.max_time.is_none();
    let stop = loop {
        let before = search.complex.vertices.len();
        match options.points {
            more if options.sampled => search.sample(more.unwrap_or(100))?,
            Some(more) => {
                search.complex.refine(before.saturating_add(more));
                search.points = search.points.saturating_add(more);
            }
            None => {
                search.complex.refine_all();
                search.points = search.complex.vertices.len();
            }
        }
        search.evaluate()?;
        if options.minimize_every_iteration {
            search.find_minima()?;
        }
        search.nit += 1;
        search.stopping_criteria();
        if search.stop {
            break ShgoStop::Done;
        }
        if !options.sampled && search.complex.vertices.len() == before {
            break ShgoStop::Exhausted;
        }
        if unbounded && search.complex.vertices.len().max(search.points) >= 100_000 {
            break ShgoStop::TooManyPoints;
        }
    };
    if !options.minimize_every_iteration {
        search.find_minima()?;
    }
    let Search {
        complex,
        mut minima,
        lowest,
        nit,
        nfev,
        points,
        ..
    } = search;
    // NaN last.
    minima
        .sort_by(|a, b| (a.1.partial_cmp(&b.1)).unwrap_or_else(|| a.1.is_nan().cmp(&b.1.is_nan())));
    let lowest = lowest.map(|l| (complex.vertices[l].x.clone(), complex.vertices[l].f));
    Ok(Homology {
        minima,
        lowest,
        nit,
        nfev,
        points,
        stop,
    })
}

/// The next of the `base`-adic numbers, the first digit running fastest; `false` after the last.
fn next_digits(digits: &mut [u8], base: u8) -> bool {
    for d in digits {
        *d += 1;
        if *d < base {
            return true;
        }
        *d = 0;
    }
    false
}
