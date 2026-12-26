//! Splines of two variables, and those of FITPACK's `surfit` and `regrid`, which choose their knots.

use numers::{Array, Result};

use super::bspline::{BSpline, Triangle, basis, find};
use super::smoothing::{FitStatus, Knots, Search, TOL, jumps};
use super::{Extrapolate, Rows, value, zeros};
use crate::field::store;
use crate::par::for_each;

/// A sum of products of B-splines of two variables.
#[derive(Clone, Debug)]
pub struct Surface {
    /// The knots of both variables.
    pub t: [Vec<f64>; 2],
    /// The coefficients, those along the second variable next to each other.
    pub c: Vec<f64>,
    /// The degrees.
    pub k: [usize; 2],
}

/// The B-splines that are not 0 at some points.
pub(super) struct AtPoints {
    /// The number of the first one.
    pub from: Vec<usize>,
    pub h: Rows<f64>,
}

impl AtPoints {
    /// The derivatives of order `nu` of the B-splines with the knots `t` at `x`, or at the nearest end for `x` outside.
    /// For NaN they are NaN.
    pub fn new(x: &[f64], t: &[f64], k: usize, nu: usize) -> Self {
        let mut h = Rows::zeros(x.len(), k + 1);
        let (low, high) = (t[k], t[t.len() - k - 1]);
        let mut one = Vec::new();
        let from = (x.iter().enumerate())
            .map(|(i, &x)| {
                let Some(at) = find(t, k, x, true) else {
                    h.row_mut(i).fill(f64::NAN);
                    return 0;
                };
                basis(t, k, x.max(low).min(high), at, nu, &mut one);
                h.row_mut(i).copy_from_slice(&one);
                at - k
            })
            .collect();
        AtPoints { from, h }
    }
}

impl Surface {
    /// An error if the sizes do not go together or the knots descend.
    pub fn new(t: [Vec<f64>; 2], c: Vec<f64>, k: [usize; 2]) -> Result<Self> {
        for (t, k) in t.iter().zip(k) {
            if t.len() < 2 * k + 2 || !t.windows(2).all(|p| p[0] <= p[1]) {
                return Err(value("Invalid input data"));
            }
        }
        let out = Surface { t, c, k };
        match out.c.len() == out.size(0) * out.size(1) {
            true => Ok(out),
            false => Err(value("Invalid input data")),
        }
    }

    /// The number of coefficients along an axis.
    pub fn size(&self, axis: usize) -> usize {
        self.t[axis].len() - self.k[axis] - 1
    }

    fn at_points(&self, axis: usize, x: &[f64], nu: usize) -> AtPoints {
        AtPoints::new(x, &self.t[axis], self.k[axis], nu)
    }

    /// The derivatives of the orders `nu` at the points of the grid of `x` and `y`, along `y` first. Points outside count
    /// as the nearest ones of the rectangle.
    pub fn on_grid(&self, x: &[f64], y: &[f64], nu: [usize; 2]) -> Result<Vec<f64>> {
        let mut out = zeros(x.len(), y.len())?;
        if !out.is_empty() {
            let (bx, by) = (self.at_points(0, x, nu[0]), self.at_points(1, y, nu[1]));
            grid_values(&self.c, self.size(1), &bx, &by, &mut out);
        }
        Ok(out)
    }

    /// The same at the points with the coordinates `x` and `y`.
    pub fn at(&self, x: &[f64], y: &[f64], nu: [usize; 2]) -> Vec<f64> {
        const PIECE: usize = 1024;
        let mut out = vec![0.0; x.len().min(y.len())];
        let work = out.len() * 128;
        for_each(out.chunks_mut(PIECE).collect(), work, |i, out| {
            let piece = i * PIECE..i * PIECE + out.len();
            let bx = self.at_points(0, &x[piece.clone()], nu[0]);
            let by = self.at_points(1, &y[piece], nu[1]);
            for (i, out) in out.iter_mut().enumerate() {
                *out = value_at(&self.c, self.size(1), &bx, &by, i);
            }
        });
        out
    }

    /// The integral over the rectangle of the ranges `x` and `y`. The spline is 0 outside its own.
    pub fn integral(&self, x: (f64, f64), y: (f64, f64)) -> Result<f64> {
        let c = store(self.c.clone(), &[self.size(0), self.size(1)])?;
        let over = |axis: usize, c: Array, (a, b): (f64, f64)| {
            let (t, k) = (self.t[axis].clone(), self.k[axis]);
            BSpline { t, c, k }.integrate(a, b, Extrapolate::No)
        };
        let inner = over(0, c, x)?;
        Ok(over(1, inner, y)?.to_vec::<f64>().expect("real numbers")[0])
    }
}

pub(super) fn value_at(c: &[f64], n: usize, bx: &AtPoints, by: &AtPoints, i: usize) -> f64 {
    let mut sum = 0.0;
    for (a, hx) in bx.h.row(i).iter().enumerate() {
        let c = &c[(bx.from[i] + a) * n + by.from[i]..];
        sum += hx * by.h.row(i).iter().zip(c).map(|(h, c)| h * c).sum::<f64>();
    }
    sum
}

pub(super) fn grid_values(c: &[f64], n: usize, bx: &AtPoints, by: &AtPoints, out: &mut [f64]) {
    let my = by.from.len();
    let work = out.len() * 16;
    for_each(out.chunks_mut(my).collect(), work, |i, out| {
        let mut line = vec![0.0; n];
        for (a, hx) in bx.h.row(i).iter().enumerate() {
            let c = &c[(bx.from[i] + a) * n..];
            line.iter_mut().zip(c).for_each(|(l, c)| *l += hx * c);
        }
        for (j, out) in out.iter_mut().enumerate() {
            let line = &line[by.from[j]..];
            *out = by.h.row(j).iter().zip(line).map(|(h, l)| h * l).sum();
        }
    });
}

/// Which knots a fit has.
#[derive(Clone, Debug)]
pub enum SurfaceKnots {
    /// These, for both variables.
    Given([Vec<f64>; 2]),
    /// As few as possible for the sum of squares `s`.
    Smooth {
        /// The weighted sum of squares of what the spline may leave.
        s: f64,
        /// How many knots there may be for each variable.
        most: [usize; 2],
        /// Knots to start from and the sum of squares of the polynomial: those of an earlier fit of the same data.
        start: Option<([Vec<f64>; 2], f64)>,
    },
}

/// What [`surface_fit`] and the other fits of two variables found.
#[derive(Clone, Debug)]
pub struct SurfaceFit {
    /// The spline.
    pub surface: Surface,
    /// The weighted sum of squares of what is left of the data.
    pub residual: f64,
    /// How the search ended.
    pub status: FitStatus,
    /// The sum of squares of the best polynomial, if it was fitted.
    pub polynomial: f64,
}

/// Points in the plane with values and weights.
#[derive(Clone, Copy, Debug)]
pub struct Points<'a> {
    /// The first coordinates.
    pub x: &'a [f64],
    /// The second coordinates.
    pub y: &'a [f64],
    /// The values.
    pub z: &'a [f64],
    /// The weights, above 0.
    pub w: &'a [f64],
}

impl Points<'_> {
    /// An error for other sizes, weights that are not above 0, and points outside of the ranges.
    pub(super) fn check(&self, least: usize, ranges: [(f64, f64); 2]) -> Result<usize> {
        let m = self.x.len();
        let within =
            |x: &[f64], (a, b): (f64, f64)| x.len() == m && x.iter().all(|&x| x >= a && x <= b);
        let ok = m >= least
            && within(self.x, ranges[0])
            && within(self.y, ranges[1])
            && within(self.z, (f64::MIN, f64::MAX))
            && within(self.w, (f64::MIN_POSITIVE * f64::EPSILON, f64::MAX));
        ok.then_some(m).ok_or_else(invalid)
    }
}

pub(super) fn invalid() -> numers::Error {
    value("Error on input data")
}

/// One of the two variables of a fit.
struct Side {
    x: Vec<f64>,
    t: Vec<f64>,
    k: usize,
    most: usize,
}

impl Side {
    fn count(&self) -> usize {
        self.t.len() - self.k - 1
    }

    fn pieces(&self) -> usize {
        self.t.len() - 2 * self.k - 1
    }
}

/// For each piece of the knots of both variables, one after the other, the sum of the squares of the points there, and the
/// mean of their coordinates with these as weights.
pub(super) struct Worst {
    parts: Vec<f64>,
    at: Vec<f64>,
}

impl Worst {
    pub fn new(squares: &[f64], sides: [(&AtPoints, &[f64], usize); 2]) -> Self {
        let mut parts = vec![0.0; sides[0].2 + sides[1].2];
        let mut at = parts.clone();
        let mut before = 0;
        for (b, x, pieces) in sides {
            for ((&piece, &x), &square) in b.from.iter().zip(x).zip(squares) {
                parts[before + piece] += square;
                at[before + piece] += square * x;
            }
            before += pieces;
        }
        at.iter_mut().zip(&parts).for_each(|(at, part)| *at /= part);
        Worst { parts, at }
    }

    /// The position for a new knot and its piece, the worst one of the range where it is not near a knot. `ends` are those
    /// of a piece.
    pub fn next(
        &mut self,
        among: std::ops::Range<usize>,
        ends: impl Fn(usize, f64) -> (f64, f64),
    ) -> Option<(usize, f64)> {
        loop {
            let mut worst = None;
            let mut most = 0.0;
            for i in among.clone() {
                if self.parts[i] > most {
                    (worst, most) = (Some(i), self.parts[i]);
                }
            }
            let i = worst?;
            self.parts[i] = 0.0;
            let (a, b) = ends(i, self.at[i]);
            let (left, right) = (self.at[i] - a, b - self.at[i]);
            if left > 0.0 && right > 0.0 && right <= 10.0 * left && left <= 10.0 * right {
                return Some((i, self.at[i]));
            }
        }
    }
}

/// The part of a fit of scattered points that searches for the smoothness: `solve(p)` gives the coefficients, the rank if
/// it is not full, and the sum of squares.
pub(super) fn search<C>(
    s: f64,
    polynomial: f64,
    least: f64,
    mut p: f64,
    solve: impl Fn(f64) -> Result<(C, Option<usize>, f64)>,
) -> Result<(C, f64, FitStatus)> {
    let mut search = Search::new(s, polynomial - s, least - s);
    let mut left = 20;
    loop {
        let (c, rank, fp) = solve(p)?;
        left -= 1;
        if (fp - s).abs() <= TOL * s {
            let status = rank.map_or(FitStatus::Smoothed, FitStatus::Deficient);
            return Ok((c, fp, status));
        }
        if left == 0 {
            return Ok((c, fp, FitStatus::MaxIterations));
        }
        p = match search.next(p, fp - s) {
            Some(p) => p,
            None => return Ok((c, fp, FitStatus::Impossible)),
        };
    }
}

/// The points in the order of the pieces of both variables that they are in.
pub(super) fn by_panel(bx: &AtPoints, by: &AtPoints) -> Vec<usize> {
    let mut order: Vec<usize> = (0..bx.from.len()).rev().collect();
    order.sort_by_key(|&i| (bx.from[i], by.from[i]));
    order
}

/// A row of [`jumps`] over `p`, with its elements `stride` apart.
fn spread(row: &[f64], stride: usize, p: f64) -> Vec<f64> {
    let mut h = vec![0.0; (row.len() - 1) * stride + 1];
    h.iter_mut()
        .step_by(stride)
        .zip(row)
        .for_each(|(h, b)| *h = b / p);
    h
}

/// The spline with the degrees `k` on a rectangle that fits scattered points, as FITPACK's `surfit` finds it: the
/// least-squares one with given knots, or the one with as few knots as it finds, and derivatives as smooth as can be, that
/// leaves a weighted sum of squares of `s`.
///
/// Coefficients that the points do not determine are the smallest possible. They are those whose diagonal element in the
/// triangle of the equations is below the root of `eps`, relative to the largest.
///
/// ```
/// use sciers::interpolate::{Points, SurfaceKnots, surface_fit};
///
/// let x: Vec<f64> = (0..100).map(|i| f64::from(i % 10)).collect();
/// let y: Vec<f64> = (0..100).map(|i| f64::from(i / 10)).collect();
/// let z: Vec<f64> = x.iter().zip(&y).map(|(x, y)| x * x - y).collect();
/// let w = vec![1.0; 100];
/// let points = Points { x: &x, y: &y, z: &z, w: &w };
/// let knots = SurfaceKnots::Smooth { s: 0.1, most: [15, 15], start: None };
/// let fit = surface_fit(points, [(0.0, 9.0), (0.0, 9.0)], [3, 3], knots, 1e-16)?;
/// let v = fit.surface.at(&[2.5], &[4.5], [0, 0])[0];
/// assert!((v - 1.75).abs() < 1e-6);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn surface_fit(
    points: Points,
    ranges: [(f64, f64); 2],
    k: [usize; 2],
    knots: SurfaceKnots,
    eps: f64,
) -> Result<SurfaceFit> {
    let ordered = ranges.iter().all(|(a, b)| a < b && (b - a).is_finite());
    if k.iter().any(|k| !(1..=5).contains(k)) || !(eps > 0.0 && eps < 1.0) || !ordered {
        return Err(invalid());
    }
    let m = points.check((k[0] + 1) * (k[1] + 1), ranges)?;
    let simple =
        || [0, 1].map(|i| [vec![ranges[i].0; k[i] + 1], vec![ranges[i].1; k[i] + 1]].concat());
    let (t, smooth, mut polynomial) = match knots {
        SurfaceKnots::Given(t) => {
            for ((t, k), (a, b)) in t.iter().zip(k).zip(ranges) {
                let ends = t.len() >= 2 * k + 2 && t[k] == a && t[t.len() - k - 1] == b;
                if !ends || !t[k..t.len() - k].windows(2).all(|p| p[0] < p[1]) {
                    return Err(invalid());
                }
            }
            (t, None, f64::NAN)
        }
        SurfaceKnots::Smooth { s, most, start } => {
            if s.is_nan() || s < 0.0 || most[0] < 2 * k[0] + 2 || most[1] < 2 * k[1] + 2 {
                return Err(invalid());
            }
            match start {
                Some((t, polynomial)) if polynomial > s => (t, Some((s, most)), polynomial),
                _ => (simple(), Some((s, most)), f64::NAN),
            }
        }
    };
    let most = smooth.map_or([usize::MAX; 2], |(_, most)| most);
    let [tx, ty] = t;
    let mut a = Side {
        x: points.x.to_vec(),
        t: tx,
        k: k[0],
        most: most[0],
    };
    let mut b = Side {
        x: points.y.to_vec(),
        t: ty,
        k: k[1],
        most: most[1],
    };
    let (z, w) = (points.z, points.w);
    let eps = eps.sqrt();
    let mut swapped = false;
    let done = |a: Side, b: Side, swapped: bool, c: Vec<f64>, residual, status, polynomial| {
        let (nx, ny) = (a.count(), b.count());
        let (a, b, c) = match swapped {
            true => {
                let at = (0..ny).flat_map(|j| (0..nx).map(move |i| i * ny + j));
                (b, a, at.map(|i| c[i]).collect())
            }
            false => (a, b, c),
        };
        let surface = Surface {
            t: [a.t, b.t],
            c,
            k: [a.k, b.k],
        };
        SurfaceFit {
            surface,
            residual,
            status,
            polynomial,
        }
    };
    let mut round = 0;
    let (triangle, bx, by, fp, s) = loop {
        round += 1;
        // The variable that gives the narrower band goes first.
        if a.k * b.count() + b.k > b.k * a.count() + a.k {
            std::mem::swap(&mut a, &mut b);
            swapped = !swapped;
        }
        let (nx, ny) = (a.count(), b.count());
        let bx = AtPoints::new(&a.x, &a.t, a.k, 0);
        let by = AtPoints::new(&b.x, &b.t, b.k, 0);
        let band = a.k * ny + b.k + 1;
        let mut triangle = Triangle::new(nx * ny, band, 1)?;
        let mut fp = 0.0;
        for i in by_panel(&bx, &by) {
            let mut h = vec![0.0; band];
            for (hx, h) in bx.h.row(i).iter().zip(h.chunks_mut(ny)) {
                h.iter_mut()
                    .zip(by.h.row(i))
                    .for_each(|(h, hy)| *h = hx * hy * w[i]);
            }
            let left = triangle.add(bx.from[i] * ny + by.from[i], h, vec![z[i] * w[i]]);
            fp += left[0] * left[0];
        }
        let found = triangle.solve_deficient(eps)?;
        fp += found.lost;
        let c = found.c;
        let rank = (found.rank < nx * ny).then_some(found.rank);
        let first = a.pieces() == 1 && b.pieces() == 1;
        let best = rank.map_or(FitStatus::Smoothed, FitStatus::Deficient);
        let Some((s, _)) = smooth else {
            return Ok(done(a, b, swapped, c, fp, best, polynomial));
        };
        if first {
            polynomial = fp;
        }
        let over = fp - s;
        if over.abs() <= TOL * s {
            let status = match rank {
                Some(rank) => FitStatus::Deficient(rank),
                None if fp <= 0.0 => FitStatus::Interpolating,
                None if first => FitStatus::Polynomial,
                None => FitStatus::Smoothed,
            };
            return Ok(done(a, b, swapped, c, fp.max(0.0), status, polynomial));
        }
        if over < 0.0 && first {
            return Ok(done(
                a,
                b,
                swapped,
                c,
                fp,
                FitStatus::Polynomial,
                polynomial,
            ));
        }
        if over < 0.0 || round > m {
            break (triangle, bx, by, fp, s);
        }
        if nx * ny > m {
            let status = FitStatus::TooManyCoefficients;
            return Ok(done(a, b, swapped, c, fp, status, polynomial));
        }
        let squares: Vec<f64> = (0..m)
            .map(|i| (w[i] * (z[i] - value_at(&c, ny, &bx, &by, i))).powi(2))
            .collect();
        let pieces = a.pieces();
        let from = if a.t.len() >= a.most { pieces } else { 0 };
        let to = if b.t.len() >= b.most {
            pieces
        } else {
            pieces + b.pieces()
        };
        if from >= to {
            let status = FitStatus::KnotLimit;
            return Ok(done(a, b, swapped, c, fp, status, polynomial));
        }
        let sides = [(&bx, &a.x[..], pieces), (&by, &b.x[..], b.pieces())];
        let ends = |i: usize, _| {
            let (side, i) = if i < pieces {
                (&a, i)
            } else {
                (&b, i - pieces)
            };
            (side.t[side.k + i], side.t[side.k + i + 1])
        };
        match Worst::new(&squares, sides).next(from..to, ends) {
            Some((i, at)) if i < pieces => a.t.insert(a.k + 1 + i, at),
            Some((i, at)) => b.t.insert(b.k + 1 + i - pieces, at),
            None => {
                let status = FitStatus::NoNewKnot;
                return Ok(done(a, b, swapped, c, fp, status, polynomial));
            }
        }
    };
    let (nx, ny) = (a.count(), b.count());
    let (rows_x, rows_y) = (jumps(&a.t, a.k), jumps(&b.t, b.k));
    let band = (a.k + 1) * ny + 1;
    let wide = triangle.widened(band)?;
    let solve = |p: f64| {
        let mut triangle = wide.clone();
        // For each value of one variable, a polynomial of the other.
        for (from, row) in rows_y.iter().enumerate() {
            for i in 0..nx {
                triangle.add(i * ny + from, spread(row, 1, p), vec![0.0]);
            }
        }
        for (from, row) in rows_x.iter().enumerate() {
            for j in 0..ny {
                triangle.add(from * ny + j, spread(row, ny, p), vec![0.0]);
            }
        }
        let found = triangle.solve_deficient(eps)?;
        let squares = (0..m).map(|i| (w[i] * (z[i] - value_at(&found.c, ny, &bx, &by, i))).powi(2));
        let fp = squares.sum();
        let rank = (found.rank < nx * ny).then_some(found.rank);
        Ok((found.c, rank, fp))
    };
    let p = (nx * ny) as f64 / triangle.trace();
    let (c, fp, status) = search(s, polynomial, fp, p, solve)?;
    Ok(done(a, b, swapped, c, fp, status, polynomial))
}

/// What the fit on a grid has for one set of knots.
struct GridFit {
    /// The coefficients.
    c: Vec<f64>,
    /// The sums of the squares of what is left in the rows and in the columns.
    rows: Vec<f64>,
    cols: Vec<f64>,
}

fn transposed(a: &Rows<f64>) -> Rows<f64> {
    let n = a.data.len() / a.width.max(1);
    let mut out = Rows::zeros(a.width, n);
    // In blocks, as each step goes to another line of the cache.
    for (block, rows) in a.data.chunks(a.width * 16).enumerate() {
        for j in 0..a.width {
            let to = &mut out.data[j * n + block * 16..];
            for (to, row) in to.iter_mut().zip(rows.chunks_exact(a.width)) {
                *to = row[j];
            }
        }
    }
    out
}

/// The spline with the degrees `k` on a rectangle that fits the values `z` on a grid, `(x, y)` with those along `y` next to
/// each other, as FITPACK's `regrid` finds it: through all values for `s = 0`, or as [`surface_fit`] does. `most` is how
/// many knots there may be, and `max_iter` how many steps the search for the smoothness may take.
pub fn grid_fit(
    [x, y]: [&[f64]; 2],
    z: &[f64],
    ranges: [(f64, f64); 2],
    k: [usize; 2],
    s: f64,
    most: [usize; 2],
    max_iter: usize,
) -> Result<SurfaceFit> {
    let sides = [(x, 0), (y, 1)];
    let ok = sides.iter().all(|&(x, i)| {
        let (a, b) = ranges[i];
        (1..=5).contains(&k[i])
            && x.len() > k[i]
            && x.windows(2).all(|p| p[0] < p[1])
            && a <= x[0]
            && x[x.len() - 1] <= b
            && (b - a).is_finite()
            && most[i] >= 2 * k[i] + 2
    });
    if !ok
        || s.is_nan()
        || s < 0.0
        || z.len() != x.len() * y.len()
        || z.iter().any(|z| !z.is_finite())
    {
        return Err(invalid());
    }
    let (mx, my) = (x.len(), y.len());
    let data = Rows {
        data: z.to_vec(),
        width: my,
    };
    let ones = vec![1.0; mx.max(my)];
    let solve = |a: &Knots, b: &Knots, p: Option<f64>| {
        let (jx, jy) = (jumps(&a.t, a.k), jumps(&b.t, b.k));
        // With equations for one variable after the other: those for `x` have a right-hand side for each `y`.
        let one = |x: &[f64], z: &Rows<f64>, knots: &Knots, jumps: &[Vec<f64>]| {
            let extra = usize::from(p.is_some());
            let penalty = p.map(|p| (jumps, p));
            let (k, w) = (knots.k, &ones[..x.len()]);
            Triangle::fit(x, z, &knots.t, k, w, k + 1 + extra, penalty)?.solve()
        };
        let half = transposed(&one(x, &data, a, &jx)?);
        let c = transposed(&one(y, &half, b, &jy)?);
        let bx = AtPoints::new(x, &a.t, a.k, 0);
        let by = AtPoints::new(y, &b.t, b.k, 0);
        let mut left = vec![0.0; z.len()];
        grid_values(&c.data, c.width, &bx, &by, &mut left);
        left.iter_mut()
            .zip(z)
            .for_each(|(s, z)| *s = (z - *s).powi(2));
        let mut cols = vec![0.0; my];
        let rows: Vec<f64> = left
            .chunks_exact(my)
            .map(|row| {
                cols.iter_mut().zip(row).for_each(|(c, x)| *c += x);
                row.iter().sum()
            })
            .collect();
        let fp: f64 = rows.iter().sum();
        let c = c.data;
        Ok::<_, numers::Error>((GridFit { c, rows, cols }, fp))
    };
    let start = |i: usize, x: &[f64]| {
        let mut knots = Knots::new(x, k[i], ranges[i], false, most[i], None);
        (s > 0.0 || knots.fill()).then_some(knots)
    };
    let (Some(mut a), Some(mut b)) = (start(0, x), start(1, y)) else {
        return Err(value(
            "the spline through all points needs more knots than allowed",
        ));
    };
    let mut polynomial = f64::NAN;
    let done = |a: Knots, b: Knots, c: Vec<f64>, residual, status, polynomial| {
        let k = [a.k, b.k];
        let t = [a.t, b.t];
        SurfaceFit {
            surface: Surface { t, c, k },
            residual,
            status,
            polynomial,
        }
    };
    let acc = TOL * s;
    // What the last knots of each variable took away, and which variable that was.
    let (mut before, mut gain, mut last) = (0.0, [0.0; 2], None);
    let fp = loop {
        let (fit, fp) = solve(&a, &b, None)?;
        let first = a.is_polynomial() && b.is_polynomial();
        if first {
            polynomial = fp;
        }
        let over = fp - s;
        if over.abs() < acc || (first && over < 0.0) {
            let status = match first {
                true => FitStatus::Polynomial,
                false => FitStatus::Smoothed,
            };
            return Ok(done(a, b, fit.c, fp, status, polynomial));
        }
        if over < 0.0 {
            break fp;
        }
        if a.is_full() && b.is_full() {
            let status = FitStatus::Interpolating;
            return Ok(done(a, b, fit.c, 0.0, status, polynomial));
        }
        let at_limit = [a.is_at_limit(), b.is_at_limit()];
        if at_limit == [true, true] || fp.is_nan() {
            let status = FitStatus::KnotLimit;
            return Ok(done(a, b, fit.c, fp, status, polynomial));
        }
        if let Some(last) = last {
            gain[last] = before - fp;
        }
        before = fp;
        let plus = [
            a.how_many(over, gain[0], acc),
            b.how_many(over, gain[1], acc),
        ];
        let second = match plus[0].cmp(&plus[1]) {
            _ if at_limit[0] => true,
            _ if at_limit[1] => false,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => last == Some(0),
            std::cmp::Ordering::Greater => true,
        };
        last = Some(usize::from(second));
        let (knots, x, squares, plus) = match second {
            false => (&mut a, x, &fit.rows, plus[0]),
            true => (&mut b, y, &fit.cols, plus[1]),
        };
        if !knots.add(x, squares, plus, None)? {
            let status = FitStatus::NoNewKnot;
            return Ok(done(a, b, fit.c, fp, status, polynomial));
        }
    };
    let mut search = Search::new(s, polynomial - s, fp - s);
    let mut p = 1.0;
    let mut left = max_iter.max(1);
    loop {
        let (fit, fp) = solve(&a, &b, Some(p))?;
        left -= 1;
        let status = if (fp - s).abs() < acc {
            FitStatus::Smoothed
        } else if left == 0 {
            FitStatus::MaxIterations
        } else if let Some(next) = search.next(p, fp - s) {
            p = next;
            continue;
        } else {
            FitStatus::Impossible
        };
        return Ok(done(a, b, fit.c, fp, status, polynomial));
    }
}
