//! Splines on the sphere: cubic in the colatitude `theta` and the longitude `phi`, with one value and one tangent plane at
//! each pole.

use std::f64::consts::PI;

use numers::Result;

use super::bspline::{Triangle, basis, equations};
use super::ring::Ring;
use super::smoothing::{FitStatus, Knots, Search, TOL, jumps, set_ends};
use super::surface::{AtPoints, Worst, by_panel, grid_values, invalid, search, value_at};
use super::{Points, Rows, Surface, SurfaceFit, SurfaceKnots};

const TURN: f64 = 2.0 * PI;

/// The coefficients of a function of the longitude that has the values of the cosine and the sine at the knots.
struct Circle {
    /// Pairs, one for each coefficient that does not repeat.
    c: Rows<f64>,
}

impl Circle {
    fn new(t: &[f64]) -> Result<Self> {
        let n = t.len() - 7;
        let mut ring = Ring::new(n, 4, 2);
        let mut h = Vec::new();
        for (i, &x) in t[3..3 + n].iter().enumerate() {
            basis(t, 3, x, i + 3, 0, &mut h);
            ring.add(i, h[..3].to_vec(), vec![x.cos(), x.sin()]);
        }
        Ok(Circle { c: ring.solve()? })
    }

    fn count(&self) -> usize {
        self.c.data.len() / 2
    }

    /// Coefficient `k`, the first ones coming again after the last.
    fn at(&self, k: usize) -> [f64; 2] {
        let row = self.c.row(k % self.count());
        [row[0], row[1]]
    }

    /// The sums of the products of coefficients with those of the cosine and of the sine.
    fn times(&self, row: &[f64]) -> [f64; 2] {
        let mut out = [0.0; 2];
        for (k, x) in row.iter().enumerate() {
            let c = self.at(k);
            out[0] += x * c[0];
            out[1] += x * c[1];
        }
        out
    }
}

/// The unknowns of a spline on the sphere in terms of its B-splines: at each pole the value, which is the coefficient of
/// the outermost ones, and two for the slope, by which the next ones differ from it like a cosine and a sine. Then those
/// of the inner ones, `around` for each colatitude.
struct Unknowns {
    /// The numbers of B-splines of the colatitude and of different ones of the longitude.
    rows: usize,
    around: usize,
    circle: Circle,
}

impl Unknowns {
    fn new(t: &[Vec<f64>; 2]) -> Result<Self> {
        Ok(Unknowns {
            rows: t[0].len() - 4,
            around: t[1].len() - 7,
            circle: Circle::new(&t[1])?,
        })
    }

    fn count(&self) -> usize {
        6 + self.around * (self.rows - 4)
    }

    /// The most elements next to each other that an equation has: from four colatitudes, or from five and one longitude.
    fn band(&self) -> usize {
        self.count().min(4 * self.around + 3)
    }

    /// The first unknown that the B-splines from row `i` on need.
    fn first(&self, i: usize) -> usize {
        i.checked_sub(2).map_or(0, |i| 3 + i * self.around)
    }

    /// The equation with `heights` along the colatitudes from row `from` on, and `row` around: the first unknown, and the
    /// elements from there on.
    fn equation(&self, from: usize, heights: &[f64], row: &[f64], by: f64) -> (usize, Vec<f64>) {
        let (n, first) = (self.count(), self.first(from));
        let sum: f64 = row.iter().sum();
        let slope = self.circle.times(row);
        let mut h = vec![0.0; (n - first).min((heights.len() + 1) * self.around + 6)];
        for (i, height) in heights.iter().enumerate() {
            let (i, height) = (from + i, height * by);
            if i == 0 || i == 1 {
                h[0] += height * sum;
            }
            if i == 1 {
                h[1] += height * slope[0];
                h[2] += height * slope[1];
            }
            if i + 2 == self.rows {
                h[n - 3 - first] += height * slope[0];
                h[n - 2 - first] += height * slope[1];
            }
            if i + 2 >= self.rows {
                h[n - 1 - first] += height * sum;
            }
            if i >= 2 && i + 2 < self.rows {
                let to = &mut h[self.first(i) - first..];
                to.iter_mut().zip(row).for_each(|(to, x)| *to += height * x);
            }
        }
        let zeros = h.iter().take_while(|&&h| h == 0.0).count();
        h.drain(..zeros);
        while h.last() == Some(&0.0) {
            h.pop();
        }
        (first + zeros, h)
    }

    /// The coefficients of the products of B-splines.
    fn coefficients(&self, x: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.rows * (self.around + 3));
        let n = x.len();
        for i in 0..self.rows {
            for k in 0..self.around + 3 {
                let [cos, sin] = self.circle.at(k);
                out.push(if i == 0 {
                    x[0]
                } else if i == 1 {
                    x[0] + x[1] * cos + x[2] * sin
                } else if i + 1 == self.rows {
                    x[n - 1]
                } else if i + 2 == self.rows {
                    x[n - 1] + x[n - 3] * cos + x[n - 2] * sin
                } else {
                    x[self.first(i) + k % self.around]
                });
            }
        }
        out
    }
}

/// `row` of the B-splines around, of which those after the last are the first ones again.
fn around(from: usize, row: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for (i, h) in row.iter().enumerate() {
        out[(from + i) % n] += h;
    }
    out
}

/// The best `a + b g(theta)` for the function `g` that rises from 0 to 1 with slopes of 0, as `[a, a + b]`, and the sum of
/// squares that it leaves.
fn two_poles(points: &Points) -> Result<([f64; 2], f64)> {
    let mut triangle = Triangle::new(2, 2, 1)?;
    let mut sum = 0.0;
    for (((theta, z), w), _) in points.x.iter().zip(points.z).zip(points.w).zip(points.y) {
        let rise = 2.0 / PI.powi(3) * theta * theta * (1.5 * PI - theta);
        let left = triangle.add(0, vec![rise * w, (1.0 - rise) * w], vec![z * w]);
        sum += left[0] * left[0];
    }
    // With all points at one colatitude, the value at one pole does not matter.
    let x = triangle.solve_deficient(0.0)?.c;
    Ok(([x[1], x[0]], sum))
}

/// The knots of the colatitude and of the longitude with all that lie outside.
fn all_knots(theta: &[f64], phi: &[f64]) -> [Vec<f64>; 2] {
    let with = |inner: &[f64], end: f64, periodic| {
        let mut t = [&[0.0; 4], inner, &[0.0; 4]].concat();
        set_ends(&mut t, 3, (0.0, end), periodic);
        t
    };
    [with(theta, PI, false), with(phi, TURN, true)]
}

/// The spline on the sphere that fits scattered points, as FITPACK's `sphere` finds it. It is that of
/// [`surface_fit`](super::surface_fit) for the colatitude from 0 to pi and the longitude from 0 to 2 pi, but has a
/// continuous gradient on the whole sphere. Given knots are only those inside.
pub fn sphere_fit(points: Points, knots: SurfaceKnots, eps: f64) -> Result<SurfaceFit> {
    let m = points.check(2, [(0.0, PI), (0.0, TURN)])?;
    if !(eps > 0.0 && eps < 1.0) {
        return Err(invalid());
    }
    let done = |t: [Vec<f64>; 2], c, residual, status, polynomial| {
        Ok(SurfaceFit {
            surface: Surface { t, c, k: [3, 3] },
            residual,
            status,
            polynomial,
        })
    };
    // The knots of the longitude are those below pi, pi, and the same on the other side.
    let (mut theta, mut half) = (vec![PI / 2.0], vec![PI / 2.0]);
    let (mut given, mut smooth, mut polynomial) = (None, None, f64::NAN);
    match knots {
        SurfaceKnots::Given([theta, phi]) => {
            let inside = |t: &[f64], end: f64| {
                t.windows(2).all(|p| p[0] < p[1])
                    && t.first().is_none_or(|&t| t > 0.0)
                    && t.last().is_none_or(|&t| t < end)
            };
            if phi.is_empty() || !inside(&theta, PI) || !inside(&phi, TURN) {
                return Err(invalid());
            }
            given = Some(all_knots(&theta, &phi));
        }
        SurfaceKnots::Smooth { s, most, start } => {
            if s.is_nan() || s < 0.0 || most[0] < 8 || most[1] < 8 {
                return Err(invalid());
            }
            smooth = Some((s, most));
            match start {
                Some((t, sum)) if sum > s && t[1].len() > 8 => {
                    polynomial = sum;
                    theta = t[0][4..t[0].len() - 4].to_vec();
                    half = t[1][4..t[1].len() / 2].to_vec();
                }
                _ => {
                    let ([a, b], sum) = two_poles(&points)?;
                    polynomial = sum;
                    let mut simple = all_knots(&[], &[]);
                    // The longitude has no knots inside and needs none outside.
                    set_ends(&mut simple[1], 3, (0.0, TURN), false);
                    if sum - s < TOL * s {
                        let c = [[a; 8], [b; 8]].concat();
                        return done(simple, c, sum, FitStatus::Polynomial, sum);
                    }
                    if most[0] < 9 || most[1] < 11 {
                        let c = [[a; 8], [b; 8]].concat();
                        return done(simple, c, sum, FitStatus::KnotLimit, sum);
                    }
                }
            }
        }
    }
    let (x, y, z, w) = (points.x, points.y, points.z, points.w);
    let eps = eps.sqrt();
    let mut round = 0;
    let (t, unknowns, triangle, bx, by, fp, s) = loop {
        round += 1;
        let t = given.clone().unwrap_or_else(|| {
            let other = half.iter().map(|t| t + PI);
            let phi: Vec<f64> = (half.iter().copied().chain([PI]).chain(other)).collect();
            all_knots(&theta, &phi)
        });
        let unknowns = Unknowns::new(&t)?;
        let (n, wide) = (unknowns.count(), unknowns.around);
        let bx = AtPoints::new(x, &t[0], 3, 0);
        let by = AtPoints::new(y, &t[1], 3, 0);
        let mut triangle = Triangle::new(n, unknowns.band(), 1)?;
        let mut fp = 0.0;
        for i in by_panel(&bx, &by) {
            let row = around(by.from[i], by.h.row(i), wide);
            let (from, h) = unknowns.equation(bx.from[i], bx.h.row(i), &row, w[i]);
            let left = triangle.add(from, h, vec![z[i] * w[i]]);
            fp += left[0] * left[0];
        }
        let found = triangle.solve_deficient(eps)?;
        fp += found.lost;
        let rank = (found.rank < n).then_some(found.rank);
        let c = unknowns.coefficients(&found.c);
        let accepted = |fp: f64| match rank {
            Some(rank) => FitStatus::Deficient(rank),
            None if fp <= 0.0 => FitStatus::Interpolating,
            None => FitStatus::Smoothed,
        };
        let Some((s, most)) = smooth else {
            return done(t, c, fp.max(0.0), accepted(fp), polynomial);
        };
        let over = fp - s;
        if over.abs() <= TOL * s {
            return done(t, c, fp.max(0.0), accepted(fp), polynomial);
        }
        if over < 0.0 || round > m {
            break (t, unknowns, triangle, bx, by, fp, s);
        }
        if n > m {
            return done(t, c, fp, FitStatus::TooManyCoefficients, polynomial);
        }
        let squares: Vec<f64> = (0..m)
            .map(|i| (w[i] * (z[i] - value_at(&c, wide + 3, &bx, &by, i))).powi(2))
            .collect();
        let pieces = theta.len() + 1;
        let from = if t[0].len() < most[0] { 0 } else { pieces };
        let to = match t[1].len() + 2 <= most[1] {
            true => pieces + wide,
            false => pieces,
        };
        if from >= to {
            return done(t, c, fp, FitStatus::KnotLimit, polynomial);
        }
        // A knot for the longitude and the one opposite are one.
        let folded = |i: usize, at: f64| {
            let i = i - pieces;
            match at >= PI {
                true => (i.saturating_sub(wide / 2), at - PI),
                false => (i, at),
            }
        };
        let ends = |i: usize, at: f64| match i < pieces {
            true => (t[0][3 + i], t[0][4 + i]),
            false => {
                let (i, near) = folded(i, at);
                (t[1][3 + i] + (at - near), t[1][4 + i] + (at - near))
            }
        };
        let sides = [(&bx, x, pieces), (&by, y, wide)];
        match Worst::new(&squares, sides).next(from..to, ends) {
            Some((i, at)) if i < pieces => theta.insert(i, at),
            Some((i, at)) => {
                let (i, at) = folded(i, at);
                half.insert(i, at);
            }
            None => return done(t, c, fp, FitStatus::NoNewKnot, polynomial),
        }
    };
    let (n, wide) = (unknowns.count(), unknowns.around);
    let jumps = [jumps(&t[0], 3), jumps(&t[1], 3)];
    let solve = |p: f64| {
        let mut triangle = triangle.clone();
        // A constant for each colatitude, and a polynomial for each longitude.
        for (from, row) in jumps[1].iter().enumerate() {
            let row = around(from, row, wide);
            for i in 1..unknowns.rows - 1 {
                let (from, h) = unknowns.equation(i, &[1.0], &row, 1.0 / p);
                triangle.add(from, h, vec![0.0]);
            }
        }
        for (from, heights) in jumps[0].iter().enumerate() {
            for k in 0..wide {
                let (from, h) = unknowns.equation(from, heights, &around(k, &[1.0], wide), 1.0 / p);
                triangle.add(from, h, vec![0.0]);
            }
        }
        let found = triangle.solve_deficient(eps)?;
        let c = unknowns.coefficients(&found.c);
        let left = |i: usize| w[i] * (z[i] - value_at(&c, wide + 3, &bx, &by, i));
        let fp = (0..m).map(|i| left(i).powi(2)).sum();
        Ok((c, (found.rank < n).then_some(found.rank), fp))
    };
    let p = n as f64 / triangle.trace();
    let (c, fp, status) = search(s, polynomial, fp, p, solve)?;
    done(t, c, fp, status, polynomial)
}

/// What is known about a spline at a pole.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pole {
    /// The value, if there is one.
    pub value: Option<f64>,
    /// Whether the spline has exactly that value.
    pub exact: bool,
    /// Whether the gradient is continuous there.
    pub smooth: bool,
    /// Whether that gradient is 0.
    pub flat: bool,
}

/// The value at a pole and the slopes towards the longitudes 0 and pi / 2, for the first pole and the last one.
type AtPoles = [f64; 6];

struct SphereGrid<'a> {
    u: &'a [f64],
    v: &'a [f64],
    r: &'a Rows<f64>,
    poles: [Pole; 2],
    /// The estimates of the values at the poles.
    values: [f64; 2],
}

/// For one set of knots, all that does not depend on the data.
struct SphereSystem<'a> {
    grid: &'a SphereGrid<'a>,
    t: [Vec<f64>; 2],
    bu: AtPoints,
    bv: AtPoints,
    circle: Circle,
    /// The jumps for both variables, and what they are divided by.
    jumps: [Vec<Vec<f64>>; 2],
    p: Option<f64>,
}

impl<'a> SphereSystem<'a> {
    fn new(grid: &'a SphereGrid<'a>, t: [Vec<f64>; 2], p: Option<f64>) -> Result<Self> {
        Ok(SphereSystem {
            grid,
            bu: AtPoints::new(grid.u, &t[0], 3, 0),
            bv: AtPoints::new(grid.v, &t[1], 3, 0),
            // Fewer coefficients cannot follow a cosine.
            circle: match t[1].len() - 7 {
                n @ 0..4 => Circle {
                    c: Rows::zeros(n, 2),
                },
                _ => Circle::new(&t[1])?,
            },
            jumps: [jumps(&t[0], 3), jumps(&t[1], 3)],
            t,
            p,
        })
    }

    /// The rows of coefficients that the poles fix, first the outermost: at the first pole and at the last.
    fn fixed(&self, at: &AtPoles) -> [Vec<Vec<f64>>; 2] {
        let (t, n) = (&self.t[0], self.t[1].len() - 4);
        let end = t.len() - 5;
        let thirds = [(t[4] - t[3]) / 3.0, (t[end] - t[end + 1]) / 3.0];
        [0, 1].map(|side| {
            let [value, cos, sin] = [0, 1, 2].map(|i| at[3 * side + i]);
            let mut rows = vec![vec![value; n]];
            if self.grid.poles[side].smooth {
                let slope = |k| {
                    let c = self.circle.at(k);
                    value + thirds[side] * (cos * c[0] + sin * c[1])
                };
                rows.push((0..n).map(slope).collect());
            }
            rows
        })
    }

    /// The values at the poles for which the sum of squares is the least, near `at`: those that are not known. `steps` are
    /// how far the values at the poles may be from there. The sum is a polynomial of degree 2 in them, so its values at a
    /// few points tell all.
    fn best_poles(&self, mut at: AtPoles, steps: [f64; 2], slopes: bool) -> Result<AtPoles> {
        let t = &self.t[0];
        let ends = [t[4] - t[3], t[t.len() - 1] - t[t.len() - 5]];
        let mut free = Vec::new();
        for (side, pole) in self.grid.poles.iter().enumerate() {
            let step = steps[side];
            if step.is_nan() || step <= 0.0 {
                continue;
            }
            if !pole.exact {
                free.push((3 * side, step));
            }
            if pole.smooth && !pole.flat && slopes {
                let step = step * 3.0 / ends[side];
                free.extend([(3 * side + 1, step), (3 * side + 2, step)]);
            }
        }
        let sum = |moves: &[(usize, f64)]| {
            let mut at = at;
            moves.iter().for_each(|&(i, by)| at[i] += by);
            Ok::<_, numers::Error>(self.solve(&at, false)?.1)
        };
        let here = sum(&[])?;
        if here <= 0.0 || free.is_empty() {
            return Ok(at);
        }
        let n = free.len();
        let mut a = vec![vec![0.0; n]; n];
        let mut up = Vec::with_capacity(n);
        let mut slope = Vec::with_capacity(n);
        for (i, &(k, step)) in free.iter().enumerate() {
            let (above, below) = (sum(&[(k, step)])?, sum(&[(k, -step)])?);
            a[i][i] = (above + below - 2.0 * here) / (step * step);
            if a[i][i].is_nan() || a[i][i] <= 0.0 {
                return Ok(at);
            }
            slope.push((below - above) / (2.0 * step));
            for j in 0..i {
                let both = sum(&[(k, step), free[j]])?;
                a[i][j] = (here + both - above - up[j]) / (step * free[j].1);
                a[j][i] = a[i][j];
            }
            up.push(above);
        }
        let mut triangle = Triangle::new(n, n, 1)?;
        for (row, slope) in a.into_iter().zip(slope) {
            triangle.add(0, row, vec![slope]);
        }
        // Values that change nothing stay.
        let moves = triangle.solve_deficient(f64::EPSILON)?.c;
        for ((i, _), by) in free.into_iter().zip(moves) {
            at[i] += by;
        }
        Ok(at)
    }

    /// The coefficients of the spline with these values at the poles, if asked for, and the sum of squares that is the
    /// least for it, with those of the penalty.
    fn solve(&self, at: &AtPoles, wanted: bool) -> Result<(Vec<f64>, f64)> {
        let grid = self.grid;
        let (nu, nv) = (self.t[0].len() - 4, self.t[1].len() - 4);
        let (mv, jv) = (grid.v.len(), &self.jumps[1]);
        let fixed = self.fixed(at);
        // Their values at the longitudes, and their jumps: columns that the equations for the colatitude have besides.
        let smooth = grid.poles.iter().any(|p| p.smooth);
        let penalty = self.p.filter(|_| smooth && !jv.is_empty());
        let width = mv + penalty.map_or(0, |_| jv.len());
        let along = |row: &Vec<f64>| {
            let dot = |from: usize, h: &[f64]| -> f64 {
                h.iter().zip(&row[from..]).map(|(h, c)| h * c).sum()
            };
            let mut out: Vec<f64> = (0..mv)
                .map(|j| dot(self.bv.from[j], self.bv.h.row(j)))
                .collect();
            if let Some(p) = penalty {
                out.extend(jv.iter().enumerate().map(|(j, h)| dot(j, h) / p));
            }
            out
        };
        let known = [0, 1].map(|side| fixed[side].iter().map(along).collect::<Vec<_>>());
        let (low, high) = (known[0].len(), nu - known[1].len());
        let free = high - low;
        let mut sum = 0.0;
        let mut triangle = Triangle::new(free, 5, width)?;
        let mut data = Rows::zeros(grid.u.len(), width);
        for (to, from) in data
            .data
            .chunks_exact_mut(width)
            .zip(grid.r.data.chunks_exact(mv))
        {
            to[..mv].copy_from_slice(from);
        }
        let ones = vec![1.0; grid.u.len().max(mv)];
        let penalty = |axis: usize| self.p.map(|p| (&self.jumps[axis][..], p));
        let t = &self.t[0];
        equations(
            grid.u,
            &data,
            t,
            3,
            &ones[..grid.u.len()],
            penalty(0),
            |from, h, mut rest| {
                let mut left = Vec::with_capacity(h.len());
                for (i, &h) in h.iter().enumerate().map(|(i, h)| (from + i, h)) {
                    let known = if i < low {
                        &known[0][i]
                    } else if i >= high {
                        &known[1][nu - 1 - i]
                    } else {
                        left.push(h);
                        continue;
                    };
                    rest.iter_mut().zip(known).for_each(|(r, x)| *r -= h * x);
                }
                let rest = triangle.add(from.saturating_sub(low), left, rest);
                sum += rest.iter().map(|x| x * x).sum::<f64>();
            },
        )?;
        // Now those for the longitude, whose right-hand sides are the other way round.
        let around = nv - 3;
        let mut ring = Ring::new(around, 5, free);
        let half = triangle.right();
        let side = |j: usize| (0..free).map(|i| half.row(i)[j]).collect::<Vec<f64>>();
        let columns = Rows {
            data: (0..mv).flat_map(side).collect(),
            width: free,
        };
        let mut seen = 0;
        equations(
            grid.v,
            &columns,
            &self.t[1],
            3,
            &ones[..mv],
            penalty(1),
            |from, h, mut rest| {
                if h.len() == 5 {
                    if width > mv {
                        rest = side(mv + seen);
                    }
                    seen += 1;
                }
                let rest = ring.add(from, h, rest);
                sum += rest.iter().map(|x| x * x).sum::<f64>();
            },
        )?;
        for (side, pole) in grid.poles.iter().enumerate() {
            if !pole.exact && pole.value.is_some() {
                sum += (grid.values[side] - at[3 * side]).powi(2);
            }
        }
        if !wanted {
            return Ok((Vec::new(), sum));
        }
        let half = ring.solve()?;
        let turned = Rows {
            data: (0..free)
                .flat_map(|i| (0..around).map(move |j| (i, j)))
                .map(|(i, j)| half.row(j)[i])
                .collect(),
            width: around,
        };
        let inner = triangle.solve_for(turned)?;
        let mut c = Vec::with_capacity(nu * nv);
        fixed[0].iter().for_each(|row| c.extend(row));
        for i in 0..free {
            c.extend((0..nv).map(|j| inner.row(i)[j % around]));
        }
        fixed[1].iter().rev().for_each(|row| c.extend(row));
        Ok((c, sum))
    }
}

/// The spline on the sphere that fits the values `r` on a grid, those along the longitudes `v` next to each other, as
/// FITPACK's `spgrid` finds it: through all values for `s = 0`, or as [`sphere_fit`] does. `u` are colatitudes between the
/// poles, and `poles` is what is known at both. `most` is how many knots there may be.
pub fn sphere_grid_fit(
    [u, v]: [&[f64]; 2],
    r: &[f64],
    poles: [Pole; 2],
    s: f64,
    most: [usize; 2],
) -> Result<SurfaceFit> {
    let (mu, mv) = (u.len(), v.len());
    let rises = |x: &[f64]| x.windows(2).all(|p| p[0] < p[1]);
    let known = |p: &Pole| usize::from(p.value.is_some()) + usize::from(p.smooth && p.flat);
    let least = 4_usize.saturating_sub(poles.iter().map(known).sum()).max(1);
    let smooth = poles.map(|p| usize::from(p.smooth));
    let full = [mu + 6 + smooth[0] + smooth[1], mv + 7];
    let ok = mu >= least
        && mv >= 4
        && r.len() == mu * mv
        && r.iter().all(|r| r.is_finite())
        && poles.iter().all(|p| match p.value {
            Some(x) => x.is_finite(),
            None => !p.exact,
        })
        && poles.iter().all(|p| p.smooth || !p.flat)
        && u[0] > 0.0
        && u[mu - 1] < PI
        && rises(u)
        && (-PI..PI).contains(&v[0])
        && v[mv - 1] < v[0] + TURN
        && rises(v)
        && s >= 0.0
        && most[0] >= 8
        && most[1] >= full[1]
        && (s > 0.0 || most[0] >= full[0]);
    if !ok {
        return Err(invalid());
    }
    let rows = Rows {
        data: r.to_vec(),
        width: mv,
    };
    let mean = |i: usize| rows.row(i).iter().sum::<f64>() / mv as f64;
    let values = [
        poles[0].value.unwrap_or_else(|| mean(0)),
        poles[1].value.unwrap_or_else(|| mean(mu - 1)),
    ];
    let grid = SphereGrid {
        u,
        v,
        r: &rows,
        poles,
        values,
    };
    let mut at = [values[0], 0.0, 0.0, values[1], 0.0, 0.0];
    let ends = [(0.0, PI), (v[0], v[0] + TURN)];
    // What the values at a pole may be off by: the range of the values in some rows next to it.
    let range = |side: usize, rows: std::ops::Range<usize>| {
        let near = r[rows.start * mv..rows.end * mv].iter();
        let (low, high) = near.fold((values[side], values[side]), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
        high - low
    };
    let done = |t: [Vec<f64>; 2], c, residual, status, polynomial| {
        Ok(SurfaceFit {
            surface: Surface { t, c, k: [3, 3] },
            residual,
            status,
            polynomial,
        })
    };
    // The points that may be knots, between two others: the poles count if the spline is smooth there.
    let mut x: Vec<f64> = vec![0.0; smooth[0]];
    x.extend(u);
    x.extend(vec![PI; smooth[1]]);
    let y = [v, &[v[0] + TURN]].concat();
    let mut a = Knots::new(&x, 3, ends[0], false, most[0], None).with_all_inside(&x);
    let mut b = Knots::new(&y, 3, ends[1], true, most[1], None);
    if s == 0.0 {
        a.fill();
        b.fill();
        let exact = poles.map(|p| Pole {
            exact: p.value.is_some(),
            ..p
        });
        let grid = SphereGrid {
            poles: exact,
            ..grid
        };
        let estimated = |p: &Pole| p.value.is_none() || (p.smooth && !p.flat);
        if poles.iter().any(estimated) {
            // With all knots any values at the poles would do, so they come from a fit with fewer.
            let some: Vec<f64> = (2..mu.saturating_sub(2)).step_by(2).map(|i| u[i]).collect();
            let mut t = [&[0.0; 4], &some[..], &[0.0; 4]].concat();
            set_ends(&mut t, 3, ends[0], false);
            let system = SphereSystem::new(&grid, [t, b.t.clone()], None)?;
            let steps = [range(0, 0..mu), range(1, 0..mu)];
            at = system.best_poles(at, [steps[0].max(steps[1]); 2], true)?;
        }
        let system = SphereSystem::new(&grid, [a.t, b.t], None)?;
        let c = system.solve(&at, true)?.0;
        return done(system.t, c, 0.0, FitStatus::Interpolating, f64::NAN);
    }
    // The sums of the squares of what is left, in rows and in columns.
    let left = |c: &[f64], system: &SphereSystem| {
        let mut out = vec![0.0; r.len()];
        grid_values(c, system.t[1].len() - 4, &system.bu, &system.bv, &mut out);
        out.iter_mut()
            .zip(r)
            .for_each(|(s, r)| *s = (r - *s).powi(2));
        let mut cols = vec![0.0; mv + 1];
        let mut rows = vec![0.0; smooth[0]];
        for row in out.chunks_exact(mv) {
            cols.iter_mut().zip(row).for_each(|(c, x)| *c += x);
            rows.push(row.iter().sum());
        }
        let fp: f64 = rows.iter().sum();
        rows.extend(vec![0.0; smooth[1]]);
        (rows, cols, fp)
    };
    let acc = TOL * s;
    let mut polynomial = f64::NAN;
    let (mut before, mut gain, mut last, mut round) = (0.0, [0.0; 2], None, 0);
    let (fp, steps) = loop {
        round += 1;
        let near = |side: usize| {
            let inside = a.inside();
            let count = match side {
                0 => inside[0],
                _ => inside[inside.len() - 1],
            };
            let count = (count + 2 - smooth[side]).clamp(least.min(mu), mu);
            match side {
                0 => range(0, 0..count),
                _ => range(1, mu - count..mu),
            }
        };
        let steps = [near(0), near(1)];
        let system = SphereSystem::new(&grid, [a.t.clone(), b.t.clone()], None)?;
        at = system.best_poles(at, steps, last.is_some())?;
        let c = system.solve(&at, true)?.0;
        let (mut rows, cols, fp) = left(&c, &system);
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
            return done(system.t, c, fp, status, polynomial);
        }
        if over < 0.0 || round > mu + mv {
            break (fp, steps);
        }
        if a.is_full() && b.is_full() {
            return done(system.t, c, 0.0, FitStatus::Interpolating, polynomial);
        }
        let at_limit = [a.is_at_limit(), b.is_at_limit()];
        if at_limit == [true, true] || fp.is_nan() {
            return done(system.t, c, fp, FitStatus::KnotLimit, polynomial);
        }
        // The poles are data too.
        let ends = [0, rows.len() - 1];
        for (side, i) in ends.into_iter().enumerate() {
            if poles[side].value.is_some() && !poles[side].exact {
                rows[i] += (values[side] - at[3 * side]).powi(2);
            }
        }
        if let Some(last) = last {
            gain[last] = before - fp;
        }
        before = fp;
        let plus = [
            a.how_many(over, gain[0], acc),
            match b.is_polynomial() {
                true => 3,
                false => b.how_many(over, gain[1], acc),
            },
        ];
        let second = match at_limit {
            [true, _] => true,
            [_, true] => false,
            _ => last.is_none() || plus[0] > plus[1] || (plus[0] == plus[1] && last == Some(1)),
        };
        last = Some(usize::from(second));
        let added = match second {
            false => a.add(&x, &rows, plus[0], None)?,
            true => b.add(&y, &cols, plus[1], None)?,
        };
        if !added {
            return done(system.t, c, fp, FitStatus::NoNewKnot, polynomial);
        }
    };
    let mut search = Search::new(s, polynomial - s, fp - s);
    let mut p = 1.0;
    let mut rounds = 20;
    loop {
        let system = SphereSystem::new(&grid, [a.t.clone(), b.t.clone()], Some(p))?;
        at = system.best_poles(at, steps, true)?;
        let c = system.solve(&at, true)?.0;
        let fp = left(&c, &system).2;
        rounds -= 1;
        let status = if (fp - s).abs() < acc {
            FitStatus::Smoothed
        } else if rounds == 0 {
            FitStatus::MaxIterations
        } else if let Some(next) = search.next(p, fp - s) {
            p = next;
            continue;
        } else {
            FitStatus::Impossible
        };
        return done(system.t, c, fp, status, polynomial);
    }
}
