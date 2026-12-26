//! Splines that need not go through the points: that of FITPACK's `curfit`, which chooses the knots,
//! and the one that penalizes the second derivative.

use faer::MatMut;
use numers::{Array, Error, Result};

use super::bspline::{BSpline, Penalty, Triangle, basis, equations, find, not_a_knot};
use super::ring::Ring;
use super::{Rows, value, vector};
use crate::field::store;
use crate::linalg::Trans;
use crate::linalg::factor::BandLu;
use crate::optimize::bounded;

/// How a fit such as [`smooth_fit`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitStatus {
    /// The sum of squares is that asked for, or the least one for given knots.
    Smoothed,
    /// The spline goes through all points.
    Interpolating,
    /// The spline is one polynomial, the best one.
    Polynomial,
    /// The points do not determine the spline: the rank of the equations. Of all best solutions, this is the smallest.
    Deficient(usize),
    /// The sum of squares needs more knots than are allowed.
    KnotLimit,
    /// The search for the smoothness broke off: the sum of squares is too small to reach.
    Impossible,
    /// Too many iterations.
    MaxIterations,
    /// The sum of squares needs more coefficients than there are points.
    TooManyCoefficients,
    /// The sum of squares needs a knot where there is one already.
    NoNewKnot,
}

impl FitStatus {
    /// FITPACK's number `ier` for it.
    pub fn code(self) -> i64 {
        match self {
            FitStatus::Smoothed => 0,
            FitStatus::Interpolating => -1,
            FitStatus::Polynomial => -2,
            FitStatus::Deficient(rank) => -(rank as i64),
            FitStatus::KnotLimit => 1,
            FitStatus::Impossible => 2,
            FitStatus::MaxIterations => 3,
            FitStatus::TooManyCoefficients => 4,
            FitStatus::NoNewKnot => 5,
        }
    }
}

/// What a fit misses its sum of squares by, relative to that.
pub(super) const TOL: f64 = 0.001;

/// The search for the divisor `p` of the jumps with which a fit leaves the sum of squares `s`. That sum falls from the one
/// of the polynomial, for `p = 0`, to the one of the least-squares spline, for an infinite `p`.
pub(super) struct Search {
    acc: f64,
    /// Points on both sides of the solution, with what the sum of squares there is above `s`.
    low: (f64, f64),
    high: (f64, f64),
    found: (bool, bool),
}

impl Search {
    /// From how much the polynomial and the least-squares spline leave more than `s`.
    pub fn new(s: f64, polynomial: f64, least: f64) -> Self {
        Search {
            acc: TOL * s,
            low: (0.0, polynomial),
            high: (f64::INFINITY, least),
            found: (false, false),
        }
    }

    /// The next `p`, after one with which the fit leaves `over` more than `s`. `None` if that is not between the others.
    pub fn next(&mut self, p: f64, over: f64) -> Option<f64> {
        let at = (p, over);
        if !self.found.1 {
            if over - self.high.1 <= self.acc {
                self.high = at;
                let p = p * 0.04;
                return Some(if p <= self.low.0 {
                    self.low.0 * 0.9 + at.0 * 0.1
                } else {
                    p
                });
            }
            self.found.1 = over < 0.0;
        }
        if !self.found.0 {
            if self.low.1 - over <= self.acc {
                self.low = at;
                let p = p / 0.04;
                return Some(if p >= self.high.0 {
                    at.0 * 0.1 + self.high.0 * 0.9
                } else {
                    p
                });
            }
            self.found.0 = over > 0.0;
        }
        let ((p1, f1), (p2, f2), (p3, f3)) = (self.low, at, self.high);
        if !(f2 < f1 && f2 > f3) {
            return None;
        }
        // Where the rational function through the three points is 0.
        let (h1, h2, h3) = (f1 * (f2 - f3), f2 * (f3 - f1), f3 * (f1 - f2));
        if f2 < 0.0 {
            self.high = at;
        } else {
            self.low = at;
        }
        Some(match p3.is_infinite() {
            true => -(p2 * h1 + p1 * h2) / h3,
            false => -(p1 * p2 * h3 + p2 * p3 * h1 + p1 * p3 * h2) / (p1 * h1 + p2 * h2 + p3 * h3),
        })
    }
}

/// The knots of a spline of one variable, to which points of the data are added where the fit is the worst.
#[derive(Clone)]
pub(super) struct Knots {
    pub t: Vec<f64>,
    pub k: usize,
    /// The knots that there are for a spline through all points.
    full: Vec<f64>,
    periodic: bool,
    /// Whether the first knot is the point in the middle of all, the last one counting twice.
    pub middle: bool,
    /// The points strictly inside each piece.
    inside: Vec<usize>,
    /// How many were added the last time.
    plus: usize,
    /// How many knots there may be.
    most: usize,
}

/// What a new fit with these knots leaves at each point, squared.
type Squares<'a> = &'a mut dyn FnMut(&[f64]) -> Result<Vec<f64>>;

impl Knots {
    /// Those of a polynomial on the interval `ends`, or `start` with the number that was added last.
    pub fn new(
        x: &[f64],
        k: usize,
        ends: (f64, f64),
        periodic: bool,
        most: usize,
        start: Option<(&[f64], usize)>,
    ) -> Self {
        let m = x.len();
        let mut full = vec![0.0; k + 1];
        match periodic {
            true if k % 2 == 1 => full.extend(&x[1..m - 1]),
            true => full.extend(x[..m - 1].windows(2).map(|p| (p[0] + p[1]) / 2.0)),
            false => full = not_a_knot(x, k),
        }
        full.resize(if periodic { m + 2 * k } else { m + k + 1 }, 0.0);
        set_ends(&mut full, k, ends, periodic);
        let (mut t, plus) = start.map_or((vec![0.0; 2 * k + 2], 0), |(t, plus)| (t.to_vec(), plus));
        set_ends(&mut t, k, ends, periodic);
        let inner = &t[k + 1..t.len() - k - 1];
        let mut inside = vec![0];
        for &x in &x[1..m - 1] {
            match inner.get(inside.len() - 1) {
                Some(&t) if x >= t => inside.push(0),
                _ => *inside.last_mut().expect("not empty") += 1,
            }
        }
        inside.resize(inner.len() + 1, 0);
        Knots {
            t,
            k,
            full,
            periodic,
            middle: false,
            inside,
            plus,
            most,
        }
    }

    /// The same, but the spline through all points is one with knots at all of them that lie inside.
    pub fn with_all_inside(mut self, x: &[f64]) -> Self {
        let (from, to) = (self.t[self.k], self.t[self.t.len() - self.k - 1]);
        let ends = [from, to].map(|x| vec![x; self.k + 1]);
        self.full = [&ends[0], &x[1..x.len() - 1], &ends[1]].concat();
        self
    }

    pub fn inside(&self) -> &[usize] {
        &self.inside
    }

    pub fn is_polynomial(&self) -> bool {
        self.t.len() == 2 * self.k + 2
    }

    /// Whether these are as many knots as a spline through all points has.
    pub fn is_full(&self) -> bool {
        self.t.len() >= self.full.len()
    }

    pub fn is_at_limit(&self) -> bool {
        self.t.len() >= self.most.min(self.full.len())
    }

    /// Takes as many knots as there can be, those of the spline through all points. `false` if that is not allowed.
    pub fn fill(&mut self) -> bool {
        self.t.clone_from(&self.full);
        self.t.len() <= self.most
    }

    /// How many knots to add when `over` is left too much and the last ones took away `gain`.
    pub fn how_many(&self, over: f64, gain: f64, acc: f64) -> usize {
        if self.is_polynomial() {
            return 1;
        }
        let guess = match gain > acc {
            true => (self.plus as f64 * over / gain) as usize,
            false => self.plus * 2,
        };
        (self.plus * 2).min(guess.max(self.plus / 2).max(1))
    }

    /// Adds `plus` knots, given what the fit leaves at each point. With each knot, what is left in a piece is taken to
    /// divide as the points do, or `again` tells what is left with it. `false` if there is no place for even one knot.
    pub fn add(
        &mut self,
        x: &[f64],
        squares: &[f64],
        plus: usize,
        mut again: Option<Squares>,
    ) -> Result<bool> {
        let (k, before) = (self.k, self.t.len());
        let ends = (self.t[k], self.t[before - k - 1]);
        self.plus = plus;
        let first = self.middle && self.is_polynomial();
        let mut parts = self.parts(x, squares);
        for left in (0..plus).rev() {
            if self.t.len() >= self.most {
                break;
            }
            // The point in the middle of the piece that is the worst becomes a knot.
            let mut worst: Option<(usize, usize)> = None;
            let mut begin = 0;
            for (i, &count) in self.inside.iter().enumerate() {
                if count > 0 && parts[i] > worst.map_or(0.0, |(w, _)| parts[w]) {
                    worst = Some((i, begin));
                }
                begin += count + 1;
            }
            let Some((i, begin)) = worst else { break };
            let count = self.inside[i];
            let below = match first {
                true => (count - 1) / 2,
                false => count / 2,
            };
            self.t.insert(k + 1 + i, x[begin + below + 1]);
            let above = count - below - 1;
            let (whole, all) = (parts[i], count as f64);
            self.inside[i] = below;
            self.inside.insert(i + 1, above);
            parts[i] = whole * below as f64 / all;
            parts.insert(i + 1, whole * above as f64 / all);
            if self.t.len() == self.full.len() {
                self.t.clone_from(&self.full);
                return Ok(true);
            }
            if let (Some(again), true) = (&mut again, left > 0) {
                parts = self.parts(x, &again(&self.t)?);
            }
        }
        // As in SciPy, the knots that repeat follow only after the last one.
        set_ends(&mut self.t, k, ends, self.periodic);
        Ok(self.t.len() > before)
    }

    /// The part of each piece in the sum; a point on a knot counts for both sides.
    fn parts(&self, x: &[f64], squares: &[f64]) -> Vec<f64> {
        let (k, t) = (self.k, &self.t);
        let mut parts = Vec::with_capacity(self.inside.len());
        let (mut part, mut knot) = (0.0, k + 1);
        for (&x, &square) in x.iter().zip(squares) {
            part += square;
            if x >= t[knot] && knot < t.len() - k - 1 {
                parts.push(part - square / 2.0);
                part = square / 2.0;
                knot += 1;
            }
        }
        parts.push(part);
        parts.resize(self.inside.len(), 0.0);
        parts
    }
}

/// Makes `ends` those of the domain of the knots `t`. The knots outside are equal to them, or repeat those inside.
pub(super) fn set_ends(t: &mut [f64], k: usize, (from, to): (f64, f64), periodic: bool) {
    let end = t.len() - k - 1;
    t[..=k].fill(from);
    t[end..].fill(to);
    if periodic {
        for j in 1..=k {
            t[k - j] = t[end - j] - (to - from);
            t[end + j] = t[k + j] + (to - from);
        }
    }
}

/// The knots to go on from, those of an earlier fit of the same data.
#[derive(Clone, Debug)]
pub struct FitStart {
    /// All knots.
    pub t: Vec<f64>,
    /// The sum of squares of the best polynomial.
    pub polynomial: f64,
    /// The sum of squares before the last knots were added.
    pub before: f64,
    /// How many were added last.
    pub plus: usize,
}

/// What [`smooth_fit`] found.
#[derive(Clone, Debug)]
pub struct SmoothFit {
    /// The spline.
    pub spline: BSpline,
    /// The weighted sum of squares of what is left of the data.
    pub residual: f64,
    /// How the search ended.
    pub status: FitStatus,
    /// For a fit that goes on from this one, if it chose the knots.
    pub start: Option<FitStart>,
}

/// The data of a fit.
struct Fit<'a> {
    x: &'a [f64],
    y: &'a Rows<f64>,
    w: &'a [f64],
    k: usize,
    /// Whether the spline repeats. The last point is then the first one.
    periodic: bool,
}

/// The best spline with given knots.
struct Best {
    c: Rows<f64>,
    /// The squares of what it leaves at each point.
    squares: Vec<f64>,
    /// Their sum.
    residual: f64,
    /// The sum of the diagonal of the triangle.
    trace: f64,
}

impl Fit<'_> {
    fn solve(&self, t: &[f64], penalty: Penalty) -> Result<Best> {
        let k = self.k;
        let band = k + 1 + usize::from(penalty.is_some());
        let (c, trace, m) = if self.periodic {
            let (m, n) = (self.x.len() - 1, t.len() - 2 * k - 1);
            let mut ring = Ring::new(n, band, self.y.width);
            let (x, w) = (&self.x[..m], &self.w[..m]);
            equations(x, self.y, t, k, w, penalty, |from, h, rest| {
                ring.add(from, h, rest);
            })?;
            let mut c = ring.solve()?;
            for i in 0..k {
                let again = c.row(i).to_vec();
                c.data.extend(again);
            }
            (c, ring.trace(), m)
        } else {
            let triangle = Triangle::fit(self.x, self.y, t, k, self.w, band, penalty)?;
            (triangle.solve()?, triangle.trace(), self.x.len())
        };
        let squares = self.squares(t, &c);
        let residual = squares[..m].iter().sum();
        Ok(Best {
            c,
            squares,
            residual,
            trace,
        })
    }

    /// The squares of what the spline leaves at each point.
    fn squares(&self, t: &[f64], c: &Rows<f64>) -> Vec<f64> {
        let mut h = Vec::new();
        let left = |i: usize, h: &mut Vec<f64>| {
            let x = self.x[i];
            let at = find(t, self.k, x, true).unwrap_or(self.k);
            basis(t, self.k, x, at, 0, h);
            (0..self.y.width)
                .map(|j| {
                    let s: f64 = h
                        .iter()
                        .enumerate()
                        .map(|(a, h)| h * c.row(at - self.k + a)[j])
                        .sum();
                    (self.w[i] * (s - self.y.row(i)[j])).powi(2)
                })
                .sum::<f64>()
        };
        (0..self.x.len()).map(|i| left(i, &mut h)).collect()
    }
}

/// The jumps of the highest derivative of each B-spline at the inner knots, up to a factor.
pub(super) fn jumps(t: &[f64], k: usize) -> Vec<Vec<f64>> {
    let pieces = t.len() - 2 * k - 1;
    let unit = ((t[t.len() - k - 1] - t[k]) / pieces as f64).powi(k as i32);
    (0..pieces - 1)
        .map(|r| {
            let at = r + k + 1;
            (r..r + k + 2)
                .map(|i| {
                    let others = (i..i + k + 2).filter(|&s| s != at);
                    let product: f64 = others.map(|s| t[at] - t[s]).product();
                    (t[i + k + 1] - t[i]) / product * unit
                })
                .collect()
        })
        .collect()
}

/// What [`smooth_fit`] is to find.
#[derive(Clone, Debug)]
pub struct SmoothOptions {
    /// The interval of the spline.
    pub ends: (f64, f64),
    /// The degree.
    pub k: usize,
    /// The weighted sum of the squares of what the spline may leave.
    pub s: f64,
    /// Whether the spline repeats with the period of the interval. The value of the last point is then that of the first.
    pub periodic: bool,
    /// How many knots there may be, `None` for as many as needed.
    pub most: Option<usize>,
}

impl Fit<'_> {
    fn check(&self, y: &Array, options: &SmoothOptions) -> Result<()> {
        let ((from, to), m) = (options.ends, self.x.len());
        let least = if self.periodic { 2 } else { self.k + 1 };
        let least_knots = options.most.is_none_or(|most| most >= 2 * self.k + 2);
        if y.shape().first() != Some(&m) || self.w.len() != m || m < least || !least_knots {
            return Err(value("the points, values and weights do not go together"));
        }
        let ordered = self.x.windows(2).all(|p| p[0] <= p[1])
            && from <= self.x[0]
            && self.x[m - 1] <= to
            && from < to;
        if self.k == 0
            || !ordered
            || self.w.iter().any(|w| w.is_nan())
            || options.s.is_nan()
            || options.s < 0.0
        {
            return Err(value("Error on input data"));
        }
        Ok(())
    }

    fn done(&self, y: &Array, t: Vec<f64>, best: Best, status: FitStatus) -> Result<SmoothFit> {
        let shape = [&[t.len() - self.k - 1], &y.shape()[1..]].concat();
        let c = store(best.c.data, &shape)?;
        Ok(SmoothFit {
            spline: BSpline { t, c, k: self.k },
            residual: best.residual,
            status,
            start: None,
        })
    }

    /// With the penalty for the jumps over p, the sum of squares grows from that of the best spline with the knots
    /// (p infinite) to that of the polynomial (p = 0). Finds where it is `s`.
    fn search(&self, t: &[f64], s: f64, polynomial: f64, best: &Best) -> Result<(Best, FitStatus)> {
        let rows = jumps(t, self.k);
        let mut search = Search::new(s, polynomial - s, best.residual - s);
        let count = best.c.data.len() / best.c.width.max(1);
        let count = if self.periodic { count - self.k } else { count };
        let mut p = count as f64 / best.trace;
        let mut left = 20;
        loop {
            let best = self.solve(t, Some((&rows, p)))?;
            left -= 1;
            let over = best.residual - s;
            if over.abs() < TOL * s {
                return Ok((best, FitStatus::Smoothed));
            }
            if left == 0 {
                return Ok((best, FitStatus::MaxIterations));
            }
            p = match search.next(p, over) {
                Some(p) => p,
                None => return Ok((best, FitStatus::Impossible)),
            };
        }
    }
}

/// The spline with as few knots as the algorithm of P. Dierckx's FITPACK finds, and with derivatives as smooth as can be,
/// for which the sum over all points of `(w * (y - spline(x)))^2` is `s > 0`. `y` may have a second axis, for the
/// coordinates of a curve. `start` is that of an earlier fit of the same data, to go on from its knots.
pub fn smooth_fit(
    x: &Array,
    y: &Array,
    w: &Array,
    options: &SmoothOptions,
    start: Option<FitStart>,
) -> Result<SmoothFit> {
    let (x, w, rows) = (vector(x, "x")?, vector(w, "w")?, Rows::<f64>::load(y)?);
    let (k, s, periodic) = (options.k, options.s, options.periodic);
    let fit = Fit {
        x: &x,
        y: &rows,
        w: &w,
        k,
        periodic,
    };
    fit.check(y, options)?;
    if s == 0.0 {
        return Err(value("Error on input data"));
    }
    let most = options.most.unwrap_or(usize::MAX);
    let start = start.filter(|old| old.polynomial > s && old.t.len() > 2 * k + 2);
    let from = start.as_ref().map(|old| (&old.t[..], old.plus));
    let mut knots = Knots::new(&x, k, options.ends, periodic, most, from);
    knots.middle = periodic;
    let (mut polynomial, mut before) =
        start.map_or((f64::NAN, 0.0), |old| (old.polynomial, old.before));
    let acc = TOL * s;
    let (best, status) = loop {
        let mut best = fit.solve(&knots.t, None)?;
        if periodic {
            // The last value counts for nothing.
            best.squares[x.len() - 1] = best.squares[0];
        }
        let first = knots.is_polynomial();
        if first {
            polynomial = best.residual;
        }
        let over = best.residual - s;
        if over.is_nan() {
            return Err(value("Error on input data"));
        }
        if first && (over < acc || (periodic && knots.is_full())) {
            break (best, FitStatus::Polynomial);
        }
        if over.abs() < acc {
            break (best, FitStatus::Smoothed);
        }
        if over < 0.0 {
            break fit.search(&knots.t, s, polynomial, &best)?;
        }
        if knots.is_full() {
            // What is left is rounding, which is above a very small `s` too.
            let status = match s > 0.0 {
                true => FitStatus::Impossible,
                false => FitStatus::Interpolating,
            };
            break (best, status);
        }
        if knots.is_at_limit() {
            break (best, FitStatus::KnotLimit);
        }
        let plus = knots.how_many(over, before - best.residual, acc);
        before = best.residual;
        if !knots.add(&x, &best.squares, plus, None)? {
            // Copies of points leave no other place for a knot.
            break (best, FitStatus::NoNewKnot);
        }
    };
    let next = FitStart {
        t: knots.t.clone(),
        polynomial,
        before,
        plus: knots.plus,
    };
    let mut out = fit.done(y, knots.t, best, status)?;
    out.start = Some(next);
    Ok(out)
}

/// The sets of knots that `scipy.interpolate.generate_knots` tries for the same spline, the last one being enough for the
/// sum of squares, or all that there can be. It asks after each knot anew where the fit is the worst.
pub fn knot_sets(
    x: &Array,
    y: &Array,
    w: &Array,
    options: &SmoothOptions,
) -> Result<Vec<Vec<f64>>> {
    let (x, w, rows) = (vector(x, "x")?, vector(w, "w")?, Rows::<f64>::load(y)?);
    let (k, s, periodic) = (options.k, options.s, options.periodic);
    let fit = Fit {
        x: &x,
        y: &rows,
        w: &w,
        k,
        periodic,
    };
    fit.check(y, options)?;
    let acc = TOL * s;
    let most = options.most.unwrap_or(usize::MAX);
    let mut knots = Knots::new(&x, k, options.ends, periodic, most, None);
    knots.middle = periodic;
    let mut before = 0.0;
    let mut sets = Vec::new();
    loop {
        let best = fit.solve(&knots.t, None)?;
        let over = best.residual - s;
        if over.is_nan() {
            return Err(value("Error on input data"));
        }
        let first = knots.is_polynomial();
        if !(first && periodic && over >= acc && !knots.is_full()) {
            sets.push(knots.t.clone());
        }
        if over < acc || knots.is_at_limit() {
            return Ok(sets);
        }
        let plus = knots.how_many(over, before - best.residual, acc);
        before = best.residual;
        let mut again = |t: &[f64]| Ok(fit.solve(t, None)?.squares);
        if !knots.add(&x, &best.squares, plus, Some(&mut again))? {
            return Ok(sets);
        }
        if knots.is_at_limit() {
            sets.push(knots.t);
            return Ok(sets);
        }
    }
}

/// The spline with the knots `t` for which the sum of squares is the least or, for `s > 0`, the one that has the smoothest
/// derivatives for a sum of `s`. The ends and the number of knots in `options` change nothing.
pub fn fit_with_knots(
    x: &Array,
    y: &Array,
    w: &Array,
    t: Vec<f64>,
    options: &SmoothOptions,
) -> Result<SmoothFit> {
    let (x, w, rows) = (vector(x, "x")?, vector(w, "w")?, Rows::<f64>::load(y)?);
    let (k, periodic) = (options.k, options.periodic);
    let fit = Fit {
        x: &x,
        y: &rows,
        w: &w,
        k,
        periodic,
    };
    if t.len() < 2 * k + 2 || !t.windows(2).all(|p| p[0] <= p[1]) {
        return Err(value("Error on input data"));
    }
    let ends = (t[k], t[t.len() - k - 1]);
    let options = SmoothOptions {
        ends,
        most: None,
        ..options.clone()
    };
    fit.check(y, &options)?;
    let best = fit.solve(&t, None)?;
    if options.s == 0.0 {
        return fit.done(y, t, best, FitStatus::Smoothed);
    }
    if t.len() == 2 * k + 2 {
        return fit.done(y, t, best, FitStatus::Polynomial);
    }
    let polynomial = Knots::new(&x, k, ends, periodic, usize::MAX, None).t;
    let polynomial = fit.solve(&polynomial, None)?.residual;
    let (best, status) = fit.search(&t, options.s, polynomial, &best)?;
    fit.done(y, t, best, status)
}

/// The five diagonals of a square matrix.
struct Penta {
    n: usize,
    rows: Vec<[f64; 5]>,
}

impl Penta {
    fn zeros(n: usize) -> Self {
        Penta {
            n,
            rows: vec![[0.0; 5]; n],
        }
    }

    fn get(&self, i: usize, j: usize) -> f64 {
        match (j + 2).checked_sub(i) {
            Some(d) if d < 5 && i < self.n && j < self.n => self.rows[i][d],
            _ => 0.0,
        }
    }

    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.rows[i][j + 2 - i] = v;
    }

    /// Solves `(self + by * other) x = b`.
    fn solve(&self, by: f64, other: &Penta, b: &[f64]) -> Result<Vec<f64>> {
        let get = |i, j| self.get(i, j) + by * other.get(i, j);
        let lu = BandLu::<f64>::new(self.n, 2, 2, get)
            .map_err(|_| Error::LinAlg("singular matrix".into()))?;
        let mut x = b.to_vec();
        lu.solve(
            Trans::No,
            MatMut::from_row_major_slice_mut(&mut x, self.n, 1),
        );
        Ok(x)
    }

    /// The diagonal and the three above it of `self^T diag(w) other`, which is symmetric.
    fn product(&self, w: &[f64], other: &Penta) -> Vec<[f64; 4]> {
        let term = |i: usize, j: usize| {
            let rows = j.saturating_sub(2)..self.n.min(i + 3);
            rows.map(|r| self.get(r, i) * w[r] * other.get(r, j))
                .sum::<f64>()
        };
        (0..self.n)
            .map(|i| std::array::from_fn(|d| term(i, i + d)))
            .collect()
    }
}

/// `scipy.interpolate.make_smoothing_spline` for one column `y` of values: the cubic spline that
/// minimizes the weighted sum of squares plus `lam` times the integral of the square of its second
/// derivative. Without `lam`, generalized cross-validation chooses it.
pub fn smoothing_spline(x: &Array, y: &Array, w: &Array, lam: Option<f64>) -> Result<BSpline> {
    let (x, y, w) = (vector(x, "x")?, vector(y, "y")?, vector(w, "w")?);
    let n = x.len();
    if n <= 4 {
        return Err(value("``x`` and ``y`` length must be at least 5"));
    }
    if y.len() != n || w.len() != n {
        return Err(value("the points, values and weights do not go together"));
    }
    if x.windows(2).any(|p| p[1] <= p[0]) {
        return Err(value("``x`` should be an ascending array"));
    }
    if w.iter().any(|&w| w <= 0.0) {
        return Err(value("Invalid vector of weights"));
    }
    if lam.is_some_and(|l| l < 0.0) {
        return Err(value("Regularization parameter should be non-negative"));
    }
    let t = [&[x[0]; 3], &x[..], &[x[n - 1]; 3]].concat();
    // The B-splines at the points.
    let mut h = Vec::new();
    let mut at = Vec::with_capacity(n);
    for &x in &x {
        let i = find(&t, 3, x, true).ok_or_else(|| value("x must be finite"))?;
        basis(&t, 3, x, i, 0, &mut h);
        at.push((i - 3, h.clone()));
    }
    let b = |i: usize, j: usize| {
        let (from, h) = &at[i];
        j.checked_sub(*from)
            .and_then(|a| h.get(a))
            .copied()
            .unwrap_or(0.0)
    };
    // The basis for which the second derivative is 0 at both ends, and the penalty.
    let (mut a, mut e) = (Penta::zeros(n), Penta::zeros(n));
    for j in 2..n - 2 {
        (j - 1..j + 2).for_each(|i| a.set(i, j, b(i, j + 1)));
    }
    let z = n - 1;
    a.set(0, 0, (x[2] + x[1] - 2.0 * x[0]) * b(0, 0));
    a.set(1, 0, (x[2] - x[0]) * b(1, 1));
    a.set(0, 1, b(0, 0));
    a.set(1, 1, b(1, 1) + b(1, 2));
    a.set(2, 1, b(2, 2));
    a.set(z - 2, z - 1, b(z - 2, n - 1));
    a.set(z - 1, z - 1, b(z - 1, n - 1) + b(z - 1, n));
    a.set(z, z - 1, b(z, n + 1));
    a.set(z - 1, z, (x[z] - x[z - 2]) * b(z - 1, n));
    a.set(z, z, (2.0 * x[z] - x[z - 1] - x[z - 2]) * b(z, n + 1));
    // The coefficients of the divided difference of the points first..last.
    let mut column = |j: usize, first: usize, last: usize, by: f64| {
        for i in first..last {
            let product: f64 = (first..last)
                .filter(|&k| k != i)
                .map(|k| x[i] - x[k])
                .product();
            e.set(i, j, 6.0 * by / product / w[i]);
        }
    };
    column(0, 0, 3, 1.0);
    column(1, 0, 4, 1.0);
    for j in 2..n - 2 {
        column(j, j - 2, j + 3, x[j + 2] - x[j - 2]);
    }
    column(n - 2, n - 4, n, -1.0);
    column(n - 1, n - 3, n, 1.0);
    let lam = match lam {
        Some(l) => l,
        None => {
            let (xx, xe) = (a.product(&w, &a), a.product(&w, &e));
            let mut score = |lam: f64| cross_validation(lam, &a, &e, &xx, &xe, &y);
            let found = bounded(&mut score, 0.0, n as f64, 1e-5, 500)?;
            if !found.success {
                return Err(value("Unable to find minimum of the GCV function"));
            }
            found.x
        }
    };
    let c = a.solve(lam, &e, &y)?;
    let u = t.len();
    let mut out = vec![
        c[0] * (t[5] + t[4] - 2.0 * t[3]) + c[1],
        c[0] * (t[5] - t[3]) + c[1],
    ];
    out.extend(&c[1..z]);
    out.push(c[z] * (t[u - 4] - t[u - 6]) + c[z - 1]);
    out.push(c[z] * (2.0 * t[u - 4] - t[u - 5] - t[u - 6]) + c[z - 1]);
    Ok(BSpline {
        t,
        c: Array::from_vec(out, &[n + 2])?,
        k: 3,
    })
}

/// The score of a penalty: what the fit leaves, over the square of the degrees of freedom left.
fn cross_validation(
    lam: f64,
    a: &Penta,
    e: &Penta,
    xx: &[[f64; 4]],
    xe: &[[f64; 4]],
    y: &[f64],
) -> Result<f64> {
    let n = a.n;
    let c = a.solve(lam, e, y)?;
    let rest = |i: usize| {
        let columns = i.saturating_sub(2)..n.min(i + 3);
        lam * columns.map(|j| e.get(i, j) * c[j]).sum::<f64>()
    };
    let above = (0..n).map(|i| rest(i).powi(2)).sum::<f64>() / n as f64;
    // The Cholesky decomposition U^T D U, with ones on the diagonal of U.
    let ill = || value("Seems like the problem is ill-posed");
    let mut u = vec![[0.0; 4]; n];
    let mut d = vec![0.0; n];
    for i in 0..n {
        for s in 0..4.min(n - i) {
            let mut v = xx[i][s] + lam * xe[i][s];
            for r in i.saturating_sub(3)..i {
                if i + s - r < 4 {
                    v -= u[r][i - r] * d[r] * u[r][i + s - r];
                }
            }
            if s == 0 {
                if v.is_nan() || v <= 0.0 {
                    return Err(ill());
                }
                d[i] = v;
                u[i][0] = 1.0;
            } else {
                u[i][s] = v / d[i];
            }
        }
    }
    // The part of the inverse within the band, from the last row up, as in Hutchinson and de Hoog.
    let mut inverse = vec![[0.0; 4]; n];
    for i in (0..n).rev() {
        let reach = 3.min(n - 1 - i);
        for s in (0..=reach).rev() {
            let mut v = if s == 0 { 1.0 / d[i] } else { 0.0 };
            for k in 1..=reach {
                v -= u[i][k] * inverse[i + k.min(s)][k.abs_diff(s)];
            }
            inverse[i][s] = v;
        }
    }
    let mut trace = 0.0;
    for (i, x) in inverse.iter().zip(xx) {
        trace += i[0] * x[0] + 2.0 * (i[1] * x[1] + i[2] * x[2]);
    }
    Ok(above / (1.0 - trace / n as f64).powi(2))
}
