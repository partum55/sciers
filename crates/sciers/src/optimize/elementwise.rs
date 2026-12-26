//! `scipy.optimize.elementwise`: brackets, roots and minima of many functions of one number at
//! once.
//!
//! Follows SciPy's `_chandrupatla.py` and `_bracket.py`. See `THIRD_PARTY.md`.
//!
//! ```
//! use sciers::Error;
//! use sciers::elementwise::Precision;
//! use sciers::optimize::elementwise::{RootTolerances, find_root};
//!
//! // The square roots of 2 and 3.
//! let mut f = |which: &[usize], x: &[f64]| {
//!     Ok::<_, Error>(which.iter().zip(x).map(|(&i, x)| x * x - [2.0, 3.0][i]).collect())
//! };
//! let tolerances = RootTolerances::new(Precision::DOUBLE);
//! let r = find_root(&mut f, &[0.0, 0.0], &[2.0, 2.0], &tolerances, Precision::DOUBLE, None, None)?;
//! assert!((r[0].x - 2f64.sqrt()).abs() < 1e-15);
//! assert!((r[1].x - 3f64.sqrt()).abs() < 1e-15);
//! # Ok::<(), Error>(())
//! ```

use numers::{Error, Result};

use crate::elementwise::{
    Batch, CONVERGED, INPUT_ERROR, Monitor, Precision, Problem, SIGN_ERROR, State, VALUE_ERROR,
    evaluate, run, states,
};

/// A bracket search stopped at a limit.
pub const LIMITS: i32 = -1;
/// A bracket search stopped because the search in the other direction succeeded.
pub const OTHER_SIDE: i32 = 2;

pub use crate::elementwise::Watch;

/// The sign of `x`, as NumPy's: NaN for NaN.
fn sign(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else if x.is_nan() {
        x
    } else {
        x.signum()
    }
}

fn same_length(all: &[&[f64]]) -> Result<usize> {
    let n = all[0].len();
    if all.iter().any(|a| a.len() != n) {
        return Err(Error::Value(
            "the arguments must have the same length".into(),
        ));
    }
    Ok(n)
}

fn solve<E: Problem<f64> + Clone, R>(
    all: &mut [State<E>],
    f: &mut Batch<'_>,
    maxiter: f64,
    result: impl Fn(&State<E>) -> R,
    watch: Option<&mut Watch<'_, R>>,
) -> Result<Vec<R>> {
    let results = |s: &[State<E>]| s.iter().map(&result).collect::<Vec<_>>();
    match watch {
        Some(watch) => {
            let mut see = |s: &[State<E>]| watch(&results(s));
            run(
                all,
                f,
                maxiter,
                None,
                false,
                Some(&mut see as &mut Monitor<'_, E>),
            )?;
        }
        None => run(all, f, maxiter, None, false, None)?,
    }
    Ok(results(all))
}

/// When [`find_root`] stops: when `|f(x)| <= fatol + frtol * min(|f(a)|, |f(b)|)`, or when the
/// bracket is narrower than `xatol + xrtol * |x|`.
#[derive(Clone, Copy, Debug)]
pub struct RootTolerances {
    pub xatol: f64,
    pub xrtol: f64,
    pub fatol: f64,
    pub frtol: f64,
}

impl RootTolerances {
    /// The tightest tolerances for numbers of this precision.
    pub fn new(precision: Precision) -> Self {
        RootTolerances {
            xatol: 4.0 * precision.tiny,
            xrtol: 4.0 * precision.eps,
            fatol: precision.tiny,
            frtol: 0.0,
        }
    }
}

/// What [`find_root`] found for one function.
#[derive(Clone, Copy, Debug)]
pub struct Root {
    pub x: f64,
    pub f: f64,
    /// The bracket, `left < right`, and the values there.
    pub left: f64,
    pub f_left: f64,
    pub right: f64,
    pub f_right: f64,
    /// A status of [`crate::elementwise`].
    pub status: i32,
    pub nit: usize,
    pub nfev: usize,
}

#[derive(Clone)]
struct Chandrupatla {
    precision: Precision,
    tolerances: RootTolerances,
    /// The bracket `x1`, `x2` and the point before, with their values.
    x: [f64; 3],
    f: [f64; 3],
    t: f64,
    best: (f64, f64),
    width: f64,
    tolerance: f64,
}

impl Problem<f64> for Chandrupatla {
    fn points(&mut self, nit: usize, out: &mut Vec<f64>) -> Result<()> {
        let [x1, x2, x3] = self.x;
        let [f1, f2, f3] = self.f;
        if nit > 0 {
            // Inverse quadratic interpolation where it is safe, else bisection.
            let xi = (x1 - x2) / (x3 - x2);
            let phi = (f1 - f2) / (f3 - f2);
            let alpha = (x3 - x1) / (x2 - x1);
            let t = if 1.0 - (1.0 - xi).sqrt() < phi && phi < xi.sqrt() {
                f1 / (f1 - f2) * f3 / (f3 - f2) - alpha * f1 / (f3 - f1) * f2 / (f2 - f3)
            } else {
                0.5
            };
            let low = 0.5 * self.tolerance / self.width;
            self.t = if t < low { low } else { t };
            if self.t > 1.0 - low {
                self.t = 1.0 - low;
            }
        }
        out.push(self.precision.round(x1 + self.t * (x2 - x1)));
        Ok(())
    }

    fn update(&mut self, _: usize, values: &[f64]) {
        let (x, f) = (
            self.precision
                .round(self.x[0] + self.t * (self.x[1] - self.x[0])),
            values[0],
        );
        if sign(f) == sign(self.f[0]) {
            (self.x[2], self.f[2]) = (self.x[0], self.f[0]);
        } else {
            (self.x[2], self.f[2]) = (self.x[1], self.f[1]);
            (self.x[1], self.f[1]) = (self.x[0], self.f[0]);
        }
        (self.x[0], self.f[0]) = (x, f);
    }

    fn check(&mut self, _: usize) -> Option<i32> {
        let [x1, x2, _] = self.x;
        let [f1, f2, _] = self.f;
        self.best = if f1.abs() < f2.abs() {
            (x1, f1)
        } else {
            (x2, f2)
        };
        let mut status = None;
        if self.best.1.abs() <= self.tolerances.fatol + self.tolerances.frtol {
            status = Some(CONVERGED);
        } else if sign(f1) == sign(f2) {
            status = Some(SIGN_ERROR);
        } else if !(x1.is_finite() && x2.is_finite()) || (f1.is_nan() && f2.is_nan()) {
            status = Some(VALUE_ERROR);
        }
        if matches!(status, Some(SIGN_ERROR | VALUE_ERROR)) {
            self.best = (f64::NAN, f64::NAN);
        }
        self.width = (x2 - x1).abs();
        self.tolerance = self.best.0.abs() * self.tolerances.xrtol + self.tolerances.xatol;
        if self.width < self.tolerance {
            status = Some(CONVERGED);
        }
        status
    }
}

/// The root of each function in the bracket from `a[i]` to `b[i]`, by Chandrupatla's method.
/// The function is first called at `a` and at `b`. `maxiter` defaults to the number of
/// bisections between the smallest and the greatest number.
#[allow(clippy::too_many_arguments)]
pub fn find_root(
    f: &mut Batch<'_>,
    a: &[f64],
    b: &[f64],
    tolerances: &RootTolerances,
    precision: Precision,
    maxiter: Option<usize>,
    watch: Option<&mut Watch<'_, Root>>,
) -> Result<Vec<Root>> {
    let n = same_length(&[a, b])?;
    let all: Vec<usize> = (0..n).collect();
    let fa = evaluate(f, &all, a)?;
    let fb = evaluate(f, &all, b)?;
    let problems = (0..n).map(|i| {
        let smallest = fa[i].abs().min(fb[i].abs());
        let smallest = if fa[i].is_nan() || fb[i].is_nan() {
            f64::NAN
        } else {
            smallest
        };
        Chandrupatla {
            precision,
            tolerances: RootTolerances {
                frtol: tolerances.frtol * smallest,
                ..*tolerances
            },
            x: [a[i], b[i], f64::NAN],
            f: [fa[i], fb[i], f64::NAN],
            t: 0.5,
            best: (f64::NAN, f64::NAN),
            width: f64::NAN,
            tolerance: f64::NAN,
        }
    });
    let mut all_states = states(problems, 2);
    let maxiter = match maxiter {
        Some(m) => m as f64,
        None => precision.max.log2() - precision.tiny.log2(),
    };
    let result = |s: &State<Chandrupatla>| {
        let p = &s.problem;
        let (i, j) = if p.x[0] < p.x[1] { (0, 1) } else { (1, 0) };
        Root {
            x: p.best.0,
            f: p.best.1,
            left: p.x[i],
            f_left: p.f[i],
            right: p.x[j],
            f_right: p.f[j],
            status: s.status,
            nit: s.nit,
            nfev: s.nfev,
        }
    };
    solve(&mut all_states, f, maxiter, result, watch)
}

/// When [`find_minimum`] stops.
#[derive(Clone, Copy, Debug)]
pub struct MinimumTolerances {
    pub xatol: f64,
    pub xrtol: f64,
    pub fatol: f64,
    pub frtol: f64,
}

impl MinimumTolerances {
    /// The tightest tolerances that rounding allows for numbers of this precision.
    pub fn new(precision: Precision) -> Self {
        MinimumTolerances {
            xatol: precision.tiny,
            xrtol: precision.eps.sqrt(),
            fatol: precision.tiny,
            frtol: precision.tiny,
        }
    }
}

/// What [`find_minimum`] found for one function.
#[derive(Clone, Copy, Debug)]
pub struct Minimum {
    pub x: f64,
    pub f: f64,
    /// The bracket `left < x < right` and the values there.
    pub left: f64,
    pub f_left: f64,
    pub right: f64,
    pub f_right: f64,
    /// A status of [`crate::elementwise`].
    pub status: i32,
    pub nit: usize,
    pub nfev: usize,
}

#[derive(Clone)]
struct Triple {
    precision: Precision,
    tolerances: MinimumTolerances,
    x: [f64; 3],
    f: [f64; 3],
    q0: f64,
    /// The tolerance of `x`.
    tolerance: f64,
    next: f64,
}

impl Problem<f64> for Triple {
    fn points(&mut self, _: usize, out: &mut Vec<f64>) -> Result<()> {
        let [x1, x2, x3] = self.x;
        let [f1, f2, f3] = self.f;
        let (x21, x32) = (x2 - x1, x3 - x2);
        // The minimum of the parabola through the three points, if it moves little enough,
        // else a golden section step.
        let (a, b) = (x21 * (f3 - f2), x32 * (f1 - f2));
        let c = a / (a + b);
        let q1 = 0.5 * (c * (x1 - x3) + x2 + x3);
        let golden = 0.5 + 0.5 * 5f64.sqrt();
        let x = if (q1 - self.q0).abs() < 0.5 * x21.abs() {
            if (q1 - x2).abs() <= self.tolerance {
                x2 + sign(x32) * self.tolerance
            } else {
                q1
            }
        } else {
            x2 + (2.0 - self.precision.round(golden)) * x32
        };
        self.q0 = q1;
        self.next = self.precision.round(x);
        out.push(self.next);
        Ok(())
    }

    fn update(&mut self, _: usize, values: &[f64]) {
        let (x, f) = (self.next, values[0]);
        let [x1, x2, x3] = self.x;
        let [f1, f2, f3] = self.f;
        let right = sign(x - x2) == sign(x3 - x2);
        (self.x, self.f) = match (right, f > f2) {
            (true, true) => ([x1, x2, x], [f1, f2, f]),
            (true, false) => ([x2, x, x3], [f2, f, f3]),
            (false, true) => ([x, x2, x3], [f, f2, f3]),
            (false, false) => ([x1, x, x2], [f1, f, f2]),
        };
    }

    fn check(&mut self, _: usize) -> Option<i32> {
        let mut status = None;
        if self.f[1] > self.f[0] || self.f[1] > self.f[2] {
            status = Some(SIGN_ERROR);
            (self.x[1], self.f[1]) = (f64::NAN, f64::NAN);
        }
        let sum: f64 = self.x.iter().chain(&self.f).sum();
        if !sum.is_finite() && status.is_none() {
            status = Some(VALUE_ERROR);
            (self.x[1], self.f[1]) = (f64::NAN, f64::NAN);
        }
        // The wider side is the right one.
        if (self.x[2] - self.x[1]).abs() < (self.x[1] - self.x[0]).abs() {
            self.x.swap(0, 2);
            self.f.swap(0, 2);
        }
        let t = &self.tolerances;
        self.tolerance = self.x[1].abs() * t.xrtol + t.xatol;
        let narrow = (self.x[2] - self.x[1]).abs() <= 2.0 * self.tolerance;
        let flat =
            self.f[0] - 2.0 * self.f[1] + self.f[2] <= 2.0 * (self.f[1].abs() * t.frtol + t.fatol);
        if status.is_none() && (narrow || flat) {
            status = Some(CONVERGED);
        }
        status
    }
}

/// The minimum of each function in the bracket of three points `a`, `m`, `b`, with a value at
/// `m` that is not above those at the others, by Chandrupatla's method. The function is first
/// called at `a`, at `m` and at `b`.
#[allow(clippy::too_many_arguments)]
pub fn find_minimum(
    f: &mut Batch<'_>,
    a: &[f64],
    m: &[f64],
    b: &[f64],
    tolerances: &MinimumTolerances,
    precision: Precision,
    maxiter: usize,
    watch: Option<&mut Watch<'_, Minimum>>,
) -> Result<Vec<Minimum>> {
    let n = same_length(&[a, m, b])?;
    let all: Vec<usize> = (0..n).collect();
    let fa = evaluate(f, &all, a)?;
    let fm = evaluate(f, &all, m)?;
    let fb = evaluate(f, &all, b)?;
    let problems = (0..n).map(|i| {
        let mut points = [(a[i], fa[i]), (m[i], fm[i]), (b[i], fb[i])];
        // By position, as NumPy sorts: NaN last.
        points.sort_by(|p, q| p.0.is_nan().cmp(&q.0.is_nan()).then(p.0.total_cmp(&q.0)));
        Triple {
            precision,
            tolerances: *tolerances,
            x: points.map(|p| p.0),
            f: points.map(|p| p.1),
            q0: points[2].0,
            tolerance: f64::NAN,
            next: f64::NAN,
        }
    });
    let mut all_states = states(problems, 3);
    let result = |s: &State<Triple>| {
        let p = &s.problem;
        let (i, j) = if p.x[0] >= p.x[2] { (2, 0) } else { (0, 2) };
        Minimum {
            x: p.x[1],
            f: p.f[1],
            left: p.x[i],
            f_left: p.f[i],
            right: p.x[j],
            f_right: p.f[j],
            status: s.status,
            nit: s.nit,
            nfev: s.nfev,
        }
    };
    solve(&mut all_states, f, maxiter as f64, result, watch)
}

/// Where [`bracket_root`] and [`bracket_minimum`] may search, and how they widen.
#[derive(Clone, Copy, Debug)]
pub struct Search<'a> {
    pub min: &'a [f64],
    pub max: &'a [f64],
    /// The growth of the steps, above 1.
    pub factor: &'a [f64],
    pub maxiter: usize,
    pub precision: Precision,
}

/// What [`bracket_root`] found for one function.
#[derive(Clone, Copy, Debug)]
pub struct RootBracket {
    pub left: f64,
    pub f_left: f64,
    pub right: f64,
    pub f_right: f64,
    /// A status of [`crate::elementwise`], or [`LIMITS`] or [`OTHER_SIDE`].
    pub status: i32,
    pub nit: usize,
    pub nfev: usize,
}

/// One direction of the search for a bracket of a root.
#[derive(Clone)]
struct Side {
    precision: Precision,
    invalid: bool,
    start: f64,
    limit: f64,
    factor: f64,
    d: f64,
    x: f64,
    f: f64,
    last: (f64, f64),
}

impl Side {
    fn next(&self) -> (f64, f64) {
        if self.limit.is_infinite() {
            let d = self.precision.round(self.d * self.factor);
            (d, self.precision.round(self.start + d))
        } else {
            let d = self.precision.round(self.d / self.factor);
            (d, self.precision.round(self.limit - d))
        }
    }
}

impl Problem<f64> for Side {
    fn points(&mut self, _: usize, out: &mut Vec<f64>) -> Result<()> {
        out.push(self.next().1);
        Ok(())
    }

    fn update(&mut self, _: usize, values: &[f64]) {
        let (d, x) = self.next();
        self.d = d;
        self.last = (self.x, self.f);
        (self.x, self.f) = (x, values[0]);
    }

    fn check(&mut self, _: usize) -> Option<i32> {
        let (s, last) = (sign(self.f), sign(self.last.1));
        if self.invalid {
            Some(INPUT_ERROR)
        } else if last == -s || last == 0.0 || s == 0.0 {
            Some(CONVERGED)
        } else if self.x == self.limit {
            Some(LIMITS)
        } else if !(self.x.is_finite() && self.f.is_finite()) {
            Some(VALUE_ERROR)
        } else {
            None
        }
    }
}

/// Moves and widens the interval from `left[i]` to `right[i]`, within the limits, until the
/// function has different signs at its ends, searching both directions at once. The function
/// is first called at `left` and `right`; after that it gets `n + i` for the search of
/// function `i` to the right and `i` for that to the left.
pub fn bracket_root(
    f: &mut Batch<'_>,
    left: &[f64],
    right: &[f64],
    search: &Search<'_>,
) -> Result<Vec<RootBracket>> {
    let n = same_length(&[left, right, search.min, search.max, search.factor])?;
    let all: Vec<usize> = (0..n).collect();
    let right_ids: Vec<usize> = (n..2 * n).collect();
    let fl = evaluate(f, &all, left)?;
    let fr = evaluate(f, &right_ids, right)?;
    let precision = search.precision;
    let side = |i: usize, this: (f64, f64), other: (f64, f64), limit: f64| {
        let invalid =
            !(search.min[i] <= left[i] && left[i] < right[i] && right[i] <= search.max[i]);
        let d = if limit.is_infinite() {
            this.0 - other.0
        } else {
            limit - this.0
        };
        Side {
            precision,
            invalid,
            start: other.0,
            limit,
            factor: search.factor[i],
            d: precision.round(d),
            x: this.0,
            f: this.1,
            last: other,
        }
    };
    let problems = (0..n)
        .map(|i| side(i, (left[i], fl[i]), (right[i], fr[i]), search.min[i]))
        .chain((0..n).map(|i| side(i, (right[i], fr[i]), (left[i], fl[i]), search.max[i])));
    let mut all_states = states(problems, 1);
    let pairs = Some((n, OTHER_SIDE));
    run(
        &mut all_states,
        f,
        search.maxiter as f64,
        pairs,
        false,
        None,
    )?;
    Ok((0..n)
        .map(|i| {
            let (a, b) = (&all_states[i], &all_states[n + i]);
            let (l, r) = (&a.problem, &b.problem);
            let (mut low, mut high) = ((l.x, l.f), (r.x, r.f));
            let (width_left, width_right) = (l.last.0 - l.x, r.x - r.last.0);
            let (good_left, good_right) = (a.status == CONVERGED, b.status == CONVERGED);
            if (width_left <= width_right && good_left) || (good_left && !good_right) {
                high = l.last;
            }
            if (width_right <= width_left && good_right) || (good_right && !good_left) {
                low = r.last;
            }
            RootBracket {
                left: low.0,
                f_left: low.1,
                right: high.0,
                f_right: high.1,
                status: if good_left { CONVERGED } else { b.status },
                nit: a.nit.max(b.nit),
                nfev: a.nfev + b.nfev,
            }
        })
        .collect())
}

/// What [`bracket_minimum`] found for one function.
#[derive(Clone, Copy, Debug)]
pub struct MinimumBracket {
    pub left: f64,
    pub f_left: f64,
    pub middle: f64,
    pub f_middle: f64,
    pub right: f64,
    pub f_right: f64,
    /// A status of [`crate::elementwise`], or [`LIMITS`].
    pub status: i32,
    pub nit: usize,
    pub nfev: usize,
}

/// The search downhill for a bracket of a minimum.
#[derive(Clone)]
struct Downhill {
    precision: Precision,
    invalid: bool,
    x: [f64; 3],
    f: [f64; 3],
    start: f64,
    step: f64,
    limit: f64,
    factor: f64,
}

impl Downhill {
    fn next(&self) -> (f64, f64) {
        let step = self.precision.round(self.step * self.factor);
        let x = if self.limit.is_infinite() {
            self.precision.round(self.start + step)
        } else {
            let x = self.precision.round(self.limit - step);
            if x == self.x[2] { self.limit } else { x }
        };
        (step, x)
    }
}

impl Problem<f64> for Downhill {
    fn points(&mut self, _: usize, out: &mut Vec<f64>) -> Result<()> {
        out.push(self.next().1);
        Ok(())
    }

    fn update(&mut self, _: usize, values: &[f64]) {
        let (step, x) = self.next();
        self.step = step;
        self.x = [self.x[1], self.x[2], x];
        self.f = [self.f[1], self.f[2], values[0]];
    }

    fn check(&mut self, _: usize) -> Option<i32> {
        let [fl, fm, fr] = self.f;
        if self.invalid {
            Some(INPUT_ERROR)
        } else if (fl >= fm && fr > fm) || (fl > fm && fr >= fm) {
            Some(CONVERGED)
        } else if self.x[2] == self.limit {
            Some(LIMITS)
        } else if !(self.x[2].is_finite() && fr.is_finite()) {
            Some(VALUE_ERROR)
        } else {
            None
        }
    }
}

/// Moves and widens the three points `left < middle < right` downhill, within the limits, until
/// the value at the middle one is not above those at the others. The function is first called
/// at `left`, `middle` and `right`.
pub fn bracket_minimum(
    f: &mut Batch<'_>,
    left: &[f64],
    middle: &[f64],
    right: &[f64],
    search: &Search<'_>,
) -> Result<Vec<MinimumBracket>> {
    let n = same_length(&[left, middle, right, search.min, search.max, search.factor])?;
    let all: Vec<usize> = (0..n).collect();
    let fl = evaluate(f, &all, left)?;
    let fm = evaluate(f, &all, middle)?;
    let fr = evaluate(f, &all, right)?;
    let precision = search.precision;
    let problems = (0..n).map(|i| {
        let (min, max) = (search.min[i], search.max[i]);
        let invalid =
            !(min <= left[i] && left[i] < middle[i] && middle[i] < right[i] && right[i] <= max);
        let (mut a, mut c) = ((left[i], fl[i]), (right[i], fr[i]));
        // Downhill is to the right.
        let swapped = a.1 < c.1;
        if swapped {
            std::mem::swap(&mut a, &mut c);
        }
        let limit = if swapped { min } else { max };
        let step = if limit.is_infinite() {
            c.0 - middle[i]
        } else {
            limit - c.0
        };
        Downhill {
            precision,
            invalid,
            x: [a.0, middle[i], c.0],
            f: [a.1, fm[i], c.1],
            start: c.0,
            step: precision.round(step),
            limit,
            factor: if limit.is_infinite() {
                search.factor[i]
            } else {
                precision.round(1.0 / search.factor[i])
            },
        }
    });
    let mut all_states = states(problems, 3);
    run(&mut all_states, f, search.maxiter as f64, None, false, None)?;
    Ok(all_states
        .iter()
        .map(|s| {
            let p = &s.problem;
            let (i, j) = if p.x[0] > p.x[2] { (2, 0) } else { (0, 2) };
            MinimumBracket {
                left: p.x[i],
                f_left: p.f[i],
                middle: p.x[1],
                f_middle: p.f[1],
                right: p.x[j],
                f_right: p.f[j],
                status: s.status,
                nit: s.nit,
                nfev: s.nfev,
            }
        })
        .collect())
}
