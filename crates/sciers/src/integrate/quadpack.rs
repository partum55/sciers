//! Adaptive integration with extrapolation, as `dqagse`, `dqagie` and `dqagpe` of QUADPACK.

#![allow(clippy::excessive_precision)] // The points and weights are as published.

use numers::Result;

use super::value;
use crate::optimize::NumberFn;

/// How [`quad`] works.
#[derive(Clone, Debug)]
pub struct QuadOptions {
    /// The error allowed.
    pub epsabs: f64,
    /// The same as a part of the integral.
    pub epsrel: f64,
    /// The most intervals.
    pub limit: usize,
    /// Points inside the interval where the function is not smooth.
    pub points: Option<Vec<f64>>,
}

impl Default for QuadOptions {
    fn default() -> Self {
        QuadOptions {
            epsabs: 1.49e-8,
            epsrel: 1.49e-8,
            limit: 50,
            points: None,
        }
    }
}

/// How an integration ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuadStatus {
    /// With an error estimate below what was allowed.
    Converged,
    /// With the most intervals.
    Limit,
    /// Rounding keeps the error from getting smaller.
    Roundoff,
    /// The function behaves badly at some points.
    BadIntegrand,
    /// The extrapolation does not converge.
    NoConvergence,
    /// The integral is infinite, or converges slowly.
    Divergent,
    /// The function behaves badly within some of the cycles of an oscillating weight.
    BadCycles,
}

/// The intervals that [`quad`] ended with. If the function was integrated to infinity, they are
/// those of `t` from 0 to 1, with `x = a + (1 - t) / t`.
#[derive(Clone, Debug, Default)]
pub struct Subdivision {
    /// Where each starts.
    pub a: Vec<f64>,
    /// Where each ends.
    pub b: Vec<f64>,
    /// The integral over each.
    pub values: Vec<f64>,
    /// The error of that.
    pub errors: Vec<f64>,
    /// The intervals, first the one with the largest error, as far as they were sorted.
    pub order: Vec<usize>,
    /// With `points` or an oscillating weight, how often each interval was halved.
    pub levels: Vec<usize>,
    /// With `points`, which of the first intervals had an error that was not to be trusted.
    pub suspect: Vec<bool>,
}

/// The result of [`quad`].
#[derive(Clone, Debug)]
pub struct Quad {
    /// The integral.
    pub value: f64,
    /// An estimate of the error.
    pub error: f64,
    /// Calls of the function.
    pub neval: usize,
    /// How it ended.
    pub status: QuadStatus,
    /// The intervals it ended with.
    pub intervals: Subdivision,
    /// With an oscillating weight and infinite limits, how the integral over each cycle ended.
    pub cycles: Vec<QuadStatus>,
}

pub(super) const EPS: f64 = f64::EPSILON;
pub(super) const TINY: f64 = f64::MIN_POSITIVE;
pub(super) const HUGE: f64 = f64::MAX;

/// An integral over an interval, its error, the integral of the magnitude, and that of the
/// distance from the mean.
pub(super) struct Estimate {
    pub value: f64,
    pub error: f64,
    pub abs: f64,
    pub spread: f64,
}

/// The estimate from the sums of a rule and of the rule inside it, times half the length.
fn estimate(outer: f64, inner: f64, abs: f64, spread: f64, half: f64) -> Estimate {
    let (abs, spread) = (abs * half.abs(), spread * half.abs());
    let mut error = ((outer - inner) * half).abs();
    if spread != 0.0 && error != 0.0 {
        error = spread * (200.0 * error / spread).powf(1.5).min(1.0);
    }
    if abs > TINY / (50.0 * EPS) {
        error = error.max(EPS * 50.0 * abs);
    }
    Estimate {
        value: outer * half,
        error,
        abs,
        spread,
    }
}

/// The points of the Gauss-Kronrod rule with 21 points on one side of the middle, and their weights,
/// with that of the middle.
const X21: [f64; 10] = [
    0.995657163025808080735527280689003,
    0.973906528517171720077964012084452,
    0.930157491355708226001207180059508,
    0.865063366688984510732096688423493,
    0.780817726586416897063717578345042,
    0.679409568299024406234327365114874,
    0.562757134668604683339000099272694,
    0.433395394129247190799265943165784,
    0.294392862701460198131126603103866,
    0.14887433898163121088482600112972,
];
const W21: [f64; 11] = [
    0.011694638867371874278064396062192,
    0.03255816230796472747881897245939,
    0.05475589657435199603138130024458,
    0.07503967481091995276704314091619,
    0.093125454583697605535065465083366,
    0.109387158802297641899210590325805,
    0.123491976262065851077958109585166,
    0.134709217311473325928054001771707,
    0.142775938577060080797094273138717,
    0.147739104901338491374841515972068,
    0.149445554002916905664936468389821,
];
/// Of the points with an odd index.
const INNER21: [f64; 5] = [
    0.066671344308688137593568809893332,
    0.149451349150580593145871339198170,
    0.219086362515982043995534934228163,
    0.269266719309996355091226921569469,
    0.295524224714752870173815619188769,
];

/// Those of the rule with 15 points.
const X15: [f64; 7] = [
    0.991455371120812639206854697526329,
    0.949107912342758524526189684047851,
    0.864864423359769072789712788640926,
    0.741531185599394439863864773280788,
    0.58608723546769113029414483825873,
    0.405845151377397166906606412076961,
    0.207784955007898467600689403773245,
];
const W15: [f64; 8] = [
    0.022935322010529224963732008058970,
    0.063092092629978553290700663189204,
    0.104790010322250183839876322541518,
    0.140653259715525918745189590510238,
    0.16900472663926790282658342659855,
    0.190350578064785409913256402421014,
    0.204432940075298892414161999234649,
    0.209482141084727828012999174891714,
];
/// Of the points with an odd index, and of the middle.
const INNER15: [f64; 4] = [
    0.129484966168869693270611432679082,
    0.27970539148927666790146777142378,
    0.381830050505118944950369775488975,
    0.417959183673469387755102040816327,
];

/// The points of the Gauss-Kronrod rule with 21 or 15 points on `[-1, 1]`, each with its weight and
/// that in the rule inside it.
pub(super) fn kronrod(points: usize) -> Vec<[f64; 3]> {
    let (x, w, inner): (&[f64], &[f64], &[f64]) = match points {
        21 => (&X21, &W21, &INNER21),
        _ => (&X15, &W15, &INNER15),
    };
    let side = x
        .iter()
        .chain(&[0.0])
        .zip(w)
        .enumerate()
        .map(|(i, (&x, &w))| {
            let inner = if i % 2 == 1 { inner.get(i / 2) } else { None };
            [x, w, inner.copied().unwrap_or(0.0)]
        });
    let mut all: Vec<_> = side.collect();
    let other = all[..x.len()]
        .iter()
        .rev()
        .map(|&[x, w, inner]| [-x, w, inner]);
    all.extend(other.collect::<Vec<_>>());
    all
}

/// The 21-point Gauss-Kronrod rule (`dqk21`).
fn kronrod21(f: &mut dyn FnMut(f64) -> Result<f64>, a: f64, b: f64) -> Result<Estimate> {
    let (centre, half) = (0.5 * (a + b), 0.5 * (b - a));
    let middle = f(centre)?;
    let (mut inner, mut outer) = (0.0, W21[10] * middle);
    let mut abs = outer.abs();
    let mut at = [(0.0, 0.0); 10];
    for j in [1, 3, 5, 7, 9, 0, 2, 4, 6, 8] {
        let d = half * X21[j];
        let (y1, y2) = (f(centre - d)?, f(centre + d)?);
        at[j] = (y1, y2);
        if j % 2 == 1 {
            inner += INNER21[j / 2] * (y1 + y2);
        }
        outer += W21[j] * (y1 + y2);
        abs += W21[j] * (y1.abs() + y2.abs());
    }
    let mean = outer * 0.5;
    let mut spread = W21[10] * (middle - mean).abs();
    for (w, (y1, y2)) in W21.iter().zip(at) {
        spread += w * ((y1 - mean).abs() + (y2 - mean).abs());
    }
    Ok(estimate(outer, inner, abs, spread, half))
}

/// Which way an integral goes to infinity from its bound.
#[derive(Clone, Copy, PartialEq)]
enum Infinite {
    Up,
    Down,
    Both,
}

/// `f` on `(0, 1]`, onto which the infinite interval from `bound` is mapped.
fn mapped(f: &mut dyn FnMut(f64) -> Result<f64>, bound: f64, way: Infinite, t: f64) -> Result<f64> {
    let sign = if way == Infinite::Down { -1.0 } else { 1.0 };
    let x = bound + sign * (1.0 - t) / t;
    let mut y = f(x)?;
    if way == Infinite::Both {
        y += f(-x)?;
    }
    Ok(y / t / t)
}

/// The 15-point rule (`dqk15i`, `dqk15w`).
pub(super) fn kronrod15(f: &mut dyn FnMut(f64) -> Result<f64>, a: f64, b: f64) -> Result<Estimate> {
    let (centre, half) = (0.5 * (a + b), 0.5 * (b - a));
    let middle = f(centre)?;
    let (mut inner, mut outer) = (INNER15[3] * middle, W15[7] * middle);
    let mut abs = outer.abs();
    let mut values = [(0.0, 0.0); 7];
    for j in 0..7 {
        let d = half * X15[j];
        let (y1, y2) = (f(centre - d)?, f(centre + d)?);
        values[j] = (y1, y2);
        if j % 2 == 1 {
            inner += INNER15[j / 2] * (y1 + y2);
        }
        outer += W15[j] * (y1 + y2);
        abs += W15[j] * (y1.abs() + y2.abs());
    }
    let mean = outer * 0.5;
    let mut spread = W15[7] * (middle - mean).abs();
    for (w, (y1, y2)) in W15.iter().zip(values) {
        spread += w * ((y1 - mean).abs() + (y2 - mean).abs());
    }
    Ok(estimate(outer, inner, abs, spread, half))
}

/// Wynn's epsilon algorithm, which finds the limit of a sequence from its first members (`dqelg`).
pub(super) struct Extrapolation {
    /// How many elements of the table count.
    pub n: usize,
    /// The last diagonals of the epsilon table, from index 1 on.
    pub table: [f64; 53],
    last: [f64; 3],
    calls: usize,
}

impl Extrapolation {
    pub fn new() -> Self {
        Extrapolation {
            n: 0,
            table: [0.0; 53],
            last: [0.0; 3],
            calls: 0,
        }
    }

    pub fn push(&mut self, x: f64) {
        self.n += 1;
        self.table[self.n] = x;
    }

    /// The limit and its error.
    pub fn limit(&mut self) -> (f64, f64) {
        const MOST: usize = 50;
        self.calls += 1;
        let t = &mut self.table;
        let mut n = self.n;
        let mut result = t[n];
        let mut error = HUGE;
        let floor = |error: f64, result: f64| error.max(5.0 * EPS * result.abs());
        if n < 3 {
            return (result, floor(error, result));
        }
        t[n + 2] = t[n];
        let new = (n - 1) / 2;
        t[n] = HUGE;
        let before = n;
        let mut k = n;
        for i in 1..=new {
            let mut res = t[k + 2];
            let (e0, e1, e2) = (t[k - 2], t[k - 1], res);
            let (d2, d3) = (e2 - e1, e1 - e0);
            let (err2, err3) = (d2.abs(), d3.abs());
            let tol2 = e2.abs().max(e1.abs()) * EPS;
            let tol3 = e1.abs().max(e0.abs()) * EPS;
            if err2 <= tol2 && err3 <= tol3 {
                // Converged to the precision of the numbers.
                return (res, floor(err2 + err3, res));
            }
            let e3 = t[k];
            t[k] = e1;
            let d1 = e1 - e3;
            let tol1 = e1.abs().max(e3.abs()) * EPS;
            if d1.abs() <= tol1 || err2 <= tol2 || err3 <= tol3 {
                n = 2 * i - 1;
                break;
            }
            let ss = 1.0 / d1 + 1.0 / d2 - 1.0 / d3;
            if (ss * e1).abs() <= 1e-4 {
                n = 2 * i - 1;
                break;
            }
            res = e1 + 1.0 / ss;
            t[k] = res;
            k -= 2;
            let e = err2 + (res - e2).abs() + err3;
            if e <= error {
                (error, result) = (e, res);
            }
        }
        if n == MOST {
            n = 2 * (MOST / 2) - 1;
        }
        let mut i = 2 - before % 2;
        for _ in 0..=new {
            t[i] = t[i + 2];
            i += 2;
        }
        if before != n {
            t.copy_within(before - n + 1..=before, 1);
        }
        self.n = n;
        if self.calls < 4 {
            self.last[self.calls - 1] = result;
            error = HUGE;
        } else {
            error = self.last.iter().rev().map(|x| (result - x).abs()).sum();
            self.last = [self.last[1], self.last[2], result];
        }
        (result, floor(error, result))
    }
}

/// The intervals, sorted by error as far as needed.
pub(super) struct Intervals {
    pub all: Subdivision,
    limit: usize,
    /// The interval to halve next, which is `order[rank]`.
    pub worst: usize,
    rank: usize,
}

impl Intervals {
    pub fn new(limit: usize) -> Self {
        Intervals {
            all: Subdivision::default(),
            limit,
            worst: 0,
            rank: 0,
        }
    }

    pub fn push(&mut self, a: f64, b: f64, value: f64, error: f64) {
        self.all.a.push(a);
        self.all.b.push(b);
        self.all.values.push(value);
        self.all.errors.push(error);
    }

    pub fn len(&self) -> usize {
        self.all.a.len()
    }

    /// Replaces interval `i` by its parts: the one with the larger error stays in its place.
    pub fn divide(
        &mut self,
        i: usize,
        (a, middle, b): (f64, f64, f64),
        e1: &Estimate,
        e2: &Estimate,
    ) {
        let (kept, new) = if e2.error > e1.error {
            ((middle, b, e2), (a, middle, e1))
        } else {
            ((a, middle, e1), (middle, b, e2))
        };
        (self.all.a[i], self.all.b[i]) = (kept.0, kept.1);
        (self.all.values[i], self.all.errors[i]) = (kept.2.value, kept.2.error);
        self.push(new.0, new.1, new.2.value, new.2.error);
    }

    fn select(&mut self) {
        self.worst = self.all.order[self.rank];
    }

    fn width(&self) -> f64 {
        (self.all.b[self.worst] - self.all.a[self.worst]).abs()
    }

    /// Up to which rank the order is kept: as far as there can still be halvings.
    fn sorted(&self) -> usize {
        let last = self.len();
        if last > self.limit / 2 + 2 {
            self.limit + 3 - last
        } else {
            last
        }
    }

    /// Keeps the order after the worst interval was halved and the other half pushed (`dqpsrt`).
    pub fn sort(&mut self) {
        let last = self.len();
        let bound = self.sorted();
        let (order, errors) = (&mut self.all.order, &self.all.errors);
        if order.len() < last {
            order.push(0);
        }
        if last <= 2 {
            (order[0], order[1]) = (0, 1);
            self.select();
            return;
        }
        let largest = errors[self.worst];
        // Hard integrands can have larger errors after a halving than before.
        while self.rank > 0 && largest > errors[order[self.rank - 1]] {
            order[self.rank] = order[self.rank - 1];
            self.rank -= 1;
        }
        // Insert the larger error from the top, then the smaller one from the bottom.
        let new = last - 1;
        let end = bound - 1;
        let mut i = self.rank + 1;
        while i < end && largest < errors[order[i]] {
            order[i - 1] = order[i];
            i += 1;
        }
        if i >= end {
            order[end - 1] = self.worst;
            order[end] = new;
        } else {
            order[i - 1] = self.worst;
            let mut k = end;
            while k > i && errors[new] >= errors[order[k - 1]] {
                order[k] = order[k - 1];
                k -= 1;
            }
            order[k] = new;
        }
        self.select();
    }
}

/// The first error that keeps the integration from going on, with QUADPACK's numbers.
pub(super) fn status(ier: u8) -> QuadStatus {
    match if ier > 2 { ier - 1 } else { ier } {
        0 => QuadStatus::Converged,
        1 => QuadStatus::Limit,
        2 => QuadStatus::Roundoff,
        3 => QuadStatus::BadIntegrand,
        4 => QuadStatus::NoConvergence,
        _ => QuadStatus::Divergent,
    }
}

/// `scipy.integrate.quad`: the integral of `f` from `a` to `b`, of which one or both can be
/// infinite.
pub fn quad(f: NumberFn<'_>, a: f64, b: f64, options: &QuadOptions) -> Result<Quad> {
    if a > b {
        let q = quad(f, b, a, options)?;
        return Ok(Quad {
            value: -q.value,
            ..q
        });
    }
    if a.is_nan() || b.is_nan() {
        return Err(value("The limits of integration must be numbers."));
    }
    if a == b {
        return Ok(Quad {
            value: 0.0,
            error: 0.0,
            neval: 0,
            status: QuadStatus::Converged,
            intervals: Subdivision::default(),
            cycles: Vec::new(),
        });
    }
    if options.epsabs <= 0.0 && options.epsrel < (50.0 * EPS).max(5e-29) {
        return Err(value(
            "If 'epsabs'<=0, 'epsrel' must be greater than both 5e-29 and 50*(machine epsilon).",
        ));
    }
    if options.limit < 1 {
        return Err(value(
            "Invalid 'limit' argument. There must be at least one subinterval",
        ));
    }
    let mut neval = 0;
    let mut f = |x: f64| {
        neval += 1;
        f(x)
    };
    let way = match (a.is_infinite(), b.is_infinite()) {
        (false, false) => None,
        (false, true) => Some((a, Infinite::Up)),
        (true, false) => Some((b, Infinite::Down)),
        (true, true) => Some((0.0, Infinite::Both)),
    };
    let mut q = match (&options.points, way) {
        (Some(_), Some(_)) => {
            return Err(value("Infinity inputs cannot be used with break points."));
        }
        (Some(points), None) => {
            let mut points = points.clone();
            points.sort_by(f64::total_cmp);
            points.dedup();
            points.retain(|&p| a < p && p < b);
            if points.len() >= options.limit {
                return Err(value(format!(
                    "Number of break points ({}) must be less than subinterval limit ({})",
                    points.len(),
                    options.limit
                )));
            }
            let ends = [&[a], &points[..], &[b]].concat();
            adapt(
                &mut |a, b| kronrod21(&mut f, a, b),
                &ends,
                true,
                None,
                options,
            )?
        }
        (None, None) => adapt(
            &mut |a, b| kronrod21(&mut f, a, b),
            &[a, b],
            false,
            None,
            options,
        )?,
        (None, Some((bound, way))) => adapt(
            &mut |a, b| kronrod15(&mut |t| mapped(&mut f, bound, way, t), a, b),
            &[0.0, 1.0],
            false,
            None,
            options,
        )?,
    };
    q.neval = neval;
    Ok(q)
}

/// Halves the interval with the largest error until the sum of errors is small enough, and
/// extrapolates from the sums for shorter and shorter intervals. `ends` are the bounds of the first
/// intervals, by how often they were halved if `levels`, else by their length. `frequency` is that of
/// a sine or cosine in the function: there is no extrapolation before intervals are short for it.
pub(super) fn adapt(
    rule: &mut dyn FnMut(f64, f64) -> Result<Estimate>,
    ends: &[f64],
    levels: bool,
    frequency: Option<f64>,
    options: &QuadOptions,
) -> Result<Quad> {
    let QuadOptions {
        epsabs,
        epsrel,
        limit,
        ..
    } = *options;
    let first = ends.len() - 1;
    let mut s = Intervals::new(limit);
    let (mut result, mut abserr, mut abs) = (0.0, 0.0, 0.0);
    let mut spread = 0.0;
    for w in ends.windows(2) {
        let e = rule(w[0], w[1])?;
        result += e.value;
        abserr += e.error;
        abs += e.abs;
        spread = e.spread;
        s.push(w[0], w[1], e.value, e.error);
        if levels {
            s.all.levels.push(0);
            s.all.suspect.push(e.error == e.spread && e.error != 0.0);
        }
    }
    for (e, suspect) in s.all.errors.iter_mut().zip(&s.all.suspect) {
        if *suspect {
            *e = abserr;
        }
    }
    let mut errsum: f64 = s.all.errors.iter().sum();
    s.all.order = (0..first).collect();
    let errors = &s.all.errors;
    s.all
        .order
        .sort_by(|&i, &j| errors[j].total_cmp(&errors[i]));
    let size = result.abs();
    let mut errbnd = epsabs.max(epsrel * size);
    let mut ier = 0;
    if abserr <= 100.0 * EPS * abs && abserr > errbnd {
        ier = 2;
    }
    if limit == 1 || (levels && limit < ends.len()) {
        ier = 1;
    }
    let finish = |value: f64, error: f64, ier: u8, s: Intervals| {
        Ok(Quad {
            value,
            error,
            neval: 0,
            status: status(ier),
            intervals: s.all,
            cycles: Vec::new(),
        })
    };
    let done = abserr <= errbnd && (levels || frequency.is_some() || abserr != spread);
    if ier != 0 || done || abserr == 0.0 {
        return finish(result, abserr, ier, s);
    }

    let mut wynn = Extrapolation::new();
    let length = (ends[first] - ends[0]).abs();
    let short = |length: f64| frequency.is_none_or(|w| length * w <= 2.0);
    if short(0.5 * length) {
        wynn.push(result);
    }
    let mut ready = short(0.25 * length);
    s.select();
    let mut area = result;
    let positive = size >= (1.0 - 50.0 * EPS) * abs;
    abserr = HUGE;
    let mut small = length * if ready { 0.375 } else { 0.75 };
    let mut level = 1;
    let (mut large, mut wanted) = (errsum, errbnd);
    let (mut extrapolating, mut give_up) = (false, false);
    let (mut roundoff1, mut roundoff2, mut roundoff3) = (0, 0, 0);
    let mut noisy = false;
    let (mut misses, mut correction) = (0, 0.0);
    // Whether the sum of all intervals is the result, and not an extrapolation.
    let mut plain = false;
    'halve: for last in first + 1..=limit {
        let i = s.worst;
        let error = s.all.errors[i];
        let (a1, b2) = (s.all.a[i], s.all.b[i]);
        let middle = 0.5 * (a1 + b2);
        let (e1, e2) = (rule(a1, middle)?, rule(middle, b2)?);
        let (area12, error12) = (e1.value + e2.value, e1.error + e2.error);
        // In this order, for the same rounding as in QUADPACK.
        errsum = errsum + error12 - error;
        area = area + area12 - s.all.values[i];
        if e1.spread != e1.error && e2.spread != e2.error {
            if (s.all.values[i] - area12).abs() <= 1e-5 * area12.abs() && error12 >= 0.99 * error {
                if extrapolating {
                    roundoff2 += 1;
                } else {
                    roundoff1 += 1;
                }
            }
            if last > 10 && error12 > error {
                roundoff3 += 1;
            }
        }
        s.divide(i, (a1, middle, b2), &e1, &e2);
        let depth = if levels {
            s.all.levels[i] += 1;
            let depth = s.all.levels[i];
            s.all.levels.push(depth);
            depth
        } else {
            0
        };
        errbnd = epsabs.max(epsrel * area.abs());
        if roundoff1 + roundoff2 >= 10 || roundoff3 >= 20 {
            ier = 2;
        }
        if roundoff2 >= 5 {
            noisy = true;
        }
        if last == limit {
            ier = 1;
        }
        if a1.abs().max(b2.abs()) <= (1.0 + 100.0 * EPS) * (middle.abs() + 1000.0 * TINY) {
            ier = 4;
        }
        s.sort();
        if errsum <= errbnd {
            plain = true;
            break;
        }
        if ier != 0 {
            break;
        }
        if last == 2 && !levels && ready {
            (large, wanted) = (errsum, errbnd);
            wynn.push(area);
            continue;
        }
        if give_up {
            continue;
        }
        if !ready {
            let width = s.width();
            if width <= small {
                small *= 0.5;
                if short(0.25 * width) {
                    ready = true;
                    (large, wanted) = (errsum, errbnd);
                }
            }
            continue;
        }
        large -= error;
        let still_large = if levels {
            depth < level
        } else {
            (middle - a1).abs() > small
        };
        if still_large {
            large += error12;
        }
        // Whether the next interval to halve is one of the larger ones.
        let is_large = |s: &Intervals| match levels {
            true => s.all.levels[s.worst] < level,
            false => s.width() > small,
        };
        if !extrapolating {
            if is_large(&s) {
                continue;
            }
            extrapolating = true;
            s.rank = 1;
        }
        if !noisy && large > wanted {
            // The larger intervals have too large an error: halve those first.
            for _ in s.rank..s.sorted() {
                s.select();
                if is_large(&s) {
                    continue 'halve;
                }
                s.rank += 1;
            }
        }
        wynn.push(area);
        if (!levels && frequency.is_none()) || wynn.n > 2 {
            let (limit, error) = wynn.limit();
            misses += 1;
            if misses > 5 && abserr < 1e-3 * errsum {
                ier = 5;
            }
            if error < abserr {
                misses = 0;
                (abserr, result, correction) = (error, limit, large);
                wanted = epsabs.max(epsrel * limit.abs());
                if abserr <= wanted && (!levels || abserr < wanted) {
                    break;
                }
            }
            if wynn.n == 1 {
                give_up = true;
            }
            if ier == 5 {
                break;
            }
        }
        s.rank = 0;
        s.select();
        extrapolating = false;
        small *= 0.5;
        level += 1;
        large = errsum;
    }

    if !plain && abserr != HUGE {
        let mut test_divergence = true;
        if ier != 0 || noisy {
            if noisy {
                abserr += correction;
            }
            if ier == 0 {
                ier = 3;
            }
            if result != 0.0 && area != 0.0 {
                plain = abserr / result.abs() > errsum / area.abs();
            } else {
                plain = abserr > errsum;
                test_divergence = area != 0.0;
            }
        }
        if !plain {
            let positive = positive || result.abs().max(area.abs()) > abs * 0.01;
            let ratio = result / area;
            let apart = !ratio.is_nan() && !(0.01..=100.0).contains(&ratio);
            if test_divergence && positive && (apart || errsum > area.abs()) {
                ier = 6;
            }
            return finish(result, abserr, ier, s);
        }
    }
    let sum = s.all.values.iter().sum();
    finish(sum, errsum, ier, s)
}
