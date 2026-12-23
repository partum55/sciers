//! Steps that satisfy the strong Wolfe conditions, as `scipy.optimize._linesearch` and MINPACK-2.

use numers::Result;

use super::diff::Objective;
use super::vector::{dot, step};

/// What a step of the search by Moré and Thuente asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Task {
    /// The function and its slope at the step.
    Evaluate,
    /// Nothing: the step satisfies the conditions.
    Converged,
    /// Nothing: no better step can be found.
    Warning,
    /// Nothing: the start makes no sense.
    Error,
}

/// The search by Moré and Thuente (`dcsrch`).
pub(super) struct Search {
    gtol: f64,
    xtol: f64,
    min: f64,
    max: f64,
    bracketed: bool,
    stage: u8,
    finit: f64,
    ginit: f64,
    gtest: f64,
    width: f64,
    width1: f64,
    /// The best step so far, with the function and its slope there.
    best: [f64; 3],
    /// The other end of the interval.
    other: [f64; 3],
    low: f64,
    high: f64,
}

impl Search {
    /// Starts at a step of `stp`, given the function and its slope at 0.
    pub fn new(
        [ftol, gtol, xtol]: [f64; 3],
        [min, max]: [f64; 2],
        stp: f64,
        f: f64,
        g: f64,
    ) -> (Self, Task) {
        let bad = stp < min || stp > max || g >= 0.0 || max < min;
        let width = max - min;
        let search = Search {
            gtol,
            xtol,
            min,
            max,
            bracketed: false,
            stage: 1,
            finit: f,
            ginit: g,
            gtest: ftol * g,
            width,
            width1: width / 0.5,
            best: [0.0, f, g],
            other: [0.0, f, g],
            low: 0.0,
            high: stp + 4.0 * stp,
        };
        (search, if bad { Task::Error } else { Task::Evaluate })
    }

    /// The next step, given the function and its slope at `stp`.
    pub fn next(&mut self, stp: f64, f: f64, g: f64) -> (f64, Task) {
        let ftest = self.finit + stp * self.gtest;
        if self.stage == 1 && f <= ftest && g >= 0.0 {
            self.stage = 2;
        }
        let narrow = self.high - self.low <= self.xtol * self.high;
        if f <= ftest && g.abs() <= self.gtol * -self.ginit {
            return (stp, Task::Converged);
        }
        if (self.bracketed && (stp <= self.low || stp >= self.high || narrow))
            || (stp == self.max && f <= ftest && g <= self.gtest)
            || (stp == self.min && (f > ftest || g >= self.gtest))
        {
            return (stp, Task::Warning);
        }
        let mut stp = stp;
        if self.stage == 1 && f <= self.best[1] && f > ftest {
            // Until the function decreases enough, search on it minus the sloping line.
            let t = self.gtest;
            let tilt = |[x, f, g]: [f64; 3]| [x, f - x * t, g - t];
            let back = |[x, f, g]: [f64; 3]| [x, f + x * t, g + t];
            let (mut a, mut b) = (tilt(self.best), tilt(self.other));
            let tilted = f - stp * t;
            self.trial(&mut a, &mut b, &mut stp, tilted, g - t);
            (self.best, self.other) = (back(a), back(b));
        } else {
            let (mut a, mut b) = (self.best, self.other);
            self.trial(&mut a, &mut b, &mut stp, f, g);
            (self.best, self.other) = (a, b);
        }
        let (x, y) = (self.best[0], self.other[0]);
        if self.bracketed {
            if (y - x).abs() >= 0.66 * self.width1 {
                stp = x + 0.5 * (y - x);
            }
            self.width1 = self.width;
            self.width = (y - x).abs();
            (self.low, self.high) = (x.min(y), x.max(y));
        } else {
            self.low = stp + 1.1 * (stp - x);
            self.high = stp + 4.0 * (stp - x);
        }
        stp = stp.max(self.min).min(self.max);
        if self.bracketed
            && (stp <= self.low
                || stp >= self.high
                || self.high - self.low <= self.xtol * self.high)
        {
            stp = x;
        }
        (stp, Task::Evaluate)
    }

    /// A safeguarded step from cubic and quadratic interpolation (`dcstep`).
    fn trial(&mut self, a: &mut [f64; 3], b: &mut [f64; 3], stp: &mut f64, fp: f64, dp: f64) {
        let ([stx, fx, dx], [sty, fy, dy], t) = (*a, *b, *stp);
        let opposite = sign(dp) * sign(dx) < 0.0;
        // theta, and gamma without its sign, of the cubic through two points.
        let cubic = |theta: f64, d: f64, clamp: bool| {
            let s = theta.abs().max(d.abs()).max(dp.abs());
            let r = (theta / s).powi(2) - d / s * (dp / s);
            s * if clamp { r.max(0.0) } else { r }.sqrt()
        };
        let mut next;
        if fp > fx {
            let theta = 3.0 * (fx - fp) / (t - stx) + dx + dp;
            let mut gamma = cubic(theta, dx, false);
            if t < stx {
                gamma = -gamma;
            }
            let r = (gamma - dx + theta) / (gamma - dx + gamma + dp);
            let c = stx + r * (t - stx);
            let q = stx + dx / ((fx - fp) / (t - stx) + dx) / 2.0 * (t - stx);
            next = if (c - stx).abs() <= (q - stx).abs() {
                c
            } else {
                c + (q - c) / 2.0
            };
            self.bracketed = true;
        } else if opposite {
            let theta = 3.0 * (fx - fp) / (t - stx) + dx + dp;
            let mut gamma = cubic(theta, dx, false);
            if t > stx {
                gamma = -gamma;
            }
            let r = (gamma - dp + theta) / (gamma - dp + gamma + dx);
            let c = t + r * (stx - t);
            let q = t + dp / (dp - dx) * (stx - t);
            next = if (c - t).abs() > (q - t).abs() { c } else { q };
            self.bracketed = true;
        } else if dp.abs() < dx.abs() {
            let theta = 3.0 * (fx - fp) / (t - stx) + dx + dp;
            let mut gamma = cubic(theta, dx, true);
            if t > stx {
                gamma = -gamma;
            }
            let r = (gamma - dp + theta) / (gamma + (dx - dp) + gamma);
            let c = if r < 0.0 && gamma != 0.0 {
                t + r * (stx - t)
            } else if t > stx {
                self.high
            } else {
                self.low
            };
            let q = t + dp / (dp - dx) * (stx - t);
            let near = (c - t).abs() < (q - t).abs();
            if self.bracketed {
                next = if near { c } else { q };
                let limit = t + 0.66 * (sty - t);
                next = if t > stx {
                    limit.min(next)
                } else {
                    limit.max(next)
                };
            } else {
                next = if (c - t).abs() > (q - t).abs() { c } else { q };
                next = next.max(self.low).min(self.high);
            }
        } else if self.bracketed {
            let theta = 3.0 * (fp - fy) / (sty - t) + dy + dp;
            let mut gamma = cubic(theta, dy, false);
            if t > sty {
                gamma = -gamma;
            }
            let r = (gamma - dp + theta) / (gamma - dp + gamma + dy);
            next = t + r * (sty - t);
        } else {
            next = if t > stx { self.high } else { self.low };
        }
        if fp > fx {
            *b = [t, fp, dp];
        } else {
            if opposite {
                *b = *a;
            }
            *a = [t, fp, dp];
        }
        *stp = next;
    }
}

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

/// A line to search along.
pub(super) struct Line<'l> {
    pub x: &'l [f64],
    /// The direction.
    pub p: &'l [f64],
    /// The gradient at `x`.
    pub g: &'l [f64],
    pub f: f64,
    /// The function at the point before `x`, or a guess; if it is NaN, the first step is 1.
    pub before: f64,
    pub c1: f64,
    pub c2: f64,
    /// The least and the greatest step for Moré and Thuente.
    pub steps: [f64; 2],
}

/// A step along a line.
pub(super) struct Step {
    pub alpha: f64,
    pub f: f64,
    /// The gradient at the end, if it was evaluated last.
    pub g: Option<Vec<f64>>,
}

/// Whether to take a step: `(alpha, x, gradient)`.
type Accept<'c> = &'c mut dyn FnMut(f64, &[f64], &[f64]) -> bool;

/// A step that satisfies the strong Wolfe conditions and `accept`: by Moré and Thuente, or if that
/// fails by bracketing and zooming (Nocedal and Wright).
pub(super) fn search(
    o: &mut Objective<'_, '_>,
    line: &Line<'_>,
    accept: Accept<'_>,
) -> Result<Option<Step>> {
    if let Some(s) = more_thuente(o, line)? {
        let g = s.g.as_ref().expect("evaluated");
        if accept(s.alpha, &step(line.x, s.alpha, line.p), g) {
            return Ok(Some(s));
        }
    }
    nocedal_wright(o, line, accept)
}

/// The first step to try.
fn first(line: &Line<'_>, slope: f64) -> f64 {
    let a = if slope != 0.0 {
        (1.01 * 2.0 * (line.f - line.before) / slope).min(1.0)
    } else {
        1.0
    };
    if a < 0.0 { 1.0 } else { a }
}

fn more_thuente(o: &mut Objective<'_, '_>, line: &Line<'_>) -> Result<Option<Step>> {
    let slope = dot(line.g, line.p);
    let mut stp = first(line, slope);
    let (mut s, mut task) = Search::new([line.c1, line.c2, 1e-14], line.steps, stp, line.f, slope);
    let (mut f, mut g) = (line.f, line.g.to_vec());
    // The start counts as one of 100 iterations.
    for _ in 1..100 {
        match task {
            _ if !stp.is_finite() => return Ok(None),
            Task::Evaluate => {}
            Task::Converged => {
                return Ok(Some(Step {
                    alpha: stp,
                    f,
                    g: Some(g),
                }));
            }
            Task::Warning | Task::Error => return Ok(None),
        }
        let x = step(line.x, stp, line.p);
        f = o.value(&x)?;
        g = o.gradient(&x)?;
        (stp, task) = s.next(stp, f, dot(&g, line.p));
    }
    Ok((task == Task::Converged).then_some(Step {
        alpha: stp,
        f,
        g: Some(g),
    }))
}

fn nocedal_wright(
    o: &mut Objective<'_, '_>,
    line: &Line<'_>,
    accept: Accept<'_>,
) -> Result<Option<Step>> {
    let amax = 1e100;
    let slope0 = dot(line.g, line.p);
    let mut a0 = 0.0;
    let mut a1 = first(line, slope0).min(amax);
    let (mut f0, mut d0) = (line.f, slope0);
    let mut f1 = o.value(&step(line.x, a1, line.p))?;
    for i in 0..10 {
        if a1 == 0.0 || a0 > amax {
            return Ok(None);
        }
        if f1 > line.f + line.c1 * a1 * slope0 || (f1 >= f0 && i > 0) {
            return zoom(o, line, accept, slope0, [a0, f0, d0], [a1, f1]);
        }
        let x = step(line.x, a1, line.p);
        let g = o.gradient(&x)?;
        let d1 = dot(&g, line.p);
        if d1.abs() <= -line.c2 * slope0 && accept(a1, &x, &g) {
            return Ok(Some(Step {
                alpha: a1,
                f: f1,
                g: Some(g),
            }));
        }
        if d1 >= 0.0 {
            return zoom(o, line, accept, slope0, [a1, f1, d1], [a0, f0]);
        }
        (a0, f0, d0) = (a1, f1, d1);
        a1 = (2.0 * a1).min(amax);
        f1 = o.value(&step(line.x, a1, line.p))?;
    }
    Ok(Some(Step {
        alpha: a1,
        f: f1,
        g: None,
    }))
}

/// The minimum of the cubic through three points with a slope at the first.
fn cubic_min(a: f64, fa: f64, fpa: f64, b: f64, fb: f64, c: f64, fc: f64) -> Option<f64> {
    let (db, dc) = (b - a, c - a);
    let denom = (db * dc).powi(2) * (db - dc);
    let (u, v) = (fb - fa - fpa * db, fc - fa - fpa * dc);
    let k3 = (dc.powi(2) * u - db.powi(2) * v) / denom;
    let k2 = (-dc.powi(3) * u + db.powi(3) * v) / denom;
    let x = a + (-k2 + (k2 * k2 - 3.0 * k3 * fpa).sqrt()) / (3.0 * k3);
    x.is_finite().then_some(x)
}

/// The minimum of the parabola through two points with a slope at the first.
fn quadratic_min(a: f64, fa: f64, fpa: f64, b: f64, fb: f64) -> Option<f64> {
    let db = b - a;
    let k = (fb - fa - fpa * db) / (db * db);
    let x = a - fpa / (2.0 * k);
    x.is_finite().then_some(x)
}

fn zoom(
    o: &mut Objective<'_, '_>,
    line: &Line<'_>,
    accept: Accept<'_>,
    slope0: f64,
    [mut lo, mut f_lo, mut d_lo]: [f64; 3],
    [mut hi, mut f_hi]: [f64; 2],
) -> Result<Option<Step>> {
    let (mut recent, mut f_recent) = (0.0, line.f);
    for i in 0..=10 {
        let width = hi - lo;
        let (a, b) = if width < 0.0 { (hi, lo) } else { (lo, hi) };
        let inside = |x: &f64, margin: f64| !(*x > b - margin || *x < a + margin);
        let cubic = (i > 0)
            .then(|| cubic_min(lo, f_lo, d_lo, hi, f_hi, recent, f_recent))
            .flatten()
            .filter(|x| inside(x, 0.2 * width));
        let at = cubic
            .or_else(|| quadratic_min(lo, f_lo, d_lo, hi, f_hi).filter(|x| inside(x, 0.1 * width)))
            .unwrap_or(lo + 0.5 * width);
        let x = step(line.x, at, line.p);
        let f = o.value(&x)?;
        if f > line.f + line.c1 * at * slope0 || f >= f_lo {
            (recent, f_recent) = (hi, f_hi);
            (hi, f_hi) = (at, f);
        } else {
            let g = o.gradient(&x)?;
            let d = dot(&g, line.p);
            if d.abs() <= -line.c2 * slope0 && accept(at, &x, &g) {
                return Ok(Some(Step {
                    alpha: at,
                    f,
                    g: Some(g),
                }));
            }
            if d * (hi - lo) >= 0.0 {
                (recent, f_recent) = (hi, f_hi);
                (hi, f_hi) = (lo, f_lo);
            } else {
                (recent, f_recent) = (lo, f_lo);
            }
            (lo, f_lo, d_lo) = (at, f, d);
        }
    }
    Ok(None)
}
