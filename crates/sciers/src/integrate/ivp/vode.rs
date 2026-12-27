//! VODE and ZVODE: multistep methods with coefficients for steps of any lengths.

use faer::c64;
use numers::{Array, Result};

use super::multistep::{
    Driver, Goal, History, Limits, Multistep, Newton, OdeStatus, StepEnd, StepInfo, axpy,
};
use super::solver::{System, call};
use crate::field::{Field, load, store};
use crate::integrate::{by, value};

const EPS: f64 = f64::EPSILON;
/// The most corrections in a step.
const MAX_CORRECTIONS: usize = 3;
/// What keeps divisions by errors of 0 finite.
const ADDON: f64 = 1e-6;
/// How much longer a step has to be able to be for a change.
const WORTH: f64 = 1.5;

/// The formulas of [`Vode`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Family {
    /// Adams' method, of orders up to 12.
    #[default]
    Adams,
    /// Backward differentiation, of orders up to 5, for stiff equations.
    Bdf,
}

/// How [`Vode`] solves for the end of a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Corrector {
    /// By putting the solution into the equation again. This does not use the Jacobian, and is
    /// not for stiff equations.
    #[default]
    Functional,
    /// By Newton's method, with the Jacobian of the system.
    Newton,
    /// By Newton's method as if element `i` of the function only depended on element `i` of `y`,
    /// from differences.
    Diagonal,
}

/// The options of [`Vode`].
#[derive(Clone, Debug)]
pub struct VodeOptions {
    /// The formulas.
    pub family: Family,
    /// How the end of a step is solved for.
    pub corrector: Corrector,
    /// The highest order.
    pub max_order: usize,
    /// The error allowed as a part of `y`: one number, or one for each element.
    pub rtol: Vec<f64>,
    /// The error allowed: one number, or one for each element.
    pub atol: Vec<f64>,
    /// The length of the first step; chosen if it is 0.
    pub first_step: f64,
    /// The longest step.
    pub max_step: f64,
    /// The shortest step.
    pub min_step: f64,
    /// The most steps of one call.
    pub max_steps: usize,
}

impl Default for VodeOptions {
    fn default() -> Self {
        VodeOptions {
            family: Family::Adams,
            corrector: Corrector::Functional,
            max_order: 12,
            rtol: vec![1e-6],
            atol: vec![1e-12],
            first_step: 0.0,
            max_step: f64::INFINITY,
            min_step: 0.0,
            max_steps: 500,
        }
    }
}

/// The method: the formulas, the corrector and the highest order.
pub(super) type Choice = (Family, Corrector, usize);

/// The part of the state that is not the history.
pub(super) struct Core<T> {
    past: History<T>,
    stiff: bool,
    corrector: Corrector,
    max_order: usize,
    /// The coefficients of the corrector, and what the norms of errors are divided by: at one
    /// order less, at the same one, and at one more; and for comparing with the last step.
    el: [f64; 13],
    test: [f64; 4],
    /// The lengths of the last steps.
    tau: [f64; 13],
    newton: Newton<T>,
    /// Whether the matrix has to be factorized anew, and whether its Jacobian is of this step.
    stale: bool,
    current: bool,
    /// Whether the corrections did not converge in this step.
    failed: bool,
    /// The steps at which the matrix was factorized and the Jacobian found.
    factorized: usize,
    found: usize,
    /// By how much `h / el[1]` has changed since, and `1 / el[1]` of the last step.
    change: f64,
    last_rl1: f64,
    /// How fast the corrections shrink.
    rate: f64,
    /// The largest growth of the next step. It is 1 after a failure.
    most: f64,
    /// The steps until the order is thought of.
    wait: usize,
    /// The next step as a part of `h`, its order, and whether there is a change.
    ratio: f64,
    next_order: usize,
    changed: bool,
    /// `test[3]` when the error before was saved.
    saved_test: f64,
    /// A shorter next step, asked for from outside.
    wanted: Option<f64>,
    /// The function, and the correction or the error.
    f: Vec<T>,
    error: Vec<T>,
}

/// The root of the mean square of the elements, each times its weight.
fn norm<T: Field>(x: &[T], weight: &[f64]) -> f64 {
    let squares = x.iter().zip(weight).map(|(x, w)| {
        let (re, im) = (x.re() * w, x.im() * w);
        re * re + im * im
    });
    (squares.sum::<f64>() / x.len() as f64).sqrt()
}

/// Multiplies the polynomial with coefficients `p[..=degree]` by `a + b x`.
fn times(p: &mut [f64], degree: usize, a: f64, b: f64) {
    for i in (1..=degree + 1).rev() {
        p[i] = p[i] * a + p[i - 1] * b;
    }
    p[0] *= a;
}

/// The sum of `p[i] / (i + k)` with changing signs.
fn alternate(p: &[f64], k: usize) -> f64 {
    let mut sign = -1.0;
    let terms = p.iter().enumerate().map(|(i, p)| {
        sign = -sign;
        sign * p / (i + k) as f64
    });
    terms.sum()
}

impl<T: Field> Core<T> {
    /// Sets the coefficients for the steps that were made and the next one.
    fn coefficients(&mut self) {
        let (nq, h) = (self.past.nq, self.past.h);
        let l = (nq + 1) as f64;
        // The order is thought of after this step, which needs more of them.
        let think = self.wait == 1;
        if !self.stiff {
            if nq == 1 {
                self.el = [0.0; 13];
                (self.el[0], self.el[1]) = (1.0, 1.0);
                self.test = [1.0, 2.0, 12.0, 1.0];
                return;
            }
            // The derivative of the polynomial.
            let mut p = [0.0; 14];
            p[0] = 1.0;
            let mut past = h;
            for j in 1..nq {
                if j == nq - 1 && think {
                    self.test[0] = p[nq - 2] / (nq as f64 * alternate(&p[..nq - 1], 2));
                }
                times(&mut p, j - 1, 1.0, h / past);
                past += self.tau[j - 1];
            }
            let (whole, first) = (alternate(&p[..nq], 1), alternate(&p[..nq], 2));
            self.el = [0.0; 13];
            self.el[0] = 1.0;
            for i in 1..=nq {
                self.el[i] = p[i - 1] / whole / i as f64;
            }
            let xi = past / h;
            self.test[1] = xi * whole / first;
            self.test[3] = xi / self.el[nq];
            if think {
                times(&mut p, nq - 1, 1.0, 1.0 / xi);
                self.test[2] = l * whole / alternate(&p[..=nq], 2);
            }
            return;
        }
        let mut el = [0.0; 13];
        (el[0], el[1]) = (1.0, 1.0);
        let (mut alpha, mut ahat) = (-1.0, -1.0);
        let (mut rxi, mut rxis) = (1.0, 1.0);
        let mut past = h;
        if nq > 1 {
            for j in 1..nq - 1 {
                past += self.tau[j - 1];
                rxi = h / past;
                alpha -= 1.0 / (j + 1) as f64;
                times(&mut el, j, 1.0, rxi);
            }
            alpha -= 1.0 / nq as f64;
            rxis = -el[1] - alpha;
            past += self.tau[nq - 2];
            rxi = h / past;
            ahat = -el[1] - rxi;
            times(&mut el, nq - 1, 1.0, rxis);
        }
        let t1 = 1.0 - ahat + alpha;
        let t2 = 1.0 + nq as f64 * t1;
        self.test[1] = (alpha * t2 / t1).abs();
        self.test[3] = (t2 / (el[nq] * rxi / rxis)).abs();
        if think {
            let t3 = alpha + 1.0 / nq as f64;
            let t4 = ahat + rxi;
            self.test[0] = (t3 / (1.0 - t4 + t3) * el[nq] / rxis).abs();
            past += self.tau[nq - 1];
            rxi = h / past;
            let t5 = alpha - 1.0 / l;
            let t6 = ahat - rxi;
            self.test[2] = (t2 / (1.0 - t6 + t5) * rxi * (l + 1.0) * t5).abs();
        }
        self.el = el;
    }

    /// The product of `x + xi` for the steps before the last one, `count` of them, times `x` to
    /// the power `low`.
    fn product(&self, count: usize, low: usize) -> [f64; 14] {
        let mut p = [0.0; 14];
        p[low] = 1.0;
        let mut past = 0.0;
        for j in 0..count {
            past += self.tau[j];
            times(&mut p, low + j, past / self.past.h, 1.0);
        }
        p
    }

    /// Changes the history to one order less.
    fn lower(&mut self) {
        let nq = self.past.nq;
        if nq > 2 {
            let mut p;
            if self.stiff {
                p = self.product(nq - 2, 2);
            } else {
                p = self.product(nq - 2, 1);
                // Each from the one before it, already changed, as DVODE does.
                for j in 2..nq {
                    p[j] = nq as f64 * p[j - 1] / j as f64;
                }
            }
            let last = self.past.column(nq).to_vec();
            for (j, &p) in p.iter().enumerate().take(nq).skip(2) {
                axpy(-p, &last, self.past.column_mut(j));
            }
        }
        self.past.nq -= 1;
    }

    /// Changes the history to one order more.
    fn raise(&mut self) {
        let nq = self.past.nq;
        self.past.nq += 1;
        if !self.stiff {
            self.past.column_mut(nq + 1).fill(T::zero());
            return;
        }
        let mut p = [0.0; 14];
        p[2] = 1.0;
        let (mut alpha0, mut alpha1, mut product, mut before) = (-1.0, 1.0, 1.0, 1.0);
        let mut past = self.past.h;
        for j in 1..nq {
            past += self.tau[j];
            let xi = past / self.past.h;
            product *= xi;
            alpha0 -= 1.0 / (j + 1) as f64;
            alpha1 += 1.0 / xi;
            times(&mut p, j + 1, before, 1.0);
            before = xi;
        }
        let t1 = (-alpha0 - alpha1) / product;
        // The error that was saved, of the last step.
        let saved = self.past.column(self.max_order).iter();
        let new: Vec<T> = saved.map(|&e| by(e, t1)).collect();
        for (j, &p) in p.iter().enumerate().take(nq + 1).skip(2) {
            axpy(p, &new, self.past.column_mut(j));
        }
        self.past.column_mut(nq + 1).copy_from_slice(&new);
    }

    /// Makes the next step `ratio` times as long.
    fn stretch(&mut self) {
        self.past.rescale(self.ratio);
        self.change *= self.ratio;
    }

    /// Finds the matrix of the corrector, from the last Jacobian if that may do. Gives whether it
    /// is not singular.
    fn matrix(&mut self, system: &mut System<'_>) -> Result<bool> {
        let past = &mut self.past;
        let n = past.n;
        let (h, rl1) = (past.h, self.last_rl1);
        if self.corrector == Corrector::Diagonal {
            past.info.nje += 1;
            self.current = true;
            let y1 = past.column(1);
            let r0 = self.f.iter().zip(y1).map(|(&f, &y1)| by(f, h) - y1);
            let r0: Vec<T> = r0.collect();
            let mut y = past.column(0).to_vec();
            axpy(0.1 * rl1, &r0, &mut y);
            let f = call(system, past.t, &y)?;
            past.info.nfe += 1;
            let mut over = Vec::with_capacity(n);
            for (i, &r0) in r0.iter().enumerate() {
                let r = by(r0, 0.1);
                let change = r - by(f[i] - self.f[i], h);
                if r0.modulus() < EPS / past.weight[i] {
                    over.push(T::one());
                } else if change == T::zero() {
                    return Ok(false);
                } else {
                    over.push(r.over(change));
                }
            }
            self.newton.diagonal(over, h * rl1);
            return Ok(true);
        }
        let nst = past.info.nst;
        if nst == 0 || nst > self.found + 50 || self.failed {
            self.found = nst;
            self.current = true;
            let size = norm(&self.f, &past.weight);
            self.newton.find(
                system,
                &mut past.info,
                past.t,
                &past.yh[..n],
                &self.f,
                size,
                &past.weight,
                h,
            )?;
        }
        Ok(self.newton.factorize(n, h * rl1))
    }

    /// Corrects what was predicted, and leaves the sum of the corrections in `error`. Gives the
    /// norm of it, or nothing if the corrections do not converge.
    fn correct(&mut self, system: &mut System<'_>) -> Result<Option<f64>> {
        let functional = self.corrector == Corrector::Functional;
        if functional {
            self.rate = 1.0;
            self.stale = false;
        } else if (self.change - 1.0).abs() > 0.3 || self.past.info.nst >= self.factorized + 20 {
            self.stale = true;
        }
        let rl1 = self.last_rl1;
        loop {
            self.f = call(system, self.past.t, self.past.column(0))?;
            self.past.info.nfe += 1;
            if self.stale {
                let regular = self.matrix(system)?;
                self.stale = false;
                self.change = 1.0;
                self.rate = 1.0;
                self.factorized = self.past.info.nst;
                if !regular {
                    break;
                }
            }
            self.error.fill(T::zero());
            let past = &mut self.past;
            let mut last = 0.0;
            for m in 0.. {
                let mut dy: Vec<T> = self.f.iter().map(|&f| by(f, rl1 * past.h)).collect();
                let slope = past.column(1).iter().zip(&self.error);
                for (d, (&y1, &e)) in dy.iter_mut().zip(slope) {
                    *d -= by(y1, rl1) + e;
                }
                if !functional {
                    if !self.newton.solve(rl1 * past.h, &mut dy) {
                        break;
                    }
                    if self.stiff && self.change != 1.0 {
                        let r = 2.0 / (1.0 + self.change);
                        dy.iter_mut().for_each(|d| *d = by(*d, r));
                    }
                }
                let del = norm(&dy, &past.weight);
                axpy(1.0, &dy, &mut self.error);
                if m > 0 {
                    self.rate = (0.3 * self.rate).max(del / last);
                }
                if del * self.rate.min(1.0) / (0.1 * self.test[1]) <= 1.0 {
                    self.current = false;
                    self.failed = false;
                    return Ok(Some(match m {
                        0 => del,
                        _ => norm(&self.error, &past.weight),
                    }));
                }
                if m + 1 == MAX_CORRECTIONS || (m > 0 && del > 2.0 * last) {
                    break;
                }
                last = del;
                let mut y = past.column(0).to_vec();
                axpy(1.0, &self.error, &mut y);
                self.f = call(system, past.t, &y)?;
                past.info.nfe += 1;
            }
            if functional || self.current {
                break;
            }
            self.failed = true;
            self.stale = true;
        }
        self.failed = true;
        self.stale = true;
        Ok(None)
    }

    /// By how much a step can grow whose error is `size` for the order, with a `bias`.
    fn growth(bias: f64, size: f64, order: usize) -> f64 {
        1.0 / ((bias * size).powf(1.0 / (order + 1) as f64) + ADDON)
    }

    /// Chooses the next step and its order after one with an error of `size`.
    fn choose(&mut self, size: f64, limits: &Limits) {
        let nq = self.past.nq;
        self.next_order = nq;
        self.changed = false;
        self.ratio = 1.0;
        if self.most == 1.0 {
            // Not right after a failure.
            self.wait = self.wait.max(2);
            return;
        }
        let mut best = Self::growth(6.0, size, nq);
        let mut order = nq;
        if self.wait == 0 {
            self.wait = 2;
            let weight = &self.past.weight;
            let mut down = 0.0;
            if nq > 1 {
                down = Self::growth(
                    6.0,
                    norm(self.past.column(nq), weight) / self.test[0],
                    nq - 1,
                );
            }
            let mut up = 0.0;
            if nq < self.max_order {
                let r = self.test[3] / self.saved_test
                    * (self.past.h / self.tau[1]).powi(nq as i32 + 1);
                let mut change = self.error.clone();
                axpy(-r, self.past.column(self.max_order), &mut change);
                up = Self::growth(10.0, norm(&change, weight) / self.test[2], nq + 1);
            }
            if best < up && up > down {
                (best, order) = (up, nq + 1);
                self.past
                    .column_mut(self.max_order)
                    .copy_from_slice(&self.error);
            } else if best < up || best < down {
                (best, order) = (down, nq - 1);
            }
        }
        if best >= WORTH {
            let ratio = best.min(self.most);
            self.ratio = ratio / (self.past.h.abs() * limits.hmxi() * ratio).max(1.0);
            self.next_order = order;
            self.changed = true;
        }
    }
}

impl<T: Field> Multistep<T> for Core<T> {
    const TOO_ACCURATE: (f64, f64) = (1.0, 2.0);
    type Options = Choice;

    fn norm(x: &[T], weight: &[f64]) -> f64 {
        norm(x, weight)
    }

    fn new(past: History<T>, &(family, corrector, max_order): &Choice) -> Self {
        let n = past.n;
        Core {
            past,
            stiff: family == Family::Bdf,
            corrector,
            max_order,
            el: [0.0; 13],
            test: [0.0; 4],
            tau: [0.0; 13],
            newton: Newton::new(),
            stale: true,
            current: false,
            failed: false,
            factorized: 0,
            found: 0,
            change: 0.0,
            last_rl1: 1.0,
            rate: 1.0,
            most: 1e4,
            wait: 2,
            ratio: 1.0,
            next_order: 1,
            changed: false,
            saved_test: 1.0,
            wanted: None,
            f: Vec::new(),
            error: vec![T::zero(); n],
        }
    }

    fn past(&self) -> &History<T> {
        &self.past
    }

    fn past_mut(&mut self) -> &mut History<T> {
        &mut self.past
    }

    fn first_step(
        &mut self,
        system: &mut System<'_>,
        f: &[T],
        goal: f64,
        limits: &Limits,
    ) -> Result<Option<f64>> {
        let past = &mut self.past;
        let (t, y) = (past.t, past.yh[..past.n].to_vec());
        let distance = (goal - t).abs();
        let round = EPS * t.abs().max(goal.abs());
        if distance < 2.0 * round {
            return Ok(None);
        }
        let low = 100.0 * round;
        let mut high = 0.1 * distance;
        for ((y, f), atol) in y.iter().zip(f).zip(limits.atol.iter().cycle()) {
            let (change, f) = (0.1 * y.modulus() + atol, f.modulus());
            if f * high > change {
                high = change / f;
            }
        }
        let mut h = (low * high).sqrt();
        if high < low {
            return Ok(Some(h.copysign(goal - t)));
        }
        // The step at which the second derivative matters.
        for i in 1.. {
            let step = h.copysign(goal - t);
            let mut moved = y.clone();
            axpy(step, f, &mut moved);
            let new = call(system, t + step, &moved)?;
            past.info.nfe += 1;
            let slope: Vec<T> = new
                .iter()
                .zip(f)
                .map(|(&a, &b)| by(a - b, 1.0 / step))
                .collect();
            let second = norm(&slope, &past.weight);
            let next = if second * high * high > 2.0 {
                (2.0 / second).sqrt()
            } else {
                (h * high).sqrt()
            };
            let ratio = next / h;
            if (2..4).contains(&i) && ratio >= 2.0 {
                // The second derivative must be wrong, from rounding.
                break;
            }
            h = next;
            if i == 4 || (ratio > 0.5 && ratio < 2.0) {
                break;
            }
        }
        Ok(Some((0.5 * h).max(low).min(high).copysign(goal - t)))
    }

    fn next_h(&self) -> f64 {
        self.past.h * self.ratio
    }

    fn shorten(&mut self, h: f64) {
        self.wanted = Some(h);
    }

    fn error(&self) -> &[T] {
        &self.error
    }

    fn step(&mut self, system: &mut System<'_>, limits: &Limits) -> Result<StepEnd> {
        self.current = false;
        self.failed = false;
        if self.past.info.nst == 0 {
            self.tau[0] = self.past.h;
        } else {
            if let Some(h) = self.wanted.take() {
                self.ratio = self.ratio.min(h / self.past.h);
                self.changed = true;
            }
            if self.changed {
                let nq = self.past.nq;
                if self.next_order > nq {
                    self.raise();
                } else if self.next_order < nq {
                    self.lower();
                }
                if self.next_order != nq {
                    self.wait = self.next_order + 1;
                }
                self.stretch();
            }
        }
        let start = self.past.t;
        let (mut stuck, mut failures) = (0, 0);
        let shortest = limits.min_step * 1.00001;
        loop {
            self.past.predict();
            self.coefficients();
            let rl1 = 1.0 / self.el[1];
            self.change *= rl1 / self.last_rl1;
            self.last_rl1 = rl1;
            let least = |h: f64| limits.least_ratio(h);
            let Some(size) = self.correct(system)? else {
                stuck += 1;
                self.most = 1.0;
                self.past.retract(start);
                if self.past.h.abs() <= shortest || stuck == 10 {
                    return Ok(StepEnd::NoConvergence);
                }
                self.ratio = least(self.past.h).max(0.25);
                self.stretch();
                continue;
            };
            let size = size / self.test[1];
            let nq = self.past.nq;

            if size > 1.0 || size.is_nan() {
                failures += 1;
                self.stale = true;
                self.past.retract(start);
                if self.past.h.abs() <= shortest || failures == 7 {
                    return Ok(StepEnd::ErrorTest);
                }
                self.most = 1.0;
                let least = least(self.past.h);
                if failures < 3 {
                    let ratio = Self::growth(6.0, size, nq).max(least).max(0.1);
                    self.ratio = match failures {
                        1 => ratio,
                        _ => ratio.min(0.2),
                    };
                    self.stretch();
                    continue;
                }
                // The higher derivatives must be wrong.
                self.ratio = least.max(0.1);
                if nq > 1 {
                    self.lower();
                    self.wait = nq;
                    self.stretch();
                    continue;
                }
                let past = &mut self.past;
                past.h *= self.ratio;
                self.tau[0] = past.h;
                self.f = call(system, past.t, past.column(0))?;
                past.info.nfe += 1;
                let h = past.h;
                for (d, &f) in past.column_mut(1).iter_mut().zip(&self.f) {
                    *d = by(f, h);
                }
                self.wait = 10;
                continue;
            }

            let info = &mut self.past.info;
            info.nst += 1;
            (info.hu, info.nqu, info.stiff) = (self.past.h, nq, self.stiff);
            self.tau.copy_within(..nq, 1);
            self.tau[0] = self.past.h;
            self.past.correct(&self.el[..=nq], &self.error);
            self.wait -= 1;
            if nq < self.max_order && self.wait == 1 {
                self.past
                    .column_mut(self.max_order)
                    .copy_from_slice(&self.error);
                self.saved_test = self.test[3];
            }
            self.choose(size, limits);
            self.most = 10.0;
            let r = 1.0 / self.test[1];
            self.error.iter_mut().for_each(|e| *e = by(*e, r));
            return Ok(StepEnd::Done);
        }
    }
}

enum Drivers {
    Real(Driver<f64, Core<f64>>),
    Complex(Driver<c64, Core<c64>>),
}

/// Runs `$body` on the driver of either type.
macro_rules! on_driver {
    ($drivers:expr, $d:ident => $body:expr) => {
        match $drivers {
            Drivers::Real($d) => $body,
            Drivers::Complex($d) => $body,
        }
    };
}

/// The solvers VODE, and ZVODE where `y` is complex: `scipy.integrate.ode` with `vode` and
/// `zvode`. ZVODE needs a function whose complex derivative exists.
///
/// The equations are not kept: each call has to get the same ones.
///
/// ```
/// use sciers::Array;
/// use sciers::integrate::{Corrector, Family, Goal, OdeStatus, System, Vode, VodeOptions};
///
/// // A stiff equation: y goes to cos(t) quickly.
/// let mut f = |t: f64, y: &Array| {
///     let y = y.to_vec::<f64>().unwrap()[0];
///     Array::from_vec(vec![-1e4 * (y - t.cos()) - t.sin()], &[1])
/// };
/// let y0 = Array::from_vec(vec![0.0], &[1])?;
/// let options = VodeOptions {
///     family: Family::Bdf,
///     corrector: Corrector::Newton,
///     ..Default::default()
/// };
/// let mut solver = Vode::new(&y0, 0.0, options)?;
/// let mut system = System { fun: &mut f, jac: Default::default(), vectorized: false };
/// assert_eq!(solver.integrate(&mut system, Goal::at(1.0))?, OdeStatus::Success);
/// assert!((solver.y().to_vec::<f64>().unwrap()[0] - 1f64.cos()).abs() < 1e-5);
/// # Ok::<(), sciers::Error>(())
/// ```
pub struct Vode {
    drivers: Drivers,
    choice: Choice,
}

impl Vode {
    /// At `y(t0) = y0`, which says whether the solution is complex.
    pub fn new(y0: &Array, t0: f64, options: VodeOptions) -> Result<Self> {
        if y0.ndim() > 1 {
            return Err(value("the initial `y` must be one-dimensional."));
        }
        let highest = match options.family {
            Family::Adams => 12,
            Family::Bdf => 5,
        };
        let order = options.max_order.clamp(1, highest);
        let limits = Limits {
            rtol: options.rtol,
            atol: options.atol,
            first_step: options.first_step,
            max_step: options.max_step,
            min_step: options.min_step,
            max_steps: options.max_steps,
        };
        let n = [y0.len()];
        let drivers = match y0.dtype().is_complex() {
            true => Drivers::Complex(Driver::new(load(y0, &n)?, t0, order, limits)),
            false => Drivers::Real(Driver::new(load(y0, &n)?, t0, order, limits)),
        };
        Ok(Vode {
            drivers,
            choice: (options.family, options.corrector, order),
        })
    }

    /// Goes on to a goal. After an error, and if the first call fails, the next one starts anew
    /// from where the solver is.
    pub fn integrate(&mut self, system: &mut System<'_>, goal: Goal) -> Result<OdeStatus> {
        on_driver!(&mut self.drivers, d => d.integrate(system, goal, &self.choice))
    }

    /// Where the solver is.
    pub fn t(&self) -> f64 {
        on_driver!(&self.drivers, d => d.t)
    }

    /// The solution there.
    pub fn y(&self) -> Array {
        on_driver!(&self.drivers, d => store(d.y.clone(), &[d.y.len()]))
            .expect("one axis of this length")
    }

    /// How it got there.
    pub fn info(&self) -> StepInfo {
        on_driver!(&self.drivers, d => d.info)
    }
}
