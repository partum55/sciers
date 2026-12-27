//! LSODA of ODEPACK: Adams' method, and backward differentiation where the equations are stiff.

use numers::{Array, Error, Result};

use super::multistep::{
    Driver, Goal, History, Limits, Multistep, Newton, OdeStatus, StepEnd, StepInfo, Stop, axpy,
};
use super::solver::{System, call};
use crate::field::{Field, load, store};
use crate::integrate::{by, value};

const EPS: f64 = f64::EPSILON;
/// The most corrections in a step.
const MAX_CORRECTIONS: usize = 3;
/// How far Adams' method of each order is stable: the step times the Lipschitz constant.
const STABLE: [f64; 12] = [
    0.5, 0.575, 0.55, 0.45, 0.35, 0.25, 0.20, 0.15, 0.10, 0.075, 0.050, 0.025,
];
/// By how much steps have to grow for Adams' method to be given up.
const RATIO: f64 = 5.0;
/// The steps between two thoughts of the other method.
const PATIENCE: i32 = 20;

/// The options of [`Lsoda`] and [`odeint`].
#[derive(Clone, Debug)]
pub struct LsodaOptions {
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
    /// The highest order of Adams' method, up to 12.
    pub max_order_adams: usize,
    /// The highest order of backward differentiation, up to 5.
    pub max_order_bdf: usize,
}

impl Default for LsodaOptions {
    fn default() -> Self {
        LsodaOptions {
            rtol: vec![1e-6],
            atol: vec![1e-12],
            first_step: 0.0,
            max_step: f64::INFINITY,
            min_step: 0.0,
            max_steps: 500,
            max_order_adams: 12,
            max_order_bdf: 5,
        }
    }
}

/// The highest orders: of Adams' method, and of backward differentiation.
#[derive(Clone, Copy)]
pub(super) struct Orders {
    adams: usize,
    bdf: usize,
}

impl Orders {
    /// Within what there is.
    fn new(adams: usize, bdf: usize) -> Self {
        Orders {
            adams: adams.clamp(1, 12),
            bdf: bdf.clamp(1, 5),
        }
    }

    pub fn most(self) -> usize {
        self.adams.max(self.bdf)
    }
}

/// The coefficients of the corrector for each order, and what the norm of an error is divided by
/// for the step at one order less, at the same one, and at one more.
struct Table {
    el: [[f64; 13]; 12],
    test: [[f64; 3]; 12],
}

impl Table {
    /// Of backward differentiation.
    fn stiff() -> Table {
        let mut t = Table {
            el: [[0.0; 13]; 12],
            test: [[0.0; 3]; 12],
        };
        // The coefficients of (x + 1) (x + 2) ...
        let mut p = [0.0; 13];
        p[0] = 1.0;
        let mut over = 1.0;
        for (q, (el, test)) in t.el.iter_mut().zip(&mut t.test).take(5).enumerate() {
            let k = (q + 1) as f64;
            for i in (1..=q + 1).rev() {
                p[i] = p[i - 1] + k * p[i];
            }
            p[0] *= k;
            for (el, x) in el.iter_mut().zip(p) {
                *el = x / p[1];
            }
            *test = [over, (k + 1.0) / el[0], (k + 2.0) / el[0]];
            over /= k;
        }
        t
    }

    /// Of Adams' method.
    fn adams() -> Table {
        let mut t = Table {
            el: [[0.0; 13]; 12],
            test: [[0.0; 3]; 12],
        };
        (t.el[0][0], t.el[0][1]) = (1.0, 1.0);
        t.test[0][1] = 2.0;
        t.test[1][0] = 1.0;
        let mut p = [0.0; 13];
        p[0] = 1.0;
        // One over the factorial.
        let mut over = 1.0;
        for q in 1..12 {
            let (k, last) = (q as f64, over);
            over /= k + 1.0;
            for i in (1..=q).rev() {
                p[i] = p[i - 1] + k * p[i];
            }
            p[0] *= k;
            // The integrals of p(x) and of x p(x) from -1 to 0.
            let (mut whole, mut first) = (p[0], p[0] / 2.0);
            let mut sign = 1.0;
            for (i, x) in p[1..=q].iter().enumerate() {
                sign = -sign;
                whole += sign * x / (i + 2) as f64;
                first += sign * x / (i + 3) as f64;
            }
            (t.el[q][0], t.el[q][1]) = (whole * last, 1.0);
            for i in 1..=q {
                t.el[q][i + 1] = last * p[i] / (i + 1) as f64;
            }
            let test = 1.0 / (over * first);
            t.test[q][1] = test;
            t.test[q - 1][2] = test;
            if q < 11 {
                t.test[q + 1][0] = test * over / (k + 2.0);
            }
        }
        t
    }

    /// What tells the error of one method from that of the other.
    fn error(&self, order: usize) -> f64 {
        self.test[order - 1][1] * self.el[order - 1][order]
    }
}

/// The part of the state that is not the history.
pub(super) struct Core<T> {
    past: History<T>,
    orders: Orders,
    /// Whether the method is backward differentiation.
    stiff: bool,
    tables: [Table; 2],
    el: [f64; 13],
    newton: Newton<T>,
    /// The norm of the Jacobian.
    jac_norm: f64,
    /// Whether the matrix has to be found anew, and whether it is of this step.
    stale: bool,
    current: bool,
    /// The step at which it was found, and by how much `h el[0]` has changed since.
    found: usize,
    change: f64,
    /// How fast the corrections shrink.
    rate: f64,
    /// The largest growth of the next step.
    most: f64,
    /// The steps until the next change of the step or the order.
    wait: usize,
    /// The steps until the other method is thought of.
    patience: i32,
    /// The largest Lipschitz constant since the last change, and the last one that was known.
    lipschitz: f64,
    lipschitz_known: f64,
    /// Whether stability kept the last step short.
    restricted: bool,
    /// A shorter next step, asked for from outside.
    wanted: Option<f64>,
    /// The function, and the correction or the error.
    f: Vec<T>,
    error: Vec<T>,
}

impl<T: Field> Core<T> {
    fn table(&self) -> &Table {
        &self.tables[usize::from(self.stiff)]
    }

    fn test(&self) -> [f64; 3] {
        self.table().test[self.past.nq - 1]
    }

    fn highest(&self) -> usize {
        match self.stiff {
            true => self.orders.bdf,
            false => self.orders.adams,
        }
    }

    /// Takes the coefficients of the order.
    fn load(&mut self) {
        let el = self.table().el[self.past.nq - 1];
        self.change *= el[0] / self.el[0];
        self.el = el;
    }

    /// Makes the next step `ratio` times as long, within the limits.
    fn stretch(&mut self, ratio: f64, limits: &Limits) {
        let h = self.past.h.abs();
        let mut ratio = ratio.min(self.most);
        ratio /= (h * limits.hmxi() * ratio).max(1.0);
        if !self.stiff {
            self.restricted = false;
            let pdh = (h * self.lipschitz_known).max(1e-6);
            let stable = STABLE[self.past.nq - 1];
            if ratio * pdh * 1.00001 >= stable {
                ratio = stable / pdh;
                self.restricted = true;
            }
        }
        self.past.rescale(ratio);
        self.change *= ratio;
        self.wait = self.past.nq + 1;
    }

    /// Predicts the solution at the end of the step, and gives its norm.
    fn predict(&mut self) -> f64 {
        if (self.change - 1.0).abs() > 0.3 || self.past.info.nst >= self.found + 20 {
            self.stale = self.stiff;
        }
        self.past.predict();
        norm(self.past.column(0), &self.past.weight)
    }

    /// Corrects what was predicted, and leaves the sum of the corrections in `error`. Gives the
    /// number of corrections and the size of the last one, or nothing if they do not converge.
    fn correct(&mut self, system: &mut System<'_>, size: f64) -> Result<Option<(usize, f64)>> {
        loop {
            let past = &mut self.past;
            let (h, hl) = (past.h, past.h * self.el[0]);
            self.f = call(system, past.t, past.column(0))?;
            past.info.nfe += 1;
            if self.stale {
                let size = norm(&self.f, &past.weight);
                self.newton.find(
                    system,
                    &mut past.info,
                    past.t,
                    &past.yh[..past.n],
                    &self.f,
                    size,
                    &past.weight,
                    h,
                )?;
                self.jac_norm = self.newton.norm(&past.weight);
                self.current = true;
                self.stale = false;
                self.change = 1.0;
                self.found = past.info.nst;
                self.rate = 0.7;
                if !self.newton.factorize(past.n, hl) {
                    return Ok(None);
                }
            }
            self.error.fill(T::zero());
            let (mut fastest, mut last) = (0.0_f64, 0.0);
            for m in 0.. {
                // The next correction and the sum with it.
                let mut dy: Vec<T> = self.f.iter().map(|&f| by(f, h)).collect();
                let slope = past.column(1).iter().zip(&self.error);
                for (d, (&y1, &e)) in dy.iter_mut().zip(slope) {
                    *d = *d - y1 - e;
                }
                if self.stiff && !self.newton.solve(hl, &mut dy) {
                    break;
                }
                let del = norm(&dy, &past.weight);
                axpy(1.0, &dy, &mut self.error);
                if del <= 100.0 * size * EPS {
                    return Ok(Some((m, del)));
                }
                if m > 0 {
                    let rate = if del <= 1024.0 * last {
                        del / last
                    } else {
                        1024.0
                    };
                    fastest = fastest.max(rate);
                    self.rate = (0.2 * self.rate).max(rate);
                }
                if m > 0 || self.stiff {
                    // Of this order and of the error that is allowed.
                    let nq = past.nq;
                    let conit = 0.5 / (nq + 2) as f64;
                    let test = self.tables[usize::from(self.stiff)].test[nq - 1][1];
                    if del * (1.5 * self.rate).min(1.0) / (test * conit) <= 1.0 {
                        self.lipschitz = self.lipschitz.max(fastest / hl.abs());
                        if self.lipschitz != 0.0 {
                            self.lipschitz_known = self.lipschitz;
                        }
                        return Ok(Some((m, del)));
                    }
                }
                if m + 1 == MAX_CORRECTIONS || (m > 0 && del > 2.0 * last) {
                    break;
                }
                last = del;
                let mut y = past.column(0).to_vec();
                axpy(self.el[0], &self.error, &mut y);
                self.f = call(system, past.t, &y)?;
                past.info.nfe += 1;
            }
            if !self.stiff || self.current {
                return Ok(None);
            }
            self.stale = true;
        }
    }

    /// The step that the other method could have made, as a part of this one, and its order, if
    /// it is time to change to it. `size` is the error of the step, and `y` the norm of the
    /// solution.
    fn other(&mut self, size: f64, y: f64) -> Option<(f64, usize)> {
        self.patience -= 1;
        if self.patience >= 0 {
            return None;
        }
        let past = &self.past;
        let (nq, h) = (past.nq, past.h.abs());
        let grows = |error: f64, order: usize| {
            let exponent = 1.0 / (order + 1) as f64;
            1.0 / (1.2 * error.powf(exponent) + 1.2e-6)
        };
        let [adams, stiff] = &self.tables;
        // The error at another order is known from the derivative after it.
        let other = |highest: usize, from: &Table, to: &Table| match nq > highest {
            true => {
                let next = norm(past.column(highest + 1), &past.weight);
                (highest, next / to.error(highest))
            }
            false => (nq, size * (from.error(nq) / to.error(nq))),
        };
        let stable = |ratio: f64, lipschitz: f64, order: usize| {
            let pdh = lipschitz * h;
            let most = match pdh * ratio > 1e-5 {
                true => STABLE[order - 1] / pdh,
                false => 2.0 * ratio,
            };
            ratio.min(most)
        };
        if self.stiff {
            let (order, error) = other(self.orders.adams, stiff, adams);
            let now = grows(size, nq);
            let new = stable(grows(error, order), self.jac_norm, order);
            // Not if rounding is all that Adams' method would see.
            let seen = new.max(0.001).powf(1.0 / (order + 1) as f64) * error > 1000.0 * EPS * y;
            return (new * RATIO >= 5.0 * now && seen).then_some((new, order));
        }
        if nq > 5 {
            return None;
        }
        if size <= 100.0 * y * EPS || self.lipschitz == 0.0 {
            // The error is unknown, but that stability matters is a sign.
            return self.restricted.then_some((2.0, nq.min(self.orders.bdf)));
        }
        let now = stable(grows(size, nq), self.lipschitz_known, nq);
        let (order, error) = other(self.orders.bdf, adams, stiff);
        let new = grows(error, order);
        (new >= RATIO * now).then_some((new, order))
    }

    /// Changes to the other method.
    fn switch(&mut self, ratio: f64, order: usize, limits: &Limits) {
        self.scale_error();
        self.patience = PATIENCE;
        self.stiff = !self.stiff;
        self.lipschitz_known = 0.0;
        self.past.nq = order;
        self.stretch(ratio.max(limits.least_ratio(self.past.h)), limits);
        self.most = 10.0;
        self.past.info.tsw = self.past.t;
        self.stale = self.stiff;
        self.load();
    }

    /// The corrections of the last step as its error.
    fn scale_error(&mut self) {
        let r = 1.0 / self.table().test[self.past.info.nqu - 1][1];
        self.error.iter_mut().for_each(|e| *e = by(*e, r));
    }

    /// The best order for the next step and by how much it can grow then. `size` is the error of
    /// this one, `failures` how often it failed.
    fn choose(&mut self, size: f64, failures: usize, up: f64) -> (usize, f64) {
        let nq = self.past.nq;
        let root = |x: f64, order: usize| x.powf(1.0 / order as f64);
        let mut up = up;
        let mut same = 1.0 / (1.2 * root(size, nq + 1) + 1.2e-6);
        let mut down = 0.0;
        if nq > 1 {
            let error = norm(self.past.column(nq), &self.past.weight) / self.test()[0];
            down = 1.0 / (1.3 * root(error, nq) + 1.3e-6);
        }
        if !self.stiff {
            let pdh = (self.past.h.abs() * self.lipschitz_known).max(1e-6);
            if nq < self.orders.adams {
                up = up.min(STABLE[nq] / pdh);
            }
            same = same.min(STABLE[nq - 1] / pdh);
            if nq > 1 {
                down = down.min(STABLE[nq - 2] / pdh);
            }
            self.lipschitz = 0.0;
        }
        if same >= up && same >= down {
            (nq, same)
        } else if same < up && up > down {
            (nq + 1, up)
        } else if failures > 0 {
            (nq - 1, down.min(1.0))
        } else {
            (nq - 1, down)
        }
    }
}

/// The largest magnitude, each times its weight; NaN if there is one.
fn norm<T: Field>(x: &[T], weight: &[f64]) -> f64 {
    let sizes = x.iter().zip(weight).map(|(x, w)| x.modulus() * w);
    sizes.fold(0.0, |a, b| if b > a || b.is_nan() { b } else { a })
}

impl<T: Field> Multistep<T> for Core<T> {
    const TOO_ACCURATE: (f64, f64) = (0.01, 200.0);
    type Options = Orders;

    fn norm(x: &[T], weight: &[f64]) -> f64 {
        norm(x, weight)
    }

    fn new(past: History<T>, options: &Orders) -> Self {
        let n = past.n;
        let tables = [Table::adams(), Table::stiff()];
        Core {
            past,
            orders: *options,
            stiff: false,
            el: tables[0].el[0],
            tables,
            newton: Newton::new(),
            jac_norm: 0.0,
            stale: false,
            current: false,
            found: 0,
            change: 0.0,
            rate: 0.7,
            most: 1e4,
            wait: 2,
            patience: PATIENCE,
            lipschitz: 0.0,
            lipschitz_known: 0.0,
            restricted: false,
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
        _: &mut System<'_>,
        f: &[T],
        goal: f64,
        limits: &Limits,
    ) -> Result<Option<f64>> {
        let t = self.past.t;
        let (distance, size) = ((goal - t).abs(), t.abs().max(goal.abs()));
        if distance < 2.0 * EPS * size {
            return Ok(None);
        }
        let mut tol = limits.rtol.iter().copied().fold(0.0, f64::max);
        if tol == 0.0 {
            let y = self.past.column(0).iter().map(|y| y.modulus());
            for (y, a) in y.zip(limits.atol.iter().cycle()) {
                if y != 0.0 {
                    tol = tol.max(a / y);
                }
            }
        }
        let tol = tol.clamp(100.0 * EPS, 0.001);
        let f = norm(f, &self.past.weight);
        let h = 1.0 / (1.0 / (tol * size * size) + tol * f * f).sqrt();
        Ok(Some(h.min(distance).copysign(goal - t)))
    }

    fn next_h(&self) -> f64 {
        self.past.h
    }

    fn shorten(&mut self, h: f64) {
        self.wanted = Some(h);
    }

    fn error(&self) -> &[T] {
        &self.error
    }

    fn step(&mut self, system: &mut System<'_>, limits: &Limits) -> Result<StepEnd> {
        self.current = false;
        if let Some(h) = self.wanted.take() {
            self.stretch(h / self.past.h, limits);
        }
        let start = self.past.t;
        let (mut stuck, mut failures) = (0, 0);
        let shortest = limits.min_step * 1.00001;
        loop {
            let y = self.predict();
            let Some((corrections, del)) = self.correct(system, y)? else {
                stuck += 1;
                self.most = 2.0;
                self.past.retract(start);
                if self.past.h.abs() <= shortest || stuck == 10 {
                    return Ok(StepEnd::NoConvergence);
                }
                self.stale = self.stiff;
                self.stretch(limits.least_ratio(self.past.h).max(0.25), limits);
                continue;
            };
            self.current = false;
            let size = match corrections {
                0 => del,
                _ => norm(&self.error, &self.past.weight),
            } / self.test()[1];

            if size > 1.0 || size.is_nan() {
                failures += 1;
                self.past.retract(start);
                self.most = 2.0;
                if self.past.h.abs() <= shortest || failures == 10 {
                    return Ok(StepEnd::ErrorTest);
                }
                if failures > 2 {
                    // The higher derivatives must be wrong: start again with the first.
                    let past = &mut self.past;
                    past.h *= limits.least_ratio(past.h).max(0.1);
                    self.f = call(system, past.t, past.column(0))?;
                    past.info.nfe += 1;
                    let h = past.h;
                    for (d, &f) in past.column_mut(1).iter_mut().zip(&self.f) {
                        *d = by(f, h);
                    }
                    self.stale = self.stiff;
                    self.wait = 5;
                    if self.past.nq != 1 {
                        self.past.nq = 1;
                        self.load();
                    }
                    continue;
                }
                let (order, mut ratio) = self.choose(size, failures, 0.0);
                if failures > 1 {
                    ratio = ratio.min(0.2);
                }
                if order != self.past.nq {
                    self.past.nq = order;
                    self.load();
                }
                self.stretch(ratio.max(limits.least_ratio(self.past.h)), limits);
                continue;
            }

            let nq = self.past.nq;
            let info = &mut self.past.info;
            info.nst += 1;
            (info.hu, info.nqu, info.stiff) = (self.past.h, nq, self.stiff);
            self.past.correct(&self.el[..=nq], &self.error);
            if let Some((ratio, order)) = self.other(size, y) {
                self.switch(ratio, order, limits);
                return Ok(StepEnd::Done);
            }

            self.wait -= 1;
            let highest = self.highest();
            if self.wait > 0 {
                if self.wait == 1 && nq < highest {
                    self.past.column_mut(highest).copy_from_slice(&self.error);
                }
                self.scale_error();
                return Ok(StepEnd::Done);
            }
            let mut up = 0.0;
            if nq < highest {
                let before = self.past.column(highest);
                let change: Vec<T> = self
                    .error
                    .iter()
                    .zip(before)
                    .map(|(&a, &b)| a - b)
                    .collect();
                let error = norm(&change, &self.past.weight) / self.test()[2];
                up = 1.0 / (1.4 * error.powf(1.0 / (nq + 2) as f64) + 1.4e-6);
            }
            let (order, ratio) = self.choose(size, 0, up);
            let pdh = (self.past.h.abs() * self.lipschitz_known).max(1e-6);
            // Stability asks for the change, however small.
            let needed = order <= nq && !self.stiff && ratio * pdh * 1.00001 >= STABLE[order - 1];
            if ratio < 1.1 && !needed {
                self.wait = 3;
                self.scale_error();
                return Ok(StepEnd::Done);
            }
            if order > nq {
                let r = self.el[nq] / order as f64;
                let next = self.error.iter().map(|&e| by(e, r)).collect::<Vec<T>>();
                self.past.column_mut(order).copy_from_slice(&next);
            }
            self.scale_error();
            if order != nq {
                self.past.nq = order;
                self.load();
            }
            self.stretch(ratio.max(limits.least_ratio(self.past.h)), limits);
            self.most = 10.0;
            return Ok(StepEnd::Done);
        }
    }
}

pub(super) fn driver<T: Field>(
    y: Vec<T>,
    t: f64,
    options: &LsodaOptions,
) -> (Driver<T, Core<T>>, Orders) {
    let orders = Orders::new(options.max_order_adams, options.max_order_bdf);
    let limits = Limits {
        rtol: options.rtol.clone(),
        atol: options.atol.clone(),
        first_step: options.first_step,
        max_step: options.max_step,
        min_step: options.min_step,
        max_steps: options.max_steps,
    };
    (Driver::new(y, t, orders.most(), limits), orders)
}

/// The initial values as a list, which has to be real.
fn initial(y0: &Array) -> Result<Vec<f64>> {
    if y0.ndim() > 1 {
        return Err(value("Initial condition y0 must be one-dimensional."));
    }
    if y0.dtype().is_complex() {
        return Err(Error::Type("`y0` must be real.".into()));
    }
    load(y0, &[y0.len()])
}

/// The solver LSODA of ODEPACK: Adams' method of orders 1 to 12, and backward differentiation of
/// orders 1 to 5 where the equations turn out to be stiff. `scipy.integrate.ode` with `lsoda`.
///
/// The equations are not kept: each call has to get the same ones.
///
/// ```
/// use sciers::Array;
/// use sciers::integrate::{Goal, Lsoda, LsodaOptions, OdeStatus, System};
///
/// // A stiff equation: y goes to cos(t) quickly.
/// let mut f = |t: f64, y: &Array| {
///     let y = y.to_vec::<f64>().unwrap()[0];
///     Array::from_vec(vec![-1e4 * (y - t.cos()) - t.sin()], &[1])
/// };
/// let y0 = Array::from_vec(vec![0.0], &[1])?;
/// let mut solver = Lsoda::new(&y0, 0.0, LsodaOptions::default())?;
/// let mut system = System { fun: &mut f, jac: Default::default(), vectorized: false };
/// assert_eq!(solver.integrate(&mut system, Goal::at(1.0))?, OdeStatus::Success);
/// assert!((solver.y().to_vec::<f64>().unwrap()[0] - 1f64.cos()).abs() < 1e-6);
/// assert!(solver.info().stiff);
/// # Ok::<(), sciers::Error>(())
/// ```
pub struct Lsoda {
    driver: Driver<f64, Core<f64>>,
    orders: Orders,
}

impl Lsoda {
    /// At `y(t0) = y0`.
    pub fn new(y0: &Array, t0: f64, options: LsodaOptions) -> Result<Self> {
        let (driver, orders) = driver(initial(y0)?, t0, &options);
        Ok(Lsoda { driver, orders })
    }

    /// Goes on to a goal. After an error, and if the first call fails, the next one starts anew
    /// from where the solver is.
    pub fn integrate(&mut self, system: &mut System<'_>, goal: Goal) -> Result<OdeStatus> {
        self.driver.integrate(system, goal, &self.orders)
    }

    /// Where the solver is.
    pub fn t(&self) -> f64 {
        self.driver.t
    }

    /// The solution there.
    pub fn y(&self) -> Array {
        let y = &self.driver.y;
        store(y.clone(), &[y.len()]).expect("one axis of this length")
    }

    /// How it got there.
    pub fn info(&self) -> StepInfo {
        self.driver.info
    }
}

/// The result of [`odeint`].
#[derive(Clone, Debug)]
pub struct OdeintResult {
    /// The solution at each time, in rows; NaN where the solver did not get to.
    pub y: Array,
    /// What the solver had done when it got to each time after the first.
    pub info: Vec<StepInfo>,
    /// How it ended; nothing if there was nothing to do.
    pub status: Option<OdeStatus>,
}

/// `scipy.integrate.odeint`: the solution of `y' = f(t, y)` at the times `ts`, which grow or
/// fall, from `y0` at the first one, by [`Lsoda`]. Steps do not go past the times `critical`,
/// which are in the same order.
pub fn odeint(
    system: &mut System<'_>,
    y0: &Array,
    ts: &[f64],
    critical: &[f64],
    options: LsodaOptions,
) -> Result<OdeintResult> {
    let y = initial(y0)?;
    let n = y.len();
    let up = ts.windows(2).all(|w| w[1] >= w[0]);
    if !up && !ts.windows(2).all(|w| w[1] <= w[0]) {
        return Err(value(
            "The values in t must be monotonically increasing or monotonically decreasing; \
             repeated values are allowed.",
        ));
    }
    let size = ts
        .len()
        .checked_mul(n)
        .ok_or_else(|| Error::Memory("too many times".into()))?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(size)
        .map_err(|_| Error::Memory("too many times".into()))?;
    let (mut info, mut status) = (Vec::new(), None);
    let Some(&start) = ts.first() else {
        let y = store::<f64>(rows, &[0, n])?;
        return Ok(OdeintResult { y, info, status });
    };
    rows.extend_from_slice(&y);
    let (mut driver, orders) = driver(y, start, &options);
    let mut critical = critical.iter().copied().peekable();
    for &t in &ts[1..] {
        if t != start || driver.method.is_some() {
            while critical
                .next_if(|&c| if up { t > c } else { t < c })
                .is_some()
            {}
            let goal = Goal {
                t,
                stop: Stop::At,
                critical: critical.peek().copied(),
            };
            status = Some(driver.integrate(system, goal, &orders)?);
        }
        rows.extend_from_slice(&driver.y);
        info.push(driver.info);
        if status.is_some_and(|s| s != OdeStatus::Success) {
            break;
        }
    }
    rows.resize(size, f64::NAN);
    info.resize(ts.len() - 1, StepInfo::default());
    Ok(OdeintResult {
        y: store(rows, &[ts.len(), n])?,
        info,
        status,
    })
}
