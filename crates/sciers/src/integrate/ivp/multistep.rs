//! What the solvers of ODEPACK's kind, `Lsoda` and `Vode`, share: the history of the solution in
//! Nordsieck's form, the matrix of the corrector, and where to stop.

use faer::MatMut;
use numers::{Array, Result};

use super::solver::{Jacobian, System, call};
use crate::field::{Field, load, store, view};
use crate::integrate::{by, value};
use crate::linalg::factor::{BandLu, Lu, Trans};
use crate::par;

const EPS: f64 = f64::EPSILON;

/// Where [`Lsoda::integrate`](super::Lsoda::integrate) and
/// [`Vode::integrate`](super::Vode::integrate) go.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Goal {
    /// The end; the first one after the start also says in which direction to go.
    pub t: f64,
    /// Where to stop.
    pub stop: Stop,
    /// Steps do not go past this `t`, where the equations may be singular.
    pub critical: Option<f64>,
}

impl Goal {
    /// The solution at `t`.
    pub fn at(t: f64) -> Goal {
        Goal {
            t,
            stop: Stop::At,
            critical: None,
        }
    }
}

/// See [`Goal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// At the goal: the solution inside of the step that goes past it.
    At,
    /// At the end of the step that reaches the goal.
    Past,
    /// After one step.
    Step,
}

/// How an integration ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdeStatus {
    /// Where it should.
    Success,
    /// A function that looks at every step ended it.
    Interrupted,
    /// More steps are needed than allowed.
    TooManySteps,
    /// The tolerances are too small for the precision of the numbers.
    TooMuchAccuracy,
    /// The options make no sense, or the goal is not ahead.
    IllegalInput,
    /// The error was too large again and again, or a step that is long enough is too short to
    /// change `t`.
    ErrorTest,
    /// The corrector did not converge again and again.
    NoConvergence,
    /// An element of `y` is 0 and so is its `atol`.
    ZeroWeight,
    /// The equations are probably stiff, and the method is not for those.
    Stiff,
}

/// How much was done and how; the names are ODEPACK's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepInfo {
    /// The length of the last step.
    pub hu: f64,
    /// Where the solver is, which can be past the goal.
    pub tcur: f64,
    /// If too much accuracy was asked for, the factor by which the tolerances have to grow.
    pub tolsf: f64,
    /// Where the method was changed last.
    pub tsw: f64,
    /// The steps.
    pub nst: usize,
    /// Calls of the function, also for differences.
    pub nfe: usize,
    /// Jacobians.
    pub nje: usize,
    /// The order of the last step.
    pub nqu: usize,
    /// The element of `y` with the largest error, if the integration failed because of it.
    pub imxer: Option<usize>,
    /// Whether the last step was one of backward differentiation, not of Adams' method.
    pub stiff: bool,
}

/// The solution at `t` with its derivatives, scaled by the powers of `h` over the factorials.
pub(super) struct History<T> {
    pub n: usize,
    /// One column of `n` numbers for each derivative.
    pub yh: Vec<T>,
    pub t: f64,
    pub h: f64,
    /// The order.
    pub nq: usize,
    /// One over the allowed error of each element.
    pub weight: Vec<f64>,
    pub info: StepInfo,
}

impl<T: Field> History<T> {
    pub fn new(y: &[T], t: f64, max_order: usize) -> Self {
        let mut yh = y.to_vec();
        yh.resize(y.len() * (max_order + 1), T::zero());
        History {
            n: y.len(),
            yh,
            t,
            h: 1.0,
            nq: 1,
            weight: Vec::new(),
            info: StepInfo {
                tcur: t,
                tsw: t,
                ..StepInfo::default()
            },
        }
    }

    pub fn column(&self, j: usize) -> &[T] {
        &self.yh[j * self.n..(j + 1) * self.n]
    }

    pub fn column_mut(&mut self, j: usize) -> &mut [T] {
        &mut self.yh[j * self.n..(j + 1) * self.n]
    }

    /// Moves the solution on by `h`.
    pub fn predict(&mut self) {
        self.t += self.h;
        self.pascal(|x, y| x + y);
    }

    /// Undoes [`History::predict`].
    pub fn retract(&mut self, t: f64) {
        self.t = t;
        self.pascal(|x, y| x - y);
    }

    fn pascal(&mut self, op: impl Fn(T, T) -> T) {
        let n = self.n;
        for first in (0..self.nq).rev() {
            for j in first..self.nq {
                let (low, high) = self.yh.split_at_mut((j + 1) * n);
                for (x, &y) in low[j * n..].iter_mut().zip(&high[..n]) {
                    *x = op(*x, y);
                }
            }
        }
    }

    /// For steps that are `r` times as long.
    pub fn rescale(&mut self, r: f64) {
        let mut p = 1.0;
        for j in 1..=self.nq {
            p *= r;
            self.column_mut(j).iter_mut().for_each(|x| *x = by(*x, p));
        }
        self.h *= r;
    }

    /// Adds `a[j]` times `correction` to each column.
    pub fn correct(&mut self, a: &[f64], correction: &[T]) {
        for (j, &a) in a.iter().enumerate() {
            axpy(a, correction, self.column_mut(j));
        }
    }

    /// The solution at `t`, unless that is outside of the last step.
    pub fn at(&self, t: f64) -> Option<Vec<T>> {
        let hu = self.info.hu;
        let fuzz = 100.0 * EPS * (self.t.abs() + hu.abs()).copysign(hu);
        if (t - (self.t - hu - fuzz)) * (t - (self.t + fuzz)) > 0.0 {
            return None;
        }
        let s = (t - self.t) / self.h;
        let mut y = self.column(self.nq).to_vec();
        for j in (0..self.nq).rev() {
            for (y, &c) in y.iter_mut().zip(self.column(j)) {
                *y = c + by(*y, s);
            }
        }
        Some(y)
    }

    /// Sets the weights. There are none if an allowed error is 0.
    pub fn weigh(&mut self, rtol: &[f64], atol: &[f64]) -> bool {
        let tolerances = rtol.iter().cycle().zip(atol.iter().cycle());
        let y = &self.yh[..self.n];
        let allowed = y
            .iter()
            .zip(tolerances)
            .map(|(y, (r, a))| r * y.modulus() + a);
        self.weight = allowed.collect();
        if self.weight.iter().any(|&w| w <= 0.0) {
            return false;
        }
        self.weight.iter_mut().for_each(|w| *w = 1.0 / *w);
        true
    }

    /// The element with the largest error.
    fn worst(&self, error: &[T]) -> Option<usize> {
        let sizes = error.iter().zip(&self.weight).map(|(e, w)| e.modulus() * w);
        let mut worst = (None, 0.0);
        for (i, size) in sizes.enumerate() {
            if size > worst.1 {
                worst = (Some(i), size);
            }
        }
        worst.0
    }
}

/// `y += a * x`
pub(super) fn axpy<T: Field>(a: f64, x: &[T], y: &mut [T]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y += by(x, a);
    }
}

/// How a step ended.
pub(super) enum StepEnd {
    Done,
    ErrorTest,
    NoConvergence,
}

/// The options that both solvers have.
pub(super) struct Limits {
    /// One number each, or one for each element.
    pub rtol: Vec<f64>,
    pub atol: Vec<f64>,
    /// 0 if it is to be chosen. The sign does not count.
    pub first_step: f64,
    pub max_step: f64,
    pub min_step: f64,
    /// For one call.
    pub max_steps: usize,
}

impl Limits {
    fn legal(&self, n: usize) -> bool {
        let fits = |tol: &[f64]| {
            (tol.len() == 1 || tol.len() == n) && !tol.iter().any(|&x| x < 0.0 || x.is_nan())
        };
        n > 0
            && fits(&self.rtol)
            && fits(&self.atol)
            && self.max_step > 0.0
            && self.min_step >= 0.0
            && self.first_step.is_finite()
    }

    /// One over the longest step.
    pub fn hmxi(&self) -> f64 {
        1.0 / self.max_step
    }

    /// The least ratio of the next step to `h`.
    pub fn least_ratio(&self, h: f64) -> f64 {
        self.min_step / h.abs()
    }
}

/// A method of ODEPACK's kind, as [`Driver`] sees it.
pub(super) trait Multistep<T: Field> {
    /// The sizes of `y`, in units of what rounding changes, that are too much accuracy, and what
    /// to multiply them with for tolerances that are not.
    const TOO_ACCURATE: (f64, f64);
    fn norm(x: &[T], weight: &[f64]) -> f64;
    /// At the start of the integration, the function there not known.
    fn new(past: History<T>, options: &Self::Options) -> Self;
    type Options;
    fn past(&self) -> &History<T>;
    fn past_mut(&mut self) -> &mut History<T>;
    /// The length of the first step, for a function that has the value `f`. There is none if the
    /// goal is too near.
    fn first_step(
        &mut self,
        system: &mut System<'_>,
        f: &[T],
        goal: f64,
        limits: &Limits,
    ) -> Result<Option<f64>>;
    fn step(&mut self, system: &mut System<'_>, limits: &Limits) -> Result<StepEnd>;
    /// The step that the next one will be.
    fn next_h(&self) -> f64;
    /// The next step is to have this length, which is less.
    fn shorten(&mut self, h: f64);
    /// The errors of the last step.
    fn error(&self) -> &[T];
}

/// Goes from goal to goal with a method.
pub(super) struct Driver<T, M> {
    pub limits: Limits,
    /// Where the last call ended.
    pub t: f64,
    pub y: Vec<T>,
    max_order: usize,
    /// Nothing before the first step, and after a call that failed.
    pub method: Option<M>,
    pub info: StepInfo,
}

impl<T: Field, M: Multistep<T>> Driver<T, M> {
    pub fn new(y: Vec<T>, t: f64, max_order: usize, limits: Limits) -> Self {
        Driver {
            limits,
            t,
            y,
            max_order,
            method: None,
            info: StepInfo {
                tcur: t,
                tsw: t,
                ..StepInfo::default()
            },
        }
    }

    pub fn integrate(
        &mut self,
        system: &mut System<'_>,
        goal: Goal,
        options: &M::Options,
    ) -> Result<OdeStatus> {
        let fresh = self.method.is_none();
        if fresh && goal.t == self.t {
            return Ok(OdeStatus::Success);
        }
        let ended = self.go(system, goal, options);
        if let Some(method) = &self.method {
            self.info = method.past().info;
        }
        // A state in the middle of a step, or of an integration that never went on, is of no use.
        if ended.is_err() || (fresh && ended != Ok(OdeStatus::Success)) {
            self.method = None;
        }
        ended
    }

    /// Ends the call at the end of the last step.
    fn here(&mut self) {
        if let Some(method) = &self.method {
            self.t = method.past().t;
            self.y = method.past().column(0).to_vec();
        }
    }

    fn go(
        &mut self,
        system: &mut System<'_>,
        goal: Goal,
        options: &M::Options,
    ) -> Result<OdeStatus> {
        let mut critical = goal.critical;
        let mut weighed = false;
        if self.method.is_none() {
            let n = self.y.len();
            let wide = band(&system.jac).is_some_and(|(lower, upper)| lower >= n || upper >= n);
            if !self.limits.legal(n) || goal.t.is_nan() || wide {
                return Ok(OdeStatus::IllegalInput);
            }
            if let Some(c) = critical
                && (c - goal.t) * (goal.t - self.t) < 0.0
            {
                return Ok(OdeStatus::IllegalInput);
            }
            let mut past = History::new(&self.y, self.t, self.max_order);
            let f = call(system, self.t, &self.y)?;
            past.info.nfe = 1;
            if !past.weigh(&self.limits.rtol, &self.limits.atol) {
                return Ok(OdeStatus::IllegalInput);
            }
            weighed = true;
            let mut method = M::new(past, options);
            let mut h = self.limits.first_step.abs().copysign(goal.t - self.t);
            if h != 0.0 {
                if let Some(c) = critical
                    && (self.t + h - c) * h > 0.0
                {
                    h = c - self.t;
                }
            } else {
                match method.first_step(system, &f, goal.t, &self.limits)? {
                    Some(first) => h = first,
                    None => return Ok(OdeStatus::IllegalInput),
                }
            }
            h /= (h.abs() * self.limits.hmxi()).max(1.0);
            let past = method.past_mut();
            past.h = h;
            for (d, &f) in past.column_mut(1).iter_mut().zip(&f) {
                *d = by(f, h);
            }
            self.method = Some(method);
        } else if let Some(status) = self.before(goal, &mut critical) {
            return Ok(status);
        }

        let method = self.method.as_mut().expect("it was started");
        let start = method.past().info.nst;
        loop {
            let past = method.past_mut();
            if past.info.nst - start >= self.limits.max_steps {
                self.here();
                return Ok(OdeStatus::TooManySteps);
            }
            if !weighed && !past.weigh(&self.limits.rtol, &self.limits.atol) {
                self.here();
                return Ok(OdeStatus::ZeroWeight);
            }
            weighed = false;
            let size = EPS * M::norm(past.column(0), &past.weight);
            if size > M::TOO_ACCURATE.0 {
                past.info.tolsf = size * M::TOO_ACCURATE.1;
                let none = past.info.nst == 0;
                self.here();
                return Ok(match none {
                    true => OdeStatus::IllegalInput,
                    false => OdeStatus::TooMuchAccuracy,
                });
            }
            let failure = match method.step(system, &self.limits)? {
                StepEnd::Done => None,
                StepEnd::ErrorTest => Some(OdeStatus::ErrorTest),
                StepEnd::NoConvergence => Some(OdeStatus::NoConvergence),
            };
            let worst = method.past().worst(method.error());
            let past = method.past_mut();
            past.info.tcur = past.t;
            if let Some(failure) = failure {
                past.info.imxer = worst;
                self.here();
                return Ok(failure);
            }
            let reached = (past.t - goal.t) * past.h >= 0.0;
            match goal.stop {
                Stop::At if reached => {
                    let Some(y) = past.at(goal.t) else {
                        return Ok(OdeStatus::IllegalInput);
                    };
                    (self.t, self.y) = (goal.t, y);
                    return Ok(OdeStatus::Success);
                }
                Stop::Past if reached => {
                    self.here();
                    return Ok(OdeStatus::Success);
                }
                _ => {}
            }
            let hit = critical.filter(|&c| near(past, c));
            if hit.is_some() || goal.stop == Stop::Step {
                self.here();
                self.t = hit.unwrap_or(self.t);
                return Ok(OdeStatus::Success);
            }
            if let Some(c) = critical {
                not_past(method, c);
            }
        }
    }

    /// Whether a call after the first ends before a step.
    fn before(&mut self, goal: Goal, critical: &mut Option<f64>) -> Option<OdeStatus> {
        let method = self.method.as_mut().expect("not the first call");
        let past = method.past();
        let after = |t: f64| (past.t - t) * past.h;
        if goal.t.is_nan() {
            return Some(OdeStatus::IllegalInput);
        }
        if let Some(c) = *critical
            && (after(c) > 0.0 || (goal.stop != Stop::Step && (c - goal.t) * past.h < 0.0))
        {
            return Some(OdeStatus::IllegalInput);
        }
        match goal.stop {
            Stop::At if after(goal.t) >= 0.0 => {
                let Some(y) = past.at(goal.t) else {
                    return Some(OdeStatus::IllegalInput);
                };
                (self.t, self.y) = (goal.t, y);
                return Some(OdeStatus::Success);
            }
            Stop::Past if after(goal.t) >= 0.0 => {
                let last = past.t - past.info.hu * (1.0 + 100.0 * EPS);
                if (last - goal.t) * past.h > 0.0 {
                    return Some(OdeStatus::IllegalInput);
                }
                self.here();
                return Some(OdeStatus::Success);
            }
            _ => {}
        }
        if let Some(c) = *critical {
            if near(past, c) {
                self.here();
                self.t = c;
                return Some(OdeStatus::Success);
            }
            not_past(method, c);
        }
        None
    }
}

/// Whether the solution is at `t`, but for rounding.
fn near<T>(past: &History<T>, t: f64) -> bool {
    (past.t - t).abs() <= 100.0 * EPS * (past.t.abs() + past.h.abs())
}

/// Shortens the next step if it would go past `critical`.
fn not_past<T: Field, M: Multistep<T>>(method: &mut M, critical: f64) {
    let past = method.past();
    let next = past.t + method.next_h() * (1.0 + 4.0 * EPS);
    if (next - critical) * past.h > 0.0 {
        let h = (critical - past.t) * (1.0 - 4.0 * EPS);
        method.shorten(h);
    }
}

/// The factors of `1 - h J`.
enum Factors<T> {
    Dense(Lu<T>),
    Band(BandLu<T>),
    /// One over the diagonal, and the `h` in it.
    Diagonal(Vec<T>, f64),
}

/// The Jacobian `J` and the factors of `1 - h J`, for the corrector.
pub(super) struct Newton<T> {
    /// By columns: all of each, or if there is a band, its elements.
    pub j: Vec<T>,
    band: Option<(usize, usize)>,
    factors: Option<Factors<T>>,
}

/// The diagonals below and above the main one.
fn band(jac: &Jacobian<'_>) -> Option<(usize, usize)> {
    match jac {
        Jacobian::BandFunction(_, band) | Jacobian::BandDifferences(band) => Some(*band),
        _ => None,
    }
}

impl<T: Field> Newton<T> {
    pub fn new() -> Self {
        Newton {
            j: Vec::new(),
            band: None,
            factors: None,
        }
    }

    /// The rows of column `j` that are held.
    fn rows(&self, n: usize, j: usize) -> std::ops::Range<usize> {
        match self.band {
            Some((lower, upper)) => j.saturating_sub(upper)..n.min(j + lower + 1),
            None => 0..n,
        }
    }

    /// Where the element is held.
    fn at(&self, n: usize, i: usize, j: usize) -> usize {
        match self.band {
            Some((lower, upper)) => j * (lower + upper + 1) + (i + upper - j),
            None => j * n + i,
        }
    }

    /// Finds the Jacobian at `y`, where the function is `f`, whose norm is `size`.
    #[allow(clippy::too_many_arguments)]
    pub fn find(
        &mut self,
        system: &mut System<'_>,
        info: &mut StepInfo,
        t: f64,
        y: &[T],
        f: &[T],
        size: f64,
        weight: &[f64],
        h: f64,
    ) -> Result<()> {
        let n = y.len();
        info.nje += 1;
        self.band = band(&system.jac);
        let height = self.band.map_or(n, |(lower, upper)| lower + upper + 1);
        let given = match &mut system.jac {
            Jacobian::Constant(j) => Some((*j).clone()),
            Jacobian::Function(jac) | Jacobian::BandFunction(jac, _) => {
                Some(jac(t, &store(y.to_vec(), &[n])?)?)
            }
            Jacobian::Differences | Jacobian::BandDifferences(_) => None,
            _ => {
                return Err(numers::Error::NotImplemented(
                    "this method takes no sparse Jacobian".into(),
                ));
            }
        };
        self.j.clear();
        self.j.resize(height * n, T::zero());
        if let Some(j) = given {
            return self.given(&j, height, n);
        }

        let r0 = 1000.0 * h.abs() * EPS * n as f64 * size;
        let r0 = if r0 == 0.0 { 1.0 } else { r0 };
        let step = |j: usize| (EPS.sqrt() * y[j].modulus()).max(r0 / weight[j]);
        // Columns that are this far apart have no row in common.
        let apart = height.min(n);
        let mut moved = y.to_vec();
        for first in 0..apart {
            for j in (first..n).step_by(height) {
                moved[j] += T::parts(step(j), 0.0);
            }
            let new = call(system, t, &moved)?;
            for j in (first..n).step_by(height) {
                moved[j] = y[j];
                let over = 1.0 / step(j);
                for i in self.rows(n, j) {
                    let at = self.at(n, i, j);
                    self.j[at] = by(new[i] - f[i], over);
                }
            }
        }
        info.nfe += apart;
        Ok(())
    }

    /// Takes the matrix that a function gave: `height` by `n`, also with fewer axes if that is
    /// clear.
    fn given(&mut self, j: &Array, height: usize, n: usize) -> Result<()> {
        let fits = match j.shape() {
            [] => height == 1 && n == 1,
            [m] => height == 1 && *m == n,
            shape => shape == [height, n],
        };
        if !fits {
            return Err(value(format!(
                "`jac` is expected to have shape ({height}, {n}), but actually has {:?}.",
                j.shape()
            )));
        }
        let rows = load::<T>(j, j.shape())?;
        let rows = view(&rows, height, n);
        for (k, x) in self.j.iter_mut().enumerate() {
            *x = rows[(k % height, k / height)];
        }
        Ok(())
    }

    /// The norm of the Jacobian that goes with the largest weighted element of a vector.
    pub fn norm(&self, weight: &[f64]) -> f64 {
        let n = weight.len();
        let mut sums = vec![0.0; n];
        for j in 0..n {
            for i in self.rows(n, j) {
                sums[i] += self.j[self.at(n, i, j)].modulus() / weight[j];
            }
        }
        let sums = sums.iter().zip(weight).map(|(s, w)| s * w);
        sums.fold(0.0, f64::max)
    }

    /// Factorizes `1 - h J`, and tells whether it is not singular.
    pub fn factorize(&mut self, n: usize, h: f64) -> bool {
        let element = |i: usize, j: usize| {
            let x = by(self.j[self.at(n, i, j)], -h);
            if i == j { x + T::one() } else { x }
        };
        self.factors = match self.band {
            Some((lower, upper)) => BandLu::new(n, lower, upper, element)
                .ok()
                .map(Factors::Band),
            None => {
                let m = faer::Mat::from_fn(n, n, element);
                let lu = par::with(n, |par| Lu::new(m.as_ref(), par));
                lu.zero_pivot().is_none().then_some(Factors::Dense(lu))
            }
        };
        self.factors.is_some()
    }

    /// The matrix has only a diagonal: one over the elements of it, for a Jacobian times `h`.
    pub fn diagonal(&mut self, over: Vec<T>, h: f64) {
        self.factors = Some(Factors::Diagonal(over, h));
    }

    /// Solves with the factors, those of a diagonal matrix changed to the new `h`. That one can
    /// be singular, and then nothing is solved.
    pub fn solve(&mut self, h: f64, x: &mut [T]) -> bool {
        let n = x.len();
        match self.factors.as_mut().expect("the matrix was factorized") {
            Factors::Dense(lu) => lu.solve(
                Trans::No,
                MatMut::from_column_major_slice_mut(x, n, 1),
                faer::Par::Seq,
            ),
            Factors::Band(lu) => {
                lu.solve(Trans::No, MatMut::from_column_major_slice_mut(x, n, 1));
            }
            Factors::Diagonal(over, old) => {
                if h != *old {
                    let r = h / *old;
                    for d in over.iter_mut() {
                        let new = T::one() - by(T::one() - T::one().over(*d), r);
                        if new == T::zero() {
                            return false;
                        }
                        *d = T::one().over(new);
                    }
                    *old = h;
                }
                for (x, &d) in x.iter_mut().zip(over.iter()) {
                    *x = *x * d;
                }
            }
        }
        true
    }
}
