//! Dual annealing (Xiang, Gong and coworkers): generalized simulated annealing with local minimizations, step for
//! step as SciPy's `dual_annealing`: with the generator seeded alike it draws the same numbers.
//!
//! Unlike SciPy, the best point is never one where the objective is NaN or `+inf`, and settings that would loop for
//! ever (`maxiter` of zero, a temperature that is not positive) end or are refused.

use std::f64::consts::PI;

use numers::Result;

use crate::optimize::draws::Draws;
use crate::optimize::vector::{array, elements, value};
use crate::optimize::{Bounds, Derivative, LimitedMemory, lbfgsb};
use crate::special::gammaln;

/// Settings of [`dual_annealing`]; the defaults are SciPy's.
#[derive(Clone, Debug)]
pub struct AnnealingOptions {
    /// The most iterations of the annealing.
    pub maxiter: usize,
    /// The temperature to start from.
    pub initial_temp: f64,
    /// Start again when the temperature falls below this part of `initial_temp`; in `(0, 1)`.
    pub restart_temp_ratio: f64,
    /// The shape of the visiting distribution, in `(1, 3]`: larger values jump further.
    pub visit: f64,
    /// The acceptance parameter: lower values accept fewer worse points.
    pub accept: f64,
    /// Stop after this many calls of the objective; a local minimization that runs is finished first.
    pub maxfun: usize,
    /// Anneal only.
    pub no_local_search: bool,
    /// A point to start from instead of a random one.
    pub x0: Option<Vec<f64>>,
}

impl Default for AnnealingOptions {
    fn default() -> Self {
        AnnealingOptions {
            maxiter: 1000,
            initial_temp: 5230.0,
            restart_temp_ratio: 2e-5,
            visit: 2.62,
            accept: -5.0,
            maxfun: 10_000_000,
            no_local_search: false,
            x0: None,
        }
    }
}

/// What a local minimization found, and what it took.
#[derive(Clone, Debug)]
pub struct LocalMinimum {
    /// The point.
    pub x: Vec<f64>,
    /// The objective there.
    pub fun: f64,
    /// Calls of the objective.
    pub nfev: usize,
    /// Calls of the gradient.
    pub njev: usize,
    /// Calls of the Hessian.
    pub nhev: usize,
}

/// The problem of [`dual_annealing`]. A closure `|x| -> value` is one.
pub trait Annealing {
    /// The objective.
    fn energy(&mut self, x: &[f64]) -> Result<f64>;

    /// A local minimum near `x`. It is taken only if it is finite, within `bounds` and better. By default
    /// [`lbfgsb`] with a gradient by finite differences.
    fn minimize(&mut self, x: &[f64], bounds: &Bounds) -> Result<LocalMinimum> {
        let options = LimitedMemory {
            maxiter: (x.len() * 6).clamp(100, 1000),
            bounds: Some(bounds.clone()),
            ..LimitedMemory::default()
        };
        let mut f = |x: &numers::Array| self.energy(&elements(x)?);
        let m = lbfgsb(&mut f, &array(x), Derivative::default(), options, None)?;
        Ok(LocalMinimum {
            x: elements(&m.x)?,
            fun: m.fun,
            nfev: m.nfev,
            njev: m.njev,
            nhev: 0,
        })
    }

    /// Called for each new best point; `context` is 0 from the annealing, 1 from a local search, 2 from the search
    /// that follows a long run without improvement. `true` stops.
    fn found(&mut self, x: &[f64], fun: f64, context: u8) -> Result<bool> {
        let _ = (x, fun, context);
        Ok(false)
    }
}

impl<F: FnMut(&[f64]) -> Result<f64>> Annealing for F {
    fn energy(&mut self, x: &[f64]) -> Result<f64> {
        self(x)
    }
}

/// Why [`dual_annealing`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnnealingStop {
    /// After `maxiter` iterations.
    MaxIterations,
    /// [`Annealing::found`] asked to stop.
    Callback,
    /// `maxfun` calls, during the annealing.
    MaxCallsAnnealing,
    /// `maxfun` calls, during a local search.
    MaxCallsLocal,
    /// `maxfun` calls, during the search after a long run without improvement.
    MaxCallsDual,
}

/// The result of [`dual_annealing`].
#[derive(Clone, Debug)]
pub struct Annealed {
    /// The best point.
    pub x: Vec<f64>,
    /// The objective there.
    pub fun: f64,
    /// Iterations done.
    pub nit: usize,
    /// Calls of the objective.
    pub nfev: usize,
    /// Calls of the gradient.
    pub njev: usize,
    /// Calls of the Hessian.
    pub nhev: usize,
    /// Why it ended.
    pub stop: AnnealingStop,
}

const TAIL_LIMIT: f64 = 1e8;
const MIN_VISIT_BOUND: f64 = 1e-10;

/// The distorted Cauchy-Lorentz distribution of the jumps.
struct Visiting {
    visit: f64,
    factor4: f64,
    factor6: f64,
}

impl Visiting {
    fn new(visit: f64) -> Self {
        let factor2 = ((4.0 - visit) * (visit - 1.0).ln()).exp();
        let factor3 = ((2.0 - visit) * 2f64.ln() / (visit - 1.0)).exp();
        let factor4 = PI.sqrt() * factor2 / (factor3 * (3.0 - visit));
        let factor5 = 1.0 / (visit - 1.0) - 0.5;
        let factor6 =
            PI * (1.0 - factor5) / (PI * (1.0 - factor5)).sin() / gammaln(2.0 - factor5).exp();
        Visiting {
            visit,
            factor4,
            factor6,
        }
    }

    fn jumps(&self, temperature: f64, n: usize, draws: &mut dyn Draws) -> Result<Vec<f64>> {
        let q = self.visit;
        let normal = draws.normal(2 * n)?;
        let factor4 = self.factor4 * (temperature.ln() / (q - 1.0)).exp();
        let scale = (-(q - 1.0) * (self.factor6 / factor4).ln() / (3.0 - q)).exp();
        Ok(normal
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[x, y]| x * scale / ((q - 1.0) * y.abs().ln() / (3.0 - q)).exp())
            .collect())
    }
}

struct Search<'a> {
    problem: &'a mut dyn Annealing,
    draws: &'a mut dyn Draws,
    bounds: &'a Bounds,
    options: &'a AnnealingOptions,
    visiting: Visiting,
    current: Vec<f64>,
    current_energy: f64,
    best: Option<Vec<f64>>,
    best_energy: f64,
    /// The point of the chain of the search after a long run without improvement.
    xmin: Vec<f64>,
    emin: f64,
    improved: bool,
    not_improved: usize,
    not_improved_max: usize,
    temperature_step: f64,
    nfev: usize,
    njev: usize,
    nhev: usize,
}

impl Search<'_> {
    fn energy(&mut self, x: &[f64]) -> Result<f64> {
        self.nfev += 1;
        self.problem.energy(x)
    }

    fn uniform_point(&mut self) -> Result<Vec<f64>> {
        let u = self.draws.uniform(self.bounds.lower.len())?;
        Ok(u.iter()
            .zip(&self.bounds.lower)
            .zip(&self.bounds.upper)
            .map(|((u, l), h)| l + (h - l) * u)
            .collect())
    }

    /// A random place with a finite value, or the one given.
    fn reset(&mut self, x0: Option<&[f64]>) -> Result<()> {
        self.current = match x0 {
            Some(x0) => x0.to_vec(),
            None => self.uniform_point()?,
        };
        for attempt in 0.. {
            let x = self.current.clone();
            self.current_energy = self.energy(&x)?;
            if self.current_energy.is_finite() {
                if self.best.is_none() {
                    (self.best, self.best_energy) = (Some(x), self.current_energy);
                }
                break;
            }
            if attempt >= 1000 {
                return Err(value(
                    "Stopping algorithm because function create NaN or (+/-) infinity values even with trying new \
                     random parameters",
                ));
            }
            self.current = self.uniform_point()?;
        }
        Ok(())
    }

    fn visit(&mut self, step: usize, temperature: f64) -> Result<Vec<f64>> {
        let n = self.current.len();
        let wrap = |v: f64, i: usize| {
            let (low, range) = (
                self.bounds.lower[i],
                self.bounds.upper[i] - self.bounds.lower[i],
            );
            ((v - low) % range + range) % range + low
        };
        if step < n {
            let mut jumps = self.visiting.jumps(temperature, n, self.draws)?;
            let tails = self.draws.uniform(2)?;
            for v in &mut jumps {
                if *v > TAIL_LIMIT {
                    *v = TAIL_LIMIT * tails[0];
                } else if *v < -TAIL_LIMIT {
                    *v = -TAIL_LIMIT * tails[1];
                }
            }
            let mut x: Vec<f64> = (0..n)
                .map(|i| wrap(jumps[i] + self.current[i], i))
                .collect();
            for (v, &low) in x.iter_mut().zip(&self.bounds.lower) {
                if (*v - low).abs() < MIN_VISIT_BOUND {
                    *v += 1e-10;
                }
            }
            Ok(x)
        } else {
            let mut jump = self.visiting.jumps(temperature, 1, self.draws)?[0];
            if jump > TAIL_LIMIT {
                jump = TAIL_LIMIT * self.draws.uniform(1)?[0];
            } else if jump < -TAIL_LIMIT {
                jump = -TAIL_LIMIT * self.draws.uniform(1)?[0];
            }
            let i = step - n;
            let mut x = self.current.clone();
            x[i] = {
                let low = self.bounds.lower[i];
                let range = self.bounds.upper[i] - low;
                ((jump + x[i] - low) % range + range) % range + low
            };
            if (x[i] - self.bounds.lower[i]).abs() < MIN_VISIT_BOUND {
                x[i] += MIN_VISIT_BOUND;
            }
            Ok(x)
        }
    }

    /// Takes `x` as the best point; `true` if the caller asks to stop.
    fn new_best(&mut self, x: &[f64], energy: f64, context: u8) -> Result<bool> {
        (self.best, self.best_energy) = (Some(x.to_vec()), energy);
        self.problem.found(x, energy, context)
    }

    fn move_to(&mut self, x: Vec<f64>, energy: f64) {
        (self.current, self.current_energy) = (x, energy);
    }

    /// One Markov chain.
    fn chain(&mut self, step: usize, temperature: f64) -> Result<Option<AnnealingStop>> {
        self.temperature_step = temperature / (step + 1) as f64;
        self.not_improved += 1;
        for j in 0..2 * self.current.len() {
            if j == 0 {
                self.improved = step == 0;
            }
            let x = self.visit(j, temperature)?;
            let e = self.energy(&x)?;
            if e < self.current_energy {
                let better = e < self.best_energy;
                if better && self.new_best(&x, e, 0)? {
                    self.move_to(x, e);
                    return Ok(Some(AnnealingStop::Callback));
                }
                if better {
                    (self.improved, self.not_improved) = (true, 0);
                }
                self.move_to(x, e);
            } else {
                let r = self.draws.uniform(1)?[0];
                let q = 1.0 - self.options.accept;
                let base = 1.0 - q * (e - self.current_energy) / self.temperature_step;
                let p = if base <= 0.0 {
                    0.0
                } else {
                    (base.ln() / q).exp()
                };
                if r <= p {
                    self.move_to(x, e);
                    self.xmin = self.current.clone();
                }
                if self.not_improved >= self.not_improved_max
                    && (j == 0 || self.current_energy < self.emin)
                {
                    self.emin = self.current_energy;
                    self.xmin = self.current.clone();
                }
            }
            if self.nfev >= self.options.maxfun {
                return Ok(Some(AnnealingStop::MaxCallsAnnealing));
            }
        }
        Ok(None)
    }

    /// The local minimum near `x`, if it is better than `energy`.
    fn minimum(&mut self, x: &[f64], energy: f64) -> Result<(Vec<f64>, f64)> {
        let m = self.problem.minimize(x, self.bounds)?;
        (self.nfev, self.njev, self.nhev) =
            (self.nfev + m.nfev, self.njev + m.njev, self.nhev + m.nhev);
        let inside = m.x.len() == x.len()
            && m.x
                .iter()
                .zip(&self.bounds.lower)
                .zip(&self.bounds.upper)
                .all(|((v, l), h)| v >= l && v <= h);
        if inside && m.fun.is_finite() && m.fun < energy {
            Ok((m.x, m.fun))
        } else {
            Ok((x.to_vec(), energy))
        }
    }

    fn local_search(&mut self) -> Result<Option<AnnealingStop>> {
        if self.improved {
            let start = self.best.clone().unwrap_or_default();
            let (x, e) = self.minimum(&start, self.best_energy)?;
            if e < self.best_energy {
                self.not_improved = 0;
                if self.new_best(&x, e, 1)? {
                    return Ok(Some(AnnealingStop::Callback));
                }
                self.move_to(x, e);
            }
            if self.nfev >= self.options.maxfun {
                return Ok(Some(AnnealingStop::MaxCallsLocal));
            }
        }
        // SciPy also searches here by chance when `100 n < 90 n`, which never holds.
        if self.not_improved >= self.not_improved_max {
            let start = self.xmin.clone();
            let (x, e) = self.minimum(&start, self.emin)?;
            (self.xmin, self.emin) = (x.clone(), e);
            self.not_improved = 0;
            self.not_improved_max = self.current.len();
            if e < self.best_energy {
                if self.new_best(&x, e, 2)? {
                    return Ok(Some(AnnealingStop::Callback));
                }
                self.move_to(x, e);
            }
            if self.nfev >= self.options.maxfun {
                return Ok(Some(AnnealingStop::MaxCallsDual));
            }
        }
        Ok(None)
    }
}

/// The least of `problem` within finite `bounds`, by dual annealing.
///
/// ```
/// use numers::random::Generator;
/// use sciers::optimize::{AnnealingOptions, Bounds, dual_annealing};
///
/// // Rastrigin's function: a minimum near every point of whole numbers, the least at zero.
/// let mut waves = |x: &[f64]| {
///     let term = |v: &f64| v * v - 10.0 * (std::f64::consts::TAU * v).cos() + 10.0;
///     Ok(x.iter().map(term).sum())
/// };
/// let bounds = Bounds { lower: vec![-5.12; 2], upper: vec![5.12; 2] };
/// let options = AnnealingOptions { maxiter: 100, ..AnnealingOptions::default() };
/// let found = dual_annealing(&mut waves, &bounds, &options, &mut Generator::from_u64(1))?;
/// assert!(found.fun < 1e-8);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn dual_annealing(
    problem: &mut dyn Annealing,
    bounds: &Bounds,
    options: &AnnealingOptions,
    draws: &mut dyn Draws,
) -> Result<Annealed> {
    let n = bounds.lower.len();
    let ratio = options.restart_temp_ratio;
    if ratio <= 0.0 || ratio >= 1.0 {
        return Err(value("Restart temperature ratio has to be in range (0, 1)"));
    }
    if bounds
        .lower
        .iter()
        .chain(&bounds.upper)
        .any(|v| !v.is_finite())
    {
        return Err(value("Some bounds values are inf values or nan values"));
    }
    if bounds.upper.len() != n || n == 0 {
        return Err(value("Bounds do not have the same dimensions"));
    }
    if !bounds.lower.iter().zip(&bounds.upper).all(|(l, u)| l < u) {
        return Err(value("Bounds are not consistent min < max"));
    }
    if options.x0.as_ref().is_some_and(|x0| x0.len() != n) {
        return Err(value("Bounds size does not match x0"));
    }
    if options.initial_temp.is_nan() || options.initial_temp <= 0.0 {
        return Err(value("The initial temperature has to be positive"));
    }
    let mut search = Search {
        problem,
        draws,
        bounds,
        options,
        visiting: Visiting::new(options.visit),
        current: Vec::new(),
        current_energy: f64::INFINITY,
        best: None,
        best_energy: f64::INFINITY,
        xmin: Vec::new(),
        emin: 0.0,
        improved: false,
        not_improved: 0,
        not_improved_max: 1000,
        temperature_step: 0.0,
        nfev: 0,
        njev: 0,
        nhev: 0,
    };
    search.reset(options.x0.as_deref())?;
    (search.xmin, search.emin) = (search.current.clone(), search.current_energy);
    let t1 = ((options.visit - 1.0) * 2f64.ln()).exp() - 1.0;
    let mut nit = 0;
    let stop = 'search: loop {
        for i in 0..options.maxiter {
            let s = i as f64 + 2.0;
            let t2 = ((options.visit - 1.0) * s.ln()).exp() - 1.0;
            let temperature = options.initial_temp * t1 / t2;
            if nit >= options.maxiter {
                break 'search AnnealingStop::MaxIterations;
            }
            if temperature < options.initial_temp * ratio {
                search.reset(None)?;
                break;
            }
            if let Some(stop) = search.chain(i, temperature)? {
                break 'search stop;
            }
            if !options.no_local_search
                && let Some(stop) = search.local_search()?
            {
                break 'search stop;
            }
            nit += 1;
        }
        if options.maxiter == 0 {
            break AnnealingStop::MaxIterations;
        }
    };
    Ok(Annealed {
        x: search.best.unwrap_or_default(),
        fun: search.best_energy,
        nit,
        nfev: search.nfev,
        njev: search.njev,
        nhev: search.nhev,
        stop,
    })
}
