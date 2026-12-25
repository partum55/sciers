//! Differential evolution (Storn and Price), step for step as SciPy's `differential_evolution`: with the generator
//! seeded alike it draws the same numbers and returns the same result.
//!
//! The population lives in the unit cube and the objective sees it scaled to the bounds. A NaN, of the objective or of
//! a constraint violation, counts as `+inf`, so that it can never be the best; SciPy keeps it and never leaves it.
//! The result is not polished: run [`lbfgsb`](crate::optimize::lbfgsb) from it, within the same bounds, for that.

use numers::Result;

use crate::optimize::Bounds;
use crate::optimize::draws::Draws;
use crate::optimize::vector::value;

/// Which vectors make the mutant; `best` is the best of the population, `rand` a random other member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutation {
    /// `best + F (r0 - r1)`
    Best1,
    /// `r0 + F (r1 - r2)`
    Rand1,
    /// `r0 + F (best - r0) + F (r1 - r2)`
    RandToBest1,
    /// `current + F (best - current + r0 - r1)`
    CurrentToBest1,
    /// `best + F (r0 + r1 - r2 - r3)`
    Best2,
    /// `r0 + F (r1 + r2 - r3 - r4)`
    Rand2,
}

/// How trial vectors are made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    /// Each parameter is the mutant's with the recombination probability, and at least one is.
    Binomial(Mutation),
    /// A run of consecutive parameters is the mutant's, ending at the first failed draw.
    Exponential(Mutation),
    /// [`Evolution::mutate`] makes the trial vectors.
    Custom,
}

/// The population to start from.
#[derive(Clone, Debug, Default)]
pub enum InitialPopulation {
    /// A Latin hypercube of `popsize * free parameters` points.
    #[default]
    LatinHypercube,
    /// As many points, uniformly random.
    Random,
    /// These points, row after row, clipped to the bounds; at least five.
    Points(Vec<f64>),
    /// These points of the unit cube, such as a Sobol' or Halton sample of
    /// [`statistics`](crate::stats::statistics), row after row; at least five.
    Unit(Vec<f64>),
}

/// Settings of [`differential_evolution`]; the defaults are SciPy's.
#[derive(Clone, Debug)]
pub struct EvolutionOptions {
    /// How trial vectors are made.
    pub strategy: Strategy,
    /// The most generations.
    pub maxiter: usize,
    /// Population members for each parameter whose bounds differ; at least five in all.
    pub popsize: usize,
    /// Converged when the standard deviation of the values is at most `atol + tol * |mean|`.
    pub tol: f64,
    /// See `tol`.
    pub atol: f64,
    /// The weight `F` of differences; two different numbers draw it for each generation from between them.
    pub mutation: (f64, f64),
    /// The crossover probability.
    pub recombination: f64,
    /// The population to start from.
    pub initial: InitialPopulation,
    /// Whether a generation is evaluated as a whole, rather than each trial replacing its member at once.
    pub deferred: bool,
    /// A point put in place of the first member.
    pub x0: Option<Vec<f64>>,
    /// Which parameters take integer values only; empty for none.
    pub integrality: Vec<bool>,
    /// Count one call of [`Evolution::energies`] as one evaluation, however many points it holds.
    pub vectorized: bool,
}

impl Default for EvolutionOptions {
    fn default() -> Self {
        EvolutionOptions {
            strategy: Strategy::Binomial(Mutation::Best1),
            maxiter: 1000,
            popsize: 15,
            tol: 0.01,
            atol: 0.0,
            mutation: (0.5, 1.0),
            recombination: 0.7,
            initial: InitialPopulation::default(),
            deferred: false,
            x0: None,
            integrality: Vec::new(),
            vectorized: false,
        }
    }
}

/// The problem of [`differential_evolution`]. A closure `|points| -> values` is one, without constraints.
pub trait Evolution {
    /// The objective at each of the points, given row after row.
    fn energies(&mut self, points: &[f64]) -> Result<Vec<f64>>;

    /// By how much each point breaks each constraint (zero where it holds), row after row; `None` without
    /// constraints.
    fn violations(&mut self, points: &[f64]) -> Result<Option<Vec<f64>>> {
        let _ = points;
        Ok(None)
    }

    /// The trial point of [`Strategy::Custom`] for the member `candidate`; `population` is scaled to the bounds.
    fn mutate(
        &mut self,
        candidate: usize,
        population: &[f64],
        draws: &mut dyn Draws,
    ) -> Result<Vec<f64>> {
        let _ = (candidate, population, draws);
        Err(value("no custom strategy is given"))
    }

    /// Called after each generation; `true` stops.
    fn generation(&mut self, state: &Generation) -> Result<bool> {
        let _ = state;
        Ok(false)
    }
}

impl<F: FnMut(&[f64]) -> Result<Vec<f64>>> Evolution for F {
    fn energies(&mut self, points: &[f64]) -> Result<Vec<f64>> {
        self(points)
    }
}

/// The population after a generation, its best member first.
#[derive(Clone, Debug)]
pub struct Generation {
    /// The best point.
    pub x: Vec<f64>,
    /// The objective there; `inf` if no feasible point has been found.
    pub fun: f64,
    /// Evaluations of the objective.
    pub nfev: usize,
    /// Generations done.
    pub nit: usize,
    /// The standard deviation of the values over their mean; `inf` while a value is infinite.
    pub convergence: f64,
    /// The members, row after row.
    pub population: Vec<f64>,
    /// The objective at each member; `inf` where it was not evaluated.
    pub energies: Vec<f64>,
}

/// How [`differential_evolution`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvolutionStatus {
    /// The values of the population agree within the tolerances.
    Converged,
    /// After `maxiter` generations.
    MaxIterations,
    /// [`Evolution::generation`] asked to stop.
    Stopped,
}

/// The result of [`differential_evolution`].
#[derive(Clone, Debug)]
pub struct Evolved {
    /// The last generation.
    pub last: Generation,
    /// Why it ended.
    pub status: EvolutionStatus,
    /// The bounds searched: those given, widened by less than half where a parameter is an integer.
    pub bounds: Bounds,
}

struct Solver<'a> {
    problem: &'a mut dyn Evolution,
    draws: &'a mut dyn Draws,
    strategy: Strategy,
    recombination: f64,
    scale: f64,
    n: usize,
    s: usize,
    center: Vec<f64>,
    width: Vec<f64>,
    integrality: Vec<bool>,
    vectorized: bool,
    /// Members in the unit cube, row after row.
    population: Vec<f64>,
    energies: Vec<f64>,
    feasible: Vec<bool>,
    violation: Vec<f64>,
    m: usize,
    /// Shuffled again for every trial vector.
    index: Vec<usize>,
    nfev: usize,
}

impl Solver<'_> {
    fn scaled(&self, unit: &[f64]) -> Vec<f64> {
        let mut x = unit.to_vec();
        for row in x.chunks_exact_mut(self.n) {
            for (j, v) in row.iter_mut().enumerate() {
                *v = self.center[j] + (*v - 0.5) * self.width[j];
                if self.integrality.get(j) == Some(&true) {
                    *v = v.round_ties_even();
                }
            }
        }
        x
    }

    fn unscaled(&self, x: &[f64]) -> Vec<f64> {
        let mut unit = x.to_vec();
        for row in unit.chunks_exact_mut(self.n) {
            for (j, v) in row.iter_mut().enumerate() {
                let recip = 1.0 / self.width[j];
                let recip = if recip.is_finite() { recip } else { 0.0 };
                *v = (*v - self.center[j]) * recip + 0.5;
            }
        }
        unit
    }

    /// Feasibility and violations of the points in the unit cube; returns the number of constraints.
    fn feasibility(&mut self, unit: &[f64]) -> Result<(Vec<bool>, Vec<f64>, usize)> {
        let s = unit.len() / self.n;
        let points = self.scaled(unit);
        match self.problem.violations(&points)? {
            None => Ok((vec![true; s], vec![0.0; s], 1)),
            Some(mut violation) => {
                if violation.len() % s != 0 {
                    return Err(value("the violations must be a row for each of the points"));
                }
                let m = violation.len() / s;
                violation
                    .iter_mut()
                    .filter(|v| v.is_nan())
                    .for_each(|v| *v = f64::INFINITY);
                let feasible = (0..s)
                    .map(|i| violation[i * m..(i + 1) * m].iter().sum::<f64>() <= 0.0)
                    .collect();
                Ok((feasible, violation, m))
            }
        }
    }

    /// The objective at the feasible points of `unit`, `inf` at the others.
    fn evaluate(&mut self, unit: &[f64], feasible: &[bool]) -> Result<Vec<f64>> {
        let chosen: Vec<f64> = unit
            .chunks_exact(self.n)
            .zip(feasible)
            .filter(|(_, f)| **f)
            .flat_map(|(row, _)| row.iter().copied())
            .collect();
        let mut out = vec![f64::INFINITY; feasible.len()];
        let count = chosen.len() / self.n;
        if count == 0 {
            return Ok(out);
        }
        let points = self.scaled(&chosen);
        let energies = self.problem.energies(&points)?;
        if energies.len() != count {
            return Err(value("the objective must give one value for each point"));
        }
        self.nfev += if self.vectorized { 1 } else { count };
        for (o, e) in out
            .iter_mut()
            .zip(feasible)
            .filter(|(_, f)| **f)
            .map(|(o, _)| o)
            .zip(energies)
        {
            *o = if e.is_nan() { f64::INFINITY } else { e };
        }
        Ok(out)
    }

    fn start(&mut self) -> Result<()> {
        if self.energies.iter().all(|e| e.is_infinite()) {
            let unit = std::mem::take(&mut self.population);
            let found = self.feasibility(&unit);
            let energies = match &found {
                Ok((feasible, ..)) => self.evaluate(&unit, feasible),
                Err(_) => Ok(Vec::new()),
            };
            self.population = unit;
            let (feasible, violation, m) = found?;
            (self.feasible, self.violation, self.m) = (feasible, violation, m);
            self.energies = energies?;
            self.promote();
        }
        Ok(())
    }

    /// Puts the best member first.
    fn promote(&mut self) {
        let mut best = None;
        for i in 0..self.s {
            if self.feasible[i] && best.is_none_or(|b: usize| self.energies[i] < self.energies[b]) {
                best = Some(i);
            }
        }
        let best = best.unwrap_or_else(|| {
            let total =
                |i: usize| -> f64 { self.violation[i * self.m..(i + 1) * self.m].iter().sum() };
            (1..self.s).fold(0, |b, i| if total(i) < total(b) { i } else { b })
        });
        if best != 0 {
            self.energies.swap(0, best);
            self.feasible.swap(0, best);
            for j in 0..self.n {
                self.population.swap(j, best * self.n + j);
            }
            for j in 0..self.m {
                self.violation.swap(j, best * self.m + j);
            }
        }
    }

    /// Whether a trial takes the place of member `i`.
    fn accepts(&self, energy: f64, feasible: bool, violation: &[f64], i: usize) -> bool {
        match (feasible, self.feasible[i]) {
            (true, true) => energy <= self.energies[i],
            (true, false) => true,
            (false, _) => violation
                .iter()
                .zip(&self.violation[i * self.m..])
                .all(|(a, b)| a <= b),
        }
    }

    fn replace(&mut self, i: usize, trial: &[f64], energy: f64, feasible: bool, violation: &[f64]) {
        let (n, m) = (self.n, self.m);
        self.population[i * n..(i + 1) * n].copy_from_slice(trial);
        self.energies[i] = energy;
        self.feasible[i] = feasible;
        self.violation[i * m..(i + 1) * m].copy_from_slice(violation);
    }

    /// Five members in random order, none of them `candidate`; four from a population of five.
    fn samples(&mut self, candidate: usize) -> Result<Vec<usize>> {
        let order = self.draws.permutation(self.s)?;
        self.index = order.into_iter().map(|i| self.index[i]).collect();
        Ok(self.index[..self.s.min(6)]
            .iter()
            .copied()
            .filter(|&i| i != candidate)
            .take(5)
            .collect())
    }

    fn mutant(&self, mutation: Mutation, candidate: usize, r: &[usize]) -> Result<Vec<f64>> {
        let needed = match mutation {
            Mutation::Best1 | Mutation::CurrentToBest1 => 2,
            Mutation::Rand1 | Mutation::RandToBest1 => 3,
            Mutation::Best2 => 4,
            Mutation::Rand2 => 5,
        };
        if r.len() < needed {
            return Err(value(format!(
                "not enough values to unpack (expected {needed}, got {})",
                r.len()
            )));
        }
        let (n, f) = (self.n, self.scale);
        let p = |i: usize, j: usize| self.population[i * n + j];
        Ok((0..n)
            .map(|j| match mutation {
                Mutation::Best1 => p(0, j) + f * (p(r[0], j) - p(r[1], j)),
                Mutation::Rand1 => p(r[0], j) + f * (p(r[1], j) - p(r[2], j)),
                Mutation::RandToBest1 => {
                    let mut v = p(r[0], j);
                    v += f * (p(0, j) - v);
                    v + f * (p(r[1], j) - p(r[2], j))
                }
                Mutation::CurrentToBest1 => {
                    p(candidate, j) + f * (p(0, j) - p(candidate, j) + p(r[0], j) - p(r[1], j))
                }
                Mutation::Best2 => {
                    p(0, j) + f * (p(r[0], j) + p(r[1], j) - p(r[2], j) - p(r[3], j))
                }
                Mutation::Rand2 => {
                    p(r[0], j) + f * (p(r[1], j) + p(r[2], j) - p(r[3], j) - p(r[4], j))
                }
            })
            .collect())
    }

    fn custom(&mut self, candidate: usize) -> Result<Vec<f64>> {
        let population = self.scaled(&self.population);
        let trial = self.problem.mutate(candidate, &population, self.draws)?;
        if trial.len() != self.n {
            return Err(value(
                "strategy must have signature f(candidate: int, population: np.ndarray, rng=None) returning an array \
                 of shape (N,)",
            ));
        }
        Ok(self.unscaled(&trial))
    }

    /// The trial vector of `candidate` from the mutant, starting at `fill`, with `n` draws `u`.
    fn cross(&self, candidate: usize, bprime: &[f64], mut fill: usize, u: &[f64]) -> Vec<f64> {
        let mut trial = self.population[candidate * self.n..][..self.n].to_vec();
        if let Strategy::Exponential(_) = self.strategy {
            for (i, &u) in u.iter().enumerate() {
                if i > 0 && u >= self.recombination {
                    break;
                }
                trial[fill] = bprime[fill];
                fill = (fill + 1) % self.n;
            }
        } else {
            for (j, t) in trial.iter_mut().enumerate() {
                if j == fill || u[j] < self.recombination {
                    *t = bprime[j];
                }
            }
        }
        trial
    }

    /// Draws again, uniformly, what left the unit cube.
    fn keep_inside(&mut self, trial: &mut [f64]) -> Result<()> {
        let outside = |v: &f64| !(0.0..=1.0).contains(v);
        let count = trial.iter().filter(|v| outside(v)).count();
        if count > 0 {
            let fresh = self.draws.uniform(count)?;
            for (v, new) in trial.iter_mut().filter(|v| outside(v)).zip(fresh) {
                *v = new;
            }
        }
        Ok(())
    }

    fn immediate(&mut self) -> Result<()> {
        for candidate in 0..self.s {
            let mut trial = match self.strategy {
                Strategy::Custom => self.custom(candidate)?,
                Strategy::Binomial(mutation) | Strategy::Exponential(mutation) => {
                    let fill = self.draws.integers(self.n, 1)?[0];
                    let r = self.samples(candidate)?;
                    let bprime = self.mutant(mutation, candidate, &r)?;
                    let u = self.draws.uniform(self.n)?;
                    self.cross(candidate, &bprime, fill, &u)
                }
            };
            self.keep_inside(&mut trial)?;
            let (feasible, violation, m) = self.feasibility(&trial)?;
            if m != self.m {
                return Err(value("the number of constraint violations changed"));
            }
            let energy = self.evaluate(&trial, &feasible)?[0];
            if self.accepts(energy, feasible[0], &violation, candidate) {
                self.replace(candidate, &trial, energy, feasible[0], &violation);
                if self.accepts(energy, feasible[0], &violation, 0) {
                    self.promote();
                }
            }
        }
        Ok(())
    }

    fn deferred(&mut self) -> Result<()> {
        let n = self.n;
        let mut trials = Vec::with_capacity(self.population.len());
        match self.strategy {
            Strategy::Custom => {
                for candidate in 0..self.s {
                    trials.extend(self.custom(candidate)?);
                }
            }
            Strategy::Binomial(mutation) | Strategy::Exponential(mutation) => {
                let samples = (0..self.s)
                    .map(|c| self.samples(c))
                    .collect::<Result<Vec<_>>>()?;
                let mutants = samples
                    .iter()
                    .enumerate()
                    .map(|(c, r)| self.mutant(mutation, c, r))
                    .collect::<Result<Vec<_>>>()?;
                let fill = self.draws.integers(n, self.s)?;
                let u = self.draws.uniform(self.s * n)?;
                for c in 0..self.s {
                    trials.extend(self.cross(c, &mutants[c], fill[c], &u[c * n..(c + 1) * n]));
                }
            }
        }
        self.keep_inside(&mut trials)?;
        let (feasible, violation, m) = self.feasibility(&trials)?;
        if m != self.m {
            return Err(value("the number of constraint violations changed"));
        }
        let energies = self.evaluate(&trials, &feasible)?;
        for i in 0..self.s {
            let row = &violation[i * m..(i + 1) * m];
            if self.accepts(energies[i], feasible[i], row, i) {
                self.replace(
                    i,
                    &trials[i * n..(i + 1) * n],
                    energies[i],
                    feasible[i],
                    row,
                );
            }
        }
        self.promote();
        Ok(())
    }

    /// Mean and standard deviation of the values; `None` while one is infinite.
    fn spread(&self) -> Option<(f64, f64)> {
        if self.energies.iter().any(|e| e.is_infinite()) {
            return None;
        }
        let mean = self.energies.iter().sum::<f64>() / self.s as f64;
        let variance = self
            .energies
            .iter()
            .map(|e| (e - mean) * (e - mean))
            .sum::<f64>()
            / self.s as f64;
        Some((mean, variance.sqrt()))
    }

    fn state(&self, nit: usize) -> Generation {
        let population = self.scaled(&self.population);
        Generation {
            x: population[..self.n].to_vec(),
            fun: self.energies[0],
            nfev: self.nfev,
            nit,
            convergence: self.spread().map_or(f64::INFINITY, |(mean, std)| {
                std / (mean.abs() + f64::EPSILON)
            }),
            population,
            energies: self.energies.clone(),
        }
    }
}

/// `s` points of the unit cube in `n` dimensions, row after row: each of the `s` equal parts of every side holds one.
fn latin_hypercube(draws: &mut dyn Draws, s: usize, n: usize) -> Result<Vec<f64>> {
    let part = 1.0 / s as f64;
    let mut samples = draws.uniform(s * n)?;
    for (i, v) in samples.iter_mut().enumerate() {
        *v = part * *v + (i / n) as f64 * part;
    }
    let mut points = vec![0.0; s * n];
    for j in 0..n {
        for (i, from) in draws.permutation(s)?.into_iter().enumerate() {
            points[i * n + j] = samples[from * n + j];
        }
    }
    Ok(points)
}

/// The least of `problem` within finite `bounds`, by differential evolution.
///
/// ```
/// use numers::random::Generator;
/// use sciers::optimize::{Bounds, EvolutionOptions, differential_evolution};
///
/// let mut sphere = |points: &[f64]| Ok(points.chunks(2).map(|x| x[0] * x[0] + x[1] * x[1]).collect());
/// let bounds = Bounds { lower: vec![-5.0; 2], upper: vec![5.0; 2] };
/// let mut rng = Generator::from_u64(1);
/// let found = differential_evolution(&mut sphere, &bounds, &EvolutionOptions::default(), &mut rng)?;
/// assert!(found.last.fun < 1e-8);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn differential_evolution(
    problem: &mut dyn Evolution,
    bounds: &Bounds,
    options: &EvolutionOptions,
    draws: &mut dyn Draws,
) -> Result<Evolved> {
    let n = bounds.lower.len();
    if bounds.upper.len() != n
        || bounds
            .lower
            .iter()
            .chain(&bounds.upper)
            .any(|v| !v.is_finite())
    {
        return Err(value(
            "bounds should be a sequence containing finite real valued (min, max) pairs for each value in x",
        ));
    }
    if n == 0 {
        return Err(value("there are no parameters"));
    }
    let (f0, f1) = options.mutation;
    if ![f0, f1].iter().all(|f| (0.0..2.0).contains(f)) {
        return Err(value(
            "The mutation constant must be a float in U[0, 2), or specified as a tuple(min, max) where min < max and \
             min, max are in U[0, 2).",
        ));
    }
    let mut bounds = bounds.clone();
    let integrality = &options.integrality;
    if !integrality.is_empty() {
        if integrality.len() != n {
            return Err(value("integrality must hold a flag for each parameter"));
        }
        for j in (0..n).filter(|&j| integrality[j]) {
            let (lower, upper) = (bounds.lower[j].ceil(), bounds.upper[j].floor());
            if lower > upper {
                return Err(value(
                    "One of the integrality constraints does not have any possible integer values between the \
                     lower/upper bounds.",
                ));
            }
            bounds.lower[j] = (lower - 0.5).next_up();
            bounds.upper[j] = (upper + 0.5).next_down();
        }
    }
    let free = (0..n)
        .filter(|&j| bounds.lower[j] != bounds.upper[j])
        .count();
    let s = match &options.initial {
        InitialPopulation::Points(points) | InitialPopulation::Unit(points) => {
            if points.len() % n != 0 || points.len() / n < 5 {
                return Err(value(
                    "The population supplied needs to have shape (S, len(x)), where S > 4.",
                ));
            }
            points.len() / n
        }
        _ => options.popsize.saturating_mul(free.max(1)).max(5),
    };
    let room = s.checked_mul(n).filter(|&len| {
        // A population that cannot be held is an error rather than an abort.
        Vec::<f64>::new().try_reserve_exact(len).is_ok()
    });
    if room.is_none() {
        return Err(numers::Error::Value(
            "the population is too large to hold".into(),
        ));
    }
    let mut solver = Solver {
        problem,
        draws,
        strategy: options.strategy,
        recombination: options.recombination,
        scale: f0,
        n,
        s,
        center: (0..n)
            .map(|j| 0.5 * (bounds.lower[j] + bounds.upper[j]))
            .collect(),
        width: (0..n)
            .map(|j| (bounds.lower[j] - bounds.upper[j]).abs())
            .collect(),
        integrality: integrality.clone(),
        vectorized: options.vectorized,
        population: Vec::new(),
        energies: vec![f64::INFINITY; s],
        feasible: vec![true; s],
        violation: vec![0.0; s],
        m: 1,
        index: (0..s).collect(),
        nfev: 0,
    };
    solver.population = match &options.initial {
        InitialPopulation::LatinHypercube => latin_hypercube(solver.draws, s, n)?,
        InitialPopulation::Random => solver.draws.uniform(s * n)?,
        InitialPopulation::Points(points) => solver
            .unscaled(points)
            .into_iter()
            .map(|v| v.clamp(0.0, 1.0))
            .collect(),
        InitialPopulation::Unit(points) => points.iter().map(|v| v.clamp(0.0, 1.0)).collect(),
    };
    if let Some(x0) = &options.x0 {
        let unit = if x0.len() == n {
            solver.unscaled(x0)
        } else {
            Vec::new()
        };
        if unit.len() != n || unit.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(value("Some entries in x0 lay outside the specified bounds"));
        }
        solver.population[..n].copy_from_slice(&unit);
    }
    let dither = (f0 != f1).then(|| (f0.min(f1), f0.max(f1)));
    solver.start()?;
    let (mut nit, mut status) = (0, EvolutionStatus::MaxIterations);
    for generation in 1..=options.maxiter {
        nit = generation;
        solver.start()?;
        if let Some((low, high)) = dither {
            solver.scale = low + (high - low) * solver.draws.uniform(1)?[0];
        }
        if options.deferred {
            solver.deferred()?;
        } else {
            solver.immediate()?;
        }
        let state = solver.state(nit);
        if solver.problem.generation(&state)? {
            status = EvolutionStatus::Stopped;
            break;
        }
        if solver
            .spread()
            .is_some_and(|(mean, std)| std <= options.atol + options.tol * mean.abs())
        {
            status = EvolutionStatus::Converged;
            break;
        }
    }
    Ok(Evolved {
        last: solver.state(nit),
        status,
        bounds,
    })
}
