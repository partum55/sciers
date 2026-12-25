//! Basin-hopping (Wales and Doye): random steps, each followed by a local minimization, kept or not by the Metropolis
//! criterion. Step for step as SciPy's `basinhopping`.

use numers::Result;

use crate::optimize::draws::Draws;

/// Settings of [`basinhopping`]; the defaults are SciPy's.
#[derive(Clone, Debug)]
pub struct BasinOptions {
    /// Steps taken: `niter + 1` local minimizations.
    pub niter: usize,
    /// A worse point is accepted with probability `exp(-increase / temperature)`; zero accepts none.
    pub temperature: f64,
    /// Each variable moves by at most this, where [`Basin::step`] gives no point of its own.
    pub stepsize: f64,
    /// Adapt the step size every so many steps.
    pub interval: usize,
    /// Stop when the best point has not changed for this many steps.
    pub niter_success: Option<usize>,
    /// The part of the steps to accept that the step size is adapted to, in `(0, 1)`.
    pub target_accept_rate: f64,
    /// The step size is multiplied or divided by this, in `(0, 1)`.
    pub stepwise_factor: f64,
}

impl Default for BasinOptions {
    fn default() -> Self {
        BasinOptions {
            niter: 100,
            temperature: 1.0,
            stepsize: 0.5,
            interval: 50,
            niter_success: None,
            target_accept_rate: 0.5,
            stepwise_factor: 0.9,
        }
    }
}

/// What a local minimization found.
#[derive(Clone, Debug)]
pub struct Quenched {
    /// The point.
    pub x: Vec<f64>,
    /// The objective there.
    pub fun: f64,
    /// Whether the minimization says that it is a minimum.
    pub success: bool,
}

/// What a test of [`Basin::test`] says of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// No objection.
    Accept,
    /// Do not take the step.
    Reject,
    /// Take it, whatever the other tests say.
    Force,
}

/// The problem of [`basinhopping`]. A closure `|x| -> Quenched` that minimizes from `x` is one.
pub trait Basin {
    /// A local minimization from `x`.
    fn minimize(&mut self, x: &[f64]) -> Result<Quenched>;

    /// A random step from `x`; `None` moves each variable uniformly within the step size.
    fn step(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>> {
        let _ = x;
        Ok(None)
    }

    /// The step size is to grow (be divided by the `stepwise_factor`) or to shrink (be multiplied by it), `rate` of
    /// the steps having been accepted.
    fn adapt(&mut self, rate: f64, grow: bool) -> Result<()> {
        let _ = (rate, grow);
        Ok(())
    }

    /// A test of a step from `old` to `new`, before that of Metropolis.
    fn test(&mut self, new: &Quenched, old: &Quenched) -> Result<Verdict> {
        let _ = (new, old);
        Ok(Verdict::Accept)
    }

    /// The last minimization gave the best point so far.
    fn lowest(&mut self) -> Result<()> {
        Ok(())
    }

    /// Called after each step (and, with `accepted`, after the first minimization); `true` stops.
    fn found(&mut self, trial: &Quenched, accepted: bool) -> Result<bool> {
        let _ = (trial, accepted);
        Ok(false)
    }
}

impl<F: FnMut(&[f64]) -> Result<Quenched>> Basin for F {
    fn minimize(&mut self, x: &[f64]) -> Result<Quenched> {
        self(x)
    }
}

/// Why [`basinhopping`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasinStop {
    /// All `niter` steps were taken.
    Iterations,
    /// The best point stayed for `niter_success` steps.
    Unchanged,
    /// [`Basin::found`] asked to stop.
    Callback,
}

/// The result of [`basinhopping`].
#[derive(Clone, Debug)]
pub struct Basins {
    /// The best minimum.
    pub lowest: Quenched,
    /// Steps taken, at least one.
    pub nit: usize,
    /// Local minimizations that did not succeed.
    pub failures: usize,
    /// Why it ended.
    pub stop: BasinStop,
}

/// The least of the minima that local minimizations find from random steps around `x0`.
///
/// ```
/// use numers::random::Generator;
/// use sciers::Array;
/// use sciers::optimize::{BasinOptions, Derivative, QuasiNewton, Quenched, Status, basinhopping, bfgs};
///
/// let mut waves = |x: &[f64]| {
///     let mut f = |x: &Array| {
///         let x = x.to_vec::<f64>().unwrap()[0];
///         Ok((14.5 * x - 0.3).cos() + (x + 0.2) * x)
///     };
///     let x0 = Array::from_vec(x.to_vec(), &[1])?;
///     let m = bfgs(&mut f, &x0, Derivative::default(), QuasiNewton::default(), None)?;
///     Ok(Quenched { x: m.x.to_vec::<f64>().unwrap(), fun: m.fun, success: m.status == Status::Converged })
/// };
/// let found = basinhopping(&mut waves, &[1.0], &BasinOptions::default(), &mut Generator::from_u64(1))?;
/// assert!((found.lowest.x[0] + 0.1951).abs() < 1e-3);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn basinhopping(
    problem: &mut dyn Basin,
    x0: &[f64],
    options: &BasinOptions,
    draws: &mut dyn Draws,
) -> Result<Basins> {
    let beta = if options.temperature == 0.0 {
        f64::INFINITY
    } else {
        1.0 / options.temperature
    };
    let mut stepsize = options.stepsize;
    let mut old = problem.minimize(x0)?;
    problem.lowest()?;
    let mut failures = usize::from(!old.success);
    let mut lowest = old.clone();
    problem.found(&lowest, true)?;
    let (mut accepted, mut unchanged, mut nit, mut stop) = (0, 0, 1, BasinStop::Iterations);
    let niter_success = options.niter_success.unwrap_or(usize::MAX);
    for step in 1..=options.niter {
        nit = step;
        if options.interval > 0 && step % options.interval == 0 {
            let rate = f64::from(accepted) / step as f64;
            let grow = rate > options.target_accept_rate;
            if grow {
                stepsize /= options.stepwise_factor;
            } else {
                stepsize *= options.stepwise_factor;
            }
            problem.adapt(rate, grow)?;
        }
        let x = match problem.step(&old.x)? {
            Some(x) => x,
            None => {
                let u = draws.uniform(old.x.len())?;
                (old.x.iter().zip(u))
                    .map(|(x, u)| x + (2.0 * stepsize * u - stepsize))
                    .collect()
            }
        };
        let trial = problem.minimize(&x)?;
        failures += usize::from(!trial.success);
        let accept = match problem.test(&trial, &old)? {
            Verdict::Force => true,
            verdict => {
                let rise = -(trial.fun - old.fun) * beta;
                // As Python's `min(0, rise)`, a NaN gives a weight of one.
                let weight = if rise < 0.0 { rise.exp() } else { 1.0 };
                let chance = draws.uniform(1)?[0];
                weight >= chance && (trial.success || !old.success) && verdict == Verdict::Accept
            }
        };
        accepted += u32::from(accept);
        let mut better = false;
        if accept {
            old = trial.clone();
            better = old.success && (old.fun < lowest.fun || !lowest.success);
            if better {
                lowest = old.clone();
                problem.lowest()?;
            }
        }
        if problem.found(&trial, accept)? {
            stop = BasinStop::Callback;
            break;
        }
        unchanged += 1;
        if better {
            unchanged = 0;
        } else if unchanged > niter_success {
            stop = BasinStop::Unchanged;
            break;
        }
    }
    Ok(Basins {
        lowest,
        nit,
        failures,
        stop,
    })
}
