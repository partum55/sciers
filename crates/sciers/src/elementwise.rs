//! The frame of the methods that solve many independent problems at once, with one call of the
//! function for all the problems that go on: `integrate.tanhsinh`, `optimize.elementwise` and
//! `differentiate`.

use numers::{Error, Result};

/// The bracket or the three points do not have the signs or the order that the method needs.
pub const SIGN_ERROR: i32 = -1;
/// The greatest number of iterations did not reach the tolerances.
pub const CONVERGENCE_ERROR: i32 = -2;
/// A value was not finite.
pub const VALUE_ERROR: i32 = -3;
/// The monitor stopped the iteration.
pub const CALLBACK: i32 = -4;
/// The initial points are not allowed.
pub const INPUT_ERROR: i32 = -5;
/// The tolerances are met.
pub const CONVERGED: i32 = 0;
/// The iteration goes on.
pub const IN_PROGRESS: i32 = 1;

/// A function of many problems: `f(problems, x)` gets the indices of the problems that go on and
/// one row of points for each of them, one after another, and returns the values in that order.
pub type Batch<'a, T = f64> = dyn FnMut(&[usize], &[f64]) -> Result<Vec<T>> + 'a;

/// What is called with all the results after the start and after each iteration; `true` stops.
pub type Watch<'a, R> = dyn FnMut(&[R]) -> Result<bool> + 'a;

/// Called with all the problems after the start and after each iteration; `true` stops.
pub type Monitor<'a, E> = dyn FnMut(&[State<E>]) -> Result<bool> + 'a;

/// The floating point numbers of the function, which set the default tolerances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Precision {
    /// The distance from 1 to the next number.
    pub eps: f64,
    /// The smallest positive normal number.
    pub tiny: f64,
    /// The greatest finite number.
    pub max: f64,
    /// Whether points are rounded to `f32`.
    pub single: bool,
}

impl Precision {
    /// `f64`.
    pub const DOUBLE: Precision = Precision {
        eps: f64::EPSILON,
        tiny: f64::MIN_POSITIVE,
        max: f64::MAX,
        single: false,
    };
    /// `f32`.
    pub const SINGLE: Precision = Precision {
        eps: f32::EPSILON as f64,
        tiny: f32::MIN_POSITIVE as f64,
        max: f32::MAX as f64,
        single: true,
    };

    pub(crate) fn round(&self, x: f64) -> f64 {
        if self.single { x as f32 as f64 } else { x }
    }
}

/// One of the problems: what the method knows of it, and how far it is.
#[derive(Clone, Debug)]
pub struct State<E> {
    /// What the method knows.
    pub problem: E,
    /// One of the status constants of this module.
    pub status: i32,
    /// The iterations made.
    pub nit: usize,
    /// The points at which the function was evaluated.
    pub nfev: usize,
}

pub(crate) trait Problem<T> {
    /// Appends the points of iteration `nit`, the same number of them for every problem.
    fn points(&mut self, nit: usize, out: &mut Vec<f64>) -> Result<()>;
    /// Takes the values at those points.
    fn update(&mut self, nit: usize, values: &[T]);
    /// The status with which the problem stops after `nit` iterations, if it does.
    fn check(&mut self, nit: usize) -> Option<i32>;
}

pub(crate) fn states<E>(problems: impl IntoIterator<Item = E>, nfev: usize) -> Vec<State<E>> {
    let state = |problem| State {
        problem,
        status: IN_PROGRESS,
        nit: 0,
        nfev,
    };
    problems.into_iter().map(state).collect()
}

pub(crate) fn evaluate<T>(f: &mut Batch<'_, T>, problems: &[usize], x: &[f64]) -> Result<Vec<T>> {
    let values = f(problems, x)?;
    if values.len() != x.len() {
        return Err(Error::Value(
            "the function did not return one value for each point".into(),
        ));
    }
    Ok(values)
}

/// Iterates until every problem stops. With `pairs = Some((n, status))` the problems `k` and
/// `k + n` are a pair: when one of them converges, the other stops with `status`. With `every`
/// the function gets the points of all the problems in every call, also of those that stopped.
pub(crate) fn run<T, E: Problem<T> + Clone>(
    states: &mut [State<E>],
    f: &mut Batch<'_, T>,
    maxiter: f64,
    pairs: Option<(usize, i32)>,
    every: bool,
    mut monitor: Option<&mut Monitor<'_, E>>,
) -> Result<()> {
    let mut active: Vec<usize> = (0..states.len()).collect();
    let mut points = Vec::new();
    // What goes on for a stopped problem, while its state keeps what it had then.
    let mut after: Vec<Option<E>> = vec![None; states.len()];
    let (mut nit, mut stopped) = (0, false);
    loop {
        let stops: Vec<Option<i32>> = active
            .iter()
            .map(|&i| states[i].problem.check(nit))
            .collect();
        for (&i, &stop) in active.iter().zip(&stops) {
            if let Some(status) = stop {
                states[i].status = status;
            }
        }
        if let Some((n, status)) = pairs {
            for (&i, &stop) in active.iter().zip(&stops) {
                let other = (i + n) % (2 * n);
                if stop == Some(CONVERGED)
                    && active.binary_search(&other).is_ok()
                    && !matches!(states[other].status, CONVERGED | INPUT_ERROR)
                {
                    states[other].status = status;
                }
            }
        }
        if every {
            for &i in &active {
                if states[i].status != IN_PROGRESS {
                    after[i] = Some(states[i].problem.clone());
                }
            }
        }
        active.retain(|&i| states[i].status == IN_PROGRESS);
        if let Some(monitor) = monitor.as_mut() {
            stopped = monitor(states)?;
        }
        if stopped || active.is_empty() || nit as f64 >= maxiter {
            break;
        }
        points.clear();
        let called: Vec<usize> = if every {
            (0..states.len()).collect()
        } else {
            active.clone()
        };
        for &i in &called {
            let problem = after[i].as_mut().unwrap_or(&mut states[i].problem);
            problem.points(nit, &mut points)?;
        }
        let values = evaluate(f, &called, &points)?;
        let cols = points.len() / called.len();
        for (row, &i) in called.iter().enumerate() {
            let values = &values[row * cols..(row + 1) * cols];
            match &mut after[i] {
                Some(problem) => problem.update(nit, values),
                None => {
                    let state = &mut states[i];
                    state.problem.update(nit, values);
                    state.nit += 1;
                    state.nfev += cols;
                }
            }
        }
        nit += 1;
    }
    for &i in &active {
        states[i].status = if stopped { CALLBACK } else { CONVERGENCE_ERROR };
    }
    Ok(())
}
