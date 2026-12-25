//! `scipy.differentiate`: derivatives of many functions of one number at once, by finite
//! differences with steps that shrink until the error is small enough.
//!
//! Follows SciPy's `_differentiate.py`. See `THIRD_PARTY.md`.
//!
//! ```
//! use sciers::Error;
//! use sciers::differentiate::{DerivativeOptions, derivative};
//!
//! let mut f = |_: &[usize], x: &[f64]| Ok::<_, Error>(x.iter().map(|x| x.exp()).collect());
//! let options = DerivativeOptions::default();
//! let r = derivative(&mut f, &[0.0, 1.0], &[0.5; 2], &[0.0; 2], &options, None)?;
//! assert!((r[0].df - 1.0).abs() < 1e-9);
//! assert!((r[1].df - 1f64.exp()).abs() < 1e-9);
//! # Ok::<(), Error>(())
//! ```

use faer::linalg::solvers::Solve;
use numers::{Error, Result};

use crate::elementwise::{
    Batch, CONVERGED, Monitor, Precision, Problem, State, VALUE_ERROR, Watch, evaluate, run, states,
};

/// The estimate of the error grew: rounding, or a function that is not smooth.
pub const ERROR_INCREASE: i32 = -1;

/// Options of [`derivative`].
#[derive(Clone, Copy, Debug)]
pub struct DerivativeOptions {
    /// The absolute error that is enough; the smallest normal number by default.
    pub atol: Option<f64>,
    /// The relative error that is enough; the square root of the precision by default.
    pub rtol: Option<f64>,
    /// The most iterations.
    pub maxiter: usize,
    /// The order of the finite differences, rounded up to an even number.
    pub order: usize,
    /// By what the step is divided in each iteration.
    pub step_factor: f64,
    /// The numbers of the function.
    pub precision: Precision,
    /// Whether every call of the function has the points of all the problems, also of those
    /// that have stopped.
    pub every: bool,
}

impl Default for DerivativeOptions {
    fn default() -> Self {
        DerivativeOptions {
            atol: None,
            rtol: None,
            maxiter: 10,
            order: 8,
            step_factor: 2.0,
            precision: Precision::DOUBLE,
            every: false,
        }
    }
}

/// What [`derivative`] found for one function.
#[derive(Clone, Copy, Debug)]
pub struct Derivative {
    /// The derivative, NaN if a value was not finite.
    pub df: f64,
    /// The change from the estimate of the iteration before.
    pub error: f64,
    /// A status of [`crate::elementwise`], or [`ERROR_INCREASE`].
    pub status: i32,
    pub nit: usize,
    pub nfev: usize,
}

/// The weights of the finite differences, central and one-sided, for `n` points on each side.
struct Rule {
    precision: Precision,
    atol: f64,
    rtol: f64,
    factor: f64,
    n: usize,
    central: Vec<f64>,
    one_sided: Vec<f64>,
}

/// The weights with which the values at `x + h[i] * step` give `step` times the derivative at
/// `x`: the solution of the equations of the powers of `h`.
fn weights(h: &[f64]) -> Vec<f64> {
    let m = h.len();
    let powers = faer::Mat::from_fn(m, m, |k, j| h[j].powi(k as i32));
    let mut b = faer::Mat::from_fn(m, 1, |i, _| if i == 1 { 1.0 } else { 0.0 });
    powers.partial_piv_lu().solve_in_place(b.as_mut());
    (0..m).map(|i| b[(i, 0)]).collect()
}

impl Rule {
    fn new(n: usize, options: &DerivativeOptions) -> Rule {
        let Precision { eps, tiny, .. } = options.precision;
        let factor = options.step_factor;
        let sign = |i: f64| if i == 0.0 { 0.0 } else { i.signum() };
        let h: Vec<f64> = (0..2 * n + 1)
            .map(|i| {
                let i = i as f64 - n as f64;
                sign(i) / factor.powf(i.abs() - 1.0)
            })
            .collect();
        let mut central = weights(&h);
        central[n] = 0.0;
        for i in 0..n {
            central[2 * n - i] = -central[i];
        }
        let h: Vec<f64> = (0..2 * n + 1)
            .map(|i| sign(i as f64) / factor.sqrt().powf(i as f64 - 1.0))
            .collect();
        let round = |w: Vec<f64>| w.into_iter().map(|w| options.precision.round(w)).collect();
        Rule {
            precision: options.precision,
            atol: options.atol.unwrap_or(tiny),
            rtol: options.rtol.unwrap_or_else(|| eps.sqrt()),
            factor,
            n,
            central: round(central),
            one_sided: round(weights(&h)),
        }
    }
}

#[derive(Clone)]
struct One<'a> {
    rule: &'a Rule,
    x: f64,
    /// -1, 0 or 1: the side of `x` on which the function is evaluated, 0 for both.
    side: f64,
    h: f64,
    /// The values of the function that the next estimate uses again.
    values: Vec<f64>,
    df: f64,
    last: f64,
    error: f64,
    last_error: f64,
}

impl Problem<f64> for One<'_> {
    fn points(&mut self, nit: usize, out: &mut Vec<f64>) -> Result<()> {
        let rule = self.rule;
        let (n, c) = (rule.n, rule.factor);
        let d = c.sqrt();
        let (x, h) = (self.x, self.h);
        let round = |v: f64| rule.precision.round(v);
        let smallest = c.powi(n as i32 - 1);
        if self.side == 0.0 {
            if nit == 0 {
                let steps: Vec<f64> = (0..n).map(|i| h / c.powi(i as i32)).collect();
                out.extend(steps.iter().rev().map(|s| round(x - s)));
                out.extend(steps.iter().map(|s| round(x + s)));
            } else {
                out.extend([-h, h].map(|s| round(x + s / smallest)));
            }
        } else if nit == 0 {
            out.extend((0..2 * n).map(|i| round(x + self.side * (h / d.powi(i as i32)))));
        } else {
            out.extend([h, h / d].map(|s| round(x + self.side * (s / smallest))));
        }
        Ok(())
    }

    fn update(&mut self, nit: usize, f: &[f64]) {
        let rule = self.rule;
        let n = rule.n;
        let dot = |w: &[f64], values: &mut dyn Iterator<Item = &f64>| {
            w.iter().zip(values).map(|(w, f)| w * f).sum::<f64>()
        };
        let sum = if self.side == 0.0 {
            // The new values go outside those of before.
            let half = f.len() / 2;
            let mut values = f[..half].to_vec();
            values.extend_from_slice(&self.values);
            values.extend_from_slice(&f[half..]);
            self.values = values;
            let v = &self.values;
            if nit == 0 {
                dot(&rule.central, &mut v.iter())
            } else {
                let used = v[..n].iter().chain(&v[n..n + 1]).chain(&v[v.len() - n..]);
                dot(&rule.central, &mut { used })
            }
        } else {
            self.values.extend_from_slice(f);
            let v = &self.values;
            if nit == 0 {
                dot(&rule.one_sided, &mut v.iter())
            } else {
                let used = v[..1].iter().chain(&v[v.len() - 2 * n..]);
                dot(&rule.one_sided, &mut { used })
            }
        };
        self.last = self.df;
        let df = sum / self.h;
        self.df = rule.precision.round(if self.side < 0.0 { -df } else { df });
        self.h = rule.precision.round(self.h / rule.factor);
        self.last_error = self.error;
        self.error = (self.df - self.last).abs();
    }

    fn check(&mut self, nit: usize) -> Option<i32> {
        let mut status = None;
        if self.error < self.rule.atol + self.rule.rtol * self.df.abs() {
            status = Some(CONVERGED);
        }
        if nit > 0 && status.is_none() && !(self.x.is_finite() && self.df.is_finite()) {
            self.df = f64::NAN;
            status = Some(VALUE_ERROR);
        }
        if status.is_none() && self.error > self.last_error * 10.0 {
            status = Some(ERROR_INCREASE);
        }
        status
    }
}

fn result(s: &State<One<'_>>) -> Derivative {
    Derivative {
        df: s.problem.df,
        error: s.problem.error,
        status: s.status,
        nit: s.nit,
        nfev: s.nfev,
    }
}

/// The derivative of each function at `x[i]`. `initial_step[i]` is the first step, and
/// `direction[i]` says on which side of `x[i]` the function is evaluated: on both for 0, else on
/// that of its sign. The function is first called at `x`.
pub fn derivative(
    f: &mut Batch<'_>,
    x: &[f64],
    initial_step: &[f64],
    direction: &[f64],
    options: &DerivativeOptions,
    watch: Option<&mut Watch<'_, Derivative>>,
) -> Result<Vec<Derivative>> {
    if x.len() != initial_step.len() || x.len() != direction.len() {
        return Err(Error::Value(
            "the arguments must have the same length".into(),
        ));
    }
    // The equations of the weights have `2n + 1` unknowns.
    let n = options.order.div_ceil(2);
    if n > 1000 {
        return Err(Error::Memory("order is too large".into()));
    }
    let rule = Rule::new(n, options);
    let all: Vec<usize> = (0..x.len()).collect();
    let first = evaluate(f, &all, x)?;
    let problems = (0..x.len()).map(|i| {
        let h = options.precision.round(initial_step[i]);
        let side = if direction[i] > 0.0 {
            1.0
        } else if direction[i] < 0.0 {
            -1.0
        } else {
            direction[i]
        };
        One {
            rule: &rule,
            x: x[i],
            side,
            h: if h <= 0.0 { f64::NAN } else { h },
            values: vec![first[i]],
            df: f64::NAN,
            last: f64::NAN,
            error: f64::NAN,
            last_error: f64::NAN,
        }
    });
    let mut all_states = states(problems, 1);
    let results = |s: &[State<One<'_>>]| s.iter().map(result).collect::<Vec<_>>();
    let maxiter = options.maxiter as f64;
    match watch {
        Some(watch) => {
            let mut see = |s: &[State<One<'_>>]| watch(&results(s));
            run(
                &mut all_states,
                f,
                maxiter,
                None,
                options.every,
                Some(&mut see as &mut Monitor<'_, _>),
            )?;
        }
        None => run(&mut all_states, f, maxiter, None, options.every, None)?,
    }
    Ok(results(&all_states))
}
