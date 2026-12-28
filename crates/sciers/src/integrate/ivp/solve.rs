//! From one end of an interval to the other, with events on the way.

use faer::c64;
use numers::{Array, Result};

use super::dense::{DenseOutput, OdeSolution};
use super::solver::{
    Counts, Jacobian, Method, OdeFn, OdeSolver, SolverStatus, StepOptions, System,
};
use crate::field::{Field, lend, store};
use crate::integrate::value;
use crate::optimize::{RootOptions, brentq};

/// Something to look for on the way: a zero of a function of `t` and `y`.
pub struct Event<'a> {
    /// The function.
    pub fun: &'a mut dyn FnMut(f64, &Array) -> Result<f64>,
    /// The integration ends at this zero of the function, counted from 1.
    pub terminal: Option<usize>,
    /// Only zeros where the function grows if positive, or falls if negative; all if 0.
    pub direction: f64,
}

/// How [`solve_ivp`] works.
#[derive(Default)]
pub struct IvpOptions<'a> {
    /// The method.
    pub method: Method,
    /// Where to give the solution; at the ends of the steps if nothing.
    pub t_eval: Option<Vec<f64>>,
    /// Whether to give the solution between them too.
    pub dense_output: bool,
    /// What to look for.
    pub events: Vec<Event<'a>>,
    /// Whether the function takes `y` as the columns of a matrix.
    pub vectorized: bool,
    /// The derivatives, for the implicit methods.
    pub jac: Jacobian<'a>,
    /// How long the steps are.
    pub steps: StepOptions,
}

/// How [`solve_ivp`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IvpStatus {
    /// At the end of the interval.
    Finished,
    /// At an event.
    Event,
    /// A step had to be shorter than the distance between numbers.
    Failed,
}

/// The result of [`solve_ivp`].
#[derive(Clone, Debug)]
pub struct IvpResult {
    /// Where the solution is given.
    pub t: Vec<f64>,
    /// The solution there, in columns.
    pub y: Array,
    /// The solution between them, if asked for. There is none if the first step failed.
    pub sol: Option<OdeSolution>,
    /// Where each event was.
    pub t_events: Vec<Vec<f64>>,
    /// The solution there, in rows.
    pub y_events: Vec<Array>,
    /// How much work was done.
    pub counts: Counts,
    /// How it ended.
    pub status: IvpStatus,
}

/// The matrix with these arrays of `n` rows (or of one column) side by side.
fn beside(parts: &[Array], n: usize, complex: bool) -> Result<Array> {
    fn join<T: Field>(parts: &[Array], n: usize) -> Result<Array> {
        let mut width = 0;
        let mut loaded = Vec::with_capacity(parts.len());
        for p in parts {
            let k = p.shape().get(1).copied().unwrap_or(1);
            width += k;
            loaded.push((k, lend::<T>(p, p.shape())?));
        }
        let mut out = Vec::with_capacity(n * width);
        for i in 0..n {
            for (k, p) in &loaded {
                out.extend_from_slice(&p[i * k..(i + 1) * k]);
            }
        }
        store(out, &[n, width])
    }
    if complex {
        join::<c64>(parts, n)
    } else {
        join::<f64>(parts, n)
    }
}

/// Whether the function went through zero in the direction asked for.
fn crossed(before: f64, after: f64, direction: f64) -> bool {
    let up = before <= 0.0 && after >= 0.0;
    let down = before >= 0.0 && after <= 0.0;
    (up && direction >= 0.0) || (down && direction <= 0.0)
}

fn check(t_eval: &[f64], t0: f64, tf: f64) -> Result<()> {
    let (low, high) = (t0.min(tf), t0.max(tf));
    if t_eval.iter().any(|&t| t < low || t > high) {
        return Err(value("Values in `t_eval` are not within `t_span`."));
    }
    let wrong = |w: &[f64]| (tf > t0 && w[1] <= w[0]) || (tf < t0 && w[1] >= w[0]);
    if t_eval.windows(2).any(wrong) {
        return Err(value("Values in `t_eval` are not properly sorted."));
    }
    Ok(())
}

/// `scipy.integrate.solve_ivp`: solves `y' = fun(t, y)` from `y(t0) = y0` to the other end of
/// `span`.
pub fn solve_ivp<'a>(
    fun: OdeFn<'a>,
    span: (f64, f64),
    y0: &Array,
    options: IvpOptions<'a>,
) -> Result<IvpResult> {
    let IvpOptions {
        method,
        t_eval,
        dense_output,
        mut events,
        vectorized,
        jac,
        steps,
    } = options;
    let (t0, tf) = span;
    if let Some(t) = &t_eval {
        check(t, t0, tf)?;
    }
    let mut system = System {
        fun,
        jac,
        vectorized,
    };
    let mut solver = OdeSolver::new(&mut system, method, t0, y0, tf, &steps)?;
    let direction = solver.direction();
    let (n, complex) = (y0.len(), y0.dtype().is_complex());

    let mut ends = vec![t0];
    let mut inside: Vec<DenseOutput> = Vec::new();
    let (mut ts, mut ys) = match t_eval {
        None => (vec![t0], vec![y0.clone()]),
        Some(_) => (Vec::new(), Vec::new()),
    };
    let mut evaluated = 0;
    let mut g = Vec::with_capacity(events.len());
    for e in &mut events {
        g.push((e.fun)(t0, y0)?);
    }
    let mut counts = vec![0; events.len()];
    let mut t_events = vec![Vec::new(); events.len()];
    let mut y_events = vec![Vec::new(); events.len()];

    let mut status = None;
    while status.is_none() {
        match solver.step(&mut system)? {
            SolverStatus::Running => {}
            SolverStatus::Finished => status = Some(IvpStatus::Finished),
            SolverStatus::Failed => {
                status = Some(IvpStatus::Failed);
                break;
            }
        }
        let t_old = solver.t_old().expect("a step was made");
        let (mut t, mut y) = (solver.t(), solver.y());
        let mut sol = None;
        if dense_output {
            let s = solver.dense_output(&mut system)?;
            inside.push(s.clone());
            sol = Some(s);
        }

        let mut active = Vec::new();
        for (i, e) in events.iter_mut().enumerate() {
            let new = (e.fun)(t, &y)?;
            if crossed(g[i], new, e.direction) {
                active.push(i);
                counts[i] += 1;
            }
            g[i] = new;
        }
        if !active.is_empty() {
            let s = match &sol {
                Some(s) => s.clone(),
                None => solver.dense_output(&mut system)?,
            };
            let mut roots = Vec::with_capacity(active.len());
            for i in active {
                let fun = &mut events[i].fun;
                let options = RootOptions {
                    xtol: 4.0 * f64::EPSILON,
                    rtol: 4.0 * f64::EPSILON,
                    ..Default::default()
                };
                let root = brentq(&mut |t| fun(t, &s.at(t)?), t_old, t, options)?.root;
                roots.push((i, root));
            }
            let ends_it =
                |&(i, _): &(usize, f64)| events[i].terminal.is_some_and(|k| counts[i] >= k);
            if roots.iter().any(ends_it) {
                roots.sort_by(|a, b| (direction * a.1).total_cmp(&(direction * b.1)));
                let first = roots.iter().position(ends_it).expect("there is one");
                roots.truncate(first + 1);
                status = Some(IvpStatus::Event);
                t = roots[first].1;
                y = s.at(t)?;
            }
            for (i, root) in roots {
                t_events[i].push(root);
                y_events[i].push(s.at(root)?);
            }
            sol = Some(s);
        }

        match &t_eval {
            None => {
                if ts.len() > 1 && ts[ts.len() - 1] == t && dense_output {
                    // Nothing new: an event at the start of the step ended it.
                    inside.pop();
                } else {
                    ts.push(t);
                    ys.push(y);
                    ends.push(t);
                }
            }
            Some(at) => {
                let more = at[evaluated..].partition_point(|&x| direction * (x - t) <= 0.0);
                if more > 0 {
                    let now = &at[evaluated..evaluated + more];
                    let s = match sol {
                        Some(s) => s,
                        None => solver.dense_output(&mut system)?,
                    };
                    ts.extend_from_slice(now);
                    ys.push(s.at_each(now)?);
                    evaluated += more;
                }
                ends.push(t);
            }
        }
    }

    let sol = if inside.is_empty() {
        None
    } else {
        Some(OdeSolution::new(
            ends,
            inside,
            matches!(method, Method::Bdf | Method::Lsoda),
        )?)
    };
    let rows =
        |found: Vec<Array>| -> Result<Array> { beside(&found, n, complex)?.permute(&[1, 0]) };
    Ok(IvpResult {
        t: ts,
        y: beside(&ys, n, complex)?,
        sol,
        t_events,
        y_events: y_events.into_iter().map(rows).collect::<Result<_>>()?,
        counts: solver.counts(),
        status: status.expect("the loop ended"),
    })
}
