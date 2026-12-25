//! `minimize(method="COBYQA")`: the derivative-free trust-region SQP method of T. M. Ragonneau and Z. Zhang, after
//! `cobyqa` as SciPy has it (`main.py`, `framework.py` and `problem.py`).

use std::collections::HashMap;

use numers::{Array, Error, Result};

use super::cobyqa_model::{Interpolation, Models, Quadratic, Values};
use super::cobyqa_step as subsolver;
use super::cobyqa_step::{larger, least, rows_dot};
use super::vector::{array, dot, elements, norm, step, value};
use super::{Bounds, Callback, LinearMethod, LinearOptions, ScalarFn, VectorFn, lsq_linear};

const EPS: f64 = f64::EPSILON;
const TINY: f64 = f64::MIN_POSITIVE;
/// Values are cut off here, `2^100`.
const BARRIER: f64 = 1.2676506002282294e30;

/// `lower <= fun(x) <= upper`; limits of one element hold for each value of `fun`.
pub struct NonlinearInterval<'a> {
    /// The values that are limited.
    pub fun: VectorFn<'a>,
    /// Their least values.
    pub lower: Vec<f64>,
    /// Their greatest values.
    pub upper: Vec<f64>,
}

/// `lower <= a @ x <= upper`
#[derive(Clone, Debug, Default)]
pub struct LinearIntervals {
    /// One row for each constraint.
    pub a: Vec<Vec<f64>>,
    /// Their least values.
    pub lower: Vec<f64>,
    /// Their greatest values.
    pub upper: Vec<f64>,
}

/// The settings of [`cobyqa`].
#[derive(Clone, Copy, Debug)]
pub struct CobyqaOptions {
    /// The first radius of the trust region.
    pub rhobeg: f64,
    /// The last one.
    pub rhoend: f64,
    /// Calls of the function; `500 n` by default.
    pub maxfev: Option<usize>,
    /// Iterations; `1000 n` by default.
    pub maxiter: Option<usize>,
    /// Stop when a feasible point has a value this small.
    pub target: f64,
    /// The violation of constraints that is taken as none.
    pub feasibility_tol: f64,
    /// Work with variables scaled to `[-1, 1]`, where all bounds are finite.
    pub scale: bool,
}

impl Default for CobyqaOptions {
    fn default() -> Self {
        CobyqaOptions {
            rhobeg: 1.0,
            rhoend: 1e-6,
            maxfev: None,
            maxiter: None,
            target: f64::NEG_INFINITY,
            feasibility_tol: 1e-8,
            scale: false,
        }
    }
}

/// Why [`cobyqa`] stopped. The numbers are those of COBYQA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CobyqaStatus {
    /// The trust region has its last radius.
    RadiusReached = 0,
    /// `target` is reached.
    Target = 1,
    /// The bounds fix all the variables.
    Fixed = 2,
    /// The callback said so.
    Stopped = 3,
    /// A point that satisfies the constraints of a problem without a function.
    Feasible = 4,
    /// `maxfev` calls are made.
    MaxEvaluations = 5,
    /// `maxiter` iterations are made.
    MaxIterations = 6,
    /// No point is in the bounds.
    Infeasible = -1,
    /// The linear algebra failed.
    LinearAlgebra = -2,
}

/// The result of [`cobyqa`].
#[derive(Clone, Debug)]
pub struct Cobyqa {
    /// The best point.
    pub x: Array,
    /// The function there.
    pub fun: f64,
    /// The greatest violation of a constraint there.
    pub violation: f64,
    /// Calls of the function.
    pub nfev: usize,
    /// Iterations.
    pub nit: usize,
    /// Why it stopped.
    pub status: CobyqaStatus,
    /// Whether that is a success.
    pub success: bool,
}

/// What ends the run before its time.
enum Stop {
    Status(CobyqaStatus),
    Error(Error),
}

impl From<Error> for Stop {
    fn from(e: Error) -> Self {
        Stop::Error(e)
    }
}

type Run<T> = std::result::Result<T, Stop>;

/// An operation of linear algebra that failed ends the run.
fn solved<T>(r: Option<T>) -> Run<T> {
    r.ok_or(Stop::Status(CobyqaStatus::LinearAlgebra))
}

/// The tolerance relative to the sizes of these arrays.
fn tolerance(arrays: &[&[f64]]) -> f64 {
    let size = arrays.iter().map(|a| a.len()).max().unwrap_or(0);
    let weight = arrays
        .iter()
        .flat_map(|a| a.iter())
        .filter(|v| v.is_finite())
        .fold(1.0f64, |m, v| m.max(v.abs()));
    10.0 * EPS * (size.max(1) as f64) * weight
}

/// `a_ub @ x <= b_ub` and `a_eq @ x = b_eq`.
#[derive(Default)]
struct Linear {
    a_ub: Vec<Vec<f64>>,
    b_ub: Vec<f64>,
    a_eq: Vec<Vec<f64>>,
    b_eq: Vec<f64>,
}

impl Linear {
    fn new(constraints: &[LinearIntervals]) -> Linear {
        let mut out = Linear::default();
        for c in constraints {
            let tol = tolerance(&[&c.lower, &c.upper]);
            let clean = |a: &[f64]| -> Vec<f64> {
                a.iter()
                    .map(|&v| if v.is_nan() { 0.0 } else { v })
                    .collect()
            };
            let equal = |i: usize| (c.upper[i] - c.lower[i]).abs() <= tol;
            let m = c.a.len();
            for i in (0..m).filter(|&i| equal(i)) {
                let b = 0.5 * (c.lower[i] + c.upper[i]);
                if !b.is_nan() {
                    out.a_eq.push(clean(&c.a[i]));
                    out.b_eq.push(b);
                }
            }
            for i in (0..m).filter(|&i| !equal(i) && c.upper[i].is_finite()) {
                out.a_ub.push(clean(&c.a[i]));
                out.b_ub.push(c.upper[i]);
            }
            for i in (0..m).filter(|&i| !equal(i) && c.lower[i].is_finite()) {
                out.a_ub.push(clean(&c.a[i]).iter().map(|v| -v).collect());
                out.b_ub.push(-c.lower[i]);
            }
        }
        out
    }

    /// The constraints on the variables `free`, the others held at `held`, with `x = shift + factor * y`.
    fn reduced(
        &self,
        free: &[usize],
        held: &[Option<f64>],
        factor: &[f64],
        shift: &[f64],
    ) -> Linear {
        let part = |a: &[Vec<f64>], b: &[f64]| {
            let mut rows = Vec::new();
            let mut sides = Vec::new();
            for (a, &b) in a.iter().zip(b) {
                let fixed: f64 = a
                    .iter()
                    .zip(held)
                    .map(|(a, h)| h.map_or(0.0, |h| a * h))
                    .sum();
                let along: Vec<f64> = free.iter().map(|&i| a[i]).collect();
                let b = b - fixed - dot(&along, shift);
                if b.is_finite() {
                    rows.push(along.iter().zip(factor).map(|(a, f)| a * f).collect());
                    sides.push(b);
                }
            }
            (rows, sides)
        };
        let (a_ub, b_ub) = part(&self.a_ub, &self.b_ub);
        let (a_eq, b_eq) = part(&self.a_eq, &self.b_eq);
        Linear {
            a_ub,
            b_ub,
            a_eq,
            b_eq,
        }
    }
}

/// How the values of one nonlinear constraint are split into `ub <= 0` and `eq = 0`.
struct Split {
    lower: Vec<f64>,
    upper: Vec<f64>,
    equal: Vec<bool>,
}

fn broadcast(v: &[f64], m: usize) -> Result<Vec<f64>> {
    match v.len() {
        1 => Ok(vec![v[0]; m]),
        len if len == m => Ok(v.to_vec()),
        _ => Err(value(
            "The limits of a constraint and its values have different sizes.",
        )),
    }
}

/// The problem in the variables that the bounds leave free, scaled.
struct Problem<'p, 'a, 'f, 'c> {
    fun: ScalarFn<'f>,
    nonlinear: &'p mut [NonlinearInterval<'a>],
    callback: Option<Callback<'c>>,
    linear: Linear,
    xl: Vec<f64>,
    xu: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    held: Vec<Option<f64>>,
    factor: Vec<f64>,
    shift: Vec<f64>,
    splits: Vec<Split>,
    /// The values of the constraints at the points where they have been asked for.
    // ponytail: kept for the whole run; drop all but the interpolation points if memory matters.
    seen: HashMap<Vec<u64>, Vec<Vec<f64>>>,
    /// The points that no other beats in both, as `(fun, violation, x)`.
    filter: Vec<(f64, f64, Vec<f64>)>,
    feasibility_tol: f64,
    infeasible: bool,
    nfev: usize,
}

impl Problem<'_, '_, '_, '_> {
    fn n(&self) -> usize {
        self.xl.len()
    }

    /// All the variables, from the free ones.
    fn whole(&self, x: &[f64]) -> Vec<f64> {
        let mut free = x
            .iter()
            .zip(&self.factor)
            .zip(&self.shift)
            .map(|((x, f), s)| x * f + s);
        self.held
            .iter()
            .enumerate()
            .map(|(i, h)| {
                let v = h.unwrap_or_else(|| free.next().expect("one for each free variable"));
                match self.infeasible {
                    false if !v.is_nan() => v.max(self.lower[i]).min(self.upper[i]),
                    _ => v,
                }
            })
            .collect()
    }

    fn constraint_values(&mut self, whole: &[f64]) -> Result<Vec<Vec<f64>>> {
        if self.nonlinear.is_empty() {
            return Ok(Vec::new());
        }
        let key: Vec<u64> = whole.iter().map(|v| v.to_bits()).collect();
        if let Some(values) = self.seen.get(&key) {
            return Ok(values.clone());
        }
        let x = array(whole);
        let mut all = Vec::with_capacity(self.nonlinear.len());
        for c in self.nonlinear.iter_mut() {
            all.push(elements(&(c.fun)(&x)?)?);
        }
        if self.splits.is_empty() {
            for (c, v) in self.nonlinear.iter().zip(&all) {
                let (lower, upper) = (broadcast(&c.lower, v.len())?, broadcast(&c.upper, v.len())?);
                let tol = tolerance(&[&lower, &upper]);
                let equal = lower
                    .iter()
                    .zip(&upper)
                    .map(|(l, u)| (u - l).abs() <= tol)
                    .collect();
                self.splits.push(Split {
                    lower,
                    upper,
                    equal,
                });
            }
        }
        if all
            .iter()
            .zip(&self.splits)
            .any(|(v, s)| v.len() != s.lower.len())
        {
            return Err(value(
                "The constraint function gives results of different sizes.",
            ));
        }
        self.seen.insert(key, all.clone());
        Ok(all)
    }

    /// `(ub, eq)` of the values of the constraints.
    fn split(&self, values: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
        let (mut ub, mut eq) = (Vec::new(), Vec::new());
        for (v, s) in values.iter().zip(&self.splits) {
            let m = v.len();
            ub.extend(
                (0..m)
                    .filter(|&i| !s.equal[i] && s.lower[i] > f64::NEG_INFINITY)
                    .map(|i| s.lower[i] - v[i]),
            );
            ub.extend(
                (0..m)
                    .filter(|&i| !s.equal[i] && s.upper[i] < f64::INFINITY)
                    .map(|i| v[i] - s.upper[i]),
            );
            eq.extend(
                (0..m)
                    .filter(|&i| s.equal[i])
                    .map(|i| v[i] - 0.5 * (s.upper[i] + s.lower[i])),
            );
        }
        (ub, eq)
    }

    /// By how much each constraint is violated at `x`.
    fn violations(&mut self, x: &[f64]) -> Result<Vec<f64>> {
        let mut out = Vec::new();
        if self.infeasible {
            out.extend(
                (0..x.len())
                    .map(|i| larger(self.xl[i] - x[i], 0.0) + larger(x[i] - self.xu[i], 0.0)),
            );
        }
        let l = &self.linear;
        out.extend(
            l.a_ub
                .iter()
                .zip(&l.b_ub)
                .map(|(a, b)| larger(dot(a, x) - b, 0.0)),
        );
        out.extend(
            l.a_eq
                .iter()
                .zip(&l.b_eq)
                .map(|(a, b)| (dot(a, x) - b).abs()),
        );
        let whole = self.whole(x);
        let values = self.constraint_values(&whole)?;
        for (v, s) in values.iter().zip(&self.splits) {
            out.extend(
                (0..v.len())
                    .map(|i| larger(s.lower[i] - v[i], 0.0) + larger(v[i] - s.upper[i], 0.0)),
            );
        }
        Ok(out)
    }

    fn violation(&mut self, x: &[f64]) -> Result<f64> {
        Ok(self.violations(x)?.into_iter().fold(0.0, larger))
    }

    /// The values at `x`, which goes into the filter and to the callback.
    fn eval(&mut self, x: &[f64], penalty: f64) -> Run<Values> {
        let whole = self.whole(x);
        let f = (self.fun)(&array(&whole))?;
        self.nfev += 1;
        let values = self.constraint_values(&whole)?;
        let (mut ub, mut eq) = self.split(&values);
        let cv = self.violation(x)?;
        self.filtered(x, f, cv);
        if self.callback.is_some() {
            let (best, fun, _) = self.best(penalty)?;
            let best = array(&self.whole(&best));
            if let Some(callback) = &mut self.callback
                && callback(&best, fun)?
            {
                return Err(Stop::Status(CobyqaStatus::Stopped));
            }
        }
        let cut = |v: f64| {
            if v.is_nan() {
                BARRIER
            } else {
                v.clamp(-BARRIER, BARRIER)
            }
        };
        ub.iter_mut().for_each(|v| *v = cut(*v));
        eq.iter_mut().for_each(|v| *v = cut(*v));
        Ok(Values {
            fun: cut(f),
            ub,
            eq,
        })
    }

    fn filtered(&mut self, x: &[f64], f: f64, cv: f64) {
        let include = if f.is_nan() && cv.is_nan() {
            self.filter.is_empty()
        } else if f.is_nan() {
            self.filter
                .iter()
                .all(|&(g, c, _)| g.is_nan() && cv < c || c.is_nan())
        } else if cv.is_nan() {
            self.filter
                .iter()
                .all(|&(g, c, _)| c.is_nan() && f < g || g.is_nan())
        } else {
            self.filter.iter().all(|&(g, c, _)| f < g || cv < c)
        };
        if !include {
            return;
        }
        self.filter.retain(|&(g, c, _)| {
            !if f.is_nan() {
                g.is_nan()
            } else if cv.is_nan() {
                c.is_nan()
            } else {
                g.is_nan() || c.is_nan() || (f <= g && cv <= c)
            }
        });
        self.filter.push((f, cv, x.to_vec()));
    }

    /// The point to return, `(x, fun, violation)`.
    fn best(&mut self, penalty: f64) -> Run<(Vec<f64>, f64, f64)> {
        if self.filter.is_empty() {
            let x0 = vec![0.0; self.n()];
            self.eval(&x0, 0.0)?;
        }
        let p = &self.filter;
        let n = p.len();
        let least = |values: &mut dyn Iterator<Item = f64>| {
            values.filter(|v| !v.is_nan()).fold(f64::INFINITY, f64::min)
        };
        let last = |keep: &[bool]| keep.iter().rposition(|&k| k).unwrap_or(n - 1);
        let feasible: Vec<bool> = p.iter().map(|p| p.1 <= self.feasibility_tol).collect();
        let i = if p.iter().any(|p| p.1.is_finite()) {
            if (0..n).any(|i| feasible[i] && !p[i].0.is_nan()) {
                let f = least(&mut (0..n).filter(|&i| feasible[i]).map(|i| p[i].0));
                let mut keep: Vec<bool> = (0..n).map(|i| feasible[i] && p[i].0 <= f).collect();
                if keep.iter().filter(|&&k| k).count() > 1 {
                    let c = least(&mut (0..n).filter(|&i| keep[i]).map(|i| p[i].1));
                    (0..n).for_each(|i| keep[i] &= p[i].1 <= c);
                }
                last(&keep)
            } else if feasible.iter().any(|&f| f) {
                last(&feasible)
            } else {
                let merit: Vec<f64> = p
                    .iter()
                    .map(|p| {
                        if p.1.is_finite() {
                            p.0 + penalty * p.1
                        } else {
                            f64::NAN
                        }
                    })
                    .collect();
                if merit.iter().all(|m| m.is_nan()) {
                    let c = least(&mut p.iter().map(|p| p.1));
                    last(&p.iter().map(|p| p.1 <= c).collect::<Vec<_>>())
                } else {
                    let m = least(&mut merit.iter().copied());
                    let mut keep: Vec<bool> = merit.iter().map(|&v| v <= m).collect();
                    for of in [
                        |p: &(f64, f64, Vec<f64>)| p.1,
                        |p: &(f64, f64, Vec<f64>)| p.0,
                    ] {
                        if keep.iter().filter(|&&k| k).count() > 1 {
                            let low = least(&mut (0..n).filter(|&i| keep[i]).map(|i| of(&p[i])));
                            (0..n).for_each(|i| keep[i] &= of(&p[i]) <= low);
                        }
                    }
                    last(&keep)
                }
            }
        } else if !p.iter().all(|p| p.0.is_nan()) {
            let f = least(&mut p.iter().map(|p| p.0));
            last(&p.iter().map(|p| p.0 <= f).collect::<Vec<_>>())
        } else {
            n - 1
        };
        let (f, cv, x) = &p[i];
        let x = match self.infeasible {
            true => x.clone(),
            false => (0..x.len())
                .map(|i| x[i].max(self.xl[i]).min(self.xu[i]))
                .collect(),
        };
        Ok((x, *f, *cv))
    }
}

/// The constraints linearized at the best point: `aub @ s <= bub` and `aeq @ s = beq`.
struct Linearized {
    aub: Vec<Vec<f64>>,
    bub: Vec<f64>,
    aeq: Vec<Vec<f64>>,
    beq: Vec<f64>,
}

/// The state of the method: the models, the penalty of the merit function, the multipliers and the two radii.
struct TrustRegion {
    models: Models,
    penalty: f64,
    best: usize,
    /// Of the linear inequalities and equalities, then of the nonlinear ones.
    multipliers: [Vec<f64>; 4],
    resolution: f64,
    radius: f64,
    rhoend: f64,
}

impl TrustRegion {
    fn x_best(&self) -> Vec<f64> {
        self.models.at.point(self.best)
    }

    fn set_radius(&mut self, radius: f64) {
        self.radius = if radius <= 1.4 * self.resolution {
            self.resolution
        } else {
            radius
        };
    }

    fn lag_hess_prod(&self, v: &[f64]) -> Vec<f64> {
        let m = &self.models;
        let mut out = m.fun.hess_prod(v, &m.at);
        let parts =
            m.ub.iter()
                .zip(&self.multipliers[2])
                .chain(m.eq.iter().zip(&self.multipliers[3]));
        for (model, &weight) in parts {
            if weight != 0.0 {
                out = step(&out, weight, &model.hess_prod(v, &m.at));
            }
        }
        out
    }

    fn linearized(&self, pb: &Problem, x: &[f64]) -> Linearized {
        let m = &self.models;
        let l = &pb.linear;
        let sides = |a: &[Vec<f64>], b: &[f64], model: Vec<f64>| {
            let linear = a.iter().zip(b).map(|(a, b)| b - dot(a, x));
            linear.chain(model.into_iter().map(|v| -v)).collect()
        };
        Linearized {
            aub: l.a_ub.iter().cloned().chain(m.ub_gradients(x)).collect(),
            bub: sides(&l.a_ub, &l.b_ub, m.ub(x)),
            aeq: l.a_eq.iter().cloned().chain(m.eq_gradients(x)).collect(),
            beq: sides(&l.a_eq, &l.b_eq, m.eq(x)),
        }
    }

    /// The bounds as limits of a step from `x`.
    fn limits(pb: &Problem, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        (step(&pb.xl, -1.0, x), step(&pb.xu, -1.0, x))
    }

    /// The normal step, which lowers the violation, and the tangential one.
    fn trust_step(&self, pb: &Problem) -> Run<(Vec<f64>, Vec<f64>)> {
        let x = self.x_best();
        let c = self.linearized(pb, &x);
        let (xl, xu) = Self::limits(pb, &x);
        let normal = solved(subsolver::normal(
            &c.aub,
            &c.bub,
            &c.aeq,
            &c.beq,
            &xl,
            &xu,
            0.8 * self.radius,
        ))?;
        let radius = (self.radius * self.radius - dot(&normal, &normal)).sqrt();
        let xl = step(&xl, -1.0, &normal);
        let xu = step(&xu, -1.0, &normal);
        let along = rows_dot(&c.aub, &normal);
        let bub: Vec<f64> = c
            .bub
            .iter()
            .zip(&along)
            .map(|(b, a)| larger(b - a, 0.0))
            .collect();
        let gradient = step(
            &self.models.fun.gradient(&x, &self.models.at),
            1.0,
            &self.lag_hess_prod(&normal),
        );
        let hess = |v: &[f64]| self.lag_hess_prod(v);
        let tangential = if c.aub.is_empty() && c.aeq.is_empty() {
            subsolver::tangential(&gradient, &hess, &xl, &xu, radius)
        } else {
            solved(subsolver::constrained_tangential(
                &gradient, &hess, &xl, &xu, &c.aub, &bub, &c.aeq, radius,
            ))?
        };
        Ok((normal, tangential))
    }

    /// A step that keeps the interpolation points well placed, for the point `k` to be replaced.
    fn geometry_step(&self, pb: &Problem, k: usize) -> Run<Vec<f64>> {
        let at = &self.models.at;
        let count = at.count();
        let unit: Vec<f64> = (0..count).map(|i| f64::from(u8::from(i == k))).collect();
        let lagrange = solved(Quadratic::new(at, &unit))?;
        let x = self.x_best();
        let gradient = lagrange.gradient(&x, at);
        let (xl, xu) = Self::limits(pb, &x);
        let curv = |v: &[f64]| lagrange.curvature(v, at);
        let sigma_of = |s: &[f64]| -> Run<f64> {
            Ok(solved(self.models.determinants(&step(&x, 1.0, s), Some(k)))?[0])
        };
        let mut chosen = subsolver::cauchy_geometry(&gradient, &curv, &xl, &xu, self.radius);
        let mut sigma = sigma_of(&chosen)?;
        let offsets = at.offsets();
        let mut from_best: Vec<Vec<f64>> = offsets
            .iter()
            .map(|p| step(p, -1.0, &offsets[self.best]))
            .collect();
        from_best.swap(0, self.best);
        let other =
            subsolver::spider_geometry(&gradient, &curv, &from_best[1..], &xl, &xu, self.radius);
        let other_sigma = sigma_of(&other)?;
        if other_sigma.abs() > sigma.abs() {
            chosen = other;
            sigma = other_sigma;
        }
        let c = self.linearized(pb, &x);
        if c.aub.is_empty() && c.aeq.is_empty() {
            return Ok(chosen);
        }
        let n = pb.n();
        let bound_tol = tolerance(&[&xl, &xu]);
        let row_tol = tolerance(&[&c.bub]);
        let free_xl: Vec<bool> = xl.iter().map(|&v| v <= -bound_tol).collect();
        let free_xu: Vec<bool> = xu.iter().map(|&v| v >= bound_tol).collect();
        let free_ub: Vec<bool> = c.bub.iter().map(|&v| v >= row_tol).collect();
        let (active, q) = solved(subsolver::tangential_basis(
            &c.aub, &c.aeq, &free_xl, &free_xu, &free_ub,
        ))?;
        let mut projected = vec![0.0; n];
        for column in &q[active..] {
            projected = step(&projected, dot(column, &gradient), column);
        }
        let length = norm(&projected);
        if !(0 < active && active < n && length > TINY * self.radius) {
            return Ok(chosen);
        }
        let mut s: Vec<f64> = projected.iter().map(|v| self.radius / length * v).collect();
        if curv(&s) < 0.0 {
            s.iter_mut().for_each(|v| *v = -*v);
        }
        let mut worst = 0.0;
        for i in 0..n {
            worst = larger(larger(worst, xl[i] - s[i]), s[i] - xu[i]);
        }
        for (a, b) in c.aub.iter().zip(&c.bub) {
            worst = larger(worst, dot(a, &s) - b);
        }
        for (a, b) in c.aeq.iter().zip(&c.beq) {
            worst = larger(worst, (dot(a, &s) - b).abs());
        }
        let mut tol = 0.0;
        for i in 0..n {
            if !free_xl[i] || !free_xu[i] {
                tol = larger(tol, s[i].abs());
            }
        }
        for (a, _) in c.aub.iter().zip(&free_ub).filter(|p| !p.1) {
            tol = larger(tol, dot(a, &s).abs());
        }
        let tol = (10.0 * tol).min(0.01 * norm(&s));
        if worst <= tol && sigma_of(&s)?.abs() >= 0.1 * sigma.abs() {
            chosen = (0..n).map(|i| s[i].max(xl[i]).min(xu[i])).collect();
        }
        Ok(chosen)
    }

    fn correction_step(&self, pb: &Problem, trial: &[f64]) -> Run<Vec<f64>> {
        let x = self.x_best();
        let c = self.linearized(pb, &x);
        let (xl, xu) = Self::limits(pb, &x);
        solved(subsolver::normal(
            &c.aub,
            &c.bub,
            &c.aeq,
            &c.beq,
            &xl,
            &xu,
            norm(trial),
        ))
    }

    /// `fun` plus the penalty times the violation of the constraints at `x`.
    fn merit(&self, pb: &mut Problem, x: &[f64], fun: f64) -> Result<f64> {
        if self.penalty > 0.0 {
            let violations = pb.violations(x)?;
            if violations.iter().any(|&v| v != 0.0) {
                return Ok(fun + self.penalty * norm(&violations));
            }
        }
        Ok(fun)
    }

    fn set_best(&mut self, pb: &mut Problem) -> Result<()> {
        let count = self.models.at.count();
        let mut best = self.best;
        let x = self.models.at.point(best);
        let mut merit = self.merit(pb, &x, self.models.values[best].fun)?;
        let mut violation = pb.violation(&x)?;
        let n = self.models.at.n();
        let tol = 10.0 * EPS * n.max(count) as f64 * merit.abs().max(1.0);
        for k in 0..count {
            if k != self.best {
                let x = self.models.at.point(k);
                let m = self.merit(pb, &x, self.models.values[k].fun)?;
                let r = pb.violation(&x)?;
                if m < merit || (m < merit + tol && r < violation) {
                    (best, merit, violation) = (k, m, r);
                }
            }
        }
        self.best = best;
        Ok(())
    }

    /// The change that the models of the constraints and of the function predict for `trial`.
    fn model_value(&self, trial: &[f64]) -> f64 {
        let x = self.x_best();
        let gradient = self.models.fun.gradient(&x, &self.models.at);
        let mixed = step(&gradient, 0.5, &self.lag_hess_prod(trial));
        dot(trial, &mixed)
    }

    fn reduction_ratio(&self, pb: &mut Problem, trial: &[f64], new: &Values) -> Result<f64> {
        let x = self.x_best();
        let x_new = step(&x, 1.0, trial);
        let old = self.merit(pb, &x, self.models.values[self.best].fun)?;
        let after = self.merit(pb, &x_new, new.fun)?;
        let model_old = self.merit(pb, &x, 0.0)?;
        let model_new = self.merit(pb, &x_new, self.model_value(trial))?;
        Ok(
            if (model_old - model_new).abs() > TINY * (old - after).abs() {
                (old - after) / (model_old - model_new).abs()
            } else {
                -1.0
            },
        )
    }

    /// Raise the penalty if the step asks for it; whether the best point stays the best.
    fn increase_penalty(&mut self, pb: &mut Problem, trial: &[f64]) -> Result<bool> {
        let x = self.x_best();
        let c = self.linearized(pb, &x);
        let before: Vec<f64> = c
            .bub
            .iter()
            .map(|&b| larger(0.0, -b))
            .chain(c.beq.iter().copied())
            .collect();
        let after: Vec<f64> = rows_dot(&c.aub, trial)
            .iter()
            .zip(&c.bub)
            .map(|(a, b)| larger(0.0, a - b))
            .chain(
                rows_dot(&c.aeq, trial)
                    .iter()
                    .zip(&c.beq)
                    .map(|(a, b)| a - b),
            )
            .collect();
        let gain = larger(norm(&before) - norm(&after), 0.0);
        let sqp = self.model_value(trial);
        let all: Vec<f64> = self.multipliers.concat();
        let mut threshold = norm(&all);
        if gain.abs() > TINY * sqp.abs() {
            threshold = threshold.max(sqp / gain);
        }
        let saved = self.best;
        if self.penalty <= 1.5 * threshold {
            self.penalty = (2.0 * threshold).max(1.0);
            self.set_best(pb)?;
        }
        Ok(saved == self.best)
    }

    /// The least penalty that keeps the merit function sensible over the interpolation points.
    fn low_penalty(&self, pb: &Problem) -> f64 {
        let count = self.models.at.count();
        let points: Vec<Vec<f64>> = (0..count).map(|k| self.models.at.point(k)).collect();
        let l = &pb.linear;
        let values = &self.models.values;
        let mut columns: Vec<Vec<f64>> = Vec::new();
        for (a, b) in l.a_ub.iter().zip(&l.b_ub) {
            columns.push(points.iter().map(|x| dot(x, a) - b).collect());
        }
        columns.extend((0..values[0].ub.len()).map(|i| values.iter().map(|v| v.ub[i]).collect()));
        let mut equal: Vec<Vec<f64>> = l
            .a_eq
            .iter()
            .zip(&l.b_eq)
            .map(|(a, b)| points.iter().map(|x| dot(x, a) - b).collect())
            .collect();
        equal.extend((0..values[0].eq.len()).map(|i| values.iter().map(|v| v.eq[i]).collect()));
        let negated: Vec<Vec<f64>> = equal
            .iter()
            .map(|c| c.iter().map(|v| -v).collect())
            .collect();
        columns.extend(equal);
        columns.extend(negated);
        let low = |v: &[f64]| {
            v.iter()
                .copied()
                .filter(|v| !v.is_nan())
                .fold(f64::INFINITY, f64::min)
        };
        let high = |v: &[f64]| {
            v.iter()
                .copied()
                .filter(|v| !v.is_nan())
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let spreads: Vec<f64> = columns
            .iter()
            .map(|c| (low(c), high(c)))
            .filter(|(least, most)| *least < 2.0 * most)
            .map(|(least, most)| most - least.min(0.0))
            .collect();
        if spreads.is_empty() {
            return 0.0;
        }
        let f: Vec<f64> = values.iter().map(|v| v.fun).collect();
        let range = high(&f) - low(&f);
        let spread = least(&spreads, f64::INFINITY);
        if spread > TINY * range {
            range / spread
        } else {
            f64::INFINITY
        }
    }

    fn update_radius(&mut self, trial: &[f64], ratio: f64) {
        let length = norm(trial);
        let radius = if ratio <= 0.1 {
            0.5 * self.radius
        } else if ratio <= 0.7 {
            (0.5 * self.radius).max(length)
        } else {
            (2f64.sqrt() * self.radius).min((0.5 * self.radius).max(2.0 * length))
        };
        self.set_radius(radius);
    }

    fn enhance_resolution(&mut self) {
        let end = self.rhoend;
        self.resolution = if 250.0 * end < self.resolution {
            0.1 * self.resolution
        } else if 16.0 * end < self.resolution {
            (self.resolution * end).sqrt()
        } else {
            end
        };
        self.radius = (0.5 * self.radius).max(self.resolution);
    }

    /// The Lagrange multipliers at `x`, by least squares on the active constraints.
    fn set_multipliers(&mut self, pb: &Problem, x: &[f64]) -> Run<()> {
        let n = pb.n();
        let l = &pb.linear;
        let m = &self.models;
        let linear_ub: Vec<bool> = l
            .a_ub
            .iter()
            .zip(&l.b_ub)
            .map(|(a, &b)| dot(a, x) >= b)
            .collect();
        let nonlinear_ub: Vec<bool> = m.values[self.best].ub.iter().map(|&v| v >= 0.0).collect();
        let any = |v: &[bool]| v.iter().any(|&v| v);
        if !(any(&linear_ub) || any(&nonlinear_ub) || !l.a_eq.is_empty() || !m.eq.is_empty()) {
            return Ok(());
        }
        let unit = |i: usize, sign: f64| {
            (0..n)
                .map(|j| if i == j { sign } else { 0.0 })
                .collect::<Vec<_>>()
        };
        let mut rows: Vec<Vec<f64>> = (0..n)
            .filter(|&i| pb.xl[i] >= x[i])
            .map(|i| unit(i, -1.0))
            .collect();
        rows.extend((0..n).filter(|&i| pb.xu[i] <= x[i]).map(|i| unit(i, 1.0)));
        let bounds = rows.len();
        rows.extend(
            l.a_ub
                .iter()
                .zip(&linear_ub)
                .filter(|p| *p.1)
                .map(|p| p.0.clone()),
        );
        rows.extend(
            m.ub_gradients(x)
                .into_iter()
                .zip(&nonlinear_ub)
                .filter(|p| *p.1)
                .map(|p| p.0),
        );
        let signed = rows.len();
        rows.extend(l.a_eq.iter().cloned());
        rows.extend(m.eq_gradients(x));
        let gradient: Vec<f64> = m.fun.gradient(x, &m.at).iter().map(|v| -v).collect();
        let k = rows.len();
        let flat: Vec<f64> = (0..n)
            .flat_map(|i| rows.iter().map(move |r| r[i]))
            .collect();
        let fitted = if k == 0 || n == 0 {
            vec![0.0; k]
        } else {
            let limits = Bounds {
                lower: (0..k)
                    .map(|i| if i < signed { 0.0 } else { f64::NEG_INFINITY })
                    .collect(),
                upper: vec![f64::INFINITY; k],
            };
            let options = LinearOptions {
                method: LinearMethod::ActiveSet,
                ..Default::default()
            };
            let a = Array::from_vec(flat, &[n, k])?;
            let fit = lsq_linear(&a, &array(&gradient), limits, options);
            let fit = solved(fit.ok())?;
            elements(&fit.x)?
        };
        let mut rest = fitted[bounds..].iter().copied();
        let mut take = |active: &[bool], out: &mut Vec<f64>| {
            for (o, &a) in out.iter_mut().zip(active) {
                *o = if a {
                    rest.next().expect("one for each active row")
                } else {
                    0.0
                };
            }
        };
        take(&linear_ub, &mut self.multipliers[0]);
        take(&nonlinear_ub, &mut self.multipliers[2]);
        take(&vec![true; l.a_eq.len()], &mut self.multipliers[1]);
        take(&vec![true; m.eq.len()], &mut self.multipliers[3]);
        Ok(())
    }
}

/// The values at a trial point, unless the run ends there.
fn trial_values(
    pb: &mut Problem,
    region: &TrustRegion,
    trial: &[f64],
    options: &CobyqaOptions,
    maxfev: usize,
) -> Run<Values> {
    if pb.nfev >= maxfev {
        return Err(Stop::Status(CobyqaStatus::MaxEvaluations));
    }
    let x = step(&region.x_best(), 1.0, trial);
    let values = pb.eval(&x, region.penalty)?;
    let violation = pb.violation(&x)?;
    if values.fun <= options.target && violation <= options.feasibility_tol {
        return Err(Stop::Status(CobyqaStatus::Target));
    }
    Ok(values)
}

/// The first points, the models through them and the first multipliers.
fn start(
    pb: &mut Problem,
    x0: Vec<f64>,
    options: &CobyqaOptions,
    maxfev: usize,
) -> Run<TrustRegion> {
    let n = pb.n();
    let count = 2 * n + 1;
    let room = pb
        .xl
        .iter()
        .zip(&pb.xu)
        .map(|(l, u)| u - l)
        .fold(f64::INFINITY, f64::min);
    let mut rhobeg = options.rhobeg;
    let mut rhoend = options.rhoend;
    if rhobeg > 0.5 * room {
        rhobeg = 0.5 * room;
        rhoend = rhoend.min(0.5 * room);
    }
    let at = Interpolation::new(x0, &pb.xl, &pb.xu, rhobeg, count);
    let mut values: Vec<Values> = Vec::with_capacity(count);
    for k in 0..count {
        if k >= maxfev {
            // COBYQA says "iterations" here.
            return Err(Stop::Status(CobyqaStatus::MaxIterations));
        }
        let x = at.point(k);
        let v = pb.eval(&x, 0.0)?;
        let violation = pb.violation(&x)?;
        if v.fun <= options.target && violation <= options.feasibility_tol {
            return Err(Stop::Status(CobyqaStatus::Target));
        }
        values.push(v);
    }
    let multipliers = [
        vec![0.0; pb.linear.a_ub.len()],
        vec![0.0; pb.linear.a_eq.len()],
        vec![0.0; values[0].ub.len()],
        vec![0.0; values[0].eq.len()],
    ];
    let mut region = TrustRegion {
        models: solved(Models::new(at, values))?,
        penalty: 0.0,
        best: 0,
        multipliers,
        resolution: rhobeg,
        radius: rhobeg,
        rhoend,
    };
    region.set_best(pb)?;
    let x = region.x_best();
    region.set_multipliers(pb, &x)?;
    Ok(region)
}

/// The iterations, until something ends them with a [`Stop`].
fn iterate(
    pb: &mut Problem,
    region: &mut TrustRegion,
    options: &CobyqaOptions,
    maxfev: usize,
    maxiter: usize,
    nit: &mut usize,
) -> Run<std::convert::Infallible> {
    let mut k_new = 0;
    let (mut short_steps, mut very_short_steps, mut poor_models) = (0, 0, 0);
    loop {
        if *nit >= maxiter {
            return Err(Stop::Status(CobyqaStatus::MaxIterations));
        }
        *nit += 1;
        let far = step(&region.x_best(), -1.0, &region.models.at.base);
        if norm(&far) >= 10.0 * region.radius {
            let base = region.x_best();
            region.models.shift(&base);
        }
        let radius_before = region.radius;
        let (normal, tangential) = region.trust_step(pb)?;
        let mut trial = step(&normal, 1.0, &tangential);
        let length = norm(&trial);
        let (enhance, improve);
        if length <= 0.5 * region.resolution {
            region.set_radius(0.1 * region.radius);
            if radius_before > region.resolution {
                (short_steps, very_short_steps) = (0, 0);
            } else {
                short_steps += 1;
                very_short_steps += 1;
                if length > 0.1 * region.resolution {
                    very_short_steps = 0;
                }
            }
            enhance = short_steps >= 5 || very_short_steps >= 3;
            improve = if enhance {
                (short_steps, very_short_steps) = (0, 0);
                false
            } else {
                let (k, distance) = solved(region.models.farthest(region.best, None, 0.0))?;
                k_new = k;
                distance > region.radius.max(2.0 * region.resolution)
            };
        } else if region.increase_penalty(pb, &trial)? {
            let mut new = trial_values(pb, region, &trial, options, maxfev)?;
            let x = region.x_best();
            let old_merit = region.merit(pb, &x, region.models.values[region.best].fun)?;
            let new_merit = region.merit(pb, &step(&x, 1.0, &trial), new.fun)?;
            let nonlinear = !new.ub.is_empty() || !new.eq.is_empty();
            if nonlinear && new_merit > old_merit && norm(&normal) > 0.8 * 0.8 * region.radius {
                let correction = region.correction_step(pb, &trial)?;
                if norm(&correction) > 0.0 {
                    trial = step(&trial, 1.0, &correction);
                    new = trial_values(pb, region, &trial, options, maxfev)?;
                }
            }
            let ratio = region.reduction_ratio(pb, &trial, &new)?;
            let x_new = step(&region.x_best(), 1.0, &trial);
            let around = (0.1 * region.radius).max(region.resolution);
            let (k, _) = solved(region.models.farthest(region.best, Some(&x_new), around))?;
            let ill = solved(region.models.replace(k, &x_new, new))?;
            region.set_best(pb)?;
            region.update_radius(&trial, ratio);
            if region.radius <= region.resolution {
                if ratio >= 0.01 {
                    poor_models = 0;
                } else {
                    poor_models += 1;
                    let x = region.x_best();
                    let gradient = region.models.fun.gradient(&x, &region.models.at);
                    let values: Vec<f64> = region.models.values.iter().map(|v| v.fun).collect();
                    let fresh = solved(Quadratic::new(&region.models.at, &values))?;
                    if norm(&gradient) < 10.0 * norm(&fresh.gradient(&x, &region.models.at)) {
                        poor_models = 0;
                    }
                    if poor_models >= 3 {
                        solved(region.models.reset())?;
                        poor_models = 0;
                    }
                }
            }
            let x_new = step(&region.x_best(), 1.0, &trial);
            region.set_multipliers(pb, &x_new)?;
            let (k, distance) = solved(region.models.farthest(region.best, None, 0.0))?;
            k_new = k;
            improve =
                ill || (ratio <= 0.1 && distance > region.radius.max(2.0 * region.resolution));
            enhance = radius_before <= region.resolution && ratio <= 0.1 && !improve;
        } else {
            enhance = false;
            improve = false;
        }
        if enhance {
            if region.resolution <= region.rhoend {
                return Err(Stop::Status(CobyqaStatus::RadiusReached));
            }
            region.enhance_resolution();
            region.penalty = region.penalty.min(region.low_penalty(pb));
            region.set_best(pb)?;
        }
        if improve {
            let trial = region.geometry_step(pb, k_new)?;
            let new = trial_values(pb, region, &trial, options, maxfev)?;
            let x_new = step(&region.x_best(), 1.0, &trial);
            solved(region.models.replace(k_new, &x_new, new))?;
            region.set_best(pb)?;
        }
    }
}

/// `scipy.optimize.minimize(method="COBYQA")`: a minimum of `fun` near `x0` inside the constraints and `bounds`,
/// without derivatives, by trust-region steps on quadratic models.
///
/// ```
/// use sciers::optimize::*;
/// use sciers::Array;
///
/// let mut f = |x: &Array| {
///     let x = x.to_vec::<f64>().unwrap();
///     Ok((x[0] - 2.0).powi(2) + (x[1] - 1.0).powi(2))
/// };
/// let x0 = Array::from_vec(vec![0.0, 0.0], &[2])?;
/// let line = LinearIntervals { a: vec![vec![1.0, 1.0]], lower: vec![f64::NEG_INFINITY], upper: vec![1.0] };
/// let r = cobyqa(&mut f, &x0, &[line], &mut [], None, Default::default(), None)?;
/// let x = r.x.to_vec::<f64>().unwrap();
/// assert!(r.success && (x[0] - 1.0).abs() < 1e-5 && x[1].abs() < 1e-5);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn cobyqa(
    fun: ScalarFn<'_>,
    x0: &Array,
    linear: &[LinearIntervals],
    nonlinear: &mut [NonlinearInterval<'_>],
    bounds: Option<&Bounds>,
    options: CobyqaOptions,
    callback: Option<Callback<'_>>,
) -> Result<Cobyqa> {
    let x0 = elements(x0)?;
    let n = x0.len();
    if n == 0 {
        return Err(value("`x0` must not be empty."));
    }
    let checks = [
        (
            options.rhobeg > 0.0,
            "The initial trust-region radius must be positive.",
        ),
        (
            options.rhoend >= 0.0,
            "The final trust-region radius must be nonnegative.",
        ),
        (
            options.rhobeg >= options.rhoend,
            "The initial trust-region radius must be greater than or equal to the final trust-region radius.",
        ),
        (
            options.maxfev != Some(0),
            "The maximum number of function evaluations must be positive.",
        ),
        (
            options.maxiter != Some(0),
            "The maximum number of iterations must be positive.",
        ),
    ];
    if let Some((_, message)) = checks.iter().find(|c| !c.0) {
        return Err(value(*message));
    }
    let bounds = bounds.cloned().unwrap_or_else(|| Bounds::none(n));
    bounds.check(n)?;
    for c in linear {
        let m = c.a.len();
        if c.a.iter().any(|a| a.len() != n) || c.lower.len() != m || c.upper.len() != m {
            return Err(value("The linear constraints have the wrong shape."));
        }
    }
    let nan_to = |v: &[f64], other: f64| -> Vec<f64> {
        v.iter()
            .map(|&v| if v.is_nan() { other } else { v })
            .collect()
    };
    let lower = nan_to(&bounds.lower, f64::NEG_INFINITY);
    let upper = nan_to(&bounds.upper, f64::INFINITY);
    let infeasible = lower.contains(&f64::INFINITY) || upper.contains(&f64::NEG_INFINITY);
    let maxfev = options.maxfev.unwrap_or(500 * n);
    let maxiter = options.maxiter.unwrap_or(1000 * n);
    // The variables that the bounds fix are taken out.
    let tol = tolerance(&[&lower, &upper]);
    let held: Vec<Option<f64>> = lower
        .iter()
        .zip(&upper)
        .map(|(&l, &u)| (l <= u && (l - u).abs() < tol).then(|| (0.5 * (l + u)).max(l).min(u)))
        .collect();
    let free: Vec<usize> = (0..n).filter(|&i| held[i].is_none()).collect();
    let mut xl: Vec<f64> = free.iter().map(|&i| lower[i]).collect();
    let mut xu: Vec<f64> = free.iter().map(|&i| upper[i]).collect();
    let mut start_point: Vec<f64> = free.iter().map(|&i| x0[i]).collect();
    if !infeasible {
        for (i, x) in start_point.iter_mut().enumerate() {
            if !x.is_nan() {
                *x = x.max(xl[i]).min(xu[i]);
            }
        }
    }
    let k = free.len();
    let (mut factor, mut shift) = (vec![1.0; k], vec![0.0; k]);
    if options.scale && !infeasible && xl.iter().chain(&xu).all(|v| v.is_finite()) {
        factor = (0..k).map(|i| 0.5 * (xu[i] - xl[i])).collect();
        shift = (0..k).map(|i| 0.5 * (xu[i] + xl[i])).collect();
        (xl, xu) = (vec![-1.0; k], vec![1.0; k]);
        start_point = (0..k)
            .map(|i| (start_point[i] - shift[i]) / factor[i])
            .collect();
    }
    let linear = Linear::new(linear).reduced(&free, &held, &factor, &shift);
    if start_point.iter().any(|v| !v.is_finite()) {
        return Err(value(
            "`x0` must give finite free variables inside the bounds.",
        ));
    }
    let mut pb = Problem {
        fun,
        nonlinear,
        callback,
        linear,
        xl,
        xu,
        lower,
        upper,
        held,
        factor,
        shift,
        splits: Vec::new(),
        seen: HashMap::new(),
        filter: Vec::new(),
        feasibility_tol: options.feasibility_tol,
        infeasible,
        nfev: 0,
    };
    let mut nit = 0;
    let mut penalty = 0.0;
    let end = if infeasible {
        Stop::Status(CobyqaStatus::Infeasible)
    } else if k == 0 {
        Stop::Status(CobyqaStatus::Fixed)
    } else {
        match start(&mut pb, start_point.clone(), &options, maxfev) {
            Ok(mut region) => {
                let Err(end) = iterate(&mut pb, &mut region, &options, maxfev, maxiter, &mut nit);
                penalty = region.penalty;
                end
            }
            Err(end) => end,
        }
    };
    let status = match end {
        Stop::Status(status) => status,
        Stop::Error(e) => return Err(e),
    };
    // Without an evaluation yet, make one at the start.
    if pb.filter.is_empty() {
        match pb.eval(&start_point, penalty) {
            Ok(_) | Err(Stop::Status(_)) => {}
            Err(Stop::Error(e)) => return Err(e),
        }
    }
    let (x, f, cv) = match pb.best(penalty) {
        Ok(best) => best,
        Err(Stop::Error(e)) => return Err(e),
        Err(Stop::Status(_)) => (start_point, f64::NAN, f64::NAN),
    };
    let mut success = matches!(
        status,
        CobyqaStatus::RadiusReached
            | CobyqaStatus::Target
            | CobyqaStatus::Fixed
            | CobyqaStatus::Stopped
            | CobyqaStatus::Feasible
    ) && f.is_finite()
        && cv.is_finite();
    if !matches!(status, CobyqaStatus::Target | CobyqaStatus::Feasible) {
        success &= cv <= options.feasibility_tol;
    }
    Ok(Cobyqa {
        x: array(&pb.whole(&x)),
        fun: f,
        violation: cv,
        nfev: pb.nfev,
        nit,
        status,
        success,
    })
}
