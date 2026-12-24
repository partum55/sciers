//! Backward differentiation of variable order, with steps of one length between changes.

use numers::Result;

use super::dense::Interpolant;
use super::jacobian::{Differencing, Factors, Matrix, factors, jacobian, solve};
use super::radau::newton_tol;
use super::solver::{Jacobian, State, System, combine, least, most, norm};
use crate::field::Field;
use crate::integrate::by;

const MAX_ORDER: usize = 5;
const NEWTON_MAXITER: i32 = 4;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;

const KAPPA: [f64; MAX_ORDER + 1] = [0.0, -0.185, -1.0 / 9.0, -0.0823, -0.0415, 0.0];

/// The sum of `1 / j` up to `order`.
fn gamma(order: usize) -> f64 {
    (1..=order).map(|j| 1.0 / j as f64).sum()
}

fn alpha(order: usize) -> f64 {
    (1.0 - KAPPA[order]) * gamma(order)
}

fn error_const(order: usize) -> f64 {
    KAPPA[order] * gamma(order) + 1.0 / (order + 1) as f64
}

pub(super) struct Bdf<F: Field> {
    /// `y` and its backward differences.
    d: Vec<Vec<F>>,
    order: usize,
    equal_steps: usize,
    newton_tol: f64,
    jac_state: Differencing,
    j: Matrix<F>,
    lu: Option<Factors<F>>,
}

/// The solution at the end of a step, its distance from what was predicted, and the number of
/// iterations.
type Newton<F> = (Vec<F>, Vec<F>, i32);

/// The matrix for differences with another step.
fn change_matrix(order: usize, factor: f64) -> Vec<Vec<f64>> {
    let mut rows = vec![vec![1.0; order + 1]];
    for i in 1..=order {
        let step = |j: usize| match j {
            0 => 0.0,
            _ => (i as f64 - 1.0 - factor * j as f64) / i as f64,
        };
        let row = (0..=order).map(|j| rows[i - 1][j] * step(j)).collect();
        rows.push(row);
    }
    rows
}

impl<F: Field> Bdf<F> {
    pub fn new(s: &mut State<F>, system: &mut System<'_>, f: Vec<F>, rtol: f64) -> Result<Self> {
        let mut jac_state = Differencing::default();
        let j = jacobian(
            system,
            &mut s.counts,
            s.t,
            &s.y,
            None,
            &s.atol,
            &mut jac_state,
        )?;
        let first = f.iter().map(|&f| by(f, s.h_abs * s.direction)).collect();
        let mut d = vec![vec![F::zero(); s.y.len()]; MAX_ORDER + 3];
        d[0] = s.y.clone();
        d[1] = first;
        Ok(Bdf {
            d,
            order: 1,
            equal_steps: 0,
            newton_tol: newton_tol(rtol),
            jac_state,
            j,
            lu: None,
        })
    }

    /// The differences for steps that are `factor` times as long.
    fn change(&mut self, factor: f64) {
        let m = self.order + 1;
        let (r, u) = (
            change_matrix(self.order, factor),
            change_matrix(self.order, 1.0),
        );
        let zero = vec![F::zero(); self.d[0].len()];
        let new: Vec<Vec<F>> = (0..m)
            .map(|j| {
                let column: Vec<f64> = (0..m)
                    .map(|i| (0..m).map(|k| r[i][k] * u[k][j]).sum())
                    .collect();
                combine(&zero, 1.0, &column, &self.d[..m])
            })
            .collect();
        self.d.splice(..m, new);
        self.equal_steps = 0;
    }

    /// Newton's method, from `predicted`. Without convergence there is nothing.
    #[allow(clippy::too_many_arguments)]
    fn newton(
        &self,
        s: &mut State<F>,
        system: &mut System<'_>,
        t: f64,
        predicted: &[F],
        c: f64,
        psi: &[F],
        lu: &Factors<F>,
        scale: &[f64],
    ) -> Result<Option<Newton<F>>> {
        let mut y = predicted.to_vec();
        let mut d = vec![F::zero(); y.len()];
        let mut norm_old: Option<f64> = None;
        for k in 0..NEWTON_MAXITER {
            let f = s.counts.call(system, t, &y)?;
            if !f.iter().all(|f| f.modulus().is_finite()) {
                break;
            }
            let right = f.iter().zip(psi).zip(&d);
            let dy = solve(lu, right.map(|((&f, &p), &d)| by(f, c) - p - d).collect())?;
            let size = norm(&dy, scale);
            let rate = norm_old.map(|old| size / old);
            if let Some(rate) = rate
                && (rate >= 1.0
                    || rate.powi(NEWTON_MAXITER - k) / (1.0 - rate) * size > self.newton_tol)
            {
                break;
            }
            for ((y, d), &dy) in y.iter_mut().zip(&mut d).zip(&dy) {
                *y += dy;
                *d += dy;
            }
            if size == 0.0 || rate.is_some_and(|r| r / (1.0 - r) * size < self.newton_tol) {
                return Ok(Some((y, d, k + 1)));
            }
            norm_old = Some(size);
        }
        Ok(None)
    }

    pub fn step(&mut self, s: &mut State<F>, system: &mut System<'_>) -> Result<bool> {
        let min_step = s.min_step();
        let mut h_abs = s.h_abs;
        if s.h_abs > s.max_step {
            h_abs = s.max_step;
            self.change(s.max_step / s.h_abs);
        } else if s.h_abs < min_step {
            h_abs = min_step;
            self.change(min_step / s.h_abs);
        }
        let order = self.order;
        let zero = vec![F::zero(); s.y.len()];
        let gammas: Vec<f64> = (1..=order).map(gamma).collect();
        let mut current = matches!(
            system.jac,
            Jacobian::Constant(_) | Jacobian::SparseConstant(_)
        );
        let (t_new, y_new, d, scale, error, safety) = loop {
            if h_abs.is_nan() || h_abs < min_step {
                return Ok(false);
            }
            let t_new = s.end(h_abs);
            if t_new != s.t + h_abs * s.direction {
                // Cut at the bound.
                self.change((t_new - s.t).abs() / h_abs);
                self.lu = None;
            }
            let h = t_new - s.t;
            h_abs = h.abs();

            let predicted = combine(&zero, 1.0, &[1.0; MAX_ORDER + 1][..=order], &self.d);
            let scale = s.scale(predicted.iter().map(|y| y.modulus()));
            let psi = combine(&zero, 1.0 / alpha(order), &gammas, &self.d[1..]);
            let c = h / alpha(order);
            let newton = loop {
                let lu = match self.lu.take() {
                    Some(lu) => lu,
                    None => factors(&mut s.counts, F::one(), -c, &self.j)?,
                };
                let found = self.newton(s, system, t_new, &predicted, c, &psi, &lu, &scale)?;
                if found.is_some() || current {
                    self.lu = Some(lu);
                    break found;
                }
                self.j = jacobian(
                    system,
                    &mut s.counts,
                    t_new,
                    &predicted,
                    None,
                    &s.atol,
                    &mut self.jac_state,
                )?;
                current = true;
            };
            let Some((y_new, d, iterations)) = newton else {
                h_abs *= 0.5;
                self.change(0.5);
                self.lu = None;
                continue;
            };
            let most_iterations = 2.0 * f64::from(NEWTON_MAXITER);
            let safety = 0.9 * (most_iterations + 1.0) / (most_iterations + f64::from(iterations));
            let scale = s.scale(y_new.iter().map(|y| y.modulus()));
            let error = error_const(order).abs() * norm(&d, &scale);
            if error > 1.0 {
                let factor = most(MIN_FACTOR, safety * error.powf(-1.0 / (order + 1) as f64));
                h_abs *= factor;
                // The factors stay: the matrix is only a little different.
                self.change(factor);
            } else {
                break (t_new, y_new, d, scale, error, safety);
            }
        };

        self.equal_steps += 1;
        s.t = t_new;
        s.y = y_new;
        s.h_abs = h_abs;
        // The differences of the step that was made: d is that of order + 1.
        let last = d.iter().zip(&self.d[order + 1]).map(|(&a, &b)| a - b);
        self.d[order + 2] = last.collect();
        self.d[order + 1] = d;
        for i in (0..=order).rev() {
            let (low, high) = self.d.split_at_mut(i + 1);
            for (d, &next) in low[i].iter_mut().zip(&high[0]) {
                *d += next;
            }
        }
        if self.equal_steps < order + 1 {
            return Ok(true);
        }

        // Which order allows the longest step.
        let lower = if order > 1 {
            error_const(order - 1).abs() * norm(&self.d[order], &scale)
        } else {
            f64::INFINITY
        };
        let higher = if order < MAX_ORDER {
            error_const(order + 1).abs() * norm(&self.d[order + 2], &scale)
        } else {
            f64::INFINITY
        };
        let mut best = (order - 1, f64::NEG_INFINITY);
        for (i, error) in [lower, error, higher].into_iter().enumerate() {
            let factor = error.powf(-1.0 / (order + i) as f64);
            if factor > best.1 {
                best = (order + i - 1, factor);
            }
        }
        self.order = best.0;
        let factor = least(MAX_FACTOR, safety * best.1);
        s.h_abs *= factor;
        self.change(factor);
        self.lu = None;
        Ok(true)
    }

    pub fn interpolant(&self, s: &State<F>) -> Interpolant<F> {
        Interpolant::Differences {
            h: s.h_abs * s.direction,
            d: self.d[..=self.order].to_vec(),
        }
    }
}
