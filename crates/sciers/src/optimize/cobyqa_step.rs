//! The steps of COBYQA inside its trust region, after `cobyqa/subsolvers` (T. M. Ragonneau and Z. Zhang):
//! truncated conjugate gradients with bounds and linear constraints for the two parts of a Byrd-Omojokun step, and
//! the steps that keep the interpolation points well placed.

use super::cobyla::{first_greatest, first_least};
use super::vector::{dot, norm};

const EPS: f64 = f64::EPSILON;
const TINY: f64 = f64::MIN_POSITIVE;

/// Python's `min` and `max` of two numbers, which give the first one unless the second is better.
fn min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

fn max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// NumPy's `maximum`, where NaN wins.
pub(super) fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || b > a {
        if a.is_nan() { a } else { b }
    } else if b.is_nan() {
        b
    } else {
        a
    }
}

fn clip(x: f64, l: f64, u: f64) -> f64 {
    if x.is_nan() { x } else { x.max(l).min(u) }
}

/// NumPy's `min`: NaN if there is one.
pub(super) fn least(x: &[f64], initial: f64) -> f64 {
    x.iter()
        .fold(initial, |m, &v| if v.is_nan() || v < m { v } else { m })
}

/// All places where the least is.
fn all_least(x: &[f64]) -> Vec<usize> {
    let m = least(x, f64::INFINITY);
    (0..x.len()).filter(|&i| x[i] <= m).collect()
}

/// `a @ x` for a matrix of rows.
pub(super) fn rows_dot(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    a.iter().map(|r| dot(r, x)).collect()
}

/// `a.T @ y` for a matrix of rows with `n` columns.
pub(super) fn rows_transposed(a: &[Vec<f64>], y: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for (r, &y) in a.iter().zip(y) {
        for (o, &v) in out.iter_mut().zip(r) {
            *o += v * y;
        }
    }
    out
}

fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let h = (stop - start) / (n as f64 - 1.0);
    (0..n)
        .map(|i| {
            if i + 1 == n {
                stop
            } else {
                start + i as f64 * h
            }
        })
        .collect()
}

/// The largest `alpha` with `|step + alpha sd| <= delta`, if there is a direction.
fn to_the_sphere(step: &[f64], sd: &[f64], delta: f64) -> Option<f64> {
    let along = dot(step, sd);
    let squared = dot(sd, sd);
    let room = delta * delta - dot(step, step);
    let root = max(along * along + squared * room, 0.0).sqrt();
    if along <= 0.0 && squared > TINY * (root - along).abs() {
        Some(max((root - along) / squared, 0.0))
    } else if (root + along).abs() > TINY * room {
        Some(max(room / (root + along), 0.0))
    } else {
        None
    }
}

/// A basis whose columns after the first `active` span the directions that keep the active constraints, whose
/// normals are `columns`, of length `n`.
struct Basis {
    active: usize,
    q: Vec<Vec<f64>>,
}

impl Basis {
    fn new(columns: &[Vec<f64>], n: usize) -> Option<Basis> {
        let k = columns.len();
        if k == 0 {
            let q = (0..n)
                .map(|j| (0..n).map(|i| f64::from(u8::from(i == j))).collect())
                .collect();
            return Some(Basis { active: 0, q });
        }
        if columns.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        let a = faer::Mat::from_fn(n, k, |i, j| columns[j][i]);
        let qr = a.col_piv_qr();
        let (q, r) = (qr.compute_Q(), qr.thin_R());
        let size = n.min(k);
        let active = (0..size)
            .filter(|&j| {
                let column = (0..size).map(|i| r[(i, j)] * r[(i, j)]).sum::<f64>().sqrt();
                r[(j, j)].abs() >= 10.0 * EPS * n as f64 * column
            })
            .count();
        let q = (0..n)
            .map(|j| (0..n).map(|i| q[(i, j)]).collect())
            .collect();
        Some(Basis { active, q })
    }

    /// The projection of `v` onto the free directions.
    fn project(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; v.len()];
        for column in &self.q[self.active..] {
            let c = dot(column, v);
            for (o, &q) in out.iter_mut().zip(column) {
                *o += q * c;
            }
        }
        out
    }
}

fn unit(n: usize, i: usize, sign: f64) -> Vec<f64> {
    (0..n).map(|j| if i == j { sign } else { 0.0 }).collect()
}

/// The basis for the tangential step: equalities, active inequalities and active bounds.
pub(super) fn tangential_basis(
    aub: &[Vec<f64>],
    aeq: &[Vec<f64>],
    free_xl: &[bool],
    free_xu: &[bool],
    free_ub: &[bool],
) -> Option<(usize, Vec<Vec<f64>>)> {
    let n = free_xl.len();
    let mut columns = aeq.to_vec();
    columns.extend(
        aub.iter()
            .zip(free_ub)
            .filter(|p| !p.1)
            .map(|p| p.0.clone()),
    );
    columns.extend((0..n).filter(|&i| !free_xl[i]).map(|i| unit(n, i, -1.0)));
    columns.extend((0..n).filter(|&i| !free_xu[i]).map(|i| unit(n, i, 1.0)));
    Basis::new(&columns, n).map(|b| (b.active, b.q))
}

fn tangential_of(
    aub: &[Vec<f64>],
    aeq: &[Vec<f64>],
    free_xl: &[bool],
    free_xu: &[bool],
    free_ub: &[bool],
) -> Option<Basis> {
    tangential_basis(aub, aeq, free_xl, free_xu, free_ub).map(|(active, q)| Basis { active, q })
}

/// The distances along `sd` at which each variable meets its lower and its upper bound.
#[allow(clippy::too_many_arguments)]
fn to_bounds(
    step: &[f64],
    sd: &[f64],
    xl: &[f64],
    xu: &[f64],
    free_xl: &[bool],
    free_xu: &[bool],
) -> (Vec<f64>, Vec<f64>) {
    let n = step.len();
    let low = (0..n).map(|i| {
        match free_xl[i] && xl[i] > f64::NEG_INFINITY && sd[i] < -TINY * (xl[i] - step[i]).abs() {
            true => larger((xl[i] - step[i]) / sd[i], 0.0),
            false => f64::INFINITY,
        }
    });
    let high = (0..n).map(|i| {
        match free_xu[i] && xu[i] < f64::INFINITY && sd[i] > TINY * (xu[i] - step[i]).abs() {
            true => larger((xu[i] - step[i]) / sd[i], 0.0),
            false => f64::INFINITY,
        }
    });
    (low.collect(), high.collect())
}

/// The part `t` of a turn at which each variable meets a bound, from `temp` and the distances to it.
fn turn_limits(temp: &[f64], distances: &[f64]) -> Vec<f64> {
    temp.iter()
        .zip(distances)
        .map(|(&t, &d)| match t > TINY * d {
            true => min(1.0, d / t),
            false => 1.0,
        })
        .collect()
}

/// `sqrt(temp) + sign * sd` where `temp` is positive.
fn crossing(temp: f64, sign: f64, sd: f64) -> f64 {
    if temp > 0.0 {
        temp.sqrt() + sign * sd
    } else {
        temp
    }
}

/// The samples `t` of a turn up to `limit`, and their sines.
fn turn_samples(limit: f64) -> (Vec<f64>, Vec<f64>) {
    let count = (17.0 * limit + 3.0) as usize;
    let t = linspace(limit / count as f64, limit, count);
    let sines = t.iter().map(|t| 2.0 * t / (1.0 + t * t)).collect();
    (t, sines)
}

/// A step that lowers `g @ s + s @ H @ s / 2` inside the bounds and the ball of radius `delta`.
pub(super) fn tangential(
    gradient: &[f64],
    hess_prod: &dyn Fn(&[f64]) -> Vec<f64>,
    xl: &[f64],
    xu: &[f64],
    delta: f64,
) -> Vec<f64> {
    let n = gradient.len();
    let xl: Vec<f64> = xl.iter().map(|&v| if v > 0.0 { 0.0 } else { v }).collect();
    let xu: Vec<f64> = xu.iter().map(|&v| if v < 0.0 { 0.0 } else { v }).collect();
    let mut grad = gradient.to_vec();
    let mut free: Vec<bool> = (0..n)
        .map(|i| (xl[i] < 0.0 || grad[i] < 0.0) && (xu[i] > 0.0 || grad[i] > 0.0))
        .collect();
    let mut step = vec![0.0; n];
    let steepest = |grad: &[f64], free: &[bool]| -> Vec<f64> {
        grad.iter()
            .zip(free)
            .map(|(g, &f)| if f { -g } else { 0.0 })
            .collect()
    };
    let mut sd = steepest(&grad, &free);
    let (mut k, mut reduct, mut boundary) = (0, 0.0, false);
    let count = |free: &[bool]| free.iter().filter(|&&f| f).count();
    while k < count(&free) {
        let grad_sd = dot(&grad, &sd);
        if grad_sd >= -10.0 * EPS * n as f64 * max(1.0, norm(&grad)) {
            break;
        }
        let Some(alpha_tr) = to_the_sphere(&step, &sd, delta) else {
            break;
        };
        if -alpha_tr * grad_sd <= 1e-8 * reduct {
            break;
        }
        let hess_sd = hess_prod(&sd);
        let curv = dot(&sd, &hess_sd);
        let alpha_quad = match curv > TINY * grad_sd.abs() {
            true => max(-grad_sd / curv, 0.0),
            false => f64::INFINITY,
        };
        let mut alpha = min(alpha_tr, alpha_quad);
        if -alpha * (grad_sd + 0.5 * alpha * curv) <= 1e-8 * reduct {
            break;
        }
        let all = vec![true; n];
        let (low, high) = to_bounds(&step, &sd, &xl, &xu, &all, &all);
        let (alpha_xl, alpha_xu) = (least(&low, f64::INFINITY), least(&high, f64::INFINITY));
        let alpha_bd = min(alpha_xl, alpha_xu);
        alpha = min(alpha, alpha_bd);
        if alpha > 0.0 {
            for i in (0..n).filter(|&i| free[i]) {
                step[i] = clip(step[i] + alpha * sd[i], xl[i], xu[i]);
            }
            for (g, h) in grad.iter_mut().zip(&hess_sd) {
                *g += alpha * h;
            }
            reduct -= alpha * (grad_sd + 0.5 * alpha * curv);
        }
        if alpha < min(alpha_tr, alpha_bd) {
            let top: f64 = (0..n)
                .filter(|&i| free[i])
                .map(|i| grad[i] * hess_sd[i])
                .sum();
            let beta = top / curv;
            for i in 0..n {
                sd[i] = if free[i] { beta * sd[i] - grad[i] } else { 0.0 };
            }
            k += 1;
        } else if alpha < alpha_tr {
            let i = if alpha_xl <= alpha {
                let i = first_least(low.iter().copied());
                step[i] = xl[i];
                i
            } else {
                let i = first_least(high.iter().copied());
                step[i] = xu[i];
                i
            };
            free[i] = false;
            sd = steepest(&grad, &free);
            k = 0;
        } else {
            if alpha_xl <= alpha {
                for i in all_least(&low) {
                    step[i] = xl[i];
                    free[i] = false;
                }
            }
            if alpha_xu <= alpha {
                for i in all_least(&high) {
                    step[i] = xu[i];
                    free[i] = false;
                }
            }
            boundary = true;
            break;
        }
    }
    // Turn around the boundary of the ball while that helps.
    if boundary {
        let base = step.clone();
        let value = |s: &[f64]| dot(gradient, s) + 0.5 * dot(s, &hess_prod(s));
        let comparator = value(&base);
        // Each turn but the last fixes a variable.
        for _ in 0..=n {
            if count(&free) == 0 {
                break;
            }
            let pick = |a: &[f64], b: &[f64]| -> f64 {
                (0..n).filter(|&i| free[i]).map(|i| a[i] * b[i]).sum()
            };
            let (step_sq, grad_sq, grad_step) =
                (pick(&step, &step), pick(&grad, &grad), pick(&grad, &step));
            let grad_sd = -max(step_sq * grad_sq - grad_step * grad_step, 0.0).sqrt();
            let mut sd: Vec<f64> = (0..n)
                .map(|i| {
                    if free[i] {
                        grad_step * step[i] - step_sq * grad[i]
                    } else {
                        0.0
                    }
                })
                .collect();
            if grad_sd >= -1e-8 * reduct
                || (0..n).any(|i| free[i] && grad_sd >= -TINY * sd[i].abs())
            {
                break;
            }
            for i in (0..n).filter(|&i| free[i]) {
                sd[i] /= -grad_sd;
            }
            let temp = |i: usize, b: f64| match free[i] {
                true => step[i] * step[i] + sd[i] * sd[i] - b * b,
                false => 0.0,
            };
            let low: Vec<f64> = (0..n)
                .map(|i| crossing(temp(i, xl[i]), -1.0, sd[i]))
                .collect();
            let high: Vec<f64> = (0..n)
                .map(|i| crossing(temp(i, xu[i]), 1.0, sd[i]))
                .collect();
            let below: Vec<f64> = (0..n).map(|i| larger(step[i] - xl[i], 0.0)).collect();
            let above: Vec<f64> = (0..n).map(|i| larger(xu[i] - step[i], 0.0)).collect();
            let (t_low, t_high) = (turn_limits(&low, &below), turn_limits(&high, &above));
            let (t_xl, t_xu) = (least(&t_low, f64::INFINITY), least(&t_high, f64::INFINITY));
            let t_bd = min(t_xl, t_xu);
            let (hess_step, hess_sd) = (hess_prod(&step), hess_prod(&sd));
            let curv_step = dot(&step, &hess_step);
            let curv_sd = dot(&sd, &hess_sd);
            let cross = dot(&step, &hess_sd);
            let (t, sines) = turn_samples(t_bd);
            let gains: Vec<f64> = t
                .iter()
                .zip(&sines)
                .map(|(&t, &s)| {
                    s * (grad_step * t - grad_sd - t * curv_step
                        + s * (t * cross - 0.5 * (curv_sd - curv_step)))
                })
                .collect();
            if gains.iter().all(|&g| g <= 0.0) {
                break;
            }
            let i = first_greatest(gains.iter().copied());
            let cosine = (1.0 - t[i] * t[i]) / (1.0 + t[i] * t[i]);
            for j in (0..n).filter(|&j| free[j]) {
                step[j] = cosine * step[j] + sines[i] * sd[j];
            }
            for j in 0..n {
                grad[j] += (cosine - 1.0) * hess_step[j] + sines[i] * hess_sd[j];
            }
            reduct += gains[i];
            if !(t_bd < 1.0 && i + 1 == t.len()) {
                break;
            }
            if t_xl <= t_bd {
                for j in all_least(&t_low) {
                    step[j] = xl[j];
                    free[j] = false;
                }
            }
            if t_xu <= t_bd {
                for j in all_least(&t_high) {
                    step[j] = xu[j];
                    free[j] = false;
                }
            }
        }
        if value(&step) > comparator {
            step = base;
        }
    }
    step
}

/// [`tangential`] that also keeps `aub @ s <= bub` and `aeq @ s = 0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn constrained_tangential(
    gradient: &[f64],
    hess_prod: &dyn Fn(&[f64]) -> Vec<f64>,
    xl: &[f64],
    xu: &[f64],
    aub: &[Vec<f64>],
    bub: &[f64],
    aeq: &[Vec<f64>],
    delta: f64,
) -> Option<Vec<f64>> {
    let n = gradient.len();
    let m = bub.len();
    let xl: Vec<f64> = xl.iter().map(|&v| if v > 0.0 { 0.0 } else { v }).collect();
    let xu: Vec<f64> = xu.iter().map(|&v| if v < 0.0 { 0.0 } else { v }).collect();
    let mut resid: Vec<f64> = bub.iter().map(|&v| larger(v, 0.0)).collect();
    let mut grad = gradient.to_vec();
    let mut free_xl: Vec<bool> = (0..n).map(|i| xl[i] < 0.0 || grad[i] < 0.0).collect();
    let mut free_xu: Vec<bool> = (0..n).map(|i| xu[i] > 0.0 || grad[i] > 0.0).collect();
    let into = rows_dot(aub, &grad);
    let mut free_ub: Vec<bool> = (0..m).map(|i| resid[i] > 0.0 || into[i] > 0.0).collect();
    let mut basis = tangential_of(aub, aeq, &free_xl, &free_xu, &free_ub)?;
    let mut step = vec![0.0; n];
    let downhill = |basis: &Basis, grad: &[f64]| -> Vec<f64> {
        basis.project(grad).iter().map(|v| -v).collect()
    };
    let mut sd = downhill(&basis, &grad);
    let (mut k, mut reduct, mut boundary) = (0, 0.0, false);
    // A constraint becomes active at most once between restarts of the conjugate gradients.
    let mut left = (2 * n + m + 1) * (n + 1);
    while k < n - basis.active.min(n) && left > 0 {
        left -= 1;
        let grad_sd = dot(&grad, &sd);
        if grad_sd >= -10.0 * EPS * n as f64 * max(1.0, norm(&grad)) {
            break;
        }
        let Some(alpha_tr) = to_the_sphere(&step, &sd, delta) else {
            break;
        };
        if -alpha_tr * grad_sd <= 1e-8 * reduct {
            break;
        }
        let hess_sd = hess_prod(&sd);
        let curv = dot(&sd, &hess_sd);
        let alpha_quad = match curv > TINY * grad_sd.abs() {
            true => max(-grad_sd / curv, 0.0),
            false => f64::INFINITY,
        };
        let mut alpha = min(alpha_tr, alpha_quad);
        if -alpha * (grad_sd + 0.5 * alpha * curv) <= 1e-8 * reduct {
            break;
        }
        let (low, high) = to_bounds(&step, &sd, &xl, &xu, &free_xl, &free_xu);
        let (alpha_xl, alpha_xu) = (least(&low, f64::INFINITY), least(&high, f64::INFINITY));
        let alpha_bd = min(alpha_xl, alpha_xu);
        let aub_sd = rows_dot(aub, &sd);
        let to_rows: Vec<f64> = (0..m)
            .map(|i| match free_ub[i] && aub_sd[i] > TINY * resid[i].abs() {
                true => resid[i] / aub_sd[i],
                false => f64::INFINITY,
            })
            .collect();
        let alpha_ub = least(&to_rows, f64::INFINITY);
        alpha = min(min(alpha, alpha_bd), alpha_ub);
        if alpha > 0.0 {
            for i in 0..n {
                step[i] = clip(step[i] + alpha * sd[i], xl[i], xu[i]);
                grad[i] += alpha * hess_sd[i];
            }
            for i in 0..m {
                resid[i] = larger(0.0, resid[i] - alpha * aub_sd[i]);
            }
            reduct -= alpha * (grad_sd + 0.5 * alpha * curv);
        }
        if alpha < min(min(alpha_tr, alpha_bd), alpha_ub) {
            let projected = basis.project(&grad);
            let beta = dot(&projected, &hess_sd) / curv;
            for i in 0..n {
                sd[i] = beta * sd[i] - projected[i];
            }
            k += 1;
        } else if alpha < alpha_tr {
            if alpha_xl <= alpha {
                let i = first_least(low.iter().copied());
                step[i] = xl[i];
                free_xl[i] = false;
            } else if alpha_xu <= alpha {
                let i = first_least(high.iter().copied());
                step[i] = xu[i];
                free_xu[i] = false;
            } else if m > 0 {
                free_ub[first_least(to_rows.iter().copied())] = false;
            }
            basis = tangential_of(aub, aeq, &free_xl, &free_xu, &free_ub)?;
            sd = downhill(&basis, &grad);
            k = 0;
        } else {
            if alpha_xl <= alpha {
                for i in all_least(&low) {
                    step[i] = xl[i];
                    free_xl[i] = false;
                }
            }
            if alpha_xu <= alpha {
                for i in all_least(&high) {
                    step[i] = xu[i];
                    free_xu[i] = false;
                }
            }
            if alpha_ub <= alpha {
                for i in all_least(&to_rows) {
                    free_ub[i] = false;
                }
            }
            basis = tangential_of(aub, aeq, &free_xl, &free_xu, &free_ub)?;
            boundary = true;
            break;
        }
    }
    if boundary && basis.active < n {
        let base = step.clone();
        for _ in 0..2 * n + m + 1 {
            if basis.active >= n {
                break;
            }
            let step_proj = basis.project(&step);
            let grad_proj = basis.project(&grad);
            let step_sq = dot(&step_proj, &step_proj);
            let grad_sq = dot(&grad_proj, &grad_proj);
            let grad_step = dot(&grad_proj, &step_proj);
            let grad_sd = -max(step_sq * grad_sq - grad_step * grad_step, 0.0).sqrt();
            let mixed: Vec<f64> = (0..n)
                .map(|i| grad_step * step[i] - step_sq * grad[i])
                .collect();
            let mut sd = basis.project(&mixed);
            if grad_sd >= -1e-8 * reduct || sd.iter().any(|v| grad_sd >= -TINY * v.abs()) {
                break;
            }
            sd.iter_mut().for_each(|v| *v /= -grad_sd);
            let below: Vec<f64> = (0..n).map(|i| larger(step[i] - xl[i], 0.0)).collect();
            let above: Vec<f64> = (0..n).map(|i| larger(xu[i] - step[i], 0.0)).collect();
            let low: Vec<f64> = (0..n)
                .map(|i| {
                    let t = match free_xl[i] {
                        true => sd[i] * sd[i] - below[i] * (below[i] - 2.0 * step_proj[i]),
                        false => 0.0,
                    };
                    crossing(t, -1.0, sd[i])
                })
                .collect();
            let high: Vec<f64> = (0..n)
                .map(|i| {
                    let t = match free_xu[i] {
                        true => sd[i] * sd[i] - above[i] * (above[i] + 2.0 * step_proj[i]),
                        false => 0.0,
                    };
                    crossing(t, 1.0, sd[i])
                })
                .collect();
            let (t_low, t_high) = (turn_limits(&low, &below), turn_limits(&high, &above));
            let (t_xl, t_xu) = (least(&t_low, f64::INFINITY), least(&t_high, f64::INFINITY));
            let t_bd = min(t_xl, t_xu);
            let aub_step = rows_dot(aub, &step_proj);
            let aub_sd = rows_dot(aub, &sd);
            let rows: Vec<f64> = (0..m)
                .map(|i| {
                    let t = match free_ub[i] {
                        true => aub_sd[i] * aub_sd[i] - resid[i] * (resid[i] + 2.0 * aub_step[i]),
                        false => 0.0,
                    };
                    crossing(t, 1.0, aub_sd[i])
                })
                .collect();
            let t_rows = turn_limits(&rows, &resid);
            let t_ub = least(&t_rows, 1.0);
            let t_min = min(t_bd, t_ub);
            let (hess_step, hess_sd) = (hess_prod(&step_proj), hess_prod(&sd));
            let curv_step = dot(&step_proj, &hess_step);
            let curv_sd = dot(&sd, &hess_sd);
            let cross = dot(&step_proj, &hess_sd);
            let (t, sines) = turn_samples(t_min);
            let gains: Vec<f64> = t
                .iter()
                .zip(&sines)
                .map(|(&t, &s)| {
                    s * (grad_step * t
                        - grad_sd
                        - s * (0.5 * t * t * curv_step - 2.0 * t * cross + 0.5 * curv_sd))
                })
                .collect();
            if gains.iter().all(|&g| g <= 0.0) {
                break;
            }
            let i = first_greatest(gains.iter().copied());
            let cosine = (1.0 - t[i] * t[i]) / (1.0 + t[i] * t[i]);
            for j in 0..n {
                step[j] = clip(
                    step[j] + (cosine - 1.0) * step_proj[j] + sines[i] * sd[j],
                    xl[j],
                    xu[j],
                );
                grad[j] += (cosine - 1.0) * hess_step[j] + sines[i] * hess_sd[j];
            }
            for j in 0..m {
                resid[j] = larger(
                    0.0,
                    resid[j] - (cosine - 1.0) * aub_step[j] - sines[i] * aub_sd[j],
                );
            }
            reduct += gains[i];
            if !(t_min < 1.0 && i + 1 == t.len()) {
                break;
            }
            if t_xl <= t_min {
                for j in all_least(&t_low) {
                    step[j] = xl[j];
                    free_xl[j] = false;
                }
            }
            if t_xu <= t_min {
                // As in COBYQA, this frees the mark of the lower bound.
                for j in all_least(&t_high) {
                    step[j] = xu[j];
                    free_xl[j] = false;
                }
            }
            if t_ub <= t_min {
                for j in all_least(&t_rows) {
                    free_ub[j] = false;
                }
            }
            basis = tangential_of(aub, aeq, &free_xl, &free_xu, &free_ub)?;
        }
        let value = |s: &[f64]| dot(gradient, s) + 0.5 * dot(s, &hess_prod(s));
        if value(&step) > value(&base) {
            step = base;
        }
    }
    Some(step)
}

/// A step that lowers the violation of `aub @ s <= bub` and `aeq @ s = beq` inside the bounds and the ball.
pub(super) fn normal(
    aub: &[Vec<f64>],
    bub: &[f64],
    aeq: &[Vec<f64>],
    beq: &[f64],
    xl: &[f64],
    xu: &[f64],
    delta: f64,
) -> Option<Vec<f64>> {
    let n = xl.len();
    let m = bub.len();
    let xl: Vec<f64> = xl.iter().map(|&v| if v > 0.0 { 0.0 } else { v }).collect();
    let xu: Vec<f64> = xu.iter().map(|&v| if v < 0.0 { 0.0 } else { v }).collect();
    // The variables, then a slack for each inequality.
    let minus: Vec<f64> = beq.iter().map(|v| -v).collect();
    let mut grad = rows_transposed(aeq, &minus, n);
    grad.extend(bub.iter().map(|&v| larger(0.0, -v)));
    let mut free_xl: Vec<bool> = (0..n).map(|i| xl[i] < 0.0 || grad[i] < 0.0).collect();
    let mut free_xu: Vec<bool> = (0..n).map(|i| xu[i] > 0.0 || grad[i] > 0.0).collect();
    let mut free_slack: Vec<bool> = bub.iter().map(|&v| v < 0.0).collect();
    let into = rows_dot(aub, &grad[..n]);
    let mut free_ub: Vec<bool> = (0..m)
        .map(|i| bub[i] > 0.0 || into[i] - grad[n + i] > 0.0)
        .collect();
    let basis_of = |free_xl: &[bool], free_xu: &[bool], free_slack: &[bool], free_ub: &[bool]| {
        let slack = |i: usize| unit(m, i, -1.0);
        let pad = |mut head: Vec<f64>, tail: Vec<f64>| {
            head.extend(tail);
            head
        };
        let mut columns: Vec<Vec<f64>> = Vec::new();
        columns.extend(
            (0..m)
                .filter(|&i| !free_ub[i])
                .map(|i| pad(aub[i].clone(), slack(i))),
        );
        columns.extend(
            (0..m)
                .filter(|&i| !free_slack[i])
                .map(|i| pad(vec![0.0; n], slack(i))),
        );
        columns.extend(
            (0..n)
                .filter(|&i| !free_xl[i])
                .map(|i| pad(unit(n, i, -1.0), vec![0.0; m])),
        );
        columns.extend(
            (0..n)
                .filter(|&i| !free_xu[i])
                .map(|i| pad(unit(n, i, 1.0), vec![0.0; m])),
        );
        Basis::new(&columns, n + m)
    };
    let mut basis = basis_of(&free_xl, &free_xu, &free_slack, &free_ub)?;
    let delta_slack = (dot(beq, beq) + dot(&grad[n..], &grad[n..])).sqrt();
    let mut step = vec![0.0; n];
    let downhill = |basis: &Basis, grad: &[f64]| -> Vec<f64> {
        basis.project(grad).iter().map(|v| -v).collect()
    };
    let mut sd = downhill(&basis, &grad);
    let mut resid: Vec<f64> = (0..m).map(|i| bub[i] + grad[n + i]).collect();
    let (mut k, mut reduct, mut boundary) = (0, 0.0, false);
    let mut left = (2 * n + 2 * m + 1) * (n + m + 1);
    while k < n + m - basis.active.min(n + m) && left > 0 {
        left -= 1;
        let grad_sd = dot(&grad, &sd);
        if grad_sd >= -10.0 * EPS * n as f64 * max(1.0, norm(&grad)) {
            break;
        }
        let mut alpha_tr = to_the_sphere(&step, &sd[..n], delta).unwrap_or(f64::INFINITY);
        if let Some(a) = to_the_sphere(&grad[n..], &sd[n..], delta_slack) {
            alpha_tr = min(alpha_tr, a);
        }
        if -alpha_tr * grad_sd <= 1e-8 * reduct {
            break;
        }
        let equal = rows_dot(aeq, &sd[..n]);
        let mut hess_sd = rows_transposed(aeq, &equal, n);
        hess_sd.extend_from_slice(&sd[n..]);
        let curv = dot(&sd, &hess_sd);
        let alpha_quad = match curv > TINY * grad_sd.abs() {
            true => max(-grad_sd / curv, 0.0),
            false => f64::INFINITY,
        };
        let mut alpha = min(alpha_tr, alpha_quad);
        if -alpha * (grad_sd + 0.5 * alpha * curv) <= 1e-8 * reduct {
            break;
        }
        let (low, high) = to_bounds(&step, &sd[..n], &xl, &xu, &free_xl, &free_xu);
        let slack: Vec<f64> = (0..m)
            .map(
                |i| match free_slack[i] && sd[n + i] < -TINY * grad[n + i].abs() {
                    true => larger(-grad[n + i] / sd[n + i], 0.0),
                    false => f64::INFINITY,
                },
            )
            .collect();
        let (alpha_xl, alpha_xu) = (least(&low, f64::INFINITY), least(&high, f64::INFINITY));
        let alpha_slack = least(&slack, f64::INFINITY);
        let alpha_bd = min(min(alpha_xl, alpha_xu), alpha_slack);
        let aub_sd: Vec<f64> = (0..m).map(|i| dot(&aub[i], &sd[..n]) - sd[n + i]).collect();
        let to_rows: Vec<f64> = (0..m)
            .map(|i| match free_ub[i] && aub_sd[i] > TINY * resid[i].abs() {
                true => resid[i] / aub_sd[i],
                false => f64::INFINITY,
            })
            .collect();
        let alpha_ub = least(&to_rows, f64::INFINITY);
        alpha = min(min(alpha, alpha_bd), alpha_ub);
        if alpha > 0.0 {
            for i in 0..n {
                step[i] = clip(step[i] + alpha * sd[i], xl[i], xu[i]);
            }
            for (g, h) in grad.iter_mut().zip(&hess_sd) {
                *g += alpha * h;
            }
            for i in 0..m {
                resid[i] = larger(0.0, resid[i] - alpha * aub_sd[i]);
            }
            reduct -= alpha * (grad_sd + 0.5 * alpha * curv);
        }
        if alpha < min(min(alpha_tr, alpha_bd), alpha_ub) {
            let projected = basis.project(&grad);
            let beta = dot(&projected, &hess_sd) / curv;
            for i in 0..n + m {
                sd[i] = beta * sd[i] - projected[i];
            }
            k += 1;
        } else if alpha < alpha_tr {
            if alpha_xl <= alpha {
                let i = first_least(low.iter().copied());
                step[i] = xl[i];
                free_xl[i] = false;
            } else if alpha_xu <= alpha {
                let i = first_least(high.iter().copied());
                step[i] = xu[i];
                free_xu[i] = false;
            } else if m > 0 {
                if alpha_slack <= alpha {
                    free_slack[first_least(slack.iter().copied())] = false;
                } else {
                    free_ub[first_least(to_rows.iter().copied())] = false;
                }
            }
            basis = basis_of(&free_xl, &free_xu, &free_slack, &free_ub)?;
            sd = downhill(&basis, &grad);
            k = 0;
        } else {
            if alpha_xl <= alpha {
                for i in all_least(&low) {
                    step[i] = xl[i];
                    free_xl[i] = false;
                }
            }
            if alpha_xu <= alpha {
                for i in all_least(&high) {
                    step[i] = xu[i];
                    free_xu[i] = false;
                }
            }
            boundary = true;
            break;
        }
    }
    if boundary {
        let base = step.clone();
        let mut free: Vec<bool> = (0..n).map(|i| free_xl[i] && free_xu[i]).collect();
        let over = |s: &[f64]| -> Vec<f64> {
            (0..m)
                .map(|i| larger(dot(&aub[i], s) - bub[i], 0.0))
                .collect()
        };
        let off =
            |s: &[f64]| -> Vec<f64> { (0..aeq.len()).map(|i| dot(&aeq[i], s) - beq[i]).collect() };
        let slope = |s: &[f64]| -> Vec<f64> {
            let a = rows_transposed(aub, &over(s), n);
            let b = rows_transposed(aeq, &off(s), n);
            a.iter().zip(&b).map(|(a, b)| a + b).collect()
        };
        let squares = |s: &[f64]| {
            let (a, b) = (over(s), off(s));
            dot(&a, &a) + dot(&b, &b)
        };
        let mut grad = slope(&step);
        for _ in 0..=n {
            if !free.iter().any(|&f| f) {
                break;
            }
            let pick = |a: &[f64], b: &[f64]| -> f64 {
                (0..n).filter(|&i| free[i]).map(|i| a[i] * b[i]).sum()
            };
            let (step_sq, grad_sq, grad_step) =
                (pick(&step, &step), pick(&grad, &grad), pick(&grad, &step));
            let grad_sd = -max(step_sq * grad_sq - grad_step * grad_step, 0.0).sqrt();
            let mut sd: Vec<f64> = (0..n)
                .map(|i| {
                    if free[i] {
                        grad_step * step[i] - step_sq * grad[i]
                    } else {
                        0.0
                    }
                })
                .collect();
            if grad_sd >= -1e-8 * reduct
                || (0..n).any(|i| free[i] && grad_sd >= -TINY * sd[i].abs())
            {
                break;
            }
            for i in (0..n).filter(|&i| free[i]) {
                sd[i] /= -grad_sd;
            }
            let temp = |i: usize, b: f64| match free[i] {
                true => step[i] * step[i] + sd[i] * sd[i] - b * b,
                false => 0.0,
            };
            let low: Vec<f64> = (0..n)
                .map(|i| crossing(temp(i, xl[i]), -1.0, sd[i]))
                .collect();
            let high: Vec<f64> = (0..n)
                .map(|i| crossing(temp(i, xu[i]), 1.0, sd[i]))
                .collect();
            let below: Vec<f64> = (0..n).map(|i| larger(step[i] - xl[i], 0.0)).collect();
            let above: Vec<f64> = (0..n).map(|i| larger(xu[i] - step[i], 0.0)).collect();
            let (t_low, t_high) = (turn_limits(&low, &below), turn_limits(&high, &above));
            let (t_xl, t_xu) = (least(&t_low, f64::INFINITY), least(&t_high, f64::INFINITY));
            let t_bd = min(t_xl, t_xu);
            let (t, sines) = turn_samples(t_bd);
            let now = squares(&step);
            let step_proj: Vec<f64> = (0..n)
                .map(|i| if free[i] { step[i] } else { 0.0 })
                .collect();
            let gains: Vec<f64> = t
                .iter()
                .zip(&sines)
                .map(|(&t, &s)| {
                    let other: Vec<f64> = (0..n)
                        .map(|i| clip(step[i] + s * (sd[i] - t * step_proj[i]), xl[i], xu[i]))
                        .collect();
                    0.5 * (now - squares(&other))
                })
                .collect();
            if gains.iter().all(|&g| g <= 0.0) {
                break;
            }
            let i = first_greatest(gains.iter().copied());
            let cosine = (1.0 - t[i] * t[i]) / (1.0 + t[i] * t[i]);
            for j in (0..n).filter(|&j| free[j]) {
                step[j] = cosine * step[j] + sines[i] * sd[j];
            }
            grad = slope(&step);
            reduct += gains[i];
            if !(t_bd < 1.0 && i + 1 == t.len()) {
                break;
            }
            if t_xl <= t_bd {
                for j in all_least(&t_low) {
                    step[j] = xl[j];
                    free[j] = false;
                }
            }
            if t_xu <= t_bd {
                for j in all_least(&t_high) {
                    step[j] = xu[j];
                    free[j] = false;
                }
            }
        }
        if squares(&step) > squares(&base) {
            step = base;
        }
    }
    Some(step)
}

/// A step along the gradient of a quadratic, or against it, that makes `|q|` large.
pub(super) fn cauchy_geometry(
    gradient: &[f64],
    curv: &dyn Fn(&[f64]) -> f64,
    xl: &[f64],
    xu: &[f64],
    delta: f64,
) -> Vec<f64> {
    let xl: Vec<f64> = xl.iter().map(|&v| if v > 0.0 { 0.0 } else { v }).collect();
    let xu: Vec<f64> = xu.iter().map(|&v| if v < 0.0 { 0.0 } else { v }).collect();
    let minus: Vec<f64> = gradient.iter().map(|v| -v).collect();
    let (first, a) = cauchy_one(gradient, curv, &xl, &xu, delta);
    let (second, b) = cauchy_one(&minus, &|v| -curv(v), &xl, &xu, delta);
    if a.abs() >= b.abs() { first } else { second }
}

fn cauchy_one(
    grad: &[f64],
    curv: &dyn Fn(&[f64]) -> f64,
    xl: &[f64],
    xu: &[f64],
    delta: f64,
) -> (Vec<f64>, f64) {
    let n = grad.len();
    let mut at_low: Vec<bool> = (0..n).map(|i| xl[i] < 0.0 && grad[i] > 0.0).collect();
    let mut at_high: Vec<bool> = (0..n).map(|i| xu[i] > 0.0 && grad[i] < 0.0).collect();
    let mut s: Vec<f64> = (0..n)
        .map(|i| {
            if at_high[i] {
                xu[i]
            } else if at_low[i] {
                xl[i]
            } else {
                0.0
            }
        })
        .collect();
    if norm(&s) > delta {
        let mut working: Vec<bool> = (0..n).map(|i| at_low[i] || at_high[i]).collect();
        // Each turn takes a variable out of the working set.
        for _ in 0..=n {
            let g = (0..n)
                .filter(|&i| working[i])
                .map(|i| grad[i] * grad[i])
                .sum::<f64>()
                .sqrt();
            let held: f64 = (0..n).filter(|&i| !working[i]).map(|i| s[i] * s[i]).sum();
            let reduced = (delta * delta - held).sqrt();
            if g.is_nan() || g <= TINY * reduced.abs() {
                break;
            }
            let mu = max(reduced / g, 0.0);
            for i in (0..n).filter(|&i| working[i]) {
                s[i] = mu * grad[i];
            }
            at_low = (0..n).map(|i| working[i] && s[i] < xl[i]).collect();
            at_high = (0..n).map(|i| working[i] && s[i] > xu[i]).collect();
            if !at_low.iter().chain(&at_high).any(|&v| v) {
                break;
            }
            for i in 0..n {
                if at_low[i] {
                    s[i] = xl[i];
                }
                if at_high[i] {
                    s[i] = xu[i];
                }
                working[i] &= !(at_low[i] || at_high[i]);
            }
        }
    }
    let grad_step = dot(grad, &s);
    if grad_step.is_nan() || grad_step < 0.0 {
        return (vec![0.0; n], 0.0);
    }
    let length = norm(&s);
    let alpha_tr = if length > TINY * delta {
        max(delta / length, 0.0)
    } else {
        0.0
    };
    let curv_step = curv(&s);
    let alpha_quad = match curv_step < -TINY * grad_step {
        true => max(-grad_step / curv_step, 0.0),
        false => f64::INFINITY,
    };
    let low: Vec<f64> = (0..n)
        .filter(|&i| xl[i] > f64::NEG_INFINITY && s[i] < TINY * xl[i])
        .map(|i| xl[i] / s[i])
        .collect();
    let high: Vec<f64> = (0..n)
        .filter(|&i| xu[i] < f64::INFINITY && s[i] > TINY * xu[i])
        .map(|i| xu[i] / s[i])
        .collect();
    let alpha_bd = min(least(&low, f64::INFINITY), least(&high, f64::INFINITY));
    let alpha = min(min(alpha_tr, alpha_quad), alpha_bd);
    let step = (0..n).map(|i| clip(alpha * s[i], xl[i], xu[i])).collect();
    (step, alpha * grad_step + 0.5 * alpha * alpha * curv_step)
}

/// A step towards or away from one of the interpolation points `points` that makes `|q|` large.
pub(super) fn spider_geometry(
    grad: &[f64],
    curv: &dyn Fn(&[f64]) -> f64,
    points: &[Vec<f64>],
    xl: &[f64],
    xu: &[f64],
    delta: f64,
) -> Vec<f64> {
    let n = grad.len();
    let xl: Vec<f64> = xl.iter().map(|&v| if v > 0.0 { 0.0 } else { v }).collect();
    let xu: Vec<f64> = xu.iter().map(|&v| if v < 0.0 { 0.0 } else { v }).collect();
    // As in COBYQA, one limit for all the points, from their elements towards a bound.
    let mut low = f64::NEG_INFINITY;
    let mut high = f64::NEG_INFINITY;
    for p in points {
        for i in 0..n {
            if xl[i] > f64::NEG_INFINITY && p[i] > -TINY * xl[i] {
                low = larger(low, xl[i] / p[i]);
            }
            if xu[i] < f64::INFINITY && p[i] < -TINY * xu[i] {
                high = larger(high, xu[i] / p[i]);
            }
        }
    }
    let limit = min(max(low, high), 0.0);
    let mut step = vec![0.0; n];
    let mut best = 0.0f64;
    for p in points {
        let length = norm(p);
        if length.is_nan() || length <= TINY * delta {
            continue;
        }
        let alpha_tr = max(delta / length, 0.0);
        let g = dot(grad, p);
        let c = curv(p);
        let quad_pos = match g >= 0.0 && c < -TINY * g || g <= 0.0 && c > -TINY * g {
            true => max(-g / c, 0.0),
            false => f64::INFINITY,
        };
        let quad_neg = match g >= 0.0 && c > TINY * g || g <= 0.0 && c < TINY * g {
            true => min(-g / c, 0.0),
            false => f64::NEG_INFINITY,
        };
        let q = |a: f64| a * g + 0.5 * a * a * c;
        let mut pos = alpha_tr;
        let mut neg = max(-alpha_tr, limit);
        let (mut q_pos, mut q_neg) = (q(pos), q(neg));
        if quad_pos < pos && q(quad_pos).abs() > q_pos.abs() {
            pos = quad_pos;
            q_pos = q(pos);
        }
        if quad_neg > neg && q(quad_neg).abs() > q_neg.abs() {
            neg = quad_neg;
            q_neg = q(neg);
        }
        let along = |a: f64| (0..n).map(|i| clip(a * p[i], xl[i], xu[i])).collect();
        if q_pos.abs() >= q_neg.abs() && q_pos.abs() > best.abs() {
            step = along(pos);
            best = q_pos;
        } else if q_neg.abs() > q_pos.abs() && q_neg.abs() > best.abs() {
            step = along(neg);
            best = q_neg;
        }
    }
    step
}
