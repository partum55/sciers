//! `least_squares(method="dogbox")`: dogleg steps in a box that is both the trust region and inside the bounds, after
//! SciPy's `_lsq/dogbox.py`.

use faer::Mat;
use numers::{Array, Result};

use super::diff::System;
use super::trust::{
    Jacobian, LeastSquares, Loss, Scale, Source, Start, TrustJacobian, TrustOptions, least, solve,
    to_bound, weigh,
};
use super::vector::{
    Product, Scaled, apply, apply_transpose, array, dot, elements, norm, norm_inf, step, times,
    value,
};
use super::{Callback, VectorFn};
use crate::linalg::decomp::{Vectors, svd_one};
use crate::par;
use crate::sparse::linalg::{LsqOptions, lsmr};

/// `least_squares(method="dogbox")`: as [`trf`](super::trf()), but with rectangular trust regions cut by the bounds,
/// which is often better for few variables with bounds. It starts at `x0` itself, even on a bound.
///
/// ```
/// use sciers::Array;
/// use sciers::optimize::{Bounds, Derivative, Loss, TrustOptions, dogbox};
///
/// // The minimum of (x - 3)^2 + (y + 1)^2 with x <= 2.
/// let mut f = |x: &Array| {
///     let x = x.to_vec::<f64>().unwrap();
///     Ok(Array::from_vec(vec![x[0] - 3.0, x[1] + 1.0], &[2])?)
/// };
/// let options = TrustOptions {
///     bounds: Some(Bounds { lower: vec![0.0, -5.0], upper: vec![2.0, 5.0] }),
///     ..Default::default()
/// };
/// let x0 = Array::from_vec(vec![1.0, 1.0], &[2])?;
/// let r = dogbox(&mut f, &x0, Derivative::default(), Loss::Linear, options, None)?;
/// assert_eq!(r.x.to_vec::<f64>().unwrap()[0], 2.0);
/// assert_eq!(r.active_mask, [1, 0]);
/// # Ok::<(), sciers::Error>(())
/// ```
///
/// # Errors
///
/// As those of [`trf`](super::trf()).
pub fn dogbox<'f, 'a: 'f>(
    f: VectorFn<'_>,
    x0: &Array,
    jacobian: impl Into<TrustJacobian<'f, 'a>>,
    loss: Loss<'_>,
    options: TrustOptions,
    callback: Option<Callback<'_>>,
) -> Result<LeastSquares> {
    solve(f, x0, jacobian.into(), loss, options, callback, true)
}

/// The step towards `newton` that leaves the box along the path through the Cauchy point, which of the bounds it
/// meets, and whether it meets the side of the trust region.
fn dogleg(
    x: &[f64],
    newton: Vec<f64>,
    g: &[f64],
    (a, b): (f64, f64),
    region: &[f64],
    (lower, upper): (&[f64], &[f64]),
) -> (Vec<f64>, Vec<i64>, bool) {
    let n = x.len();
    let low: Vec<f64> = (0..n).map(|i| (lower[i] - x[i]).max(-region[i])).collect();
    let high: Vec<f64> = (0..n).map(|i| (upper[i] - x[i]).min(region[i])).collect();
    let mut hits = vec![0; n];
    if (0..n).all(|i| newton[i] >= low[i] && newton[i] <= high[i]) {
        return (newton, hits, false);
    }
    let around = super::Bounds {
        lower: low,
        upper: high,
    };
    let down: Vec<f64> = g.iter().map(|g| -g).collect();
    let (far, _) = to_bound(&vec![0.0; n], &down, &around);
    let t = least((a, b, 0.0), 0.0, far).0;
    let cauchy: Vec<f64> = down.iter().map(|d| t * d).collect();
    let rest: Vec<f64> = newton.iter().zip(&cauchy).map(|(p, c)| p - c).collect();
    let (size, met) = to_bound(&cauchy, &rest, &around);
    let mut in_region = false;
    for i in (0..n).filter(|&i| met[i]) {
        let (side, own, limit) = match rest[i] < 0.0 {
            true => (
                -1,
                around.lower[i] == lower[i] - x[i],
                around.lower[i] == -region[i],
            ),
            false => (
                1,
                around.upper[i] == upper[i] - x[i],
                around.upper[i] == region[i],
            ),
        };
        if own {
            hits[i] = side;
        }
        in_region |= limit;
    }
    (step(&cauchy, size, &rest), hits, in_region)
}

/// The least `x` of the least squares of `j x = -f`.
fn least_norm(j: &Mat<f64>, f: &[f64]) -> Result<Vec<f64>> {
    if j.ncols() == 0 {
        return Ok(Vec::new());
    }
    let (u, s, v) = par::with(j.ncols(), |par| svd_one(j.as_ref(), Vectors::Thin, par))?;
    let smallest = s.first().copied().unwrap_or(0.0) * f64::EPSILON / 2.0;
    let x: Vec<f64> = apply_transpose(&u, f)
        .into_iter()
        .zip(&s)
        .map(|(uf, &s)| if s > smallest { -uf / s } else { 0.0 })
        .collect();
    Ok(apply(&v, &x))
}

/// What the Newton step of an iteration and the model are made of.
enum Free<'j, 'a> {
    /// The columns of the free variables.
    Dense(Mat<f64>),
    Operator(&'j Jacobian<'a>),
}

pub(super) fn iterate<'a>(
    start: Start<'a>,
    system: &mut System<'_, '_>,
    source: &mut Source<'_, 'a>,
    mut loss: Loss<'_>,
    options: TrustOptions,
    mut callback: Option<Callback<'_>>,
) -> Result<LeastSquares> {
    let Start {
        mut x,
        bounds: b,
        mut f_true,
        mut fw,
        mut cost,
        jacobian: mut j,
        gradient: mut g,
        mut inverse,
        exact,
        max_nfev,
    } = start;
    let n = x.len();
    let (lower, upper) = (&b.lower, &b.upper);
    let (mut nfev, mut njev) = (1, 1);
    let mut delta = norm_inf(&times(&x, &inverse));
    if delta == 0.0 {
        delta = 1.0;
    }
    let mut on_bound: Vec<i64> = (0..n)
        .map(|i| {
            if x[i] == upper[i] {
                1
            } else {
                -i64::from(x[i] == lower[i])
            }
        })
        .collect();
    let mut status = None;
    let (optimality, gradient) = loop {
        let free: Vec<usize> = (0..n)
            .filter(|&i| on_bound[i] as f64 * g[i] >= 0.0)
            .collect();
        let full = g.clone();
        for i in 0..n {
            if on_bound[i] as f64 * g[i] < 0.0 {
                g[i] = 0.0;
            }
        }
        let g_norm = norm_inf(&g);
        if g_norm < options.gtol {
            status = Some(1);
        }
        if status.is_some() || nfev >= max_nfev {
            break (g_norm, full);
        }
        let pick = |v: &[f64]| free.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        let (x_free, g_free, inverse_free) = (pick(&x), pick(&g), pick(&inverse));
        let limits = (pick(lower), pick(upper));

        let (model, newton) = match &j {
            Jacobian::Dense(j) if exact => {
                let columns = Mat::from_fn(j.nrows(), free.len(), |i, c| j[(i, free[c])]);
                let newton = least_norm(&columns, &fw)?;
                (Free::Dense(columns), newton)
            }
            _ => {
                // The Jacobian in scaled variables, without the columns of the variables that stay.
                // ponytail: `x0` of LSMR keeps its values for those; SciPy also lets them into the products.
                let mut d = vec![0.0; n];
                for &i in &free {
                    d[i] = 1.0 / inverse[i];
                }
                let a = Scaled {
                    j: &j,
                    d: &d,
                    diag: None,
                };
                let o = &options.lsmr;
                let solve = LsqOptions {
                    damp: o.damp,
                    atol: o.atol,
                    btol: o.btol,
                    conlim: o.conlim,
                    maxiter: o.maxiter,
                    x0: o.x0.clone(),
                    ..LsqOptions::default()
                };
                let found = elements(&lsmr(&a, &array(&fw), solve)?.x)?;
                let newton = free.iter().map(|&i| -found[i] / inverse[i]).collect();
                (Free::Operator(&j), newton)
            }
        };
        let down: Vec<f64> = g_free.iter().map(|g| -g).collect();
        // The linear and the quadratic term along the gradient, and the value of the model.
        let (a_term, b_term) = match &model {
            Free::Dense(columns) => {
                let v = columns.times(&down)?;
                (0.5 * dot(&v, &v), dot(&g_free, &down))
            }
            Free::Operator(j) => {
                let all: Vec<f64> = g.iter().map(|g| -g).collect();
                let v = j.times(&all)?;
                (0.5 * dot(&v, &v), dot(&g, &all))
            }
        };

        let mut gained = -1.0;
        let mut next = None;
        while gained <= 0.0 && nfev < max_nfev {
            let region: Vec<f64> = inverse_free.iter().map(|s| delta / s).collect();
            let (part, met, in_region) = dogleg(
                &x_free,
                newton.clone(),
                &g_free,
                (a_term, b_term),
                &region,
                (&limits.0, &limits.1),
            );
            let mut s = vec![0.0; n];
            for (&i, &p) in free.iter().zip(&part) {
                s[i] = p;
            }
            let predicted = match &model {
                Free::Dense(columns) => {
                    let v = columns.times(&part)?;
                    -(0.5 * dot(&v, &v) + dot(&part, &g_free))
                }
                Free::Operator(j) => {
                    let v = j.times(&s)?;
                    -(0.5 * dot(&v, &v) + dot(&s, &g))
                }
            };
            let at: Vec<f64> = (0..n)
                .map(|i| (x[i] + s[i]).max(lower[i]).min(upper[i]))
                .collect();
            let f_new = system.value(&at)?;
            if f_new.len() != f_true.len() {
                return Err(value("The function gives results of different sizes."));
            }
            nfev += 1;
            let length = norm_inf(&times(&s, &inverse));
            if !f_new.iter().all(|f| f.is_finite()) {
                delta = 0.25 * length;
                continue;
            }
            let cost_new = loss.cost(&f_new, options.f_scale)?;
            gained = cost - cost_new;
            let ratio = if predicted > 0.0 {
                gained / predicted
            } else if predicted == 0.0 && gained == 0.0 {
                1.0
            } else {
                0.0
            };
            if ratio < 0.25 {
                delta = 0.25 * length;
            } else if ratio > 0.75 && in_region {
                delta *= 2.0;
            }
            let small_f = gained < options.ftol * cost && ratio > 0.25;
            let small_x = norm(&s) < options.xtol * (options.xtol + norm(&x));
            status = match (small_f, small_x) {
                (true, true) => Some(4),
                (true, false) => Some(2),
                (false, true) => Some(3),
                _ => None,
            };
            next = Some((at, f_new, cost_new, met));
            if status.is_some() {
                break;
            }
        }
        let tried = next.as_ref().map_or(cost, |n| n.2);
        if gained > 0.0
            && let Some((mut at, f_new, cost_new, met)) = next
        {
            for (&i, side) in free.iter().zip(met) {
                on_bound[i] = side;
            }
            for i in 0..n {
                match on_bound[i] {
                    -1 => at[i] = lower[i],
                    1 => at[i] = upper[i],
                    _ => {}
                }
            }
            (x, f_true, cost) = (at, f_new, cost_new);
            j = source.at(system, &x, &f_true, exact)?;
            njev += 1;
            fw.clone_from(&f_true);
            if let Some((_, rho)) = loss.at(&fw, options.f_scale)? {
                weigh(&mut fw, &mut j, &rho)?;
            }
            g = j.transposed_times(&fw)?;
            if matches!(options.x_scale, Some(Scale::Jacobian)) {
                for (i, s) in inverse.iter_mut().zip(j.column_norms()?) {
                    *i = i.max(s);
                }
            }
        } else {
            g = full;
        }
        if let Some(c) = &mut callback
            && c(&array(&x), tried)?
        {
            status = Some(-2);
            break (g_norm, g);
        }
    };
    Ok(LeastSquares {
        cost,
        fun: array(&f_true),
        jac: j.finish(),
        grad: array(&gradient),
        optimality,
        active_mask: on_bound,
        nfev,
        njev,
        status: status.unwrap_or(0),
        x: array(&x),
    })
}
