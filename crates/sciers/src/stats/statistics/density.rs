//! Distances between samples, and Gaussian kernel density estimates.

use std::f64::consts::PI;

use numers::{Array, Error, Result};

use super::order::{ascending, sorted};
use super::summary::{logsum, sum_by};
use crate::field::{load, store};
use crate::par;

/// The values in order, and the share of the weight below each position.
fn distribution(values: &[f64], weights: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let Some(weights) = weights else {
        let n = values.len() as f64;
        let cdf = (0..=values.len()).map(|i| i as f64 / n).collect();
        return (sorted(values), cdf);
    };
    let mut at: Vec<usize> = (0..values.len()).collect();
    at.sort_by(|&i, &j| ascending(&values[i], &values[j]));
    let mut total = 0.0;
    let mut cdf = vec![0.0];
    cdf.extend(at.iter().map(|&i| {
        total += weights[i];
        total
    }));
    cdf.iter_mut().for_each(|c| *c /= total);
    (at.iter().map(|&i| values[i]).collect(), cdf)
}

/// `(∫ |U - V|^p)^(1/p)` for the empirical distribution functions of two samples: the
/// Wasserstein distance for `p` 1, the energy distance over `√2` for `p` 2. Neither is empty.
pub fn cdf_distance(
    p: f64,
    u: &[f64],
    v: &[f64],
    u_weights: Option<&[f64]>,
    v_weights: Option<&[f64]>,
) -> Result<f64> {
    let fits = |x: &[f64], w: Option<&[f64]>| !x.is_empty() && w.is_none_or(|w| w.len() == x.len());
    if !fits(u, u_weights) || !fits(v, v_weights) {
        return Err(Error::Value("Distribution can't be empty.".into()));
    }
    let (a, a_cdf) = distribution(u, u_weights);
    let (b, b_cdf) = distribution(v, v_weights);
    let mut all: Vec<f64> = u.iter().chain(v).copied().collect();
    all.sort_by(ascending);
    let (mut i, mut j) = (0, 0);
    let terms: Vec<f64> = all
        .windows(2)
        .map(|step| {
            while i < a.len() && a[i] <= step[0] {
                i += 1;
            }
            while j < b.len() && b[j] <= step[0] {
                j += 1;
            }
            let gap = (a_cdf[i] - b_cdf[j]).abs();
            let width = step[1] - step[0];
            if p == 1.0 {
                gap * width
            } else {
                gap.powf(p) * width
            }
        })
        .collect();
    let total = sum_by(terms.len(), &|i| terms[i]);
    Ok(if p == 1.0 { total } else { total.powf(1.0 / p) })
}

/// The estimate at the points `at` (`m` by `d`) of a density from `points` (`n` by `d`) with
/// `weights`, each the center of a normal distribution whose covariance has the lower Cholesky
/// factor `factor` (`d` by `d`). Its logarithm if `log`.
pub fn gaussian_kernel_estimate(
    points: &Array,
    weights: &Array,
    at: &Array,
    factor: &Array,
    log: bool,
) -> Result<Array> {
    let &[n, d] = points.shape() else {
        return Err(Error::Value("`points` must have two dimensions".into()));
    };
    let &[m, width] = at.shape() else {
        return Err(Error::Value("points must have two dimensions".into()));
    };
    if width != d || factor.shape() != [d, d] || weights.shape() != [n] {
        return Err(Error::Value("the dimensions do not match".into()));
    }
    let l = load::<f64>(factor, &[d, d])?;
    // Solves `L y = x` for every row, after which the kernels are round.
    let whiten = |x: &Array, rows: usize| -> Result<Vec<f64>> {
        let mut x = load::<f64>(x, &[rows, d])?;
        for row in x.chunks_mut(d.max(1)) {
            for i in 0..d {
                let known: f64 = (0..i).map(|k| l[i * d + k] * row[k]).sum();
                row[i] = (row[i] - known) / l[i * d + i];
            }
        }
        Ok(x)
    };
    let points = whiten(points, n)?;
    let at = whiten(at, m)?;
    let weights = load::<f64>(weights, &[n])?;
    let norm = (2.0 * PI).powf(-(d as f64) / 2.0) / (0..d).map(|i| l[i * d + i]).product::<f64>();
    let log_norm =
        -(d as f64) / 2.0 * (2.0 * PI).ln() - (0..d).map(|i| l[i * d + i].ln()).sum::<f64>();
    let mut out = Vec::new();
    out.try_reserve_exact(m)
        .map_err(|_| Error::Memory("the result does not fit in memory".into()))?;
    out.resize(m, 0.0);
    let chunks: Vec<&mut f64> = out.iter_mut().collect();
    par::for_each(
        chunks,
        n.saturating_mul(m).saturating_mul(4 * d),
        |j, out| {
            let here = &at[j * d..(j + 1) * d];
            let exponent = |i: usize| {
                let square: f64 = (0..d).map(|k| (points[i * d + k] - here[k]).powi(2)).sum();
                -square / 2.0
            };
            *out = if log {
                logsum(n, |i| exponent(i) + log_norm + weights[i].ln())
            } else {
                sum_by(n, &|i| exponent(i).exp() * weights[i]) * norm
            };
        },
    );
    store::<f64>(out, &[m])
}
