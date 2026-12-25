//! The numbers of Stirling, Bernoulli and Euler.

use std::f64::consts::PI;

use faer::c64;

use super::gamma::{binom, zeta};
use super::integrals::lambertw;

/// The Stirling number of the second kind, the number of ways to part `n` things into `k` groups
/// that are not empty, of the integer parts of `n` and `k`. Up to `n = 50` by the recurrence,
/// beyond by the approximation of Temme of second order.
pub fn stirling2(n: f64, k: f64) -> f64 {
    let (n, k) = (n.trunc(), k.trunc());
    if n.is_nan() || k.is_nan() {
        return f64::NAN;
    }
    if (n == k && n >= 0.0) || (n > 0.0 && k == 1.0) {
        return 1.0;
    }
    if k <= 0.0 || k > n || n < 0.0 {
        return 0.0;
    }
    if n <= 50.0 {
        // row[j] is S(i, j), for i from 0 up.
        let mut row = [0.0; 51];
        row[0] = 1.0;
        for i in 1..=n as usize {
            for j in (1..=i.min(k as usize)).rev() {
                row[j] = j as f64 * row[j] + row[j - 1];
            }
            row[0] = 0.0;
        }
        return row[k as usize];
    }
    let mu = k / n;
    let x0 = lambertw(c64::new(-(-1.0 / mu).exp() / mu, 0.0), 0).re + 1.0 / mu;
    let t = 1.0 / mu - 1.0;
    let f = (t / ((1.0 + t) * (x0 - t))).sqrt();
    let ln = -n * x0.ln() + k * x0.exp_m1().ln() - k * t + (n - k) * t.ln();
    let (xt, cube) = (x0 * t, t * t * t);
    let num = -2.0 * x0 * x0 * x0
        + ((t + 2.0) * t + 2.0) * (2.0 * cube)
        + (-6.0 * cube + (8.0 * t - 6.0 * x0 - 5.0) * xt + ((2.0 * x0 + 1.0) * x0 + 3.0) * x0) * xt;
    let gap = x0 - t;
    let denom = 24.0 * f * (1.0 + t) * (1.0 + t) * gap * gap * gap * gap;
    ln.exp() * k.powf(n - k) * binom(n, k) * (f - num / denom / k)
}

/// The Bernoulli numbers `B(0)` to `B(n)`, with `B(1) = -1/2`.
pub fn bernoulli(n: usize) -> Vec<f64> {
    // 2 (2 j)! / (2 pi)^(2 j), for the j of each step.
    let mut factor = 2.0;
    (0..=n)
        .map(|i| match i {
            0 => 1.0,
            1 => -0.5,
            _ if i % 2 == 1 => 0.0,
            _ => {
                let i_f = i as f64;
                factor *= (i_f - 1.0) / (2.0 * PI) * (i_f / (2.0 * PI));
                // B(2 j) = -(-1)^j 2 (2 j)! zeta(2 j) / (2 pi)^(2 j)
                let value = factor * zeta(i_f, 1.0);
                if i % 4 == 2 { value } else { -value }
            }
        })
        .collect()
}

/// The Euler numbers `E(0)` to `E(n)`.
pub fn euler(n: usize) -> Vec<f64> {
    // 2 (2 j)! (2 / pi)^(2 j + 1), for the j of each step.
    let mut factor = 4.0 / PI;
    (0..=n)
        .map(|i| match i {
            0 => 1.0,
            _ if i % 2 == 1 => 0.0,
            _ => {
                let i_f = i as f64;
                factor *= (i_f - 1.0) * (2.0 / PI) * (i_f * (2.0 / PI));
                // E(2 j) = (-1)^j 2 (2 j)! (2 / pi)^(2 j + 1) beta(2 j + 1), of Dirichlet.
                let s = i_f + 1.0;
                // beta(s) = 1 - 3^-s + 5^-s - ..., by Hurwitz' zeta for small s.
                let beta = if s < 20.0 {
                    4.0_f64.powf(-s) * (zeta(s, 0.25) - zeta(s, 0.75))
                } else {
                    1.0 - 3.0_f64.powf(-s) + 5.0_f64.powf(-s) - 7.0_f64.powf(-s) + 9.0_f64.powf(-s)
                };
                // A whole number, and so exactly the right one while it is below 2^53.
                let value = (factor * beta).round();
                if i % 4 == 0 { value } else { -value }
            }
        })
        .collect()
}
