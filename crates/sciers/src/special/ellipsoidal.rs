//! Ellipsoidal (Lame) harmonics. The recurrences of the coefficients follow SciPy's
//! `_ellip_harm.pxd` (BSD, see THIRD_PARTY.md); the integrals are by the tanh-sinh rule after
//! substitutions that take their singularities away.

// A negated comparison is how NaN takes the branch.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::f64::consts::{FRAC_PI_2, PI};

use super::tridiagonal::{eigenvalue, eigenvector};

/// The largest degree.
const DEGREE: i64 = 10000;

/// A Lame function: `psi(s)` times a polynomial in `1 - s^2 / h2`.
struct Lame {
    h2: f64,
    k2: f64,
    /// The power of `s` in `psi`, and whether it has `sqrt|s^2 - h2|` and `sqrt|s^2 - k2|`.
    power: i32,
    h: bool,
    k: bool,
    coefficients: Vec<f64>,
}

impl Lame {
    /// The function of degree `n` and order `p`, `1 <= p <= 2n + 1`.
    fn new(h2: f64, k2: f64, n: i64, p: i64) -> Option<Self> {
        if !(0..=DEGREE).contains(&n) || p < 1 || p > 2 * n + 1 {
            return None;
        }
        let r = n / 2;
        let odd = n % 2 == 1;
        // The four kinds K, L, M, N.
        let (kind, place, size) = if p - 1 < r + 1 {
            (0, p, r + 1)
        } else if p - 1 < n + 1 {
            (1, p - (r + 1), n - r)
        } else if p - 1 < 2 * (n - r) + r + 1 {
            (2, p - (n - r) - (r + 1), n - r)
        } else {
            (3, p - 2 * (n - r) - (r + 1), r)
        };
        let (alpha, beta) = (h2, k2 - h2);
        let gamma = alpha - beta;
        let r = r as f64;
        let size = size as usize;
        let (mut diagonal, mut upper, mut lower) =
            (vec![0.0; size], vec![0.0; size], vec![0.0; size]);
        for j in 0..size {
            let i = j as f64;
            let next = i + 1.0;
            let (g, f, d) = match (kind, odd) {
                (0, true) => (
                    (2.0 * i + 2.0) * (2.0 * i + 1.0),
                    (2.0 * (r - next) + 2.0) * (2.0 * (next + r) + 1.0),
                    ((2.0 * r + 1.0) * (2.0 * r + 2.0) - 4.0 * i * i) * alpha
                        + (2.0 * i + 1.0) * (2.0 * i + 1.0) * beta,
                ),
                (0, false) => (
                    (2.0 * i + 2.0) * (2.0 * i + 1.0),
                    (2.0 * (r - next) + 2.0) * (2.0 * (r + next) - 1.0),
                    2.0 * r * (2.0 * r + 1.0) * alpha - 4.0 * i * i * gamma,
                ),
                (1, true) => (
                    (2.0 * i + 2.0) * (2.0 * i + 3.0),
                    (2.0 * (r - next) + 2.0) * (2.0 * (next + r) + 1.0),
                    (2.0 * r + 1.0) * (2.0 * r + 2.0) * alpha
                        - (2.0 * i + 1.0) * (2.0 * i + 1.0) * gamma,
                ),
                (1, false) => (
                    (2.0 * i + 2.0) * (2.0 * i + 3.0),
                    2.0 * (r - next) * (2.0 * (r + next) + 1.0),
                    (2.0 * r * (2.0 * r + 1.0) - (2.0 * i + 1.0) * (2.0 * i + 1.0)) * alpha
                        + (2.0 * i + 2.0) * (2.0 * i + 2.0) * beta,
                ),
                (2, true) => (
                    (2.0 * i + 2.0) * (2.0 * i + 1.0),
                    (2.0 * (r - next) + 2.0) * (2.0 * (next + r) + 1.0),
                    ((2.0 * r + 1.0) * (2.0 * r + 2.0) - (2.0 * i + 1.0) * (2.0 * i + 1.0)) * alpha
                        + 4.0 * i * i * beta,
                ),
                (2, false) => (
                    (2.0 * i + 2.0) * (2.0 * i + 1.0),
                    2.0 * (r - next) * (2.0 * (r + next) + 1.0),
                    2.0 * r * (2.0 * r + 1.0) * alpha - (2.0 * i + 1.0) * (2.0 * i + 1.0) * gamma,
                ),
                (_, true) => (
                    (2.0 * i + 2.0) * (2.0 * i + 3.0),
                    2.0 * (r - next) * (2.0 * (next + r) + 3.0),
                    (2.0 * r + 1.0) * (2.0 * r + 2.0) * alpha
                        - (2.0 * i + 2.0) * (2.0 * i + 2.0) * gamma,
                ),
                (_, false) => (
                    (2.0 * i + 2.0) * (2.0 * i + 3.0),
                    2.0 * (r - next) * (2.0 * (r + next) + 1.0),
                    2.0 * r * (2.0 * r + 1.0) * alpha - (2.0 * i + 2.0) * (2.0 * i + 2.0) * alpha
                        + (2.0 * i + 1.0) * (2.0 * i + 1.0) * beta,
                ),
            };
            (diagonal[j], upper[j], lower[j]) = (d, -g * beta, -f * alpha);
        }
        upper.pop();
        lower.pop();
        if size == 0 || !upper.iter().zip(&lower).all(|(u, l)| u * l > 0.0) {
            return None;
        }
        let index = (place - 1) as usize;
        let value = eigenvalue(&diagonal, &upper, &lower, index, f64::NAN);
        let mut coefficients = eigenvector(&diagonal, &upper, &lower, value);
        // The highest coefficient is `(-h2)^(size - 1)`.
        let scale = (-h2).powi(size as i32 - 1) / coefficients[size - 1];
        coefficients.iter_mut().for_each(|c| *c *= scale);
        let n = n as i32;
        let r = r as i32;
        Some(Lame {
            h2,
            k2,
            power: if kind == 0 || kind == 3 {
                n - 2 * r
            } else {
                1 - n + 2 * r
            },
            h: kind == 1 || kind == 3,
            k: kind >= 2,
            coefficients,
        })
    }

    fn at(&self, s: f64, signm: f64, signn: f64) -> f64 {
        let s2 = s * s;
        let mut psi = s.powi(self.power);
        if self.h {
            psi *= signm * (s2 - self.h2).abs().sqrt();
        }
        if self.k {
            psi *= signn * (s2 - self.k2).abs().sqrt();
        }
        let x = 1.0 - s2 / self.h2;
        psi * self.coefficients.iter().rev().fold(0.0, |p, &c| p * x + c)
    }
}

/// `scipy.special.ellip_harm`: the Lame function of the first kind `E^p_n(s)`.
#[allow(clippy::too_many_arguments)]
pub fn ellip_harm(h2: f64, k2: f64, n: f64, p: f64, s: f64, signm: f64, signn: f64) -> f64 {
    if !(signm.abs() == 1.0 && signn.abs() == 1.0 && n.is_finite() && p.is_finite()) {
        return f64::NAN;
    }
    match Lame::new(h2, k2, n as i64, p as i64) {
        Some(e) => e.at(s, signm, signn),
        None => f64::NAN,
    }
}

/// The integral of `f` over `[a, b]` by the tanh-sinh rule.
fn integral(a: f64, b: f64, f: impl Fn(f64) -> f64) -> f64 {
    let (middle, half) = (0.5 * (a + b), 0.5 * (b - a));
    let step = 1.0 / 32.0;
    let mut sum = 0.0;
    for k in -112..=112 {
        let t = k as f64 * step;
        let u = FRAC_PI_2 * t.sinh();
        let weight = FRAC_PI_2 * t.cosh() / u.cosh().powi(2);
        let x = middle + half * u.tanh();
        if x > a && x < b {
            sum += weight * f(x);
        }
    }
    sum * half * step
}

/// `scipy.special.ellip_harm_2`: the Lame function of the second kind `F^p_n(s)`, `s >= k`.
pub fn ellip_harm_2(h2: f64, k2: f64, n: f64, p: f64, s: f64) -> f64 {
    if !(n.is_finite() && p.is_finite() && h2 > 0.0 && k2 > h2 && s * s >= k2) {
        return f64::NAN;
    }
    let Some(e) = Lame::new(h2, k2, n as i64, p as i64) else {
        return f64::NAN;
    };
    let k = k2.sqrt();
    // `t = sin(phi) / k` in the integral from 0 to `1 / s` of
    // `1 / (E(1/t)^2 sqrt(1 - k^2 t^2) sqrt(1 - h^2 t^2))`.
    let end = (k / s).min(1.0).asin();
    let sum = integral(0.0, end, |phi| {
        let sin = phi.sin();
        let v = e.at(k / sin, 1.0, 1.0);
        1.0 / (v * v * (1.0 - h2 / k2 * sin * sin).sqrt())
    }) / k;
    (2.0 * n.trunc() + 1.0) * sum * e.at(s, 1.0, 1.0)
}

/// `scipy.special.ellip_normal`: the normalization `gamma^p_n` of the Lame functions.
pub fn ellip_normal(h2: f64, k2: f64, n: f64, p: f64) -> f64 {
    if !(n.is_finite() && p.is_finite() && h2 > 0.0 && k2 > h2) {
        return f64::NAN;
    }
    let Some(e) = Lame::new(h2, k2, n as i64, p as i64) else {
        return f64::NAN;
    };
    let (h, k) = (h2.sqrt(), k2.sqrt());
    let square = |t: f64| e.at(t, 1.0, 1.0).powi(2);
    // Over `[h, k]` with the weight `1 / sqrt((t - h) (k - t))`: `t` by the cosine of an angle.
    let outer = |power: i32| {
        integral(0.0, PI, |angle| {
            let t = 0.5 * (h + k) - 0.5 * (k - h) * angle.cos();
            square(t) * t.powi(power) / ((t + h) * (t + k)).sqrt()
        })
    };
    // Over `[0, h]` with the weight `1 / sqrt(h - t)`: `t = h - u^2`.
    let inner = |power: i32| {
        integral(0.0, h.sqrt(), |u| {
            let t = h - u * u;
            2.0 * square(t) * t.powi(power) / ((t + h) * (k2 - t * t)).sqrt()
        })
    };
    let (first, second) = (outer(2) * inner(0), outer(0) * inner(2));
    // NaN, as SciPy, where the difference keeps no digits.
    if !((first - second).abs() > 1e-8 * first.abs()) {
        return f64::NAN;
    }
    8.0 * (first - second)
}
