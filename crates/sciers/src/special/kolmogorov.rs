//! The distributions of Kolmogorov and Smirnov, Owen's T function and the Tukey-Lambda
//! distribution, from their series and integrals.

use std::f64::consts::PI;
use std::sync::OnceLock;

use super::erf::{erfc, ndtr};
use super::incomplete::beta_prefix;
use super::inverse::{Solved, solve};
use super::orthogonal::{Family, gauss_points};

/// The distribution function and the survival function of the largest distance `D` between the
/// empirical distribution and the true one, times `sqrt(n)`, for large `n`.
pub(crate) fn kolmogorov_pair(x: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    if x < 0.82 {
        // Jacobi's theta series, which converges fast for small x.
        let t = -PI * PI / (8.0 * x * x);
        let sum: f64 = (0..6)
            .map(|k| (t * f64::from((2 * k + 1) * (2 * k + 1))).exp())
            .sum();
        // Near 0 the sum is 0 before the factor `1 / x` is infinite.
        let p = if sum == 0.0 {
            0.0
        } else {
            (2.0 * PI).sqrt() / x * sum
        };
        (p, 1.0 - p)
    } else {
        let t = -2.0 * x * x;
        let sum: f64 = (1..12)
            .rev()
            .map(|k| (t * f64::from(k * k)).exp() * if k % 2 == 1 { 1.0 } else { -1.0 })
            .sum();
        let q = 2.0 * sum;
        (1.0 - q, q)
    }
}

/// The density of Kolmogorov's distribution, from the series of [`kolmogorov_pair`].
pub(crate) fn kolmogorov_density(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x < 0.82 {
        let sum: f64 = (0..6)
            .map(|k| {
                let a = PI * PI * f64::from((2 * k + 1) * (2 * k + 1)) / 8.0;
                (-a / (x * x)).exp() * (2.0 * a / (x * x) - 1.0)
            })
            .sum();
        let p = (2.0 * PI).sqrt() / (x * x) * sum;
        // Past the smallest exponential, the powers of `x` overflow.
        if p.is_nan() { 0.0 } else { p }
    } else {
        let t = -2.0 * x * x;
        let sum: f64 = (1..12)
            .rev()
            .map(|k| {
                let k2 = f64::from(k * k);
                (t * k2).exp() * k2 * if k % 2 == 1 { 1.0 } else { -1.0 }
            })
            .sum();
        if sum == 0.0 { 0.0 } else { 8.0 * x * sum }
    }
}

/// The survival function of Kolmogorov's distribution.
pub fn kolmogorov(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    kolmogorov_pair(x).1
}

/// The inverse of [`kolmogorov`].
pub fn kolmogi(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p == 1.0 {
        return 0.0;
    }
    let f = |x: f64| {
        let (below, above) = kolmogorov_pair(x);
        if p < 0.5 {
            p - above
        } else {
            below - (1.0 - p)
        }
    };
    match solve(f, 0.0, 1000.0, 0.8) {
        Solved::At(x) => x,
        _ => f64::NAN,
    }
}

/// The survival function of the largest distance `D+` of the empirical distribution of `n`
/// points above the true one, by the sum of Birnbaum and Tingey, of positive terms.
fn smirnov_above(n: f64, d: f64) -> f64 {
    if d <= 0.0 {
        return 1.0;
    }
    if d >= 1.0 {
        return 0.0;
    }
    // One term is left of the complementary sum.
    if n * d <= 1.0 {
        return 1.0 - d * (1.0 + d).powf(n - 1.0);
    }
    if n > 1e7 {
        // The limit, with its first correction.
        let z = (6.0 * n * d + 1.0).powi(2) / (18.0 * n);
        return (-z).exp();
    }
    let top = (n * (1.0 - d)).floor() as u64;
    let term = |j: u64| {
        let j = j as f64;
        let q = d + j / n;
        let rest = (n * (1.0 - d) - j) / n;
        if j == 0.0 {
            // (1 - d)^n
            (n * (-d).ln_1p()).exp()
        } else if rest <= 0.0 {
            if j == n { q.powf(n - 1.0) * d } else { 0.0 }
        } else {
            // d / q times the probability of j of n at q.
            d / q * beta_prefix(j + 1.0, n - j + 1.0, q, rest) / (q * rest * (n + 1.0))
        }
    };
    (0..=top).map(term).sum::<f64>().min(1.0)
}

/// The density of Smirnov's one-sided distribution of `n` points, minus the slope of
/// [`smirnov`], for a whole `n >= 1` and `d` in `[0, 1]`.
pub(crate) fn smirnov_density(n: f64, d: f64) -> f64 {
    if n * d <= 1.0 {
        return (1.0 + d).powf(n - 2.0) * (1.0 + n * d);
    }
    if d >= 1.0 {
        return if n == 1.0 { 1.0 } else { 0.0 };
    }
    if n > 1e7 {
        return 2.0 / 3.0 * (6.0 * n * d + 1.0) * smirnov_above(n, d);
    }
    let top = (n * (1.0 - d)).floor() as u64;
    let term = |j: u64| {
        let j = j as f64;
        let q = d + j / n;
        let rest = (n * (1.0 - d) - j) / n;
        if j == 0.0 {
            n * ((n - 1.0) * (-d).ln_1p()).exp()
        } else if rest <= 0.0 {
            0.0
        } else {
            let value = d / q * beta_prefix(j + 1.0, n - j + 1.0, q, rest) / (q * rest * (n + 1.0));
            value * ((n - j) / rest - 1.0 / d - (j - 1.0) / q)
        }
    };
    (0..=top).map(term).sum::<f64>().max(0.0)
}

/// The survival function of Smirnov's one-sided distribution of `n` points, the integer part of
/// `n`.
pub fn smirnov(n: f64, d: f64) -> f64 {
    let n = n.trunc();
    if d.is_nan() || !(n > 0.0 && (0.0..=1.0).contains(&d)) || n.is_infinite() {
        return f64::NAN;
    }
    smirnov_above(n, d)
}

/// The inverse of [`smirnov`] in `d`.
pub fn smirnovi(n: f64, p: f64) -> f64 {
    let n = n.trunc();
    if p.is_nan() || !(n > 0.0 && (0.0..=1.0).contains(&p)) || n.is_infinite() {
        return f64::NAN;
    }
    if p == 0.0 {
        return 1.0;
    }
    if p == 1.0 {
        return 0.0;
    }
    // Below 1 / n the distribution function is d (1 + d)^(n - 1), which keeps the digits of d.
    let first = 1.0 / n;
    let low = |d: f64| d * (1.0 + d).powf(n - 1.0);
    let q = 1.0 - p;
    let solved = if q <= low(first) {
        solve(|d| low(d) - q, 0.0, first, q)
    } else {
        solve(
            |d| p - smirnov_above(n, d),
            first,
            1.0,
            (-p.ln() / (2.0 * n)).sqrt(),
        )
    };
    match solved {
        Solved::At(d) => d,
        _ => f64::NAN,
    }
}

/// The points and weights of Gauss's quadrature of 40 points on `[0, 1]`.
fn gauss() -> &'static [(f64, f64)] {
    static POINTS: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    POINTS.get_or_init(|| {
        let (x, w, _) = gauss_points(Family::Legendre, 40).expect("40 points of Legendre");
        let values = |a: &numers::Array| a.to_vec::<f64>().expect("f64");
        values(&x)
            .into_iter()
            .zip(values(&w))
            .map(|(x, w)| (0.5 * (x + 1.0), 0.5 * w))
            .collect()
    })
}

/// `T(h, a)` for `h >= 0` and `0 <= a <= 1`, by its integral.
fn owens_integral(h: f64, a: f64) -> f64 {
    // Beyond x = 9 / h, the integrand is below exp(-40) of where it starts.
    let end = if h * a > 9.0 { 9.0 / h } else { a };
    let half = -0.5 * h * h;
    let sum: f64 = gauss()
        .iter()
        .map(|&(t, w)| {
            let x = end * t;
            w * (half * x * x).exp() / (1.0 + x * x)
        })
        .sum();
    (half).exp() * end * sum / (2.0 * PI)
}

/// Owen's T function, the probability that `X > h` and `0 < Y < a X` for independent standard
/// normal `X` and `Y`.
pub fn owens_t(h: f64, a: f64) -> f64 {
    if h.is_nan() || a.is_nan() {
        return f64::NAN;
    }
    let (h, sign, a) = (h.abs(), 1.0_f64.copysign(a), a.abs());
    let value = if h.is_infinite() || a == 0.0 {
        0.0
    } else if h == 0.0 {
        a.atan() / (2.0 * PI)
    } else if a <= 1.0 {
        owens_integral(h, a)
    } else {
        // T(h, a) + T(ah, 1/a) = (Phi(h) Q(ah) + Phi(ah) Q(h)) / 2, where Q = 1 - Phi.
        let above = |z: f64| 0.5 * erfc(z / std::f64::consts::SQRT_2);
        let ah = a * h;
        let swapped = if ah.is_infinite() {
            0.0
        } else {
            owens_integral(ah, 1.0 / a)
        };
        0.5 * (ndtr(h) * above(ah) + ndtr(ah) * above(h)) - swapped
    };
    sign * value
}

/// The distribution function of the Tukey-Lambda distribution: the `p` with
/// `(p^lambda - (1 - p)^lambda) / lambda = x`.
pub fn tklmbda(x: f64, lambda: f64) -> f64 {
    if x.is_nan() || lambda.is_nan() {
        return f64::NAN;
    }
    if lambda > 0.0 && x.abs() >= 1.0 / lambda {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    if x.is_infinite() {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    if x == 0.0 {
        return 0.5;
    }
    if lambda.abs() < 1e-30 {
        return super::elementary::expit(x);
    }
    // The distribution is symmetric; solve for the lower tail, for the logarithm of p.
    let below = -x.abs();
    let quantile = |t: f64| {
        let p = t.exp();
        let q = -(-p).ln_1p();
        ((lambda * t).exp_m1() - (-lambda * q).exp_m1()) / lambda - below
    };
    // For s = -ln(p), the quantile falls.
    let p = match solve(|s| -quantile(-s), std::f64::consts::LN_2, 750.0, 1.0) {
        Solved::At(s) => (-s).exp(),
        Solved::Above => 0.0,
        _ => f64::NAN,
    };
    if x < 0.0 { p } else { 1.0 - p }
}
