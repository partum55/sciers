//! The error function, the normal distribution and their inverses.

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

/// `2 / sqrt(pi)`
const FRAC_2_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

/// `exp(-x^2)`, with the digits that rounding the square would lose.
pub(super) fn exp_neg_square(x: f64) -> f64 {
    if x.abs() > 1e3 {
        return 0.0;
    }
    let z = (x * 16.0).round() / 16.0;
    (-z * z).exp() * (-(x - z) * (x + z)).exp()
}

/// `exp(-x^2 / 2)`, likewise.
pub(super) fn exp_neg_half_square(x: f64) -> f64 {
    if x.abs() > 1e3 {
        return 0.0;
    }
    let z = (x * 16.0).round() / 16.0;
    (-0.5 * z * z).exp() * (-0.5 * (x - z) * (x + z)).exp()
}

/// `exp(x^2) * erfc(x)` for `x >= 0`: Chebyshev polynomials in `2 / (2 + x)`.
fn erfcx_right(x: f64) -> f64 {
    const C: [f64; 29] = [
        0.5770337386164697,
        0.3554369212704985,
        0.06509515882878653,
        0.003671142395836639,
        -0.0011128447433526325,
        -0.0001607582991537808,
        3.278031574173137e-05,
        5.442441645505016e-06,
        -1.5154665553171482e-06,
        -1.4297608181169865e-07,
        8.234608827419493e-08,
        -1.2962846852306563e-09,
        -4.154721631015199e-09,
        6.347058278362811e-10,
        1.4320822712256225e-10,
        -6.160390105204585e-11,
        2.0612138554721698e-12,
        3.5714931488477042e-12,
        -8.586422843251796e-13,
        -6.14560021379063e-14,
        7.418725748596617e-14,
        -1.2895042755032325e-14,
        -2.358726385710632e-15,
        1.5729349381685912e-15,
        -2.2782966239546465e-16,
        -6.31233045075643e-17,
        3.5916763531814925e-17,
        -5.049809149847729e-18,
        -1.5324541113154899e-18,
    ];
    let t = 2.0 / (2.0 + x);
    let y = 2.0 * (2.0 * t - 1.0);
    let (mut b1, mut b2) = (0.0, 0.0);
    for &c in C[1..].iter().rev() {
        (b1, b2) = (y * b1 - b2 + c, b1);
    }
    t * (0.5 * y * b1 - b2 + C[0])
}

/// The error function.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.abs() < 1.0 {
        return erf_series(x);
    }
    if x.abs() > 6.0 {
        return 1f64.copysign(x);
    }
    (1.0 - exp_neg_square(x) * erfcx_right(x.abs())).copysign(x)
}

/// The error function by its power series.
fn erf_series(x: f64) -> f64 {
    let y = x * x;
    // Terms (-y)^k / (k! (2 k + 1)), enough of them for |x| <= 1.
    let mut sum = 0.0;
    for k in (1..=20).rev() {
        let k = f64::from(k);
        // Horner's scheme on 1 / (2 k + 1) with the factorials taken in on the way.
        sum = -y / k * (1.0 / (2.0 * k + 1.0) + sum);
    }
    FRAC_2_SQRT_PI * (x + x * sum)
}

/// `1 - erf(x)`, exact where that is small.
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x < 0.0 {
        return if x < -6.0 { 2.0 } else { 1.0 + erf(-x) };
    }
    if x < 0.5 {
        return 1.0 - erf_series(x);
    }
    exp_neg_square(x) * erfcx_right(x)
}

/// `exp(x^2) * erfc(x)`
pub fn erfcx(x: f64) -> f64 {
    if x >= 0.0 || x.is_nan() {
        return erfcx_right(x);
    }
    2.0 / exp_neg_square(x) - erfcx_right(-x)
}

/// The imaginary error function, `-i * erf(i * x)`.
pub fn erfi(x: f64) -> f64 {
    if x.abs() > 30.0 {
        return f64::INFINITY.copysign(x);
    }
    let y = x * x;
    if y > 45.0 {
        // The asymptotic series, whose smallest term is far below the precision.
        let (mut sum, mut term, mut k) = (1.0, 1.0f64, 1.0);
        while term > 1e-17 && k < y {
            term *= (2.0 * k - 1.0) / (2.0 * y);
            sum += term;
            k += 1.0;
        }
        let half = exp_neg_half_square(x);
        return 1.0 / half / (PI.sqrt() * x) * sum / half;
    }
    let (mut sum, mut power, mut k) = (0.0, 1.0, 1.0);
    loop {
        power *= y / k;
        let t = power / (2.0 * k + 1.0);
        sum += t;
        if t <= 1e-17 * sum || t.is_nan() || t == 0.0 {
            break;
        }
        k += 1.0;
    }
    FRAC_2_SQRT_PI * (x + x * sum)
}

/// The integral of Dawson, `sqrt(pi) / 2 * exp(-x^2) * erfi(x)`.
pub fn dawsn(x: f64) -> f64 {
    let y = x * x;
    if y > 45.0 {
        let (mut sum, mut term, mut k) = (1.0, 1.0f64, 1.0);
        while term > 1e-17 && k < y {
            term *= (2.0 * k - 1.0) / (2.0 * y);
            sum += term;
            k += 1.0;
        }
        return 0.5 / x * sum;
    }
    PI.sqrt() / 2.0 * exp_neg_square(x) * erfi(x)
}

/// The inverse of [`erf`].
pub fn erfinv(y: f64) -> f64 {
    let a = y.abs();
    if a > 1.0 || y.is_nan() {
        return f64::NAN;
    }
    if a > 0.5 {
        return inverse_tail(1.0 - a).copysign(y);
    }
    // Two terms of the inverse series, then the method of Halley.
    let s = y / FRAC_2_SQRT_PI;
    let mut x = s + s.powi(3) / 3.0;
    if a < 1e-9 {
        return s;
    }
    for _ in 0..4 {
        let e = (erf_series(x) - y) / (FRAC_2_SQRT_PI * (-x * x).exp());
        let step = e / (1.0 + x * e);
        x -= step;
        if step.abs() < 1e-9 * x.abs() {
            break;
        }
    }
    x
}

/// The `x > 0` with `erfc(x) = p`, for `p <= 0.5`, by the method of Newton on logarithms.
fn inverse_tail(p: f64) -> f64 {
    if p == 0.0 {
        return f64::INFINITY;
    }
    let goal = p.ln();
    let mut x = if p > 1e-3 {
        // Winitzki's approximation.
        let l = goal + (2.0 - p).ln();
        let c = 2.0 / (PI * 0.147) + 0.5 * l;
        ((c * c - l / 0.147).sqrt() - c).sqrt()
    } else {
        let t = (-goal).sqrt();
        (-goal - (t * PI.sqrt()).ln()).sqrt()
    };
    for _ in 0..20 {
        let e = erfcx_right(x);
        let step = (e.ln() - x * x - goal) * e / FRAC_2_SQRT_PI;
        x += step;
        if step.abs() < 1e-9 * x {
            // Converges quadratically, so once more does.
            let e = erfcx_right(x);
            return x + (e.ln() - x * x - goal) * e / FRAC_2_SQRT_PI;
        }
    }
    x
}

/// The inverse of [`erfc`].
pub fn erfcinv(y: f64) -> f64 {
    if !(0.0..=2.0).contains(&y) {
        return f64::NAN;
    }
    if y < 0.5 {
        inverse_tail(y)
    } else if y <= 1.5 {
        -erfinv(y - 1.0)
    } else {
        -inverse_tail(2.0 - y)
    }
}

/// The distribution function of the normal distribution.
pub fn ndtr(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.abs() < 1.0 {
        return 0.5 + 0.5 * erf(x * FRAC_1_SQRT_2);
    }
    let tail = 0.5 * exp_neg_half_square(x) * erfcx_right(x.abs() * FRAC_1_SQRT_2);
    if x > 0.0 { 1.0 - tail } else { tail }
}

/// The logarithm of [`ndtr`].
pub fn log_ndtr(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > -1.0 {
        return (-ndtr(-x)).ln_1p();
    }
    -0.5 * x * x + (0.5 * erfcx_right(-x * FRAC_1_SQRT_2)).ln()
}

/// The inverse of [`ndtr`].
pub fn ndtri(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p < 0.25 {
        -SQRT_2 * inverse_tail(2.0 * p)
    } else {
        SQRT_2 * erfinv(2.0 * p - 1.0)
    }
}

/// The inverse of [`log_ndtr`].
pub fn ndtri_exp(y: f64) -> f64 {
    if y > 0.0 || y.is_nan() {
        return f64::NAN;
    }
    if y > -1e-2 {
        return -ndtri(-y.exp_m1());
    }
    if y > -5.0 {
        return ndtri(y.exp());
    }
    if y < -1e20 {
        return -SQRT_2 * (-y).sqrt();
    }
    // Newton's method on log_ndtr(-x) = y.
    let mut x = (-2.0 * y - (-4.0 * PI * y).ln()).max(0.5).sqrt();
    for _ in 0..30 {
        let e = erfcx_right(x * FRAC_1_SQRT_2);
        let f = -0.5 * x * x + (0.5 * e).ln() - y;
        let step = f * e / FRAC_2_SQRT_PI * SQRT_2;
        x += step;
        if step.abs() < 1e-15 * x {
            break;
        }
    }
    -x
}
