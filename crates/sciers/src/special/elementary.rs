//! Combinations of elementary functions that are exact, or defined, where plain formulas are not.

use std::ops::{Add, Div, Mul, Sub};

/// `b + a(1) / (b(1) + a(2) / (b(2) + ...))`, where `terms(k)` gives `a(k)` and `b(k)`, of real or
/// complex numbers, the magnitude of which is `size`.
///
/// With `A(k) / B(k)` for the fraction cut off after `k` terms, both `A(k) / A(k - 1)` and
/// `B(k) / B(k - 1)` go from one term to the next by `r -> b(k) + a(k) / r`, and their quotient is
/// the factor between two cuts. That is the method of Lentz.
pub(super) fn continued_fraction<T>(
    b: T,
    terms: impl Fn(f64) -> (T, T),
    size: impl Fn(T) -> f64,
) -> T
where
    T: Copy + From<f64> + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let nonzero = |r: T| if size(r) < 1e-300 { 1e-300.into() } else { r };
    let mut value = nonzero(b);
    let (mut above, mut below) = (value, T::from(1e300)); // B(-1) is 0
    for k in 1..10_000_000 {
        let (a, b) = terms(f64::from(k));
        above = nonzero(b + a / above);
        below = nonzero(b + a / below);
        let factor = above / below;
        value = value * factor;
        if size(factor - 1.0.into()) < 3e-16 {
            break;
        }
    }
    value
}

/// The logistic function, `1 / (1 + exp(-x))`.
pub fn expit(x: f64) -> f64 {
    if x < 0.0 {
        let e = x.exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// The inverse of [`expit`], `ln(p / (1 - p))`.
pub fn logit(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if (0.3..=0.65).contains(&p) {
        let s = 2.0 * (p - 0.5); // exact
        s.ln_1p() - (-s).ln_1p()
    } else {
        (p / (1.0 - p)).ln()
    }
}

/// The logarithm of [`expit`].
pub fn log_expit(x: f64) -> f64 {
    if x < 0.0 {
        x - x.exp().ln_1p()
    } else {
        -(-x).exp().ln_1p()
    }
}

/// `x * ln(y)`, and 0 where `x` is 0.
pub fn xlogy(x: f64, y: f64) -> f64 {
    if x == 0.0 && !y.is_nan() {
        0.0
    } else {
        x * y.ln()
    }
}

/// `x * ln(1 + y)`, and 0 where `x` is 0.
pub fn xlog1py(x: f64, y: f64) -> f64 {
    if x == 0.0 && !y.is_nan() {
        0.0
    } else {
        x * y.ln_1p()
    }
}

/// The entropy of a probability, `-x * ln(x)`, and minus infinity for `x < 0`.
pub fn entr(x: f64) -> f64 {
    if x > 0.0 {
        -x * x.ln()
    } else if x == 0.0 {
        0.0
    } else if x.is_nan() {
        x
    } else {
        f64::NEG_INFINITY
    }
}

/// The relative entropy of probabilities, `x * ln(x / y)`.
pub fn rel_entr(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x > 0.0 && y > 0.0 {
        let r = x / y;
        if 0.5 < r && r < 2.0 {
            return x * ((x - y) / y).ln_1p();
        }
        if f64::MIN_POSITIVE < r && r < f64::INFINITY {
            return x * r.ln();
        }
        return x * (x.ln() - y.ln());
    }
    if x == 0.0 && y >= 0.0 {
        0.0
    } else {
        f64::INFINITY
    }
}

/// The divergence of Kullback and Leibler, `x * ln(x / y) - x + y`.
pub fn kl_div(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        f64::NAN
    } else if x > 0.0 && y > 0.0 {
        x * (x / y).ln() - x + y
    } else if x == 0.0 && y >= 0.0 {
        y
    } else {
        f64::INFINITY
    }
}

/// `(exp(x) - 1) / x`, and 1 at 0.
pub fn exprel(x: f64) -> f64 {
    if x.abs() < f64::EPSILON {
        1.0
    } else if x > 717.0 {
        f64::INFINITY // nearly there, and near the limit of exp
    } else {
        x.exp_m1() / x
    }
}

/// The loss of Huber: a parabola up to `delta`, a line beyond.
pub fn huber(delta: f64, r: f64) -> f64 {
    if delta < 0.0 {
        f64::INFINITY
    } else if r.abs() <= delta {
        0.5 * r * r
    } else {
        delta * (r.abs() - 0.5 * delta)
    }
}

/// The transformation of Box and Cox, `(x^lambda - 1) / lambda`, and `ln(x)` for `lambda = 0`.
pub fn boxcox(x: f64, lambda: f64) -> f64 {
    let ln = lambda * x.ln();
    if lambda.abs() < 1e-19 {
        x.ln()
    } else if ln > 709.78 {
        // The power alone may be out of range.
        (ln - lambda.abs().ln()).exp().copysign(lambda)
    } else {
        ln.exp_m1() / lambda
    }
}

/// The inverse of [`boxcox`].
pub fn inv_boxcox(y: f64, lambda: f64) -> f64 {
    if lambda == 0.0 {
        y.exp()
    } else if y.is_finite() && lambda * y == f64::INFINITY {
        ((lambda.abs().ln() + y.abs().ln()) / lambda).exp()
    } else {
        ((lambda * y).ln_1p() / lambda).exp()
    }
}
