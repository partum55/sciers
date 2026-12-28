//! Combinations of elementary functions that are exact, or defined, where plain formulas are not.

use std::ops::{Add, Div, Mul, Sub};

use faer::c64;

/// `f`, compiled for the fused multiplication of the processor, which without is a call. Not for its
/// widest vectors, as [`crate::par::simd`] is: in sums of numbers that wait for each other they cost
/// more than they save.
#[inline(always)]
pub(super) fn fused<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    if let Some(v3) = faer::traits::pulp::x86::V3::try_new() {
        return v3.vectorize(f);
    }
    f()
}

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

/// `2^x`
pub fn exp2(x: f64) -> f64 {
    x.exp2()
}

/// `10^x`
pub fn exp10(x: f64) -> f64 {
    10.0_f64.powf(x)
}

/// The cube root, negative for negative `x`.
pub fn cbrt(x: f64) -> f64 {
    x.cbrt()
}

/// `exp(x) - 1`
pub fn expm1(x: f64) -> f64 {
    x.exp_m1()
}

/// `ln(1 + x)`
pub fn log1p(x: f64) -> f64 {
    x.ln_1p()
}

/// `cos(x) - 1`
pub fn cosm1(x: f64) -> f64 {
    let s = (0.5 * x).sin();
    // 0 and not -0 at 0.
    0.0 - 2.0 * s * s
}

/// [`expm1`] of a complex number.
pub fn cexpm1(z: c64) -> c64 {
    if z.im == 0.0 {
        return c64::new(z.re.exp_m1(), z.im);
    }
    // At the infinities, as the exponential goes in the direction of `y`.
    if z.re == f64::NEG_INFINITY {
        return c64::new(-1.0, 0.0);
    }
    if z.re == f64::INFINITY {
        return match z.im.is_finite() {
            true => c64::new(z.re * z.im.cos(), z.re * z.im.sin()),
            false => c64::new(z.re, f64::NAN),
        };
    }
    // exp(x) cos(y) - 1 = (exp(x) - 1) cos(y) + (cos(y) - 1)
    let e = z.re.exp();
    let re = match z.re <= -40.0 {
        true => -1.0,
        false => z.re.exp_m1() * z.im.cos() + cosm1(z.im),
    };
    c64::new(re, e * z.im.sin())
}

/// [`log1p`] of a complex number.
pub fn clog1p(z: c64) -> c64 {
    let (x, y) = (z.re, z.im);
    if y == 0.0 && x >= -1.0 {
        return c64::new(x.ln_1p(), y);
    }
    let im = y.atan2(x + 1.0);
    if !(x.abs() < 0.7 && y.abs() < 1.5) {
        return c64::new((x + 1.0).hypot(y).ln(), im);
    }
    // |1 + z|^2 - 1 = 2x + x^2 + y^2, with the rounding errors of the squares and sums, as they
    // cancel near the circle |1 + z| = 1.
    let (xx, yy) = (x * x, y * y);
    let (xe, ye) = (x.mul_add(x, -xx), y.mul_add(y, -yy));
    let two_sum = |a: f64, b: f64| {
        let s = a + b;
        let t = s - a;
        (s, (a - (s - t)) + (b - t))
    };
    let (s, e1) = two_sum(2.0 * x, xx);
    let (s, e2) = two_sum(s, yy);
    c64::new(0.5 * (s + (e1 + e2 + xe + ye)).ln_1p(), im)
}

/// The sine and cosine of an angle in degrees, exact at the multiples of 90, and 0 beyond
/// `1e14`, where no digits of it are left.
fn sincos_degrees(x: f64) -> (f64, f64) {
    if x.abs() > 1e14 {
        return (0.0, 0.0);
    }
    let quarter = (x / 90.0).round_ties_even();
    let rest = (x - 90.0 * quarter).to_radians();
    let (s, c) = rest.sin_cos();
    match (quarter as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// The sine of an angle in degrees.
pub fn sindg(x: f64) -> f64 {
    sincos_degrees(x).0
}

/// The cosine of an angle in degrees.
pub fn cosdg(x: f64) -> f64 {
    // Zeros are positive.
    sincos_degrees(x).1 + 0.0
}

/// The tangent of an angle in degrees, infinite at 90 and so on.
pub fn tandg(x: f64) -> f64 {
    tancot(x, false)
}

/// The cotangent of an angle in degrees, infinite at 0 and so on.
pub fn cotdg(x: f64) -> f64 {
    tancot(x, true)
}

fn tancot(angle: f64, cotangent: bool) -> f64 {
    let x = angle.abs();
    if x > 1e14 {
        return 0.0;
    }
    let mut sign = 1.0_f64.copysign(angle);
    let mut x = x % 180.0;
    if cotangent {
        if x <= 90.0 {
            x = 90.0 - x;
        } else {
            x -= 90.0;
            sign = -sign;
        }
    } else if x > 90.0 {
        x = 180.0 - x;
        sign = -sign;
    }
    if x == 0.0 {
        sign * 0.0
    } else if x == 45.0 {
        sign
    } else if x == 90.0 {
        f64::INFINITY
    } else {
        sign * x.to_radians().tan()
    }
}

/// The angle of `d` degrees, `m` minutes and `s` seconds, in radians.
pub fn radian(d: f64, m: f64, s: f64) -> f64 {
    ((d * 60.0 + m) * 60.0 + s) * (std::f64::consts::PI / 648_000.0)
}

/// The nearest integer, the even one of two that are as near.
pub fn round(x: f64) -> f64 {
    x.round_ties_even()
}

/// `ln(1 + exp(x))`
pub fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// The periodic sinc function, or Dirichlet's: `sin(n x / 2) / (n sin(x / 2))` for positive
/// integers `n`, NaN for other `n`.
pub fn diric(x: f64, n: f64) -> f64 {
    if n <= 0.0 || n != n.floor() {
        return f64::NAN;
    }
    let half = x / 2.0;
    let d = half.sin();
    if d.abs() < 1e-7 {
        let z = (half / std::f64::consts::PI).round_ties_even();
        return (-1.0_f64).powf(z * (n - 1.0));
    }
    (n * half).sin() / (n * d)
}

/// [`boxcox`] of `1 + x`.
pub fn boxcox1p(x: f64, lambda: f64) -> f64 {
    let ln = x.ln_1p();
    if lambda.abs() < 1e-19 || (ln.abs() < 1e-289 && lambda.abs() < 1e273) {
        ln
    } else if lambda * ln < 709.78 {
        (lambda * ln).exp_m1() / lambda
    } else {
        (lambda * ln - lambda.abs().ln()).exp().copysign(lambda) - 1.0 / lambda
    }
}

/// The inverse of [`boxcox1p`].
pub fn inv_boxcox1p(y: f64, lambda: f64) -> f64 {
    if lambda == 0.0 {
        y.exp_m1()
    } else if (lambda * y).abs() < 1e-154 {
        y
    } else if lambda * y < 1.79e308 {
        ((lambda * y).ln_1p() / lambda).exp_m1()
    } else {
        let shifted = lambda.signum() * (y + 1.0 / lambda);
        ((shifted.ln() + lambda.abs().ln()) / lambda).exp_m1()
    }
}

/// The loss of pseudo-Huber, `delta^2 (sqrt(1 + (r / delta)^2) - 1)`.
pub fn pseudo_huber(delta: f64, r: f64) -> f64 {
    if delta < 0.0 {
        return f64::INFINITY;
    }
    if delta == 0.0 || r == 0.0 {
        return 0.0;
    }
    let v = r / delta;
    delta * delta * (0.5 * (v * v).ln_1p()).exp_m1()
}

/// `x^y - 1`
pub fn powm1(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 0.0;
    }
    if x == 0.0 {
        return match y < 0.0 {
            true => f64::INFINITY,
            false if y > 0.0 => -1.0,
            false => f64::NAN,
        };
    }
    // As SciPy, for which an infinite power is not a whole number.
    if x < 0.0 && (y.trunc() != y || y.is_infinite()) {
        return f64::NAN;
    }
    // ln(x) from x - 1, which is exact, near 1.
    let ln = match (0.5..2.0).contains(&x) {
        true => (x - 1.0).ln_1p(),
        false => x.abs().ln(),
    };
    let odd = x < 0.0 && (y % 2.0).abs() == 1.0;
    if !odd && (y * ln).abs() < 0.5 {
        (y * ln).exp_m1()
    } else {
        x.powf(y) - 1.0
    }
}

/// The arithmetic-geometric mean of two numbers of the same sign.
pub fn agm(a: f64, b: f64) -> f64 {
    if a.is_nan()
        || b.is_nan()
        || (a < 0.0 && b > 0.0)
        || (a > 0.0 && b < 0.0)
        || ((a.is_infinite() || b.is_infinite()) && (a == 0.0 || b == 0.0))
    {
        return f64::NAN;
    }
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if a == b {
        return a;
    }
    if a < 0.0 {
        return -agm(-a, -b);
    }
    let (mut a, mut b) = (a, b);
    let mut mean = 0.5 * a + 0.5 * b;
    for _ in 0..30 {
        if (mean - a).abs() <= 2e-16 * mean
            || (mean - b).abs() <= 2e-16 * mean
            || mean.is_infinite()
        {
            break;
        }
        (a, b) = (mean, a.sqrt() * b.sqrt());
        mean = 0.5 * a + 0.5 * b;
    }
    mean
}
