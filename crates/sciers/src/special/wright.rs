//! Wright's Bessel function and the Wright omega function.
//!
//! `wright_bessel` sums its series of positive terms from the largest one outwards, or takes the
//! asymptotic expansion of `xsf/wright_bessel.h` (of SciPy, after Paris, with the first three
//! corrections). `wrightomega` iterates `w + ln w = z` by Newton's method.

// A negated comparison is how NaN takes the branch.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::f64::consts::PI;

use faer::c64;

use super::gamma::{gammaln, rgamma};
use super::integrals::lambertw;

/// Past this index of the largest term the asymptotic expansion is taken, if it holds.
const FAR: f64 = 3000.0;

/// The logarithm of the expansion for large `x`, if its last term is small enough.
fn asymptotic(a: f64, b: f64, x: f64) -> Option<f64> {
    let a1 = 1.0 + a;
    let z = (a * x).powf(1.0 / a1);
    let c1 = ((2.0 * a + 1.0) * (2.0 + a) - 12.0 * b * (1.0 + a - b)) / (24.0 * a1);
    let powers = [a, a * a, a * a * a, a * a * a * a];
    let [a_, a2, a3, a4] = powers;
    let (b2, b3, b4) = (b * b, b * b * b, b * b * b * b);
    let (b5, b6) = (b4 * b, b4 * b2);
    let c2 = (144.0 * b4 - 96.0 * b3 * (5.0 * a_ + 1.0) + 24.0 * b2 * (20.0 * a2 + 5.0 * a_ - 4.0)
        - 24.0 * b * a1 * (6.0 * a2 - 7.0 * a_ - 2.0)
        + (a + 2.0) * (2.0 * a + 1.0) * (2.0 * a2 - 19.0 * a_ + 2.0))
        / (1152.0 * a1 * a1);
    let c3 = (8640.0 * b6 - 8640.0 * b5 * (7.0 * a_ - 1.0)
        + 10800.0 * b4 * (14.0 * a2 - 7.0 * a_ - 2.0)
        - 1440.0 * b3 * (112.0 * a3 - 147.0 * a2 - 63.0 * a_ + 8.0)
        + 180.0 * b2 * (364.0 * a4 - 1288.0 * a3 - 567.0 * a2 + 392.0 * a_ + 76.0)
        - 180.0 * b * a1 * (20.0 * a4 - 516.0 * a3 + 417.0 * a2 + 172.0 * a_ - 12.0)
        - (a + 2.0)
            * (2.0 * a + 1.0)
            * (556.0 * a4 + 1628.0 * a3 - 9093.0 * a2 + 1628.0 * a_ + 556.0))
        / (414_720.0 * a1 * a1 * a1);
    let last = c3 / (z * z * z);
    // The terms fall about as `c3 / z^3` to the power 4/3.
    if !(last.abs() < 1e-9 && (c2 / (z * z)).abs() < 1e-5) {
        return None;
    }
    let sum = 1.0 - c1 / z + c2 / (z * z) - last;
    Some(z.ln() * (0.5 - b) + a1 / a * z + (sum / (2.0 * PI * a1).sqrt()).ln())
}

/// The logarithm of `sum x^k / (k! gamma(a k + b))`, for `a, b >= 0` and `x >= 0`.
fn ln_wright(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || a < 0.0 || b < 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if a.is_finite() {
            f64::INFINITY
        } else {
            f64::NAN
        };
    }
    if a.is_infinite() || b.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return -gammaln(b);
    }
    if a == 0.0 {
        return x - gammaln(b);
    }
    // For a huge `b`, `gamma(a k + b)` is `gamma(b) b^(a k)`, and the sum is an exponential.
    // The logarithms of the terms would all round to the same number.
    if b > 1e6 {
        let y = x * b.powf(-a);
        if (a * y.max(1.0)).powi(2) < 1e-12 * b {
            return y - gammaln(b);
        }
    }
    // The largest term is near `k (a k + b)^a = x`; for small `k` found by looking.
    let peak = (x * a.powf(-a)).powf(1.0 / (1.0 + a));
    if peak > FAR {
        if let Some(found) = asymptotic(a, b, x) {
            return found;
        }
        if peak > 1e7 {
            return f64::NAN;
        }
    }
    let ln_x = x.ln();
    let term = |k: f64| {
        let g = a * k + b;
        if g == 0.0 {
            f64::NEG_INFINITY
        } else {
            k * ln_x - gammaln(k + 1.0) - gammaln(g)
        }
    };
    // Climb to the largest term: the logarithms of the terms are concave in `k`.
    let mut top = (peak - b / (1.0 + a)).floor().max(0.0);
    let mut step = (top / 16.0).floor().max(1.0);
    loop {
        if term(top + step) > term(top) {
            top += step;
        } else if top >= step && term(top - step) > term(top) {
            top -= step;
        } else if step > 1.0 {
            step = (step / 2.0).floor();
        } else {
            break;
        }
    }
    let highest = term(top);
    if b > 1e15 || !highest.is_finite() {
        return f64::NAN;
    }
    let mut sum = 1.0;
    for way in [1.0, -1.0] {
        let mut k = top + way;
        while k >= 0.0 {
            let t = (term(k) - highest).exp();
            sum += t;
            // The first term can be 0, where `b` is, with larger ones after it.
            if t <= 1e-18 * sum && k > 0.0 {
                break;
            }
            if (k - top).abs() > 1e7 {
                return f64::NAN;
            }
            k += way;
        }
    }
    highest + sum.ln()
}

/// `scipy.special.wright_bessel`: `sum x^k / (k! gamma(a k + b))`.
pub fn wright_bessel(a: f64, b: f64, x: f64) -> f64 {
    if x == 0.0 && a >= 0.0 && a.is_finite() && b >= 0.0 {
        return rgamma(b);
    }
    ln_wright(a, b, x).exp()
}

/// `scipy.special.log_wright_bessel`: the logarithm of [`wright_bessel`].
pub fn log_wright_bessel(a: f64, b: f64, x: f64) -> f64 {
    ln_wright(a, b, x)
}

/// `scipy.special.wrightomega` of a real number: the `w` with `w + ln w = x`.
pub fn wrightomega(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x < -40.0 {
        return x.exp();
    }
    if x > 1e20 {
        return x;
    }
    let mut w = if x < -2.0 {
        x.exp()
    } else if x < 1.0 {
        (2.0 * (x - 1.0) / 3.0).exp()
    } else {
        x - x.ln()
    };
    for _ in 0..40 {
        let next = w - (w - x + w.ln()) * w / (1.0 + w);
        let next = if next > 0.0 { next } else { w / 2.0 };
        if (next - w).abs() <= 2e-16 * next {
            return next;
        }
        w = next;
    }
    w
}

/// `w + ln w - z` with the multiple of `2 pi i` taken off.
fn residual(w: c64, z: c64) -> c64 {
    let r = w.ln() + w - z;
    c64::new(r.re, r.im - 2.0 * PI * (r.im / (2.0 * PI)).round())
}

/// [`cwrightomega`] on the line `Im z = -pi` left of -1: the `w <= -1` with `w + ln(-w) = x`.
fn lower_line(x: f64) -> f64 {
    let mut w = if x > -3.0 {
        -1.0 - (-2.0 * (x + 1.0)).sqrt() + (x + 1.0) / 3.0
    } else {
        x - (-x).ln()
    };
    for _ in 0..60 {
        let step = (w + (-w).ln() - x) * w / (w + 1.0);
        if !(step.abs() > 2e-16 * w.abs()) {
            break;
        }
        w = (w - step).min(-1.0);
    }
    w
}

/// [`cwrightomega`] above the real line.
fn upper(z: c64) -> c64 {
    // About the branch point `-1 + i pi`, in `d = w + 1`: `d + ln(1 - d) = z - i pi + 1`.
    let u = c64::new(z.re + 1.0, z.im - PI);
    if u.norm() < 0.3 {
        if u == c64::new(0.0, 0.0) {
            return c64::new(-1.0, 0.0);
        }
        let high = u.im > 0.0;
        let mut d = c64::new(-2.0 * u.re, if u.im == 0.0 { 0.0 } else { -2.0 * u.im }).sqrt();
        if high {
            d = -d;
        }
        for _ in 0..30 {
            // `d + ln(1 - d)`, by its series where the two cancel.
            let f = if d.norm() < 0.2 {
                let (mut power, mut sum) = (d * d, c64::new(0.0, 0.0));
                let mut k = 2.0;
                while power.norm() / k > 1e-18 * sum.norm() {
                    sum -= power / k;
                    power *= d;
                    k += 1.0;
                }
                sum
            } else {
                d + (c64::new(1.0, 0.0) - d).ln()
            };
            let step = (f - u) * (c64::new(1.0, 0.0) - d) / (-d);
            d -= step;
            if step.norm() <= 2e-16 * d.norm() {
                break;
            }
        }
        return d - 1.0;
    }
    let k = ((z.im - PI) / (2.0 * PI)).ceil() as i64;
    if k == 0 && z.re < -40.0 {
        return z.exp();
    }
    let mut w = if k == 0 && z.re < -2.0 {
        z.exp()
    } else if z.re.abs() < 30.0 && z.im < 30.0 {
        lambertw(z.exp(), k)
    } else {
        z - z.ln()
    };
    for _ in 0..40 {
        let step = residual(w, z) * w / (w + 1.0);
        if !(step.norm().is_finite()) {
            break;
        }
        w -= step;
        if step.norm() <= 2e-16 * w.norm() {
            break;
        }
    }
    w
}

/// `scipy.special.wrightomega` of a complex number: the function of Lambert `W_k(e^z)` of the
/// branch that makes it continuous in `z`, away from the lines `Im z = +-pi` left of -1.
pub fn cwrightomega(z: c64) -> c64 {
    let (x, y) = (z.re, z.im);
    if x.is_nan() || y.is_nan() {
        return c64::new(f64::NAN, f64::NAN);
    }
    if x == f64::NEG_INFINITY && -PI < y && y <= PI {
        let re = if y.abs() <= PI / 2.0 { 0.0 } else { -0.0 };
        return c64::new(re, if y.is_sign_positive() { 0.0 } else { -0.0 });
    }
    if x.is_infinite() || y.is_infinite() {
        return z;
    }
    if y == 0.0 {
        return c64::new(wrightomega(x), y);
    }
    if x.abs() > 1e20 || y.abs() > 1e20 {
        return z;
    }
    if y > 0.0 {
        upper(z)
    } else if y == -PI && x <= -1.0 {
        c64::new(lower_line(x), 0.0)
    } else {
        upper(z.conj()).conj()
    }
}
