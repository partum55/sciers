//! Elliptic, exponential, sine and cosine integrals, and the function of Lambert.

use std::f64::consts::{FRAC_PI_2, PI};

use faer::c64;

use super::elementary::continued_fraction;
use super::gamma::{EULER, rgamma};

/// The arithmetic-geometric mean of 1 and `b`, and the sum of `2^(n - 1) c(n)^2` over its steps,
/// where `c(0)^2` is `m = 1 - b^2`.
fn mean(b: f64, m: f64) -> (f64, f64) {
    let (mut a, mut b) = (1.0, b);
    let (mut sum, mut power) = (0.5 * m, 1.0);
    for _ in 0..60 {
        let c = 0.5 * (a - b);
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
        sum += power * c * c;
        power *= 2.0;
        if c.abs() <= 1e-17 * a || c.abs() < 1e-9 * a && power * c * c < 1e-17 * sum.abs() {
            break;
        }
    }
    // One more step, to second order.
    (0.5 * (a + b), sum)
}

/// The complete elliptic integral of the first kind, of the parameter `m = k^2`.
pub fn ellipk(m: f64) -> f64 {
    ellipkm1(1.0 - m)
}

/// [`ellipk`] at `1 - p`, exact near its singularity.
pub fn ellipkm1(p: f64) -> f64 {
    if p < 0.0 || p.is_nan() {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p.is_infinite() {
        return 0.0;
    }
    FRAC_PI_2 / mean(p.sqrt(), 1.0 - p).0
}

/// The complete elliptic integral of the second kind, of the parameter `m = k^2`.
pub fn ellipe(m: f64) -> f64 {
    if m > 1.0 || m.is_nan() {
        return f64::NAN;
    }
    if m == 1.0 {
        return 1.0;
    }
    if m == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    if m < 0.5 {
        let (a, sum) = mean((1.0 - m).sqrt(), m);
        return FRAC_PI_2 / a * (1.0 - sum);
    }
    // From Legendre's relation, without a difference of like numbers.
    let (a, _) = mean((1.0 - m).sqrt(), m);
    let (b, sum) = mean(m.sqrt(), 1.0 - m);
    b + FRAC_PI_2 / a * sum
}

/// The generalized exponential integral of order `n >= 0`, a fraction of which is dropped, for `x >= 0`.
pub fn expn(n: f64, x: f64) -> f64 {
    let n = n.trunc();
    if n.is_nan() || x.is_nan() || n < 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x == 0.0 {
        return if n < 2.0 {
            f64::INFINITY
        } else {
            1.0 / (n - 1.0)
        };
    }
    if n == 0.0 {
        return (-x).exp() / x;
    }
    if x > 1.0 {
        let terms = |k: f64| (-k * (n - 1.0 + k), x + n + 2.0 * k);
        return (-x).exp() / continued_fraction(x + n, terms, f64::abs);
    }
    // The power series, whose term of degree n - 1 has a logarithm.
    let mut sum = if n == 1.0 { 0.0 } else { 1.0 / (1.0 - n) };
    let mut power = 1.0;
    let mut k = 0.0;
    loop {
        k += 1.0;
        power *= -x / k;
        let q = k + 1.0 - n;
        if q != 0.0 {
            let t = power / q;
            sum += t;
            if f64::abs(t) <= 1e-17 * f64::abs(sum) {
                break;
            }
        }
        if k > 500.0 {
            break;
        }
    }
    let mut psi = -EULER - x.ln();
    if n < 1e6 {
        for i in 1..n as u64 {
            psi += 1.0 / i as f64;
        }
    }
    (-x).powf(n - 1.0) * rgamma(n) * psi - sum
}

/// The exponential integral of the first kind, for `x >= 0`.
pub fn exp1(x: f64) -> f64 {
    if x < 0.0 { f64::NAN } else { expn(1.0, x) }
}

/// The exponential integral, the principal value of the integral of `exp(t) / t` up to `x`.
pub fn expi(x: f64) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 {
        return -exp1(-x);
    }
    if x.is_nan() || x.is_infinite() {
        return x;
    }
    if x > 40.0 {
        let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
        while k < x && term > 1e-17 {
            term *= k / x;
            sum += term;
            k += 1.0;
        }
        let half = (0.5 * x).exp();
        return half / x * sum * half;
    }
    let (mut sum, mut power, mut k) = (0.0, 1.0, 1.0);
    loop {
        power *= x / k;
        let t = power / k;
        sum += t;
        if t <= 1e-17 * sum {
            break;
        }
        k += 1.0;
    }
    // Around its root the parts nearly cancel: a sum of the smaller ones first.
    sum + (EULER + x.ln())
}

/// The sine and the cosine integral, the latter of `|x|`.
pub fn sici(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (x, x);
    }
    let t = x.abs();
    if t == 0.0 {
        return (0.0, f64::NEG_INFINITY);
    }
    let (s, c) = if t.is_infinite() {
        (FRAC_PI_2, if x > 0.0 { 0.0 } else { f64::NAN })
    } else if t > 4.0 {
        // The continued fraction of the exponential integral at i t.
        let terms = |k: f64| (c64::new(-k * k, 0.0), c64::new(2.0 * k + 1.0, t));
        let e = continued_fraction(c64::new(1.0, t), terms, |z| z.re.abs() + z.im.abs());
        let (sin, cos) = t.sin_cos();
        let e = c64::new(cos, -sin) / e;
        (FRAC_PI_2 + e.im, -e.re)
    } else {
        let (mut s, mut c, mut power, mut k) = (0.0, 0.0, 1.0f64, 1.0);
        while power > 1e-18 {
            // x^k / k!, with the signs of sine and cosine.
            power *= t / k;
            let sign = if (k as u64 / 2).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            if k % 2.0 == 1.0 {
                s += sign * power / k;
            } else {
                c += sign * power / k;
            }
            k += 1.0;
        }
        (s, c + (EULER + t.ln()))
    };
    (s.copysign(x), c)
}

/// The branch `k` of the function of Lambert: the `w` with `w * exp(w) = z`.
pub fn lambertw(z: c64, k: i64) -> c64 {
    let nan = c64::new(f64::NAN, f64::NAN);
    if z.re.is_nan() || z.im.is_nan() {
        return nan;
    }
    let turn = c64::new(0.0, 2.0 * PI * k as f64);
    if z.re == f64::INFINITY {
        return z + turn;
    }
    if z.re == f64::NEG_INFINITY {
        return -z + turn + c64::new(0.0, PI);
    }
    if z.re == 0.0 && z.im == 0.0 {
        return if k == 0 {
            z
        } else {
            c64::new(f64::NEG_INFINITY, 0.0)
        };
    }
    // The distance to the branch point -1 / e, which is a sum of two numbers.
    let near = c64::new((z.re + 0.36787944117144233) - 1.2428753672788363e-17, z.im);
    let size = near.re.hypot(near.im);
    let lower = k == -1 && z.im == 0.0 && z.re < 0.0;
    let mut w;
    if size < 0.3 && (k == 0 || lower) {
        // The series in p = sqrt(2 (e z + 1)).
        const C: [f64; 9] = [
            -1.0,
            1.0,
            -1.0 / 3.0,
            11.0 / 72.0,
            -43.0 / 540.0,
            769.0 / 17280.0,
            -221.0 / 8505.0,
            680863.0 / 43545600.0,
            -1963.0 / 204120.0,
        ];
        let mut p = (near * (2.0 * std::f64::consts::E)).sqrt();
        if lower {
            p = -p;
        }
        w = C.iter().rev().fold(c64::new(0.0, 0.0), |s, &c| s * p + c);
        if p.re.hypot(p.im) < 0.01 {
            return w;
        }
    } else if k == 0
        && z.re > -1.0
        && z.re < 1.5
        && z.im.abs() < 1.0
        && z.re > -0.2 - 2.5 * z.im.abs()
    {
        // Not further left, where ln(z + 1) of a real z never leaves the real axis.
        w = (z + 1.0).ln();
    } else if lower && near.re > 0.0 {
        let l = (-z.re).ln();
        w = c64::new(l - (-l).ln(), 0.0);
    } else {
        w = z.ln() + turn;
        w -= w.ln();
    }
    let size = z.re.hypot(z.im);
    if (size < 1e-100 && k != 0) || size > 1e100 {
        // Newton's method on w + ln(w) = ln(z), as the exponential of w is out of range.
        let goal = z.ln() + turn;
        for _ in 0..10 {
            w -= (w + w.ln() - goal) * w / (w + 1.0);
        }
        return w;
    }
    // The method of Halley.
    for _ in 0..100 {
        let next = if w.re >= 0.0 {
            let f = w - z * (-w).exp();
            w - f / (w + 1.0 - (w + 2.0) * f / (w * 2.0 + 2.0))
        } else {
            let e = w.exp();
            let f = w * e - z;
            w - f / (e * (w + 1.0) - (w + 2.0) * f / (w * 2.0 + 2.0))
        };
        let step = next - w;
        w = next;
        if step.re.hypot(step.im) <= 1e-9 * w.re.hypot(w.im) {
            break; // the error is of the order of the cube
        }
    }
    if w.re.is_nan() { nan } else { w }
}
