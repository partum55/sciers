//! Parabolic cylinder functions, written from chapter 12 of the DLMF: `D_v` by `U` of Tricomi
//! and by `M` of Kummer, `V_v` and `W(a, x)` by their series about 0.

// A negated comparison is how NaN takes the branch.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::f64::consts::{PI, SQRT_2};

use faer::c64;
use numers::{Array, Complex, Result};

use super::cgamma::cloggamma;
use super::faddeeva::cerfc;
use super::gamma::{cos_pi, rgamma, sin_pi};
use super::hypergeometric::{hyp1f1_scaled, hyperu};

/// The largest orders; beyond, NaN.
const ORDER: f64 = 1e5;

/// `e^{-x^2 / 4} (even M(p, 1/2, x^2 / 2) + odd x M(q, 3/2, x^2 / 2))` and its derivative.
fn about_zero(x: f64, even: f64, p: f64, odd: f64, q: f64) -> (f64, f64) {
    let y = 0.5 * x * x;
    // `M(a, b, y) e^{-x^2 / 4}`, and 0 where the factor before it is.
    let m = |factor: f64, a: f64, b: f64| {
        if factor == 0.0 {
            0.0
        } else {
            factor * hyp1f1_scaled(a, b, y, -0.5 * y)
        }
    };
    let value = m(even, p, 0.5) + m(odd, q, 1.5) * x;
    // `M'(a, b, y) = a / b M(a + 1, b + 1, y)`.
    let slope = m(even * p / 0.5, p + 1.0, 1.5) * x
        + m(odd, q, 1.5)
        + m(odd * q / 1.5, q + 1.0, 2.5) * x * x
        - 0.5 * x * value;
    (value, slope)
}

/// `D_v(x)` for `x >= 0`, DLMF 12.7.14.
fn d_right(v: f64, x: f64) -> f64 {
    let u = hyperu(-0.5 * v, 0.5, 0.5 * x * x);
    if u == 0.0 {
        return 0.0;
    }
    // Both factors may be far beyond the range of numbers where their product is not.
    let ln = 0.5 * v * std::f64::consts::LN_2 - 0.25 * x * x + u.abs().ln();
    u.signum() * ln.exp()
}

/// `D_n(x)` of a small integer `n >= 0` and its derivative, by the recurrence of the polynomials of
/// Hermite, DLMF 12.7.2 and 12.8.1.
fn hermite(n: f64, x: f64) -> (f64, f64) {
    let (mut before, mut now) = (0.0, 1.0);
    for k in 0..n as u32 {
        (before, now) = (now, x * now - f64::from(k) * before);
    }
    // In halves, as the exponential leaves the range of numbers before the product.
    let e = (-0.125 * x * x).exp();
    let (below, value) = (before * e * e, now * e * e);
    (value, n * below - 0.5 * x * value)
}

/// `scipy.special.pbdv`: `D_v(x)` and its derivative.
pub fn pbdv(v: f64, x: f64) -> (f64, f64) {
    let nan = (f64::NAN, f64::NAN);
    if v.is_nan() || x.is_nan() || !(v.abs() <= ORDER) || x.is_infinite() {
        return nan;
    }
    if (0.0..=30.0).contains(&v) && v == v.floor() {
        // Far out all are 0, before the powers of `x` leave the range of numbers.
        return hermite(v, x.clamp(-1e5, 1e5));
    }
    let right = |x: f64| {
        let value = d_right(v, x);
        // DLMF 12.8.2.
        let below = if v == 0.0 {
            0.0
        } else {
            v * d_right(v - 1.0, x)
        };
        (value, below - 0.5 * x * value)
    };
    if x >= 0.0 {
        return right(x);
    }
    if v == v.floor() && v >= 0.0 {
        let (value, slope) = right(-x);
        let sign = if v % 2.0 == 0.0 { 1.0 } else { -1.0 };
        return (sign * value, -sign * slope);
    }
    // Where `D_v` grows, its two series have terms of one sign. DLMF 12.4 and 12.7.12.
    let even = PI.sqrt() * (0.5 * v).exp2() * rgamma(0.5 * (1.0 - v));
    let odd = -PI.sqrt() * (0.5 * (v + 1.0)).exp2() * rgamma(-0.5 * v);
    about_zero(x, even, -0.5 * v, odd, 0.5 * (1.0 - v))
}

/// `V_v(x)` for `x >= 0` and its derivative. DLMF 12.2.
fn v_right(v: f64, x: f64) -> (f64, f64) {
    // Far out `V_v(x)` is about `x^(-v - 1) e^{x^2 / 4}`, beyond the range of numbers.
    if x * x > 16.0 * (v.abs() + 1.0) && 0.25 * x * x - (v + 1.0) * x.ln() > 720.0 {
        return (f64::INFINITY, f64::INFINITY);
    }
    let even = -(-0.5 * v).exp2() * sin_pi(0.5 * v) * rgamma(1.0 + 0.5 * v);
    let odd = (0.5 * (1.0 - v)).exp2() * cos_pi(0.5 * v) * rgamma(0.5 * (1.0 + v));
    about_zero(x, even, -0.5 * v, odd, 0.5 * (1.0 - v))
}

/// `scipy.special.pbvv`: `V_v(x)`, the function `V(-v - 1/2, x)` of the DLMF, and its derivative.
pub fn pbvv(v: f64, x: f64) -> (f64, f64) {
    if v.is_nan() || x.is_nan() || !(v.abs() <= ORDER) || x.is_infinite() {
        return (f64::NAN, f64::NAN);
    }
    if x >= 0.0 {
        return v_right(v, x);
    }
    // `V_v(-x) = -cos(pi v) V_v(x) - sin(pi v) / gamma(v + 1) D_v(x)`, from DLMF 12.2.15.
    let (value, slope) = v_right(v, -x);
    let (c, s) = (cos_pi(v), sin_pi(v) * rgamma(v + 1.0));
    let (d, d_slope) = if s == 0.0 { (0.0, 0.0) } else { pbdv(v, -x) };
    // 0 times an infinite value is 0 here.
    let times = |a: f64, b: f64| if a == 0.0 { 0.0 } else { a * b };
    (
        -times(c, value) - times(s, d),
        times(c, slope) + times(s, d_slope),
    )
}

/// `scipy.special.pbwa`: `W(a, x)` and its derivative, for `|a|` and `|x|` up to 5, else NaN as
/// SciPy. DLMF 12.14.
pub fn pbwa(a: f64, x: f64) -> (f64, f64) {
    if !(a.abs() <= 5.0 && x.abs() <= 5.0) {
        return (f64::NAN, f64::NAN);
    }
    // The solution of `w'' + (x^2 / 4 - a) w = 0` with `w(0)` and `w'(0)`.
    let solve = |c0: f64, c1: f64| {
        let mut c = [0.0, 0.0, c0, c1]; // c_{n-2} to c_{n+1}
        let (mut value, mut slope) = (c0 + c1 * x, c1);
        let mut power = x; // x^{n+1}
        let mut small = 0;
        let mut n = 0.0;
        while small < 4 && n < 200.0 {
            let next = (a * c[2] - 0.25 * c[0]) / ((n + 2.0) * (n + 1.0));
            slope += next * (n + 2.0) * power;
            power *= x;
            value += next * power;
            small = if (next * power).abs() <= 1e-18 * value.abs().max(1.0) {
                small + 1
            } else {
                0
            };
            c = [c[1], c[2], c[3], next];
            n += 1.0;
        }
        (value, slope)
    };
    let gamma_size = |re: f64| cloggamma(c64::new(re, 0.5 * a)).re.exp();
    let (g1, g3) = (gamma_size(0.25), gamma_size(0.75));
    let (first, second) = ((g1 / g3).sqrt(), (2.0 * g3 / g1).sqrt());
    let (even, odd) = (solve(1.0, 0.0), solve(0.0, 1.0));
    let scale = 2f64.powf(-0.75);
    (
        scale * (first * even.0 - second * odd.0),
        scale * (first * even.1 - second * odd.1),
    )
}

/// `D_0(z)` to `D_n(z)`, or to `D_{-|n|}(z)` for a negative `n`, and their derivatives, of a
/// complex `z`.
pub fn cpbdn(n: i64, z: c64) -> (Vec<c64>, Vec<c64>) {
    let count = n.unsigned_abs() as usize;
    let nan = c64::new(f64::NAN, f64::NAN);
    let first = (-z * z * 0.25).exp();
    let mut d = vec![nan; count + 2];
    if n >= 0 {
        // `D_{k+1} = z D_k - k D_{k-1}`.
        d[0] = first;
        d[1] = z * first;
        for k in 1..=count {
            d[k + 1] = z * d[k] - d[k - 1] * k as f64;
        }
    } else {
        // `d[k]` is `D_{-k}`: `D_{1-k} = z D_{-k} + k D_{-k-1}`, DLMF 12.8.1.
        let lowest = (z * z * 0.25).exp() * cerfc(z / SQRT_2) * (PI / 2.0).sqrt();
        d[0] = first;
        d[1] = lowest;
        if z.re * (count as f64).sqrt() < 1.0 {
            for k in 1..=count {
                d[k + 1] = (d[k - 1] - z * d[k]) / k as f64;
            }
        } else {
            // They fall with `k`, so from far out down (Miller), and then scaled to `D_0`.
            let start = ((count as f64).sqrt() + 20.0 / z.re).powi(2).ceil();
            let start = start.min(1e7) as usize + 2;
            let (mut above, mut now) = (c64::new(0.0, 0.0), c64::new(1.0, 0.0));
            for k in (1..=start).rev() {
                // `now` is `D_{-k}`, `above` is `D_{-k-1}`.
                let below = z * now + above * k as f64;
                (above, now) = (now, below);
                if k - 1 <= count + 1 {
                    d[k - 1] = below;
                }
                if now.norm() > 1e200 {
                    above *= 1e-200;
                    now *= 1e-200;
                    for v in d.iter_mut() {
                        *v *= 1e-200;
                    }
                }
            }
            let scale = first / d[0];
            d.iter_mut().for_each(|v| *v *= scale);
        }
    }
    let slopes = (0..=count)
        .map(|k| {
            let half = -z * d[k] * 0.5;
            if n >= 0 {
                if k == 0 {
                    half
                } else {
                    half + d[k - 1] * k as f64
                }
            } else {
                // `D_v' = -z/2 D_v + v D_{v-1}` with `v = -k`.
                half - d[k + 1] * k as f64
            }
        })
        .collect();
    d.truncate(count + 1);
    (d, slopes)
}

/// [`cpbdn`] of `re + i im`, as arrays.
pub fn pbdn_arrays(n: i64, re: f64, im: f64) -> Result<(Array, Array)> {
    let (d, slopes) = cpbdn(n, c64::new(re, im));
    let array = |v: Vec<c64>| {
        let len = v.len();
        let v: Vec<_> = v
            .into_iter()
            .map(|v| Complex { re: v.re, im: v.im })
            .collect();
        Array::from_vec(v, &[len])
    };
    Ok((array(d)?, array(slopes)?))
}
