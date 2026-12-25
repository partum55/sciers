//! Zeros of the Bessel, Airy, Kelvin, Fresnel and error functions.
//!
//! Real zeros are found by steps along the axis, shorter than the gaps between zeros, and then
//! between a change of sign; complex ones by Newton's method from their asymptotic places.

use std::f64::consts::{FRAC_2_SQRT_PI, FRAC_PI_2, PI};

use faer::c64;

use super::bessel::{jv, yv};
use super::cbessel::{airy, cyv};
use super::faddeeva::cerf;
use super::integrals_complex::cfresnel;

/// The zero of `f` between `a` and `b`, where its signs differ: false position, halving a stuck end
/// (the Illinois method).
fn between(f: impl Fn(f64) -> f64, mut a: f64, mut fa: f64, mut b: f64, mut fb: f64) -> f64 {
    let mut kept = 0;
    for _ in 0..200 {
        let mut x = b - fb * (b - a) / (fb - fa);
        if !(x > a && x < b) {
            x = 0.5 * (a + b);
        }
        let fx = f(x);
        if fx == 0.0 || b - a <= 2.0 * f64::EPSILON * x.abs() || x == a || x == b {
            return x;
        }
        if (fx < 0.0) == (fa < 0.0) {
            (a, fa) = (x, fx);
            if kept == 1 {
                fb *= 0.5;
            }
            kept = 1;
        } else {
            (b, fb) = (x, fx);
            if kept == -1 {
                fa *= 0.5;
            }
            kept = -1;
        }
    }
    0.5 * (a + b)
}

/// The first `n` zeros of `f` after `start` and below `limit`, whose gaps are longer than `step`.
fn march(f: impl Fn(f64) -> f64, start: f64, step: f64, n: usize, limit: f64) -> Vec<f64> {
    let mut zeros = Vec::new();
    let (mut a, mut fa) = (start, f(start));
    while zeros.len() < n && a < limit {
        let b = a + step;
        let fb = f(b);
        if fb.is_nan() || b == a {
            zeros.resize(n, f64::NAN);
            break;
        }
        if fb == 0.0 || (fa != 0.0 && (fa < 0.0) != (fb < 0.0)) {
            zeros.push(if fb == 0.0 {
                b
            } else {
                between(&f, a, fa, b, fb)
            });
        }
        (a, fa) = (b, fb);
    }
    zeros
}

/// Which zeros of a Bessel function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BesselZeros {
    /// Of `J_v`.
    J,
    /// Of the derivative of `J_v`.
    Jp,
    /// Of `Y_v`.
    Y,
    /// Of the derivative of `Y_v`.
    Yp,
}

/// The first `n` positive zeros of `J_v`, `Y_v` or a derivative, for an order `v >= 0`.
pub fn bessel_zeros(which: BesselZeros, v: f64, n: usize) -> Vec<f64> {
    zeros_of_order(which, v, n, f64::INFINITY)
}

fn zeros_of_order(which: BesselZeros, v: f64, n: usize, limit: f64) -> Vec<f64> {
    // All of these start beyond the order, but for the first of the orders below 1.
    let jp = |x| 0.5 * (jv(v - 1.0, x) - jv(v + 1.0, x));
    let yp = |x| 0.5 * (yv(v - 1.0, x) - yv(v + 1.0, x));
    match which {
        BesselZeros::J => march(|x| jv(v, x), v.max(1.0), 1.5, n, limit),
        BesselZeros::Jp => march(jp, v.max(1.0), 1.5, n, limit),
        BesselZeros::Y => march(|x| yv(v, x), v.max(0.5), 1.4, n, limit),
        BesselZeros::Yp => march(yp, v.max(0.5), 1.4, n, limit),
    }
}

/// The first `count` zeros of `J_n` and `J_n'` of all whole orders `n`, by their size: the zero, the
/// order, its number among those of its function, and 0 for a zero of `J_n` or 1 of `J_n'`. The
/// zero of `J_0'` at 0 is the first, numbered 0.
pub fn jnjnp_zeros(count: usize) -> Vec<(f64, u32, u32, u32)> {
    let mut limit = 2.0 * (count as f64).sqrt() + 8.0;
    loop {
        let mut all = vec![(0.0, 0, 0, 1)];
        // The first zero of `J_n'` is beyond `n`.
        for n in 0..limit as u32 {
            for (kind, which) in [(0, BesselZeros::J), (1, BesselZeros::Jp)] {
                let zeros = zeros_of_order(which, f64::from(n), usize::MAX, limit);
                let zeros = zeros.into_iter().take_while(|&z| z <= limit);
                all.extend(zeros.zip(1..).map(|(z, m)| (z, n, m, kind)));
            }
        }
        if all.len() >= count {
            // `J_0'` and `J_1` share their zeros, where `J_1` comes first.
            all.sort_by(|a, b| {
                if (a.0 - b.0).abs() <= 1e-10 * a.0 {
                    a.3.cmp(&b.3)
                } else {
                    a.0.total_cmp(&b.0)
                }
            });
            all.truncate(count);
            return all;
        }
        limit *= 1.3;
    }
}

/// Newton's method for a complex zero.
fn newton(f: impl Fn(c64) -> (c64, c64), mut z: c64) -> c64 {
    let mut last = f64::INFINITY;
    for _ in 0..60 {
        let (value, slope) = f(z);
        let step = value.fdiv(slope);
        z -= step;
        let size = step.norm();
        // Done, or the steps are down to rounding.
        if size <= 4.0 * f64::EPSILON * z.norm() || (size >= last && size < 1e-8 * z.norm()) {
            break;
        }
        last = size;
    }
    z
}

/// The first `n` zeros of `Y_0`, `Y_1` or `Y_1'` in the left half plane, above the real axis.
pub fn complex_y_zeros(which: usize, n: usize) -> Vec<c64> {
    let y = |v: f64, z: c64| cyv(v, z);
    let f = move |z: c64| match which {
        0 => (y(0.0, z), -y(1.0, z)),
        1 => (y(1.0, z), y(0.0, z) - y(1.0, z).fdiv(z)),
        _ => {
            let (y0, y1) = (y(0.0, z), y(1.0, z));
            let slope = y0 - y1.fdiv(z);
            // From Bessel's equation.
            let second = -slope.fdiv(z) - (1.0 - c64::new(1.0, 0.0).fdiv(z * z)) * y1;
            (slope, second)
        }
    };
    let mut start = match which {
        0 => c64::new(-2.4, 0.54),
        1 => c64::new(-0.5, 0.78),
        _ => c64::new(0.58, 0.90),
    };
    let mut zeros = Vec::new();
    for i in 0..n {
        let z = newton(f, start);
        zeros.push(z);
        start = z - PI;
        if which == 2 && i == 0 {
            start = c64::new(-1.95, 0.72);
        }
        if which == 1 && i == 0 {
            start = c64::new(-3.83, 0.56);
        }
    }
    zeros
}

/// The zeros of `Ai` or `Bi` (`kind` 0 or 2), or of their derivatives (`kind` 1 or 3), and the value
/// there of the derivative or the function.
pub fn airy_zeros(kind: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let derivative = kind % 2 == 1;
    (1..=n)
        .map(|s| {
            // DLMF 9.9.6 to 9.9.9.
            let shift = if kind == 0 || kind == 3 { 1.0 } else { 3.0 };
            let t = 3.0 * PI * (4 * s) as f64 / 8.0 - 3.0 * PI * shift / 8.0;
            let u = 1.0 / (t * t);
            let series = if derivative {
                1.0 + u * (-7.0 / 48.0 + u * (35.0 / 288.0))
            } else {
                1.0 + u * (5.0 / 48.0 - u * (5.0 / 36.0))
            };
            let mut x = -t.powf(2.0 / 3.0) * series;
            let at = |x: f64| {
                let a = airy(x);
                let (f, df) = if kind < 2 { (a[0], a[1]) } else { (a[2], a[3]) };
                // `f'' = x f`.
                if derivative { (df, x * f) } else { (f, df) }
            };
            if derivative && s == 1 {
                x = if kind == 1 { -1.02 } else { -2.29 };
            }
            for _ in 0..50 {
                let (f, df) = at(x);
                let step = f / df;
                x -= step;
                // Newton's steps square the error: the next one would be nothing.
                if step.abs() <= 1e-10 * x.abs() {
                    break;
                }
            }
            let a = airy(x);
            (x, a[kind ^ 1])
        })
        .unzip()
}

/// The first `n` zeros of a Kelvin function, after 0.
pub fn kelvin_zeros(f: fn(f64) -> f64, n: usize) -> Vec<f64> {
    march(f, 0.5, 1.0, n, f64::INFINITY)
}

/// The first `n` zeros of the error function in the first quadrant.
pub fn erf_zeros(n: usize) -> Vec<c64> {
    (1..=n)
        .map(|k| {
            let l = (PI * (k as f64 - 0.125)).sqrt();
            let mu = (l * (2.0 * PI).sqrt()).ln();
            let guess = c64::new(l - mu / (4.0 * l), l + mu / (4.0 * l));
            newton(|z| (cerf(z), FRAC_2_SQRT_PI * (-z * z).exp()), guess)
        })
        .collect()
}

/// The first `n` zeros of the Fresnel integral `S`, or `C`, in the first quadrant.
pub fn fresnel_zeros(cosine: bool, n: usize) -> Vec<c64> {
    (1..=n)
        .map(|k| {
            let base = (4 * k) as f64 - f64::from(u8::from(cosine));
            let eta = (PI * base.sqrt()).ln();
            let guess = c64::new(base, 2.0 * eta / PI).sqrt();
            newton(
                |z| {
                    let (s, c) = cfresnel(z);
                    let t = z * z * FRAC_PI_2;
                    if cosine { (c, t.cos()) } else { (s, t.sin()) }
                },
                guess,
            )
        })
        .collect()
}
