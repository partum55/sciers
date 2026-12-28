//! Bessel, Hankel, Airy and spherical Bessel functions of complex arguments, on the algorithms of
//! [`amos`]: the reflections to negative orders and the values at the edges are those of
//! `xsf/bessel.h`, `xsf/airy.h` and `xsf/sph_bessel.h` of SciPy.

use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, PI};
use std::ops::{Mul, Sub};

use faer::c64;

use super::airy::airy_middle;
use super::amos::{self, csqrt};
use super::bessel::{iv, jv, kv};
use super::gamma::{cos_pi, sin_pi};

const NAN: c64 = c64::new(f64::NAN, f64::NAN);

/// The value of an Amos routine, NaN where it has none: on overflow and where no digit is left.
fn checked((w, ierr, nz): (c64, i32, i32)) -> c64 {
    if nz == 0 && matches!(ierr, 1 | 2 | 4 | 5) {
        NAN
    } else {
        w
    }
}

fn overflowed((_, ierr, nz): (c64, i32, i32)) -> bool {
    nz == 0 && ierr == 2
}

fn is_nan(v: f64, z: c64) -> bool {
    v.is_nan() || z.re.is_nan() || z.im.is_nan()
}

fn is_zero(z: c64) -> bool {
    z.re == 0.0 && z.im == 0.0
}

/// `z` times `exp(i pi v)`.
fn rotate(z: c64, v: f64) -> c64 {
    let (c, s) = (cos_pi(v), sin_pi(v));
    c64::new(c * z.re - s * z.im, s * z.re + c * z.im)
}

/// `cos(pi v) j - sin(pi v) y`: a function of the order `-v` from those of the order `v`.
fn turn(j: c64, y: c64, v: f64) -> c64 {
    j * cos_pi(v) - y * sin_pi(v)
}

/// For an integer order, `J(-v) = (-1)^v J(v)`.
fn whole_reflection(w: c64, v: f64) -> Option<c64> {
    (v == v.floor()).then(|| if v % 2.0 == 0.0 { w } else { -w })
}

fn first(v: f64, z: c64, kode: i32) -> c64 {
    if is_nan(v, z) {
        return NAN;
    }
    let order = v.abs();
    let raw = amos::besj(z, order, kode);
    let mut j = checked(raw);
    if kode == 1 && overflowed(raw) {
        let scaled = checked(amos::besj(z, order, 2));
        j = c64::new(scaled.re * f64::INFINITY, scaled.im * f64::INFINITY);
    }
    if v < 0.0 {
        j = whole_reflection(j, order)
            .unwrap_or_else(|| turn(j, checked(amos::besy(z, order, kode)), order));
    }
    j
}

fn second(v: f64, z: c64, kode: i32) -> c64 {
    if is_nan(v, z) {
        return NAN;
    }
    let order = v.abs();
    let mut y = if kode == 1 && is_zero(z) {
        c64::new(f64::NEG_INFINITY, 0.0)
    } else {
        let raw = amos::besy(z, order, kode);
        if raw.1 == 2 && z.re >= 0.0 && z.im == 0.0 {
            let inf = if kode == 1 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            c64::new(inf, 0.0)
        } else {
            checked(raw)
        }
    };
    if v < 0.0 {
        y = whole_reflection(y, order)
            .unwrap_or_else(|| turn(y, checked(amos::besj(z, order, kode)), -order));
    }
    y
}

fn modified_first(v: f64, z: c64, kode: i32) -> c64 {
    if is_nan(v, z) {
        return NAN;
    }
    let order = v.abs();
    let raw = amos::besi(z, order, kode);
    let mut i = checked(raw);
    if kode == 1 && raw.1 == 2 {
        if z.im == 0.0 && (z.re >= 0.0 || order == order.floor()) {
            let negative = z.re < 0.0 && order % 2.0 != 0.0;
            i = c64::new(
                if negative {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                },
                0.0,
            );
        } else {
            let scaled = modified_first(v, z, 2);
            i = c64::new(scaled.re * f64::INFINITY, scaled.im * f64::INFINITY);
        }
    }
    if v < 0.0 && order != order.floor() {
        let mut k = checked(amos::besk(z, order, kode));
        if kode == 2 {
            // `ive` is scaled by `exp(-|Re z|)` and `kve` by `exp(z)`.
            k = rotate(k, -z.im / PI);
            if z.re > 0.0 {
                k *= (-2.0 * z.re).exp();
            }
        }
        i += k * (FRAC_2_PI * sin_pi(order));
    }
    i
}

fn modified_second(v: f64, z: c64, kode: i32) -> c64 {
    if is_nan(v, z) {
        return NAN;
    }
    let raw = amos::besk(z, v.abs(), kode);
    if raw.1 == 2 && z.re >= 0.0 && z.im == 0.0 {
        return c64::new(f64::INFINITY, 0.0);
    }
    checked(raw)
}

fn hankel(v: f64, z: c64, kode: i32, kind: i32) -> c64 {
    if is_nan(v, z) {
        return NAN;
    }
    if kind == 2 && kode == 1 && v == 0.0 && is_zero(z) {
        return c64::new(f64::NAN, f64::INFINITY);
    }
    let h = checked(amos::besh(z, v.abs(), kode, kind));
    match (v < 0.0, kind) {
        (false, _) => h,
        (true, 1) => rotate(h, -v),
        (true, _) => rotate(h, v),
    }
}

/// `jv` of a complex argument.
pub fn cjv(v: f64, z: c64) -> c64 {
    first(v, z, 1)
}
/// `jv(v, z) * exp(-|Im z|)`.
pub fn cjve(v: f64, z: c64) -> c64 {
    first(v, z, 2)
}
/// `yv` of a complex argument.
pub fn cyv(v: f64, z: c64) -> c64 {
    second(v, z, 1)
}
/// `yv(v, z) * exp(-|Im z|)`.
pub fn cyve(v: f64, z: c64) -> c64 {
    second(v, z, 2)
}
/// `iv` of a complex argument.
pub fn civ(v: f64, z: c64) -> c64 {
    modified_first(v, z, 1)
}
/// `iv(v, z) * exp(-|Re z|)`.
pub fn cive(v: f64, z: c64) -> c64 {
    modified_first(v, z, 2)
}
/// `kv` of a complex argument.
pub fn ckv(v: f64, z: c64) -> c64 {
    modified_second(v, z, 1)
}
/// `kv(v, z) * exp(z)`.
pub fn ckve(v: f64, z: c64) -> c64 {
    modified_second(v, z, 2)
}
/// The Hankel function of the first kind, `J + i Y`.
pub fn hankel1(v: f64, z: c64) -> c64 {
    hankel(v, z, 1, 1)
}
/// `hankel1(v, z) * exp(-i z)`.
pub fn hankel1e(v: f64, z: c64) -> c64 {
    hankel(v, z, 2, 1)
}
/// The Hankel function of the second kind, `J - i Y`.
pub fn hankel2(v: f64, z: c64) -> c64 {
    hankel(v, z, 1, 2)
}
/// `hankel2(v, z) * exp(i z)`.
pub fn hankel2e(v: f64, z: c64) -> c64 {
    hankel(v, z, 2, 2)
}

/// `jv(v, x) * exp(-0)`: NaN for a negative `x` unless the order is an integer.
pub fn jve(v: f64, x: f64) -> f64 {
    if v != v.floor() && x < 0.0 {
        return f64::NAN;
    }
    cjve(v, c64::new(x, 0.0)).re
}
/// The scaled `yv` of a real argument, which is `yv`: NaN for `x < 0`.
pub fn yve(v: f64, x: f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    cyve(v, c64::new(x, 0.0)).re
}

/// `Ai(z)`, `Ai'(z)`, `Bi(z)` and `Bi'(z)`, scaled for `kode` 2.
fn airy_all(z: c64, kode: i32) -> [c64; 4] {
    [
        checked(amos::airy(z, 0, kode)),
        checked(amos::airy(z, 1, kode)),
        checked(amos::biry(z, 0, kode)),
        checked(amos::biry(z, 1, kode)),
    ]
}

/// The Airy functions `Ai`, `Ai'`, `Bi` and `Bi'` of a complex argument.
pub fn cairy(z: c64) -> [c64; 4] {
    airy_all(z, 1)
}

/// `Ai` and `Ai'` times `exp(2/3 z^(3/2))`, `Bi` and `Bi'` times `exp(-|Re(2/3 z^(3/2))|)`.
pub fn cairye(z: c64) -> [c64; 4] {
    airy_all(z, 2)
}

/// The Airy functions `Ai`, `Ai'`, `Bi` and `Bi'` of a real argument.
pub fn airy(x: f64) -> [f64; 4] {
    if x.abs() <= 100.0 {
        return airy_middle(x, false);
    }
    cairy(c64::new(x, 0.0)).map(|w| w.re)
}

/// [`cairye`] of a real argument; `Ai` and `Ai'` are NaN for `x < 0`.
pub fn airye(x: f64) -> [f64; 4] {
    let [ai, aip, bi, bip] = if x.abs() <= 100.0 {
        airy_middle(x, true)
    } else {
        cairye(c64::new(x, 0.0)).map(|w| w.re)
    };
    if x < 0.0 {
        [f64::NAN, f64::NAN, bi, bip]
    } else {
        [ai, aip, bi, bip]
    }
}

fn sign(n: i64) -> f64 {
    if n % 2 == 0 { 1.0 } else { -1.0 }
}

fn half_order(n: i64) -> f64 {
    n as f64 + 0.5
}

/// `sqrt(pi / (2 z))`.
fn spherical_factor(z: c64) -> c64 {
    csqrt(c64::new(FRAC_PI_2, 0.0).fdiv(z))
}

/// The recurrence up from the orders 0 and 1.
fn up(n: i64, x: f64, mut s0: f64, mut s1: f64) -> f64 {
    for i in 0..n - 1 {
        (s0, s1) = (s1, (2 * i + 3) as f64 * s1 / x - s0);
        if !s1.is_finite() {
            break;
        }
    }
    s1
}

/// The spherical Bessel function of the first kind, `j_n(x)`.
pub fn spherical_jn(n: i64, x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if n < 0 {
        return f64::NAN;
    }
    if x < 0.0 {
        return sign(n) * spherical_jn(n, -x);
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == 0.0 {
        return f64::from(n == 0);
    }
    if n > 0 && n as f64 >= x {
        return (FRAC_PI_2 / x).sqrt() * jv(half_order(n), x);
    }
    let s0 = x.sin() / x;
    if n == 0 {
        return s0;
    }
    let s1 = (s0 - x.cos()) / x;
    if n == 1 { s1 } else { up(n, x, s0, s1) }
}

/// The spherical Bessel function of the second kind, `y_n(x)`.
pub fn spherical_yn(n: i64, x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if n < 0 {
        return f64::NAN;
    }
    if x < 0.0 {
        return -sign(n) * spherical_yn(n, -x);
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    let s0 = -x.cos() / x;
    if n == 0 {
        return s0;
    }
    let s1 = (s0 - x.sin()) / x;
    if n == 1 { s1 } else { up(n, x, s0, s1) }
}

/// The modified spherical Bessel function of the first kind, `i_n(x)`.
pub fn spherical_in(n: i64, x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if n < 0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::from(n == 0);
    }
    if x < 0.0 {
        return sign(n) * spherical_in(n, -x);
    }
    if x == f64::INFINITY {
        return x;
    }
    (FRAC_PI_2 / x).sqrt() * iv(half_order(n), x)
}

/// The modified spherical Bessel function of the second kind, `k_n(x)`.
pub fn spherical_kn(n: i64, x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if n < 0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return if x > 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if x < 0.0 {
        return cspherical_kn(n, c64::new(x, 0.0)).re;
    }
    (FRAC_PI_2 / x).sqrt() * kv(half_order(n), x)
}

/// What every complex spherical function answers for NaN, a negative order and infinity.
fn special_argument(n: i64, z: c64) -> Option<c64> {
    if z.re.is_nan() || z.im.is_nan() {
        Some(z)
    } else if n < 0 {
        Some(c64::new(f64::NAN, 0.0))
    } else {
        None
    }
}

/// `j_n(z)`.
pub fn cspherical_jn(n: i64, z: c64) -> c64 {
    if let Some(w) = special_argument(n, z) {
        return w;
    }
    if z.re.is_infinite() {
        return if z.im == 0.0 {
            c64::new(0.0, 0.0)
        } else {
            c64::new(f64::INFINITY, f64::INFINITY)
        };
    }
    if is_zero(z) {
        return c64::new(f64::from(n == 0), 0.0);
    }
    if z.im == 0.0 && z.re < 0.0 {
        return cspherical_jn(n, c64::new(-z.re, 0.0)) * sign(n);
    }
    let out = spherical_factor(z) * cjv(half_order(n), z);
    if z.im == 0.0 {
        c64::new(out.re, 0.0)
    } else {
        out
    }
}

/// `y_n(z)`.
pub fn cspherical_yn(n: i64, z: c64) -> c64 {
    if let Some(w) = special_argument(n, z) {
        return w;
    }
    if is_zero(z) {
        return c64::new(f64::NAN, 0.0);
    }
    if z.re.is_infinite() {
        return if z.im == 0.0 {
            c64::new(0.0, 0.0)
        } else {
            c64::new(f64::INFINITY, f64::INFINITY)
        };
    }
    if z.im == 0.0 && z.re < 0.0 {
        return cspherical_yn(n, c64::new(-z.re, 0.0)) * -sign(n);
    }
    spherical_factor(z) * cyv(half_order(n), z)
}

/// `i_n(z)`.
pub fn cspherical_in(n: i64, z: c64) -> c64 {
    if let Some(w) = special_argument(n, z) {
        return w;
    }
    if is_zero(z) {
        return c64::new(f64::from(n == 0), 0.0);
    }
    if z.re.is_infinite() || z.im.is_infinite() {
        return if z.im != 0.0 {
            c64::new(f64::NAN, 0.0)
        } else if z.re < 0.0 {
            c64::new(sign(n) * f64::INFINITY, 0.0)
        } else {
            c64::new(f64::INFINITY, 0.0)
        };
    }
    if z.im == 0.0 && z.re < 0.0 {
        return cspherical_in(n, c64::new(-z.re, 0.0)) * sign(n);
    }
    spherical_factor(z) * civ(half_order(n), z)
}

/// `k_n(z)`.
pub fn cspherical_kn(n: i64, z: c64) -> c64 {
    if let Some(w) = special_argument(n, z) {
        return w;
    }
    if is_zero(z) {
        return c64::new(f64::NAN, 0.0);
    }
    if z.re.is_infinite() || z.im.is_infinite() {
        return if z.im != 0.0 {
            c64::new(f64::NAN, 0.0)
        } else if z.re > 0.0 {
            c64::new(0.0, 0.0)
        } else {
            c64::new(f64::NEG_INFINITY, 0.0)
        };
    }
    // `k_n` has no cut: below the real axis it is what it is on it, whatever the sign of the zero.
    let z = if z.im == 0.0 { c64::new(z.re, 0.0) } else { z };
    spherical_factor(z) * ckv(half_order(n), z)
}

/// `f_n'(z)` of a spherical function: `first * f_1` at `n = 0`, else
/// `before * f_{n-1} - (n + 1) f_n / z`.
fn slope<T>(n: i64, z: T, f: fn(i64, T) -> T, div: fn(T, T) -> T, first: f64, before: f64) -> T
where
    T: Copy + Mul<f64, Output = T> + Sub<Output = T>,
{
    if n == 0 {
        f(1, z) * first
    } else {
        f(n - 1, z) * before - div(f(n, z) * (n + 1) as f64, z)
    }
}

/// The derivative of `j_n` or `i_n` at 0.
fn slope_at_zero(n: i64) -> f64 {
    if n == 1 { 1.0 / 3.0 } else { 0.0 }
}

fn rdiv(a: f64, b: f64) -> f64 {
    a / b
}

fn zdiv(a: c64, b: c64) -> c64 {
    a.fdiv(b)
}

/// The derivative of [`spherical_jn`].
pub fn spherical_jn_d(n: i64, x: f64) -> f64 {
    if n > 0 && x == 0.0 {
        return slope_at_zero(n);
    }
    slope(n, x, spherical_jn, rdiv, -1.0, 1.0)
}

/// The derivative of [`spherical_yn`].
pub fn spherical_yn_d(n: i64, x: f64) -> f64 {
    slope(n, x, spherical_yn, rdiv, -1.0, 1.0)
}

/// The derivative of [`spherical_in`].
pub fn spherical_in_d(n: i64, x: f64) -> f64 {
    if n > 0 && x == 0.0 {
        return slope_at_zero(n);
    }
    slope(n, x, spherical_in, rdiv, 1.0, 1.0)
}

/// The derivative of [`spherical_kn`].
pub fn spherical_kn_d(n: i64, x: f64) -> f64 {
    slope(n, x, spherical_kn, rdiv, -1.0, -1.0)
}

/// The derivative of [`cspherical_jn`].
pub fn cspherical_jn_d(n: i64, z: c64) -> c64 {
    if n > 0 && is_zero(z) {
        return c64::new(slope_at_zero(n), 0.0);
    }
    slope(n, z, cspherical_jn, zdiv, -1.0, 1.0)
}

/// The derivative of [`cspherical_yn`].
pub fn cspherical_yn_d(n: i64, z: c64) -> c64 {
    slope(n, z, cspherical_yn, zdiv, -1.0, 1.0)
}

/// The derivative of [`cspherical_in`].
pub fn cspherical_in_d(n: i64, z: c64) -> c64 {
    if n > 0 && is_zero(z) {
        return c64::new(slope_at_zero(n), 0.0);
    }
    slope(n, z, cspherical_in, zdiv, 1.0, 1.0)
}

/// The derivative of [`cspherical_kn`].
pub fn cspherical_kn_d(n: i64, z: c64) -> c64 {
    slope(n, z, cspherical_kn, zdiv, -1.0, -1.0)
}
