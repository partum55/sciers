//! Mathieu functions, written from chapter 28 of the DLMF: the characteristic values are
//! eigenvalues of the recurrences of the Fourier coefficients (28.4), the modified functions are
//! series of products of Bessel functions (28.24).

// A negated comparison is how NaN takes the branch.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::cell::RefCell;

use super::bessel::{jv, yv};
use super::gamma::{cos_pi, sin_pi};
use super::tridiagonal::{eigenvalue, eigenvector};

/// The largest recurrence solved.
const SIZE: f64 = 20000.0;

/// The diagonal, the elements above and below it, a place among the eigenvalues and about what
/// that is.
type Matrix = (Vec<f64>, Vec<f64>, Vec<f64>, usize, f64);

/// About the characteristic value: DLMF 28.6.1 to 28.6.14 for small `q`, 28.8.1 for large ones.
fn estimate(even: bool, m: f64, q: f64) -> f64 {
    // DLMF 28.2.26 and after: the odd orders change places with the sign of `q`.
    let (even, q) = match q < 0.0 {
        true => (even != (m % 2.0 == 1.0), -q),
        false => (even, q),
    };
    let square = q * q;
    if q > 0.5 * m * m + 1.0 {
        let s = if even { 2.0 * m + 1.0 } else { 2.0 * m - 1.0 };
        let h = q.sqrt();
        return -2.0 * q + 2.0 * s * h - (s * s + 1.0) / 8.0 - (s * s + 3.0) * s / (128.0 * h);
    }
    match (even, m as usize) {
        (_, 0) => -0.5 * square,
        (true, 1) => 1.0 + q - square / 8.0,
        (false, 1) => 1.0 - q - square / 8.0,
        (true, 2) => 4.0 + 5.0 / 12.0 * square,
        (false, 2) => 4.0 - square / 12.0,
        _ => m * m + square / (2.0 * (m * m - 1.0)),
    }
}

/// The diagonal and the elements beside it, for `ce` (`even`) or `se` of order `m`, and the
/// place of the order among the eigenvalues.
/// Its size is right for all of the coefficients that count in sums, or, if only the `value`
/// is looked for, for those above 1e-10, whose squares count there.
fn matrix(even: bool, m: f64, q: f64, value: bool) -> Option<Matrix> {
    let size = (0.5 * m + 2.0 * q.abs().sqrt() + 20.0).ceil();
    if !(size <= SIZE) {
        return None;
    }
    let size = match value {
        true => (0.5 * m + q.abs().sqrt() + 10.0).ceil(),
        false => size,
    };
    let size = size as usize;
    let m = m as usize;
    // The frequencies are 0, 2, 4, ... or 1, 3, 5, ... for `ce`, and 1, 3, ... or 2, 4, ... for `se`.
    let first = if m % 2 == 1 {
        1
    } else if even {
        0
    } else {
        2
    };
    let mut diagonal: Vec<f64> = (0..size)
        .map(|k| ((first + 2 * k) as f64).powi(2))
        .collect();
    let upper = vec![q; size - 1];
    let mut lower = upper.clone();
    if first == 0 {
        lower[0] = 2.0 * q;
    }
    if first == 1 {
        diagonal[0] += if even { q } else { -q };
    }
    let index = (m - first) / 2;
    Some((diagonal, upper, lower, index, estimate(even, m as f64, q)))
}

fn characteristic(even: bool, m: f64, q: f64) -> f64 {
    let least = if even { 0.0 } else { 1.0 };
    if !(m >= least && m == m.floor() && q.is_finite()) {
        return f64::NAN;
    }
    // DLMF 28.6.14, for orders far above `sqrt(q)`.
    if m > 1000.0 && q.abs() < m {
        let s = m * m - 1.0;
        return m * m + q * q / (2.0 * s);
    }
    match matrix(even, m, q, true) {
        Some((d, u, l, index, guess)) => eigenvalue(&d, &u, &l, index, guess),
        None => f64::NAN,
    }
}

/// `scipy.special.mathieu_a`: the characteristic value of `ce_m`.
pub fn mathieu_a(m: f64, q: f64) -> f64 {
    characteristic(true, m, q)
}

/// `scipy.special.mathieu_b`: the characteristic value of `se_m`.
pub fn mathieu_b(m: f64, q: f64) -> f64 {
    characteristic(false, m, q)
}

/// The Fourier coefficients of `ce_m` (`even`) or `se_m`, those of the frequencies of the parity
/// of `m` from the lowest on (DLMF 28.4), normalized and with the signs of DLMF 28.2; none if
/// there is no such function or the recurrence to solve is too long.
pub fn mathieu_coef(even: bool, m: usize, q: f64) -> Vec<f64> {
    with_coefficients(even, m, q, |c| c.to_vec())
}

/// `f` of [`mathieu_coef`], which must not ask for others.
fn with_coefficients<R>(even: bool, m: usize, q: f64, f: impl FnOnce(&[f64]) -> R) -> R {
    thread_local! {
        static LAST: RefCell<((bool, usize, u64), Vec<f64>)> = Default::default();
    }
    // An array of `x` with one `m` and `q` is the usual call.
    let key = (even, m, q.to_bits());
    LAST.with_borrow_mut(|last| {
        if last.0 != key || last.1.is_empty() {
            *last = (key, coefficients(even, m, q));
        }
        f(&last.1)
    })
}

fn coefficients(even: bool, m: usize, q: f64) -> Vec<f64> {
    if (!even && m == 0) || !q.is_finite() {
        return Vec::new();
    }
    let Some((d, u, l, index, guess)) = matrix(even, m as f64, q, false) else {
        return Vec::new();
    };
    let mut c = eigenvector(&d, &u, &l, eigenvalue(&d, &u, &l, index, guess));
    let first = if m % 2 == 1 {
        1
    } else if even {
        0
    } else {
        2
    };
    // The integral of the square over a period is pi.
    let mut norm: f64 = c.iter().map(|v| v * v).sum();
    if first == 0 {
        norm += c[0] * c[0];
    }
    // The sign: `ce_m(0) > 0` and `se_m'(0) > 0`, carried to `pi / 2` for `q > 0`, where the
    // function is large. There the value or slope is that of the sine or cosine at `q = 0`.
    let at = c.iter().enumerate().map(|(k, v)| {
        let frequency = (first + 2 * k) as f64;
        let weight = match (even, m % 2) {
            (true, 0) => 1.0,
            (false, 1) => 1.0,
            _ => frequency,
        };
        let sign = if q >= 0.0 && k % 2 == 1 { -1.0 } else { 1.0 };
        if q >= 0.0 {
            sign * weight * v
        } else if even {
            *v
        } else {
            frequency * v
        }
    });
    let mut sign = at.sum::<f64>().signum();
    if q >= 0.0 && index % 2 == 1 {
        sign = -sign;
    }
    let scale = sign / norm.sqrt();
    c.iter_mut().for_each(|v| *v *= scale);
    c
}

fn angular(even: bool, m: f64, q: f64, x: f64) -> (f64, f64) {
    let nan = (f64::NAN, f64::NAN);
    if !even && m == 0.0 {
        return (0.0, 0.0);
    }
    if !(m >= 0.0 && m == m.floor() && m <= 1000.0 && x.is_finite()) {
        return nan;
    }
    let m = m as usize;
    let first = if m % 2 == 1 {
        1
    } else if even {
        0
    } else {
        2
    };
    let sum = |c: &[f64]| {
        let (mut value, mut slope) = (0.0, 0.0);
        // The last ones, which fall faster than powers, add nothing to a function of a size about 1.
        let counts = |&(k, v): &(usize, &f64)| v.abs() * (first + 2 * k) as f64 > 1e-24;
        let end = c.iter().enumerate().rfind(counts).map_or(1, |(k, _)| k + 1);
        for (k, v) in c.iter().enumerate().take(end) {
            let frequency = (first + 2 * k) as f64;
            // The angle is reduced in degrees, where that is exact.
            let turns = frequency * (x % 360.0) / 180.0;
            let (s, co) = (sin_pi(turns), cos_pi(turns));
            if even {
                value += v * co;
                slope -= frequency * v * s;
            } else {
                value += v * s;
                slope += frequency * v * co;
            }
        }
        (value, slope)
    };
    with_coefficients(even, m, q, |c| if c.is_empty() { nan } else { sum(c) })
}

/// `scipy.special.mathieu_cem`: `ce_m(x, q)` and its derivative; `x` in degrees, the derivative
/// with respect to the angle in radians, as SciPy.
pub fn mathieu_cem(m: f64, q: f64, x: f64) -> (f64, f64) {
    angular(true, m, q, x)
}

/// `scipy.special.mathieu_sem`: `se_m(x, q)` and its derivative, as [`mathieu_cem`].
pub fn mathieu_sem(m: f64, q: f64, x: f64) -> (f64, f64) {
    angular(false, m, q, x)
}

/// `Mc_m` or `Ms_m` of the first or second kind and its derivative, DLMF 28.24.6 to 28.24.9.
fn radial(even: bool, second: bool, m: f64, q: f64, x: f64) -> (f64, f64) {
    let nan = (f64::NAN, f64::NAN);
    let least = if even { 0.0 } else { 1.0 };
    if !(m >= least
        && m == m.floor()
        && m <= 1000.0
        && (0.0..=1e6).contains(&q)
        && x.abs() <= 100.0)
    {
        return nan;
    }
    let m = m as usize;
    // For negative `x` the series lose digits: `Mc^(1)` is even and `Ms^(1)` odd, DLMF 28.20,
    // and the second kind follows from what it is at 0.
    if x < 0.0 && q > 0.0 {
        let m = m as f64;
        let parity = if even { 1.0 } else { -1.0 };
        let (a, b) = radial(even, false, m, q, -x);
        if !second {
            return (parity * a, -parity * b);
        }
        let (at, slope_at) = radial(even, false, m, q, 0.0);
        let (other, other_slope) = radial(even, true, m, q, 0.0);
        let ratio = if even {
            other / at
        } else {
            other_slope / slope_at
        };
        let (c, d) = radial(even, true, m, q, -x);
        return (
            parity * (2.0 * ratio * a - c),
            -parity * (2.0 * ratio * b - d),
        );
    }
    if q == 0.0 {
        // What SciPy gives: the first kind of order 1 and above falls to 0.
        return if second || m == 0 { nan } else { (0.0, 0.0) };
    }
    let c = mathieu_coef(even, m, q);
    if c.is_empty() {
        return nan;
    }
    // The largest coefficient divides the others.
    let s = (0..c.len())
        .max_by(|&i, &j| c[i].abs().total_cmp(&c[j].abs()))
        .unwrap_or(0);
    // What is added to the order of the second factor beside `l + s`.
    let shift = match (even, m % 2) {
        (true, 0) => 0,
        (false, 0) => 2,
        _ => 1,
    } as i64;
    let h = q.sqrt();
    let (u1, u2) = (h * (-x).exp(), h * x.exp());
    let kind = |order: f64, z: f64| if second { yv(order, z) } else { jv(order, z) };
    // Each order is used several times and computed once.
    let lowest = -(s as i64) - 1;
    let orders = c.len() + 2 * s + 6;
    let memo = |cache: &mut Vec<Option<f64>>, n: i64, f: &dyn Fn(f64) -> f64| {
        *cache[(n - lowest) as usize].get_or_insert_with(|| f(n as f64))
    };
    let (mut at_u1, mut at_u2) = (vec![None; orders], vec![None; orders]);
    // A function and its derivative.
    let mut first = |n: i64| {
        let mut j = |n| memo(&mut at_u1, n, &|v| jv(v, u1));
        (j(n), 0.5 * (j(n - 1) - j(n + 1)))
    };
    let mut other = |n: i64| {
        let mut z = |n| memo(&mut at_u2, n, &|v| kind(v, u2));
        (z(n), 0.5 * (z(n - 1) - z(n + 1)))
    };
    let (mut value, mut slope) = (0.0, 0.0);
    let mut small = 0;
    for (l, &coefficient) in c.iter().enumerate() {
        let (i, k) = (l as i64 - s as i64, (l + s) as i64 + shift);
        let (j1, dj1) = first(i);
        let (z2, dz2) = other(k);
        let (j2, dj2) = first(k);
        let (z1, dz1) = other(i);
        let sign = if even { 1.0 } else { -1.0 };
        let mut term = j1 * z2 + sign * j2 * z1;
        let mut d = -u1 * dj1 * z2 + u2 * j1 * dz2 + sign * (-u1 * dj2 * z1 + u2 * j2 * dz1);
        let weight = if l.is_multiple_of(2) {
            coefficient
        } else {
            -coefficient
        };
        term *= weight;
        d *= weight;
        if !term.is_finite() || !d.is_finite() {
            break;
        }
        value += term;
        slope += d;
        let negligible = term.abs() <= 1e-17 * value.abs() && d.abs() <= 1e-17 * slope.abs();
        small = if negligible { small + 1 } else { 0 };
        if small > 3 && l > s + 3 {
            break;
        }
    }
    // `epsilon_s` is 2 for the constant term of an even function, and there both products are one.
    let epsilon = if even && m.is_multiple_of(2) && s == 0 {
        2.0
    } else {
        1.0
    };
    let sign = if ((m - usize::from(!even)) / 2).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    let scale = sign / (epsilon * c[s]);
    (scale * value, scale * slope)
}

/// `scipy.special.mathieu_modcem1`: `Mc^(1)_m(x, sqrt(q))` and its derivative, `q >= 0`.
pub fn mathieu_modcem1(m: f64, q: f64, x: f64) -> (f64, f64) {
    radial(true, false, m, q, x)
}

/// `scipy.special.mathieu_modcem2`: the second kind of [`mathieu_modcem1`].
pub fn mathieu_modcem2(m: f64, q: f64, x: f64) -> (f64, f64) {
    radial(true, true, m, q, x)
}

/// `scipy.special.mathieu_modsem1`: `Ms^(1)_m(x, sqrt(q))` and its derivative, `q >= 0`.
pub fn mathieu_modsem1(m: f64, q: f64, x: f64) -> (f64, f64) {
    radial(false, false, m, q, x)
}

/// `scipy.special.mathieu_modsem2`: the second kind of [`mathieu_modsem1`].
pub fn mathieu_modsem2(m: f64, q: f64, x: f64) -> (f64, f64) {
    radial(false, true, m, q, x)
}
