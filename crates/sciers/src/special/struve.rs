//! Struve functions and the integral of a power times a Bessel function, translated from
//! `cephes/struve.h` and `cephes/besselpoly.h` of SciPy's xsf: see `THIRD_PARTY.md`.

use std::f64::consts::PI;

use super::bessel::{iv, jv, yv};
use super::elementary::fused;
use super::gamma::{gamma, gammaln, gammasgn, rgamma};

const MAXITER: usize = 10_000;
const SUM_EPS: f64 = 1e-16;
const GOOD_EPS: f64 = 1e-12;

/// A number of twice the precision, as the sum of two.
#[derive(Clone, Copy)]
pub(super) struct Double(pub(super) f64, pub(super) f64);

impl Double {
    #[inline(always)]
    pub(super) fn sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        Double(s, (a - (s - v)) + (b - v))
    }
    #[inline(always)]
    pub(super) fn add(self, o: Double) -> Self {
        let s = Double::sum(self.0, o.0);
        Double::sum(s.0, s.1 + self.1 + o.1)
    }
    #[inline(always)]
    pub(super) fn mul(self, o: Double) -> Self {
        let p = self.0 * o.0;
        let e = self.0.mul_add(o.0, -p) + self.0 * o.1 + self.1 * o.0;
        Double::sum(p, e)
    }
    #[inline(always)]
    pub(super) fn div(self, o: Double) -> Self {
        let q = self.0 / o.0;
        let r = self.add(o.mul(Double(-q, 0.0)));
        Double::sum(q, r.0 / o.0)
    }
}

/// The asymptotic series for large `z` on top of `Y` or `I`, with its error.
fn asymptotic(v: f64, z: f64, is_h: bool) -> (f64, f64) {
    let sign = if is_h { -1.0 } else { 1.0 };
    let maxiter = if z <= 0.0 {
        0
    } else {
        (z / 2.0).min(MAXITER as f64) as usize
    };
    if maxiter == 0 || z < v {
        return (f64::NAN, f64::INFINITY);
    }
    let mut term = -sign / PI.sqrt()
        * (-gammaln(v + 0.5) + (v - 1.0) * (z / 2.0).ln()).exp()
        * gammasgn(v + 0.5);
    let mut sum = term;
    let mut largest = 0.0f64;
    for n in 0..maxiter {
        let n = n as f64;
        term *= sign * (1.0 + 2.0 * n) * (1.0 + 2.0 * n - 2.0 * v) / (z * z);
        sum += term;
        largest = largest.max(term.abs());
        if term.abs() < SUM_EPS * sum.abs() || term == 0.0 || !sum.is_finite() {
            break;
        }
    }
    sum += if is_h { yv(v, z) } else { iv(v, z) };
    (sum, term.abs() + largest * SUM_EPS)
}

fn power_series(v: f64, z: f64, is_h: bool) -> (f64, f64) {
    fused(
        #[inline(always)]
        || power_sum(v, z, is_h),
    )
}

#[inline(always)]
fn power_sum(v: f64, z: f64, is_h: bool) -> (f64, f64) {
    let sign = if is_h { -1.0 } else { 1.0 };
    let mut log = -gammaln(v + 1.5) + (v + 1.0) * (z / 2.0).ln();
    let mut scale = 0.0;
    if !(-600.0..=600.0).contains(&log) {
        scale = log / 2.0;
        log -= scale;
    }
    let mut term = 2.0 / PI.sqrt() * log.exp() * gammasgn(v + 1.5);
    let mut sum = term;
    let mut largest = 0.0f64;
    let mut cterm = Double(term, 0.0);
    let mut csum = Double(sum, 0.0);
    let z2 = Double(sign * z * z, 0.0);
    for n in 0..MAXITER {
        let odd = (3 + 2 * n) as f64;
        let divisor = Double(odd, 0.0).mul(Double::sum(odd, 2.0 * v));
        cterm = cterm.mul(z2).div(divisor);
        csum = csum.add(cterm);
        term = cterm.0;
        sum = csum.0;
        largest = largest.max(term.abs());
        if term.abs() < 1e-100 * sum.abs() || term == 0.0 || !sum.is_finite() {
            break;
        }
    }
    let mut error = term.abs() + largest * 1e-22;
    if scale != 0.0 {
        sum *= scale.exp();
        error *= scale.exp();
    }
    if sum == 0.0 && term == 0.0 && v < 0.0 && !is_h {
        return (f64::NAN, f64::INFINITY);
    }
    (sum, error)
}

fn bessel_series(v: f64, z: f64, is_h: bool) -> (f64, f64) {
    if is_h && v < 0.0 {
        return (f64::NAN, f64::INFINITY);
    }
    let mut sum = 0.0;
    let mut largest = 0.0f64;
    let mut cterm = (z / (2.0 * PI)).sqrt();
    let mut term = 0.0f64;
    for n in 0..MAXITER {
        let n = n as f64;
        if is_h {
            term = cterm * jv(n + v + 0.5, z) / (n + 0.5);
            cterm *= z / 2.0 / (n + 1.0);
        } else {
            term = cterm * iv(n + v + 0.5, z) / (n + 0.5);
            cterm *= -z / 2.0 / (n + 1.0);
        }
        sum += term;
        largest = largest.max(term.abs());
        if term.abs() < SUM_EPS * sum.abs() || term == 0.0 || !sum.is_finite() {
            break;
        }
    }
    (sum, term.abs() + largest * 1e-16 + 1e-300 * cterm.abs())
}

/// The Struve function `H` or the modified one `L`.
fn struve_hl(v: f64, z: f64, is_h: bool) -> f64 {
    if v.is_nan() || z.is_nan() {
        return f64::NAN;
    }
    if z < 0.0 {
        return if v != v.floor() {
            f64::NAN
        } else if v % 2.0 == 0.0 {
            -struve_hl(v, -z, is_h)
        } else {
            struve_hl(v, -z, is_h)
        };
    }
    if z == 0.0 {
        return if v < -1.0 {
            gammasgn(v + 1.5) * f64::INFINITY
        } else if v == -1.0 {
            2.0 / PI.sqrt() * rgamma(0.5)
        } else {
            0.0
        };
    }
    let n = -v - 0.5;
    if n == n.floor() && n >= 1.0 {
        return if !is_h {
            iv(n + 0.5, z)
        } else if n % 2.0 == 0.0 {
            jv(n + 0.5, z)
        } else {
            -jv(n + 0.5, z)
        };
    }
    let none = (f64::NAN, f64::INFINITY);
    let mut tries = [none; 3];
    let good = |(value, error): (f64, f64)| error < GOOD_EPS * value.abs();
    if z >= 0.7 * v + 12.0 {
        tries[0] = asymptotic(v, z, is_h);
        if good(tries[0]) {
            return tries[0].0;
        }
    }
    tries[1] = power_series(v, z, is_h);
    if good(tries[1]) {
        return tries[1].0;
    }
    if z < v.abs() + 20.0 {
        tries[2] = bessel_series(v, z, is_h);
        if good(tries[2]) {
            return tries[2].0;
        }
    }
    let best = tries
        .into_iter()
        .reduce(|a, b| if b.1 < a.1 { b } else { a })
        .unwrap_or(none);
    if best.1 < 1e-7 * best.0.abs() || best.1 < 1e-300 {
        return best.0;
    }
    let mut log = -gammaln(v + 1.5) + (v + 1.0) * (z / 2.0).ln();
    if !is_h {
        log = log.abs();
    }
    if log > 700.0 {
        f64::INFINITY * gammasgn(v + 1.5)
    } else {
        f64::NAN
    }
}

/// The Struve function `H_v(x)`.
pub fn struve(v: f64, x: f64) -> f64 {
    struve_hl(v, x, true)
}

/// The modified Struve function `L_v(x)`.
pub fn modstruve(v: f64, x: f64) -> f64 {
    struve_hl(v, x, false)
}

/// The integral of `t^lambda J_nu(2 a t)` over `t` from 0 to 1.
pub fn besselpoly(a: f64, lambda: f64, nu: f64) -> f64 {
    if a == 0.0 {
        return if nu == 0.0 { 1.0 / (lambda + 1.0) } else { 0.0 };
    }
    let (mut nu, mut negate) = (nu, false);
    if nu < 0.0 && nu.floor() == nu {
        nu = -nu;
        negate = nu % 2.0 != 0.0;
    }
    let mut term = (nu * a.ln()).exp() / (gamma(nu + 1.0) * (lambda + nu + 1.0));
    let mut sum = 0.0;
    for m in 0..1000 {
        let m = f64::from(m);
        sum += term;
        let last = term;
        term *= -a * a * (lambda + nu + 1.0 + 2.0 * m)
            / ((nu + m + 1.0) * (m + 1.0) * (lambda + nu + 1.0 + 2.0 * m + 2.0));
        let change = ((term - last) / term).abs();
        if change <= 1e-17 || change.is_nan() {
            break;
        }
    }
    if negate { -sum } else { sum }
}
