//! The hypergeometric functions, written from chapters 13 and 15 of the NIST Digital Library of
//! Mathematical Functions (DLMF); `hyp0f1` follows `_hyp0f1.pxd` of SciPy.
//!
//! Power series are summed in double-double arithmetic, so that the cancellation of their terms
//! costs no digits of the result until it passes about `1e16`, and each sum gives an estimate of
//! its error, by which the way to compute a value is picked.

// A negated comparison is how NaN takes the branch.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::f64::consts::LN_2;

use faer::c64;

use super::cbessel::{civ, cjv};
use super::elementary::fused;
use super::gamma::{gamma, gammaln, gammasgn, rgamma};
use super::{iv, jv};

/// A number as the unevaluated sum of two, of about 32 digits.
#[derive(Clone, Copy)]
struct Dd(f64, f64);

#[inline(always)]
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let v = s - a;
    Dd(s, (a - (s - v)) + (b - v))
}

impl Dd {
    #[inline(always)]
    fn add(self, o: Dd) -> Dd {
        let s = two_sum(self.0, o.0);
        two_sum(s.0, s.1 + self.1 + o.1)
    }

    #[inline(always)]
    fn mul(self, o: Dd) -> Dd {
        let p = self.0 * o.0;
        let e = self.0.mul_add(o.0, -p) + self.0 * o.1 + self.1 * o.0;
        two_sum(p, e)
    }

    /// The product with parts that can overlap by a few bits.
    #[inline(always)]
    fn loose_mul(self, o: Dd) -> Dd {
        let p = self.0 * o.0;
        let e = self.0.mul_add(o.0, -p) + self.0 * o.1 + self.1 * o.0;
        Dd(p, e)
    }

    #[inline(always)]
    fn times(self, x: f64) -> Dd {
        self.mul(Dd(x, 0.0))
    }

    #[inline(always)]
    fn div(self, o: Dd) -> Dd {
        let q = self.0 / o.0;
        let r = self.add(o.times(-q));
        two_sum(q, r.0 / o.0)
    }
}

/// `v * exp(ln)` with the error of it, relative.
#[derive(Clone, Copy)]
struct Value {
    v: c64,
    ln: f64,
    err: f64,
}

/// The most terms of a series.
const TERMS: usize = 100_000;

/// The terms after the `k`th, `term`, in plain numbers, for a sum of the size `size` next to which
/// they are so small that their errors do not count. `None` if they grow above that again.
#[inline(always)]
fn small_terms<const COMPLEX: bool>(
    num: &[f64],
    den: &[f64],
    z: c64,
    k: f64,
    term: (f64, f64),
    size: f64,
) -> Option<(f64, f64)> {
    let (mut re, mut im) = term;
    let (mut sum_re, mut sum_im) = (0.0, 0.0);
    let mut k = k;
    for _ in 0..TERMS {
        k += 1.0;
        let (mut up, mut down) = (1.0, k + 1.0);
        for &a in num {
            up *= a + k;
        }
        for &b in den {
            down *= b + k;
        }
        let ratio = up / down;
        if COMPLEX {
            (re, im) = (
                ratio * (re * z.re - im * z.im),
                ratio * (re * z.im + im * z.re),
            );
        } else {
            re *= ratio * z.re;
        }
        sum_re += re;
        sum_im += im;
        let m = re.abs() + im.abs();
        if m <= 1e-19 * size {
            return Some((sum_re, sum_im));
        }
        if !(m <= SMALL * size) {
            break;
        }
    }
    None
}

/// Of terms that are this small next to the sum, the last digits do not count.
const SMALL: f64 = 1e-4;

/// The series `sum_k prod (num)_k / prod (den)_k * z^k / k!`. It ends where a factor of `num`
/// is 0; a factor of `den` must not be 0 before that.
fn series<const N: usize, const M: usize>(num: &[f64; N], den: &[f64; M], z: c64) -> Value {
    if z.im == 0.0 {
        fused(
            #[inline(always)]
            || sum_series::<false>(num, den, z),
        )
    } else {
        fused(
            #[inline(always)]
            || sum_series::<true>(num, den, z),
        )
    }
}

#[inline(always)]
fn sum_series<const COMPLEX: bool>(num: &[f64], den: &[f64], z: c64) -> Value {
    // The terms and sums are pairs whose second part gathers the rounding errors of the first for
    // a few steps before they are put in order, so that a step need not wait for the one before.
    const STEPS: usize = 8;
    let zero = Dd(0.0, 0.0);
    let (mut re, mut im) = (Dd(1.0, 0.0), zero);
    let (mut sum_re, mut sum_im) = (re, im);
    let (mut big, mut before, mut exp2) = (1.0f64, 1.0f64, 0.0);
    let mut plain = true;
    let gather = |sum: Dd, term: Dd| {
        let s = two_sum(sum.0, term.0);
        Dd(s.0, sum.1 + (s.1 + term.1))
    };
    // Terms that have become small can grow again until `k` is past the negative parameters.
    let past = num
        .iter()
        .chain(den)
        .map(|&v| -v)
        .filter(|&v| v <= 1e4)
        .fold(0.0, f64::max);
    // Whether `z` times the factors could leave the range of floats.
    let far = num.iter().fold(z.re.abs(), |m, a| m * (a.abs() + 1e4)) > 1e280;
    for step in 0..TERMS {
        let k = step as f64;
        let mut factors = num.iter().map(|&a| two_sum(a, k));
        let up = factors.next().unwrap_or(Dd(1.0, 0.0));
        let up = factors.fold(up, Dd::mul);
        if up.0 == 0.0 {
            break;
        }
        let mut down = Dd(k + 1.0, 0.0);
        for &b in den {
            down = down.mul(two_sum(b, k));
        }
        if COMPLEX {
            let ratio = up.div(down);
            (re, im) = (re.mul(ratio), im.mul(ratio));
            (re, im) = (
                re.times(z.re).add(im.times(-z.im)),
                re.times(z.im).add(im.times(z.re)),
            );
            sum_im = gather(sum_im, im);
        } else {
            re = re.loose_mul(match far {
                true => up.div(down).times(z.re),
                false => up.times(z.re).div(down),
            });
        }
        sum_re = gather(sum_re, re);
        if step % STEPS == STEPS - 1 {
            re = two_sum(re.0, re.1);
            sum_re = two_sum(sum_re.0, sum_re.1);
            sum_im = two_sum(sum_im.0, sum_im.1);
        }
        let m = re.0.abs() + im.0.abs();
        big = big.max(m);
        let size = sum_re.0.abs() + sum_im.0.abs();
        if !m.is_finite() {
            return Value {
                v: c64::new(f64::NAN, f64::NAN),
                ln: 0.0,
                err: f64::INFINITY,
            };
        }
        if k > past && m <= before && (m <= 1e-19 * size || m <= 1e-35 * big) {
            break;
        }
        if plain && k > past && m <= before && m <= SMALL * size {
            if let Some(rest) = small_terms::<COMPLEX>(num, den, z, k, (re.0, im.0), size) {
                sum_re = gather(sum_re, Dd(rest.0, 0.0));
                sum_im = gather(sum_im, Dd(rest.1, 0.0));
                break;
            }
            plain = false;
        }
        before = m;
        if m > 1e200 {
            let scale = 2f64.powi(-600);
            for x in [&mut re, &mut im, &mut sum_re, &mut sum_im] {
                *x = x.times(scale);
            }
            big *= scale;
            before *= scale;
            exp2 += 600.0;
        }
        if step == TERMS - 1 {
            return Value {
                v: c64::new(f64::NAN, f64::NAN),
                ln: 0.0,
                err: f64::INFINITY,
            };
        }
    }
    let v = c64::new(sum_re.0 + sum_re.1, sum_im.0 + sum_im.1);
    // A sum of small terms that is 0 is so to the last digit of the larger numbers.
    let size = v.re.abs() + v.im.abs();
    let err = if size == 0.0 && big <= 1e10 {
        2e-16
    } else {
        big * 1e-31 / size + 2e-16
    };
    Value {
        v,
        ln: exp2 * LN_2,
        err,
    }
}

/// `v * exp(ln)`, where `exp(ln)` alone may overflow, and without `inf * 0`.
fn scaled(v: c64, ln: c64) -> c64 {
    if v == c64::new(0.0, 0.0) {
        return v;
    }
    let halves = if ln.re.abs() > 600.0 { 2.0 } else { 1.0 };
    let f = (ln.re / halves).exp();
    let times = |x: f64| {
        if x == 0.0 {
            x
        } else if halves == 2.0 {
            x * f * f
        } else {
            x * f
        }
    };
    if ln.im == 0.0 {
        return c64::new(times(v.re), times(v.im));
    }
    let w = v * c64::new(ln.im.cos(), ln.im.sin());
    c64::new(times(w.re), times(w.im))
}

fn whole(x: f64) -> bool {
    x == x.floor()
}

fn real(x: f64) -> c64 {
    c64::new(x, 0.0)
}

fn nan() -> c64 {
    c64::new(f64::NAN, f64::NAN)
}

/// `scipy.special.hyp0f1` of a complex `z`.
pub fn chyp0f1(v: f64, z: c64) -> c64 {
    if v.is_nan() || z.re.is_nan() || z.im.is_nan() || (v <= 0.0 && whole(v)) {
        return nan();
    }
    if z == real(0.0) || v.is_infinite() {
        return real(1.0);
    }
    if z.im == 0.0 && z.re == f64::INFINITY {
        return real(z.re * gammasgn(v));
    }
    if z.norm() <= 200.0 || v.abs() >= z.norm() {
        let s = series(&[], &[v], z);
        return scaled(s.v, real(s.ln));
    }
    // The Bessel functions, DLMF 10.16.9 and 10.39.9.
    let up = z.re > 0.0;
    let root = if up { z } else { -z }.sqrt();
    let bessel = if z.im == 0.0 && up {
        real(iv(v - 1.0, 2.0 * root.re))
    } else if z.im == 0.0 {
        real(jv(v - 1.0, 2.0 * root.re))
    } else if up {
        civ(v - 1.0, root * 2.0)
    } else {
        cjv(v - 1.0, root * 2.0)
    };
    let power = root.ln() * (1.0 - v);
    scaled(bessel * gammasgn(v), power + real(gammaln(v)))
}

/// `scipy.special.hyp0f1` of real numbers.
pub fn hyp0f1(v: f64, x: f64) -> f64 {
    chyp0f1(v, real(x)).re
}

/// The asymptotic expansion of `1F1` for large `|z|`, DLMF 13.7.2. `err` is infinite where it
/// does not reach the precision.
fn hyp1f1_large(a: f64, b: f64, z: c64) -> Value {
    // The smallest term of a divergent series `sum (p)_s (q)_s / s! w^-s` bounds its error.
    let tail = |p: f64, q: f64, w: c64| -> (c64, f64) {
        let (mut term, mut sum) = (real(1.0), real(1.0));
        for s in 0..500 {
            let s = s as f64;
            let next = term * ((p + s) * (q + s) / (s + 1.0)) / w;
            if next.norm() >= term.norm() && s > p.abs().max(q.abs()) {
                break;
            }
            term = next;
            sum += term;
            if term.norm() <= 1e-18 * sum.norm() {
                return (sum, 0.0);
            }
        }
        (sum, term.norm() / sum.norm())
    };
    let ln_b = gammaln(b);
    let sign_b = gammasgn(b);
    // Each part as (value, logarithm of its size, error).
    let part = |g: f64, exponent: c64, (s, e): (c64, f64)| -> (c64, c64, f64) {
        if rgamma(g) == 0.0 {
            return (real(0.0), real(0.0), 0.0);
        }
        let ln = exponent + real(ln_b - gammaln(g));
        (s * (sign_b * gammasgn(g)), ln, e)
    };
    let log = z.ln();
    let first = part(a, z + log * (a - b), tail(1.0 - a, b - a, z));
    // (-z)^-a, with the principal branch.
    let second = part(b - a, -(-z).ln() * a, tail(a, a - b + 1.0, -z));
    let size = |p: &(c64, c64, f64)| {
        if p.0 == real(0.0) {
            f64::NEG_INFINITY
        } else {
            p.1.re + p.0.norm().ln()
        }
    };
    let (mut big, mut small) = (first, second);
    if size(&second) > size(&first) {
        (big, small) = (second, first);
    }
    let gap = size(&small) - size(&big);
    let mut v = big.0;
    if gap > -40.0 {
        v += scaled(small.0, small.1 - big.1);
    }
    let mut err = big.2 + small.2 * gap.exp() + 2e-16 * (1.0 + big.1.norm());
    if z.im == 0.0 {
        // On the line of the real numbers the smaller part is not all there; drop what is left.
        v.im = 0.0;
        if z.re > 0.0 {
            let only = first.0.re * first.1.im.cos();
            v = real(only);
            big = first;
            err = first.2 + 2e-16 * (1.0 + first.1.norm());
            // Where the smaller part is not negligible, as next to `a = 0`, this is not enough.
            if first.0 == real(0.0) || size(&second) - size(&first) > -36.0 {
                err = f64::INFINITY;
            }
        }
    }
    if err > 1e-12 {
        err = f64::INFINITY;
    }
    let w = scaled(v, c64::new(0.0, big.1.im));
    Value {
        v: if z.im == 0.0 { real(w.re) } else { w },
        ln: big.1.re,
        err,
    }
}

/// `1F1` by the best of its series, Kummer's transformation of it and its asymptotic expansion.
/// A polynomial `M(-m, b, z) exp(shift)` by the recurrence on the degree, DLMF 13.3.1.
fn hyp1f1_recurrence(m: f64, b: f64, z: c64, shift: f64) -> c64 {
    // `M(-k + 1)`, `M(-k)` and the logarithm taken off both.
    let (mut before, mut now, mut ln) = (real(1.0), real(1.0) - z / b, shift);
    for k in 1..m as usize {
        let k = k as f64;
        let next = -(now * (z - (2.0 * k + b)) + before * k) / (b + k);
        (before, now) = (now, next);
        if now.norm() > 1e200 {
            before *= 1e-200;
            now *= 1e-200;
            ln += 200.0 * std::f64::consts::LN_10;
        }
    }
    scaled(now, real(ln))
}

fn hyp1f1_value(a: f64, b: f64, z: c64, shift: f64) -> c64 {
    let value = |v: Value, extra: c64| scaled(v.v, extra + real(v.ln + shift));
    if whole(a) && (-1e4..=0.0).contains(&a) {
        let s = series(&[a], &[b], z);
        if s.err < 1e-13 || z.re <= 0.0 {
            return value(s, real(0.0));
        }
        // The terms cancel: by the recurrence on the degree instead.
        return hyp1f1_recurrence(-a, b, z, shift);
    }
    let ba = b - a;
    if whole(ba) && (-1e4..=0.0).contains(&ba) && z.re < 0.0 {
        let s = series(&[ba], &[b], -z);
        if s.err < 1e-13 {
            return value(s, z);
        }
        return scaled(
            hyp1f1_recurrence(-ba, b, -z, shift + z.re),
            c64::new(0.0, z.im),
        );
    }
    if z.norm() >= 30.0 {
        let s = hyp1f1_large(a, b, z);
        if s.err < 1e-13 {
            return value(s, real(0.0));
        }
    }
    let direct = || (series(&[a], &[b], z), real(0.0));
    let kummer = || (series(&[ba], &[b], -z), z);
    let mut best = if z.re < 0.0 { kummer() } else { direct() };
    if best.0.err > 1e-14 {
        let other = if z.re < 0.0 { direct() } else { kummer() };
        if other.0.err < best.0.err {
            best = other;
        }
    }
    if best.0.err > 1e-12 && z.im == 0.0 {
        // Recur in `a` from where the series does well, DLMF 13.3.1, with `x > 0`.
        let (a, x, extra) = if z.re > 0.0 {
            (a, z.re, 0.0)
        } else {
            (ba, -z.re, z.re)
        };
        if (-1e6..-1.0).contains(&a) {
            return recur_a(a, b, x, extra + shift);
        }
    }
    if best.0.err > 1e-2 {
        return nan();
    }
    value(best.0, best.1)
}

/// `exp(extra) * M(a, b, x)` for `a < -1` and `x > 0`, down from `M` of an `a` in `(0, 1]`.
fn recur_a(a: f64, b: f64, x: f64, extra: f64) -> c64 {
    let steps = (-a).floor() + 1.0;
    let start = a + steps;
    let one = series(&[start + 1.0], &[b], real(x));
    let two = series(&[start], &[b], real(x));
    let mut above = one.v.re * (one.ln - two.ln).exp();
    let mut now = two.v.re;
    let mut ln = two.ln;
    let mut t = start;
    for _ in 0..steps as usize {
        let below = (t * above - (2.0 * t - b + x) * now) / (b - t);
        (above, now) = (now, below);
        if now.abs() > 1e200 {
            above *= 1e-200;
            now *= 1e-200;
            ln += 200.0 * std::f64::consts::LN_10;
        }
        t -= 1.0;
    }
    scaled(real(now), real(ln + extra))
}

/// `scipy.special.hyp1f1` of a complex `z`: Kummer's `M(a, b, z)`.
pub fn chyp1f1(a: f64, b: f64, z: c64) -> c64 {
    if a.is_nan() || b.is_nan() || z.re.is_nan() || z.im.is_nan() {
        return nan();
    }
    // As SciPy has it of complex numbers; [`hyp1f1`] has polynomials at some poles.
    if b <= 0.0 && whole(b) {
        return real(f64::INFINITY);
    }
    if a == 0.0 || z == real(0.0) {
        return real(1.0);
    }
    if a == b {
        return scaled(real(1.0), z);
    }
    if z.re.is_infinite() || z.im.is_infinite() {
        return match (z.im == 0.0, z.re > 0.0) {
            (true, true) => real(f64::INFINITY * gammasgn(a) * gammasgn(b)),
            (true, false) if a > 0.0 => real(0.0),
            _ => nan(),
        };
    }
    hyp1f1_value(a, b, z, 0.0)
}

/// `M(a, b, x) exp(shift)`, also where `M` alone is beyond the range of numbers. `b` is not a
/// pole.
pub(super) fn hyp1f1_scaled(a: f64, b: f64, x: f64, shift: f64) -> f64 {
    if a == 0.0 || x == 0.0 {
        return shift.exp();
    }
    hyp1f1_value(a, b, real(x), shift).re
}

/// `scipy.special.hyp1f1` of real numbers.
pub fn hyp1f1(a: f64, b: f64, x: f64) -> f64 {
    // At a pole `b`, a polynomial if it ends before the pole, also for `a = b`.
    if b <= 0.0 && whole(b) && a < 0.0 && whole(a) && a >= b.max(-1e4) && x.is_finite() {
        let s = series(&[a], &[b], real(x));
        return scaled(s.v, real(s.ln)).re;
    }
    chyp1f1(a, b, real(x)).re
}

/// A polynomial `F(-m, b; c; z)` as `(c - b)_m / (c)_m F(-m, b; b - c - m + 1; 1 - z)`,
/// DLMF 15.8.7, whose terms can cancel less.
fn hyp2f1_reflected(a: f64, b: f64, c: f64, z: c64) -> (c64, f64) {
    let none = (nan(), f64::INFINITY);
    let ends = |x: f64| x <= 0.0 && whole(x);
    let (m, b) = if ends(a) && !(ends(b) && b > a) {
        (-a, b)
    } else {
        (-b, a)
    };
    let third = b - c - m + 1.0;
    if ends(third) && -third < m {
        return none;
    }
    let (mut ln, mut sign) = (0.0, 1.0);
    for k in 0..m as usize {
        let factor = (c - b + k as f64) / (c + k as f64);
        ln += factor.abs().ln();
        sign *= factor.signum();
    }
    if !ln.is_finite() {
        return none;
    }
    let s = series(&[-m, b], &[third], real(1.0) - z);
    (
        scaled(s.v * sign, real(s.ln + ln)),
        s.err + 1e-15 * m.sqrt(),
    )
}

/// A polynomial `F(-m, b; c; z)` by the recurrence on the degree, DLMF 15.5.11.
fn hyp2f1_recurrence(a: f64, b: f64, c: f64, z: c64) -> c64 {
    let ends = |x: f64| x <= 0.0 && whole(x);
    let (m, b) = if ends(a) && !(ends(b) && b > a) {
        (-a, b)
    } else {
        (-b, a)
    };
    // `F(-k + 1)`, `F(-k)` and the logarithm taken off both.
    let (mut before, mut now, mut ln) = (real(1.0), real(1.0) - z * (b / c), 0.0);
    for k in 1..m as usize {
        let k = k as f64;
        let next = -(now * (real(-2.0 * k - c) + z * (b + k)) - before * (z - 1.0) * k) / (c + k);
        (before, now) = (now, next);
        if now.norm() > 1e200 {
            before *= 1e-200;
            now *= 1e-200;
            ln += 200.0 * std::f64::consts::LN_10;
        }
    }
    scaled(now, real(ln))
}

fn hyp2f1_series(a: f64, b: f64, c: f64, z: c64) -> (c64, f64) {
    let s = series(&[a, b], &[c], z);
    (scaled(s.v, real(s.ln)), s.err)
}

/// `gamma(n) gamma(m) / (gamma(d) gamma(e))`; `n` and `m` are not poles.
fn gamma_ratio(n: f64, m: f64, d: f64, e: f64) -> f64 {
    if [n, m, d, e].iter().all(|x| x.abs() < 80.0) {
        return gamma(n) * rgamma(d) * (gamma(m) * rgamma(e));
    }
    if rgamma(d) == 0.0 && d <= 0.0 || rgamma(e) == 0.0 && e <= 0.0 {
        return 0.0;
    }
    let ln = gammaln(n) + gammaln(m) - gammaln(d) - gammaln(e);
    gammasgn(n) * gammasgn(m) * gammasgn(d) * gammasgn(e) * ln.exp()
}

/// The sum of two terms, each with its relative error, and the relative error of the sum.
fn two_terms(first: (c64, f64), second: (c64, f64)) -> (c64, f64) {
    let v = first.0 + second.0;
    let off = first.0.norm() * (first.1 + 1e-15) + second.0.norm() * (second.1 + 1e-15);
    let err = off / v.norm();
    (v, if err.is_nan() { f64::INFINITY } else { err })
}

/// `2F1` by its series in `1 / z`, DLMF 15.8.2, where `a - b` is not an integer.
fn hyp2f1_inverse(a: f64, b: f64, c: f64, z: c64) -> (c64, f64) {
    let term = |a: f64, b: f64| {
        let factor = gamma_ratio(c, b - a, b, c - a);
        if factor == 0.0 {
            return (real(0.0), 0.0);
        }
        let (v, err) = hyp2f1_series(a, a - c + 1.0, a - b + 1.0, z.inv());
        ((-z).powf(-a) * v * factor, err)
    };
    two_terms(term(a, b), term(b, a))
}

/// `2F1` by its series in `1 - z`, DLMF 15.8.4, where `c - a - b` is not an integer.
fn hyp2f1_around_one(a: f64, b: f64, c: f64, z: c64) -> (c64, f64) {
    // `1 - z` of the other side of the line, also for a zero imaginary part.
    let (d, w) = (c - a - b, c64::new(1.0 - z.re, -z.im));
    // Both terms are large next to an integer `d`, by as much as the rounding of `d` counts.
    let rounded = 2e-16 * (a.abs() + b.abs() + c.abs()) / (d - d.round()).abs();
    let first = gamma_ratio(c, d, c - a, c - b);
    let first = if first == 0.0 {
        (real(0.0), 0.0)
    } else {
        let (v, err) = hyp2f1_series(a, b, 1.0 - d, w);
        (v * first, err + rounded)
    };
    let second = gamma_ratio(c, -d, a, b);
    let second = if second == 0.0 {
        (real(0.0), 0.0)
    } else {
        let (v, err) = hyp2f1_series(c - a, c - b, d + 1.0, w);
        (w.powf(d) * v * second, err + rounded)
    };
    two_terms(first, second)
}

/// Follows the solution of the differential equation from the series at `|z| = 1/2` to `z`, by
/// its Taylor series around points on the way. Every step is at most half as long as the
/// distance to 0 and 1, where the equation is singular.
fn hyp2f1_path(a: f64, b: f64, c: f64, z: c64) -> c64 {
    // Which side of the cut `z` is on; on the line itself the sign of its zero says.
    let side = 1f64.copysign(z.im);
    let mut way = vec![z];
    let start = if z.re > 0.5 && z.im.abs() < 0.5 {
        if z.re > 1.0 {
            way.push(c64::new(1.0, 0.5 * side));
            c64::new(0.3, 0.4 * side)
        } else {
            real(0.5)
        }
    } else {
        z * (0.5 / z.norm())
    };
    let mut at = start;
    let (mut w, _) = hyp2f1_series(a, b, c, at);
    let mut d = hyp2f1_series(a + 1.0, b + 1.0, c + 1.0, at).0 * (a * b / c);
    let longest = 8.0 / (1.0 + a.abs().max(b.abs()).max(c.abs()));
    let mut steps = 0;
    while let Some(&goal) = way.last() {
        steps += 1;
        if steps > 20_000 {
            return nan();
        }
        let left = goal - at;
        let near = at.norm().min((real(1.0) - at).norm());
        // The step, shorter where the parameters are large.
        let limit = near * longest.min(0.5);
        let last = left.norm() <= limit;
        let next = if last {
            goal
        } else {
            at + left * (limit / left.norm())
        };
        let h = next - at;
        if last {
            way.pop();
        }
        if h == real(0.0) {
            continue;
        }
        // `t_n` are the terms `u_n h^n` of the Taylor series around `at`.
        let ratio = h / at / (real(1.0) - at);
        let p1 = real(1.0) - at * 2.0;
        let q0 = real(c) - at * (a + b + 1.0);
        let (mut t0, mut t1) = (w, d * h);
        let (mut sum, mut slope) = (t0 + t1, t1);
        let mut small = 0;
        let mut n = 0.0;
        while small < 3 {
            let t2 = ratio * (t0 * h * ((n + a) * (n + b)) - (p1 * n + q0) * t1 * (n + 1.0))
                / ((n + 1.0) * (n + 2.0));
            sum += t2;
            slope += t2 * (n + 2.0);
            (t0, t1) = (t1, t2);
            n += 1.0;
            small = if t2.norm() * (n + 1.0) <= 1e-18 * (sum.norm() + slope.norm()) {
                small + 1
            } else {
                0
            };
            if t2.norm().is_infinite() {
                return real(f64::INFINITY);
            }
            if n > 500.0 || t2.norm().is_nan() {
                return nan();
            }
        }
        (at, w, d) = (next, sum, slope / h);
    }
    w
}

/// `scipy.special.hyp2f1` of a complex `z`: the function `F(a, b; c; z)` of Gauss.
pub fn chyp2f1(a: f64, b: f64, c: f64, z: c64) -> c64 {
    if !(a.is_finite() && b.is_finite() && c.is_finite()) || z.re.is_nan() || z.im.is_nan() {
        return nan();
    }
    // The degree, where the series ends.
    let ends = |x: f64| {
        if x <= 0.0 && whole(x) {
            -x
        } else {
            f64::INFINITY
        }
    };
    let degree = ends(a).min(ends(b));
    // At a pole `c` too, as SciPy.
    if a == 0.0 || b == 0.0 {
        return real(1.0);
    }
    if z == real(0.0) {
        return real(if c == 0.0 { f64::NAN } else { 1.0 });
    }
    if c <= 0.0 && whole(c) && !(degree <= -c) {
        return real(f64::INFINITY);
    }
    if degree <= 1e4 {
        let (value, err) = hyp2f1_series(a, b, c, z);
        if err <= 1e-12 {
            return value;
        }
        let (other, other_err) = hyp2f1_reflected(a, b, c, z);
        if other_err <= 1e-12 {
            return other;
        }
        return hyp2f1_recurrence(a, b, c, z);
    }
    if !(a.abs() <= 1e4 && b.abs() <= 1e4 && c.abs() <= 1e4) || !(z.norm() <= 1e100) {
        return nan();
    }
    if z == real(1.0) {
        let d = c - a - b;
        if d <= 0.0 {
            return real(f64::INFINITY);
        }
        // Gauss's sum, DLMF 15.4.20.
        let pole = |v: f64| v <= 0.0 && whole(v);
        if pole(c - a) || pole(c - b) {
            return real(0.0);
        }
        if [c, d, c - a, c - b].iter().all(|v| v.abs() < 170.0) {
            return real(gamma(c) * rgamma(c - a) * (gamma(d) * rgamma(c - b)));
        }
        let ln = gammaln(c) + gammaln(d) - gammaln(c - a) - gammaln(c - b);
        let sign = gammasgn(c) * gammasgn(d) * gammasgn(c - a) * gammasgn(c - b);
        return real(sign * ln.exp());
    }
    if c == a {
        return (real(1.0) - z).powf(-b);
    }
    if c == b {
        return (real(1.0) - z).powf(-a);
    }
    let pfaff = z / (z - 1.0);
    // DLMF 15.8.1.
    let transformed = |a: f64, other: f64| {
        let (v, err) = hyp2f1_series(a, c - other, c, pfaff);
        ((real(1.0) - z).powf(-a) * v, err)
    };
    let mut best = (nan(), f64::INFINITY);
    if z.norm() <= 0.75 {
        best = hyp2f1_series(a, b, c, z);
    }
    if best.1 > 1e-14 && pfaff.norm() <= 0.75 {
        for found in [transformed(a, b), transformed(b, a)] {
            if found.1 < best.1 {
                best = found;
            }
            if best.1 <= 1e-14 {
                break;
            }
        }
    }
    if best.1 > 1e-13 && z.norm() >= 1.3 && !whole(a - b) {
        let found = hyp2f1_inverse(a, b, c, z);
        if found.1 < best.1 {
            best = found;
        }
    }
    if best.1 > 1e-13 && (real(1.0) - z).norm() <= 0.75 && !whole(c - a - b) {
        let found = hyp2f1_around_one(a, b, c, z);
        if found.1 < best.1 {
            best = found;
        }
    }
    // Slow, but with all its digits where the two terms about 1 cancel. Where it has lost some too,
    // the path below is better, if that is what is left.
    if best.1 > 1e-14 && (0.75..0.97).contains(&z.norm()) {
        let found = hyp2f1_series(a, b, c, z);
        if found.1 <= 1e-14 || found.1 < best.1 && best.1 < 1e-9 {
            best = found;
        }
    }
    if best.1 < 1e-12 {
        return best.0;
    }
    let path = hyp2f1_path(a, b, c, z);
    // Where the formulas lost digits but not all of them, they can still be the better.
    if best.1 < 1e-9 || path.re.is_nan() {
        return if best.1 < 1e-3 { best.0 } else { path };
    }
    path
}

/// `scipy.special.hyp2f1` of real numbers. Beyond 1 it is infinite, unless it is a polynomial.
pub fn hyp2f1(a: f64, b: f64, c: f64, x: f64) -> f64 {
    let polynomial = (a <= 0.0 && whole(a)) || (b <= 0.0 && whole(b));
    if x > 1.0 && !polynomial && a.is_finite() && b.is_finite() && c.is_finite() {
        // (1 - x)^-b where c is a, which stays real for a whole b.
        if c == a && whole(b) {
            return (1.0 - x).powf(-b);
        }
        if c == b && whole(a) {
            return (1.0 - x).powf(-a);
        }
        return f64::INFINITY;
    }
    let value = chyp2f1(a, b, c, real(x)).re;
    // Next to 1 the value can be beyond the range of numbers, about
    // `gamma(c) gamma(-d) / (gamma(a) gamma(b)) (1 - x)^d` with `d = c - a - b < 0`.
    let d = c - a - b;
    if value.is_nan() && x < 1.0 && d < 0.0 && d * (1.0 - x).ln() > 720.0 {
        return f64::INFINITY * gammasgn(c) * gammasgn(a) * gammasgn(b) * gammasgn(-d);
    }
    value
}

/// `U(a, b, x) * gamma(a)` for `a >= 1` as `(v, ln)`: the integral of DLMF 13.4.4 over
/// `s = ln t`, by the trapezoidal rule, which converges quickly for such integrands.
fn hyperu_integral(a: f64, b: f64, x: f64) -> (f64, f64) {
    // The one maximum of the integrand is at the positive root of `x t^2 + (x - b + 1) t - a`.
    let p = x - b + 1.0;
    let root = p.hypot(2.0 * (x * a).sqrt());
    let t = if p > 0.0 {
        2.0 * a / (p + root)
    } else {
        (root - p) / (2.0 * x)
    };
    let top = t.ln();
    let log = |s: f64| {
        let t = s.exp();
        // `ln(1 + e^s)`, also where `e^s` overflows.
        let l = if s > 30.0 { s + (-s).exp() } else { t.ln_1p() };
        a * s + (b - a - 1.0) * l - x * t
    };
    let highest = log(top);
    let curve = x * t - (b - a - 1.0) * t / (1.0 + t) / (1.0 + t);
    let h = (0.5 / curve.abs().sqrt()).min(0.125);
    let mut sum = 1.0;
    for way in [h, -h] {
        for k in 1..200_000 {
            let term = (log(top + way * k as f64) - highest).exp();
            sum += term;
            if !(term > 1e-18 * sum) {
                break;
            }
        }
    }
    (sum * h, highest)
}

/// `scipy.special.hyperu`: Tricomi's `U(a, b, x)` for `x >= 0`.
pub fn hyperu(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        // DLMF 13.2.14 to 13.2.22.
        if b > 1.0 {
            return f64::INFINITY;
        }
        return super::poch(1.0 - b + a, -a);
    }
    if a == 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return if a > 0.0 { 0.0 } else { f64::INFINITY };
    }
    if !(a.abs() <= 1e6 && b.abs() <= 1e6) {
        return f64::NAN;
    }
    // The expansion for large x, DLMF 13.7.3.
    let (mut term, mut sum) = (1.0, 1.0f64);
    for s in 0..200 {
        let s = s as f64;
        let next = -term * (a + s) * (a - b + 1.0 + s) / ((s + 1.0) * x);
        if next.abs() > term.abs() {
            break;
        }
        term = next;
        sum += term;
        if term.abs() <= 1e-18 * sum.abs() {
            return sum * x.powf(-a);
        }
    }
    let by_integral = |a: f64, b: f64| {
        let (v, ln) = hyperu_integral(a, b, x);
        (v, ln - gammaln(a))
    };
    // By two functions `M`, DLMF 13.2.42, where they do not cancel.
    let by_series = || {
        let term = |factor: f64, v: Value, power: f64| {
            if factor == 0.0 {
                return (real(0.0), 0.0);
            }
            (scaled(v.v * factor, real(v.ln + power)), v.err)
        };
        let first = if rgamma(a - b + 1.0) == 0.0 {
            0.0
        } else {
            gamma(1.0 - b) * rgamma(a - b + 1.0)
        };
        let second = if rgamma(a) == 0.0 {
            0.0
        } else {
            gamma(b - 1.0) * rgamma(a)
        };
        two_terms(
            term(first, series(&[a], &[b], real(x)), 0.0),
            term(
                second,
                series(&[a - b + 1.0], &[2.0 - b], real(x)),
                (1.0 - b) * x.ln(),
            ),
        )
    };
    if a >= 1.0 {
        // The series takes few terms here. The rounding of `b` counts by its distance to a pole.
        let near = (b - b.round()).abs() > 0.01 * b.abs().max(1.0);
        if x < 2.0 && a < 20.0 && b.abs() < 20.0 && near {
            let found = by_series();
            if found.1 < 4e-15 {
                return found.0.re;
            }
        }
        let (v, ln) = by_integral(a, b);
        return v * ln.exp();
    }
    if x < 30.0 && !whole(b) {
        let found = by_series();
        if found.1 < 1e-13 {
            return found.0.re;
        }
    }
    // Kummer's transformation, DLMF 13.2.40.
    if a - b + 1.0 >= 1.0 {
        let (v, ln) = by_integral(a - b + 1.0, 2.0 - b);
        return v * (ln + (1.0 - b) * x.ln()).exp();
    }
    // Down from two values of larger `a`, DLMF 13.3.7, in which direction `U` grows.
    let (mut now, mut above, mut ln, mut t, steps) = if whole(a) {
        (1.0, 0.0, 0.0, 0.0, -a)
    } else {
        let steps = (1.0 - a).ceil();
        let start = a + steps;
        let (v, ln) = by_integral(start, b);
        let (w, other) = by_integral(start + 1.0, b);
        (v, w * (other - ln).exp(), ln, start, steps)
    };
    for _ in 0..steps as usize {
        let below = -(b - 2.0 * t - x) * now - t * (t - b + 1.0) * above;
        (above, now) = (now, below);
        if now.abs() > 1e200 {
            above *= 1e-200;
            now *= 1e-200;
            ln += 200.0 * std::f64::consts::LN_10;
        }
        t -= 1.0;
    }
    scaled(real(now), real(ln)).re
}
