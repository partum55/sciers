//! Carlson's symmetric elliptic integrals, the incomplete integrals of Legendre made of them, and
//! the functions of Jacobi.
//!
//! The symmetric integrals are computed by the duplication method of B. C. Carlson, "Numerical
//! computation of real or complex elliptic integrals", Numer. Algor. 10 (1995), and the relations
//! of the DLMF, chapter 19.

use std::f64::consts::{FRAC_PI_2, PI};
use std::ops::{Add, Div, Mul, Neg, Sub};

use faer::c64;

use super::integrals::{ellipe, ellipk};

/// Real or complex numbers, as the integrals need them.
trait Number:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    const NAN: Self;
    fn of(x: f64) -> Self;
    fn sqrt(self) -> Self;
    fn ln(self) -> Self;
    fn size(self) -> f64;
    /// The base 2 logarithm of the number to divide by, for arguments whose sizes go from
    /// `small` to `large`.
    fn centre(small: f64, large: f64) -> f64;
    /// `1 + e` of the duplication for `RJ`, where `e` is the product of `(p - x) / (p + x)`
    /// over the three square roots `x`.
    fn one_plus_product(p: Self, x: [Self; 3], e: Self) -> Self;
    fn has_nan(self) -> bool;
}

impl Number for f64 {
    const NAN: f64 = f64::NAN;
    fn of(x: f64) -> f64 {
        x
    }
    fn sqrt(self) -> f64 {
        f64::sqrt(self)
    }
    fn ln(self) -> f64 {
        f64::ln(self)
    }
    fn size(self) -> f64 {
        self.abs()
    }
    fn centre(small: f64, large: f64) -> f64 {
        0.5 * (small.log2() + large.log2())
    }
    fn one_plus_product(p: f64, x: [f64; 3], e: f64) -> f64 {
        if e > -0.5 {
            return 1.0 + e;
        }
        // Each factor is 1 - c or c - 1 with c = 2 min / (p + x), and 1 - |e| is a sum of
        // positive numbers in the c.
        let [a, b, c] = x.map(|x| 2.0 * p.min(x) / (p + x));
        a + (1.0 - a) * (b + (1.0 - b) * c)
    }
    fn has_nan(self) -> bool {
        self.is_nan()
    }
}

impl Number for c64 {
    const NAN: c64 = c64::new(f64::NAN, f64::NAN);
    fn of(x: f64) -> c64 {
        c64::new(x, 0.0)
    }
    fn sqrt(self) -> c64 {
        c64::sqrt(self)
    }
    fn ln(self) -> c64 {
        c64::ln(self)
    }
    fn one_plus_product(_: c64, _: [c64; 3], e: c64) -> c64 {
        e + 1.0
    }
    fn size(self) -> f64 {
        self.re.hypot(self.im)
    }
    // Division of complex numbers squares the divisor, so that nothing may be large.
    fn centre(_: f64, large: f64) -> f64 {
        large.log2()
    }
    fn has_nan(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }
}

/// The arguments divided by a power of 4 between the smallest and the largest, if they are far
/// from 1, and the square root of that power. The integrals are homogeneous, so the result is
/// corrected by a power of it.
fn scaled<T: Number, const N: usize>(mut x: [T; N]) -> ([T; N], f64) {
    let sizes = x.iter().map(|v| v.size()).filter(|&v| v > 0.0);
    let (small, large) = sizes.fold((f64::INFINITY, 0.0), |(s, l): (f64, f64), v| {
        (s.min(v), l.max(v))
    });
    if large == 0.0 || !large.is_finite() || (small > 1e-60 && large < 1e60) {
        return (x, 1.0);
    }
    let root = 2.0_f64.powi((T::centre(small, large) / 2.0).round() as i32);
    for v in &mut x {
        // A product, as the division of complex numbers would lose the smallest.
        *v = *v * T::of(1.0 / root) * T::of(1.0 / root);
    }
    (x, root)
}

/// The most steps of the duplication; each divides the spread of the arguments by 4, but that of
/// `RJ` from a `p` far above the others takes hundreds.
const STEPS: usize = 1000;

fn rf<T: Number>(x: T, y: T, z: T) -> T {
    let ([x, y, z], root) = scaled([x, y, z]);
    let mean = (x + y + z) / T::of(3.0);
    // (3 eps)^(-1/6)
    let limit = 400.0
        * (mean - x)
            .size()
            .max((mean - y).size())
            .max((mean - z).size());
    let (mut a, mut xn, mut yn, mut zn, mut power) = (mean, x, y, z, 1.0);
    for _ in 0..STEPS {
        if power * limit <= a.size() || a.has_nan() {
            break;
        }
        let (sx, sy, sz) = (xn.sqrt(), yn.sqrt(), zn.sqrt());
        let lambda = sx * sy + sy * sz + sz * sx;
        let next = |v: T| (v + lambda) * T::of(0.25);
        (a, xn, yn, zn) = (next(a), next(xn), next(yn), next(zn));
        power *= 0.25;
    }
    let u = (mean - x) * T::of(power) / a;
    let v = (mean - y) * T::of(power) / a;
    let w = -u - v;
    let e2 = u * v - w * w;
    let e3 = u * v * w;
    let series =
        T::of(1.0) - e2 * T::of(0.1) + e3 * T::of(1.0 / 14.0) + e2 * e2 * T::of(1.0 / 24.0)
            - e2 * e3 * T::of(3.0 / 44.0);
    series / a.sqrt() * T::of(1.0 / root)
}

fn rc<T: Number>(x: T, y: T) -> T {
    // For y next to nothing, ln(4 x / y) / (2 sqrt(x)).
    if y.size() < 1e-40 * x.size() {
        return (x.ln() - y.ln() + T::of(4.0_f64.ln())) / x.sqrt() * T::of(0.5);
    }
    let ([x, y], root) = scaled([x, y]);
    let mean = (x + y + y) / T::of(3.0);
    // (3 eps)^(-1/8)
    let limit = 100.0 * (mean - x).size();
    let (mut a, mut xn, mut yn, mut power) = (mean, x, y, 1.0);
    for _ in 0..STEPS {
        if power * limit <= a.size() || a.has_nan() {
            break;
        }
        let lambda = xn.sqrt() * yn.sqrt() * T::of(2.0) + yn;
        let next = |v: T| (v + lambda) * T::of(0.25);
        (a, xn, yn) = (next(a), next(xn), next(yn));
        power *= 0.25;
    }
    let s = (y - mean) * T::of(power) / a;
    let tail = [
        9.0 / 8.0,
        159.0 / 208.0,
        9.0 / 22.0,
        3.0 / 8.0,
        1.0 / 7.0,
        0.3,
        0.0,
    ]
    .iter()
    .fold(T::of(0.0), |sum, &c| sum * s + T::of(c));
    (T::of(1.0) + s * tail) / a.sqrt() * T::of(1.0 / root)
}

/// The terms that `RJ` and `RD` end with.
fn series<T: Number>(e2: T, e3: T, e4: T, e5: T) -> T {
    T::of(1.0) - e2 * T::of(3.0 / 14.0) + e3 * T::of(1.0 / 6.0) + e2 * e2 * T::of(9.0 / 88.0)
        - e4 * T::of(3.0 / 22.0)
        - e2 * e3 * T::of(9.0 / 52.0)
        + e5 * T::of(3.0 / 26.0)
}

fn rd<T: Number>(x: T, y: T, z: T) -> T {
    let ([x, y, z], root) = scaled([x, y, z]);
    let mean = (x + y + z * T::of(3.0)) / T::of(5.0);
    // (eps / 4)^(-1/6)
    let limit = 520.0
        * (mean - x)
            .size()
            .max((mean - y).size())
            .max((mean - z).size());
    let (mut a, mut xn, mut yn, mut zn, mut power) = (mean, x, y, z, 1.0);
    let mut sum = T::of(0.0);
    for _ in 0..STEPS {
        if power * limit <= a.size() || a.has_nan() {
            break;
        }
        let (sx, sy, sz) = (xn.sqrt(), yn.sqrt(), zn.sqrt());
        let lambda = sx * sy + sy * sz + sz * sx;
        sum = sum + T::of(power) / (sz * (zn + lambda));
        let next = |v: T| (v + lambda) * T::of(0.25);
        (a, xn, yn, zn) = (next(a), next(xn), next(yn), next(zn));
        power *= 0.25;
    }
    let u = (mean - x) * T::of(power) / a;
    let v = (mean - y) * T::of(power) / a;
    let w = -(u + v) / T::of(3.0);
    let (uv, ww) = (u * v, w * w);
    let e2 = uv - ww * T::of(6.0);
    let e3 = (uv * T::of(3.0) - ww * T::of(8.0)) * w;
    let e4 = (uv - ww) * ww * T::of(3.0);
    let e5 = uv * ww * w;
    let value = T::of(power) * series(e2, e3, e4, e5) / (a * a.sqrt()) + sum * T::of(3.0);
    value * T::of(1.0 / root) * T::of(1.0 / root) * T::of(1.0 / root)
}

/// `RJ` for `p` that is not negative and real.
fn rj_positive<T: Number>(x: T, y: T, z: T, p: T) -> T {
    let ([x, y, z, p], root) = scaled([x, y, z, p]);
    let mean = (x + y + z + p + p) / T::of(5.0);
    // (eps / 4)^(-1/6)
    let limit = 520.0
        * (mean - x)
            .size()
            .max((mean - y).size())
            .max((mean - z).size())
            .max((mean - p).size());
    let (mut a, mut xn, mut yn, mut zn, mut pn, mut power) = (mean, x, y, z, p, 1.0);
    let mut sum = T::of(0.0);
    for _ in 0..STEPS {
        if power * limit <= a.size() || a.has_nan() {
            break;
        }
        let (sx, sy, sz, sp) = (xn.sqrt(), yn.sqrt(), zn.sqrt(), pn.sqrt());
        let lambda = sx * sy + sy * sz + sz * sx;
        let d = (sp + sx) * (sp + sy) * (sp + sz);
        let e = (sp - sx) / (sp + sx) * ((sp - sy) / (sp + sy)) * ((sp - sz) / (sp + sz));
        let one_plus_e = T::one_plus_product(sp, [sx, sy, sz], e);
        sum = sum + T::of(power) / d * rc(T::of(1.0), one_plus_e);
        let next = |v: T| (v + lambda) * T::of(0.25);
        (a, xn, yn, zn, pn) = (next(a), next(xn), next(yn), next(zn), next(pn));
        power *= 0.25;
    }
    let u = (mean - x) * T::of(power) / a;
    let v = (mean - y) * T::of(power) / a;
    let w = (mean - z) * T::of(power) / a;
    let q = -(u + v + w) * T::of(0.5);
    let e2 = u * v + u * w + v * w - q * q * T::of(3.0);
    let uvw = u * v * w;
    let e3 = uvw + e2 * q * T::of(2.0) + q * q * q * T::of(4.0);
    let e4 = (uvw * T::of(2.0) + e2 * q + q * q * q * T::of(3.0)) * q;
    let e5 = uvw * q * q;
    let value = T::of(power) * series(e2, e3, e4, e5) / (a * a.sqrt()) + sum * T::of(6.0);
    value * T::of(1.0 / root) * T::of(1.0 / root) * T::of(1.0 / root)
}

/// `RG` with `z` the argument that is best taken out, which the caller chooses.
fn rg_middle<T: Number>(x: T, y: T, z: T) -> T {
    (z * rf(x, y, z) - (x - z) * (y - z) * rd(x, y, z) / T::of(3.0)
        + x.sqrt() / z.sqrt() * y.sqrt())
        * T::of(0.5)
}

/// `RC(x, y)`, the degenerate `RF(x, y, y)`. For negative `y` it is the principal value.
pub fn elliprc(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() || x < 0.0 || y == 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() || y.is_infinite() {
        return 0.0;
    }
    if y < 0.0 {
        return (x / (x - y)).sqrt() * rc(x - y, -y);
    }
    rc(x, y)
}

/// Carlson's `RF(x, y, z)`, the symmetric integral of the first kind.
pub fn elliprf(x: f64, y: f64, z: f64) -> f64 {
    let v = [x, y, z];
    if v.iter().any(|&v| v.is_nan() || v < 0.0) {
        return f64::NAN;
    }
    if v.iter().any(|v| v.is_infinite()) {
        return 0.0;
    }
    if v.iter().filter(|&&v| v == 0.0).count() > 1 {
        return f64::INFINITY;
    }
    rf(x, y, z)
}

/// Carlson's `RD(x, y, z)`, the symmetric integral of the second kind.
pub fn elliprd(x: f64, y: f64, z: f64) -> f64 {
    if [x, y, z].iter().any(|&v| v.is_nan() || v < 0.0) {
        return f64::NAN;
    }
    if z == 0.0 || (x == 0.0 && y == 0.0 && z.is_finite()) {
        return f64::INFINITY;
    }
    if [x, y, z].iter().any(|v| v.is_infinite()) {
        return 0.0;
    }
    rd(x, y, z)
}

/// Carlson's `RJ(x, y, z, p)`, the symmetric integral of the third kind. For negative `p` it is
/// the principal value.
pub fn elliprj(x: f64, y: f64, z: f64, p: f64) -> f64 {
    let v = [x, y, z];
    if v.iter().any(|&v| v.is_nan() || v < 0.0) || p.is_nan() {
        return f64::NAN;
    }
    if p.is_infinite() || v.iter().any(|v| v.is_infinite()) {
        return 0.0;
    }
    // As SciPy, which gives no value at p = 0, where the integral diverges.
    if p == 0.0 {
        return f64::NAN;
    }
    if v.iter().filter(|&&v| v == 0.0).count() > 1 {
        return f64::INFINITY;
    }
    if p > 0.0 {
        return rj_positive(x, y, z, p);
    }
    // DLMF 19.20.14, with y the middle one of the three, which makes the new p positive.
    let mut v = v;
    v.sort_by(f64::total_cmp);
    let [x, z, y] = v;
    let q = -p;
    let new = (z * (x + y + q) - x * y) / (z + q);
    let product = x * y + p.abs() * new;
    ((new - z) * rj_positive(x, y, z, new) - 3.0 * rf(x, y, z)
        + 3.0 * (x * y * z / product).sqrt() * rc(product, new * q))
        / (z + q)
}

/// Carlson's `RG(x, y, z)`, the completely symmetric integral of the second kind.
pub fn elliprg(x: f64, y: f64, z: f64) -> f64 {
    let mut v = [x, y, z];
    if v.iter().any(|&v| v.is_nan() || v < 0.0) {
        return f64::NAN;
    }
    if v.iter().any(|v| v.is_infinite()) {
        return f64::INFINITY;
    }
    v.sort_by(f64::total_cmp);
    let ([small, middle, large], root) = scaled(v);
    if middle == 0.0 {
        return 0.5 * large.sqrt() * root;
    }
    // With the middle one taken out, the two terms have one sign.
    rg_middle(small, large, middle) * root
}

/// Whether all are real and not negative, where the functions of real numbers, which have the
/// whole range of exponents, are used.
fn real(v: &[c64]) -> bool {
    v.iter().all(|v| v.im == 0.0 && v.re >= 0.0)
}

/// Whether one is a negative number, on the cut of the square root, where SciPy has no value.
fn on_cut(v: &[c64]) -> bool {
    v.iter().any(|v| v.im == 0.0 && v.re < 0.0)
}

/// [`elliprc`] of complex numbers.
pub fn celliprc(x: c64, y: c64) -> c64 {
    if x.has_nan() || y.has_nan() || y.size() == 0.0 || on_cut(&[x]) {
        return c64::NAN;
    }
    if x.size().is_infinite() || y.size().is_infinite() {
        return c64::of(0.0);
    }
    if y.im == 0.0 && x.im == 0.0 {
        return c64::of(elliprc(x.re, y.re));
    }
    if y.im == 0.0 && y.re < 0.0 {
        return (x / (x - y)).sqrt() * rc(x - y, -y);
    }
    rc(x, y)
}

/// Whether the integrals of complex numbers have no value to compute: NaN, or what they are for
/// an infinite argument or `zeros` of them or more.
fn edge(v: &[c64], zeros: usize) -> Option<c64> {
    if v.iter().any(|v| v.has_nan()) || on_cut(v) {
        Some(c64::NAN)
    } else if v.iter().any(|v| v.size().is_infinite()) {
        // SciPy has no value for an infinity in the left half plane.
        let left = v.iter().any(|v| v.size().is_infinite() && v.re < 0.0);
        Some(if left { c64::NAN } else { c64::of(0.0) })
    } else if v.iter().filter(|v| v.size() == 0.0).count() >= zeros {
        Some(c64::of(f64::INFINITY))
    } else {
        None
    }
}

/// [`elliprf`] of complex numbers.
pub fn celliprf(x: c64, y: c64, z: c64) -> c64 {
    if real(&[x, y, z]) {
        return c64::of(elliprf(x.re, y.re, z.re));
    }
    edge(&[x, y, z], 2).unwrap_or_else(|| rf(x, y, z))
}

/// [`elliprd`] of complex numbers.
pub fn celliprd(x: c64, y: c64, z: c64) -> c64 {
    if real(&[x, y, z]) {
        return c64::of(elliprd(x.re, y.re, z.re));
    }
    if z.size() == 0.0 {
        return c64::of(f64::INFINITY);
    }
    edge(&[x, y, z], 2).unwrap_or_else(|| rd(x, y, z))
}

/// Whether `x` is real and not negative and the other two are conjugates.
fn conjugates([x, y, z]: [c64; 3]) -> bool {
    x.im == 0.0 && x.re >= 0.0 && y == z.conj() && y.size() > 0.0
}

/// [`elliprj`] of complex numbers. It has a value where Carlson shows that the duplication
/// holds: `Re p > 0` with `x`, `y` and `z` in the right half plane, or `p` off the negative
/// numbers with them real and not negative, or one so and the others conjugates.
pub fn celliprj(x: c64, y: c64, z: c64, p: c64) -> c64 {
    let v = [x, y, z, p];
    if p.im == 0.0 && real(&[x, y, z]) {
        return c64::of(elliprj(x.re, y.re, z.re, p.re));
    }
    if v.iter().any(|v| v.has_nan()) {
        return c64::NAN;
    }
    if v.iter().any(|v| v.size().is_infinite()) {
        return c64::of(0.0);
    }
    let few_zeros = [x, y, z].iter().filter(|v| v.size() == 0.0).count() < 2;
    let right = p.re > 0.0 && [x, y, z].iter().all(|v| v.re >= 0.0) && few_zeros;
    let off = p.size() > 0.0
        && !on_cut(&[p])
        && (real(&[x, y, z]) && few_zeros
            || conjugates([x, y, z])
            || conjugates([y, z, x])
            || conjugates([z, x, y]));
    if right || off {
        rj_positive(x, y, z, p)
    } else {
        c64::NAN
    }
}

/// [`elliprg`] of complex numbers.
pub fn celliprg(x: c64, y: c64, z: c64) -> c64 {
    let mut v = [x, y, z];
    if real(&v) {
        return c64::of(elliprg(x.re, y.re, z.re));
    }
    if v.iter().any(|v| v.has_nan()) || on_cut(&v) {
        return c64::NAN;
    }
    if v.iter().any(|v| v.size().is_infinite()) {
        return c64::of(f64::INFINITY);
    }
    v.sort_by(|a, b| a.size().total_cmp(&b.size()));
    let ([small, middle, large], root) = scaled(v);
    if middle.size() == 0.0 {
        return large.sqrt() * c64::of(0.5 * root);
    }
    rg_middle(small, large, middle) * c64::of(root)
}

/// The integral of the first or second kind from 0 to `phi`, with `complete` its value at
/// `pi / 2`, and `rest` the value from 0 to an angle of at most `pi / 2`.
fn periodic(phi: f64, complete: impl Fn() -> f64, rest: impl Fn(f64, f64) -> f64) -> f64 {
    let turns = (phi / PI).round_ties_even();
    let r = phi - turns * PI;
    let (s, c) = r.sin_cos();
    let value = rest(s, c);
    if turns == 0.0 {
        value
    } else {
        2.0 * turns * complete() + value
    }
}

/// The incomplete elliptic integral of the first kind, the integral of
/// `1 / sqrt(1 - m sin^2 t)` from 0 to `phi`.
pub fn ellipkinc(phi: f64, m: f64) -> f64 {
    // Beyond m = 1 it is real for small phi, but SciPy has no value there.
    if phi.is_nan() || m.is_nan() || m > 1.0 {
        return f64::NAN;
    }
    if m == f64::NEG_INFINITY {
        return if phi.is_finite() { 0.0 } else { f64::NAN };
    }
    if phi.is_infinite() {
        return phi;
    }
    if m == 0.0 || phi == 0.0 {
        return phi;
    }
    if m == 1.0 {
        // SciPy has +inf for a negative angle too.
        if phi.abs() >= FRAC_PI_2 {
            return f64::INFINITY;
        }
        return phi.tan().asinh();
    }
    periodic(
        phi,
        || ellipk(m),
        |s, c| {
            // 1 - m s^2, without cancellation for m near 1.
            let q = if m > 0.0 && m < 1.0 {
                c * c + (1.0 - m) * s * s
            } else {
                1.0 - m * s * s
            };
            s * rf(c * c, q, 1.0)
        },
    )
}

/// The incomplete elliptic integral of the second kind, the integral of
/// `sqrt(1 - m sin^2 t)` from 0 to `phi`.
pub fn ellipeinc(phi: f64, m: f64) -> f64 {
    // As `ellipkinc`.
    if phi.is_nan() || m.is_nan() || m > 1.0 {
        return f64::NAN;
    }
    if phi.is_infinite() {
        return phi;
    }
    if m == f64::NEG_INFINITY {
        // SciPy has +inf for a negative angle too.
        return f64::INFINITY;
    }
    if m == 0.0 || phi == 0.0 {
        return phi;
    }
    periodic(
        phi,
        || ellipe(m),
        |s, c| {
            let (cc, ss) = (c * c, s * s);
            if m == 1.0 {
                s
            } else if m < 0.0 {
                let q = 1.0 - m * ss;
                s * rf(cc, q, 1.0) - m * s * ss * rd(cc, q, 1.0) / 3.0
            } else {
                // DLMF 19.25.10, a sum of positive terms.
                let p = 1.0 - m;
                let q = cc + p * ss;
                p * s * rf(cc, q, 1.0)
                    + m * p * s * ss * rd(cc, 1.0, q) / 3.0
                    + m * s * c / q.sqrt()
            }
        },
    )
}

/// The functions of Jacobi, `sn(u, m)`, `cn(u, m)`, `dn(u, m)` and the amplitude `phi`, for
/// `0 <= m <= 1`.
pub fn ellipj(u: f64, m: f64) -> (f64, f64, f64, f64) {
    let nan = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    if !(0.0..=1.0).contains(&m) {
        return nan;
    }
    if m < 1e-9 {
        let (t, b) = u.sin_cos();
        let a = 0.25 * m * (u - t * b);
        return (t - a * b, b + a * t, 1.0 - 0.5 * m * t * t, u - a);
    }
    if m >= 0.999_999_999_9 {
        let a = 0.25 * (1.0 - m);
        let b = u.cosh();
        let t = u.tanh();
        let inverse = 1.0 / b;
        let product = b * u.sinh();
        let sn = t + a * (product - u) / (b * b);
        let ph = 2.0 * u.exp().atan() - FRAC_PI_2 + a * (product - u) / b;
        let a = a * t * inverse;
        return (
            sn,
            inverse - a * (product - u),
            inverse + a * (product + u),
            ph,
        );
    }
    // The arithmetic-geometric mean, DLMF 22.20(ii).
    let (mut a, mut c) = ([1.0; 9], [0.0; 9]);
    let mut b = (1.0 - m).sqrt();
    c[0] = m.sqrt();
    let mut power = 1.0;
    let mut i = 0;
    while (c[i] / a[i]).abs() > f64::EPSILON / 2.0 && i < 8 {
        let last = a[i];
        i += 1;
        c[i] = (last - b) / 2.0;
        a[i] = (last + b) / 2.0;
        b = (last * b).sqrt();
        power *= 2.0;
    }
    let mut phi = power * a[i] * u;
    let mut before = phi;
    while i > 0 {
        let t = c[i] * phi.sin() / a[i];
        before = phi;
        phi = (t.asin() + phi) / 2.0;
        i -= 1;
    }
    let (sn, cn) = phi.sin_cos();
    let factor = (phi - before).cos();
    let dn = if factor.abs() < 0.1 {
        (1.0 - m * sn * sn).sqrt()
    } else {
        cn / factor
    };
    (sn, cn, dn, phi)
}
