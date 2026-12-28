//! Legendre functions and polynomials, DLMF chapter 14. The recurrences of the associated and
//! spherical ones, their normalization and their values at `+-1` follow `xsf/legendre.h` of
//! SciPy; the functions of the second kind are written from DLMF.

// A negated comparison is how NaN takes the branch.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::f64::consts::PI;
use std::ops::{Add, Mul, Sub};

use faer::c64;
use numers::{Array, Complex, Result};

use super::hypergeometric::hyp2f1;
use crate::field::load;

/// A value with its first two derivatives.
#[derive(Clone, Copy, Debug)]
pub struct Jet<T>(pub T, pub T, pub T);

/// `f64` or `c64`.
pub trait Number:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + PartialEq
{
    /// The real number `x`.
    fn real(x: f64) -> Self;
    /// The principal square root.
    fn root(self) -> Self;
    /// The real part.
    fn re_part(self) -> f64;
    /// The imaginary part.
    fn im_part(self) -> f64;
}

impl Number for f64 {
    fn real(x: f64) -> Self {
        x
    }
    fn root(self) -> Self {
        self.sqrt()
    }
    fn re_part(self) -> f64 {
        self
    }
    fn im_part(self) -> f64 {
        0.0
    }
}

impl Number for c64 {
    fn real(x: f64) -> Self {
        c64::new(x, 0.0)
    }
    fn root(self) -> Self {
        c64::sqrt(self)
    }
    fn re_part(self) -> f64 {
        self.re
    }
    fn im_part(self) -> f64 {
        self.im
    }
}

/// A function of `z` on its way: its value alone, or with its derivatives.
trait Part<T: Number>: Copy {
    /// What it keeps of a value and two derivatives.
    fn new(value: T, first: T, second: T) -> Self;
    fn times(self, x: f64) -> Self;
    fn mul(self, o: Self) -> Self;
    fn add(self, o: Self) -> Self;
    fn constant(x: f64) -> Self {
        Self::new(T::real(x), T::real(0.0), T::real(0.0))
    }
}

impl<T: Number> Part<T> for T {
    fn new(value: T, _: T, _: T) -> Self {
        value
    }
    fn times(self, x: f64) -> Self {
        self * T::real(x)
    }
    fn mul(self, o: Self) -> Self {
        self * o
    }
    fn add(self, o: Self) -> Self {
        self + o
    }
}

impl<T: Number> Part<T> for Jet<T> {
    fn new(value: T, first: T, second: T) -> Self {
        Jet(value, first, second)
    }

    fn times(self, x: f64) -> Self {
        let x = T::real(x);
        Jet(self.0 * x, self.1 * x, self.2 * x)
    }

    fn mul(self, o: Self) -> Self {
        let two = T::real(2.0);
        Jet(
            self.0 * o.0,
            self.1 * o.0 + self.0 * o.1,
            self.2 * o.0 + two * self.1 * o.1 + self.0 * o.2,
        )
    }

    fn add(self, o: Self) -> Self {
        Jet(self.0 + o.0, self.1 + o.1, self.2 + o.2)
    }
}

/// The most steps of a recurrence in the degree or the order.
const STEPS: u64 = 10_000_000;

/// `scipy.special.legendre_p`: `P_n(z)` with its derivatives.
pub fn legendre_p<T: Number>(n: i64, z: T) -> Jet<T> {
    legendre(n, z)
}

/// `P_n(x)` without the derivatives.
pub fn legendre_p_value(n: i64, x: f64) -> f64 {
    legendre(n, x)
}

fn legendre<T: Number, P: Part<T>>(n: i64, z: T) -> P {
    // Symmetric in the degree about -1/2.
    let n = if n < 0 { -(n + 1) } else { n } as u64;
    let x = P::new(z, T::real(1.0), T::real(0.0));
    if n > STEPS {
        return P::constant(f64::NAN);
    }
    let (mut before, mut now) = (P::constant(1.0), x);
    if n == 0 {
        return before;
    }
    for k in 2..=n {
        let k = k as f64;
        let next = x
            .mul(now)
            .times((2.0 * k - 1.0) / k)
            .add(before.times(-(k - 1.0) / k));
        (before, now) = (now, next);
    }
    now
}

/// The degree up from `P_m^m`: `P_n^m` from `corner`, its value at `n = |m|`.
fn up_degrees<T: Number, P: Part<T>>(n: u64, m: i64, x: P, corner: P, norm: bool) -> P {
    let am = m.unsigned_abs();
    if n == am {
        return corner;
    }
    let (mf, af) = (m as f64, am as f64);
    let first = if norm {
        (2.0 * af + 3.0).sqrt()
    } else {
        (2.0 * af + 1.0) / (af + 1.0 - mf)
    };
    let (mut before, mut now) = (corner, x.mul(corner).times(first));
    for k in am + 2..=n {
        let k = k as f64;
        let (c0, c1) = if norm {
            let below = (2.0 * k - 3.0) * (k * k - mf * mf);
            (
                -((2.0 * k + 1.0) * ((k - 1.0) * (k - 1.0) - mf * mf) / below).sqrt(),
                ((2.0 * k + 1.0) * (4.0 * (k - 1.0) * (k - 1.0) - 1.0) / below).sqrt(),
            )
        } else {
            (-(k + mf - 1.0) / (k - mf), (2.0 * k - 1.0) / (k - mf))
        };
        let next = before.times(c0).add(x.mul(now).times(c1));
        (before, now) = (now, next);
    }
    now
}

/// The values at `+-1`, where the derivatives of some orders are infinite.
fn at_ends<T: Number>(n: u64, m: i64, z: f64, branch_cut: i64, norm: bool) -> Jet<T> {
    let nf = n as f64;
    let power = |k: u64| if z < 0.0 && k % 2 == 1 { -1.0 } else { 1.0 };
    let sign = if branch_cut == 3 { -1.0 } else { 1.0 };
    let falling = |from: f64, count: u32| (0..count).map(|k| from - f64::from(k)).product::<f64>();
    let v = match m {
        0 if norm => power(n) * ((2.0 * nf + 1.0) / 2.0).sqrt(),
        0 => power(n),
        _ => 0.0,
    };
    let d = match m {
        0 => nf * (nf + 1.0) * power(n + 1) / 2.0,
        1 => power(n) * f64::INFINITY,
        2 => -sign * falling(nf + 2.0, 4) * power(n + 1) / 4.0,
        -2 => -sign * power(n + 1) / 4.0,
        -1 => -power(n) * f64::INFINITY,
        _ => 0.0,
    };
    let dd = match m {
        0 => falling(nf + 2.0, 4) / 8.0,
        1 => f64::INFINITY,
        2 => -((nf + 1.0) * nf - 3.0) * falling(nf + 2.0, 4) / 12.0,
        3 | -3 | -1 => {
            if m == 3 {
                f64::INFINITY
            } else {
                -f64::INFINITY
            }
        }
        4 => falling(nf + 4.0, 8) / 48.0,
        -2 => -0.25,
        _ => 0.0,
    };
    Jet(T::real(v), T::real(d), T::real(dd))
}

/// `scipy.special.assoc_legendre_p`: `P_n^m(z)`, or the normalized one, with its derivatives.
/// `branch_cut` 2 cuts outside `[-1, 1]`, 3 the line left of 1.
pub fn assoc_legendre_p<T: Number>(n: i64, m: i64, z: T, branch_cut: i64, norm: bool) -> Jet<T> {
    let (am, n) = match (m.unsigned_abs(), u64::try_from(n)) {
        (am, Ok(n)) if am <= n => (am, n),
        _ => return Jet::constant(0.0),
    };
    if n > STEPS {
        return Jet::constant(f64::NAN);
    }
    if z.im_part() == 0.0 && z.re_part().abs() == 1.0 {
        return at_ends(n, m, z.re_part(), branch_cut, norm);
    }
    let one = Jet::<T>::constant(1.0);
    let x = Jet(z, T::real(1.0), T::real(0.0));
    let square = one.add(x.mul(x).times(-1.0));
    let negative = m < 0;
    // `w` of this cut. Of a real number it is NaN outside its interval, and then, as in SciPy,
    // so is every function of another order than 0.
    let root = if branch_cut == 3 {
        (z - T::real(1.0)).root() * (z + T::real(1.0)).root()
    } else {
        let w = T::real(-1.0) * square.0.root();
        if negative { T::real(-1.0) * w } else { w }
    };
    if am != 0 && root.re_part().is_nan() {
        let nan = T::real(f64::NAN);
        return Jet(nan, nan, nan);
    }
    let corner = if am.is_multiple_of(2) {
        // Without square roots, so real also where those are not.
        let start = if norm { 0.5f64.sqrt() } else { 1.0 };
        let mut p = Jet::constant(start);
        let mut k = 2;
        while k <= am {
            p = square
                .mul(p)
                .times(step_factor(k, negative, branch_cut, norm));
            k += 2;
        }
        p
    } else {
        let w = root;
        // `w^2 = +-(z^2 - 1)`, so `w' = w z / (z^2 - 1)` and `w'' = -w / (z^2 - 1)^2`.
        let under = reciprocal(z * z - T::real(1.0));
        let w = Jet(w, w * z * under, T::real(-1.0) * w * under * under);
        let mut p = if norm {
            w.times(3f64.sqrt() / 2.0)
        } else if negative {
            w.times(0.5)
        } else {
            w
        };
        let mut k = 3;
        while k <= am {
            p = square
                .mul(p)
                .times(step_factor(k, negative, branch_cut, norm));
            k += 2;
        }
        p
    };
    up_degrees(n, m, x, corner, norm)
}

fn reciprocal<T: Number>(z: T) -> T {
    // `1 / z` without a `Div` bound: the conjugate over the square of the size.
    let (re, im) = (z.re_part(), z.im_part());
    if im == 0.0 {
        return T::real(1.0 / re);
    }
    let size = re * re + im * im;
    let conjugate = T::real(2.0 * re) - z;
    conjugate * T::real(1.0 / size)
}

/// `P_k^k / (1 - z^2) P_{k-2}^{k-2}`.
fn step_factor(k: u64, negative: bool, branch_cut: i64, norm: bool) -> f64 {
    let sign = if branch_cut == 3 { -1.0 } else { 1.0 };
    let k = k as f64;
    sign * if norm {
        ((2.0 * k + 1.0) * (2.0 * k - 1.0) / (4.0 * k * (k - 1.0))).sqrt()
    } else if negative {
        1.0 / (2.0 * k * (2.0 * k - 2.0))
    } else {
        (2.0 * k - 1.0) * (2.0 * k - 3.0)
    }
}

/// `scipy.special.sph_legendre_p`: the normalized `P_n^m(cos theta)` of the spherical harmonics,
/// with its derivatives in `theta`.
pub fn sph_legendre_p(n: i64, m: i64, theta: f64) -> Jet<f64> {
    spherical(n, m, theta)
}

/// `scipy.special.sph_harm_y`: the spherical harmonic `Y_n^m(theta, phi)`.
pub fn sph_harm_y(n: i64, m: i64, theta: f64, phi: f64) -> c64 {
    let p: f64 = spherical(n, m, theta);
    let (s, c) = (m as f64 * phi).sin_cos();
    c64::new(p * c, p * s)
}

fn spherical<P: Part<f64>>(n: i64, m: i64, theta: f64) -> P {
    let am = m.unsigned_abs();
    let n = match u64::try_from(n) {
        Ok(n) if am <= n => n,
        _ => return P::constant(0.0),
    };
    if n > STEPS {
        return P::constant(f64::NAN);
    }
    let (s, c) = theta.sin_cos();
    let cos = P::new(c, -s, -c);
    let sin = P::new(s, c, -s);
    let square = sin.mul(sin);
    let mut corner = if am.is_multiple_of(2) {
        P::constant(0.5 / PI.sqrt())
    } else {
        let side = if s < 0.0 { -1.0 } else { 1.0 };
        let turn = if m < 0 { -1.0 } else { 1.0 };
        sin.times(-side * turn * (3.0 / (8.0 * PI)).sqrt())
    };
    let mut k = if am.is_multiple_of(2) { 2 } else { 3 };
    while k <= am {
        let kf = k as f64;
        let factor = ((2.0 * kf + 1.0) * (2.0 * kf - 1.0) / (4.0 * kf * (kf - 1.0))).sqrt();
        corner = square.mul(corner).times(factor);
        k += 2;
    }
    up_degrees(n, m, cos, corner, true)
}

/// `scipy.special.lpmv`: the function of Ferrers `P_v^m(x)` of a whole order `m` and any degree
/// `v`, on `[-1, 1]`, and for `m = 0` beyond.
pub fn lpmv(m: f64, v: f64, x: f64) -> f64 {
    // Beyond 1 only the order 0, as SciPy.
    if m.is_nan() || v.is_nan() || !(x >= -1.0 && (x <= 1.0 || m == 0.0)) || m != m.floor() {
        return f64::NAN;
    }
    if !(m.abs() <= 1e5 && v.abs() <= 1e5) {
        return f64::NAN;
    }
    let v = if v < -0.5 { -v - 1.0 } else { v };
    if v == v.floor() {
        // SciPy has no value of an order below minus the degree.
        if -m > v {
            return f64::NAN;
        }
        return assoc_legendre_p(v as i64, m as i64, x, 2, false).0;
    }
    let am = m.abs();
    // DLMF 14.3.1, of the order `-|m|`.
    let low = |v: f64| {
        let mut front = 1.0;
        let ratio = ((1.0 - x) / (1.0 + x)).sqrt();
        for k in 1..=am as u32 {
            front *= ratio / f64::from(k);
        }
        front * hyp2f1(v + 1.0, -v, 1.0 + am, 0.5 * (1.0 - x))
    };
    // DLMF 14.9.3, to a positive order.
    let turn = |v: f64, p: f64| {
        if m <= 0.0 {
            return p;
        }
        let ratio: f64 = (0..2 * am as u32)
            .map(|k| v - am + 1.0 + f64::from(k))
            .product();
        if am % 2.0 == 1.0 {
            -ratio * p
        } else {
            ratio * p
        }
    };
    if x == -1.0 {
        // Infinite there: `ln` for the order 0, a power for the others.
        return match m == 0.0 {
            true => f64::NEG_INFINITY * (std::f64::consts::PI * v).sin().signum(),
            false => f64::INFINITY,
        };
    }
    if v <= am + 2.0 {
        return turn(v, low(v));
    }
    // Up in the degree, DLMF 14.10.3, in which direction nothing is lost on `(-1, 1)`.
    let mut k = v - (v - am).floor() + 1.0;
    let (mut before, mut now) = (turn(k - 1.0, low(k - 1.0)), turn(k, low(k)));
    while k < v - 0.5 {
        let next = ((2.0 * k + 1.0) * x * now - (k + m) * before) / (k - m + 1.0);
        (before, now) = (now, next);
        k += 1.0;
    }
    now
}

/// The functions of the second kind `Q_n^m(z)` and their derivatives, for `0..=m` and `0..=n`,
/// row by row. They are those of Ferrers where `ferrers`, else those with the cut at `[-1, 1]`.
/// Real `z` beyond 1 and complex `z` outside the unit circle take the latter in SciPy.
pub fn legendre_q(m: usize, n: usize, z: c64, ferrers: bool) -> (Vec<c64>, Vec<c64>) {
    let (rows, cols) = (m.max(1) + 1, n.max(1) + 1);
    let one = c64::new(1.0, 0.0);
    let zero = c64::new(0.0, 0.0);
    let ls = if ferrers { 1.0 } else { -1.0 };
    let mut q = vec![zero; rows * cols];
    let mut d = vec![zero; rows * cols];
    if z.im == 0.0 && z.re.abs() == 1.0 {
        q.fill(c64::new(f64::INFINITY, 0.0));
        d.fill(c64::new(f64::INFINITY, 0.0));
    } else {
        // As complex numbers are multiplied, which keeps the sign of a zero as SciPy does.
        let side = c64::new(ls, 0.0);
        let under = side * (one - z * z); // the square of the root below
        let root = under.sqrt();
        let q0 = (side * (one + z) / (one - z)).ln() * 0.5;
        // How fast the functions of the first kind outgrow those of the second.
        let w = z + (z * z - one).sqrt();
        let rate = w.norm().ln().abs();
        if z.norm() < 1.0001 || !(rate > 2e-4) {
            q[0] = q0;
            q[1] = z * q0 - one;
            q[cols] = -root.inv();
            q[cols + 1] = -root * (q0 + z / (one - z * z)) * ls;
            for i in 0..2 {
                for j in 2..cols {
                    q[i * cols + j] = (z * q[i * cols + j - 1] * (2 * j - 1) as f64
                        - q[i * cols + j - 2] * (j + i - 1) as f64)
                        / (j - i) as f64;
                }
            }
        } else {
            // Miller's algorithm: down in the degree, then scaled to the known `Q_0`.
            let start = cols + (40.0 / rate).ceil().min(200_000.0) as usize;
            for (i, value) in [(0usize, q0), (1, -root.inv())] {
                let (mut above, mut now) = (zero, one);
                let mut row = vec![zero; cols];
                for k in (0..start).rev() {
                    let kf = k as f64;
                    let next = (z * now * (2.0 * kf + 3.0) - above * (kf + 2.0 - i as f64))
                        / (kf + 1.0 + i as f64);
                    (above, now) = (now, next);
                    if k < cols {
                        row[k] = next;
                    }
                    if now.norm() > 1e250 {
                        above *= 1e-250;
                        now *= 1e-250;
                        row.iter_mut().for_each(|x| *x *= 1e-250);
                    }
                }
                let scale = value / row[0];
                for (j, r) in row.into_iter().enumerate() {
                    q[i * cols + j] = r * scale;
                }
            }
        }
        // Up in the order, DLMF 14.10.1 and 14.10.6.
        for i in 2..rows {
            for j in 0..cols {
                let (i_, j_) = (i as f64, j as f64);
                q[i * cols + j] = q[(i - 1) * cols + j] * z / root * (-2.0 * (i_ - 1.0))
                    - q[(i - 2) * cols + j] * (ls * (j_ + i_ - 1.0) * (j_ - i_ + 2.0));
            }
        }
        let inv = (one - z * z).inv();
        for i in 0..rows {
            for j in 0..cols {
                let (i_, j_) = (i as f64, j as f64);
                d[i * cols + j] = match (i, j) {
                    (0, 0) => inv,
                    (0, _) => (q[j - 1] - z * q[j]) * inv * j_,
                    _ => {
                        z * inv * q[i * cols + j] * i_
                            + q[(i - 1) * cols + j] / root * ((i_ + j_) * (j_ - i_ + 1.0))
                    }
                };
            }
        }
    }
    let cut = |v: Vec<c64>| {
        (0..=m)
            .flat_map(|i| v[i * cols..i * cols + n + 1].to_vec())
            .collect()
    };
    (cut(q), cut(d))
}

/// `scipy.special.lqmn` of every element of `z`, taken flat: the values and the derivatives, one
/// row of `(m + 1) (n + 1)` for every element, complex.
pub fn lqmn(m: usize, n: usize, z: &Array) -> Result<(Array, Array)> {
    let z = load::<c64>(z, z.shape())?;
    let (mut q, mut d) = (Vec::new(), Vec::new());
    for &z in &z {
        // As SciPy picks: beyond the unit circle the functions with the cut at `[-1, 1]`.
        let (a, b) = legendre_q(m, n, z, z.norm() <= 1.0);
        let item = |v: c64| Complex { re: v.re, im: v.im };
        q.extend(a.into_iter().map(item));
        d.extend(b.into_iter().map(item));
    }
    let shape = [z.len(), (m + 1) * (n + 1)];
    Ok((Array::from_vec(q, &shape)?, Array::from_vec(d, &shape)?))
}
