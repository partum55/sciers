//! Spheroidal wave functions, written from chapter 30 of the DLMF with the normalization of
//! Flammer, which SciPy also follows. The characteristic values are eigenvalues of the
//! recurrence of the coefficients of the Legendre functions (30.8), the radial functions are
//! series of spherical Bessel functions (30.11), and where that of the second kind converges
//! badly it is continued by Taylor series of the differential equation.

// A negated comparison is how NaN takes the branch.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use super::cbessel::{spherical_jn, spherical_yn};
use super::tridiagonal::{eigenvalue, eigenvector};

/// The matrix of the recurrence for the orders `m` and degrees of the parity of `n - m`: its
/// diagonal, the elements above and below it, and the place of `n` among the eigenvalues.
struct Recurrence {
    m: usize,
    /// `(n - m) % 2`.
    parity: usize,
    index: usize,
    diagonal: Vec<f64>,
    upper: Vec<f64>,
    lower: Vec<f64>,
}

impl Recurrence {
    /// `None` outside what SciPy takes: whole `0 <= m <= n` with `n - m <= 198`.
    fn new(prolate: bool, m: f64, n: f64, c: f64) -> Option<Self> {
        let whole = |v: f64| v == v.floor();
        if !(whole(m) && whole(n) && m >= 0.0 && m <= n && n - m <= 198.0 && m <= 1000.0)
            || !(c.abs() <= 1000.0)
        {
            return None;
        }
        let (m, degree) = (m as usize, (n - m) as usize);
        let parity = degree % 2;
        let size = degree / 2 + c.abs().ceil() as usize + 40;
        let c2 = if prolate { c * c } else { -c * c };
        let m1 = m as f64;
        let at = |j: usize| (parity + 2 * j) as f64;
        let diagonal = (0..size)
            .map(|j| {
                let l = m1 + at(j);
                let both = l * (l + 1.0);
                both + (2.0 * both - 2.0 * m1 * m1 - 1.0) * c2 / ((2.0 * l - 1.0) * (2.0 * l + 3.0))
            })
            .collect();
        let upper = (0..size - 1)
            .map(|j| {
                let r = at(j);
                (2.0 * m1 + r + 2.0) * (2.0 * m1 + r + 1.0) * c2
                    / ((2.0 * m1 + 2.0 * r + 3.0) * (2.0 * m1 + 2.0 * r + 5.0))
            })
            .collect();
        let lower = (0..size - 1)
            .map(|j| {
                let r = at(j + 1);
                r * (r - 1.0) * c2 / ((2.0 * m1 + 2.0 * r - 3.0) * (2.0 * m1 + 2.0 * r - 1.0))
            })
            .collect();
        Some(Recurrence {
            m,
            parity,
            index: degree / 2,
            diagonal,
            upper,
            lower,
        })
    }

    fn value(&self, index: usize) -> f64 {
        let guess = self.diagonal[index];
        eigenvalue(&self.diagonal, &self.upper, &self.lower, index, guess)
    }

    /// The coefficients `d_r`, `r = parity, parity + 2, ...`.
    fn coefficients(&self, value: f64) -> Vec<f64> {
        eigenvector(&self.diagonal, &self.upper, &self.lower, value)
    }
}

fn characteristic(prolate: bool, m: f64, n: f64, c: f64) -> f64 {
    match Recurrence::new(prolate, m, n, c) {
        Some(r) => r.value(r.index),
        None => f64::NAN,
    }
}

/// `scipy.special.pro_cv`: the characteristic value of the prolate functions, `n (n + 1)` at
/// `c = 0`.
pub fn pro_cv(m: f64, n: f64, c: f64) -> f64 {
    characteristic(true, m, n, c)
}

/// `scipy.special.obl_cv`: that of the oblate functions.
pub fn obl_cv(m: f64, n: f64, c: f64) -> f64 {
    characteristic(false, m, n, c)
}

/// The characteristic values of the degrees `m` to `n`, `n - m <= 199` as SciPy; none outside
/// what [`pro_cv`] takes.
pub fn spheroidal_cv_seq(prolate: bool, m: f64, n: f64, c: f64) -> Vec<f64> {
    if !(n == n.floor() && n - m <= 199.0) {
        return Vec::new();
    }
    // The matrices of the two parities, which hold one degree more than `pro_cv` takes.
    let top = n.min(m + 198.0);
    let Some(last) = Recurrence::new(prolate, m, top, c) else {
        return Vec::new();
    };
    let other = Recurrence::new(prolate, m, (top - 1.0).max(m), c);
    (0..=(n - m) as usize)
        .map(|k| match &other {
            Some(other) if k % 2 != last.parity => other.value(k / 2),
            _ => last.value(k / 2),
        })
        .collect()
}

/// `S_mn(c, x)` and its derivative, `|x| < 1`; `cv` is the characteristic value if known.
fn angular(prolate: bool, m: f64, n: f64, c: f64, cv: Option<f64>, x: f64) -> (f64, f64) {
    let nan = (f64::NAN, f64::NAN);
    let Some(r) = Recurrence::new(prolate, m, n, c) else {
        return nan;
    };
    let value = cv.unwrap_or_else(|| r.value(r.index));
    if !(x.abs() < 1.0) || !value.is_finite() {
        return nan;
    }
    let d = r.coefficients(value);
    let m = r.m as f64;
    let w = (1.0 - x) * (1.0 + x);
    // `P_l^m / (2m - 1)!!`, with no phase of Condon and Shortley, at `x` and at 0.
    let (mut before, mut now) = (0.0, w.powf(0.5 * m));
    let (mut before0, mut now0) = (0.0, 1.0);
    let (mut sum, mut slope, mut at_zero) = (0.0, 0.0, 0.0);
    let mut normal = 0.0;
    for k in 0..2 * d.len() {
        let l = m + k as f64;
        let derivative = ((l + m) * before - l * x * now) / w;
        // The value at 0 of an even function, the derivative of an odd one.
        let zero = if r.parity == 0 {
            now0
        } else {
            (l + m) * before0
        };
        if k % 2 == r.parity {
            let coefficient = d[k / 2];
            sum += coefficient * now;
            slope += coefficient * derivative;
            at_zero += coefficient * zero;
        }
        if k == 2 * r.index + r.parity {
            normal = zero;
        }
        let up = |x: f64, now: f64, before: f64| {
            ((2.0 * l + 1.0) * x * now - (l + m) * before) / (l - m + 1.0)
        };
        (before, now) = (now, up(x, now, before));
        (before0, now0) = (now0, up(0.0, now0, before0));
    }
    let mut scale = normal / at_zero;
    for k in 1..=r.m {
        scale *= (2 * k - 1) as f64;
    }
    (scale * sum, scale * slope)
}

/// The series of a radial function and its derivative, DLMF 30.11.
fn series(r: &Recurrence, d: &[f64], prolate: bool, second: bool, c: f64, x: f64) -> (f64, f64) {
    let m = r.m as f64;
    let side = if prolate { 1.0 } else { -1.0 };
    let z = c * x;
    // Next to 0, where `j_l(c x) / x^m` is taken as one.
    let small = !prolate && !second && z.abs() < 1e-4;
    let factor = if small {
        (1.0 + x * x).powf(0.5 * m)
    } else {
        (1.0 - side / (x * x)).powf(0.5 * m)
    };
    let bessel = |l: i64| {
        if second {
            spherical_yn(l, z)
        } else {
            spherical_jn(l, z)
        }
    };
    let (mut value, mut slope, mut normal) = (0.0, 0.0, 0.0);
    // `(2m + r)! / r!` divided by what it is for the first `r`.
    let mut weight = 1.0;
    let mut small_terms = 0;
    for (j, &coefficient) in d.iter().enumerate() {
        let k = r.parity + 2 * j;
        let l = r.m + k;
        let sign = if (j + r.index).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let a = coefficient * weight;
        normal += a;
        weight *= (2.0 * m + k as f64 + 1.0) * (2.0 * m + k as f64 + 2.0)
            / ((k as f64 + 1.0) * (k as f64 + 2.0));
        let (term, derivative) = if small {
            // `j_l(c x) / x^m = c^m (c x)^(l - m) (1 - (c x)^2 / (4l + 6)) / (2l + 1)!!`
            let mut head = 1.0;
            for i in 0..=l {
                let next = if i < r.m { c } else { 1.0 };
                head *= next / (2 * i + 1) as f64;
            }
            let power = (l - r.m) as i32;
            let next = 1.0 / (4 * l + 6) as f64;
            let term = head * z.powi(power) * (1.0 - z * z * next);
            let lead = if power == 0 {
                0.0
            } else {
                head * power as f64 * c * z.powi(power - 1)
            };
            let derivative = lead - head * (power + 2) as f64 * c * z.powi(power + 1) * next;
            (term, derivative + term * m * x / (1.0 + x * x))
        } else {
            let value = bessel(l as i64);
            let derivative = if l == 0 {
                -bessel(1)
            } else {
                bessel(l as i64 - 1) - (l + 1) as f64 / z * value
            };
            let shift = if r.m == 0 {
                0.0
            } else {
                m * side / (x * (x * x - side))
            };
            (value, c * derivative + shift * value)
        };
        let (term, derivative) = (sign * a * term * factor, sign * a * derivative * factor);
        if !term.is_finite() || !derivative.is_finite() {
            break;
        }
        value += term;
        slope += derivative;
        let negligible =
            term.abs() <= 1e-17 * value.abs() && derivative.abs() <= 1e-17 * slope.abs();
        small_terms = if negligible { small_terms + 1 } else { 0 };
        if small_terms > 3 && j > r.index + 3 {
            // The rest of the normalization.
            for (i, &coefficient) in d.iter().enumerate().skip(j + 1) {
                let k = (r.parity + 2 * i) as f64;
                normal += coefficient * weight;
                weight *= (2.0 * m + k + 1.0) * (2.0 * m + k + 2.0) / ((k + 1.0) * (k + 2.0));
            }
            break;
        }
    }
    (value / normal, slope / normal)
}

/// From the value and derivative at `from` to those at `to`, by Taylor series of
/// `(x^2 - s)^2 R'' + 2 x (x^2 - s) R' - ((cv - c^2 x^2) (x^2 - s) + s m^2) R = 0`.
fn continued(s: f64, m: f64, c: f64, cv: f64, from: f64, to: f64, start: (f64, f64)) -> (f64, f64) {
    let (mut x, (mut value, mut slope)) = (from, start);
    for _ in 0..20000 {
        if x == to {
            return (value, slope);
        }
        let distance = if s > 0.0 { x - 1.0 } else { x.hypot(1.0) };
        let longest = (0.5 * distance).min(1.5 / (c.abs() + cv.abs().sqrt() + m + 1.0));
        let h = (to - x).clamp(-longest, longest);
        let a = x * x - s;
        let p = [a * a, 4.0 * a * x, 4.0 * x * x + 2.0 * a, 4.0 * x, 1.0];
        let q = [2.0 * x * a, 2.0 * a + 4.0 * x * x, 6.0 * x, 2.0];
        let e = [cv - c * c * x * x, -2.0 * c * c * x, -c * c];
        let f = [a, 2.0 * x, 1.0];
        let mut r = [0.0; 5];
        for (i, e) in e.iter().enumerate() {
            for (j, f) in f.iter().enumerate() {
                r[i + j] -= e * f;
            }
        }
        r[0] -= s * m * m;
        // The terms of the Taylor series, `a_k h^k`.
        let mut terms = vec![value, slope * h];
        let (mut sum, mut derivative) = (value + slope * h, slope);
        let mut small = 0;
        for k in 0..200 {
            let mut rest = 0.0;
            let mut power = 1.0; // h^j
            for j in 0..5 {
                if j <= k + 2 {
                    let i = k + 2 - j;
                    if j > 0 {
                        rest += p[j] * power * (i * i.saturating_sub(1)) as f64 * terms[i];
                    }
                }
                if j < 4 && j <= k {
                    rest += q[j] * power * h * (k + 1 - j) as f64 * terms[k + 1 - j];
                }
                if j <= k {
                    rest += r[j] * power * h * h * terms[k - j];
                }
                power *= h;
            }
            let next = -rest / (p[0] * ((k + 2) * (k + 1)) as f64);
            terms.push(next);
            sum += next;
            derivative += (k + 2) as f64 * next / h;
            let negligible = next.abs() <= 1e-18 * (sum.abs() + (derivative * h).abs());
            small = if negligible { small + 1 } else { 0 };
            if small > 4 {
                break;
            }
        }
        (value, slope) = (sum, derivative);
        x = if h == to - x { to } else { x + h };
        if !value.is_finite() {
            return (value, slope);
        }
    }
    (f64::NAN, f64::NAN)
}

/// `R^(1)` or `R^(2)` and its derivative: `x > 1` for the prolate, `x >= 0` for the oblate.
fn radial(
    prolate: bool,
    second: bool,
    m: f64,
    n: f64,
    c: f64,
    cv: Option<f64>,
    x: f64,
) -> (f64, f64) {
    let nan = (f64::NAN, f64::NAN);
    let Some(r) = Recurrence::new(prolate, m, n, c) else {
        return nan;
    };
    let value = cv.unwrap_or_else(|| r.value(r.index));
    let inside = if prolate { x > 1.0 } else { x >= 0.0 };
    if !(c > 0.0 && inside && x <= 1e8 && value.is_finite()) {
        return nan;
    }
    let d = r.coefficients(value);
    if !second || x >= 2.0 {
        return series(&r, &d, prolate, second, c, x);
    }
    let start = series(&r, &d, prolate, second, c, 2.0);
    let side = if prolate { 1.0 } else { -1.0 };
    continued(side, r.m as f64, c, value, 2.0, x, start)
}

macro_rules! functions {
    ($prolate:literal, $ang:ident, $ang_cv:ident, $rad1:ident, $rad1_cv:ident, $rad2:ident,
     $rad2_cv:ident) => {
        /// The function of this name in `scipy.special`, with its derivative.
        pub fn $ang(m: f64, n: f64, c: f64, x: f64) -> (f64, f64) {
            angular($prolate, m, n, c, None, x)
        }
        /// The function of this name in `scipy.special`, of a known characteristic value.
        pub fn $ang_cv(m: f64, n: f64, c: f64, cv: f64, x: f64) -> (f64, f64) {
            angular($prolate, m, n, c, Some(cv), x)
        }
        /// The function of this name in `scipy.special`, with its derivative.
        pub fn $rad1(m: f64, n: f64, c: f64, x: f64) -> (f64, f64) {
            radial($prolate, false, m, n, c, None, x)
        }
        /// The function of this name in `scipy.special`, of a known characteristic value.
        pub fn $rad1_cv(m: f64, n: f64, c: f64, cv: f64, x: f64) -> (f64, f64) {
            radial($prolate, false, m, n, c, Some(cv), x)
        }
        /// The function of this name in `scipy.special`, with its derivative.
        pub fn $rad2(m: f64, n: f64, c: f64, x: f64) -> (f64, f64) {
            radial($prolate, true, m, n, c, None, x)
        }
        /// The function of this name in `scipy.special`, of a known characteristic value.
        pub fn $rad2_cv(m: f64, n: f64, c: f64, cv: f64, x: f64) -> (f64, f64) {
            radial($prolate, true, m, n, c, Some(cv), x)
        }
    };
}

functions!(
    true,
    pro_ang1,
    pro_ang1_cv,
    pro_rad1,
    pro_rad1_cv,
    pro_rad2,
    pro_rad2_cv
);
functions!(
    false,
    obl_ang1,
    obl_ang1_cv,
    obl_rad1,
    obl_rad1_cv,
    obl_rad2,
    obl_rad2_cv
);
