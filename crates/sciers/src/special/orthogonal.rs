//! Orthogonal polynomials of integer degree, by their recurrences, and the points and weights of
//! Gauss's quadrature on them.

use std::f64::consts::PI;

use faer::c64;
use numers::{Array, Error, Result};

use super::gamma::{beta, betaln, binom, gamma};
use super::hypergeometric::{chyp1f1, chyp2f1, hyp1f1, hyp2f1};

/// `p(n)` for `p(k + 1) = (a(k) + b(k) x) p(k) - c(k) p(k - 1)`, from `p(0)` and `p(1)`. NaN unless
/// `n` is an integer that is not negative.
/// The highest degree that the recurrences run to; SciPy gives NaN far below.
const LONGEST: f64 = 1e7;

fn recur(n: f64, start: [f64; 2], step: impl Fn(f64) -> [f64; 2]) -> f64 {
    if n.is_nan()
        || !(0.0..=LONGEST).contains(&n)
        || fraction(n)
        || start.iter().any(|x| x.is_nan())
    {
        return f64::NAN;
    }
    let [mut before, mut now] = start;
    if n == 0.0 {
        return before;
    }
    let mut k = 1.0;
    while k < n {
        let [a, c] = step(k);
        if now.is_infinite() {
            before = 0.0; // lower order
        }
        (before, now) = (now, a * now - c * before);
        k += 1.0;
    }
    now
}

/// Whether a degree has a fraction, where the functions are not polynomials and are those of
/// the hypergeometric functions, DLMF 14.3.1, 15.9 and 13.6.19.
fn fraction(n: f64) -> bool {
    // Without `floor`, which is a call for the oldest processors.
    n.abs() < 1e16 && n as i64 as f64 != n
}

/// The polynomial of Legendre.
pub fn eval_legendre(n: f64, x: f64) -> f64 {
    if fraction(n) {
        let series = |n: f64| hyp2f1(-n, n + 1.0, 1.0, 0.5 * (1.0 - x));
        // Symmetric in the degree about -1/2.
        let n = if n < -0.5 { -n - 1.0 } else { n };
        // The terms of the series of a high degree cancel. Between -1 and 1 the recurrence on the
        // degree is stable, from the two lowest.
        if x.abs() > 1.0 || !(2.0..=LONGEST).contains(&n) {
            return series(n);
        }
        let mut k = n.fract() + 1.0;
        let (mut before, mut now) = (series(n.fract()), series(k));
        while k < n - 0.5 {
            (before, now) = (now, ((2.0 * k + 1.0) * x * now - k * before) / (k + 1.0));
            k += 1.0;
        }
        return now;
    }
    // Symmetric in the degree about -1/2.
    let n = if n < 0.0 { -n - 1.0 } else { n };
    if x.abs() <= 2.0 && (2.0..=LONGEST).contains(&n) && n == n.floor() {
        // By differences, which lose less near the ends.
        let t = x.abs();
        let (mut d, mut p) = (t - 1.0, t);
        let mut k = 1.0;
        while k < n {
            d = ((2.0 * k + 1.0) * (t - 1.0) * p + k * d) / (k + 1.0);
            p += d;
            k += 1.0;
        }
        return if x < 0.0 && n % 2.0 == 1.0 { -p } else { p };
    }
    recur(n, [1.0, x], |k| {
        [(2.0 * k + 1.0) / (k + 1.0) * x, k / (k + 1.0)]
    })
}

/// The polynomial of Chebyshev of the first kind.
pub fn eval_chebyt(n: f64, x: f64) -> f64 {
    if fraction(n) {
        // The terms of the series cancel where there are closed forms.
        if x.abs() <= 1.0 {
            return (n * x.acos()).cos();
        }
        if x > 1.0 {
            return (n * x.acosh()).cosh();
        }
        return hyp2f1(-n, n, 0.5, 0.5 * (1.0 - x));
    }
    recur(n.abs(), [1.0, x], |_| [2.0 * x, 1.0])
}

/// The polynomial of Chebyshev of the second kind.
pub fn eval_chebyu(n: f64, x: f64) -> f64 {
    if fraction(n) {
        if x.abs() < 1.0 {
            let angle = x.acos();
            return ((n + 1.0) * angle).sin() / angle.sin();
        }
        if x > 1.0 {
            let angle = x.acosh();
            return ((n + 1.0) * angle).sinh() / angle.sinh();
        }
        return (n + 1.0) * hyp2f1(-n, n + 2.0, 1.5, 0.5 * (1.0 - x));
    }
    if n == -1.0 {
        return 0.0;
    }
    if n < -1.0 {
        return -eval_chebyu(-n - 2.0, x);
    }
    recur(n, [1.0, 2.0 * x], |_| [2.0 * x, 1.0])
}

/// The polynomial of Chebyshev of the first kind on `[-2, 2]`.
pub fn eval_chebyc(n: f64, x: f64) -> f64 {
    2.0 * eval_chebyt(n, 0.5 * x)
}

/// The polynomial of Chebyshev of the second kind on `[-2, 2]`.
pub fn eval_chebys(n: f64, x: f64) -> f64 {
    eval_chebyu(n, 0.5 * x)
}

/// [`eval_legendre`] on `[0, 1]`.
pub fn eval_sh_legendre(n: f64, x: f64) -> f64 {
    eval_legendre(n, 2.0 * x - 1.0)
}

/// [`eval_chebyt`] on `[0, 1]`.
pub fn eval_sh_chebyt(n: f64, x: f64) -> f64 {
    eval_chebyt(n, 2.0 * x - 1.0)
}

/// [`eval_chebyu`] on `[0, 1]`.
pub fn eval_sh_chebyu(n: f64, x: f64) -> f64 {
    eval_chebyu(n, 2.0 * x - 1.0)
}

/// The polynomial of Hermite with the weight `exp(-x^2)`.
pub fn eval_hermite(n: f64, x: f64) -> f64 {
    recur(n, [1.0, 2.0 * x], |k| [2.0 * x, 2.0 * k])
}

/// The polynomial of Hermite with the weight `exp(-x^2 / 2)`.
pub fn eval_hermitenorm(n: f64, x: f64) -> f64 {
    recur(n, [1.0, x], |k| [x, k])
}

/// The generalized polynomial of Laguerre.
pub fn eval_genlaguerre(n: f64, alpha: f64, x: f64) -> f64 {
    if alpha <= -1.0 {
        return f64::NAN;
    }
    if fraction(n) {
        return binom(n + alpha, n) * hyp1f1(-n, alpha + 1.0, x);
    }
    if n < 0.0 && n == n.floor() && !x.is_nan() {
        return 0.0;
    }
    recur(n, [1.0, alpha + 1.0 - x], |k| {
        [
            (2.0 * k + alpha + 1.0 - x) / (k + 1.0),
            (k + alpha) / (k + 1.0),
        ]
    })
}

/// The polynomial of Laguerre.
pub fn eval_laguerre(n: f64, x: f64) -> f64 {
    eval_genlaguerre(n, 0.0, x)
}

/// The polynomial of Gegenbauer.
pub fn eval_gegenbauer(n: f64, alpha: f64, x: f64) -> f64 {
    if fraction(n) {
        let f = hyp2f1(-n, n + 2.0 * alpha, alpha + 0.5, 0.5 * (1.0 - x));
        return gegenbauer_at_one(n, alpha) * f;
    }
    if (alpha == 0.0 && n >= 1.0 || n < 0.0) && n == n.floor() && !x.is_nan() {
        return 0.0;
    }
    if n == 0.0 && !alpha.is_nan() && !x.is_nan() {
        return 1.0;
    }
    recur(n, [1.0, 2.0 * alpha * x], |k| {
        [
            2.0 * (k + alpha) / (k + 1.0) * x,
            (k + 2.0 * alpha - 1.0) / (k + 1.0),
        ]
    })
}

/// The binomial coefficient of any `n` and an integer `k >= 0`, as a polynomial in `n`.
fn choose(n: f64, k: f64) -> f64 {
    (0..k as i32).fold(1.0, |c, i| c * (n - f64::from(i)) / f64::from(i + 1))
}

/// The polynomial of Jacobi.
pub fn eval_jacobi(n: f64, a: f64, b: f64, x: f64) -> f64 {
    if n.is_nan() || a.is_nan() || b.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if fraction(n) {
        let f = hyp2f1(-n, n + a + b + 1.0, a + 1.0, 0.5 * (1.0 - x));
        return binom(n + a, n) * f;
    }
    if n > LONGEST {
        return f64::NAN;
    }
    if n < 0.0 {
        return 0.0;
    }
    if n == 0.0 {
        return 1.0;
    }
    if n == 1.0 {
        return 0.5 * (2.0 * (a + 1.0) + (a + b + 2.0) * (x - 1.0));
    }
    if a < 0.0 && a == a.floor() || a + b < 0.0 && a + b == (a + b).floor() {
        // Where the recurrence can divide by 0, the explicit sum.
        let (u, v) = (0.5 * (x - 1.0), 0.5 * (x + 1.0));
        let term = |s: i32| {
            let s = f64::from(s);
            choose(n + a, n - s) * choose(n + b, s) * u.powf(s) * v.powf(n - s)
        };
        return (0..=n as i32).map(term).sum();
    }
    // By differences of the polynomials over their value at 1.
    let mut d = (a + b + 2.0) * (x - 1.0) / (2.0 * (a + 1.0));
    let mut p = d + 1.0;
    let mut k = 1.0;
    while k < n {
        let t = 2.0 * k + a + b;
        d = ((t * (t + 1.0) * (t + 2.0)) * (x - 1.0) * p + 2.0 * k * (k + b) * (t + 2.0) * d)
            / (2.0 * (k + a + 1.0) * (k + a + b + 1.0) * t);
        p += d;
        k += 1.0;
    }
    binom(n + a, n) * p
}

/// The polynomial of Jacobi on `[0, 1]`, with 1 as its first coefficient.
pub fn eval_sh_jacobi(n: f64, p: f64, q: f64, x: f64) -> f64 {
    eval_jacobi(n, p - q, q - 1.0, 2.0 * x - 1.0) / binom(2.0 * n + p - 1.0, n)
}

/// `gamma(n + 2 alpha) / (gamma(2 alpha) gamma(n + 1))`.
fn gegenbauer_at_one(n: f64, alpha: f64) -> f64 {
    binom(n + 2.0 * alpha - 1.0, n)
}

/// The polynomials of complex numbers, by the hypergeometric functions.
pub fn ceval_jacobi(n: f64, a: f64, b: f64, x: c64) -> c64 {
    let f = chyp2f1(-n, n + a + b + 1.0, a + 1.0, (c64::new(1.0, 0.0) - x) * 0.5);
    f * binom(n + a, n)
}

/// [`eval_legendre`] of a complex number.
pub fn ceval_legendre(n: f64, x: c64) -> c64 {
    chyp2f1(-n, n + 1.0, 1.0, (c64::new(1.0, 0.0) - x) * 0.5)
}

/// [`eval_chebyt`] of a complex number.
pub fn ceval_chebyt(n: f64, x: c64) -> c64 {
    chyp2f1(-n, n, 0.5, (c64::new(1.0, 0.0) - x) * 0.5)
}

/// [`eval_chebyu`] of a complex number.
pub fn ceval_chebyu(n: f64, x: c64) -> c64 {
    chyp2f1(-n, n + 2.0, 1.5, (c64::new(1.0, 0.0) - x) * 0.5) * (n + 1.0)
}

/// [`eval_gegenbauer`] of a complex number.
pub fn ceval_gegenbauer(n: f64, alpha: f64, x: c64) -> c64 {
    let w = (c64::new(1.0, 0.0) - x) * 0.5;
    chyp2f1(-n, n + 2.0 * alpha, alpha + 0.5, w) * gegenbauer_at_one(n, alpha)
}

/// [`eval_genlaguerre`] of a complex number.
pub fn ceval_genlaguerre(n: f64, alpha: f64, x: c64) -> c64 {
    if alpha <= -1.0 {
        return c64::new(f64::NAN, f64::NAN);
    }
    chyp1f1(-n, alpha + 1.0, x) * binom(n + alpha, n)
}

/// A family of orthogonal polynomials, for [`gauss_points`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    /// On `[-1, 1]` with the weight 1.
    Legendre,
    /// On `[-1, 1]` with the weight `1 / sqrt(1 - x^2)`.
    ChebyshevT,
    /// On `[-1, 1]` with the weight `sqrt(1 - x^2)`.
    ChebyshevU,
    /// On `[-1, 1]` with the weight `(1 - x)^a (1 + x)^b`.
    Jacobi(f64, f64),
    /// On `[0, inf)` with the weight `x^a exp(-x)`.
    Laguerre(f64),
    /// On all numbers with the weight `exp(-x^2)`.
    Hermite,
    /// On all numbers with the weight `exp(-x^2 / 2)`.
    HermiteNorm,
}

/// The `n` points, in ascending order, and the weights of Gauss's quadrature for the weight
/// function of a family, and the integral of that.
///
/// The points are eigenvalues (Golub and Welsch), made exact by a step of Newton's method.
pub fn gauss_points(family: Family, n: usize) -> Result<(Array, Array, f64)> {
    if n == 0 {
        return Err(Error::Value("n must be a positive integer.".into()));
    }
    let m = n as f64;
    let both = |points: Vec<f64>, weights: Vec<f64>, total: f64| {
        Ok((
            Array::from_vec(points, &[n])?,
            Array::from_vec(weights, &[n])?,
            total,
        ))
    };
    // Diagonal and squared off-diagonal elements of the Jacobi matrix, and the integral.
    let (diagonal, squares, total): (Vec<f64>, Vec<f64>, f64) = match family {
        Family::ChebyshevT => {
            let points =
                (0..n).map(|k| super::gamma::sin_pi((2.0 * k as f64 + 1.0 - m) / (2.0 * m)));
            return both(points.collect(), vec![PI / m; n], PI);
        }
        Family::ChebyshevU => {
            let t = |k: usize| (m - k as f64) / (m + 1.0);
            let points = (0..n).map(|k| super::gamma::cos_pi(t(k)));
            let weights = (0..n).map(|k| PI / (m + 1.0) * super::gamma::sin_pi(t(k)).powi(2));
            return both(points.collect(), weights.collect(), 0.5 * PI);
        }
        Family::Legendre => {
            let s = (1..n).map(|k| {
                let k = (k * k) as f64;
                k / (4.0 * k - 1.0)
            });
            (vec![0.0; n], s.collect(), 2.0)
        }
        Family::Jacobi(a, b) => {
            if !(a > -1.0 && b > -1.0) {
                return Err(Error::Value(
                    "alpha and beta must be greater than -1.".into(),
                ));
            }
            let d = |k: usize| {
                let t = 2.0 * k as f64 + a + b;
                match k {
                    0 => (b - a) / (2.0 + a + b),
                    _ => (b * b - a * a) / (t * (t + 2.0)),
                }
            };
            let s = |k: usize| {
                let k = k as f64;
                let t = 2.0 * k + a + b;
                if k == 1.0 {
                    4.0 * (1.0 + a) * (1.0 + b) / (t * t * (t + 1.0))
                } else {
                    4.0 * k * (k + a) * (k + b) * (k + a + b) / (t * t * (t + 1.0) * (t - 1.0))
                }
            };
            let total = if a + b < 500.0 {
                2f64.powf(a + b + 1.0) * beta(a + 1.0, b + 1.0)
            } else {
                ((a + b + 1.0) * std::f64::consts::LN_2 + betaln(a + 1.0, b + 1.0)).exp()
            };
            ((0..n).map(d).collect(), (1..n).map(s).collect(), total)
        }
        Family::Laguerre(a) => {
            if a.is_nan() || a <= -1.0 {
                return Err(Error::Value("alpha must be greater than -1.".into()));
            }
            let d = (0..n).map(|k| 2.0 * k as f64 + a + 1.0);
            let s = (1..n).map(|k| k as f64 * (k as f64 + a));
            (d.collect(), s.collect(), gamma(a + 1.0))
        }
        Family::Hermite => (
            vec![0.0; n],
            (1..n).map(|k| k as f64 / 2.0).collect(),
            PI.sqrt(),
        ),
        Family::HermiteNorm => (
            vec![0.0; n],
            (1..n).map(|k| k as f64).collect(),
            (2.0 * PI).sqrt(),
        ),
    };
    let off: Vec<f64> = squares.iter().map(|s| s.sqrt()).collect();
    let eigenvalues = |diagonal: Vec<f64>, off: Vec<f64>| {
        let (n, all) = (diagonal.len(), crate::linalg::Subset::All);
        let (d, e) = (
            Array::from_vec(diagonal, &[n])?,
            Array::from_vec(off, &[n - 1])?,
        );
        let w = crate::linalg::eigh_tridiagonal(&d, &e, false, all)?.w;
        Ok::<_, Error>(w.to_vec::<f64>().expect("computed in f64"))
    };
    // Of points that are symmetric about 0 the positive ones are enough: the roots of the
    // eigenvalues of the matrix of the odd rows of the square of the Jacobi matrix.
    let symmetric = diagonal.iter().all(|&d| d == 0.0);
    let half = if symmetric { n / 2 } else { 0 };
    let mut right = if symmetric {
        let next = |i: usize| squares.get(i).copied().unwrap_or(0.0);
        let d = (0..half).map(|i| squares[2 * i] + next(2 * i + 1));
        let e = (1..half).map(|i| off[2 * i - 1] * off[2 * i]);
        // The one in the middle, if there is one, is 0.
        let mut points = vec![0.0; n % 2];
        if half > 0 {
            let squares = eigenvalues(d.collect(), e.collect())?;
            points.extend(squares.into_iter().map(|x| x.max(0.0).sqrt()));
        }
        points
    } else {
        eigenvalues(diagonal.clone(), off.clone())?
    };
    let mut logs = Vec::new();
    for _ in 0..2 {
        let found = scan(&right, &diagonal, &off);
        for (x, (step, _)) in right.iter_mut().zip(&found) {
            if step.is_finite() {
                *x -= step;
            }
        }
        logs = found;
    }
    let mirrored = right.iter().rev().take(half).map(|x| -x);
    let points: Vec<f64> = mirrored.chain(right.iter().copied()).collect();
    let mirrored = logs.iter().rev().take(half);
    let mut weights: Vec<f64> = mirrored.chain(&logs).map(|s| (-s.1).exp()).collect();
    let sum: f64 = weights.iter().sum();
    for w in &mut weights {
        *w *= total / sum;
    }
    both(points, weights, total)
}

/// So many points at once, for the vector instructions.
const LANES: usize = 8;

/// [`scan`] of up to [`LANES`] points; a row is a diagonal element, the one before it and the
/// reciprocal of the one after.
#[inline(always)]
fn scan_block(points: &[f64], rows: &[(f64, f64, f64)], out: &mut Vec<(f64, f64)>) {
    let mut x = [0.0; LANES];
    x[..points.len()].copy_from_slice(points);
    let zero = [0.0; LANES];
    let (mut p0, mut p1, mut d0, mut d1) = (zero, [1.0; LANES], zero, zero);
    let (mut sum, mut slope, mut scale) = (zero, zero, zero);
    for rows in rows.chunks(4) {
        for &(d, before, over) in rows {
            for i in 0..LANES {
                let t = x[i] - d;
                sum[i] += p1[i] * p1[i];
                slope[i] += p1[i] * d1[i];
                let p = (t * p1[i] - before * p0[i]) * over;
                let q = (p1[i] + t * d1[i] - before * d0[i]) * over;
                (p0[i], p1[i], d0[i], d1[i]) = (p1[i], p, d1[i], q);
            }
        }
        // They grow, by less than 1e40 in these rows.
        if p1.iter().any(|p| p.abs() > 1e100) {
            for i in 0..LANES {
                if p1[i].abs() <= 1e100 {
                    continue;
                }
                for v in [&mut p0, &mut p1, &mut d0, &mut d1] {
                    v[i] *= 1e-100;
                }
                sum[i] *= 1e-200;
                slope[i] *= 1e-200;
                scale[i] += 200.0;
            }
        }
    }
    for i in 0..points.len() {
        let step = p1[i] / d1[i];
        // To first order, what the sum is at the zero.
        let change = -2.0 * step * slope[i] / sum[i];
        let change = if change.abs() < 0.5 { change } else { 0.0 };
        let ln = sum[i].ln() + scale[i] * std::f64::consts::LN_10 + change.ln_1p();
        out.push((step, ln));
    }
}

/// For every `x`, the step of Newton's method to a zero of the last of the orthonormal polynomials
/// of a Jacobi matrix, `p(n) / p(n)'`, and the logarithm of the sum of the squares of those before
/// it at that zero, the reciprocal of a weight. The first polynomial is 1.
fn scan(points: &[f64], diagonal: &[f64], off: &[f64]) -> Vec<(f64, f64)> {
    let ones = off.iter().map(|b| 1.0 / b).chain([1.0]);
    let before = [0.0].into_iter().chain(off.iter().copied());
    let rows: Vec<(f64, f64, f64)> = (diagonal.iter().zip(before).zip(ones))
        .map(|((&d, b), o)| (d, b, o))
        .collect();
    crate::par::simd(
        #[inline(always)]
        || {
            let mut out = Vec::with_capacity(points.len());
            for points in points.chunks(LANES) {
                scan_block(points, &rows, &mut out);
            }
            out
        },
    )
}

/// `n!` as a float for real `n`, and 0 for `n < 0`, as `scipy.special.factorial`.
pub fn factorial(n: f64) -> f64 {
    if n < 0.0 { 0.0 } else { gamma(n + 1.0) }
}
