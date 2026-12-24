//! Functions of matrices, as `scipy/linalg/_matfuncs.py`, `_matfuncs_inv_ssq.py`,
//! `_matfuncs_sqrtm.py` and `_expm_frechet.py` compute them.
//!
//! The square root, the logarithm and the powers of a triangular matrix are those of Higham, and
//! of Al-Mohy and Higham.

use faer::reborrow::*;
use faer::{Mat, MatMut, MatRef, Par, c64};
use numers::{Array, DType, Error, Result};

use super::super::expm;
use super::super::factor::{Lu, Trans, solve_triangular};
use super::{
    Num, adjoint, array, complex_of, complex_schur, eye, mul, schur_of, square_matrix, sylvester,
    triangularize, vector, widened, with_wide,
};
use crate::field::{Field, load, owned, work_dtype};
use crate::integrate::gauss_legendre;
use crate::par;

fn single(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::C64)
}

/// A square matrix in complex numbers, whether it is real, and the dtype to work in.
fn complex_input(a: &Array) -> Result<(Mat<c64>, bool, DType)> {
    let dtype = work_dtype(&[a])?;
    let real = matches!(dtype, DType::F32 | DType::F64);
    Ok((square_matrix::<c64>(a)?, real, dtype))
}

/// `m` as an array of the precision of `dtype`; the imaginary parts are dropped if `real`.
fn output(m: &Mat<c64>, real: bool, dtype: DType) -> Result<Array> {
    if !real {
        return array(m.as_ref(), complex_of(dtype));
    }
    let re = Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)].re);
    let dtype = if single(dtype) {
        DType::F32
    } else {
        DType::F64
    };
    array(re.as_ref(), dtype)
}

/// The imaginary parts are no more than rounding errors.
fn negligible_imaginary(m: &Mat<c64>, dtype: DType) -> bool {
    let tolerance = match single(dtype) {
        true => f64::from(f32::EPSILON) * 1e3,
        false => f64::EPSILON * 1e6,
    };
    (0..m.ncols()).all(|j| m.col_as_slice(j).iter().all(|x| x.im.abs() <= tolerance))
}

fn norm1<W: Num>(a: &Mat<W>) -> f64 {
    crate::field::norm1(a)
}

fn combine<W: Num>(a: &Mat<W>, x: f64, b: &Mat<W>, y: f64) -> Mat<W> {
    let (x, y) = (W::parts(x, 0.0), W::parts(y, 0.0));
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| x * a[(i, j)] + y * b[(i, j)])
}

fn exp<W: Num>(a: Mat<W>) -> Mat<W> {
    let n = a.nrows();
    if n == 0 {
        return a;
    }
    par::with(n, |par| expm::one(a, par))
}

/// The `x` with `a x = b`.
fn divide<W: Num>(a: &Mat<W>, mut x: Mat<W>) -> Result<Mat<W>> {
    par::with(a.nrows(), |par| {
        let lu = Lu::new(a.as_ref(), par);
        if lu.zero_pivot().is_some() {
            return Err(Error::LinAlg("Matrix is singular.".into()));
        }
        lu.solve(Trans::No, x.as_mut(), par);
        Ok(x)
    })
}

/// The `x` with `u x = b` for an upper triangular `u`.
fn substitute(u: &Mat<c64>, mut x: Mat<c64>) -> Mat<c64> {
    par::with(u.nrows(), |par| {
        solve_triangular(u.as_ref(), false, false, Trans::No, x.as_mut(), par);
    });
    x
}

/// `a` to an integer power.
fn integer_power<W: Num>(a: &Mat<W>, exponent: f64) -> Result<Mat<W>> {
    let n = a.nrows();
    let mut base = match exponent < 0.0 {
        true => divide(a, eye(n))?,
        false => a.clone(),
    };
    let mut left = exponent.abs();
    let mut out = eye::<W>(n);
    while left >= 1.0 {
        if left % 2.0 == 1.0 {
            out = mul(out.as_ref(), base.as_ref());
        }
        left = (left / 2.0).floor();
        if left >= 1.0 {
            base = mul(base.as_ref(), base.as_ref());
        }
    }
    Ok(out)
}

// -- the square root -----------------------------------------------------------------------------

fn principal_root<W: Num>(x: W) -> W {
    // An imaginary part of -0.0 would take the other side of the branch cut.
    let root = c64::new(x.re(), x.im() + 0.0).sqrt();
    W::parts(root.re, root.im)
}

/// Writes the principal square root of the (quasi-)triangular `t` to `r`. `false` if a Sylvester
/// equation on the way had no unique solution.
fn root<W: Num>(t: MatRef<'_, W>, mut r: MatMut<'_, W>) -> bool {
    let n = t.nrows();
    if n == 1 {
        r[(0, 0)] = principal_root(t[(0, 0)]);
        return true;
    }
    if n == 2 && t[(1, 0)] != W::zero() {
        // A block with equal diagonal elements, for the eigenvalues theta +- i mu.
        let theta = t[(0, 0)].re();
        let mu = t[(0, 1)].re().abs().sqrt() * t[(1, 0)].re().abs().sqrt();
        let z = c64::new(theta, mu).sqrt();
        for i in 0..2 {
            for j in 0..2 {
                r[(i, j)] = match i == j {
                    true => W::parts(z.re, 0.0),
                    false => W::parts(t[(i, j)].re() / (2.0 * z.re), 0.0),
                };
            }
        }
        return true;
    }
    let k = sylvester::split(t);
    let mut ok = root(
        t.submatrix(0, 0, k, k),
        r.rb_mut().submatrix_mut(0, 0, k, k),
    );
    ok &= root(
        t.submatrix(k, k, n - k, n - k),
        r.rb_mut().submatrix_mut(k, k, n - k, n - k),
    );
    let mut x = owned(t.submatrix(0, k, k, n - k));
    ok &= !sylvester::solve(
        r.rb().submatrix(0, 0, k, k),
        r.rb().submatrix(k, k, n - k, n - k),
        x.as_mut(),
        true,
    );
    r.submatrix_mut(0, k, k, n - k).copy_from(&x);
    ok
}

fn triangular_root<W: Num>(t: &Mat<W>) -> (Mat<W>, bool) {
    let n = t.nrows();
    let mut r = Mat::<W>::zeros(n, n);
    let ok = n == 0 || root(t.as_ref(), r.as_mut());
    (r, ok)
}

fn is_upper_triangular<W: Num>(a: &Mat<W>) -> bool {
    (0..a.ncols()).all(|j| (j + 1..a.nrows()).all(|i| a[(i, j)] == W::zero()))
}

/// Whether a real matrix is in Schur form as [`schur_of`] gives it.
fn is_schur(a: &Mat<f64>) -> bool {
    let n = a.nrows();
    (0..n).all(|j| (j + 2..n).all(|i| a[(i, j)] == 0.0))
        && (0..n.saturating_sub(1)).all(|k| {
            a[(k + 1, k)] == 0.0
                || (a[(k, k)] == a[(k + 1, k + 1)]
                    && a[(k, k + 1)] * a[(k + 1, k)] < 0.0
                    && (k + 2 >= n || a[(k + 2, k + 1)] == 0.0))
        })
}

fn back<W: Num>(z: Option<&Mat<W>>, t: Mat<W>) -> Mat<W> {
    match z {
        Some(z) => mul(
            z.as_ref(),
            mul(t.as_ref(), adjoint(z.as_ref()).as_ref()).as_ref(),
        ),
        None => t,
    }
}

/// The result of [`sqrtm`].
#[derive(Clone, Debug)]
pub struct Sqrtm {
    /// `x @ x = a`.
    pub x: Array,
    /// `a` has an eigenvalue of exactly 0, and may have no square root.
    pub singular: bool,
    /// An equation on the way had no unique solution, and `x` may be inaccurate.
    pub ill_conditioned: bool,
}

/// `scipy.linalg.sqrtm`: the principal square root, by the Schur method. It is real for a real
/// matrix without negative eigenvalues.
///
/// ```
/// use sciers::{Array, linalg};
///
/// let a = Array::from_vec(vec![4.0_f64, 5.0, 0.0, 9.0], &[2, 2])?;
/// let x = linalg::sqrtm(&a)?.x.to_vec::<f64>().unwrap();
/// assert_eq!(x, [2.0, 1.0, 0.0, 3.0]);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn sqrtm(a: &Array) -> Result<Sqrtm> {
    let dtype = work_dtype(&[a])?;
    let result = |x: Array, singular: bool, ok: bool| Sqrtm {
        x,
        singular,
        ill_conditioned: !ok,
    };
    let (t, z, real, singular) = match dtype {
        DType::F32 | DType::F64 => {
            let m = square_matrix::<f64>(a)?;
            let (t, z) = match is_schur(&m) {
                true => (m, None),
                false => {
                    let p = schur_of(m)?;
                    (p.s, Some(p.z))
                }
            };
            let n = t.nrows();
            // The blocks of one element are the real eigenvalues.
            let alone =
                |i: usize| (i == 0 || t[(i, i - 1)] == 0.0) && (i + 1 >= n || t[(i + 1, i)] == 0.0);
            let singular = (0..n).any(|i| alone(i) && t[(i, i)] == 0.0);
            if !(0..n).any(|i| alone(i) && t[(i, i)] < 0.0) {
                let (r, ok) = triangular_root(&t);
                let x = back(z.as_ref(), r);
                return Ok(result(array(x.as_ref(), dtype)?, singular, ok));
            }
            let mut t = widened(&t);
            let mut zc = z.as_ref().map_or_else(|| eye(n), widened);
            triangularize(&mut t, &mut zc);
            (t, z.map(|_| zc), false, singular)
        }
        _ => {
            let m = square_matrix::<c64>(a)?;
            let (t, z) = match is_upper_triangular(&m) {
                true => (m, None),
                false => {
                    let p = schur_of(m)?;
                    (p.s, Some(p.z))
                }
            };
            let singular = (0..t.nrows()).any(|i| t[(i, i)] == c64::new(0.0, 0.0));
            (t, z, false, singular)
        }
    };
    let (r, ok) = triangular_root(&t);
    let x = back(z.as_ref(), r);
    Ok(result(output(&x, real, dtype)?, singular, ok))
}

// -- inverse scaling and squaring ----------------------------------------------------------------

/// `t` and `z` with `a = z t z^H` and `t` upper triangular; `z` is `None` if `a` is.
fn triangular_form(a: &Mat<c64>, real: bool) -> Result<(Mat<c64>, Option<Mat<c64>>)> {
    if is_upper_triangular(a) {
        return Ok((a.clone(), None));
    }
    let (t, z) = match real {
        true => complex_schur(Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].re))?,
        false => complex_schur(a.clone())?,
    };
    Ok((t, Some(z)))
}

/// The number of windings of the logarithm.
fn unwinding(z: c64) -> f64 {
    ((z.im - std::f64::consts::PI) / (2.0 * std::f64::consts::PI)).ceil()
}

/// `a^(1/2^k) - 1` without cancellation.
fn briggs(mut a: c64, k: u32) -> c64 {
    match k {
        0 => a - 1.0,
        1 => a.sqrt() - 1.0,
        _ => {
            let mut left = k;
            if a.arg() >= std::f64::consts::FRAC_PI_2 {
                a = a.sqrt();
                left -= 1;
            }
            let z0 = a - 1.0;
            a = a.sqrt();
            let mut r = a + 1.0;
            for _ in 1..left {
                a = a.sqrt();
                r *= a + 1.0;
            }
            z0 / r
        }
    }
}

/// The element above the diagonal of the power `p` of `[[l1, t12], [0, l2]]`.
fn power_above(l1: c64, l2: c64, t12: c64, p: f64) -> c64 {
    if l1 == l2 {
        t12 * p * l1.powf(p - 1.0)
    } else if (l2 - l1).norm() > (l1 + l2).norm() / 2.0 {
        t12 * (l2.powf(p) - l1.powf(p)) / (l2 - l1)
    } else {
        let z = (l2 - l1) / (l2 + l1);
        let (log1, log2) = (l1.ln(), l2.ln());
        let u = unwinding(log2 - log1);
        let b = (z.atanh() + c64::new(0.0, std::f64::consts::PI * u)) * p;
        t12 * ((log2 + log1) * (p / 2.0)).exp() * (b.sinh() * 2.0 / (l2 - l1))
    }
}

/// The element above the diagonal of the logarithm of `[[l1, t12], [0, l2]]`.
fn log_above(l1: c64, l2: c64, t12: c64) -> c64 {
    if l1 == l2 {
        t12 / l1
    } else if (l2 - l1).norm() > (l1 + l2).norm() / 2.0 {
        t12 * (l2.ln() - l1.ln()) / (l2 - l1)
    } else {
        let z = (l2 - l1) / (l2 + l1);
        let u = unwinding(l2.ln() - l1.ln());
        let angle = z.atanh() + c64::new(0.0, std::f64::consts::PI * u);
        t12 * 2.0 * angle / (l2 - l1)
    }
}

/// Whether the diagonal of `t` keeps off the branch cut.
fn principal(t: &Mat<c64>) -> bool {
    (0..t.nrows()).all(|i| t[(i, i)].re > 0.0 || t[(i, i)].im != 0.0)
}

/// `(r, s, m)` with `r` close to `t0^(1/2^s) - I`, small enough for a Padé approximant of degree
/// `m`. `theta[i]` is how small it must be for degree `i`. No element of the diagonal of `t0`
/// may be 0.
fn inverse_squaring(t0: &Mat<c64>, theta: &[f64; 8]) -> Result<(Mat<c64>, u32, usize)> {
    let n = t0.nrows();
    let failed = || Error::LinAlg("the square roots do not approach the identity".into());
    let mut diagonal: Vec<c64> = (0..n).map(|i| t0[(i, i)]).collect();
    let mut s0 = 0u32;
    while diagonal.iter().any(|x| (*x - 1.0).norm() > theta[7]) {
        for x in &mut diagonal {
            *x = x.sqrt();
        }
        s0 += 1;
        if s0 > 2000 {
            return Err(failed());
        }
    }
    let mut t = t0.clone();
    for _ in 0..s0 {
        t = triangular_root(&t).0;
    }

    // The norm of (t - I)^p, to the power of 1 / p.
    let distance = |t: &Mat<c64>, p: u32| {
        let less = combine(t, 1.0, &eye(n), -1.0);
        let mut power = less.clone();
        for _ in 1..p {
            power = mul(power.as_ref(), less.as_ref());
        }
        norm1(&power).powf(1.0 / f64::from(p))
    };
    let mut s = s0;
    let mut extra = 0;
    let a2 = distance(&t, 2).max(distance(&t, 3));
    let mut degree = (1..=2).find(|&i| a2 <= theta[i]);
    let mut d3 = distance(&t, 3);
    while degree.is_none() {
        if s > s0 {
            d3 = distance(&t, 3);
        }
        let d4 = distance(&t, 4);
        let a3 = d3.max(d4);
        if a3 <= theta[7] {
            match (3..=6).find(|&i| a3 <= theta[i]) {
                Some(i) => {
                    degree = Some(i);
                    break;
                }
                None if a3 / 2.0 <= theta[5] && extra < 2 => {
                    extra += 1;
                    t = triangular_root(&t).0;
                    s += 1;
                    continue;
                }
                None => {}
            }
        }
        let eta = a3.min(d4.max(distance(&t, 5)));
        degree = (6..=7).find(|&i| eta <= theta[i]);
        if degree.is_none() {
            t = triangular_root(&t).0;
            s += 1;
            if s > 2000 {
                return Err(failed());
            }
        }
    }

    let mut r = combine(&t, 1.0, &eye(n), -1.0);
    // The diagonal and the one above with less cancellation.
    if principal(t0) {
        for j in 0..n {
            r[(j, j)] = briggs(t0[(j, j)], s);
        }
        let p = (-f64::from(s)).exp2();
        for j in 0..n.saturating_sub(1) {
            r[(j, j + 1)] = power_above(t0[(j, j)], t0[(j + 1, j + 1)], t0[(j, j + 1)], p);
        }
    }
    Ok((r, s, degree.expect("the loop ends with one")))
}

/// The imaginary parts of -0.0 on the diagonal become 0.0, on the upper side of the branch cut.
fn upper_side(t: &mut Mat<c64>) {
    for i in 0..t.nrows() {
        t[(i, i)].im += 0.0;
    }
}

const LOG_THETA: [f64; 8] = [
    0.0, 1.59e-5, 2.31e-3, 1.94e-2, 6.21e-2, 1.28e-1, 2.06e-1, 2.88e-1,
];

fn triangular_log(t0: &Mat<c64>) -> Result<Mat<c64>> {
    let n = t0.nrows();
    let (r, s, m) = inverse_squaring(t0, &LOG_THETA)?;
    // The partial fractions of the approximant of log(1 + x), at the nodes of Gauss and Legendre.
    let (nodes, weights) = gauss_legendre(m)?;
    let mut u = Mat::<c64>::zeros(n, n);
    for (x, w) in nodes.into_iter().zip(weights) {
        let (node, weight) = (0.5 + 0.5 * x, 0.5 * w);
        let system = combine(&eye(n), 1.0, &r, node);
        let part = substitute(&system, combine(&r, weight, &r, 0.0));
        u = combine(&u, 1.0, &part, 1.0);
    }
    let scale = f64::from(s).exp2();
    u = combine(&u, scale, &u, 0.0);
    if principal(t0) {
        for i in 0..n {
            u[(i, i)] = t0[(i, i)].ln();
        }
        for i in 0..n.saturating_sub(1) {
            u[(i, i + 1)] = log_above(t0[(i, i)], t0[(i + 1, i + 1)], t0[(i, i + 1)]);
        }
    }
    Ok(u)
}

/// The result of [`logm`].
#[derive(Clone, Debug)]
pub struct Logm {
    /// `expm(x) = a`.
    pub x: Array,
    /// An eigenvalue of `a` is exactly 0; it was taken to be 1e-20.
    pub singular: bool,
    /// An eigenvalue of `a` is nearly 0.
    pub nearly_singular: bool,
    /// `norm(expm(x) - a, 1) / norm(a, 1)`.
    pub error: f64,
}

/// `scipy.linalg.logm`: the principal logarithm of a square matrix, by inverse scaling and
/// squaring. It is real for a real matrix without eigenvalues on the negative real axis.
pub fn logm(a: &Array) -> Result<Logm> {
    let (a, real, dtype) = complex_input(a)?;
    let (mut t, z) = triangular_form(&a, real)?;
    upper_side(&mut t);
    let n = t.nrows();
    let smallest = (0..n)
        .map(|i| t[(i, i)].norm())
        .fold(f64::INFINITY, f64::min);
    let singular = smallest == 0.0;
    let nearly_singular = !singular && smallest < 1e-20;
    for i in 0..n {
        if t[(i, i)] == c64::new(0.0, 0.0) {
            t[(i, i)] = c64::new(1e-20, 0.0);
        }
    }
    let mut x = back(z.as_ref(), triangular_log(&t)?);
    let real = real && negligible_imaginary(&x, dtype);
    if real {
        for j in 0..n {
            for v in x.col_as_slice_mut(j) {
                v.im = 0.0;
            }
        }
    }
    let error = norm1(&combine(&exp(x.clone()), 1.0, &a, -1.0)) / norm1(&a);
    Ok(Logm {
        x: output(&x, real, dtype)?,
        singular,
        nearly_singular,
        error,
    })
}

const POWER_THETA: [f64; 8] = [
    0.0, 1.51e-5, 2.24e-3, 1.88e-2, 6.04e-2, 1.24e-1, 2.00e-1, 2.79e-1,
];

/// The coefficients of the continued fraction of `(1 - x)^t`.
fn pade_constant(i: usize, t: f64) -> f64 {
    let j = (i / 2) as f64;
    match i {
        1 => -t,
        i if i % 2 == 0 => (-j + t) / (2.0 * (2.0 * j - 1.0)),
        _ => (-j - t) / (2.0 * (2.0 * j + 1.0)),
    }
}

/// `t0^t` for a triangular `t0` with a diagonal without 0, and `-1 < t < 1`.
fn triangular_power(t0: &Mat<c64>, t: f64) -> Result<Mat<c64>> {
    let n = t0.nrows();
    let diagonal = (0..n).all(|j| (0..n).all(|i| i == j || t0[(i, j)] == c64::new(0.0, 0.0)));
    if diagonal {
        return Ok(Mat::from_fn(n, n, |i, j| match i == j {
            true => t0[(i, i)].powf(t),
            false => c64::new(0.0, 0.0),
        }));
    }
    let (r, s, m) = inverse_squaring(t0, &POWER_THETA)?;
    let r = combine(&r, -1.0, &r, 0.0);
    let scaled = |c: f64| combine(&r, c, &r, 0.0);
    let mut y = scaled(pade_constant(2 * m, t));
    for j in (1..2 * m).rev() {
        y = substitute(&combine(&eye(n), 1.0, &y, 1.0), scaled(pade_constant(j, t)));
    }
    let mut u = combine(&eye(n), 1.0, &y, 1.0);
    if principal(t0) {
        let p = t * (-f64::from(s)).exp2();
        for j in 0..n {
            u[(j, j)] = t0[(j, j)].powf(p);
        }
        for j in 0..n.saturating_sub(1) {
            u[(j, j + 1)] = power_above(t0[(j, j)], t0[(j + 1, j + 1)], t0[(j, j + 1)], p);
        }
    }
    for _ in 0..s {
        u = mul(u.as_ref(), u.as_ref());
    }
    Ok(u)
}

/// `a^t` for `-1 < t < 1`, and whether it is real.
fn remainder_power(a: &Mat<c64>, real: bool, t: f64) -> Result<(Mat<c64>, bool)> {
    let (mut u, z) = triangular_form(a, real)?;
    upper_side(&mut u);
    let n = u.nrows();
    if (0..n).any(|i| u[(i, i)] == c64::new(0.0, 0.0)) {
        return Err(Error::LinAlg(
            "cannot find the fractional power of a singular matrix by inverse scaling".into(),
        ));
    }
    // As SciPy, the result is complex where the triangular form is.
    let real = real && (0..n).all(|i| u[(i, i)].im == 0.0 && u[(i, i)].re > 0.0);
    Ok((back(z.as_ref(), triangular_power(&u, t)?), real))
}

/// `scipy.linalg.fractional_matrix_power`: `a` to the power `t`.
pub fn fractional_matrix_power(a: &Array, t: f64) -> Result<Array> {
    let (m, real, dtype) = complex_input(a)?;
    let n = m.nrows();
    if t.fract() == 0.0 {
        return output(&integer_power(&m, t)?, real, dtype);
    }
    let values = m
        .singular_values()
        .map_err(|_| Error::LinAlg("Singular values did not converge".into()))?;
    if n > 0 && values[n - 1] != 0.0 {
        // The integer part that leaves the better conditioned remainder.
        let condition = values[0] / values[n - 1];
        let (low, high) = (t - t.floor(), t - t.ceil());
        let (whole, rest) = match low * condition.powf(1.0 - low) <= -high * condition {
            true => (t.floor(), low),
            false => (t.ceil(), high),
        };
        let attempt = remainder_power(&m, real, rest)
            .and_then(|(r, real)| Ok((mul(integer_power(&m, whole)?.as_ref(), r.as_ref()), real)));
        match attempt {
            Ok((x, real)) => return output(&x, real, dtype),
            Err(Error::LinAlg(_)) => {}
            Err(e) => return Err(e),
        }
    }
    if t < 0.0 {
        let nan = Mat::from_fn(n, n, |_, _| c64::new(f64::NAN, f64::NAN));
        return output(&nan, real, dtype);
    }
    // Schur and Parlett, for singular matrices.
    let rest = t - t.floor();
    let (r, _, real) = parlett(&m, real, dtype, |d| {
        Ok(d.iter().map(|x| x.powf(rest)).collect())
    })?;
    let x = mul(integer_power(&m, t.floor())?.as_ref(), r.as_ref());
    output(&x, real, dtype)
}

// -- Schur and Parlett ---------------------------------------------------------------------------

/// `f(a)` from the values of `f` on the diagonal of the Schur form, by Parlett's recurrence; an
/// estimate of the error; and whether the result is real.
fn parlett(
    a: &Mat<c64>,
    real: bool,
    dtype: DType,
    f: impl FnOnce(&[c64]) -> Result<Vec<c64>>,
) -> Result<(Mat<c64>, f64, bool)> {
    let n = a.nrows();
    let (mut t, z) = match real {
        true => complex_schur(Mat::from_fn(n, n, |i, j| a[(i, j)].re))?,
        false => complex_schur(a.clone())?,
    };
    upper_side(&mut t);
    let diagonal: Vec<c64> = (0..n).map(|i| t[(i, i)]).collect();
    let mut x = Mat::<c64>::zeros(n, n);
    for (i, v) in f(&diagonal)?.into_iter().enumerate() {
        x[(i, i)] = v;
    }
    let mut closest = diagonal.first().map_or(0.0, |d| d.norm());
    for p in 1..n {
        for i in 0..n - p {
            let j = i + p;
            let mut s = t[(i, j)] * (x[(j, j)] - x[(i, i)]);
            for k in i + 1..j {
                s += t[(i, k)] * x[(k, j)] - x[(i, k)] * t[(k, j)];
            }
            let gap = t[(j, j)] - t[(i, i)];
            if gap != c64::new(0.0, 0.0) {
                s /= gap;
            }
            x[(i, j)] = s;
            closest = closest.min(gap.norm());
        }
    }
    let x = back(Some(&z), x);
    let real = real && negligible_imaginary(&x, dtype);
    let tolerance = match single(dtype) {
        true => f64::from(f32::EPSILON),
        false => f64::EPSILON,
    };
    if closest == 0.0 {
        closest = tolerance;
    }
    let above = Mat::from_fn(
        n,
        n,
        |i, j| if i < j { t[(i, j)] } else { c64::new(0.0, 0.0) },
    );
    let mut error = (tolerance / closest * norm1(&above))
        .max(tolerance)
        .min(1.0);
    if (0..n).any(|j| x.col_as_slice(j).iter().any(|v| !v.is_finite())) {
        error = f64::INFINITY;
    }
    Ok((x, error, real))
}

/// `scipy.linalg.funm`: the function `f` of a square matrix, by the method of Schur and Parlett,
/// and an estimate of the error. `f` gets the eigenvalues as a `complex128` array and gives its
/// values at them.
///
/// ```
/// use sciers::{Array, linalg};
///
/// let a = Array::from_vec(vec![1.0_f64, 2.0, 0.0, 3.0], &[2, 2])?;
/// // The identity function gives the matrix back.
/// let (same, _) = linalg::funm(&a, |w| Ok(w.clone()))?;
/// let x = same.to_vec::<f64>().unwrap();
/// assert!((x[1] - 2.0).abs() < 1e-14 && (x[3] - 3.0).abs() < 1e-14);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn funm(a: &Array, f: impl FnOnce(&Array) -> Result<Array>) -> Result<(Array, f64)> {
    let (m, real, dtype) = complex_input(a)?;
    let (x, error, real) = parlett(&m, real, dtype, |d| {
        let y = f(&vector(d, DType::C128)?)?;
        load::<c64>(&y, &[d.len()])
    })?;
    Ok((output(&x, real, dtype)?, error))
}

/// `scipy.linalg.signm`: the sign function of a square matrix, and an estimate of its error.
pub fn signm(a: &Array) -> Result<(Array, f64)> {
    let (m, real, dtype) = complex_input(a)?;
    let n = m.nrows();
    let tolerance = 1e3
        * match single(dtype) {
            true => f64::from(f32::EPSILON),
            false => f64::EPSILON,
        };
    let (x, error, real_result) = parlett(&m, real, dtype, |d| {
        let zero = tolerance * d.iter().map(|x| x.re).fold(f64::NEG_INFINITY, f64::max);
        let sign = |x: &c64| match x.re.abs() > zero && x.re != 0.0 {
            true => c64::new(1.0f64.copysign(x.re), 0.0),
            false => c64::new(0.0, 0.0),
        };
        Ok(d.iter().map(sign).collect())
    })?;
    if error < tolerance {
        return Ok((output(&x, real_result, dtype)?, error));
    }
    // Defective matrices: Newton's iteration on a shifted matrix.
    let values = m
        .singular_values()
        .map_err(|_| Error::LinAlg("Singular values did not converge".into()))?;
    let shift = 0.5 / values.first().copied().unwrap_or(1.0);
    let mut s = combine(&m, 1.0, &eye(n), shift);
    let mut previous = error;
    let mut error = error;
    for _ in 0..100 {
        let inverse = divide(&s, eye(n))?;
        s = combine(&s, 0.5, &inverse, 0.5);
        let p = combine(&mul(s.as_ref(), s.as_ref()), 0.5, &s, 0.5);
        error = norm1(&combine(&mul(p.as_ref(), p.as_ref()), 1.0, &p, -1.0));
        if error < tolerance || previous == error {
            break;
        }
        previous = error;
    }
    Ok((output(&s, real, dtype)?, error))
}

// -- trigonometric and hyperbolic functions ------------------------------------------------------

/// `cosm` and `sinm`.
fn circular(a: &Array) -> Result<(Mat<c64>, Mat<c64>, bool, DType)> {
    let (m, real, dtype) = complex_input(a)?;
    let n = m.nrows();
    let turn = |sign: f64| exp(Mat::from_fn(n, n, |i, j| m[(i, j)] * c64::new(0.0, sign)));
    let plus = turn(1.0);
    let (cos, sin) = if real {
        (
            Mat::from_fn(n, n, |i, j| c64::new(plus[(i, j)].re, 0.0)),
            Mat::from_fn(n, n, |i, j| c64::new(plus[(i, j)].im, 0.0)),
        )
    } else {
        let minus = turn(-1.0);
        (
            combine(&plus, 0.5, &minus, 0.5),
            Mat::from_fn(n, n, |i, j| {
                (plus[(i, j)] - minus[(i, j)]) * c64::new(0.0, -0.5)
            }),
        )
    };
    Ok((cos, sin, real, dtype))
}

/// `coshm` and `sinhm`.
fn hyperbolic<W: Num>(m: &Mat<W>) -> (Mat<W>, Mat<W>) {
    let plus = exp(m.clone());
    let minus = exp(combine(m, -1.0, m, 0.0));
    (
        combine(&plus, 0.5, &minus, 0.5),
        combine(&plus, 0.5, &minus, -0.5),
    )
}

/// `scipy.linalg.cosm`: the cosine of a square matrix.
pub fn cosm(a: &Array) -> Result<Array> {
    let (cos, _, real, dtype) = circular(a)?;
    output(&cos, real, dtype)
}

/// `scipy.linalg.sinm`: the sine of a square matrix.
pub fn sinm(a: &Array) -> Result<Array> {
    let (_, sin, real, dtype) = circular(a)?;
    output(&sin, real, dtype)
}

/// `scipy.linalg.tanm`: the tangent of a square matrix.
pub fn tanm(a: &Array) -> Result<Array> {
    let (cos, sin, real, dtype) = circular(a)?;
    output(&divide(&cos, sin)?, real, dtype)
}

/// `scipy.linalg.coshm`: the hyperbolic cosine of a square matrix.
pub fn coshm(a: &Array) -> Result<Array> {
    let dtype = work_dtype(&[a])?;
    with_wide!(dtype, W => array(hyperbolic(&square_matrix::<W>(a)?).0.as_ref(), dtype))
}

/// `scipy.linalg.sinhm`: the hyperbolic sine of a square matrix.
pub fn sinhm(a: &Array) -> Result<Array> {
    let dtype = work_dtype(&[a])?;
    with_wide!(dtype, W => array(hyperbolic(&square_matrix::<W>(a)?).1.as_ref(), dtype))
}

/// `scipy.linalg.tanhm`: the hyperbolic tangent of a square matrix.
pub fn tanhm(a: &Array) -> Result<Array> {
    let dtype = work_dtype(&[a])?;
    with_wide!(dtype, W => {
        let (cosh, sinh) = hyperbolic(&square_matrix::<W>(a)?);
        array(divide(&cosh, sinh)?.as_ref(), dtype)
    })
}

// -- the Fréchet derivative of the exponential ---------------------------------------------------

/// Norms up to which the approximants of degree 3, 5, 7 and 9 and, after scaling, 13 are
/// accurate (table 6.1 of Al-Mohy and Higham).
const ELL: [(usize, f64); 4] = [(3, 1.08e-2), (5, 2.00e-1), (7, 7.83e-1), (9, 1.78e0)];
const ELL_13: f64 = 4.74;

fn sum<W: Num>(terms: &[(f64, &Mat<W>)]) -> Mat<W> {
    let (rows, cols) = (terms[0].1.nrows(), terms[0].1.ncols());
    let mut out = Mat::<W>::zeros(rows, cols);
    for &(c, m) in terms {
        let c = W::parts(c, 0.0);
        for j in 0..cols {
            for (x, &y) in out.col_as_slice_mut(j).iter_mut().zip(m.col_as_slice(j)) {
                *x += c * y;
            }
        }
    }
    out
}

fn product<W: Num>(a: &Mat<W>, b: &Mat<W>) -> Mat<W> {
    mul(a.as_ref(), b.as_ref())
}

/// `(exp(a), the derivative of exp at a in the direction e)`, by scaling and squaring.
fn frechet<W: Num>(a: &Mat<W>, e: &Mat<W>) -> Result<(Mat<W>, Mat<W>)> {
    let n = a.nrows();
    let ident = eye::<W>(n);
    let norm = norm1(a);
    let low = ELL.iter().find(|&&(_, ell)| norm <= ell);
    let s = match low {
        Some(_) => 0,
        None if norm.is_finite() => (norm / ELL_13).log2().ceil().max(0.0) as i32,
        None => return Err(Error::Value("array must not contain infs or NaNs".into())),
    };
    let half = 0.5f64.powi(s);
    let (a, e) = (sum(&[(half, a)]), sum(&[(half, e)]));
    let (a, e) = (&a, &e);
    let a2 = product(a, a);
    let m2 = sum(&[(1.0, &product(a, e)), (1.0, &product(e, a))]);
    // The derivative of x y in the direction (dx, dy).
    let rule = |x: &Mat<W>, dx: &Mat<W>, y: &Mat<W>, dy: &Mat<W>| {
        sum(&[(1.0, &product(x, dy)), (1.0, &product(dx, y))])
    };
    let (u, v, lu, lv) = match low {
        Some(&(degree, _)) => {
            let b: &[f64] = match degree {
                3 => &[120.0, 60.0, 12.0, 1.0],
                5 => &[30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0],
                7 => &[
                    17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0,
                ],
                _ => &[
                    17643225600.0,
                    8821612800.0,
                    2075673600.0,
                    302702400.0,
                    30270240.0,
                    2162160.0,
                    110880.0,
                    3960.0,
                    90.0,
                    1.0,
                ],
            };
            // The even powers and their derivatives.
            let mut powers = vec![ident.clone(), a2.clone()];
            let mut slopes = vec![Mat::<W>::zeros(n, n), m2.clone()];
            while powers.len() < degree / 2 + 1 {
                let k = powers.len();
                let (i, j) = (k / 2, k - k / 2);
                powers.push(product(&powers[i], &powers[j]));
                slopes.push(rule(&powers[i], &slopes[i], &powers[j], &slopes[j]));
            }
            let part = |of: &[Mat<W>], odd: usize| {
                let terms: Vec<_> = of
                    .iter()
                    .enumerate()
                    .map(|(k, m)| (b[2 * k + odd], m))
                    .collect();
                sum(&terms)
            };
            let w = part(&powers, 1);
            let lw = part(&slopes, 1);
            (
                product(a, &w),
                part(&powers, 0),
                rule(a, e, &w, &lw),
                part(&slopes, 0),
            )
        }
        None => {
            let a4 = product(&a2, &a2);
            let m4 = rule(&a2, &m2, &a2, &m2);
            let a6 = product(&a2, &a4);
            let m6 = rule(&a4, &m4, &a2, &m2);
            let b: [f64; 14] = [
                64764752532480000.0,
                32382376266240000.0,
                7771770303897600.0,
                1187353796428800.0,
                129060195264000.0,
                10559470521600.0,
                670442572800.0,
                33522128640.0,
                1323241920.0,
                40840800.0,
                960960.0,
                16380.0,
                182.0,
                1.0,
            ];
            let w1 = sum(&[(b[13], &a6), (b[11], &a4), (b[9], &a2)]);
            let w2 = sum(&[(b[7], &a6), (b[5], &a4), (b[3], &a2), (b[1], &ident)]);
            let z1 = sum(&[(b[12], &a6), (b[10], &a4), (b[8], &a2)]);
            let z2 = sum(&[(b[6], &a6), (b[4], &a4), (b[2], &a2), (b[0], &ident)]);
            let w = sum(&[(1.0, &product(&a6, &w1)), (1.0, &w2)]);
            let lw1 = sum(&[(b[13], &m6), (b[11], &m4), (b[9], &m2)]);
            let lw2 = sum(&[(b[7], &m6), (b[5], &m4), (b[3], &m2)]);
            let lz1 = sum(&[(b[12], &m6), (b[10], &m4), (b[8], &m2)]);
            let lz2 = sum(&[(b[6], &m6), (b[4], &m4), (b[2], &m2)]);
            let lw = sum(&[(1.0, &rule(&a6, &m6, &w1, &lw1)), (1.0, &lw2)]);
            (
                product(a, &w),
                sum(&[(1.0, &product(&a6, &z1)), (1.0, &z2)]),
                rule(a, e, &w, &lw),
                sum(&[(1.0, &rule(&a6, &m6, &z1, &lz1)), (1.0, &lz2)]),
            )
        }
    };
    let (mut r, mut l) = par::with(n, |par: Par| {
        let f = Lu::new(sum(&[(-1.0, &u), (1.0, &v)]).as_ref(), par);
        let mut r = sum(&[(1.0, &u), (1.0, &v)]);
        f.solve(Trans::No, r.as_mut(), par);
        let difference = sum(&[(1.0, &lu), (-1.0, &lv)]);
        let mut l = sum(&[(1.0, &lu), (1.0, &lv), (1.0, &product(&difference, &r))]);
        f.solve(Trans::No, l.as_mut(), par);
        (r, l)
    });
    for _ in 0..s {
        l = sum(&[(1.0, &product(&r, &l)), (1.0, &product(&l, &r))]);
        r = product(&r, &r);
    }
    Ok((r, l))
}

/// `scipy.linalg.expm_frechet`: `(expm(a), l)` with the derivative `l` of the exponential at `a`
/// in the direction `e`. `block_enlarge` takes them from the exponential of `[[a, e], [0, a]]`.
pub fn expm_frechet(a: &Array, e: &Array, block_enlarge: bool) -> Result<(Array, Array)> {
    let dtype = work_dtype(&[a, e])?;
    with_wide!(dtype, W => {
        let (a, e) = (square_matrix::<W>(a)?, square_matrix::<W>(e)?);
        let n = a.nrows();
        if e.nrows() != n {
            return Err(Error::Value("expected A and E to be the same shape".into()));
        }
        let (r, l) = if block_enlarge {
            let big = exp(Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
                (true, true) => a[(i, j)],
                (true, false) => e[(i, j - n)],
                (false, true) => W::zero(),
                (false, false) => a[(i - n, j - n)],
            }));
            (
                owned(big.as_ref().submatrix(0, 0, n, n)),
                owned(big.as_ref().submatrix(0, n, n, n)),
            )
        } else {
            frechet(&a, &e)?
        };
        Ok((array(r.as_ref(), dtype)?, array(l.as_ref(), dtype)?))
    })
}

/// `scipy.linalg.expm_cond`: the relative condition number of the exponential at `a`, in the
/// Frobenius norm. It takes `n * n` derivatives and the norm of a matrix of that order.
pub fn expm_cond(a: &Array) -> Result<Array> {
    let dtype = work_dtype(&[a])?;
    let condition = with_wide!(dtype, W => {
        let a = square_matrix::<W>(a)?;
        let n = a.nrows();
        let x = exp(a.clone());
        let mut k = Mat::<W>::zeros(n * n, n * n);
        for i in 0..n {
            for j in 0..n {
                let mut e = Mat::<W>::zeros(n, n);
                e[(i, j)] = W::one();
                let (_, l) = frechet(&a, &e)?;
                for c in 0..n {
                    for r in 0..n {
                        k[(c * n + r, i * n + j)] = l[(r, c)];
                    }
                }
            }
        }
        let largest = match n {
            0 => 0.0,
            _ => k
                .singular_values()
                .map_err(|_| Error::LinAlg("Singular values did not converge".into()))?[0],
        };
        let frobenius = |m: &Mat<W>| m.norm_l2().re();
        largest * frobenius(&a) / frobenius(&x)
    });
    let out = Array::from_vec(vec![condition], &[])?;
    match single(dtype) {
        true => out.astype(DType::F32),
        false => Ok(out),
    }
}
