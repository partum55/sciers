//! IIR filter design: the analog prototypes, the transforms of bands, the forms of a filter
//! (`tf`, `zpk`, `sos`) and the selection of orders.
//!
//! Follows `scipy/signal/_filter_design.py`.

use std::f64::consts::PI;

use faer::c64;
use numers::poly;
use numers::{Array, Complex, DType, Result};

use super::{cast, complex, cvector, expand, narrow, precision_of, product, value, vector};
use crate::field::{store, work_dtype};
use crate::linalg::solve;
use crate::optimize::{RootOptions, bounded, secant};
use crate::special::{ellipk, ellipkm1};

/// A filter as its zeros, poles and gain: `k (s - z[0]) ... / ((s - p[0]) ...)`.
#[derive(Clone, Debug)]
pub struct Zpk {
    pub z: Array,
    pub p: Array,
    pub k: Complex<f64>,
}

impl Zpk {
    fn of(z: Vec<c64>, p: Vec<c64>, k: c64) -> Result<Zpk> {
        Ok(Zpk {
            z: cvector(z)?,
            p: cvector(p)?,
            k: Complex { re: k.re, im: k.im },
        })
    }

    fn parts(&self) -> Result<(Vec<c64>, Vec<c64>, c64)> {
        Ok((
            complex(&self.z)?,
            complex(&self.p)?,
            c64::new(self.k.re, self.k.im),
        ))
    }
}

/// A filter as the coefficients of its numerator and denominator, highest power first.
#[derive(Clone, Debug)]
pub struct Tf {
    pub b: Array,
    pub a: Array,
}

fn re(x: f64) -> c64 {
    c64::new(x, 0.0)
}

fn prod(values: impl Iterator<Item = c64>) -> c64 {
    values.fold(re(1.0), |a, b| a * b)
}

/// `10^x - 1`.
fn pow10m1(x: f64) -> f64 {
    (std::f64::consts::LN_10 * x).exp_m1()
}

/// The indices of `-n+1, -n+3, ..., n-1`.
fn odd_steps(n: usize) -> impl Iterator<Item = f64> {
    (0..n).map(move |i| (2 * i) as f64 + 1.0 - n as f64)
}

/// `scipy.signal.buttap`: the analog prototype of a Butterworth filter of order `n`.
pub fn buttap(n: usize) -> Result<Zpk> {
    let p = odd_steps(n)
        .map(|m| -c64::new(0.0, PI * m / (2.0 * n as f64)).exp())
        .collect();
    Zpk::of(Vec::new(), p, re(1.0))
}

/// `scipy.signal.cheb1ap`: the analog prototype of a Chebyshev filter of type I with `rp` dB of
/// ripple in the passband.
pub fn cheb1ap(n: usize, rp: f64) -> Result<Zpk> {
    if n == 0 {
        return Zpk::of(Vec::new(), Vec::new(), re(10f64.powf(-rp / 20.0)));
    }
    let eps = (10f64.powf(0.1 * rp) - 1.0).sqrt();
    let mu = (1.0 / eps).asinh() / n as f64;
    let p: Vec<c64> = odd_steps(n)
        .map(|m| -c64::new(mu, PI * m / (2.0 * n as f64)).sinh())
        .collect();
    let mut k = prod(p.iter().map(|p| -p)).re;
    if n.is_multiple_of(2) {
        k /= (1.0 + eps * eps).sqrt();
    }
    Zpk::of(Vec::new(), p, re(k))
}

/// `scipy.signal.cheb2ap`: the analog prototype of a Chebyshev filter of type II with `rs` dB of
/// attenuation in the stopband.
pub fn cheb2ap(n: usize, rs: f64) -> Result<Zpk> {
    if n == 0 {
        return Zpk::of(Vec::new(), Vec::new(), re(1.0));
    }
    let de = 1.0 / (10f64.powf(0.1 * rs) - 1.0).sqrt();
    let mu = (1.0 / de).asinh() / n as f64;
    let z: Vec<c64> = odd_steps(n)
        .filter(|&m| m != 0.0)
        .map(|m| c64::new(0.0, 1.0 / (m * PI / (2.0 * n as f64)).sin()))
        .collect();
    let p: Vec<c64> = odd_steps(n)
        .map(|m| -c64::new(mu, PI * m / (2.0 * n as f64)).sinh().inv())
        .collect();
    let k = (prod(p.iter().map(|p| -p)) / prod(z.iter().map(|z| -z))).re;
    Zpk::of(z, p, re(k))
}

/// The Jacobi elliptic functions `sn`, `cn` and `dn` of `u` with the parameter `m` in `[0, 1]`, by
/// the arithmetic-geometric mean (Abramowitz and Stegun, 16.4, 16.13 and 16.15).
fn ellipj(u: f64, m: f64) -> (f64, f64, f64) {
    if m < 1e-9 {
        let (t, b) = u.sin_cos();
        let ai = 0.25 * m * (u - t * b);
        return (t - ai * b, b + ai * t, 1.0 - 0.5 * m * t * t);
    }
    if m >= 0.999_999_999_9 {
        let mut ai = 0.25 * (1.0 - m);
        let (b, t) = (u.cosh(), u.tanh());
        let phi = 1.0 / b;
        let twon = b * u.sinh();
        let sn = t + ai * (twon - u) / (b * b);
        ai *= t * phi;
        return (sn, phi - ai * (twon - u), phi + ai * (twon + u));
    }
    let (mut a, mut c) = (vec![1.0], vec![m.sqrt()]);
    let mut b = (1.0 - m).sqrt();
    let mut twon = 1.0;
    while (c[c.len() - 1] / a[a.len() - 1]).abs() > f64::EPSILON && a.len() < 9 {
        let ai = a[a.len() - 1];
        c.push((ai - b) / 2.0);
        a.push((ai + b) / 2.0);
        b = (ai * b).sqrt();
        twon *= 2.0;
    }
    let mut phi = twon * a[a.len() - 1] * u;
    let mut previous = phi;
    for i in (1..a.len()).rev() {
        let t = c[i] * phi.sin() / a[i];
        previous = phi;
        phi = (t.asin() + phi) / 2.0;
    }
    let (sn, cn) = phi.sin_cos();
    let d = (phi - previous).cos();
    // Near a quarter period the quotient is of two small numbers.
    let dn = if d.abs() < 0.1 {
        (1.0 - m * sn * sn).sqrt()
    } else {
        cn / d
    };
    (sn, cn, dn)
}

/// The parameter `m` of the elliptic functions of an elliptic filter of order `n` (Orfanidis, the
/// degree equation by nomes).
fn ellipdeg(n: usize, m1: f64) -> f64 {
    let q1 = (-PI * ellipkm1(m1) / ellipk(m1)).exp();
    let q = q1.powf(1.0 / n as f64);
    let num: f64 = (0..=7).map(|m| q.powi(m * (m + 1))).sum();
    let den = 1.0 + 2.0 * (1..=8).map(|m| q.powi(m * m)).sum::<f64>();
    16.0 * q * (num / den).powi(4)
}

/// The `u` with `sc(u, 1 - m) = w`, by Landen's transformation of `sn` of an imaginary argument.
fn arc_jac_sc1(w: f64, m: f64) -> Result<f64> {
    let k = m.sqrt();
    if k > 1.0 {
        return Ok(f64::NAN);
    }
    if k == 1.0 {
        return Ok(w.atan());
    }
    let complement = |k: f64| ((1.0 - k) * (1.0 + k)).sqrt();
    let mut ks = vec![k];
    while ks[ks.len() - 1] != 0.0 {
        if ks.len() > 10 {
            return Err(value("Landen transformation not converging".into()));
        }
        let kp = complement(ks[ks.len() - 1]);
        ks.push((1.0 - kp) / (1.0 + kp));
    }
    let capk = ks[1..].iter().fold(PI / 2.0, |p, k| p * (1.0 + k));
    let w = ks.windows(2).fold(w, |w, k| {
        2.0 * w / ((1.0 + k[1]) * (1.0 + (k[0] * w).hypot(1.0)))
    });
    Ok(capk * (2.0 / PI) * w.asinh())
}

/// `scipy.signal.ellipap`: the analog prototype of an elliptic filter with `rp` dB of ripple in
/// the passband and `rs` dB of attenuation in the stopband.
pub fn ellipap(n: usize, rp: f64, rs: f64) -> Result<Zpk> {
    if n == 0 {
        return Zpk::of(Vec::new(), Vec::new(), re(10f64.powf(-rp / 20.0)));
    }
    if n == 1 {
        let p = -(1.0 / pow10m1(0.1 * rp)).sqrt();
        return Zpk::of(Vec::new(), vec![re(p)], re(-p));
    }
    let eps_sq = pow10m1(0.1 * rp);
    let ck1_sq = eps_sq / pow10m1(0.1 * rs);
    if ck1_sq == 0.0 {
        return Err(value(
            "Cannot design a filter with given rp and rs specifications.".into(),
        ));
    }
    let k1 = ellipk(ck1_sq);
    let m = ellipdeg(n, ck1_sq);
    let capk = ellipk(m);
    let values: Vec<_> = (1 - n % 2..n)
        .step_by(2)
        .map(|j| ellipj(j as f64 * capk / n as f64, m))
        .collect();
    const EPSILON: f64 = 2e-16;
    let mut z: Vec<c64> = values
        .iter()
        .filter(|v| v.0.abs() > EPSILON)
        .map(|v| c64::new(0.0, 1.0 / (m.sqrt() * v.0)))
        .collect();
    z.extend(z.clone().iter().map(|z| z.conj()));
    let r = arc_jac_sc1(1.0 / eps_sq.sqrt(), ck1_sq)?;
    let (sv, cv, dv) = ellipj(capk * r / (n as f64 * k1), 1.0 - m);
    let mut p: Vec<c64> = values
        .iter()
        .map(|&(s, c, d)| -c64::new(c * d * sv * cv, s * dv) / (1.0 - (d * sv).powi(2)))
        .collect();
    let norm = p.iter().map(|p| p.norm_sqr()).sum::<f64>().sqrt();
    let conjugates: Vec<c64> = p
        .iter()
        .filter(|p| n.is_multiple_of(2) || p.im.abs() > EPSILON * norm)
        .map(|p| p.conj())
        .collect();
    p.extend(conjugates);
    let mut k = (prod(p.iter().map(|p| -p)) / prod(z.iter().map(|z| -z))).re;
    if n.is_multiple_of(2) {
        k /= (1.0 + eps_sq).sqrt();
    }
    Zpk::of(z, p, re(k))
}

/// What [`besselap`] makes 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BesselNorm {
    /// The phase reaches its midpoint at the frequency 1.
    Phase,
    /// The group delay is 1 at the frequency 0.
    Delay,
    /// The gain is -3 dB at the frequency 1.
    Mag,
}

/// The zeros of the reverse Bessel polynomial of degree `n`, the poles of a Bessel filter.
///
/// The polynomial solves `x y'' - 2 (x + n) y' + 2 n y = 0`, so that at its zeros
/// `sum 1 / (x_k - x_j) = 1 + n / x_k`. Newton's method on these equations loses no digits to
/// cancellation, unlike on the polynomial itself.
fn bessel_zeros(n: usize) -> Result<Vec<c64>> {
    let nf = n as f64;
    // The approximation of the inverses by Campos and Calderon.
    let mut p: Vec<c64> = if n == 1 {
        vec![re(-1.0)]
    } else {
        let at = |c: &[f64], x: f64| c.iter().rev().fold(0.0, |a, &c| a * x + c);
        let s = at(&[0.0, 0.0, 2.0, 0.0, -3.0, 1.0], nf);
        let b3 = at(&[16.0, -8.0], nf) / s;
        let b2 = at(&[-24.0, -12.0, 12.0], nf) / s;
        let b1 = at(&[8.0, 24.0, -12.0, -2.0], nf) / s;
        let b0 = at(&[0.0, -6.0, 0.0, 5.0, -1.0], nf) / s;
        let r = at(&[0.0, 0.0, 2.0, 1.0], nf);
        let (a1, a2) = (at(&[-6.0, -6.0], nf) / r, 6.0 / r);
        (1..=n)
            .map(|k| {
                let k = k as f64;
                c64::new(at(&[0.0, a1, a2], k), at(&[b0, b1, b2, b3], k)).inv()
            })
            .collect()
    };
    let mut last = f64::INFINITY;
    for iteration in 0..100 {
        let mut jacobian = vec![re(0.0); n * n];
        let mut residual = vec![re(0.0); n];
        for k in 0..n {
            residual[k] = -re(1.0) - nf / p[k];
            jacobian[k * n + k] = nf / (p[k] * p[k]);
            for j in 0..n {
                if j != k {
                    let inverse = (p[k] - p[j]).inv();
                    residual[k] += inverse;
                    jacobian[k * n + k] -= inverse * inverse;
                    jacobian[k * n + j] = inverse * inverse;
                }
            }
        }
        let jacobian = store::<c64>(jacobian, &[n, n])?;
        let step = complex(&solve(&jacobian, &cvector(residual)?)?)?;
        let size = step
            .iter()
            .zip(&p)
            .map(|(d, p)| d.norm() / p.norm())
            .fold(0.0, f64::max);
        if !size.is_finite() {
            break;
        }
        p.iter_mut().zip(&step).for_each(|(p, d)| *p -= d);
        // Until the steps are rounding only.
        if size < 1e-10 && (size >= last || size < 1e-15) || iteration > 20 && size < 1e-10 {
            // The zeros come in pairs of conjugates.
            return Ok((0..n).map(|i| (p[i] + p[n - 1 - i].conj()) / 2.0).collect());
        }
        last = size;
    }
    Err(value("Zeros failed to converge".into()))
}

/// `scipy.signal.besselap`: the analog prototype of a Bessel (Thomson) filter of order `n`.
pub fn besselap(n: usize, norm: BesselNorm) -> Result<Zpk> {
    if n == 0 {
        return Zpk::of(Vec::new(), Vec::new(), re(1.0));
    }
    let mut p: Vec<c64> = bessel_zeros(n)?;
    // (2n)! / (2^n n!), the product of the odd numbers below 2n.
    let odd = || (1..=n).map(|k| (2 * k - 1) as f64);
    let a_last: f64 = odd().product();
    let mut k = 1.0;
    match norm {
        BesselNorm::Delay => k = a_last,
        BesselNorm::Mag => {
            let gain = |w: f64| (re(a_last) / prod(p.iter().map(|&p| c64::new(0.0, w) - p))).norm();
            let options = RootOptions {
                xtol: 1.48e-8,
                rtol: 0.0,
                maxiter: 50,
            };
            let cutoff = secant(
                &mut |w| Ok(gain(w) - std::f64::consts::FRAC_1_SQRT_2),
                1.5,
                None,
                options,
            )?
            .root;
            p.iter_mut().for_each(|p| *p /= cutoff);
            k = cutoff.powi(-(n as i32)) * a_last;
        }
        BesselNorm::Phase => {
            let scale = 10f64.powf(-odd().map(f64::log10).sum::<f64>() / n as f64);
            p.iter_mut().for_each(|p| *p *= scale);
        }
    }
    Zpk::of(Vec::new(), p, re(k))
}

fn relative_degree(z: &[c64], p: &[c64]) -> Result<usize> {
    p.len().checked_sub(z.len()).ok_or_else(|| {
        value("Improper transfer function. Must have at least as many poles as zeros.".into())
    })
}

/// `scipy.signal.bilinear_zpk`: the digital filter of an analog one at the sample rate `fs`, by
/// Tustin's method.
pub fn bilinear_zpk(filter: &Zpk, fs: f64) -> Result<Zpk> {
    let (z, p, k) = filter.parts()?;
    let degree = relative_degree(&z, &p)?;
    let fs2 = 2.0 * fs;
    let gain = k * (prod(z.iter().map(|z| fs2 - z)) / prod(p.iter().map(|p| fs2 - p))).re;
    let map = |v: &[c64]| v.iter().map(|&v| (fs2 + v) / (fs2 - v)).collect::<Vec<_>>();
    let mut zz = map(&z);
    zz.resize(zz.len() + degree, re(-1.0));
    Zpk::of(zz, map(&p), gain)
}

/// `scipy.signal.lp2lp_zpk`: a low-pass prototype with its cutoff at `wo` in place of 1.
pub fn lp2lp_zpk(filter: &Zpk, wo: f64) -> Result<Zpk> {
    let (z, p, k) = filter.parts()?;
    let degree = relative_degree(&z, &p)?;
    let scale = |v: Vec<c64>| v.into_iter().map(|v| v * wo).collect();
    Zpk::of(scale(z), scale(p), k * wo.powi(degree as i32))
}

/// `scipy.signal.lp2hp_zpk`: the high-pass filter with the cutoff `wo` of a low-pass prototype.
pub fn lp2hp_zpk(filter: &Zpk, wo: f64) -> Result<Zpk> {
    let (z, p, k) = filter.parts()?;
    let degree = relative_degree(&z, &p)?;
    let gain = k * (prod(z.iter().map(|z| -z)) / prod(p.iter().map(|p| -p))).re;
    let flip = |v: &[c64]| v.iter().map(|&v| re(wo) / v).collect::<Vec<_>>();
    let mut zz = flip(&z);
    zz.resize(zz.len() + degree, re(0.0));
    Zpk::of(zz, flip(&p), gain)
}

/// The roots `v ± sqrt(v^2 - wo^2)` of the transforms to a band.
fn split(v: &[c64], wo: f64) -> Vec<c64> {
    let root = |&v: &c64| (v * v - wo * wo).sqrt();
    let mut out: Vec<c64> = v.iter().map(|v| v + root(v)).collect();
    out.extend(v.iter().map(|v| v - root(v)));
    out
}

/// `scipy.signal.lp2bp_zpk`: the band-pass filter of the width `bw` about `wo` of a low-pass
/// prototype.
pub fn lp2bp_zpk(filter: &Zpk, wo: f64, bw: f64) -> Result<Zpk> {
    let (z, p, k) = filter.parts()?;
    let degree = relative_degree(&z, &p)?;
    let half = |v: &[c64]| v.iter().map(|v| v * (bw / 2.0)).collect::<Vec<_>>();
    let mut zz = split(&half(&z), wo);
    zz.resize(zz.len() + degree, re(0.0));
    Zpk::of(zz, split(&half(&p), wo), k * bw.powi(degree as i32))
}

/// `scipy.signal.lp2bs_zpk`: the band-stop filter of the width `bw` about `wo` of a low-pass
/// prototype.
pub fn lp2bs_zpk(filter: &Zpk, wo: f64, bw: f64) -> Result<Zpk> {
    let (z, p, k) = filter.parts()?;
    let degree = relative_degree(&z, &p)?;
    let gain = k * (prod(z.iter().map(|z| -z)) / prod(p.iter().map(|p| -p))).re;
    let flip = |v: &[c64]| v.iter().map(|&v| re(bw / 2.0) / v).collect::<Vec<_>>();
    let mut zz = split(&flip(&z), wo);
    zz.resize(zz.len() + degree, c64::new(0.0, wo));
    zz.resize(zz.len() + degree, c64::new(0.0, -wo));
    Zpk::of(zz, split(&flip(&p), wo), gain)
}

/// The numerator, `1` or `(outputs, n)`, and the denominator of [`normalize`] in double precision,
/// and the number of the leading columns of the numerator that are all close to 0.
struct Normal {
    b: Vec<c64>,
    shape: Vec<usize>,
    a: Vec<c64>,
}

/// Divides by the first non-zero coefficient of `a`, and drops the leading zeros of `b` and `a`.
/// Returns how many columns of `b` were dropped.
fn normal(b: &[c64], shape: &[usize], a: &[c64]) -> Result<(Normal, usize)> {
    if shape.is_empty() || shape.len() > 2 {
        return Err(value(
            "Numerator polynomial must be rank-1 or rank-2 array.".into(),
        ));
    }
    let Some(first) = a.iter().position(|&a| a != re(0.0)) else {
        return Err(value(
            "Denominator must have at least on nonzero element.".into(),
        ));
    };
    let a0 = a[first];
    let a: Vec<c64> = a[first..].iter().map(|a| a / a0).collect();
    let rows = if shape.len() == 2 { shape[0] } else { 1 };
    let n = shape[shape.len() - 1];
    let b: Vec<c64> = b.iter().map(|b| b / a0).collect();
    let mut drop = (0..n)
        .take_while(|&j| (0..rows).all(|i| b[i * n + j].norm() <= 1e-14))
        .count();
    let dropped = drop;
    if drop == n && drop > 0 {
        drop -= 1;
    }
    let b = (0..rows)
        .flat_map(|i| b[i * n + drop..(i + 1) * n].to_vec())
        .collect();
    let shape = match rows {
        1 => vec![n - drop],
        _ => vec![rows, n - drop],
    };
    Ok((Normal { b, shape, a }, dropped))
}

impl Normal {
    fn tf(&self, dtype: DType) -> Result<Tf> {
        Ok(Tf {
            b: narrow(&self.b, &self.shape, dtype)?,
            a: narrow(&self.a, &[self.a.len()], dtype)?,
        })
    }
}

/// `scipy.signal.normalize`: the coefficients with `a[0] = 1`, and how many leading columns of `b`
/// were dropped as close to 0, which means that the filter is badly conditioned. `b` is one
/// numerator or one for each output in its rows.
pub fn normalize(b: &Array, a: &Array) -> Result<(Tf, usize)> {
    let dtype = work_dtype(&[b, a])?;
    if a.ndim() > 1 {
        return Err(value("Denominator polynomial must be rank-1 array.".into()));
    }
    let shape = if b.ndim() == 0 {
        vec![1]
    } else {
        b.shape().to_vec()
    };
    let (out, dropped) = normal(&complex(b)?, &shape, &complex(a)?)?;
    Ok((out.tf(dtype)?, dropped))
}

fn roots_of(c: &[c64], real_input: bool) -> Result<Vec<c64>> {
    let c = if real_input {
        vector(c.iter().map(|c| c.re).collect())?
    } else {
        cvector(c.to_vec())?
    };
    complex(&poly::roots(&c)?)
}

/// An array of roots, which is real if they all are and the coefficients were.
fn root_array(r: &[c64], dtype: DType) -> Result<Array> {
    let real_dtype = matches!(dtype, DType::F32 | DType::F64) && r.iter().all(|r| r.im == 0.0);
    let single = matches!(dtype, DType::F32 | DType::C64);
    let to = match (real_dtype, single) {
        (true, true) => DType::F32,
        (true, false) => DType::F64,
        (false, true) => DType::C64,
        (false, false) => DType::C128,
    };
    narrow(r, &[r.len()], to)
}

/// `scipy.signal.tf2zpk`: the zeros, poles and gain of a transfer function with one numerator.
pub fn tf2zpk(b: &Array, a: &Array) -> Result<Zpk> {
    let dtype = work_dtype(&[b, a])?;
    let (tf, _) = normalize(b, a)?;
    if tf.b.ndim() != 1 {
        return Err(value("p has to be a 1-D array".into()));
    }
    let mut b = complex(&tf.b)?;
    let k = b.first().copied().unwrap_or(re(1.0));
    b.iter_mut().for_each(|b| *b /= k);
    let real_input = matches!(dtype, DType::F32 | DType::F64);
    let z = roots_of(&b, real_input)?;
    let p = roots_of(&complex(&tf.a)?, real_input)?;
    Ok(Zpk {
        z: root_array(&z, dtype)?,
        p: root_array(&p, dtype)?,
        k: Complex { re: k.re, im: k.im },
    })
}

/// `scipy.signal.zpk2tf`: the coefficients of a filter. `z` may hold the zeros of one output in
/// each of its rows, and `k` the gain of each output.
pub fn zpk2tf(z: &Array, p: &Array, k: &Array) -> Result<Tf> {
    let k_values = complex(k)?;
    let zz = complex(z)?;
    let (rows, n) = match z.shape() {
        [rows, n] => (*rows, *n),
        _ => (1, z.shape().iter().product()),
    };
    if k_values.len() != 1 && k_values.len() != rows {
        return Err(value("k must have one element for each row of z".into()));
    }
    // Real roots, and pairs of conjugates, have real coefficients.
    let is_real = |roots: &[c64]| -> Result<bool> {
        Ok(poly::poly(&cvector(roots.to_vec())?)?.dtype() == DType::F64)
    };
    let mut b = Vec::new();
    let mut real_b = matches!(k.dtype(), d if !matches!(d, DType::C64 | DType::C128));
    for i in 0..rows {
        let row = &zz[i * n..(i + 1) * n];
        real_b &= is_real(row)?;
        let k = k_values[if k_values.len() == 1 { 0 } else { i }];
        b.extend(expand(row).into_iter().map(|c| c * k));
    }
    let shape = if z.ndim() == 2 {
        vec![rows, n + 1]
    } else {
        vec![n + 1]
    };
    let dtype = |real: bool| if real { DType::F64 } else { DType::C128 };
    let poles = complex(p)?;
    let a = expand(&poles);
    let single = precision_of(&[z, p, k]);
    Ok(Tf {
        b: cast(&narrow(&b, &shape, dtype(real_b))?, single)?,
        a: cast(&narrow(&a, &[a.len()], dtype(is_real(&poles)?))?, single)?,
    })
}

/// `scipy.signal.sos2tf`: the coefficients of second-order sections multiplied out.
pub fn sos2tf(sos: &Array) -> Result<Tf> {
    let dtype = work_dtype(&[sos])?;
    let [n, 6] = *sos.shape() else {
        return Err(value("sos array must be shape (n_sections, 6)".into()));
    };
    let s = complex(sos)?;
    let (mut b, mut a) = (vec![re(1.0)], vec![re(1.0)]);
    for i in 0..n {
        b = product(&b, &s[6 * i..6 * i + 3]);
        a = product(&a, &s[6 * i + 3..6 * i + 6]);
    }
    Ok(Tf {
        b: narrow(&b, &[b.len()], dtype)?,
        a: narrow(&a, &[a.len()], dtype)?,
    })
}

/// `scipy.signal.sos2zpk`: the zeros, poles and gain of second-order sections.
pub fn sos2zpk(sos: &Array) -> Result<Zpk> {
    let [n, 6] = *sos.shape() else {
        return Err(value("sos array must be shape (n_sections, 6)".into()));
    };
    let dtype = work_dtype(&[sos])?;
    let s = complex(sos)?;
    let (mut z, mut p) = (vec![re(0.0); 2 * n], vec![re(0.0); 2 * n]);
    let mut k = re(1.0);
    for i in 0..n {
        let row = |from: usize| narrow(&s[from..from + 3], &[3], dtype);
        let (sz, sp, sk) = tf2zpk(&row(6 * i)?, &row(6 * i + 3)?)?.parts()?;
        z[2 * i..2 * i + sz.len()].copy_from_slice(&sz);
        p[2 * i..2 * i + sp.len()].copy_from_slice(&sp);
        k *= sk;
    }
    Zpk::of(z, p, k)
}

/// The complex ones of `z`, one of each pair of conjugates, and the real ones, both sorted.
fn cplxreal(z: &[c64], eps: f64) -> Result<(Vec<c64>, Vec<f64>)> {
    let tol = 100.0 * eps;
    let mut z = z.to_vec();
    z.sort_by(|a, b| {
        a.re.total_cmp(&b.re)
            .then(a.im.abs().total_cmp(&b.im.abs()))
    });
    let is_real = |v: &c64| v.im.abs() <= tol * v.norm();
    let zr = z.iter().filter(|v| is_real(v)).map(|v| v.re).collect();
    z.retain(|v| !is_real(v));
    let mut zp: Vec<c64> = z.iter().copied().filter(|v| v.im > 0.0).collect();
    let mut zn: Vec<c64> = z.iter().copied().filter(|v| v.im < 0.0).collect();
    let unmatched = || value("Array contains complex value with no matching conjugate.".into());
    if zp.len() != zn.len() {
        return Err(unmatched());
    }
    // Within runs of one real part, by imaginary part.
    let mut start = 0;
    for i in 1..=zp.len() {
        if i == zp.len() || zp[i].re - zp[i - 1].re > tol * zp[i - 1].norm() {
            for chunk in [&mut zp[start..i], &mut zn[start..i]] {
                chunk.sort_by(|a, b| a.im.abs().total_cmp(&b.im.abs()));
            }
            start = i;
        }
    }
    let pairs = zp.iter().zip(&zn);
    if pairs
        .clone()
        .any(|(p, n)| (p - n.conj()).norm() > tol * n.norm())
    {
        return Err(unmatched());
    }
    Ok((pairs.map(|(p, n)| (p + n.conj()) / 2.0).collect(), zr))
}

/// How [`zpk2sos`] groups zeros and poles into sections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pairing {
    Nearest,
    KeepOdd,
    Minimal,
}

/// One section: the gain times the polynomials of up to two zeros and two poles.
fn section(out: &mut [f64], z: &[c64], p: &[c64]) {
    for (roots, out) in [z, p].into_iter().zip(out.as_chunks_mut::<3>().0) {
        let poly = expand(roots);
        for (o, c) in out[3 - poly.len()..].iter_mut().zip(&poly) {
            *o = c.re;
        }
    }
}

/// `scipy.signal.zpk2sos`: the second-order sections `(n, 6)` of a filter, the poles closest to
/// the unit circle (the imaginary axis if `analog`) last, each with the zeros nearest to it.
/// `pairing` is by default `Nearest`, and `Minimal` for analog filters.
pub fn zpk2sos(filter: &Zpk, pairing: Option<Pairing>, analog: bool) -> Result<Array> {
    let pairing = pairing.unwrap_or(if analog {
        Pairing::Minimal
    } else {
        Pairing::Nearest
    });
    if analog && pairing != Pairing::Minimal {
        return Err(value(
            "for analog zpk2sos conversion, pairing must be \"minimal\"".into(),
        ));
    }
    let single = precision_of(&[&filter.z, &filter.p]);
    let eps = if single {
        f64::from(f32::EPSILON)
    } else {
        f64::EPSILON
    };
    let (mut z, mut p, k) = filter.parts()?;
    let done = |sos: Vec<f64>| {
        let n = sos.len() / 6;
        cast(&Array::from_vec(sos, &[n, 6])?, single)
    };
    if z.is_empty() && p.is_empty() {
        return done(match analog {
            false => vec![k.re, 0.0, 0.0, 1.0, 0.0, 0.0],
            true => vec![0.0, 0.0, k.re, 0.0, 0.0, 1.0],
        });
    }
    let n_sections = if pairing == Pairing::Minimal {
        if p.len() < z.len() {
            return Err(value(
                "for analog zpk2sos conversion, must have len(p)>=len(z)".into(),
            ));
        }
        p.len().div_ceil(2)
    } else {
        p.resize(p.len().max(z.len()), re(0.0));
        z.resize(p.len(), re(0.0));
        let n = p.len().div_ceil(2);
        if p.len() % 2 == 1 && pairing == Pairing::Nearest {
            p.push(re(0.0));
            z.push(re(0.0));
        }
        n
    };
    let flat = |v: &[c64]| -> Result<Vec<c64>> {
        let (mut c, r) = cplxreal(v, eps)?;
        c.extend(r.into_iter().map(re));
        Ok(c)
    };
    let (mut z, mut p) = (flat(&z)?, flat(&p)?);
    if k.im != 0.0 {
        return Err(value("k must be real".into()));
    }
    let worst = |p: &[c64]| {
        let distance = |p: &c64| {
            if analog {
                p.re.abs()
            } else {
                (1.0 - p.norm()).abs()
            }
        };
        (0..p.len())
            .min_by(|&i, &j| distance(&p[i]).total_cmp(&distance(&p[j])))
            .expect("a pole")
    };
    /// Of `from`, the nearest to `to` that is real, complex or either.
    fn nearest(from: &[c64], to: c64, real: Option<bool>) -> Result<usize> {
        (0..from.len())
            .filter(|&i| real.is_none_or(|real| (from[i].im == 0.0) == real))
            .min_by(|&i, &j| (from[i] - to).norm().total_cmp(&(from[j] - to).norm()))
            .ok_or_else(|| value("no zero to pair with a pole".into()))
    }
    let reals = |v: &[c64]| v.iter().filter(|v| v.im == 0.0).count();
    let zero = re(0.0);
    let mut sos = vec![0.0; 6 * n_sections];
    for si in (0..n_sections).rev() {
        let out = &mut sos[6 * si..6 * si + 6];
        let p1 = p.remove(worst(&p));
        if p1.im == 0.0 && reals(&p) == 0 {
            if pairing != Pairing::Minimal {
                let z1 = z.remove(nearest(&z, p1, Some(true))?);
                section(out, &[z1, zero], &[p1, zero]);
            } else if !z.is_empty() {
                let z1 = z.remove(nearest(&z, p1, Some(true))?);
                section(out, &[z1], &[p1]);
            } else {
                section(out, &[], &[p1]);
            }
        } else if p.len() + 1 == z.len() && p1.im != 0.0 && reals(&p) == 1 && reals(&z) == 1 {
            let z1 = z.remove(nearest(&z, p1, Some(false))?);
            section(out, &[z1, z1.conj()], &[p1, p1.conj()]);
        } else {
            let p2 = if p1.im == 0.0 {
                let others: Vec<usize> = (0..p.len()).filter(|&i| p[i].im == 0.0).collect();
                let values: Vec<c64> = others.iter().map(|&i| p[i]).collect();
                p.remove(others[worst(&values)])
            } else {
                p1.conj()
            };
            if z.is_empty() {
                section(out, &[], &[p1, p2]);
                continue;
            }
            let z1 = z.remove(nearest(&z, p1, None)?);
            if z1.im != 0.0 {
                section(out, &[z1, z1.conj()], &[p1, p2]);
            } else if !z.is_empty() {
                let z2 = z.remove(nearest(&z, p1, Some(true))?);
                section(out, &[z1, z2], &[p1, p2]);
            } else {
                section(out, &[z1], &[p1, p2]);
            }
        }
    }
    sos.iter_mut().take(3).for_each(|b| *b *= k.re);
    done(sos)
}

/// The coefficients of `a` and `b` of a filter as `f64` or `c64` vectors of one dimension.
fn flat_tf(b: &Array, a: &Array) -> Result<(Vec<c64>, Vec<c64>, DType)> {
    Ok((complex(b)?, complex(a)?, work_dtype(&[b, a])?))
}

fn finish(b: &[c64], a: &[c64], dtype: DType) -> Result<Tf> {
    normal(b, &[b.len()], a)?.0.tf(dtype)
}

/// `scipy.signal.lp2lp`: a low-pass prototype with its cutoff at `wo` in place of 1.
pub fn lp2lp(b: &Array, a: &Array, wo: f64) -> Result<Tf> {
    let (mut b, mut a, dtype) = flat_tf(b, a)?;
    let (d, n) = (a.len(), b.len());
    let m = d.max(n);
    let pow = |i: usize| wo.powi((m - 1 - i) as i32);
    let first = pow(n.saturating_sub(d));
    for (i, b) in b.iter_mut().enumerate() {
        *b *= first / pow(d.saturating_sub(n) + i);
    }
    let lead = pow(n.saturating_sub(d));
    for (i, a) in a.iter_mut().enumerate() {
        *a *= lead / pow(n.saturating_sub(d) + i);
    }
    finish(&b, &a, dtype)
}

/// `scipy.signal.lp2hp`: the high-pass filter with the cutoff `wo` of a low-pass prototype.
pub fn lp2hp(b: &Array, a: &Array, wo: f64) -> Result<Tf> {
    let (b, a, dtype) = flat_tf(b, a)?;
    let m = a.len().max(b.len());
    let turn = |c: &[c64]| {
        let mut out: Vec<c64> = c
            .iter()
            .rev()
            .enumerate()
            .map(|(i, c)| c * wo.powi(i as i32))
            .collect();
        out.resize(m, re(0.0));
        out
    };
    finish(&turn(&b), &turn(&a), dtype)
}

fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |c, i| c * (n - i) as f64 / (i + 1) as f64)
}

/// `scipy.signal.lp2bp`: the band-pass filter of the width `bw` about `wo` of a low-pass
/// prototype.
pub fn lp2bp(b: &Array, a: &Array, wo: f64, bw: f64) -> Result<Tf> {
    let (b, a, dtype) = flat_tf(b, a)?;
    let (d, n) = (a.len().saturating_sub(1), b.len().saturating_sub(1));
    let ma = n.max(d);
    let turn = |c: &[c64], order: usize| {
        let mut out = vec![re(0.0); order + ma + 1];
        for i in 0..c.len() {
            for k in 0..=i {
                let j = ma - i + 2 * k;
                let at = order + ma - j;
                out[at] += binomial(i, k) * c[c.len() - 1 - i] * (wo * wo).powi((i - k) as i32)
                    / bw.powi(i as i32);
            }
        }
        out
    };
    finish(&turn(&b, n), &turn(&a, d), dtype)
}

/// `scipy.signal.lp2bs`: the band-stop filter of the width `bw` about `wo` of a low-pass
/// prototype.
pub fn lp2bs(b: &Array, a: &Array, wo: f64, bw: f64) -> Result<Tf> {
    let (b, a, dtype) = flat_tf(b, a)?;
    let m = a.len().max(b.len()).saturating_sub(1);
    let turn = |c: &[c64]| {
        let mut out = vec![re(0.0); 2 * m + 1];
        for i in 0..c.len() {
            for k in 0..=m - i {
                out[2 * m - (i + 2 * k)] += binomial(m - i, k)
                    * c[c.len() - 1 - i]
                    * (wo * wo).powi((m - i - k) as i32)
                    * bw.powi(i as i32);
            }
        }
        out
    };
    finish(&turn(&b), &turn(&a), dtype)
}

/// `scipy.signal.bilinear`: the digital filter of an analog one at the sample rate `fs`, by
/// Tustin's method.
pub fn bilinear(b: &Array, a: &Array, fs: f64) -> Result<Tf> {
    for (name, c) in [("a", a), ("b", b)] {
        if c.ndim() > 1 {
            return Err(value(format!("Parameter {name} is not a 1d array")));
        }
    }
    let dtype = work_dtype(&[b, a])?;
    let trim = |c: &Array| -> Result<Vec<c64>> {
        let c = complex(c)?;
        let first = c.iter().position(|&c| c != re(0.0)).unwrap_or(c.len());
        Ok(c[first..].to_vec())
    };
    let (b, a) = (trim(b)?, trim(a)?);
    let n = a.len().max(b.len()).saturating_sub(1);
    let fac = (2.0 * fs).sqrt();
    // Coefficients highest power first: (z + 1) / fac and (z - 1) * fac.
    let (plus, minus) = ([re(1.0 / fac), re(1.0 / fac)], [re(fac), re(-fac)]);
    let turn = |c: &[c64]| {
        let mut out = vec![re(0.0); n + 1];
        for (q, &c_q) in c.iter().rev().enumerate() {
            let mut term = vec![c_q];
            (0..n - q).for_each(|_| term = product(&term, &plus));
            (0..q).for_each(|_| term = product(&term, &minus));
            out.iter_mut().zip(term).for_each(|(o, t)| *o += t);
        }
        // Zeros of the highest powers are dropped.
        let first = out.iter().position(|&c| c != re(0.0)).unwrap_or(n);
        out.split_off(first)
    };
    finish(&turn(&b), &turn(&a), dtype)
}

/// The edges of the band of [`iirfilter`], relative to the Nyquist frequency, or in radians per
/// second for analog filters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Band {
    Lowpass(f64),
    Highpass(f64),
    Bandpass(f64, f64),
    Bandstop(f64, f64),
}

/// The kind of an IIR filter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    Butterworth,
    Chebyshev1 { rp: f64 },
    Chebyshev2 { rs: f64 },
    Elliptic { rp: f64, rs: f64 },
    Bessel(BesselNorm),
}

/// `scipy.signal.iirfilter`: a filter of order `n` (twice that for the band-pass and band-stop),
/// digital unless `analog`.
pub fn iirfilter(n: usize, band: Band, family: Family, analog: bool) -> Result<Zpk> {
    let prototype = match family {
        Family::Butterworth => buttap(n)?,
        Family::Chebyshev1 { rp } => cheb1ap(n, rp)?,
        Family::Chebyshev2 { rs } => cheb2ap(n, rs)?,
        Family::Elliptic { rp, rs } => ellipap(n, rp, rs)?,
        Family::Bessel(norm) => besselap(n, norm)?,
    };
    let warp = |w: f64| -> Result<f64> {
        if w <= 0.0 {
            return Err(value(
                "filter critical frequencies must be greater than 0".into(),
            ));
        }
        if analog {
            return Ok(w);
        }
        if w >= 1.0 {
            return Err(value(
                "Digital filter critical frequencies must be 0 < Wn < 1".into(),
            ));
        }
        // At the sample rate 2.
        Ok(4.0 * (PI * w / 2.0).tan())
    };
    let analog_filter = match band {
        Band::Lowpass(w) => lp2lp_zpk(&prototype, warp(w)?)?,
        Band::Highpass(w) => lp2hp_zpk(&prototype, warp(w)?)?,
        Band::Bandpass(low, high) | Band::Bandstop(low, high) => {
            let (low, high) = (warp(low)?, warp(high)?);
            let (wo, bw) = ((low * high).sqrt(), high - low);
            match band {
                Band::Bandpass(..) => lp2bp_zpk(&prototype, wo, bw)?,
                _ => lp2bs_zpk(&prototype, wo, bw)?,
            }
        }
    };
    match analog {
        true => Ok(analog_filter),
        false => bilinear_zpk(&analog_filter, 2.0),
    }
}

/// The kind of filter whose order is selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderKind {
    Butterworth,
    Chebyshev1,
    Chebyshev2,
    Elliptic,
}

/// `scipy.signal.band_stop_obj`: the order that a band-stop filter needs when the edge `ind` of
/// its passband is moved to `wp`. For Chebyshev filters of either type give `Chebyshev1`.
pub fn band_stop_obj(
    wp: f64,
    ind: usize,
    passb: [f64; 2],
    stopb: [f64; 2],
    gpass: f64,
    gstop: f64,
    kind: OrderKind,
) -> f64 {
    let mut pass = passb;
    pass[ind.min(1)] = wp;
    let nat = stopb
        .iter()
        .map(|s| (s * (pass[0] - pass[1]) / (s * s - pass[0] * pass[1])).abs())
        .fold(f64::INFINITY, f64::min);
    let (stop, pass) = (10f64.powf(0.1 * gstop.abs()), 10f64.powf(0.1 * gpass.abs()));
    let ratio = (stop - 1.0) / (pass - 1.0);
    match kind {
        OrderKind::Butterworth => ratio.log10() / (2.0 * nat.log10()),
        OrderKind::Chebyshev1 | OrderKind::Chebyshev2 => ratio.sqrt().acosh() / nat.acosh(),
        OrderKind::Elliptic => {
            // With `1 - m` rounded as SciPy rounds it, which moves the minimum.
            let (a0, a1) = ((1.0 / nat).powi(2), (1.0 / ratio).sqrt().powi(2));
            ellipk(a0) * ellipk(1.0 - a1) / (ellipk(1.0 - a0) * ellipk(a1))
        }
    }
}

/// `scipy.signal.buttord`, `cheb1ord`, `cheb2ord` and `ellipord`: the lowest order of a filter that
/// loses at most `gpass` dB in the passband and at least `gstop` dB in the stopband, and the edges
/// to give to [`iirfilter`] with it. `wp` and `ws` have one edge each for low- and high-pass, two
/// for band-pass and band-stop, as parts of the Nyquist frequency unless `analog`.
pub fn filter_order(
    kind: OrderKind,
    wp: &[f64],
    ws: &[f64],
    gpass: f64,
    gstop: f64,
    analog: bool,
) -> Result<(usize, Vec<f64>)> {
    if wp.len() != ws.len() || !(1..=2).contains(&wp.len()) {
        return Err(value("wp and ws must have one or two elements each".into()));
    }
    let warp = |w: &f64| if analog { *w } else { (PI * w / 2.0).tan() };
    let mut pass: Vec<f64> = wp.iter().map(warp).collect();
    let stop: Vec<f64> = ws.iter().map(warp).collect();
    let high = wp[0] >= ws[0];
    let band = wp.len() == 2;
    let nats: Vec<f64> = match (band, high) {
        (false, false) => vec![stop[0] / pass[0]],
        (false, true) => vec![pass[0] / stop[0]],
        // Band-stop: the passband edges that need the lowest order.
        (true, false) => {
            let (p, s) = ([pass[0], pass[1]], [stop[0], stop[1]]);
            let best = |ind: usize, low: f64, high: f64| -> Result<f64> {
                let mut f = |w: f64| Ok(band_stop_obj(w, ind, p, s, gpass, gstop, kind));
                Ok(bounded(&mut f, low, high, 1e-5, 500)?.x)
            };
            pass = vec![best(0, p[0], s[0] - 1e-12)?, best(1, s[1] + 1e-12, p[1])?];
            stop.iter()
                .map(|s| s * (pass[0] - pass[1]) / (s * s - pass[0] * pass[1]))
                .collect()
        }
        (true, true) => stop
            .iter()
            .map(|s| (s * s - pass[0] * pass[1]) / (s * (pass[0] - pass[1])))
            .collect(),
    };
    let nat = nats.iter().map(|n| n.abs()).fold(f64::INFINITY, f64::min);
    let (gs, gp) = (10f64.powf(0.1 * gstop.abs()), 10f64.powf(0.1 * gpass.abs()));
    let ratio = (gs - 1.0) / (gp - 1.0);
    let whole = |x: f64| -> Result<usize> {
        if !x.is_finite() {
            return Err(value(
                "cannot convert float infinity or NaN to integer".into(),
            ));
        }
        Ok(x.ceil() as usize)
    };
    let mut wn: Vec<f64> = match kind {
        OrderKind::Butterworth => {
            let order = whole(ratio.log10() / (2.0 * nat.log10()))?;
            let w0 = if order == 0 {
                1.0
            } else {
                (gp - 1.0).powf(-1.0 / (2.0 * order as f64))
            };
            let wn = match (band, high) {
                (false, false) => vec![w0 * pass[0]],
                (false, true) => vec![pass[0] / w0],
                (true, false) => {
                    let width = pass[1] - pass[0];
                    let root = (width * width + 4.0 * w0 * w0 * pass[0] * pass[1]).sqrt();
                    let mut wn = vec![
                        ((width + root) / (2.0 * w0)).abs(),
                        ((width - root) / (2.0 * w0)).abs(),
                    ];
                    wn.sort_by(f64::total_cmp);
                    wn
                }
                (true, true) => {
                    let width = pass[1] - pass[0];
                    let mut wn: Vec<f64> = [-w0, w0]
                        .iter()
                        .map(|w| {
                            (-w * width / 2.0
                                + (w * w / 4.0 * width * width + pass[0] * pass[1]).sqrt())
                            .abs()
                        })
                        .collect();
                    wn.sort_by(f64::total_cmp);
                    wn
                }
            };
            return Ok((order, edges(wn, analog)));
        }
        OrderKind::Chebyshev1 => {
            let order = whole(ratio.sqrt().acosh() / nat.acosh())?;
            return Ok((order, edges(pass, analog)));
        }
        OrderKind::Elliptic => {
            let a1 = pow10m1(0.1 * gpass) / pow10m1(0.1 * gstop);
            let a0 = 1.0 / (nat * nat);
            let order = whole(ellipk(a0) * ellipkm1(a1) / (ellipkm1(a0) * ellipk(a1)))?;
            return Ok((order, edges(pass, analog)));
        }
        OrderKind::Chebyshev2 => pass,
    };
    let v = ratio.sqrt().acosh();
    let order = whole(v / nat.acosh())?;
    let freq = 1.0 / (v / order as f64).cosh();
    wn = match (band, high) {
        (false, false) => vec![wn[0] / freq],
        (false, true) => vec![wn[0] * freq],
        (true, false) => {
            let w = freq / 2.0 * (wn[0] - wn[1])
                + (freq * freq * (wn[1] - wn[0]).powi(2) / 4.0 + wn[1] * wn[0]).sqrt();
            vec![w, wn[1] * wn[0] / w]
        }
        (true, true) => {
            let w = 1.0 / (2.0 * freq) * (wn[0] - wn[1])
                + ((wn[1] - wn[0]).powi(2) / (4.0 * freq * freq) + wn[1] * wn[0]).sqrt();
            vec![w, wn[0] * wn[1] / w]
        }
    };
    Ok((order, edges(wn, analog)))
}

/// Digital edges back from the analog ones.
fn edges(wn: Vec<f64>, analog: bool) -> Vec<f64> {
    if analog {
        return wn;
    }
    wn.into_iter().map(|w| w.atan() * 2.0 / PI).collect()
}

/// `scipy.signal.iirnotch` (`peak` false) and `iirpeak`: a second-order filter that removes or
/// keeps the frequency `w0`, a part of the Nyquist frequency, with the quality `q`.
pub fn iirnotch(w0: f64, q: f64, peak: bool) -> Result<Tf> {
    if !(0.0..=1.0).contains(&w0) {
        return Err(value("w0 should be such that 0 < w0 < 1".into()));
    }
    let bw = w0 / q * PI;
    let w0 = w0 * PI;
    let beta = (bw / 2.0).tan();
    let gain = 1.0 / (1.0 + beta);
    let b = match peak {
        false => vec![gain, gain * -2.0 * w0.cos(), gain],
        true => vec![1.0 - gain, 0.0, -(1.0 - gain)],
    };
    Ok(Tf {
        b: vector(b)?,
        a: vector(vec![1.0, -2.0 * gain * w0.cos(), 2.0 * gain - 1.0])?,
    })
}

/// `scipy.signal.iircomb`: notches, or peaks, at the multiples of the frequency `fs / n`, with the
/// quality `q` at the first. `w0` is `2 pi / n` radians per sample. With `pass_zero`, the notch
/// filter passes the frequency 0 and the peaking filter stops it.
pub fn iircomb(n: usize, w0: f64, q: f64, peak: bool, pass_zero: bool) -> Result<Tf> {
    if n == 0 {
        return Err(value("the order of a comb filter must not be 0".into()));
    }
    let delta = w0 / q;
    let (g0, g) = if peak { (0.0, 1.0) } else { (1.0, 0.0) };
    let beta = (n as f64 * delta / 4.0).tan();
    let ax = (1.0 - beta) / (1.0 + beta);
    let bx = (g0 + g * beta) / (1.0 + beta);
    let cx = (g0 - g * beta) / (1.0 + beta);
    let sign = if peak == pass_zero { -1.0 } else { 1.0 };
    let (mut b, mut a) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    b[0] = bx;
    b[n] = sign * cx;
    a[0] = 1.0;
    a[n] = sign * ax;
    Ok(Tf {
        b: vector(b)?,
        a: vector(a)?,
    })
}

/// The equivalent rectangular bandwidth of the ear at `hz`.
fn erb(hz: f64) -> f64 {
    hz / 9.26449 + 24.7
}

/// `scipy.signal.gammatone` with `ftype="fir"`: `numtaps` samples of a gammatone of the given
/// order about `freq` Hz, at the sample rate `fs`.
pub fn gammatone_fir(freq: f64, order: usize, numtaps: usize, fs: f64) -> Result<Tf> {
    if !(1..=24).contains(&order) {
        return Err(value("Invalid order: order must be > 0 and <= 24.".into()));
    }
    let bw = 1.019 * erb(freq);
    let factorial: f64 = (1..order).map(|k| k as f64).product();
    let scale = 2.0 * (2.0 * PI * bw).powi(order as i32) / factorial / fs;
    let b = (0..numtaps)
        .map(|i| {
            let t = i as f64 / fs;
            t.powi(order as i32 - 1)
                * (-2.0 * PI * bw * t).exp()
                * (2.0 * PI * freq * t).cos()
                * scale
        })
        .collect();
    Ok(Tf {
        b: vector(b)?,
        a: vector(vec![1.0])?,
    })
}

/// `scipy.signal.gammatone` with `ftype="iir"`: Slaney's filter of order 8 about `freq` Hz, at the
/// sample rate `fs`.
pub fn gammatone_iir(freq: f64, fs: f64) -> Result<Tf> {
    let t = 1.0 / fs;
    let bw = 2.0 * PI * 1.019 * erb(freq);
    let fr = 2.0 * freq * PI * t;
    let bwt = bw * t;
    let g1 = -2.0 * c64::new(0.0, 2.0 * fr).exp() * t;
    let g2 = 2.0 * c64::new(-bwt, fr).exp() * t;
    let root = 2f64.powf(1.5);
    let g3 = (3.0 + root).sqrt() * fr.sin();
    let g4 = (3.0 - root).sqrt() * fr.sin();
    let g5 = c64::new(0.0, 2.0 * fr).exp();
    let cos = fr.cos();
    let mut g = prod([-g4, g4, -g3, g3].into_iter().map(|d| g1 + g2 * (cos + d)));
    let den = -2.0 / (2.0 * bwt).exp() - 2.0 * g5 + 2.0 * (1.0 + g5) / bwt.exp();
    g /= den * den * den * den;
    let g = g.norm();
    let exp = |n: f64| (n * bw * t).exp();
    let c = |n: f64| (n * fr).cos();
    let t4 = t * t * t * t;
    let b = vec![
        t4 / g,
        -4.0 * t4 * c(1.0) / exp(1.0) / g,
        6.0 * t4 * c(2.0) / exp(2.0) / g,
        -4.0 * t4 * c(3.0) / exp(3.0) / g,
        t4 * c(4.0) / exp(4.0) / g,
    ];
    let a = vec![
        1.0,
        -8.0 * c(1.0) / exp(1.0),
        4.0 * (4.0 + 3.0 * c(2.0)) / exp(2.0),
        -8.0 * (6.0 * c(1.0) + c(3.0)) / exp(3.0),
        2.0 * (18.0 + 16.0 * c(2.0) + c(4.0)) / exp(4.0),
        -8.0 * (6.0 * c(1.0) + c(3.0)) / exp(5.0),
        4.0 * (4.0 + 3.0 * c(2.0)) / exp(6.0),
        -8.0 * c(1.0) / exp(7.0),
        exp(-8.0),
    ];
    Ok(Tf {
        b: vector(b)?,
        a: vector(a)?,
    })
}
