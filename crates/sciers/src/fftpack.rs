//! `scipy.fftpack` where it is not `scipy.fft`: transforms of real numbers in FFTPACK's order, and
//! pseudo-differential operators on periodic sequences. For the rest use [`crate::fft`].
//!
//! ```
//! use sciers::{Array, fftpack};
//!
//! let x = Array::from_vec(vec![1.0, 2.0, 4.0, 8.0], &[4])?;
//! let y = fftpack::rfft(&x, None, -1)?.to_vec::<f64>().unwrap();
//! let expected = [15.0, -3.0, 6.0, -5.0];
//! assert!(y.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-12));
//! # Ok::<(), sciers::Error>(())
//! ```

use std::f64::consts::PI;

use faer::c64;
use numers::complex::{imag, real};
use numers::fft::{Norm, irfft as inverse, rfft as forward};
use numers::shape::concatenate;
use numers::{Array, Complex, DType, Error, Order, Result};

use crate::field::{load, work_dtype};

/// `x` in the precision of its transform, with `axis` last, and the length of that axis.
fn lanes(x: &Array, axis: isize) -> Result<(Array, usize)> {
    let dtype = work_dtype(&[x])?;
    if dtype.is_complex() {
        return Err(Error::Type("x must be a real sequence".into()));
    }
    let x = x.astype(dtype)?.moveaxis(&[axis], &[-1])?;
    let len = x.shape()[x.ndim() - 1];
    Ok((x, len))
}

/// `x` in row-major order, without a copy if it is.
fn contiguous(x: Array) -> Array {
    if x.is_c_contiguous() {
        x
    } else {
        x.copy(Order::C)
    }
}

/// Zeros of the shape of `x`, but for `len` along the last axis.
fn zeros(x: &Array, len: usize) -> Result<Array> {
    let mut shape = x.shape().to_vec();
    shape[x.ndim() - 1] = len;
    Array::zeros(x.dtype(), &shape, Order::C)
}

/// The discrete Fourier transform of real numbers along `axis`, cut or padded with zeros to `n`, as
/// `n` real numbers: the term of frequency 0, then the real and imaginary parts of those of
/// frequencies 1, 2, ..., and last, if `n` is even, the real term of frequency `n / 2`.
pub fn rfft(x: &Array, n: Option<usize>, axis: isize) -> Result<Array> {
    let (x, len) = lanes(x, axis)?;
    let n = n.unwrap_or(len);
    if x.is_empty() && n > 0 {
        return zeros(&x, n)?.moveaxis(&[-1], &[axis]);
    }
    let y = forward(&x, Some(n), -1, Norm::Backward)?;
    let y = contiguous(y).view_as(x.dtype())?;
    // The imaginary parts that are always zero are left out: the second number, and for an even
    // `n` the last.
    let last = y.ndim() - 1;
    let parts = [y.slice(last, 0, 1, 1)?, y.slice(last, 2, 1, n - 1)?];
    let y = concatenate(&[&parts[0], &parts[1]], Some(-1))?;
    Ok(contiguous(y.moveaxis(&[-1], &[axis])?))
}

/// The inverse of [`rfft`]. It is `x` in that order that is cut or padded with zeros to `n`.
pub fn irfft(x: &Array, n: Option<usize>, axis: isize) -> Result<Array> {
    let (x, len) = lanes(x, axis)?;
    let n = n.unwrap_or(len);
    let last = x.ndim() - 1;
    let kept = len.min(n);
    let (first, rest) = (kept.min(1), kept.saturating_sub(1));
    let y = concatenate(
        &[
            &x.slice(last, 0, 1, first)?,
            &zeros(&x, 2 - first)?,
            &x.slice(last, first, 1, rest)?,
            &zeros(&x, 2 * (n / 2) - rest)?,
        ],
        Some(-1),
    )?;
    let dtype = match x.dtype() {
        DType::F32 => DType::C64,
        _ => DType::C128,
    };
    let y = contiguous(y).view_as(dtype)?;
    let y = inverse(&y, Some(n), -1, Norm::Backward)?;
    Ok(contiguous(y.moveaxis(&[-1], &[axis])?))
}

/// The frequencies of the terms of [`rfft`] of `n` numbers spaced by `d`.
pub fn rfftfreq(n: usize, d: f64) -> Result<Array> {
    let mut f = Vec::new();
    f.try_reserve_exact(n)
        .map_err(|e| Error::Memory(e.to_string()))?;
    f.extend((1..=n).map(|k| (k / 2) as f64 / (n as f64 * d)));
    Array::from_vec(f, &[n])
}

/// The sequence whose Fourier coefficients are `zero` times that of `x` at frequency 0, and at each
/// frequency `k > 0` what `f` makes of `k` and the coefficient. `nyquist` keeps that of frequency
/// `n / 2` of an even `n`, which is otherwise zero. A complex `x` is taken as two real sequences.
fn multiply(
    x: &Array,
    zero: f64,
    nyquist: bool,
    f: impl Fn(f64, c64) -> c64 + Copy,
) -> Result<Array> {
    if x.ndim() != 1 {
        return Err(Error::Value("x must be a 1-dimensional array".into()));
    }
    if work_dtype(&[x])?.is_complex() {
        let part = |x: Array| load::<f64>(&multiply(&x, zero, nyquist, f)?, x.shape());
        let (re, im) = (part(real(x)?)?, part(imag(x)?)?);
        let z = re.into_iter().zip(im).map(|(re, im)| Complex { re, im });
        return Array::from_vec(z.collect(), x.shape());
    }
    let n = x.shape()[0];
    if n == 0 {
        return Err(Error::Value(
            "invalid number of data points (0) specified".into(),
        ));
    }
    let y = forward(&x.astype(DType::F64)?, None, -1, Norm::Backward)?;
    let mut y = y.to_vec::<Complex<f64>>().expect("a transform of f64");
    y[0].re *= zero;
    for (k, y) in y.iter_mut().enumerate().skip(1) {
        let z = f(k as f64, c64::new(y.re, y.im));
        *y = Complex { re: z.re, im: z.im };
    }
    if n % 2 == 0 {
        let last = &mut y[n / 2];
        last.im = 0.0;
        if !nyquist {
            last.re = 0.0;
        }
    }
    let len = y.len();
    inverse(&Array::from_vec(y, &[len])?, Some(n), -1, Norm::Backward)
}

/// `i^turns * w * z`.
fn turned(z: c64, turns: i64, w: f64) -> c64 {
    match turns.rem_euclid(4) {
        0 => c64::new(z.re * w, z.im * w),
        1 => c64::new(-z.im * w, z.re * w),
        2 => c64::new(-z.re * w, -z.im * w),
        _ => c64::new(z.im * w, -z.re * w),
    }
}

/// The angular frequency of one oscillation per `period`.
fn angular(period: f64) -> Result<f64> {
    if period == 0.0 {
        return Err(Error::Value("period must not be 0".into()));
    }
    Ok(2.0 * PI / period)
}

/// The derivative of `order` of a sequence of the given period, or its integral if `order` is
/// negative: coefficients times `(2 pi i k / period)^order`, 0 at `k = 0`. The term of
/// frequency `n / 2` is dropped. Order 0 changes nothing.
pub fn diff(x: &Array, order: i64, period: f64) -> Result<Array> {
    if order == 0 {
        return Ok(x.clone());
    }
    let c = angular(period)?;
    multiply(x, 0.0, false, |k, z| {
        let w = match i32::try_from(order) {
            Ok(order) => (c * k).powi(order),
            Err(_) => (c * k).powf(order as f64),
        };
        turned(z, order, w)
    })
}

/// The Tilbert transform: coefficients times `i coth(2 pi k h / period)`, 0 at `k = 0`.
pub fn tilbert(x: &Array, h: f64, period: f64) -> Result<Array> {
    let h = h * angular(period)?;
    multiply(x, 0.0, false, |k, z| turned(z, 1, 1.0 / (h * k).tanh()))
}

/// The inverse of [`tilbert`]: coefficients times `-i tanh(2 pi k h / period)`.
pub fn itilbert(x: &Array, h: f64, period: f64) -> Result<Array> {
    let h = h * angular(period)?;
    multiply(x, 0.0, false, |k, z| turned(z, 3, (h * k).tanh()))
}

/// The Hilbert transform: coefficients times `i`, 0 at `k = 0`.
pub fn hilbert(x: &Array) -> Result<Array> {
    multiply(x, 0.0, false, |_, z| turned(z, 1, 1.0))
}

/// The inverse of [`hilbert`].
pub fn ihilbert(x: &Array) -> Result<Array> {
    multiply(x, 0.0, false, |_, z| turned(z, 3, 1.0))
}

/// `sinh(x)` or `cosh(x)` over `exp(|x|) / 2`.
fn scaled(x: f64, sinh: bool) -> f64 {
    if sinh {
        -(-2.0 * x.abs()).exp_m1() * x.signum()
    } else {
        1.0 + (-2.0 * x.abs()).exp()
    }
}

/// A hyperbolic function of `a` over one of `b`, also where both overflow.
fn ratio(a: (f64, bool), b: (f64, bool)) -> f64 {
    (a.0.abs() - b.0.abs()).exp() * (scaled(a.0, a.1) / scaled(b.0, b.1))
}

macro_rules! pseudo {
    ($name:ident, $numerator:literal, $denominator:literal, $turns:literal, $doc:literal,
     $zero:expr) => {
        #[doc = $doc]
        ///
        /// `a` and `b` stand for `2 pi k a / period` and `2 pi k b / period`.
        pub fn $name(x: &Array, a: f64, b: f64, period: f64) -> Result<Array> {
            let c = angular(period)?;
            let (a, b) = (a * c, b * c);
            let zero: fn(f64, f64) -> f64 = $zero;
            multiply(x, zero(a, b), $turns == 0, |k, z| {
                let w = ratio((a * k, $numerator), (b * k, $denominator));
                turned(z, $turns, w)
            })
        }
    };
}

pseudo!(
    cs_diff,
    false,
    true,
    3,
    "Coefficients times `-i cosh(a) / sinh(b)`, 0 at `k = 0`.",
    |_, _| 0.0
);
pseudo!(
    sc_diff,
    true,
    false,
    1,
    "Coefficients times `i sinh(a) / cosh(b)`, 0 at `k = 0`.",
    |_, _| 0.0
);
pseudo!(
    ss_diff,
    true,
    true,
    0,
    "Coefficients times `sinh(a) / sinh(b)`, `a / b` at `k = 0`.",
    |a, b| a / b
);
pseudo!(
    cc_diff,
    false,
    false,
    0,
    "Coefficients times `cosh(a) / cosh(b)`.",
    |_, _| 1.0
);

/// `x(u + a)` for the sequence `x(u)`: coefficients times `exp(2 pi i k a / period)`.
pub fn shift(x: &Array, a: f64, period: f64) -> Result<Array> {
    let a = a * angular(period)?;
    multiply(x, 1.0, true, |k, z| z * c64::cis(a * k))
}
