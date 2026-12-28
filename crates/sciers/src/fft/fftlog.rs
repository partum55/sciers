//! The fast Hankel transform of Talman and Hamilton (FFTLog), after `scipy/fft/_fftlog_backend.py`.

use std::f64::consts::{LN_2, PI};

use faer::c64;
use numers::fft::{Norm, irfft, rfft};
use numers::{Array, Complex, DType, Error, Result};

use crate::field::{load, work_dtype};
use crate::par::for_each;
use crate::special::poch;

/// `log(gamma(z))`, on a branch that is not always the principal one, which no caller here can
/// tell. NaN at the poles.
fn loggamma(mut z: c64) -> c64 {
    if z.im == 0.0 && z.re <= 0.0 && z.re == z.re.floor() {
        return c64::new(f64::NAN, f64::NAN);
    }
    if z.re < -10.0 {
        // Reflection, with the logarithm of the sine taken so that it does not overflow.
        let up = if z.im < 0.0 { z.conj() } else { z };
        let x = up.re.rem_euclid(2.0);
        let turn = c64::new(-2.0 * PI * up.im, 2.0 * PI * x).exp();
        let mut sine = c64::new(PI * up.im, -PI * x) + (c64::new(0.0, 0.5) * (1.0 - turn)).ln();
        if z.im < 0.0 {
            sine = sine.conj();
        }
        return PI.ln() - sine - loggamma(1.0 - z);
    }
    // Stirling's series, after the recurrence has taken `z` far enough to the right.
    let mut below = c64::new(0.0, 0.0);
    while z.re < 10.0 {
        below += z.ln();
        z.re += 1.0;
    }
    const B: [f64; 7] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360360.0,
        1.0 / 156.0,
    ];
    let w = z.inv();
    let w2 = w * w;
    let series = B.iter().rev().fold(c64::new(0.0, 0.0), |s, &b| s * w2 + b) * w;
    (z - 0.5) * z.ln() - z + 0.5 * (2.0 * PI).ln() + series - below
}

/// The first coefficient, `2^bias * gamma(xp) / gamma(xm)`.
fn first(mu: f64, bias: f64) -> f64 {
    let (xp, xm) = ((mu + 1.0 + bias) / 2.0, (mu + 1.0 - bias) / 2.0);
    let (p, m) = (loggamma(c64::new(xp, 0.0)), loggamma(c64::new(xm, 0.0)));
    let u = c64::new(p.re - m.re + LN_2 * bias, p.im + m.im).exp().re;
    if u.is_finite() {
        u
    } else {
        // `poch` takes care of the poles.
        bias.exp2() * poch(xm, xp - xm)
    }
}

/// Whether [`fht`], or [`ifht`] if `inverse`, is singular for this order and bias. The first
/// coefficient is then left out, which may still give the right result; another bias avoids it.
pub fn fht_is_singular(mu: f64, bias: f64, inverse: bool) -> bool {
    let u = first(mu, bias);
    if inverse { u == 0.0 } else { u.is_infinite() }
}

/// The offset near `initial` of the logarithmic spacing of the output of [`fht`] that rings least.
pub fn fhtoffset(dln: f64, mu: f64, initial: f64, bias: f64) -> f64 {
    let y = PI / (2.0 * dln);
    let zp = loggamma(c64::new((mu + 1.0 + bias) / 2.0, y));
    let zm = loggamma(c64::new((mu + 1.0 - bias) / 2.0, y));
    let arg = (LN_2 - initial) / dln + (zp.im + zm.im) / PI;
    initial + (arg - arg.round_ties_even()) * dln
}

fn transform(a: &Array, dln: f64, mu: f64, offset: f64, bias: f64, inverse: bool) -> Result<Array> {
    let dtype = work_dtype(&[a])?;
    if matches!(dtype, DType::C64 | DType::C128) {
        return Err(Error::Type("x must be a real sequence".into()));
    }
    let Some(&n) = a.shape().last() else {
        return Err(Error::AxisOutOfRange { axis: 0, ndim: 0 });
    };
    if n == 0 {
        return Err(Error::InvalidValue);
    }
    let mut x = load::<f64>(a, a.shape())?;
    let centre = (n - 1) as f64 / 2.0;
    let power: Vec<f64> = (0..n).map(|j| (j as f64 - centre) * dln).collect();
    if bias != 0.0 {
        for lane in x.chunks_exact_mut(n) {
            for (x, &p) in lane.iter_mut().zip(&power) {
                *x *= if inverse {
                    (bias * (p + offset)).exp()
                } else {
                    (-bias * p).exp()
                };
            }
        }
    }

    // u_m = (kr)^(-i 2 pi m / (n dln)) U_mu(bias + i 2 pi m / (n dln)),
    // with U_mu(x) = 2^x gamma((mu + 1 + x) / 2) / gamma((mu + 1 - x) / 2).
    let (xp, xm) = ((mu + 1.0 + bias) / 2.0, (mu + 1.0 - bias) / 2.0);
    let mut u = vec![c64::new(0.0, 0.0); n / 2 + 1];
    let coefficient = |m: usize| {
        let y = PI * m as f64 / (n as f64 * dln);
        let v = loggamma(c64::new(xm, y));
        let w = if xm == xp {
            v
        } else {
            loggamma(c64::new(xp, y))
        };
        let re = w.re - v.re + LN_2 * bias;
        let im = w.im + v.im + 2.0 * y * (LN_2 - offset);
        c64::new(re, im).exp()
    };
    // A logarithm takes as long as some 100 products.
    for_each(u.chunks_mut(256).collect(), n * 100, |i, part| {
        for (j, u) in part.iter_mut().enumerate() {
            *u = coefficient(256 * i + j);
        }
    });
    // The last coefficient of an even length is real.
    if n % 2 == 0 {
        u[n / 2].im = 0.0;
    }
    u[0] = c64::new(first(mu, bias), 0.0);

    let shape = a.shape();
    let half: Vec<usize> = shape[..shape.len() - 1]
        .iter()
        .copied()
        .chain([n / 2 + 1])
        .collect();
    let spectrum = rfft(&Array::from_vec(x, shape)?, None, -1, Norm::Backward)?;
    let spectrum = spectrum.to_vec::<Complex<f64>>().expect("of f64");
    let spectrum: Vec<Complex<f64>> = spectrum
        .into_iter()
        .zip(u.iter().cycle())
        .map(|(z, &u)| {
            let z = c64::new(z.re, z.im);
            // A singular coefficient is infinite for the transform or zero for the inverse.
            let z = if u.re.is_infinite() || (inverse && u == c64::new(0.0, 0.0)) {
                c64::new(0.0, 0.0)
            } else if inverse {
                z / u.conj()
            } else {
                z * u
            };
            Complex { re: z.re, im: z.im }
        })
        .collect();
    let out = irfft(
        &Array::from_vec(spectrum, &half)?,
        Some(n),
        -1,
        Norm::Backward,
    )?;
    let mut y = out.to_vec::<f64>().expect("of f64");
    for lane in y.chunks_exact_mut(n) {
        lane.reverse();
        if bias != 0.0 {
            for (y, &p) in lane.iter_mut().zip(&power) {
                *y *= if inverse {
                    (bias * p).exp()
                } else {
                    (-bias * (p + offset)).exp()
                };
            }
        }
    }
    let y = Array::from_vec(y, shape)?;
    // As SciPy: a bias, which is in double precision, lifts `f32`.
    if dtype == DType::F32 && bias == 0.0 {
        y.astype(DType::F32)
    } else {
        Ok(y)
    }
}

/// The fast Hankel transform of order `mu` along the last axis of `a`, a periodic sequence that is
/// spaced by `dln` in the logarithm. `offset` shifts the logarithm of the output's spacing, and
/// `bias` is the exponent of a power law that is taken out before and put back after.
///
/// See [`fht_is_singular`] and [`fhtoffset`].
pub fn fht(a: &Array, dln: f64, mu: f64, offset: f64, bias: f64) -> Result<Array> {
    transform(a, dln, mu, offset, bias, false)
}

/// The inverse of [`fht`].
pub fn ifht(a: &Array, dln: f64, mu: f64, offset: f64, bias: f64) -> Result<Array> {
    transform(a, dln, mu, offset, bias, true)
}
