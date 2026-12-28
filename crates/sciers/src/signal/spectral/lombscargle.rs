//! The generalized Lomb-Scargle periodogram of unevenly sampled data, and the vector strength
//! of events.

use std::f64::consts::PI;

use faer::{Par, c64};
use numers::{Array, DType, Error, Result};
use rayon::prelude::*;

use super::{real_array, reals, vector};
use crate::field::store;
use crate::par;

/// What [`lombscargle`] gives for each frequency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Periodogram {
    /// The power, in the units of `y` squared times the number of samples over 4.
    Power,
    /// The share of the power of the signal, between 0 and 1.
    Normalize,
    /// The complex amplitude of the best fit.
    Amplitude,
}

/// `scipy.signal.lombscargle`: the periodogram of the values `y` at the times `x` for the
/// angular frequencies `freqs`, with the samples weighted by `weights`. With `floating_mean`, a
/// constant offset is fitted at each frequency.
pub fn lombscargle(
    x: &Array,
    y: &Array,
    freqs: &Array,
    weights: Option<&Array>,
    floating_mean: bool,
    normalize: Periodogram,
) -> Result<Array> {
    let (x, y, freqs) = (vector(x)?, vector(y)?, vector(freqs)?);
    let n = x.len();
    let weights = match weights {
        Some(w) => vector(w)?.into_owned(),
        None => vec![1.0; y.len()],
    };
    if n == 0 || y.len() != n || weights.len() != n {
        return Err(Error::Value(
            "Parameters x, y, weights must be 1-D arrays of equal non-zero length!".into(),
        ));
    }
    if freqs.is_empty() {
        return Err(Error::Value(
            "Parameter freqs must be a 1-D array of non-zero length!".into(),
        ));
    }
    let total: f64 = weights.iter().sum();
    if !weights.iter().all(|&w| w >= 0.0) || total <= 0.0 {
        return Err(Error::Value(
            "Parameter weights must have only non-negative entries which sum to a positive value!"
                .into(),
        ));
    }
    let w: Vec<f64> = weights.iter().map(|w| w * (1.0 / total)).collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let wy: Vec<f64> = w.iter().zip(&*y).map(|(w, y)| w * y).collect();
    let mean: f64 = wy.iter().sum::<f64>();
    let mean = if floating_mean { mean } else { 0.0 };
    let square = dot(&wy, &y) - mean * mean;
    const TINY: f64 = f64::EPSILON / 2.0;

    // The fit at one frequency: its complex amplitude, and the power.
    let fit = |f: f64| -> (c64, f64) {
        let (mut cos, mut sin) = (vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            (sin[i], cos[i]) = (f * x[i]).sin_cos();
        }
        let weighted = |a: &[f64], b: &[f64]| (0..n).map(|i| w[i] * a[i] * b[i]).sum::<f64>();
        let mut cc = weighted(&cos, &cos);
        let mut ss = 1.0 - cc;
        let mut cs = weighted(&cos, &sin);
        if floating_mean {
            let (c, s) = (dot(&w, &cos), dot(&w, &sin));
            cc -= c * c;
            ss -= s * s;
            cs -= c * s;
        }
        let tau = 0.5 * (2.0 * cs).atan2(cc - ss);
        for i in 0..n {
            (sin[i], cos[i]) = (f * x[i] - tau).sin_cos();
        }
        let (mut yc, mut ys) = (dot(&wy, &cos), dot(&wy, &sin));
        let mut cc = weighted(&cos, &cos);
        let mut ss = 1.0 - cc;
        if floating_mean {
            let (c, s) = (dot(&w, &cos), dot(&w, &sin));
            yc -= mean * c;
            ys -= mean * s;
            cc -= c * c;
            ss -= s * s;
        }
        // Rounding can leave them at about 0 or below.
        let (cc, ss) = (cc.max(TINY), ss.max(TINY));
        let (a, b) = (yc / cc, ys / ss);
        (c64::new(a, b) * c64::cis(tau), 2.0 * (a * yc + b * ys))
    };
    let work = ((freqs.len() * n) as f64).sqrt() as usize;
    let fits: Vec<(c64, f64)> = par::with(work, |p| match p {
        Par::Seq => freqs.iter().map(|&f| fit(f)).collect(),
        _ => freqs.par_iter().map(|&f| fit(f)).collect(),
    });
    let shape = [freqs.len()];
    let scale = match normalize {
        Periodogram::Amplitude => return store(fits.iter().map(|f| f.0).collect(), &shape),
        Periodogram::Power => n as f64 / 4.0,
        Periodogram::Normalize => 0.5 / square,
    };
    store::<f64>(fits.iter().map(|f| f.1 * scale).collect(), &shape)
}

/// `scipy.signal.vectorstrength`: the strength, between 0 and 1, and the phase of the
/// synchronization of the `events` with each `period`, a number or a 1-dimensional array.
pub fn vectorstrength(events: &Array, period: &Array) -> Result<(Array, Array)> {
    if events.ndim() > 1 {
        return Err(Error::Value(
            "events cannot have dimensions more than 1".into(),
        ));
    }
    if period.ndim() > 1 {
        return Err(Error::Value(
            "period cannot have dimensions more than 1".into(),
        ));
    }
    let (events, periods) = (reals(events)?, reals(period)?);
    if periods.iter().any(|&p| p <= 0.0) {
        return Err(Error::Value("periods must be positive".into()));
    }
    let count = events.len() as f64;
    let (strength, phase): (Vec<f64>, Vec<f64>) = periods
        .iter()
        .map(|&p| {
            let angles = events.iter().map(|e| 2.0 * (PI / p * e));
            let (im, re) = angles.fold((0.0, 0.0), |(im, re), a: f64| {
                let (sin, cos) = a.sin_cos();
                (im + sin, re + cos)
            });
            let (im, re) = (im / count, re / count);
            (re.hypot(im), im.atan2(re))
        })
        .unzip();
    let dtype = match period.dtype() {
        DType::F16 | DType::F32 => DType::F32,
        _ => DType::F64,
    };
    Ok((
        real_array(strength, period.shape(), dtype)?,
        real_array(phase, period.shape(), dtype)?,
    ))
}
