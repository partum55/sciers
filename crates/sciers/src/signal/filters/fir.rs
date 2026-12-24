//! The design of FIR filters: windows, frequency sampling, least squares and minimum phase.
//!
//! Follows `scipy/signal/_fir_filter_design.py`.

use std::f64::consts::PI;

use faer::c64;
use numers::fft::{Norm, fft, ifft, irfft};
use numers::{Array, Result};

use super::{complex, cvector, real, value, vector};
use crate::linalg::{SolveOptions, Structure, lstsq, solve_with};

/// `scipy.signal.kaiser_beta`: the `beta` of a Kaiser window for an attenuation of `a` dB.
pub fn kaiser_beta(a: f64) -> f64 {
    if a > 50.0 {
        0.1102 * (a - 8.7)
    } else if a > 21.0 {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    } else {
        0.0
    }
}

/// `scipy.signal.kaiser_atten`: the attenuation in dB of a Kaiser filter of `numtaps` taps whose
/// transition is `width` parts of the Nyquist frequency wide.
pub fn kaiser_atten(numtaps: usize, width: f64) -> f64 {
    2.285 * (numtaps as f64 - 1.0) * PI * width + 7.95
}

/// `scipy.signal.kaiserord`: the number of taps and the `beta` of a Kaiser filter with at most
/// `ripple` dB of ripple and a transition `width` parts of the Nyquist frequency wide.
pub fn kaiserord(ripple: f64, width: f64) -> Result<(usize, f64)> {
    let a = ripple.abs();
    if a < 8.0 {
        return Err(value(format!(
            "Requested maximum ripple attenuation {a:.6} is too small for the Kaiser formula."
        )));
    }
    let numtaps = (a - 7.95) / 2.285 / (PI * width) + 1.0;
    Ok((numtaps.ceil() as usize, kaiser_beta(a)))
}

/// `sin(pi x) / (pi x)`.
fn sinc(x: f64) -> f64 {
    let y = PI * if x == 0.0 { 1.0e-20 } else { x };
    y.sin() / y
}

/// `scipy.signal.firwin` with the window already made: the taps, as many as `window` has, of a
/// linear phase filter that passes and stops bands in turn at the frequencies `cutoff`, as parts of
/// the Nyquist frequency. `pass_zero` passes the frequency 0. With `scale`, the gain at the middle
/// of the first passband is 1.
pub fn firwin(window: &Array, cutoff: &[f64], pass_zero: bool, scale: bool) -> Result<Array> {
    let window = real(window)?;
    let numtaps = window.len();
    if cutoff.is_empty() {
        return Err(value("At least one cutoff frequency must be given.".into()));
    }
    if cutoff.iter().any(|&c| c <= 0.0 || c >= 1.0) {
        return Err(value(
            "Invalid cutoff frequency: frequencies must be greater than 0 and less than fs/2."
                .into(),
        ));
    }
    if cutoff.windows(2).any(|c| c[1] <= c[0]) {
        return Err(value(
            "Invalid cutoff frequencies: the frequencies must be strictly increasing.".into(),
        ));
    }
    let pass_nyquist = cutoff.len().is_multiple_of(2) == pass_zero;
    if pass_nyquist && numtaps.is_multiple_of(2) {
        return Err(value(
            "A filter with an even number of coefficients must have zero response at the Nyquist \
             frequency."
                .into(),
        ));
    }
    let mut edges = Vec::with_capacity(cutoff.len() + 2);
    if pass_zero {
        edges.push(0.0);
    }
    edges.extend_from_slice(cutoff);
    if pass_nyquist {
        edges.push(1.0);
    }
    let alpha = 0.5 * (numtaps as f64 - 1.0);
    let mut h: Vec<f64> = (0..numtaps)
        .map(|i| {
            let m = i as f64 - alpha;
            let mut sum = 0.0;
            for band in edges.as_chunks::<2>().0 {
                sum += band[1] * sinc(band[1] * m);
                sum -= band[0] * sinc(band[0] * m);
            }
            sum * window[i]
        })
        .collect();
    if scale {
        let (left, right) = (edges[0], edges[1]);
        let at = if left == 0.0 {
            0.0
        } else if right == 1.0 {
            1.0
        } else {
            0.5 * (left + right)
        };
        let gain: f64 = h
            .iter()
            .enumerate()
            .map(|(i, h)| h * (PI * (i as f64 - alpha) * at).cos())
            .sum();
        h.iter_mut().for_each(|h| *h /= gain);
    }
    vector(h)
}

/// Linear interpolation of the points `(xp, fp)`, `xp` not decreasing, at `x`, as `numpy.interp`.
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let j = xp.partition_point(|&p| p <= x);
    if j == 0 {
        return fp[0];
    }
    if j == xp.len() {
        return fp[j - 1];
    }
    let slope = (fp[j] - fp[j - 1]) / (xp[j] - xp[j - 1]);
    slope * (x - xp[j - 1]) + fp[j - 1]
}

/// `scipy.signal.firwin2` with its checks done: `numtaps` taps of a filter with the gains `gain`
/// at the increasing frequencies `freq` from 0 to `nyquist`, and linear between them, sampled at
/// `nfreqs` points, then multiplied by `window`.
pub fn firwin2(
    numtaps: usize,
    freq: &Array,
    gain: &Array,
    nfreqs: usize,
    window: Option<&Array>,
    antisymmetric: bool,
    nyquist: f64,
) -> Result<Array> {
    let (freq, gain) = (real(freq)?, real(gain)?);
    if freq.len() != gain.len() || freq.is_empty() || nfreqs < 2 {
        return Err(value("freq and gain must be of same length.".into()));
    }
    let spectrum: Vec<c64> = (0..nfreqs)
        .map(|i| {
            let x = if i + 1 == nfreqs {
                nyquist
            } else {
                i as f64 * (nyquist / (nfreqs - 1) as f64)
            };
            let phase = -(numtaps as f64 - 1.0) / 2.0 * PI * x / nyquist;
            let mut shift = c64::new(0.0, phase).exp();
            if antisymmetric {
                shift *= c64::new(0.0, 1.0);
            }
            shift * interp(x, &freq, &gain)
        })
        .collect();
    let full = real(&irfft(&cvector(spectrum)?, None, -1, Norm::Backward)?)?;
    if numtaps > full.len() {
        return Err(value("nfreqs is too small for numtaps".into()));
    }
    let mut out = full[..numtaps].to_vec();
    if let Some(window) = window {
        out.iter_mut().zip(real(window)?).for_each(|(o, w)| *o *= w);
    }
    if antisymmetric && numtaps % 2 == 1 {
        out[numtaps / 2] = 0.0;
    }
    vector(out)
}

/// `scipy.signal.firls`: the `numtaps` (odd) taps of the linear phase filter with the least
/// weighted squared error from the gains `desired`, which are linear between the two edges of each
/// band. `bands` and `desired` are `(n, 2)` flattened, the edges as parts of the Nyquist frequency.
pub fn firls(numtaps: usize, bands: &[f64], desired: &[f64], weight: &[f64]) -> Result<Array> {
    if numtaps.is_multiple_of(2) {
        return Err(value("numtaps must be odd and >= 1".into()));
    }
    if !bands.len().is_multiple_of(2)
        || bands.len() != desired.len()
        || weight.len() * 2 != bands.len()
    {
        return Err(value("bands, desired and weight do not match".into()));
    }
    let m = (numtaps - 1) / 2;
    let q: Vec<f64> = (0..numtaps)
        .map(|n| {
            let n = n as f64;
            bands
                .as_chunks::<2>()
                .0
                .iter()
                .zip(weight)
                .map(|(f, w)| (sinc(f[1] * n) * f[1] - sinc(f[0] * n) * f[0]) * w)
                .sum()
        })
        .collect();
    let mut matrix = Vec::with_capacity((m + 1) * (m + 1));
    for i in 0..=m {
        for j in 0..=m {
            // Toeplitz plus Hankel.
            matrix.push(q[i.abs_diff(j)] + q[i + j]);
        }
    }
    let rhs: Vec<f64> = (0..=m)
        .map(|n| {
            let nf = n as f64;
            let mut sum = 0.0;
            for ((f, d), w) in bands
                .as_chunks::<2>()
                .0
                .iter()
                .zip(desired.as_chunks::<2>().0)
                .zip(weight)
            {
                let slope = (d[1] - d[0]) / (f[1] - f[0]);
                let c = d[0] - f[0] * slope;
                let at = |f: f64| {
                    let mut b = f * (slope * f + c) * sinc(f * nf);
                    if n == 0 {
                        b -= slope * f * f / 2.0;
                    } else {
                        b += slope * (nf * PI * f).cos() / (PI * nf).powi(2);
                    }
                    b
                };
                sum += (at(f[1]) - at(f[0])) * w;
            }
            sum
        })
        .collect();
    let matrix = Array::from_vec(matrix, &[m + 1, m + 1])?;
    let rhs = Array::from_vec(rhs, &[m + 1])?;
    let options = SolveOptions {
        structure: Some(Structure::PositiveDefinite),
        ..Default::default()
    };
    // Where the matrix is rank deficient, the solution of the smallest norm.
    let a = match solve_with(&matrix, &rhs, options) {
        Ok(s) if s.ill_conditioned.is_none() => s.x,
        _ => lstsq(&matrix, &rhs, None)?.x,
    };
    let a = real(&a)?;
    let mut h: Vec<f64> = a[1..].iter().rev().copied().collect();
    h.push(2.0 * a[0]);
    h.extend_from_slice(&a[1..]);
    vector(h)
}

/// How [`minimum_phase`] finds the filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseMethod {
    /// Through the logarithm of the magnitude.
    Homomorphic,
    /// Through the Hilbert transform, for equiripple filters.
    Hilbert,
}

/// `scipy.signal.minimum_phase`: a filter of minimum phase with the magnitude response of the
/// linear phase filter `h` (its square root if `half`, of half the length), found with transforms
/// of length `n_fft`.
pub fn minimum_phase(h: &Array, method: PhaseMethod, n_fft: usize, half: bool) -> Result<Array> {
    let h = real(h)?;
    let (n, n_half) = (h.len(), h.len() / 2);
    if n <= 2 || n_fft < n {
        return Err(value("h must be 1-D and at least 2 samples long".into()));
    }
    let transform = |x: Vec<c64>| complex(&fft(&cvector(x)?, Some(n_fft), -1, Norm::Backward)?);
    let back = |x: Vec<c64>| complex(&ifft(&cvector(x)?, None, -1, Norm::Backward)?);
    let spectrum = transform(h.iter().map(|&h| c64::new(h, 0.0)).collect())?;
    let re = |x: f64| c64::new(x, 0.0);
    let out = match method {
        PhaseMethod::Hilbert => {
            let step = 2.0 * PI / n_fft as f64 * n_half as f64;
            let mut mag: Vec<f64> = spectrum
                .iter()
                .enumerate()
                .map(|(i, s)| (s * c64::new(0.0, i as f64 * step).exp()).re)
                .collect();
            let max = mag.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let min = mag.iter().copied().fold(f64::INFINITY, f64::min);
            let (dp, ds) = (max - 1.0, -min);
            let scale = 4.0 / ((1.0 + dp + ds).sqrt() + (1.0 - dp + ds).sqrt()).powi(2);
            mag.iter_mut()
                .for_each(|m| *m = ((*m + ds) * scale).sqrt() + 1e-10);
            // The phase from the Hilbert transform of the logarithm of the magnitude.
            let mut t = back(mag.iter().map(|&m| re(m.ln())).collect())?;
            let mid = n_fft / 2;
            for (i, t) in t.iter_mut().enumerate() {
                let sign = if i >= 1 && i < mid {
                    1.0
                } else if i > mid {
                    -1.0
                } else {
                    0.0
                };
                *t *= sign;
            }
            let phase = transform(t)?;
            back(mag.iter().zip(phase).map(|(&m, p)| p.exp() * m).collect())?
        }
        PhaseMethod::Homomorphic => {
            let mag: Vec<f64> = spectrum.iter().map(|s| s.norm()).collect();
            let smallest = mag
                .iter()
                .copied()
                .filter(|&m| m > 0.0)
                .fold(f64::INFINITY, f64::min);
            // So that the logarithm does not blow up.
            let floor = 1e-7 * smallest;
            let scale = if half { 0.5 } else { 1.0 };
            let mut t = back(mag.iter().map(|&m| re((m + floor).ln() * scale)).collect())?;
            let stop = n_fft / 2;
            for (i, t) in t.iter_mut().enumerate() {
                let win = if i == 0 {
                    1.0
                } else if i < stop {
                    2.0
                } else if i == stop {
                    (1 + n_fft % 2) as f64
                } else {
                    0.0
                };
                *t = re(t.re * win);
            }
            back(transform(t)?.into_iter().map(c64::exp).collect())?
        }
    };
    let n_out = if half { n_half + n % 2 } else { n };
    vector(out[..n_out].iter().map(|v| v.re).collect())
}

/// The two-dimensional filter of circular symmetry (`scipy.signal.firwin_2d` with
/// `circular=True`): the values of the one-dimensional `taps` at the distance from the centre of a
/// grid from -1 to 1 of `rows` by `cols`.
pub fn firwin_2d_circular(taps: &Array, rows: usize, cols: usize) -> Result<Array> {
    let taps = real(taps)?;
    let line = |n: usize, low: f64| -> Vec<f64> {
        let step = (1.0 - low) / n.saturating_sub(1).max(1) as f64;
        (0..n)
            .map(|i| {
                if i + 1 == n && n > 1 {
                    1.0
                } else {
                    low + i as f64 * step
                }
            })
            .collect()
    };
    let radius = line(taps.len(), 0.0);
    let (f1, f2) = (line(rows, -1.0), line(cols, -1.0));
    let mut out = Vec::with_capacity(rows * cols);
    for y in &f2 {
        for x in &f1 {
            out.push(interp(x.hypot(*y), &radius, &taps));
        }
    }
    Array::from_vec(out, &[cols, rows])
}
