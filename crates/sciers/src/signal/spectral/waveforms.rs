//! Waveforms: chirps, sawtooth, square and Gaussian pulses, impulses and maximum length
//! sequences.

use std::f64::consts::PI;

use numers::layout::broadcast_shapes;
use numers::{Array, DType, Error, Result};

use super::reals;
use crate::field::{load, store, work_dtype};
use crate::signal::exp;

/// How the frequency of a [`chirp`] goes from `f0` to `f1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chirp {
    Linear,
    /// A parabola with its vertex at time 0, or with `vertex_zero` false at `t1`.
    Quadratic {
        vertex_zero: bool,
    },
    Logarithmic,
    Hyperbolic,
}

/// `scipy.signal.chirp`: the cosine of a frequency that sweeps from `f0` at time 0 to `f1` at
/// time `t1`, at the times `t`; with `complex` the complex exponential. `phi` is in degrees.
///
/// The result is of double precision, whatever that of `t`, as SciPy's.
#[allow(clippy::too_many_arguments)]
pub fn chirp(
    t: &Array,
    f0: f64,
    t1: f64,
    f1: f64,
    method: Chirp,
    phi: f64,
    complex: bool,
) -> Result<Array> {
    let time = reals(t)?;
    let phase: Box<dyn Fn(f64) -> f64> = match method {
        Chirp::Linear => {
            let beta = (f1 - f0) / t1;
            Box::new(move |t| 2.0 * PI * (f0 * t + 0.5 * beta * t * t))
        }
        Chirp::Quadratic { vertex_zero } => {
            let beta = (f1 - f0) / (t1 * t1);
            match vertex_zero {
                true => Box::new(move |t| 2.0 * PI * (f0 * t + beta * t.powi(3) / 3.0)),
                false => Box::new(move |t| {
                    2.0 * PI * (f1 * t + beta * ((t1 - t).powi(3) - t1.powi(3)) / 3.0)
                }),
            }
        }
        Chirp::Logarithmic => {
            if f0 * f1 <= 0.0 {
                return Err(Error::Value(
                    "For a logarithmic chirp, f0 and f1 must be nonzero and have the same sign."
                        .into(),
                ));
            }
            if f0 == f1 {
                Box::new(move |t| 2.0 * PI * f0 * t)
            } else {
                let beta = t1 / (f1 / f0).ln();
                Box::new(move |t| 2.0 * PI * beta * f0 * ((f1 / f0).powf(t / t1) - 1.0))
            }
        }
        Chirp::Hyperbolic => {
            if f0 == 0.0 || f1 == 0.0 {
                return Err(Error::Value(
                    "For a hyperbolic chirp, f0 and f1 must be nonzero.".into(),
                ));
            }
            if f0 == f1 {
                Box::new(move |t| 2.0 * PI * f0 * t)
            } else {
                let singular = -f1 * t1 / (f0 - f1);
                Box::new(move |t| 2.0 * PI * (-singular * f0) * (1.0 - t / singular).abs().ln())
            }
        }
    };
    let phi = phi * PI / 180.0;
    let angles = time.into_iter().map(|t| phase(t) + phi);
    let shape = t.shape();
    Ok(match complex {
        false => store::<f64>(angles.map(f64::cos).collect(), shape)?,
        true => store(angles.map(faer::c64::cis).collect(), shape)?,
    })
}

/// A waveform of period 2π with a shape parameter `p`, which broadcasts with `t`, in the
/// precision of both. Where `p` is not between 0 and 1 the result is NaN.
macro_rules! periodic {
    ($t:expr, $p:expr, |$m:ident, $w:ident, $pi:ident| $wave:expr) => {{
        let (t, p): (&Array, &Array) = ($t, $p);
        let shape = broadcast_shapes(t.shape(), p.shape())?;
        let shape: &[usize] = &shape;
        macro_rules! compute {
            ($float:ident) => {{
                let time = load::<$float>(t, shape)?;
                let param = load::<$float>(p, shape)?;
                let $pi = std::$float::consts::PI;
                let out = time.into_iter().zip(param).map(|(t, $w)| {
                    if !(0.0..=1.0).contains(&$w) && !$w.is_nan() {
                        return $float::NAN;
                    }
                    let $m = t.rem_euclid(2.0 * $pi);
                    $wave
                });
                store::<$float>(out.collect(), shape)
            }};
        }
        match work_dtype(&[t, p])? {
            DType::F32 => compute!(f32),
            DType::F64 => compute!(f64),
            d => Err(Error::Type(format!("real numbers needed, not {d}"))),
        }
    }};
}

/// `scipy.signal.sawtooth`: rises from -1 to 1 over `width` of each period of 2π, and falls
/// back over the rest.
pub fn sawtooth(t: &Array, width: &Array) -> Result<Array> {
    periodic!(t, width, |m, w, pi| if m < w * 2.0 * pi {
        m / (pi * w) - 1.0
    } else {
        (pi * (w + 1.0) - m) / (pi * (1.0 - w))
    })
}

/// `scipy.signal.square`: 1 for `duty` of each period of 2π, then -1.
pub fn square(t: &Array, duty: &Array) -> Result<Array> {
    periodic!(t, duty, |m, w, pi| if m < w * 2.0 * pi {
        1.0
    } else {
        -1.0
    })
}

/// The decay of the Gaussian envelope that is `bwr` dB down at the edges of the band.
fn decay(fc: f64, bw: f64, bwr: f64) -> Result<f64> {
    if fc < 0.0 {
        return Err(Error::Value(format!(
            "Center frequency (fc={fc:.2}) must be >=0."
        )));
    }
    if bw <= 0.0 {
        return Err(Error::Value(format!(
            "Fractional bandwidth (bw={bw:.2}) must be > 0."
        )));
    }
    if bwr >= 0.0 {
        return Err(Error::Value(format!(
            "Reference level for bandwidth (bwr={bwr:.2}) must be < 0 dB"
        )));
    }
    let reference = 10f64.powf(bwr / 20.0);
    Ok(-(PI * fc * bw).powi(2) / (4.0 * reference.ln()))
}

/// `scipy.signal.gausspulse`: a sinusoid of frequency `fc` in a Gaussian envelope, at the
/// times `t`. Returns the in-phase part, the quadrature part and the envelope.
pub fn gausspulse(t: &Array, fc: f64, bw: f64, bwr: f64) -> Result<(Array, Array, Array)> {
    let ([i, q], envelope) = pulse(t, (fc, bw, bwr), [f64::cos, f64::sin])?;
    Ok((i, q, envelope))
}

/// The in-phase part and the envelope of [`gausspulse`] alone, in half the time.
pub fn gausspulse_in_phase(t: &Array, fc: f64, bw: f64, bwr: f64) -> Result<(Array, Array)> {
    let ([i], envelope) = pulse(t, (fc, bw, bwr), [f64::cos])?;
    Ok((i, envelope))
}

/// The envelope, and the products of each of the `waves` with it.
fn pulse<const N: usize>(
    t: &Array,
    (fc, bw, bwr): (f64, f64, f64),
    waves: [fn(f64) -> f64; N],
) -> Result<([Array; N], Array)> {
    let a = decay(fc, bw, bwr)?;
    let time = reals(t)?;
    let envelope = exp(time.iter().map(|t| -a * t * t).collect())?;
    let envelope = store::<f64>(envelope, t.shape())?;
    let mut parts = waves.map(|_| envelope.clone());
    for (part, wave) in parts.iter_mut().zip(waves) {
        let e = envelope.as_slice::<f64>().expect("a new array of f64");
        let v = e
            .iter()
            .zip(&time)
            .map(|(e, t)| e * wave(2.0 * PI * fc * t));
        *part = store::<f64>(v.collect(), t.shape())?;
    }
    Ok((parts, envelope))
}

/// The time at which the envelope of [`gausspulse`] is `tpr` dB down.
pub fn gausspulse_cutoff(fc: f64, bw: f64, bwr: f64, tpr: f64) -> Result<f64> {
    let a = decay(fc, bw, bwr)?;
    if tpr >= 0.0 {
        return Err(Error::Value(
            "Reference level for time cutoff must be < 0 dB".into(),
        ));
    }
    Ok((-10f64.powf(tpr / 20.0).ln() / a).sqrt())
}

/// `scipy.signal.sweep_poly`: the cosine of a frequency that is the polynomial of the time with
/// these coefficients, the highest power first. `phi` is in degrees.
pub fn sweep_poly(t: &Array, poly: &Array, phi: f64) -> Result<Array> {
    let time = reals(t)?;
    let coefficients = reals(poly)?;
    let n = coefficients.len();
    let integral: Vec<f64> = (coefficients.iter().enumerate())
        .map(|(i, c)| c / (n - i) as f64)
        .collect();
    let phi = phi * (PI / 180.0);
    let out = time.into_iter().map(|t| {
        // The integral has no constant term.
        let value = integral.iter().fold(0.0, |v, c| v * t + c) * t;
        (2.0 * PI * value + phi).cos()
    });
    store::<f64>(out.collect(), t.shape())
}

/// `scipy.signal.unit_impulse`: zeros of `shape` with a 1 at `idx`.
pub fn unit_impulse(shape: &[usize], idx: &[usize]) -> Result<Array> {
    if idx.len() != shape.len() || idx.iter().zip(shape).any(|(i, n)| i >= n) {
        return Err(Error::Index("the impulse is outside the array".into()));
    }
    let len = shape
        .iter()
        .try_fold(1usize, |a, &n| a.checked_mul(n))
        .ok_or(Error::Overflow)?;
    let mut out = vec![0.0; len];
    let at = idx.iter().zip(shape).fold(0, |at, (&i, &n)| at * n + i);
    out[at] = 1.0;
    store::<f64>(out, shape)
}

/// Feedback taps that give a maximum length sequence, for 2 to 32 bits.
const TAPS: [&[usize]; 31] = [
    &[1],
    &[2],
    &[3],
    &[3],
    &[5],
    &[6],
    &[7, 6, 1],
    &[5],
    &[7],
    &[9],
    &[11, 10, 4],
    &[12, 11, 8],
    &[13, 12, 2],
    &[14],
    &[15, 13, 4],
    &[14],
    &[11],
    &[18, 17, 14],
    &[17],
    &[19],
    &[21],
    &[18],
    &[23, 22, 17],
    &[22],
    &[25, 24, 20],
    &[26, 25, 22],
    &[25],
    &[27],
    &[29, 28, 7],
    &[28],
    &[31, 30, 10],
];

/// `scipy.signal.max_len_seq`: `length` bits (by default the period, `2^nbits - 1`) of the
/// shift register of `nbits` bits, and its state afterwards, both of `int8`.
pub fn max_len_seq(
    nbits: usize,
    state: Option<&[bool]>,
    length: Option<usize>,
    taps: Option<&[usize]>,
) -> Result<(Array, Array)> {
    let taps = match taps {
        Some(taps) if !taps.is_empty() && taps.iter().all(|&t| t <= nbits) => {
            let mut taps = taps.to_vec();
            taps.sort_unstable();
            taps.dedup();
            taps
        }
        Some(_) => {
            return Err(Error::Value(
                "taps must be non-empty with values between zero and nbits (inclusive)".into(),
            ));
        }
        None => match nbits.checked_sub(2).and_then(|i| TAPS.get(i)) {
            Some(taps) => taps.to_vec(),
            None => {
                return Err(Error::Value(
                    "nbits must be between 2 and 32 if taps is None".into(),
                ));
            }
        },
    };
    if state.is_some_and(|s| s.len() != nbits) {
        return Err(Error::Value(
            "state must be a 1-D array of size nbits".into(),
        ));
    }
    let mut state: Vec<i8> = match state {
        Some(s) => s.iter().map(|&b| i8::from(b)).collect(),
        None => vec![1; nbits],
    };
    if state.iter().all(|&b| b == 0) {
        return Err(Error::Value("state must not be all zeros".into()));
    }
    let length = match length {
        Some(length) => length,
        None => {
            u32::try_from(nbits)
                .ok()
                .and_then(|n| 1usize.checked_shl(n))
                .ok_or(Error::Overflow)?
                - 1
        }
    };
    let mut seq = Vec::new();
    seq.try_reserve_exact(length).map_err(|_| Error::Overflow)?;
    // The register is a ring that starts at `at`.
    let mut at = 0;
    for _ in 0..length {
        let mut feedback = state[at];
        seq.push(feedback);
        for &tap in &taps {
            feedback ^= state[(tap + at) % nbits];
        }
        state[at] = feedback;
        at = (at + 1) % nbits;
    }
    state.rotate_left(at);
    Ok((
        Array::from_vec(seq, &[length])?,
        Array::from_vec(state, &[nbits])?,
    ))
}
