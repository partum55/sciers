//! Window functions: `scipy.signal.windows`.
//!
//! ```
//! use sciers::signal::windows::{Window, get_window};
//!
//! // Periodic, for spectral analysis, and symmetric, for filter design.
//! let periodic = get_window(&Window::Hann, 4, true)?;
//! let symmetric = get_window(&Window::Kaiser(8.0), 5, false)?;
//! assert_eq!(periodic.to_vec::<f64>(), Some(vec![0.0, 0.5, 1.0, 0.5]));
//! assert_eq!(symmetric.shape(), &[5]);
//! # Ok::<(), sciers::Error>(())
//! ```

use std::f64::consts::PI;

use numers::fft::{Norm, fft, irfft, rfft};
use numers::{Array, Complex, DType, Error, Result};

use crate::fft::next_fast_len;
use crate::signal::exp;
use crate::special::i0;

/// A window and its parameters.
#[derive(Clone, Debug, PartialEq)]
pub enum Window {
    Boxcar,
    Triang,
    Parzen,
    Bohman,
    Blackman,
    Nuttall,
    BlackmanHarris,
    FlatTop,
    Bartlett,
    BartHann,
    Hann,
    Hamming,
    Cosine,
    Lanczos,
    /// The fraction of the window inside the cosine tapers.
    Tukey(f64),
    /// The shape `beta`.
    Kaiser(f64),
    /// The shape `beta`. Its length is even and it is symmetric only.
    KaiserBesselDerived(f64),
    /// The standard deviation.
    Gaussian(f64),
    GeneralGaussian {
        p: f64,
        sig: f64,
    },
    /// The coefficient `alpha`.
    GeneralHamming(f64),
    /// The weights of the cosines.
    GeneralCosine(Vec<f64>),
    /// The attenuation of the side lobes in decibels.
    Chebwin(f64),
    /// The center is by default the middle, and can only be given for a periodic window.
    Exponential {
        center: Option<f64>,
        tau: f64,
    },
    Taylor {
        nbar: usize,
        sll: f64,
        norm: bool,
    },
    /// The first discrete prolate spheroidal sequence of this half bandwidth, see [`dpss`].
    Dpss(f64),
}

/// The window of `nx` numbers, periodic if `fftbins`, else symmetric, as `scipy.signal.get_window`.
pub fn get_window(window: &Window, nx: usize, fftbins: bool) -> Result<Array> {
    array(values(window, nx, !fftbins)?)
}

fn array(w: Vec<f64>) -> Result<Array> {
    let n = w.len();
    Array::from_vec(w, &[n])
}

/// `numpy.linspace`.
fn linspace(start: f64, stop: f64, n: usize) -> impl Iterator<Item = f64> {
    let step = (stop - start) / (n as f64 - 1.0);
    (0..n).map(move |i| {
        if i + 1 == n {
            stop
        } else {
            start + i as f64 * step
        }
    })
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

fn cosines(m: usize, a: &[f64]) -> Vec<f64> {
    linspace(-PI, PI, m)
        .map(|f| {
            a.iter()
                .enumerate()
                .map(|(k, a)| a * (k as f64 * f).cos())
                .sum()
        })
        .collect()
}

fn values(window: &Window, m: usize, sym: bool) -> Result<Vec<f64>> {
    match *window {
        Window::KaiserBesselDerived(beta) => return kaiser_bessel_derived(m, beta, sym),
        // These do not even extend a periodic window.
        Window::Tukey(alpha) if alpha <= 0.0 => return Ok(vec![1.0; m]),
        Window::Tukey(alpha) if alpha >= 1.0 => return values(&Window::Hann, m, sym),
        Window::Exponential {
            center: Some(_), ..
        } if sym => {
            return Err(Error::Value("If sym==True, center must be None.".into()));
        }
        Window::Dpss(nw) if m > 1 => return Ok(dpss(m, nw, 1, sym, DpssNorm::Approximate)?.0),
        _ => {}
    }
    if m <= 1 {
        return Ok(vec![1.0; m]);
    }
    let len = m;
    // A periodic window is a symmetric one of one more number, without the last.
    let m = if sym { m } else { m + 1 };
    let mf = m as f64;
    let each = |f: &dyn Fn(f64) -> f64| (0..m).map(|i| f(i as f64)).collect::<Vec<_>>();
    let mid = (mf - 1.0) / 2.0;
    let mut w = match *window {
        Window::Boxcar => vec![1.0; m],
        Window::Triang => {
            let half = |n: usize| {
                if m % 2 == 0 {
                    (2.0 * n as f64 - 1.0) / mf
                } else {
                    2.0 * n as f64 / (mf + 1.0)
                }
            };
            each(&|i| half((i as usize + 1).min(m - i as usize)))
        }
        Window::Parzen => each(&|i| {
            let x = (i - mid).abs() / (mf / 2.0);
            if (i - mid).abs() <= (mf - 1.0) / 4.0 {
                1.0 - 6.0 * x.powi(2) + 6.0 * x.powi(3)
            } else {
                2.0 * (1.0 - x).powi(3)
            }
        }),
        Window::Bohman => linspace(-1.0, 1.0, m)
            .enumerate()
            .map(|(i, x)| {
                let x = x.abs();
                if i == 0 || i == m - 1 {
                    0.0
                } else {
                    (1.0 - x) * (PI * x).cos() + 1.0 / PI * (PI * x).sin()
                }
            })
            .collect(),
        Window::Blackman => cosines(m, &[0.42, 0.50, 0.08]),
        Window::Nuttall => cosines(m, &[0.3635819, 0.4891775, 0.1365995, 0.0106411]),
        Window::BlackmanHarris => cosines(m, &[0.35875, 0.48829, 0.14128, 0.01168]),
        Window::FlatTop => cosines(
            m,
            &[
                0.21557895,
                0.41663158,
                0.277263158,
                0.083578947,
                0.006947368,
            ],
        ),
        Window::Hann => cosines(m, &[0.5, 0.5]),
        Window::Hamming => cosines(m, &[0.54, 1.0 - 0.54]),
        Window::GeneralHamming(alpha) => cosines(m, &[alpha, 1.0 - alpha]),
        Window::GeneralCosine(ref a) => cosines(m, a),
        Window::Bartlett => each(&|i| {
            if i <= mid {
                2.0 * i / (mf - 1.0)
            } else {
                2.0 - 2.0 * i / (mf - 1.0)
            }
        }),
        Window::BartHann => each(&|i| {
            let x = (i / (mf - 1.0) - 0.5).abs();
            0.62 - 0.48 * x + 0.38 * (2.0 * PI * x).cos()
        }),
        Window::Cosine => each(&|i| (PI / mf * (i + 0.5)).sin()),
        Window::Lanczos => each(&|i| {
            // The right half, mirrored.
            let i = i.max(mf - 1.0 - i);
            sinc(2.0 * i / (mf - 1.0) - 1.0)
        }),
        Window::Tukey(alpha) => {
            let width = (alpha * (mf - 1.0) / 2.0).floor();
            each(&|i| {
                if i <= width {
                    0.5 * (1.0 + (PI * (-1.0 + 2.0 * i / alpha / (mf - 1.0))).cos())
                } else if i < mf - width - 1.0 {
                    1.0
                } else {
                    0.5 * (1.0 + (PI * (-2.0 / alpha + 1.0 + 2.0 * i / alpha / (mf - 1.0))).cos())
                }
            })
        }
        Window::Kaiser(beta) => each(&|i| {
            let x = (i - mid) / mid;
            i0(beta * (1.0 - x * x).sqrt()) / i0(beta)
        }),
        Window::Gaussian(std) => exp(each(&|i| -(i - mid).powi(2) / (2.0 * std * std)))?,
        Window::GeneralGaussian { p, sig } => {
            each(&|i| (-0.5 * ((i - mid) / sig).abs().powf(2.0 * p)).exp())
        }
        Window::Exponential { center, tau } => {
            let center = center.unwrap_or(mid);
            each(&|i| (-(i - center).abs() / tau).exp())
        }
        Window::Chebwin(at) => chebwin(m, at)?,
        Window::Taylor { nbar, sll, norm } => taylor(m, nbar, sll, norm)?,
        Window::KaiserBesselDerived(_) | Window::Dpss(_) => unreachable!("done above"),
    };
    w.truncate(len);
    Ok(w)
}

fn kaiser_bessel_derived(m: usize, beta: f64, sym: bool) -> Result<Vec<f64>> {
    let error = |msg: &str| Err(Error::Value(msg.into()));
    if !sym {
        return error("Kaiser-Bessel Derived windows are only defined for symmetric shapes");
    }
    if !m.is_multiple_of(2) {
        return error("Kaiser-Bessel Derived windows are only defined for even number of points");
    }
    if m == 0 {
        return Ok(Vec::new());
    }
    let mut sum = values(&Window::Kaiser(beta), m / 2 + 1, true)?;
    for i in 1..sum.len() {
        sum[i] += sum[i - 1];
    }
    let total = sum[m / 2];
    let mut w: Vec<f64> = sum[..m / 2].iter().map(|s| (s / total).sqrt()).collect();
    w.extend_from_within(..);
    w[m / 2..].reverse();
    Ok(w)
}

/// The window of Dolph and Chebyshev, from its transform.
fn chebwin(m: usize, at: f64) -> Result<Vec<f64>> {
    let order = m as f64 - 1.0;
    let beta = (10f64.powf(at.abs() / 20.0).acosh() / order).cosh();
    let p: Vec<Complex<f64>> = (0..m)
        .map(|k| {
            let angle = PI * k as f64 / m as f64;
            let x = beta * angle.cos();
            let p = if x > 1.0 {
                (order * x.acosh()).cosh()
            } else if x < -1.0 {
                (2.0 * (m % 2) as f64 - 1.0) * (order * (-x).acosh()).cosh()
            } else {
                (order * x.acos()).cos()
            };
            // An even length is shifted by half a sample.
            let turn = if m.is_multiple_of(2) { angle } else { 0.0 };
            Complex {
                re: p * turn.cos(),
                im: p * turn.sin(),
            }
        })
        .collect();
    let spectrum = fft(&Array::from_vec(p, &[m])?, None, -1, Norm::Backward)?;
    let spectrum = spectrum.to_vec::<Complex<f64>>().expect("complex128");
    let re: Vec<f64> = spectrum.iter().map(|c| c.re).collect();
    let (half, from) = if m % 2 == 1 {
        (&re[..m.div_ceil(2)], 0)
    } else {
        (&re[..m / 2 + 1], 1)
    };
    let mut w: Vec<f64> = half[1..].iter().rev().copied().collect();
    w.extend_from_slice(&half[from..]);
    let max = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    w.iter_mut().for_each(|w| *w /= max);
    Ok(w)
}

fn taylor(m: usize, nbar: usize, sll: f64, norm: bool) -> Result<Vec<f64>> {
    if nbar == 0 {
        return Err(Error::Value("negative dimensions are not allowed".into()));
    }
    let a = 10f64.powf(sll / 20.0).acosh() / PI;
    let nbar_f = nbar as f64;
    let s2 = nbar_f.powi(2) / (a * a + (nbar_f - 0.5).powi(2));
    let ma: Vec<f64> = (1..nbar).map(|m| m as f64).collect();
    let fm: Vec<f64> = ma
        .iter()
        .enumerate()
        .map(|(i, &mi)| {
            let numer: f64 = ma
                .iter()
                .map(|&n| 1.0 - mi * mi / s2 / (a * a + (n - 0.5).powi(2)))
                .product();
            let denom: f64 = ma
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, &n)| 1.0 - mi * mi / (n * n))
                .product();
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            sign * numer / (2.0 * denom)
        })
        .collect();
    let w = |n: f64| {
        let sum: f64 = ma
            .iter()
            .zip(&fm)
            .map(|(&k, f)| f * (2.0 * PI * k * (n - m as f64 / 2.0 + 0.5) / m as f64).cos())
            .sum();
        1.0 + 2.0 * sum
    };
    let scale = if norm {
        1.0 / w((m as f64 - 1.0) / 2.0)
    } else {
        1.0
    };
    Ok((0..m).map(|n| w(n as f64) * scale).collect())
}

/// How [`dpss`] scales its windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpssNorm {
    /// To unit Euclidean length.
    Two,
    /// To a maximum of 1, with a correction `m² / (m² + nw)` for even lengths.
    Approximate,
    /// To a maximum of 1, with a correction for even lengths by a shift of half a sample.
    Subsample,
}

/// The first `kmax` discrete prolate spheroidal (Slepian) sequences of `m` numbers and half
/// bandwidth `nw`, one after the other, and how much of the energy of each lies within the band.
pub fn dpss(
    m: usize,
    nw: f64,
    kmax: usize,
    sym: bool,
    norm: DpssNorm,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let error = |msg: &str| Err(Error::Value(msg.into()));
    if m <= 1 {
        return Ok((vec![1.0; m], vec![1.0; m]));
    }
    if kmax == 0 || kmax > m {
        return error("Kmax must be greater than 0 and less than M");
    }
    if nw >= m as f64 / 2.0 {
        return error("NW must be less than M/2.");
    }
    if nw <= 0.0 {
        return error("NW must be positive");
    }
    let len = m;
    let m = if sym { m } else { m + 1 };
    let mf = m as f64;
    let band = nw / mf;
    // The sequences are the eigenvectors of a tridiagonal matrix (Percival and Walden, 1993).
    let d: Vec<f64> = (0..m)
        .map(|t| ((mf - 1.0 - 2.0 * t as f64) / 2.0).powi(2) * (2.0 * PI * band).cos())
        .collect();
    let e: Vec<f64> = (1..m).map(|t| t as f64 * (mf - t as f64) / 2.0).collect();
    let mut vectors = largest_eigenvectors(&d, &e, kmax);

    // Even sequences have a positive mean, odd ones begin with a positive lobe.
    let threshold = (1.0 / mf).max(1e-7);
    for (k, v) in vectors.iter_mut().enumerate() {
        let flip = if k % 2 == 0 {
            v.iter().sum::<f64>() < 0.0
        } else {
            v.iter().find(|&&x| x * x > threshold).unwrap_or(&v[0]) < &0.0
        };
        if flip {
            v.iter_mut().for_each(|x| *x = -*x);
        }
    }

    // The energy within the band, by way of the autocorrelation.
    let n_fft = next_fast_len(2 * m - 1, true);
    let mut ratios = Vec::with_capacity(kmax);
    for v in &vectors {
        let x = Array::from_vec(v.clone(), &[m])?;
        let power: Vec<Complex<f64>> = rfft(&x, Some(n_fft), -1, Norm::Backward)?
            .to_vec::<Complex<f64>>()
            .expect("complex128")
            .iter()
            .map(|c| Complex {
                re: c.re * c.re + c.im * c.im,
                im: 0.0,
            })
            .collect();
        let k = power.len();
        let rxx = irfft(
            &Array::from_vec(power, &[k])?,
            Some(n_fft),
            -1,
            Norm::Backward,
        )?;
        let rxx = rxx.to_vec::<f64>().expect("float64");
        let ratio: f64 = (1..m)
            .map(|t| rxx[t] * 4.0 * band * sinc(2.0 * band * t as f64))
            .sum();
        ratios.push(ratio + rxx[0] * 2.0 * band);
    }

    if norm != DpssNorm::Two {
        let max = vectors
            .iter()
            .flatten()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut scale = 1.0 / max;
        if m % 2 == 0 {
            scale *= if norm == DpssNorm::Approximate {
                mf * mf / (mf * mf + nw)
            } else {
                let x = Array::from_vec(vectors[0].iter().map(|x| x / max).collect(), &[m])?;
                let s = rfft(&x, None, -1, Norm::Backward)?.astype(DType::C128)?;
                let s = s.to_vec::<Complex<f64>>().expect("complex128");
                let sum: f64 = s
                    .iter()
                    .enumerate()
                    .map(|(k, s)| {
                        if k == 0 {
                            return s.re;
                        }
                        let angle = PI * (1.0 - 1.0 / mf) * k as f64;
                        2.0 * (s.re * angle.cos() - s.im * angle.sin())
                    })
                    .sum();
                mf / sum
            };
        }
        vectors.iter_mut().flatten().for_each(|x| *x *= scale);
    }
    vectors.iter_mut().for_each(|v| v.truncate(len));
    Ok((vectors.concat(), ratios))
}

/// The eigenvectors of the `k` largest eigenvalues, largest first, of the symmetric tridiagonal
/// matrix with diagonal `d` and off-diagonal `e`: bisection on the Sturm count, then inverse
/// iteration.
fn largest_eigenvectors(d: &[f64], e: &[f64], k: usize) -> Vec<Vec<f64>> {
    let n = d.len();
    let radius = |i: usize| {
        let before = if i > 0 { e[i - 1].abs() } else { 0.0 };
        before + e.get(i).map_or(0.0, |e| e.abs())
    };
    let low = (0..n).fold(f64::INFINITY, |a, i| a.min(d[i] - radius(i)));
    let high = (0..n).fold(f64::NEG_INFINITY, |a, i| a.max(d[i] + radius(i)));
    let tiny = f64::EPSILON * low.abs().max(high.abs()).max(1.0);
    // The number of eigenvalues below `x`.
    let below = |x: f64| {
        let (mut q, mut count) = (1.0, 0);
        for i in 0..n {
            let coupling = if i > 0 { e[i - 1] * e[i - 1] / q } else { 0.0 };
            q = d[i] - x - coupling;
            if q == 0.0 {
                q = -tiny * f64::EPSILON;
            }
            count += usize::from(q < 0.0);
        }
        count
    };
    let mut values: Vec<f64> = Vec::with_capacity(k);
    let mut vectors: Vec<Vec<f64>> = Vec::with_capacity(k);
    for j in 0..k {
        let (mut a, mut b) = (low, high);
        loop {
            let mid = a + (b - a) / 2.0;
            if mid <= a || mid >= b {
                break;
            }
            if below(mid) > n - 1 - j {
                b = mid;
            } else {
                a = mid;
            }
        }
        let value = a + (b - a) / 2.0;
        // A start with no symmetry, so that it has a part of every eigenvector.
        let mut state = 0x9E3779B97F4A7C15_u64.wrapping_add(j as u64);
        let mut v: Vec<f64> = (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                (state >> 11) as f64 / (1u64 << 53) as f64 + 0.5
            })
            .collect();
        for _ in 0..4 {
            solve_shifted(d, e, value, tiny, &mut v);
            // Apart from the vectors of eigenvalues that are too close to tell apart.
            for (other, u) in values.iter().zip(&vectors) {
                if (other - value).abs() <= 1e-7 * (high - low) {
                    let dot: f64 = u.iter().zip(&v).map(|(a, b)| a * b).sum();
                    v.iter_mut().zip(u).for_each(|(v, u)| *v -= dot * u);
                }
            }
            let scale = v.iter().fold(0.0f64, |a, x| a.max(x.abs()));
            v.iter_mut().for_each(|x| *x /= scale);
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
        }
        values.push(value);
        vectors.push(v);
    }
    vectors
}

/// Solves `(T - shift) x = b` in place, by elimination with partial pivoting.
fn solve_shifted(d: &[f64], e: &[f64], shift: f64, tiny: f64, b: &mut [f64]) {
    let n = d.len();
    let mut diag: Vec<f64> = d.iter().map(|d| d - shift).collect();
    let mut upper = e.to_vec();
    let mut second = vec![0.0; n];
    upper.push(0.0);
    for i in 0..n - 1 {
        let mut low = e[i];
        if low.abs() > diag[i].abs() {
            // Swap the rows.
            std::mem::swap(&mut diag[i], &mut low);
            std::mem::swap(&mut upper[i], &mut diag[i + 1]);
            second[i] = upper[i + 1];
            upper[i + 1] = 0.0;
            b.swap(i, i + 1);
        }
        if diag[i] == 0.0 {
            diag[i] = tiny;
        }
        let factor = low / diag[i];
        diag[i + 1] -= factor * upper[i];
        upper[i + 1] -= factor * second[i];
        b[i + 1] -= factor * b[i];
    }
    for i in (0..n).rev() {
        let mut x = b[i];
        if i + 1 < n {
            x -= upper[i] * b[i + 1];
        }
        if i + 2 < n {
            x -= second[i] * b[i + 2];
        }
        b[i] = x / if diag[i] == 0.0 { tiny } else { diag[i] };
    }
}
