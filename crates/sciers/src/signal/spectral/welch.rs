//! Periodograms, spectrograms and the older short-time transform of `scipy.signal`.

use faer::c64;
use numers::complex::real;
use numers::fft::{Norm, fftfreq, ifft, irfft, rfftfreq};
use numers::math_fn::unwrap;
use numers::ufunc::{self, Arg, Ufunc};
use numers::{Array, DType, Error, Result, promote_types};

use super::stft::{
    Detrend, double, double_sided, frequencies_to, padded, resolve, slices_of, take_last, times,
    transform,
};
use super::{FftMode, ShortTimeFft, SlicePadding, StftScaling, reals};
use crate::field::{load, store};

/// What the values of a spectrum are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpectralScaling {
    /// Power per hertz.
    #[default]
    Density,
    /// Power.
    Spectrum,
}

/// How the periodograms of the segments are averaged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Average {
    #[default]
    Mean,
    /// The median, without its bias.
    Median,
}

/// What [`spectrogram`] gives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpectrogramMode {
    #[default]
    Psd,
    Complex,
    Magnitude,
    Angle,
    /// The angle without jumps over the frequencies.
    Phase,
}

/// How a signal is cut into segments and transformed.
#[derive(Clone, Debug)]
pub struct Segments {
    /// The window, whose length is that of the segments.
    pub window: Array,
    /// The samples that two neighbouring segments share. A negative number leaves as many out
    /// between them.
    pub noverlap: isize,
    /// The length of the transforms.
    pub nfft: usize,
    /// Only the frequencies from 0 up, for real signals.
    pub onesided: bool,
    pub scaling: SpectralScaling,
    /// The axis of the time.
    pub axis: isize,
}

impl Segments {
    /// Segments that overlap by half, with a one-sided density along the last axis.
    pub fn new(window: &Array) -> Self {
        Self {
            noverlap: window.len() as isize / 2,
            nfft: window.len(),
            window: window.clone(),
            onesided: true,
            scaling: SpectralScaling::Density,
            axis: -1,
        }
    }

    /// The length of the segments and the samples between two.
    fn lengths(&self) -> Result<(usize, usize)> {
        let m = self.window.len();
        if self.window.ndim() != 1 || self.noverlap >= m as isize || self.nfft < m {
            return Err(Error::Value(
                "the window must be 1-dimensional, noverlap less than its length and nfft at \
                 least that"
                    .into(),
            ));
        }
        Ok((m, m.wrapping_add_signed(-self.noverlap)))
    }

    fn frequencies(&self, fs: f64) -> Result<Array> {
        match self.onesided {
            true => rfftfreq(self.nfft, fs.recip()),
            false => fftfreq(self.nfft, fs.recip()),
        }
    }
}

fn median(values: &mut [f64]) -> f64 {
    if values.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    (values[(n - 1) / 2] + values[n / 2]) / 2.0
}

/// `scipy.signal.csd`: the frequencies and the cross spectral density of `x` and `y` by Welch's
/// method, or the power spectral density of `x` if `y` is `None`.
///
/// The densities are in `complex128`, `float64` for integers, or in single precision for single
/// precision signals. Signals of different lengths are padded with zeros.
///
/// ```
/// use numers::Array;
/// use sciers::signal::{Average, Segments, csd, get_window, windows::Window};
///
/// let x = Array::from_vec(vec![1.0, -1.0, 1.0, -1.0], &[4])?;
/// let segments = Segments::new(&get_window(&Window::Boxcar, 4, true)?);
/// let (f, p) = csd(&x, None, 4.0, &segments, Average::Mean, None)?;
/// assert_eq!(f.to_vec::<f64>(), Some(vec![0.0, 1.0, 2.0]));
/// assert_eq!(p.to_vec::<f64>(), Some(vec![0.0, 0.0, 1.0]));
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn csd(
    x: &Array,
    y: Option<&Array>,
    fs: f64,
    segments: &Segments,
    average: Average,
    mut detrend: Detrend<'_>,
) -> Result<(Array, Array)> {
    let (m, hop) = segments.lengths()?;
    let at = resolve(segments.axis, x.ndim())?;
    let mut x = x.moveaxis(&[at as isize], &[-1])?;
    let mut out_dtype = promote_types(x.dtype(), DType::C64)?;
    let mut n = x.shape()[x.ndim() - 1];
    let mut y = match y {
        Some(y) => {
            let y = y.moveaxis(&[resolve(segments.axis, y.ndim())? as isize], &[-1])?;
            out_dtype = promote_types(out_dtype, y.dtype())?;
            Some(y)
        }
        None => None,
    };
    if let Some(other) = &y {
        n = n.max(other.shape()[other.ndim() - 1]);
        let outer = numers::layout::broadcast_shapes(
            &x.shape()[..x.ndim() - 1],
            &other.shape()[..other.ndim() - 1],
        )?
        .to_vec();
        let grow = |a: &Array| -> Result<Array> {
            let a = padded(a, 0, n, SlicePadding::Zeros)?;
            let mut shape = outer.clone();
            shape.push(n);
            a.broadcast_to(&shape)
        };
        x = grow(&x)?;
        y = Some(grow(other)?);
    }
    if m > n {
        return Err(Error::Value(format!(
            "the window of {m} samples is longer than the signal of {n}"
        )));
    }

    let mut stft = ShortTimeFft::new(&segments.window, hop, fs)?;
    stft.fft_mode = match segments.onesided {
        true => FftMode::OneSided,
        false => FftMode::TwoSided,
    };
    stft.mfft = segments.nfft;
    stft.phase_shift = None;
    stft.scale_to(match segments.scaling {
        SpectralScaling::Density => StftScaling::Psd,
        SpectralScaling::Spectrum => StftScaling::Magnitude,
    })?;
    let win = match stft.win.dtype().is_complex() {
        true => {
            let w = load::<c64>(&stft.win, stft.win.shape())?;
            store(w.iter().map(|w| w.conj()).collect(), &[m])?
        }
        false => double(&stft.win)?,
    };
    let count = (n - m) / hop + 1;
    let mut spectra = |x: &Array| -> Result<Array> {
        let mut slices = double(&slices_of(x, count, m, hop)?)?;
        if let Some(detrend) = &mut detrend {
            slices = detrend(&slices)?;
        }
        stft.fft(&times(&slices, &win)?)
    };
    let first = spectra(&x)?;
    let second = match &y {
        Some(y) => Some(spectra(y)?),
        None => None,
    };

    let a = load::<c64>(&first, first.shape())?;
    let products: Vec<c64> = match &second {
        Some(second) => {
            let b = load::<c64>(second, first.shape())?;
            a.iter().zip(&b).map(|(a, b)| b * a.conj()).collect()
        }
        None => a.iter().map(|a| c64::new(a.norm_sqr(), 0.0)).collect(),
    };
    let mut products = store(products, first.shape())?;
    if segments.onesided {
        products = double_sided(&products, segments.nfft, 2.0)?;
    }

    let bins = first.shape()[first.ndim() - 1];
    let mut shape = first.shape().to_vec();
    shape.remove(shape.len() - 2);
    let data = load::<c64>(&products, products.shape())?;
    let bias = 1.0
        + (1..=(count - 1) / 2)
            .map(|i| 1.0 / (2 * i + 1) as f64 - 1.0 / (2 * i) as f64)
            .sum::<f64>();
    let mut out = Vec::with_capacity(data.len() / count.max(1));
    let mut column = vec![0.0; count];
    for block in data.chunks_exact(count * bins) {
        for k in 0..bins {
            let values = block[k..].iter().step_by(bins);
            out.push(match average {
                _ if count == 1 => block[k],
                Average::Mean => values.sum::<c64>() / count as f64,
                Average::Median => {
                    let mut part = |f: fn(&c64) -> f64| {
                        column
                            .iter_mut()
                            .zip(values.clone())
                            .for_each(|(c, v)| *c = f(v));
                        median(&mut column) / bias
                    };
                    c64::new(part(|v| v.re), part(|v| v.im))
                }
            });
        }
    }
    let mut out = store(out, &shape)?.astype(out_dtype)?;
    if y.is_none() {
        out = real(&out)?.copy(numers::Order::C);
    }
    Ok((segments.frequencies(fs)?, frequencies_to(&out, at)?))
}

/// `scipy.signal.coherence`: the frequencies and the squared coherence of `x` and `y`.
pub fn coherence(
    x: &Array,
    y: &Array,
    fs: f64,
    segments: &Segments,
    mut detrend: Detrend<'_>,
) -> Result<(Array, Array)> {
    let mut density = |x: &Array, y: Option<&Array>| match &mut detrend {
        Some(d) => csd(x, y, fs, segments, Average::Mean, Some(&mut **d)),
        None => csd(x, y, fs, segments, Average::Mean, None),
    };
    let (_, pxx) = density(x, None)?;
    let (_, pyy) = density(y, None)?;
    let (f, pxy) = density(x, Some(y))?;
    let pxy = load::<c64>(&pxy, pxy.shape()).and_then(|v| {
        store(
            v.iter().map(|v| v.norm_sqr()).collect::<Vec<f64>>(),
            pxy.shape(),
        )
    })?;
    let divide = |a: &Array, b: &Array| -> Result<Array> {
        Ok(ufunc::call(Ufunc::Divide, &[Arg::Array(a), Arg::Array(b)], None)?.array)
    };
    Ok((f, divide(&divide(&pxy, &pxx)?, &pyy)?.astype(pyy.dtype())?))
}

/// The transforms of the segments of `x`, their times and, in `(.., segments, frequencies)`, the
/// values for `psd` or else for the transform.
fn segment_spectra(
    x: &Array,
    fs: f64,
    segments: &Segments,
    boundary: Option<SlicePadding>,
    pad_end: bool,
    psd: bool,
    detrend: Detrend<'_>,
) -> Result<(Array, Array)> {
    let (m, hop) = segments.lengths()?;
    let mut x = x.moveaxis(&[resolve(segments.axis, x.ndim())? as isize], &[-1])?;
    let mut len = x.shape()[x.ndim() - 1];
    if let Some(padding) = boundary {
        let half = m / 2;
        if half >= 1 && half >= len && matches!(padding, SlicePadding::Even | SlicePadding::Odd) {
            return Err(Error::Value(format!(
                "The extension length n ({half}) is too big. It must not exceed x.shape[axis]-1, \
                 which is {}.",
                len as isize - 1
            )));
        }
        x = padded(&x, -(half as isize), len + 2 * half, padding)?;
        len += 2 * half;
    }
    if pad_end {
        let extra = (m as isize - len as isize).rem_euclid(hop as isize) as usize % m;
        x = padded(&x, 0, len + extra, SlicePadding::Zeros)?;
        len += extra;
    }
    if m > len {
        return Err(Error::Value("window is longer than input signal".into()));
    }
    let count = (len - m) / hop + 1;

    let mut slices = double(&slices_of(&x, count, m, hop)?)?;
    if let Some(detrend) = detrend {
        slices = detrend(&slices)?;
    }
    let w = load::<c64>(&segments.window, &[m])?;
    let norm = match segments.scaling {
        SpectralScaling::Density => w.iter().map(|w| w * w).sum::<c64>() * fs,
        SpectralScaling::Spectrum => {
            let sum: c64 = w.iter().sum();
            sum * sum
        }
    };
    let scale = c64::new(1.0, 0.0) / norm;
    let spectra = transform(
        &times(&slices, &double(&segments.window)?)?,
        segments.nfft,
        segments.onesided,
    )?;
    let data = load::<c64>(&spectra, spectra.shape())?;
    let out = match psd {
        true => {
            let data = data.iter().map(|s| c64::new(s.norm_sqr(), 0.0) * scale);
            let out = store(data.collect(), spectra.shape())?;
            match segments.onesided {
                true => double_sided(&out, segments.nfft, 2.0)?,
                false => out,
            }
        }
        false => {
            let scale = scale.sqrt();
            store(data.iter().map(|s| s * scale).collect(), spectra.shape())?
        }
    };

    let shift = match boundary {
        Some(_) => m as f64 / 2.0 / fs,
        None => 0.0,
    };
    let time: Vec<f64> = (0..count)
        .map(|p| (m as f64 / 2.0 + (p * hop) as f64) / fs - shift)
        .collect();
    Ok((Array::from_vec(time, &[count])?, out))
}

/// `scipy.signal.stft`: the frequencies, the times of the segments and the transform of `x`, with
/// the frequencies along `segments.axis` and the times along a new last axis.
///
/// `boundary` extends the signal by half a segment on both sides, and `padded` adds zeros until
/// the last segment is complete.
pub fn stft(
    x: &Array,
    fs: f64,
    segments: &Segments,
    boundary: Option<SlicePadding>,
    padded: bool,
    detrend: Detrend<'_>,
) -> Result<(Array, Array, Array)> {
    let (time, out) = segment_spectra(x, fs, segments, boundary, padded, false, detrend)?;
    let out = out.astype(promote_types(x.dtype(), DType::C64)?)?;
    let out = frequencies_to(&out, resolve(segments.axis, x.ndim())?)?;
    Ok((segments.frequencies(fs)?, time, out))
}

/// `scipy.signal.spectrogram`: the frequencies, the times of the segments and their spectra, laid
/// out as those of [`stft`].
pub fn spectrogram(
    x: &Array,
    fs: f64,
    segments: &Segments,
    mode: SpectrogramMode,
    detrend: Detrend<'_>,
) -> Result<(Array, Array, Array)> {
    let psd = mode == SpectrogramMode::Psd;
    let (time, out) = segment_spectra(x, fs, segments, None, false, psd, detrend)?;
    let dtype = promote_types(x.dtype(), DType::C64)?;
    let single = if dtype == DType::C64 {
        DType::F32
    } else {
        DType::F64
    };
    let shape = out.shape().to_vec();
    let at = resolve(segments.axis, x.ndim())?;
    let map = |f: fn(c64) -> f64| -> Result<Array> {
        let data = load::<c64>(&out, &shape)?;
        store(data.into_iter().map(f).collect(), &shape)
    };
    let out = match mode {
        SpectrogramMode::Psd => map(|s| s.re)?,
        SpectrogramMode::Complex => out.astype(dtype)?,
        SpectrogramMode::Magnitude => map(|s| s.norm())?,
        SpectrogramMode::Angle | SpectrogramMode::Phase => map(|s| s.arg())?,
    };
    let out = match mode {
        SpectrogramMode::Complex => out,
        _ => out.astype(single)?,
    };
    let mut out = frequencies_to(&out, at)?;
    if mode == SpectrogramMode::Phase {
        out = unwrap(&out, None, at as isize, std::f64::consts::TAU)?;
    }
    Ok((segments.frequencies(fs)?, time, out))
}

/// The signal of an inverse short-time transform.
pub struct Inverse {
    pub x: Array,
    /// Whether the windows of the segments leave no sample out (the NOLA condition).
    pub invertible: bool,
}

/// `scipy.signal.istft`: the signal whose transform by [`stft`] is `zxx`, with the frequencies
/// along `freq_axis` and the segments along `time_axis`. `segments.onesided` says whether `zxx`
/// has the frequencies from 0 up only, and `boundary` whether the signal was extended.
/// `segments.axis` is not used.
pub fn istft(
    zxx: &Array,
    fs: f64,
    segments: &Segments,
    boundary: bool,
    time_axis: isize,
    freq_axis: isize,
) -> Result<Inverse> {
    let (m, hop) = segments.lengths()?;
    let (t, f) = (
        resolve(time_axis, zxx.ndim())?,
        resolve(freq_axis, zxx.ndim())?,
    );
    if t == f {
        return Err(Error::Value(
            "Must specify differing time and frequency axes!".into(),
        ));
    }
    let single = matches!(zxx.dtype(), DType::F32 | DType::C64);
    let z = zxx
        .astype(DType::C128)?
        .moveaxis(&[f as isize, t as isize], &[-1, -2])?;
    let count = z.shape()[z.ndim() - 2];
    let n = Some(segments.nfft);
    let slices = match segments.onesided {
        true => irfft(&z, n, -1, Norm::Backward)?,
        false => ifft(&z, n, -1, Norm::Backward)?,
    };
    let slices = take_last(&slices, 0..m)?;
    let data = load::<c64>(&slices, slices.shape())?;

    let w = load::<c64>(&segments.window, &[m])?;
    let factor = match segments.scaling {
        SpectralScaling::Spectrum => w.iter().sum::<c64>(),
        SpectralScaling::Density => (w.iter().map(|w| w * w).sum::<c64>() * fs).sqrt(),
    };
    let len = m + count.saturating_sub(1) * hop;
    let outer = &z.shape()[..z.ndim() - 2];
    let batches: usize = outer.iter().product();
    let mut x = vec![c64::new(0.0, 0.0); batches * len];
    let mut norm = vec![c64::new(0.0, 0.0); len];
    for p in 0..count {
        for (norm, w) in norm[p * hop..].iter_mut().zip(&w) {
            *norm += w * w;
        }
    }
    for (row, slices) in x
        .chunks_exact_mut(len.max(1))
        .zip(data.chunks_exact((count * m).max(1)))
    {
        for (p, slice) in slices.chunks_exact(m).enumerate() {
            for ((x, s), w) in row[p * hop..].iter_mut().zip(slice).zip(&w) {
                *x += s * factor * w;
            }
        }
    }
    let half = if boundary { m / 2 } else { 0 };
    let keep = len.saturating_sub(2 * half);
    let norm = &norm[half.min(len)..][..keep];
    let invertible = norm.iter().all(|n| n.re > 1e-10);
    let out: Vec<c64> = x
        .chunks_exact(len.max(1))
        .flat_map(|row| row[half.min(len)..][..keep].iter().zip(norm))
        .map(|(x, n)| if n.re > 1e-10 { x / n } else { *x })
        .collect();
    let mut shape = outer.to_vec();
    shape.push(keep);
    let mut out = store(out, &shape)?;
    if segments.onesided {
        out = real(&out)?.copy(numers::Order::C);
    }
    if single {
        out = out.astype(match segments.onesided {
            true => DType::F32,
            false => DType::C64,
        })?;
    }
    let last = zxx.ndim() - 1;
    if out.ndim() > 1 && t != last {
        let to = if f < t { t - 1 } else { t };
        out = out.moveaxis(&[-1], &[to as isize])?.copy(numers::Order::C);
    }
    Ok(Inverse { x: out, invertible })
}

/// The sums of `values` moved by all multiples of `hop` within one `hop`, as SciPy takes them for
/// the COLA and NOLA conditions.
fn bin_sums(values: &[f64], hop: usize) -> Vec<f64> {
    let n = values.len();
    let mut sums = vec![0.0; hop.min(n)];
    for chunk in values.chunks_exact(hop) {
        sums.iter_mut().zip(chunk).for_each(|(s, v)| *s += v);
    }
    let rest = n % hop;
    sums.iter_mut()
        .zip(&values[n - rest..])
        .for_each(|(s, v)| *s += v);
    sums
}

fn hop_of(window: &[f64], noverlap: usize) -> Result<usize> {
    window
        .len()
        .checked_sub(noverlap)
        .filter(|&hop| hop > 0)
        .ok_or_else(|| Error::Value("noverlap must be less than nperseg.".into()))
}

/// `scipy.signal.check_COLA`: whether the windows of segments that share `noverlap` samples add up
/// to a constant, within `tol`.
pub fn check_cola(window: &Array, noverlap: usize, tol: f64) -> Result<bool> {
    let w = reals(window)?;
    let sums = bin_sums(&w, hop_of(&w, noverlap)?);
    let middle = median(&mut sums.clone());
    Ok(sums.iter().all(|s| (s - middle).abs() < tol))
}

/// `scipy.signal.check_NOLA`: whether the squares of the windows of segments that share `noverlap`
/// samples add up to more than `tol` everywhere.
pub fn check_nola(window: &Array, noverlap: usize, tol: f64) -> Result<bool> {
    let w = reals(window)?;
    let squares: Vec<f64> = w.iter().map(|w| w * w).collect();
    Ok(bin_sums(&squares, hop_of(&w, noverlap)?)
        .iter()
        .all(|&s| s > tol))
}
