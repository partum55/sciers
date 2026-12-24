//! Removal of trends, the analytic signal and envelopes.

use numers::complex::real_dtype;
use numers::fft::{Norm, fft, fft2, ifft, ifft2, irfft, rfft};
use numers::reduce::{Reduction, reduce};
use numers::ufunc::Ufunc;
use numers::{Array, DType, Error, Result};

use super::resample::{Domain, resample};
use super::{axis_of, contiguous, from_rows, op, rows};
use crate::field::{Field, with_field, work_dtype};

/// What [`detrend`] removes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trend {
    /// The mean.
    Constant,
    /// The line of least squares, fitted on its own between each of these breakpoints.
    Linear(Vec<usize>),
}

/// `scipy.signal.detrend`: `x` without its trend along `axis`.
///
/// ```
/// use sciers::Array;
/// use sciers::signal::{Trend, detrend};
///
/// let x = Array::from_vec(vec![1.0, 3.0, 5.0], &[3])?;
/// let flat = detrend(&x, -1, &Trend::Linear(vec![]))?;
/// assert!(flat.to_vec::<f64>().unwrap().iter().all(|r| r.abs() < 1e-15));
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn detrend(x: &Array, axis: isize, trend: &Trend) -> Result<Array> {
    let axis = axis_of(axis, x.ndim())?;
    let breaks = match trend {
        Trend::Constant => {
            let over = [axis as isize];
            let mean = reduce(x, Reduction::Mean, Some(&over), true, 0.0)?;
            return op(Ufunc::Subtract, x, &mean);
        }
        Trend::Linear(breaks) => breaks,
    };
    let n = x.shape()[axis];
    let mut breaks = breaks.clone();
    breaks.extend([0, n]);
    breaks.sort_unstable();
    breaks.dedup();
    if breaks.last().is_some_and(|&b| b > n) {
        return Err(Error::Value(
            "Breakpoints must be less than length of data along given axis.".into(),
        ));
    }
    let dtype = match x.dtype() {
        DType::F32 | DType::C64 | DType::C128 => x.dtype(),
        _ => DType::F64,
    };
    fn fit<T: Field>(x: &Array, axis: usize, breaks: &[usize]) -> Result<Array> {
        let (mut data, shape) = rows::<T>(x, axis)?;
        if data.iter().any(|x| !x.modulus().is_finite()) {
            return Err(Error::Value("array must not contain infs or NaNs".into()));
        }
        let n = x.shape()[axis];
        if n > 0 {
            for row in data.chunks_exact_mut(n) {
                for part in breaks.windows(2) {
                    let y = &mut row[part[0]..part[1]];
                    let len = y.len() as f64;
                    // Times 1/len to 1, about their mean.
                    let t = |i: usize| (i as f64 - (len - 1.0) / 2.0) / len;
                    let (mut mean, mut slope, mut spread) = ((0.0, 0.0), (0.0, 0.0), 0.0);
                    for (i, y) in y.iter().enumerate() {
                        mean = (mean.0 + y.re(), mean.1 + y.im());
                        spread += t(i) * t(i);
                    }
                    mean = (mean.0 / len, mean.1 / len);
                    for (i, y) in y.iter().enumerate() {
                        slope.0 += t(i) * (y.re() - mean.0);
                        slope.1 += t(i) * (y.im() - mean.1);
                    }
                    if spread > 0.0 {
                        slope = (slope.0 / spread, slope.1 / spread);
                    }
                    for (i, y) in y.iter_mut().enumerate() {
                        *y = T::parts(
                            y.re() - mean.0 - slope.0 * t(i),
                            y.im() - mean.1 - slope.1 * t(i),
                        );
                    }
                }
            }
        }
        from_rows(data, &shape, axis)
    }
    with_field!(dtype, T => fit::<T>(x, axis, &breaks))
}

/// An array with `ndim` axes of length 1 but for `axis`, which has the factors that keep the
/// frequency 0, double the positive ones and drop the rest of a transform of length `n`. With
/// `nyquist`, the frequency at half an even `n` stays.
fn one_sided(n: usize, ndim: usize, axis: usize, dtype: DType, nyquist: bool) -> Result<Array> {
    let mut h = vec![0.0; n];
    h[0] = 1.0;
    h[1..n.div_ceil(2)].fill(2.0);
    if nyquist && n.is_multiple_of(2) {
        h[n / 2] = 1.0;
    }
    let mut shape = vec![1; ndim];
    shape[axis] = n;
    Array::from_vec(h, &shape)?.astype(real_dtype(dtype).unwrap_or(dtype))
}

/// A real signal in a dtype that numers transforms.
fn real_signal(x: &Array) -> Result<Array> {
    if x.dtype().is_complex() {
        return Err(Error::Value("x must be real.".into()));
    }
    x.astype(work_dtype(&[x])?)
}

/// `scipy.signal.hilbert`: the analytic signal of `x` along `axis`, cut or padded with zeros to
/// `n` numbers. Its imaginary part is the Hilbert transform of `x`.
pub fn hilbert(x: &Array, n: Option<usize>, axis: isize) -> Result<Array> {
    let axis = axis_of(axis, x.ndim())?;
    let x = real_signal(x)?;
    let n = n.unwrap_or(x.shape()[axis]);
    if n == 0 {
        return Err(Error::Value("N must be positive.".into()));
    }
    let spectrum = fft(&x, Some(n), axis as isize, Norm::Backward)?;
    let h = one_sided(n, x.ndim(), axis, spectrum.dtype(), true)?;
    let spectrum = op(Ufunc::Multiply, &spectrum, &h)?;
    ifft(&spectrum, None, axis as isize, Norm::Backward)
}

/// `scipy.signal.hilbert2`: the analytic signal of `x` over two axes, with its spectrum in one
/// orthant.
pub fn hilbert2(x: &Array, n: Option<[usize; 2]>, axes: [isize; 2]) -> Result<Array> {
    let x = real_signal(x)?;
    let x = match x.ndim() {
        0 => x.reshape(&[1, 1]).ok_or(Error::ShapeMismatch)?,
        1 => contiguous(&x)
            .reshape(&[1, x.len()])
            .ok_or(Error::ShapeMismatch)?,
        _ => x,
    };
    let axes = [axis_of(axes[0], x.ndim())?, axis_of(axes[1], x.ndim())?];
    if axes[0] == axes[1] {
        return Err(Error::Value("axes must contain 2 distinct axes".into()));
    }
    let n = n.unwrap_or([x.shape()[axes[0]], x.shape()[axes[1]]]);
    if n.contains(&0) {
        return Err(Error::Value("N must be positive.".into()));
    }
    let signed = [axes[0] as isize, axes[1] as isize];
    let mut spectrum = fft2(&x, Some(&n), Some(&signed), Norm::Backward)?;
    for (&n, &axis) in n.iter().zip(&axes) {
        let h = one_sided(n, x.ndim(), axis, spectrum.dtype(), false)?;
        spectrum = op(Ufunc::Multiply, &spectrum, &h)?;
    }
    ifft2(&spectrum, None, Some(&signed), Norm::Backward)
}

/// The part of the input that [`envelope`] returns besides the envelope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residual {
    /// What lies below the band.
    Lowpass,
    /// What lies outside of the band.
    All,
}

/// The options of [`envelope`]. The default is SciPy's: the band of the positive frequencies, and
/// what lies below it as the residual.
#[derive(Clone, Copy, Debug)]
pub struct EnvelopeOptions {
    /// The band of the input, in frequency bins from `-(n / 2)` on; `None` is the end of the range.
    pub bp_in: (Option<i64>, Option<i64>),
    /// The length of the results, by default that of the input.
    pub n_out: Option<usize>,
    /// The square of the envelope, not the envelope.
    pub squared: bool,
    pub residual: Option<Residual>,
}

impl Default for EnvelopeOptions {
    fn default() -> Self {
        EnvelopeOptions {
            bp_in: (Some(1), None),
            n_out: None,
            squared: false,
            residual: Some(Residual::Lowpass),
        }
    }
}

/// The indices of the slice `start:stop` of Python in a list of `n`.
fn slice(start: i64, stop: i64, n: usize) -> std::ops::Range<usize> {
    let n = n as i64;
    let clip = |i: i64| if i < 0 { (i + n).max(0) } else { i.min(n) };
    let (start, stop) = (clip(start), clip(stop));
    start as usize..stop.max(start) as usize
}

/// `scipy.signal.envelope`: the envelope of the part of `z` within a band of frequencies along
/// `axis`, and the residual if asked for. Real signals count as the real part of an analytic one.
pub fn envelope(
    z: &Array,
    axis: isize,
    options: EnvelopeOptions,
) -> Result<(Array, Option<Array>)> {
    let EnvelopeOptions {
        bp_in,
        n_out,
        squared,
        residual,
    } = options;
    let axis = axis_of(axis, z.ndim())?;
    let n = z.shape()[axis];
    if n == 0 {
        return Err(Error::Value("z.shape[axis] not > 0".into()));
    }
    let n_out = n_out.unwrap_or(n);
    if n_out == 0 {
        return Err(Error::Value("n_out is not a positive integer".into()));
    }
    let len = n as i64;
    let (lowest, end) = ((-len).div_euclid(2), (len + 1) / 2);
    let (start, stop) = (bp_in.0.unwrap_or(-(len / 2)), bp_in.1.unwrap_or(end));
    if !(lowest <= start && start < stop && stop <= end) {
        return Err(Error::Value(
            "`-n//2 <= bp_in[0] < bp_in[1] <= (n+1)//2` does not hold".into(),
        ));
    }
    let z = z.moveaxis(&[axis as isize], &[-1])?;
    let z = z.astype(work_dtype(&[&z])?)?;
    let complex = z.dtype().is_complex();
    let spectrum = match complex {
        true => fft(&z, None, -1, Norm::Backward)?,
        false => rfft(&z, None, -1, Norm::Backward)?,
    };

    let band = Band {
        n,
        n_out,
        start,
        stop,
        complex,
    };
    fn run<T: Field>(
        spectrum: &Array,
        band: Band,
        squared: bool,
        residual: Option<Residual>,
    ) -> Result<(Array, Option<Array>)> {
        let Band {
            n,
            n_out,
            start,
            stop,
            complex,
        } = band;
        let (data, mut shape) = rows::<T>(spectrum, spectrum.ndim() - 1)?;
        let given = spectrum.shape()[spectrum.ndim() - 1];
        let count: usize = shape[..shape.len() - 1].iter().product();
        let passes = start <= 0 && 0 < stop;
        let half = (n / 2) as i64;
        // The spectrum of the whole signal, analytic within the band if the input is real.
        let mut full = vec![T::zero(); count * n];
        for (z, given) in full.chunks_exact_mut(n).zip(data.chunks_exact(given)) {
            z[..given.len()].copy_from_slice(given);
            if !complex {
                let doubled = if start > 0 {
                    slice(start, stop, n)
                } else if stop > 0 {
                    slice(1, stop, n)
                } else {
                    0..0
                };
                z[doubled].iter_mut().for_each(|z| *z += *z);
            }
        }
        // The band, shifted to the frequency 0 if it does not hold it.
        let mut base = vec![T::zero(); count * n_out];
        for (z, base) in full.chunks_exact(n).zip(base.chunks_exact_mut(n_out)) {
            let shifted: Vec<T>;
            let part = if passes {
                let mut rolled = z.to_vec();
                rolled.rotate_right(n / 2);
                shifted = rolled;
                &shifted[slice(start + half, stop + half, n)]
            } else {
                &z[slice(start, stop, n)]
            };
            let kept = part.len().min(n_out);
            base[..kept].copy_from_slice(&part[..kept]);
        }
        shape.truncate(shape.len() - 1);
        shape.push(n_out);
        let last = shape.len() - 1;
        let base = from_rows(base, &shape, last)?;
        let base = ifft(&base, None, -1, Norm::Backward)?;
        let fak = n_out as f64 / n as f64;
        let (base, _) = rows::<T>(&base, last)?;
        let values: Vec<T> = base
            .iter()
            .map(|x| {
                let (re, im) = (x.re() * fak, x.im() * fak);
                let value = if squared {
                    re * re + im * im
                } else {
                    re.hypot(im)
                };
                T::parts(value, 0.0)
            })
            .collect();
        let envelope = from_rows(values, &shape, last)?;
        let envelope = numers::complex::real(&envelope)?;
        let envelope = contiguous(&envelope);
        let Some(residual) = residual else {
            return Ok((envelope, None));
        };

        let zero = |z: &mut [T], range: std::ops::Range<usize>| z[range].fill(T::zero());
        for z in full.chunks_exact_mut(n) {
            if !passes {
                zero(z, slice(start, stop, n));
            } else {
                zero(z, slice(0, stop, n));
                zero(z, slice(start, n as i64, n));
            }
            if residual == Residual::Lowpass {
                let end = (n as i64 + 1) / 2;
                if stop > 0 {
                    zero(z, slice(stop, end, n));
                } else {
                    zero(z, slice(start, n as i64, n));
                    zero(z, slice(0, end, n));
                }
            }
        }
        *shape.last_mut().expect("has the axis") = n;
        let m = n.min(n_out);
        if !complex && n_out != n && m % 2 == 0 {
            // The bin without a pair in one of the two lengths.
            let factor = T::parts(if n_out < n { 2.0 } else { 0.5 }, 0.0);
            for z in full.chunks_exact_mut(n) {
                z[m / 2] *= factor;
            }
        }
        let full = from_rows(full, &shape, last)?;
        let residual = if complex {
            resample(&full, n_out, -1, None, Domain::Freq)?
        } else {
            let z = irfft(&full, Some(n_out), -1, Norm::Backward)?;
            let fak = Array::from_vec(vec![fak], &[1])?.astype(z.dtype())?;
            op(Ufunc::Multiply, &z, &fak)?
        };
        Ok((envelope, Some(residual)))
    }
    let (envelope, residual) =
        with_field!(spectrum.dtype(), T => run::<T>(&spectrum, band, squared, residual))?;
    let back =
        |a: Array| -> Result<Array> { Ok(contiguous(&a.moveaxis(&[-1], &[axis as isize])?)) };
    Ok((back(envelope)?, residual.map(back).transpose()?))
}

/// The lengths of an [`envelope`] and its band.
#[derive(Clone, Copy)]
struct Band {
    n: usize,
    n_out: usize,
    start: i64,
    stop: i64,
    complex: bool,
}
