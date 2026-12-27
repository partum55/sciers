//! Polyphase filtering and resampling.
//!
//! The extensions of [`upfirdn`] beyond the ends of a signal follow `_upfirdn_apply.pyx` of SciPy,
//! adapted from the `upfirdn` library of Motorola (see `THIRD_PARTY.md`).

use numers::fft::{Norm, fft, ifft, irfft, rfft};
use numers::layout::Order;
use numers::reduce::{Reduction, reduce};
use numers::sort::median;
use numers::ufunc::Ufunc;
use numers::{Array, Complex, DType, Error, Result, promote_types};

use super::windows::{Window, get_window};
use super::{axis_of, contiguous, from_rows, op, rows};
use crate::field::{Field, lend, with_field, work_dtype};

/// What [`upfirdn`] takes to lie beyond the ends of a signal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Extension {
    /// This number.
    Constant(Complex<f64>),
    /// Mirrored, the last element twice.
    Symmetric,
    /// Mirrored, the last element once.
    Reflect,
    /// The last element.
    Edge,
    /// The signal again.
    Wrap,
    /// A line with the slope of the last two elements.
    Smooth,
    /// Mirrored through 0, the last element twice.
    Antisymmetric,
    /// Mirrored through the last element.
    Antireflect,
    /// The line through the first and the last element.
    Line,
}

/// The element at `i`, which lies outside of `x`.
fn extend<T: Field>(x: &[T], i: isize, how: Extension) -> T {
    let n = x.len() as isize;
    let at = |i: isize| x[i as usize];
    if let Extension::Constant(c) = how {
        return T::parts(c.re, c.im);
    }
    if n == 0 {
        return T::zero();
    }
    let times = |a: T, by: isize| a * T::parts(by as f64, 0.0);
    let (first, last, left) = (at(0), at(n - 1), i < 0);
    // Reflections of one element repeat it, and it has no slope.
    if n == 1 {
        let odd = (i.unsigned_abs() % 2 == 1) && how == Extension::Antisymmetric;
        return if odd { -first } else { first };
    }
    match how {
        Extension::Constant(_) => unreachable!("done above"),
        Extension::Edge => {
            if left {
                first
            } else {
                last
            }
        }
        Extension::Wrap => at(i.rem_euclid(n)),
        Extension::Symmetric | Extension::Antisymmetric => {
            let j = i.rem_euclid(2 * n);
            if j < n {
                at(j)
            } else if how == Extension::Symmetric {
                at(2 * n - 1 - j)
            } else {
                -at(2 * n - 1 - j)
            }
        }
        Extension::Reflect => {
            let j = i.rem_euclid(2 * (n - 1));
            at(j.min(2 * (n - 1) - j))
        }
        Extension::Antireflect => {
            // Each period rises by twice the distance from the first element to the last.
            let period = 2 * (n - 1);
            let (turns, j) = (i.div_euclid(period), i.rem_euclid(period));
            let inside = if j < n {
                at(j)
            } else {
                last + last - at(period - j)
            };
            inside + times(last - first, 2 * turns)
        }
        Extension::Smooth => {
            if left {
                first + times(at(1) - first, i)
            } else {
                last + times(last - at(n - 2), i - n + 1)
            }
        }
        Extension::Line => {
            let slope = (last - first).over(T::parts((n - 1) as f64, 0.0));
            if left {
                first + times(slope, i)
            } else {
                last + times(slope, i - n + 1)
            }
        }
    }
}

/// The length of the result of [`upfirdn`]: `ceil(((len_x - 1) * up + len_h) / down)`.
pub fn upfirdn_len(len_h: usize, len_x: usize, up: usize, down: usize) -> usize {
    let top = (len_x as i128 - 1) * up as i128 + len_h as i128 - 1;
    (top.div_euclid(down as i128) + 1).max(0) as usize
}

/// `scipy.signal.upfirdn`: along `axis`, `up - 1` zeros are put after every element of `x`, the
/// filter `h` is applied, and every `down`-th element of the result is kept. In polyphase form, in
/// the dtype of `h`, `x` and `float32` together.
///
/// ```
/// use sciers::Array;
/// use sciers::signal::{Extension, upfirdn};
///
/// let h = Array::from_vec(vec![1.0, 1.0, 1.0], &[3])?;
/// let x = Array::from_vec(vec![1.0, 2.0, 3.0], &[3])?;
/// let zero = Extension::Constant(Default::default());
/// let y = upfirdn(&h, &x, 3, 1, -1, zero)?;
/// assert_eq!(y.to_vec::<f64>().unwrap(), [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn upfirdn(
    h: &Array,
    x: &Array,
    up: usize,
    down: usize,
    axis: isize,
    extension: Extension,
) -> Result<Array> {
    if up < 1 || down < 1 {
        return Err(Error::Value("Both up and down must be >= 1".into()));
    }
    if h.ndim() != 1 || h.is_empty() {
        return Err(Error::Value("h must be 1-D with non-zero length".into()));
    }
    let axis = axis_of(axis, x.ndim())?;
    let dtype = promote_types(promote_types(h.dtype(), x.dtype())?, DType::F32)?;
    let dtype = work_dtype(&[&Array::zeros(dtype, &[0], Order::C)?])?;
    if let Extension::Constant(c) = extension
        && c.im != 0.0
        && !dtype.is_complex()
    {
        return Err(Error::Type("cval must be real for real data".into()));
    }
    fn filter<T: Field>(
        h: &Array,
        x: &Array,
        [up, down, axis]: [usize; 3],
        extension: Extension,
    ) -> Result<Array> {
        let (h, _) = rows::<T>(h, 0)?;
        let (data, mut shape) = rows::<T>(x, axis)?;
        let n = x.shape()[axis];
        let len = upfirdn_len(h.len(), n, up, down);
        // Coefficients of each of the `up` phases.
        let per_phase = h.len().div_ceil(up);
        // Those of a phase, for ascending samples.
        let phases: Vec<T> = (0..up)
            .flat_map(|phase| (0..per_phase).rev().map(move |k| phase + k * up))
            .map(|i| h.get(i).copied().unwrap_or(T::zero()))
            .collect();
        // Zeros need not be added.
        let zeros = extension == Extension::Constant(Complex { re: 0.0, im: 0.0 });
        let count: usize = shape[..shape.len() - 1].iter().product();
        let mut out = Vec::with_capacity(count * len);
        for r in 0..count {
            let x = &data[r * n..(r + 1) * n];
            for y in 0..len {
                let t = y * down;
                let end = t / up + 1;
                let h = &phases[t % up * per_phase..][..per_phase];
                let mut sum = T::zero();
                if per_phase <= end && end <= n {
                    for (&x, &h) in x[end - per_phase..end].iter().zip(h) {
                        sum += x * h;
                    }
                } else {
                    for (k, &h) in h.iter().enumerate() {
                        let i = end as isize - per_phase as isize + k as isize;
                        let value = match usize::try_from(i).ok().and_then(|i| x.get(i)) {
                            Some(&x) => x,
                            None if zeros => continue,
                            None => extend(x, i, extension),
                        };
                        sum += value * h;
                    }
                }
                out.push(sum);
            }
        }
        *shape.last_mut().expect("has the axis") = len;
        from_rows(out, &shape, axis)
    }
    with_field!(dtype, T => filter::<T>(h, x, [up, down, axis], extension))
}

/// What [`resample`] is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    /// The signal.
    Time,
    /// Its Fourier transform.
    Freq,
}

/// `a * b` of complex numbers, given in double precision.
fn times((a, b): (f64, f64), (c, d): (f64, f64)) -> (f64, f64) {
    (a * c - b * d, a * d + b * c)
}

/// `scipy.signal.resample`: `num` samples of the periodic signal `x` along `axis`, by cutting its
/// spectrum or padding it with zeros. The spectrum is first multiplied by `window`, which has a
/// value for every frequency of `x`, in the order of [`numers::fft::fftfreq`].
pub fn resample(
    x: &Array,
    num: usize,
    axis: isize,
    window: Option<&Array>,
    domain: Domain,
) -> Result<Array> {
    let axis = axis_of(axis, x.ndim())?;
    let n = x.shape()[axis];
    if num == 0 || n == 0 {
        return Err(Error::Value("Invalid number of data points (0)".into()));
    }
    let x = x.moveaxis(&[axis as isize], &[-1])?;
    let x = x.astype(match x.dtype() {
        DType::F32 | DType::F64 | DType::C64 | DType::C128 => x.dtype(),
        DType::F16 => DType::F32,
        _ => DType::F64,
    })?;
    let window_dtype = window.map(Array::dtype);
    let window = match window {
        Some(w) if w.shape() != [n] => {
            return Err(Error::Value(format!(
                "window length is not equal to the number of frequency bins, {n}"
            )));
        }
        Some(w) => Some(rows::<faer::c64>(w, 0)?.0),
        None => None,
    };
    let window = window.as_deref();
    let scale = n as f64 / num as f64;
    let moved = |out: Array| Ok(contiguous(&out.moveaxis(&[-1], &[axis as isize])?));

    if domain == Domain::Time && !x.dtype().is_complex() {
        // The one-sided transform, and a window that is the mean of both sides.
        let spectrum = rfft(&x, None, -1, Norm::Backward)?;
        let half = n / 2 + 1;
        let window: Option<Vec<(f64, f64)>> = window.map(|w| {
            (0..half)
                .map(|i| match i {
                    0 => (w[0].re, w[0].im),
                    i => ((w[i].re + w[n - i].re) / 2.0, (w[i].im + w[n - i].im) / 2.0),
                })
                .collect()
        });
        fn cut<T: Field>(
            spectrum: &Array,
            window: Option<&[(f64, f64)]>,
            [n, num]: [usize; 2],
            scale: f64,
        ) -> Result<Array> {
            let (data, mut shape) = rows::<T>(spectrum, spectrum.ndim() - 1)?;
            let (m, half) = (num.min(n), n / 2 + 1);
            let kept = m / 2 + 1;
            let mut out = Vec::new();
            for row in data.chunks_exact(half) {
                for (i, x) in row[..kept].iter().enumerate() {
                    let mut x = (x.re(), x.im());
                    if let Some(w) = window {
                        x = times(x, w[i]);
                    }
                    // The bin that has no pair in one of the two lengths.
                    let unpaired = match m % 2 == 0 && num != n && i == m / 2 {
                        true if num < n => 2.0,
                        true => 0.5,
                        false => 1.0,
                    };
                    out.push(T::parts(x.0 * unpaired / scale, x.1 * unpaired / scale));
                }
            }
            *shape.last_mut().expect("has the axis") = kept;
            let last = shape.len() - 1;
            from_rows(out, &shape, last)
        }
        let cut = with_field!(spectrum.dtype(), T => cut::<T>(&spectrum, window.as_deref(), [n, num], scale))?;
        return moved(irfft(&cut, Some(num), -1, Norm::Backward)?);
    }

    let spectrum = match domain {
        Domain::Time => fft(&x, None, -1, Norm::Backward)?,
        Domain::Freq => x,
    };
    let mut dtype = promote_types(spectrum.dtype(), DType::C64)?;
    if let Some(d) = window_dtype {
        dtype = promote_types(dtype, d)?;
    }
    fn fold<T: Field>(
        spectrum: &Array,
        window: Option<&[faer::c64]>,
        num: usize,
        scale: f64,
    ) -> Result<Array> {
        let (data, mut shape) = rows::<T>(spectrum, spectrum.ndim() - 1)?;
        let n = spectrum.shape()[spectrum.ndim() - 1];
        let m = num.min(n);
        let kept = m / 2 + 1;
        let count: usize = shape[..shape.len() - 1].iter().product();
        let mut out = vec![T::zero(); count * num];
        for r in 0..count {
            let mut x: Vec<T> = data[r * n..(r + 1) * n].to_vec();
            if let Some(w) = window {
                for (x, w) in x.iter_mut().zip(w) {
                    let (re, im) = times((x.re(), x.im()), (w.re, w.im));
                    *x = T::parts(re, im);
                }
            }
            let y = &mut out[r * num..(r + 1) * num];
            // Up to the Nyquist frequency, then the negative ones.
            y[..kept].copy_from_slice(&x[..kept]);
            if kept < m {
                y[num - (m - kept)..].copy_from_slice(&x[n - (m - kept)..]);
            }
            if m.is_multiple_of(2) {
                if num < n {
                    // The pair becomes one bin.
                    y[num - m / 2] += x[n - m / 2];
                } else if n < num {
                    y[m / 2] *= T::parts(0.5, 0.0);
                    y[num - m / 2] = y[m / 2];
                }
            }
            for y in y {
                *y = T::parts(y.re() / scale, y.im() / scale);
            }
        }
        *shape.last_mut().expect("has the axis") = num;
        let last = shape.len() - 1;
        from_rows(out, &shape, last)
    }
    let folded = with_field!(dtype, T => fold::<T>(&spectrum, window, num, scale))?;
    moved(ifft(&folded, None, -1, Norm::Backward)?)
}

/// The filter of [`resample_poly`], which is applied at `up` times the rate of the input.
#[derive(Clone, Debug)]
pub enum Taps {
    /// A low-pass filter of this window, designed as `firwin` of SciPy does.
    Window(Window),
    /// These coefficients.
    Coefficients(Array),
}

/// What [`resample_poly`] takes to lie beyond the ends of a signal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Padding {
    /// The mean along the axis.
    Mean,
    /// The median along the axis.
    Median,
    /// The minimum along the axis.
    Minimum,
    /// The maximum along the axis.
    Maximum,
    /// As [`upfirdn`] extends it.
    Extend(Extension),
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The coefficients of a low-pass filter of the length of `window`, its values, with the cutoff
/// `cutoff` relative to the Nyquist frequency and a gain of 1 at the frequency 0: what `firwin` of
/// SciPy designs.
pub fn low_pass(window: &Array, cutoff: f64) -> Result<Array> {
    let window = lend::<f64>(window, window.shape())?;
    let mid = (window.len() as f64 - 1.0) / 2.0;
    let mut h: Vec<f64> = window
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let x = std::f64::consts::PI * cutoff * (i as f64 - mid);
            let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
            cutoff * sinc * w
        })
        .collect();
    let sum: f64 = h.iter().sum();
    h.iter_mut().for_each(|h| *h /= sum);
    let n = h.len();
    Array::from_vec(h, &[n])
}

/// `scipy.signal.resample_poly`: `x` at `up / down` times its rate along `axis`, by [`upfirdn`]
/// with a low-pass filter, centred on the signal.
pub fn resample_poly(
    x: &Array,
    up: usize,
    down: usize,
    axis: isize,
    taps: &Taps,
    padding: Padding,
) -> Result<Array> {
    if up < 1 || down < 1 {
        return Err(Error::Value("up and down must be >= 1".into()));
    }
    let g = gcd(up, down);
    let (up, down) = (up / g, down / g);
    if up == 1 && down == 1 {
        return Ok(x.copy(Order::C));
    }
    let axis = axis_of(axis, x.ndim())?;
    let n_in = x.shape()[axis];
    let n_out = (n_in * up).div_ceil(down);

    let h = match taps {
        Taps::Coefficients(h) if h.ndim() > 1 => {
            return Err(Error::Value("window must be 1-D".into()));
        }
        Taps::Coefficients(h) => h.clone(),
        Taps::Window(window) => {
            let rate = up.max(down);
            let h = low_pass(
                &get_window(window, 20 * rate + 1, false)?,
                1.0 / rate as f64,
            )?;
            match x.dtype().is_float() || x.dtype().is_complex() {
                true => h.astype(x.dtype())?,
                false => h,
            }
        }
    };
    if h.is_empty() {
        return Err(Error::Value("h must be 1-D with non-zero length".into()));
    }
    let half = (h.len() - 1) / 2;
    // Zeros around the filter put the output samples at its centre.
    let before = down - half % down;
    let remove = (half + before) / down;
    let mut after = 0;
    while upfirdn_len(h.len() + before + after, n_in, up, down) < n_out + remove {
        after += 1;
    }
    let scaled = op(
        Ufunc::Multiply,
        &h,
        &Array::from_vec(vec![up as i64], &[1])?.astype(match h.dtype().is_integer() {
            true => DType::I64,
            false => h.dtype(),
        })?,
    )?;
    let pad = [(before, after)];
    let h = numers::manip::pad(
        &scaled,
        &pad,
        numers::PadMode::Constant,
        numers::Scalar::I64(0),
    )?;
    let h = contiguous(&h);

    let keep = Some(&[axis as isize][..]);
    let background = match padding {
        Padding::Mean => Some(reduce(x, Reduction::Mean, keep, true, 0.0)?),
        // numers sorts in place what it may not write to.
        Padding::Median => Some(median(&contiguous(x), Some(axis as isize), true)?),
        Padding::Minimum => Some(reduce(x, Reduction::Min, keep, true, 0.0)?),
        Padding::Maximum => Some(reduce(x, Reduction::Max, keep, true, 0.0)?),
        Padding::Extend(_) => None,
    };
    let zero = Extension::Constant(Complex { re: 0.0, im: 0.0 });
    let y = match (&background, padding) {
        (Some(background), _) => {
            let dtype = promote_types(x.dtype(), background.dtype())?;
            let x = op(Ufunc::Subtract, &x.astype(dtype)?, background)?;
            upfirdn(&h, &x, up, down, axis as isize, zero)?
        }
        (None, Padding::Extend(extension)) => upfirdn(&h, x, up, down, axis as isize, extension)?,
        (None, _) => unreachable!("the others have a background"),
    };
    let y = contiguous(&y.slice(axis, remove, 1, n_out)?);
    match background {
        Some(background) => op(Ufunc::Add, &y, &background)?.astype(y.dtype()),
        None => Ok(y),
    }
}
