//! `scipy.signal.ShortTimeFFT` and its dual windows.

use std::f64::consts::SQRT_2;

use faer::c64;
use numers::complex::real;
use numers::fft::{Norm, fft, fftfreq, fftshift, ifft, irfft, rfft, rfftfreq};
use numers::manip::{PadOptions, pad_with};
use numers::ufunc::{self, Arg, Ufunc};
use numers::{Array, DType, Error, PadMode, Result};

use super::indices;
use crate::field::{load, store};

/// How a signal goes on beyond its ends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SlicePadding {
    #[default]
    Zeros,
    /// The value at the end.
    Edge,
    /// Mirrored.
    Even,
    /// Mirrored about the value at the end.
    Odd,
}

/// Which frequencies a transform has, and in which order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FftMode {
    TwoSided,
    /// Two-sided with 0 in the middle.
    Centered,
    #[default]
    OneSided,
    /// One-sided, with the other half added onto it.
    OneSided2X,
}

/// What the window of a [`ShortTimeFft`] is scaled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StftScaling {
    Magnitude,
    Psd,
    Unitary,
}

/// Which slices of a signal a [`ShortTimeFft`] takes. The default is all of them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Slices {
    /// The first slice, by default [`ShortTimeFft::pre_padding`]'s.
    pub p0: Option<isize>,
    /// The end of the slices, by default [`ShortTimeFft::post_padding`]'s.
    pub p1: Option<isize>,
    /// The sample of the signal at which the time is 0, counted from its start.
    pub k_offset: isize,
    pub padding: SlicePadding,
}

/// Applied to the slices, in an array whose last axis runs within a slice, before the window.
pub type Detrend<'a> = Option<&'a mut dyn FnMut(&Array) -> Result<Array>>;

/// `a` with the indices `at` along its last axis.
pub(super) fn take_last(a: &Array, at: impl IntoIterator<Item = usize>) -> Result<Array> {
    a.take(&indices(at)?, Some(-1))
}

fn reshaped(a: &Array, shape: &[usize]) -> Result<Array> {
    let a = a.copy(numers::Order::C);
    a.reshape(shape)
        .ok_or_else(|| Error::Value("cannot reshape the array".into()))
}

/// The `len` numbers from `start` on of the signals along the last axis of `x`, which go on beyond
/// their ends as `padding` says.
pub(super) fn padded(x: &Array, start: isize, len: usize, padding: SlicePadding) -> Result<Array> {
    let n = x.shape()[x.ndim() - 1] as isize;
    let end = start + len as isize;
    let low = start.max(0).min(n);
    let high = end.min(n).max(low);
    let inner = take_last(x, (low..high).map(|i| i as usize))?;
    let before = (low - start).max(0) as usize;
    let after = len.saturating_sub(before + (high - low) as usize);
    let mut width = vec![(0, 0); x.ndim()];
    width[x.ndim() - 1] = (before, after);
    let mode = match padding {
        SlicePadding::Zeros => PadMode::Constant,
        SlicePadding::Edge => PadMode::Edge,
        SlicePadding::Even | SlicePadding::Odd => PadMode::Reflect,
    };
    let options = PadOptions {
        odd: padding == SlicePadding::Odd,
        ..Default::default()
    };
    let out = pad_with(&inner, &width, mode, options)?;
    // A start further before the signal than `len` pads more than asked for.
    take_last(&out, 0..len)
}

/// The `count` slices of `m` numbers, `hop` apart, of the signals along the last axis of `x`: the
/// shape of `x` with its last axis replaced by `[count, m]`.
pub(super) fn slices_of(x: &Array, count: usize, m: usize, hop: usize) -> Result<Array> {
    let at = (0..count).flat_map(|p| (p * hop..p * hop + m).collect::<Vec<_>>());
    let out = take_last(x, at)?;
    let mut shape = x.shape()[..x.ndim() - 1].to_vec();
    shape.extend([count, m]);
    reshaped(&out, &shape)
}

/// `a` as double precision numbers, real or complex.
pub(super) fn double(a: &Array) -> Result<Array> {
    a.astype(match a.dtype().is_complex() {
        true => DType::C128,
        false => DType::F64,
    })
}

/// The product of two arrays, broadcast.
pub(super) fn times(a: &Array, b: &Array) -> Result<Array> {
    let out = ufunc::call(Ufunc::Multiply, &[Arg::Array(a), Arg::Array(b)], None)?;
    Ok(out.array)
}

/// The transform of length `n` of real `x` along its last axis, one-sided if `onesided`.
pub(super) fn transform(x: &Array, n: usize, onesided: bool) -> Result<Array> {
    match onesided {
        true if x.dtype().is_complex() => Err(Error::Type(
            "a one-sided spectrum needs real numbers".into(),
        )),
        true => rfft(x, Some(n), -1, Norm::Backward),
        false => fft(x, Some(n), -1, Norm::Backward),
    }
}

/// `a` with the column of each frequency but 0 and, for even `n`, `n / 2` times `factor`.
pub(super) fn double_sided(a: &Array, n: usize, factor: f64) -> Result<Array> {
    let mut data = load::<c64>(a, a.shape())?;
    let bins = n / 2 + 1;
    for row in data.chunks_exact_mut(bins) {
        for y in &mut row[1..n.div_ceil(2)] {
            *y *= factor;
        }
    }
    store(data, a.shape())
}

/// The window of `ShortTimeFFT`, and how it moves over a signal.
///
/// ```
/// use numers::Array;
/// use sciers::signal::{ShortTimeFft, Slices};
///
/// let window = Array::from_vec(vec![0.0, 0.5, 1.0, 0.5], &[4])?;
/// let stft = ShortTimeFft::new(&window, 2, 8.0)?;
/// let x = Array::from_vec(vec![1.0; 8], &[8])?;
/// let s = stft.stft(&x, &Slices::default(), None, -1)?;
/// assert_eq!(s.shape(), &[3, 5]);
/// let y = stft.istft(&s, 0, Some(8), -2, -1)?;
/// assert!(y.to_vec::<f64>().unwrap().iter().all(|y| (y - 1.0).abs() < 1e-12));
/// # Ok::<(), sciers::Error>(())
/// ```
#[derive(Clone)]
pub struct ShortTimeFft {
    /// The window, real or complex.
    pub win: Array,
    /// The dual window, the canonical one if `None`.
    pub dual_win: Option<Array>,
    /// The samples between two slices.
    pub hop: usize,
    /// The sampling frequency.
    pub fs: f64,
    pub fft_mode: FftMode,
    /// The length of the transforms, at least that of the window.
    pub mfft: usize,
    /// The sample of a slice, counted from its middle, that the phases refer to. `None` leaves
    /// the slices as they are.
    pub phase_shift: Option<isize>,
    pub scaling: Option<StftScaling>,
}

impl ShortTimeFft {
    /// One-sided transforms of the length of the window, with phases about its middle.
    pub fn new(win: &Array, hop: usize, fs: f64) -> Result<Self> {
        let stft = Self {
            mfft: win.len(),
            win: win.clone(),
            dual_win: None,
            hop,
            fs,
            fft_mode: FftMode::OneSided,
            phase_shift: Some(0),
            scaling: None,
        };
        stft.check()?;
        Ok(stft)
    }

    fn check(&self) -> Result<()> {
        if self.win.ndim() != 1 || self.win.is_empty() {
            return Err(Error::Value("the window must be 1-dimensional".into()));
        }
        if self.hop == 0 || self.mfft < self.win.len() {
            return Err(Error::Value(
                "hop must be positive, and mfft at least the length of the window".into(),
            ));
        }
        Ok(())
    }

    /// The length of the window.
    pub fn m_num(&self) -> usize {
        self.win.len()
    }

    /// The sample of the window that is on the time of its slice.
    pub fn m_num_mid(&self) -> usize {
        self.win.len() / 2
    }

    /// The number of frequencies.
    pub fn f_pts(&self) -> usize {
        match self.onesided() {
            true => self.mfft / 2 + 1,
            false => self.mfft,
        }
    }

    fn onesided(&self) -> bool {
        matches!(self.fft_mode, FftMode::OneSided | FftMode::OneSided2X)
    }

    fn window(&self) -> Result<Vec<c64>> {
        self.check()?;
        load::<c64>(&self.win, self.win.shape())
    }

    /// The squares of the moduli of the window.
    fn energy(&self) -> Result<Vec<f64>> {
        Ok(self.window()?.iter().map(|w| w.norm_sqr()).collect())
    }

    /// The factor that scales the window for magnitudes: 1 if it already is.
    pub fn fac_magnitude(&self) -> Result<f64> {
        Ok(match self.scaling {
            Some(StftScaling::Magnitude) => 1.0,
            _ => 1.0 / self.window()?.iter().sum::<c64>().norm(),
        })
    }

    /// The factor that scales the window for power spectral densities: 1 if it already is.
    pub fn fac_psd(&self) -> Result<f64> {
        Ok(match self.scaling {
            Some(StftScaling::Psd) => 1.0,
            _ => 1.0 / (self.energy()?.iter().sum::<f64>() / self.fs.recip()).sqrt(),
        })
    }

    /// Scales the window and the dual window, and gives the factor of the window.
    pub fn scale_to(&mut self, scaling: StftScaling) -> Result<f64> {
        if self.scaling == Some(scaling) {
            return Ok(1.0);
        }
        let factor = match scaling {
            StftScaling::Magnitude => self.fac_magnitude()?,
            StftScaling::Psd => self.fac_psd()?,
            StftScaling::Unitary => {
                return Err(Error::Value("a window cannot be scaled to unitary".into()));
            }
        };
        self.win = times(&self.win, &Array::from_vec(vec![factor], &[1])?)?;
        if let Some(dual) = &self.dual_win {
            self.dual_win = Some(times(dual, &Array::from_vec(vec![1.0 / factor], &[1])?)?);
        }
        self.scaling = Some(scaling);
        Ok(factor)
    }

    /// The first sample that a slice with a nonzero part of the window in the signal reaches, and
    /// the number of that slice.
    pub fn pre_padding(&self) -> Result<(isize, isize)> {
        let w2 = self.energy()?;
        let (m, hop) = (w2.len() as isize, self.hop as isize);
        let mut k = -(self.m_num_mid() as isize);
        let mut p = 0;
        loop {
            let next = k - hop;
            if next + m <= 0 || w2[(m + next).max(0) as usize..].iter().all(|&w| w == 0.0) {
                return Ok((k, -p));
            }
            (k, p) = (next, p + 1);
        }
    }

    fn check_length(&self, n: usize) -> Result<isize> {
        if n < self.m_num() - self.m_num_mid() {
            return Err(Error::Value(format!(
                "the signal needs at least {} samples",
                self.m_num() - self.m_num_mid()
            )));
        }
        Ok(n as isize)
    }

    /// The end of the last slice with a nonzero part of the window in a signal of `n` samples,
    /// and the end of the numbers of the slices.
    pub fn post_padding(&self, n: usize) -> Result<(isize, isize)> {
        let n = self.check_length(n)?;
        let w2 = self.energy()?;
        let (m, hop) = (w2.len() as isize, self.hop as isize);
        let mut q = n / hop;
        loop {
            let k = q * hop - self.m_num_mid() as isize;
            let next = k + hop;
            if next >= n || w2[..(n - next).min(m) as usize].iter().all(|&w| w == 0.0) {
                return Ok((k + m, q + 1));
            }
            q += 1;
        }
    }

    /// The end of the slices that are partly before the signal: in samples, and in slices.
    pub fn lower_border_end(&self) -> Result<(isize, isize)> {
        let w2 = self.energy()?;
        let first = w2.iter().position(|&w| w != 0.0);
        let first = first.ok_or_else(|| Error::Value("the window is all zeros".into()))?;
        let (m, hop) = (w2.len() as isize, self.hop as isize);
        let mut k = first as isize - self.m_num_mid() as isize;
        let mut q = 0;
        while k <= hop {
            if k + hop >= 0 {
                return Ok((k + m, q + 1));
            }
            (k, q) = (k + hop, q + 1);
        }
        Ok((0, self.pre_padding()?.1.max(0)))
    }

    /// Where the slices that are partly after a signal of `n` samples begin: in samples, and in
    /// slices.
    pub fn upper_border_begin(&self, n: usize) -> Result<(isize, isize)> {
        let n = self.check_length(n)?;
        let w2 = self.energy()?;
        let (m, hop) = (w2.len() as isize, self.hop as isize);
        let mid = self.m_num_mid() as isize;
        let mut q = n / hop + 1;
        let end = ((n - m).div_euclid(hop) - 1).max(-1);
        while q > end {
            let k = q * hop + (m - mid);
            if k <= n || w2[(m + n - k).max(0) as usize..].iter().all(|&w| w == 0.0) {
                return Ok(((q + 1) * hop - mid, q + 1));
            }
            q -= 1;
        }
        Err(Error::Value("the window is all zeros".into()))
    }

    /// The slices from `p0` to `p1` that a signal of `n` samples has.
    pub fn p_range(
        &self,
        n: usize,
        p0: Option<isize>,
        p1: Option<isize>,
    ) -> Result<(isize, isize)> {
        let (min, max) = (self.pre_padding()?.1, self.post_padding(n)?.1);
        let (p0, p1) = (p0.unwrap_or(min), p1.unwrap_or(max));
        if !(min <= p0 && p0 < p1 && p1 <= max) {
            return Err(Error::Value(format!(
                "{min} <= p0 < p1 <= {max} does not hold for p0={p0}, p1={p1}"
            )));
        }
        Ok((p0, p1))
    }

    /// The times of the slices.
    pub fn t(
        &self,
        n: usize,
        p0: Option<isize>,
        p1: Option<isize>,
        k_offset: isize,
    ) -> Result<Array> {
        let (p0, p1) = self.p_range(n, p0, p1)?;
        let period = self.fs.recip();
        let (step, start) = (period * self.hop as f64, k_offset as f64 * period);
        let t: Vec<f64> = (p0..p1).map(|p| p as f64 * step + start).collect();
        let len = t.len();
        Array::from_vec(t, &[len])
    }

    /// The frequencies.
    pub fn f(&self) -> Result<Array> {
        let period = self.fs.recip();
        match self.fft_mode {
            FftMode::OneSided | FftMode::OneSided2X => rfftfreq(self.mfft, period),
            FftMode::TwoSided => fftfreq(self.mfft, period),
            FftMode::Centered => fftshift(&fftfreq(self.mfft, period)?, None),
        }
    }

    /// The slices of the signals along the last axis of `x`, without the window: the shape of `x`
    /// with its last axis replaced by `[p1 - p0, m_num]`.
    pub fn segments(
        &self,
        x: &Array,
        p0: isize,
        p1: isize,
        k_offset: isize,
        padding: SlicePadding,
    ) -> Result<Array> {
        self.check()?;
        if p1 <= p0 || x.ndim() == 0 {
            return Err(Error::Value("there are no slices".into()));
        }
        let (count, m) = ((p1 - p0) as usize, self.m_num());
        let start = p0 * self.hop as isize - self.m_num_mid() as isize + k_offset;
        let x = padded(x, start, (count - 1) * self.hop + m, padding)?;
        slices_of(&x, count, m, self.hop)
    }

    fn two_sided_factor(&self) -> f64 {
        match self.scaling {
            Some(StftScaling::Psd) => SQRT_2,
            _ => 2.0,
        }
    }

    /// The indices that turn `len` numbers by `shift` to the right.
    fn turned(len: usize, shift: usize, take: usize) -> impl Iterator<Item = usize> {
        (0..take).map(move |i| (i + len - shift % len) % len)
    }

    fn turn(&self) -> Option<usize> {
        let m = self.m_num() as isize;
        let mid = self.m_num_mid() as isize;
        self.phase_shift.map(|p| (p + mid).rem_euclid(m) as usize)
    }

    /// The spectra of slices that already have the window, along their last axis.
    pub fn fft(&self, x: &Array) -> Result<Array> {
        self.check()?;
        let mut x = double(x)?;
        if let Some(turn) = self.turn() {
            let mut width = vec![(0, 0); x.ndim()];
            let len = x.shape()[x.ndim() - 1];
            width[x.ndim() - 1] = (0, self.mfft.saturating_sub(len));
            x = pad_with(&x, &width, PadMode::Constant, PadOptions::default())?;
            let len = x.shape()[x.ndim() - 1];
            x = take_last(&x, Self::turned(len, len - turn % len, len))?;
        }
        let out = transform(&x, self.mfft, self.onesided())?;
        match self.fft_mode {
            FftMode::Centered => fftshift(&out, Some(&[-1])),
            FftMode::OneSided2X => double_sided(&out, self.mfft, self.two_sided_factor()),
            _ => Ok(out),
        }
    }

    /// The slices, without the window, of spectra along the last axis of `s`.
    pub fn ifft(&self, s: &Array) -> Result<Array> {
        self.check()?;
        let n = Some(self.mfft);
        // In double precision, also for single precision spectra, as the forward transform.
        let s = &s.astype(DType::C128)?;
        let x = match self.fft_mode {
            FftMode::TwoSided => ifft(s, n, -1, Norm::Backward)?,
            FftMode::Centered => {
                let len = s.shape()[s.ndim() - 1];
                let s = take_last(s, Self::turned(len, len - len / 2, len))?;
                ifft(&s, n, -1, Norm::Backward)?
            }
            FftMode::OneSided => irfft(s, n, -1, Norm::Backward)?,
            FftMode::OneSided2X => {
                let s = double_sided(s, self.mfft, self.two_sided_factor().recip())?;
                irfft(&s, n, -1, Norm::Backward)?
            }
        };
        let len = x.shape()[x.ndim() - 1];
        take_last(
            &x,
            Self::turned(len, self.turn().unwrap_or(0), self.m_num()),
        )
    }

    /// The short-time Fourier transform of `x` along `axis`, with the frequencies in place of that
    /// axis and the slices in a new last axis, in `complex128`.
    pub fn stft(
        &self,
        x: &Array,
        slices: &Slices,
        detrend: Detrend<'_>,
        axis: isize,
    ) -> Result<Array> {
        self.check()?;
        if self.onesided() && x.dtype().is_complex() {
            return Err(Error::Type(
                "a one-sided spectrum needs real numbers".into(),
            ));
        }
        let at = resolve(axis, x.ndim())?;
        let n = x.shape()[at];
        let (p0, p1) = self.p_range(n, slices.p0, slices.p1)?;
        let x = x.moveaxis(&[at as isize], &[-1])?;
        let mut segments = double(&self.segments(&x, p0, p1, slices.k_offset, slices.padding)?)?;
        if let Some(detrend) = detrend {
            segments = detrend(&segments)?;
        }
        let win = match self.win.dtype().is_complex() {
            true => conjugated(&self.window()?)?,
            false => double(&self.win)?,
        };
        let out = self.fft(&times(&segments, &win)?)?;
        frequencies_to(&out, at)
    }

    /// The squared moduli of the transform of `x`, or with `y` the products of the transform of
    /// `x` with the conjugate of that of `y`.
    pub fn spectrogram(
        &self,
        x: &Array,
        y: Option<&Array>,
        slices: &Slices,
        mut detrend: Detrend<'_>,
        axis: isize,
    ) -> Result<Array> {
        let first = match &mut detrend {
            Some(d) => self.stft(x, slices, Some(&mut **d), axis)?,
            None => self.stft(x, slices, None, axis)?,
        };
        let a = load::<c64>(&first, first.shape())?;
        let Some(y) = y else {
            return store(
                a.iter().map(|a| a.norm_sqr()).collect::<Vec<f64>>(),
                first.shape(),
            );
        };
        let second = self.stft(y, slices, detrend, axis)?;
        if second.shape() != first.shape() {
            return Err(Error::Value(
                "x and y give spectra of different shapes".into(),
            ));
        }
        let b = load::<c64>(&second, second.shape())?;
        store(
            a.iter().zip(&b).map(|(a, b)| a * b.conj()).collect(),
            first.shape(),
        )
    }

    /// The samples from `k0` to `k1` (the end of the last slice by default) of the signal whose
    /// transform `s` is, with the frequencies along `f_axis` and the slices along `t_axis`. Real
    /// for a one-sided transform.
    pub fn istft(
        &self,
        s: &Array,
        k0: isize,
        k1: Option<isize>,
        f_axis: isize,
        t_axis: isize,
    ) -> Result<Array> {
        self.check()?;
        let (mut f, mut t) = (resolve(f_axis, s.ndim())?, resolve(t_axis, s.ndim())?);
        if f == t || s.shape()[f] != self.f_pts() {
            return Err(Error::Value(
                "the frequencies need an axis of their own, of f_pts numbers".into(),
            ));
        }
        let s = s.moveaxis(&[f as isize, t as isize], &[-1, -2])?;
        let (hop, m, mid) = (
            self.hop as isize,
            self.m_num() as isize,
            self.m_num_mid() as isize,
        );
        let count = s.shape()[s.ndim() - 2] as isize;
        let (k_min, p_min) = self.pre_padding()?;
        let q_max = count + p_min;
        let k_max = (q_max - 1) * hop + m - mid;
        let k1 = k1.unwrap_or(k_max);
        if !(k_min <= k0 && k0 < k1 && k1 <= k_max && k1 - k0 >= m - mid) {
            return Err(Error::Value(format!(
                "{k_min} <= k0 < k1 <= {k_max} with k1 - k0 >= {} does not hold",
                m - mid
            )));
        }
        let q0 = match k0 >= 0 {
            true => k0 / hop + p_min,
            false => k0.div_euclid(hop),
        }
        .max(p_min);
        let q1 = self.post_padding(k1.max(0) as usize)?.1.min(q_max);
        let nearest = |k: isize, up: bool| match k.rem_euclid(hop) {
            0 => k,
            _ => (k.div_euclid(hop) + isize::from(up)) * hop,
        };
        let len = nearest(k1, true) - nearest(k0, false) + m - mid;

        let used = s.take(&indices((q0..q1).map(|q| (q - p_min) as usize))?, Some(-2))?;
        let slices = self.ifft(&used)?;
        let dual = match &self.dual_win {
            Some(dual) => dual.clone(),
            None => dual_window(&self.win, self.hop)?,
        };
        let slices = times(&slices, &dual)?;

        let outer = &s.shape()[..s.ndim() - 2];
        let batches: usize = outer.iter().product();
        let (len, keep) = (len.max(0) as usize, (k1 - k0) as usize);
        let mut shape = outer.to_vec();
        shape.push(keep);
        let data = load::<c64>(&slices, slices.shape())?;
        let mut out = vec![c64::new(0.0, 0.0); batches * keep];
        let rows = data.chunks_exact(((q1 - q0).max(1) * m) as usize);
        for (row, slices) in out.chunks_exact_mut(keep.max(1)).zip(rows) {
            for (q, slice) in (q0..q1).zip(slices.chunks_exact(m as usize)) {
                let mut i0 = q * hop - mid;
                let i1 = (i0 + m).min(len as isize + k0);
                let (mut j0, j1) = (0, i1 - i0);
                if i0 < k0 {
                    j0 += k0 - i0;
                    i0 = k0;
                }
                if j1 <= j0 {
                    continue;
                }
                let part = &slice[j0 as usize..j1 as usize];
                for (x, y) in row.iter_mut().skip((i0 - k0) as usize).zip(part) {
                    *x += y;
                }
            }
        }
        let mut out = store(out, &shape)?;
        if self.onesided() {
            out = real(&out)?.copy(numers::Order::C);
        }
        if out.ndim() > 1 {
            // As SciPy places the axis of the samples.
            if f >= out.ndim() {
                f = t;
            }
            t = f;
            out = out.moveaxis(&[-1], &[t as isize])?.copy(numers::Order::C);
        }
        Ok(out)
    }
}

fn conjugated(w: &[c64]) -> Result<Array> {
    store(w.iter().map(|w| w.conj()).collect(), &[w.len()])
}

pub(super) fn resolve(axis: isize, ndim: usize) -> Result<usize> {
    let a = if axis < 0 { axis + ndim as isize } else { axis };
    usize::try_from(a)
        .ok()
        .filter(|&a| a < ndim)
        .ok_or_else(|| {
            Error::Value(format!(
                "axis {axis} is out of bounds for {ndim} dimensions"
            ))
        })
}

/// Spectra of shape `(.., slices, frequencies)` with the frequencies at `axis` and the slices last.
pub(super) fn frequencies_to(a: &Array, axis: usize) -> Result<Array> {
    let a = a.moveaxis(&[-1], &[axis as isize])?;
    Ok(a.copy(numers::Order::C))
}

/// The canonical dual of the window `win` moved by `hop`, with which the transform can be undone.
pub fn dual_window(win: &Array, hop: usize) -> Result<Array> {
    if hop == 0 || hop > win.len() || win.ndim() != 1 {
        return Err(Error::Value(format!(
            "hop={hop} is larger than window length of {} => STFT not invertible!",
            win.len()
        )));
    }
    let w = load::<c64>(win, win.shape())?;
    let w2: Vec<f64> = w.iter().map(|w| w.norm_sqr()).collect();
    let sum = overlapped(&w2, hop);
    let resolution = match win.dtype() {
        DType::F32 | DType::C64 => 1e-6,
        _ => 1e-15,
    };
    let least = resolution * sum.iter().fold(0.0, |a: f64, &b| a.max(b));
    if !sum.iter().all(|&s| s >= least) {
        return Err(Error::Value(
            "Short-time Fourier Transform not invertible!".into(),
        ));
    }
    let dual: Vec<c64> = w.iter().zip(&sum).map(|(w, s)| w / *s).collect();
    of_kind(dual, win.dtype())
}

/// The sum of `w` and of itself moved by all multiples of `hop`.
fn overlapped<T: Copy + std::ops::AddAssign>(w: &[T], hop: usize) -> Vec<T> {
    let mut sum = w.to_vec();
    for k in (hop..w.len()).step_by(hop) {
        for i in k..w.len() {
            sum[i] += w[i - k];
            sum[i - k] += w[i];
        }
    }
    sum
}

/// The numbers in the precision and kind of `dtype`, or in `float64` for integers.
fn of_kind(data: Vec<c64>, dtype: DType) -> Result<Array> {
    let n = data.len();
    let out = store(data, &[n])?;
    match dtype {
        DType::C64 | DType::C128 => out.astype(dtype),
        DType::F32 => real(&out)?.astype(DType::F32),
        _ => real(&out)?.astype(DType::F64),
    }
}

/// `scipy.signal.closest_STFT_dual_window`: the dual of `win` that is closest to `desired` times a
/// factor, and that factor. Without `scaled` the factor is 1.
pub fn closest_stft_dual_window(
    win: &Array,
    hop: usize,
    desired: &Array,
    scaled: bool,
) -> Result<(Array, numers::Complex<f64>)> {
    if desired.shape() != win.shape() {
        return Err(Error::Value("the windows must have equal lengths".into()));
    }
    let canonical = dual_window(win, hop)?;
    let w = load::<c64>(win, win.shape())?;
    let d = load::<c64>(desired, desired.shape())?;
    let dual = load::<c64>(&canonical, canonical.shape())?;
    let product: Vec<c64> = w.iter().zip(&d).map(|(w, d)| w.conj() * d).collect();
    let q: Vec<c64> = overlapped(&product, hop)
        .iter()
        .zip(&dual)
        .map(|(s, w)| s * w)
        .collect();
    let mut alpha = c64::new(1.0, 0.0);
    if scaled {
        let above: c64 = q.iter().zip(&dual).map(|(q, w)| q.conj() * w).sum();
        let below: f64 = q.iter().map(|q| q.norm_sqr()).sum();
        let resolution = match canonical.dtype() {
            DType::F32 | DType::C64 => 1e-6,
            _ => 1e-15,
        };
        if !(above.norm() > 0.0 && below > resolution) {
            return Err(Error::Value(
                "Unable to calculate scaled closest dual window due to numerically unstable \
                 scaling factor! Try setting parameter `scaled` to False."
                    .into(),
            ));
        }
        alpha = above / below;
    }
    let out: Vec<c64> = dual
        .iter()
        .zip(&d)
        .zip(&q)
        .map(|((w, d), q)| match scaled {
            true => w + alpha * (d - q),
            false => w + d - q,
        })
        .collect();
    let kind = numers::promote_types(canonical.dtype(), desired.dtype())?;
    Ok((
        of_kind(out, kind)?,
        numers::Complex::new(alpha.re, alpha.im),
    ))
}

/// `desired` with each set of samples `hop` apart scaled to norm 1: the window that is its own
/// dual.
pub fn window_equals_dual(desired: &Array, hop: usize) -> Result<Array> {
    let w = load::<c64>(desired, desired.shape())?;
    if desired.ndim() != 1 || hop == 0 || hop > w.len() {
        return Err(Error::Value(
            "hop must be between 1 and the window length".into(),
        ));
    }
    let resolution = match desired.dtype() {
        DType::F32 | DType::C64 => 1e-6,
        _ => 1e-15,
    };
    let largest = w.iter().fold(f64::NEG_INFINITY, |a, w| a.max(w.re));
    let mut out = w.clone();
    for m in 0..hop {
        let norm = w[m..]
            .iter()
            .step_by(hop)
            .map(|w| w.norm_sqr())
            .sum::<f64>()
            .sqrt();
        if norm.is_nan() || norm <= resolution * largest {
            return Err(Error::Value(format!(
                "Parameter desired_win does not have valid STFT dual window for hop={hop}!"
            )));
        }
        out[m..].iter_mut().step_by(hop).for_each(|w| *w /= norm);
    }
    of_kind(out, desired.dtype())
}
