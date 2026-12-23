//! The chirp z-transform, by Bluestein's algorithm, and the zoom Fourier transform. Follows
//! `scipy/signal/_czt.py` (Paul Kienzle and Nadav Horesh, public domain).

use std::f64::consts::PI;

use faer::c64;
use numers::fft::{Norm, fft, ifft};
use numers::{Array, Complex, Error, Order, Result};

use crate::field::{Field, load, store, work_dtype};

/// `z` to the real power `x`, exact where NumPy's power is.
fn power(z: c64, x: f64) -> c64 {
    let whole = x.fract() == 0.0;
    if z.im == 0.0 && (z.re >= 0.0 || whole) {
        c64::new(z.re.powf(x), 0.0)
    } else if whole && x.abs() < 100.0 {
        z.powi(x as i32)
    } else {
        z.powf(x)
    }
}

fn to_faer(z: Complex<f64>) -> c64 {
    c64::new(z.re, z.im)
}

/// `scipy.signal.czt_points`: the `m` points `a * w^-k` of the z-plane, by default equally
/// spaced on the unit circle from `a`.
pub fn czt_points(m: usize, w: Option<Complex<f64>>, a: Complex<f64>) -> Result<Array> {
    let (w, a) = (w.map(to_faer), to_faer(a));
    let point = |k: usize| match w {
        None => a * c64::cis(2.0 * PI * k as f64 * (1.0 / m as f64)),
        Some(w) => a * power(w, -(k as f64)),
    };
    store((0..m).map(point).collect(), &[m])
}

/// A chirp z-transform of `n` points into `m`, `scipy.signal.CZT`, made once for many inputs.
#[derive(Clone, Debug)]
pub struct Czt {
    n: usize,
    m: usize,
    /// What the input is multiplied by.
    before: Vec<c64>,
    /// The transform of the reciprocal chirp, which the input is convolved with.
    chirp: Vec<c64>,
    /// What the output is multiplied by.
    after: Vec<c64>,
}

/// The data of an array of rows of complex numbers of length `len`.
fn complex_rows(data: Vec<c64>, len: usize) -> Result<Array> {
    let rows = data.len() / len;
    store(data, &[rows, len])
}

impl Czt {
    fn sizes(n: usize, m: usize) -> Result<()> {
        if n < 1 || m < 1 {
            return Err(Error::Value("Invalid number of CZT points".into()));
        }
        // The squares of the indices must be exact.
        if n.max(m) > 1 << 26 {
            return Err(Error::Overflow);
        }
        Ok(())
    }

    /// The transform on the points [`czt_points`]`(m, w, a)`.
    pub fn new(n: usize, m: usize, w: Option<Complex<f64>>, a: Complex<f64>) -> Result<Self> {
        Self::sizes(n, m)?;
        let len = n.max(m);
        let a = to_faer(a);
        let wk2: Vec<c64> = match w.map(to_faer) {
            None => (0..len as u64)
                .map(|k| {
                    let r = (k * k) % (2 * m as u64);
                    c64::cis(-(PI * r as f64) * (1.0 / m as f64))
                })
                .collect(),
            Some(w) => (0..len).map(|k| power(w, (k * k) as f64 / 2.0)).collect(),
        };
        let before = (0..n).map(|k| power(a, -(k as f64)) * wk2[k]).collect();
        Self::build(n, m, before, wk2)
    }

    /// `scipy.signal.ZoomFFT`: the discrete Fourier transform on `m` frequencies from `f1` to
    /// `f2`, of samples taken `fs` times per unit, with `endpoint` also at `f2`.
    pub fn zoom(n: usize, m: usize, f: (f64, f64), fs: f64, endpoint: bool) -> Result<Self> {
        Self::sizes(n, m)?;
        let (f1, f2) = f;
        if fs == 0.0 || (endpoint && m == 1) {
            return Err(Error::Value("float division by zero".into()));
        }
        let scale = match endpoint {
            true => ((f2 - f1) * m as f64) / (fs * (m - 1) as f64),
            false => (f2 - f1) / fs,
        };
        let wk2: Vec<c64> = (0..n.max(m))
            .map(|k| c64::cis(-(PI * scale * (k * k) as f64) * (1.0 / m as f64)))
            .collect();
        let before = (0..n)
            .map(|k| c64::cis(-2.0 * PI * f1 / fs * k as f64) * wk2[k])
            .collect();
        Self::build(n, m, before, wk2)
    }

    fn build(n: usize, m: usize, before: Vec<c64>, wk2: Vec<c64>) -> Result<Self> {
        let nfft = crate::fft::next_fast_len(n + m - 1, false);
        let inverse = |z: &c64| c64::new(1.0, 0.0).over(*z);
        let mirrored = wk2[1..n].iter().rev().chain(&wk2[..m]).map(inverse);
        let mirrored = store(mirrored.collect(), &[n + m - 1])?;
        let chirp = fft(&mirrored, Some(nfft), -1, Norm::Backward)?;
        let chirp = load::<c64>(&chirp, &[nfft])?;
        let after = wk2[..m].to_vec();
        Ok(Czt {
            n,
            m,
            before,
            chirp,
            after,
        })
    }

    /// The transform of `x` along `axis`, which must have `n` points, in double precision.
    pub fn apply(&self, x: &Array, axis: isize) -> Result<Array> {
        work_dtype(&[x])?;
        let x = x.moveaxis(&[axis], &[-1])?;
        if x.shape()[x.ndim() - 1] != self.n {
            return Err(Error::Value(format!(
                "CZT defined for length {}, not {}",
                self.n,
                x.shape()[x.ndim() - 1]
            )));
        }
        let mut shape = x.shape().to_vec();
        let mut data = load::<c64>(&x, &shape)?;
        for row in data.chunks_exact_mut(self.n) {
            row.iter_mut().zip(&self.before).for_each(|(v, b)| *v *= b);
        }
        let nfft = self.chirp.len();
        let mut out = Vec::new();
        if !data.is_empty() {
            let rows = complex_rows(data, self.n)?;
            let spectrum = fft(&rows, Some(nfft), -1, Norm::Backward)?;
            let mut spectrum = load::<c64>(&spectrum, spectrum.shape())?;
            for row in spectrum.chunks_exact_mut(nfft) {
                row.iter_mut()
                    .zip(&self.chirp)
                    .for_each(|(v, c)| *v = c * *v);
            }
            let y = ifft(&complex_rows(spectrum, nfft)?, None, -1, Norm::Backward)?;
            let y = load::<c64>(&y, y.shape())?;
            for row in y.chunks_exact(nfft) {
                let wanted = &row[self.n - 1..self.n - 1 + self.m];
                out.extend(wanted.iter().zip(&self.after).map(|(v, a)| v * a));
            }
        }
        *shape.last_mut().expect("at least one axis") = self.m;
        let out: Array = store(out, &shape)?;
        Ok(out.moveaxis(&[-1], &[axis])?.copy(Order::C))
    }
}

/// `scipy.signal.czt`: the z-transform of `x` along `axis` on the points
/// [`czt_points`]`(m, w, a)`, by default as many as `x` has.
///
/// ```
/// use sciers::{Array, signal};
/// use sciers::fft::{self, Norm};
///
/// let x = Array::from_vec(vec![1.0_f64, 2.0, 3.0], &[3])?;
/// let a = numers::Complex { re: 1.0, im: 0.0 };
/// let y = signal::czt(&x, None, None, a, -1)?;
/// assert_eq!(y.shape(), fft::fft(&x, None, -1, Norm::Backward)?.shape());
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn czt(
    x: &Array,
    m: Option<usize>,
    w: Option<Complex<f64>>,
    a: Complex<f64>,
    axis: isize,
) -> Result<Array> {
    let n = x.moveaxis(&[axis], &[-1])?.shape()[x.ndim() - 1];
    Czt::new(n, m.unwrap_or(n), w, a)?.apply(x, axis)
}

/// `scipy.signal.zoom_fft`: the discrete Fourier transform of `x` along `axis` on `m`
/// frequencies from `f.0` to `f.1`, as [`Czt::zoom`].
pub fn zoom_fft(
    x: &Array,
    f: (f64, f64),
    m: Option<usize>,
    fs: f64,
    endpoint: bool,
    axis: isize,
) -> Result<Array> {
    let n = x.moveaxis(&[axis], &[-1])?.shape()[x.ndim() - 1];
    Czt::zoom(n, m.unwrap_or(n), f, fs, endpoint)?.apply(x, axis)
}
