//! The discrete cosine and sine transforms of types 1 to 4, by way of the Fourier transforms of
//! [`numers::fft`].

use std::f64::consts::{PI, SQRT_2};

use faer::c64;
use numers::fft::{Norm, fft, irfft, rfft};
use numers::{Array, Complex, DType, Error, Order, Result};
use rayon::prelude::*;

use crate::field::{load, work_dtype};
use crate::par;

/// What to compute along one axis.
#[derive(Clone, Copy)]
struct Transform {
    sine: bool,
    inverse: bool,
    kind: u8,
    norm: Norm,
    orthogonalize: bool,
}

impl Transform {
    fn new(
        sine: bool,
        inverse: bool,
        kind: u8,
        norm: Norm,
        orthogonalize: Option<bool>,
    ) -> Result<Self> {
        if !(1..=4).contains(&kind) {
            return Err(Error::InvalidValue);
        }
        // The inverse of type 2 is type 3 and the other way round; 1 and 4 are their own.
        let kind = match (inverse, kind) {
            (true, 2) => 3,
            (true, 3) => 2,
            _ => kind,
        };
        let orthogonalize = orthogonalize.unwrap_or(norm == Norm::Ortho);
        Ok(Self {
            sine,
            inverse,
            kind,
            norm,
            orthogonalize,
        })
    }

    /// Transforms each run of `n` numbers in `x`, a few at a time, which keeps the work in the
    /// cache, on several threads if there is much of it.
    fn blocks(self, x: Vec<f64>, n: usize) -> Result<Vec<f64>> {
        const BLOCK: usize = 1 << 14;
        let size = n * (BLOCK / n).max(1);
        if x.len() <= size {
            return self.apply(x, n);
        }
        let order = (x.len() as f64).sqrt() as usize;
        let parts = par::with(order, |p| {
            let run = |block: &[f64]| self.apply(block.to_vec(), n);
            match p {
                faer::Par::Seq => x.chunks(size).map(run).collect::<Result<Vec<_>>>(),
                _ => x.par_chunks(size).map(run).collect(),
            }
        })?;
        Ok(parts.concat())
    }

    fn apply(self, mut x: Vec<f64>, n: usize) -> Result<Vec<f64>> {
        let Self { sine, kind, .. } = self;
        if kind == 1 && !sine && n < 2 {
            return Err(Error::InvalidValue);
        }
        if self.orthogonalize {
            for lane in x.chunks_exact_mut(n) {
                match (sine, kind) {
                    (false, 1) => {
                        lane[0] *= SQRT_2;
                        lane[n - 1] *= SQRT_2;
                    }
                    (false, 3) => lane[0] *= SQRT_2,
                    (true, 3) => lane[n - 1] *= SQRT_2,
                    _ => {}
                }
            }
        }
        // The sine transforms of types 2 to 4 are cosine transforms of the input or the output
        // in reverse, with every other sign changed on the other side.
        let negate_odd = |v: &mut [f64]| {
            v.chunks_exact_mut(n)
                .for_each(|lane| lane.iter_mut().skip(1).step_by(2).for_each(|x| *x = -*x));
        };
        let reverse = |v: &mut [f64]| v.chunks_exact_mut(n).for_each(<[f64]>::reverse);
        let mut y = match (sine, kind) {
            (false, _) => cosine(&x, n, kind)?,
            (true, 1) => sine1(&x, n)?,
            (true, 2) => {
                negate_odd(&mut x);
                let mut y = cosine(&x, n, 2)?;
                reverse(&mut y);
                y
            }
            (true, _) => {
                reverse(&mut x);
                let mut y = cosine(&x, n, kind)?;
                negate_odd(&mut y);
                y
            }
        };
        // The length of the periodic sequence that the input stands for.
        let logical = 2.0
            * match (sine, kind) {
                (false, 1) => (n - 1) as f64,
                (true, 1) => (n + 1) as f64,
                _ => n as f64,
            };
        let scale = match (self.norm, self.inverse) {
            (Norm::Ortho, _) => 1.0 / logical.sqrt(),
            (Norm::Backward, false) | (Norm::Forward, true) => 1.0,
            _ => 1.0 / logical,
        };
        y.iter_mut().for_each(|v| *v *= scale);
        if self.orthogonalize {
            for lane in y.chunks_exact_mut(n) {
                match (sine, kind) {
                    (false, 1) => {
                        lane[0] /= SQRT_2;
                        lane[n - 1] /= SQRT_2;
                    }
                    (false, 2) => lane[0] /= SQRT_2,
                    (true, 2) => lane[n - 1] /= SQRT_2,
                    _ => {}
                }
            }
        }
        Ok(y)
    }

    /// Transforms `x` along `axis`, cut or padded with zeros to `n`.
    fn along(self, x: &Array, n: Option<usize>, axis: isize) -> Result<Array> {
        let dtype = work_dtype(&[x])?;
        let x = x.moveaxis(&[axis], &[-1])?;
        let mut shape = x.shape().to_vec();
        let last = shape.len() - 1;
        let len = shape[last];
        let n = n.unwrap_or(len);
        if n == 0 {
            return Err(Error::InvalidValue);
        }
        let lanes: usize = shape[..last].iter().product();
        // Lanes of `n` out of lanes of `len`.
        let fit = |data: Vec<f64>| {
            if len == n {
                return data;
            }
            let mut out = vec![0.0; lanes * n];
            let m = len.min(n);
            for (i, lane) in out.chunks_exact_mut(n).enumerate() {
                lane[..m].copy_from_slice(&data[i * len..i * len + m]);
            }
            out
        };
        let out = if matches!(dtype, DType::C64 | DType::C128) {
            let z = load::<c64>(&x, x.shape())?;
            let re = self.blocks(fit(z.iter().map(|z| z.re).collect()), n)?;
            let im = self.blocks(fit(z.iter().map(|z| z.im).collect()), n)?;
            shape[last] = n;
            let z = re.into_iter().zip(im).map(|(re, im)| Complex { re, im });
            Array::from_vec(z.collect(), &shape)?
        } else {
            let data = load::<f64>(&x, x.shape())?;
            let y = self.blocks(fit(data), n)?;
            shape[last] = n;
            Array::from_vec(y, &shape)?
        };
        let out = if out.dtype() == dtype {
            out
        } else {
            out.astype(dtype)?
        };
        let out = out.moveaxis(&[-1], &[axis])?;
        Ok(if out.is_c_contiguous() {
            out
        } else {
            out.copy(Order::C)
        })
    }

    /// Transforms along each of `axes`, by default all, or the last `s.len()`.
    fn over(self, x: &Array, s: Option<&[usize]>, axes: Option<&[isize]>) -> Result<Array> {
        let ndim = x.ndim();
        let axes: Vec<isize> = match (axes, s) {
            (Some(axes), _) => axes.to_vec(),
            (None, Some(s)) if s.len() > ndim => return Err(Error::ShapeMismatch),
            (None, Some(s)) => ((ndim - s.len()) as isize..ndim as isize).collect(),
            (None, None) => (0..ndim as isize).collect(),
        };
        if s.is_some_and(|s| s.len() != axes.len()) {
            return Err(Error::ShapeMismatch);
        }
        let mut out = x.astype(work_dtype(&[x])?)?.copy(Order::C);
        for (i, &axis) in axes.iter().enumerate() {
            out = self.along(&out, s.map(|s| s[i]), axis)?;
        }
        Ok(out)
    }
}

/// `data` as lanes of `m` numbers.
fn rows<T: numers::dtype::Item>(data: Vec<T>, m: usize) -> Result<Array> {
    let lanes = data.len() / m;
    Array::from_vec(data, &[lanes, m])
}

/// The elements of a transform of `f64`, which is contiguous.
fn spectrum(a: &Array) -> &[Complex<f64>] {
    a.as_slice().expect("a new array of complex numbers")
}

/// `exp(i * pi * k / d)`.
fn root(k: usize, d: usize) -> c64 {
    c64::cis(PI * k as f64 / d as f64)
}

/// The cosine transform without scaling of each run of `n` numbers in `x`.
fn cosine(x: &[f64], n: usize, kind: u8) -> Result<Vec<f64>> {
    let mut y = vec![0.0; x.len()];
    if x.is_empty() {
        return Ok(y);
    }
    match kind {
        // The transform of the even extension.
        1 => {
            let m = 2 * (n - 1);
            let mut ext = Vec::with_capacity(x.len() / n * m);
            for lane in x.chunks_exact(n) {
                ext.extend_from_slice(lane);
                ext.extend(lane[1..n - 1].iter().rev());
            }
            let v = rfft(&rows(ext, m)?, None, -1, Norm::Backward)?;
            y.iter_mut().zip(spectrum(&v)).for_each(|(y, v)| *y = v.re);
        }
        // Makhoul's algorithm: the even numbers, then the odd ones in reverse.
        2 => {
            let mut v = vec![0.0; x.len()];
            for (lane, v) in x.chunks_exact(n).zip(v.chunks_exact_mut(n)) {
                for (j, &x) in lane.iter().enumerate() {
                    v[if j % 2 == 0 { j / 2 } else { n - 1 - j / 2 }] = x;
                }
            }
            let v = rfft(&rows(v, n)?, None, -1, Norm::Backward)?;
            let w: Vec<c64> = (0..n).map(|k| 2.0 * root(k, 2 * n).conj()).collect();
            for (y, v) in y
                .chunks_exact_mut(n)
                .zip(spectrum(&v).chunks_exact(n / 2 + 1))
            {
                for (k, y) in y.iter_mut().enumerate() {
                    let z = if k <= n / 2 { v[k] } else { v[n - k] };
                    let im = if k <= n / 2 { z.im } else { -z.im };
                    *y = w[k].re * z.re - w[k].im * im;
                }
            }
        }
        // The same backwards.
        3 => {
            let half = n / 2 + 1;
            let w: Vec<c64> = (0..half).map(|k| root(k, 2 * n)).collect();
            let mut spectrum = Vec::with_capacity(x.len() / n * half);
            for lane in x.chunks_exact(n) {
                for (k, w) in w.iter().enumerate() {
                    let mirror = if k == 0 { 0.0 } else { lane[n - k] };
                    let z = w * c64::new(lane[k], -mirror);
                    spectrum.push(Complex { re: z.re, im: z.im });
                }
            }
            let v = irfft(&rows(spectrum, half)?, Some(n), -1, Norm::Forward)?;
            let v = v.to_vec::<f64>().expect("a transform of f64");
            for (y, v) in y.chunks_exact_mut(n).zip(v.chunks_exact(n)) {
                for (j, y) in y.iter_mut().enumerate() {
                    *y = v[if j % 2 == 0 { j / 2 } else { n - 1 - j / 2 }];
                }
            }
        }
        // A transform of twice the length between two rotations.
        // ponytail: half the length does it for even `n`, if this is ever slow.
        _ => {
            let pre: Vec<c64> = (0..n).map(|j| root(j, 2 * n).conj()).collect();
            let post: Vec<c64> = (0..n)
                .map(|k| 2.0 * root(2 * k + 1, 4 * n).conj())
                .collect();
            let mut c = Vec::with_capacity(2 * x.len());
            for lane in x.chunks_exact(n) {
                c.extend(lane.iter().zip(&pre).map(|(&x, w)| Complex {
                    re: x * w.re,
                    im: x * w.im,
                }));
                c.resize(c.len() + n, Complex { re: 0.0, im: 0.0 });
            }
            let v = fft(&rows(c, 2 * n)?, None, -1, Norm::Backward)?;
            for (y, v) in y.chunks_exact_mut(n).zip(spectrum(&v).chunks_exact(2 * n)) {
                for ((y, w), z) in y.iter_mut().zip(&post).zip(v) {
                    *y = w.re * z.re - w.im * z.im;
                }
            }
        }
    }
    Ok(y)
}

/// The sine transform of type 1: that of the odd extension.
fn sine1(x: &[f64], n: usize) -> Result<Vec<f64>> {
    let mut y = vec![0.0; x.len()];
    if x.is_empty() {
        return Ok(y);
    }
    let m = 2 * (n + 1);
    let mut ext = Vec::with_capacity(x.len() / n * m);
    for lane in x.chunks_exact(n) {
        ext.push(0.0);
        ext.extend_from_slice(lane);
        ext.push(0.0);
        ext.extend(lane.iter().rev().map(|x| -x));
    }
    let v = rfft(&rows(ext, m)?, None, -1, Norm::Backward)?;
    for (y, v) in y.chunks_exact_mut(n).zip(spectrum(&v).chunks_exact(n + 2)) {
        y.iter_mut().zip(&v[1..]).for_each(|(y, v)| *y = -v.im);
    }
    Ok(y)
}

macro_rules! along {
    ($name:ident, $sine:literal, $inverse:literal, $doc:literal) => {
        #[doc = $doc]
        ///
        /// `kind` is the type, 1 to 4, and the transform runs along `axis`, cut or padded with
        /// zeros to `n`. `orthogonalize` is as in SciPy: by default, with [`Norm::Ortho`] only.
        /// Real and imaginary parts are transformed apart. `f32` stays `f32`.
        pub fn $name(
            x: &Array,
            kind: u8,
            n: Option<usize>,
            axis: isize,
            norm: Norm,
            orthogonalize: Option<bool>,
        ) -> Result<Array> {
            Transform::new($sine, $inverse, kind, norm, orthogonalize)?.along(x, n, axis)
        }
    };
}

macro_rules! over {
    ($name:ident, $sine:literal, $inverse:literal, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Runs over `axes`, by default all of them, or the last `s.len()`; each is cut or padded
        /// with zeros to its length in `s`.
        pub fn $name(
            x: &Array,
            kind: u8,
            s: Option<&[usize]>,
            axes: Option<&[isize]>,
            norm: Norm,
            orthogonalize: Option<bool>,
        ) -> Result<Array> {
            Transform::new($sine, $inverse, kind, norm, orthogonalize)?.over(x, s, axes)
        }
    };
}

along!(dct, false, false, "The discrete cosine transform.");
along!(idct, false, true, "The inverse of [`dct`].");
along!(dst, true, false, "The discrete sine transform.");
along!(idst, true, true, "The inverse of [`dst`].");
over!(dctn, false, false, "The n-dimensional [`dct`].");
over!(idctn, false, true, "The inverse of [`dctn`].");
over!(dstn, true, false, "The n-dimensional [`dst`].");
over!(idstn, true, true, "The inverse of [`dstn`].");
