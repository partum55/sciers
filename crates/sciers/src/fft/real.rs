//! The discrete cosine and sine transforms of types 1 to 4, by way of the Fourier transforms of
//! [`numers::fft`].

use std::f64::consts::{PI, SQRT_2};
use std::ops::MulAssign;
use std::sync::{Arc, Mutex};

use faer::c64;
use numers::dtype::Item;
use numers::fft::{Norm, fft, irfft, rfft};
use numers::{Array, Complex, DType, Error, Order, Result};
use rayon::prelude::*;

use crate::field::{Field, load, work_dtype};
use crate::par;

/// `f32` or `f64`: what the transforms compute in.
trait Real: Field<Item = Self> + Item + MulAssign {
    type Complex: Item;
    fn complex(re: Self, im: Self) -> Self::Complex;
    fn split(z: Self::Complex) -> (Self, Self);
}

macro_rules! real {
    ($($t:ty)*) => {$(
        impl Real for $t {
            type Complex = Complex<$t>;
            fn complex(re: $t, im: $t) -> Complex<$t> {
                Complex { re, im }
            }
            fn split(z: Complex<$t>) -> ($t, $t) {
                (z.re, z.im)
            }
        }
    )*};
}
real!(f32 f64);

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
    fn blocks<T: Real>(self, x: &[T], n: usize) -> Result<Vec<T>> {
        const BLOCK: usize = 1 << 14;
        let size = n * (BLOCK / n).max(1);
        if x.len() <= size {
            return self.apply(x.to_vec(), n);
        }
        let mut y = vec![T::zero(); x.len()];
        let run = |(y, x): (&mut [T], &[T])| {
            y.copy_from_slice(&self.apply(x.to_vec(), n)?);
            Ok(())
        };
        par::with((x.len() as f64).sqrt() as usize, |p| match p {
            faer::Par::Seq => y.chunks_mut(size).zip(x.chunks(size)).try_for_each(run),
            _ => (y.par_chunks_mut(size).zip(x.par_chunks(size))).try_for_each(run),
        })?;
        Ok(y)
    }

    fn apply<T: Real>(self, mut x: Vec<T>, n: usize) -> Result<Vec<T>> {
        let root2 = T::parts(SQRT_2, 0.0);
        let half2 = T::parts(1.0 / SQRT_2, 0.0);
        let Self { sine, kind, .. } = self;
        if kind == 1 && !sine && n < 2 {
            return Err(Error::InvalidValue);
        }
        if self.orthogonalize {
            for lane in x.chunks_exact_mut(n) {
                match (sine, kind) {
                    (false, 1) => {
                        lane[0] *= root2;
                        lane[n - 1] *= root2;
                    }
                    (false, 3) => lane[0] *= root2,
                    (true, 3) => lane[n - 1] *= root2,
                    _ => {}
                }
            }
        }
        // The sine transforms of types 2 to 4 are cosine transforms of the input or the output
        // in reverse, with every other sign changed on the other side.
        let negate_odd = |v: &mut [T]| {
            v.chunks_exact_mut(n)
                .for_each(|lane| lane.iter_mut().skip(1).step_by(2).for_each(|x| *x = -*x));
        };
        let reverse = |v: &mut [T]| v.chunks_exact_mut(n).for_each(<[T]>::reverse);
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
        if scale != 1.0 {
            let scale = T::parts(scale, 0.0);
            y.iter_mut().for_each(|v| *v *= scale);
        }
        if self.orthogonalize {
            for lane in y.chunks_exact_mut(n) {
                match (sine, kind) {
                    (false, 1) => {
                        lane[0] *= half2;
                        lane[n - 1] *= half2;
                    }
                    (false, 2) => lane[0] *= half2,
                    (true, 2) => lane[n - 1] *= half2,
                    _ => {}
                }
            }
        }
        Ok(y)
    }

    /// Transforms `x` along `axis`, cut or padded with zeros to `n`.
    fn along(self, x: &Array, n: Option<usize>, axis: isize) -> Result<Array> {
        let out = match work_dtype(&[x])? {
            DType::F32 | DType::C64 => self.lanes::<f32>(x, n, axis),
            _ => self.lanes::<f64>(x, n, axis),
        }?;
        let out = out.moveaxis(&[-1], &[axis])?;
        Ok(if out.is_c_contiguous() {
            out
        } else {
            out.copy(Order::C)
        })
    }

    /// [`Self::along`], with `axis` as the last one of the result.
    fn lanes<T: Real>(self, x: &Array, n: Option<usize>, axis: isize) -> Result<Array>
    where
        T::Complexified: Field<Item = T::Complex>,
    {
        let x = x.moveaxis(&[axis], &[-1])?;
        let mut shape = x.shape().to_vec();
        let last = shape.len() - 1;
        let len = shape[last];
        let n = n.unwrap_or(len);
        if n == 0 {
            return Err(Error::InvalidValue);
        }
        shape[last] = n;
        let lanes: usize = shape[..last].iter().product();
        // Transforms lanes of `n` out of lanes of `len`.
        let run = |data: &[T]| {
            if len == n {
                return self.blocks(data, n);
            }
            let mut fit = vec![T::zero(); lanes * n];
            let m = len.min(n);
            for (i, lane) in fit.chunks_exact_mut(n).enumerate() {
                lane[..m].copy_from_slice(&data[i * len..i * len + m]);
            }
            self.blocks(&fit, n)
        };
        if !matches!(work_dtype(&[&x])?, DType::C64 | DType::C128) {
            let y = match x.as_slice::<T>() {
                Some(data) => run(data),
                None => run(&load::<T>(&x, x.shape())?),
            };
            return Array::from_vec(y?, &shape);
        }
        let z = load::<T::Complexified>(&x, x.shape())?;
        let (re, im): (Vec<T>, Vec<T>) = z.iter().map(|z| T::split(z.item())).unzip();
        let z = run(&re)?.into_iter().zip(run(&im)?);
        Array::from_vec(z.map(|(re, im)| T::complex(re, im)).collect(), &shape)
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
        let mut out = x.astype(work_dtype(&[x])?)?;
        if axes.is_empty() {
            return Ok(out.copy(Order::C));
        }
        for (i, &axis) in axes.iter().enumerate() {
            out = self.along(&out, s.map(|s| s[i]), axis)?;
        }
        Ok(out)
    }
}

/// `data` as lanes of `m` numbers.
fn rows<T: Item>(data: Vec<T>, m: usize) -> Result<Array> {
    let lanes = data.len() / m;
    Array::from_vec(data, &[lanes, m])
}

/// The elements of a transform, which is contiguous.
fn spectrum<T: Real>(a: &Array) -> &[T::Complex] {
    a.as_slice().expect("a new array of complex numbers")
}

/// `exp(i * pi * (step * k + first) / d)` for `k` below `count`.
type Roots = (usize, usize, usize, usize);

/// Some [`Roots`], which are kept for the next call: for short transforms they cost more than all the rest.
fn roots((count, step, first, d): Roots) -> Arc<Vec<c64>> {
    static KEPT: Mutex<Vec<(Roots, Arc<Vec<c64>>)>> = Mutex::new(Vec::new());
    /// How many, of at most `LONGEST` numbers each: 8 MB in all.
    const COUNT: usize = 16;
    const LONGEST: usize = 1 << 15;
    let key = (count, step, first, d);
    let kept = || KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if count <= LONGEST {
        let mut kept = kept();
        if let Some(i) = kept.iter().position(|(k, _)| *k == key) {
            kept[..=i].rotate_right(1);
            return kept[0].1.clone();
        }
    }
    let root = |k| c64::cis(PI * (step * k + first) as f64 / d as f64);
    let new = Arc::new((0..count).map(root).collect::<Vec<_>>());
    if count <= LONGEST {
        let mut kept = kept();
        kept.truncate(COUNT - 1);
        kept.insert(0, (key, new.clone()));
    }
    new
}

/// Where Makhoul's algorithm has the numbers `2 * j` and `2 * j + 1`: the even ones, then the odd ones in reverse.
fn halves<T>(v: &mut [T]) -> (&mut [T], impl Iterator<Item = &mut T>) {
    let (even, odd) = v.split_at_mut(v.len().div_ceil(2));
    (even, odd.iter_mut().rev())
}

/// The cosine transform without scaling of each run of `n` numbers in `x`.
fn cosine<T: Real>(x: &[T], n: usize, kind: u8) -> Result<Vec<T>> {
    let mut y = vec![T::zero(); x.len()];
    if x.is_empty() {
        return Ok(y);
    }
    let real = |x: f64| T::parts(x, 0.0);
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
            (y.iter_mut().zip(spectrum::<T>(&v))).for_each(|(y, &v)| *y = T::split(v).0);
        }
        2 => {
            for (lane, v) in x.chunks_exact(n).zip(y.chunks_exact_mut(n)) {
                let (even, odd) = halves(v);
                (even.iter_mut().zip(lane.iter().step_by(2))).for_each(|(v, &x)| *v = x);
                (odd.zip(lane[1..].iter().step_by(2))).for_each(|(v, &x)| *v = x);
            }
            let v = rfft(&rows(y, n)?, None, -1, Norm::Backward)?;
            let w = roots((n / 2 + 1, 1, 0, 2 * n));
            y = vec![T::zero(); x.len()];
            for (y, v) in (y.chunks_exact_mut(n)).zip(spectrum::<T>(&v).chunks_exact(n / 2 + 1)) {
                // The numbers `k` and `n - k` are the two parts of one product.
                y[0] = T::split(v[0]).0 * real(2.0);
                let (low, high) = y[1..].split_at_mut(n / 2);
                let high = high.iter_mut().rev().map(Some).chain([None]);
                for (((low, high), &v), w) in low.iter_mut().zip(high).zip(&v[1..]).zip(&w[1..]) {
                    let ((re, im), c, s) = (T::split(v), real(2.0 * w.re), real(2.0 * w.im));
                    *low = c * re + s * im;
                    if let Some(high) = high {
                        *high = s * re - c * im;
                    }
                }
            }
        }
        // The same backwards.
        3 => {
            let half = n / 2 + 1;
            let w = roots((half, 1, 0, 2 * n));
            let mut spectrum = Vec::with_capacity(x.len() / n * half);
            for lane in x.chunks_exact(n) {
                spectrum.push(T::complex(lane[0], T::zero()));
                let ends = lane[1..].iter().zip(lane.iter().rev());
                spectrum.extend(ends.zip(&w[1..]).map(|((&x, &mirror), w)| {
                    let (c, s) = (real(w.re), real(w.im));
                    T::complex(c * x + s * mirror, s * x - c * mirror)
                }));
            }
            let v = irfft(&rows(spectrum, half)?, Some(n), -1, Norm::Forward)?;
            let v = v.as_slice::<T>().expect("a new array of real numbers");
            for (y, v) in y.chunks_exact_mut(n).zip(v.chunks_exact(n)) {
                let (even, odd) = v.split_at(n.div_ceil(2));
                (y.iter_mut().step_by(2).zip(even)).for_each(|(y, &v)| *y = v);
                (y[1..].iter_mut().step_by(2).zip(odd.iter().rev())).for_each(|(y, &v)| *y = v);
            }
        }
        // A complex transform of half the length between two rotations.
        _ if n % 2 == 0 => {
            let half = n / 2;
            let w = roots((half, 8, 1, 8 * n));
            let mut c = Vec::with_capacity(x.len() / 2);
            for lane in x.chunks_exact(n) {
                let ends = lane.iter().step_by(2).zip(lane.iter().rev().step_by(2));
                c.extend(ends.zip(w.iter()).map(|((&re, &im), w)| {
                    let (c, s) = (real(w.re), real(w.im));
                    T::complex(re * c + im * s, im * c - re * s)
                }));
            }
            let v = fft(&rows(c, half)?, None, -1, Norm::Backward)?;
            for (y, v) in y
                .chunks_exact_mut(n)
                .zip(spectrum::<T>(&v).chunks_exact(half))
            {
                for (k, (&v, w)) in v.iter().zip(w.iter()).enumerate() {
                    let ((re, im), c, s) = (T::split(v), real(2.0 * w.re), real(2.0 * w.im));
                    y[2 * k] = re * c + im * s;
                    y[n - 1 - 2 * k] = re * s - im * c;
                }
            }
        }
        // The input stands for a sequence of period `4 * n`. Every fourth number of it, from `n / 2` on, meets each
        // number of the input once, and with these the angles are those of a transform of length `n`, plus odd
        // multiples of a quarter of `pi`.
        _ => {
            let mut v = Vec::with_capacity(x.len());
            for lane in x.chunks_exact(n) {
                v.extend((0..n).map(|i| {
                    let m = (n / 2 + 4 * i) % (4 * n);
                    match m / n {
                        0 => lane[m],
                        1 => -lane[2 * n - 1 - m],
                        2 => -lane[m - 2 * n],
                        _ => lane[4 * n - 1 - m],
                    }
                }));
            }
            let v = rfft(&rows(v, n)?, None, -1, Norm::Backward)?;
            let root2 = real(SQRT_2);
            for (y, v) in (y.chunks_exact_mut(n)).zip(spectrum::<T>(&v).chunks_exact(n / 2 + 1)) {
                for (k, y) in y.iter_mut().enumerate() {
                    let q = (2 * k + 1) % n;
                    let (re, im) = T::split(v[q.min(n - q)]);
                    let im = if q > n / 2 { -im } else { im };
                    let sum = match k % 4 {
                        0 => re + im,
                        1 => im - re,
                        2 => -re - im,
                        _ => re - im,
                    };
                    *y = root2 * sum;
                }
            }
        }
    }
    Ok(y)
}

/// The sine transform of type 1: that of the odd extension.
fn sine1<T: Real>(x: &[T], n: usize) -> Result<Vec<T>> {
    let mut y = vec![T::zero(); x.len()];
    if x.is_empty() {
        return Ok(y);
    }
    let m = 2 * (n + 1);
    let mut ext = Vec::with_capacity(x.len() / n * m);
    for lane in x.chunks_exact(n) {
        ext.push(T::zero());
        ext.extend_from_slice(lane);
        ext.push(T::zero());
        ext.extend(lane.iter().rev().map(|&x| -x));
    }
    let v = rfft(&rows(ext, m)?, None, -1, Norm::Backward)?;
    for (y, v) in (y.chunks_exact_mut(n)).zip(spectrum::<T>(&v).chunks_exact(n + 2)) {
        (y.iter_mut().zip(&v[1..])).for_each(|(y, &v)| *y = -T::split(v).1);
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
