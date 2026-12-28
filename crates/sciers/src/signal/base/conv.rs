//! Convolution and correlation of n-dimensional arrays, and deconvolution.

use std::borrow::Cow;

use numers::complex::conj;
use numers::fft::{Norm, fftn, irfftn, rfftn};
use numers::layout::Order;
use numers::math_fn::{ConvolveMode, round};
use numers::ufunc::Ufunc;
use numers::{Array, Complex, DType, Error, Result, Scalar, promote_types};
use rayon::prelude::*;

use super::{contiguous, op};
use crate::fft::next_fast_len;
use crate::field::{Field, lend, store, with_field, work_dtype};
use crate::par;
use crate::special::lambertw;

/// How [`convolve`] and [`correlate`] compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// By the faster of the two, as [`choose_conv_method`] tells.
    Auto,
    /// By sums, exact for integers.
    Direct,
    /// By Fourier transforms, as [`fftconvolve`].
    Fft,
}

/// What [`convolve2d`] and [`correlate2d`] take to lie around the first array.
#[derive(Clone, Copy, Debug)]
pub enum Boundary {
    /// This number.
    Fill(Scalar),
    /// The array again, periodically.
    Wrap,
    /// The array mirrored, the last element twice.
    Symm,
}

/// The elements that direct convolution works on. Integers wrap, as NumPy's do.
trait Elem: numers::dtype::Item + Default + Send + Sync {
    fn add_product(&mut self, a: Self, b: Self);
}

impl Elem for i64 {
    fn add_product(&mut self, a: Self, b: Self) {
        *self = self.wrapping_add(a.wrapping_mul(b));
    }
}

macro_rules! elem {
    ($($t:ty),*) => {$(
        impl Elem for $t {
            fn add_product(&mut self, a: Self, b: Self) {
                *self += a * b;
            }
        }
    )*};
}
elem!(f32, f64, Complex<f32>, Complex<f64>);

fn size(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// The index after `at` in the box of `shape`, in row-major order. `false` after the last one.
pub(super) fn next(at: &mut [usize], shape: &[usize]) -> bool {
    for (i, &n) in at.iter_mut().zip(shape).rev() {
        *i += 1;
        if *i < n {
            return true;
        }
        *i = 0;
    }
    false
}

/// The elements of the output that [`add_row`] works on at once: they and as many of the input stay
/// in the cache while every tap passes over them.
const BLOCK: usize = 2048;

/// Adds the convolution of the rows `x` and `h`, from element `s` on, to `out`.
fn add_row<T: Elem>(out: &mut [T], x: &[T], h: &[T], s: usize) {
    let sums = |first: usize, out: &mut [T]| {
        for (j, &h) in h.iter().enumerate() {
            let low = j.saturating_sub(s).max(first);
            let high = (x.len() + j).saturating_sub(s).min(first + out.len());
            if low < high {
                out[low - first..high - first]
                    .iter_mut()
                    .zip(&x[low + s - j..high + s - j])
                    .for_each(|(o, &x)| o.add_product(x, h));
            }
        }
    };
    let block = |first, out: &mut [T]| {
        par::simd(
            #[inline(always)]
            || sums(first, out),
        );
    };
    // Threads are asked for only where there are blocks to share among them.
    let work = match out.len() > BLOCK {
        true => ((out.len() * h.len()) as f64).sqrt() as usize,
        false => 0,
    };
    par::with(work, |p| match p {
        faer::Par::Seq => out
            .chunks_mut(BLOCK)
            .enumerate()
            .for_each(|(i, out)| block(i * BLOCK, out)),
        _ => out
            .par_chunks_mut(BLOCK)
            .enumerate()
            .for_each(|(i, out)| block(i * BLOCK, out)),
    });
}

/// The part of the full convolution of `x` and `h` that begins at `start` and has `shape`.
fn part<T: Elem>(
    x: &[T],
    xs: &[usize],
    h: &[T],
    hs: &[usize],
    start: &[usize],
    shape: &[usize],
) -> Vec<T> {
    // Numbers have one axis of length 1.
    if shape.is_empty() {
        return part(x, &[1], h, &[1], &[0], &[1]);
    }
    let mut out = vec![T::default(); size(shape)];
    if out.is_empty() || x.is_empty() || h.is_empty() {
        return out;
    }
    let last = shape.len() - 1;
    let (n, xn, hn, s) = (shape[last], xs[last], hs[last], start[last]);
    let mut row = vec![0; last];
    let mut k = vec![0; last];
    'rows: for r in 0.. {
        if r > 0 && !next(&mut row, &shape[..last]) {
            break 'rows;
        }
        let out = &mut out[r * n..(r + 1) * n];
        k.fill(0);
        for l in 0.. {
            if l > 0 && !next(&mut k, &hs[..last]) {
                break;
            }
            // The row of `x` that this row of `h` meets.
            let mut at = 0;
            let inside = (0..last).all(|a| {
                let i = (row[a] + start[a]).checked_sub(k[a]);
                i.filter(|&i| i < xs[a])
                    .map(|i| at = at * xs[a] + i)
                    .is_some()
            });
            if !inside {
                continue;
            }
            add_row(out, &x[at * xn..(at + 1) * xn], &h[l * hn..(l + 1) * hn], s);
        }
    }
    out
}

/// Where the result of `mode` begins in the full convolution, and its shape. In "same" mode it has
/// the shape of the first array.
fn window(
    xs: &[usize],
    hs: &[usize],
    mode: ConvolveMode,
    axis: impl Fn(usize) -> bool,
) -> (Vec<usize>, Vec<usize>) {
    (0..xs.len())
        .map(|a| {
            let (n, m) = (xs[a], hs[a]);
            if !axis(a) {
                return (0, n.max(m));
            }
            match mode {
                ConvolveMode::Full => (0, (n + m).saturating_sub(1)),
                ConvolveMode::Same => (m.saturating_sub(1) / 2, n),
                ConvolveMode::Valid => (n.min(m).saturating_sub(1), n.abs_diff(m) + 1),
            }
        })
        .unzip()
}

/// The dtype of the results for these two: that of NumPy's arithmetic.
fn result_dtype(x: &Array, h: &Array) -> Result<DType> {
    let dtype = promote_types(x.dtype(), h.dtype())?;
    match dtype.is_numeric() || dtype.is_bool() {
        true => Ok(dtype),
        false => Err(Error::Type(format!("cannot convolve dtype {dtype}"))),
    }
}

/// Runs `$body` with `$T` as the type in which sums of `$dtype` are taken: bools and integers in
/// `i64`, which holds them all modulo their width.
macro_rules! with_elem {
    ($dtype:expr, $T:ident => $body:expr) => {
        match $dtype {
            DType::C64 => {
                type $T = Complex<f32>;
                $body
            }
            DType::C128 => {
                type $T = Complex<f64>;
                $body
            }
            DType::F16 | DType::F32 => {
                type $T = f32;
                $body
            }
            DType::F64 => {
                type $T = f64;
                $body
            }
            _ => {
                type $T = i64;
                $body
            }
        }
    };
}

/// The elements in row-major order, where they are if they are so already.
fn elements<T: Elem>(a: &Array) -> Result<Cow<'_, [T]>> {
    if let Some(x) = a.as_slice::<T>() {
        return Ok(Cow::Borrowed(x));
    }
    let a = a.astype(T::DTYPE)?;
    Ok(Cow::Owned(a.to_vec::<T>().expect("cast to this dtype")))
}

/// [`part`] of arrays, in the dtype of their product.
fn sum(x: &Array, h: &Array, start: &[usize], shape: &[usize]) -> Result<Array> {
    let dtype = result_dtype(x, h)?;
    // Commutative: the loops are over the smaller one.
    let (x, h) = if x.len() < h.len() { (h, x) } else { (x, h) };
    let out = with_elem!(dtype, T => {
        let out = part::<T>(&elements(x)?, x.shape(), &elements(h)?, h.shape(), start, shape);
        Array::from_vec(out, shape)?
    });
    // A bool is true where any product was.
    out.astype(dtype)
}

/// Whether "valid" mode must swap the arrays, which needs one to be at least as large as the other
/// along every axis of `axes`.
fn swapped(
    mode: ConvolveMode,
    xs: &[usize],
    hs: &[usize],
    axes: impl Iterator<Item = usize> + Clone,
) -> Result<bool> {
    if mode != ConvolveMode::Valid || xs.is_empty() {
        return Ok(false);
    }
    let first = axes.clone().all(|a| xs[a] >= hs[a]);
    if !first && !axes.clone().all(|a| hs[a] >= xs[a]) {
        return Err(Error::Value(
            "For 'valid' mode, one must be at least as large as the other in every dimension"
                .into(),
        ));
    }
    Ok(!first)
}

fn same_ndim(x: &Array, h: &Array) -> Result<()> {
    match x.ndim() == h.ndim() {
        true => Ok(()),
        false => Err(Error::Value(
            "volume and kernel should have the same dimensionality".into(),
        )),
    }
}

/// `scipy.signal.convolve`: the convolution of two arrays of the same number of dimensions, in the
/// dtype of their product.
///
/// ```
/// use sciers::Array;
/// use sciers::signal::{ConvolveMode, Method, convolve};
///
/// let x = Array::from_vec(vec![1_i64, 2, 3], &[3])?;
/// let h = Array::from_vec(vec![1_i64, 1], &[2])?;
/// let full = convolve(&x, &h, ConvolveMode::Full, Method::Auto)?;
/// assert_eq!(full.to_vec::<i64>(), Some(vec![1, 3, 5, 3]));
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn convolve(x: &Array, h: &Array, mode: ConvolveMode, method: Method) -> Result<Array> {
    same_ndim(x, h)?;
    let (x, h) = match swapped(mode, x.shape(), h.shape(), 0..x.ndim())? {
        true => (h, x),
        false => (x, h),
    };
    let method = match method {
        Method::Auto => choose_conv_method(x, h, mode)?,
        given => given,
    };
    if x.is_empty() || h.is_empty() {
        return Err(Error::Value("cannot convolve empty arrays".into()));
    }
    if method == Method::Direct {
        let (start, shape) = window(x.shape(), h.shape(), mode, |_| true);
        return sum(x, h, &start, &shape);
    }
    let dtype = result_dtype(x, h)?;
    let out = fftconvolve(x, h, mode, None)?;
    match dtype.is_integer() {
        // By way of i64, so that sums that do not fit wrap, as those of the direct method do.
        true => round(&out, 0)?.astype(DType::I64)?.astype(dtype),
        false => out.astype(dtype),
    }
}

/// `scipy.signal.correlate`: the cross-correlation of `x` and `y`, which is the convolution of `x`
/// with `y` reversed and conjugated.
pub fn correlate(x: &Array, y: &Array, mode: ConvolveMode, method: Method) -> Result<Array> {
    same_ndim(x, y)?;
    convolve(x, &reverse_conj(y)?, mode, method)
}

fn reverse_conj(y: &Array) -> Result<Array> {
    let y = contiguous(&y.flip(None)?);
    match y.dtype().is_complex() {
        true => conj(&y, None),
        false => Ok(y),
    }
}

/// `scipy.signal.choose_conv_method`: [`Method::Direct`] or [`Method::Fft`], whichever is expected
/// to be faster, by SciPy's estimate. Direct if integers may not survive the way through `f64`.
pub fn choose_conv_method(x: &Array, h: &Array, mode: ConvolveMode) -> Result<Method> {
    let (dx, dh) = (x.dtype(), h.dtype());
    if (dx.is_integer() || dh.is_integer()) && !x.is_empty() && !h.is_empty() {
        let largest = |a: &Array| -> Result<f64> {
            let v = lend::<f64>(a, a.shape())?;
            Ok(v.iter().fold(0.0, |m, x| x.abs().max(m)))
        };
        let terms = x.len().min(h.len()) as f64;
        if largest(x)? * largest(h)? * terms > 2f64.powi(52) - 1.0 {
            return Ok(Method::Direct);
        }
    }
    if dx.is_bool() && dh.is_bool() {
        return Ok(Method::Direct);
    }
    Ok(match fft_is_faster(x.shape(), h.shape(), mode) {
        true => Method::Fft,
        false => Method::Direct,
    })
}

/// SciPy's count of the operations of both methods, with its measured costs of them.
fn fft_is_faster(xs: &[usize], hs: &[usize], mode: ConvolveMode) -> bool {
    let pairs = || xs.iter().zip(hs).map(|(&n, &m)| (n as f64, m as f64));
    let full: f64 = pairs().map(|(n, m)| n + m - 1.0).product();
    let (x, h): (f64, f64) = (size(xs) as f64, size(hs) as f64);
    let direct = if xs.len() == 1 {
        match mode {
            ConvolveMode::Full => x * h,
            ConvolveMode::Valid if h >= x => (h - x + 1.0) * x,
            ConvolveMode::Valid => (x - h + 1.0) * h,
            ConvolveMode::Same if x < h => x * h,
            ConvolveMode::Same => x * h - (h / 2.0).floor() * ((h + 1.0) / 2.0).floor(),
        }
    } else {
        match mode {
            ConvolveMode::Full => x.min(h) * full,
            ConvolveMode::Valid => {
                x.min(h) * pairs().map(|(n, m)| (n - m).abs() + 1.0).product::<f64>()
            }
            ConvolveMode::Same => x * h,
        }
    };
    let fft = 3.0 * full * full.ln();
    let (c_fft, c_direct, offset) = if xs.len() == 1 {
        match mode {
            ConvolveMode::Valid => (1.89095737e-9, 2.1364985e-10, -1e-3),
            ConvolveMode::Full => (1.7649070e-9, 2.1414831e-10, -1e-3),
            ConvolveMode::Same if h <= x => (3.2646654e-9, 2.8478277e-10, -1e-3),
            ConvolveMode::Same => (3.21635404e-9, 1.1773253e-8, -1e-5),
        }
    } else {
        match mode {
            ConvolveMode::Valid => (1.85927e-9, 2.11242e-8, -1e-4),
            ConvolveMode::Full => (1.99817e-9, 1.66174e-8, -1e-4),
            ConvolveMode::Same => (2.04735e-9, 1.55367e-8, -1e-4),
        }
    };
    c_fft * fft < c_direct * direct + offset
}

/// The axes of a convolution by Fourier transforms, without those of length 1, and whether "valid"
/// mode swaps the arrays.
fn fft_axes(
    x: &Array,
    h: &Array,
    mode: ConvolveMode,
    axes: Option<&[isize]>,
) -> Result<(Vec<usize>, bool)> {
    let ndim = x.ndim();
    let given: Vec<isize> = match axes {
        Some([]) => return Err(Error::Value("when provided, axes cannot be empty".into())),
        Some(axes) => axes.to_vec(),
        None => (0..ndim as isize).collect(),
    };
    let mut out = Vec::new();
    for a in given {
        let a = if a < 0 { a + ndim as isize } else { a };
        let a = usize::try_from(a).ok().filter(|&a| a < ndim);
        let a = a.ok_or_else(|| Error::Value("axes exceeds dimensionality of input".into()))?;
        if out.contains(&a) {
            return Err(Error::Value("all axes must be unique".into()));
        }
        out.push(a);
    }
    let (xs, hs) = (x.shape(), h.shape());
    out.retain(|&a| xs[a] != 1 && hs[a] != 1);
    if !(0..ndim).all(|a| out.contains(&a) || xs[a] == hs[a] || xs[a] == 1 || hs[a] == 1) {
        return Err(Error::Value(format!(
            "incompatible shapes for in1 and in2: {} and {}",
            tuple(xs),
            tuple(hs)
        )));
    }
    let swap = swapped(mode, xs, hs, out.iter().copied())?;
    Ok((out, swap))
}

/// A shape as Python writes it.
fn tuple(shape: &[usize]) -> String {
    let items: Vec<String> = shape.iter().map(usize::to_string).collect();
    match items.len() {
        1 => format!("({},)", items[0]),
        _ => format!("({})", items.join(", ")),
    }
}

/// The real dtype to transform an array of dtype `d` in, or its own if complex.
fn fft_dtype(d: DType) -> DType {
    match d {
        DType::F32 | DType::F64 | DType::C64 | DType::C128 => d,
        DType::F16 => DType::F32,
        _ => DType::F64,
    }
}

/// The product of two arrays in transforms of the lengths `lengths` over `axes`.
fn transformed(x: &Array, h: &Array, lengths: &[usize], axes: &[isize]) -> Result<Array> {
    // Both in double precision if the result is.
    let (dx, dh) = (fft_dtype(x.dtype()), fft_dtype(h.dtype()));
    let double = [dx, dh]
        .iter()
        .any(|d| matches!(d, DType::F64 | DType::C128));
    let widen = |d: DType| match d {
        DType::F32 if double => DType::F64,
        DType::C64 if double => DType::C128,
        d => d,
    };
    let x = x.astype(widen(dx))?;
    let h = h.astype(widen(dh))?;
    let complex = x.dtype().is_complex() || h.dtype().is_complex();
    let forward = |a: &Array| match complex {
        true => fftn(a, Some(lengths), Some(axes), Norm::Backward),
        false => rfftn(a, Some(lengths), Some(axes), Norm::Backward),
    };
    let product = op(Ufunc::Multiply, &forward(&x)?, &forward(&h)?)?;
    match complex {
        true => numers::fft::ifftn(&product, Some(lengths), Some(axes), Norm::Backward),
        false => irfftn(&product, Some(lengths), Some(axes), Norm::Backward),
    }
}

/// The elements of `a` from `start` on in a box of `shape`, in an array of their own.
pub(super) fn cut(a: &Array, start: &[usize], shape: &[usize]) -> Result<Array> {
    let mut out = a.clone();
    for (axis, (&start, &len)) in start.iter().zip(shape).enumerate() {
        out = out.slice(axis, start, 1, len)?;
    }
    Ok(contiguous(&out))
}

/// The shape of the full convolution over `axes`; the other axes broadcast.
fn full_shape(xs: &[usize], hs: &[usize], axes: &[usize]) -> Vec<usize> {
    (0..xs.len())
        .map(|a| match axes.contains(&a) {
            true => xs[a] + hs[a] - 1,
            false => xs[a].max(hs[a]),
        })
        .collect()
}

/// The result of `mode` out of the full convolution, `full`, of shapes `xs` and `hs`.
fn apply_mode(
    full: &Array,
    xs: &[usize],
    hs: &[usize],
    mode: ConvolveMode,
    axes: &[usize],
) -> Result<Array> {
    let (start, shape): (Vec<usize>, Vec<usize>) = full
        .shape()
        .iter()
        .enumerate()
        .map(|(a, &n)| {
            let m = match mode {
                ConvolveMode::Full => n,
                ConvolveMode::Same => xs[a],
                ConvolveMode::Valid if axes.contains(&a) => xs[a] - hs[a] + 1,
                ConvolveMode::Valid => n,
            };
            ((n - m) / 2, m)
        })
        .unzip();
    cut(full, &start, &shape)
}

/// `scipy.signal.fftconvolve`: the convolution of two arrays over `axes`, by default all, by
/// Fourier transforms, in `float32`, `float64` or a complex of them.
pub fn fftconvolve(
    x: &Array,
    h: &Array,
    mode: ConvolveMode,
    axes: Option<&[isize]>,
) -> Result<Array> {
    if x.ndim() == 0 && h.ndim() == 0 {
        return op(Ufunc::Multiply, x, h);
    }
    same_ndim(x, h)?;
    if x.is_empty() || h.is_empty() {
        return Array::zeros(DType::F64, &[0], Order::C);
    }
    let (axes, swap) = fft_axes(x, h, mode, axes)?;
    let (x, h) = if swap { (h, x) } else { (x, h) };
    let (xs, hs) = (x.shape(), h.shape());
    let full = full_shape(xs, hs, &axes);
    let out = if axes.is_empty() {
        op(Ufunc::Multiply, x, h)?
    } else {
        let real = !(x.dtype().is_complex() || h.dtype().is_complex());
        let lengths: Vec<usize> = axes.iter().map(|&a| next_fast_len(full[a], real)).collect();
        let signed: Vec<isize> = axes.iter().map(|&a| a as isize).collect();
        transformed(x, h, &lengths, &signed)?
    };
    let start = vec![0; full.len()];
    apply_mode(&cut(&out, &start, &full)?, xs, hs, mode, &axes)
}

/// The length of the transforms of overlap-add along one axis, and how far apart its blocks begin.
/// The longer of the two, of lengths `n` and `m`, is cut into blocks. `None` if one transform of
/// everything is as good.
fn blocks(n: usize, m: usize) -> Result<Option<(usize, usize)>> {
    let (long, short) = (n.max(m), n.min(m));
    if n == m || short == 1 || 2 * short >= long {
        return Ok(None);
    }
    // The length that costs the least per number, by way of the function of Lambert.
    let overlap = short - 1;
    let z = -1.0 / (2.0 * std::f64::consts::E * overlap as f64);
    let w = lambertw(
        &Array::from_vec(vec![z], &[1])?,
        &Array::from_vec(vec![-1_i64], &[1])?,
    )?;
    let w = w.to_vec::<Complex<f64>>().expect("complex128")[0].re;
    let block = next_fast_len((-(overlap as f64) * w).ceil() as usize, false);
    Ok((block < long).then(|| (block, block - overlap)))
}

/// Adds up the blocks of axis `axis + 1`, which begin `step` apart, as many as axis `axis` counts.
fn overlap_add(a: &Array, axis: usize, step: usize) -> Result<Array> {
    let shape = a.shape();
    let (count, block) = (shape[axis], shape[axis + 1]);
    let before = size(&shape[..axis]);
    let after = size(&shape[axis + 2..]);
    let len = (count - 1) * step + block;
    let mut merged = shape.to_vec();
    merged.splice(axis..axis + 2, [len]);
    fn add<T: Field>(a: &Array, dims: [usize; 6], merged: &[usize]) -> Result<Array> {
        let [before, count, block, after, step, len] = dims;
        let data = lend::<T>(a, a.shape())?;
        let mut out = vec![T::zero(); before * len * after];
        for (i, run) in data.chunks_exact(after.max(1)).enumerate() {
            let (outer, b, j) = (i / block / count, i / block % count, i % block);
            debug_assert!(outer < before);
            let at = (outer * len + b * step + j) * after;
            out[at..at + after]
                .iter_mut()
                .zip(run)
                .for_each(|(o, &x)| *o += x);
        }
        store(out, merged)
    }
    let dims = [before, count, block, after, step, len];
    with_field!(work_dtype(&[a])?, T => add::<T>(a, dims, &merged))
}

/// `scipy.signal.oaconvolve`: as [`fftconvolve`], by the overlap-add method, which is faster when
/// one array is much longer than the other.
pub fn oaconvolve(
    x: &Array,
    h: &Array,
    mode: ConvolveMode,
    axes: Option<&[isize]>,
) -> Result<Array> {
    if x.shape() == h.shape() || x.ndim() != h.ndim() || x.is_empty() || h.is_empty() {
        return fftconvolve(x, h, mode, axes);
    }
    let (mut used, swap) = fft_axes(x, h, mode, axes)?;
    used.sort_unstable();
    let (a, b) = if swap { (h, x) } else { (x, h) };
    let (xs, hs) = (a.shape(), b.shape());
    let cuts = used
        .iter()
        .map(|&i| blocks(xs[i], hs[i]))
        .collect::<Result<Vec<_>>>()?;
    if cuts.iter().all(Option::is_none) {
        return fftconvolve(x, h, mode, axes);
    }

    // Before every axis of the transforms comes one that counts its blocks.
    let (mut x_shape, mut h_shape) = (xs.to_vec(), hs.to_vec());
    let (mut x_padded, mut h_padded) = (xs.to_vec(), hs.to_vec());
    let mut lengths = Vec::new();
    let mut steps = Vec::new();
    for (k, (&i, cut)) in used.iter().zip(&cuts).enumerate() {
        let (n, m) = (xs[i], hs[i]);
        let (length, step) = cut.unwrap_or((n + m - 1, 0));
        // The shorter one stays whole.
        let split = |len: usize, other: usize| match cut {
            Some(_) if len > other => (len.div_ceil(step), step),
            _ => (1, len),
        };
        let ((x_count, x_len), (h_count, h_len)) = (split(n, m), split(m, n));
        x_shape.splice(i + k..=i + k, [x_count, x_len]);
        h_shape.splice(i + k..=i + k, [h_count, h_len]);
        x_padded[i] = x_count * x_len;
        h_padded[i] = h_count * h_len;
        lengths.push(length);
        steps.push(step);
    }
    let blocked = |a: &Array, padded: &[usize], shape: &[usize]| -> Result<Array> {
        let pad: Vec<(usize, usize)> = padded
            .iter()
            .zip(a.shape())
            .map(|(&p, &n)| (0, p - n))
            .collect();
        let a = numers::manip::pad(a, &pad, numers::PadMode::Constant, Scalar::I64(0))?;
        let a = contiguous(&a);
        a.reshape(shape).ok_or(Error::ShapeMismatch)
    };
    let inner: Vec<isize> = used
        .iter()
        .enumerate()
        .map(|(k, &i)| (i + k + 1) as isize)
        .collect();
    let mut out = transformed(
        &blocked(a, &x_padded, &x_shape)?,
        &blocked(b, &h_padded, &h_shape)?,
        &lengths,
        &inner,
    )?;
    // From the last axis on, so that those before keep their places.
    for (k, &i) in used.iter().enumerate().rev() {
        out = overlap_add(&out, i + k, steps[k])?;
    }
    let full = full_shape(xs, hs, &used);
    let start = vec![0; full.len()];
    apply_mode(&cut(&out, &start, &full)?, xs, hs, mode, &used)
}

/// The index into `0..n` that the index `i` outside of it mirrors or repeats.
fn outside(i: isize, n: usize, boundary: Boundary) -> Option<usize> {
    let n = n as isize;
    if (0..n).contains(&i) {
        return Some(i as usize);
    }
    if n == 0 {
        return None;
    }
    match boundary {
        Boundary::Fill(_) => None,
        Boundary::Wrap => Some(i.rem_euclid(n) as usize),
        Boundary::Symm => {
            let i = i.rem_euclid(2 * n);
            Some(i.min(2 * n - 1 - i) as usize)
        }
    }
}

/// `x` with `by` more rows and columns on every side, as `boundary` says.
fn extend<T: Elem>(
    x: &[T],
    shape: &[usize],
    by: [usize; 2],
    boundary: Boundary,
    fill: T,
) -> Vec<T> {
    let (rows, cols) = (shape[0], shape[1]);
    let index = |i: usize, by: usize, n: usize| outside(i as isize - by as isize, n, boundary);
    let mut out = Vec::new();
    for i in 0..rows + 2 * by[0] {
        let row = index(i, by[0], rows);
        for j in 0..cols + 2 * by[1] {
            out.push(match (row, index(j, by[1], cols)) {
                (Some(i), Some(j)) => x[i * cols + j],
                _ => fill,
            });
        }
    }
    out
}

/// The sum of 2-dimensional arrays with a boundary, at the offsets `start` of the full one.
fn sum2d(
    x: &Array,
    h: &Array,
    boundary: Boundary,
    start: &[usize],
    shape: &[usize],
) -> Result<Array> {
    let dtype = result_dtype(x, h)?;
    let by = [
        h.shape()[0].saturating_sub(1),
        h.shape()[1].saturating_sub(1),
    ];
    let start = [start[0] + by[0], start[1] + by[1]];
    let fill = match boundary {
        Boundary::Fill(v) => Array::full(dtype, &[1], v, Order::C)?,
        _ => Array::zeros(dtype, &[1], Order::C)?,
    };
    let out = with_elem!(dtype, T => {
        let fill = elements::<T>(&fill)?[0];
        let ext = extend(&elements::<T>(x)?, x.shape(), by, boundary, fill);
        let ext_shape = [x.shape()[0] + 2 * by[0], x.shape()[1] + 2 * by[1]];
        let out = part::<T>(&ext, &ext_shape, &elements(h)?, h.shape(), &start, shape);
        Array::from_vec(out, shape)?
    });
    out.astype(dtype)
}

fn two_dimensional(x: &Array, h: &Array, name: &str) -> Result<()> {
    match x.ndim() == 2 && h.ndim() == 2 {
        true => Ok(()),
        false => Err(Error::Value(format!(
            "{name} inputs must both be 2-D arrays"
        ))),
    }
}

/// `scipy.signal.convolve2d`: the convolution of 2-dimensional arrays by sums.
pub fn convolve2d(x: &Array, h: &Array, mode: ConvolveMode, boundary: Boundary) -> Result<Array> {
    two_dimensional(x, h, "convolve2d")?;
    let (x, h) = match swapped(mode, x.shape(), h.shape(), 0..2)? {
        true => (h, x),
        false => (x, h),
    };
    let (start, shape) = window(x.shape(), h.shape(), mode, |_| true);
    sum2d(x, h, boundary, &start, &shape)
}

/// `scipy.signal.correlate2d`: the cross-correlation of 2-dimensional arrays by sums. In "same"
/// mode with even lengths it lies one element away from that of [`correlate`], as SciPy's does.
pub fn correlate2d(x: &Array, y: &Array, mode: ConvolveMode, boundary: Boundary) -> Result<Array> {
    two_dimensional(x, y, "correlate2d")?;
    let swap = swapped(mode, x.shape(), y.shape(), 0..2)?;
    // As SciPy: the swapped result is reversed, and not conjugated.
    let (x, y) = if swap { (y, x) } else { (x, y) };
    let (mut start, shape) = window(x.shape(), y.shape(), mode, |_| true);
    if mode == ConvolveMode::Same {
        start = y.shape().iter().map(|m| m / 2).collect();
    }
    let out = sum2d(x, &reverse_conj(y)?, boundary, &start, &shape)?;
    match swap {
        true => Ok(contiguous(&out.flip(None)?)),
        false => Ok(out),
    }
}

/// `scipy.signal.deconvolve`: the quotient and the remainder of the polynomial division of `signal`
/// by `divisor`, such that `signal = convolve(divisor, quotient) + remainder`. The quotient is
/// empty if the divisor is the longer one.
pub fn deconvolve(signal: &Array, divisor: &Array) -> Result<(Array, Array)> {
    let (n, d) = (signal.len(), divisor.len());
    if signal.ndim() != 1 || divisor.ndim() != 1 || n == 0 || d == 0 {
        return Err(Error::Value(
            "signal and divisor must be non-empty 1d arrays".into(),
        ));
    }
    if d > n {
        let empty = Array::zeros(DType::F64, &[0], Order::C)?;
        return Ok((empty, signal.copy(Order::C)));
    }
    let dtype = work_dtype(&[signal, divisor, &Array::zeros(DType::F64, &[0], Order::C)?])?;
    fn divide<T: Field>(signal: &Array, divisor: &Array) -> Result<Array> {
        let num = lend::<T>(signal, signal.shape())?;
        let den = lend::<T>(divisor, divisor.shape())?;
        if den[0] == T::zero() {
            return Err(Error::Value(
                "filter coefficient a[0] == 0 not supported yet".into(),
            ));
        }
        let den: Vec<T> = den.iter().map(|&a| a.over(den[0])).collect();
        let lead = lend::<T>(divisor, divisor.shape())?[0];
        let len = num.len() - den.len() + 1;
        let mut q: Vec<T> = Vec::with_capacity(len);
        for i in 0..len {
            let mut x = num[i].over(lead);
            for k in 1..den.len().min(i + 1) {
                x -= den[k] * q[i - k];
            }
            q.push(x);
        }
        store(q, &[len])
    }
    let quotient = with_field!(dtype, T => divide::<T>(signal, divisor))?;
    let product = convolve(divisor, &quotient, ConvolveMode::Full, Method::Auto)?;
    let remainder = op(Ufunc::Subtract, signal, &product)?;
    Ok((quotient, remainder))
}
