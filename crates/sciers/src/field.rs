//! The four element types that linear algebra computes in, and the way between
//! [`numers::Array`] and faer's matrices.

use std::borrow::Cow;
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use faer::diag::DiagMut;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self, ComputeEigenvectors as Vectors};
use faer::traits::ComplexField;
use faer::traits::pulp::bytemuck;
use faer::{Mat, MatMut, MatRef, Par, c32, c64};
use numers::dtype::Item;
use numers::{Array, Complex, DType, Error, Result, promote_types};
use rayon::prelude::*;

use crate::par;

/// Eigenvalues, left and right eigenvectors.
type Eig<T> = (
    Vec<<T as Field>::Complexified>,
    Option<Mat<<T as Field>::Complexified>>,
    Option<Mat<<T as Field>::Complexified>>,
);

/// `f32`, `f64` and faer's complex numbers of them.
pub trait Field:
    ComplexField
    + Copy
    + PartialEq
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
{
    /// The element type of numers arrays of these numbers.
    type Item: Item;
    /// The same field in double precision.
    type Wide: Field;
    /// The real numbers of the same precision.
    type RealPart: Field;
    /// The complex numbers of the same precision.
    type Complexified: Field;
    /// Half the distance from 1 to the next number, LAPACK's `eps`.
    const EPS: f64;

    fn of(x: Self::Item) -> Self;
    /// The same memory as these numbers.
    fn same(x: &[Self::Item]) -> &[Self];
    fn item(self) -> Self::Item;
    fn widen(self) -> Self::Wide;
    /// Drops the imaginary part of `im` for real numbers, and rounds to the precision.
    fn parts(re: f64, im: f64) -> Self;
    fn re(self) -> f64;
    fn im(self) -> f64;
    /// The eigenvalues of a square matrix, and its left and right eigenvectors if asked for, at
    /// any scale. `None` if the iterations do not converge.
    fn eig(a: MatRef<'_, Self>, left: bool, right: bool, par: Par) -> Option<Eig<Self>>;
    /// `self / d`, without overflow on the way.
    fn over(self, d: Self) -> Self;

    fn modulus(self) -> f64;
    fn conj(self) -> Self {
        Self::parts(self.re(), -self.im())
    }
    fn zero() -> Self {
        Self::parts(0.0, 0.0)
    }
    fn one() -> Self {
        Self::parts(1.0, 0.0)
    }
}

macro_rules! real {
    ($t:ty, $c:ty) => {
        impl Field for $t {
            type Item = $t;
            type Wide = f64;
            type RealPart = $t;
            type Complexified = $c;
            fn modulus(self) -> f64 {
                f64::from(self).abs()
            }
            fn eig(a: MatRef<'_, Self>, left: bool, right: bool, par: Par) -> Option<Eig<Self>> {
                let n = a.nrows();
                let (mut re, mut im) = (vec![0.0; n], vec![0.0; n]);
                let vectors = |on: bool| on.then(|| Mat::<$t>::zeros(n, n));
                let (mut l, mut r) = (vectors(left), vectors(right));
                let job = |on| if on { Vectors::Yes } else { Vectors::No };
                let mut mem = MemBuffer::new(evd::evd_scratch::<$t>(
                    n,
                    job(left),
                    job(right),
                    par,
                    Default::default(),
                ));
                evd::evd_real(
                    a,
                    DiagMut::from_slice_mut(&mut re),
                    DiagMut::from_slice_mut(&mut im),
                    l.as_mut().map(|m| m.as_mut()),
                    r.as_mut().map(|m| m.as_mut()),
                    par,
                    MemStack::new(&mut mem),
                    Default::default(),
                )
                .ok()?;
                // The vectors of a conjugate pair are held as the real and the imaginary part of
                // the first, which has the positive imaginary part.
                let unpack = |m: Mat<$t>| {
                    let mut out = Mat::zeros(n, n);
                    let mut j = 0;
                    while j < n {
                        let pair = im[j] != 0.0 && j + 1 < n;
                        for i in 0..n {
                            if pair {
                                let (x, y) = (m[(i, j)], m[(i, j + 1)]);
                                out[(i, j)] = <$c>::new(x, y);
                                out[(i, j + 1)] = <$c>::new(x, -y);
                            } else {
                                out[(i, j)] = <$c>::new(m[(i, j)], 0.0);
                            }
                        }
                        j += 1 + usize::from(pair);
                    }
                    out
                };
                let (l, r) = (l.map(unpack), r.map(unpack));
                let w = re.into_iter().zip(im).map(|(x, y)| <$c>::new(x, y));
                Some((w.collect(), l, r))
            }
            const EPS: f64 = <$t>::EPSILON as f64 / 2.0;
            fn of(x: $t) -> Self {
                x
            }
            fn same(x: &[$t]) -> &[$t] {
                x
            }
            fn item(self) -> $t {
                self
            }
            fn widen(self) -> f64 {
                self as f64
            }
            fn parts(re: f64, _: f64) -> Self {
                re as $t
            }
            fn re(self) -> f64 {
                self as f64
            }
            fn im(self) -> f64 {
                0.0
            }
            fn over(self, d: Self) -> Self {
                self / d
            }
        }
    };
}

macro_rules! complex {
    ($t:ty, $r:ty) => {
        impl Field for $t {
            type Item = Complex<$r>;
            type Wide = c64;
            type RealPart = $r;
            type Complexified = $t;
            fn modulus(self) -> f64 {
                let (re, im) = (f64::from(self.re), f64::from(self.im));
                if size_of::<$r>() == 4 {
                    // The squares of these are numbers of `f64`.
                    return match re.is_infinite() || im.is_infinite() {
                        true => f64::INFINITY,
                        false => (re * re + im * im).sqrt(),
                    };
                }
                re.hypot(im)
            }
            fn eig(a: MatRef<'_, Self>, left: bool, right: bool, par: Par) -> Option<Eig<Self>> {
                let n = a.nrows();
                let mut w = vec![Self::new(0.0, 0.0); n];
                let vectors = |on: bool| on.then(|| Mat::<$t>::zeros(n, n));
                let (mut l, mut r) = (vectors(left), vectors(right));
                let job = |on| if on { Vectors::Yes } else { Vectors::No };
                let mut mem = MemBuffer::new(evd::evd_scratch::<$t>(
                    n,
                    job(left),
                    job(right),
                    par,
                    Default::default(),
                ));
                evd::evd_cplx(
                    a,
                    DiagMut::from_slice_mut(&mut w),
                    l.as_mut().map(|m| m.as_mut()),
                    r.as_mut().map(|m| m.as_mut()),
                    par,
                    MemStack::new(&mut mem),
                    Default::default(),
                )
                .ok()?;
                Some((w, l, r))
            }
            const EPS: f64 = <$r>::EPSILON as f64 / 2.0;
            fn of(x: Complex<$r>) -> Self {
                Self::new(x.re, x.im)
            }
            fn same(x: &[Complex<$r>]) -> &[Self] {
                bytemuck::cast_slice(x)
            }
            fn item(self) -> Complex<$r> {
                Complex {
                    re: self.re,
                    im: self.im,
                }
            }
            fn widen(self) -> c64 {
                c64::new(self.re as f64, self.im as f64)
            }
            fn parts(re: f64, im: f64) -> Self {
                Self::new(re as $r, im as $r)
            }
            fn re(self) -> f64 {
                self.re as f64
            }
            fn im(self) -> f64 {
                self.im as f64
            }
            // Smith's method.
            fn over(self, d: Self) -> Self {
                if d.re.abs() >= d.im.abs() {
                    let r = d.im / d.re;
                    let den = d.re + d.im * r;
                    Self::new((self.re + self.im * r) / den, (self.im - self.re * r) / den)
                } else {
                    let r = d.re / d.im;
                    let den = d.re * r + d.im;
                    Self::new((self.re * r + self.im) / den, (self.im * r - self.re) / den)
                }
            }
        }
    };
}

real!(f32, c32);
real!(f64, c64);
complex!(c32, f32);
complex!(c64, f64);

/// The dtype in which linear algebra on `arrays` runs: `f32`, `f64` or a complex of them.
/// Booleans and integers compute as `f64`, `float16` as `f32`.
pub(crate) fn work_dtype(arrays: &[&Array]) -> Result<DType> {
    let mut dtype = arrays[0].dtype();
    for a in arrays {
        dtype = promote_types(dtype, a.dtype())?;
    }
    match dtype {
        DType::F32 | DType::F64 | DType::C64 | DType::C128 => Ok(dtype),
        DType::F16 => Ok(DType::F32),
        d if d.is_bool() || d.is_integer() => Ok(DType::F64),
        d => Err(Error::Type(format!(
            "linear algebra does not support dtype {d}"
        ))),
    }
}

/// Runs `$body` with `$T` as the element type of `$dtype`, which [`work_dtype`] gave.
macro_rules! with_field {
    ($dtype:expr, $T:ident => $body:expr) => {
        match $dtype {
            numers::DType::F32 => {
                type $T = f32;
                $body
            }
            numers::DType::F64 => {
                type $T = f64;
                $body
            }
            numers::DType::C64 => {
                type $T = faer::c32;
                $body
            }
            numers::DType::C128 => {
                type $T = faer::c64;
                $body
            }
            _ => unreachable!("work_dtype gives no other dtype"),
        }
    };
}
pub(crate) use with_field;

/// The elements of `a`, broadcast to `shape`, in row-major order: in place where they are.
pub(crate) fn lend<'a, T: Field>(a: &'a Array, shape: &[usize]) -> Result<Cow<'a, [T]>> {
    if a.shape() == shape
        && let Some(x) = a.as_slice::<T::Item>()
    {
        return Ok(Cow::Borrowed(T::same(x)));
    }
    let a = a.astype(T::Item::DTYPE)?.broadcast_to(shape)?;
    Ok(Cow::Owned(match a.as_slice::<T::Item>() {
        Some(s) => T::same(s).to_vec(),
        None => {
            let v = a.to_vec::<T::Item>().expect("cast to this dtype");
            v.into_iter().map(T::of).collect()
        }
    }))
}

/// [`lend`] for those that need elements of their own.
pub(crate) fn load<T: Field>(a: &Array, shape: &[usize]) -> Result<Vec<T>> {
    Ok(lend(a, shape)?.into_owned())
}

/// The array of `shape` with these elements in row-major order.
pub(crate) fn store<T: Field>(data: Vec<T>, shape: &[usize]) -> Result<Array> {
    Array::from_vec(data.into_iter().map(T::item).collect(), shape)
}

/// The `rows` by `cols` matrix with these elements in row-major order.
pub(crate) fn view<T>(data: &[T], rows: usize, cols: usize) -> MatRef<'_, T> {
    MatRef::from_row_major_slice(data, rows, cols)
}

/// Appends the elements of `m` to `out`, row by row.
pub(crate) fn push<T: Field>(out: &mut Vec<T>, m: MatRef<'_, T>) {
    let start = out.len();
    let size = m.nrows() * m.ncols();
    if start == 0 {
        // Zeros of the system, whose pages the threads of `copy` are the first to touch.
        *out = vec![T::zero(); size];
    } else {
        out.resize(start + size, T::zero());
    }
    copy(
        m,
        MatMut::from_row_major_slice_mut(&mut out[start..], m.nrows(), m.ncols()),
    );
}

/// `m` in a matrix of its own.
pub(crate) fn owned<T: Field>(m: MatRef<'_, T>) -> Mat<T> {
    let mut out = Mat::zeros(m.nrows(), m.ncols());
    copy(m, out.as_mut());
    out
}

/// `a @ b`. The operator of faer would take the threads of its own pool, also for the smallest matrices.
pub(crate) fn mul<T: Field>(a: MatRef<'_, T>, b: MatRef<'_, T>) -> Mat<T> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    let work = a.nrows() as f64 * a.ncols() as f64 * b.ncols() as f64;
    par::with(work.cbrt().round() as usize, |par| {
        faer::linalg::matmul::matmul(
            &mut out,
            faer::Accum::Replace,
            a,
            b,
            <T as Field>::one(),
            par,
        )
    });
    out
}

/// Copies between row- and column-major matrices in blocks that fit the cache.
fn copy<T: Field>(from: MatRef<'_, T>, to: MatMut<'_, T>) {
    const BLOCK: usize = 32;
    // The columns of `to` are what lies together in memory.
    let (from, mut to) = match to.row_stride().unsigned_abs() > to.col_stride().unsigned_abs() {
        true => (from.transpose(), to.transpose_mut()),
        false => (from, to),
    };
    let (m, n) = (from.nrows(), from.ncols());
    if m == 0 || n == 0 {
        return;
    }
    let columns = |j: usize, mut to: MatMut<'_, T>| {
        for i in (0..m).step_by(BLOCK) {
            let (rows, cols) = (BLOCK.min(m - i), to.ncols());
            to.as_mut()
                .submatrix_mut(i, 0, rows, cols)
                .copy_from(from.submatrix(i, j * BLOCK, rows, cols));
        }
    };
    let order = if m * n >= par::WORK { usize::MAX } else { 0 };
    par::with(order, |par| match par {
        Par::Seq => {
            for j in 0..n.div_ceil(BLOCK) {
                let width = BLOCK.min(n - j * BLOCK);
                columns(j, to.as_mut().subcols_mut(j * BLOCK, width));
            }
        }
        _ => (to.par_col_chunks_mut(BLOCK).enumerate()).for_each(|(j, to)| columns(j, to)),
    });
}

/// The sum of the magnitudes.
pub(crate) fn magnitudes<T: Field>(x: &[T]) -> f64 {
    let quick = par::simd(
        #[inline(always)]
        || {
            const LANES: usize = 16;
            let size = |x: T| match <T::Item as Item>::DTYPE.is_complex() {
                true => (x.re() * x.re() + x.im() * x.im()).sqrt(),
                false => x.re().abs(),
            };
            let (chunks, rest) = x.as_chunks::<LANES>();
            let mut lanes = [0.0; LANES];
            for x in chunks {
                for l in 0..LANES {
                    lanes[l] += size(x[l]);
                }
            }
            lanes.iter().sum::<f64>() + rest.iter().map(|&x| size(x)).sum::<f64>()
        },
    );
    // Squares that underflow are too small to be seen in this, and none overflows.
    match (1e-130..=f64::MAX).contains(&quick) {
        true => quick,
        false => x.iter().map(|x| x.modulus()).sum(),
    }
}

/// The largest sum of magnitudes in a column; NaN if there is one in the matrix.
pub(crate) fn norm1<T: Field>(m: &Mat<T>) -> f64 {
    (0..m.ncols())
        .map(|j| magnitudes(m.col_as_slice(j)))
        .fold(0.0, |a, b| if a >= b || a.is_nan() { a } else { b })
}
