//! The four element types that linear algebra computes in, and the way between
//! [`numers::Array`] and faer's matrices.

use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use faer::traits::ComplexField;
use faer::{Mat, MatRef, c32, c64};
use numers::dtype::Item;
use numers::{Array, Complex, DType, Error, Result, promote_types};

/// `f32`, `f64` and faer's complex numbers of them.
pub(crate) trait Field:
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
    /// Half the distance from 1 to the next number, LAPACK's `eps`.
    const EPS: f64;

    fn of(x: Self::Item) -> Self;
    fn item(self) -> Self::Item;
    fn widen(self) -> Self::Wide;
    /// Drops the imaginary part of `im` for real numbers, and rounds to the precision.
    fn parts(re: f64, im: f64) -> Self;
    fn re(self) -> f64;
    fn im(self) -> f64;
    /// `self / d`, without overflow on the way.
    fn over(self, d: Self) -> Self;

    fn abs(self) -> f64 {
        self.re().hypot(self.im())
    }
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
    ($t:ty) => {
        impl Field for $t {
            type Item = $t;
            type Wide = f64;
            const EPS: f64 = <$t>::EPSILON as f64 / 2.0;
            fn of(x: $t) -> Self {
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
            const EPS: f64 = <$r>::EPSILON as f64 / 2.0;
            fn of(x: Complex<$r>) -> Self {
                Self::new(x.re, x.im)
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

real!(f32);
real!(f64);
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

/// The elements of `a`, broadcast to `shape`, in row-major order.
pub(crate) fn load<T: Field>(a: &Array, shape: &[usize]) -> Result<Vec<T>> {
    let a = a.astype(T::Item::DTYPE)?.broadcast_to(shape)?;
    Ok(match a.as_slice::<T::Item>() {
        Some(s) => s.iter().map(|&x| T::of(x)).collect(),
        None => {
            let v = a.to_vec::<T::Item>().expect("cast to this dtype");
            v.into_iter().map(T::of).collect()
        }
    })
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
    out.resize(start + m.nrows() * m.ncols(), T::zero());
    faer::MatMut::from_row_major_slice_mut(&mut out[start..], m.nrows(), m.ncols()).copy_from(m);
}

/// The largest sum of magnitudes in a column; NaN if there is one in the matrix.
pub(crate) fn norm1<T: Field>(m: &Mat<T>) -> f64 {
    (0..m.ncols())
        .map(|j| m.col_as_slice(j).iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, |a, b| if a >= b || a.is_nan() { a } else { b })
}
