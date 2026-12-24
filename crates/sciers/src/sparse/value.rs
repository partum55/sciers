//! The element types of sparse matrices: indices are `int32` or `int64`, values any boolean, integer, `float32`,
//! `float64` or complex dtype, with the arithmetic of SciPy's `sparsetools`.

use std::borrow::Cow;

use numers::dtype::Item;
use numers::{Array, Complex, DType, Error, RawBool, Result, promote_types};

/// `int32` or `int64`.
pub(crate) trait Index: Item + Ord {
    const NIL: Self;
    fn at(self) -> usize;
    fn wide(self) -> i64;
    fn of(n: usize) -> Self;
    fn signed(n: i64) -> Self;
    /// Whether this is in `0..n`, compared in the width of the index so that the compiler can vectorize it.
    fn below(self, n: usize) -> bool;
}

macro_rules! index {
    ($($t:ty, $u:ty);*) => {$(
        impl Index for $t {
            const NIL: Self = 0;
            #[inline]
            fn at(self) -> usize {
                self as usize
            }
            #[inline]
            fn wide(self) -> i64 {
                i64::from(self)
            }
            #[inline]
            fn of(n: usize) -> Self {
                n as $t
            }
            #[inline]
            fn signed(n: i64) -> Self {
                n as $t
            }
            #[inline]
            fn below(self, n: usize) -> bool {
                // Negative ones are huge when unsigned.
                (self as $u) < n.min(<$t>::MAX as usize + 1) as $u
            }
        }
    )*};
}
index!(i32, u32; i64, u64);

/// The arithmetic of a value: integers wrap, booleans add with *or* and multiply with *and*, complex numbers are
/// ordered by their real and then their imaginary parts, and integers divided by zero give zero.
pub(crate) trait Value: Item {
    const ZERO: Self;
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn div(self, b: Self) -> Self;
    fn eq(self, b: Self) -> bool;
    fn lt(self, b: Self) -> bool;
    fn le(self, b: Self) -> bool {
        self.lt(b) || self.eq(b)
    }
    #[inline]
    fn nonzero(self) -> bool {
        !self.eq(Self::ZERO)
    }
}

macro_rules! integer {
    ($($t:ty),*) => {$(
        impl Value for $t {
            const ZERO: Self = 0;
            #[inline]
            fn add(self, b: Self) -> Self {
                self.wrapping_add(b)
            }
            #[inline]
            fn sub(self, b: Self) -> Self {
                self.wrapping_sub(b)
            }
            #[inline]
            fn mul(self, b: Self) -> Self {
                self.wrapping_mul(b)
            }
            #[inline]
            fn div(self, b: Self) -> Self {
                if b == 0 { 0 } else { self.wrapping_div(b) }
            }
            #[inline]
            fn eq(self, b: Self) -> bool {
                self == b
            }
            #[inline]
            fn lt(self, b: Self) -> bool {
                self < b
            }
        }
    )*};
}
integer!(i8, u8, i16, u16, i32, u32, i64, u64);

macro_rules! float {
    ($($t:ty),*) => {$(
        impl Value for $t {
            const ZERO: Self = 0.0;
            #[inline]
            fn add(self, b: Self) -> Self {
                self + b
            }
            #[inline]
            fn sub(self, b: Self) -> Self {
                self - b
            }
            #[inline]
            fn mul(self, b: Self) -> Self {
                self * b
            }
            #[inline]
            fn div(self, b: Self) -> Self {
                self / b
            }
            #[inline]
            fn eq(self, b: Self) -> bool {
                self == b
            }
            #[inline]
            fn lt(self, b: Self) -> bool {
                self < b
            }
            #[inline]
            fn le(self, b: Self) -> bool {
                self <= b
            }
        }

        impl Value for Complex<$t> {
            const ZERO: Self = Complex::new(0.0, 0.0);
            #[inline]
            fn add(self, b: Self) -> Self {
                self + b
            }
            #[inline]
            fn sub(self, b: Self) -> Self {
                self - b
            }
            #[inline]
            fn mul(self, b: Self) -> Self {
                self * b
            }
            #[inline]
            fn div(self, b: Self) -> Self {
                self / b
            }
            #[inline]
            fn eq(self, b: Self) -> bool {
                self == b
            }
            #[inline]
            fn lt(self, b: Self) -> bool {
                if self.re == b.re { self.im < b.im } else { self.re < b.re }
            }
        }
    )*};
}
float!(f32, f64);

impl Value for RawBool {
    const ZERO: Self = RawBool(0);
    #[inline]
    fn add(self, b: Self) -> Self {
        RawBool(u8::from(self.0 != 0 || b.0 != 0))
    }
    #[inline]
    fn sub(self, b: Self) -> Self {
        RawBool(u8::from((self.0 != 0) != (b.0 != 0)))
    }
    #[inline]
    fn mul(self, b: Self) -> Self {
        RawBool(u8::from(self.0 != 0 && b.0 != 0))
    }
    #[inline]
    fn div(self, b: Self) -> Self {
        self.mul(b)
    }
    #[inline]
    fn eq(self, b: Self) -> bool {
        (self.0 != 0) == (b.0 != 0)
    }
    #[inline]
    #[allow(clippy::bool_comparison)]
    fn lt(self, b: Self) -> bool {
        (self.0 != 0) < (b.0 != 0)
    }
}

/// Runs `$body` with `$I` as the element type of the index dtype `$d`, which [`index_dtype`] gave.
macro_rules! with_index {
    ($d:expr, $I:ident => $body:expr) => {
        match $d {
            numers::DType::I32 => {
                type $I = i32;
                $body
            }
            _ => {
                type $I = i64;
                $body
            }
        }
    };
}

/// Runs `$body` with `$T` as the element type of the value dtype `$d`, which [`value_dtype`] gave.
macro_rules! with_value {
    ($d:expr, $T:ident => $body:expr) => {
        match $d {
            numers::DType::Bool => {
                type $T = numers::RawBool;
                $body
            }
            numers::DType::I8 => {
                type $T = i8;
                $body
            }
            numers::DType::U8 => {
                type $T = u8;
                $body
            }
            numers::DType::I16 => {
                type $T = i16;
                $body
            }
            numers::DType::U16 => {
                type $T = u16;
                $body
            }
            numers::DType::I32 => {
                type $T = i32;
                $body
            }
            numers::DType::U32 => {
                type $T = u32;
                $body
            }
            numers::DType::I64 => {
                type $T = i64;
                $body
            }
            numers::DType::U64 => {
                type $T = u64;
                $body
            }
            numers::DType::F32 => {
                type $T = f32;
                $body
            }
            numers::DType::F64 => {
                type $T = f64;
                $body
            }
            numers::DType::C64 => {
                type $T = numers::Complex<f32>;
                $body
            }
            numers::DType::C128 => {
                type $T = numers::Complex<f64>;
                $body
            }
            _ => unreachable!("value_dtype gives no other dtype"),
        }
    };
}
pub(crate) use {with_index, with_value};

/// `int32` if all of `arrays` fit in it by their dtype, else `int64`.
pub(crate) fn index_dtype(arrays: &[&Array]) -> Result<DType> {
    let mut wide = false;
    for a in arrays {
        match a.dtype() {
            DType::I8 | DType::U8 | DType::I16 | DType::U16 | DType::I32 => {}
            DType::U32 | DType::I64 | DType::U64 => wide = true,
            d => return Err(Error::Type(format!("indices must be integers, not {d}"))),
        }
    }
    Ok(if wide { DType::I64 } else { DType::I32 })
}

/// The dtype in which values of `arrays` are combined; `float16` computes as `float32`.
pub(crate) fn value_dtype(arrays: &[&Array]) -> Result<DType> {
    let mut dtype = arrays[0].dtype();
    for a in arrays {
        dtype = promote_types(dtype, a.dtype())?;
    }
    match dtype {
        DType::F16 => Ok(DType::F32),
        d if d.is_numeric() || d.is_bool() => Ok(d),
        d => Err(Error::Type(format!(
            "sparse matrices do not support dtype {d}"
        ))),
    }
}

/// The elements of `a` in row-major order as `T`, without a copy if they already are.
pub(crate) fn elements<T: Item>(a: &Array) -> Result<Cow<'_, [T]>> {
    if let Some(s) = a.as_slice::<T>() {
        return Ok(Cow::Borrowed(s));
    }
    let a = a.astype(T::DTYPE)?;
    Ok(Cow::Owned(a.to_vec::<T>().expect("cast to this dtype")))
}

/// A one-dimensional array of `data`.
pub(crate) fn array<T: Item>(data: Vec<T>) -> Result<Array> {
    let n = data.len();
    Array::from_vec(data, &[n])
}
