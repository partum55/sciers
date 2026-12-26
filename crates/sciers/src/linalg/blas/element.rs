//! The four element types of BLAS, and the way to faer's.

use std::borrow::Cow;
use std::fmt::Debug;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

use numers::Complex;
use numers::dtype::Item;

use crate::field::Field;

mod sealed {
    pub trait Sealed {}
}

/// `f32`, `f64` or a [`Complex`] of them: the element types of BLAS and LAPACK, `s`, `d`, `c` and `z`.
pub trait Element:
    sealed::Sealed
    + Item
    + Copy
    + Debug
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + AddAssign
{
    /// The real numbers of the same precision.
    type Real: Element<Real = Self::Real> + PartialOrd + Into<f64>;
    /// The same number in faer.
    #[doc(hidden)]
    type Faer: Field;
    /// 0
    const ZERO: Self;
    /// 1
    const ONE: Self;

    /// `re + im i`; for real numbers `re`.
    fn new(re: Self::Real, im: Self::Real) -> Self;
    /// Rounded to the precision; real numbers drop `im`.
    fn round(re: f64, im: f64) -> Self;
    /// The real part.
    fn re(self) -> Self::Real;
    /// The imaginary part, 0 for real numbers.
    fn im(self) -> Self::Real;
    /// The complex conjugate.
    fn conj(self) -> Self;
    /// `self / d`, without overflow on the way.
    fn over(self, d: Self) -> Self;
    /// The numbers of faer, without a copy where they are the same.
    #[doc(hidden)]
    fn faer(x: &[Self]) -> Cow<'_, [Self::Faer]>;
    /// `f` on the numbers of faer, which it changes.
    #[doc(hidden)]
    fn with_faer<R>(x: &mut [Self], f: impl FnOnce(&mut [Self::Faer]) -> R) -> R;
}

macro_rules! real {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            type Real = $t;
            type Faer = $t;
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            #[inline(always)]
            fn new(re: $t, _: $t) -> Self {
                re
            }
            fn round(re: f64, _: f64) -> Self {
                re as $t
            }
            #[inline(always)]
            fn re(self) -> $t {
                self
            }
            #[inline(always)]
            fn im(self) -> $t {
                0.0
            }
            #[inline(always)]
            fn conj(self) -> Self {
                self
            }
            #[inline(always)]
            fn over(self, d: Self) -> Self {
                self / d
            }
            fn faer(x: &[Self]) -> Cow<'_, [$t]> {
                Cow::Borrowed(x)
            }
            fn with_faer<R>(x: &mut [Self], f: impl FnOnce(&mut [$t]) -> R) -> R {
                f(x)
            }
        }
    )*};
}
real!(f32, f64);

macro_rules! complex {
    ($($t:ty => $faer:ty),*) => {$(
        impl sealed::Sealed for Complex<$t> {}
        impl Element for Complex<$t> {
            type Real = $t;
            type Faer = $faer;
            const ZERO: Self = Complex::new(0.0, 0.0);
            const ONE: Self = Complex::new(1.0, 0.0);
            #[inline(always)]
            fn new(re: $t, im: $t) -> Self {
                Complex { re, im }
            }
            fn round(re: f64, im: f64) -> Self {
                Complex { re: re as $t, im: im as $t }
            }
            #[inline(always)]
            fn re(self) -> $t {
                self.re
            }
            #[inline(always)]
            fn im(self) -> $t {
                self.im
            }
            #[inline(always)]
            fn conj(self) -> Self {
                Complex { re: self.re, im: -self.im }
            }
            #[inline(always)]
            fn over(self, d: Self) -> Self {
                <$faer>::of(self).over(<$faer>::of(d)).item()
            }
            fn faer(x: &[Self]) -> Cow<'_, [$faer]> {
                x.iter().map(|&x| <$faer>::of(x)).collect()
            }
            fn with_faer<R>(x: &mut [Self], f: impl FnOnce(&mut [$faer]) -> R) -> R {
                let mut y = Self::faer(x).into_owned();
                let r = f(&mut y);
                x.iter_mut().zip(y).for_each(|(x, y)| *x = y.item());
                r
            }
        }
    )*};
}
complex!(f32 => faer::c32, f64 => faer::c64);
