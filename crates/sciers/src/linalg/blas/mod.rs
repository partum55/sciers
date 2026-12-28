//! The functions of BLAS: `scipy.linalg.blas`.
//!
//! Each family is one function over the [`Element`] type, on slices: [`gemm`] is `sgemm`, `dgemm`, `cgemm` and `zgemm`.
//! Matrices are stored column by column, and vectors without gaps. Increments, offsets and everything else that the
//! Fortran interface has are arguments of [`call`], which finds a function by its name in BLAS and takes arrays:
//!
//! ```
//! use sciers::Array;
//! use sciers::linalg::blas::{self, Value};
//!
//! let x = Array::from_vec(vec![1.0_f64, 2.0, 3.0], &[3])?;
//! // n, offx, incx, offy, incy
//! let [Value::Real(d)] = blas::call("ddot", &[3, 0, 1, 0, 1], &[], &[Some(&x), Some(&x)])?[..] else { panic!() };
//! assert_eq!(d, 14.0);
//! # Ok::<(), sciers::Error>(())
//! ```
//!
//! Semantics are those of the reference BLAS, except that the functions of two or three matrices let a NaN or an
//! infinity through where the reference skips a product with 0.
//!
//! # How the parts fit together
//!
//! LAPACK is to be built the same way, so this is the pattern:
//!
//! - **The computation** is a generic function per family, here in `level1`, `level2` and `level3`: slices in, slices
//!   changed in place, sizes checked by `assert!`. [`Element`] is implemented for the element types of numers arrays, so
//!   that reals and complex numbers need no copy; [`Element::faer`] and [`Element::with_faer`] lend the slices to faer.
//!   Loops run in `simd`, for which the compiler makes versions with AVX2 and AVX-512 too.
//! - **Dispatch by name** is [`call`]: `FAMILIES` gives the family and the element type of a name, `run` is
//!   compiled for each type and has one arm per family. An arm takes its integers, scalars and arrays apart, each in
//!   the order of the arguments of the Fortran function, and reads its arrays through `Args`, which casts them, brings
//!   them into Fortran order (without a copy if they are in it) and gives results the shape of the argument they replace.
//! - **Argument handling** is Python, in `sciers/linalg/_f2py.py`: conversion as f2py does it, the checks and their
//!   messages, and the function objects. `sciers/linalg/_blas_families.py` has one function per family, with the
//!   signature, the defaults and the checks of SciPy's. All that arrives at [`call`] has been checked there.
//! - **The bindings** are one function that passes names, numbers and arrays on.
//! - **The tests** call each name of `FAMILIES` with random arguments and compare with SciPy: `tests/test_linalg_blas.py`.

pub(super) use level3::with_op;

mod element;
pub(super) mod level1;
mod level2;
mod level3;

use std::borrow::Cow;

use numers::{Array, Complex, DType, Error, Order, Result};

use super::Trans;
pub(super) use crate::par::simd;
pub use element::Element;
pub use level1::{asum, axpy, dot, dotc, iamax, nrm2, rot, rotg, rotm, rotmg, scal, scal_real};
pub use level2::{
    Storage, Triangle, gbmv, gemv, ger, gerc, hemv, her, her2, symv, syr, syr2, trmv, trsv,
};
pub use level3::{Matrix, Triangular, gemm, hemm, her2k, herk, symm, syr2k, syrk, trmm, trsm};

/// A result of [`call`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Value {
    /// A vector or a matrix, in Fortran order.
    Array(Array),
    /// A real number.
    Real(f64),
    /// A complex number.
    Complex(Complex<f64>),
    /// A position, counted from 0, or -1 for none.
    Index(i64),
}

/// Every family with its functions for `f32`, `f64` and complex numbers of them, or `""`.
const FAMILIES: &[(&str, [&str; 4])] = &[
    ("rotg", ["srotg", "drotg", "crotg", "zrotg"]),
    ("rotmg", ["srotmg", "drotmg", "", ""]),
    ("rot", ["srot", "drot", "csrot", "zdrot"]),
    ("rotm", ["srotm", "drotm", "", ""]),
    ("swap", ["sswap", "dswap", "cswap", "zswap"]),
    ("scal", ["sscal", "dscal", "cscal", "zscal"]),
    ("scal_real", ["", "", "csscal", "zdscal"]),
    ("copy", ["scopy", "dcopy", "ccopy", "zcopy"]),
    ("axpy", ["saxpy", "daxpy", "caxpy", "zaxpy"]),
    ("dot", ["sdot", "ddot", "cdotu", "zdotu"]),
    ("dotc", ["", "", "cdotc", "zdotc"]),
    ("nrm2", ["snrm2", "dnrm2", "scnrm2", "dznrm2"]),
    ("asum", ["sasum", "dasum", "scasum", "dzasum"]),
    ("iamax", ["isamax", "idamax", "icamax", "izamax"]),
    ("gemv", ["sgemv", "dgemv", "cgemv", "zgemv"]),
    ("gbmv", ["sgbmv", "dgbmv", "cgbmv", "zgbmv"]),
    ("symv", ["ssymv", "dsymv", "", ""]),
    ("hemv", ["", "", "chemv", "zhemv"]),
    ("sbmv", ["ssbmv", "dsbmv", "", ""]),
    ("hbmv", ["", "", "chbmv", "zhbmv"]),
    ("spmv", ["sspmv", "dspmv", "cspmv", "zspmv"]),
    ("hpmv", ["", "", "chpmv", "zhpmv"]),
    ("trmv", ["strmv", "dtrmv", "ctrmv", "ztrmv"]),
    ("tbmv", ["stbmv", "dtbmv", "ctbmv", "ztbmv"]),
    ("tpmv", ["stpmv", "dtpmv", "ctpmv", "ztpmv"]),
    ("trsv", ["strsv", "dtrsv", "ctrsv", "ztrsv"]),
    ("tbsv", ["stbsv", "dtbsv", "ctbsv", "ztbsv"]),
    ("tpsv", ["stpsv", "dtpsv", "ctpsv", "ztpsv"]),
    ("ger", ["sger", "dger", "cgeru", "zgeru"]),
    ("gerc", ["", "", "cgerc", "zgerc"]),
    ("syr", ["ssyr", "dsyr", "csyr", "zsyr"]),
    ("her", ["", "", "cher", "zher"]),
    ("spr", ["sspr", "dspr", "cspr", "zspr"]),
    ("hpr", ["", "", "chpr", "zhpr"]),
    ("syr2", ["ssyr2", "dsyr2", "", ""]),
    ("her2", ["", "", "cher2", "zher2"]),
    ("spr2", ["sspr2", "dspr2", "", ""]),
    ("hpr2", ["", "", "chpr2", "zhpr2"]),
    ("gemm", ["sgemm", "dgemm", "cgemm", "zgemm"]),
    ("symm", ["ssymm", "dsymm", "csymm", "zsymm"]),
    ("hemm", ["", "", "chemm", "zhemm"]),
    ("syrk", ["ssyrk", "dsyrk", "csyrk", "zsyrk"]),
    ("herk", ["", "", "cherk", "zherk"]),
    ("syr2k", ["ssyr2k", "dsyr2k", "csyr2k", "zsyr2k"]),
    ("her2k", ["", "", "cher2k", "zher2k"]),
    ("trmm", ["strmm", "dtrmm", "ctrmm", "ztrmm"]),
    ("trsm", ["strsm", "dtrsm", "ctrsm", "ztrsm"]),
];

const DTYPES: [DType; 4] = [DType::F32, DType::F64, DType::C64, DType::C128];

/// The name of every function, its family, and its element type as the letter that BLAS has for it: `s`, `d`, `c` or `z`.
pub fn names() -> impl Iterator<Item = (&'static str, &'static str, char)> {
    FAMILIES.iter().flat_map(|&(family, names)| {
        let typed = names.into_iter().zip("sdcz".chars());
        typed
            .filter(|(name, _)| !name.is_empty())
            .map(move |(name, letter)| (name, family, letter))
    })
}

/// The function `name` of BLAS on arrays.
///
/// `ints`, `scalars` and `arrays` are its arguments in the order that this table gives for its family. Flags are 0 or 1,
/// and `trans` 0, 1 or 2 for the matrix, its transpose and its adjoint. An array that is only an output may be `None`
/// for zeros. Arrays are cast to the type of the function, and their elements are taken in Fortran order; one that is
/// changed comes back in a new array of the same shape.
///
/// | family | `ints` | `scalars` | `arrays` |
/// |---|---|---|---|
/// | `rotg` | | `a, b` | |
/// | `rotmg` | | `d1, d2, x1, y1` | |
/// | `rot` | `n, offx, incx, offy, incy` | `c, s` | `x, y` |
/// | `rotm` | `n, offx, incx, offy, incy` | | `x, y, param` |
/// | `swap`, `copy`, `dot`, `dotu`, `dotc` | `n, offx, incx, offy, incy` | | `x, y` |
/// | `axpy` | `n, offx, incx, offy, incy` | `a` | `x, y` |
/// | `scal` | `n, offx, incx` | `a` | `x` |
/// | `nrm2`, `asum`, `iamax` | `n, offx, incx` | | `x` |
/// | `gemv` | `trans, m, n, offx, incx, offy, incy` | `alpha, beta` | `a, x, [y]` |
/// | `gbmv` | `trans, m, n, kl, ku, offx, incx, offy, incy` | `alpha, beta` | `a, x, [y]` |
/// | `symv`, `spmv` | `lower, n, offx, incx, offy, incy` | `alpha, beta` | `a, x, [y]` |
/// | `sbmv` | `lower, n, k, offx, incx, offy, incy` | `alpha, beta` | `a, x, [y]` |
/// | `trmv`, `tpmv`, `trsv`, `tpsv` | `lower, trans, unit, n, offx, incx` | | `a, x` |
/// | `tbmv`, `tbsv` | `lower, trans, unit, n, k, offx, incx` | | `a, x` |
/// | `ger` | `m, n, incx, incy` | `alpha` | `x, y, [a]` |
/// | `syr`, `spr` | `lower, n, offx, incx` | `alpha` | `x, [a]` |
/// | `syr2`, `spr2` | `lower, n, offx, incx, offy, incy` | `alpha` | `x, y, [a]` |
/// | `gemm` | `trans_a, trans_b, m, n, k` | `alpha, beta` | `a, b, [c]` |
/// | `symm` | `right, lower, m, n` | `alpha, beta` | `a, b, [c]` |
/// | `syrk` | `trans, lower, n, k` | `alpha, beta` | `a, [c]` |
/// | `syr2k` | `trans, lower, n, k` | `alpha, beta` | `a, b, [c]` |
/// | `trmm`, `trsm` | `right, lower, trans, unit, m, n, rows, cols` | `alpha` | `a, b` |
///
/// The hermitian families take what the symmetric ones do. `rows` and `cols` are those of `a`.
///
/// # Errors
/// If there is no such function, if there are too many or too few arguments, or if an array cannot be cast.
///
/// # Panics
/// If an array is too short for the sizes and increments.
pub fn call(
    name: &str,
    ints: &[i64],
    scalars: &[Complex<f64>],
    arrays: &[Option<&Array>],
) -> Result<Vec<Value>> {
    let routine = Routine::named(name)
        .ok_or_else(|| Error::Value(format!("BLAS has no function {name:?}")))?;
    routine.call(ints, scalars, arrays)
}

/// A function of BLAS that is found once and called often.
#[derive(Clone, Copy, Debug)]
pub struct Routine {
    /// The family of [`names`].
    pub family: &'static str,
    /// The element type of its arrays.
    pub dtype: DType,
}

impl Routine {
    /// The function of this name.
    pub fn named(name: &str) -> Option<Self> {
        FAMILIES.iter().find_map(|&(family, names)| {
            let i = names.iter().position(|n| *n == name && !name.is_empty())?;
            Some(Routine {
                family,
                dtype: DTYPES[i],
            })
        })
    }

    /// [`call`] of this function.
    ///
    /// # Errors
    /// As for [`call`].
    pub fn call(
        self,
        ints: &[i64],
        scalars: &[Complex<f64>],
        arrays: &[Option<&Array>],
    ) -> Result<Vec<Value>> {
        let args = Args {
            ints,
            scalars,
            arrays: arrays
                .iter()
                .map(|a| a.map(|a| Ok(a.astype(self.dtype)?.t())).transpose())
                .collect::<Result<_>>()?,
        };
        match self.dtype {
            DType::F32 => run::<f32>(self.family, &args),
            DType::F64 => run::<f64>(self.family, &args),
            DType::C64 => run::<Complex<f32>>(self.family, &args),
            _ => run::<Complex<f64>>(self.family, &args),
        }
    }

    /// [`Routine::plain_with`] with the default for `lower`.
    ///
    /// # Errors
    /// As for [`call`].
    pub fn plain(self, scalars: &[Complex<f64>], arrays: &[&Array]) -> Result<Option<Vec<Value>>> {
        self.plain_with(scalars, arrays, None)
    }

    /// The function of its scalars and its arrays, in the order of SciPy, with `lower` and the defaults
    /// for all other arguments. `None` if the arrays are not of its type, or not of sizes that go
    /// together, or if it is not of the common families that this knows.
    ///
    /// # Errors
    /// As for [`call`].
    pub fn plain_with(
        self,
        scalars: &[Complex<f64>],
        arrays: &[&Array],
        lower: Option<i64>,
    ) -> Result<Option<Vec<Value>>> {
        if arrays
            .iter()
            .any(|a| a.dtype() != self.dtype || a.is_empty())
        {
            return Ok(None);
        }
        let triangular = matches!(
            self.family,
            "symv"
                | "sbmv"
                | "hbmv"
                | "hemv"
                | "trsv"
                | "trmv"
                | "syr"
                | "her"
                | "symm"
                | "hemm"
                | "trsm"
                | "trmm"
                | "syrk"
                | "herk"
        );
        if lower.is_some() && !triangular {
            return Ok(None);
        }
        let lower = lower.unwrap_or(0);
        let zero = Complex::new(0.0, 0.0);
        let mut shapes = [&[][..]; 2];
        for (to, a) in shapes.iter_mut().zip(arrays) {
            *to = a.shape();
        }
        let whole = |n: usize| n as i64;
        let y = match (self.family, scalars, arrays, shapes) {
            ("nrm2" | "asum" | "iamax", [], [x], [&[n], _]) => {
                self.call(&[whole(n), 0, 1], &[], &[Some(x)])
            }
            ("scal", [_], [x], [&[n], _]) => self.call(&[whole(n), 0, 1], scalars, &[Some(x)]),
            ("dot" | "dotc" | "copy" | "swap", [], [x, y], [&[n], &[m]]) if n == m => {
                self.call(&[whole(n), 0, 1, 0, 1], &[], &[Some(x), Some(y)])
            }
            ("axpy", [], [x, y], [&[n], &[m]]) if n == m => {
                let one = Complex::new(1.0, 0.0);
                self.call(&[whole(n), 0, 1, 0, 1], &[one], &[Some(x), Some(y)])
            }
            ("ger" | "gerc", [_], [x, y], [&[m], &[n]]) => {
                let ints = [whole(m), whole(n), 1, 1];
                self.call(&ints, scalars, &[Some(x), Some(y), None])
            }
            ("gemv", [a0], [a, x], [&[m, n], &[k]]) if n == k => {
                let ints = [0, whole(m), whole(n), 0, 1, 0, 1];
                self.call(&ints, &[*a0, zero], &[Some(a), Some(x), None])
            }
            ("symv" | "hemv", [a0], [a, x], [&[m, n], &[k]]) if n == k && m == n => {
                let ints = [lower, whole(n), 0, 1, 0, 1];
                self.call(&ints, &[*a0, zero], &[Some(a), Some(x), None])
            }
            ("gemm", [a0], [a, b], [&[m, k], &[l, n]]) if k == l => {
                let ints = [0, 0, whole(m), whole(n), whole(k)];
                self.call(&ints, &[*a0, zero], &[Some(a), Some(b), None])
            }
            ("symm" | "hemm", [a0], [a, b], [&[m, k], &[l, n]]) if m == k && k == l => {
                let ints = [0, lower, whole(m), whole(n)];
                self.call(&ints, &[*a0, zero], &[Some(a), Some(b), None])
            }
            ("trsm" | "trmm", [_], [a, b], [&[m, k], &[l, n]]) if m == k && k == l => {
                let ints = [0, lower, 0, 0, whole(m), whole(n), whole(m), whole(m)];
                self.call(&ints, scalars, &[Some(a), Some(b)])
            }
            ("trsv" | "trmv", [], [a, x], [&[m, n], &[k]]) if m == n && n == k => {
                self.call(&[lower, 0, 0, whole(n), 0, 1], &[], &[Some(a), Some(x)])
            }
            ("syrk" | "herk", [a0], [a], [&[n, k], _]) => {
                let ints = [0, lower, whole(n), whole(k)];
                self.call(&ints, &[*a0, zero], &[Some(a), None])
            }
            ("gbmv", [m, n, kl, ku, a0], [a, x], [&[rows, cols], &[k]])
                if [n.re, x.len() as f64] == [k as f64, cols as f64]
                    && [m, kl, ku]
                        .iter()
                        .all(|x| x.re >= 0.0 && x.re.fract() == 0.0)
                    && kl.re + ku.re + 1.0 <= m.re.min(rows as f64) =>
            {
                let ints = [m.re, n.re, kl.re, ku.re].map(|x| x as i64);
                let ints = [0, ints[0], ints[1], ints[2], ints[3], 0, 1, 0, 1];
                self.call(&ints, &[*a0, zero], &[Some(a), Some(x), None])
            }
            ("sbmv" | "hbmv", [k, a0], [a, x], [&[rows, cols], &[n]])
                if n == cols && k.re.fract() == 0.0 && (0.0..rows as f64).contains(&k.re) =>
            {
                let ints = [lower, whole(n), k.re as i64, 0, 1, 0, 1];
                self.call(&ints, &[*a0, zero], &[Some(a), Some(x), None])
            }
            ("rotg", [_, _], [], _) => self.call(&[], scalars, &[]),
            ("rot", [_, _], [x, y], [&[n], &[m]]) if n == m => {
                self.call(&[whole(n), 0, 1, 0, 1], scalars, &[Some(x), Some(y)])
            }
            ("syr" | "her", [_], [x], [&[n], _]) => {
                self.call(&[lower, whole(n), 0, 1], scalars, &[Some(x), None])
            }
            _ => return Ok(None),
        };
        y.map(Some)
    }
}

/// The arguments of [`call`]. The arrays are of the type of the function, with their axes in reverse: their elements in
/// C order are those of the argument in Fortran order.
struct Args<'a> {
    ints: &'a [i64],
    scalars: &'a [Complex<f64>],
    arrays: Vec<Option<Array>>,
}

fn wrong_count() -> Error {
    Error::Value("wrong number of arguments".into())
}

impl Args<'_> {
    fn ints<const N: usize>(&self) -> Result<[i64; N]> {
        self.ints.try_into().map_err(|_| wrong_count())
    }

    fn scalars<T: Element, const N: usize>(&self) -> Result<[T; N]> {
        let scalars: [Complex<f64>; N] = self.scalars.try_into().map_err(|_| wrong_count())?;
        Ok(scalars.map(|x| T::round(x.re, x.im)))
    }

    /// The elements of array `i`, in Fortran order.
    fn input<T: Element>(&self, i: usize) -> Result<Cow<'_, [T]>> {
        let a = self.arrays.get(i).and_then(Option::as_ref);
        let a = a.ok_or_else(wrong_count)?;
        Ok(match a.as_slice::<T>() {
            Some(x) => Cow::Borrowed(x),
            None => Cow::Owned(a.to_vec::<T>().expect("cast to this dtype")),
        })
    }

    /// The `n` elements that a function goes through, `inc` apart from `offset` on. If `inc` is negative, the first of
    /// them is the last in memory.
    fn vector<T: Element>(&self, i: usize, at: Steps) -> Result<Cow<'_, [T]>> {
        let x = self.input::<T>(i)?;
        if at.inc == 1 {
            return Ok(match x {
                Cow::Borrowed(x) => Cow::Borrowed(&x[at.offset..][..at.n]),
                Cow::Owned(x) => Cow::Owned(x[at.offset..][..at.n].to_vec()),
            });
        }
        Ok((0..at.n).map(|j| x[at.index(j)]).collect())
    }

    /// Changes a copy of array `i`, or zeros in the given shape if there is none, and gives it as a result.
    fn output<T: Element>(
        &self,
        i: usize,
        shape: &[usize],
        f: impl FnOnce(&mut [T]),
    ) -> Result<Value> {
        let mut out = match self.arrays.get(i).ok_or_else(wrong_count)? {
            Some(a) => a.try_copy(Order::C)?,
            None => {
                let mut reversed = shape.to_vec();
                reversed.reverse();
                Array::zeros(T::DTYPE, &reversed, Order::C)
                    .map_err(|_| Error::Memory(format!("no memory for an array of {shape:?}")))?
            }
        };
        f(out.as_mut_slice().expect("new and in C order"));
        Ok(Value::Array(out.t()))
    }

    /// Array `i` if all of its elements are the vector, one after the other.
    fn whole<T: Element>(&self, i: usize, at: Steps) -> Option<&Array> {
        let a = self.arrays.get(i)?.as_ref()?;
        (at.inc == 1 && at.n == a.len() && a.as_slice::<T>().is_some()).then_some(a)
    }

    /// [`Args::change`] by a function of the old elements that writes the new ones.
    fn replace<T: Element>(
        &self,
        i: usize,
        at: Steps,
        f: impl Fn(&[T], &mut [T]),
    ) -> Result<Value> {
        let Some(a) = self.whole::<T>(i, at) else {
            return self.change(i, at, |y| {
                let old = y.to_vec();
                f(&old, y)
            });
        };
        let mut out = Array::empty(T::DTYPE, a.shape(), Order::C)?;
        let new = out.as_mut_slice().expect("new and in C order");
        f(a.as_slice().expect("looked at in `whole`"), new);
        Ok(Value::Array(out.t()))
    }

    /// Changes elements of array `i` as [`Args::vector`] gives them. Of no array, it is as long as they need.
    fn change<T: Element>(&self, i: usize, at: Steps, f: impl FnOnce(&mut [T])) -> Result<Value> {
        let len = (at.n.max(1) - 1)
            .checked_mul(at.inc.unsigned_abs() as usize)
            .and_then(|n| n.checked_add(at.offset)?.checked_add(1))
            .ok_or(Error::Overflow)?;
        self.output(i, &[len], |y| {
            if at.inc == 1 {
                return f(&mut y[at.offset..][..at.n]);
            }
            let mut part: Vec<T> = (0..at.n).map(|j| y[at.index(j)]).collect();
            f(&mut part);
            (0..at.n).for_each(|j| y[at.index(j)] = part[j]);
        })
    }
}

/// Which elements of an array are a vector.
#[derive(Clone, Copy)]
struct Steps {
    n: usize,
    offset: usize,
    inc: i64,
}

impl Steps {
    fn new(n: i64, offset: i64, inc: i64) -> Self {
        Steps {
            n: size(n),
            offset: size(offset),
            inc,
        }
    }

    fn index(self, j: usize) -> usize {
        let step = self.inc.unsigned_abs() as usize;
        self.offset + step * if self.inc < 0 { self.n - 1 - j } else { j }
    }
}

fn size(n: i64) -> usize {
    usize::try_from(n).unwrap_or(0)
}

/// Any other number than 0 and 2 is the transpose.
fn trans(op: i64) -> Trans {
    match op {
        0 => Trans::No,
        2 => Trans::Adjoint,
        _ => Trans::Transpose,
    }
}

fn number<T: Element>(x: T) -> Value {
    match T::DTYPE.is_complex() {
        true => Value::Complex(Complex::new(x.re().into(), x.im().into())),
        false => Value::Real(x.re().into()),
    }
}

/// The real part, all that there is of the arguments that are real in every type.
fn real<T: Element>(x: T) -> T::Real {
    x.re()
}

fn run<T: Element>(family: &str, args: &Args<'_>) -> Result<Vec<Value>> {
    let two = |[n, offx, incx, offy, incy]: [i64; 5]| {
        (Steps::new(n, offx, incx), Steps::new(n, offy, incy))
    };
    Ok(match family {
        "rotg" => {
            let [a, b] = args.scalars::<T, 2>()?;
            let (c, s, _) = rotg(a, b);
            vec![number(T::new(c, T::Real::ZERO)), number(s)]
        }
        "rotmg" => {
            let [d1, d2, x1, y1] = args.scalars::<T, 4>()?.map(real);
            let param = rotmg(d1, d2, x1, y1).to_vec();
            vec![Value::Array(Array::from_vec(param, &[5])?)]
        }
        "rot" | "rotm" | "swap" => {
            let (at_x, at_y) = two(args.ints()?);
            if family == "swap"
                && let (Some(x), Some(y)) = (args.whole::<T>(0, at_x), args.whole::<T>(1, at_y))
                && x.shape() == y.shape()
            {
                let copy = |a: &Array| Ok(Value::Array(a.try_copy(Order::C)?.t()));
                return Ok(vec![copy(y)?, copy(x)?]);
            }
            // The two arrays change together: `y` as an array of its own, `x` in the end.
            let mut x = args.vector::<T>(0, at_x)?.into_owned();
            let y = if family == "rot" {
                let [c, s] = args.scalars::<T, 2>()?.map(real);
                args.change(1, at_y, |y| rot(&mut x, y, c, s))?
            } else if family == "swap" {
                args.change(1, at_y, |y| x.swap_with_slice(y))?
            } else {
                let param = args.input::<T>(2)?;
                let param: [T; 5] = (*param).try_into().map_err(|_| wrong_count())?;
                args.change(1, at_y, |y| rotm(&mut x, y, param.map(real)))?
            };
            vec![args.change(0, at_x, |out| out.copy_from_slice(&x))?, y]
        }
        "scal" | "scal_real" => {
            let [n, offx, incx] = args.ints()?;
            let [a] = args.scalars::<T, 1>()?;
            // As in the reference BLAS, nothing happens if the increment is negative.
            let at = Steps::new(if incx < 0 { 0 } else { n }, offx, incx);
            vec![args.replace(0, at, |x, out| match family {
                "scal" => level1::map(x, x, out, move |x, _| a * x),
                _ => level1::map(x, x, out, move |x, _| {
                    T::new(a.re() * x.re(), a.re() * x.im())
                }),
            })?]
        }
        "copy" | "axpy" => {
            let (at_x, at_y) = two(args.ints()?);
            let x = args.vector::<T>(0, at_x)?;
            if family == "copy" {
                return Ok(vec![args.change(1, at_y, |y| y.copy_from_slice(&x))?]);
            }
            let [a] = args.scalars::<T, 1>()?;
            vec![args.replace(1, at_y, |y, out| match a == T::ZERO {
                true => out.copy_from_slice(y),
                false => level1::map(&x, y, out, move |x, y| y + a * x),
            })?]
        }
        "dot" | "dotc" => {
            let (at_x, at_y) = two(args.ints()?);
            let (x, y) = (args.vector::<T>(0, at_x)?, args.vector::<T>(1, at_y)?);
            vec![number(if family == "dot" {
                dot(&x, &y)
            } else {
                dotc(&x, &y)
            })]
        }
        "nrm2" | "asum" | "iamax" => {
            let [n, offx, incx] = args.ints()?;
            let at = Steps::new(if incx < 0 { 0 } else { n }, offx, incx);
            let x = args.vector::<T>(0, at)?;
            vec![match family {
                "nrm2" => Value::Real(nrm2(&x).into()),
                "asum" => Value::Real(asum(&x).into()),
                _ => Value::Index(iamax(&x).map_or(-1, |i| i as i64)),
            }]
        }
        "gemv" => {
            let [op, m, n, offx, incx, offy, incy] = args.ints()?;
            let [alpha, beta] = args.scalars::<T, 2>()?;
            let (rows, cols) = if op == 0 { (m, n) } else { (n, m) };
            let (a, x) = (
                args.input::<T>(0)?,
                args.vector::<T>(1, Steps::new(cols, offx, incx))?,
            );
            vec![args.change(2, Steps::new(rows, offy, incy), |y| {
                gemv(trans(op), [size(m), size(n)], alpha, &a, &x, beta, y);
            })?]
        }
        "gbmv" => {
            let [op, m, n, kl, ku, offx, incx, offy, incy] = args.ints()?;
            let [alpha, beta] = args.scalars::<T, 2>()?;
            let (rows, cols) = if op == 0 { (m, n) } else { (n, m) };
            let (a, x) = (
                args.input::<T>(0)?,
                args.vector::<T>(1, Steps::new(cols, offx, incx))?,
            );
            let height = a
                .len()
                .checked_div(size(n))
                .unwrap_or(size(kl) + size(ku) + 1);
            vec![args.change(2, Steps::new(rows, offy, incy), |y| {
                let (shape, band) = ([size(m), size(n)], [size(kl), size(ku)]);
                gbmv(trans(op), shape, band, alpha, (&a, height), &x, beta, y);
            })?]
        }
        "symv" | "hemv" | "sbmv" | "hbmv" | "spmv" | "hpmv" => {
            let a = args.input::<T>(0)?;
            let (shape, rest) = triangle(family, args.ints, 1, &a)?;
            let [offx, incx, offy, incy] = rest.try_into().map_err(|_| wrong_count())?;
            let [alpha, beta] = args.scalars::<T, 2>()?;
            let n = shape.n as i64;
            let x = args.vector::<T>(1, Steps::new(n, offx, incx))?;
            vec![
                args.change(2, Steps::new(n, offy, incy), |y| match &family[..1] {
                    "s" => symv(alpha, &a, shape, &x, beta, y),
                    _ => hemv(alpha, &a, shape, &x, beta, y),
                })?,
            ]
        }
        "trmv" | "tbmv" | "tpmv" | "trsv" | "tbsv" | "tpsv" => {
            let a = args.input::<T>(0)?;
            let (shape, rest) = triangle(family, args.ints, 3, &a)?;
            let [offx, incx] = rest.try_into().map_err(|_| wrong_count())?;
            let (op, unit) = (trans(args.ints[1]), args.ints[2] != 0);
            vec![args.change(
                1,
                Steps::new(shape.n as i64, offx, incx),
                |x| match &family[2..] {
                    "mv" => trmv(&a, shape, op, unit, x),
                    _ => trsv(&a, shape, op, unit, x),
                },
            )?]
        }
        "ger" | "gerc" => {
            let [m, n, incx, incy] = args.ints()?;
            let [alpha] = args.scalars::<T, 1>()?;
            let x = args.vector::<T>(0, Steps::new(m, 0, incx))?;
            let y = args.vector::<T>(1, Steps::new(n, 0, incy))?;
            vec![args.output(2, &[size(m), size(n)], |a| match family {
                "ger" => ger(alpha, &x, &y, a),
                _ => gerc(alpha, &x, &y, a),
            })?]
        }
        "syr" | "her" | "spr" | "hpr" => {
            let (shape, rest) = triangle::<T>(family, args.ints, 1, &[])?;
            let [offx, incx] = rest.try_into().map_err(|_| wrong_count())?;
            let [alpha] = args.scalars::<T, 1>()?;
            let x = args.vector::<T>(0, Steps::new(shape.n as i64, offx, incx))?;
            vec![args.output(1, &[shape.n, shape.n], |a| match &family[..1] {
                "s" => syr(alpha, &x, a, shape),
                _ => her(alpha.re(), &x, a, shape),
            })?]
        }
        "syr2" | "her2" | "spr2" | "hpr2" => {
            let (shape, rest) = triangle::<T>(family, args.ints, 1, &[])?;
            let [offx, incx, offy, incy] = rest.try_into().map_err(|_| wrong_count())?;
            let [alpha] = args.scalars::<T, 1>()?;
            let n = shape.n as i64;
            let x = args.vector::<T>(0, Steps::new(n, offx, incx))?;
            let y = args.vector::<T>(1, Steps::new(n, offy, incy))?;
            vec![args.output(2, &[shape.n, shape.n], |a| match &family[..1] {
                "s" => syr2(alpha, &x, &y, a, shape),
                _ => her2(alpha, &x, &y, a, shape),
            })?]
        }
        "gemm" => {
            let [op_a, op_b, m, n, k] = args.ints()?;
            let [alpha, beta] = args.scalars::<T, 2>()?;
            let (a, b) = (args.input::<T>(0)?, args.input::<T>(1)?);
            let (m, n, k) = (size(m), size(n), size(k));
            let matrix = |x, op, rows, cols| match op {
                0 => Matrix::new(x, rows, cols),
                _ => Matrix::new(x, cols, rows),
            };
            let (a, b) = (matrix(&a, op_a, m, k), matrix(&b, op_b, k, n));
            vec![args.output(2, &[m, n], |c| {
                gemm(alpha, a, trans(op_a), b, trans(op_b), beta, c);
            })?]
        }
        "symm" | "hemm" => {
            let [right, lower, m, n] = args.ints()?;
            let [alpha, beta] = args.scalars::<T, 2>()?;
            let (a, b) = (args.input::<T>(0)?, args.input::<T>(1)?);
            let (m, n, right, lower) = (size(m), size(n), right != 0, lower != 0);
            let order = if right { n } else { m };
            let (a, b) = (
                (Matrix::new(&a, order, order), lower),
                Matrix::new(&b, m, n),
            );
            vec![args.output(2, &[m, n], |c| match family {
                "symm" => symm(alpha, a, right, b, beta, c),
                _ => hemm(alpha, a, right, b, beta, c),
            })?]
        }
        "syrk" | "herk" | "syr2k" | "her2k" => {
            let [op, lower, n, k] = args.ints()?;
            let [alpha, beta] = args.scalars::<T, 2>()?;
            let (n, k, transposed, lower) = (size(n), size(k), op != 0, lower != 0);
            let (rows, cols) = if transposed { (k, n) } else { (n, k) };
            let a = args.input::<T>(0)?;
            let a = Matrix::new(&a, rows, cols);
            if family.len() == 4 {
                return Ok(vec![args.output(1, &[n, n], |c| match family {
                    "syrk" => syrk(alpha, a, transposed, beta, c, lower),
                    _ => herk(alpha.re(), a, transposed, beta.re(), c, lower),
                })?]);
            }
            let b = args.input::<T>(1)?;
            let both = (a, Matrix::new(&b, rows, cols));
            vec![args.output(2, &[n, n], |c| match family {
                "syr2k" => syr2k(alpha, both, transposed, beta, c, lower),
                _ => her2k(alpha, both, transposed, beta.re(), c, lower),
            })?]
        }
        "trmm" | "trsm" => {
            let [right, lower, op, unit, m, n, rows, cols] = args.ints()?;
            let [alpha] = args.scalars::<T, 1>()?;
            let a = args.input::<T>(0)?;
            let a = Matrix::new(&a, size(rows), size(cols));
            let part = Triangular {
                lower: lower != 0,
                op: trans(op),
                unit: unit != 0,
            };
            vec![args.output(1, &[size(m), size(n)], |b| match family {
                "trmm" => trmm(alpha, a, part, right != 0, b, size(m)),
                _ => trsm(alpha, a, part, right != 0, b, size(m)),
            })?]
        }
        _ => unreachable!("every family has an arm"),
    })
}

/// The triangle that the integers of a function of its own describe, `lower` first and the order at `at`, and the
/// integers after it. The second letter of the family says how it is stored.
fn triangle<'i, T>(
    family: &str,
    ints: &'i [i64],
    at: usize,
    a: &[T],
) -> Result<(Triangle, &'i [i64])> {
    let n = size(*ints.get(at).ok_or_else(wrong_count)?);
    let (storage, used) = match family.as_bytes()[1] {
        b'b' => {
            let k = size(*ints.get(at + 1).ok_or_else(wrong_count)?);
            let rows = a.len().checked_div(n).unwrap_or(k + 1);
            (Storage::Band { k, rows }, 2)
        }
        b'p' => (Storage::Packed, 1),
        _ => (Storage::Full, 1),
    };
    let lower = ints[0] != 0;
    Ok((Triangle { n, lower, storage }, &ints[at + used..]))
}
