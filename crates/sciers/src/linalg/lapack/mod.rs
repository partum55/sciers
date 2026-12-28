//! The functions of LAPACK: `scipy.linalg.lapack`.
//!
//! [`call`] finds a function by its name and takes arrays:
//!
//! ```
//! use sciers::Array;
//! use sciers::linalg::lapack::{self, Value};
//!
//! let a = Array::from_vec(vec![0.0_f64, 2.0, 1.0, 1.0], &[2, 2])?;
//! let b = Array::from_vec(vec![2.0_f64, 3.0], &[2])?;
//! // The factors, the rows that were interchanged, the solution and `info`.
//! let [_, _, Value::Array(x), Value::Index(0)] = &lapack::call("dgesv", &[], &[], &[Some(&a), Some(&b)])?[..] else {
//!     panic!()
//! };
//! assert_eq!(x.to_vec::<f64>().unwrap(), [2.0, 1.0]);
//! # Ok::<(), sciers::Error>(())
//! ```
//!
//! Results are those of LAPACK 3.12.0 in the form that SciPy's functions give them: the same storage of factors, reflectors
//! and pivots, which are counted from 0 or from 1 as there, and failure in `info`. What LAPACK leaves open may differ:
//! signs and phases of eigenvectors and singular vectors, the basis of a subspace, and the order of the eigenvalues in a
//! Schur form.
//!
//! # How the parts fit together
//!
//! As in [`blas`](super::blas), a family is one generic function over [`Element`](super::blas::Element), `call` finds it by
//! name, and signatures, defaults and checks are Python, in `sciers/linalg/_lapack_families.py`.
//!
//! - `mat` has a matrix that owns its elements, and products, reflectors and rotations. Real quantities, such as norms and
//!   tolerances, are `f64` for every element type.
//! - `lu`, `chol`, `sym`, `qr`, `eigh`, `svd` and `schur` have the families, each with a function `run` that has one arm
//!   per family. An arm reads its arguments through `Args` and gives its results to `Out`, which has them in the order of
//!   SciPy's.
//! - Band, packed and rectangular full packed storage are unpacked first, except where the time would grow by more than a
//!   constant factor.
//! - Eigenvalues and singular values come from the drivers of [`linalg`](super), which compute with faer.

// `!(x > y)` is on purpose: it is true for NaNs too.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod chol;
mod eigh;
mod lu;
mod mat;
mod qr;
mod schur;
mod svd;
mod sym;

use std::collections::HashMap;
use std::sync::LazyLock;

use numers::{Array, Complex, DType, Error, Result};

use super::Trans;
use super::blas::Element;
pub use super::blas::Value;
use mat::{Mat, Num};
pub(in crate::linalg) use sym::ldl;

/// Families with functions for all four element types.
const BOTH: &str = "\
    gbcon gbsv gbtrf gbtrs gebal gecon geequ geequb gees geev gehrd gels gelsd gelss gelsy gemqrt geqp3 geqrf \
    geqrfp geqrt gerqf gesc2 gesdd gesv gesvd gesvx getc2 getrf getri getrs gges ggev gglse gtcon gtsv gtsvx \
    gttrf gttrs langb lange lantr larf larfg lartg laswp lauum pbsv pbtrf pbtrs pftrf pftri pftrs pocon posv \
    posvx potrf potri potrs ppcon ppsv pptrf pptri pptrs pstf2 pstrf pteqr ptsv ptsvx pttrf pttrs sycon syconv \
    syequb sysv sysvx sytf2 sytrf sytri sytrs tbtrs tfsm tfttp tfttr tgexc tgsen tpmqrt tpqrt tpttf tpttr trcon \
    trexc trsen trsyl trtri trtrs trttf trttp tzrzf";
/// Families for real numbers only.
const REAL: &str = "\
    gejsv lasd4 orcsd orghr orgqr orgrq ormqr ormrz sbev sbevd sbevx sfrk stebz stein stemr sterf stev stevd \
    syev syevd syevr syevx sygst sygv sygvd sygvx sytrd tgsyl";
/// Families for complex numbers only.
const COMPLEX: &str = "\
    hbevd hbevx hecon heequb heev heevd heevr heevx hegst hegv hegvd hegvx hesv hesvx hetrd hetrf hetri hetrs \
    hfrk rot uncsd unghr ungqr ungrq unmqr unmrz";

fn families() -> impl Iterator<Item = (&'static str, &'static str)> {
    [(BOTH, "sdcz"), (REAL, "sd"), (COMPLEX, "cz")]
        .into_iter()
        .flat_map(|(names, letters)| names.split_whitespace().map(move |name| (name, letters)))
}

/// The name of every function, its family, and its element type as the letter that LAPACK has for it: `s`, `d`, `c` or
/// `z`.
pub fn names() -> impl Iterator<Item = (String, &'static str, char)> {
    families().flat_map(|(family, letters)| {
        letters
            .chars()
            .map(move |letter| (format!("{letter}{family}"), family, letter))
    })
}

/// The function `name` of LAPACK on arrays.
///
/// `ints`, `scalars` and `arrays` are the arguments of SciPy's function, each in the order of its signature. Sizes that the
/// arrays tell, those of work arrays, and flags to overwrite are left out. A letter is its ASCII code in lower case. An
/// array that is only an output may be `None`. Results are SciPy's, in their order, without work arrays; arrays of integers
/// are `int64`.
///
/// For `gees` and `gges`, which take a function in LAPACK, `trsen` and `tgsen` sort afterwards.
///
/// # Errors
/// If there is no such function, if there are too many or too few arguments, if an array cannot be cast, or if the sizes of
/// arrays do not fit each other.
pub fn call(
    name: &str,
    ints: &[i64],
    scalars: &[Complex<f64>],
    arrays: &[Option<&Array>],
) -> Result<Vec<Value>> {
    let routine = Routine::named(name)
        .ok_or_else(|| Error::Value(format!("LAPACK has no function {name:?}")))?;
    routine.call(ints, scalars, arrays)
}

/// What [`Routine::plain_with`] knows: the family, the kinds of its arguments, `ints` for the defaults of SciPy, and where
/// among them `lower` is, if it can be given.
///
/// The arrays are `m`, any matrix, `s`, a square one of `n` rows, `p`, `n` pivots, and `b`, `n` rows of right-hand sides.
/// A number is `x`.
type Plain = (&'static str, &'static str, &'static [i64], Option<usize>);
const PLAIN: [Plain; 13] = [
    ("getrf", "m", &[], None),
    ("getrs", "spb", &[0], None),
    ("getri", "sp", &[], None),
    ("gesv", "sb", &[], None),
    ("lartg", "xx", &[], None),
    ("potrf", "s", &[0, 1], Some(0)),
    ("potri", "s", &[0], Some(0)),
    ("potrs", "sb", &[0], Some(0)),
    ("posv", "sb", &[0], Some(0)),
    ("trtri", "s", &[0, 0], Some(0)),
    ("trtrs", "sb", &[0, 0, 0], Some(0)),
    ("sytrf", "s", &[0], Some(0)),
    ("syev", "s", &[1, 0], Some(1)),
];

/// A function of LAPACK that is found once and called often.
#[derive(Clone, Copy, Debug)]
pub struct Routine {
    family: &'static str,
    dtype: DType,
    plain: Option<Plain>,
}

impl Routine {
    /// The function of this name.
    pub fn named(name: &str) -> Option<Self> {
        static ALL: LazyLock<HashMap<String, Routine>> = LazyLock::new(|| {
            let routine = |(name, family, letter)| {
                let dtype = match letter {
                    's' => DType::F32,
                    'd' => DType::F64,
                    'c' => DType::C64,
                    _ => DType::C128,
                };
                let plain = PLAIN.iter().find(|p| p.0 == family).copied();
                (
                    name,
                    Routine {
                        family,
                        dtype,
                        plain,
                    },
                )
            };
            names().map(routine).collect()
        });
        ALL.get(name).copied()
    }

    /// Whether [`plain`](Self::plain) ever gives a result.
    pub fn is_plain(&self) -> bool {
        self.plain.is_some()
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
            arrays,
        };
        match self.dtype {
            DType::F32 => run::<f32>(self.family, &args),
            DType::F64 => run::<f64>(self.family, &args),
            DType::C64 => run::<Complex<f32>>(self.family, &args),
            _ => run::<Complex<f64>>(self.family, &args),
        }
    }

    /// [`Routine::plain_with`] with no numbers and the default for `lower`.
    ///
    /// # Errors
    /// As for [`call`].
    pub fn plain(self, arrays: &[&Array]) -> Result<Option<Vec<Value>>> {
        self.plain_with(&[], arrays, None)
    }

    /// The function of its numbers and arrays with `lower` and the defaults of SciPy for all other arguments. `None` if
    /// arrays are empty, not of its type or not of sizes that go together, or if this does not know the family.
    ///
    /// # Errors
    /// As for [`call`].
    pub fn plain_with(
        self,
        scalars: &[Complex<f64>],
        arrays: &[&Array],
        lower: Option<i64>,
    ) -> Result<Option<Vec<Value>>> {
        let Some((_, kinds, ints, place)) = self.plain else {
            return Ok(None);
        };
        let (numbers, kinds) = kinds.split_at(kinds.bytes().take_while(|&k| k == b'x').count());
        if numbers.len() != scalars.len() || kinds.len() != arrays.len() {
            return Ok(None);
        }
        let mut all = [0; 3];
        all[..ints.len()].copy_from_slice(ints);
        match (lower, place) {
            (Some(x), Some(i)) => all[i] = x,
            (Some(_), None) => return Ok(None),
            _ => {}
        }
        let n = arrays.first().and_then(|a| a.shape().first().copied());
        let fits = kinds.bytes().zip(arrays).all(|(kind, a)| {
            let whole = matches!(a.dtype(), DType::I32 | DType::I64);
            let typed = if kind == b'p' {
                whole
            } else {
                a.dtype() == self.dtype
            };
            typed
                && !a.is_empty()
                && match (kind, a.shape()) {
                    (b'm', [_, _]) => true,
                    (b's', &[m, k]) => m == k,
                    (b'p', &[m]) | (b'b', &[m] | &[m, _]) => Some(m) == n,
                    _ => false,
                }
        });
        if !fits {
            return Ok(None);
        }
        let arrays: Vec<_> = arrays.iter().copied().map(Some).collect();
        self.call(&all[..ints.len()], scalars, &arrays).map(Some)
    }
}

fn run<T: Element>(family: &'static str, args: &Args<'_>) -> Result<Vec<Value>> {
    for part in [
        lu::run::<T>,
        chol::run::<T>,
        sym::run::<T>,
        qr::run::<T>,
        eigh::run::<T>,
        svd::run::<T>,
        schur::run::<T>,
    ] {
        if let Some(out) = part(family, args)? {
            return Ok(out.0);
        }
    }
    Err(Error::NotImplemented(family))
}

/// The arguments of [`call`].
struct Args<'a> {
    ints: &'a [i64],
    scalars: &'a [Complex<f64>],
    arrays: &'a [Option<&'a Array>],
}

fn wrong_count() -> Error {
    Error::Value("wrong number of arguments".into())
}

/// An error unless `fits`.
fn fit(fits: bool) -> Result<()> {
    match fits {
        true => Ok(()),
        false => Err(Error::Value("the sizes of the arrays do not fit".into())),
    }
}

fn size(n: i64) -> usize {
    usize::try_from(n).unwrap_or(0)
}

impl Args<'_> {
    fn int(&self, i: usize) -> Result<i64> {
        self.ints.get(i).copied().ok_or_else(wrong_count)
    }

    fn flag(&self, i: usize) -> Result<bool> {
        Ok(self.int(i)? != 0)
    }

    /// Whether the letter `i` is `letter`.
    fn is(&self, i: usize, letter: u8) -> Result<bool> {
        Ok(self.int(i)? == i64::from(letter))
    }

    /// 0, 1 or 2, or the letter `n`, `t` or `c`.
    fn op(&self, i: usize) -> Result<Trans> {
        Ok(match self.int(i)? {
            0 | 110 => Trans::No,
            2 | 99 => Trans::Adjoint,
            _ => Trans::Transpose,
        })
    }

    fn scalar<T: Element>(&self, i: usize) -> Result<T> {
        let x = self.scalars.get(i).ok_or_else(wrong_count)?;
        Ok(T::round(x.re, x.im))
    }

    /// A real number, in the precision of `T`.
    fn real<T: Element>(&self, i: usize) -> Result<f64> {
        Ok(self.scalar::<T>(i)?.r())
    }

    fn given(&self, i: usize) -> bool {
        self.arrays.get(i).is_some_and(Option::is_some)
    }

    fn array(&self, i: usize) -> Result<&Array> {
        self.arrays
            .get(i)
            .copied()
            .flatten()
            .ok_or_else(wrong_count)
    }

    /// The elements of array `i`, in Fortran order.
    fn elements<T: numers::dtype::Item>(&self, i: usize) -> Result<Vec<T>> {
        let a = self.array(i)?.astype(T::DTYPE)?.t();
        Ok(a.to_vec::<T>().expect("cast to this dtype"))
    }

    fn mat<T: Element>(&self, i: usize) -> Result<Mat<T>> {
        let a = self.array(i)?;
        let (m, n) = match *a.shape() {
            [m, n] => (m, n),
            _ if a.ndim() < 2 => (a.len(), 1),
            ref shape => {
                let m = shape.iter().copied().find(|&d| d != 1).unwrap_or(1);
                (m, a.len().checked_div(m).unwrap_or(0))
            }
        };
        let data = self.elements(i)?;
        Ok(Mat { data, m, n })
    }

    /// A square matrix.
    fn square<T: Element>(&self, i: usize) -> Result<Mat<T>> {
        let a = self.mat(i)?;
        fit(a.m == a.n)?;
        Ok(a)
    }

    /// Array `i`, which has to have this shape.
    fn shaped<T: Element>(&self, i: usize, m: usize, n: usize) -> Result<Mat<T>> {
        let a = self.mat(i)?;
        fit((a.m, a.n) == (m, n))?;
        Ok(a)
    }

    /// The elements of a vector of at least `n`.
    fn vec<T: Element>(&self, i: usize, n: usize) -> Result<Vec<T>> {
        let v = self.elements::<T>(i)?;
        fit(v.len() >= n)?;
        Ok(v)
    }

    /// The elements of a vector of at least `n`, real numbers in the precision of `T`.
    fn reals<T: Element>(&self, i: usize, n: usize) -> Result<Vec<f64>> {
        Ok(self
            .vec::<T::Real>(i, n)?
            .into_iter()
            .map(|x| x.into())
            .collect())
    }

    fn list(&self, i: usize, n: usize) -> Result<Vec<i64>> {
        let v = self.elements::<i64>(i)?;
        fit(v.len() >= n)?;
        Ok(v)
    }
}

/// The results of [`call`].
#[derive(Default)]
struct Out(Vec<Value>);

impl Out {
    fn push(mut self, data: Array) -> Self {
        self.0.push(Value::Array(data));
        self
    }

    fn mat<T: Element>(self, a: Mat<T>) -> Result<Self> {
        let array = Array::from_vec(a.data, &[a.n, a.m])?.t();
        Ok(self.push(array))
    }

    /// A matrix in the shape of the argument `i`, if that has the same elements.
    fn like<T: Element>(self, args: &Args<'_>, i: usize, a: Mat<T>) -> Result<Self> {
        let array = args.array(i)?;
        if array.ndim() == 2 || array.len() != a.data.len() {
            return self.mat(a);
        }
        let mut shape = array.shape().to_vec();
        shape.reverse();
        Ok(self.push(Array::from_vec(a.data, &shape)?.t()))
    }

    fn vec<T: Element>(self, v: Vec<T>) -> Result<Self> {
        let n = v.len();
        Ok(self.push(Array::from_vec(v, &[n])?))
    }

    /// Real numbers in the precision of `T`.
    fn reals<T: Element>(self, v: Vec<f64>) -> Result<Self> {
        let n = v.len();
        let dtype = if T::single() { DType::F32 } else { DType::F64 };
        Ok(self.push(Array::from_vec(v, &[n])?.astype(dtype)?))
    }

    /// Integers, of which `shift` is taken away: 1 where the result counts from 0.
    fn list(self, v: &[i64], shift: i64) -> Result<Self> {
        let v: Vec<i64> = v.iter().map(|&x| x - shift).collect();
        let n = v.len();
        Ok(self.push(Array::from_vec(v, &[n])?))
    }

    fn int(mut self, x: i64) -> Self {
        self.0.push(Value::Index(x));
        self
    }

    /// A real number, rounded to the precision of `T`.
    fn real<T: Element>(mut self, x: f64) -> Self {
        self.0.push(Value::Real(T::of(x).r()));
        self
    }

    fn num<T: Element>(mut self, x: T) -> Self {
        self.0.push(match T::complex() {
            true => Value::Complex(Complex::new(x.r(), x.i())),
            false => Value::Real(x.r()),
        });
        self
    }

    fn ok(self) -> Result<Self> {
        Ok(self)
    }

    fn done(self) -> Result<Option<Self>> {
        Ok(Some(self))
    }
}
