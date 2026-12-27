//! Iterative solvers, linear operators and functions of them.
//!
//! Everything works on a [`LinearOperator`], which a dense [`Array`], a [`Compressed`] matrix
//! and a [`Transposed`] one are, and which anything else that can multiply a vector can be.
//!
//! ```
//! use sciers::{Array, sparse::linalg};
//!
//! let a = Array::from_vec(vec![4.0_f64, 1.0, 1.0, 3.0], &[2, 2])?;
//! let b = Array::from_vec(vec![1.0_f64, 2.0], &[2])?;
//! let found = linalg::cg(&a, &b, linalg::IterOptions::default())?;
//! assert_eq!(found.info, 0);
//! # Ok::<(), sciers::Error>(())
//! ```
//!
//! The solvers follow those of `scipy.sparse.linalg`, step by step.

mod expm;
mod funm;
mod gmres;
mod krylov;
mod lsq;

pub use expm::*;
pub use funm::*;
pub use gmres::*;
pub use krylov::*;
pub use lsq::*;

use numers::dtype::Item;
use numers::{Array, Complex, DType, Error, Result, promote_types};

use crate::field::{Field, lend, load, store, work_dtype};
use crate::sparse::Compressed;

/// A matrix that is known by what it does to vectors.
pub trait LinearOperator {
    /// Rows and columns.
    fn shape(&self) -> (usize, usize);

    /// The element type of its values.
    fn dtype(&self) -> DType;

    /// `A x` for a vector `x`, or for every column of a matrix `x`.
    fn matmul(&self, x: &Array) -> Result<Array>;

    /// `A^H x`, the product with the conjugate transpose.
    fn adjoint_matmul(&self, _x: &Array) -> Result<Array> {
        Err(Error::NotImplemented("the adjoint of this operator"))
    }

    /// The exact 1-norm of `A - mu I`, if the elements are at hand.
    fn norm1_shifted(&self, _mu: Complex<f64>) -> Result<Option<f64>> {
        Ok(None)
    }

    /// The sum of the diagonal, if the elements are at hand.
    fn trace(&self) -> Result<Option<Complex<f64>>> {
        Ok(None)
    }
}

/// The complex conjugate, which leaves real arrays as they are.
fn conjugate(x: &Array) -> Result<Array> {
    match x.dtype().is_complex() {
        true => numers::complex::conj(x, None),
        false => Ok(x.clone()),
    }
}

/// A dense matrix.
impl LinearOperator for Array {
    fn shape(&self) -> (usize, usize) {
        match *Array::shape(self) {
            [m, n] => (m, n),
            _ => (0, 0),
        }
    }

    fn dtype(&self) -> DType {
        Array::dtype(self)
    }

    fn matmul(&self, x: &Array) -> Result<Array> {
        numers::linalg::matmul(self, x)
    }

    fn adjoint_matmul(&self, x: &Array) -> Result<Array> {
        conjugate(&numers::linalg::matmul(&self.t(), &conjugate(x)?)?)
    }

    fn norm1_shifted(&self, mu: Complex<f64>) -> Result<Option<f64>> {
        let (m, n) = LinearOperator::shape(self);
        let a = lend::<faer::c64>(self, &[m, n])?;
        let mu = faer::c64::new(mu.re, mu.im);
        let column = |j: usize| {
            (0..m)
                .map(|i| (a[i * n + j] - if i == j { mu } else { faer::c64::ZERO }).norm())
                .sum::<f64>()
        };
        Ok(Some((0..n).map(column).fold(0.0, max)))
    }

    fn trace(&self) -> Result<Option<Complex<f64>>> {
        let (m, n) = LinearOperator::shape(self);
        let a = lend::<faer::c64>(self, &[m, n])?;
        let sum: faer::c64 = (0..m.min(n)).map(|i| a[i * n + i]).sum();
        Ok(Some(Complex {
            re: sum.re,
            im: sum.im,
        }))
    }
}

/// The 1-norm of `A - mu I` for the matrix with these arrays, or for its transpose.
fn compressed_norm1(a: &Compressed, mu: Complex<f64>, transposed: bool) -> Result<f64> {
    let a = a.unblocked()?.sum_duplicates()?;
    let (rows, cols) = a.shape();
    let indices = |x: &Array| -> Result<Vec<i64>> {
        Ok(x.astype(DType::I64)?
            .to_vec::<i64>()
            .expect("cast to int64"))
    };
    let (p, j) = (indices(a.indptr())?, indices(a.indices())?);
    let x = lend::<faer::c64>(a.data(), &[j.len()])?;
    let mu = faer::c64::new(mu.re, mu.im);
    let mut sums = vec![0.0; if transposed { rows } else { cols }];
    let mut diagonal = vec![false; rows.min(cols)];
    for i in 0..rows {
        for k in p[i] as usize..p[i + 1] as usize {
            let c = j[k] as usize;
            let mut v = x[k];
            if c == i {
                v -= mu;
                diagonal[i] = true;
            }
            sums[if transposed { i } else { c }] += v.norm();
        }
    }
    for (i, stored) in diagonal.into_iter().enumerate() {
        if !stored {
            sums[i] += mu.norm();
        }
    }
    Ok(sums.into_iter().fold(0.0, max))
}

fn compressed_trace(a: &Compressed) -> Result<Complex<f64>> {
    let d = a.diagonal(0)?;
    let sum: faer::c64 = lend::<faer::c64>(&d, &[d.len()])?.into_iter().sum();
    Ok(Complex {
        re: sum.re,
        im: sum.im,
    })
}

/// A CSR or BSR matrix.
impl LinearOperator for Compressed {
    fn shape(&self) -> (usize, usize) {
        Compressed::shape(self)
    }

    fn dtype(&self) -> DType {
        self.data().dtype()
    }

    fn matmul(&self, x: &Array) -> Result<Array> {
        self.matmul_dense(x)
    }

    fn adjoint_matmul(&self, x: &Array) -> Result<Array> {
        conjugate(&self.transpose_matmul_dense(&conjugate(x)?)?)
    }

    fn norm1_shifted(&self, mu: Complex<f64>) -> Result<Option<f64>> {
        compressed_norm1(self, mu, false).map(Some)
    }

    fn trace(&self) -> Result<Option<Complex<f64>>> {
        compressed_trace(self).map(Some)
    }
}

/// The transpose of a [`Compressed`] matrix: a CSC matrix with the same arrays.
#[derive(Clone, Copy, Debug)]
pub struct Transposed<'a>(pub &'a Compressed);

impl LinearOperator for Transposed<'_> {
    fn shape(&self) -> (usize, usize) {
        let (m, n) = self.0.shape();
        (n, m)
    }

    fn dtype(&self) -> DType {
        self.0.data().dtype()
    }

    fn matmul(&self, x: &Array) -> Result<Array> {
        self.0.transpose_matmul_dense(x)
    }

    fn adjoint_matmul(&self, x: &Array) -> Result<Array> {
        conjugate(&self.0.matmul_dense(&conjugate(x)?)?)
    }

    fn norm1_shifted(&self, mu: Complex<f64>) -> Result<Option<f64>> {
        compressed_norm1(self.0, mu, true).map(Some)
    }

    fn trace(&self) -> Result<Option<Complex<f64>>> {
        compressed_trace(self.0).map(Some)
    }
}

/// What a solver calls with the current solution.
pub type Callback<'a> = &'a mut dyn FnMut(&Array) -> Result<()>;

/// How an iterative solver of a square system works.
pub struct IterOptions<'a> {
    /// The first guess; zeros by default.
    pub x0: Option<Array>,
    /// Stop when the norm of `b - A x` is below `max(rtol * norm(b), atol)`.
    pub rtol: f64,
    /// See `rtol`.
    pub atol: f64,
    /// The most iterations; each solver has its own default.
    pub maxiter: Option<usize>,
    /// An approximation of the inverse of `A`.
    pub preconditioner: Option<&'a dyn LinearOperator>,
    /// Called with the solution after each iteration.
    pub callback: Option<Callback<'a>>,
}

impl Default for IterOptions<'_> {
    fn default() -> Self {
        IterOptions {
            x0: None,
            rtol: 1e-5,
            atol: 0.0,
            maxiter: None,
            preconditioner: None,
            callback: None,
        }
    }
}

/// What an iterative solver found.
#[derive(Clone, Debug)]
pub struct Iterated {
    /// The solution.
    pub x: Array,
    /// SciPy's `info`: 0 for success, the number of iterations if the tolerance was not
    /// reached, and negative for a breakdown.
    pub info: i64,
    /// The iterations of [`tfqmr`], which SciPy prints.
    pub iterations: usize,
}

/// The dtype in which a solver of `A x = b` computes.
pub(crate) fn dtype_of(a: &dyn LinearOperator, b: &Array) -> Result<DType> {
    let of = |d: DType| work_dtype(&[&Array::zeros(d, &[0], numers::Order::C)?]);
    promote_types(of(a.dtype())?, of(b.dtype())?)
}

pub(crate) fn zeros<T: Field>(n: usize) -> Vec<T> {
    vec![T::zero(); n]
}

pub(crate) fn real<T: Field>(x: f64) -> T {
    T::parts(x, 0.0)
}

/// `x` as a vector of `n` elements.
pub(crate) fn vector<T: Field>(x: &Array, n: usize) -> Result<Vec<T>> {
    if x.dtype().is_complex() && !T::Item::DTYPE.is_complex() {
        return Err(Error::Type(
            "the operator gives complex values where real ones were expected".into(),
        ));
    }
    if x.len() != n {
        return Err(Error::Value(format!(
            "dimension mismatch: {} elements where {n} were expected",
            x.len()
        )));
    }
    load(&x.ravel(numers::Order::C)?, &[n])
}

/// `A x`.
pub(crate) fn apply<T: Field>(a: &dyn LinearOperator, x: &[T]) -> Result<Vec<T>> {
    let y = a.matmul(&store(x.to_vec(), &[x.len()])?)?;
    vector(&y, a.shape().0)
}

/// `A^H x`.
pub(crate) fn apply_adjoint<T: Field>(a: &dyn LinearOperator, x: &[T]) -> Result<Vec<T>> {
    let y = a.adjoint_matmul(&store(x.to_vec(), &[x.len()])?)?;
    vector(&y, a.shape().1)
}

/// `M x`, or `x` without a preconditioner.
pub(crate) fn precondition<T: Field>(m: Option<&dyn LinearOperator>, x: &[T]) -> Result<Vec<T>> {
    m.map_or_else(|| Ok(x.to_vec()), |m| apply(m, x))
}

/// `b - A x`.
pub(crate) fn residual<T: Field>(a: &dyn LinearOperator, x: &[T], b: &[T]) -> Result<Vec<T>> {
    let mut r = b.to_vec();
    axpy(&mut r, -T::one(), &apply(a, x)?);
    Ok(r)
}

/// `b` and the first guess of a square system.
pub(crate) fn system<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    x0: Option<&Array>,
) -> Result<(Vec<T>, Vec<T>)> {
    let (m, n) = a.shape();
    if m != n {
        return Err(Error::Value(format!(
            "expected square matrix, but got shape=(({m}, {n}),)"
        )));
    }
    let b = vector(b, n)?;
    let x = x0.map_or_else(|| Ok(zeros(n)), |x| vector(x, n))?;
    Ok((b, x))
}

pub(crate) fn report<T: Field>(callback: &mut Option<Callback<'_>>, x: &[T]) -> Result<()> {
    match callback {
        Some(f) => f(&store(x.to_vec(), &[x.len()])?),
        None => Ok(()),
    }
}

/// Partial sums side by side, which the compiler turns into vector instructions; one running
/// sum of floats it has to add in order.
const LANES: usize = 8;

/// The inner product, conjugating `x`.
pub(crate) fn dot<T: Field>(x: &[T], y: &[T]) -> T {
    let mut sums = [T::zero(); LANES];
    let ((xs, x_rest), (ys, y_rest)) = (x.as_chunks::<LANES>(), y.as_chunks::<LANES>());
    for (&x, &y) in x_rest.iter().zip(y_rest) {
        sums[0] += x.conj() * y;
    }
    for (x, y) in xs.iter().zip(ys) {
        for i in 0..LANES {
            sums[i] += x[i].conj() * y[i];
        }
    }
    sums.into_iter().fold(T::zero(), |sum, s| sum + s)
}

/// The larger, or NaN if either is.
pub(crate) fn max(a: f64, b: f64) -> f64 {
    if a >= b || a.is_nan() { a } else { b }
}

/// The Euclidean norm, without overflow or underflow on the way.
pub(crate) fn nrm2<T: Field>(x: &[T]) -> f64 {
    let square = |v: &T, scale: f64| {
        let (re, im) = (v.re() * scale, v.im() * scale);
        re * re + im * im
    };
    let squares = |scale: f64| {
        let (chunks, rest) = x.as_chunks::<LANES>();
        let mut sums = [0.0; LANES];
        for v in rest {
            sums[0] += square(v, scale);
        }
        for chunk in chunks {
            for i in 0..LANES {
                sums[i] += square(&chunk[i], scale);
            }
        }
        sums.iter().sum::<f64>()
    };
    let sum = squares(1.0);
    if (1e-200..1e200).contains(&sum) || sum.is_nan() {
        return sum.sqrt();
    }
    let largest = x.iter().map(|v| v.modulus()).fold(0.0, max);
    if largest == 0.0 || !largest.is_finite() {
        return largest;
    }
    largest * squares(1.0 / largest).sqrt()
}

/// `y += a x`.
pub(crate) fn axpy<T: Field>(y: &mut [T], a: T, x: &[T]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

/// `y = x + a y`.
pub(crate) fn xpay<T: Field>(y: &mut [T], a: T, x: &[T]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y = x + a * *y;
    }
}

pub(crate) fn scale<T: Field>(x: &mut [T], a: T) {
    for x in x {
        *x = a * *x;
    }
}
