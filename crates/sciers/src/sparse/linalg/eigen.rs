//! A few eigenvalues ([`eigs`], [`eigsh`], [`lobpcg`]) or singular values ([`svds`]) of a [`LinearOperator`].
//!
//! [`eigsh`] and [`eigs`] do what ARPACK does for `scipy.sparse.linalg`, with another restart that is equivalent to its
//! implicit one: the Lanczos process for symmetric and the Arnoldi process for general operators, orthogonalized in the
//! inner product of the mass matrix, restarted from the invariant subspace of the wanted Ritz values of the projected
//! matrix (G. W. Stewart, "A Krylov-Schur algorithm for large eigenproblems", 2001; K. Wu and H. Simon, "Thick-restart
//! Lanczos method for large symmetric eigenvalue problems", 2000). The convergence test, the shift-invert modes and
//! the purification of their vectors are those of ARPACK.
//!
//! ```
//! use sciers::{Array, sparse::linalg};
//!
//! // diag(1, 2, ..., 30)
//! let a = Array::from_vec((0..900).map(|i| if i % 31 == 0 { (i / 31 + 1) as f64 } else { 0.0 }).collect(), &[30, 30])?;
//! let found = linalg::eigsh(&a, 2, linalg::EigenOptions::default())?;
//! assert!(found.converged);
//! let w = found.values.to_vec::<f64>().unwrap();
//! assert!((w[0] - 29.0).abs() < 1e-10 && (w[1] - 30.0).abs() < 1e-10);
//! # Ok::<(), sciers::Error>(())
//! ```

mod lobpcg;
mod svds;

pub use lobpcg::*;
pub use svds::*;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Side, c64};
use numers::dtype::Item;
use numers::{Array, Complex, DType, Error, Result};

use super::{LinearOperator, SparseLu, Trans, apply, nrm2, vector, zeros};
use crate::field::{Field, load, store, with_field, work_dtype};
use crate::{linalg, par};

/// The factors of `A - sigma M` as the operator that shift-invert takes: `x -> (A - sigma M)^-1 x`.
impl LinearOperator for SparseLu {
    fn shape(&self) -> (usize, usize) {
        (self.len(), self.len())
    }

    fn dtype(&self) -> DType {
        SparseLu::dtype(self)
    }

    fn matmul(&self, x: &Array) -> Result<Array> {
        self.solve(x, Trans::No)
    }

    fn adjoint_matmul(&self, x: &Array) -> Result<Array> {
        self.solve(x, Trans::Adjoint)
    }
}

/// Which eigenvalues are wanted: those of the operator that is iterated, which in a shift-invert mode are not those of
/// the problem. SciPy's `'LA'` and `'SA'` are the largest and smallest real part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Which {
    #[default]
    LargestMagnitude,
    SmallestMagnitude,
    LargestReal,
    SmallestReal,
    /// For a real problem, the largest absolute value of the imaginary part.
    LargestImaginary,
    SmallestImaginary,
    /// Half from each end of the spectrum of a symmetric problem.
    BothEnds,
}

/// The transformation of [`eigsh`] with a shift.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShiftMode {
    #[default]
    Normal,
    Buckling,
    Cayley,
}

/// Which part of `(A - sigma M)^-1` a real [`eigs`] with a complex shift iterates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Part {
    #[default]
    Real,
    Imaginary,
}

/// How [`eigs`] and [`eigsh`] work.
#[derive(Default)]
pub struct EigenOptions<'a> {
    pub which: Which,
    /// `M` of `A x = w M x`.
    pub mass: Option<&'a dyn LinearOperator>,
    /// The inverse of `M` without a shift, which a generalized problem needs; the inverse of `A - sigma M` with one.
    /// The factors of [`SparseLu`] are such an operator.
    pub solve: Option<&'a dyn LinearOperator>,
    /// Find the eigenvalues near this shift.
    pub sigma: Option<Complex<f64>>,
    /// Of [`eigsh`] with a shift.
    pub mode: ShiftMode,
    /// Of a real [`eigs`] with a complex shift.
    pub part: Part,
    /// The starting vector; a random one from a fixed seed by default.
    pub v0: Option<Array>,
    /// The vectors of the Krylov basis; `min(n, max(2 k + 1, 20))` by default.
    pub ncv: Option<usize>,
    /// The most restarts; `10 n` by default.
    pub maxiter: Option<usize>,
    /// The relative accuracy of the eigenvalues; 0 for that of the machine.
    pub tol: f64,
    /// Do not form the eigenvectors.
    pub values_only: bool,
}

/// What [`eigs`] and [`eigsh`] found.
#[derive(Clone, Debug)]
pub struct Eigen {
    /// The `k` eigenvalues, or those that converged: real from [`eigsh`], complex from [`eigs`].
    pub values: Array,
    /// Their vectors in the columns.
    pub vectors: Option<Array>,
    /// Whether all `k` did.
    pub converged: bool,
    /// The restarts that were made.
    pub iterations: usize,
}

/// Uniform numbers in `[-1, 1)` of splitmix64, for starting vectors.
pub(crate) struct Random(u64);

impl Random {
    pub(crate) fn new() -> Random {
        Random(0x5ca1_ab1e)
    }

    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }

    pub(crate) fn vector<T: Field>(&mut self, n: usize) -> Vec<T> {
        let complex = T::Item::DTYPE.is_complex();
        (0..n)
            .map(|_| {
                let re = self.next();
                T::parts(re, if complex { self.next() } else { 0.0 })
            })
            .collect()
    }
}

/// The parallelism that this many multiplications are worth.
fn threads<R: Send>(work: usize, f: impl FnOnce(faer::Par) -> R + Send) -> R {
    par::with(if work >= 1 << 20 { usize::MAX } else { 0 }, f)
}

/// `a b`.
pub(crate) fn mul<T: Field>(a: MatRef<'_, T>, b: MatRef<'_, T>) -> Mat<T> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    threads(a.nrows() * a.ncols() * b.ncols(), |par| {
        matmul(&mut out, Accum::Replace, a, b, T::one(), par)
    });
    out
}

/// `a^H b`.
pub(crate) fn inner<T: Field>(a: MatRef<'_, T>, b: MatRef<'_, T>) -> Mat<T> {
    let mut out = Mat::zeros(a.ncols(), b.ncols());
    threads(a.nrows() * a.ncols() * b.ncols(), |par| {
        matmul(&mut out, Accum::Replace, a.adjoint(), b, T::one(), par)
    });
    out
}

/// The matrix of an array of one or two dimensions, `rows` by `cols`.
pub(crate) fn matrix<T: Field>(a: &Array, rows: usize, cols: usize) -> Result<Mat<T>> {
    if a.len() != rows * cols || (a.ndim() > 1 && a.shape() != [rows, cols]) {
        return Err(Error::Value(format!(
            "dimension mismatch: an array of shape {:?} where ({rows}, {cols}) was expected",
            a.shape()
        )));
    }
    if a.dtype().is_complex() && !T::Item::DTYPE.is_complex() {
        return Err(Error::Type(
            "the operator gives complex values where real ones were expected".into(),
        ));
    }
    let data = load::<T>(&a.ravel(numers::Order::C)?, &[rows * cols])?;
    Ok(Mat::from_fn(rows, cols, |i, j| data[i * cols + j]))
}

/// The array of a matrix.
pub(crate) fn array<T: Field>(m: MatRef<'_, T>) -> Result<Array> {
    let mut data = Vec::with_capacity(m.nrows() * m.ncols());
    crate::field::push(&mut data, m);
    store(data, &[m.nrows(), m.ncols()])
}

/// Two passes of classical Gram-Schmidt of `w` against the columns of `basis`, whose inner products are those with the
/// columns of `dual`: `basis` itself, or `M basis`. The coefficients are added to `h`; the result is the norm of the
/// second correction, which is that of `w` if `w` lies in the span.
pub(crate) fn orthogonalize<T: Field>(
    basis: MatRef<'_, T>,
    dual: MatRef<'_, T>,
    w: &mut [T],
    h: &mut [T],
) -> f64 {
    let (n, k) = (w.len(), basis.ncols());
    let mut correction = 0.0;
    if k == 0 {
        return correction;
    }
    for pass in 0..2 {
        let c = inner(dual, MatRef::from_column_major_slice(w, n, 1));
        let w = MatMut::from_column_major_slice_mut(w, n, 1);
        threads(n * k, |par| {
            matmul(w, Accum::Add, basis, c.as_ref(), -T::one(), par)
        });
        let c = c.col_as_slice(0);
        for (h, &c) in h.iter_mut().zip(c) {
            *h += c;
        }
        if pass == 1 {
            correction = nrm2(c);
        }
    }
    correction
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Mode 1: `OP = A`.
    Standard,
    /// Mode 2: `OP = M^-1 A`.
    Generalized,
    /// Shift and invert: `OP = (A - sigma M)^-1 M`.
    Shift,
    /// `OP = (A - sigma M)^-1 A`, in the inner product of `A`.
    Buckling,
    /// `OP = (A - sigma M)^-1 (A + sigma M)`.
    Cayley,
}

/// The operator of the Krylov process and the mass matrix that gives its inner product.
struct Problem<'a> {
    kind: Kind,
    a: &'a dyn LinearOperator,
    mass: Option<&'a dyn LinearOperator>,
    solve: Option<&'a dyn LinearOperator>,
    sigma: Complex<f64>,
    part: Part,
}

impl Problem<'_> {
    /// `solve x`: the part of it that a real problem with a complex shift asks for.
    fn inverse<T: Field>(&self, x: &[T]) -> Result<Vec<T>> {
        let solve = self.solve.expect("checked for the modes that need it");
        let y = solve.matmul(&store(x.to_vec(), &[x.len()])?)?;
        let complex_shift = !T::Item::DTYPE.is_complex() && self.sigma.im != 0.0;
        if complex_shift && y.dtype().is_complex() {
            let y = y.ravel(numers::Order::C)?;
            let part = match self.part {
                Part::Real => numers::complex::real(&y)?,
                Part::Imaginary => numers::complex::imag(&y)?,
            };
            return vector(&part, x.len());
        }
        // A real solve of a real problem has no imaginary part.
        if complex_shift && self.part == Part::Imaginary {
            return Ok(zeros(x.len()));
        }
        vector(&y, x.len())
    }

    /// `OP x`, with `bx = B x` at hand.
    fn op<T: Field>(&self, x: &[T], bx: &[T]) -> Result<Vec<T>> {
        match self.kind {
            Kind::Standard => apply(self.a, x),
            Kind::Generalized => self.inverse(&apply(self.a, x)?),
            // With the inner product of `A`, `bx` is `A x` already.
            Kind::Shift | Kind::Buckling => self.inverse(bx),
            Kind::Cayley => {
                let mut y = apply(self.a, x)?;
                let sigma = T::parts(self.sigma.re, self.sigma.im);
                for (y, &b) in y.iter_mut().zip(bx) {
                    *y += sigma * b;
                }
                self.inverse(&y)
            }
        }
    }

    /// `B x`; `None` if `B` is the identity.
    fn b<T: Field>(&self, x: &[T]) -> Result<Option<Vec<T>>> {
        let b = match self.kind {
            Kind::Buckling => Some(self.a),
            _ => self.mass,
        };
        b.map(|b| apply(b, x)).transpose()
    }
}

/// `sqrt(|x^H bx|)`.
fn norm_in<T: Field>(x: &[T], bx: Option<&Vec<T>>) -> f64 {
    match bx {
        Some(bx) => super::dot(x, bx).re().abs().sqrt(),
        None => nrm2(x),
    }
}

/// The Krylov basis: `OP V[.., ..m] = V H`, with `V` orthonormal in the inner product of `B`.
struct Krylov<T: Field> {
    v: Mat<T>,
    /// `B V`, for a `B` other than the identity.
    bv: Option<Mat<T>>,
    /// `(m + 1) x m`.
    h: Mat<T>,
    random: Random,
}

impl<T: Field> Krylov<T> {
    fn set(&mut self, j: usize, mut x: Vec<T>, bx: Option<Vec<T>>, norm: f64) {
        let scale = T::parts(1.0 / norm, 0.0);
        super::scale(&mut x, scale);
        self.v.col_as_slice_mut(j).copy_from_slice(&x);
        if let (Some(bv), Some(mut bx)) = (&mut self.bv, bx) {
            super::scale(&mut bx, scale);
            bv.col_as_slice_mut(j).copy_from_slice(&bx);
        }
    }

    /// Orthogonalizes `w` against the first `j` columns and makes it column `j`, unless it lies in their span. Gives its
    /// norm after, or `None`; `h` gets the coefficients.
    fn append(
        &mut self,
        p: &Problem<'_>,
        j: usize,
        mut w: Vec<T>,
        h: &mut [T],
    ) -> Result<Option<f64>> {
        let n = w.len();
        let basis = self.v.as_ref().subcols(0, j);
        let dual = self.bv.as_ref().unwrap_or(&self.v).as_ref().subcols(0, j);
        let correction = orthogonalize(basis, dual, &mut w, h);
        if j >= n {
            return Ok(None);
        }
        let bw = p.b(&w)?;
        let beta = norm_in(&w, bw.as_ref());
        if !beta.is_finite() {
            return Err(Error::LinAlg(
                "the operator gives values that are not finite".into(),
            ));
        }
        // The second pass of Gram-Schmidt removing as much as it leaves: `w` was in the span (Daniel et al., 1976).
        // Nothing relative to `OP`, whose values can be of any size next to a shift.
        if beta <= correction {
            return Ok(None);
        }
        self.set(j, w, bw, beta);
        Ok(Some(beta))
    }

    /// Column `j` as a random vector orthogonal to those before it, in the range of `OP`; zero if there is none.
    fn fresh(&mut self, p: &Problem<'_>, j: usize) -> Result<()> {
        let n = self.v.nrows();
        for _ in 0..3 {
            if j >= n {
                break;
            }
            let mut w = self.random.vector::<T>(n);
            if self.bv.is_some() {
                let bw = p.b(&w)?.unwrap_or_else(|| w.clone());
                w = p.op(&w, &bw)?;
            }
            if self.append(p, j, w, &mut zeros(j))?.is_some() {
                return Ok(());
            }
        }
        self.v.col_as_slice_mut(j).fill(T::zero());
        if let Some(bv) = &mut self.bv {
            bv.col_as_slice_mut(j).fill(T::zero());
        }
        Ok(())
    }

    fn start(&mut self, p: &Problem<'_>, v0: Option<Vec<T>>) -> Result<()> {
        let n = self.v.nrows();
        let mut w = v0.unwrap_or_else(|| self.random.vector(n));
        if self.bv.is_some() {
            // Into the range of `OP`, as ARPACK does.
            let bw = p.b(&w)?.unwrap_or_else(|| w.clone());
            w = p.op(&w, &bw)?;
        }
        let bw = p.b(&w)?;
        let norm = norm_in(&w, bw.as_ref());
        if norm == 0.0 || !norm.is_finite() {
            return Err(Error::Value("Starting vector is zero.".into()));
        }
        self.set(0, w, bw, norm);
        Ok(())
    }

    /// Adds the columns `from + 1 ..= m`. For a `lanczos` process the projected matrix is taken as ARPACK's symmetric one
    /// does: what stands above the diagonal is the transpose of what stands below, and the other coefficients of the
    /// orthogonalization are not recorded.
    fn expand(&mut self, p: &Problem<'_>, from: usize, lanczos: bool) -> Result<()> {
        for j in from..self.h.ncols() {
            let x = self.v.col_as_slice(j).to_vec();
            let w = match &self.bv {
                Some(bv) => p.op(&x, bv.col_as_slice(j))?,
                None => p.op(&x, &x)?,
            };
            let mut h = zeros::<T>(j + 1);
            let beta = self.append(p, j + 1, w, &mut h)?;
            for (i, &h) in h.iter().enumerate() {
                self.h[(i, j)] = match lanczos {
                    true if i < j => self.h[(j, i)].conj(),
                    true => T::parts(h.re(), 0.0),
                    false => h,
                };
            }
            self.h[(j + 1, j)] = T::parts(beta.unwrap_or(0.0), 0.0);
            if beta.is_none() {
                self.fresh(p, j + 1)?;
            }
        }
        Ok(())
    }

    /// Keeps the invariant subspace `q` of the projected matrix, on which it is `t`. The first `locked` of its vectors
    /// have converged: their coupling to the rest of the basis is dropped.
    fn restart(&mut self, q: MatRef<'_, T>, t: MatRef<'_, T>, locked: usize) {
        let (m, p) = (self.h.ncols(), q.ncols());
        let beta = self.h[(m, m - 1)];
        for v in std::iter::once(&mut self.v).chain(&mut self.bv) {
            let kept = mul(v.as_ref().subcols(0, m), q);
            let next = v.col_as_slice(m).to_vec();
            v.as_mut().subcols_mut(0, p).copy_from(kept.as_ref());
            v.col_as_slice_mut(p).copy_from_slice(&next);
        }
        self.h.fill(T::zero());
        self.h.as_mut().submatrix_mut(0, 0, p, p).copy_from(t);
        for j in locked..p {
            self.h[(p, j)] = beta * q[(m - 1, j)];
        }
    }
}

/// The Ritz values of the projected matrix and their unit vectors. The first `locked` of a symmetric one are decoupled,
/// and the rest is solved alone, so that its accuracy is not that of the size of the locked values.
fn ritz<T: Field>(
    h: MatRef<'_, T>,
    symmetric: bool,
    locked: usize,
) -> Result<(Vec<c64>, Mat<c64>)> {
    let m = h.ncols();
    let fail = || Error::LinAlg("the eigenvalues of the projected matrix did not converge".into());
    let wide = |x: T| c64::new(x.re(), x.im());
    if symmetric {
        let (half, l) = (T::parts(0.5, 0.0), locked);
        let s = Mat::from_fn(m - l, m - l, |i, j| {
            (h[(l + i, l + j)] + h[(l + j, l + i)].conj()) * half
        });
        let e = s
            .as_ref()
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| fail())?;
        let found = e.S().column_vector();
        let values = (0..m)
            .map(|i| match i.checked_sub(l) {
                Some(i) => c64::new(found[i].re(), 0.0),
                None => c64::new(h[(i, i)].re(), 0.0),
            })
            .collect();
        let u = e.U();
        let vectors = Mat::from_fn(m, m, |i, j| match (i < l, j < l) {
            (false, false) => wide(u[(i - l, j - l)]),
            _ => c64::new(if i == j { 1.0 } else { 0.0 }, 0.0),
        });
        return Ok((values, vectors));
    }
    let owned = h.to_owned();
    let (w, _, y) = T::eig(owned.as_ref(), false, true, faer::Par::Seq).ok_or_else(fail)?;
    let y = y.expect("asked for");
    let mut vectors = Mat::from_fn(m, m, |i, j| c64::new(y[(i, j)].re(), y[(i, j)].im()));
    for j in 0..m {
        let norm = nrm2(vectors.col_as_slice(j));
        for x in vectors.col_as_slice_mut(j) {
            *x /= norm;
        }
    }
    Ok((
        w.iter().map(|x| c64::new(x.re(), x.im())).collect(),
        vectors,
    ))
}

/// The larger, the more wanted. `real` for a real problem, where a pair of conjugates counts alike.
fn key(which: Which, x: c64, real: bool) -> f64 {
    let im = if real { x.im.abs() } else { x.im };
    // An imaginary part of the size of rounding is 0: a real spectrum ties.
    let im = if im.abs() <= 1e-10 * x.norm() {
        0.0
    } else {
        im
    };
    match which {
        Which::LargestMagnitude => x.norm(),
        Which::SmallestMagnitude => -x.norm(),
        Which::LargestReal | Which::BothEnds => x.re,
        Which::SmallestReal => -x.re,
        Which::LargestImaginary => im,
        Which::SmallestImaginary => -im,
    }
}

/// The indices of the Ritz values, the most wanted first. Those of both ends take turns, the upper one first.
fn rank(which: Which, values: &[c64], real: bool) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    // Ties, such as the imaginary parts of a real spectrum, go to the largest, which converges first. Without this
    // the choice changes from one restart to the next.
    order.sort_by(|&i, &j| {
        let first = key(which, values[j], real).total_cmp(&key(which, values[i], real));
        first.then_with(|| values[j].norm().total_cmp(&values[i].norm()))
    });
    if which != Which::BothEnds {
        return order;
    }
    let (mut high, mut low) = (0, order.len());
    (0..order.len())
        .map(|i| {
            if i % 2 == 0 {
                high += 1;
                order[high - 1]
            } else {
                low -= 1;
                order[low]
            }
        })
        .collect()
}

/// An orthonormal basis of the invariant subspace of about `p` most wanted eigenvalues of `h`, and `h` on it.
fn invariant<T: Field>(
    h: MatRef<'_, T>,
    values: &[c64],
    order: &[usize],
    which: Which,
    real: bool,
    p: usize,
) -> Result<(Mat<T>, Mat<T>)> {
    let m = h.ncols();
    // The key, and the modulus, which decides between equal keys, as in `rank`.
    let of = |x: c64| (key(which, x, real), x.norm());
    let keys: Vec<(f64, f64)> = order.iter().map(|&i| of(values[i])).collect();
    let gap = |a: f64, b: f64| a - b > 1e-8 * a.abs().max(b.abs()).max(1e-30);
    // Cut where the eigenvalues are apart, so that rounding in the reordering cannot take one across.
    let apart = |c: &usize| {
        let (a, b) = (keys[c - 1], keys[*c]);
        gap(a.0, b.0) || (a.0 == b.0 && gap(a.1, b.1))
    };
    let cut = (p..m).find(apart).or_else(|| (1..p).rev().find(apart));
    let a = array(h)?;
    let selected = cut.and_then(|c| {
        let (a_cut, b_cut) = (keys[c - 1], keys[c]);
        let wanted = move |(k, size): (f64, f64)| match a_cut.0 == b_cut.0 {
            true => k > a_cut.0 || (k == a_cut.0 && size > 0.5 * (a_cut.1 + b_cut.1)),
            false => k > 0.5 * (a_cut.0 + b_cut.0),
        };
        let mut select = |found: &[Complex<f64>]| {
            Ok(found
                .iter()
                .map(|x| wanted(of(c64::new(x.re, x.im))))
                .collect())
        };
        linalg::schur(&a, Some(&mut select)).ok()
    });
    let schur = match selected {
        Some(schur) => schur,
        None => linalg::schur(&a, None)?,
    };
    let t = matrix::<T>(&schur.t, m, m)?;
    let z = matrix::<T>(&schur.z, m, m)?;
    let mut take = cut.filter(|&c| c >= p).unwrap_or(p);
    // A 2 by 2 block of a real form stays whole.
    if take < m && t[(take, take - 1)] != T::zero() {
        take = if take + 1 < m { take + 1 } else { take - 1 };
    }
    Ok((
        z.as_ref().subcols(0, take).to_owned(),
        t.as_ref().submatrix(0, 0, take, take).to_owned(),
    ))
}

/// Puts the converged values `found` at the front of the real or complex Schur form `t` on the basis `q`, and gives how
/// many of its first vectors have a negligible coupling `beta q[m - 1, j]` to the rest of the Krylov basis.
fn lock<T: Field>(
    q: Mat<T>,
    t: Mat<T>,
    found: &[c64],
    beta: f64,
    tol: f64,
    eps23: f64,
) -> Result<(Mat<T>, Mat<T>, usize)> {
    if found.is_empty() {
        return Ok((q, t, 0));
    }
    let (m, p) = (q.nrows(), q.ncols());
    let mut select = |values: &[Complex<f64>]| {
        Ok(values
            .iter()
            .map(|x| {
                let x = c64::new(x.re, x.im);
                found
                    .iter()
                    .any(|&c| (c - x).norm() <= 1e-6 * c.norm().max(eps23))
            })
            .collect())
    };
    let Ok(schur) = linalg::schur(&array(t.as_ref())?, Some(&mut select)) else {
        return Ok((q, t, 0));
    };
    let q = mul(q.as_ref(), matrix::<T>(&schur.z, p, p)?.as_ref());
    let t = matrix::<T>(&schur.t, p, p)?;
    let mut locked = 0;
    while locked < p {
        // A 2 by 2 block of a real form is a pair of conjugates.
        let j = locked;
        let pair = j + 1 < p && t[(j + 1, j)] != T::zero();
        let mut size = t[(j, j)].modulus();
        if pair {
            size = size.hypot((t[(j + 1, j)] * t[(j, j + 1)]).modulus().sqrt());
        }
        let end = j + 1 + usize::from(pair);
        if !(j..end).all(|j| beta * q[(m - 1, j)].modulus() <= tol * size.max(eps23)) {
            break;
        }
        locked = end;
    }
    Ok((q, t, locked))
}

/// `V y` for a vector `y` of the projected problem: its real part and, for a real `T`, its imaginary one.
fn combine<T: Field>(v: MatRef<'_, T>, y: &[c64]) -> (Vec<T>, Option<Vec<T>>) {
    let part = |f: fn(c64) -> T| {
        let c = Mat::from_fn(y.len(), 1, |i, _| f(y[i]));
        mul(v, c.as_ref()).col_as_slice(0).to_vec()
    };
    if T::Item::DTYPE.is_complex() {
        (part(|y| T::parts(y.re, y.im)), None)
    } else {
        let imag = y.iter().any(|y| y.im != 0.0);
        (
            part(|y| T::parts(y.re, 0.0)),
            imag.then(|| part(|y| T::parts(y.im, 0.0))),
        )
    }
}

/// What the restarts end with: the Ritz pairs of the last basis.
struct Cycle {
    values: Vec<c64>,
    vectors: Mat<c64>,
    /// The indices of the values, the most wanted first.
    order: Vec<usize>,
    /// How many of the first have to converge: `k`, or one more so as not to split a pair of conjugates.
    need: usize,
    converged: Vec<bool>,
    iterations: usize,
}

fn iterate<T: Field>(
    problem: &Problem<'_>,
    krylov: &mut Krylov<T>,
    k: usize,
    symmetric: bool,
    options: &EigenOptions<'_>,
) -> Result<Cycle> {
    let (n, ncv) = (krylov.v.nrows(), krylov.h.ncols());
    let real = !T::Item::DTYPE.is_complex() && !symmetric;
    let which = options.which;
    let maxiter = options.maxiter.unwrap_or(10 * n);
    let tol = if options.tol > 0.0 {
        options.tol
    } else {
        2.0 * T::EPS
    };
    let eps23 = (2.0 * T::EPS).powf(2.0 / 3.0);
    // As accurate as a pair can be relative to its own value.
    let own = tol.max(16.0 * T::EPS);
    let (mut from, mut iterations, mut locked, mut purged) = (0, 0, 0, 0);
    loop {
        // ARPACK takes a complex Hermitian problem by its Arnoldi process.
        krylov.expand(problem, from, symmetric && !T::Item::DTYPE.is_complex())?;
        iterations += 1;
        let h = krylov.h.as_ref().submatrix(0, 0, ncv, ncv);
        let (values, vectors) = ritz(h, symmetric, locked)?;
        let beta = krylov.h[(ncv, ncv - 1)].re();
        let order = rank(which, &values, real);
        let mut need = k;
        if real && need < ncv {
            let (last, next) = (values[order[need - 1]], values[order[need]]);
            if last.im != 0.0 && next == last.conj() {
                need += 1;
            }
        }
        let residual: Vec<f64> = (0..ncv)
            .map(|i| beta * vectors[(ncv - 1, i)].norm())
            .collect();
        let done: Vec<bool> = (0..ncv)
            .map(|i| residual[i] <= own * values[i].norm().max(eps23))
            .collect();
        // The estimate of a pair that has converged is rounding of the size of the projected matrix without the locked
        // part, which can be far above the tolerance of a small eigenvalue; ARPACK's tridiagonal and Hessenberg solvers
        // give it as zero.
        let largest = (0..ncv)
            .filter(|&i| !done[i])
            .fold(0.0, |a: f64, i| a.max(values[i].norm()));
        let converged: Vec<bool> = (0..ncv)
            .map(|i| {
                done[i]
                    || residual[i]
                        <= (tol * values[i].norm().max(eps23)).max(16.0 * T::EPS * largest)
            })
            .collect();
        let count = order[..need].iter().filter(|&&i| converged[i]).count();
        if count == need || iterations >= maxiter {
            return Ok(Cycle {
                values,
                vectors,
                order,
                need,
                converged,
                iterations,
            });
        }
        // As many more as have converged are kept, so that the rest does not stagnate.
        let mut keep = need + count.min((ncv - need) / 2);
        if keep == 1 && ncv >= 6 {
            keep = ncv / 2;
        } else if keep == 1 && ncv > 2 {
            keep = 2;
        }
        let keep = keep.min(ncv - 1);
        // A converged value far above the others, next to which the shift lies, leaves rounding of its size in the
        // Ritz vectors computed with it: they are dropped once, and built again orthogonal to its vector.
        let rest = (0..ncv)
            .filter(|&i| !done[i])
            .fold(0.0, |a: f64, i| a.max(values[i].norm()));
        let dominant: Vec<usize> = order[..keep]
            .iter()
            .copied()
            .filter(|&i| done[i] && values[i].norm() > 1e4 * rest)
            .collect();
        let purge = dominant.len() > purged;
        purged = purged.max(dominant.len());
        let (q, t) = if symmetric {
            // The locked pairs first.
            let mut kept = if purge {
                dominant
            } else {
                order[..keep].to_vec()
            };
            kept.sort_by_key(|&i| !done[i]);
            locked = kept.iter().filter(|&&i| done[i]).count();
            let q = Mat::from_fn(ncv, kept.len(), |i, j| {
                let x = vectors[(i, kept[j])];
                T::parts(x.re, x.im)
            });
            let t = Mat::from_fn(kept.len(), kept.len(), |i, j| {
                T::parts(if i == j { values[kept[i]].re } else { 0.0 }, 0.0)
            });
            (q, t)
        } else {
            let (mut q, mut t) = invariant(h, &values, &order, which, real, keep)?;
            let found: Vec<c64> = match purge {
                true => dominant.iter().map(|&i| values[i]).collect(),
                false => (0..ncv).filter(|&i| done[i]).map(|i| values[i]).collect(),
            };
            (q, t, locked) = lock(q, t, &found, beta, own, eps23)?;
            if purge && locked > 0 {
                q = q.as_ref().subcols(0, locked).to_owned();
                t = t.as_ref().submatrix(0, 0, locked, locked).to_owned();
            }
            (q, t)
        };
        from = q.ncols();
        krylov.restart(q.as_ref(), t.as_ref(), locked);
    }
}

/// An eigenvalue of the problem, with the real and imaginary parts of its vector.
struct Pair<T> {
    value: c64,
    re: Vec<T>,
    im: Option<Vec<T>>,
}

fn solve_problem<T: Field>(
    problem: &Problem<'_>,
    n: usize,
    k: usize,
    ncv: usize,
    symmetric: bool,
    options: &EigenOptions<'_>,
) -> Result<Eigen> {
    let generalized = problem.mass.is_some() || problem.kind == Kind::Buckling;
    let mut krylov = Krylov::<T> {
        v: Mat::zeros(n, ncv + 1),
        bv: generalized.then(|| Mat::zeros(n, ncv + 1)),
        h: Mat::zeros(ncv + 1, ncv),
        random: Random::new(),
    };
    let v0 = options.v0.as_ref().map(|v| vector::<T>(v, n)).transpose()?;
    krylov.start(problem, v0)?;
    let cycle = iterate(problem, &mut krylov, k, symmetric, options)?;

    let wanted = &cycle.order[..cycle.need];
    let converged = wanted.iter().all(|&i| cycle.converged[i]);
    let chosen = wanted.iter().filter(|&&i| cycle.converged[i]).take(k);
    // What did converge comes with its vectors.
    let values_only = options.values_only && converged;

    let one = c64::new(1.0, 0.0);
    let sigma = c64::new(problem.sigma.re, problem.sigma.im);
    let beta = krylov.h[(ncv, ncv - 1)].re();
    let regular = matches!(problem.kind, Kind::Standard | Kind::Generalized);
    // A real problem with a complex shift gets its eigenvalues from the Rayleigh quotients of the vectors.
    let quotient = !T::Item::DTYPE.is_complex() && !symmetric && sigma.im != 0.0;
    let mut pairs = Vec::new();
    for &i in chosen {
        let theta = cycle.values[i];
        let y = cycle.vectors.col_as_slice(i);
        let (mut re, mut im) = (Vec::new(), None);
        if !values_only || quotient {
            (re, im) = combine(krylov.v.as_ref().subcols(0, ncv), y);
            // Purification: a step of inverse iteration, which takes the vector into the range of `OP`.
            let divisor = match problem.kind {
                Kind::Buckling => theta - one,
                _ => theta,
            };
            if !regular && divisor.norm() > 0.0 {
                let c = y[ncv - 1] * beta / divisor;
                let next = krylov.v.col_as_slice(ncv);
                match &mut im {
                    Some(im) => {
                        super::axpy(&mut re, T::parts(c.re, 0.0), next);
                        super::axpy(im, T::parts(c.im, 0.0), next);
                    }
                    None => super::axpy(&mut re, T::parts(c.re, c.im), next),
                }
            }
        }
        let value = if quotient {
            rayleigh(problem, &re, im.as_deref())?
        } else {
            match problem.kind {
                Kind::Standard | Kind::Generalized => theta,
                Kind::Shift => sigma + one / theta,
                Kind::Buckling => sigma * theta / (theta - one),
                Kind::Cayley => sigma * (theta + one) / (theta - one),
            }
        };
        pairs.push(Pair { value, re, im });
    }

    // The order of SciPy's: eigsh gives ascending eigenvalues, or without vectors and shift the most wanted last; eigs
    // gives the most wanted first, or without vectors last.
    if symmetric && (!values_only || !regular || options.which == Which::BothEnds) {
        pairs.sort_by(|a, b| a.value.re.total_cmp(&b.value.re));
    } else if symmetric || values_only {
        pairs.reverse();
    }

    let found = pairs.len();
    let values = if symmetric {
        let w: Vec<<T::RealPart as Field>::Item> = pairs
            .iter()
            .map(|p| <T::RealPart as Field>::parts(p.value.re, 0.0).item())
            .collect();
        Array::from_vec(w, &[found])?
    } else {
        let w = pairs
            .iter()
            .map(|p| T::Complexified::parts(p.value.re, p.value.im))
            .collect();
        store::<T::Complexified>(w, &[found])?
    };
    let vectors = match values_only {
        true => None,
        false if symmetric => {
            let z = Mat::from_fn(n, found, |i, j| pairs[j].re[i]);
            Some(array(z.as_ref())?)
        }
        false => {
            let z = Mat::from_fn(n, found, |i, j| {
                let Pair { re, im, .. } = &pairs[j];
                let extra = im.as_ref().map_or(0.0, |im| im[i].re());
                T::Complexified::parts(re[i].re(), re[i].im() + extra)
            });
            Some(array(z.as_ref())?)
        }
    };
    Ok(Eigen {
        values,
        vectors,
        converged,
        iterations: cycle.iterations,
    })
}

/// `x^H A x / x^H M x` for `x = re + i im` of a real problem.
fn rayleigh<T: Field>(problem: &Problem<'_>, re: &[T], im: Option<&[T]>) -> Result<c64> {
    let dot = |x: &[T], y: &[T]| super::dot(x, y).re();
    let form = |a: Option<&dyn LinearOperator>| -> Result<c64> {
        let times = |x: &[T]| a.map_or_else(|| Ok(x.to_vec()), |a| apply(a, x));
        let ar = times(re)?;
        let mut value = c64::new(dot(re, &ar), 0.0);
        if let Some(im) = im {
            let ai = times(im)?;
            value.re += dot(im, &ai);
            value.im = dot(re, &ai) - dot(im, &ar);
        }
        Ok(value)
    };
    Ok(form(Some(problem.a))? / form(problem.mass)?)
}

/// The dtype of the computation: that of `A`, in double precision for what is not of floating point.
pub(crate) fn dtype_of(a: &dyn LinearOperator) -> Result<DType> {
    match a.dtype() {
        DType::F16 => Ok(DType::F64),
        d => work_dtype(&[&Array::zeros(d, &[0], numers::Order::C)?]),
    }
}

fn run(
    a: &dyn LinearOperator,
    k: usize,
    symmetric: bool,
    options: EigenOptions<'_>,
) -> Result<Eigen> {
    let (rows, n) = a.shape();
    if rows != n {
        return Err(Error::Value(format!(
            "expected square matrix (shape=({rows}, {n}))"
        )));
    }
    if let Some(mass) = options.mass
        && mass.shape() != (n, n)
    {
        return Err(Error::Value(format!(
            "wrong M dimensions {:?}, should be ({n}, {n})",
            mass.shape()
        )));
    }
    // The vectors beside the wanted ones that the process needs: one, two for a pair of conjugates.
    let extra = usize::from(!symmetric);
    if k == 0 {
        return Err(Error::Value("k must be greater than 0.".into()));
    }
    if k + extra >= n {
        let limit = if symmetric { "ndim(A)" } else { "ndim(A)-1" };
        return Err(Error::Value(format!("k must be less than {limit}, k={k}")));
    }
    if options.maxiter == Some(0) {
        return Err(Error::Value("maxiter must be positive, maxiter=0".into()));
    }
    let ncv = options.ncv.unwrap_or_else(|| (2 * k + 1).max(20)).min(n);
    if ncv <= k + extra {
        let limit = if symmetric { "k" } else { "k+1" };
        return Err(Error::Value(format!(
            "ncv must be {limit}<ncv<=n, ncv={ncv}"
        )));
    }
    let kind = match (options.sigma, options.mass, options.mode) {
        (None, None, _) => Kind::Standard,
        (None, Some(_), _) => Kind::Generalized,
        (Some(_), _, ShiftMode::Normal) => Kind::Shift,
        (Some(_), _, ShiftMode::Buckling) if symmetric => Kind::Buckling,
        (Some(_), _, ShiftMode::Cayley) if symmetric => Kind::Cayley,
        _ => {
            return Err(Error::Value(
                "the buckling and Cayley modes are those of eigsh".into(),
            ));
        }
    };
    if kind != Kind::Standard && options.solve.is_none() {
        return Err(Error::Value(
            "a shift or a mass matrix needs `solve`, the inverse of A - sigma M or of M".into(),
        ));
    }
    if options.which == Which::BothEnds && !symmetric {
        return Err(Error::Value("both ends are asked of eigsh only".into()));
    }
    let problem = Problem {
        kind,
        a,
        mass: options.mass,
        solve: options.solve,
        sigma: options.sigma.unwrap_or(Complex { re: 0.0, im: 0.0 }),
        part: options.part,
    };
    with_field!(dtype_of(a)?, T => solve_problem::<T>(&problem, n, k, ncv, symmetric, &options))
}

/// `scipy.sparse.linalg.eigsh`: `k` eigenvalues and eigenvectors of a real symmetric or complex Hermitian `A`, or of
/// `A x = w M x` with such matrices and a positive definite `M` (positive semidefinite with a shift).
///
/// If not all `k` converge within `maxiter` restarts, `converged` is false and the result holds those that did, with
/// their vectors.
pub fn eigsh(a: &dyn LinearOperator, k: usize, options: EigenOptions<'_>) -> Result<Eigen> {
    run(a, k, true, options)
}

/// `scipy.sparse.linalg.eigs`: `k` eigenvalues and eigenvectors of a general square `A`, or of `A x = w M x` with a
/// Hermitian positive definite `M` (positive semidefinite with a shift).
///
/// If not all `k` converge within `maxiter` restarts, `converged` is false and the result holds those that did.
pub fn eigs(a: &dyn LinearOperator, k: usize, options: EigenOptions<'_>) -> Result<Eigen> {
    run(a, k, false, options)
}
