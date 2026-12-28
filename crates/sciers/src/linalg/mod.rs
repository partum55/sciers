//! Linear algebra: `scipy.linalg` on [`numers::Array`].
//!
//! Functions take single matrices and stacks of them (`(..., m, n)`), and broadcast the leading
//! axes. They compute in the precision they are given: `f32`, `f64` and complex numbers of them.
//! Integers and booleans are computed as `f64`, `f16` as `f32`.
//!
//! Infinities and NaNs in the input are not looked for, and spread into the results. Call
//! [`check_finite`] first to refuse them, as SciPy does by default.
//!
//! ```
//! use sciers::{Array, linalg};
//! use sciers::linalg::Trans;
//!
//! // Factor once, solve many times.
//! let a = Array::from_vec(vec![4.0_f64, 3.0, 6.0, 3.0], &[2, 2])?;
//! let f = linalg::lu_factor(&a)?;
//! let b = Array::from_vec(vec![10.0_f64, 12.0], &[2])?;
//! let x = linalg::lu_solve(&f.lu, &f.piv, &b, Trans::No)?.to_vec::<f64>().unwrap();
//! assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 2.0).abs() < 1e-14);
//! # Ok::<(), sciers::Error>(())
//! ```

pub mod blas;
pub(crate) mod decomp;
mod expm;
pub(crate) mod factor;
pub mod interpolative;
pub mod lapack;
mod schur;
mod structured;

use faer::{Mat, MatMut};
use numers::{Array, DType, Error, Result, broadcast_shapes};

use crate::field::{Field, lend, owned, push, store, view, with_field, work_dtype};
use crate::par;
pub use decomp::{
    Eig, Eigh, EighOptions, Lstsq, Problem, Qr, QrOptions, Subset, eig, eigh, eigh_with, lstsq,
    null_space, orth, pinv, pinvh, qr, qr_with, svd, svdvals,
};
pub use expm::expm;
pub use factor::Trans;
use factor::{BandLu, Factor, Failure, Lu as LuParts, identity};
pub use schur::*;
pub use structured::*;

/// What is known about a matrix (SciPy's `assume_a`). It is believed, not checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Structure {
    /// Nothing.
    General,
    /// Only the diagonal is read.
    Diagonal,
    /// Only the main diagonal and the two beside it are read.
    Tridiagonal,
    /// Zero far from the diagonal; the band is found by looking.
    Banded,
    /// Only the upper triangle is read.
    UpperTriangular,
    /// Only the lower triangle is read.
    LowerTriangular,
    /// Symmetric or Hermitian, with positive eigenvalues. One triangle is read.
    PositiveDefinite,
    /// Equal to its transpose. One triangle is read.
    Symmetric,
    /// Equal to its conjugate transpose. One triangle is read.
    Hermitian,
}

/// How [`solve_with`] and [`inv_with`] work.
#[derive(Clone, Copy, Debug, Default)]
pub struct SolveOptions {
    /// What the matrix is known to be; `None` finds out, matrix by matrix.
    pub structure: Option<Structure>,
    /// Read the lower triangle of symmetric, Hermitian and positive definite matrices, not the
    /// upper one.
    pub lower: bool,
    /// The system to solve; not used by [`inv_with`].
    pub trans: Trans,
}

/// The result of [`solve_with`] and [`inv_with`].
#[derive(Clone, Debug)]
pub struct Solution {
    /// The solution, or the inverse.
    pub x: Array,
    /// An estimate of the reciprocal condition number of each matrix, in the order of the stack.
    pub rcond: Vec<f64>,
    /// The first matrix whose `rcond` is below the precision of the dtype, so that its result
    /// may have no correct digits.
    pub ill_conditioned: Option<usize>,
}

/// The result of [`lu`]: `a[i] = (l @ u)[p[i]]`.
#[derive(Clone, Debug)]
pub struct Lu {
    /// Row indices (`int32`), of shape `(..., m)`.
    pub p: Array,
    /// Lower triangular with a unit diagonal, `(..., m, k)` with `k = min(m, n)`.
    pub l: Array,
    /// Upper triangular, `(..., k, n)`.
    pub u: Array,
}

/// The result of [`lu_factor`].
#[derive(Clone, Debug)]
pub struct LuFactor {
    /// `u` in the upper triangle, `l` without its unit diagonal below it.
    pub lu: Array,
    /// Row `i` was swapped with row `piv[i]` (`int32`), one after the other.
    pub piv: Array,
    /// The first diagonal element of `u` that is exactly 0, in the first matrix that has one:
    /// that matrix is singular.
    pub zero_pivot: Option<usize>,
}

fn shape_text(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => {
            let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
            format!("({})", dims.join(", "))
        }
    }
}

/// An error if there are infinities or NaNs in `a`.
pub fn check_finite(a: &Array) -> Result<()> {
    let mut finite = true;
    match a.dtype() {
        DType::F16 | DType::F32 | DType::F64 | DType::C64 | DType::C128 => {
            with_field!(work_dtype(&[a])?, T => {
                let a = a.astype(<<T as Field>::Item as numers::dtype::Item>::DTYPE)?;
                a.for_each_strided(|x: <T as Field>::Item| {
                    let x = T::of(x);
                    finite &= x.re().is_finite() && x.im().is_finite();
                })?;
            })
        }
        _ => {}
    }
    match finite {
        true => Ok(()),
        false => Err(Error::Value("array must not contain infs or NaNs".into())),
    }
}

/// The leading axes and the order of a stack of square matrices.
fn square(a: &Array) -> Result<(&[usize], usize)> {
    match a.shape() {
        [batch @ .., m, n] if m == n => Ok((batch, *n)),
        [_, _, ..] => Err(Error::Value(format!(
            "Expected square matrix, got a.shape={}",
            shape_text(a.shape())
        ))),
        _ => Err(Error::Value(format!(
            "Expected at least ndim=2, got a.ndim={}",
            a.ndim()
        ))),
    }
}

/// The shapes of a call that solves with an `(..., n, n)` matrix.
struct Systems {
    batch: Vec<usize>,
    count: usize,
    n: usize,
    nrhs: usize,
    vector: bool,
}

impl Systems {
    /// `b` is one vector if it has one axis, else a stack of matrices with a system per column.
    fn new(a: &Array, a_batch: &[usize], n: usize, b: &Array) -> Result<Self> {
        let (b_batch, m, nrhs, vector) = match b.shape() {
            [] => return Err(Error::Value("b must have at least one dimension".into())),
            [m] => (&[][..], *m, 1, true),
            [batch @ .., m, k] => (batch, *m, *k, false),
        };
        if m != n {
            return Err(Error::Value(format!(
                "shapes of a {} and b {} are incompatible",
                shape_text(a.shape()),
                shape_text(b.shape())
            )));
        }
        let batch = broadcast_shapes(a_batch, b_batch)?.to_vec();
        Ok(Systems {
            count: batch.iter().product(),
            batch,
            n,
            nrhs,
            vector,
        })
    }

    fn with(&self, core: &[usize]) -> Vec<usize> {
        [&self.batch, core].concat()
    }

    /// The shape of `b` in the stack, and of `x`.
    fn b_shape(&self) -> Vec<usize> {
        match self.vector {
            true => self.with(&[self.n]),
            false => self.with(&[self.n, self.nrhs]),
        }
    }

    /// Solves every system: `f(i, x)` puts the solution of system `i` where its `b` is.
    fn solve<T: Field>(
        &self,
        b: &Array,
        mut f: impl FnMut(usize, MatMut<'_, T>) -> Result<()>,
    ) -> Result<Array> {
        let shape = self.b_shape();
        // One vector goes to every matrix of the stack.
        let b = lend::<T>(b, &shape)?;
        let size = self.n * self.nrhs;
        let mut out = Vec::with_capacity(b.len());
        if size > 0 {
            for i in 0..self.count {
                let mut x = owned(view(&b[i * size..][..size], self.n, self.nrhs));
                f(i, x.as_mut())?;
                push(&mut out, x.as_ref());
            }
        }
        store(out, &shape)
    }
}

fn failure(f: Failure, slice: usize) -> Error {
    match f {
        Failure::Singular => Error::LinAlg(format!(
            "A singular matrix detected: slice(s) [{slice}] are singular."
        )),
        Failure::NotPositiveDefinite => Error::LinAlg(format!(
            "A matrix that is not positive definite detected: slice {slice}."
        )),
    }
}

/// `scipy.linalg.solve(a, b)`: the `x` with `a @ x = b`.
///
/// The structure of each matrix is found first, and diagonal, triangular, banded and positive
/// definite ones are solved in fewer steps. Use [`solve_with`] to say what is known, or to learn
/// how well-conditioned the matrix is.
pub fn solve(a: &Array, b: &Array) -> Result<Array> {
    solve_with(a, b, SolveOptions::default()).map(|s| s.x)
}

/// [`solve`] with options, and with estimates of the condition numbers.
pub fn solve_with(a: &Array, b: &Array, options: SolveOptions) -> Result<Solution> {
    let (a_batch, n) = square(a)?;
    let sys = Systems::new(a, a_batch, n, b)?;
    with_field!(work_dtype(&[a, b])?, T => {
        // A matrix that is used for several right-hand sides is factored for each.
        let av = lend::<T>(a, &sys.with(&[n, n]))?;
        let mut rcond = Vec::new();
        let x = par::with(n, |par| {
            sys.solve::<T>(b, |i, x| {
                let a = view(&av[i * n * n..][..n * n], n, n);
                let (f, norm) =
                    Factor::new(a, options.structure, options.lower, par).map_err(|e| failure(e, i))?;
                rcond.push(f.rcond(n, norm));
                f.solve(options.trans, x, par);
                Ok(())
            })
        })?;
        Ok(solution::<T>(x, rcond))
    })
}

fn solution<T: Field>(x: Array, rcond: Vec<f64>) -> Solution {
    Solution {
        x,
        ill_conditioned: rcond.iter().position(|&r| r < T::EPS),
        rcond,
    }
}

/// `scipy.linalg.inv`: the inverse of a square matrix, or of each in a stack.
pub fn inv(a: &Array) -> Result<Array> {
    inv_with(a, SolveOptions::default()).map(|s| s.x)
}

/// [`inv`] with options, and with estimates of the condition numbers.
pub fn inv_with(a: &Array, options: SolveOptions) -> Result<Solution> {
    let (_, n) = square(a)?;
    with_field!(work_dtype(&[a])?, T => {
        let av = lend::<T>(a, a.shape())?;
        let mut rcond = Vec::new();
        let mut out = Vec::with_capacity(av.len());
        if n > 0 {
            par::with(n, |par| {
                for (i, a) in av.chunks_exact(n * n).enumerate() {
                    let (f, norm) = Factor::new(view(a, n, n), options.structure, options.lower, par)
                        .map_err(|e| failure(e, i))?;
                    rcond.push(f.rcond(n, norm));
                    let mut x = identity::<T>(n);
                    f.solve(Trans::No, x.as_mut(), par);
                    push(&mut out, x.as_ref());
                }
                Ok(())
            })?;
        }
        Ok(solution::<T>(store(out, a.shape())?, rcond))
    })
}

/// `scipy.linalg.det`: the determinant of a square matrix, or of each in a stack, in double
/// precision.
pub fn det(a: &Array) -> Result<Array> {
    let (batch, n) = square(a)?;
    let count = batch.iter().product();
    with_field!(work_dtype(&[a])?, T => {
        type W = <T as Field>::Wide;
        if n == 0 {
            return store(vec![<W as Field>::one(); count], batch);
        }
        let av = lend::<T>(a, a.shape())?;
        let dets = par::with(n, |par| {
            av.chunks_exact(n * n)
                .map(|a| {
                    let f = LuParts::new(view(a, n, n), par);
                    let zero = <W as Field>::parts(0.0, 0.0);
                    // Of a singular matrix it is 0, also where the other pivots overflow.
                    if (0..n).any(|k| f.lu[(k, k)].widen() == zero) {
                        return zero;
                    }
                    let sign = if f.odd { -<W as Field>::one() } else { <W as Field>::one() };
                    (0..n).fold(sign, |d, k| d * f.lu[(k, k)].widen())
                })
                .collect()
        });
        store::<W>(dets, batch)
    })
}

/// The leading axes, the rows and the columns of a stack of matrices.
fn matrices(a: &Array) -> Result<(&[usize], usize, usize)> {
    match a.shape() {
        [batch @ .., m, n] => Ok((batch, *m, *n)),
        _ => Err(Error::Value(
            "The input array must be at least two-dimensional.".into(),
        )),
    }
}

/// Row numbers as the `int32` that SciPy gives.
fn index_array(rows: Vec<i32>, batch: &[usize], n: usize) -> Result<Array> {
    Array::from_vec(rows, &[batch, &[n]].concat())
}

fn index(i: usize) -> i32 {
    i32::try_from(i).expect("no matrix has 2^31 rows")
}

/// `scipy.linalg.lu(a, p_indices=True)`: the factors of a matrix, or of each in a stack, with
/// partial pivoting.
pub fn lu(a: &Array) -> Result<Lu> {
    let (batch, m, n) = matrices(a)?;
    let k = m.min(n);
    with_field!(work_dtype(&[a])?, T => {
        let av = lend::<T>(a, a.shape())?;
        let (mut p, mut l, mut u) = (Vec::new(), Vec::new(), Vec::new());
        par::with(k, |par| {
            for a in av.chunks_exact((m * n).max(1)) {
                let f = LuParts::new(view(a, m, n), par);
                let start = p.len();
                p.resize(start + m, 0);
                for (i, &r) in f.rows.iter().enumerate() {
                    p[start + r] = index(i);
                }
                let lower = Mat::from_fn(m, k, |i, j| match i.cmp(&j) {
                    std::cmp::Ordering::Less => T::zero(),
                    std::cmp::Ordering::Equal => T::one(),
                    std::cmp::Ordering::Greater => f.lu[(i, j)],
                });
                push(&mut l, lower.as_ref());
                let upper = Mat::from_fn(k, n, |i, j| if i > j { T::zero() } else { f.lu[(i, j)] });
                push(&mut u, upper.as_ref());
            }
        });
        if k == 0 {
            // Nothing to factor: `l` or `u` may still have rows of nothing.
            let count: usize = batch.iter().product();
            p = (0..count).flat_map(|_| (0..m).map(index)).collect();
        }
        Ok(Lu {
            p: index_array(p, batch, m)?,
            l: store(l, &[batch, &[m, k]].concat())?,
            u: store(u, &[batch, &[k, n]].concat())?,
        })
    })
}

/// `scipy.linalg.lu_factor`: the factors of a matrix, or of each in a stack, packed for
/// [`lu_solve`].
pub fn lu_factor(a: &Array) -> Result<LuFactor> {
    let (batch, m, n) = matrices(a)?;
    let k = m.min(n);
    with_field!(work_dtype(&[a])?, T => {
        let av = lend::<T>(a, a.shape())?;
        let (mut lu, mut piv) = (Vec::with_capacity(av.len()), Vec::new());
        let mut zero_pivot = None;
        par::with(k, |par| {
            for a in av.chunks_exact((m * n).max(1)) {
                let f = LuParts::new(view(a, m, n), par);
                zero_pivot = zero_pivot.or(f.zero_pivot());
                // The swaps that lead to the order of the rows. `now[i]` is the row at `i` after
                // the swaps so far, `place[r]` is where row `r` is.
                let mut now: Vec<usize> = (0..m).collect();
                let mut place = now.clone();
                for i in 0..k {
                    let (row, at) = (now[i], place[f.rows[i]]);
                    piv.push(index(at));
                    now.swap(i, at);
                    place[row] = at;
                    place[f.rows[i]] = i;
                }
                push(&mut lu, f.lu.as_ref());
            }
        });
        Ok(LuFactor {
            lu: store(lu, a.shape())?,
            piv: index_array(piv, batch, k)?,
            zero_pivot,
        })
    })
}

/// `scipy.linalg.lu_solve`: solves with the factors that [`lu_factor`] gave.
pub fn lu_solve(lu: &Array, piv: &Array, b: &Array, trans: Trans) -> Result<Array> {
    let (a_batch, n) = square(lu)?;
    let sys = Systems::new(lu, a_batch, n, b)?;
    if piv.shape() != &lu.shape()[..lu.ndim() - 1] {
        return Err(Error::Value(format!(
            "Shapes of lu {} and piv {} are incompatible",
            shape_text(lu.shape()),
            shape_text(piv.shape())
        )));
    }
    if !piv.dtype().is_integer() {
        return Err(Error::Type("piv must hold integers".into()));
    }
    let piv = piv
        .astype(DType::I64)?
        .broadcast_to(&sys.with(&[n]))?
        .to_vec::<i64>()
        .expect("cast to this dtype");
    with_field!(work_dtype(&[lu, b])?, T => {
        let luv = lend::<T>(lu, &sys.with(&[n, n]))?;
        par::with(n, |par| {
            sys.solve::<T>(b, |i, x| {
                let mut rows: Vec<usize> = (0..n).collect();
                for (k, &p) in piv[i * n..][..n].iter().enumerate() {
                    match usize::try_from(p) {
                        Ok(p) if p < n => rows.swap(k, p),
                        _ => return Err(Error::Value(format!("piv has {p}, which is no row"))),
                    }
                }
                let lu = owned(view(&luv[i * n * n..][..n * n], n, n));
                LuParts { lu, rows, odd: false }.solve(trans, x, par);
                Ok(())
            })
        })
    })
}

/// `scipy.linalg.solve_triangular`: solves with a triangular matrix, whose other triangle is not
/// read. With `unit_diagonal`, neither is the diagonal, which is taken to be 1.
pub fn solve_triangular(
    a: &Array,
    b: &Array,
    trans: Trans,
    lower: bool,
    unit_diagonal: bool,
) -> Result<Array> {
    let (a_batch, n) = square(a)?;
    let sys = Systems::new(a, a_batch, n, b)?;
    with_field!(work_dtype(&[a, b])?, T => {
        let av = lend::<T>(a, &sys.with(&[n, n]))?;
        par::with(n, |par| {
            sys.solve::<T>(b, |i, x| {
                let a = view(&av[i * n * n..][..n * n], n, n);
                if let Some(k) = (0..n).find(|&k| !unit_diagonal && a[(k, k)] == T::zero()) {
                    return Err(Error::LinAlg(format!(
                        "singular matrix: resolution failed at diagonal {k}"
                    )));
                }
                factor::solve_triangular(a, lower, unit_diagonal, trans, x, par);
                Ok(())
            })
        })
    })
}

/// `scipy.linalg.solve_banded((kl, ku), ab, b)`: solves with a matrix that has `kl` diagonals
/// below the main one and `ku` above, held as `ab[ku + i - j, j] = a[i, j]`.
pub fn solve_banded((kl, ku): (usize, usize), ab: &Array, b: &Array) -> Result<Array> {
    let (ab_batch, rows, n) = matrices(ab)?;
    if kl.checked_add(ku).and_then(|s| s.checked_add(1)) != Some(rows) {
        return Err(Error::Value(format!(
            "invalid values for the number of lower and upper diagonals: l+u+1 ({}) does not \
             equal ab.shape[0] ({rows})",
            kl as u128 + ku as u128 + 1
        )));
    }
    if b.ndim() > 0 && b.shape()[b.ndim().saturating_sub(2)] != n {
        return Err(Error::Value(
            "shapes of ab and b are not compatible.".into(),
        ));
    }
    let sys = Systems::new(ab, ab_batch, n, b)?;
    with_field!(work_dtype(&[ab, b])?, T => {
        let abv = lend::<T>(ab, &sys.with(&[rows, n]))?;
        sys.solve::<T>(b, |i, x| {
            let ab = view(&abv[i * rows * n..][..rows * n], rows, n);
            if (kl, ku) == (1, 1) {
                let row = |i: usize, from: usize| -> Vec<T> {
                    let row = &abv[(i * rows + from) * n..][..n];
                    let skip = usize::from(from == 0);
                    row[skip..].iter().copied().chain((0..skip).map(|_| T::zero())).collect()
                };
                return factor::solve_tridiagonal(row(i, 2), row(i, 1), row(i, 0), x)
                    .map_err(|_| Error::LinAlg("singular matrix".into()));
            }
            // Diagonals that lie outside the matrix hold nothing.
            BandLu::new(n, kl.min(n - 1), ku.min(n - 1), |i, j| ab[(ku + i - j, j)])
                .map_err(|_| Error::LinAlg("singular matrix".into()))?
                .solve(Trans::No, x);
            Ok(())
        })
    })
}

/// The Cholesky factor of each matrix of `a`, read from one triangle. The other triangle of
/// the result is 0 if `clean`, else that of `a`.
fn cholesky_of(a: &Array, lower: bool, clean: bool) -> Result<Array> {
    let (_, n) = square(a)?;
    with_field!(work_dtype(&[a])?, T => {
        let av = lend::<T>(a, a.shape())?;
        let mut out = Vec::with_capacity(av.len());
        par::with(n, |par| {
            for (s, a) in av.chunks_exact((n * n).max(1)).enumerate() {
                let failed = |k| {
                    Error::LinAlg(format!(
                        "{k}-th leading minor of the array is not positive definite (slice {s})"
                    ))
                };
                let start = out.len();
                if lower {
                    let l = factor::cholesky(owned(view(a, n, n)), par).map_err(failed)?;
                    push(&mut out, l.as_ref());
                } else {
                    // Column by column this is the transpose, whose factor is that of `u`.
                    out.extend_from_slice(a);
                    let l = MatMut::from_column_major_slice_mut(&mut out[start..], n, n);
                    factor::cholesky_in_place(l, par).map_err(failed)?;
                }
                for (i, (c, a)) in (out[start..].chunks_exact_mut(n))
                    .zip(a.chunks_exact(n))
                    .enumerate()
                {
                    let other = if lower { i + 1..n } else { 0..i };
                    if clean {
                        c[other].fill(T::zero());
                    } else {
                        c[other.clone()].copy_from_slice(&a[other]);
                    }
                }
            }
            Ok(())
        })?;
        store(out, a.shape())
    })
}

/// `scipy.linalg.cholesky`: the `l` with `a = l @ l.conj().T`, or the `u` with
/// `a = u.conj().T @ u` unless `lower`, of a positive definite matrix or of each in a stack. Only
/// that triangle of `a` is read.
pub fn cholesky(a: &Array, lower: bool) -> Result<Array> {
    cholesky_of(a, lower, true)
}

/// `scipy.linalg.cho_factor`: as [`cholesky`], but the other triangle of the result holds what
/// `a` holds there, for use with [`cho_solve`].
pub fn cho_factor(a: &Array, lower: bool) -> Result<Array> {
    cholesky_of(a, lower, false)
}

/// `scipy.linalg.cho_solve`: solves with the factor `c` that [`cholesky`] or [`cho_factor`] gave
/// for the same `lower`.
pub fn cho_solve(c: &Array, lower: bool, b: &Array) -> Result<Array> {
    let (c_batch, n) = square(c)?;
    let sys = Systems::new(c, c_batch, n, b)?;
    with_field!(work_dtype(&[c, b])?, T => {
        let cv = lend::<T>(c, &sys.with(&[n, n]))?;
        par::with(n, |par| {
            sys.solve::<T>(b, |i, mut x| {
                let c = view(&cv[i * n * n..][..n * n], n, n);
                let order = if lower { [Trans::No, Trans::Adjoint] } else { [Trans::Adjoint, Trans::No] };
                for trans in order {
                    factor::solve_triangular(c, lower, false, trans, x.as_mut(), par);
                }
                Ok(())
            })
        })
    })
}
