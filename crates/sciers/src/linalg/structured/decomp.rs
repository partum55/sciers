//! Banded and tridiagonal eigenproblems and more factorizations.
//!
//! All written from the mathematics:
//! - [`eigh_tridiagonal`] finds a subset of the eigenvalues by bisection with Sturm sequences, and
//!   their eigenvectors by inverse iteration (Golub & Van Loan, "Matrix Computations", 8.4).
//! - [`ldl`] is the Bunch-Kaufman factorization with partial pivoting (Golub & Van Loan 4.4).
//! - [`cossin`] takes the singular value decompositions of the blocks, and splits the cosines
//!   at `1 / sqrt(2)` so that small sines come out accurately (C. Van Loan, "Computing the CS and
//!   the generalized singular value decompositions", Numer. Math. 46, 1985).
//! - [`matrix_balance`] is Parlett and Reinsch's balancing with the 2-norms of rows and columns,
//!   as described by James, Langou and Lowery, "On matrix balancing and eigenvector accuracy",
//!   2014.

use faer::diag::{DiagMut, DiagRef};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self, ComputeEigenvectors};
use faer::{Mat, MatMut, Par};
use numers::ufunc::{self, Arg, Ufunc};
use numers::{Array, DType, Error, Order, Result};

use super::update::givens;
use super::{adjoint, dims, invalid, length, matrix, product};
use crate::field::{Field, load, push, store, with_field, work_dtype};
use crate::linalg::decomp::{Vectors, qr_one, svd_one};
use crate::linalg::factor::{BandLu, Trans};
use crate::linalg::{Eigh, EighOptions, QrOptions, Subset, eigh_with, orth, qr_with, svd, svdvals};
use crate::par;

/// The array of a matrix.
fn array<T: Field>(m: &Mat<T>) -> Result<Array> {
    let mut data = Vec::with_capacity(m.nrows() * m.ncols());
    push(&mut data, m.as_ref());
    store(data, &[m.nrows(), m.ncols()])
}

/// `scipy.linalg.eig_banded`: the ascending eigenvalues, and the eigenvectors if `vectors`, of a
/// Hermitian band matrix, held as `a_band[i - j, j] = a[i, j]` if `lower`, else
/// `a_band[u + i - j, j] = a[i, j]`.
///
/// The eigenvalues of a narrow band alone come from its reduction to a tridiagonal matrix.
/// Otherwise the band is filled into a whole matrix, which takes the time and memory of
/// [`eigh`](crate::linalg::eigh).
// ponytail: dense eigenvectors, accumulate the rotations of the reduction if memory matters.
pub fn eig_banded(a_band: &Array, lower: bool, vectors: bool, subset: Subset) -> Result<Eigh> {
    let (rows, n) = dims(a_band)?;
    if rows == 0 {
        return Err(invalid("a_band needs at least one row"));
    }
    if !vectors && 4 * (rows - 1) < n {
        let (d, e) = with_field!(work_dtype(&[a_band])?, T => {
            let band = load::<T>(a_band, a_band.shape())?;
            reduced(&band, rows, n, lower)
        });
        let dtype = match work_dtype(&[a_band])? {
            DType::F32 | DType::C64 => DType::F32,
            _ => DType::F64,
        };
        let d = Array::from_vec(d, &[n])?.astype(dtype)?;
        let e = Array::from_vec(e, &[n - 1])?.astype(dtype)?;
        return eigh_tridiagonal(&d, &e, false, subset);
    }
    let full = with_field!(work_dtype(&[a_band])?, T => {
        let band = load::<T>(a_band, a_band.shape())?;
        let mut a = vec![T::zero(); n * n];
        for j in 0..n {
            for i in 0..rows.min(n - j) {
                let x = match lower {
                    true => band[i * n + j],
                    false => band[(rows - 1 - i) * n + j + i].conj(),
                };
                let x = if i == 0 { T::parts(x.re(), 0.0) } else { x };
                a[(j + i) * n + j] = x;
                a[j * n + j + i] = x.conj();
            }
        }
        store(a, &[n, n])
    })?;
    let options = EighOptions {
        values_only: !vectors,
        subset,
        ..Default::default()
    };
    eigh_with(&full, None, options)
}

/// The diagonal, and the moduli of the elements beside it, of a tridiagonal matrix with the
/// eigenvalues of a Hermitian band matrix, by Givens rotations (H. R. Schwarz, "Tridiagonalization
/// of a symmetric band matrix", Numer. Math. 12, 1968).
fn reduced<T: Field>(band: &[T], rows: usize, n: usize, lower: bool) -> (Vec<f64>, Vec<f64>) {
    let b = rows - 1;
    // `a[i, j]` with `i >= j` is `w[j * width + i - j]`; one diagonal more holds the bulge.
    let width = b + 2;
    let mut w = vec![T::zero(); width * n];
    for j in 0..n {
        for i in 0..rows.min(n - j) {
            w[j * width + i] = match lower {
                true => band[i * n + j],
                false => band[(b - i) * n + j + i].conj(),
            };
        }
        w[j * width] = T::parts(w[j * width].re(), 0.0);
    }
    for column in 0..n.saturating_sub(2) {
        for distance in (2..=b.min(n - 1 - column)).rev() {
            // Zeroes `a[p, k]`, and then what that puts below the band, further down each time.
            let (mut p, mut k) = (column + distance, column);
            while p < n {
                let q = p - 1;
                let at = |i: usize, j: usize| j * width + i - j;
                let (c, s, d) = givens(w[at(q, k)], w[at(p, k)]);
                if s != T::zero() {
                    let c = T::parts(c, 0.0);
                    (w[at(q, k)], w[at(p, k)]) = (d, T::zero());
                    for j in k + 1..q {
                        let (x, y) = (w[at(q, j)], w[at(p, j)]);
                        (w[at(q, j)], w[at(p, j)]) = (c * x + s * y, c * y - s.conj() * x);
                    }
                    let (x, z, y) = (w[at(q, q)], w[at(p, q)], w[at(p, p)]);
                    // The rows of the block of order 2 rotated, then its columns.
                    let (top, right) = (c * x + s * z, c * z.conj() + s * y);
                    let (left, bottom) = (c * z - s.conj() * x, c * y - s.conj() * z.conj());
                    w[at(q, q)] = T::parts((c * top + s.conj() * right).re(), 0.0);
                    w[at(p, p)] = T::parts((c * bottom - s * left).re(), 0.0);
                    w[at(p, q)] = c * left + s.conj() * bottom;
                    for i in p + 1..n.min(p + b + 1) {
                        let (x, y) = (w[at(i, q)], w[at(i, p)]);
                        (w[at(i, q)], w[at(i, p)]) = (c * x + s.conj() * y, c * y - s * x);
                    }
                }
                (p, k) = (p + b, q);
            }
        }
    }
    let d = (0..n).map(|j| w[j * width].re()).collect();
    let e = (1..n)
        .map(|j| match b {
            0 => 0.0,
            _ => w[(j - 1) * width + 1].modulus(),
        })
        .collect();
    (d, e)
}

/// A symmetric tridiagonal matrix, scaled so that its largest element is near 1.
pub(in crate::linalg) struct Tridiagonal {
    pub d: Vec<f64>,
    pub e: Vec<f64>,
}

impl Tridiagonal {
    /// The number of eigenvalues up to `x`: the negative terms of the Sturm sequence.
    pub fn count(&self, x: f64) -> usize {
        let tiny = f64::EPSILON * f64::EPSILON;
        let (mut q, mut count) = (1.0, 0);
        for (i, &d) in self.d.iter().enumerate() {
            let e = if i == 0 { 0.0 } else { self.e[i - 1] };
            q = d - x - e * e / q;
            if q.abs() < tiny {
                q = -tiny;
            }
            count += usize::from(q <= 0.0);
        }
        count
    }

    /// Bounds on every eigenvalue, by Gershgorin's circles.
    fn bounds(&self) -> (f64, f64) {
        let n = self.d.len();
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..n {
            let left = if i == 0 { 0.0 } else { self.e[i - 1].abs() };
            let right = if i + 1 == n { 0.0 } else { self.e[i].abs() };
            low = low.min(self.d[i] - left - right);
            high = high.max(self.d[i] + left + right);
        }
        let margin = 2.0 * f64::EPSILON * low.abs().max(high.abs()) + f64::MIN_POSITIVE;
        (low - margin, high + margin)
    }

    /// The eigenvalues number `from` to `to - 1` in ascending order.
    pub fn values(&self, from: usize, to: usize) -> Vec<f64> {
        let (low, high) = self.bounds();
        let size = low.abs().max(high.abs());
        (from..to)
            .map(|k| {
                let (mut low, mut high) = (low, high);
                while high - low > 2.0 * f64::EPSILON * size {
                    let mid = 0.5 * (low + high);
                    if mid <= low || mid >= high {
                        break;
                    }
                    match self.count(mid) > k {
                        true => high = mid,
                        false => low = mid,
                    }
                }
                0.5 * (low + high)
            })
            .collect()
    }

    /// The eigenvectors, in columns, of the ascending eigenvalues `w`, by inverse iteration.
    pub fn vectors(&self, w: &[f64]) -> Mat<f64> {
        let n = self.d.len();
        let (low, high) = self.bounds();
        let size = low.abs().max(high.abs()).max(f64::MIN_POSITIVE);
        let mut v = Mat::<f64>::zeros(n, w.len());
        let (mut first, mut last) = (0, f64::NEG_INFINITY);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for (k, &value) in w.iter().enumerate() {
            // Eigenvalues this close share a subspace, in which the vectors must be told apart.
            if k == 0 || value - w[k - 1] > 1e-3 * size {
                first = k;
            }
            let mut shift = value.max(last + 4.0 * f64::EPSILON * size);
            last = shift;
            let lu = loop {
                let lu =
                    BandLu::<f64>::new(n, 1.min(n - 1), 1.min(n - 1), |i, j| match i.cmp(&j) {
                        std::cmp::Ordering::Equal => self.d[i] - shift,
                        _ => self.e[i.min(j)],
                    });
                match lu {
                    Ok(lu) => break lu,
                    Err(_) => shift += 2.0 * f64::EPSILON * size,
                }
            };
            let mut x: Vec<f64> = (0..n)
                .map(|_| {
                    // xorshift: any start that is not orthogonal to the vector will do.
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
                })
                .collect();
            for _ in 0..3 {
                lu.solve(Trans::No, MatMut::from_column_major_slice_mut(&mut x, n, 1));
                for _ in 0..2 {
                    let top = x.iter().fold(0.0f64, |a, b| a.max(b.abs()));
                    x.iter_mut().for_each(|x| *x /= top);
                    for j in first..k {
                        let col = v.col_as_slice(j);
                        let dot: f64 = col.iter().zip(&x).map(|(a, b)| a * b).sum();
                        x.iter_mut().zip(col).for_each(|(x, a)| *x -= dot * a);
                    }
                }
                let norm = x.iter().map(|x| x * x).sum::<f64>().sqrt();
                x.iter_mut().for_each(|x| *x /= norm);
            }
            // LAPACK's choice of sign: the largest component is positive.
            if x.iter()
                .fold(0.0f64, |a, &b| if b.abs() > a.abs() { b } else { a })
                < 0.0
            {
                x.iter_mut().for_each(|x| *x = -*x);
            }
            v.col_as_slice_mut(k).copy_from_slice(&x);
        }
        v
    }
}

/// All eigenvalues of the tridiagonal matrix, and its eigenvectors if `vectors`, by faer's QR
/// algorithm or divide and conquer.
fn whole_tridiagonal<T: Field>(
    d: &[T],
    e: &[T],
    vectors: bool,
    par: Par,
) -> Result<(Vec<T>, Option<Mat<T>>)> {
    let n = d.len();
    let mut w = vec![T::zero(); n];
    // `faer` finds the vectors too faster than the values alone, so up to an order whose vectors
    // take little memory it is asked for both.
    let both = vectors || n <= 2000;
    let mut v = both.then(|| Mat::<T>::zeros(n, n));
    let job = if both {
        ComputeEigenvectors::Yes
    } else {
        ComputeEigenvectors::No
    };
    let mut off = e.to_vec();
    off.push(T::zero());
    // The work space of the dense problem holds that of the tridiagonal one.
    let mut mem = MemBuffer::new(evd::self_adjoint_evd_scratch::<T>(
        n,
        job,
        par,
        Default::default(),
    ));
    evd::tridiagonal_self_adjoint_evd(
        DiagRef::from_slice(d),
        DiagRef::from_slice(&off),
        DiagMut::from_slice_mut(&mut w),
        v.as_mut().map(|v| v.as_mut()),
        par,
        MemStack::new(&mut mem),
        Default::default(),
    )
    .map_err(|_| Error::LinAlg("Eigenvalues did not converge".into()))?;
    Ok((w, v.filter(|_| vectors)))
}

/// `scipy.linalg.eigh_tridiagonal`: the ascending eigenvalues, and the eigenvectors if `vectors`,
/// of the real symmetric tridiagonal matrix with the diagonal `d` and the one beside it `e`.
pub fn eigh_tridiagonal(d: &Array, e: &Array, vectors: bool, subset: Subset) -> Result<Eigh> {
    let n = length(d)?;
    if n != length(e)? + 1 {
        return Err(invalid(&format!(
            "d ({n}) must have one more element than e ({})",
            length(e)?
        )));
    }
    let dtype = work_dtype(&[d, e])?;
    if dtype.is_complex() {
        return Err(Error::Type("Only real arrays currently supported".into()));
    }
    let single = dtype == DType::F32;
    let mut d = load::<f64>(d, d.shape())?;
    let mut e = load::<f64>(e, e.shape())?;
    let big = d.iter().chain(&e).fold(0.0f64, |a, &b| a.max(b.abs()));
    if !d.iter().chain(&e).all(|x| x.is_finite()) {
        return Err(invalid("array must not contain infs or NaNs"));
    }
    // A power of 2 near the largest element, so that squares of elements are numbers.
    let scale = match big == 0.0 {
        true => 1.0,
        false => 2f64.powi(big.log2().floor().clamp(-1000.0, 1000.0) as i32),
    };
    d.iter_mut().chain(&mut e).for_each(|x| *x /= scale);
    let t = Tridiagonal { d, e };
    let range = match subset {
        Subset::All => None,
        Subset::Index(lo, hi) => {
            if lo > hi || hi >= n {
                return Err(invalid("select_range out of bounds"));
            }
            Some((lo, hi + 1))
        }
        Subset::Value(lo, hi) => {
            let from = t.count(lo / scale);
            Some((from, t.count(hi / scale).max(from)))
        }
    };
    let (mut w, v) = match range {
        None => par::with(n, |par| whole_tridiagonal::<f64>(&t.d, &t.e, vectors, par))?,
        Some((from, to)) => {
            let w = t.values(from, to);
            let v = vectors.then(|| t.vectors(&w));
            (w, v)
        }
    };
    w.iter_mut().for_each(|x| *x *= scale);
    let count = w.len();
    let w = Array::from_vec(w, &[count])?;
    let v = v.as_ref().map(array).transpose()?;
    if !single {
        return Ok(Eigh { w, v });
    }
    Ok(Eigh {
        w: w.astype(DType::F32)?,
        v: v.map(|v| v.astype(DType::F32)).transpose()?,
    })
}

/// The result of [`ldl`]: `a = lu @ d @ lu.conj().T` (`lu.T` if not Hermitian), and `lu[perm]`
/// is triangular.
#[derive(Clone, Debug)]
pub struct Ldl {
    pub lu: Array,
    /// Block diagonal, with blocks of order 1 and 2.
    pub d: Array,
    /// Row indices (`int64`).
    pub perm: Array,
}

/// Factors `P a P^T = l d l^H` in place, from and into the lower triangle of `a`: the diagonal
/// blocks of `d`, and `l` without its unit diagonal below them. Returns the blocks' sizes (2 at
/// the first column of a block of order 2, 0 at its second) and the row of `a` at each row.
fn bunch_kaufman<T: Field>(a: &mut Mat<T>, hermitian: bool) -> (Vec<u8>, Vec<usize>) {
    let n = a.nrows();
    let conj = |x: T| if hermitian { x.conj() } else { x };
    let real = |x: T| if hermitian { T::parts(x.re(), 0.0) } else { x };
    let size = |x: T| x.re().abs() + x.im().abs();
    let alpha = (1.0 + 17f64.sqrt()) / 8.0;
    let mut blocks = vec![1u8; n];
    let mut perm: Vec<usize> = (0..n).collect();
    let mut k = 0;
    while k < n {
        a[(k, k)] = real(a[(k, k)]);
        let diag = size(a[(k, k)]);
        let (mut col_max, mut at) = (0.0, k);
        for i in k + 1..n {
            if size(a[(i, k)]) > col_max {
                (col_max, at) = (size(a[(i, k)]), i);
            }
        }
        let mut pivot = k;
        let mut two = false;
        if col_max > 0.0 && diag < alpha * col_max {
            let row = (k..at).map(|j| size(a[(at, j)]));
            let column = (at + 1..n).map(|i| size(a[(i, at)]));
            let row_max = row.chain(column).fold(0.0f64, f64::max);
            if diag >= alpha * col_max * (col_max / row_max) {
            } else if size(real(a[(at, at)])) >= alpha * row_max {
                pivot = at;
            } else {
                pivot = at;
                two = true;
            }
        }
        // Swap rows and columns `to` and `pivot` of the matrix, and the rows of `l`.
        let to = k + usize::from(two);
        if pivot != to {
            for j in 0..k {
                let x = a[(to, j)];
                a[(to, j)] = a[(pivot, j)];
                a[(pivot, j)] = x;
            }
            for i in pivot + 1..n {
                let x = a[(i, to)];
                a[(i, to)] = a[(i, pivot)];
                a[(i, pivot)] = x;
            }
            for j in to + 1..pivot {
                let x = conj(a[(j, to)]);
                a[(j, to)] = conj(a[(pivot, j)]);
                a[(pivot, j)] = x;
            }
            a[(pivot, to)] = conj(a[(pivot, to)]);
            let x = a[(to, to)];
            a[(to, to)] = real(a[(pivot, pivot)]);
            a[(pivot, pivot)] = real(x);
            if two {
                let x = a[(to, k)];
                a[(to, k)] = a[(pivot, k)];
                a[(pivot, k)] = x;
            }
            perm.swap(to, pivot);
        }
        if !two {
            let d = real(a[(k, k)]);
            if d != T::zero() {
                let w: Vec<T> = a.col_as_slice(k)[k + 1..].to_vec();
                let inverse = T::one().over(d);
                for x in &mut a.col_as_slice_mut(k)[k + 1..] {
                    *x *= inverse;
                }
                for j in k + 1..n {
                    let f = conj(w[j - k - 1]) * inverse;
                    for (x, &w) in a.col_as_slice_mut(j)[j..].iter_mut().zip(&w[j - k - 1..]) {
                        *x -= w * f;
                    }
                }
            }
            k += 1;
        } else {
            blocks[k] = 2;
            blocks[k + 1] = 0;
            a[(k + 1, k + 1)] = real(a[(k + 1, k + 1)]);
            // `l = w @ inv(d)`, computed through ratios that cannot overflow.
            let s = a[(k + 1, k)];
            let p = a[(k + 1, k + 1)].over(s);
            let q = a[(k, k)].over(conj(s));
            let t = T::one().over(q * p - T::one());
            let w0: Vec<T> = a.col_as_slice(k)[k + 2..].to_vec();
            let w1: Vec<T> = a.col_as_slice(k + 1)[k + 2..].to_vec();
            let (low, high) = (t.over(conj(s)), t.over(s));
            let l0: Vec<T> = w0
                .iter()
                .zip(&w1)
                .map(|(&a, &b)| (a * p - b) * low)
                .collect();
            let l1: Vec<T> = w0
                .iter()
                .zip(&w1)
                .map(|(&a, &b)| (b * q - a) * high)
                .collect();
            for j in k + 2..n {
                let i = j - k - 2;
                let (f0, f1) = (conj(w0[i]), conj(w1[i]));
                let column = &mut a.col_as_slice_mut(j)[j..];
                for (x, (&l0, &l1)) in column.iter_mut().zip(l0[i..].iter().zip(&l1[i..])) {
                    *x -= l0 * f0 + l1 * f1;
                }
            }
            a.col_as_slice_mut(k)[k + 2..].copy_from_slice(&l0);
            a.col_as_slice_mut(k + 1)[k + 2..].copy_from_slice(&l1);
            k += 2;
        }
    }
    (blocks, perm)
}

/// `scipy.linalg.ldl`: the factors of a symmetric matrix, or of a Hermitian one if `hermitian`,
/// of which the `lower` (or upper) triangle is read.
pub fn ldl(a: &Array, lower: bool, hermitian: bool) -> Result<Ldl> {
    let (m, n) = dims(a)?;
    if m != n {
        return Err(invalid("The input array \"a\" should be square."));
    }
    with_field!(work_dtype(&[a])?, T => {
        let mut a = matrix::<T>(a)?;
        // The upper triangle is the lower one of the matrix with its order reversed.
        let at = |i: usize| if lower { i } else { n - 1 - i };
        if !lower {
            a = Mat::from_fn(n, n, |i, j| a[(at(i), at(j))]);
        }
        let (blocks, order) = bunch_kaufman(&mut a, hermitian);
        let conj = |x: T| if hermitian { x.conj() } else { x };
        let mut d = Mat::<T>::zeros(n, n);
        let mut l = Mat::<T>::zeros(n, n);
        let mut k = 0;
        while k < n {
            let width = usize::from(blocks[k]);
            for j in k..k + width {
                d[(j, j)] = a[(j, j)];
                l[(j, j)] = T::one();
                for i in k + width..n {
                    l[(i, j)] = a[(i, j)];
                }
            }
            if width == 2 {
                d[(k + 1, k)] = a[(k + 1, k)];
                d[(k, k + 1)] = conj(a[(k + 1, k)]);
            }
            k += width;
        }
        let mut row = vec![0; n];
        for (i, &o) in order.iter().enumerate() {
            row[o] = i;
        }
        let lu = Mat::from_fn(n, n, |i, j| l[(row[at(i)], at(j))]);
        let d = Mat::from_fn(n, n, |i, j| d[(at(i), at(j))]);
        let perm: Vec<i64> = (0..n).map(|i| at(order[at(i)]) as i64).collect();
        Ok(Ldl {
            lu: array(&lu)?,
            d: array(&d)?,
            perm: Array::from_vec(perm, &[n])?,
        })
    })
}

/// `scipy.linalg.polar`: `(u, p)` with `u` unitary (or with orthonormal rows or columns) and `p`
/// Hermitian positive semidefinite, `a = u @ p`, or `a = p @ u` if `left`.
pub fn polar(a: &Array, left: bool) -> Result<(Array, Array)> {
    let (m, n) = dims(a)?;
    with_field!(work_dtype(&[a])?, T => {
        let a = matrix::<T>(a)?;
        par::with(m.min(n), |par| {
            let (w, s, v) = svd_one(a.as_ref(), Vectors::Thin, par)?;
            let u = product(w.as_ref(), adjoint(v.as_ref()).as_ref(), par);
            let side = if left { &w } else { &v };
            let scaled = Mat::from_fn(side.nrows(), side.ncols(), |i, j| {
                side[(i, j)] * T::parts(s[j].re(), 0.0)
            });
            let p = product(scaled.as_ref(), adjoint(side.as_ref()).as_ref(), par);
            Ok((array(&u)?, array(&p)?))
        })
    })
}

/// `scipy.linalg.rq`: `(r, q)` with `a = r @ q`, `r` upper triangular and `q` unitary. If
/// `economic`, only the last `min(m, n)` columns of `r` and rows of `q`.
pub fn rq(a: &Array, economic: bool) -> Result<(Array, Array)> {
    let (m, n) = dims(a)?;
    with_field!(work_dtype(&[a])?, T => {
        let a = matrix::<T>(a)?;
        // The QR factorization of the adjoint, with the rows of `a` in reverse order.
        let flipped = Mat::from_fn(n, m, |i, j| a[(m - 1 - j, i)].conj());
        let options = QrOptions {
            economic: economic && m < n,
            ..Default::default()
        };
        let height = if options.economic { m.min(n) } else { n };
        let (q, r, _) = par::with(m.min(n), |par| {
            qr_one(flipped.as_ref(), height, options, par)
        });
        let q = q.expect("asked for");
        let r = Mat::from_fn(m, height, |i, j| r[(height - 1 - j, m - 1 - i)].conj());
        // Of a matrix without rows, `q` is the identity, not the identity reversed.
        let q = match m {
            0 => Mat::from_fn(height, n, |i, j| if i == j { T::one() } else { T::zero() }),
            _ => Mat::from_fn(height, n, |i, j| q[(j, height - 1 - i)].conj()),
        };
        Ok((array(&r)?, array(&q)?))
    })
}

/// `scipy.linalg.qr_multiply`: the product of `q` from the QR factorization of `a` with the
/// matrix `c`, and `r` and the pivots.
///
/// It is `q @ c` if `left`, else `c @ q`, with the first `min(m, n)` columns of `q`, or all `m`
/// if `whole`. With `conjugate`, `q` is replaced by its complex conjugate.
pub fn qr_multiply(
    a: &Array,
    c: &Array,
    left: bool,
    pivoting: bool,
    conjugate: bool,
    whole: bool,
) -> Result<(Array, Array, Option<Array>)> {
    dims(a)?;
    dims(c)?;
    let options = QrOptions {
        economic: !whole,
        pivoting,
        ..Default::default()
    };
    let f = qr_with(a, options)?;
    let mut q = f.q.expect("asked for");
    if conjugate {
        q = call(Ufunc::Conjugate, &[&q])?;
    }
    let cq = match left {
        true => numers::linalg::matmul(&q, c)?,
        false => numers::linalg::matmul(c, &q)?,
    };
    let r = match whole {
        true => {
            let (m, n) = dims(a)?;
            f.r.slice(0, 0, 1, m.min(n))?.copy(Order::C)
        }
        false => f.r,
    };
    // A complex `c` with a real `q` gives a complex product.
    let cq = match c.dtype().is_complex() {
        true => cq,
        false => cq.astype(q.dtype())?,
    };
    Ok((cq, r, f.p))
}

fn call(op: Ufunc, args: &[&Array]) -> Result<Array> {
    let args: Vec<Arg> = args.iter().map(|a| Arg::Array(a)).collect();
    Ok(ufunc::call(op, &args, None)?.array)
}

/// The result of [`cossin`]: `x = diag(u1, u2) @ cs @ diag(v1h, v2h)`.
#[derive(Clone, Debug)]
pub struct Cossin {
    pub u1: Array,
    pub u2: Array,
    /// The angles, ascending.
    pub theta: Array,
    pub v1h: Array,
    pub v2h: Array,
    /// The middle factor, of cosines, sines, ones and zeros.
    pub cs: Array,
}

/// The sign of a diagonal element of `r`, 1 if it is 0.
fn phase<T: Field>(x: T) -> T {
    let size = x.modulus();
    match size > 0.0 {
        true => T::parts(x.re() / size, x.im() / size),
        false => T::one(),
    }
}

/// `scipy.linalg.cossin`: the cosine-sine decomposition of a unitary matrix given by its blocks
/// `[[x11, x12], [x21, x22]]`. With `swap_sign`, the sines of the upper right block are the
/// positive ones.
pub fn cossin(
    x11: &Array,
    x12: &Array,
    x21: &Array,
    x22: &Array,
    swap_sign: bool,
) -> Result<Cossin> {
    let (p, q) = dims(x11)?;
    let (mp, mq) = dims(x22)?;
    let m = p + mp;
    if dims(x12)? != (p, mq) || dims(x21)? != (mp, q) || m != q + mq {
        return Err(invalid("the blocks do not form a square matrix"));
    }
    let r = p.min(mp).min(q).min(mq);
    let small = p.min(q);
    let n11 = small - r;
    let n12 = p.min(mq) - r;
    let n21 = mp.min(q) - r;
    let n22 = mp.min(mq) - r;
    with_field!(work_dtype(&[x11, x12, x21, x22])?, T => {
        let negate = |mut a: Mat<T>| {
            if swap_sign {
                a = Mat::from_fn(a.nrows(), a.ncols(), |i, j| -a[(i, j)]);
            }
            a
        };
        let (x11, x22) = (matrix::<T>(x11)?, matrix::<T>(x22)?);
        let (x12, x21) = (negate(matrix::<T>(x12)?), negate(matrix::<T>(x21)?));
        par::with(m, |par| {
            let (mut u1, cosines, mut v1) = svd_one(x11.as_ref(), Vectors::Full, par)?;
            // The columns whose sines are too small to take from `x21 @ v1` alone.
            let big = cosines.iter().filter(|c| c.re() > std::f64::consts::FRAC_1_SQRT_2).count();
            let mut y = product(x21.as_ref(), v1.as_ref(), par);
            let mut c: Vec<f64> = (0..small).map(|i| cosines[i].re()).collect();
            if big > 0 {
                let b = y.as_ref().subcols(0, big).to_owned();
                let (_, _, w) = svd_one(b.as_ref(), Vectors::Full, par)?;
                // In the order of ascending sines.
                let w = Mat::from_fn(big, big, |i, j| w[(i, big - 1 - j)]);
                let turned = product(b.as_ref(), w.as_ref(), par);
                y.as_mut().subcols_mut(0, big).copy_from(&turned);
                let turned = product(v1.as_ref().subcols(0, big), w.as_ref(), par);
                v1.as_mut().subcols_mut(0, big).copy_from(&turned);
                let z = product(
                    adjoint(u1.as_ref().subcols(0, big)).as_ref(),
                    product(x11.as_ref(), v1.as_ref().subcols(0, big), par).as_ref(),
                    par,
                );
                let (qz, rz, _) = qr_one(z.as_ref(), big, Default::default(), par);
                let mut turned =
                    product(u1.as_ref().subcols(0, big), qz.expect("asked for").as_ref(), par);
                for i in 0..big {
                    let sign = phase(rz[(i, i)]);
                    turned.col_as_slice_mut(i).iter_mut().for_each(|x| *x *= sign);
                    c[i] = rz[(i, i)].modulus();
                }
                u1.as_mut().subcols_mut(0, big).copy_from(&turned);
            }
            let theta: Vec<f64> = (n11..small)
                .map(|i| {
                    let s = y.col_as_slice(i).iter().map(|x| x.modulus().powi(2)).sum::<f64>();
                    s.sqrt().atan2(c[i])
                })
                .collect();
            // `u2`: the normalized columns of `x21 @ v1` from `n11` on, the largest first, and
            // what completes them to a basis before them.
            let count = q - n11;
            let reversed = Mat::from_fn(mp, count, |i, j| y[(i, q - 1 - j)]);
            let (basis, rr, _) = qr_one(reversed.as_ref(), mp, Default::default(), par);
            let basis = basis.expect("asked for");
            let u2 = Mat::from_fn(mp, mp, |i, j| match j.checked_sub(n22) {
                Some(t) if t < count => {
                    let at = count - 1 - t;
                    basis[(i, at)] * phase(rr[(at, at)])
                }
                Some(t) => basis[(i, t)],
                None => basis[(i, count + j)],
            });
            let upper = product(adjoint(u1.as_ref()).as_ref(), x12.as_ref(), par);
            let lower = product(adjoint(u2.as_ref()).as_ref(), x22.as_ref(), par);
            let v2h = Mat::from_fn(mq, mq, |i, j| match i.checked_sub(n22) {
                None => lower[(i, j)],
                Some(t) if t < r => {
                    let (s, c) = theta[t].sin_cos();
                    lower[(n22 + t, j)] * T::parts(c, 0.0) - upper[(n11 + t, j)] * T::parts(s, 0.0)
                }
                Some(t) => -upper[(n11 + t, j)],
            });
            let mut cs = Mat::<<T as Field>::RealPart>::zeros(m, m);
            let real = |x: f64| <<T as Field>::RealPart as Field>::parts(x, 0.0);
            let sign = if swap_sign { -1.0 } else { 1.0 };
            for i in 0..n11 {
                cs[(i, i)] = real(1.0);
            }
            for (t, angle) in theta.iter().enumerate() {
                let (s, c) = angle.sin_cos();
                cs[(n11 + t, n11 + t)] = real(c);
                cs[(n11 + t, q + n22 + t)] = real(-s * sign);
                cs[(p + n22 + t, n11 + t)] = real(s * sign);
                cs[(p + n22 + t, q + n22 + t)] = real(c);
            }
            for t in 0..n12 {
                cs[(n11 + r + t, q + n22 + r + t)] = real(-sign);
            }
            for t in 0..n21 {
                cs[(p + n22 + r + t, n11 + r + t)] = real(sign);
            }
            for t in 0..n22 {
                cs[(p + t, q + t)] = real(1.0);
            }
            debug_assert!(m == 0 || n11 + r + n12 == p);
            let theta: Vec<<T as Field>::RealPart> = theta.into_iter().map(real).collect();
            Ok(Cossin {
                u1: array(&u1)?,
                u2: array(&u2)?,
                theta: store(theta, &[r])?,
                v1h: array(&adjoint(v1.as_ref()))?,
                v2h: array(&v2h)?,
                cs: array(&cs)?,
            })
        })
    })
}

/// `scipy.linalg.diagsvd`: the `m` by `n` matrix with `s` on its diagonal, where `s` has `m` or
/// `n` elements.
pub fn diagsvd(s: &Array, m: usize, n: usize) -> Result<Array> {
    let k = length(s)?;
    if (k != m && k != n) || k > m.min(n) {
        return Err(invalid("Length of s must be M or N."));
    }
    let mut out = Array::zeros(s.dtype(), &[m, n], Order::C)?;
    for i in 0..k {
        out.set_scalar(&[i, i], s.get_scalar(&[i])?)?;
    }
    Ok(out)
}

/// `scipy.linalg.subspace_angles`: the principal angles between the column spaces of `a` and `b`,
/// the largest first.
pub fn subspace_angles(a: &Array, b: &Array) -> Result<Array> {
    let (rows, _) = dims(a)?;
    let qa = orth(a, None)?;
    let (other, _) = dims(b)?;
    if rows != other {
        return Err(invalid(&format!(
            "A and B must have the same number of rows, got {rows} and {other}"
        )));
    }
    let qb = orth(b, None)?;
    let adjoint = |x: &Array| call(Ufunc::Conjugate, &[&x.t()]);
    let cross = numers::linalg::matmul(&adjoint(&qa)?, &qb)?;
    let cosines = svdvals(&cross)?;
    let rest = match qa.shape()[1] >= qb.shape()[1] {
        true => call(
            Ufunc::Subtract,
            &[&qb, &numers::linalg::matmul(&qa, &cross)?],
        )?,
        false => {
            let back = numers::linalg::matmul(&qb, &adjoint(&cross)?)?;
            call(Ufunc::Subtract, &[&qa, &back])?
        }
    };
    let dtype = cosines.dtype();
    let cosines: Vec<f64> = cosines
        .astype(DType::F64)?
        .to_vec()
        .expect("cast to this dtype");
    let sines: Vec<f64> = match cosines.iter().any(|c| c * c >= 0.5) {
        true => svdvals(&rest)?
            .astype(DType::F64)?
            .to_vec()
            .expect("cast to this dtype"),
        false => Vec::new(),
    };
    let k = cosines.len();
    let angles: Vec<f64> = (0..k)
        .map(|i| match cosines[i] * cosines[i] >= 0.5 {
            true => sines[i].clamp(-1.0, 1.0).asin(),
            false => cosines[k - 1 - i].clamp(-1.0, 1.0).acos(),
        })
        .collect();
    Array::from_vec(angles, &[k])?.astype(dtype)
}

/// `scipy.linalg.orthogonal_procrustes`: the unitary `r` that brings `a @ r` closest to `b`, and
/// the sum of the singular values of `a.conj().T @ b`.
pub fn orthogonal_procrustes(a: &Array, b: &Array) -> Result<(Array, Array)> {
    dims(a)?;
    if a.shape() != b.shape() {
        return Err(invalid("the shapes of A and B differ"));
    }
    let product = numers::linalg::matmul(&b.t(), &call(Ufunc::Conjugate, &[a])?)?;
    let (u, s, vh) = svd(&product.t(), true)?;
    let r = numers::linalg::matmul(&u, &vh)?;
    let values: Vec<f64> = s.astype(DType::F64)?.to_vec().expect("cast to this dtype");
    let scale = Array::from_vec(vec![values.iter().sum::<f64>()], &[])?.astype(s.dtype())?;
    Ok((r, scale))
}

fn norm(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let top = values.clone().fold(0.0, f64::max);
    if top == 0.0 || !top.is_finite() {
        return values.fold(top, f64::hypot);
    }
    top * values.map(|x| (x / top) * (x / top)).sum::<f64>().sqrt()
}

/// Scales rows and columns `lo..=hi` of `a` by powers of 2, as `d^-1 a d`, until their 2-norms
/// are of a size. `d` receives the factors.
pub(in crate::linalg) fn balance<T: Field>(a: &mut Mat<T>, d: &mut [f64], lo: usize, hi: usize) {
    let n = a.nrows();
    let small = f64::MIN_POSITIVE / f64::EPSILON;
    let big = 1.0 / small;
    let mut converged = false;
    while !converged {
        converged = true;
        for i in lo..=hi {
            let mut c = norm((lo..=hi).map(|j| a[(j, i)].modulus()));
            let mut r = norm((lo..=hi).map(|j| a[(i, j)].modulus()));
            let mut ca = (0..=hi).fold(0.0f64, |m, j| m.max(a[(j, i)].modulus()));
            let mut ra = (lo..n).fold(0.0f64, |m, j| m.max(a[(i, j)].modulus()));
            if c == 0.0 || r == 0.0 || !(c + r).is_finite() {
                continue;
            }
            let sum = c + r;
            let mut f = 1.0f64;
            while c < r / 2.0 && f.max(c).max(ca) < big / 2.0 && r.min(ra) > small * 2.0 {
                (f, c, ca) = (f * 2.0, c * 2.0, ca * 2.0);
                (r, ra) = (r / 2.0, ra / 2.0);
            }
            while c / 2.0 >= r && r.max(ra) < big / 2.0 && f.min(c).min(ca) > small * 2.0 {
                (f, c, ca) = (f / 2.0, c / 2.0, ca / 2.0);
                (r, ra) = (r * 2.0, ra * 2.0);
            }
            if c + r >= 0.95 * sum {
                continue;
            }
            d[i] *= f;
            converged = false;
            let (down, up) = (T::parts(1.0 / f, 0.0), T::parts(f, 0.0));
            for j in lo..n {
                a[(i, j)] *= down;
            }
            for j in 0..=hi {
                a[(j, i)] *= up;
            }
        }
    }
}

/// `scipy.linalg.matrix_balance(separate=True)`: `(b, scale, perm)` with `b` similar to the
/// square matrix `a`, whose rows and columns have 2-norms of about the same size.
///
/// `permute` first moves rows and columns that isolate eigenvalues to the ends, and `scale`
/// multiplies by powers of 2. Then `t = diag(scale)[argsort(perm), :]` gives `a @ t = t @ b`.
/// `perm` is `int64`, `scale` `float64`.
pub fn matrix_balance(a: &Array, permute: bool, scale: bool) -> Result<(Array, Array, Array)> {
    let (m, n) = dims(a)?;
    if m != n {
        return Err(invalid("The data matrix for balancing should be square."));
    }
    with_field!(work_dtype(&[a])?, T => {
        let mut a = matrix::<T>(a)?;
        let mut perm: Vec<usize> = (0..n).collect();
        let mut d = vec![1.0; n];
        if n > 0 {
            let (mut lo, mut hi) = (0, n - 1);
            let swap = |a: &mut Mat<T>, i: usize, j: usize| {
                for k in 0..n {
                    let x = a[(k, i)];
                    a[(k, i)] = a[(k, j)];
                    a[(k, j)] = x;
                }
                for k in 0..n {
                    let x = a[(i, k)];
                    a[(i, k)] = a[(j, k)];
                    a[(j, k)] = x;
                }
            };
            if permute {
                // A row that is 0 off the diagonal goes to the bottom,
                while hi > 0 {
                    let found = (0..=hi)
                        .rev()
                        .find(|&i| (0..=hi).all(|j| i == j || a[(i, j)] == T::zero()));
                    let Some(i) = found else { break };
                    swap(&mut a, i, hi);
                    perm.swap(i, hi);
                    hi -= 1;
                }
                // and such a column to the left.
                while lo < hi {
                    let found = (lo..=hi)
                        .find(|&j| (lo..=hi).all(|i| i == j || a[(i, j)] == T::zero()));
                    let Some(j) = found else { break };
                    swap(&mut a, j, lo);
                    perm.swap(j, lo);
                    lo += 1;
                }
            }
            if scale && lo < hi {
                balance(&mut a, &mut d, lo, hi);
            }
        }
        let perm: Vec<i64> = perm.into_iter().map(|p| p as i64).collect();
        Ok((
            array(&a)?,
            Array::from_vec(d, &[n])?,
            Array::from_vec(perm, &[n])?,
        ))
    })
}
