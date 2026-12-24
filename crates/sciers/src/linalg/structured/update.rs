//! Updates of QR factorizations by Givens rotations, as in Golub & Van Loan, "Matrix
//! Computations", 6.5. Each costs `O((m + n) m)` per row, column or rank, not the `O(m n^2)` of
//! a new factorization.
//!
//! `q` is `(m, m)` with `r` `(m, n)`, or `(m, n)` with `r` `(n, n)` if `m > n` (economic).

use numers::{Array, Error, Result};

use super::{dims, invalid};
use crate::field::{Field, load, store, with_field, work_dtype};

/// `q` by columns and `r` by rows.
struct Qr<T> {
    m: usize,
    n: usize,
    q: Vec<Vec<T>>,
    r: Vec<Vec<T>>,
}

/// `(c, s, d)` with `[[c, s], [-s.conj(), c]] @ [a, b] = [d, 0]`.
pub(super) fn givens<T: Field>(a: T, b: T) -> (f64, T, T) {
    if b == T::zero() {
        return (1.0, T::zero(), a);
    }
    let (size_a, size_b) = (a.modulus(), b.modulus());
    if size_a == 0.0 {
        let s = T::parts(b.re() / size_b, -b.im() / size_b);
        return (0.0, s, T::parts(size_b, 0.0));
    }
    let size = size_a.hypot(size_b);
    let phase = T::parts(a.re() / size_a, a.im() / size_a);
    let s = phase * T::parts(b.re() / size, -b.im() / size);
    (size_a / size, s, phase * T::parts(size, 0.0))
}

/// The transpose of a row-major `rows` by `cols` matrix, in blocks that stay in the cache.
fn transposed<T: Field>(a: &[T], rows: usize, cols: usize) -> Vec<T> {
    const BLOCK: usize = 32;
    let mut out = vec![T::zero(); a.len()];
    for top in (0..rows).step_by(BLOCK) {
        for left in (0..cols).step_by(BLOCK) {
            for i in top..rows.min(top + BLOCK) {
                for j in left..cols.min(left + BLOCK) {
                    out[j * rows + i] = a[i * cols + j];
                }
            }
        }
    }
    out
}

/// `x, y = c x + s y, c y - t x`.
fn rotate<T: Field>(x: &mut [T], y: &mut [T], c: T, s: T, t: T) {
    for (x, y) in x.iter_mut().zip(y) {
        (*x, *y) = (c * *x + s * *y, c * *y - t * *x);
    }
}

/// Rows or columns `i < j` of `v`.
fn pair<T>(v: &mut [Vec<T>], i: usize, j: usize) -> (&mut Vec<T>, &mut Vec<T>) {
    let (head, tail) = v.split_at_mut(j);
    (&mut head[i], &mut tail[0])
}

fn dot<T: Field>(a: &[T], b: &[T]) -> T {
    a.iter()
        .zip(b)
        .fold(T::zero(), |sum, (&a, &b)| sum + a.conj() * b)
}

fn norm<T: Field>(a: &[T]) -> f64 {
    a.iter().fold(0.0, |sum, x| sum.hypot(x.modulus()))
}

impl<T: Field> Qr<T> {
    fn new(q: &Array, r: &Array) -> Result<Self> {
        let (m, k) = dims(q)?;
        let (rows, n) = dims(r)?;
        if k != rows || (m != k && rows != n) {
            return Err(invalid("Q and R do not have compatible shapes."));
        }
        let qv = transposed(&load::<T>(q, q.shape())?, m, k);
        let rv = load::<T>(r, r.shape())?;
        Ok(Qr {
            m,
            n,
            q: (0..k).map(|j| qv[j * m..][..m].to_vec()).collect(),
            r: (0..k).map(|i| rv[i * n..][..n].to_vec()).collect(),
        })
    }

    /// Whether `q` is not square.
    fn economic(&self) -> bool {
        self.q.len() < self.m
    }

    fn arrays(self) -> Result<(Array, Array)> {
        let (m, k, n) = (self.m, self.q.len(), self.n);
        let q = transposed(&self.q.concat(), k, m);
        let r: Vec<T> = self.r.into_iter().flatten().collect();
        Ok((store(q, &[m, k])?, store(r, &[k, n])?))
    }

    /// Rotates rows `i < j` of `r`, and columns of `q` the other way, so that `q @ r` stays.
    fn rotate(&mut self, i: usize, j: usize, c: f64, s: T) {
        let c = T::parts(c, 0.0);
        let (x, y) = pair(&mut self.r, i, j);
        rotate(x, y, c, s, s.conj());
        let (x, y) = pair(&mut self.q, i, j);
        rotate(x, y, c, s.conj(), s);
    }

    /// Rotates row `j` into row `i` so that `r[j][column]` becomes 0.
    fn eliminate(&mut self, i: usize, j: usize, column: usize) {
        let (c, s, d) = givens(self.r[i][column], self.r[j][column]);
        if s != T::zero() {
            self.rotate(i, j, c, s);
            self.r[i][column] = d;
            self.r[j][column] = T::zero();
        }
    }

    /// `(w, v, size, first)` with `u = q @ w + size * v` and a unit vector `v` orthogonal to
    /// `q`, by Gram-Schmidt, twice. `v` is 0 if `u` lies in the span of `q`. `first` is the
    /// part of `u / |u|` outside the span after the first pass.
    fn project(&self, u: &[T]) -> (Vec<T>, Vec<T>, f64, f64) {
        let size = norm(u);
        let mut v = u.to_vec();
        if size > 0.0 {
            let scale = T::parts(1.0 / size, 0.0);
            v.iter_mut().for_each(|x| *x *= scale);
        }
        let pass = |v: &mut Vec<T>| {
            let w: Vec<T> = self.q.iter().map(|col| dot(col, v)).collect();
            for (col, &w) in self.q.iter().zip(&w) {
                v.iter_mut().zip(col).for_each(|(v, &q)| *v -= w * q);
            }
            (w, norm(v))
        };
        let (mut w, first) = pass(&mut v);
        let mut rest = first;
        if first <= std::f64::consts::FRAC_1_SQRT_2 {
            let (more, second) = pass(&mut v);
            w.iter_mut().zip(more).for_each(|(w, m)| *w += m);
            rest = match second <= first * std::f64::consts::FRAC_1_SQRT_2 {
                true => 0.0,
                false => second,
            };
        }
        let scale = T::parts(if rest > 0.0 { 1.0 / norm(&v) } else { 0.0 }, 0.0);
        v.iter_mut().for_each(|x| *x *= scale);
        let size_t = T::parts(size, 0.0);
        w.iter_mut().for_each(|x| *x *= size_t);
        (w, v, size * rest, first)
    }

    /// Appends a column to `q` and a row of zeros to `r`.
    fn grow(&mut self, column: Vec<T>) {
        self.q.push(column);
        self.r.push(vec![T::zero(); self.n]);
    }

    fn shrink(&mut self) {
        self.q.pop();
        self.r.pop();
    }

    /// `a += u @ v.conj().T`.
    fn update(&mut self, u: &[T], v: &[T]) {
        let economic = self.economic();
        let mut w = if economic {
            let (mut w, extra, size, _) = self.project(u);
            self.grow(extra);
            w.push(T::parts(size, 0.0));
            w
        } else {
            self.q.iter().map(|col| dot(col, u)).collect()
        };
        // Turn `w` into a multiple of the first unit vector; `r` becomes upper Hessenberg.
        for i in (1..w.len()).rev() {
            let (c, s, d) = givens(w[i - 1], w[i]);
            if s != T::zero() {
                self.rotate(i - 1, i, c, s);
                w[i - 1] = d;
            }
        }
        if let (Some(row), Some(&first)) = (self.r.first_mut(), w.first()) {
            row.iter_mut()
                .zip(v)
                .for_each(|(x, &v)| *x += first * v.conj());
        }
        for i in 0..self.n.min(self.r.len().saturating_sub(1)) {
            self.eliminate(i, i + 1, i);
        }
        if economic {
            self.shrink();
        }
    }

    /// Inserts the rows of `u` before row `at` of `a`.
    fn insert_rows(&mut self, u: &[Vec<T>], at: usize) {
        let (m, p, k) = (self.m, u.len(), self.q.len());
        let economic = self.economic();
        for col in &mut self.q {
            col.resize(m + p, T::zero());
            col[at..].rotate_right(p);
        }
        for (j, row) in u.iter().enumerate() {
            let mut col = vec![T::zero(); m + p];
            col[at + j] = T::one();
            self.q.push(col);
            self.r.push(row.clone());
        }
        self.m += p;
        for j in 0..p {
            let row = k + j;
            for i in 0..row.min(self.n) {
                self.eliminate(i, row, i);
            }
        }
        if economic {
            self.q.truncate(k);
            self.r.truncate(k);
        }
    }

    /// Inserts the column `u` before column `at` of `a`.
    fn insert_col(&mut self, u: &[T], at: usize, rcond: f64) -> Result<()> {
        let w = if self.economic() {
            let (mut w, extra, size, first) = self.project(u);
            // The reciprocal condition number of `q` with `u / |u|` appended.
            let along = (1.0 - first * first).max(0.0).sqrt();
            let estimate = first / (1.0 + along);
            if estimate.is_nan() || estimate < rcond {
                return Err(Error::LinAlg(format!(
                    "One of the columns of u lies in the span of Q. Found reciprocal condition \
                     number of {estimate:e} for Q augmented with u/||u||."
                )));
            }
            self.grow(extra);
            w.push(T::parts(size, 0.0));
            w
        } else {
            self.q.iter().map(|col| dot(col, u)).collect()
        };
        for (row, w) in self.r.iter_mut().zip(w) {
            row.insert(at, w);
        }
        self.n += 1;
        for i in (at + 1..self.r.len()).rev() {
            self.eliminate(i - 1, i, at);
        }
        Ok(())
    }

    fn delete_col(&mut self, at: usize) {
        let economic = self.economic();
        self.r.iter_mut().for_each(|row| {
            row.remove(at);
        });
        self.n -= 1;
        for i in at..self.n.min(self.r.len().saturating_sub(1)) {
            self.eliminate(i, i + 1, i);
        }
        if economic {
            self.shrink();
        }
    }

    fn delete_row(&mut self, at: usize) {
        let economic = self.economic();
        if economic {
            // Add a column, so that row `at` of `q` has norm 1.
            let mut e = vec![T::zero(); self.m];
            e[at] = T::one();
            let (_, mut extra, size, _) = self.project(&e);
            if size <= 0.0 {
                // It has already: any unit vector orthogonal to `q` will do, such as what is
                // left of the unit vector that `q` covers least.
                let covered = |i: usize| self.q.iter().map(|c| c[i].modulus().powi(2)).sum::<f64>();
                let i = (0..self.m)
                    .min_by(|&i, &j| covered(i).total_cmp(&covered(j)))
                    .unwrap_or(0);
                e[at] = T::zero();
                e[i] = T::one();
                extra = self.project(&e).1;
            }
            self.grow(extra);
        }
        // Turn row `at` of `q` into a multiple of the first unit vector.
        for j in (1..self.q.len()).rev() {
            let (c, s, _) = givens(self.q[j - 1][at].conj(), self.q[j][at].conj());
            if s != T::zero() {
                self.rotate(j - 1, j, c, s);
            }
        }
        self.q.remove(0);
        self.r.remove(0);
        for col in &mut self.q {
            col.remove(at);
        }
        self.m -= 1;
    }
}

/// The rows of `u` as vectors of `len` elements: `u` is one row, or a matrix of them.
fn rows_of<T: Field>(u: &Array, len: usize) -> Result<Vec<Vec<T>>> {
    let fits = match u.shape() {
        [n] => *n == len,
        [_, n] => *n == len,
        _ => false,
    };
    if !fits {
        return Err(invalid(
            "'u' should be either (N,) or (p,N) when inserting rows.",
        ));
    }
    let v = load::<T>(u, u.shape())?;
    let count = if u.ndim() == 1 { 1 } else { u.shape()[0] };
    Ok((0..count).map(|i| v[i * len..][..len].to_vec()).collect())
}

/// The columns of `u` as vectors of `len` elements.
fn columns_of<T: Field>(u: &Array, len: usize) -> Result<Vec<Vec<T>>> {
    if u.ndim() == 0 || u.ndim() > 2 || u.shape()[0] != len {
        return Err(invalid("'u' should be either (M,) or (M,p)."));
    }
    let v = load::<T>(u, u.shape())?;
    let count = if u.ndim() == 1 { 1 } else { u.shape()[1] };
    Ok((0..count)
        .map(|j| (0..len).map(|i| v[i * count + j]).collect())
        .collect())
}

/// `scipy.linalg.qr_insert(which='row')`: the QR factorization of `a` with the rows of `u`
/// (one vector, or a matrix) inserted before row `k`.
pub fn qr_insert_rows(q: &Array, r: &Array, u: &Array, k: usize) -> Result<(Array, Array)> {
    with_field!(work_dtype(&[q, r, u])?, T => {
        let mut f = Qr::<T>::new(q, r)?;
        if k > f.m {
            return Err(invalid("'k' is out of bounds"));
        }
        let u = rows_of::<T>(u, f.n)?;
        f.insert_rows(&u, k);
        f.arrays()
    })
}

/// `scipy.linalg.qr_insert(which='col')`: the QR factorization of `a` with the columns of `u`
/// (one vector, or a matrix) inserted before column `k`.
///
/// For an economic factorization, a column of `u` in the span of `q` is an error: `rcond` (by
/// default the precision of the dtype) is the least reciprocal condition number of `q` with the
/// normalized column.
pub fn qr_insert_cols(
    q: &Array,
    r: &Array,
    u: &Array,
    k: usize,
    rcond: Option<f64>,
) -> Result<(Array, Array)> {
    with_field!(work_dtype(&[q, r, u])?, T => {
        let mut f = Qr::<T>::new(q, r)?;
        if k > f.n {
            return Err(invalid("'k' is out of bounds"));
        }
        let rcond = rcond.unwrap_or(2.0 * <T as Field>::EPS);
        for (j, u) in columns_of::<T>(u, f.m)?.iter().enumerate() {
            f.insert_col(u, k + j, rcond)?;
        }
        f.arrays()
    })
}

/// `scipy.linalg.qr_delete(which='row')`: the QR factorization of `a` without its rows
/// `k..k + p`.
pub fn qr_delete_rows(q: &Array, r: &Array, k: usize, p: usize) -> Result<(Array, Array)> {
    with_field!(work_dtype(&[q, r])?, T => {
        let mut f = Qr::<T>::new(q, r)?;
        if k.checked_add(p).is_none_or(|end| end > f.m) {
            return Err(invalid("'p' is out of range"));
        }
        for _ in 0..p {
            f.delete_row(k);
        }
        f.arrays()
    })
}

/// `scipy.linalg.qr_delete(which='col')`: the QR factorization of `a` without its columns
/// `k..k + p`.
pub fn qr_delete_cols(q: &Array, r: &Array, k: usize, p: usize) -> Result<(Array, Array)> {
    with_field!(work_dtype(&[q, r])?, T => {
        let mut f = Qr::<T>::new(q, r)?;
        if k.checked_add(p).is_none_or(|end| end > f.n) {
            return Err(invalid("'p' is out of range"));
        }
        for _ in 0..p {
            f.delete_col(k);
        }
        f.arrays()
    })
}

/// `scipy.linalg.qr_update`: the QR factorization of `a + u @ v.conj().T`, for vectors `u` and
/// `v`, or matrices with `p` columns each.
pub fn qr_update(q: &Array, r: &Array, u: &Array, v: &Array) -> Result<(Array, Array)> {
    with_field!(work_dtype(&[q, r, u, v])?, T => {
        let mut f = Qr::<T>::new(q, r)?;
        let u = columns_of::<T>(u, f.m)?;
        let v = columns_of::<T>(v, f.n)?;
        if u.len() != v.len() {
            return Err(invalid("Second dimension of u and v must be the same"));
        }
        for (u, v) in u.iter().zip(&v) {
            f.update(u, v);
        }
        f.arrays()
    })
}
