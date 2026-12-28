//! Factorizations of one square matrix, behind one way to solve with them.

use faer::diag::DiagRef;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor as llt;
use faer::linalg::lu::partial_pivoting::factor as plu;
use faer::linalg::triangular_solve as tri;
use faer::{Conj, Mat, MatMut, MatRef, Par};

use super::Structure;
use crate::field::{Field, magnitudes, norm1, owned};

/// Which system to solve with a factored `a`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Trans {
    /// `a @ x = b`
    #[default]
    No,
    /// `a.T @ x = b`
    Transpose,
    /// `a.conj().T @ x = b`
    Adjoint,
}

impl Trans {
    fn conj(self) -> Conj {
        match self {
            Trans::Adjoint => Conj::Yes,
            _ => Conj::No,
        }
    }
}

/// Why a matrix has no factorization to solve with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Failure {
    Singular,
    NotPositiveDefinite,
}

/// `A[rows] = L @ U`, with `L` (of unit diagonal) and `U` in one matrix.
pub(crate) struct Lu<T> {
    pub lu: Mat<T>,
    pub rows: Vec<usize>,
    /// Whether the permutation is odd.
    pub odd: bool,
}

impl<T: Field> Lu<T> {
    pub fn new(a: MatRef<'_, T>, par: Par) -> Self {
        let (m, n) = (a.nrows(), a.ncols());
        let mut lu = owned(a);
        let mut rows = vec![0usize; m];
        let mut inverse = vec![0usize; m];
        let mut mem = MemBuffer::new(plu::lu_in_place_scratch::<usize, T>(
            m,
            n,
            par,
            Default::default(),
        ));
        let (info, _) = plu::lu_in_place(
            lu.as_mut(),
            &mut rows,
            &mut inverse,
            par,
            MemStack::new(&mut mem),
            Default::default(),
        );
        let out = Lu {
            lu,
            rows,
            odd: info.transposition_count % 2 == 1,
        };
        // faer divides by pivots of 0, which leaves NaNs where LAPACK goes on with the next column.
        match out.zero_pivot().is_some() || (0..m.min(n)).any(|k| out.lu[(k, k)].modulus().is_nan())
        {
            true => Self::plain(a),
            false => out,
        }
    }

    /// The textbook loop, which steps over columns without a pivot.
    fn plain(a: MatRef<'_, T>) -> Self {
        let (m, n) = (a.nrows(), a.ncols());
        let mut lu = owned(a);
        let mut rows: Vec<usize> = (0..m).collect();
        let mut odd = false;
        for k in 0..m.min(n) {
            let mut p = k;
            for i in k + 1..m {
                if lu[(i, k)].modulus() > lu[(p, k)].modulus() {
                    p = i;
                }
            }
            if lu[(p, k)] == T::zero() {
                continue;
            }
            if p != k {
                rows.swap(p, k);
                odd = !odd;
                for j in 0..n {
                    lu.col_as_slice_mut(j).swap(p, k);
                }
            }
            let pivot = lu[(k, k)];
            for x in &mut lu.col_as_slice_mut(k)[k + 1..] {
                *x = x.over(pivot);
            }
            let l = lu.col_as_slice(k)[k + 1..].to_vec();
            for j in k + 1..n {
                let col = lu.col_as_slice_mut(j);
                let u = col[k];
                for (x, &l) in col[k + 1..].iter_mut().zip(&l) {
                    *x -= l * u;
                }
            }
        }
        Lu { lu, rows, odd }
    }

    /// The first column whose pivot is exactly 0.
    pub fn zero_pivot(&self) -> Option<usize> {
        (0..self.lu.nrows().min(self.lu.ncols())).find(|&k| self.lu[(k, k)] == T::zero())
    }

    pub fn solve(&self, trans: Trans, mut x: MatMut<'_, T>, par: Par) {
        let conj = trans.conj();
        let mut old = vec![T::zero(); self.rows.len()];
        let mut permute = |x: &mut MatMut<'_, T>, back: bool| {
            for j in 0..x.ncols() {
                for (i, v) in old.iter_mut().enumerate() {
                    *v = x[(i, j)];
                }
                for (i, &r) in self.rows.iter().enumerate() {
                    let (to, from) = if back { (r, i) } else { (i, r) };
                    x[(to, j)] = old[from];
                }
            }
        };
        if trans == Trans::No {
            permute(&mut x, false);
            tri::solve_unit_lower_triangular_in_place_with_conj(
                self.lu.as_ref(),
                conj,
                x.as_mut(),
                par,
            );
            tri::solve_upper_triangular_in_place_with_conj(self.lu.as_ref(), conj, x, par);
        } else {
            let t = self.lu.transpose();
            tri::solve_lower_triangular_in_place_with_conj(t, conj, x.as_mut(), par);
            tri::solve_unit_upper_triangular_in_place_with_conj(t, conj, x.as_mut(), par);
            permute(&mut x, true);
        }
    }
}

/// LU with partial pivoting of a matrix with `kl` diagonals below the main one and `ku` above,
/// as LAPACK's `gbtf2`.
pub(crate) struct BandLu<T> {
    n: usize,
    kl: usize,
    /// Diagonals of `U` above the main one: `kl + ku`, for what pivoting fills in.
    ku: usize,
    /// Row by row, the elements from column `i - kl` to `i + ku`.
    rows: Vec<T>,
    pivots: Vec<usize>,
}

/// Solves with the tridiagonal matrix that has `below`, `d` and `above`, one shorter than `d` but
/// for a last element that does not count, by elimination with partial pivoting.
pub(crate) fn solve_tridiagonal<T: Field>(
    mut below: Vec<T>,
    mut d: Vec<T>,
    mut above: Vec<T>,
    mut x: MatMut<'_, T>,
) -> Result<(), Failure> {
    let n = d.len();
    let size = |x: T| x.re().abs() + x.im().abs();
    // The factors, and what the rows that change places fill in instead of what is below.
    let mut steps = Vec::with_capacity(n);
    above[n - 1] = T::zero();
    for i in 0..n - 1 {
        let swap = size(d[i]) < size(below[i]);
        if swap {
            (d[i], below[i]) = (below[i], d[i]);
            (above[i], d[i + 1]) = (d[i + 1], above[i]);
        }
        if d[i] == T::zero() {
            return Err(Failure::Singular);
        }
        let factor = below[i].over(d[i]);
        steps.push((factor, swap));
        d[i + 1] -= factor * above[i];
        below[i] = T::zero();
        if swap {
            below[i] = above[i + 1];
            above[i + 1] = -factor * below[i];
        }
    }
    if d[n - 1] == T::zero() {
        return Err(Failure::Singular);
    }
    for c in 0..x.ncols() {
        let mut x = x.as_mut().col_mut(c);
        // What is above the row that is next, so that each step reads one element.
        let mut top = x[0];
        for (i, &(factor, swap)) in steps.iter().enumerate() {
            let mut next = x[i + 1];
            if swap {
                std::mem::swap(&mut top, &mut next);
            }
            x[i] = top;
            top = next - factor * top;
        }
        x[n - 1] = top;
        let (mut first, mut second) = (T::zero(), T::zero());
        for i in (0..n).rev() {
            let v = (x[i] - above[i] * first - below[i] * second).over(d[i]);
            (first, second) = (v, first);
            x[i] = v;
        }
    }
    Ok(())
}

impl<T: Field> BandLu<T> {
    /// `get(i, j)` is only asked for elements inside the band.
    pub fn new(
        n: usize,
        kl: usize,
        ku: usize,
        get: impl Fn(usize, usize) -> T,
    ) -> Result<Self, Failure> {
        let top = ku;
        let mut f = BandLu {
            n,
            kl,
            ku: kl + ku,
            rows: vec![T::zero(); n * (2 * kl + ku + 1)],
            pivots: Vec::with_capacity(n),
        };
        for i in 0..n {
            for j in i.saturating_sub(kl)..n.min(i + top + 1) {
                let at = f.at(i, j);
                f.rows[at] = get(i, j);
            }
        }
        for k in 0..n {
            let below = k + 1..n.min(k + kl + 1);
            let right = n.min(k + f.ku + 1);
            let mut p = k;
            for i in below.clone() {
                if f.rows[f.at(i, k)].modulus() > f.rows[f.at(p, k)].modulus() {
                    p = i;
                }
            }
            if f.rows[f.at(p, k)] == T::zero() {
                return Err(Failure::Singular);
            }
            f.pivots.push(p);
            if p != k {
                for j in k..right {
                    let (x, y) = (f.at(k, j), f.at(p, j));
                    f.rows.swap(x, y);
                }
            }
            for i in below {
                let l = f.rows[f.at(i, k)].over(f.rows[f.at(k, k)]);
                let at = f.at(i, k);
                f.rows[at] = l;
                if l == T::zero() {
                    continue;
                }
                let len = right - k - 1;
                // Row k comes before row i.
                let (above, row) = f.rows.split_at_mut(at + 1);
                let start = k * (kl + f.ku + 1) + kl + 1;
                for (x, &u) in row[..len].iter_mut().zip(&above[start..start + len]) {
                    *x -= l * u;
                }
            }
        }
        Ok(f)
    }

    fn at(&self, i: usize, j: usize) -> usize {
        i * (self.kl + self.ku + 1) + (j + self.kl - i)
    }

    pub fn solve(&self, trans: Trans, mut x: MatMut<'_, T>) {
        let n = self.n;
        let el = |i: usize, j: usize| {
            let v = self.rows[self.at(i, j)];
            if trans == Trans::Adjoint { v.conj() } else { v }
        };
        for c in 0..x.ncols() {
            let mut x = x.as_mut().col_mut(c);
            if trans == Trans::No {
                for k in 0..n {
                    let p = self.pivots[k];
                    let v = x[p];
                    x[p] = x[k];
                    x[k] = v;
                    for i in k + 1..n.min(k + self.kl + 1) {
                        x[i] -= el(i, k) * v;
                    }
                }
                for i in (0..n).rev() {
                    let mut v = x[i];
                    for j in i + 1..n.min(i + self.ku + 1) {
                        v -= el(i, j) * x[j];
                    }
                    x[i] = v.over(el(i, i));
                }
            } else {
                for i in 0..n {
                    let mut v = x[i];
                    for j in i.saturating_sub(self.ku)..i {
                        v -= el(j, i) * x[j];
                    }
                    x[i] = v.over(el(i, i));
                }
                for k in (0..n).rev() {
                    let mut v = x[k];
                    for i in k + 1..n.min(k + self.kl + 1) {
                        v -= el(i, k) * x[i];
                    }
                    let p = self.pivots[k];
                    x[k] = x[p];
                    x[p] = v;
                }
            }
        }
    }
}

/// Solves with a triangular matrix in place; only its triangle is read.
pub(crate) fn solve_triangular<T: Field>(
    a: MatRef<'_, T>,
    lower: bool,
    unit: bool,
    trans: Trans,
    x: MatMut<'_, T>,
    par: Par,
) {
    let (a, lower) = match trans {
        Trans::No => (a, lower),
        _ => (a.transpose(), !lower),
    };
    let conj = trans.conj();
    match (lower, unit) {
        (true, false) => tri::solve_lower_triangular_in_place_with_conj(a, conj, x, par),
        (true, true) => tri::solve_unit_lower_triangular_in_place_with_conj(a, conj, x, par),
        (false, false) => tri::solve_upper_triangular_in_place_with_conj(a, conj, x, par),
        (false, true) => tri::solve_unit_upper_triangular_in_place_with_conj(a, conj, x, par),
    }
}

/// `L` with `a = L @ L^H`, from the lower triangle of `a`. The rest of the result is garbage. The
/// error is the order of the first leading minor that is not positive.
pub(crate) fn cholesky<T: Field>(mut a: Mat<T>, par: Par) -> Result<Mat<T>, usize> {
    cholesky_in_place(a.as_mut(), par)?;
    Ok(a)
}

/// [`cholesky`] in place of `a`.
pub(crate) fn cholesky_in_place<T: Field>(mut a: MatMut<'_, T>, par: Par) -> Result<(), usize> {
    let mut mem = MemBuffer::new(llt::cholesky_in_place_scratch::<T>(
        a.nrows(),
        par,
        Default::default(),
    ));
    let done = llt::cholesky_in_place(
        a.as_mut(),
        Default::default(),
        par,
        MemStack::new(&mut mem),
        Default::default(),
    );
    match done {
        Ok(_) => match (0..a.nrows()).find(|&i| a[(i, i)].modulus().is_nan()) {
            Some(i) => Err(i + 1),
            None => Ok(()),
        },
        Err(llt::LltError::NonPositivePivot { index }) => Err(index + 1),
    }
}

/// A square matrix ready to solve with.
pub(crate) enum Factor<T> {
    Diagonal(Vec<T>),
    Triangular { a: Mat<T>, lower: bool },
    Cholesky(Mat<T>),
    Banded(BandLu<T>),
    Lu(Lu<T>),
}

/// The symmetric matrix, Hermitian if `conj`, that has this triangle of `a`.
pub(crate) fn mirrored<T: Field>(a: MatRef<'_, T>, lower: bool, conj: bool) -> Mat<T> {
    Mat::from_fn(a.nrows(), a.nrows(), |i, j| {
        let given = i == j || (i > j) == lower;
        let v = if given { a[(i, j)] } else { a[(j, i)] };
        match (conj, i == j) {
            (true, true) => T::parts(v.re(), 0.0),
            (true, false) if !given => v.conj(),
            _ => v,
        }
    })
}

/// How many diagonals below and above the main one hold anything but 0.
fn bandwidth<T: Field>(a: MatRef<'_, T>) -> (usize, usize) {
    let (mut kl, mut ku) = (0, 0);
    let n = a.nrows();
    for i in 0..n {
        // Only elements outside the band known so far can widen it.
        if let Some(j) = (0..i.saturating_sub(kl)).find(|&j| a[(i, j)] != T::zero()) {
            kl = i - j;
        }
        if let Some(j) = (i + ku + 1..n).rev().find(|&j| a[(i, j)] != T::zero()) {
            ku = j - i;
        }
    }
    (kl, ku)
}

/// Whether `a` equals its adjoint and its diagonal is positive.
fn maybe_positive_definite<T: Field>(a: MatRef<'_, T>) -> bool {
    let n = a.nrows();
    (0..n).all(|i| a[(i, i)].im() == 0.0 && a[(i, i)].re() > 0.0)
        && (0..n).all(|i| (0..i).all(|j| a[(i, j)] == a[(j, i)].conj()))
}

impl<T: Field> Factor<T> {
    /// Factors `a`, taking it to be what `structure` says, or finding that out if it is `None`.
    /// `lower` picks the triangle that is read of symmetric matrices. The second item is the
    /// 1-norm of the matrix so read.
    pub fn new(
        a: MatRef<'_, T>,
        structure: Option<Structure>,
        lower: bool,
        par: Par,
    ) -> Result<(Self, f64), Failure> {
        let n = a.nrows();
        let keep = |f: &dyn Fn(usize, usize) -> T| Mat::from_fn(n, n, f);
        let (structure, band, sure) = match structure {
            Some(s @ (Structure::Banded | Structure::Tridiagonal)) => {
                let band = match s {
                    Structure::Banded => bandwidth(a),
                    _ => (1.min(n - 1), 1.min(n - 1)),
                };
                (Structure::Banded, band, true)
            }
            Some(s) => (s, (0, 0), true),
            None => {
                let band = bandwidth(a);
                let s = match band {
                    (0, 0) => Structure::Diagonal,
                    (0, _) => Structure::UpperTriangular,
                    (_, 0) => Structure::LowerTriangular,
                    (kl, ku) if 8 * (kl + ku) < n => Structure::Banded,
                    _ if maybe_positive_definite(a) => Structure::PositiveDefinite,
                    _ => Structure::General,
                };
                (s, band, false)
            }
        };
        let zero_diagonal = || (0..n).any(|i| a[(i, i)] == T::zero());
        let mirrored = |conj| mirrored(a, lower, conj);
        Ok(match structure {
            Structure::Diagonal => {
                if zero_diagonal() {
                    return Err(Failure::Singular);
                }
                let d: Vec<T> = (0..n).map(|i| a[(i, i)]).collect();
                let norm = d.iter().map(|x| x.modulus()).fold(0.0, f64::max);
                (Factor::Diagonal(d), norm)
            }
            Structure::UpperTriangular | Structure::LowerTriangular => {
                if zero_diagonal() {
                    return Err(Failure::Singular);
                }
                let lower = structure == Structure::LowerTriangular;
                let a = keep(&|i, j| match i == j || (i > j) == lower {
                    true => a[(i, j)],
                    false => T::zero(),
                });
                let norm = norm1(&a);
                (Factor::Triangular { a, lower }, norm)
            }
            Structure::Banded | Structure::Tridiagonal => {
                let (kl, ku) = band;
                let mut sums = vec![0.0; n];
                for i in 0..n {
                    for j in i.saturating_sub(kl)..n.min(i + ku + 1) {
                        sums[j] += a[(i, j)].modulus();
                    }
                }
                let f = BandLu::new(n, kl, ku, |i, j| a[(i, j)])?;
                (Factor::Banded(f), sums.into_iter().fold(0.0, f64::max))
            }
            Structure::PositiveDefinite => {
                let full = match sure {
                    true => mirrored(true),
                    false => owned(a),
                };
                let norm = norm1(&full);
                match cholesky(full, par) {
                    Ok(l) => (Factor::Cholesky(l), norm),
                    // It only looked positive definite.
                    Err(_) if !sure => Self::general(a, par)?,
                    // LAPACK's drivers call a zero pivot singular.
                    Err(k) if a[(k - 1, k - 1)] == T::zero() => return Err(Failure::Singular),
                    Err(_) => return Err(Failure::NotPositiveDefinite),
                }
            }
            // ponytail: twice the work of LAPACK's LDL^T (faer has one), as stable.
            Structure::Symmetric => Self::general(mirrored(false).as_ref(), par)?,
            Structure::Hermitian => Self::general(mirrored(true).as_ref(), par)?,
            Structure::General => Self::general(a, par)?,
        })
    }

    fn general(a: MatRef<'_, T>, par: Par) -> Result<(Self, f64), Failure> {
        let lu = Lu::new(a, par);
        match lu.zero_pivot() {
            Some(_) => Err(Failure::Singular),
            None => Ok((Factor::Lu(lu), norm1(&owned(a)))),
        }
    }

    pub fn solve(&self, trans: Trans, mut x: MatMut<'_, T>, par: Par) {
        match self {
            Factor::Diagonal(d) => {
                for j in 0..x.ncols() {
                    for (i, &d) in d.iter().enumerate() {
                        let d = if trans == Trans::Adjoint { d.conj() } else { d };
                        x[(i, j)] = x[(i, j)].over(d);
                    }
                }
            }
            Factor::Triangular { a, lower } => {
                solve_triangular(a.as_ref(), *lower, false, trans, x, par)
            }
            Factor::Cholesky(l) => {
                // The transpose of `l @ l^H` is its conjugate.
                let (first, second) = match trans {
                    Trans::Transpose => (Conj::Yes, Conj::No),
                    _ => (Conj::No, Conj::Yes),
                };
                tri::solve_lower_triangular_in_place_with_conj(l.as_ref(), first, x.as_mut(), par);
                tri::solve_upper_triangular_in_place_with_conj(l.transpose(), second, x, par);
            }
            Factor::Banded(f) => f.solve(trans, x),
            Factor::Lu(f) => f.solve(trans, x, par),
        }
    }

    /// An estimate of the reciprocal condition number in the 1-norm, `norm` being that of the
    /// matrix: Hager's method with Higham's changes, as in LAPACK's `lacn2` and `gecon`.
    pub fn rcond(&self, n: usize, norm: f64) -> f64 {
        if let Factor::Diagonal(d) = self {
            return d.iter().map(|x| x.modulus()).fold(f64::INFINITY, f64::min) / norm;
        }
        let sum = |x: &Mat<T>| magnitudes(x.col_as_slice(0));
        let solve = |trans, mut x: Mat<T>| {
            self.solve(trans, x.as_mut(), Par::Seq);
            x
        };
        let mut v = solve(
            Trans::No,
            Mat::from_fn(n, 1, |_, _| T::parts(1.0 / n as f64, 0.0)),
        );
        let mut est = sum(&v);
        let mut last = n;
        for _ in 0..5 {
            let signs = Mat::from_fn(n, 1, |i, _| {
                let (x, r) = (v[(i, 0)], v[(i, 0)].modulus());
                if r > 0.0 {
                    T::parts(x.re() / r, x.im() / r)
                } else {
                    T::one()
                }
            });
            let z = solve(Trans::Adjoint, signs);
            let at = |i: usize| z[(i, 0)].modulus();
            let j = (0..n).fold(0, |j, i| if at(i) > at(j) { i } else { j });
            if last < n && at(j) <= at(last) {
                break;
            }
            v = solve(
                Trans::No,
                Mat::from_fn(n, 1, |i, _| if i == j { T::one() } else { T::zero() }),
            );
            let new = sum(&v);
            if new.is_nan() || new <= est {
                break;
            }
            (est, last) = (new, j);
        }
        let step = 1.0 / (n.max(2) - 1) as f64;
        let alternating = solve(
            Trans::No,
            Mat::from_fn(n, 1, |i, _| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                T::parts(sign * (1.0 + i as f64 * step), 0.0)
            }),
        );
        est = est.max(2.0 * sum(&alternating) / (3 * n) as f64);
        1.0 / est / norm
    }
}

/// The identity.
pub(crate) fn identity<T: Field>(n: usize) -> Mat<T> {
    let ones = vec![T::one(); n];
    let mut m = Mat::zeros(n, n);
    m.diagonal_mut().copy_from(DiagRef::from_slice(&ones));
    m
}
