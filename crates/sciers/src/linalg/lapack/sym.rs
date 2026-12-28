//! Symmetric and Hermitian matrices: Bunch-Kaufman factorizations and what is computed from them, and reduction to
//! tridiagonal form.
//!
//! LAPACK works from the last column to the first on an upper triangle. With the rows and the columns in reverse, that is
//! the algorithm for a lower one, which is the only one here: see [`flip`].

use rayon::prelude::*;

use super::lu::{condition, refine_full, trtri, with_adjoint};
use super::mat::{larfg, largest, mul, part, solve, threaded};
use super::*;
use crate::linalg::blas;

/// The columns of a panel, after which the rest of the matrix is updated.
const PANEL: usize = 48;

/// The order and the number of right sides from which a system is solved by blocks.
const BLOCKED: usize = 16;

/// The matrix with its rows and columns in reverse.
pub(super) fn flip<T: Element>(mut a: Mat<T>) -> Mat<T> {
    a.data.reverse();
    a
}

/// Pivots, which count from 1 and are negative for a block of order 2, for the rows in reverse.
fn flip_pivots(piv: &[i64]) -> Vec<i64> {
    let n = piv.len() as i64 + 1;
    piv.iter()
        .rev()
        .map(|&p| (n - p.abs()) * p.signum())
        .collect()
}

/// A factorization of the lower triangle: `p @ l @ d @ l^T @ p^T`, or with adjoints.
struct Factors<T> {
    a: Mat<T>,
    piv: Vec<i64>,
    hermitian: bool,
}

/// The column with the largest element, which is the last one of several if `last`, and that element's size.
fn peak<T: Element>(x: &[T], last: bool) -> (usize, f64) {
    let mut best = (0, -1.0);
    for (i, x) in x.iter().enumerate() {
        let s = x.size1();
        if s > best.1 || (last && s == best.1) {
            best = (i, s);
        }
    }
    best
}

impl<T: Element> Factors<T> {
    /// Reads the factors in array `i` and the pivots in array `i + 1`.
    fn read(args: &Args<'_>, i: usize, lower: bool, hermitian: bool) -> Result<Self> {
        let a = args.square::<T>(i)?;
        let mut piv = args.list(i + 1, a.n)?;
        piv.truncate(a.n);
        fit(piv
            .iter()
            .all(|p| (1..=a.n as u64).contains(&p.unsigned_abs())))?;
        let (a, piv) = if lower {
            (a, piv)
        } else {
            (flip(a), flip_pivots(&piv))
        };
        // Both pivots of a block of order 2 are negative, whatever else they are.
        let mut k = 0;
        while k < piv.len() {
            fit(piv[k] > 0 || piv.get(k + 1).is_some_and(|&p| p < 0))?;
            k += if piv[k] > 0 { 1 } else { 2 };
        }
        Ok(Factors { a, piv, hermitian })
    }

    /// Factors a triangle: `sytrf` and `hetrf`, with the pivots of the reference. `info` is the place of a pivot that is
    /// zero.
    fn new(a: Mat<T>, lower: bool, hermitian: bool) -> (Self, i64) {
        let mut a = if lower { a } else { flip(a) };
        let n = a.n;
        let mut piv = vec![0; n];
        let mut info = 0;
        let mut j0 = 0;
        while j0 < n {
            j0 = panel(&mut a, j0, hermitian, !lower, &mut piv, &mut info);
        }
        if !lower && info > 0 {
            info = n as i64 + 1 - info;
        }
        (Factors { a, piv, hermitian }, info)
    }

    /// The triangle and the pivots as LAPACK has them.
    fn stored(self, lower: bool) -> (Mat<T>, Vec<i64>) {
        match lower {
            true => (self.a, self.piv),
            false => (flip(self.a), flip_pivots(&self.piv)),
        }
    }

    fn c(&self, x: T) -> T {
        x.conj_if(self.hermitian)
    }

    /// The place of a block of order 1 that is zero, from 1 in the order of the triangle that was given, or 0.
    fn zero(&self, lower: bool) -> i64 {
        let n = self.a.n;
        let at = (0..n).find(|&i| self.piv[i] > 0 && self.a[(i, i)] == T::ZERO);
        at.map_or(0, |i| if lower { i as i64 + 1 } else { (n - i) as i64 })
    }

    fn adjoint(&self) -> Trans {
        match self.hermitian {
            true => Trans::Adjoint,
            false => Trans::Transpose,
        }
    }

    /// The block of `d` at `k` divides its elements of `x`.
    fn divide_block(&self, x: &mut [T], k: usize) {
        let a = &self.a;
        let (s, d) = (x[k], a[(k, k)]);
        if self.piv[k] > 0 {
            x[k] = if self.hermitian {
                T::round(s.r() / d.r(), s.i() / d.r())
            } else {
                s.over(d)
            };
            return;
        }
        let d = a[(k + 1, k)];
        let p = a[(k, k)].over(self.c(d));
        let q = a[(k + 1, k + 1)].over(d);
        let det = p * q - T::ONE;
        let (s, t) = (s.over(self.c(d)), x[k + 1].over(d));
        x[k] = (q * s - t).over(det);
        x[k + 1] = (p * t - s).over(det);
    }

    /// Where the blocks of `d` start.
    fn blocks(&self) -> impl Iterator<Item = usize> {
        let mut inside = false;
        (0..self.piv.len()).filter(move |&k| {
            inside = self.piv[k] < 0 && !inside;
            inside || self.piv[k] > 0
        })
    }

    /// `d^-1 @ b` in place of `b`.
    fn divide(&self, b: &mut Mat<T>) {
        for j in 0..b.n {
            let x = b.col_mut(j);
            self.blocks().for_each(|k| self.divide_block(x, k));
        }
    }

    /// The rows that the block of `d` at `k` interchanged.
    fn swapped(&self, k: usize) -> (usize, usize) {
        let row = k + usize::from(self.piv[k] < 0);
        (row, self.piv[k].unsigned_abs() as usize - 1)
    }

    /// `p^T @ b` in place of `b`, or `p @ b` if `back`.
    fn interchange(&self, b: &mut Mat<T>, back: bool) {
        let mut swaps: Vec<_> = self.blocks().map(|k| self.swapped(k)).collect();
        if back {
            swaps.reverse();
        }
        for j in 0..b.n {
            let x = b.col_mut(j);
            swaps.iter().for_each(|&(i, k)| x.swap(i, k));
        }
    }

    /// `l` with the interchanges of all rows, which LAPACK leaves out of the columns before them, and a unit diagonal
    /// that is not there.
    fn whole(&self) -> Mat<T> {
        let mut l = self.a.clone();
        for k in self.blocks() {
            if self.piv[k] < 0 {
                l[(k + 1, k)] = T::ZERO;
            }
            let (i, p) = self.swapped(k);
            l.swap_rows(i, p, 0..k);
        }
        l
    }

    /// The inverse, in the lower triangle, for the triangle that is stored here.
    fn inverse(&self) -> Mat<T> {
        let x = trtri(&self.whole(), true, true);
        let mut y = x.clone();
        // A block of order 2 fills in one element above the diagonal, which `mul_triangles` would not look at.
        self.divide(&mut y);
        let mut b = mul(&x, self.adjoint(), &y, Trans::No);
        self.interchange(&mut b, true);
        let mut b = b.t();
        self.interchange(&mut b, true);
        b.t()
    }

    /// `a^-1 @ b` in place of `b`, whose rows are in the order of the triangle that was given.
    fn solve(&self, lower: bool, b: &mut Mat<T>) {
        let (a, n) = (&self.a, self.a.n);
        if n >= BLOCKED && b.n >= BLOCKED {
            let turn = |b: &mut Mat<T>| {
                if !lower {
                    (0..b.n).for_each(|j| b.col_mut(j).reverse());
                }
            };
            let l = self.whole();
            turn(b);
            self.interchange(b, false);
            solve(&l, part(true, Trans::No, true), false, b);
            self.divide(b);
            solve(&l, part(true, self.adjoint(), true), false, b);
            self.interchange(b, true);
            return turn(b);
        }
        for j in 0..b.n {
            let x = b.col_mut(j);
            if !lower {
                x.reverse();
            }
            let mut k = 0;
            while k < n {
                if self.piv[k] > 0 {
                    x.swap(k, self.piv[k] as usize - 1);
                    let t = x[k];
                    blas::axpy(-t, &a.col(k)[k + 1..], &mut x[k + 1..]);
                    self.divide_block(x, k);
                    k += 1;
                } else {
                    x.swap(k + 1, (-self.piv[k]) as usize - 1);
                    let (s, t) = (x[k], x[k + 1]);
                    blas::axpy(-s, &a.col(k)[k + 2..], &mut x[k + 2..]);
                    blas::axpy(-t, &a.col(k + 1)[k + 2..], &mut x[k + 2..]);
                    self.divide_block(x, k);
                    k += 2;
                }
            }
            let dot = |x: &[T], j: usize, from: usize| match self.hermitian {
                true => blas::dotc(&a.col(j)[from..], &x[from..]),
                false => blas::dot(&a.col(j)[from..], &x[from..]),
            };
            while k > 0 {
                k -= 1;
                let kp = self.piv[k].unsigned_abs() as usize - 1;
                x[k] = x[k] - dot(x, k, k + 1);
                if self.piv[k] < 0 {
                    x[k - 1] = x[k - 1] - dot(x, k - 1, k + 1);
                }
                x.swap(k, kp);
                if self.piv[k] < 0 {
                    k -= 1;
                }
            }
            if !lower {
                x.reverse();
            }
        }
    }

    /// The reciprocal condition number: `sycon` and `hecon`.
    fn condition(&self, lower: bool, anorm: f64) -> f64 {
        if self.a.n > 0 && (anorm <= 0.0 || self.zero(lower) > 0) {
            return 0.0;
        }
        let finite = || self.a.triangle(true, false).finite();
        // LAPACK too takes the inverse of a complex symmetric matrix for its own adjoint.
        let solve = |x: &mut Mat<T>, _| self.solve(lower, x);
        condition(self.a.n, anorm, false, finite, solve).0
    }
}

/// Factors columns of the lower triangle from `j0` on and updates the ones after them. Gives the first of these.
///
/// Columns of `a` in the panel get their updates only when they are looked at, from `l` and `w = l @ d`. These two have
/// the rows of all their columns interchanged, `a` only those that are not factored yet, as LAPACK stores them.
fn panel<T: Element>(
    a: &mut Mat<T>,
    j0: usize,
    hermitian: bool,
    last: bool,
    piv: &mut [i64],
    info: &mut i64,
) -> usize {
    let n = a.n;
    let c = |x: T| x.conj_if(hermitian);
    let whole = n - j0 <= PANEL + PANEL / 2;
    let width = if whole { n - j0 } else { PANEL };
    let (mut l, mut w) = (Mat::<T>::new(n, width + 1), Mat::<T>::new(n, width + 1));
    let alpha = (1.0 + 17f64.sqrt()) / 8.0;
    // Column `i` of what is left, from row `k` on, with the updates.
    let column = |a: &Mat<T>, l: &Mat<T>, w: &Mat<T>, piv: &[i64], i: usize, k: usize| {
        let mut x = vec![T::ZERO; n];
        for (j, x) in x.iter_mut().enumerate().take(i).skip(k) {
            *x = c(a[(i, j)]);
        }
        x[i..].copy_from_slice(&a.col(i)[i..]);
        let mut p = 0;
        while p < k - j0 {
            let (s, u) = (c(w[(i, p)]), &l.col(p)[k..]);
            if piv[j0 + p] < 0 {
                // The two products of a block of order 2 may cancel: they are added up first.
                let (t, v) = (c(w[(i, p + 1)]), &l.col(p + 1)[k..]);
                for ((x, &u), &v) in x[k..].iter_mut().zip(u).zip(v) {
                    *x = *x - (u * s + v * t);
                }
                p += 2;
            } else {
                blas::axpy(-s, u, &mut x[k..]);
                p += 1;
            }
        }
        if hermitian {
            x[i] = T::of(x[i].r());
        }
        x
    };
    let mut k = j0;
    while k < n && (whole || k - j0 < width) {
        let mut x = column(a, &l, &w, piv, k, k);
        let akk = x[k].size1();
        let (at, colmax) = match k + 1 < n {
            true => peak(&x[k + 1..], last),
            false => (0, 0.0),
        };
        let imax = k + 1 + at;
        let p = k - j0;
        if akk.max(colmax) == 0.0 || akk.is_nan() {
            if *info == 0 {
                *info = k as i64 + 1;
            }
            piv[k] = k as i64 + 1;
            a.col_mut(k)[k..].copy_from_slice(&x[k..]);
            k += 1;
            continue;
        }
        let (mut kp, mut two) = (k, false);
        let mut y = Vec::new();
        if akk < alpha * colmax {
            y = column(a, &l, &w, piv, imax, k);
            let rowmax = largest((k..n).filter(|&i| i != imax).map(|i| y[i].size1()));
            if akk < alpha * colmax * (colmax / rowmax) {
                kp = imax;
                two = y[imax].size1() < alpha * rowmax;
            }
        }
        let kk = if two { k + 1 } else { k };
        if kp != kk {
            // Column `kk` has been read, so that only its place `kp` has to be written.
            for i in kk + 1..kp {
                a[(kp, i)] = c(a[(i, kk)]);
            }
            a[(kp, kp)] = a[(kk, kk)];
            for i in kp + 1..n {
                a[(i, kp)] = a[(i, kk)];
            }
            l.swap_rows(kk, kp, 0..p);
            w.swap_rows(kk, kp, 0..p);
            x.swap(kk, kp);
            if !y.is_empty() {
                y.swap(kk, kp);
            }
        }
        if two {
            let kp = kp as i64 + 1;
            (piv[k], piv[k + 1]) = (-kp, -kp);
            // The inverse of the block of order 2, scaled by its element off the diagonal.
            let d = x[k + 1];
            let (mut first, mut second) = (vec![T::ZERO; n], vec![T::ZERO; n]);
            if hermitian {
                let size = d.size();
                let (p, q) = (y[k + 1].r() / size, x[k].r() / size);
                let t = 1.0 / (p * q - 1.0) / size;
                let d = d.times(1.0 / size);
                for i in k + 2..n {
                    first[i] = (x[i].times(p) - d * y[i]).times(t);
                    second[i] = (y[i].times(q) - d.conj() * x[i]).times(t);
                }
            } else {
                let (p, q) = (y[k + 1].over(d), x[k].over(d));
                let t = T::ONE.over(p * q - T::ONE).over(d);
                for i in k + 2..n {
                    first[i] = t * (p * x[i] - y[i]);
                    second[i] = t * (q * y[i] - x[i]);
                }
            }
            a.col_mut(k)[k + 2..].copy_from_slice(&first[k + 2..]);
            a.col_mut(k + 1)[k + 2..].copy_from_slice(&second[k + 2..]);
            (a[(k, k)], a[(k + 1, k)], a[(k + 1, k + 1)]) = (x[k], d, y[k + 1]);
            (first[k], second[k + 1]) = (T::ONE, T::ONE);
            l.col_mut(p).copy_from_slice(&first);
            l.col_mut(p + 1).copy_from_slice(&second);
            w.col_mut(p).copy_from_slice(&x);
            w.col_mut(p + 1).copy_from_slice(&y);
            k += 2;
        } else {
            piv[k] = kp as i64 + 1;
            let x = if kp == k { x } else { y };
            let d = x[k];
            w.col_mut(p).copy_from_slice(&x);
            let to = l.col_mut(p);
            to[k] = T::ONE;
            (to[k + 1..].iter_mut().zip(&x[k + 1..])).for_each(|(l, &x)| *l = x.over(d));
            a[(k, k)] = d;
            a.col_mut(k)[k + 1..].copy_from_slice(&l.col(p)[k + 1..]);
            k += 1;
        }
    }
    let op = if hermitian {
        Trans::Adjoint
    } else {
        Trans::Transpose
    };
    let mut from = k;
    while from < n {
        let to = (from + PANEL).min(n);
        let update = mul(
            &l.sub(from..n, 0..k - j0),
            Trans::No,
            &w.sub(from..to, 0..k - j0),
            op,
        );
        for j in from..to {
            let x = &update.col(j - from)[j - from..];
            blas::axpy(-T::ONE, x, &mut a.col_mut(j)[j..]);
            if hermitian {
                a[(j, j)] = T::of(a[(j, j)].r());
            }
        }
        from = to;
    }
    k
}

/// The reduction of the lower triangle to tridiagonal form: `d`, `e` and `tau`.
fn sytrd<T: Element>(a: &mut Mat<T>) -> (Vec<f64>, Vec<f64>, Vec<T>) {
    let n = a.n;
    let mut e = vec![0.0; n.saturating_sub(1)];
    let mut tau = vec![T::ZERO; e.len()];
    let mut j0 = 0;
    while j0 < n {
        let whole = n - j0 <= 3 * PANEL;
        let width = if whole { n - j0 } else { PANEL };
        // The reflectors, whose first element `a` does not have, and `w`: what is left is `a - v@w^H - w@v^H`.
        let (mut v, mut w) = (Mat::<T>::new(n - j0, width), Mat::<T>::new(n - j0, width));
        for p in 0..width {
            let j = j0 + p;
            let x = &mut a.col_mut(j)[j..];
            for q in 0..p {
                blas::axpy(-w[(p, q)].conj(), &v.col(q)[p..], x);
                blas::axpy(-v[(p, q)].conj(), &w.col(q)[p..], x);
            }
            x[0] = T::of(x[0].r());
            if j + 1 == n {
                break;
            }
            let (beta, t) = larfg(x[1], &mut x[2..]);
            (e[j], tau[j]) = (beta.r(), t);
            x[1] = T::ONE;
            v.col_mut(p)[p + 1..].copy_from_slice(&x[1..]);
            x[1] = T::of(beta.r());
            let u = v.col(p)[p + 1..].to_vec();
            let mut y = vec![T::ZERO; u.len()];
            if t != T::ZERO {
                symmetric_times(a, j + 1, &u, &mut y);
                for q in 0..p {
                    let (vq, wq) = (&v.col(q)[p + 1..], &w.col(q)[p + 1..]);
                    let (s, t) = (blas::dotc(wq, &u), blas::dotc(vq, &u));
                    blas::axpy(-s, vq, &mut y);
                    blas::axpy(-t, wq, &mut y);
                }
                blas::scal(t, &mut y);
                let alpha = (t * blas::dotc(&y, &u)).times(-0.5);
                blas::axpy(alpha, &u, &mut y);
            }
            w.col_mut(p)[p + 1..].copy_from_slice(&y);
        }
        j0 += width;
        let mut from = j0;
        while from < n {
            let to = (from + PANEL).min(n);
            let (rows, cols) = (
                from - (j0 - width)..n - (j0 - width),
                from - (j0 - width)..to - (j0 - width),
            );
            let left = [v.sub(rows.clone(), 0..width), w.sub(rows, 0..width)];
            let right = [w.sub(cols.clone(), 0..width), v.sub(cols, 0..width)];
            for (l, r) in left.iter().zip(&right) {
                let update = mul(l, Trans::No, r, Trans::Adjoint);
                for j in from..to {
                    let x = &update.col(j - from)[j - from..];
                    blas::axpy(-T::ONE, x, &mut a.col_mut(j)[j..]);
                }
            }
            from = to;
        }
    }
    ((0..n).map(|i| a[(i, i)].r()).collect(), e, tau)
}

/// `y = a[from.., from..] @ x` for the lower triangle of a Hermitian matrix.
fn symmetric_times<T: Element>(a: &Mat<T>, from: usize, x: &[T], y: &mut [T]) {
    let n = x.len();
    let columns = |cols: std::ops::Range<usize>, y: &mut [T]| {
        for j in cols {
            let col = &a.col(from + j)[from + j..];
            y[j] += x[j].times(col[0].r()) + blas::dotc(&col[1..], &x[j + 1..]);
            blas::axpy(x[j], &col[1..], &mut y[j + 1..]);
        }
    };
    threaded(n * n / 2, |many| {
        if !many {
            return columns(0..n, y);
        }
        // Parts of about the same number of elements, always as many, so that the threads do not change the result.
        const PARTS: usize = 8;
        let start = |i: usize| n - (n as f64 * (1.0 - i as f64 / PARTS as f64).sqrt()) as usize;
        let part = |i| {
            let mut y = vec![T::ZERO; n];
            columns(start(i)..start(i + 1), &mut y);
            y
        };
        let parts: Vec<Vec<T>> = (0..PARTS).into_par_iter().map(part).collect();
        parts.iter().for_each(|x| blas::axpy(T::ONE, x, y));
    });
}

/// The matrix of the standard problem for `a @ x = w b @ x` (1), `a @ b @ x = w x` (2) or `b @ a @ x = w x` (3), in place of
/// the triangle, from the Cholesky factor `b`.
pub(super) fn sygst<T: Element>(a: &mut Mat<T>, b: &Mat<T>, itype: i64, lower: bool) {
    let mut x = a.mirror(lower, true);
    // `l^-1 @ a @ l^-H` or `l^H @ a @ l`, where the upper factor is `l^H`.
    if itype == 1 {
        let (left, right) = match lower {
            true => (Trans::No, Trans::Adjoint),
            false => (Trans::Adjoint, Trans::No),
        };
        solve(b, part(lower, left, false), false, &mut x);
        solve(b, part(lower, right, false), true, &mut x);
    } else {
        let l = b.triangle(lower, false);
        let (left, right) = match lower {
            true => (Trans::Adjoint, Trans::No),
            false => (Trans::No, Trans::Adjoint),
        };
        x = mul(&mul(&l, left, &x, Trans::No), Trans::No, &l, right);
    }
    (0..x.n).for_each(|i| x[(i, i)] = T::of(x[(i, i)].r()));
    a.put_triangle(&x, lower);
}

fn sysvx<T: Element>(args: &Args<'_>, hermitian: bool) -> Result<Out> {
    let (factored, lower) = (args.flag(0)?, args.flag(1)?);
    let (a, b) = (args.square::<T>(0)?, args.mat::<T>(1)?);
    let n = a.n;
    fit(b.m == n)?;
    let (f, mut info) = if factored {
        (Factors::read(args, 2, lower, hermitian)?, 0)
    } else {
        let mut af = Mat::new(n, n);
        af.put_triangle(&a, lower);
        Factors::new(af, lower, hermitian)
    };
    let (mut x, mut rcond) = (Mat::new(n, b.n), 0.0);
    let (mut ferr, mut berr) = (vec![0.0; b.n], vec![0.0; b.n]);
    if info == 0 {
        let full = a.mirror(lower, hermitian);
        rcond = f.condition(lower, full.norm1());
        x = b.clone();
        f.solve(lower, &mut x);
        let solve = |x: &mut Mat<T>, op| {
            let conj = op == Trans::Adjoint && !hermitian && T::complex();
            let solve = |x: &mut Mat<T>, _| f.solve(lower, x);
            with_adjoint(&solve, Trans::Transpose, conj, x);
        };
        (ferr, berr) = refine_full(&full, &b, &mut x, Trans::No, solve);
        if !(rcond >= T::eps()) {
            info = n as i64 + 1;
        }
    }
    let (af, piv) = f.stored(lower);
    let mut out = Out::default();
    if !(hermitian && T::complex()) {
        out = out.like(args, 0, a)?;
    }
    out = out.mat(af)?.list(&piv, 0)?;
    if !(hermitian && T::complex()) {
        out = out.like(args, 1, b)?;
    }
    out.mat(x)?
        .real::<T>(rcond)
        .reals::<T>(ferr)?
        .reals::<T>(berr)
        .map(|out| out.int(info))
}

/// `(s, scond, amax, info)`: `syequb` and `heequb`.
fn syequb<T: Element>(a: &Mat<T>, lower: bool) -> (Vec<f64>, f64, f64, i64) {
    let n = a.n;
    let count = n as f64;
    if n == 0 {
        return (vec![], 1.0, 0.0, 0);
    }
    let size = |i: usize, j: usize| {
        if (i >= j) == lower {
            a[(i, j)]
        } else {
            a[(j, i)]
        }
        .size1()
    };
    // The sizes of the elements by columns.
    let b = Mat::from_fn(n, n, size);
    let max = |m: f64, x: &f64| m.max(*x);
    let mut s: Vec<f64> = (0..n).map(|j| b.col(j).iter().fold(0.0, max)).collect();
    let amax = s.iter().fold(0.0, max);
    s.iter_mut().for_each(|s| *s = T::of(1.0 / *s).r());
    let tol = 1.0 / (2.0 * count).sqrt();
    let mut avg = 0.0;
    for _ in 0..100 {
        let mut work: Vec<f64> = vec![0.0; n];
        for (j, s) in s.iter().enumerate() {
            (work.iter_mut().zip(b.col(j))).for_each(|(w, b)| *w += b * s);
        }
        avg = s.iter().zip(&work).map(|(s, w)| s * w).sum::<f64>() / count;
        let off = s.iter().zip(&work).map(|(s, w)| (s * w - avg).powi(2));
        if (off.sum::<f64>() / count).sqrt() < tol * avg {
            break;
        }
        for i in 0..n {
            let t = b[(i, i)];
            let c2 = (count - 1.0) * t;
            let c1 = (count - 2.0) * (work[i] - t * s[i]);
            let c0 = -(t * s[i]) * s[i] + 2.0 * work[i] * s[i] - count * avg;
            let d = c1 * c1 - 4.0 * c0 * c2;
            if d <= 0.0 {
                return (s, 0.0, amax, -1);
            }
            let new = -2.0 * c0 / (c1 + d.sqrt());
            let d = new - s[i];
            let mut u = 0.0;
            for j in 0..n {
                let t = b[(j, i)];
                u += s[j] * t;
                work[j] += d * t;
            }
            avg += (u + work[i]) * d / count;
            s[i] = new;
        }
    }
    let t = 1.0 / avg.sqrt();
    let numbers = !b.data.iter().any(|x| x.is_nan());
    // A row of zeros, of which the logarithm is not a number, has the scale 0.
    s.iter_mut().for_each(|s| {
        let x = ((*s * t).ln() * (1.0 / 2f64.ln())).trunc().exp2();
        *s = if x.is_nan() && numbers { 0.0 } else { x };
    });
    let least = s.iter().fold(1.0 / T::tiny(), |m: f64, &x| m.min(x));
    let scond = least.max(T::tiny()) / s.iter().fold(0.0, max).min(1.0 / T::tiny());
    (s, scond, amax, 0)
}

/// `(a, e)`: `l` and `d` of a factorization apart, with the rows of `l` interchanged, or together again. For the lower
/// triangle.
fn syconv<T: Element>(a: &mut Mat<T>, piv: &[i64], back: bool, e: &mut [T]) {
    let n = a.n;
    let mut blocks = vec![];
    let mut k = 0;
    while k < n {
        let two = piv[k] < 0 && k + 1 < n;
        blocks.push((k, two));
        k += if two { 2 } else { 1 };
    }
    let swap = |a: &mut Mat<T>, &(k, two): &(usize, bool)| {
        let row = if two { k + 1 } else { k };
        a.swap_rows(row, piv[k].unsigned_abs() as usize - 1, 0..k);
    };
    if back {
        blocks.iter().rev().for_each(|block| swap(a, block));
    }
    for &(k, two) in &blocks {
        if two {
            // Back, it takes `e`, which SciPy has as an output only: zeros.
            std::mem::swap(&mut e[k], &mut a[(k + 1, k)]);
        }
        if two && back {
            e[k] = T::ZERO;
        }
    }
    if !back {
        blocks.iter().for_each(|block| swap(a, block));
    }
}

pub(super) fn run<T: Element>(family: &str, args: &Args<'_>) -> Result<Option<Out>> {
    let out = Out::default();
    let hermitian = family.starts_with("he") || !T::complex();
    match family {
        "sytrf" | "hetrf" | "sytf2" => {
            let lower = args.flag(0)?;
            let a = args.square::<T>(0)?;
            let (f, info) = Factors::new(a, lower, hermitian);
            let (a, piv) = f.stored(lower);
            out.like(args, 0, a)?.list(&piv, 0)?.int(info)
        }
        "sytrs" | "hetrs" => {
            let lower = args.flag(0)?;
            let f = Factors::<T>::read(args, 0, lower, hermitian)?;
            let mut b = args.mat::<T>(2)?;
            fit(b.m == f.a.n)?;
            f.solve(lower, &mut b);
            out.like(args, 2, b)?.int(0)
        }
        "sysv" | "hesv" => {
            let lower = args.flag(0)?;
            let a = args.square::<T>(0)?;
            let mut b = args.mat::<T>(1)?;
            fit(b.m == a.n)?;
            let (f, info) = Factors::new(a, lower, hermitian);
            if info == 0 {
                f.solve(lower, &mut b);
            }
            let (a, piv) = f.stored(lower);
            out.like(args, 0, a)?
                .list(&piv, 0)?
                .like(args, 1, b)?
                .int(info)
        }
        "sytri" | "hetri" => {
            let lower = args.flag(0)?;
            let f = Factors::<T>::read(args, 0, lower, hermitian)?;
            let mut a = args.square::<T>(0)?;
            let info = f.zero(lower);
            if info == 0 {
                let x = f.inverse();
                let mut x = if lower { x } else { flip(x) };
                if hermitian {
                    (0..a.n).for_each(|i| x[(i, i)] = T::of(x[(i, i)].r()));
                }
                a.put_triangle(&x, lower);
            }
            out.like(args, 0, a)?.int(info)
        }
        "sycon" | "hecon" => {
            let lower = args.flag(0)?;
            let f = Factors::<T>::read(args, 0, lower, hermitian)?;
            let anorm = args.real::<T>(0)?;
            out.real::<T>(f.condition(lower, anorm))
                .int(if anorm < 0.0 { -6 } else { 0 })
        }
        "sysvx" | "hesvx" => sysvx::<T>(args, hermitian)?,
        "syequb" | "heequb" => {
            let (s, scond, amax, info) = syequb(&args.square::<T>(0)?, args.flag(0)?);
            out.reals::<T>(s)?
                .real::<T>(scond)
                .real::<T>(amax)
                .int(info)
        }
        "syconv" => {
            let (lower, back) = (args.flag(0)?, args.flag(1)?);
            let f = Factors::<T>::read(args, 0, lower, true)?;
            let (mut a, mut e) = (f.a, vec![T::ZERO; f.piv.len()]);
            syconv(&mut a, &f.piv, back, &mut e);
            if !lower {
                a = flip(a);
                e.reverse();
            }
            out.like(args, 0, a)?.vec(e)?.int(0)
        }
        "sytrd" | "hetrd" => {
            let lower = args.flag(0)?;
            let a = args.square::<T>(0)?;
            let mut a = if lower { a } else { flip(a) };
            let (mut d, mut e, mut tau) = sytrd(&mut a);
            if !lower {
                a = flip(a);
                d.reverse();
                e.reverse();
                tau.reverse();
            }
            out.like(args, 0, a)?
                .reals::<T>(d)?
                .reals::<T>(e)?
                .vec(tau)?
                .int(0)
        }
        "sygst" | "hegst" => {
            let (itype, lower) = (args.int(0)?, args.flag(1)?);
            let (mut a, b) = (args.square::<T>(0)?, args.square::<T>(1)?);
            fit(b.n == a.n)?;
            sygst(&mut a, &b, itype, lower);
            out.like(args, 0, a)?.int(0)
        }
        _ => return Ok(None),
    }
    .done()
}

/// `lu`, `d` and `perm` of [`linalg::ldl`](crate::linalg::ldl).
pub(in crate::linalg) fn ldl<T: Element>(
    a: &Array,
    lower: bool,
    hermitian: bool,
) -> Result<[Array; 3]> {
    let n = a.shape()[0];
    let data = a.t().to_vec::<T>().expect("of this type");
    let (f, _) = Factors::new(Mat { data, m: n, n }, lower, hermitian);
    // The rows and columns of an upper triangle are in reverse.
    let at = |i: usize| if lower { i } else { n - 1 - i };
    let mut d = vec![T::ZERO; n * n];
    let mut order: Vec<usize> = (0..n).collect();
    let mut l = f.whole();
    for k in f.blocks() {
        if f.piv[k] < 0 {
            let x = f.a[(k + 1, k)];
            d[at(k + 1) * n + at(k)] = x;
            d[at(k) * n + at(k + 1)] = f.c(x);
        }
        let (i, p) = f.swapped(k);
        order.swap(i, p);
    }
    for k in 0..n {
        d[at(k) * n + at(k)] = f.a[(k, k)];
        l.col_mut(k)[..k].fill(T::ZERO);
        l[(k, k)] = T::ONE;
    }
    // Row by row in memory, as the result is.
    let mut l = l.t();
    if !lower {
        (0..n).for_each(|i| l.col_mut(i).reverse());
    }
    let mut lu = Vec::with_capacity(n * n);
    let mut row = vec![0; n];
    order.iter().enumerate().for_each(|(i, &o)| row[o] = i);
    (0..n).for_each(|i| lu.extend_from_slice(l.col(row[at(i)])));
    let perm: Vec<i64> = (0..n).map(|i| at(order[at(i)]) as i64).collect();
    Ok([
        Array::from_vec(lu, &[n, n])?,
        Array::from_vec(d, &[n, n])?,
        Array::from_vec(perm, &[n])?,
    ])
}
