//! Factorizations with a unitary matrix, which is a product of reflectors, and least squares.
//!
//! Every such product is `h_1 @ h_2 @ ... @ h_k` with `h_i = 1 - tau_i * v_i @ v_i^H` here, and [`apply`] works on the vectors
//! `v_i` as columns with all their ones and zeros. The families differ in where LAPACK stores what is not a one or a zero.
//! RQ and LQ factorizations are QR factorizations of an adjoint, for RQ with rows and columns in reverse.

use std::ops::Range;

use faer::linalg::matmul::matmul_with_conj;
use faer::{Accum, Conj, Mat as Faer, MatMut, MatRef};

use super::lu::{diagonal, first_zero};
use super::mat::{larfg, mul, part, reflect_left, reflect_right, solve, turn};
use super::svd::{svd, to_faer};
use super::*;
use crate::field::Field;
use crate::linalg::blas::{self, with_op};
use crate::par;

/// The number of reflectors that are applied together.
const BLOCK: usize = 32;

/// The upper triangle `t` with `h_1 @ ... @ h_k = 1 - v @ t @ v^H`.
fn triangle_of<T: Element>(v: &Mat<T>, tau: &[T]) -> Mat<T> {
    let k = tau.len();
    let inner = mul(v, Trans::Adjoint, v, Trans::No);
    let mut t = Mat::<T>::new(k, k);
    for i in 0..k {
        for j in 0..i {
            let s = -tau[i] * inner[(j, i)];
            // `t[..i, i] = t[..i, ..i] @ s`, by columns.
            for r in 0..=j {
                let x = t[(r, j)] * s;
                t[(r, i)] += x;
            }
        }
        t[(i, i)] = tau[i];
    }
    t
}

/// `c = p @ c`, or `c @ p` if `right`, for `p = 1 - v @ op(t) @ v^H`.
///
/// On the numbers of faer, so that those who apply many blocks to one `c` convert it only once.
fn apply_block<T: Element>(
    v: MatRef<'_, T::Faer>,
    t: &Mat<T>,
    adjoint: bool,
    right: bool,
    mut c: MatMut<'_, T::Faer>,
) {
    let (m, n, k) = (c.nrows(), c.ncols(), t.n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let one = <T::Faer as Field>::one();
    let t = to_faer(t);
    let (t, conj) = with_op(if adjoint { Trans::Adjoint } else { Trans::No }, t.as_ref());
    let (yes, no) = (Conj::Yes, Conj::No);
    let new = Accum::Replace;
    par::with((m * n).isqrt(), |par| {
        if right {
            let (mut w, mut x) = (Faer::zeros(m, k), Faer::zeros(m, k));
            matmul_with_conj(&mut w, new, c.as_ref(), no, v, no, one, par);
            matmul_with_conj(&mut x, new, &w, no, t, conj, one, par);
            matmul_with_conj(c, Accum::Add, &x, no, v.transpose(), yes, -one, par);
        } else {
            let (mut w, mut x) = (Faer::zeros(k, n), Faer::zeros(k, n));
            matmul_with_conj(&mut w, new, v.transpose(), yes, c.as_mut(), no, one, par);
            matmul_with_conj(&mut x, new, t, conj, &w, no, one, par);
            matmul_with_conj(c, Accum::Add, v, no, &x, no, -one, par);
        }
    });
}

/// The product of reflectors, or its adjoint, times `c`, or `c` times it if `right`.
pub(super) fn apply<T: Element>(v: &Mat<T>, tau: &[T], adjoint: bool, right: bool, c: &mut Mat<T>) {
    let k = tau.len();
    let mut starts: Vec<usize> = (0..k).step_by(BLOCK).collect();
    if adjoint == right {
        starts.reverse();
    }
    let (m, n) = (c.m, c.n);
    let fv = T::faer(&v.data);
    let fv = MatRef::from_column_major_slice(&fv, v.m, v.n);
    T::with_faer(&mut c.data, |c| {
        let mut c = MatMut::from_column_major_slice_mut(c, m, n);
        for j in starts {
            let to = (j + BLOCK).min(k);
            // Rows of the vectors that are zero in all of them have no part in it.
            let used = |i: &usize| (j..to).any(|j| v[(*i, j)] != T::ZERO);
            let first = (0..v.m).find(used).unwrap_or(0);
            let last = (0..v.m).rev().find(used).map_or(0, |i| i + 1);
            let t = triangle_of(&v.sub(first..last, j..to), &tau[j..to]);
            let part = if right {
                c.as_mut().subcols_mut(first, last - first)
            } else {
                c.as_mut().subrows_mut(first, last - first)
            };
            let block = fv.submatrix(first, j, last - first, to - j);
            apply_block(block, &t, adjoint, right, part);
        }
    });
}

/// The reflector that LAPACK has with `beta >= 0`, as [`larfg`] otherwise: `larfgp`.
fn larfgp<T: Element>(alpha: T, x: &mut [T]) -> (T, T) {
    let norm: f64 = blas::nrm2(x).into();
    let (re, im) = (alpha.r(), alpha.i());
    // Without `x`, which is negligible or whose reflector would be: only the direction of `alpha` changes.
    let turned = |x: &mut [T]| {
        if im == 0.0 && re >= 0.0 {
            return (alpha, T::ZERO);
        }
        x.fill(T::ZERO);
        let size = re.hypot(im);
        (T::of(size), T::round(1.0 - re / size, -im / size))
    };
    if norm <= 2.0 * T::eps() * alpha.size() || norm.is_nan() {
        return turned(x);
    }
    let size = re.hypot(im).hypot(norm);
    // `alpha - size`, without cancellation.
    let diff = if re < 0.0 {
        re - size
    } else {
        -(im * (im / (re + size)) + norm * (norm / (re + size)))
    };
    let tau = T::round(-diff / size, -im / size);
    if tau.size() <= T::tiny() / T::eps() {
        return turned(x);
    }
    let d = T::ONE.over(T::round(diff, im));
    if d.finite() {
        x.iter_mut().for_each(|x| *x = *x * d);
    } else {
        x.iter_mut().for_each(|x| *x = x.over(T::round(diff, im)));
    }
    (T::of(size), tau)
}

/// The QR factorization in place, and the factors of the reflectors.
pub(super) fn geqrf<T: Element>(a: &mut Mat<T>, positive: bool) -> Vec<T> {
    let (m, n) = (a.m, a.n);
    let k = m.min(n);
    let mut tau = Vec::with_capacity(k);
    for j0 in (0..k).step_by(BLOCK) {
        let j1 = (j0 + BLOCK).min(k);
        for j in j0..j1 {
            let alpha = a[(j, j)];
            let x = &mut a.col_mut(j)[j + 1..];
            let (beta, t) = if positive {
                larfgp(alpha, x)
            } else {
                larfg(alpha, x)
            };
            let mut v = a.col(j)[j..].to_vec();
            v[0] = T::ONE;
            reflect_left(a, j, j + 1..j1, &v, t.conj());
            a[(j, j)] = beta;
            tau.push(t);
        }
        if j1 < n {
            let v = a.sub(j0..m, j0..j1).triangle(true, true);
            let t = triangle_of(&v, &tau[j0..j1]);
            T::with_faer(&mut a.data[j1 * m..], |rest| {
                let rest = MatMut::from_column_major_slice_mut(rest, m, n - j1);
                apply_block(
                    to_faer(&v).as_ref(),
                    &t,
                    true,
                    false,
                    rest.subrows_mut(j0, m - j0),
                );
            });
        }
    }
    tau
}

/// The first `n` columns of the product of the reflectors `v`, which begin on the diagonal.
fn columns<T: Element>(v: &Mat<T>, tau: &[T], n: usize) -> Mat<T> {
    let mut q = Mat::eye(v.m, n);
    let fv = T::faer(&v.data);
    let fv = MatRef::from_column_major_slice(&fv, v.m, v.n);
    let rows = v.m;
    T::with_faer(&mut q.data, |q| {
        let mut q = MatMut::from_column_major_slice_mut(q, rows, n);
        for j in (0..tau.len()).step_by(BLOCK).rev() {
            let to = (j + BLOCK).min(tau.len());
            let block = v.sub(j..v.m, j..to);
            let t = triangle_of(&block, &tau[j..to]);
            apply_block(
                fv.submatrix(j, j, rows - j, to - j),
                &t,
                false,
                false,
                q.as_mut().submatrix_mut(j, j, rows - j, n - j),
            );
        }
    });
    q
}

/// `orgqr`: `n` orthonormal columns from the reflectors in the first columns of `a`.
pub(super) fn orgqr<T: Element>(a: &Mat<T>, tau: &[T], n: usize) -> Mat<T> {
    let v = a.sub(0..a.m, 0..tau.len()).triangle(true, true);
    columns(&v, tau, n)
}

/// The vectors of [`geqrf`], as [`apply`] takes them.
pub(super) fn vectors<T: Element>(a: &Mat<T>, k: usize) -> Mat<T> {
    a.sub(0..a.m, 0..k).triangle(true, true)
}

fn reversed<T: Element>(mut tau: Vec<T>) -> Vec<T> {
    tau.reverse();
    tau
}

/// `gerqf`
fn gerqf<T: Element>(a: &Mat<T>) -> (Mat<T>, Vec<T>) {
    let mut b = a.flip();
    let tau = geqrf(&mut b, false);
    (b.flip(), reversed(tau))
}

/// The QR factorization with column pivoting in place: the reflectors, and in `jpvt` the columns, from 1. Those that are not
/// 0 before stay in front.
fn geqp3<T: Element>(a: &mut Mat<T>, jpvt: &mut [i64]) -> Vec<T> {
    let (m, n) = (a.m, a.n);
    let mut fixed = 0;
    for j in 0..n {
        if jpvt[j] == 0 {
            jpvt[j] = j as i64 + 1;
            continue;
        }
        if j != fixed {
            a.swap_cols(j, fixed);
            jpvt[j] = jpvt[fixed];
        }
        jpvt[fixed] = j as i64 + 1;
        fixed += 1;
    }
    let first = fixed.min(m);
    let mut tau = Vec::new();
    if fixed > 0 {
        let mut front = a.sub(0..m, 0..fixed);
        tau = geqrf(&mut front, false);
        a.put(0, 0, &front);
        let mut rest = a.sub(0..m, fixed..n);
        apply(&vectors(&front, first), &tau, true, false, &mut rest);
        a.put(0, fixed, &rest);
    }
    let norm = |a: &Mat<T>, i: usize, j: usize| -> f64 { blas::nrm2(&a.col(j)[i..]).into() };
    let mut now: Vec<f64> = (0..n).map(|j| norm(a, first, j)).collect();
    let mut then = now.clone();
    let tol = T::eps().sqrt();
    for i in first..m.min(n) {
        let p = (i..n).fold(i, |p, j| if now[j] > now[p] { j } else { p });
        if p != i {
            a.swap_cols(p, i);
            jpvt.swap(p, i);
            now[p] = now[i];
            then[p] = then[i];
        }
        let (beta, t) = larfg(a[(i, i)], &mut a.col_mut(i)[i + 1..]);
        let mut v = a.col(i)[i..].to_vec();
        v[0] = T::ONE;
        reflect_left(a, i, i + 1..n, &v, t.conj());
        a[(i, i)] = beta;
        tau.push(t);
        for j in i + 1..n {
            if now[j] == 0.0 {
                continue;
            }
            // The norm without row `i`, computed again when too much of it has cancelled.
            let left = (1.0 - (a[(i, j)].size() / now[j]).powi(2)).max(0.0);
            if left * (now[j] / then[j]).powi(2) <= tol {
                now[j] = if i + 1 < m { norm(a, i + 1, j) } else { 0.0 };
                then[j] = now[j];
            } else {
                now[j] *= left.sqrt();
            }
        }
    }
    tau
}

/// The RZ factorization of an upper trapezoid in place, and the factors of its reflectors.
fn tzrzf<T: Element>(a: &mut Mat<T>) -> Vec<T> {
    let (m, n) = (a.m, a.n);
    let mut tau = vec![T::ZERO; m];
    if m == n {
        return tau;
    }
    for i in (0..m).rev() {
        let mut v: Vec<T> = (m..n).map(|j| a[(i, j)].conj()).collect();
        let (beta, t) = larfg(a[(i, i)].conj(), &mut v);
        tau[i] = t.conj();
        // `x @ (1 - t * u @ u^H)` for the rows above, where `u` has a one in place `i` and `v` at the end.
        let mut w = a.col(i)[..i].to_vec();
        for (k, &v) in v.iter().enumerate() {
            blas::axpy(v, &a.col(m + k)[..i], &mut w);
        }
        blas::axpy(-t, &w, &mut a.col_mut(i)[..i]);
        for (k, &v) in v.iter().enumerate() {
            blas::axpy(-(t * v.conj()), &w, &mut a.col_mut(m + k)[..i]);
            a[(i, m + k)] = v;
        }
        a[(i, i)] = beta.conj();
    }
    tau
}

/// The vectors of [`tzrzf`] from its last columns, in its first `k` rows.
fn rz_vectors<T: Element>(a: &Mat<T>, k: usize, n: usize) -> Mat<T> {
    Mat::from_fn(n, k, |i, j| match i {
        _ if i == j => T::ONE,
        _ if i < k => T::ZERO,
        _ => a[(j, i)],
    })
}

/// The factor by which a matrix of this largest element is multiplied so that nothing overflows or underflows.
pub(super) fn safe_scale<T: Element>(largest: f64) -> f64 {
    let small = T::tiny() / (2.0 * T::eps());
    match largest {
        x if x > 0.0 && x < small => small / x,
        x if x > 1.0 / small && x.is_finite() => 1.0 / small / x,
        _ => 1.0,
    }
}

fn times<T: Element>(a: &mut Mat<T>, x: f64) {
    if x != 1.0 {
        a.data.iter_mut().for_each(|a| *a = a.times(x));
    }
}

fn gels<T: Element>(a: &mut Mat<T>, b: &mut Mat<T>, transposed: bool) -> i64 {
    let (m, n) = (a.m, a.n);
    let k = m.min(n);
    let (rows, cols) = if transposed { (n, m) } else { (m, n) };
    let largest = a.largest();
    if k == 0 || b.n == 0 || largest == 0.0 {
        b.data.fill(T::ZERO);
        return 0;
    }
    let by_a = safe_scale::<T>(largest);
    times(a, by_a);
    let by_b = safe_scale::<T>(b.sub(0..rows, 0..b.n).largest());
    times(b, by_b);
    // `a`, or its adjoint if that is taller, as `q @ r`.
    let tall = m >= n;
    let mut f = if tall { a.clone() } else { a.h() };
    let tau = geqrf(&mut f, false);
    let v = vectors(&f, k);
    *a = if tall { f.clone() } else { f.h() };
    let info = first_zero(diagonal(&f));
    // Whether the system that is solved is that of `q @ r`.
    let direct = tall != transposed;
    if direct {
        apply(&v, &tau, true, false, b);
    }
    if info > 0 {
        return info;
    }
    let mut x = b.sub(0..k, 0..b.n);
    let op = if direct { Trans::No } else { Trans::Adjoint };
    solve(&f, part(false, op, false), false, &mut x);
    b.put(0, 0, &x);
    if !direct {
        (0..b.n).for_each(|j| b.col_mut(j)[k..].fill(T::ZERO));
        apply(&v, &tau, false, false, b);
    }
    for j in 0..b.n {
        b.col_mut(j)[..cols]
            .iter_mut()
            .for_each(|x| *x = x.times(by_a).times(1.0 / by_b));
    }
    0
}

/// Least squares by singular values: `x` in place of `b`, `v^H`, the singular values, the rank and `info`.
fn by_singular_values<T: Element>(
    a: &Mat<T>,
    b: &mut Mat<T>,
    cond: f64,
    divide: bool,
) -> (Mat<T>, Vec<f64>, i64, i64) {
    let (m, n) = (a.m, a.n);
    let k = m.min(n);
    if k == 0 {
        b.data.fill(T::ZERO);
        return (Mat::new(0, n), vec![], 0, 0);
    }
    // With more rows, first a QR factorization, which leaves the residuals in the last rows of `b`.
    let square = if m > n {
        let mut f = a.clone();
        let tau = geqrf(&mut f, false);
        apply(&vectors(&f, n), &tau, true, false, b);
        f.sub(0..n, 0..n).triangle(false, false)
    } else {
        a.clone()
    };
    let Some((u, s, vt)) = svd(&square, Some(false)) else {
        b.data.fill(T::of(f64::NAN));
        return (
            Mat::new(k, n).map(|_: T| T::of(f64::NAN)),
            vec![f64::NAN; k],
            0,
            1,
        );
    };
    let cond = if cond < 0.0 || (divide && !(cond > 0.0 && cond < 1.0)) {
        T::eps()
    } else {
        cond
    };
    let least = if divide {
        cond * s[0]
    } else {
        (cond * s[0]).max(T::tiny())
    };
    let rank = s.iter().filter(|&&s| s > least).count();
    let mut y = mul(&u, Trans::Adjoint, &b.sub(0..square.m, 0..b.n), Trans::No);
    for j in 0..y.n {
        for (y, &s) in y.col_mut(j).iter_mut().zip(&s) {
            *y = if s > least {
                T::round(y.r() / s, y.i() / s)
            } else {
                T::ZERO
            };
        }
    }
    b.put(0, 0, &mul(&vt, Trans::Adjoint, &y, Trans::No));
    (vt, s, rank as i64, 0)
}

/// The largest or the smallest singular value of `[[s, alpha], [0, gamma]]` and its left vector: a step of the estimate of
/// those of a triangle, one column after another, as `laic1` has it.
fn extended<T: Element>(s: f64, alpha: T, gamma: T, smallest: bool) -> (f64, T, T) {
    let scale = s.max(alpha.size()).max(gamma.size());
    if !(scale > 0.0) || !scale.is_finite() {
        return (scale, T::ZERO, T::ONE);
    }
    let (s, alpha, gamma) = (
        s / scale,
        alpha.times(1.0 / scale),
        gamma.times(1.0 / scale),
    );
    let (p, q) = (s * s + alpha.size().powi(2), gamma.size().powi(2));
    let off = alpha * gamma.conj();
    let half = (p - q) / 2.0;
    let root = half.hypot(off.size());
    let most = (p + q) / 2.0 + root;
    // The vector of the largest one, from the row of its equation that has less cancellation.
    let (x, y) = match half >= 0.0 {
        true => (T::of(half + root), off.conj()),
        false => (off, T::of(root - half)),
    };
    let norm = x.size().hypot(y.size());
    let (x, y) = match norm > 0.0 {
        true => (x.times(1.0 / norm), y.times(1.0 / norm)),
        false => (T::ONE, T::ZERO),
    };
    if smallest {
        (
            scale * (s * gamma.size() / most.sqrt()),
            -y.conj(),
            x.conj(),
        )
    } else {
        (scale * most.sqrt(), x, y)
    }
}

/// `gelsy`: the solution in place of `b`, the complete orthogonal factorization in place of `a`, and the rank.
fn gelsy<T: Element>(a: &mut Mat<T>, b: &mut Mat<T>, jpvt: &mut [i64], cond: f64) -> i64 {
    let (m, n) = (a.m, a.n);
    let k = m.min(n);
    let largest = a.largest();
    if k == 0 || b.n == 0 {
        return 0;
    }
    if largest == 0.0 {
        b.data.fill(T::ZERO);
        return 0;
    }
    let by_a = safe_scale::<T>(largest);
    times(a, by_a);
    let by_b = safe_scale::<T>(b.sub(0..m, 0..b.n).largest());
    times(b, by_b);
    let tau = geqp3(a, jpvt);
    let v = vectors(a, k);
    let mut rank = 0;
    let (mut low, mut high) = (vec![T::ONE], vec![T::ONE]);
    let (mut least, mut most) = (a[(0, 0)].size(), a[(0, 0)].size());
    if least == 0.0 {
        b.data.fill(T::ZERO);
        return 0;
    }
    rank += 1;
    while rank < k {
        let (w, gamma) = (&a.col(rank)[..rank], a[(rank, rank)]);
        let (s1, c1, d1) = extended(least, blas::dotc(&low, w), gamma, true);
        let (s2, c2, d2) = extended(most, blas::dotc(&high, w), gamma, false);
        if !(s2 * cond <= s1) {
            break;
        }
        low.iter_mut().for_each(|x| *x = *x * c1);
        high.iter_mut().for_each(|x| *x = *x * c2);
        low.push(d1);
        high.push(d2);
        (least, most) = (s1, s2);
        rank += 1;
    }
    let mut top = a.sub(0..rank, 0..n);
    let zeta = tzrzf(&mut top);
    apply(&v, &tau, true, false, b);
    let mut x = Mat::new(n, b.n);
    let mut y = b.sub(0..rank, 0..b.n);
    solve(&top, part(false, Trans::No, false), false, &mut y);
    x.put(0, 0, &y);
    if rank < n {
        apply(&rz_vectors(&top, rank, n), &zeta, true, false, &mut x);
    }
    a.put(0, 0, &top);
    for j in 0..b.n {
        for i in 0..n {
            b[(jpvt[i] as usize - 1, j)] = x[(i, j)].times(by_a).times(1.0 / by_b);
        }
    }
    if by_a != 1.0 {
        for j in 0..rank {
            (0..=j).for_each(|i| a[(i, j)] = a[(i, j)].times(1.0 / by_a));
        }
    }
    rank as i64
}

/// `gglse`: minimizes `|a@x - c|` with `b@x = d`.
fn gglse<T: Element>(
    a: &mut Mat<T>,
    b: &mut Mat<T>,
    c: &mut Mat<T>,
    mut d: Mat<T>,
) -> (Vec<T>, i64) {
    let (m, n, p) = (a.m, a.n, b.m);
    let mut x = Mat::new(n, 1);
    if n == 0 {
        return (x.data, 0);
    }
    // `b = [0 r] @ q` and `a @ q^H = z @ t`.
    let mut f = b.flip();
    let taub = geqrf(&mut f, false);
    *b = f.flip();
    let vb = vectors(&f, taub.len());
    let mut turned = Mat::from_fn(m, n, |i, j| a[(i, n - 1 - j)]);
    apply(&vb, &taub, false, true, &mut turned);
    *a = Mat::from_fn(m, n, |i, j| turned[(i, n - 1 - j)]);
    let tau = geqrf(a, false);
    apply(&vectors(a, tau.len()), &tau, true, false, c);
    let q = n - p;
    if p > 0 {
        let r = b.sub(0..p, q..n);
        if first_zero(diagonal(&r)) > 0 {
            return (x.data, 1);
        }
        solve(&r, part(false, Trans::No, false), false, &mut d);
        x.put(q, 0, &d);
        c.minus(0, 0, (&a.sub(0..q, q..n), Trans::No), (&d, Trans::No));
    }
    if q > 0 {
        let r = a.sub(0..q, 0..q);
        if first_zero(diagonal(&r)) > 0 {
            return (x.data, 2);
        }
        let mut y = c.sub(0..q, 0..1);
        solve(&r, part(false, Trans::No, false), false, &mut y);
        c.put(0, 0, &y);
        x.put(0, 0, &y);
    }
    let rows = m.min(n) - q;
    if rows > 0 {
        let t = a.sub(q..q + rows, q..n).triangle(false, false);
        c.minus(q, 0, (&t, Trans::No), (&d, Trans::No));
    }
    x.data.reverse();
    apply(&vb, &taub, false, false, &mut x);
    x.data.reverse();
    (x.data, 0)
}

/// The QR factorization of a triangle over a trapezoid, whose last `l` rows are an upper one.
fn tpqrt<T: Element>(l: usize, a: &mut Mat<T>, b: &mut Mat<T>) -> Vec<T> {
    let (m, n) = (b.m, b.n);
    let mut tau = Vec::with_capacity(n);
    for i in 0..n {
        let p = m - l + l.min(i + 1);
        let (beta, t) = larfg(a[(i, i)], &mut b.col_mut(i)[..p]);
        a[(i, i)] = beta;
        for j in i + 1..n {
            let (v, x) = b.two(i, j);
            let w = t.conj() * (a[(i, j)] + blas::dotc(&v[..p], &x[..p]));
            a[(i, j)] = a[(i, j)] - w;
            blas::axpy(-w, &v[..p], &mut x[..p]);
        }
        tau.push(t);
    }
    tau
}

/// The vectors of [`tpqrt`]: ones, and a trapezoid under them.
fn tp_vectors<T: Element>(v: &Mat<T>, l: usize) -> Mat<T> {
    let (m, k) = (v.m, v.n);
    Mat::from_fn(k + m, k, |i, j| match i.checked_sub(k) {
        None if i == j => T::ONE,
        Some(i) if i < m - l + l.min(j + 1) => v[(i, j)],
        _ => T::ZERO,
    })
}

/// Triangles of blocks of `nb` reflectors, one after another.
fn triangles<T: Element>(v: &Mat<T>, tau: &[T], nb: usize) -> Mat<T> {
    let k = tau.len();
    let mut t = Mat::new(nb, k);
    for j in (0..k).step_by(nb) {
        let to = (j + nb).min(k);
        t.put(0, j, &triangle_of(&v.sub(0..v.m, j..to), &tau[j..to]));
    }
    t
}

/// [`apply`] with the triangles of [`triangles`].
fn apply_with<T: Element>(v: &Mat<T>, t: &Mat<T>, adjoint: bool, right: bool, c: &mut Mat<T>) {
    let mut starts: Vec<usize> = (0..v.n).step_by(t.m).collect();
    if adjoint == right {
        starts.reverse();
    }
    let (m, n) = (c.m, c.n);
    let fv = to_faer(v);
    T::with_faer(&mut c.data, |c| {
        let mut c = MatMut::from_column_major_slice_mut(c, m, n);
        for j in starts {
            let to = (j + t.m).min(v.n);
            let t = t.sub(0..to - j, j..to).triangle(false, false);
            let block = fv.as_ref().subcols(j, to - j);
            apply_block(block, &t, adjoint, right, c.as_mut());
        }
    });
}

pub(super) fn run<T: Element>(family: &str, args: &Args<'_>) -> Result<Option<Out>> {
    let out = Out::default();
    match family {
        "geqrf" | "geqrfp" => {
            let mut a = args.mat::<T>(0)?;
            let tau = geqrf(&mut a, family == "geqrfp");
            out.like(args, 0, a)?.vec(tau)?.int(0)
        }
        "gerqf" => {
            let (a, tau) = gerqf(&args.mat::<T>(0)?);
            out.like(args, 0, a)?.vec(tau)?.int(0)
        }
        "geqp3" => {
            let mut a = args.mat::<T>(0)?;
            let mut jpvt = vec![0; a.n];
            let tau = geqp3(&mut a, &mut jpvt);
            out.like(args, 0, a)?.list(&jpvt, 0)?.vec(tau)?.int(0)
        }
        "orgqr" | "ungqr" | "orgrq" | "ungrq" => {
            let a = args.mat::<T>(0)?;
            let tau = args.vec::<T>(1, 0)?;
            let rows = family.ends_with("rq");
            let (long, short) = if rows { (a.n, a.m) } else { (a.m, a.n) };
            if short > long || tau.len() > short {
                let info = if short > long { -2 } else { -3 };
                return out.like(args, 0, a)?.int(info).done();
            }
            let q = match rows {
                true => orgqr(&a.flip(), &reversed(tau), short).flip(),
                false => orgqr(&a, &tau, short),
            };
            out.like(args, 0, q)?.int(0)
        }
        "ormqr" | "unmqr" | "ormrz" | "unmrz" => {
            let a = args.mat::<T>(0)?;
            let mut c = args.mat::<T>(2)?;
            let (right, adjoint) = (args.is(0, b'r')?, !args.is(1, b'n')?);
            let order = if right { c.n } else { c.m };
            let (v, k) = if family.ends_with("rz") {
                fit(a.n == order && a.m <= a.n)?;
                (rz_vectors(&a, a.m, a.n), a.m)
            } else {
                fit(a.m == order && a.n <= a.m)?;
                (vectors(&a, a.n), a.n)
            };
            let mut tau = args.vec::<T>(1, k)?;
            tau.truncate(k);
            apply(&v, &tau, adjoint, right, &mut c);
            out.like(args, 2, c)?.int(0)
        }
        "tzrzf" => {
            let mut a = args.mat::<T>(0)?;
            fit(a.m <= a.n)?;
            let tau = tzrzf(&mut a);
            out.like(args, 0, a)?.vec(tau)?.int(0)
        }
        "geqrt" => {
            let mut a = args.mat::<T>(0)?;
            let k = a.m.min(a.n);
            let nb = size(args.int(0)?);
            fit(nb > 0 || k == 0)?;
            let tau = geqrf(&mut a, false);
            let t = triangles(&vectors(&a, k), &tau, nb.max(1));
            out.like(args, 0, a)?.mat(t)?.int(0)
        }
        "gemqrt" => {
            let (v, t) = (args.mat::<T>(0)?, args.mat::<T>(1)?);
            let mut c = args.mat::<T>(2)?;
            let right = args.is(0, b'r')?;
            fit(v.m == if right { c.n } else { c.m } && v.n <= v.m && t.n == v.n && t.m > 0)?;
            apply_with(&vectors(&v, v.n), &t, !args.is(1, b'n')?, right, &mut c);
            out.like(args, 2, c)?.int(0)
        }
        "tpqrt" => {
            let (l, nb) = (size(args.int(0)?), size(args.int(1)?));
            let (mut a, mut b) = (args.square::<T>(0)?, args.mat::<T>(1)?);
            fit(a.n == b.n && l <= b.m.min(b.n) && nb > 0)?;
            let tau = tpqrt(l, &mut a, &mut b);
            let t = triangles(&tp_vectors(&b, l), &tau, nb);
            out.like(args, 0, a)?.like(args, 1, b)?.mat(t)?.int(0)
        }
        "tpmqrt" => {
            let l = size(args.int(0)?);
            let (right, adjoint) = (args.is(1, b'r')?, !args.is(2, b'n')?);
            let (v, t) = (args.mat::<T>(0)?, args.mat::<T>(1)?);
            let (mut a, mut b) = (args.mat::<T>(2)?, args.mat::<T>(3)?);
            let k = v.n;
            let fits = match right {
                true => a.n == k && b.n == v.m && a.m == b.m,
                false => a.m == k && b.m == v.m && a.n == b.n,
            };
            fit(fits && l <= k.min(v.m) && t.n == k && t.m > 0)?;
            let (row, col) = if right { (0, k) } else { (k, 0) };
            let mut c = Mat::new(row + b.m, col + b.n);
            c.put(0, 0, &a);
            c.put(row, col, &b);
            apply_with(&tp_vectors(&v, l), &t, adjoint, right, &mut c);
            a = c.sub(0..a.m, 0..a.n);
            b = c.sub(row..c.m, col..c.n);
            out.like(args, 2, a)?.like(args, 3, b)?.int(0)
        }
        "larf" => {
            let mut c = args.mat::<T>(1)?;
            let right = args.is(0, b'r')?;
            let (n, step) = (if right { c.n } else { c.m }, args.int(1)?);
            let v = spaced(&args.vec::<T>(0, 0)?, n, step)?;
            let tau = args.scalar::<T>(0)?;
            let (rows, cols): (Range<usize>, Range<usize>) = (0..c.m, 0..c.n);
            if right {
                reflect_right(&mut c, rows, 0, &v, tau);
            } else {
                reflect_left(&mut c, 0, cols, &v, tau);
            }
            out.like(args, 1, c)?
        }
        "rot" => {
            let (mut x, mut y) = (args.vec::<T>(0, 0)?, args.vec::<T>(1, 0)?);
            let (n, c, s) = (size(args.int(0)?), args.real::<T>(0)?, args.scalar::<T>(1)?);
            // A negative increment starts at the other end.
            let at = |first: i64, step: i64| -> Result<Vec<usize>> {
                let first = first + if step < 0 { (1 - n as i64) * step } else { 0 };
                Ok((0..n as i64).map(|i| size(first + i * step)).collect())
            };
            let at_x = at(args.int(1)?, args.int(2)?)?;
            let at_y = at(args.int(3)?, args.int(4)?)?;
            fit(at_x.iter().all(|&i| i < x.len()) && at_y.iter().all(|&i| i < y.len()))?;
            for (i, j) in at_x.into_iter().zip(at_y) {
                turn(&mut x[i..i + 1], &mut y[j..j + 1], c, s);
            }
            out.like(args, 0, Mat::column(x))?
                .like(args, 1, Mat::column(y))?
        }
        "larfg" => {
            let n = size(args.int(0)?) - usize::from(args.int(0)? > 0);
            let step = args.int(1)?;
            let mut x = args.vec::<T>(0, 0)?;
            let mut v = spaced(&x, n, step)?;
            let (beta, tau) = larfg(args.scalar(0)?, &mut v);
            for (i, &v) in v.iter().enumerate() {
                let at = place(i, n, step);
                x[at] = v;
            }
            out.num(beta).like(args, 0, Mat::column(x))?.num(tau)
        }
        "gels" => {
            let (mut a, mut b) = (args.mat::<T>(0)?, args.mat::<T>(1)?);
            fit(b.m == a.m.max(a.n))?;
            let info = gels(&mut a, &mut b, !args.is(0, b'n')?);
            out.like(args, 0, a)?.like(args, 1, b)?.int(info)
        }
        "gelss" | "gelsd" => {
            let (mut a, mut b) = (args.mat::<T>(0)?, args.mat::<T>(1)?);
            fit(b.m == a.m.max(a.n))?;
            let (vt, s, rank, info) =
                by_singular_values(&a, &mut b, args.real::<T>(0)?, family == "gelsd");
            if family == "gelsd" {
                return out
                    .like(args, 1, b)?
                    .reals::<T>(s)?
                    .int(rank)
                    .int(info)
                    .done();
            }
            a.put(0, 0, &vt);
            out.like(args, 0, a)?
                .like(args, 1, b)?
                .reals::<T>(s)?
                .int(rank)
                .int(info)
        }
        "gelsy" => {
            let (mut a, mut b) = (args.mat::<T>(0)?, args.mat::<T>(1)?);
            fit(b.m == a.m.max(a.n))?;
            let mut jpvt = args.list(2, a.n)?;
            let rank = gelsy(&mut a, &mut b, &mut jpvt, args.real::<T>(0)?);
            out.like(args, 0, a)?
                .like(args, 1, b)?
                .list(&jpvt, 0)?
                .int(rank)
                .int(0)
        }
        "gglse" => {
            let (mut a, mut b) = (args.mat::<T>(0)?, args.mat::<T>(1)?);
            fit(a.n == b.n && b.m <= a.n && b.m + a.m >= a.n)?;
            let mut c = Mat::column(args.vec::<T>(2, a.m)?);
            let d = Mat::column(args.vec::<T>(3, b.m)?);
            fit(c.m == a.m && d.m == b.m)?;
            let (x, info) = gglse(&mut a, &mut b, &mut c, d);
            out.like(args, 0, a)?
                .like(args, 1, b)?
                .like(args, 2, c)?
                .vec(x)?
                .int(info)
        }
        _ => return Ok(None),
    }
    .done()
}

/// Where element `i` of `n` is in a vector with this step.
fn place(i: usize, n: usize, step: i64) -> usize {
    let i = if step < 0 { n - 1 - i } else { i };
    i * step.unsigned_abs() as usize
}

fn spaced<T: Element>(x: &[T], n: usize, step: i64) -> Result<Vec<T>> {
    fit(n == 0 || (n - 1) * (step.unsigned_abs() as usize) < x.len())?;
    Ok((0..n).map(|i| x[place(i, n, step)]).collect())
}
