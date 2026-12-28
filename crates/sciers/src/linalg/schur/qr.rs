//! The QR iterations on an upper Hessenberg matrix: Francis' implicit double shift for a real one
//! and an implicit single shift for a complex one (Golub and Van Loan, "Matrix Computations",
//! section 7.5). The multishift iterations of `faer` are private to it, and its QZ iterations on
//! `(h, I)` do not converge on some matrices.
//!
//! `h` becomes the (quasi-)triangular Schur form, and `z` is multiplied from the right by the
//! transformations. `false` if the iterations do not converge. The elements of `h` are at most
//! about 1.
//!
//! A large real matrix takes many shifts at a time, in a chain of bulges, and looks for eigenvalues in
//! a window at its end first: K. Braman, R. Byers and R. Mathias, "The multishift QR algorithm", parts
//! I and II, SIAM J. Matrix Anal. Appl. 23, 2002. All that lies outside a window changes by one
//! product of matrices.
//!
//! ponytail: complex matrices go one bulge at a time; chains for them too if large ones are to be faster.

use faer::{Mat, MatMut, MatRef, Par, c64};
use rayon::prelude::*;

use super::{Pencil, block, eye, reduce};
use crate::field::{mul, owned};
use crate::linalg::blas::simd;
use crate::par;

/// The first row of the block that ends at row `i` and has no negligible element below its
/// diagonal. The negligible one above it is zeroed.
fn start<T: faer::traits::ComplexField + Copy>(
    h: &mut Mat<T>,
    i: usize,
    size: impl Fn(T) -> f64,
    zero: T,
) -> usize {
    let n = h.nrows();
    let tiny = f64::MIN_POSITIVE * n as f64 / f64::EPSILON;
    for k in (1..=i).rev() {
        let mut around = size(h[(k - 1, k - 1)]) + size(h[(k, k)]);
        if around == 0.0 {
            around = if k >= 2 { size(h[(k - 1, k - 2)]) } else { 0.0 };
            around += if k + 1 < n { size(h[(k + 1, k)]) } else { 0.0 };
        }
        if size(h[(k, k - 1)]) <= (f64::EPSILON * around).max(tiny) {
            h[(k, k - 1)] = zero;
            return k;
        }
    }
    0
}

/// Applies `f` to the elements of rows `0..rows` of the columns `k` and `k + 1`.
#[inline(always)]
fn rotate_columns<T>(m: &mut Mat<T>, k: usize, rows: usize, mut f: impl FnMut(&mut T, &mut T)) {
    let (a, b) = m.as_mut().subcols_mut(k, 2).split_at_col_mut(1);
    let a = a
        .col_mut(0)
        .try_as_col_major_mut()
        .expect("contiguous columns");
    let b = b
        .col_mut(0)
        .try_as_col_major_mut()
        .expect("contiguous columns");
    for (a, b) in a.as_slice_mut()[..rows]
        .iter_mut()
        .zip(&mut b.as_slice_mut()[..rows])
    {
        f(a, b);
    }
}

/// The reflection `I - tau v v^T`, with `v = (1, v[0], v[1])`, of the elements of rows `0..rows`
/// of the three columns from `k`.
#[inline(always)]
fn reflect_columns(m: &mut Mat<f64>, k: usize, rows: usize, v: [f64; 2], tau: f64) {
    let (a, rest) = m.as_mut().subcols_mut(k, 3).split_at_col_mut(1);
    let (b, c) = rest.split_at_col_mut(1);
    let a = a
        .col_mut(0)
        .try_as_col_major_mut()
        .expect("contiguous columns");
    let b = b
        .col_mut(0)
        .try_as_col_major_mut()
        .expect("contiguous columns");
    let c = c
        .col_mut(0)
        .try_as_col_major_mut()
        .expect("contiguous columns");
    let (a, b) = (&mut a.as_slice_mut()[..rows], &mut b.as_slice_mut()[..rows]);
    for ((a, b), c) in a.iter_mut().zip(b).zip(&mut c.as_slice_mut()[..rows]) {
        let w = tau * (*a + v[0] * *b + v[1] * *c);
        *a -= w;
        *b -= w * v[0];
        *c -= w * v[1];
    }
}

/// One step of a sweep: the reflection that takes `x`, which are 2 numbers if the third is `None`, to a
/// multiple of the first unit vector, applied to `h` from both sides at `k`, in the columns from `k` on and
/// the rows before `end`, and to `z`. `chase` tells that `x` is what `h` has in the column before. Gives
/// `tau`.
#[inline(always)]
fn step(
    h: &mut Mat<f64>,
    z: &mut Mat<f64>,
    (x, y, w): (f64, f64, Option<f64>),
    k: usize,
    end: usize,
    chase: bool,
) -> f64 {
    let (n, rows) = (h.ncols(), z.nrows());
    let (three, w) = (w.is_some(), w.unwrap_or(0.0));
    let size = x.abs().max(y.abs()).max(w.abs());
    if size == 0.0 {
        return 0.0;
    }
    let (x, y, w) = (x / size, y / size, w / size);
    let alpha = -(x * x + y * y + w * w).sqrt().copysign(x);
    let v0 = x - alpha;
    let (v, tau) = ([y / v0, w / v0], -v0 / alpha);
    if chase {
        h[(k, k - 1)] = alpha * size;
        h[(k + 1, k - 1)] = 0.0;
        if three {
            h[(k + 2, k - 1)] = 0.0;
        }
    }
    for j in k..n {
        let col = &mut h.col_as_slice_mut(j)[k..];
        if three {
            let w = tau * (col[0] + v[0] * col[1] + v[1] * col[2]);
            col[0] -= w;
            col[1] -= w * v[0];
            col[2] -= w * v[1];
        } else {
            let w = tau * (col[0] + v[0] * col[1]);
            col[0] -= w;
            col[1] -= w * v[0];
        }
    }
    if three {
        reflect_columns(h, k, (k + 4).min(end), v, tau);
        reflect_columns(z, k, rows, v, tau);
    } else {
        for (m, rows) in [(h, end), (z, rows)] {
            rotate_columns(m, k, rows, |a, b| {
                let w = tau * (*a + v[0] * *b);
                *a -= w;
                *b -= w * v[0];
            });
        }
    }
    tau
}

/// A block of two, `[p, q, r, t]` row by row, whose eigenvalues are two shifts.
type Shifts = [f64; 4];

/// The first column of `(h - shift)(h - other shift)` at `m`, but for a factor, where the elements of `h`
/// around are of the size `unit`.
#[inline(always)]
fn first_column(h: &Mat<f64>, m: usize, [p, q, r, t]: Shifts, unit: f64) -> (f64, f64, f64) {
    let [a, b, c, d] = [h[(m, m)], h[(m, m + 1)], h[(m + 1, m)], h[(m + 1, m + 1)]];
    let next = h[(m + 2, m + 1)];
    // Written with differences, which are accurate where the eigenvalues are close; divided by
    // squares against overflow.
    let size = [a, b, c, d, next, p, q, r, t]
        .iter()
        .fold(unit, |s, x| s.max(x.abs()));
    let scaled = |x: f64| x / size;
    let (dp, dt) = (scaled(a - p), scaled(a - t));
    (
        dp * dt - scaled(q) * scaled(r) + scaled(b) * scaled(c),
        scaled(c) * (dp + scaled(d - t)),
        scaled(c) * scaled(next),
    )
}

/// Shifts that are no eigenvalues of the end of the block before row `i + 1`, to break a cycle.
fn exceptional(h: &Mat<f64>, i: usize) -> Shifts {
    let size = h[(i, i - 1)].abs() + h[(i - 1, i - 2)].abs();
    let t = h[(i, i)];
    [t + 0.75 * size, -0.4375 * size, size, t + 0.75 * size]
}

/// The iterations with one bulge at a time.
#[inline(always)]
fn one_by_one(h: &mut Mat<f64>, z: &mut Mat<f64>) -> bool {
    let n = h.nrows();
    let (mut end, mut left, mut since) = (n, 60 * n, 0);
    while end > 0 {
        let l = start(h, end - 1, f64::abs, 0.0);
        if l + 2 >= end {
            // One or two eigenvalues are found.
            (end, since) = (l, 0);
            continue;
        }
        if left == 0 {
            return false;
        }
        (left, since) = (left - 1, since + 1);
        let i = end - 1;
        // The shifts are the eigenvalues of the last block of two, [p, q; r, t], and now and then
        // those of another, to break a cycle.
        let shifts = match since % 10 == 0 {
            true => exceptional(h, i),
            false => [h[(i - 1, i - 1)], h[(i - 1, i)], h[(i, i - 1)], h[(i, i)]],
        };
        let unit = h[(i - 1, i - 2)].abs();
        // The sweep may start below the top of the block, where two elements under the diagonal
        // are so small together that the one above the start does not count.
        let mut m = i - 2;
        let (mut x, mut y, mut w) = loop {
            let column = first_column(h, m, shifts, unit);
            if m == l {
                break column;
            }
            let around = h[(m - 1, m - 1)].abs() + h[(m, m)].abs() + h[(m + 1, m + 1)].abs();
            if h[(m, m - 1)].abs() * (column.1.abs() + column.2.abs())
                <= f64::EPSILON * column.0.abs() * around
            {
                break column;
            }
            m -= 1;
        };
        for k in m..i {
            let three = k + 2 <= i;
            if k > m {
                (x, y) = (h[(k, k - 1)], h[(k + 1, k - 1)]);
                w = if three { h[(k + 2, k - 1)] } else { 0.0 };
            }
            let tau = step(h, z, (x, y, three.then_some(w)), k, end, k > m);
            if k == m && k > l {
                h[(k, k - 1)] *= 1.0 - tau;
            }
        }
    }
    true
}

/// The order up to which a block goes with one bulge at a time.
const SMALL: usize = 75;

pub(super) fn real(h: &mut Mat<f64>, z: &mut Mat<f64>) -> bool {
    let single = |h: &mut Mat<f64>, z: &mut Mat<f64>| {
        simd(
            #[inline(always)]
            || one_by_one(h, z),
        )
    };
    let n = h.nrows();
    if n <= SMALL {
        return single(h, z);
    }
    let (mut end, mut left, mut since) = (n, 30 * n, 0);
    while end > 0 {
        let l = start(h, end - 1, f64::abs, 0.0);
        let m = end - l;
        if m <= SMALL {
            if m > 2 {
                let (mut t, mut u) = (owned(h.as_ref().submatrix(l, l, m, m)), eye(m));
                if !single(&mut t, &mut u) {
                    return false;
                }
                h.as_mut().submatrix_mut(l, l, m, m).copy_from(&t);
                around(h, z, &u, l);
            }
            (end, since) = (l, 0);
            continue;
        }
        if left == 0 {
            return false;
        }
        (left, since) = (left - 1, since + 1);
        // Little depends on these, which were the best of a few for orders of 200 to 1000.
        let pairs = match m {
            ..150 => 5,
            150..1500 => 16,
            _ => 32,
        };
        let size = (3 * pairs).min((m - 1) / 3);
        let Some((found, mut shifts)) = deflate(h, z, end, size, single) else {
            return false;
        };
        end -= found;
        if found > 0 {
            since = 0;
        }
        // Many at once: the next window may well have more.
        if 100 * found > 14 * size {
            continue;
        }
        shifts.truncate(pairs);
        if since % 6 == 5 {
            for (j, x) in shifts.iter_mut().enumerate() {
                *x = exceptional(h, end - 1 - 2 * j);
            }
        }
        sweep(h, z, l, end, &shifts);
    }
    true
}

/// Multiplies what is above and to the right of the diagonal block of `h` at `k` by the orthogonal `u`,
/// which that block has been transformed with, and the columns of `z`.
fn around(h: &mut Mat<f64>, z: &mut Mat<f64>, u: &Mat<f64>, k: usize) {
    let (n, m) = (h.nrows(), u.nrows());
    let right = h.as_mut().submatrix_mut(k, k + m, m, n - k - m);
    let new = mul(u.transpose(), right.as_ref());
    { right }.copy_from(&new);
    for part in [
        h.as_mut().submatrix_mut(0, k, k, m),
        z.as_mut().subcols_mut(k, m),
    ] {
        let new = mul(part.as_ref(), u.as_ref());
        { part }.copy_from(&new);
    }
}

/// Aggressive early deflation: the Schur form of the last `m` rows and columns before `end` turns the
/// element before them into a column, and an eigenvalue is found where that is negligible. Gives the
/// number of those, which are last then, and the other eigenvalues of the window, the last first.
fn deflate(
    h: &mut Mat<f64>,
    z: &mut Mat<f64>,
    end: usize,
    m: usize,
    single: impl Fn(&mut Mat<f64>, &mut Mat<f64>) -> bool,
) -> Option<(usize, Vec<Shifts>)> {
    let k = end - m;
    let before = h[(k, k - 1)];
    let mut p = Pencil {
        s: owned(h.as_ref().submatrix(k, k, m, m)),
        t: None,
        q: None,
        z: eye(m),
    };
    if !single(&mut p.s, &mut p.z) {
        return None;
    }
    p.standardize_all();
    let blocks = |p: &Pencil<f64>| -> Vec<(usize, usize)> {
        let mut k = 0;
        std::iter::from_fn(|| {
            let size = (k < m).then(|| block(p.s.as_ref(), k))?;
            k += size;
            Some((k - size, size))
        })
        .collect()
    };
    let negligible = |p: &Pencil<f64>, (k, size): (usize, usize)| {
        let column = p.z[(0, k)].abs().max(p.z[(0, k + size - 1)].abs()) * before.abs();
        let mut value = p.s[(k, k)].abs();
        if size == 2 {
            value += p.s[(k + 1, k)].abs().sqrt() * p.s[(k, k + 1)].abs().sqrt();
        }
        if value == 0.0 {
            value = before.abs();
        }
        column <= (f64::EPSILON * value).max(f64::MIN_POSITIVE * m as f64 / f64::EPSILON)
    };
    let mut select = vec![false; m];
    for b in blocks(&p) {
        select[b.0..b.0 + b.1].fill(!negligible(&p, b));
    }
    if !select.is_sorted_by(|a, b| a >= b) {
        // It is a Schur form in whatever order also where eigenvalues are too close to change places.
        let _ = p.reorder(select);
    }
    let mut all = blocks(&p);
    let mut keep = m;
    while let Some(&b) = all.last()
        && negligible(&p, b)
    {
        keep = b.0;
        all.pop();
    }
    let mut shifts = Vec::with_capacity(keep / 2 + 1);
    let mut alone = None;
    for &(k, size) in all.iter().rev() {
        let x = p.s[(k, k)];
        if size == 2 {
            shifts.push([x, p.s[(k, k + 1)], p.s[(k + 1, k)], p.s[(k + 1, k + 1)]]);
        } else if let Some(other) = alone.take() {
            shifts.push([other, 0.0, 0.0, x]);
        } else {
            alone = Some(x);
        }
    }
    if let (Some(x), true) = (alone, shifts.is_empty()) {
        shifts.push([x, 0.0, 0.0, x]);
    }
    if keep == m {
        return Some((0, shifts));
    }
    // A reflection turns what is left of the column into one element again, and the block before the found
    // eigenvalues into a Hessenberg matrix.
    let mut first = 0.0;
    if keep > 0 {
        let mut x: Vec<f64> = (0..keep).map(|j| p.z[(0, j)]).collect();
        let norm = x.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut g = eye::<f64>(keep);
        if norm > 0.0 {
            let alpha = -norm.copysign(x[0]);
            first = alpha * before;
            // `1 / (alpha * (alpha - x[0]))`, whose terms have the same sign.
            let tau = 1.0 / norm / (norm + x[0].abs());
            x[0] -= alpha;
            for j in 0..keep {
                let f = tau * x[j];
                (g.col_as_slice_mut(j).iter_mut().zip(&x)).for_each(|(g, x)| *g -= f * x);
            }
        }
        let inner = p.s.as_ref().submatrix(0, 0, keep, keep);
        let inner = mul(g.transpose(), mul(inner, g.as_ref()).as_ref());
        let (inner, q) = reduce(inner, true, Par::Seq);
        let g = mul(g.as_ref(), q.expect("asked for").as_ref());
        let right = mul(
            g.transpose(),
            p.s.as_ref().submatrix(0, keep, keep, m - keep),
        );
        let columns = mul(p.z.as_ref().subcols(0, keep), g.as_ref());
        p.s.as_mut()
            .submatrix_mut(0, 0, keep, keep)
            .copy_from(&inner);
        p.s.as_mut()
            .submatrix_mut(0, keep, keep, m - keep)
            .copy_from(&right);
        p.z.as_mut().subcols_mut(0, keep).copy_from(&columns);
    }
    h[(k, k - 1)] = first;
    h.as_mut().submatrix_mut(k, k, m, m).copy_from(&p.s);
    around(h, z, &p.z, k);
    Some((m - keep, shifts))
}

/// A sweep of the block `l..end` with a bulge for each of `shifts`, three rows apart. Windows of the block
/// around all of them go on until the first bulge meets their end.
fn sweep(h: &mut Mat<f64>, z: &mut Mat<f64>, l: usize, end: usize, shifts: &[Shifts]) {
    let last = end - 1;
    // The next reflection of each bulge, the first one of which is ahead.
    let mut at = vec![l; shifts.len()];
    while let Some(&rear) = at.last()
        && rear < last
    {
        let top = rear.saturating_sub(1).max(l);
        let width = 6 * shifts.len() + 8;
        let bottom = end.min(top + width);
        let m = bottom - top;
        let (mut t, mut u) = (owned(h.as_ref().submatrix(top, top, m, m)), eye(m));
        simd(
            #[inline(always)]
            || {
                let mut moved = true;
                while std::mem::take(&mut moved) {
                    for j in 0..at.len() {
                        let k = at[j];
                        let free = j == 0 || at[j - 1] == last || at[j - 1] >= k + 4;
                        if k == last || !free || (k + 3 >= bottom && bottom < end) {
                            continue;
                        }
                        let i = k - top;
                        let three = k + 2 <= last;
                        let x = if k == l {
                            let (x, y, w) = first_column(&t, i, shifts[j], 0.0);
                            (x, y, Some(w))
                        } else {
                            (
                                t[(i, i - 1)],
                                t[(i + 1, i - 1)],
                                three.then(|| t[(i + 2, i - 1)]),
                            )
                        };
                        step(&mut t, &mut u, x, i, m, k > l);
                        at[j] += 1;
                        moved = true;
                    }
                }
            },
        );
        h.as_mut().submatrix_mut(top, top, m, m).copy_from(&t);
        around(h, z, &u, top);
    }
}

/// How many rotations of `z` wait to be applied together.
const ROTATIONS: usize = 1 << 14;

fn slice(col: MatMut<'_, c64>) -> &mut [c64] {
    let col = col.col_mut(0).try_as_col_major_mut();
    col.expect("contiguous columns").as_slice_mut()
}

/// `(a, b) = (a*cs + b*conj(sn), b*cs - a*sn)`
#[inline(always)]
fn rotate(a: &mut [c64], b: &mut [c64], cs: f64, sn: c64) {
    // By parts, in which the compiler finds vectors.
    for (a, b) in a.iter_mut().zip(b) {
        let (u, v) = (*a, *b);
        a.re = u.re * cs + (v.re * sn.re + v.im * sn.im);
        a.im = u.im * cs + (v.im * sn.re - v.re * sn.im);
        b.re = v.re * cs - (u.re * sn.re - u.im * sn.im);
        b.im = v.im * cs - (u.re * sn.im + u.im * sn.re);
    }
}

/// Applies rotations of the columns `k` and `k + 1` to `z`, one after another. Its rows do not depend on each other, so
/// some that fit into the cache go through all of them at a time.
fn rotate_all(z: &mut Mat<c64>, rotations: &[(usize, f64, c64)]) {
    const ROWS: usize = 32;
    let (m, n) = (z.nrows(), z.ncols());
    let run = |mut part: MatMut<'_, c64>| {
        let rows = part.nrows();
        let mut x: Vec<c64> = Vec::with_capacity(rows * n);
        (0..n).for_each(|j| x.extend(part.as_ref().col(j).iter()));
        simd(
            #[inline(always)]
            || {
                for &(k, cs, sn) in rotations {
                    let (a, b) = x[k * rows..(k + 2) * rows].split_at_mut(rows);
                    rotate(a, b, cs, sn);
                }
            },
        );
        part.copy_from(MatRef::from_column_major_slice(&x, rows, n));
    };
    let order = (m * rotations.len()).isqrt() / 4;
    par::with(order, |par| match par {
        Par::Seq => (0..m)
            .step_by(ROWS)
            .for_each(|i| run(z.as_mut().subrows_mut(i, ROWS.min(m - i)))),
        _ => z.as_mut().par_row_chunks_mut(ROWS).for_each(run),
    });
}

pub(super) fn complex(h: &mut Mat<c64>, z: &mut Mat<c64>) -> bool {
    let n = h.nrows();
    let (mut end, mut left, mut since) = (n, 60 * n, 0);
    let zero = c64::new(0.0, 0.0);
    let mut waiting = Vec::with_capacity(ROTATIONS + n);
    while end > 0 {
        let l = start(h, end - 1, |x: c64| x.re.abs() + x.im.abs(), zero);
        if l + 1 >= end {
            (end, since) = (l, 0);
            continue;
        }
        if left == 0 {
            return false;
        }
        (left, since) = (left - 1, since + 1);
        let i = end - 1;
        // The eigenvalue of the last block of two that is nearer to its last element.
        let (a, b, c, d) = (h[(i - 1, i - 1)], h[(i - 1, i)], h[(i, i - 1)], h[(i, i)]);
        let p = (a - d) * 0.5;
        let unit = p.norm().max(b.norm()).max(c.norm());
        let mut root = ((p / unit) * (p / unit) + (b / unit) * (c / unit)).sqrt() * unit;
        if p.re * root.re + p.im * root.im < 0.0 {
            root = -root;
        }
        let mut shift = d;
        if p + root != zero {
            // By parts near one: a quotient of complex numbers squares the denominator, which underflows.
            shift -= b * ((c / unit) / ((p + root) / unit));
        }
        if since % 10 == 0 {
            shift = d + c64::new(0.75, 0.5) * c.norm();
        }
        // The sweep may start below the top of the block, where two elements under the diagonal
        // are so small together that the one above the start does not count.
        let mut m = i - 1;
        let (mut x, mut y) = loop {
            let column = (h[(m, m)] - shift, h[(m + 1, m)]);
            if m == l {
                break column;
            }
            let around = h[(m - 1, m - 1)].norm() + h[(m, m)].norm() + h[(m + 1, m + 1)].norm();
            if h[(m, m - 1)].norm() * column.1.norm() <= f64::EPSILON * column.0.norm() * around {
                break column;
            }
            m -= 1;
        };
        for k in m..i {
            if k > m {
                (x, y) = (h[(k, k - 1)], h[(k + 1, k - 1)]);
            }
            // The rotation [[cs, sn], [-conj(sn), cs]] that takes (x, y) to (r, 0).
            let (ax, ay) = (x.norm(), y.norm());
            if ay == 0.0 {
                continue;
            }
            let r = ax.hypot(ay);
            let phase = if ax == 0.0 {
                c64::new(1.0, 0.0)
            } else {
                x / ax
            };
            let (cs, sn) = (ax / r, phase * y.conj() / r);
            if k > m {
                h[(k, k - 1)] = phase * r;
                h[(k + 1, k - 1)] = zero;
            } else if k > l {
                h[(k, k - 1)] *= cs;
            }
            for j in k..n {
                let col = &mut h.col_as_slice_mut(j)[k..k + 2];
                let (u, v) = (col[0], col[1]);
                col[0] = u * cs + sn * v;
                col[1] = v * cs - sn.conj() * u;
            }
            let (a, b) = h.as_mut().subcols_mut(k, 2).split_at_col_mut(1);
            let (a, b) = (slice(a), slice(b));
            let rows = (k + 3).min(end);
            simd(
                #[inline(always)]
                || rotate(&mut a[..rows], &mut b[..rows], cs, sn),
            );
            waiting.push((k, cs, sn));
        }
        if waiting.len() >= ROTATIONS {
            rotate_all(z, &waiting);
            waiting.clear();
        }
    }
    rotate_all(z, &waiting);
    true
}
