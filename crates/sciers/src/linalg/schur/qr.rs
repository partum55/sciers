//! The QR iterations on an upper Hessenberg matrix: Francis' implicit double shift for a real one
//! and an implicit single shift for a complex one (Golub and Van Loan, "Matrix Computations",
//! section 7.5). The multishift iterations of `faer` are private to it, and its QZ iterations on
//! `(h, I)` do not converge on some matrices.
//!
//! `h` becomes the (quasi-)triangular Schur form, and `z` is multiplied from the right by the
//! transformations. `false` if the iterations do not converge. The elements of `h` are at most
//! about 1.
//!
//! ponytail: one bulge at a time on one thread; chains of bulges and aggressive early deflation if
//! large matrices are to be faster.

use faer::{Mat, MatMut, MatRef, Par, c64};
use rayon::prelude::*;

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

pub(super) fn real(h: &mut Mat<f64>, z: &mut Mat<f64>) -> bool {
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
        let [mut p, mut q, mut r, mut t] =
            [h[(i - 1, i - 1)], h[(i - 1, i)], h[(i, i - 1)], h[(i, i)]];
        if since % 10 == 0 {
            let size = r.abs() + h[(i - 1, i - 2)].abs();
            [p, q, r, t] = [t + 0.75 * size, -0.4375 * size, size, t + 0.75 * size];
        }
        let unit = [p, q, r, t, h[(i - 1, i - 2)]]
            .iter()
            .fold(0.0, |m: f64, x| m.max(x.abs()));
        // The sweep may start below the top of the block, where two elements under the diagonal
        // are so small together that the one above the start does not count.
        let mut m = i - 2;
        let (mut x, mut y, mut w) = loop {
            let [a, b, c, d] = [h[(m, m)], h[(m, m + 1)], h[(m + 1, m)], h[(m + 1, m + 1)]];
            let next = h[(m + 2, m + 1)];
            // The first column of (h - shift)(h - other shift), written with differences, which
            // are accurate where the eigenvalues are close; divided by squares against overflow.
            let size = [a, b, c, d, next].iter().fold(unit, |s, x| s.max(x.abs()));
            let scaled = |x: f64| x / size;
            let (dp, dt) = (scaled(a - p), scaled(a - t));
            let column = (
                dp * dt - scaled(q) * scaled(r) + scaled(b) * scaled(c),
                scaled(c) * (dp + scaled(d - t)),
                scaled(c) * scaled(next),
            );
            if m == l {
                break column;
            }
            let around = h[(m - 1, m - 1)].abs() + a.abs() + d.abs();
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
            let size = x.abs().max(y.abs()).max(w.abs());
            if size == 0.0 {
                continue;
            }
            let (x, y, w) = (x / size, y / size, w / size);
            let alpha = -(x * x + y * y + w * w).sqrt().copysign(x);
            let v0 = x - alpha;
            let (v, tau) = ([y / v0, w / v0], -v0 / alpha);
            if k > m {
                h[(k, k - 1)] = alpha * size;
                h[(k + 1, k - 1)] = 0.0;
                if three {
                    h[(k + 2, k - 1)] = 0.0;
                }
            } else if k > l {
                h[(k, k - 1)] *= 1.0 - tau;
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
                reflect_columns(z, k, n, v, tau);
            } else {
                for (m, rows) in [(&mut *h, end), (&mut *z, n)] {
                    rotate_columns(m, k, rows, |a, b| {
                        let w = tau * (*a + v[0] * *b);
                        *a -= w;
                        *b -= w * v[0];
                    });
                }
            }
        }
    }
    true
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
