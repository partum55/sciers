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

use faer::{Mat, c64};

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
        // The sum and the product of the two shifts: those of the eigenvalues of the last block,
        // and now and then others, to break a cycle. All divided by `unit` against underflow.
        let last = [h[(i - 1, i - 1)], h[(i - 1, i)], h[(i, i - 1)], h[(i, i)]];
        let first = [h[(l, l)], h[(l, l + 1)], h[(l + 1, l)], h[(l + 1, l + 1)]];
        let next = h[(l + 2, l + 1)];
        let unit = last
            .iter()
            .chain(&first)
            .fold(next.abs(), |m, x| m.max(x.abs()));
        let [a, b, c, d] = last.map(|x| x / unit);
        let (mut sum, mut product) = (a + d, a * d - b * c);
        if since % 10 == 0 {
            let s = c.abs() + (h[(i - 1, i - 2)] / unit).abs();
            (sum, product) = (2.0 * d + 1.5 * s, d * d + 1.5 * d * s + s * s);
        }
        let [a, b, c, d] = first.map(|x| x / unit);
        let mut x = a * a + b * c - sum * a + product;
        let mut y = c * (a + d - sum);
        let mut w = c * (next / unit);
        for k in l..i {
            let three = k + 2 <= i;
            if k > l {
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
            if k > l {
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

pub(super) fn complex(h: &mut Mat<c64>, z: &mut Mat<c64>) -> bool {
    let n = h.nrows();
    let (mut end, mut left, mut since) = (n, 60 * n, 0);
    let zero = c64::new(0.0, 0.0);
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
            shift -= b * (c / (p + root));
        }
        if since % 10 == 0 {
            shift = d + c64::new(0.75, 0.5) * c.norm();
        }
        let (mut x, mut y) = (h[(l, l)] - shift, h[(l + 1, l)]);
        for k in l..i {
            if k > l {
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
            if k > l {
                h[(k, k - 1)] = phase * r;
                h[(k + 1, k - 1)] = zero;
            }
            for j in k..n {
                let col = &mut h.col_as_slice_mut(j)[k..k + 2];
                let (u, v) = (col[0], col[1]);
                col[0] = u * cs + sn * v;
                col[1] = v * cs - sn.conj() * u;
            }
            for (m, rows) in [(&mut *h, (k + 3).min(end)), (&mut *z, n)] {
                rotate_columns(m, k, rows, |a, b| {
                    let (u, v) = (*a, *b);
                    *a = u * cs + v * sn.conj();
                    *b = v * cs - u * sn;
                });
            }
        }
    }
    true
}
