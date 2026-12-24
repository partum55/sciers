//! The Sylvester equation `a x + x b = c` with (quasi-)triangular `a` and `b`, by substitution,
//! in halves for large ones.

use faer::linalg::matmul::matmul;
use faer::reborrow::*;
use faer::{Accum, MatMut, MatRef, Par};

use super::{Num, block, max_abs};
use crate::par;

/// Solves the system of `rhs.len()` unknowns with the matrix `m`, row by row, by Gaussian
/// elimination with complete pivoting; `rhs` becomes the solution.
///
/// Pivots smaller than `smin` are replaced by it, and `true` returned. With `smin` 0, the
/// unknown of a pivot of 0 is 0 if its right-hand side is, else infinite.
pub(super) fn small_solve<W: Num>(m: &mut [W], rhs: &mut [W], smin: f64) -> bool {
    let n = rhs.len();
    let mut order: Vec<usize> = (0..n).collect();
    let mut perturbed = false;
    for k in 0..n {
        let (mut at, mut big) = ((k, k), 0.0);
        for i in k..n {
            for j in k..n {
                if m[i * n + j].modulus() > big {
                    (at, big) = ((i, j), m[i * n + j].modulus());
                }
            }
        }
        rhs.swap(k, at.0);
        for j in 0..n {
            m.swap(k * n + j, at.0 * n + j);
        }
        order.swap(k, at.1);
        for i in 0..n {
            m.swap(i * n + k, i * n + at.1);
        }
        if big < smin || big.is_nan() {
            perturbed = true;
            m[k * n + k] = W::parts(smin, 0.0);
        }
        let pivot = m[k * n + k];
        if pivot == W::zero() {
            perturbed = true;
            continue;
        }
        for i in k + 1..n {
            let l = m[i * n + k].over(pivot);
            if l == W::zero() {
                continue;
            }
            for j in k..n {
                let u = m[k * n + j];
                m[i * n + j] += -(l * u);
            }
            let v = rhs[k];
            rhs[i] += -(l * v);
        }
    }
    let mut x = vec![W::zero(); n];
    for k in (0..n).rev() {
        let mut v = rhs[k];
        for j in k + 1..n {
            if m[k * n + j] != W::zero() && x[j] != W::zero() {
                v += -(m[k * n + j] * x[j]);
            }
        }
        let pivot = m[k * n + k];
        x[k] = match pivot == W::zero() {
            true if v == W::zero() => v,
            true => W::parts(f64::INFINITY.copysign(v.re()), 0.0),
            false => v.over(pivot),
        };
    }
    for (k, v) in x.into_iter().enumerate() {
        rhs[order[k]] = v;
    }
    perturbed
}

/// Below this order, `x` is found block by block.
const LEAF: usize = 32;

fn leaf<W: Num>(a: MatRef<'_, W>, b: MatRef<'_, W>, mut c: MatMut<'_, W>, smin: f64) -> bool {
    let (m, n) = (a.nrows(), b.nrows());
    let zero = W::zero();
    let mut perturbed = false;
    let mut l = 0;
    while l < n {
        let nb = block(b, l);
        let mut end = m;
        while end > 0 {
            let mb = 1 + usize::from(end >= 2 && a[(end - 1, end - 2)] != zero);
            let i0 = end - mb;
            let size = mb * nb;
            let mut system = vec![zero; size * size];
            let mut rhs = vec![zero; size];
            for i in 0..mb {
                for j in 0..nb {
                    let mut v = c[(i0 + i, l + j)];
                    for h in end..m {
                        let (x, y) = (a[(i0 + i, h)], c[(h, l + j)]);
                        if x != zero && y != zero {
                            v += -(x * y);
                        }
                    }
                    for h in 0..l {
                        let (x, y) = (c[(i0 + i, h)], b[(h, l + j)]);
                        if x != zero && y != zero {
                            v += -(x * y);
                        }
                    }
                    let row = i * nb + j;
                    rhs[row] = v;
                    for h in 0..mb {
                        system[row * size + h * nb + j] += a[(i0 + i, i0 + h)];
                    }
                    for h in 0..nb {
                        system[row * size + i * nb + h] += b[(l + h, l + j)];
                    }
                }
            }
            perturbed |= small_solve(&mut system, &mut rhs, smin);
            for i in 0..mb {
                for j in 0..nb {
                    c[(i0 + i, l + j)] = rhs[i * nb + j];
                }
            }
            end = i0;
        }
        l += nb;
    }
    perturbed
}

/// Near the middle of a (quasi-)triangular matrix, not through a block of it.
pub(super) fn split<W: Num>(a: MatRef<'_, W>) -> usize {
    let k = a.nrows() / 2;
    k + usize::from(a[(k, k - 1)] != W::zero())
}

fn halves<W: Num>(
    a: MatRef<'_, W>,
    b: MatRef<'_, W>,
    c: MatMut<'_, W>,
    smin: f64,
    par: Par,
) -> bool {
    let (m, n) = (a.nrows(), b.nrows());
    if m <= LEAF && n <= LEAF {
        return leaf(a, b, c, smin);
    }
    let minus = -W::one();
    if m >= n {
        let k = split(a);
        let (mut top, mut bottom) = c.split_at_row_mut(k);
        let low = halves(
            a.submatrix(k, k, m - k, m - k),
            b,
            bottom.rb_mut(),
            smin,
            par,
        );
        matmul(
            top.rb_mut(),
            Accum::Add,
            a.submatrix(0, k, k, m - k),
            bottom.rb(),
            minus,
            par,
        );
        low | halves(a.submatrix(0, 0, k, k), b, top, smin, par)
    } else {
        let k = split(b);
        let (mut left, mut right) = c.split_at_col_mut(k);
        let low = halves(a, b.submatrix(0, 0, k, k), left.rb_mut(), smin, par);
        matmul(
            right.rb_mut(),
            Accum::Add,
            left.rb(),
            b.submatrix(0, k, k, n - k),
            minus,
            par,
        );
        low | halves(a, b.submatrix(k, k, n - k, n - k), right, smin, par)
    }
}

/// Overwrites `c` with the `x` of `a x + x b = c`.
///
/// Where an eigenvalue of `a` is nearly the negative of one of `b`, the coefficients are
/// perturbed and `true` returned; with `exact`, only where they are equal, and nothing is
/// perturbed.
///
/// ponytail: no scaling against overflow, as LAPACK's `trsyl` has; add it if a solution near the
/// limits of the numbers is to be found.
pub(super) fn solve<W: Num>(
    a: MatRef<'_, W>,
    b: MatRef<'_, W>,
    c: MatMut<'_, W>,
    exact: bool,
) -> bool {
    if a.nrows() == 0 || b.nrows() == 0 {
        return false;
    }
    let smin = match exact {
        true => 0.0,
        false => (W::EPS * max_abs(a).max(max_abs(b))).max(f64::MIN_POSITIVE),
    };
    par::with(a.nrows().max(b.nrows()), |par| halves(a, b, c, smin, par))
}
