//! Least squares with variables that must not be negative, by the active set method of Lawson and
//! Hanson, "Solving Least Squares Problems" (1974), chapter 23.

use faer::Mat;
use numers::{Array, Error, Result};

use super::vector::{array, elements, fast_dot, matrix, norm, value};
use crate::par::simd;

/// The solution of a problem for [`solve`].
pub(super) struct NonNegative {
    pub x: Vec<f64>,
    /// The norm of the residuals.
    pub residual: f64,
    /// Whether the iterations sufficed.
    pub converged: bool,
}

/// The rotation that takes `(a, b)` to `(r, 0)`: its cosine, sine, and `r`.
fn rotation(a: f64, b: f64) -> (f64, f64, f64) {
    let r = a.hypot(b);
    if r == 0.0 {
        (0.0, 1.0, 0.0)
    } else {
        (a / r, b / r, r)
    }
}

/// The least squares solution of `a x = b` with `x >= 0`, after at most `maxiter` changes of the
/// variables that are not 0. Works in the memory of `a` and `b`.
pub(super) fn solve(mut a: Mat<f64>, mut b: Vec<f64>, maxiter: usize) -> NonNegative {
    let (m, n) = (a.nrows(), a.ncols());
    let mut x = vec![0.0; n];
    // The columns of variables that may be positive come first; `a` and `b` are kept multiplied
    // with the orthogonal matrix that makes these columns triangular.
    let mut order: Vec<usize> = (0..n).collect();
    let mut set = 0;
    let mut iterations = 0;
    let mut converged = true;
    // The solution for the free variables alone.
    let free = |a: &Mat<f64>, b: &[f64], order: &[usize], set: usize| {
        let mut z = b[..set].to_vec();
        for i in (0..set).rev() {
            let col = a.col_as_slice(order[i]);
            z[i] /= col[i];
            let t = z[i];
            for (z, a) in z[..i].iter_mut().zip(col) {
                *z -= a * t;
            }
        }
        z
    };
    'outer: while set < n.min(m) {
        // How much freeing each of the other variables would gain.
        let mut gain = Vec::with_capacity(n - set);
        simd(
            #[inline(always)]
            || {
                for (at, &k) in order.iter().enumerate().skip(set) {
                    let col = &a.col_as_slice(k)[set..];
                    gain.push((fast_dot(col, &b[set..]), at));
                }
            },
        );
        // The best of them that is independent of the free ones and does become positive.
        let (at, head, turned) = loop {
            let Some(best) = (0..gain.len())
                .filter(|&k| gain[k].0 > 0.0)
                .reduce(|t, k| if gain[k].0 > gain[t].0 { k } else { t })
            else {
                break 'outer;
            };
            let at = gain[best].1;
            let col = a.col_as_slice(order[at]);
            let above = norm(&col[..set]);
            let size = norm(&col[set..]);
            let head = if col[set] > 0.0 { -size } else { size };
            if above + size * 0.01 > above {
                let mut z = b.clone();
                reflect(col, head, set, &mut z);
                if z[set] / head > 0.0 {
                    break (at, head, z);
                }
            }
            gain.swap_remove(best);
        };
        b = turned;
        order.swap(set, at);
        let pivot = order[set];
        let v = a.col_as_slice(pivot).to_vec();
        simd(
            #[inline(always)]
            || {
                for &j in &order[set + 1..] {
                    reflect(&v, head, set, a.col_as_slice_mut(j));
                }
            },
        );
        let col = a.col_as_slice_mut(pivot);
        col[set] = head;
        col[set + 1..].fill(0.0);
        set += 1;
        let mut z = free(&a, &b, &order, set);
        loop {
            iterations += 1;
            if iterations > maxiter {
                converged = false;
                break 'outer;
            }
            // How far to the solution all free variables stay positive.
            let mut alpha = 2.0;
            let mut hit = 0;
            for (i, &z) in z.iter().enumerate() {
                if z <= 0.0 {
                    let t = x[order[i]] / (x[order[i]] - z);
                    if t < alpha {
                        (alpha, hit) = (t, i);
                    }
                }
            }
            if alpha == 2.0 {
                break;
            }
            for (i, &z) in z.iter().enumerate() {
                x[order[i]] += alpha * (z - x[order[i]]);
            }
            // Hold that variable at 0, and any other that rounding took there.
            let mut next = Some(hit);
            while let Some(i) = next {
                x[order[i]] = 0.0;
                remove(&mut a, &mut b, &mut order, &mut set, i);
                next = (0..set).find(|&i| x[order[i]] <= 0.0);
            }
            z = free(&a, &b, &order, set);
        }
        for (i, &z) in z.iter().enumerate() {
            x[order[i]] = z;
        }
    }
    NonNegative {
        x,
        residual: norm(&b[set.min(m)..]),
        converged,
    }
}

/// Applies the reflection that takes `v[from..]` to `(head, 0, ...)` to `x[from..]`.
#[inline(always)]
fn reflect(v: &[f64], head: f64, from: usize, x: &mut [f64]) {
    let first = v[from] - head;
    let scale = first * head;
    if scale == 0.0 {
        return;
    }
    let tail = fast_dot(&v[from + 1..], &x[from + 1..]);
    let t = (first * x[from] + tail) / scale;
    x[from] += t * first;
    for (x, v) in x[from + 1..].iter_mut().zip(&v[from + 1..]) {
        *x += t * v;
    }
}

/// Takes free variable `i` out of the first `set` columns, which it makes triangular again.
fn remove(a: &mut Mat<f64>, b: &mut [f64], order: &mut [usize], set: &mut usize, i: usize) {
    let out = order[i];
    for j in i + 1..*set {
        let col = order[j];
        order[j - 1] = col;
        let (c, s, r) = rotation(a[(j - 1, col)], a[(j, col)]);
        a[(j - 1, col)] = r;
        a[(j, col)] = 0.0;
        let turn = |x: &mut [f64]| {
            let (p, q) = (x[j - 1], x[j]);
            x[j - 1] = c * p + s * q;
            x[j] = c * q - s * p;
        };
        for l in (0..a.ncols()).filter(|&l| l != col) {
            turn(a.col_as_slice_mut(l));
        }
        turn(b);
    }
    *set -= 1;
    order[*set] = out;
}

/// `scipy.optimize.nnls`: the `x` without negative elements that minimizes the norm of `a @ x - b`,
/// and that norm. An error after `maxiter` iterations, by default 3 for each column.
pub fn nnls(a: &Array, b: &Array, maxiter: Option<usize>) -> Result<(Array, f64)> {
    let &[m, n] = a.shape() else {
        return Err(value(format!(
            "Expected a 2D array, but the shape of A is {:?}",
            a.shape()
        )));
    };
    let b = elements(b)?;
    if b.len() != m {
        return Err(value(format!(
            "Incompatible dimensions. The first dimension of A is {m}, while the shape of b is ({},)",
            b.len()
        )));
    }
    let r = solve(matrix(a, m, n)?, b, maxiter.unwrap_or(3 * n));
    if !r.converged {
        return Err(Error::Runtime(
            "Maximum number of iterations reached.".into(),
        ));
    }
    Ok((array(&r.x), r.residual))
}
