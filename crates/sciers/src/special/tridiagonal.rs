//! One eigenvalue or eigenvector of a tridiagonal matrix in memory of the order of its size,
//! for the series of the Mathieu, spheroidal and ellipsoidal functions. The products of the
//! elements beside the diagonal, `upper[i] * lower[i]`, must not be negative.

// The loops read several arrays, and `i - 1` of some.
#![allow(clippy::needless_range_loop)]

/// The eigenvalue `index`, counted from the smallest, by bisection (Sturm sequences).
pub(super) fn eigenvalue(diagonal: &[f64], upper: &[f64], lower: &[f64], index: usize) -> f64 {
    let n = diagonal.len();
    let product = |i: usize| upper[i] * lower[i];
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n {
        let before = if i > 0 { product(i - 1).sqrt() } else { 0.0 };
        let after = if i + 1 < n { product(i).sqrt() } else { 0.0 };
        low = low.min(diagonal[i] - before - after);
        high = high.max(diagonal[i] + before + after);
    }
    // How many eigenvalues are below `x`.
    let below = |x: f64| {
        let mut d = 1.0;
        let mut count = 0;
        for i in 0..n {
            d = diagonal[i] - x - if i > 0 { product(i - 1) / d } else { 0.0 };
            if d == 0.0 {
                d = -1e-300;
            }
            count += usize::from(d < 0.0);
        }
        count
    };
    for _ in 0..200 {
        let middle = low + 0.5 * (high - low);
        if middle <= low || middle >= high {
            break;
        }
        if below(middle) > index {
            high = middle;
        } else {
            low = middle;
        }
    }
    low + 0.5 * (high - low)
}

/// An eigenvector of the eigenvalue `value`, its largest part about 1, with small parts as
/// accurate as large ones (twisted factorizations).
pub(super) fn eigenvector(diagonal: &[f64], upper: &[f64], lower: &[f64], value: f64) -> Vec<f64> {
    let n = diagonal.len();
    let nonzero = |d: f64| if d == 0.0 { 1e-300 } else { d };
    let (mut down, mut up) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let before = if i > 0 {
            upper[i - 1] * lower[i - 1] / down[i - 1]
        } else {
            0.0
        };
        down[i] = nonzero(diagonal[i] - value - before);
    }
    for i in (0..n).rev() {
        let after = if i + 1 < n {
            upper[i] * lower[i] / up[i + 1]
        } else {
            0.0
        };
        up[i] = nonzero(diagonal[i] - value - after);
    }
    let gamma = |i: usize| (down[i] + up[i] - (diagonal[i] - value)).abs();
    let twist = (0..n)
        .min_by(|&i, &j| gamma(i).total_cmp(&gamma(j)))
        .unwrap_or(0);
    let mut v = vec![0.0; n];
    v[twist] = 1.0;
    for i in (0..twist).rev() {
        v[i] = -upper[i] / down[i] * v[i + 1];
    }
    for i in twist + 1..n {
        v[i] = -lower[i - 1] / up[i] * v[i - 1];
    }
    v
}
