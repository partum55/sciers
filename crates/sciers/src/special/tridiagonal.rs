//! One eigenvalue or eigenvector of a tridiagonal matrix in memory of the order of its size,
//! for the series of the Mathieu, spheroidal and ellipsoidal functions. The products of the
//! elements beside the diagonal, `upper[i] * lower[i]`, must not be negative.

// The loops read several arrays, and `i - 1` of some.
#![allow(clippy::needless_range_loop)]

/// The eigenvalue `index`, counted from the smallest, near `guess` if that is a good one.
///
/// Steps of Rayleigh's quotient with a vector from a twisted factorization, whose signs also count
/// the eigenvalues below a point, inside an interval that this count halves where a step fails.
pub(super) fn eigenvalue(
    diagonal: &[f64],
    upper: &[f64],
    lower: &[f64],
    index: usize,
    guess: f64,
) -> f64 {
    let n = diagonal.len();
    let mut space = vec![0.0; 3 * n + 1];
    let (down, rest) = space.split_at_mut(n);
    // The products of the elements beside the diagonal, with a 0 before and after them.
    let (up, product) = rest.split_at_mut(n);
    for i in 1..n {
        product[i] = upper[i - 1] * lower[i - 1];
    }
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n {
        let beside = product[i].sqrt() + product[i + 1].sqrt();
        low = low.min(diagonal[i] - beside);
        high = high.max(diagonal[i] + beside);
    }
    let size = 1e-15 * low.abs().max(high.abs());
    let nonzero = |d: f64| if d == 0.0 { -1e-300 } else { d };
    let mut x = guess;
    for _ in 0..200 {
        if !(x > low && x < high) {
            x = low + 0.5 * (high - low);
            if x <= low || x >= high {
                break;
            }
        }
        // `down[i]` are the pivots from the top and `up[i]` those from the bottom.
        let mut d = 1.0;
        for i in 0..n {
            d = nonzero(diagonal[i] - x - product[i] / d);
            down[i] = d;
        }
        d = 1.0;
        for i in (0..n).rev() {
            d = nonzero(diagonal[i] - x - product[i + 1] / d);
            up[i] = d;
        }
        // The pivot where both meet, the smallest of which is next to 0 at an eigenvalue.
        let meet = |i: usize| match i + 1 < n {
            true => down[i] - product[i + 1] / up[i + 1],
            false => down[i],
        };
        let (mut twist, mut gamma) = (0, f64::INFINITY);
        for i in 0..n {
            let g = meet(i);
            if g.abs() < gamma.abs() {
                (twist, gamma) = (i, g);
            }
        }
        // The square of the length of the vector that is 1 at `twist`, of the symmetric matrix.
        let (mut square, mut v) = (1.0, 1.0);
        for i in (0..twist).rev() {
            v *= product[i + 1] / (down[i] * down[i]);
            square += v;
        }
        v = 1.0;
        for i in twist + 1..n {
            v *= product[i] / (up[i] * up[i]);
            square += v;
        }
        let others = down[..twist].iter().chain(&up[twist + 1..n]);
        let below = others.filter(|&&d| d < 0.0).count();
        if below + usize::from(gamma < 0.0) > index {
            high = x;
        } else {
            low = x;
        }
        let step = gamma / square;
        // The nearest eigenvalue is the one that is looked for if as many are below.
        if below != index || !(step.is_finite() && square.is_finite()) {
            x = f64::NAN;
            continue;
        }
        x += step;
        // What is left is the square of the step over the distance to the next eigenvalue.
        if step.abs() <= (1e-10 * x.abs()).max(size) {
            return x;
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
