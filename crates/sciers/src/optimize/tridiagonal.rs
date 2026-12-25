//! The least of a quadratic function with a tridiagonal matrix inside a ball, after Moré and
//! Sorensen.

use super::vector::{dot, norm, step};

/// `L @ D @ L.T` of `T + shift * I`, or `None` where that is not positive definite.
fn factor(diagonal: &[f64], off: &[f64], shift: f64) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut d = Vec::with_capacity(diagonal.len());
    let mut l = Vec::with_capacity(off.len());
    d.push(diagonal[0] + shift);
    for (i, &e) in off.iter().enumerate() {
        if d[i].is_nan() || d[i] <= 0.0 {
            return None;
        }
        l.push(e / d[i]);
        d.push(diagonal[i + 1] + shift - e * l[i]);
    }
    let last = *d.last().expect("at least one");
    (last > 0.0).then_some((d, l))
}

fn solve_factored((d, l): &(Vec<f64>, Vec<f64>), b: &[f64]) -> Vec<f64> {
    let mut x = b.to_vec();
    for i in 1..x.len() {
        x[i] -= l[i - 1] * x[i - 1];
    }
    for (x, d) in x.iter_mut().zip(d) {
        *x /= d;
    }
    for i in (1..x.len()).rev() {
        x[i - 1] -= l[i - 1] * x[i];
    }
    x
}

/// The `h` with `||h|| <= radius` that lowers `g * h[0] + h @ T @ h / 2` the most, and the
/// multiplier of the constraint, which is 0 inside the ball. `off` holds one value less than
/// `diagonal`. `None` for values that are not finite.
pub(super) fn solve(diagonal: &[f64], off: &[f64], g: f64, radius: f64) -> Option<(Vec<f64>, f64)> {
    let n = diagonal.len();
    let mut rhs = vec![0.0; n];
    rhs[0] = -g;
    // The rows of Gershgorin bound the eigenvalues.
    let (mut lowest, mut least) = (f64::INFINITY, f64::INFINITY);
    for (i, &d) in diagonal.iter().enumerate() {
        let around = [i.checked_sub(1), Some(i)];
        let row: f64 = around
            .iter()
            .filter_map(|j| j.and_then(|j| off.get(j)))
            .map(|v| v.abs())
            .sum();
        lowest = lowest.min(d - row);
        least = least.min(d);
    }
    let mut lower = (-least).max(0.0);
    let mut upper = (g.abs() / radius - lowest).max(0.0);
    if !upper.is_finite() {
        return None;
    }
    if let Some(f) = factor(diagonal, off, 0.0) {
        let h = solve_factored(&f, &rhs);
        if norm(&h) <= radius {
            return Some((h, 0.0));
        }
    }
    let mut lambda = lower;
    let mut best: Option<(Vec<f64>, f64)> = None;
    for _ in 0..200 {
        let Some(f) = factor(diagonal, off, lambda) else {
            lower = lower.max(lambda);
            lambda = lower + 0.5 * (upper - lower);
            if lambda <= lower {
                lambda = lower.next_up();
                upper = upper.max(lambda);
            }
            continue;
        };
        let h = solve_factored(&f, &rhs);
        let length = norm(&h);
        if (length - radius).abs() <= 1e-11 * radius {
            return Some((h, lambda));
        }
        if length > radius {
            lower = lambda;
        } else {
            upper = lambda;
            best = Some((h.clone(), lambda));
        }
        let q = dot(&h, &solve_factored(&f, &h));
        let mut next = lambda + (length * length / q) * ((length - radius) / radius);
        if !(next > lower && next < upper) {
            next = lower + 0.5 * (upper - lower);
        }
        if next == lambda || next <= lower || next >= upper {
            break;
        }
        lambda = next;
    }
    // The multiplier cannot be told from its bound: go to the edge along the eigenvector there.
    let (h, lambda) = best?;
    let f = factor(diagonal, off, lambda)?;
    let mut z = vec![1.0; n];
    for _ in 0..3 {
        let y = solve_factored(&f, &z);
        let size = norm(&y);
        z = y.iter().map(|y| y / size).collect();
    }
    let (b, c) = (dot(&h, &z), dot(&h, &h) - radius * radius);
    let root = (b * b - c).sqrt();
    let t = if b >= 0.0 { -b + root } else { -b - root };
    let out = step(&h, t, &z);
    out.iter().all(|v| v.is_finite()).then_some((out, lambda))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inside_on_the_edge_and_near_the_hard_case() {
        let (h, lambda) = solve(&[2.0, 2.0], &[0.0], 1.0, 10.0).unwrap();
        assert!(lambda == 0.0 && (h[0] + 0.5).abs() < 1e-14);
        let (h, lambda) = solve(&[1.0, 3.0], &[1.0], 5.0, 1.0).unwrap();
        assert!(lambda > 0.0 && (norm(&h) - 1.0).abs() < 1e-9);
        // An eigenvalue of -1 whose vector the gradient barely touches.
        let (h, lambda) = solve(&[1.0, -1.0], &[1e-9], 1.0, 3.0).unwrap();
        assert!((lambda - 1.0).abs() < 1e-6 && (norm(&h) - 3.0).abs() < 1e-6);
        assert!(solve(&[f64::NAN], &[], 1.0, 1.0).is_none());
    }
}
