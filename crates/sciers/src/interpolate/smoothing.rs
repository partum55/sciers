//! Splines that need not go through the points: that of FITPACK's `curfit`, which chooses the knots,
//! and the one that penalizes the second derivative.

use faer::MatMut;
use numers::{Array, Error, Result};

use super::bspline::{BSpline, Triangle, basis, find, not_a_knot};
use super::{Rows, value, vector};
use crate::field::store;
use crate::linalg::Trans;
use crate::linalg::factor::BandLu;
use crate::optimize::bounded;

/// How [`smooth_fit`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitStatus {
    /// The sum of squares is that asked for.
    Smoothed,
    /// The spline is one polynomial, the best one.
    Polynomial,
    /// The search for the smoothness broke off: the sum of squares is too small to reach.
    Impossible,
    /// Too many iterations.
    MaxIterations,
}

/// What [`smooth_fit`] found.
#[derive(Clone, Debug)]
pub struct SmoothFit {
    /// The spline.
    pub spline: BSpline,
    /// The weighted sum of squares of what is left of the data.
    pub residual: f64,
    /// How the search ended.
    pub status: FitStatus,
}

/// A fit in the making.
struct Fit<'a> {
    x: &'a [f64],
    y: &'a Rows<f64>,
    w: &'a [f64],
    k: usize,
}

impl Fit<'_> {
    /// The squares of what the spline leaves at each point.
    fn squares(&self, t: &[f64], c: &Rows<f64>) -> Vec<f64> {
        let mut h = Vec::new();
        let left = |i: usize, h: &mut Vec<f64>| {
            let x = self.x[i];
            let at = find(t, self.k, x, true).unwrap_or(self.k);
            basis(t, self.k, x, at, 0, h);
            (0..self.y.width)
                .map(|j| {
                    let s: f64 = h
                        .iter()
                        .enumerate()
                        .map(|(a, h)| h * c.row(at - self.k + a)[j])
                        .sum();
                    (self.w[i] * (s - self.y.row(i)[j])).powi(2)
                })
                .sum::<f64>()
        };
        (0..self.x.len()).map(|i| left(i, &mut h)).collect()
    }
}

/// The jumps of the highest derivative of each B-spline at the inner knots, up to a factor.
fn jumps(t: &[f64], k: usize) -> Vec<Vec<f64>> {
    let pieces = t.len() - 2 * k - 1;
    let unit = ((t[t.len() - k - 1] - t[k]) / pieces as f64).powi(k as i32);
    (0..pieces - 1)
        .map(|r| {
            let at = r + k + 1;
            (r..r + k + 2)
                .map(|i| {
                    let others = (i..i + k + 2).filter(|&s| s != at);
                    let product: f64 = others.map(|s| t[at] - t[s]).product();
                    (t[i + k + 1] - t[i]) / product * unit
                })
                .collect()
        })
        .collect()
}

/// The spline of degree `k` on `[from, to]` with as few knots as the algorithm of P. Dierckx's
/// FITPACK finds, and with derivatives as smooth as can be, for which the sum over all points of
/// `(w * (y - spline(x)))^2` is `s > 0`. `y` may have a second axis, for the coordinates of a curve.
pub fn smooth_fit(
    x: &Array,
    y: &Array,
    w: &Array,
    (from, to): (f64, f64),
    k: usize,
    s: f64,
) -> Result<SmoothFit> {
    const TOL: f64 = 0.001;
    let (x, w) = (vector(x, "x")?, vector(w, "w")?);
    let m = x.len();
    if y.shape().first() != Some(&m) || w.len() != m || m <= k {
        return Err(value("the points, values and weights do not go together"));
    }
    let ordered = x.windows(2).all(|p| p[0] <= p[1]) && from <= x[0] && x[m - 1] <= to && from < to;
    if !ordered || s.is_nan() || s <= 0.0 || w.iter().any(|w| w.is_nan()) {
        return Err(value("Error on input data"));
    }
    let y_rows = Rows::<f64>::load(y)?;
    let fit = Fit {
        x: &x,
        y: &y_rows,
        w: &w,
        k,
    };
    let done = |t: Vec<f64>, c: Rows<f64>, residual: f64, status| {
        let shape = [&[t.len() - k - 1], &y.shape()[1..]].concat();
        let c = store(c.data, &shape)?;
        let spline = BSpline { t, c, k };
        Ok(SmoothFit {
            spline,
            residual,
            status,
        })
    };
    let acc = TOL * s;
    let mut t = [vec![from; k + 1], vec![to; k + 1]].concat();
    let most = m + k + 1;
    let (mut before, mut plus) = (0.0, 0usize);
    let mut polynomial = f64::NAN;
    // The points strictly inside each piece.
    let mut inside = vec![m.saturating_sub(2)];
    let (triangle, fp) = loop {
        let triangle = Triangle::fit(&x, &y_rows, &t, k, &w, k + 2)?;
        let c = triangle.solve()?;
        let squares = fit.squares(&t, &c);
        let fp: f64 = squares.iter().sum();
        let first = t.len() == 2 * k + 2;
        if first {
            polynomial = fp;
        }
        let over = fp - s;
        if over.abs() < acc || (first && over < 0.0) {
            let status = if first {
                FitStatus::Polynomial
            } else {
                FitStatus::Smoothed
            };
            return done(t, c, fp, status);
        }
        if over < 0.0 || t.len() == most {
            break (triangle, fp);
        }
        if fp.is_nan() {
            return Err(value("Error on input data"));
        }
        plus = if first {
            1
        } else {
            let guess = match before - fp > acc {
                true => (plus as f64 * over / (before - fp)) as usize,
                false => plus * 2,
            };
            (plus * 2).min(guess.max(plus / 2).max(1))
        };
        before = fp;
        // The part of each piece in the sum; a point on a knot counts for both sides.
        let mut parts = Vec::with_capacity(inside.len());
        let (mut part, mut knot) = (0.0, k + 1);
        for (&x, &square) in x.iter().zip(&squares) {
            part += square;
            if x >= t[knot] && knot < t.len() - k - 1 {
                parts.push(part - square / 2.0);
                part = square / 2.0;
                knot += 1;
            }
        }
        parts.push(part);
        for _ in 0..plus {
            // The point in the middle of the piece that is the worst becomes a knot.
            let mut worst: Option<(usize, usize)> = None;
            let mut begin = 0;
            for (i, &count) in inside.iter().enumerate() {
                if count > 0 && worst.is_none_or(|(w, _)| parts[i] > parts[w]) {
                    worst = Some((i, begin));
                }
                begin += count + 1;
            }
            let Some((i, begin)) = worst else { break };
            let count = inside[i];
            let left = count / 2;
            t.insert(k + 1 + i, x[begin + left + 1]);
            let right = count - left - 1;
            let (whole, all) = (parts[i], count as f64);
            inside[i] = left;
            inside.insert(i + 1, right);
            parts[i] = whole * left as f64 / all;
            parts.insert(i + 1, whole * right as f64 / all);
            if t.len() == most {
                t = not_a_knot(&x, k);
                t[..=k].fill(from);
                let end = t.len() - k - 1;
                t[end..].fill(to);
                break;
            }
        }
    };
    // The sum of squares is now below s. With the penalty for the jumps over p it grows from there
    // (p infinite) to that of the polynomial (p = 0).
    let rows = jumps(&t, k);
    let (mut p1, mut f1) = (0.0, polynomial - s);
    let (mut p3, mut f3) = (f64::INFINITY, fp - s);
    let mut p = (t.len() - k - 1) as f64 / triangle.trace();
    let (mut high, mut low) = (false, false);
    let mut iteration = 0;
    loop {
        iteration += 1;
        let mut r = triangle.clone();
        for (from, row) in rows.iter().enumerate() {
            let row = row.iter().map(|b| b / p).collect();
            r.add(from, row, vec![0.0; y_rows.width]);
        }
        let c = r.solve()?;
        let fp: f64 = fit.squares(&t, &c).iter().sum();
        let (p2, f2) = (p, fp - s);
        if f2.abs() < acc {
            return done(t, c, fp, FitStatus::Smoothed);
        }
        if iteration == 20 {
            return done(t, c, fp, FitStatus::MaxIterations);
        }
        if !low {
            if f2 - f3 <= acc {
                (p3, f3) = (p2, f2);
                p *= 0.04;
                if p <= p1 {
                    p = p1 * 0.9 + p2 * 0.1;
                }
                continue;
            }
            low = f2 < 0.0;
        }
        if !high {
            if f1 - f2 <= acc {
                (p1, f1) = (p2, f2);
                p /= 0.04;
                if p >= p3 {
                    p = p2 * 0.1 + p3 * 0.9;
                }
                continue;
            }
            high = f2 > 0.0;
        }
        if f2 >= f1 || f2 <= f3 {
            return done(t, c, fp, FitStatus::Impossible);
        }
        // The rational function through the three points.
        let (h1, h2, h3) = (f1 * (f2 - f3), f2 * (f3 - f1), f3 * (f1 - f2));
        p = match p3.is_infinite() {
            true => -(p2 * h1 + p1 * h2) / h3,
            false => -(p1 * p2 * h3 + p2 * p3 * h1 + p1 * p3 * h2) / (p1 * h1 + p2 * h2 + p3 * h3),
        };
        if f2 < 0.0 {
            (p3, f3) = (p2, f2);
        } else {
            (p1, f1) = (p2, f2);
        }
    }
}

/// The five diagonals of a square matrix.
struct Penta {
    n: usize,
    rows: Vec<[f64; 5]>,
}

impl Penta {
    fn zeros(n: usize) -> Self {
        Penta {
            n,
            rows: vec![[0.0; 5]; n],
        }
    }

    fn get(&self, i: usize, j: usize) -> f64 {
        match (j + 2).checked_sub(i) {
            Some(d) if d < 5 && i < self.n && j < self.n => self.rows[i][d],
            _ => 0.0,
        }
    }

    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.rows[i][j + 2 - i] = v;
    }

    /// Solves `(self + by * other) x = b`.
    fn solve(&self, by: f64, other: &Penta, b: &[f64]) -> Result<Vec<f64>> {
        let get = |i, j| self.get(i, j) + by * other.get(i, j);
        let lu = BandLu::<f64>::new(self.n, 2, 2, get)
            .map_err(|_| Error::LinAlg("singular matrix".into()))?;
        let mut x = b.to_vec();
        lu.solve(
            Trans::No,
            MatMut::from_row_major_slice_mut(&mut x, self.n, 1),
        );
        Ok(x)
    }

    /// The diagonal and the three above it of `self^T diag(w) other`, which is symmetric.
    fn product(&self, w: &[f64], other: &Penta) -> Vec<[f64; 4]> {
        let term = |i: usize, j: usize| {
            let rows = j.saturating_sub(2)..self.n.min(i + 3);
            rows.map(|r| self.get(r, i) * w[r] * other.get(r, j))
                .sum::<f64>()
        };
        (0..self.n)
            .map(|i| std::array::from_fn(|d| term(i, i + d)))
            .collect()
    }
}

/// `scipy.interpolate.make_smoothing_spline` for one column `y` of values: the cubic spline that
/// minimizes the weighted sum of squares plus `lam` times the integral of the square of its second
/// derivative. Without `lam`, generalized cross-validation chooses it.
pub fn smoothing_spline(x: &Array, y: &Array, w: &Array, lam: Option<f64>) -> Result<BSpline> {
    let (x, y, w) = (vector(x, "x")?, vector(y, "y")?, vector(w, "w")?);
    let n = x.len();
    if n <= 4 {
        return Err(value("``x`` and ``y`` length must be at least 5"));
    }
    if y.len() != n || w.len() != n {
        return Err(value("the points, values and weights do not go together"));
    }
    if x.windows(2).any(|p| p[1] <= p[0]) {
        return Err(value("``x`` should be an ascending array"));
    }
    if w.iter().any(|&w| w <= 0.0) {
        return Err(value("Invalid vector of weights"));
    }
    if lam.is_some_and(|l| l < 0.0) {
        return Err(value("Regularization parameter should be non-negative"));
    }
    let t = [&[x[0]; 3], &x[..], &[x[n - 1]; 3]].concat();
    // The B-splines at the points.
    let mut h = Vec::new();
    let mut at = Vec::with_capacity(n);
    for &x in &x {
        let i = find(&t, 3, x, true).ok_or_else(|| value("x must be finite"))?;
        basis(&t, 3, x, i, 0, &mut h);
        at.push((i - 3, h.clone()));
    }
    let b = |i: usize, j: usize| {
        let (from, h) = &at[i];
        j.checked_sub(*from)
            .and_then(|a| h.get(a))
            .copied()
            .unwrap_or(0.0)
    };
    // The basis for which the second derivative is 0 at both ends, and the penalty.
    let (mut a, mut e) = (Penta::zeros(n), Penta::zeros(n));
    for j in 2..n - 2 {
        (j - 1..j + 2).for_each(|i| a.set(i, j, b(i, j + 1)));
    }
    let z = n - 1;
    a.set(0, 0, (x[2] + x[1] - 2.0 * x[0]) * b(0, 0));
    a.set(1, 0, (x[2] - x[0]) * b(1, 1));
    a.set(0, 1, b(0, 0));
    a.set(1, 1, b(1, 1) + b(1, 2));
    a.set(2, 1, b(2, 2));
    a.set(z - 2, z - 1, b(z - 2, n - 1));
    a.set(z - 1, z - 1, b(z - 1, n - 1) + b(z - 1, n));
    a.set(z, z - 1, b(z, n + 1));
    a.set(z - 1, z, (x[z] - x[z - 2]) * b(z - 1, n));
    a.set(z, z, (2.0 * x[z] - x[z - 1] - x[z - 2]) * b(z, n + 1));
    // The coefficients of the divided difference of the points first..last.
    let mut column = |j: usize, first: usize, last: usize, by: f64| {
        for i in first..last {
            let product: f64 = (first..last)
                .filter(|&k| k != i)
                .map(|k| x[i] - x[k])
                .product();
            e.set(i, j, 6.0 * by / product / w[i]);
        }
    };
    column(0, 0, 3, 1.0);
    column(1, 0, 4, 1.0);
    for j in 2..n - 2 {
        column(j, j - 2, j + 3, x[j + 2] - x[j - 2]);
    }
    column(n - 2, n - 4, n, -1.0);
    column(n - 1, n - 3, n, 1.0);
    let lam = match lam {
        Some(l) => l,
        None => {
            let (xx, xe) = (a.product(&w, &a), a.product(&w, &e));
            let mut score = |lam: f64| cross_validation(lam, &a, &e, &xx, &xe, &y);
            let found = bounded(&mut score, 0.0, n as f64, 1e-5, 500)?;
            if !found.success {
                return Err(value("Unable to find minimum of the GCV function"));
            }
            found.x
        }
    };
    let c = a.solve(lam, &e, &y)?;
    let u = t.len();
    let mut out = vec![
        c[0] * (t[5] + t[4] - 2.0 * t[3]) + c[1],
        c[0] * (t[5] - t[3]) + c[1],
    ];
    out.extend(&c[1..z]);
    out.push(c[z] * (t[u - 4] - t[u - 6]) + c[z - 1]);
    out.push(c[z] * (2.0 * t[u - 4] - t[u - 5] - t[u - 6]) + c[z - 1]);
    Ok(BSpline {
        t,
        c: Array::from_vec(out, &[n + 2])?,
        k: 3,
    })
}

/// The score of a penalty: what the fit leaves, over the square of the degrees of freedom left.
fn cross_validation(
    lam: f64,
    a: &Penta,
    e: &Penta,
    xx: &[[f64; 4]],
    xe: &[[f64; 4]],
    y: &[f64],
) -> Result<f64> {
    let n = a.n;
    let c = a.solve(lam, e, y)?;
    let rest = |i: usize| {
        let columns = i.saturating_sub(2)..n.min(i + 3);
        lam * columns.map(|j| e.get(i, j) * c[j]).sum::<f64>()
    };
    let above = (0..n).map(|i| rest(i).powi(2)).sum::<f64>() / n as f64;
    // The Cholesky decomposition U^T D U, with ones on the diagonal of U.
    let ill = || value("Seems like the problem is ill-posed");
    let mut u = vec![[0.0; 4]; n];
    let mut d = vec![0.0; n];
    for i in 0..n {
        for s in 0..4.min(n - i) {
            let mut v = xx[i][s] + lam * xe[i][s];
            for r in i.saturating_sub(3)..i {
                if i + s - r < 4 {
                    v -= u[r][i - r] * d[r] * u[r][i + s - r];
                }
            }
            if s == 0 {
                if v.is_nan() || v <= 0.0 {
                    return Err(ill());
                }
                d[i] = v;
                u[i][0] = 1.0;
            } else {
                u[i][s] = v / d[i];
            }
        }
    }
    // The part of the inverse within the band, from the last row up, as in Hutchinson and de Hoog.
    let mut inverse = vec![[0.0; 4]; n];
    for i in (0..n).rev() {
        let reach = 3.min(n - 1 - i);
        for s in (0..=reach).rev() {
            let mut v = if s == 0 { 1.0 / d[i] } else { 0.0 };
            for k in 1..=reach {
                v -= u[i][k] * inverse[i + k.min(s)][k.abs_diff(s)];
            }
            inverse[i][s] = v;
        }
    }
    let mut trace = 0.0;
    for (i, x) in inverse.iter().zip(xx) {
        trace += i[0] * x[0] + 2.0 * (i[1] * x[1] + i[2] * x[2]);
    }
    Ok(above / (1.0 - trace / n as f64).powi(2))
}
