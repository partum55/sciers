//! Least squares for the coefficients of a function that repeats.

use numers::{Error, Result};

use super::Rows;

/// As [`Triangle`](super::bspline::Triangle), for coefficients in a ring: after the last one comes the first again. The
/// last `band - 1` columns of the triangle are full.
pub(super) struct Ring {
    n: usize,
    band: usize,
    /// How many rows are before the last ones.
    inner: usize,
    /// The band of these rows.
    a: Vec<f64>,
    /// The last columns of all rows.
    b: Rows<f64>,
    c: Rows<f64>,
}

/// `(a, b)` turned by the angle that takes `(d, x)` to `(norm, 0)`.
fn turn(a: &mut [f64], b: &mut [f64], (cos, sin): (f64, f64)) {
    for (a, b) in a.iter_mut().zip(b) {
        (*a, *b) = (cos * *a + sin * *b, cos * *b - sin * *a);
    }
}

/// The length of `(d, x)`, with the slower function only where the squares are too large or too small.
pub(super) fn length(d: f64, x: f64) -> f64 {
    let sum = d * d + x * x;
    match (1e-280..1e280).contains(&sum) {
        true => sum.sqrt(),
        false => d.hypot(x),
    }
}

fn angle(d: f64, x: f64) -> (f64, f64) {
    let norm = length(d, x);
    (d / norm, x / norm)
}

impl Ring {
    /// For `n` unknowns, equations with at most `band` elements next to each other, and `width` right-hand sides.
    pub fn new(n: usize, band: usize, width: usize) -> Self {
        let inner = n.saturating_sub(band - 1);
        Ring {
            n,
            band,
            inner,
            a: vec![0.0; inner * band],
            b: Rows::zeros(n, n - inner),
            c: Rows::zeros(n, width),
        }
    }

    /// Another equation: `h` from column `from` on, and its right-hand sides. What is left of these.
    pub fn add(&mut self, from: usize, h: Vec<f64>, mut rest: Vec<f64>) -> Vec<f64> {
        let (n, inner) = (self.n, self.inner);
        // An equation that goes round has its elements at both ends.
        let start = if from + h.len() > n {
            0
        } else {
            from.min(inner)
        };
        let mut left = vec![0.0; self.band];
        let mut last = vec![0.0; n - inner];
        for (i, h) in h.into_iter().enumerate() {
            let at = (from + i) % n;
            match at.checked_sub(inner) {
                Some(at) => last[at] += h,
                None => left[at - start] += h,
            }
        }
        for at in start..inner {
            let first = left[0];
            if first != 0.0 {
                let row = &mut self.a[at * self.band..][..self.band];
                let (cos, sin) = angle(row[0], first);
                row[0] = length(row[0], first);
                for j in 1..left.len() {
                    let (r, x) = (row[j], left[j]);
                    row[j] = cos * r + sin * x;
                    left[j - 1] = cos * x - sin * r;
                }
                turn(self.b.row_mut(at), &mut last, (cos, sin));
                turn(self.c.row_mut(at), &mut rest, (cos, sin));
            } else if left.iter().all(|&h| h == 0.0) {
                break;
            } else {
                left.copy_within(1.., 0);
            }
            left[self.band - 1] = 0.0;
        }
        for i in 0..n - inner {
            if last[i] != 0.0 {
                let row = &mut self.b.row_mut(inner + i)[i..];
                let by = angle(row[0], last[i]);
                turn(row, &mut last[i..], by);
                turn(self.c.row_mut(inner + i), &mut rest, by);
            }
        }
        rest
    }

    /// The sum of the elements on the diagonal.
    pub fn trace(&self) -> f64 {
        let inner: f64 = self.a.iter().step_by(self.band).sum();
        let last = (self.inner..self.n).map(|i| self.b.row(i)[i - self.inner]);
        inner + last.sum::<f64>()
    }

    /// The solution of the least-squares problem.
    pub fn solve(&self) -> Result<Rows<f64>> {
        let (n, inner) = (self.n, self.inner);
        let mut c = self.c.clone();
        for i in (0..n).rev() {
            let (to, below) = c.data[i * c.width..].split_at_mut(c.width);
            let mut take = |at: usize, r: f64| {
                let x = &below[(at - i - 1) * to.len()..];
                to.iter_mut().zip(x).for_each(|(to, x)| *to -= r * x);
            };
            let last = self.b.row(i);
            (last.iter().enumerate())
                .filter(|(j, _)| inner + j > i)
                .for_each(|(j, &r)| take(inner + j, r));
            let d = if i < inner {
                let row = &self.a[i * self.band..][..self.band];
                (row.iter().enumerate().skip(1))
                    .filter(|(j, _)| i + j < inner)
                    .for_each(|(j, &r)| take(i + j, r));
                row[0]
            } else {
                last[i - inner]
            };
            if d == 0.0 {
                return Err(Error::LinAlg(
                    "the points do not determine the spline with these knots".into(),
                ));
            }
            to.iter_mut().for_each(|to| *to /= d);
        }
        Ok(c)
    }
}
