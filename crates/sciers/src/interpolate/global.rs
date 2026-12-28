//! One polynomial through all points.

use numers::{Array, Result};

use super::{Rows, is_complex, reals, scale, value, vector, with_number};
use crate::field::{Field, store};

/// The polynomial through points in Newton's form (`scipy.interpolate.KroghInterpolator`). For a
/// point that repeats, the values are successive derivatives.
#[derive(Clone, Debug)]
pub struct Krogh {
    /// The points.
    pub xi: Vec<f64>,
    /// The coefficients, along the first axis.
    pub c: Array,
}

impl Krogh {
    /// The polynomial with the values `yi` at `xi`.
    pub fn new(xi: &Array, yi: &Array) -> Result<Self> {
        let xi = vector(xi, "xi")?;
        let n = xi.len();
        if yi.shape().first() != Some(&n) || n == 0 {
            return Err(value(
                "x and y arrays must be equal in length along interpolation axis.",
            ));
        }
        let c = with_number!(is_complex(yi)?, T => {
            let y = Rows::<T>::load(yi)?;
            let mut c = Rows::<T>::zeros(n, y.width);
            c.set(0, |j| y.row(0)[j]);
            let mut v = Rows::<T>::zeros(n, y.width);
            for k in 1..n {
                // How often the point has come before without a break.
                let s = (1..=k).take_while(|&s| xi[k - s] == xi[k]).count();
                let factorial: f64 = (1..=s).map(|i| i as f64).product();
                v.set(0, |j| scale(y.row(k)[j], 1.0 / factorial));
                for i in 0..k - s {
                    let d = xi[i] - xi[k];
                    if d == 0.0 {
                        return Err(value("Elements of `xi` can't be equal."));
                    }
                    for j in 0..y.width {
                        let from = if s == 0 { c.row(i)[j] } else { v.row(i + 1)[j] };
                        v.row_mut(i + 1)[j] = scale(from - v.row(i)[j], 1.0 / d);
                    }
                }
                c.set(k, |j| v.row(k - s)[j]);
            }
            store(c.data, yi.shape())?
        });
        Ok(Krogh { xi, c })
    }

    /// The value and the first `count - 1` derivatives at `at`, of shape
    /// `(count, *at.shape, *c.shape[1:])`.
    pub fn derivatives(&self, at: &Array, count: usize) -> Result<Array> {
        let points = reals(at)?;
        let shape = [&[count], at.shape(), &self.c.shape()[1..]].concat();
        with_number!(is_complex(&self.c)?, T => {
            if self.c.shape().first() != Some(&self.xi.len()) {
                return Err(value("there must be a coefficient for each point"));
            }
            let c = Rows::<T>::load(&self.c)?;
            let mut out = Rows::<T>::zeros(count, points.len() * c.width);
            if count == 1 && c.width > 0 {
                // Horner's scheme for some points at a time, which vectorizes.
                let some = out.data.chunks_mut(1024 * c.width);
                for (out, points) in some.zip(points.chunks(1024)) {
                    for (i, xi) in self.xi.iter().enumerate().rev() {
                        for (out, x) in out.chunks_exact_mut(c.width).zip(points) {
                            for (d, &c) in out.iter_mut().zip(c.row(i)) {
                                *d = scale(*d, x - xi) + c;
                            }
                        }
                    }
                }
                return store(out.data, &shape);
            }
            let mut d = vec![<T as Field>::zero(); count];
            for (p, x) in points.iter().enumerate() {
                for j in 0..c.width {
                    // Horner's scheme for the polynomial and its derivatives over factorials.
                    d.fill(<T as Field>::zero());
                    for i in (0..self.xi.len()).rev() {
                        let s = x - self.xi[i];
                        for a in (1..count).rev() {
                            d[a] = scale(d[a], s) + d[a - 1];
                        }
                        if let Some(d) = d.first_mut() {
                            *d = scale(*d, s) + c.row(i)[j];
                        }
                    }
                    let mut factorial = 1.0;
                    for (a, &d) in d.iter().enumerate() {
                        factorial *= a.max(1) as f64;
                        out.row_mut(a)[p * c.width + j] = scale(d, factorial);
                    }
                }
            }
            store(out.data, &shape)
        })
    }
}

/// The points and weights of the barycentric formula
/// (`scipy.interpolate.BarycentricInterpolator`).
#[derive(Clone, Debug)]
pub struct Barycentric {
    /// The points.
    pub xi: Vec<f64>,
    /// The weights.
    pub wi: Vec<f64>,
}

impl Barycentric {
    /// Computes the weights, with distances in units of `unit`; a quarter of the length of the
    /// interval keeps them from overflowing.
    pub fn new(xi: &Array, unit: f64) -> Result<Self> {
        let xi = vector(xi, "xi")?;
        let n = xi.len();
        // Near and far points take turns, for products that do not overflow on the way.
        let mut step = (n as f64 * 0.618) as usize | 1;
        while gcd(step, n) > 1 {
            step += 2;
        }
        let wi = (0..n)
            .map(|i| {
                let others = (0..n).map(|j| (j * step) % n).filter(|&j| j != i);
                match others.map(|j| (xi[i] - xi[j]) / unit).product::<f64>() {
                    0.0 => Err(value("Interpolation points xi must be distinct.")),
                    p => Ok(1.0 / p),
                }
            })
            .collect::<Result<_>>()?;
        Ok(Barycentric { xi, wi })
    }

    fn values<T: Field>(&self, yi: &Array) -> Result<Rows<T>> {
        match yi.shape().first() == Some(&self.xi.len()) && self.wi.len() == self.xi.len() {
            true => Rows::load(yi),
            false => Err(value(
                "x and y arrays must be equal in length along interpolation axis.",
            )),
        }
    }

    /// The derivative of order `nu` at `at` of the polynomial with the values `yi`, of shape
    /// `at.shape + yi.shape[1:]`.
    pub fn evaluate(&self, yi: &Array, at: &Array, nu: usize) -> Result<Array> {
        let points = reals(at)?;
        let shape = [at.shape(), &yi.shape()[1.min(yi.ndim())..]].concat();
        with_number!(is_complex(yi)?, T => {
            let mut y = self.values::<T>(yi)?;
            for _ in 0..nu.min(self.xi.len()) {
                y = self.slopes(&y);
            }
            let mut out = Rows::<T>::zeros(points.len(), y.width);
            for (row, x) in points.iter().enumerate() {
                if let Some(i) = self.xi.iter().position(|xi| xi == x) {
                    out.set(row, |j| y.row(i)[j]);
                    continue;
                }
                let out = out.row_mut(row);
                let mut sum = 0.0;
                for (i, (xi, wi)) in self.xi.iter().zip(&self.wi).enumerate() {
                    let c = wi / (x - xi);
                    sum += c;
                    out.iter_mut().zip(y.row(i)).for_each(|(o, &y)| *o += scale(y, c));
                }
                out.iter_mut().for_each(|o| *o = scale(*o, 1.0 / sum));
            }
            store(out.data, &shape)
        })
    }

    /// The derivatives at the points of the polynomial with these values there.
    fn slopes<T: Field>(&self, y: &Rows<T>) -> Rows<T> {
        let mut out = Rows::zeros(self.xi.len(), y.width);
        for i in 0..self.xi.len() {
            let row = out.row_mut(i);
            for k in (0..self.xi.len()).filter(|&k| k != i) {
                let c = self.wi[k] / ((self.xi[i] - self.xi[k]) * self.wi[i]);
                for (j, o) in row.iter_mut().enumerate() {
                    *o += scale(y.row(k)[j] - y.row(i)[j], c);
                }
            }
        }
        out
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}
