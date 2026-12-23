//! What only the Bernstein basis needs: its calculus, the way from and to the power basis, and
//! polynomials with given derivatives at both ends.

use numers::{Array, Result};

use super::{Basis, PPoly, Rows, is_complex, scale, value, vector, with_number};
use crate::field::{Field, store};

fn binomial(n: usize, k: usize) -> f64 {
    (0..k)
        .map(|i| (n - i) as f64 / (i + 1) as f64)
        .product::<f64>()
        .round()
}

/// `(-1)^n`.
fn sign(n: usize) -> f64 {
    if n.is_multiple_of(2) { 1.0 } else { -1.0 }
}

/// Coefficients as rows, one for each order, the lengths of the pieces, and elements of a value.
type Orders<T> = (Rows<T>, Vec<f64>, usize);

impl PPoly {
    fn orders<T: Field>(&self, basis: Basis) -> Result<Orders<T>> {
        if self.basis != basis {
            return Err(value(format!("this needs the {basis:?} basis")));
        }
        let shape = self.c.shape();
        let x = vector(&self.x, "x")?;
        if shape.len() < 2 || shape[0] == 0 || x.len() != shape[1] + 1 {
            return Err(value("number of coefficients != len(x)-1"));
        }
        let dx = x.windows(2).map(|p| p[1] - p[0]).collect();
        Ok((Rows::load(&self.c)?, dx, shape[2..].iter().product()))
    }

    fn build<T: Field>(&self, c: Rows<T>, basis: Basis) -> Result<PPoly> {
        let rest = &self.c.shape()[1..];
        let k = c.data.len().checked_div(c.width).unwrap_or(1);
        Ok(PPoly {
            c: store(c.data, &[&[k], rest].concat())?,
            x: self.x.clone(),
            basis,
        })
    }

    /// The derivative in the Bernstein basis.
    pub(super) fn bernstein_derivative(&self) -> Result<PPoly> {
        with_number!(is_complex(&self.c)?, T => {
            let (c, dx, width) = self.orders::<T>(Basis::Bernstein)?;
            let k = self.c.shape()[0] - 1;
            let mut d = Rows::<T>::zeros(k.max(1), c.width);
            for a in 0..k {
                d.set(a, |j| scale(c.row(a + 1)[j] - c.row(a)[j], k as f64 / dx[j / width]));
            }
            self.build(d, Basis::Bernstein)
        })
    }

    /// The antiderivative in the Bernstein basis that is 0 at the first breakpoint.
    pub(super) fn bernstein_antiderivative(&self) -> Result<PPoly> {
        with_number!(is_complex(&self.c)?, T => {
            let (c, dx, width) = self.orders::<T>(Basis::Bernstein)?;
            let k = self.c.shape()[0];
            let mut d = Rows::<T>::zeros(k + 1, c.width);
            for a in 0..k {
                for j in 0..c.width {
                    d.row_mut(a + 1)[j] = d.row(a)[j] + scale(c.row(a)[j], dx[j / width] / k as f64);
                }
            }
            // Each piece starts where the one before it ends.
            for j in width..c.width {
                let end = d.row(k)[j - width];
                (0..=k).for_each(|a| d.row_mut(a)[j] += end);
            }
            self.build(d, Basis::Bernstein)
        })
    }

    /// The same polynomials in the Bernstein basis.
    pub fn to_bernstein(&self) -> Result<PPoly> {
        with_number!(is_complex(&self.c)?, T => {
            let (c, dx, width) = self.orders::<T>(Basis::Power)?;
            let k = self.c.shape()[0] - 1;
            let mut d = Rows::<T>::zeros(k + 1, c.width);
            for a in 0..=k {
                let q = k - a;
                for i in q..=k {
                    let by = binomial(i, q) / binomial(k, q);
                    for j in 0..c.width {
                        d.row_mut(i)[j] += scale(c.row(a)[j], by * dx[j / width].powi(q as i32));
                    }
                }
            }
            self.build(d, Basis::Bernstein)
        })
    }

    /// The same polynomials in the power basis.
    pub fn to_power(&self) -> Result<PPoly> {
        with_number!(is_complex(&self.c)?, T => {
            let (c, dx, width) = self.orders::<T>(Basis::Bernstein)?;
            let k = self.c.shape()[0] - 1;
            let mut d = Rows::<T>::zeros(k + 1, c.width);
            for a in 0..=k {
                for s in a..=k {
                    let by = sign(a + s) * binomial(k, a) * binomial(k - a, s - a);
                    for j in 0..c.width {
                        d.row_mut(k - s)[j] += scale(c.row(a)[j], by / dx[j / width].powi(s as i32));
                    }
                }
            }
            self.build(d, Basis::Power)
        })
    }
}

/// The Bernstein coefficients `c` of polynomials, along the first axis, as those of a degree that
/// is `by` higher.
pub fn raise_degree(c: &Array, by: usize) -> Result<Array> {
    let [n, rest @ ..] = c.shape() else {
        return Err(value("Coefficients must be at least 1-dimensional."));
    };
    if *n == 0 {
        return Err(value("polynomial must be at least of order 0"));
    }
    let k = n - 1;
    with_number!(is_complex(c)?, T => {
        let c = Rows::<T>::load(c)?;
        let mut out = Rows::<T>::zeros(n + by, c.width);
        for a in 0..=k {
            for i in 0..=by {
                let f = binomial(k, a) * binomial(by, i) / binomial(k + by, a + i);
                for j in 0..c.width {
                    out.row_mut(a + i)[j] += scale(c.row(a)[j], f);
                }
            }
        }
        store(out.data, &[&[n + by], rest].concat())
    })
}

/// The Bernstein coefficients of the polynomial on `[from, to]` whose value and first derivatives
/// are `start` at the one end and `end` at the other, along the first axis.
pub fn from_derivatives(from: f64, to: f64, start: &Array, end: &Array) -> Result<Array> {
    let ([na, rest @ ..], [nb, other @ ..]) = (start.shape(), end.shape()) else {
        return Err(value("derivatives must be at least 1-dimensional"));
    };
    if rest != other {
        return Err(value(format!(
            "Shapes of ya {:?} and yb {:?} are incompatible",
            start.shape(),
            end.shape()
        )));
    }
    let n = na + nb;
    // n (n - 1) ..., q factors.
    let falling = |q: usize| (0..q).map(|i| (n - 1 - i) as f64).product::<f64>();
    with_number!(is_complex(start)? || is_complex(end)?, T => {
        let (a, b) = (Rows::<T>::load(start)?, Rows::<T>::load(end)?);
        let mut c = Rows::<T>::zeros(n, a.width);
        let h = to - from;
        for q in 0..*na {
            for j in 0..a.width {
                let mut v = scale(a.row(q)[j], h.powi(q as i32) / falling(q));
                for i in 0..q {
                    v -= scale(c.row(i)[j], sign(i + q) * binomial(q, i));
                }
                c.row_mut(q)[j] = v;
            }
        }
        for q in 0..*nb {
            for j in 0..a.width {
                let mut v = scale(b.row(q)[j], (-h).powi(q as i32) / falling(q));
                for i in 0..q {
                    v -= scale(c.row(n - q + i)[j], sign(i + 1) * binomial(q, i + 1));
                }
                c.row_mut(n - 1 - q)[j] = v;
            }
        }
        store(c.data, &[&[n], rest].concat())
    })
}
