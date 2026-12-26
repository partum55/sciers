//! Piecewise polynomials of several variables.

use numers::{Array, Result};

use super::{Rows, is_complex, reals, scale, value, vector, with_number};
use crate::field::{Field, store};
use crate::par::for_each;

/// Sums of products of powers, one for each axis, on the boxes between breakpoints (`scipy.interpolate.NdPPoly`). Its
/// derivatives and integrals along an axis are those of a [`PPoly`](super::PPoly).
#[derive(Clone, Debug)]
pub struct NdPPoly {
    /// The coefficients, `(k1, ..., kd, m1, ..., md, ...)` for `m` pieces, the highest power first.
    pub c: Array,
    /// The ascending breakpoints of each axis, `m + 1` of them.
    pub x: Vec<Array>,
}

/// One axis: its breakpoints, how many powers there are and the order of the derivative.
struct Axis {
    x: Vec<f64>,
    k: usize,
    nu: usize,
}

impl Axis {
    /// The piece of `x` and the powers there, or `None` outside if that has no value.
    fn at(&self, x: f64, extrapolate: bool, powers: &mut Vec<f64>) -> Option<usize> {
        let last = self.x.len() - 1;
        let outside = !(x >= self.x[0] && x <= self.x[last]);
        if x.is_nan() || (outside && !extrapolate) {
            return None;
        }
        let piece = self.x[1..last].partition_point(|&b| b <= x);
        let s = x - self.x[piece];
        powers.clear();
        powers.extend((0..self.k).rev().map(|power| {
            if power < self.nu {
                return 0.0;
            }
            let factor: f64 = (power + 1 - self.nu..=power).map(|v| v as f64).product();
            factor * s.powi((power - self.nu) as i32)
        }));
        Some(piece)
    }
}

impl NdPPoly {
    /// The derivatives of the orders `nu` at the rows of `at`, `(n, d)`: `(n, ...)`.
    pub fn evaluate(&self, at: &Array, nu: &[usize], extrapolate: bool) -> Result<Array> {
        let (d, shape) = (self.x.len(), self.c.shape());
        if d == 0 || shape.len() < 2 * d || nu.len() != d || at.ndim() != 2 || at.shape()[1] != d {
            return Err(value(
                "the coefficients, breakpoints and points do not go together",
            ));
        }
        let mut axes = Vec::with_capacity(d);
        for (i, x) in self.x.iter().enumerate() {
            let x = vector(x, "x")?;
            if x.len() < 2 || shape[d + i] != x.len() - 1 {
                return Err(value("x and c do not agree on the number of intervals"));
            }
            axes.push(Axis {
                x,
                k: shape[i],
                nu: nu[i],
            });
        }
        let points = reals(at)?;
        let n = at.shape()[0];
        let out_shape = [&[n], &shape[2 * d..]].concat();
        let width: usize = shape[2 * d..].iter().product();
        let pieces: usize = shape[d..2 * d].iter().product();
        let terms: usize = shape[..d].iter().product();
        with_number!(is_complex(&self.c)?, T => {
            let c = Rows::<T>::load(&self.c)?.data;
            let mut out = vec![<T as Field>::zero(); n * width];
            if out.is_empty() {
                return store(out, &out_shape);
            }
            const PIECE: usize = 256;
            let work = n * width * terms.max(1) * 4;
            for_each(out.chunks_mut(PIECE * width).collect(), work, |i, out| {
                let mut powers = vec![Vec::new(); d];
                for (out, at) in out.chunks_exact_mut(width).zip(points[i * PIECE * d..].chunks_exact(d)) {
                    let piece = axes.iter().zip(at).zip(&mut powers).try_fold(0, |piece, ((axis, &x), powers)| {
                        Some(piece * (axis.x.len() - 1) + axis.at(x, extrapolate, powers)?)
                    });
                    let Some(piece) = piece else {
                        out.fill(<T as Field>::parts(f64::NAN, 0.0));
                        continue;
                    };
                    for term in 0..terms {
                        // The digits of the number of the term are the powers.
                        let (mut rest, mut factor) = (term, 1.0);
                        for powers in powers.iter().rev() {
                            factor *= powers[rest % powers.len()];
                            rest /= powers.len();
                        }
                        let c = &c[(term * pieces + piece) * width..];
                        out.iter_mut().zip(c).for_each(|(out, &c)| *out += scale(c, factor));
                    }
                }
            });
            store(out, &out_shape)
        })
    }
}
