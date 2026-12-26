//! Interpolation from the points next to each other: lines and steps.

use std::cell::Cell;

use numers::{Array, Result};

use super::{Rows, is_complex, reals, scale, value, vector, with_number};
use crate::field::store;

/// How [`lookup`] finds a value between two points.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Lookup {
    /// On the line between them, which goes on outside the data.
    #[default]
    Linear,
    /// From the nearest point, the left one of two that are as near.
    Nearest,
    /// From the nearest point, the right one of two that are as near.
    NearestUp,
    /// From the last point that is not after it.
    Previous,
    /// From the first point that is not before it.
    Next,
}

/// `x.partition_point(holds)`, searched for from what the search before found, as NumPy's
/// `searchsorted` does: quick for points that come in order.
fn near(x: &[f64], last: &Cell<usize>, holds: impl Fn(f64) -> bool) -> usize {
    let (at, n, mut step) = (last.get(), x.len(), 1);
    let (mut low, mut high);
    if at < n && holds(x[at]) {
        low = at + 1;
        while at + step < n && holds(x[at + step]) {
            low = at + step + 1;
            step *= 2;
        }
        high = (at + step).min(n);
    } else {
        high = at;
        while step <= at && !holds(x[at - step]) {
            high = at - step;
            step *= 2;
        }
        low = at.checked_sub(step).map_or(0, |i| i + 1);
    }
    low += x[low..high].partition_point(|&x| holds(x));
    last.set(low);
    low
}

/// The kinds of `scipy.interpolate.interp1d` that are no splines: the values at `at`, of shape
/// `at.shape + y.shape[1:]`. `x` must ascend. Outside the data, steps take the first or last value.
pub fn lookup(x: &Array, y: &Array, at: &Array, kind: Lookup) -> Result<Array> {
    let (x, points) = (vector(x, "x")?, reals(at)?);
    let n = x.len();
    if y.shape().first() != Some(&n) || n == 0 {
        return Err(value(
            "x and y arrays must be equal in length along interpolation axis.",
        ));
    }
    let shape = [at.shape(), &y.shape()[1..]].concat();
    // How many points are before `p`; NaN comes last.
    let last = Cell::new(0);
    let before = |p: f64| near(&x, &last, |x| p.is_nan() || x < p);
    let upto = |p: f64| near(&x, &last, |x| p.is_nan() || x <= p);
    let middles: Vec<f64> = x.windows(2).map(|w| w[0] / 2.0 + w[1] / 2.0).collect();
    with_number!(is_complex(y)?, T => {
        let y = Rows::<T>::load(y)?;
        let mut out = Rows::<T>::zeros(points.len(), y.width);
        for (row, &p) in points.iter().enumerate() {
            let step = match kind {
                Lookup::Linear => {
                    let hi = before(p).clamp(1.min(n - 1), n - 1);
                    let lo = hi.saturating_sub(1);
                    if x[hi] == p {
                        hi
                    } else if x[lo] == p {
                        lo
                    } else {
                        let d = x[hi] - x[lo];
                        let (a, b) = ((x[hi] - p) / d, (p - x[lo]) / d);
                        out.set(row, |j| scale(y.row(hi)[j], b) + scale(y.row(lo)[j], a));
                        continue;
                    }
                }
                Lookup::Previous => upto(p).max(1) - 1,
                Lookup::Next => before(p).min(n - 1),
                // How many middles of the intervals the point is above, or also at.
                Lookup::Nearest => near(&middles, &last, |m| p.is_nan() || m < p),
                Lookup::NearestUp => near(&middles, &last, |m| p.is_nan() || m <= p),
            };
            out.set(row, |j| y.row(step)[j]);
        }
        store(out.data, &shape)
    })
}
