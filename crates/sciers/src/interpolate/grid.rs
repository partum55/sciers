//! Interpolation on a rectangular grid in any number of dimensions.

use numers::{Array, Result};

use super::bspline::{Derivatives, basis, find, interp_spline, not_a_knot};
use super::cubic::pchip_slopes;
use super::{Rows, is_complex, reals, scale, value, vector, with_number};
use crate::field::{Field, store};

/// How [`grid_interpolate`] finds a value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GridMethod {
    /// Linear along each axis.
    #[default]
    Linear,
    /// From the nearest point of the grid.
    Nearest,
    /// By [`pchip`](super::pchip) along one axis after the other, the last first.
    Pchip,
}

/// The points along the axes, which must ascend, and the shape of a value.
fn axes<'a>(points: &[Array], values: &'a Array) -> Result<(Vec<Vec<f64>>, &'a [usize])> {
    let grid = points
        .iter()
        .map(|p| vector(p, "points"))
        .collect::<Result<Vec<_>>>()?;
    let shape = values.shape();
    if grid.len() > shape.len()
        || grid
            .iter()
            .zip(shape)
            .any(|(g, n)| g.len() != *n || *n == 0)
    {
        return Err(value("the points along the axes do not go with the values"));
    }
    if grid.iter().any(|g| g.windows(2).any(|p| p[1] <= p[0])) {
        return Err(value("the points along each axis must ascend"));
    }
    Ok((grid, &shape[points.len()..]))
}

/// The points to interpolate at, in rows.
fn places(xi: &Array, n: usize) -> Result<Rows<f64>> {
    match xi.shape() {
        [_, w] if *w == n => Rows::load(xi),
        _ => Err(value(format!("xi must have the shape (m, {n})"))),
    }
}

/// The values at the `m` points `xi`, of shape `(m, n)` for `n` axes, from `values` on the grid of
/// `points`: an array of shape `(m, ...)`. The first and last pieces go on outside the grid.
pub fn grid_interpolate(
    points: &[Array],
    values: &Array,
    xi: &Array,
    method: GridMethod,
) -> Result<Array> {
    let (grid, rest) = axes(points, values)?;
    let n = grid.len();
    let xi_rows = places(xi, n)?;
    let m = xi.shape()[0];
    let width: usize = rest.iter().product();
    let shape = [&[m], rest].concat();
    if method == GridMethod::Pchip {
        let data = reals(values)?;
        return store(pchip_grid(&grid, &data, &xi_rows, m, width), &shape);
    }
    let mut strides = vec![1; n];
    for d in (1..n).rev() {
        strides[d - 1] = strides[d] * grid[d].len();
    }
    with_number!(is_complex(values)?, T => {
        let v = Rows::<T> { data: crate::field::load(values, values.shape())?, width };
        let mut out = Rows::<T>::zeros(m, width);
        // The lower corner of the cell, the way to the upper one, and how far the point is on it.
        let mut cell = vec![(0, 0, 0.0); n];
        for row in 0..m {
            let mut corner = 0;
            for (d, (g, &x)) in grid.iter().zip(xi_rows.row(row)).enumerate() {
                if g.len() == 1 {
                    cell[d] = (0, 0, 0.0);
                    continue;
                }
                let i = g[1..g.len() - 1].partition_point(|&g| g <= x);
                let part = (x - g[i]) / (g[i + 1] - g[i]);
                cell[d] = (i, strides[d], part);
                corner += i * strides[d];
            }
            if method == GridMethod::Nearest {
                let far = |c: &(usize, usize, f64)| if c.2 <= 0.5 { 0 } else { c.1 };
                let at = corner + cell.iter().map(far).sum::<usize>();
                out.set(row, |j| v.row(at)[j]);
                continue;
            }
            let out = out.row_mut(row);
            for side in 0..1usize << n {
                let (mut at, mut weight) = (corner, 1.0);
                for (d, c) in cell.iter().enumerate() {
                    if side >> (n - 1 - d) & 1 == 1 {
                        at += c.1;
                        weight *= c.2;
                    } else {
                        weight *= 1.0 - c.2;
                    }
                }
                out.iter_mut().zip(v.row(at)).for_each(|(o, &v)| *o += scale(v, weight));
            }
        }
        store(out.data, &shape)
    })
}

/// The data along the axis of length `n` that has `inner` elements after it, as rows.
fn along(data: &[f64], n: usize, inner: usize) -> Rows<f64> {
    let outer = data.len() / (n * inner);
    let mut out = Rows::zeros(n, outer * inner);
    for i in 0..n {
        for o in 0..outer {
            let from = &data[(o * n + i) * inner..][..inner];
            out.row_mut(i)[o * inner..][..inner].copy_from_slice(from);
        }
    }
    out
}

fn steps(x: &[f64]) -> Vec<f64> {
    x.windows(2).map(|p| p[1] - p[0]).collect()
}

fn pchip_grid(grid: &[Vec<f64>], data: &[f64], xi: &Rows<f64>, m: usize, width: usize) -> Vec<f64> {
    // The cubic at `x` of the piece that it lies in, for all columns.
    let at = |g: &[f64], y: &Rows<f64>, s: &Rows<f64>, x: f64| -> Vec<f64> {
        let i = g[1..g.len() - 1].partition_point(|&g| g <= x);
        let (h, z) = (g[i + 1] - g[i], x - g[i]);
        (0..y.width)
            .map(|j| {
                let (y0, s0, s1) = (y.row(i)[j], s.row(i)[j], s.row(i + 1)[j]);
                let slope = (y.row(i + 1)[j] - y0) / h;
                let t = (s0 + s1 - 2.0 * slope) / h;
                y0 + z * (s0 + z * ((slope - s0) / h - t + z * t / h))
            })
            .collect()
    };
    if data.is_empty() {
        return Vec::new();
    }
    let last = &grid[grid.len() - 1];
    let y = along(data, last.len(), width);
    let s = pchip_slopes(&steps(last), &y);
    let mut out = Vec::with_capacity(m * width);
    for row in 0..m {
        let x = xi.row(row);
        let mut folded = at(last, &y, &s, x[grid.len() - 1]);
        for (g, &x) in grid[..grid.len() - 1].iter().zip(x).rev() {
            let y = along(&folded, g.len(), width);
            folded = at(g, &y, &pchip_slopes(&steps(g), &y), x);
        }
        out.extend(folded);
    }
    out
}

/// A sum of products of B-splines, one along each axis (`scipy.interpolate.NdBSpline`).
#[derive(Clone, Debug)]
pub struct NdSpline {
    /// The knots along each axis.
    pub t: Vec<Vec<f64>>,
    /// The coefficients: first the axes of the grid, then those of a value.
    pub c: Array,
    /// The degrees.
    pub k: Vec<usize>,
}

/// The [`NdSpline`] of degree `k[d]` along axis `d` through `values` on the grid of `points`.
pub fn grid_spline(points: &[Array], values: &Array, k: &[usize]) -> Result<NdSpline> {
    let (grid, _) = axes(points, values)?;
    let short = grid.iter().zip(k).any(|(g, &k)| g.len() <= k || k == 0);
    if k.len() != grid.len() || short {
        return Err(value(
            "there must be a degree of at least 1, and more points, for each axis",
        ));
    }
    let t: Vec<_> = grid.iter().zip(k).map(|(g, &k)| not_a_knot(g, k)).collect();
    // One axis after the other goes to the front, is solved for, and goes to the back.
    let shape = values.shape();
    let c = with_number!(is_complex(values)?, T => {
        let mut data = crate::field::load::<T>(values, shape)?;
        for d in 0..shape.len() {
            let n = shape[d];
            let other = data.len() / n.max(1);
            if d < grid.len() && other > 0 {
                let y = store(data, &[n, other])?;
                let knots = Array::from_vec(t[d].clone(), &[t[d].len()])?;
                let (x, no) = (&points[d], Derivatives::none());
                let c = interp_spline(x, &y, &knots, k[d], &no, &no)?.c;
                data = crate::field::load::<T>(&c, &[n, other])?;
            }
            data = (0..other).flat_map(|j| (0..n).map(move |i| (i, j)))
                .map(|(i, j)| data[i * other + j])
                .collect();
        }
        store(data, shape)?
    });
    Ok(NdSpline {
        t,
        c,
        k: k.to_vec(),
    })
}

impl NdSpline {
    /// The derivatives of order `nu[d]` along axis `d` at the `m` points `xi`, of shape `(m, n)` for
    /// `n` axes: an array of shape `(m, ...)`.
    pub fn evaluate(&self, xi: &Array, nu: &[usize], extrapolate: bool) -> Result<Array> {
        let n = self.t.len();
        let shape = self.c.shape();
        let fits = |d: usize| self.t[d].len() == shape[d] + self.k[d] + 1 && shape[d] > self.k[d];
        if self.k.len() != n || nu.len() != n || shape.len() < n || !(0..n).all(fits) {
            return Err(value("Knots, coefficients and degree are inconsistent."));
        }
        let x = places(xi, n)?;
        let m = xi.shape()[0];
        let (axes, rest) = shape.split_at(n);
        let out_shape = [&[m], rest].concat();
        with_number!(is_complex(&self.c)?, T => {
            let width = rest.iter().product();
            let c = Rows::<T> { data: crate::field::load(&self.c, shape)?, width };
            let mut out = Rows::<T>::zeros(m, width);
            let mut h = Vec::new();
            for row in 0..m {
                // The coefficients that count here, and the products of the B-splines so far.
                let mut terms = vec![(0, 1.0)];
                for (d, &x) in x.row(row).iter().enumerate() {
                    let k = self.k[d];
                    let Some(i) = find(&self.t[d], k, x, extrapolate) else {
                        terms = Vec::new();
                        out.row_mut(row).fill(<T as Field>::parts(f64::NAN, 0.0));
                        break;
                    };
                    basis(&self.t[d], k, x, i, nu[d], &mut h);
                    terms = terms
                        .iter()
                        .flat_map(|&(at, w)| {
                            let from = at * axes[d] + i - k;
                            h.iter().enumerate().map(move |(a, h)| (from + a, w * h))
                        })
                        .collect();
                }
                let out = out.row_mut(row);
                for (at, w) in terms {
                    out.iter_mut().zip(c.row(at)).for_each(|(o, &c)| *o += scale(c, w));
                }
            }
            store(out.data, &out_shape)
        })
    }
}
