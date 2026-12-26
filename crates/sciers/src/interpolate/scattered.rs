//! Interpolation on the simplices of a Delaunay triangulation.

use faer::c64;
use numers::{Array, Complex, Result};

use super::{Rows, is_complex, reals, scale, value, with_number};
use crate::field::{Field, store};
use crate::par::for_each;
use crate::spatial::Delaunay;

/// The values of a function at the points of a triangulation, to interpolate between them.
///
/// ```
/// use sciers::Array;
/// use sciers::interpolate::{Scattered, estimate_gradients};
/// use sciers::spatial::Delaunay;
///
/// let points = Array::from_vec(vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[4, 2])?;
/// // 1 + 2 x + 3 y
/// let values = Array::from_vec(vec![1.0, 3.0, 4.0, 6.0], &[4])?;
/// let tri = Delaunay::new(&points, false, None)?;
/// let f = Scattered::new(&tri, &values)?;
/// let at = Array::from_vec(vec![0.25, 0.5, 2.0, 0.0], &[2, 2])?;
/// let outside = numers::Complex::new(-1.0, 0.0);
/// let linear = f.linear(&at, outside, 1e-13)?.to_vec::<f64>().unwrap();
/// assert!((linear[0] - 3.0).abs() < 1e-14 && linear[1] == -1.0);
/// let (gradients, converged) = estimate_gradients(&tri, &values, 400, 1e-6)?;
/// let cubic = f.clough_tocher(&gradients, &at, outside, 1e-13)?.to_vec::<f64>().unwrap();
/// assert!(converged && (cubic[0] - 3.0).abs() < 1e-5);
/// # Ok::<(), sciers::Error>(())
/// ```
#[derive(Clone, Copy)]
pub struct Scattered<'a> {
    tri: &'a Delaunay,
    values: &'a Array,
}

/// Points from which a thread gets its own piece.
const PIECE: usize = 1024;

impl<'a> Scattered<'a> {
    /// `values` have one entry along their first axis for each point of `tri`.
    pub fn new(tri: &'a Delaunay, values: &'a Array) -> Result<Self> {
        if values.shape().first() != Some(&tri.npoints()) {
            return Err(value("different number of values and points"));
        }
        Ok(Scattered { tri, values })
    }

    /// Linear interpolation at the rows of `at`, `fill` outside of the triangulation. `tolerance` is that of
    /// [`Delaunay::locate`].
    pub fn linear(&self, at: &Array, fill: Complex<f64>, tolerance: f64) -> Result<Array> {
        with_number!(is_complex(self.values)?, T => {
            let values = Rows::<T>::load(self.values)?;
            self.at_points(at, fill, tolerance, |i, c, out| {
                out.fill(T::zero());
                for (&v, &c) in self.simplex(i).iter().zip(c) {
                    for (out, &y) in out.iter_mut().zip(values.row(v as usize)) {
                        *out += scale(y, c);
                    }
                }
            })
        })
    }

    /// The same with cubic polynomials on three parts of each triangle that make a function with a continuous gradient,
    /// for points in the plane. `gradients` have the shape of the values and an axis of length 2 at the end.
    pub fn clough_tocher(
        &self,
        gradients: &Array,
        at: &Array,
        fill: Complex<f64>,
        tolerance: f64,
    ) -> Result<Array> {
        in_plane(self.tri)?;
        let mut shape = self.values.shape().to_vec();
        shape.push(2);
        if gradients.shape() != shape {
            return Err(value("the gradients must have two entries for each value"));
        }
        with_number!(is_complex(self.values)?, T => {
            let values = Rows::<T>::load(self.values)?;
            let gradients = Rows::<T>::load(gradients)?;
            self.at_points(at, fill, tolerance, |i, c, out| {
                let triangle = Triangle::new(self.tri, i);
                let v = [0, 1, 2].map(|k| self.simplex(i)[k] as usize);
                for (j, out) in out.iter_mut().enumerate() {
                    let f = v.map(|v| values.row(v)[j]);
                    let df = v.map(|v| [0, 1].map(|k| gradients.row(v)[2 * j + k]));
                    *out = triangle.evaluate(c, f, df);
                }
            })
        })
    }

    fn simplex(&self, i: usize) -> &[i32] {
        let w = self.tri.dim() + 1;
        &self.tri.simplices()[i * w..][..w]
    }

    /// `f(simplex, barycentric coordinates, out)` for every row of `at` in the triangulation.
    fn at_points<T: Field>(
        &self,
        at: &Array,
        fill: Complex<f64>,
        tolerance: f64,
        f: impl Fn(usize, &[f64], &mut [T]) + Sync + Send,
    ) -> Result<Array> {
        let d = self.tri.dim();
        if at.ndim() != 2 || at.shape()[1] != d {
            return Err(value("number of dimensions in xi does not match x"));
        }
        let (n, x) = (at.shape()[0], reals(at)?);
        let width: usize = self.values.shape()[1..].iter().product();
        let mut shape = self.values.shape().to_vec();
        shape[0] = n;
        if n * width == 0 {
            return store(Vec::<T>::new(), &shape);
        }
        let simplices = self.tri.find_simplices(&x, tolerance);
        let mut out = vec![T::parts(fill.re, fill.im); n * width];
        let rows = out.chunks_mut(PIECE * width).collect();
        for_each(rows, n * width * 32, |piece, rows| {
            let mut c = vec![0.0; d + 1];
            for (i, out) in rows.chunks_exact_mut(width).enumerate() {
                let i = piece * PIECE + i;
                if let Ok(s) = usize::try_from(simplices[i]) {
                    self.tri.barycentric(s, &x[i * d..(i + 1) * d], &mut c);
                    f(s, &c, out);
                }
            }
        });
        store(out, &shape)
    }
}

fn in_plane(tri: &Delaunay) -> Result<()> {
    match tri.dim() {
        2 => Ok(()),
        _ => Err(value(
            "this mode of interpolation available only for 2-D data",
        )),
    }
}

/// The edges of a triangle and, for the edge opposite each vertex, the direction in which the derivative of the
/// interpolant is linear along that edge.
struct Triangle {
    edges: [[f64; 2]; 3],
    g: [f64; 3],
}

impl Triangle {
    fn new(tri: &Delaunay, i: usize) -> Self {
        let corners = |i: usize| {
            [0, 1, 2].map(|k| {
                let v = tri.simplices()[3 * i + k] as usize;
                [tri.points()[2 * v], tri.points()[2 * v + 1]]
            })
        };
        let p = corners(i);
        let edges = [0, 1, 2].map(|k| [0, 1].map(|a| p[(k + 1) % 3][a] - p[k][a]));
        // The direction is from this centroid to that of the neighbor. Both triangles agree on it, and it stays the same
        // when the plane is transformed.
        let g = [0, 1, 2].map(|k| {
            let Ok(other) = usize::try_from(tri.neighbors()[3 * i + k]) else {
                return -0.5;
            };
            let p = corners(other);
            let mut c = [0.0; 3];
            tri.barycentric(
                i,
                &[0, 1].map(|a| (p[0][a] + p[1][a] + p[2][a]) / 3.0),
                &mut c,
            );
            let (near, far) = (c[(k + 1) % 3], c[(k + 2) % 3]);
            (2.0 * far + near - 1.0) / (2.0 - 3.0 * far - 3.0 * near)
        });
        Triangle { edges, g }
    }

    /// The value at barycentric coordinates `b` from the values and gradients at the corners.
    fn evaluate<T: Field>(&self, b: &[f64], f: [T; 3], df: [[T; 2]; 3]) -> T {
        let sum = |terms: &[(T, f64)]| {
            let mut out = T::zero();
            for &(x, by) in terms {
                out += scale(x, by);
            }
            out
        };
        // The derivative at corner `k` along edge `e`.
        let along = |k: usize, e: usize| {
            let e = self.edges[e];
            scale(df[k][0], e[0]) + scale(df[k][1], e[1])
        };
        let [c3000, c0300, c0030] = f;
        let third = 1.0 / 3.0;
        let c2100 = sum(&[(along(0, 0), third), (f[0], 1.0)]);
        let c2010 = sum(&[(along(0, 2), -third), (f[0], 1.0)]);
        let c1200 = sum(&[(along(1, 0), -third), (f[1], 1.0)]);
        let c0210 = sum(&[(along(1, 1), third), (f[1], 1.0)]);
        let c1020 = sum(&[(along(2, 2), third), (f[2], 1.0)]);
        let c0120 = sum(&[(along(2, 1), -third), (f[2], 1.0)]);
        let mean = |a: T, b: T, c: T| scale(a + b + c, third);
        let c2001 = mean(c2100, c2010, c3000);
        let c0201 = mean(c1200, c0300, c0210);
        let c0021 = mean(c1020, c0120, c0030);

        // The coefficient inside next to the edge from `a` to `d`, which has `b` and `c` on it.
        let inner = |g: f64, [a, b, c, d]: [T; 4], x: T, y: T| {
            let bend = sum(&[(a, -g), (b, 3.0 * g), (c, -3.0 * g), (d, g)]);
            scale(
                bend + sum(&[(a, -1.0), (b, 2.0), (c, -1.0), (x, 1.0), (y, 1.0)]),
                0.5,
            )
        };
        let c0111 = inner(self.g[0], [c0300, c0210, c0120, c0030], c0021, c0201);
        let c1011 = inner(self.g[1], [c0030, c1020, c2010, c3000], c2001, c0021);
        let c1101 = inner(self.g[2], [c3000, c2100, c1200, c0300], c2001, c0201);
        let c1002 = mean(c1101, c1011, c2001);
        let c0102 = mean(c1101, c0111, c0201);
        let c0012 = mean(c1011, c0111, c0021);
        let c0003 = mean(c1002, c0102, c0012);

        // Coordinates in the part of the triangle that has the point: one of the first three is 0.
        let least = b[0].min(b[1]).min(b[2]);
        let [x, y, z] = [b[0] - least, b[1] - least, b[2] - least];
        let w = 3.0 * least;
        sum(&[
            (c3000, x * x * x),
            (c2100, 3.0 * x * x * y),
            (c2010, 3.0 * x * x * z),
            (c2001, 3.0 * x * x * w),
            (c1200, 3.0 * x * y * y),
            (c1101, 6.0 * x * y * w),
            (c1020, 3.0 * x * z * z),
            (c1011, 6.0 * x * z * w),
            (c1002, 3.0 * x * w * w),
            (c0300, y * y * y),
            (c0210, 3.0 * y * y * z),
            (c0201, 3.0 * y * y * w),
            (c0120, 3.0 * y * z * z),
            (c0111, 6.0 * y * z * w),
            (c0102, 3.0 * y * w * w),
            (c0030, z * z * z),
            (c0021, 3.0 * z * z * w),
            (c0012, 3.0 * z * w * w),
            (c0003, w * w * w),
        ])
    }
}

/// An edge from a vertex: the other end, the vector there, and that vector over the cube of its length.
struct Edge {
    to: usize,
    e: [f64; 2],
    by_cube: [f64; 2],
}

/// Gradients at the points of a triangulation in the plane that make the integral of the squared second derivative along
/// all edges least, by at most `max_iter` rounds over the points. Also whether every change of the last round was below
/// `tol`, relative to gradients above 1.
///
/// They have the shape of `values` and an axis of length 2 at the end. They are NaN for copies of another point.
pub fn estimate_gradients(
    tri: &Delaunay,
    values: &Array,
    max_iter: usize,
    tol: f64,
) -> Result<(Array, bool)> {
    in_plane(tri)?;
    if values.shape().first() != Some(&tri.npoints()) {
        return Err(value("'y' has a wrong number of items"));
    }
    let n = tri.npoints();
    let (starts, vertices) = tri.vertex_neighbors();
    let point = |i: usize| &tri.points()[2 * i..2 * i + 2];
    let mut edges = Vec::with_capacity(vertices.len());
    // The inverse of the 2 x 2 matrix of each point.
    let mut inverse = Vec::with_capacity(n);
    for i in 0..n {
        let mut q = [0.0; 3];
        for &to in &vertices[starts[i] as usize..starts[i + 1] as usize] {
            let to = to as usize;
            let e = [0, 1].map(|a| point(to)[a] - point(i)[a]);
            let cube = (e[0] * e[0] + e[1] * e[1]).sqrt().powi(3);
            let by_cube = e.map(|x| x / cube);
            q[0] += 4.0 * e[0] * by_cube[0];
            q[1] += 4.0 * e[0] * by_cube[1];
            q[2] += 4.0 * e[1] * by_cube[1];
            edges.push(Edge { to, e, by_cube });
        }
        let det = q[0] * q[2] - q[1] * q[1];
        inverse.push([q[2] / det, -q[1] / det, q[0] / det]);
    }

    let gradient = |data: &[f64]| {
        let mut y = vec![[0.0_f64; 2]; n];
        for _ in 0..max_iter {
            let mut err = 0.0_f64;
            for i in 0..n {
                let mut s = [0.0; 2];
                for edge in &edges[starts[i] as usize..starts[i + 1] as usize] {
                    let there = y[edge.to];
                    let slope = edge.e[0] * there[0] + edge.e[1] * there[1];
                    let by = 6.0 * (data[i] - data[edge.to]) + 2.0 * slope;
                    s[0] += by * edge.by_cube[0];
                    s[1] += by * edge.by_cube[1];
                }
                let [a, b, c] = inverse[i];
                let new = [-(a * s[0] + b * s[1]), -(b * s[0] + c * s[1])];
                let change = (y[i][0] - new[0]).abs().max((y[i][1] - new[1]).abs());
                err = err.max(change / new[0].abs().max(new[1].abs()).max(1.0));
                y[i] = new;
            }
            if err < tol {
                return (y, true);
            }
        }
        (y, false)
    };

    let mut shape = values.shape().to_vec();
    shape.push(2);
    let complex = is_complex(values)?;
    let all = Rows::<c64>::load(values)?;
    let parts = if complex { 2 } else { 1 };
    let mut columns = vec![(Vec::new(), true); all.width * parts];
    let work = columns.len() * edges.len() * 64;
    for_each(columns.iter_mut().collect(), work, |j, out| {
        let part = |x: &c64| if j % parts == 0 { x.re } else { x.im };
        let data: Vec<f64> = (0..n).map(|i| part(&all.row(i)[j / parts])).collect();
        *out = gradient(&data);
    });
    let converged = columns.iter().all(|c| c.1);
    let entry = |i: usize| (i / (2 * all.width), i / 2 % all.width, i % 2);
    let out = 2 * n * all.width;
    let array = if complex {
        let at = |i| {
            let (p, j, a) = entry(i);
            c64::new(columns[2 * j].0[p][a], columns[2 * j + 1].0[p][a])
        };
        store((0..out).map(at).collect(), &shape)?
    } else {
        let at = |i| {
            let (p, j, a) = entry(i);
            columns[j].0[p][a]
        };
        store((0..out).map(at).collect::<Vec<f64>>(), &shape)?
    };
    Ok((array, converged))
}
