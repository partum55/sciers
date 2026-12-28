//! Interpolation of scattered points with radial basis functions.

use std::collections::BTreeMap;

use faer::{Mat, MatMut, Par};
use numers::{Array, Error, Result};

use super::{Rows, value};
use crate::field::store;
use crate::linalg::Trans;
use crate::linalg::factor::Lu;

/// A function of the distance `r`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kernel {
    /// `-r`.
    Linear,
    /// `r^2 log(r)`.
    #[default]
    ThinPlateSpline,
    /// `r^3`.
    Cubic,
    /// `-r^5`.
    Quintic,
    /// `-sqrt(1 + r^2)`.
    Multiquadric,
    /// `1 / sqrt(1 + r^2)`.
    InverseMultiquadric,
    /// `1 / (1 + r^2)`.
    InverseQuadratic,
    /// `exp(-r^2)`.
    Gaussian,
}

impl Kernel {
    fn of(self, r: f64) -> f64 {
        match self {
            Kernel::Linear => -r,
            Kernel::ThinPlateSpline if r == 0.0 => 0.0,
            Kernel::ThinPlateSpline => r * r * r.ln(),
            Kernel::Cubic => r * r * r,
            Kernel::Quintic => -(r * r * r * r * r),
            Kernel::Multiquadric => -(r * r + 1.0).sqrt(),
            Kernel::InverseMultiquadric => 1.0 / (r * r + 1.0).sqrt(),
            Kernel::InverseQuadratic => 1.0 / (r * r + 1.0),
            Kernel::Gaussian => (-r * r).exp(),
        }
    }
}

/// What [`Rbf`] is made of.
#[derive(Clone, Copy, Debug)]
pub struct RbfOptions {
    /// The function of the distance.
    pub kernel: Kernel,
    /// What distances are multiplied by.
    pub epsilon: f64,
    /// The degree of the polynomial that is added, or `None` for none.
    pub degree: Option<usize>,
    /// How many of the nearest points a value comes from, or `None` for all.
    pub neighbors: Option<usize>,
}

/// The exponents of all products of `n` variables up to a degree.
pub fn monomials(n: usize, degree: Option<usize>) -> Vec<Vec<usize>> {
    let Some(degree) = degree else {
        return Vec::new();
    };
    // Products of one degree, with the last variable in them, from which the next degree follows.
    let mut last = vec![(0, vec![0; n])];
    let mut out = vec![vec![0; n]];
    for _ in 0..degree {
        let mut next = Vec::new();
        for (from, p) in &last {
            for v in *from..n {
                let mut p = p.clone();
                p[v] += 1;
                next.push((v, p));
            }
        }
        out.extend(next.iter().map(|p| p.1.clone()));
        last = next;
    }
    out
}

fn monomial(x: &[f64], powers: &[usize]) -> f64 {
    x.iter()
        .zip(powers)
        .map(|(x, &p)| x.powi(p as i32))
        .product()
}

fn distance(x: &[f64], y: &[f64], by: f64) -> f64 {
    x.iter()
        .zip(y)
        .map(|(x, y)| (x * by - y * by).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// `scipy.interpolate.RBFInterpolator` for real values.
#[derive(Clone)]
pub struct Rbf {
    y: Rows<f64>,
    d: Rows<f64>,
    smoothing: Vec<f64>,
    options: RbfOptions,
    powers: Vec<Vec<usize>>,
    /// For all points at once.
    system: Option<System>,
}

/// The solution for some of the points.
#[derive(Clone)]
struct System {
    points: Vec<usize>,
    shift: Vec<f64>,
    scale: Vec<f64>,
    c: Rows<f64>,
}

impl Rbf {
    /// The interpolant of the values `d`, `(n, m)`, at the points `y`, `(n, dimensions)`. With
    /// `smoothing` for a point above 0, it need not go through it.
    pub fn new(y: &Array, d: &Array, smoothing: &[f64], options: RbfOptions) -> Result<Self> {
        let ([n, dims], [rows, _]) = (y.shape(), d.shape()) else {
            return Err(value("`y` must be a 2-dimensional array."));
        };
        if rows != n || smoothing.len() != *n {
            return Err(value(format!(
                "Expected the first axis of `d` to have length {n}."
            )));
        }
        let mut out = Rbf {
            y: Rows::load(y)?,
            d: Rows::load(d)?,
            smoothing: smoothing.to_vec(),
            options,
            powers: monomials(*dims, options.degree),
            system: None,
        };
        let points = options.neighbors.unwrap_or(*n).min(*n);
        if out.powers.len() > points {
            return Err(value(format!(
                "At least {} data points are required when `degree` is {} and the number of \
                 dimensions is {dims}.",
                out.powers.len(),
                options.degree.unwrap_or(0)
            )));
        }
        if options.neighbors.is_none() {
            out.system = Some(out.solve((0..*n).collect())?);
        }
        Ok(out)
    }

    fn solve(&self, points: Vec<usize>) -> Result<System> {
        let (p, r, dims) = (points.len(), self.powers.len(), self.y.width);
        let (mut shift, mut scale) = (vec![0.0; dims], vec![1.0; dims]);
        for v in 0..dims {
            let of = points.iter().map(|&i| self.y.row(i)[v]);
            let low = of.clone().fold(f64::INFINITY, f64::min);
            let high = of.fold(f64::NEG_INFINITY, f64::max);
            shift[v] = (high + low) / 2.0;
            if high != low {
                scale[v] = (high - low) / 2.0;
            }
        }
        let mut system = System {
            points,
            shift,
            scale,
            c: Rows::zeros(p + r, self.d.width),
        };
        let poly = Mat::from_fn(p, r, |i, j| {
            monomial(&system.unit(self.y.row(system.points[i])), &self.powers[j])
        });
        let of = |i: usize| self.y.row(system.points[i]);
        // The kernel of all pairs, of which one half is enough.
        let mut pairs = vec![0.0; p * p];
        let rows = pairs.chunks_exact_mut(p.max(1)).collect();
        crate::par::for_each(rows, 8 * p * p, |i, row: &mut [f64]| {
            for (j, k) in row[..=i].iter_mut().enumerate() {
                *k = self
                    .options
                    .kernel
                    .of(distance(of(i), of(j), self.options.epsilon));
            }
            row[i] += self.smoothing[system.points[i]];
        });
        let a = Mat::from_fn(p + r, p + r, |i, j| match (i < p, j < p) {
            (true, true) => pairs[i.max(j) * p + i.min(j)],
            (true, false) => poly[(i, j - p)],
            (false, true) => poly[(j, i - p)],
            (false, false) => 0.0,
        });
        for i in 0..p {
            let from = self.d.row(system.points[i]);
            system.c.row_mut(i).copy_from_slice(from);
        }
        let width = self.d.width;
        crate::par::with(p + r, |par: Par| {
            let lu = Lu::new(a.as_ref(), par);
            if lu.zero_pivot().is_some() {
                return Err(self.singular(&poly));
            }
            if width > 0 {
                let c = MatMut::from_row_major_slice_mut(&mut system.c.data, p + r, width);
                lu.solve(Trans::No, c, par);
            }
            Ok(())
        })?;
        Ok(system)
    }

    fn singular(&self, poly: &Mat<f64>) -> Error {
        let r = poly.ncols();
        let mut msg = "Singular matrix.".to_owned();
        if r > 0
            && let Ok(s) = poly.singular_values()
        {
            let largest = s.iter().copied().fold(0.0, f64::max);
            let least = largest * poly.nrows().max(r) as f64 * f64::EPSILON;
            let rank = s.iter().filter(|&&s| s > least).count();
            if rank < r {
                msg = format!(
                    "Singular matrix. The matrix of monomials evaluated at the data point \
                     coordinates does not have full column rank ({rank}/{r})."
                );
            }
        }
        Error::LinAlg(msg)
    }

    fn evaluate_with(&self, system: &System, x: &[f64], out: &mut [f64]) {
        let mut add = |i: usize, by: f64| {
            out.iter_mut()
                .zip(system.c.row(i))
                .for_each(|(o, c)| *o += c * by);
        };
        for (i, &at) in system.points.iter().enumerate() {
            let r = distance(x, self.y.row(at), self.options.epsilon);
            add(i, self.options.kernel.of(r));
        }
        let unit = system.unit(x);
        for (i, p) in self.powers.iter().enumerate() {
            add(system.points.len() + i, monomial(&unit, p));
        }
    }

    /// The values at the points `x`, `(q, dimensions)`: an array `(q, m)`.
    pub fn evaluate(&self, x: &Array) -> Result<Array> {
        match x.shape() {
            [_, w] if *w == self.y.width => {}
            [_, _] => {
                return Err(value(format!(
                    "Expected the second axis of `x` to have length {}.",
                    self.y.width
                )));
            }
            _ => return Err(value("`x` must be a 2-dimensional array.")),
        }
        let q = x.shape()[0];
        let x = Rows::<f64>::load(x)?;
        let mut out = Rows::<f64>::zeros(q, self.d.width);
        if let Some(system) = &self.system {
            for i in 0..q {
                self.evaluate_with(system, x.row(i), out.row_mut(i));
            }
        } else {
            // Points with the same neighbours share a system.
            let mut groups: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
            for i in 0..q {
                groups.entry(self.nearest(x.row(i))).or_default().push(i);
            }
            for (points, of) in groups {
                let system = self.solve(points)?;
                for i in of {
                    self.evaluate_with(&system, x.row(i), out.row_mut(i));
                }
            }
        }
        store(out.data, &[q, self.d.width])
    }

    /// The points that are nearest to `x`, in ascending order.
    fn nearest(&self, x: &[f64]) -> Vec<usize> {
        let n = self.smoothing.len();
        let count = self.options.neighbors.unwrap_or(n).min(n);
        let mut by: Vec<(f64, usize)> = (0..n)
            .map(|i| (distance(x, self.y.row(i), 1.0), i))
            .collect();
        by.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut out: Vec<usize> = by[..count].iter().map(|p| p.1).collect();
        out.sort_unstable();
        out
    }
}

impl System {
    /// The point in coordinates from -1 to 1.
    fn unit(&self, x: &[f64]) -> Vec<f64> {
        let ends = self.shift.iter().zip(&self.scale);
        x.iter()
            .zip(ends)
            .map(|(x, (shift, scale))| (x - shift) / scale)
            .collect()
    }
}
