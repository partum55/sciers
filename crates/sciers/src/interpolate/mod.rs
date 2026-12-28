//! Interpolation: `scipy.interpolate` on [`numers::Array`].
//!
//! Data come as points `x` in ascending order and values `y` with one entry for each point along
//! their first axis. `y` may have further axes, and may be complex. Everything is computed as `f64`
//! or complex numbers of it.
//!
//! ```
//! use sciers::Array;
//! use sciers::interpolate::{Boundary, Extrapolate, cubic_spline};
//!
//! let x = Array::from_vec(vec![0.0, 1.0, 2.0, 3.0], &[4])?;
//! let y = Array::from_vec(vec![0.0, 1.0, 8.0, 27.0], &[4])?;
//! let s = cubic_spline(&x, &y, Boundary::NotAKnot, Boundary::NotAKnot)?;
//! let at = Array::from_vec(vec![1.5], &[1])?;
//! let v = s.evaluate(&at, 0, Extrapolate::Yes)?.to_vec::<f64>().unwrap();
//! assert!((v[0] - 3.375).abs() < 1e-12);
//! # Ok::<(), sciers::Error>(())
//! ```

mod bernstein;
mod bspline;
mod cubic;
mod global;
mod grid;
mod lookup;
mod ndppoly;
mod ppoly;
mod rational;
mod rbf;
mod ring;
mod scattered;
mod smoothing;
mod sphere;
mod surface;

pub use bernstein::{from_derivatives, raise_degree};
pub use bspline::{
    BSpline, Derivatives, design_matrix, interp_spline, lsq_spline, not_a_knot, periodic_spline,
    spline_through,
};
pub use cubic::{Boundary, akima, cubic_spline, hermite, pchip};
pub use global::{Barycentric, Krogh};
pub use grid::{GridMethod, NdSpline, grid_interpolate, grid_spline};
pub use lookup::{Lookup, lookup};
pub use ndppoly::NdPPoly;
pub use ppoly::{Basis, PPoly};
pub use rational::{Aaa, Rational, aaa, floater_hormann};
pub use rbf::{Kernel, Rbf, RbfOptions, monomials};
pub use scattered::{Scattered, estimate_gradients};
pub use smoothing::{
    FitStart, FitStatus, SmoothFit, SmoothOptions, fit_with_knots, knot_sets, smooth_fit,
    smoothing_spline,
};
pub use sphere::{Pole, sphere_fit, sphere_grid_fit};
pub use surface::{Points, Surface, SurfaceFit, SurfaceKnots, grid_fit, surface_fit};

use numers::{Array, Error, Result};

use crate::field::{Field, load};

/// What to do with points outside the data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Extrapolate {
    /// Continue the first and the last piece.
    #[default]
    Yes,
    /// Give NaN.
    No,
    /// Repeat the data.
    Periodic,
}

/// Runs `$body` with `$T` as the element type for data that are complex or not.
macro_rules! with_number {
    ($complex:expr, $T:ident => $body:expr) => {
        if $complex {
            type $T = faer::c64;
            $body
        } else {
            type $T = f64;
            $body
        }
    };
}
use with_number;

fn value(msg: impl Into<String>) -> Error {
    Error::Value(msg.into())
}

/// Whether to compute with complex numbers; an error for what is no number.
fn is_complex(a: &Array) -> Result<bool> {
    let d = a.dtype();
    match d.is_numeric() || d.is_bool() {
        true => Ok(d.is_complex()),
        false => Err(Error::Type(format!(
            "interpolation does not support dtype {d}"
        ))),
    }
}

/// The elements of a real array, in row-major order.
fn reals(a: &Array) -> Result<Vec<f64>> {
    if is_complex(a)? {
        return Err(Error::Type(
            "expected real numbers, got complex ones".into(),
        ));
    }
    load::<f64>(a, a.shape())
}

/// The elements of an array with one axis.
fn vector(a: &Array, name: &str) -> Result<Vec<f64>> {
    match a.ndim() {
        1 => reals(a),
        _ => Err(value(format!("`{name}` must be 1-dimensional."))),
    }
}

/// `n * width` zeros, or an error if there is no memory for them.
fn zeros<T: Field>(n: usize, width: usize) -> Result<Vec<T>> {
    let (mut out, size) = (Vec::new(), n.saturating_mul(width));
    out.try_reserve_exact(size)
        .map_err(|_| Error::Memory(format!("Unable to allocate {size} numbers")))?;
    out.resize(size, T::zero());
    Ok(out)
}

/// Values in rows, one for each point, whatever axes a row had.
#[derive(Clone)]
struct Rows<T> {
    data: Vec<T>,
    /// Elements of a row.
    width: usize,
}

impl<T: Field> Rows<T> {
    fn load(y: &Array) -> Result<Self> {
        Ok(Rows {
            data: load::<T>(y, y.shape())?,
            width: y.shape().iter().skip(1).product(),
        })
    }

    fn zeros(n: usize, width: usize) -> Self {
        Rows {
            data: vec![T::zero(); n * width],
            width,
        }
    }

    fn row(&self, i: usize) -> &[T] {
        &self.data[i * self.width..][..self.width]
    }

    fn row_mut(&mut self, i: usize) -> &mut [T] {
        &mut self.data[i * self.width..][..self.width]
    }

    /// `f(j, row i)` as row `i`, for every column `j`.
    fn set(&mut self, i: usize, f: impl Fn(usize) -> T) {
        for (j, x) in self.row_mut(i).iter_mut().enumerate() {
            *x = f(j);
        }
    }
}

/// `x` times a real number.
fn scale<T: Field>(x: T, by: f64) -> T {
    T::parts(x.re() * by, x.im() * by)
}

/// The remainder with the sign of `b`, as Python's `%`.
fn modulo(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r != 0.0 && (r < 0.0) != (b < 0.0) {
        r + b
    } else {
        r
    }
}
