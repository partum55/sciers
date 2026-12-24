//! Filters, their design and linear systems.

mod apply;
mod design;
mod fir;
mod lti;
mod place;
mod remez;
mod residue;
mod response;
mod smooth;
mod spline;

pub use apply::*;
pub use design::*;
pub use fir::*;
pub use lti::*;
pub use place::*;
pub use remez::*;
pub use residue::*;
pub use response::*;
pub use smooth::*;
pub use spline::*;

use faer::c64;
use numers::{Array, DType, Error, Result};

use crate::field::{Field, load, store, with_field};

fn value(message: String) -> Error {
    Error::Value(message)
}

/// The number of elements of `a`.
fn size(a: &Array) -> usize {
    a.shape().iter().product()
}

/// Whether the arrays of inexact numbers among `arrays` are all of single precision.
fn precision_of(arrays: &[&Array]) -> bool {
    let inexact = arrays.iter().map(|a| a.dtype()).filter(|d| {
        matches!(
            d,
            DType::F16 | DType::F32 | DType::F64 | DType::C64 | DType::C128
        )
    });
    let mut some = false;
    for d in inexact {
        if matches!(d, DType::F64 | DType::C128) {
            return false;
        }
        some = true;
    }
    some
}

/// `a` in single precision if `single`.
fn cast(a: &Array, single: bool) -> Result<Array> {
    match (single, a.dtype()) {
        (true, DType::F64) => a.astype(DType::F32),
        (true, DType::C128) => a.astype(DType::C64),
        _ => Ok(a.clone()),
    }
}

/// The elements of `a`, in row-major order.
fn complex(a: &Array) -> Result<Vec<c64>> {
    load::<c64>(a, a.shape())
}

/// The elements of a real `a`, in row-major order.
fn real(a: &Array) -> Result<Vec<f64>> {
    load::<f64>(a, a.shape())
}

/// The array of `shape` with these numbers, of dtype `dtype`; a real one drops imaginary parts.
fn narrow(data: &[c64], shape: &[usize], dtype: DType) -> Result<Array> {
    with_field!(dtype, T => {
        store::<T>(data.iter().map(|z| T::parts(z.re, z.im)).collect(), shape)
    })
}

fn vector(data: Vec<f64>) -> Result<Array> {
    let n = data.len();
    Array::from_vec(data, &[n])
}

fn cvector(data: Vec<c64>) -> Result<Array> {
    let n = data.len();
    store::<c64>(data, &[n])
}

/// The coefficients, highest power first, of the product of `x - r` over `roots`.
fn expand(roots: &[c64]) -> Vec<c64> {
    let mut a = vec![c64::new(1.0, 0.0)];
    for &r in roots {
        a.push(c64::new(0.0, 0.0));
        for i in (1..a.len()).rev() {
            let prev = a[i - 1];
            a[i] -= r * prev;
        }
    }
    a
}

/// The product of two polynomials, or the full convolution of two sequences.
fn product(a: &[c64], b: &[c64]) -> Vec<c64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![c64::new(0.0, 0.0); a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}
