//! Vectors of `f64`, and the way to and from arrays.

use faer::Mat;
use numers::{Array, Error, Result};

use crate::field::{load, owned, view};

pub fn value(msg: impl Into<String>) -> Error {
    Error::Value(msg.into())
}

pub fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).expect("one axis of this length")
}

/// The elements of a real array, in row-major order.
pub fn elements(a: &Array) -> Result<Vec<f64>> {
    if a.dtype().is_complex() {
        return Err(Error::Type(
            "expected real numbers, got complex ones".into(),
        ));
    }
    load::<f64>(a, a.shape())
}

/// The elements of an `m` by `n` array, or of one that is a row or a column of that size.
pub fn matrix(a: &Array, m: usize, n: usize) -> Result<Mat<f64>> {
    let fits = match a.shape() {
        [r, c] => (*r, *c) == (m, n),
        [k] => (m == 1 && *k == n) || (n == 1 && *k == m),
        [] => m * n == 1,
        _ => false,
    };
    if !fits {
        return Err(value(format!(
            "The Jacobian has the wrong shape: expected ({m}, {n}), got {:?}.",
            a.shape()
        )));
    }
    Ok(owned(view(&elements(a)?, m, n)))
}

pub fn from_matrix(m: &Mat<f64>) -> Array {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    crate::field::push(&mut out, m.as_ref());
    Array::from_vec(out, &[m.nrows(), m.ncols()]).expect("two axes of these lengths")
}

pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

/// The Euclidean norm.
pub fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

/// The largest magnitude; NaN if there is one.
pub fn norm_inf(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m: f64, x| {
        if m.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            m.max(x.abs())
        }
    })
}

/// The norm of any order, the smallest magnitude for minus infinity.
pub fn norm_of(x: &[f64], order: f64) -> f64 {
    if order == f64::INFINITY {
        norm_inf(x)
    } else if order == f64::NEG_INFINITY {
        x.iter().fold(f64::INFINITY, |m, x| m.min(x.abs()))
    } else {
        x.iter()
            .map(|x| x.abs().powf(order))
            .sum::<f64>()
            .powf(1.0 / order)
    }
}

/// `x + a * y`
pub fn step(x: &[f64], a: f64, y: &[f64]) -> Vec<f64> {
    x.iter().zip(y).map(|(x, y)| x + a * y).collect()
}

/// `x * y`, element by element.
pub fn times(x: &[f64], y: &[f64]) -> Vec<f64> {
    x.iter().zip(y).map(|(x, y)| x * y).collect()
}

/// `m @ x`
pub fn apply(m: &Mat<f64>, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; m.nrows()];
    for (j, &x) in x.iter().enumerate() {
        for (o, &a) in out.iter_mut().zip(m.col_as_slice(j)) {
            *o += a * x;
        }
    }
    out
}

/// `m.T @ x`
pub fn apply_transpose(m: &Mat<f64>, x: &[f64]) -> Vec<f64> {
    (0..m.ncols()).map(|j| dot(m.col_as_slice(j), x)).collect()
}
