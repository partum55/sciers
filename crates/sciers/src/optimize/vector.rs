//! Vectors of `f64`, and the way to and from arrays.

use faer::Mat;
use numers::{Array, DType, Error, Result};

use crate::field::{load, owned, view};
use crate::sparse::linalg::LinearOperator;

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

/// The sum of products in eight sums, which a processor adds at once.
#[inline(always)]
pub fn fast_dot(x: &[f64], y: &[f64]) -> f64 {
    let ((a, x), (b, y)) = (x.as_chunks::<8>(), y.as_chunks::<8>());
    let rest = dot(x, y);
    let mut sums = [0.0; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f64>() + rest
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

/// A matrix as least squares use it: by what it does to vectors, which can fail.
pub trait Product {
    /// Rows and columns.
    fn size(&self) -> (usize, usize);
    /// `a @ x`
    fn times(&self, x: &[f64]) -> Result<Vec<f64>>;
    /// `a.T @ y`
    fn transposed_times(&self, y: &[f64]) -> Result<Vec<f64>>;
}

impl Product for Mat<f64> {
    fn size(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    fn times(&self, x: &[f64]) -> Result<Vec<f64>> {
        Ok(apply(self, x))
    }

    fn transposed_times(&self, y: &[f64]) -> Result<Vec<f64>> {
        Ok(apply_transpose(self, y))
    }
}

/// `a @ x`, or `a.H @ x`, of an operator.
pub fn operate(a: &dyn LinearOperator, x: &[f64], adjoint: bool) -> Result<Vec<f64>> {
    let x = array(x);
    let y = elements(&match adjoint {
        false => a.matmul(&x)?,
        true => a.adjoint_matmul(&x)?,
    })?;
    let (m, n) = a.shape();
    let size = if adjoint { n } else { m };
    match y.len() == size {
        true => Ok(y),
        false => Err(value(format!(
            "dimension mismatch: the operator gave {} values instead of {size}",
            y.len()
        ))),
    }
}

/// `j @ diag(d)`, with `diag(diag)` below it if there is one: what LSMR solves with.
pub struct Scaled<'a> {
    pub j: &'a dyn Product,
    pub d: &'a [f64],
    pub diag: Option<&'a [f64]>,
}

impl Product for Scaled<'_> {
    fn size(&self) -> (usize, usize) {
        let (m, n) = self.j.size();
        (m + self.diag.map_or(0, <[f64]>::len), n)
    }

    fn times(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut y = self.j.times(&times(x, self.d))?;
        if let Some(diag) = self.diag {
            y.extend(times(diag, x));
        }
        Ok(y)
    }

    fn transposed_times(&self, y: &[f64]) -> Result<Vec<f64>> {
        let (top, bottom) = y.split_at(self.j.size().0);
        let mut x = times(self.d, &self.j.transposed_times(top)?);
        if let Some(diag) = self.diag {
            x = x
                .iter()
                .zip(diag)
                .zip(bottom)
                .map(|((x, d), y)| x + d * y)
                .collect();
        }
        Ok(x)
    }
}

impl LinearOperator for Scaled<'_> {
    fn shape(&self) -> (usize, usize) {
        self.size()
    }

    fn dtype(&self) -> DType {
        DType::F64
    }

    fn matmul(&self, x: &Array) -> Result<Array> {
        Ok(array(&self.times(&elements(x)?)?))
    }

    fn adjoint_matmul(&self, y: &Array) -> Result<Array> {
        Ok(array(&self.transposed_times(&elements(y)?)?))
    }
}
