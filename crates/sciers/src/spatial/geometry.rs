//! `scipy.spatial.procrustes` and `geometric_slerp`.

use numers::{Array, Error, Result};

use super::distance::Rows;
use crate::linalg::{self, QrOptions};

/// The rows of `x` with their mean at the origin, scaled so that the squares of all elements sum
/// to 1.
fn standardize(x: &Array) -> Result<Array> {
    let Rows {
        mut data,
        rows,
        cols,
    } = Rows::new(x)?;
    for j in 0..cols {
        let mean = (0..rows).fold(0.0, |s, i| s + data[i * cols + j]) / rows as f64;
        (0..rows).for_each(|i| data[i * cols + j] -= mean);
    }
    let norm = data.iter().fold(0.0, |s, v| s + v * v).sqrt();
    if norm == 0.0 {
        return Err(Error::Value(
            "Input matrices must contain >1 unique points".into(),
        ));
    }
    data.iter_mut().for_each(|v| *v /= norm);
    Array::from_vec(data, &[rows, cols])
}

/// `scipy.spatial.procrustes`: `data1` standardized, `data2` standardized and then rotated,
/// reflected and scaled to fit it as closely as possible, and the sum of the squares of their
/// differences. Both are matrices of points, one in each row, of the same shape.
pub fn procrustes(data1: &Array, data2: &Array) -> Result<(Array, Array, f64)> {
    if data1.ndim() != 2 || data2.ndim() != 2 {
        return Err(Error::Value(
            "Input matrices must be two-dimensional".into(),
        ));
    }
    if data1.shape() != data2.shape() {
        return Err(Error::Value("Input matrices must be of same shape".into()));
    }
    if data1.is_empty() {
        return Err(Error::Value(
            "Input matrices must be >0 rows and >0 cols".into(),
        ));
    }
    let (a, b) = (standardize(data1)?, standardize(data2)?);
    // The orthogonal matrix nearest to a^T b, as `orthogonal_procrustes` finds it.
    let (u, w, vt) = linalg::svd(&numers::linalg::matmul(&a.t(), &b)?, false)?;
    let r = numers::linalg::matmul(&u, &vt)?;
    let scale: f64 = Rows::new(&w.reshape(&[1, w.len()]).ok_or(Error::Overflow)?)?
        .data
        .iter()
        .sum();
    let mut b = Rows::new(&numers::linalg::matmul(&b, &r.t())?)?;
    b.data.iter_mut().for_each(|v| *v *= scale);
    let disparity = Rows::new(&a)?
        .data
        .iter()
        .zip(&b.data)
        .fold(0.0, |s, (x, y)| s + (x - y) * (x - y));
    Ok((a, Array::from_vec(b.data, &[b.rows, b.cols])?, disparity))
}

/// `scipy.spatial.geometric_slerp` without its checks: the points at the parameters `t` of the
/// great circle from `start` (0) to `end` (1), which are unit vectors of the same length. The
/// result has a row per parameter.
pub fn geometric_slerp(start: &Array, end: &Array, t: &[f64]) -> Result<Array> {
    if start.ndim() != 1 || end.ndim() != 1 || start.len() != end.len() || start.len() < 2 {
        return Err(Error::Value(
            "start and end must be vectors of the same length, 2 or more".into(),
        ));
    }
    let n = start.len();
    let basis = numers::shape::concatenate(
        &[
            &start.reshape(&[n, 1]).ok_or(Error::Overflow)?,
            &end.reshape(&[n, 1]).ok_or(Error::Overflow)?,
        ],
        Some(1),
    )?;
    let qr = linalg::qr_with(
        &basis,
        QrOptions {
            economic: true,
            ..Default::default()
        },
    )?;
    let q = Rows::new(&qr.q.expect("asked for q"))?;
    let r = Rows::new(&qr.r)?;
    let basis = Rows::new(&basis)?;
    // The signs that make the diagonal of r positive.
    let sign = |k: usize| if r.row(k)[k] >= 0.0 { 1.0 } else { -1.0 };
    let cos = (0..n).fold(0.0, |s, i| s + basis.row(i)[0] * basis.row(i)[1]);
    let sin = (r.row(0)[0] * r.row(1)[1]).abs();
    let omega = sin.atan2(cos);
    let mut out = Vec::with_capacity(t.len() * n);
    for &t in t {
        let (s, c) = (t * omega).sin_cos();
        out.extend((0..n).map(|i| q.row(i)[0] * sign(0) * c + q.row(i)[1] * sign(1) * s));
    }
    Array::from_vec(out, &[t.len(), n])
}
