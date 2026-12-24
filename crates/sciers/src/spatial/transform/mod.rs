//! Rotations and rigid transforms in three dimensions: `scipy.spatial.transform` on [`numers::Array`].
//!
//! A [`Rotation`] or a [`RigidTransform`] is one transform or an array of them of any shape, held in
//! `float64`. Operations between two of them broadcast their shapes, as NumPy does.
//!
//! ```
//! use sciers::Array;
//! use sciers::spatial::transform::{RigidTransform, Rotation, Slerp};
//!
//! let angle = Array::from_vec(vec![90.0], &[1])?;
//! let turn = Rotation::from_euler("z", &angle, true)?;
//! let x = Array::from_vec(vec![1.0, 0.0, 0.0], &[3])?;
//! let y = turn.apply(&x, false)?.to_vec::<f64>().unwrap();
//! assert!((y[1] - 1.0).abs() < 1e-15);
//!
//! // Turn, then move.
//! let shift = RigidTransform::from_translation(&Array::from_vec(vec![0.0, 0.0, 1.0], &[3])?)?;
//! let moved = shift.compose(&RigidTransform::from_rotation(&turn))?;
//! assert!((moved.apply(&x, false)?.to_vec::<f64>().unwrap()[2] - 1.0).abs() < 1e-15);
//!
//! // Half way between no rotation and the turn.
//! let keys = Rotation::concatenate(&[Rotation::identity(&[]), turn])?;
//! let half = Slerp::new(&[0.0, 1.0], &keys)?.evaluate(&Array::from_vec(vec![0.5], &[])?)?;
//! assert!((half.magnitude()?.to_vec::<f64>().unwrap()[0] - 45f64.to_radians()).abs() < 1e-15);
//! # Ok::<(), sciers::Error>(())
//! ```
//!
//! The formulas are those of SciPy's Cython code. See `THIRD_PARTY.md`.

mod align;
mod euler;
mod rigid;
mod rotation;
mod spline;

pub use align::Alignment;
pub use rigid::RigidTransform;
pub use rotation::{Reduced, Rotation};
pub use spline::{RotationSpline, Slerp, angular_rates};

use numers::{Array, Error, Result};

use crate::field::load;

pub(crate) fn value(message: impl Into<String>) -> Error {
    Error::Value(message.into())
}

/// A shape as Python writes a tuple.
fn tuple(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => {
            let items: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", items.join(", "))
        }
    }
}

/// The leading shape of `a` and its trailing dimensions `tail`, each block of them as one row.
/// `expected` begins the error of another shape.
fn rows<const K: usize>(
    a: &Array,
    tail: &[usize],
    expected: &str,
) -> Result<(Vec<usize>, Vec<[f64; K]>)> {
    let shape = a.shape();
    let Some(lead) = shape.len().checked_sub(tail.len()) else {
        return Err(value(format!("{expected}, got {}", tuple(shape))));
    };
    if shape[lead..] != *tail {
        return Err(value(format!("{expected}, got {}", tuple(shape))));
    }
    let data = load::<f64>(a, shape)?;
    Ok((shape[..lead].to_vec(), data.as_chunks::<K>().0.to_vec()))
}

/// The array of the shape `shape` followed by `tail` with these rows.
fn stack<const K: usize>(rows: Vec<[f64; K]>, shape: &[usize], tail: &[usize]) -> Result<Array> {
    Array::from_vec(rows.into_flattened(), &[shape, tail].concat())
}

/// The shape that `a` and `b` broadcast to, and for each of its elements the indices of those of `a`
/// and of `b` that it comes from. `None` if they do not broadcast.
#[allow(clippy::type_complexity)]
fn broadcast(a: &[usize], b: &[usize]) -> Option<(Vec<usize>, Vec<(usize, usize)>)> {
    let ndim = a.len().max(b.len());
    let dim = |s: &[usize], i: usize| match (i + s.len()).checked_sub(ndim) {
        Some(j) => s[j],
        None => 1,
    };
    let mut shape = Vec::with_capacity(ndim);
    for i in 0..ndim {
        let (x, y) = (dim(a, i), dim(b, i));
        if x != y && x != 1 && y != 1 {
            return None;
        }
        shape.push(if x == 1 { y } else { x });
    }
    let pair = |mut k: usize| {
        let (mut ia, mut ib, mut sa, mut sb) = (0, 0, 1, 1);
        for i in (0..ndim).rev() {
            let (at, x, y) = (k % shape[i], dim(a, i), dim(b, i));
            k /= shape[i];
            if x != 1 {
                ia += at * sa;
            }
            if y != 1 {
                ib += at * sb;
            }
            sa *= x;
            sb *= y;
        }
        (ia, ib)
    };
    let pairs = (0..shape.iter().product()).map(pair).collect();
    Some((shape, pairs))
}

/// The shape that is left when the axes `axis` (all if `None`) are taken from `shape`, and for each of
/// its elements the indices of those that are averaged into it.
#[allow(clippy::type_complexity)]
fn groups(
    shape: &[usize],
    axis: Option<&[isize]>,
    what: &str,
) -> Result<(Vec<usize>, Vec<Vec<usize>>)> {
    let ndim = shape.len() as isize;
    // A single element counts as an array of one.
    let bound = ndim.max(1);
    let mut taken = vec![axis.is_none(); shape.len()];
    for &a in axis.unwrap_or(&[]) {
        if a < -bound || a >= bound {
            return Err(value(format!(
                "axis {a} is out of bounds for {what} with shape {}.",
                tuple(shape)
            )));
        }
        if let Some(t) = taken.get_mut(a.rem_euclid(bound) as usize) {
            *t = true;
        }
    }
    let kept: Vec<usize> = (0..shape.len())
        .filter(|&i| !taken[i])
        .map(|i| shape[i])
        .collect();
    let mut groups = vec![Vec::new(); kept.iter().product()];
    for k in 0..shape.iter().product() {
        let (mut rest, mut at, mut stride) = (k, 0, 1);
        for i in (0..shape.len()).rev() {
            let index = rest % shape[i];
            rest /= shape[i];
            if !taken[i] {
                at += index * stride;
                stride *= shape[i];
            }
        }
        groups[at].push(k);
    }
    Ok((kept, groups))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcasting_pairs() {
        let (shape, pairs) = broadcast(&[2, 1], &[3]).unwrap();
        assert_eq!(shape, [2, 3]);
        assert_eq!(pairs, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]);
        assert!(broadcast(&[2], &[3]).is_none());
        assert_eq!(broadcast(&[], &[0]).unwrap(), (vec![0], vec![]));
    }

    #[test]
    fn grouping_axes() {
        let (kept, g) = groups(&[2, 3], Some(&[-1]), "rotation").unwrap();
        assert_eq!(kept, [2]);
        assert_eq!(g, [vec![0, 1, 2], vec![3, 4, 5]]);
        assert!(groups(&[2], Some(&[1]), "rotation").is_err());
    }
}
