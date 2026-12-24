//! Clustering: `scipy.cluster` on [`numers::Array`].
//!
//! ```
//! use sciers::Array;
//! use sciers::cluster::hierarchy::{Criterion, Method, fcluster, linkage};
//! use sciers::cluster::vq;
//! use sciers::spatial::distance::{Metric, pdist};
//!
//! let points = Array::from_vec(vec![0.0, 1.0, 10.0, 11.0, 12.0], &[5, 1])?;
//!
//! // The tree of single linkage, cut into two clusters.
//! let z = linkage(&pdist(&points, Metric::Euclidean, None)?, Method::Single)?;
//! let t = fcluster(&z, 2.0, Criterion::Maxclust)?;
//! assert_eq!(t.to_vec::<i32>(), Some(vec![1, 1, 2, 2, 2]));
//!
//! // k-means from two of the points.
//! let guess = Array::from_vec(vec![0.0, 10.0], &[2, 1])?;
//! let (centroids, _) = vq::kmeans(&points, &guess, 1e-5)?;
//! assert_eq!(centroids.to_vec::<f64>(), Some(vec![0.5, 11.0]));
//! # Ok::<(), sciers::Error>(())
//! ```
//!
//! Both modules follow SciPy's Cython. See `THIRD_PARTY.md`.

pub mod hierarchy;
mod leaf_order;
mod linkage;
pub mod vq;

use std::borrow::Cow;

use numers::{Array, Error, Result};

use crate::field::load;

/// The elements of a real array in row-major order.
fn reals(x: &Array) -> Result<Vec<f64>> {
    if x.dtype().is_complex() {
        return Err(Error::Type(format!("Unsupported dtype {}", x.dtype())));
    }
    load::<f64>(x, x.shape())
}

/// The position of the pair `i != j` in a condensed distance matrix of `n` points.
fn condensed(n: usize, i: usize, j: usize) -> usize {
    let (i, j) = if i < j { (i, j) } else { (j, i) };
    n * i - i * (i + 1) / 2 + (j - i - 1)
}

/// The elements of a condensed distance matrix, which must be finite, and its number of points.
fn distances(y: &Array) -> Result<(Cow<'_, [f64]>, usize)> {
    if y.ndim() != 1 {
        return Err(Error::Value(
            "the condensed distance matrix must be one-dimensional".into(),
        ));
    }
    // These can be large, so they are only copied if they have to be.
    let d = match y.as_slice::<f64>() {
        Some(d) => Cow::Borrowed(d),
        None => Cow::Owned(reals(y)?),
    };
    if !d.iter().all(|d| d.is_finite()) {
        return Err(Error::Value(
            "The condensed distance matrix must contain only finite values.".into(),
        ));
    }
    let n = crate::spatial::distance::num_obs_y(d.len())?;
    Ok((d, n))
}
