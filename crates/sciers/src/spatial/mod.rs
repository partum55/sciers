//! Distances, trees and interpolation on spheres: `scipy.spatial` on [`numers::Array`].
//!
//! ```
//! use sciers::Array;
//! use sciers::spatial::distance::{Metric, pdist, squareform};
//! use sciers::spatial::{KdTree, KdTreeOptions, Search};
//!
//! let points = Array::from_vec(vec![0.0, 0.0, 3.0, 4.0, 0.0, 1.0], &[3, 2])?;
//!
//! // The distances of the pairs (0, 1), (0, 2) and (1, 2), and the same as a matrix.
//! let y = pdist(&points, Metric::Euclidean, None)?;
//! assert_eq!(y.to_vec::<f64>().unwrap()[..2], [5.0, 1.0]);
//! assert_eq!(squareform(&y)?.shape(), &[3, 3]);
//!
//! // The nearest point to (2, 4).
//! let tree = KdTree::new(&points, &KdTreeOptions::default())?;
//! let x = Array::from_vec(vec![2.0, 4.0], &[2])?;
//! let (d, i) = tree.query(&x, &[1], f64::INFINITY, Search::default())?;
//! assert_eq!(d.to_vec::<f64>(), Some(vec![1.0]));
//! assert_eq!(i.to_vec::<i64>(), Some(vec![1]));
//! # Ok::<(), sciers::Error>(())
//! ```
//!
//! Rotations and rigid transforms are in [`transform`].
//!
//! [`distance`] and [`KdTree`] follow SciPy's C and C++. See `THIRD_PARTY.md`.

pub mod distance;
mod geometry;
mod kdtree;
mod pairs;
pub mod transform;

pub use geometry::{geometric_slerp, procrustes};
pub use kdtree::{KdTree, KdTreeOptions, Node, Search};

use faer::Par;
use rayon::prelude::*;

use crate::par;

/// The number of elementary operations from which they pay for waking the threads.
const WORK: usize = 1 << 17;

/// `f` on every item with its index, on the pool if there is enough `work`.
fn for_each<T: Send>(items: Vec<T>, work: usize, f: impl Fn(usize, T) + Sync + Send) {
    // `par::with` asks for the order of a matrix; any large one stands for "enough".
    let order = if work >= WORK { usize::MAX } else { 0 };
    par::with(order, |par| match par {
        Par::Seq => items.into_iter().enumerate().for_each(|(i, x)| f(i, x)),
        _ => items.into_par_iter().enumerate().for_each(|(i, x)| f(i, x)),
    })
}
