//! Distances, trees, convex hulls, triangulations and interpolation on spheres: `scipy.spatial` on [`numers::Array`].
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
//! [`distance`] and [`KdTree`] follow SciPy's C and C++. See `THIRD_PARTY.md`. [`ConvexHull`], [`Delaunay`], [`Voronoi`] and
//! [`HalfspaceIntersection`] are written from the paper on quickhull, with exact signs, and are no port of Qhull.

mod delaunay;
pub mod distance;
mod exact;
mod geometry;
mod hull;
mod kdtree;
mod pairs;
mod polytope;
mod spherical;
pub mod transform;

pub use delaunay::{Delaunay, Voronoi};
pub use geometry::{geometric_slerp, procrustes};
pub use hull::{ConvexHull, HalfspaceIntersection, HullOptions};
pub use kdtree::{KdTree, KdTreeOptions, Node, Search};
pub use spherical::SphericalVoronoi;

use crate::par::for_each;
