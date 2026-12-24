//! Linear algebra of sparse matrices: `scipy.sparse.linalg`.

mod direct;
mod eigen;
mod iterative;

pub use direct::*;
pub use eigen::*;
pub use iterative::*;
