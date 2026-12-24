//! Linear algebra of sparse matrices: `scipy.sparse.linalg`.

mod direct;
mod eigen;
mod iterative;

pub use direct::*;
#[allow(unused_imports)] // until the lane adds items
pub use eigen::*;
#[allow(unused_imports)] // until the lane adds items
pub use iterative::*;
