//! Sparse matrices: `scipy.sparse`.
//!
//! [`Compressed`] is CSR, and with it CSC (the same arrays for the transpose) and BSR; [`Diagonals`] is DIA; and the
//! `coo_` functions take coordinate arrays. Values are booleans, integers, `float32`, `float64` or complex numbers,
//! and indices `int32` or `int64`.
//!
//! ```
//! use sciers::{Array, sparse::Compressed};
//!
//! // [[1, 0], [2, 3]]
//! let indptr = Array::from_vec(vec![0_i32, 1, 3], &[3])?;
//! let indices = Array::from_vec(vec![0_i32, 0, 1], &[3])?;
//! let data = Array::from_vec(vec![1.0_f64, 2.0, 3.0], &[3])?;
//! let a = Compressed::new(2, 2, &indptr, &indices, &data)?;
//! let x = Array::from_vec(vec![1.0_f64, 1.0], &[2])?;
//! assert_eq!(a.matmul_dense(&x)?.to_vec::<f64>(), Some(vec![1.0, 5.0]));
//! # Ok::<(), sciers::Error>(())
//! ```

mod compressed;
mod coo;
mod value;

pub use compressed::{BinOp, Compressed, expand_pointers};
pub use coo::{Diagonals, coo_matmul_dense, coo_to_compressed, coo_to_dense};

pub mod csgraph;
pub mod linalg;
