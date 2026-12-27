//! SciPy for Rust, built on top of [`numers::Array`].
//!
//! `sciers` implements scientific computing routines directly on top of
//! [`numers::Array`] (rather than `ndarray`), powered by `faer` and `rayon`.
//!
//! ```
//! use sciers::{Array, linalg};
//!
//! let a = Array::from_vec(vec![3.0_f64, 1.0, 1.0, 2.0], &[2, 2])?;
//! let b = Array::from_vec(vec![9.0_f64, 8.0], &[2])?;
//! let x = linalg::solve(&a, &b)?;
//! assert_eq!(x.shape(), &[2]);
//! # Ok::<(), sciers::Error>(())
//! ```
#![forbid(unsafe_code)]

pub mod cluster;
pub mod constants;
pub mod differentiate;
pub mod elementwise;
pub mod fft;
pub mod fftpack;
mod field;
pub mod integrate;
pub mod interpolate;
pub mod io;
pub mod linalg;
pub mod ndimage;
pub mod optimize;
mod par;
pub mod signal;
pub mod sparse;
pub mod spatial;
pub mod special;
pub mod stats;

pub use numers::{Array, DType, Error, Result, Scalar};

/// Keeps the small factorizations inside the algorithms on their own thread, by faer's process-wide setting. For a
/// program that does not use faer itself, such as the Python module: faer would hand them to a pool of its own, which
/// costs more than they do and hangs in a child after `fork`.
pub fn sequential_faer() {
    faer::set_global_parallelism(faer::Par::Seq);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numers_array_smoke() {
        let a = Array::from_vec(vec![1.0_f64, 2.0, 3.0], &[3]).unwrap();
        assert_eq!(a.shape(), &[3]);
        assert_eq!(a.to_vec::<f64>(), Some(vec![1.0, 2.0, 3.0]));
    }
}
