//! SciPy for Rust, built on top of [`numers::Array`].
//!
//! `sciers` implements scientific computing routines directly on top of
//! [`numers::Array`] (rather than `ndarray`), powered by `faer` and `rayon`.

pub use numers::{Array, DType, Error, Result, Scalar};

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
