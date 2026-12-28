//! Special matrices, structured solvers and eigenproblems, more factorizations and their
//! updates.
//!
//! These take one matrix or vector at a time, not stacks, unless they say otherwise.

mod decomp;
mod solve;
mod special;
mod update;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};
use numers::{Array, Error, Result};

use crate::field::{Field, lend};

pub use decomp::{
    Cossin, Ldl, cossin, diagsvd, eig_banded, eigh_tridiagonal, ldl, matrix_balance,
    orthogonal_procrustes, polar, qr_multiply, rq, subspace_angles,
};
pub(super) use decomp::{Tridiagonal, balance, tridiagonal_values};
pub use solve::{
    cho_solve_banded, cholesky_banded, matmul_toeplitz, solve_circulant, solve_toeplitz,
    solveh_banded,
};
pub use special::{
    ConvolutionMode, DftScale, PascalKind, bandwidth, block_diag, circulant, companion,
    convolution_matrix, count_sketch, dft, fiedler, fiedler_companion, hadamard, hankel, helmert,
    hilbert, invhilbert, invpascal, ishermitian, issymmetric, khatri_rao, leslie, pascal, toeplitz,
};
pub use update::{qr_delete_cols, qr_delete_rows, qr_insert_cols, qr_insert_rows, qr_update};

fn invalid(message: &str) -> Error {
    Error::Value(message.into())
}

/// The length of a vector.
fn length(a: &Array) -> Result<usize> {
    match a.shape() {
        [n] => Ok(*n),
        _ => Err(invalid("expected a 1-D array")),
    }
}

/// The rows and columns of a matrix.
fn dims(a: &Array) -> Result<(usize, usize)> {
    match a.shape() {
        [m, n] => Ok((*m, *n)),
        _ => Err(invalid("expected a 2-D array")),
    }
}

/// The matrix `a` in the element type `T`.
fn matrix<T: Field>(a: &Array) -> Result<Mat<T>> {
    let (m, n) = dims(a)?;
    let data = lend::<T>(a, a.shape())?;
    Ok(Mat::from_fn(m, n, |i, j| data[i * n + j]))
}

fn product<T: Field>(a: MatRef<'_, T>, b: MatRef<'_, T>, par: Par) -> Mat<T> {
    let mut c = Mat::zeros(a.nrows(), b.ncols());
    matmul(c.as_mut(), Accum::Replace, a, b, T::one(), par);
    c
}

fn adjoint<T: Field>(a: MatRef<'_, T>) -> Mat<T> {
    Mat::from_fn(a.ncols(), a.nrows(), |i, j| a[(j, i)].conj())
}
