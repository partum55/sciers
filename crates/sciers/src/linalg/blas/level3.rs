//! Matrices and matrices, by faer.

use faer::linalg::matmul::{matmul_with_conj, triangular};
use faer::linalg::triangular_solve as solve;
use faer::{Accum, Conj, MatMut, MatRef, Par};

use super::Element;
use super::level2::{Storage, Triangle, scale, trsv};
use crate::field::Field;
use crate::linalg::Trans;
use crate::par;

/// A matrix whose elements are column after column.
#[derive(Clone, Copy, Debug)]
pub struct Matrix<'a, T> {
    data: &'a [T],
    rows: usize,
    cols: usize,
}

impl<'a, T> Matrix<'a, T> {
    /// # Panics
    /// If `data` does not have `rows * cols` elements.
    pub fn new(data: &'a [T], rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols, "not the size of the matrix");
        Matrix { data, rows, cols }
    }
}

/// Which matrix a triangle of a [`Matrix`] stands for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Triangular {
    /// Whether it is the lower triangle. The other one is not looked at.
    pub lower: bool,
    /// The matrix, its transpose or its adjoint.
    pub op: Trans,
    /// Whether there are ones on the diagonal, which is then not looked at either.
    pub unit: bool,
}

/// `m` of faer's matrix with `op`, and whether to take conjugates.
pub(in crate::linalg) fn with_op<F>(op: Trans, m: MatRef<'_, F>) -> (MatRef<'_, F>, Conj) {
    match op {
        Trans::No => (m, Conj::No),
        Trans::Transpose => (m.transpose(), Conj::No),
        Trans::Adjoint => (m.transpose(), Conj::Yes),
    }
}

/// `f` with threads if that many multiplications are worth them.
fn threads<R: Send>(work: [usize; 3], f: impl FnOnce(Par) -> R + Send) -> R {
    let order = work.iter().map(|&n| n as f64).product::<f64>().cbrt();
    par::with(order.round() as usize, f)
}

/// `c = alpha * op_a(a) @ op_b(b) + beta * c`.
///
/// ```
/// use sciers::linalg::Trans;
/// use sciers::linalg::blas::{Matrix, gemm};
///
/// let row = Matrix::new(&[1.0, 2.0], 1, 2);
/// let mut c = [0.0];
/// gemm(1.0, row, Trans::No, row, Trans::Transpose, 0.0, &mut c);
/// assert_eq!(c, [5.0]);
/// ```
///
/// # Panics
/// Here and below, if the sizes do not fit together.
pub fn gemm<T: Element>(
    alpha: T,
    a: Matrix<'_, T>,
    op_a: Trans,
    b: Matrix<'_, T>,
    op_b: Trans,
    beta: T,
    c: &mut [T],
) {
    let (fa, fb) = (T::faer(a.data), T::faer(b.data));
    let (fa, conj_a) = with_op(op_a, MatRef::from_column_major_slice(&fa, a.rows, a.cols));
    let (fb, conj_b) = with_op(op_b, MatRef::from_column_major_slice(&fb, b.rows, b.cols));
    let (m, n, k) = (fa.nrows(), fb.ncols(), fa.ncols());
    assert!(
        fb.nrows() == k && c.len() == m * n,
        "the matrices do not fit together"
    );
    // Not looked at if `beta` is 0, so not set to 0 first either.
    let replace = beta == T::ZERO && alpha != T::ZERO && k > 0;
    if !replace {
        scale(beta, c);
        if alpha == T::ZERO || k == 0 {
            return;
        }
    }
    let accum = if replace { Accum::Replace } else { Accum::Add };
    let alpha = <T::Faer as Field>::parts(alpha.re().into(), alpha.im().into());
    T::with_faer(c, |c| {
        let c = MatMut::from_column_major_slice_mut(c, m, n);
        threads([m, n, k], |par| {
            matmul_with_conj(c, accum, fa, conj_a, fb, conj_b, alpha, par);
        });
    });
}

/// `c = alpha * a @ b + beta * c`, or with `b @ a` if `right`, for a symmetric `a` of which only one triangle is looked
/// at.
pub fn symm<T: Element>(
    alpha: T,
    (a, lower): (Matrix<'_, T>, bool),
    right: bool,
    b: Matrix<'_, T>,
    beta: T,
    c: &mut [T],
) {
    symmetric(alpha, (a, lower), right, b, beta, c, false);
}

/// [`symm`] for a hermitian `a`, the imaginary part of whose diagonal is not looked at.
pub fn hemm<T: Element>(
    alpha: T,
    (a, lower): (Matrix<'_, T>, bool),
    right: bool,
    b: Matrix<'_, T>,
    beta: T,
    c: &mut [T],
) {
    symmetric(alpha, (a, lower), right, b, beta, c, true);
}

fn symmetric<T: Element>(
    alpha: T,
    (a, lower): (Matrix<'_, T>, bool),
    right: bool,
    b: Matrix<'_, T>,
    beta: T,
    c: &mut [T],
    conj: bool,
) {
    let n = a.rows;
    assert_eq!(n, a.cols, "a symmetric matrix is square");
    // The whole matrix costs less than products by triangles.
    let mut whole = a.data.to_vec();
    for j in 0..n {
        for i in 0..j {
            let (from, to) = if lower {
                (i * n + j, j * n + i)
            } else {
                (j * n + i, i * n + j)
            };
            whole[to] = if conj {
                whole[from].conj()
            } else {
                whole[from]
            };
        }
        if conj {
            whole[j * n + j] = T::new(whole[j * n + j].re(), T::Real::ZERO);
        }
    }
    let whole = Matrix::new(&whole, n, n);
    let (first, second) = if right { (b, whole) } else { (whole, b) };
    gemm(alpha, first, Trans::No, second, Trans::No, beta, c);
}

/// The rows of column `j` that belong to a triangle of order `n`.
fn rows(j: usize, n: usize, lower: bool) -> std::ops::Range<usize> {
    if lower { j..n } else { 0..j + 1 }
}

/// `c *= beta` in one triangle. The diagonal of a hermitian `c` becomes real.
fn scale_triangle<T: Element>(beta: T, c: &mut [T], n: usize, lower: bool, conj: bool) {
    for (j, c) in c.chunks_exact_mut(n.max(1)).enumerate() {
        scale(beta, &mut c[rows(j, n, lower)]);
        if conj {
            c[j] = T::new(c[j].re(), T::Real::ZERO);
        }
    }
}

/// `c = alpha * a @ a.T + beta * c` in one triangle, or with `a.T @ a` if `transposed`.
pub fn syrk<T: Element>(
    alpha: T,
    a: Matrix<'_, T>,
    transposed: bool,
    beta: T,
    c: &mut [T],
    lower: bool,
) {
    rank_k(alpha, a, None, transposed, beta, c, lower, false);
}

/// `c = alpha * a @ a.conj().T + beta * c` in one triangle, or with `a.conj().T @ a` if `transposed`. The diagonal of
/// the result is real.
pub fn herk<T: Element>(
    alpha: T::Real,
    a: Matrix<'_, T>,
    transposed: bool,
    beta: T::Real,
    c: &mut [T],
    lower: bool,
) {
    let real = |x| T::new(x, T::Real::ZERO);
    rank_k(real(alpha), a, None, transposed, real(beta), c, lower, true);
}

/// `c = alpha * (a @ b.T + b @ a.T) + beta * c` in one triangle, or with `a.T @ b + b.T @ a` if `transposed`.
pub fn syr2k<T: Element>(
    alpha: T,
    (a, b): (Matrix<'_, T>, Matrix<'_, T>),
    transposed: bool,
    beta: T,
    c: &mut [T],
    lower: bool,
) {
    rank_k(alpha, a, Some(b), transposed, beta, c, lower, false);
}

/// `c = h + h.conj().T + beta * c` in one triangle, where `h` is `alpha * a @ b.conj().T`, or `alpha * a.conj().T @ b`
/// if `transposed`. The diagonal of the result is real.
pub fn her2k<T: Element>(
    alpha: T,
    (a, b): (Matrix<'_, T>, Matrix<'_, T>),
    transposed: bool,
    beta: T::Real,
    c: &mut [T],
    lower: bool,
) {
    let beta = T::new(beta, T::Real::ZERO);
    rank_k(alpha, a, Some(b), transposed, beta, c, lower, true);
}

#[allow(clippy::too_many_arguments)]
fn rank_k<T: Element>(
    alpha: T,
    a: Matrix<'_, T>,
    b: Option<Matrix<'_, T>>,
    transposed: bool,
    beta: T,
    c: &mut [T],
    lower: bool,
    conj: bool,
) {
    let (n, k) = if transposed {
        (a.cols, a.rows)
    } else {
        (a.rows, a.cols)
    };
    assert!(
        c.len() == n * n && b.is_none_or(|b| (b.rows, b.cols) == (a.rows, a.cols)),
        "the matrices do not fit together"
    );
    let nothing = alpha == T::ZERO || k == 0;
    if n == 0 || (nothing && beta == T::ONE) {
        return;
    }
    scale_triangle(beta, c, n, lower, conj);
    if nothing {
        return;
    }
    let second = b.unwrap_or(a);
    let (fa, fb) = (T::faer(a.data), T::faer(second.data));
    let fa = MatRef::from_column_major_slice(&fa, a.rows, a.cols);
    let fb = MatRef::from_column_major_slice(&fb, a.rows, a.cols);
    let shape = if lower {
        triangular::BlockStructure::TriangularLower
    } else {
        triangular::BlockStructure::TriangularUpper
    };
    let whole = triangular::BlockStructure::Rectangular;
    let factor = |x: T| <T::Faer as Field>::parts(x.re().into(), x.im().into());
    // With AVX2 but not AVX-512, private-gemm-x86 0.1.22 also writes to the other triangle of complex numbers.
    let before = if T::DTYPE == numers::DType::C128 {
        c.to_vec()
    } else {
        Vec::new()
    };
    T::with_faer(c, |c| {
        let mut c = MatMut::from_column_major_slice_mut(c, n, n);
        threads([n, n, k], |par| {
            let mut add = |alpha: T, x: MatRef<'_, T::Faer>, y: MatRef<'_, T::Faer>| {
                let yes = if conj { Conj::Yes } else { Conj::No };
                let (x, conj_x, y, conj_y) = match transposed {
                    true => (x.transpose(), yes, y, Conj::No),
                    false => (x, Conj::No, y.transpose(), yes),
                };
                triangular::matmul_with_conj(
                    c.as_mut(),
                    shape,
                    Accum::Add,
                    x,
                    whole,
                    conj_x,
                    y,
                    whole,
                    conj_y,
                    factor(alpha),
                    par,
                );
            };
            add(alpha, fa, fb);
            if b.is_some() {
                add(if conj { alpha.conj() } else { alpha }, fb, fa);
            }
        });
    });
    for j in 0..before.len() / n {
        let other = if lower { 0..j } else { j + 1..n };
        c[j * n..][other.clone()].copy_from_slice(&before[j * n..][other]);
    }
    if conj {
        for j in 0..n {
            c[j * n + j] = T::new(c[j * n + j].re(), T::Real::ZERO);
        }
    }
}

/// `b = alpha * op(a) @ b`, or `alpha * b @ op(a)` if `right`, for a triangular `a`. `b` has `rows` rows. Of a larger
/// `a`, the first rows and columns are taken.
pub fn trmm<T: Element>(
    alpha: T,
    a: Matrix<'_, T>,
    part: Triangular,
    right: bool,
    b: &mut [T],
    rows: usize,
) {
    by_triangle(alpha, a, part, right, b, rows, |a, shape, conj, b, par| {
        let from = b.to_owned();
        let whole = triangular::BlockStructure::Rectangular;
        let one = <T::Faer as Field>::one();
        triangular::matmul_with_conj(
            b,
            whole,
            Accum::Replace,
            a,
            shape,
            conj,
            from.as_ref(),
            whole,
            Conj::No,
            one,
            par,
        );
    });
}

/// The `x` with `op(a) @ x = alpha * b`, or `x @ op(a) = alpha * b` if `right`, in place of `b`, for a triangular `a`
/// as that of [`trmm`]. Does not look for a matrix that is singular.
pub fn trsm<T: Element>(
    alpha: T,
    a: Matrix<'_, T>,
    part: Triangular,
    right: bool,
    b: &mut [T],
    rows: usize,
) {
    if !part.unit && !b.is_empty() {
        let n = if right { b.len() / rows } else { rows };
        // faer multiplies by the reciprocals of the diagonal, which must be numbers for that.
        let bad = |x: T| {
            let r = T::ONE.over(x);
            !(r.re() - r.re() == T::Real::ZERO && r.im() - r.im() == T::Real::ZERO)
        };
        if (0..n).any(|j| bad(a.data[j * a.rows + j])) {
            scale(alpha, b);
            return by_vectors(a, part, right, b, rows, n);
        }
    }
    by_triangle(alpha, a, part, right, b, rows, |a, shape, conj, b, par| {
        use triangular::BlockStructure as Shape;
        match shape {
            Shape::TriangularLower => {
                solve::solve_lower_triangular_in_place_with_conj(a, conj, b, par);
            }
            Shape::UnitTriangularLower => {
                solve::solve_unit_lower_triangular_in_place_with_conj(a, conj, b, par);
            }
            Shape::TriangularUpper => {
                solve::solve_upper_triangular_in_place_with_conj(a, conj, b, par);
            }
            _ => solve::solve_unit_upper_triangular_in_place_with_conj(a, conj, b, par),
        }
    });
}

/// [`trsm`] by divisions, one column or row after another.
fn by_vectors<T: Element>(
    a: Matrix<'_, T>,
    part: Triangular,
    right: bool,
    b: &mut [T],
    rows: usize,
    n: usize,
) {
    let a: Vec<T> = (0..n)
        .flat_map(|j| &a.data[j * a.rows..][..n])
        .copied()
        .collect();
    let shape = Triangle {
        n,
        lower: part.lower,
        storage: Storage::Full,
    };
    if !right {
        return b
            .chunks_exact_mut(rows)
            .for_each(|b| trsv(&a, shape, part.op, false, b));
    }
    // `x @ op(a) = b` is `op(a).T @ x.T = b.T`, and conjugate on both sides for the adjoint.
    let (op, conj) = match part.op {
        Trans::No => (Trans::Transpose, false),
        Trans::Transpose => (Trans::No, false),
        Trans::Adjoint => (Trans::No, true),
    };
    let sign = |x: T| if conj { x.conj() } else { x };
    for i in 0..rows {
        let mut x: Vec<T> = b[i..].iter().step_by(rows).map(|&x| sign(x)).collect();
        trsv(&a, shape, op, false, &mut x);
        (0..n).for_each(|j| b[j * rows + i] = sign(x[j]));
    }
}

/// `f` with `op(a)`, which part of it to look at, whether to take its conjugate, and `alpha * b`; both transposed if
/// `right`, so that the triangle is always on the left.
fn by_triangle<T: Element>(
    alpha: T,
    a: Matrix<'_, T>,
    part: Triangular,
    right: bool,
    b: &mut [T],
    rows: usize,
    f: impl FnOnce(MatRef<'_, T::Faer>, triangular::BlockStructure, Conj, MatMut<'_, T::Faer>, Par)
    + Send,
) {
    use triangular::BlockStructure as Shape;
    if b.is_empty() {
        return;
    }
    let cols = b.len() / rows;
    let n = if right { cols } else { rows };
    assert!(
        b.len() == rows * cols && a.rows >= n && a.cols >= n,
        "the matrices do not fit together"
    );
    scale(alpha, b);
    if alpha == T::ZERO {
        return;
    }
    let fa = T::faer(a.data);
    let fa = MatRef::from_column_major_slice(&fa, a.rows, a.cols).submatrix(0, 0, n, n);
    let (fa, conj) = with_op(part.op, fa);
    let mut shape = match (part.lower, part.unit) {
        (true, false) => Shape::TriangularLower,
        (true, true) => Shape::UnitTriangularLower,
        (false, false) => Shape::TriangularUpper,
        (false, true) => Shape::UnitTriangularUpper,
    };
    // `x @ op(a)` is the transpose of `op(a).T @ x.T`.
    let fa = if right { fa.transpose() } else { fa };
    if right != (part.op != Trans::No) {
        shape = shape.transpose();
    }
    T::with_faer(b, |b| {
        let b = MatMut::from_column_major_slice_mut(b, rows, cols);
        let b = if right { b.transpose_mut() } else { b };
        threads([n, rows, cols], |par| f(fa, shape, conj, b, par));
    });
}
