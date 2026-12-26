//! Matrices and vectors.
//!
//! What has a triangle, dense, banded or packed, goes through [`Triangle`]: one function computes with all three.

use std::array::from_fn;
use std::ops::Range;

use super::level1::{axpy, product};
use super::{Element, simd};
use crate::linalg::Trans;
use crate::par;

/// Where the elements of one triangle of a matrix are, column by column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Triangle {
    /// The order of the matrix.
    pub n: usize,
    /// Whether it is the lower triangle.
    pub lower: bool,
    /// How it is stored.
    pub storage: Storage,
}

/// How a [`Triangle`] is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// In a square matrix, whose other triangle is not looked at.
    Full,
    /// The diagonal and the `k` diagonals next to it, as the rows of a matrix of `rows` rows. The diagonal is the first
    /// row of a lower triangle, and row `k` of an upper one.
    Band {
        /// How many diagonals there are beside the main one.
        k: usize,
        /// The number of rows, at least `k + 1`.
        rows: usize,
    },
    /// The columns one after another, without gaps.
    Packed,
}

impl Triangle {
    /// The number of elements that hold it.
    pub fn len(&self) -> usize {
        match self.storage {
            Storage::Full => self.n * self.n,
            Storage::Band { rows, .. } => rows * self.n,
            Storage::Packed => self.n * (self.n + 1) / 2,
        }
    }

    /// Whether the matrix is of order 0.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Where the elements of column `j` beside the diagonal are, the row of the first of them, and where the element on
    /// the diagonal is.
    #[inline(always)]
    fn column(&self, j: usize) -> (Range<usize>, usize, usize) {
        let n = self.n;
        // The number of elements beside the diagonal, and where the column starts.
        let (len, start) = match (self.storage, self.lower) {
            (Storage::Full, false) => (j, j * n),
            (Storage::Full, true) => (n - 1 - j, j * n + j),
            (Storage::Band { k, rows }, false) => (j.min(k), j * rows + k - j.min(k)),
            (Storage::Band { k, rows }, true) => (k.min(n - 1 - j), j * rows),
            (Storage::Packed, false) => (j, j * (j + 1) / 2),
            (Storage::Packed, true) => (n - 1 - j, j * (2 * n + 1 - j) / 2),
        };
        match self.lower {
            true => (start + 1..start + 1 + len, j + 1, start),
            false => (start..start + len, j - len, start + len),
        }
    }

    fn check(&self, a: usize, vectors: &[usize]) {
        if let Storage::Band { k, rows } = self.storage {
            assert!(k < rows, "a band of {k} diagonals does not fit {rows} rows");
        }
        assert!(a >= self.len(), "the matrix is too short");
        assert!(
            vectors.iter().all(|&len| len == self.n),
            "a vector does not have the length of the matrix"
        );
    }
}

/// `y *= beta`, where a `beta` of 0 does not look at `y`.
pub(super) fn scale<T: Element>(beta: T, y: &mut [T]) {
    if beta == T::ZERO {
        y.fill(T::ZERO);
    } else if beta != T::ONE {
        super::scal(beta, y);
    }
}

/// `y = alpha * op(a) @ x + beta * y` for a matrix of `m` rows and `n` columns, stored column by column.
///
/// Here and below, `y` is not looked at if `beta` is 0, nor are `a` and `x` if `alpha` is 0.
///
/// ```
/// use sciers::linalg::{Trans, blas};
///
/// let a = [1.0, 2.0, 3.0, 4.0]; // [[1, 3], [2, 4]]
/// let mut y = [0.0; 2];
/// blas::gemv(Trans::No, [2, 2], 1.0, &a, &[1.0, 1.0], 0.0, &mut y);
/// assert_eq!(y, [4.0, 6.0]);
/// ```
pub fn gemv<T: Element>(
    op: Trans,
    [m, n]: [usize; 2],
    alpha: T,
    a: &[T],
    x: &[T],
    beta: T,
    y: &mut [T],
) {
    let (rows, cols) = if op == Trans::No { (m, n) } else { (n, m) };
    assert!(a.len() >= m * n, "the matrix is too short");
    assert!(
        x.len() == cols && y.len() == rows,
        "a vector does not have the length of the matrix"
    );
    if m == 0 || n == 0 {
        return;
    }
    scale(beta, y);
    if alpha == T::ZERO {
        return;
    }
    // Parts of `y` that threads can take, and that fit the cache with four columns of `a`.
    let part = (rows / 16).next_multiple_of(16).min(2048);
    let part = if m * n < par::WORK { 2048 } else { part };
    let parts = y.chunks_mut(part).collect();
    par::for_each(parts, m * n, |i, y| {
        let first = i * part;
        if op != Trans::No {
            let conj = op == Trans::Adjoint;
            return simd(
                #[inline(always)]
                || {
                    for (y, a) in y.iter_mut().zip(a[first * m..].chunks_exact(m)) {
                        *y += alpha * product(a, x, conj);
                    }
                },
            );
        }
        simd(
            #[inline(always)]
            || {
                let len = y.len();
                let column = |j: usize| &a[j * m + first..][..len];
                // Four columns at a time, since every pass reads and writes `y`.
                let (fours, rest) = x.as_chunks::<4>();
                for (j, x) in fours.iter().enumerate() {
                    combine(
                        x.map(|x| alpha * x),
                        [0, 1, 2, 3].map(|k| column(4 * j + k)),
                        y,
                    );
                }
                for (j, &x) in rest.iter().enumerate() {
                    add(alpha * x, column(4 * fours.len() + j), y);
                }
            },
        );
    });
}

/// `y += t * x`
#[inline(always)]
pub(super) fn add<T: Element>(t: T, x: &[T], y: &mut [T]) {
    combine([t], [x], y);
}

/// `y += t[0] * x[0] + t[1] * x[1] + ...`
#[inline(always)]
fn combine<T: Element, const K: usize>(t: [T; K], x: [&[T]; K], y: &mut [T]) {
    // Real and imaginary parts of a few elements apart, for which the compiler does use vectors.
    const LANES: usize = 16;
    let len = y.len();
    let (chunks, rest) = y.as_chunks_mut::<LANES>();
    let whole = len - rest.len();
    let x = x.map(|x| &x[..len]);
    let complex = T::DTYPE.is_complex();
    for (i, y) in chunks.iter_mut().enumerate() {
        let mut re: [T::Real; LANES] = from_fn(|l| y[l].re());
        let mut im: [T::Real; LANES] = from_fn(|l| y[l].im());
        for k in 0..K {
            let x: &[T; LANES] = x[k][i * LANES..][..LANES].try_into().expect("as long");
            let (a, b) = (t[k].re(), t[k].im());
            if complex {
                re = from_fn(|l| re[l] + (a * x[l].re() - b * x[l].im()));
                im = from_fn(|l| im[l] + (a * x[l].im() + b * x[l].re()));
            } else {
                re = from_fn(|l| re[l] + a * x[l].re());
            }
        }
        *y = from_fn(|l| T::new(re[l], im[l]));
    }
    for (i, y) in rest.iter_mut().enumerate() {
        for k in 0..K {
            *y += t[k] * x[k][whole + i];
        }
    }
}

/// [`gemv`] of a matrix with `kl` diagonals under the main one and `ku` over it, which are the rows of `a`, the
/// topmost first. `a` has `rows` rows, at least `kl + ku + 1`, and `n` columns.
#[allow(clippy::too_many_arguments)]
pub fn gbmv<T: Element>(
    op: Trans,
    [m, n]: [usize; 2],
    [kl, ku]: [usize; 2],
    alpha: T,
    (a, rows): (&[T], usize),
    x: &[T],
    beta: T,
    y: &mut [T],
) {
    let (r, c) = if op == Trans::No { (m, n) } else { (n, m) };
    assert!(
        rows > kl + ku && a.len() >= rows * n,
        "the matrix is too short"
    );
    assert!(
        x.len() == c && y.len() == r,
        "a vector does not have the length of the matrix"
    );
    if m == 0 || n == 0 {
        return;
    }
    scale(beta, y);
    if alpha == T::ZERO {
        return;
    }
    simd(
        #[inline(always)]
        || {
            for j in 0..n {
                let (first, end) = (j.saturating_sub(ku), (j + kl + 1).min(m));
                if first >= end {
                    break;
                }
                let a = &a[j * rows + ku + first - j..][..end - first];
                match op {
                    Trans::No => add(alpha * x[j], a, &mut y[first..end]),
                    _ => y[j] += alpha * product(a, &x[first..end], op == Trans::Adjoint),
                }
            }
        },
    );
}

/// `y = alpha * a @ x + beta * y` for a symmetric matrix, of which `a` holds one triangle: `symv`, `sbmv` and `spmv`.
pub fn symv<T: Element>(alpha: T, a: &[T], shape: Triangle, x: &[T], beta: T, y: &mut [T]) {
    symmetric(alpha, a, shape, x, beta, y, false);
}

/// [`symv`] for a hermitian matrix, the imaginary part of whose diagonal is not looked at: `hemv`, `hbmv` and `hpmv`.
pub fn hemv<T: Element>(alpha: T, a: &[T], shape: Triangle, x: &[T], beta: T, y: &mut [T]) {
    symmetric(alpha, a, shape, x, beta, y, true);
}

fn symmetric<T: Element>(
    alpha: T,
    a: &[T],
    shape: Triangle,
    x: &[T],
    beta: T,
    y: &mut [T],
    conj: bool,
) {
    shape.check(a.len(), &[x.len(), y.len()]);
    scale(beta, y);
    if alpha == T::ZERO {
        return;
    }
    // `y` gets something from every column, so threads need a `y` each.
    let n = shape.n;
    let columns = |range: Range<usize>, y: &mut [T]| {
        simd(
            #[inline(always)]
            || {
                for j in range {
                    let (column, first, diagonal) = shape.column(j);
                    let a_j = &a[column];
                    let rows = first..first + a_j.len();
                    let d = match conj {
                        true => T::new(a[diagonal].re(), T::Real::ZERO),
                        false => a[diagonal],
                    };
                    let t = alpha * x[j];
                    add(t, a_j, &mut y[rows.clone()]);
                    y[j] += t * d + alpha * product(a_j, &x[rows], conj);
                }
            },
        );
    };
    if a.len() < 2 * par::WORK {
        return columns(0..n, y);
    }
    let part = n.div_ceil(16);
    let mut sums = vec![T::ZERO; n * n.div_ceil(part)];
    par::for_each(sums.chunks_mut(n).collect(), a.len(), |i, y| {
        columns(i * part..((i + 1) * part).min(n), y);
    });
    sums.chunks(n).for_each(|sum| axpy(T::ONE, sum, y));
}

/// `x = op(a) @ x` for a triangular matrix, with ones on the diagonal if `unit`: `trmv`, `tbmv` and `tpmv`.
pub fn trmv<T: Element>(a: &[T], shape: Triangle, op: Trans, unit: bool, x: &mut [T]) {
    shape.check(a.len(), &[x.len()]);
    let conj = |x: T| if op == Trans::Adjoint { x.conj() } else { x };
    simd(
        #[inline(always)]
        || {
            // The order in which nothing is overwritten that is still needed.
            in_order(shape.n, shape.lower == (op == Trans::No), |j| {
                let (column, first, diagonal) = shape.column(j);
                let a_j = &a[column];
                let rows = first..first + a_j.len();
                let t = x[j];
                let d = if unit { t } else { conj(a[diagonal]) * t };
                if op != Trans::No {
                    x[j] = d + product(a_j, &x[rows], op == Trans::Adjoint);
                } else if t != T::ZERO {
                    add(t, a_j, &mut x[rows]);
                    x[j] = d;
                }
            });
        },
    );
}

/// `f` of `0..n`, from the end if `backwards`.
#[inline(always)]
fn in_order(n: usize, backwards: bool, mut f: impl FnMut(usize)) {
    for i in 0..n {
        f(if backwards { n - 1 - i } else { i });
    }
}

/// The solution of `op(a) @ x = b`, in place of `b`, for a triangular matrix as that of [`trmv`]: `trsv`, `tbsv` and
/// `tpsv`. Does not look for a matrix that is singular.
pub fn trsv<T: Element>(a: &[T], shape: Triangle, op: Trans, unit: bool, x: &mut [T]) {
    shape.check(a.len(), &[x.len()]);
    let conj = |x: T| if op == Trans::Adjoint { x.conj() } else { x };
    simd(
        #[inline(always)]
        || {
            in_order(shape.n, shape.lower != (op == Trans::No), |j| {
                let (column, first, diagonal) = shape.column(j);
                let a_j = &a[column];
                let rows = first..first + a_j.len();
                let divided = |t: T| if unit { t } else { t.over(conj(a[diagonal])) };
                if op != Trans::No {
                    x[j] = divided(x[j] - product(a_j, &x[rows], op == Trans::Adjoint));
                } else if x[j] != T::ZERO {
                    x[j] = divided(x[j]);
                    add(-x[j], a_j, &mut x[rows]);
                }
            });
        },
    );
}

/// `a += alpha * outer(x, y)`: `ger`, and `geru` of complex numbers.
pub fn ger<T: Element>(alpha: T, x: &[T], y: &[T], a: &mut [T]) {
    outer(alpha, x, y, a, false);
}

/// `a += alpha * outer(x, y.conj())`.
pub fn gerc<T: Element>(alpha: T, x: &[T], y: &[T], a: &mut [T]) {
    outer(alpha, x, y, a, true);
}

fn outer<T: Element>(alpha: T, x: &[T], y: &[T], a: &mut [T], conj: bool) {
    assert!(a.len() >= x.len() * y.len(), "the matrix is too short");
    if alpha == T::ZERO || x.is_empty() {
        return;
    }
    simd(
        #[inline(always)]
        || {
            for (a, &y) in a.chunks_exact_mut(x.len()).zip(y) {
                if y != T::ZERO {
                    add(alpha * if conj { y.conj() } else { y }, x, a);
                }
            }
        },
    );
}

/// `a += alpha * outer(x, x)` in one triangle: `syr` and `spr`.
pub fn syr<T: Element>(alpha: T, x: &[T], a: &mut [T], shape: Triangle) {
    shape.check(a.len(), &[x.len()]);
    if alpha == T::ZERO {
        return;
    }
    simd(
        #[inline(always)]
        || {
            for j in (0..shape.n).filter(|&j| x[j] != T::ZERO) {
                let (column, first, diagonal) = shape.column(j);
                let t = alpha * x[j];
                let len = column.len();
                add(t, &x[first..first + len], &mut a[column]);
                a[diagonal] += x[j] * t;
            }
        },
    );
}

/// `a += alpha * outer(x, x.conj())` in one triangle: `her` and `hpr`. The diagonal of the result is real.
pub fn her<T: Element>(alpha: T::Real, x: &[T], a: &mut [T], shape: Triangle) {
    shape.check(a.len(), &[x.len()]);
    if alpha == T::Real::ZERO {
        return;
    }
    simd(
        #[inline(always)]
        || {
            for j in 0..shape.n {
                let (column, first, diagonal) = shape.column(j);
                let mut d = a[diagonal].re();
                if x[j] != T::ZERO {
                    let t = T::new(alpha * x[j].re(), -(alpha * x[j].im()));
                    let len = column.len();
                    add(t, &x[first..first + len], &mut a[column]);
                    d += (x[j] * t).re();
                }
                a[diagonal] = T::new(d, T::Real::ZERO);
            }
        },
    );
}

/// `a += alpha * (outer(x, y) + outer(y, x))` in one triangle: `syr2` and `spr2`.
pub fn syr2<T: Element>(alpha: T, x: &[T], y: &[T], a: &mut [T], shape: Triangle) {
    rank_two(alpha, x, y, a, shape, false);
}

/// `a += alpha * outer(x, y.conj())` and its conjugate transpose, in one triangle: `her2` and `hpr2`. The diagonal of
/// the result is real.
pub fn her2<T: Element>(alpha: T, x: &[T], y: &[T], a: &mut [T], shape: Triangle) {
    rank_two(alpha, x, y, a, shape, true);
}

fn rank_two<T: Element>(alpha: T, x: &[T], y: &[T], a: &mut [T], shape: Triangle, conj: bool) {
    shape.check(a.len(), &[x.len(), y.len()]);
    if alpha == T::ZERO {
        return;
    }
    simd(
        #[inline(always)]
        || {
            for j in 0..shape.n {
                let (column, first, diagonal) = shape.column(j);
                let mut d = a[diagonal];
                if x[j] != T::ZERO || y[j] != T::ZERO {
                    let (s, t) = match conj {
                        true => (alpha * y[j].conj(), (alpha * x[j]).conj()),
                        false => (alpha * y[j], alpha * x[j]),
                    };
                    let rows = first..first + column.len();
                    let (x_j, y_j) = (&x[rows.clone()], &y[rows]);
                    for ((a, &x), &y) in a[column].iter_mut().zip(x_j).zip(y_j) {
                        *a += x * s + y * t;
                    }
                    d += x[j] * s + y[j] * t;
                }
                a[diagonal] = if conj {
                    T::new(d.re(), T::Real::ZERO)
                } else {
                    d
                };
            }
        },
    );
}
