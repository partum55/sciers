//! A matrix that owns its elements, and what the factorizations are made of: products, triangular solves, reflectors
//! and rotations.

use std::ops::{Index, IndexMut, Range};

use faer::linalg::matmul::triangular::{BlockStructure, matmul_with_conj};
use faer::{Accum, MatMut, MatRef, Par};
use rayon::prelude::*;

use crate::field::Field;
use crate::linalg::Trans;
use crate::linalg::blas::{self, Element, Matrix, Storage, Triangle, Triangular, with_op};
use crate::par;

/// `f` with whether to use threads, for work on that many numbers.
pub(super) fn threaded<R: Send>(numbers: usize, f: impl FnOnce(bool) -> R + Send) -> R {
    let order = if numbers >= 1 << 16 { usize::MAX } else { 0 };
    par::with(order, |par| f(par != Par::Seq))
}

/// Columns for a thread to take at once.
const COLUMNS: usize = 16;

/// Numbers with their real quantities in double precision, whatever the precision of the elements is.
pub(super) trait Num: Element {
    /// Half the distance from 1 to the next number, LAPACK's `eps`.
    fn eps() -> f64 {
        if Self::single() {
            f64::from(f32::EPSILON) / 2.0
        } else {
            f64::EPSILON / 2.0
        }
    }
    /// The smallest normal number, LAPACK's `safmin`.
    fn tiny() -> f64 {
        if Self::single() {
            f64::from(f32::MIN_POSITIVE)
        } else {
            f64::MIN_POSITIVE
        }
    }
    fn single() -> bool {
        size_of::<Self::Real>() == 4
    }
    fn complex() -> bool {
        Self::DTYPE.is_complex()
    }
    /// A real number.
    #[inline(always)]
    fn of(x: f64) -> Self {
        Self::round(x, 0.0)
    }
    /// The real part.
    #[inline(always)]
    fn r(self) -> f64 {
        self.re().into()
    }
    /// The imaginary part.
    #[inline(always)]
    fn i(self) -> f64 {
        self.im().into()
    }
    /// The magnitude.
    #[inline(always)]
    fn size(self) -> f64 {
        if Self::complex() {
            self.r().hypot(self.i())
        } else {
            self.r().abs()
        }
    }
    /// The sum of the magnitudes of both parts, by which LAPACK chooses pivots.
    #[inline(always)]
    fn size1(self) -> f64 {
        self.r().abs() + self.i().abs()
    }
    #[inline(always)]
    fn times(self, x: f64) -> Self {
        Self::round(self.r() * x, self.i() * x)
    }
    fn finite(self) -> bool {
        self.r().is_finite() && self.i().is_finite()
    }
    /// The conjugate if `conj`.
    #[inline(always)]
    fn conj_if(self, conj: bool) -> Self {
        if conj { self.conj() } else { self }
    }
}
impl<T: Element> Num for T {}

/// `op` as the transpose of a matrix whose elements are `op(a)`.
pub(super) fn transposed(op: Trans) -> Trans {
    match op {
        Trans::No => Trans::Adjoint,
        _ => Trans::No,
    }
}

/// A matrix, column by column.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Mat<T> {
    pub data: Vec<T>,
    pub m: usize,
    pub n: usize,
}

impl<T> Index<(usize, usize)> for Mat<T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, (i, j): (usize, usize)) -> &T {
        debug_assert!(i < self.m && j < self.n);
        &self.data[j * self.m + i]
    }
}

impl<T> IndexMut<(usize, usize)> for Mat<T> {
    #[inline(always)]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut T {
        debug_assert!(i < self.m && j < self.n);
        &mut self.data[j * self.m + i]
    }
}

impl<T: Element> Mat<T> {
    pub fn new(m: usize, n: usize) -> Self {
        Mat {
            data: vec![T::ZERO; m * n],
            m,
            n,
        }
    }

    pub fn from_fn(m: usize, n: usize, mut f: impl FnMut(usize, usize) -> T) -> Self {
        let mut data = Vec::with_capacity(m * n);
        for j in 0..n {
            data.extend((0..m).map(|i| f(i, j)));
        }
        Mat { data, m, n }
    }

    pub fn eye(m: usize, n: usize) -> Self {
        Self::from_fn(m, n, |i, j| if i == j { T::ONE } else { T::ZERO })
    }

    pub fn column(data: Vec<T>) -> Self {
        Mat {
            m: data.len(),
            n: 1,
            data,
        }
    }

    pub fn view(&self) -> Matrix<'_, T> {
        Matrix::new(&self.data, self.m, self.n)
    }

    #[inline(always)]
    pub fn col(&self, j: usize) -> &[T] {
        &self.data[j * self.m..][..self.m]
    }

    #[inline(always)]
    pub fn col_mut(&mut self, j: usize) -> &mut [T] {
        &mut self.data[j * self.m..][..self.m]
    }

    /// Two different columns, one to read and one to write.
    #[inline(always)]
    pub fn two(&mut self, from: usize, to: usize) -> (&[T], &mut [T]) {
        let m = self.m;
        if from < to {
            let (a, b) = self.data.split_at_mut(to * m);
            (&a[from * m..][..m], &mut b[..m])
        } else {
            let (a, b) = self.data.split_at_mut(from * m);
            (&b[..m], &mut a[to * m..][..m])
        }
    }

    /// `rows` of column `to` `+= alpha *` those of column `from`.
    #[inline(always)]
    pub fn axpy(&mut self, alpha: T, from: usize, to: usize, rows: Range<usize>) {
        let (x, y) = self.two(from, to);
        blas::axpy(alpha, &x[rows.clone()], &mut y[rows]);
    }

    pub fn swap_rows(&mut self, i: usize, k: usize, cols: Range<usize>) {
        if i != k {
            for j in cols {
                self.data.swap(j * self.m + i, j * self.m + k);
            }
        }
    }

    pub fn swap_cols(&mut self, j: usize, k: usize) {
        if j != k {
            let m = self.m;
            let (a, b) = self.data.split_at_mut(j.max(k) * m);
            a[j.min(k) * m..][..m].swap_with_slice(&mut b[..m]);
        }
    }

    pub fn sub(&self, rows: Range<usize>, cols: Range<usize>) -> Self {
        let mut data = Vec::with_capacity(rows.len() * cols.len());
        for j in cols.clone() {
            data.extend_from_slice(&self.col(j)[rows.clone()]);
        }
        Mat {
            data,
            m: rows.len(),
            n: cols.len(),
        }
    }

    /// Writes `a` into the matrix, its first element at `(i, j)`.
    pub fn put(&mut self, i: usize, j: usize, a: &Self) {
        for k in 0..a.n {
            self.col_mut(j + k)[i..i + a.m].copy_from_slice(a.col(k));
        }
    }

    pub fn map(&self, f: impl Fn(T) -> T) -> Self {
        Mat {
            data: self.data.iter().map(|&x| f(x)).collect(),
            ..*self
        }
    }

    /// The transpose, of whose elements `f` is taken.
    fn turned(&self, f: impl Fn(T) -> T) -> Self {
        // In tiles that stay in the cache.
        const TILE: usize = 16;
        let (m, n) = (self.m, self.n);
        let mut out = Mat::new(n, m);
        for j0 in (0..n).step_by(TILE) {
            for i0 in (0..m).step_by(TILE) {
                for j in j0..(j0 + TILE).min(n) {
                    let from = &self.col(j)[i0..(i0 + TILE).min(m)];
                    for (i, &x) in from.iter().enumerate() {
                        out.data[(i0 + i) * n + j] = f(x);
                    }
                }
            }
        }
        out
    }

    pub fn t(&self) -> Self {
        self.turned(|x| x)
    }

    /// The adjoint.
    pub fn h(&self) -> Self {
        self.turned(T::conj)
    }

    /// The adjoint of the matrix with its rows and its columns in reverse.
    pub fn flip(&self) -> Self {
        Self::from_fn(self.n, self.m, |i, j| {
            self[(self.m - 1 - j, self.n - 1 - i)].conj()
        })
    }

    /// The other triangle filled from `lower` or the upper one.
    pub fn mirror(&self, lower: bool, conj: bool) -> Self {
        let mut out = self.turned(|x| x.conj_if(conj));
        out.put_triangle(self, lower);
        if conj {
            (0..self.n).for_each(|i| out[(i, i)] = T::of(self[(i, i)].r()));
        }
        out
    }

    /// The triangle, or the trapezoid, with zeros in the other one.
    pub fn triangle(&self, lower: bool, unit: bool) -> Self {
        let mut out = Mat::new(self.m, self.n);
        for j in 0..self.n {
            let diagonal = j.min(self.m);
            let rows = match lower {
                true => diagonal..self.m,
                false => 0..(j + 1).min(self.m),
            };
            out.col_mut(j)[rows.clone()].copy_from_slice(&self.col(j)[rows]);
            if unit && j < self.m {
                out[(j, j)] = T::ONE;
            }
        }
        out
    }

    /// Writes one triangle of `a`.
    pub fn put_triangle(&mut self, a: &Self, lower: bool) {
        for j in 0..self.n {
            let rows = if lower { j..self.m } else { 0..j + 1 };
            self.col_mut(j)[rows.clone()].copy_from_slice(&a.col(j)[rows]);
        }
    }

    pub fn mul(&self, a: &Self) -> Self {
        mul(self, Trans::No, a, Trans::No)
    }

    /// The part from `(i, j)` on `-= op_l(l) @ op_u(u)`.
    pub fn minus(&mut self, i: usize, j: usize, l: (&Self, Trans), u: (&Self, Trans)) {
        let p = mul(l.0, l.1, u.0, u.1);
        for k in 0..p.n {
            let y = &mut self.col_mut(j + k)[i..i + p.m];
            blas::axpy(-T::ONE, p.col(k), y);
        }
    }

    pub fn finite(&self) -> bool {
        self.data.iter().all(|x| x.finite())
    }

    /// The largest magnitude, or NaN if there is one.
    pub fn largest(&self) -> f64 {
        largest(self.data.iter().map(|x| x.size()))
    }

    /// The largest sum of magnitudes in a column.
    pub fn norm1(&self) -> f64 {
        largest((0..self.n).map(|j| self.col(j).iter().map(|x| x.size()).sum()))
    }

    /// The largest sum of magnitudes in a row.
    pub fn norm_inf(&self) -> f64 {
        let mut sums = vec![0.0; self.m];
        for j in 0..self.n {
            (sums.iter_mut().zip(self.col(j))).for_each(|(s, x)| *s += x.size());
        }
        largest(sums.into_iter())
    }
}

/// The largest number, 0 for none, or NaN if there is one.
pub(super) fn largest(x: impl Iterator<Item = f64>) -> f64 {
    x.fold(0.0, |m, x| if m >= x || m.is_nan() { m } else { x })
}

/// `op_a(a) @ op_b(b)`
pub(super) fn mul<T: Element>(a: &Mat<T>, op_a: Trans, b: &Mat<T>, op_b: Trans) -> Mat<T> {
    let m = if op_a == Trans::No { a.m } else { a.n };
    let n = if op_b == Trans::No { b.n } else { b.m };
    let mut c = Mat::new(m, n);
    blas::gemm(T::ONE, a.view(), op_a, b.view(), op_b, T::ZERO, &mut c.data);
    c
}

/// The `lower` or the upper triangle of `op_a(a) @ op_b(b)`, with zeros in the other one, for square `a` and `b` of which
/// only a triangle is looked at, the lower one if the `bool` next to it is true.
pub(super) fn mul_triangles<T: Element>(
    (a, lower_a, op_a): (&Mat<T>, bool, Trans),
    (b, lower_b, op_b): (&Mat<T>, bool, Trans),
    lower: bool,
) -> Mat<T> {
    let n = a.n;
    let mut c = Mat::new(n, n);
    if n == 0 {
        return c;
    }
    let shape = |lower| match lower {
        true => BlockStructure::TriangularLower,
        false => BlockStructure::TriangularUpper,
    };
    let (fa, fb) = (T::faer(&a.data), T::faer(&b.data));
    let (fa, conj_a) = with_op(op_a, MatRef::from_column_major_slice(&fa, n, n));
    let (fb, conj_b) = with_op(op_b, MatRef::from_column_major_slice(&fb, n, n));
    T::with_faer(&mut c.data, |c| {
        par::with(n, |par| {
            matmul_with_conj(
                MatMut::from_column_major_slice_mut(c, n, n),
                shape(lower),
                Accum::Add,
                fa,
                shape(lower_a == (op_a == Trans::No)),
                conj_a,
                fb,
                shape(lower_b == (op_b == Trans::No)),
                conj_b,
                <T::Faer as Field>::one(),
                par,
            );
        });
    });
    // faer may write to the other triangle too: see `rank_k` of `blas`.
    c.triangle(lower, false)
}

/// `op(a)^-1 @ b`, or `b @ op(a)^-1` if `right`, in place of `b`, for the triangle `part` of `a`.
pub(super) fn solve<T: Element>(a: &Mat<T>, part: Triangular, right: bool, b: &mut Mat<T>) {
    if !right && b.n == 1 && T::complex() && a.m == b.m && a.n == b.m {
        // faer would need a copy of the whole triangle.
        let shape = Triangle {
            n: a.n,
            lower: part.lower,
            storage: Storage::Full,
        };
        blas::trsv(&a.data, shape, part.op, part.unit, &mut b.data);
    } else if b.m > 0 && b.n > 0 {
        blas::trsm(T::ONE, a.view(), part, right, &mut b.data, b.m);
    }
}

pub(super) fn part(lower: bool, op: Trans, unit: bool) -> Triangular {
    Triangular { lower, op, unit }
}

/// The reflector `1 - tau*v@v^H` with `v = (1, x)` whose adjoint turns `(alpha, x)` into `(beta, 0)`: gives `beta` and
/// `tau`, and `v` in place of `x`.
pub(super) fn larfg<T: Element>(alpha: T, x: &mut [T]) -> (T, T) {
    let norm: f64 = blas::nrm2(x).into();
    if norm == 0.0 && alpha.i() == 0.0 {
        return (alpha, T::ZERO);
    }
    let mut scale = 1.0;
    let (mut a, mut norm) = (alpha, norm);
    let mut size = (a.r().hypot(a.i())).hypot(norm);
    // Too small to divide by: with everything larger, and `beta` smaller again in the end.
    let least = T::tiny() / T::eps();
    while size < least && size > 0.0 && scale < 1e300 {
        scale /= least;
        x.iter_mut().for_each(|x| *x = x.times(1.0 / least));
        a = a.times(1.0 / least);
        norm = blas::nrm2(x).into();
        size = (a.r().hypot(a.i())).hypot(norm);
    }
    let beta = -size.copysign(a.r());
    let tau = T::round((beta - a.r()) / beta, -a.i() / beta);
    let d = T::ONE.over(a - T::of(beta));
    x.iter_mut().for_each(|x| *x = *x * d);
    (T::of(beta / scale), tau)
}

/// `a[i0.., cols] = (1 - tau*v@v^H) @ a[i0.., cols]`
pub(super) fn reflect_left<T: Element>(
    a: &mut Mat<T>,
    i0: usize,
    cols: Range<usize>,
    v: &[T],
    tau: T,
) {
    if tau == T::ZERO {
        return;
    }
    let m = a.m;
    let one = |x: &mut [T]| {
        let x = &mut x[i0..i0 + v.len()];
        let w = tau * blas::dotc(v, x);
        blas::axpy(-w, v, x);
    };
    let numbers = v.len() * cols.len();
    let part = &mut a.data[cols.start * m..cols.end * m];
    threaded(numbers, |many| match many {
        true => (part.par_chunks_mut(m).with_min_len(COLUMNS)).for_each(one),
        false => part.chunks_mut(m).for_each(one),
    });
}

/// `a[rows, j0..] = a[rows, j0..] @ (1 - tau*v@v^H)`
pub(super) fn reflect_right<T: Element>(
    a: &mut Mat<T>,
    rows: Range<usize>,
    j0: usize,
    v: &[T],
    tau: T,
) {
    if tau == T::ZERO || rows.is_empty() {
        return;
    }
    let m = a.m;
    let part = &mut a.data[j0 * m..(j0 + v.len()) * m];
    let sum = |(v, a): (&[T], &[T])| {
        let mut w = vec![T::ZERO; rows.len()];
        for (&v, a) in v.iter().zip(a.chunks(m)) {
            blas::axpy(v, &a[rows.clone()], &mut w);
        }
        w
    };
    let add = |w: &[T], v: T, a: &mut [T]| {
        blas::axpy(-(tau * v.conj()), w, &mut a[rows.clone()]);
    };
    threaded(rows.len() * v.len(), |many| {
        if !many {
            let w = sum((v, part));
            return (v.iter().zip(part.chunks_mut(m))).for_each(|(&v, a)| add(&w, v, a));
        }
        // In parts of the same size on any number of threads, so that their number does not change the result.
        let parts: Vec<Vec<T>> = (v.par_chunks(4 * COLUMNS))
            .zip(part.par_chunks(4 * COLUMNS * m))
            .map(sum)
            .collect();
        let mut w = vec![T::ZERO; rows.len()];
        parts.iter().for_each(|x| blas::axpy(T::ONE, x, &mut w));
        (v.par_iter().zip(part.par_chunks_mut(m)))
            .with_min_len(COLUMNS)
            .for_each(|(&v, a)| add(&w, v, a));
    });
}

/// `(c, s, r)` with `c*f + s*g = r` and `c*g - conj(s)*f = 0` for a real `c`: `lartg`.
pub(super) fn lartg<T: Element>(f: T, g: T) -> (f64, T, T) {
    if g == T::ZERO {
        return (1.0, T::ZERO, f);
    }
    if f == T::ZERO {
        let d = g.size();
        if !T::complex() {
            return (0.0, T::of(1f64.copysign(g.r())), T::of(d));
        }
        return (0.0, g.conj().times(1.0 / d), T::of(d));
    }
    let big = f.size1().max(g.size1());
    if !big.is_finite() || big == 0.0 {
        let nan = T::of(f64::NAN);
        return (f64::NAN, nan, nan);
    }
    let (f1, g1) = ([f.r() / big, f.i() / big], [g.r() / big, g.i() / big]);
    let (sf, sg) = (f1[0].hypot(f1[1]), g1[0].hypot(g1[1]));
    let d = sf.hypot(sg);
    if sf == 0.0 {
        // `f` is negligible, but its direction counts.
        let (c, u) = (f.size() / g.size(), [f.r() / f.size(), f.i() / f.size()]);
        let g1 = [g.r() / g.size(), g.i() / g.size()];
        let s = T::round(g1[0] * u[0] + g1[1] * u[1], g1[0] * u[1] - g1[1] * u[0]);
        return (c, s, T::round(u[0] * g.size(), u[1] * g.size()));
    }
    let u = [f1[0] / sf, f1[1] / sf];
    // conj(g) * u / d
    let s = T::round(
        (g1[0] * u[0] + g1[1] * u[1]) / d,
        (g1[0] * u[1] - g1[1] * u[0]) / d,
    );
    (sf / d, s, T::round(u[0] * d * big, u[1] * d * big))
}

/// `(x, y) = (c*x + s*y, c*y - conj(s)*x)`: `rot`.
#[inline(always)]
pub(super) fn turn<T: Element>(x: &mut [T], y: &mut [T], c: f64, s: T) {
    let c = T::of(c);
    for (x, y) in x.iter_mut().zip(y) {
        (*x, *y) = (c * *x + s * *y, c * *y - s.conj() * *x);
    }
}

/// An estimate of the 1-norm of a matrix of order `n` from products: `apply(x, false)` is `x = a @ x`, and
/// `apply(x, true)` is `x = a^H @ x`: `lacn2`.
pub(super) fn norm1_of<T: Element>(n: usize, mut apply: impl FnMut(&mut Mat<T>, bool)) -> f64 {
    let sum = |x: &Mat<T>| x.data.iter().map(|x| x.size()).sum::<f64>();
    let peak = |x: &Mat<T>| {
        let mut at = 0;
        for (i, v) in x.data.iter().enumerate() {
            if v.size() > x.data[at].size() {
                at = i;
            }
        }
        at
    };
    let signs = |x: &Mat<T>| {
        x.map(|x| match x.size() {
            _ if !T::complex() => T::of(if x.r() >= 0.0 { 1.0 } else { -1.0 }),
            size if size > T::tiny() => x.times(1.0 / size),
            _ => T::ONE,
        })
    };
    let mut x = Mat::column(vec![T::of(1.0 / n as f64); n]);
    apply(&mut x, false);
    if n == 1 {
        return x[(0, 0)].size();
    }
    let mut est = sum(&x);
    let mut sign = signs(&x);
    x = sign.clone();
    apply(&mut x, true);
    let mut at = peak(&x);
    for _ in 2..=5 {
        x = Mat::new(n, 1);
        x[(at, 0)] = T::ONE;
        apply(&mut x, false);
        let old = est;
        est = sum(&x);
        let new = signs(&x);
        if (!T::complex() && new == sign) || est <= old || est.is_nan() {
            break;
        }
        sign = new;
        x = sign.clone();
        apply(&mut x, true);
        let last = at;
        at = peak(&x);
        if x[(last, 0)].size() == x[(at, 0)].size() {
            break;
        }
    }
    x = Mat::from_fn(n, 1, |i, _| {
        let v = 1.0 + i as f64 / (n - 1) as f64;
        T::of(if i % 2 == 0 { v } else { -v })
    });
    apply(&mut x, false);
    let other = 2.0 * (sum(&x) / (3.0 * n as f64));
    if other > est || other.is_nan() {
        other
    } else {
        est
    }
}
