//! Interpolative decompositions: `scipy.linalg.interpolative`.
//!
//! A matrix `a` of rank `k` is `b @ p`, where `b` are `k` of its own columns and `p` has the identity in the places of
//! those columns and small numbers elsewhere. Matrices are of `f64` or complex numbers of them.
//!
//! The decomposition is read off a QR decomposition with column pivoting that ends early (Cheng, Gimbutas, Martinsson
//! and Rokhlin, "On the compression of low rank matrices", 2005). Random projections make it cheaper for large
//! matrices, and possible for matrices that are only known by their products with vectors (Halko, Martinsson and Tropp,
//! "Finding structure with randomness", 2011). The functions here take no random numbers of their own: they get what was
//! drawn.
//!
//! ```
//! use sciers::Array;
//! use sciers::linalg::interpolative::{Rank, interp_decomp};
//!
//! // The last column is the sum of the others.
//! let a = Array::from_vec(vec![1.0_f64, 0.0, 1.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0], &[3, 3])?;
//! let id = interp_decomp(&a, Rank::Within(1e-12))?;
//! assert_eq!(id.proj.shape(), &[2, 1]); // rank 2, and one column that is not one of `b`
//! # Ok::<(), sciers::Error>(())
//! ```

use numers::linalg::matmul;
use numers::{Array, Complex, DType, Error, Item, Result};

use super::blas::level1::to_one;
use super::blas::{Element, Matrix, Triangular, axpy, dotc, nrm2, scal, trsm};
use super::decomp::{QrOptions, qr_with, svd};
use crate::fft::{Norm, fft, rfft};
use crate::par;

/// How far to go with a decomposition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rank {
    /// To this rank.
    Exactly(usize),
    /// Until what is left of every column is at most this, relative to the largest column.
    Within(f64),
}

/// An interpolative decomposition: `a[:, idx[k..]] = a[:, idx[..k]] @ proj` for the rank `k`.
#[derive(Clone, Debug)]
pub struct Interpolative {
    /// The numbers of all columns, first those that the others are made of (`int64`).
    pub idx: Array,
    /// The coefficients, `(k, n - k)`.
    pub proj: Array,
}

/// Runs `$body` with `$T` as the element type of `$a`.
macro_rules! with_double {
    ($a:expr, $T:ident => $body:expr) => {
        match $a.dtype() {
            DType::F64 => {
                type $T = f64;
                $body
            }
            DType::C128 => {
                type $T = Complex<f64>;
                $body
            }
            _ => Err(Error::Value(
                "invalid input dtype (input must be float64 or complex128)".into(),
            )),
        }
    };
}

fn sizes(a: &Array) -> Result<[usize; 2]> {
    a.shape()
        .try_into()
        .map_err(|_| Error::Value("expected a matrix".into()))
}

/// The elements of a matrix, column after column.
fn columns<T: Element>(a: &Array) -> Vec<T> {
    a.t().to_vec::<T>().expect("checked to be of this dtype")
}

/// The matrix of `rows` rows with these columns.
fn from_columns<T: Element>(data: Vec<T>, rows: usize, cols: usize) -> Result<Array> {
    Ok(Array::from_vec(data, &[cols, rows])?.t())
}

/// Turns `x` into a `v` with `x - v * (v^H x) * 2 = (r, 0, ..., 0)` and `|v| = 1`, and gives `r`, which is as large as
/// `x` was. `v` is 0 if `x` is.
fn reflector<T: Element<Real = f64>>(x: &mut [T]) -> T {
    let norm = nrm2(x);
    let first = x[0];
    let size = first.re().hypot(first.im());
    // Away from the first element, so that nothing cancels.
    let r = match size == 0.0 {
        true => T::new(-norm, 0.0),
        false => T::new(-norm * (first.re() / size), -norm * (first.im() / size)),
    };
    if norm > 0.0 {
        x[0] = first - r;
        let length = nrm2(x);
        x.iter_mut()
            .for_each(|x| *x = T::new(x.re() / length, x.im() / length));
    }
    r
}

/// `x -= 2 * v * (v^H x)`
fn reflect<T: Element<Real = f64>>(v: &[T], x: &mut [T]) {
    let t = dotc(v, x);
    axpy(T::new(-2.0 * t.re(), -2.0 * t.im()), v, x);
}

/// The interpolative decomposition of `a`, `(m, n)`.
///
/// # Errors
/// [`Error::Value`] for a rank of more than `min(m, n)`, an empty matrix or another element type.
pub fn interp_decomp(a: &Array, rank: Rank) -> Result<Interpolative> {
    let [m, n] = sizes(a)?;
    let most = m.min(n);
    if most == 0 {
        return Err(Error::Value("the matrix is empty".into()));
    }
    if let Rank::Exactly(k) = rank
        && !(1..=most).contains(&k)
    {
        return Err(Error::Value(format!(
            "Approximation rank {k} exceeds min(A.shape) = {most}"
        )));
    }
    with_double!(a, T => {
        let mut a = columns::<T>(a);
        // Squares of norms must neither overflow nor underflow. The result is the same for every scale.
        let largest = a.iter().fold(0.0, |m: f64, x| m.max(x.re().abs()).max(x.im().abs()));
        if largest > 0.0 && largest.is_finite() {
            let [f, g] = to_one(largest);
            a.iter_mut().for_each(|x| *x = T::new(x.re() * f * g, x.im() * f * g));
        }
        let (idx, k) = pivoted_qr(&mut a, m, n, rank);
        // `r[..k, ..k] @ proj = r[..k, k..]`
        let top = |cols: std::ops::Range<usize>| -> Vec<T> {
            cols.flat_map(|j| &a[j * m..][..k]).copied().collect()
        };
        let (mut r, mut proj) = (top(0..k), top(k..n));
        for i in 0..k {
            if r[i * k + i] != T::ZERO {
                continue;
            }
            // Of a lower rank than `k`: this column is made of those before it, and nothing needs it.
            r[i * k + i] = T::ONE;
            proj.iter_mut().skip(i).step_by(k).for_each(|x| *x = T::ZERO);
        }
        trsm(T::ONE, Matrix::new(&r, k, k), Triangular::default(), false, &mut proj, k);
        Ok(Interpolative {
            idx: Array::from_vec(idx.into_iter().map(|j| j as i64).collect(), &[n])?,
            proj: from_columns(proj, k, n - k)?,
        })
    })
}

/// Brings the columns of `a`, which has `m` rows, into the order in which each is the farthest from the span of those
/// before it, and makes `a` upper triangular as far as the rank goes. Gives the order and the rank.
fn pivoted_qr<T: Element<Real = f64>>(
    a: &mut [T],
    m: usize,
    n: usize,
    rank: Rank,
) -> (Vec<usize>, usize) {
    // The squared norm of what is left of each column.
    let left = |a: &[T], from: usize, j: usize| nrm2(&a[j * m + from..(j + 1) * m]).powi(2);
    // The first of the largest, or a NaN.
    let farthest = |norms: &[f64]| {
        let mut best = 0;
        for (j, &x) in norms.iter().enumerate() {
            if x > norms[best] || (x.is_nan() && !norms[best].is_nan()) {
                best = j;
            }
        }
        best
    };
    let mut norms: Vec<f64> = (0..n).map(|j| left(a, 0, j)).collect();
    let mut idx: Vec<usize> = (0..n).collect();
    let mut pivot = farthest(&norms);
    let largest = norms[pivot];
    // Differences of norms lose all digits as what is left gets small, and are then computed anew: twice.
    let mut limits = [1e-14, 1e-28].into_iter().map(|x| x * largest).peekable();
    let most = match rank {
        Rank::Exactly(k) => k,
        Rank::Within(_) => m.min(n),
    };
    for k in 0..most {
        idx.swap(k, pivot);
        norms.swap(k, pivot);
        if pivot != k {
            let (before, after) = a.split_at_mut(pivot * m);
            before[k * m..][..m].swap_with_slice(&mut after[..m]);
        }
        if k + 1 == m {
            return (idx, k + 1);
        }
        let (done, rest) = a.split_at_mut((k + 1) * m);
        let v = &mut done[k * m + k..];
        let r = reflector(v);
        for (x, norm) in rest.chunks_exact_mut(m).zip(&mut norms[k + 1..]) {
            reflect(v, &mut x[k..]);
            *norm -= x[k].re().powi(2) + x[k].im().powi(2);
        }
        v[0] = r;
        if k + 1 == n {
            return (idx, k + 1);
        }
        pivot = k + 1 + farthest(&norms[k + 1..]);
        if limits.peek().is_some_and(|&limit| norms[pivot] < limit) {
            limits.next();
            for (j, norm) in norms.iter_mut().enumerate().skip(k + 1) {
                *norm = left(a, k + 1, j);
            }
            pivot = k + 1 + farthest(&norms[k + 1..]);
        }
        if let Rank::Within(eps) = rank
            && norms[pivot] <= eps * eps * largest
        {
            return (idx, k + 1);
        }
    }
    (idx, most)
}

/// The numbers of the columns, checked to be a permutation that goes with `proj`.
fn permutation(idx: &Array, proj: &Array) -> Result<Vec<usize>> {
    let [k, others] = sizes(proj)?;
    let idx = idx.astype(DType::I64)?.to_vec::<i64>().expect("cast");
    let mut seen = vec![false; idx.len()];
    let fits = idx.len() == k + others
        && idx.iter().all(|&j| {
            let place = usize::try_from(j).ok().and_then(|j| seen.get_mut(j));
            place.is_some_and(|seen| !std::mem::replace(seen, true))
        });
    match fits {
        true => Ok(idx.into_iter().map(|j| j as usize).collect()),
        false => Err(Error::Value(
            "idx must be a permutation of the columns that proj has coefficients for".into(),
        )),
    }
}

/// The `p` with `a = a[:, idx[..k]] @ p`, `(k, n)`.
pub fn interp_matrix(idx: &Array, proj: &Array) -> Result<Array> {
    let idx = permutation(idx, proj)?;
    let k = proj.shape()[0];
    with_double!(proj, T => {
        let coefficients = columns::<T>(proj);
        let mut p = vec![T::ZERO; k * idx.len()];
        for (i, &j) in idx.iter().enumerate() {
            if i < k {
                p[j * k + i] = T::ONE;
            } else {
                p[j * k..][..k].copy_from_slice(&coefficients[(i - k) * k..][..k]);
            }
        }
        from_columns(p, k, idx.len())
    })
}

/// The singular value decomposition `(u, s, v)`, `a = u @ diag(s) @ v.conj().T`, of the matrix with the columns `b` and
/// the decomposition `idx` and `proj`.
pub fn id_to_svd(b: &Array, idx: &Array, proj: &Array) -> Result<(Array, Array, Array)> {
    let p = interp_matrix(idx, proj)?;
    if sizes(b)?[1] != p.shape()[0] {
        return Err(Error::Value(
            "b must have as many columns as proj has rows".into(),
        ));
    }
    let economic = QrOptions {
        economic: true,
        ..Default::default()
    };
    let factors = |a: &Array| {
        let f = qr_with(a, economic)?;
        Ok::<_, Error>((f.q.expect("asked for"), f.r))
    };
    let (q1, r1) = factors(b)?;
    let (q2, r2) = factors(&adjoint(&p)?)?;
    let (u, s, vh) = svd(&matmul(&r1, &adjoint(&r2)?)?, false)?;
    Ok((matmul(&q1, &u)?, s, matmul(&q2, &adjoint(&vh)?)?))
}

fn adjoint(a: &Array) -> Result<Array> {
    match a.dtype() {
        DType::C128 => {
            let conj = columns::<Complex<f64>>(a).into_iter().map(Complex::conj);
            Array::from_vec(conj.collect(), &[a.shape()[1], a.shape()[0]])
        }
        _ => Ok(a.t()),
    }
}

/// The span of vectors that come one after another, by Householder reflections.
struct Span<T> {
    reflectors: Vec<Vec<T>>,
}

impl<T: Element<Real = f64>> Span<T> {
    /// Adds `x`, and gives its distance from the span of those before it, of which there are less than its length.
    fn add(&mut self, mut x: Vec<T>) -> f64 {
        for (i, v) in self.reflectors.iter().enumerate() {
            reflect(v, &mut x[i..]);
        }
        let mut x = x.split_off(self.reflectors.len());
        let r = reflector(&mut x);
        self.reflectors.push(x);
        r.re().hypot(r.im())
    }
}

/// What is drawn to mix the `m` rows of a matrix with each other: see [`sketch`].
#[derive(Clone, Copy, Debug)]
pub struct Mixing<'a> {
    /// Three times `m` pairs `[cos, sin]`, the last of each `m` unused. Pair `i` turns the rows `i` and `i + 1`.
    pub rotations: &'a [[f64; 2]],
    /// For complex matrices, as many pairs again, by which the rows are multiplied as complex numbers.
    pub phases: &'a [[f64; 2]],
    /// Three times a permutation of the rows.
    pub shuffles: &'a [usize],
    /// The rows of which the transform is taken, a power of two of them.
    pub rows: &'a [usize],
    /// The order into which the rows of the transform are brought.
    pub order: &'a [usize],
}

/// A random transform of the rows of `a`: turned and exchanged three times, and a Fourier transform of some of them. The
/// dependencies between columns stay what they were, while every row now has something of all rows of `a`.
pub fn sketch(a: &Array, mixing: Mixing<'_>) -> Result<Array> {
    let [m, n] = sizes(a)?;
    let Mixing {
        rotations,
        phases,
        shuffles,
        rows,
        order,
    } = mixing;
    let inside = |x: &[usize], n: usize| x.iter().all(|&i| i < n);
    if rotations.len() != 3 * m
        || shuffles.len() != 3 * m
        || !(phases.len() == 3 * m || a.dtype() != DType::C128)
        || order.len() != rows.len()
        || !(inside(shuffles, m) && inside(rows, m) && inside(order, rows.len()))
    {
        return Err(Error::Value(
            "the random numbers do not fit the matrix".into(),
        ));
    }
    if rows.is_empty() {
        return Array::zeros(a.dtype(), &[0, n], numers::Order::C);
    }
    with_double!(a, T => {
        let mut a = columns::<T>(a);
        let mut mixed = vec![T::ZERO; rows.len() * n];
        let work = 16 * a.len();
        let columns = a.chunks_exact_mut(m).zip(mixed.chunks_exact_mut(rows.len())).collect();
        par::for_each(columns, work, |_, (x, mixed): (&mut [T], &mut [T])| {
            for step in 0..3 {
                let at = step * m..(step + 1) * m;
                if T::DTYPE.is_complex() {
                    let phases = &phases[at.clone()];
                    x.iter_mut().zip(phases).for_each(|(x, p)| *x *= T::new(p[0], p[1]));
                }
                for (i, &[c, s]) in rotations[at.clone()][..m - 1].iter().enumerate() {
                    let (p, q) = (x[i], x[i + 1]);
                    let turn = |p: f64, q: f64| (c * p + s * q, c * q - s * p);
                    let ((pr, qr), (pi, qi)) = (turn(p.re(), q.re()), turn(p.im(), q.im()));
                    (x[i], x[i + 1]) = (T::new(pr, pi), T::new(qr, qi));
                }
                let turned = x.to_vec();
                x.iter_mut().zip(&shuffles[at]).for_each(|(x, &i)| *x = turned[i]);
            }
            mixed.iter_mut().zip(rows).for_each(|(y, &i)| *y = x[i]);
        });
        let size = rows.len();
        // Each row is a column of `a` here.
        let mixed = Array::from_vec(mixed, &[n, size])?;
        let transform: Vec<T> = if T::DTYPE.is_complex() {
            fft(&mixed, None, -1, Norm::Backward)?.to_vec().expect("complex")
        } else {
            let f = rfft(&mixed, None, -1, Norm::Backward)?;
            let f = f.to_vec::<Complex<f64>>().expect("complex");
            // Real and imaginary parts one after another, without the two that are 0.
            f.chunks_exact(size / 2 + 1)
                .flat_map(|f| {
                    let parts = f.iter().flat_map(|x| [x.re, x.im]);
                    let parts = parts.enumerate().filter(|&(i, _)| i != 1);
                    parts.map(|(_, x)| T::new(x, 0.0)).take(size)
                })
                .collect()
        };
        let ordered = transform.chunks_exact(size).flat_map(|x| order.iter().map(|&i| x[i]));
        from_columns(ordered.collect(), size, n)
    })
}

/// How many rows of a [`sketch`] span it to the relative precision `eps`, with a few to spare. `None` if nearly all do,
/// so that the sketch is no help.
pub fn estimate_rank(sketch: &Array, eps: f64) -> Result<Option<usize>> {
    let [m, n] = sizes(sketch)?;
    with_double!(sketch, T => {
        let data = columns::<T>(sketch);
        let largest = data.chunks_exact(m.max(1)).map(nrm2).fold(0.0, f64::max);
        let mut span = Span { reflectors: Vec::new() };
        let mut nulls = 0;
        for i in 0..m.min(n) {
            if i + nulls >= m.min(n) {
                break;
            }
            let row = data.iter().skip(i).step_by(m).copied().collect();
            nulls += usize::from(span.add(row) <= eps * largest);
            if nulls == 7 {
                return Ok(Some(i + 1));
            }
        }
        Ok(None)
    })
}

/// Random combinations of the rows of a matrix of `n` columns that span it to the relative precision `eps`, or `most` of
/// them. `sample` gives `a.conj().T @ x` for a new random `x` every time; the rows of the result are the conjugates of
/// what it gives.
pub fn row_space(
    n: usize,
    most: usize,
    eps: f64,
    sample: &mut dyn FnMut() -> Result<Array>,
) -> Result<Array> {
    fn run<T: Element<Real = f64>>(
        n: usize,
        most: usize,
        eps: f64,
        first: Array,
        sample: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        let mut span = Span {
            reflectors: Vec::new(),
        };
        let mut rows: Vec<T> = Vec::new();
        let (mut y, mut largest) = (first, 0.0);
        for count in 1.. {
            let x: Vec<T> = y.astype(T::DTYPE)?.to_vec().expect("cast");
            if x.len() != n {
                return Err(Error::Value(format!(
                    "expected {n} numbers, but got {}",
                    x.len()
                )));
            }
            rows.extend(x.iter().map(|x| x.conj()));
            let distance = span.add(x);
            if count == 1 {
                largest = distance;
            }
            if distance < eps * largest || count >= most {
                return Array::from_vec(rows, &[count, n]);
            }
            y = sample()?;
        }
        unreachable!("ends at `most`")
    }
    if n == 0 || most == 0 {
        return Err(Error::Value("the matrix is empty".into()));
    }
    let first = sample()?;
    match first.dtype().is_complex() {
        true => run::<Complex<f64>>(n, most.min(n), eps, first, sample),
        false => run::<f64>(n, most.min(n), eps, first, sample),
    }
}

/// An estimate of the largest singular value of a matrix `a` by `its` steps of the power method from the vector `v`.
/// `apply` gives `a.conj().T @ (a @ v)`.
pub fn estimate_spectral_norm(
    v: &Array,
    its: usize,
    apply: &mut dyn FnMut(&Array) -> Result<Array>,
) -> Result<f64> {
    with_double!(v, T => {
        let unit = |mut v: Vec<T>, norm: f64| {
            if norm > 0.0 {
                scal(T::new(1.0 / norm, 0.0), &mut v);
            }
            let n = v.len();
            Array::from_vec(v, &[n])
        };
        let start = v.to_vec::<T>().expect("of this dtype");
        let norm = nrm2(&start);
        let (mut v, mut square) = (unit(start, norm)?, 0.0);
        for _ in 0..its {
            let next = apply(&v)?.astype(T::DTYPE)?.to_vec::<T>().expect("cast");
            square = nrm2(&next);
            v = unit(next, square)?;
        }
        Ok(square.sqrt())
    })
}
