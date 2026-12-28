//! Solvers for banded, Toeplitz and circulant matrices.
//!
//! The banded Cholesky factorization is the textbook one. [`solve_toeplitz`] follows SciPy's
//! `_solve_toeplitz.pyx`, which follows Alan Miller's public domain `toeplitz.f90`.

use numers::fft::Norm;
use numers::ufunc::{self, Arg, Ufunc};
use numers::{Array, DType, Error, Result};

use super::{dims, invalid, length};
use crate::fft::next_fast_len;
use crate::field::{Field, load, store, with_field, work_dtype};

/// A Hermitian band matrix, or its Cholesky factor: column by column, the diagonal and the `kd`
/// elements below it.
struct Band<T> {
    n: usize,
    kd: usize,
    data: Vec<T>,
}

impl<T: Field> Band<T> {
    /// Of `(kd + 1, n)` band storage: `ab[i - j, j]` is `a[i, j]` if `lower`, else
    /// `ab[kd + i - j, j]` is.
    fn new(ab: &[T], rows: usize, n: usize, lower: bool) -> Self {
        let kd = rows - 1;
        let mut data = vec![T::zero(); rows * n];
        for j in 0..n {
            for i in 0..rows.min(n - j) {
                data[j * rows + i] = match lower {
                    true => ab[i * n + j],
                    false => ab[(kd - i) * n + j + i].conj(),
                };
            }
        }
        Band { n, kd, data }
    }

    /// Writes the elements back into band storage; the unused corners stay.
    fn write(&self, ab: &mut [T], lower: bool) {
        let (n, kd) = (self.n, self.kd);
        for j in 0..n {
            for i in 0..(kd + 1).min(n - j) {
                let x = self.data[j * (kd + 1) + i];
                match lower {
                    true => ab[i * n + j] = x,
                    false => ab[(kd - i) * n + j + i] = x.conj(),
                }
            }
        }
    }

    /// The factor `l` with `a = l @ l.conj().T`, in place. The error is the order of the first
    /// leading minor that is not positive definite.
    fn factor(&mut self) -> std::result::Result<(), usize> {
        let (n, kd) = (self.n, self.kd);
        let width = kd + 1;
        for j in 0..n {
            let below = kd.min(n - 1 - j);
            let (head, tail) = self.data.split_at_mut((j + 1) * width);
            let col = &mut head[j * width..];
            let d = col[0].re();
            if d.is_nan() || d <= 0.0 {
                return Err(j + 1);
            }
            let d = d.sqrt();
            col[0] = T::parts(d, 0.0);
            let scale = T::parts(1.0 / d, 0.0);
            col[1..=below].iter_mut().for_each(|x| *x *= scale);
            for k in 1..=below {
                let x = col[k].conj();
                let target = &mut tail[(k - 1) * width..][..below - k + 1];
                for (t, &c) in target.iter_mut().zip(&col[k..]) {
                    *t -= c * x;
                }
            }
        }
        Ok(())
    }

    /// Solves `l @ l.conj().T @ x = b` for the columns of the row-major `x`.
    fn solve(&self, x: &mut [T], nrhs: usize) {
        let (n, kd) = (self.n, self.kd);
        for c in 0..nrhs {
            for j in 0..n {
                let col = &self.data[j * (kd + 1)..][..kd + 1];
                let v = x[j * nrhs + c].over(col[0]);
                x[j * nrhs + c] = v;
                for i in 1..=kd.min(n - 1 - j) {
                    x[(j + i) * nrhs + c] -= col[i] * v;
                }
            }
            for j in (0..n).rev() {
                let col = &self.data[j * (kd + 1)..][..kd + 1];
                let mut v = x[j * nrhs + c];
                for i in 1..=kd.min(n - 1 - j) {
                    v -= col[i].conj() * x[(j + i) * nrhs + c];
                }
                x[j * nrhs + c] = v.over(col[0].conj());
            }
        }
    }
}

/// Solves with a tridiagonal matrix in the storage of [`Band::new`] by `l @ d @ l.conj().T`, which
/// takes no roots. The error is that of [`Band::factor`].
fn tridiagonal<T: Field>(
    ab: &[T],
    n: usize,
    lower: bool,
    x: &mut [T],
    nrhs: usize,
) -> std::result::Result<(), usize> {
    let (first, second) = ab.split_at(n);
    let (main, beside) = if lower {
        (first, second)
    } else {
        (second, first)
    };
    let real = |x: f64| T::parts(x, 0.0);
    let mut factors: Vec<(T, T)> = Vec::with_capacity(n);
    let mut d = T::zero();
    for i in 0..n {
        d = real(main[i].re()) - d;
        if d.re().is_nan() || d.re() <= 0.0 {
            return Err(i + 1);
        }
        let e = match (i + 1 < n, lower) {
            (false, _) => T::zero(),
            (_, true) => beside[i],
            (_, false) => beside[i + 1].conj(),
        };
        let l = e.over(d);
        factors.push((d, l));
        // What the next element of the diagonal loses.
        d = real((l * e.conj()).re());
    }
    for c in 0..nrhs {
        let mut before = T::zero();
        let mut l = T::zero();
        for (x, f) in x[c..].iter_mut().step_by(nrhs).zip(&factors) {
            before = *x - l * before;
            (*x, l) = (before, f.1);
        }
        let mut after = T::zero();
        for (x, &(d, l)) in x[c..].iter_mut().step_by(nrhs).zip(&factors).rev() {
            after = x.over(d) - l.conj() * after;
            *x = after;
        }
    }
    Ok(())
}

/// The length and the number of right-hand sides of `b`, a vector or a matrix.
fn right_hand_side(b: &Array) -> Result<(usize, usize)> {
    match b.shape() {
        [n] => Ok((*n, 1)),
        [n, k] => Ok((*n, *k)),
        _ => Err(invalid("b must be a vector or a matrix")),
    }
}

fn band_dims(ab: &Array) -> Result<(usize, usize)> {
    match dims(ab)? {
        (0, _) => Err(invalid("ab needs at least one row")),
        d => Ok(d),
    }
}

/// `scipy.linalg.cholesky_banded`: the Cholesky factor of a Hermitian positive definite band
/// matrix, in the band storage of `ab`: `ab[i - j, j] = a[i, j]` if `lower`, else
/// `ab[u + i - j, j] = a[i, j]`.
pub fn cholesky_banded(ab: &Array, lower: bool) -> Result<Array> {
    let (rows, n) = band_dims(ab)?;
    with_field!(work_dtype(&[ab])?, T => {
        let mut data = load::<T>(ab, ab.shape())?;
        let mut band = Band::new(&data, rows, n, lower);
        band.factor().map_err(|k| {
            Error::LinAlg(format!("{k}-th leading minor not positive definite"))
        })?;
        band.write(&mut data, lower);
        store(data, ab.shape())
    })
}

/// `scipy.linalg.cho_solve_banded`: solves with the factor that [`cholesky_banded`] gave for the
/// same `lower`.
pub fn cho_solve_banded(cb: &Array, lower: bool, b: &Array) -> Result<Array> {
    let (rows, n) = band_dims(cb)?;
    let (m, nrhs) = right_hand_side(b)?;
    if m != n {
        return Err(invalid("shapes of cb and b are not compatible."));
    }
    with_field!(work_dtype(&[cb, b])?, T => {
        let data = load::<T>(cb, cb.shape())?;
        let mut x = load::<T>(b, b.shape())?;
        Band::new(&data, rows, n, lower).solve(&mut x, nrhs);
        store(x, b.shape())
    })
}

/// `scipy.linalg.solveh_banded`: solves with a Hermitian positive definite band matrix, held as
/// for [`cholesky_banded`].
pub fn solveh_banded(ab: &Array, b: &Array, lower: bool) -> Result<Array> {
    let (rows, n) = band_dims(ab)?;
    let (m, nrhs) = right_hand_side(b)?;
    if m != n {
        return Err(invalid("shapes of ab and b are not compatible."));
    }
    with_field!(work_dtype(&[ab, b])?, T => {
        let data = load::<T>(ab, ab.shape())?;
        let mut x = load::<T>(b, b.shape())?;
        let failed = |k| Error::LinAlg(format!("{k}th leading minor not positive definite"));
        if rows == 2 {
            tridiagonal(&data, n, lower, &mut x, nrhs).map_err(failed)?;
            return store(x, b.shape());
        }
        let mut band = Band::new(&data, rows, n, lower);
        band.factor().map_err(failed)?;
        band.solve(&mut x, nrhs);
        store(x, b.shape())
    })
}

/// Levinson's recursion. `a` holds the first row from its end to its second element, and then the
/// first column.
fn levinson<T: Field>(a: &[T], b: &[T]) -> Result<Vec<T>> {
    let n = b.len();
    let singular = || Error::LinAlg("Singular principal minor".into());
    let diag = a[n - 1];
    if diag == T::zero() {
        return Err(singular());
    }
    let mut x = vec![T::zero(); n];
    x[0] = b[0].over(diag);
    if n == 1 {
        return Ok(x);
    }
    let (mut g, mut h) = (vec![T::zero(); n], vec![T::zero(); n]);
    g[0] = a[n - 2].over(diag);
    h[0] = a[n].over(diag);
    for m in 1..n {
        let (mut x_num, mut x_den) = (-b[m], -diag);
        for j in 0..m {
            let back = a[n + m - j - 1];
            x_num += back * x[j];
            x_den += back * g[m - j - 1];
        }
        if x_den == T::zero() {
            return Err(singular());
        }
        x[m] = x_num.over(x_den);
        let last = x[m];
        for j in 0..m {
            x[j] -= last * g[m - j - 1];
        }
        if m == n - 1 {
            break;
        }
        let (mut g_num, mut h_num, mut g_den) = (-a[n - m - 2], -a[n + m], -diag);
        for j in 0..m {
            g_num += a[n + j - m - 1] * g[j];
            h_num += a[n + m - j - 1] * h[j];
            g_den += a[n + j - m - 1] * h[m - j - 1];
        }
        if g_den == T::zero() {
            return Err(singular());
        }
        g[m] = g_num.over(g_den);
        h[m] = h_num.over(x_den);
        let (c1, c2) = (g[m], h[m]);
        let mut k = m - 1;
        for j in 0..(m + 1) >> 1 {
            let (gj, gk, hj, hk) = (g[j], g[k], h[j], h[k]);
            g[j] = gj - c1 * hk;
            g[k] = gk - c1 * hj;
            h[j] = hj - c2 * gk;
            h[k] = hk - c2 * gj;
            k = k.wrapping_sub(1);
        }
    }
    Ok(x)
}

/// Double precision, complex if any of `arrays` is.
fn double(arrays: &[&Array]) -> DType {
    match arrays.iter().any(|a| a.dtype().is_complex()) {
        true => DType::C128,
        false => DType::F64,
    }
}

/// `scipy.linalg.solve_toeplitz`: the `x` with `toeplitz(c, r) @ x = b`, by Levinson's
/// recursion, in double precision. The first element of `r` is not read.
pub fn solve_toeplitz(c: &Array, r: &Array, b: &Array) -> Result<Array> {
    let n = length(c)?;
    let (m, nrhs) = right_hand_side(b)?;
    if length(r)? != n || m != n {
        return Err(invalid("Incompatible dimensions."));
    }
    with_field!(double(&[c, r, b]), T => {
        let (c, r) = (load::<T>(c, c.shape())?, load::<T>(r, r.shape())?);
        let b_values = load::<T>(b, b.shape())?;
        let mut out = vec![T::zero(); n * nrhs];
        if n > 0 {
            let vals: Vec<T> = r[1..].iter().rev().chain(&c).copied().collect();
            for k in 0..nrhs {
                let column: Vec<T> = (0..n).map(|i| b_values[i * nrhs + k]).collect();
                for (i, x) in levinson(&vals, &column)?.into_iter().enumerate() {
                    out[i * nrhs + k] = x;
                }
            }
        }
        store(out, b.shape())
    })
}

fn call(op: Ufunc, a: &Array, b: &Array) -> Result<Array> {
    Ok(ufunc::call(op, &[Arg::Array(a), Arg::Array(b)], None)?.array)
}

fn reshaped(a: &Array, shape: &[usize]) -> Result<Array> {
    numers::shape::reshape(a, shape, numers::Order::C, None)
}

/// `scipy.linalg.matmul_toeplitz`: `toeplitz(c, r) @ x` by FFTs, in double precision. The first
/// element of `r` is not read, and it need not be as long as `c`.
pub fn matmul_toeplitz(c: &Array, r: &Array, x: &Array) -> Result<Array> {
    let (rows, cols) = (length(c)?, length(r)?);
    let (m, nrhs) = right_hand_side(x)?;
    if m != cols {
        return Err(invalid("Incompatible dimensions."));
    }
    let dtype = double(&[c, r, x]);
    let shape: Vec<usize> = match x.ndim() {
        1 => vec![rows],
        _ => vec![rows, nrhs],
    };
    if x.is_empty() || rows == 0 {
        return Array::zeros(dtype, &shape, numers::Order::C);
    }
    // The circulant matrix that has the Toeplitz matrix in its corner.
    // Zeros between `c` and `r` bring it to a length whose transform is fast.
    let p = next_fast_len(rows + cols - 1, dtype != DType::C128);
    let back = r.flip(None)?.slice(0, 0, 1, cols - 1)?;
    let zeros = Array::zeros(dtype, &[p - (rows + cols - 1)], numers::Order::C)?;
    let column = numers::shape::concatenate(&[c, &zeros, &back], Some(0))?.astype(dtype)?;
    let x = reshaped(x, &[cols, nrhs])?.astype(dtype)?;
    let wave = |a: &Array| match dtype {
        DType::C128 => numers::fft::fft(a, Some(p), 0, Norm::Backward),
        _ => numers::fft::rfft(a, Some(p), 0, Norm::Backward),
    };
    let matrix = wave(&column)?;
    let matrix = matrix.expand_dims(&[1])?;
    let spectrum = call(Ufunc::Multiply, &matrix, &wave(&x)?)?;
    let full = match dtype {
        DType::C128 => numers::fft::ifft(&spectrum, None, 0, Norm::Backward)?,
        _ => numers::fft::irfft(&spectrum, Some(p), 0, Norm::Backward)?,
    };
    reshaped(&full.slice(0, 0, 1, rows)?.copy(numers::Order::C), &shape)
}

/// `scipy.linalg.solve_circulant`: the `x` with `circulant(c) @ x = b` along the last axes of
/// `c` and `b`, whose other axes are broadcast.
///
/// `tol` (which broadcasts with `c`) says which eigenvalues of the circulant matrix count as 0;
/// by default it is `max * n * eps`. With such, this is an error, or gives the least squares
/// solution of smallest norm if `least_squares`.
pub fn solve_circulant(
    c: &Array,
    b: &Array,
    least_squares: bool,
    tol: Option<&Array>,
) -> Result<Array> {
    let n = c.shape().last().copied().unwrap_or(0);
    if n == 0 || b.shape().last() != Some(&n) {
        return Err(invalid("Shapes of c and b are incompatible"));
    }
    let fc = numers::fft::fft(&c.astype(double(&[c]))?, None, -1, Norm::Backward)?;
    let mut values: Vec<numers::Complex<f64>> = fc.to_vec().expect("an FFT");
    let sizes: Vec<f64> = values.iter().map(|z| z.re.hypot(z.im)).collect();
    let tol = match tol {
        Some(t) => {
            let t = t.astype(DType::F64)?;
            // One value for each row of `c`, or one for every element.
            let t = if t.ndim() == 0 {
                reshaped(&t, &[1])?
            } else {
                t
            };
            t.broadcast_to(fc.shape())?
                .to_vec::<f64>()
                .expect("cast to this dtype")
        }
        None => sizes
            .chunks(n)
            .flat_map(|row| {
                let top = row.iter().fold(0.0f64, |a, &b| a.max(b));
                std::iter::repeat_n(top * n as f64 * f64::EPSILON, n)
            })
            .collect(),
    };
    let mut keep = vec![1.0; values.len()];
    for ((z, keep), (&size, &tol)) in values.iter_mut().zip(&mut keep).zip(sizes.iter().zip(&tol)) {
        if size <= tol {
            if !least_squares {
                return Err(Error::LinAlg("near singular circulant matrix.".into()));
            }
            *z = numers::Complex { re: 1.0, im: 0.0 };
            *keep = 0.0;
        }
    }
    let fc = Array::from_vec(values, fc.shape())?;
    let keep = Array::from_vec(keep, fc.shape())?;
    let fb = numers::fft::fft(&b.astype(double(&[b]))?, None, -1, Norm::Backward)?;
    let q = call(Ufunc::Multiply, &call(Ufunc::Divide, &fb, &fc)?, &keep)?;
    let x = numers::fft::ifft(&q, None, -1, Norm::Backward)?;
    if c.dtype().is_complex() || b.dtype().is_complex() {
        return Ok(x);
    }
    let real: Vec<f64> = x
        .to_vec::<numers::Complex<f64>>()
        .expect("an inverse FFT")
        .into_iter()
        .map(|z| z.re)
        .collect();
    Array::from_vec(real, x.shape())
}
