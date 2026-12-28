//! Special matrices, and what can be seen from the elements of a matrix.
//!
//! These follow the definitions, and SciPy's `_special_matrices.py` in shapes and dtypes.

use numers::index::{IndexItem, IndexValue};
use numers::stride_tricks::sliding_window_view;
use numers::ufunc::{self, Arg, Ufunc};
use numers::{Array, DType, Error, Order, Result, broadcast_shapes, promote_types};

use super::{dims, invalid, length};
use crate::field::{Field, load, store, with_field, work_dtype};
use crate::special::binom;

/// The `rows` by `cols` matrix with the elements `at(i, j)` of the vector `values`.
fn gather(
    values: &Array,
    rows: usize,
    cols: usize,
    at: impl Fn(usize, usize) -> usize,
) -> Result<Array> {
    let mut indices = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        indices.extend((0..cols).map(|j| at(i, j) as i64));
    }
    values.take(&Array::from_vec(indices, &[rows, cols])?, None)
}

/// The matrix whose `rows` rows are the `len` elements of `values` from 0, 1, ... on, the first of
/// them last if `back`.
fn windows(values: &Array, rows: usize, len: usize, back: bool) -> Result<Array> {
    if rows == 0 || len == 0 {
        return Array::zeros(values.dtype(), &[rows, len], Order::C);
    }
    let all = sliding_window_view(values, &[len as isize], None)?;
    let (start, step) = if back { (rows - 1, -1) } else { (0, 1) };
    all.slice(0, start, step, rows)?.try_copy(Order::C)
}

/// `a` and `b` in one vector, of the dtype that holds both.
fn joined(a: &Array, b: &Array) -> Result<Array> {
    numers::shape::concatenate(&[a, b], Some(0))
}

/// The elements of a vector but the first.
fn tail(a: &Array) -> Result<Array> {
    let n = length(a)?;
    a.slice(0, n.min(1), 1, n.saturating_sub(1))
}

fn one_more(a: &Array, dtype: DType) -> Result<Array> {
    joined(a, &Array::zeros(dtype, &[1], Order::C)?)
}

fn call(op: Ufunc, args: &[&Array]) -> Result<Array> {
    let args: Vec<Arg> = args.iter().map(|a| Arg::Array(a)).collect();
    Ok(ufunc::call(op, &args, None)?.array)
}

/// `scipy.linalg.toeplitz`: the matrix with constant diagonals, the first column `c` and the
/// first row `r`, whose first element is not read.
pub fn toeplitz(c: &Array, r: &Array) -> Result<Array> {
    let (m, n) = (length(c)?, length(r)?);
    let values = joined(&c.flip(None)?, &tail(r)?)?;
    windows(&values, m, n, true)
}

/// `scipy.linalg.hankel`: the matrix with constant anti-diagonals, the first column `c` and the
/// last row `r`, whose first element is not read.
pub fn hankel(c: &Array, r: &Array) -> Result<Array> {
    let (m, n) = (length(c)?, length(r)?);
    let values = joined(c, &tail(r)?)?;
    windows(&values, m, n, false)
}

/// `scipy.linalg.circulant`: the matrix whose columns are `c`, rotated down by one more each.
pub fn circulant(c: &Array) -> Result<Array> {
    let n = length(c)?;
    let back = c.flip(None)?;
    windows(&joined(&back, &back)?, n, n, true)
}

/// What the rows of a [`convolution_matrix`] cover, as the modes of a convolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConvolutionMode {
    /// Every overlap.
    #[default]
    Full,
    /// As many as the longer of the two, around the middle.
    Same,
    /// Complete overlaps only.
    Valid,
}

/// `scipy.linalg.convolution_matrix`: the matrix `m` with `m @ x = convolve(a, x)` for vectors
/// `x` of length `n`.
pub fn convolution_matrix(a: &Array, n: usize, mode: ConvolutionMode) -> Result<Array> {
    let len = length(a)?;
    if n == 0 || len == 0 {
        return Err(invalid("a and n must not be empty"));
    }
    let (short, long) = (len.min(n), len.max(n));
    let (rows, shift) = match mode {
        ConvolutionMode::Full => (len + n - 1, 0),
        ConvolutionMode::Same => (long, (short - 1) / 2),
        ConvolutionMode::Valid => (long - short + 1, short - 1),
    };
    let values = one_more(a, a.dtype())?;
    gather(&values, rows, n, |i, j| match (i + shift).checked_sub(j) {
        Some(k) if k < len => k,
        _ => len,
    })
}

/// `scipy.linalg.leslie`: the matrix with the first row `f` and `s` below the diagonal.
pub fn leslie(f: &Array, s: &Array) -> Result<Array> {
    let (n, below) = (length(f)?, length(s)?);
    if n != below + 1 {
        return Err(invalid(
            "Incorrect lengths for f and s. The length of s along the last axis must be one \
             less than the length of f.",
        ));
    }
    if below == 0 {
        return Err(invalid("The length of s must be at least 1."));
    }
    let values = joined(f, s)?;
    let values = one_more(&values, values.dtype())?;
    gather(&values, n, n, |i, j| match i {
        0 => j,
        _ if j == i - 1 => n + j,
        _ => 2 * n - 1,
    })
}

/// `scipy.linalg.block_diag`: the arrays along the diagonal of a matrix that is 0 elsewhere.
/// Arrays with more than two axes are stacks of matrices, and their leading axes are broadcast.
pub fn block_diag(arrays: &[&Array]) -> Result<Array> {
    let arrays = arrays
        .iter()
        .map(|a| numers::shape::atleast_2d(a))
        .collect::<Result<Vec<_>>>()?;
    let mut batch: Vec<usize> = Vec::new();
    let mut dtype = None;
    let (mut rows, mut cols) = (0, 0);
    for a in &arrays {
        let (lead, core) = a.shape().split_at(a.ndim() - 2);
        batch = broadcast_shapes(&batch, lead)?.to_vec();
        dtype = Some(match dtype {
            None => a.dtype(),
            Some(d) => promote_types(d, a.dtype())?,
        });
        rows += core[0];
        cols += core[1];
    }
    let dtype = dtype.unwrap_or(DType::F64);
    let mut out = Array::zeros(dtype, &[&batch[..], &[rows, cols]].concat(), Order::C)?;
    let (mut r, mut c) = (0, 0);
    for a in &arrays {
        let (m, n) = (a.shape()[a.ndim() - 2], a.shape()[a.ndim() - 1]);
        if m > 0 && n > 0 {
            let range = |from: usize, len: usize| IndexItem::Slice {
                start: Some(from as isize),
                stop: Some((from + len) as isize),
                step: None,
            };
            let mut key = vec![range(0, 0); batch.len()];
            for (k, &size) in key.iter_mut().zip(&batch) {
                *k = range(0, size);
            }
            key.extend([range(r, m), range(c, n)]);
            out.set(&key, IndexValue::Array(a))?;
        }
        r += m;
        c += n;
    }
    Ok(out)
}

/// `scipy.linalg.companion`: the matrix whose eigenvalues are the roots of the polynomial with
/// the coefficients `a`, highest first.
pub fn companion(a: &Array) -> Result<Array> {
    let n = length(a)?;
    if n < 2 {
        return Err(invalid(
            "The length of `a` along the last axis must be at least 2.",
        ));
    }
    with_field!(work_dtype(&[a])?, T => {
        let a = load::<T>(a, a.shape())?;
        if a[0] == T::zero() {
            return Err(invalid(
                "The first coefficient(s) of `a` (i.e. elements of `a[..., 0]`) must not be zero.",
            ));
        }
        let n = n - 1;
        let mut out = vec![T::zero(); n * n];
        for (x, &c) in out.iter_mut().zip(&a[1..]) {
            *x = -c.over(a[0]);
        }
        for i in 1..n {
            out[i * n + i - 1] = T::one();
        }
        store(out, &[n, n])
    })
}

/// `scipy.linalg.fiedler_companion`: the pentadiagonal matrix with the eigenvalues of
/// [`companion`]. `a` must have at least 2 coefficients.
pub fn fiedler_companion(a: &Array) -> Result<Array> {
    let size = length(a)?;
    if size < 2 {
        return Err(invalid("a must have at least 2 elements"));
    }
    with_field!(work_dtype(&[a])?, T => {
        let a = load::<T>(a, a.shape())?;
        let n = size - 1;
        if n == 1 {
            return store(vec![-a[1].over(a[0])], &[1, 1]);
        }
        if a[0] == T::zero() {
            return Err(invalid("Leading coefficient is zero."));
        }
        let a: Vec<T> = a.iter().map(|x| x.over(a[0])).collect();
        let mut c = vec![T::zero(); n * n];
        // Two diagonals on each side, each with every other element.
        for i in (3..n).step_by(2) {
            c[i * n + i - 2] = T::one();
        }
        for i in (2..n).step_by(2) {
            c[i * n + i - 1] = -a[i + 1];
        }
        for i in (0..n - 2).step_by(2) {
            c[i * n + i + 2] = T::one();
        }
        for i in (0..n - 1).step_by(2) {
            c[i * n + i + 1] = -a[i + 2];
        }
        c[0] = -a[1];
        c[n] = T::one();
        store(c, &[n, n])
    })
}

/// `scipy.linalg.hadamard`: Sylvester's matrix of 1 and -1 (`int64`), of order `n`, a power of 2.
pub fn hadamard(n: usize) -> Result<Array> {
    if !n.is_power_of_two() {
        return Err(invalid(
            "n must be a positive integer, and n must be a power of 2",
        ));
    }
    real(n, n, |i, j| 1 - 2 * i64::from((i & j).count_ones() & 1))
}

/// The matrix with the elements `f(i, j)`.
fn real<T: numers::dtype::Item>(
    rows: usize,
    cols: usize,
    f: impl Fn(usize, usize) -> T,
) -> Result<Array> {
    let size = rows
        .checked_mul(cols)
        .filter(|&s| s <= isize::MAX as usize / 16)
        .ok_or_else(|| Error::Value("the matrix is too large".into()))?;
    let mut out = Vec::new();
    out.try_reserve_exact(size)
        .map_err(|_| Error::Value("the matrix is too large".into()))?;
    for i in 0..rows {
        out.extend((0..cols).map(|j| f(i, j)));
    }
    Array::from_vec(out, &[rows, cols])
}

/// `scipy.linalg.helmert`: the Helmert matrix of order `n`, without its first row unless `full`.
pub fn helmert(n: usize, full: bool) -> Result<Array> {
    let skip = usize::from(!full);
    real(n.saturating_sub(skip), n, |i, j| {
        let i = i + skip;
        if i == 0 {
            return 1.0 / (n as f64).sqrt();
        }
        let scale = ((i * (i + 1)) as f64).sqrt();
        match j.cmp(&i) {
            std::cmp::Ordering::Less => 1.0 / scale,
            std::cmp::Ordering::Equal => -(i as f64) / scale,
            std::cmp::Ordering::Greater => 0.0,
        }
    })
}

/// `scipy.linalg.hilbert`: the matrix of `1 / (1 + i + j)`.
pub fn hilbert(n: usize) -> Result<Array> {
    let values: Vec<f64> = (1..2 * n).map(|i| 1.0 / i as f64).collect();
    let len = values.len();
    windows(&Array::from_vec(values, &[len])?, n, n, false)
}

/// `scipy.linalg.invhilbert`: the inverse of the [`hilbert`] matrix, in `int64` if `exact`,
/// which holds it up to order 14.
pub fn invhilbert(n: usize, exact: bool) -> Result<Array> {
    let sign = |s: usize| if s.is_multiple_of(2) { 1 } else { -1 };
    if exact {
        if n > 14 {
            return Err(Error::NotImplemented(
                "invhilbert(exact=True) of an order above 14 needs integers beyond int64",
            ));
        }
        return real(n, n, |i, j| {
            let (s, c) = (i + j, |a, b| comb(a, b) as i64);
            sign(s) * (s as i64 + 1) * c(n + i, n - j - 1) * c(n + j, n - i - 1) * c(s, i).pow(2)
        });
    }
    real(n, n, |i, j| {
        // SciPy fills the lower triangle and mirrors it.
        let (i, j) = (i.max(j), i.min(j));
        let (s, c) = (i + j, |a: usize, b: usize| binom(a as f64, b as f64));
        (sign(s) * (s as i64 + 1)) as f64
            * c(n + i, n - j - 1)
            * c(n + j, n - i - 1)
            * c(s, i).powi(2)
    })
}

/// The binomial coefficient, for results that `i128` holds.
fn comb(n: usize, k: usize) -> i128 {
    if k > n {
        return 0;
    }
    (0..k.min(n - k)).fold(1, |c, i| c * (n - i) as i128 / (i + 1) as i128)
}

/// Which Pascal matrix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PascalKind {
    /// The product of the two triangles.
    #[default]
    Symmetric,
    Lower,
    Upper,
}

const TOO_LARGE: Error =
    Error::NotImplemented("exact=True of this order needs integers beyond 64 bits");

/// `scipy.linalg.pascal`: the matrix of binomial coefficients, in `uint64` if `exact`, else in
/// `float64`.
pub fn pascal(n: usize, kind: PascalKind, exact: bool) -> Result<Array> {
    let at = |i: usize, j: usize| match kind {
        PascalKind::Symmetric => (i + j, j),
        PascalKind::Lower => (i, j),
        PascalKind::Upper => (j, i),
    };
    if exact {
        // The largest element: C(2n - 2, n - 1) or C(n - 1, (n - 1) / 2).
        let limit = if kind == PascalKind::Symmetric {
            34
        } else {
            68
        };
        if n > limit {
            return Err(TOO_LARGE);
        }
        return real(n, n, |i, j| {
            let (a, b) = at(i, j);
            comb(a, b) as u64
        });
    }
    let c = |a: usize, b: usize| {
        if b > a {
            0.0
        } else {
            binom(a as f64, b as f64)
        }
    };
    real(n, n, |i, j| match kind {
        PascalKind::Symmetric => (0..=i.min(j)).map(|k| c(i, k) * c(j, k)).sum::<f64>(),
        _ => {
            let (a, b) = at(i, j);
            c(a, b)
        }
    })
}

/// `scipy.linalg.invpascal`: the inverse of the [`pascal`] matrix, in `int64` if `exact`, else
/// in `float64`.
pub fn invpascal(n: usize, kind: PascalKind, exact: bool) -> Result<Array> {
    if exact {
        let limit = if kind == PascalKind::Symmetric {
            34
        } else {
            67
        };
        if n > limit {
            return Err(TOO_LARGE);
        }
    }
    let sign = |s: usize| if s.is_multiple_of(2) { 1i8 } else { -1 };
    if kind == PascalKind::Symmetric {
        let at = |i: usize, j: usize| (i.max(j), i.min(j));
        if exact {
            return real(n, n, |i, j| {
                let (i, j) = at(i, j);
                let v: i128 = (0..n - i)
                    .map(|k| comb(i + k, k) * comb(i + k, i + k - j))
                    .sum();
                (i128::from(sign(i - j)) * v) as i64
            });
        }
        return real(n, n, |i, j| {
            let (i, j) = at(i, j);
            let c = |a: usize, b: usize| binom(a as f64, b as f64);
            let v: f64 = (0..n - i).map(|k| c(i + k, k) * c(i + k, i + k - j)).sum();
            f64::from(sign(i - j)) * v
        });
    }
    let upper = kind == PascalKind::Upper;
    let at = |i, j| if upper { (j, i) } else { (i, j) };
    if exact {
        return real(n, n, |i, j| {
            let (a, b) = at(i, j);
            i64::from(sign(i + j)) * comb(a, b) as i64
        });
    }
    real(n, n, |i, j| {
        let (a, b) = at(i, j);
        let c = if b > a {
            0.0
        } else {
            binom(a as f64, b as f64)
        };
        f64::from(sign(i + j)) * c
    })
}

/// How [`dft`] is scaled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DftScale {
    #[default]
    None,
    /// By `1 / sqrt(n)`, which makes the matrix unitary.
    SqrtN,
    /// By `1 / n`.
    N,
}

/// `scipy.linalg.dft`: the matrix of the discrete Fourier transform.
pub fn dft(n: usize, scale: DftScale) -> Result<Array> {
    let scale = match scale {
        DftScale::None => 1.0,
        DftScale::SqrtN => 1.0 / (n as f64).sqrt(),
        DftScale::N => 1.0 / n as f64,
    };
    real(n, n, |i, j| {
        // The exponent modulo n, so that large products lose nothing.
        let k = (i * j) % n.max(1);
        let (sin, cos) = (-2.0 * std::f64::consts::PI * k as f64 / n as f64).sin_cos();
        numers::Complex {
            re: cos * scale,
            im: sin * scale,
        }
    })
}

/// `scipy.linalg.fiedler`: the matrix of `|a[i] - a[j]|`. Leading axes of `a` stack matrices.
pub fn fiedler(a: &Array) -> Result<Array> {
    let a = numers::shape::atleast_1d(a)?;
    match a.len() {
        0 => return Array::zeros(DType::F64, &[0, 0], Order::C),
        1 => return Array::zeros(DType::F64, &[1, 1], Order::C),
        _ => {}
    }
    let d = call(
        Ufunc::Subtract,
        &[&a.expand_dims(&[-1])?, &a.expand_dims(&[-2])?],
    )?;
    call(Ufunc::Absolute, &[&d])
}

/// `scipy.linalg.khatri_rao`: the Kronecker products of the columns of `a` and `b`.
pub fn khatri_rao(a: &Array, b: &Array) -> Result<Array> {
    let ((m, k), (p, l)) = (dims(a)?, dims(b)?);
    if k != l {
        return Err(invalid(
            "The number of columns for both arrays should be equal.",
        ));
    }
    if a.is_empty() || b.is_empty() {
        return Array::zeros(a.dtype(), &[m * p, k], Order::C);
    }
    let c = call(
        Ufunc::Multiply,
        &[&a.expand_dims(&[1])?, &b.expand_dims(&[0])?],
    )?;
    numers::shape::reshape(&c, &[m * p, k], Order::C, None)
}

/// `S @ a` for the sketching matrix `S` with `rows` rows and, in column `i`, `signs[i]` in row
/// `targets[i]`: the Clarkson-Woodruff transform. `a` is a matrix.
pub fn count_sketch(a: &Array, targets: &Array, signs: &Array, rows: usize) -> Result<Array> {
    let (m, n) = dims(a)?;
    if length(targets)? != m || length(signs)? != m {
        return Err(invalid(
            "targets and signs need an element for each row of a",
        ));
    }
    let targets: Vec<i64> = targets
        .astype(DType::I64)?
        .to_vec()
        .expect("cast to this dtype");
    let signs: Vec<i64> = signs
        .astype(DType::I64)?
        .to_vec()
        .expect("cast to this dtype");
    with_field!(work_dtype(&[a])?, T => {
        let a = load::<T>(a, a.shape())?;
        let mut out = vec![T::zero(); rows * n];
        for (i, (&to, &sign)) in targets.iter().zip(&signs).enumerate() {
            let to = usize::try_from(to)
                .ok()
                .filter(|&t| t < rows)
                .ok_or_else(|| invalid("targets must be rows of the result"))?;
            let sign = T::parts(sign as f64, 0.0);
            for (x, &v) in out[to * n..][..n].iter_mut().zip(&a[i * n..][..n]) {
                *x += sign * v;
            }
        }
        store(out, &[rows, n])
    })
}

/// `scipy.linalg.bandwidth`: how far below and above the diagonal of a matrix the last element
/// that is not 0 lies.
pub fn bandwidth(a: &Array) -> Result<(usize, usize)> {
    let (m, n) = dims(a)?;
    with_field!(work_dtype(&[a])?, T => {
        type Item = <T as Field>::Item;
        if let Some(v) = a.as_slice::<Item>() {
            return Ok(widths(v, m, n));
        }
        // A matrix in column-major order is its transpose in row-major order.
        if let Some(v) = a.t().as_slice::<Item>() {
            let (up, low) = widths(v, n, m);
            return Ok((low, up));
        }
        let v = load::<T>(a, a.shape())?;
        Ok(widths(&v.into_iter().map(T::item).collect::<Vec<_>>(), m, n))
    })
}

/// The bandwidths of a row-major matrix, looking from its corners inward.
fn widths<T: Copy + PartialEq + Default>(v: &[T], m: usize, n: usize) -> (usize, usize) {
    let zero = T::default();
    let (mut low, mut up) = (0, 0);
    for i in (1..m).rev() {
        let end = n.min(i.saturating_sub(low));
        if let Some(j) = (0..end).find(|&j| v[i * n + j] != zero) {
            low = i - j;
        }
    }
    for i in 0..m {
        if let Some(j) = (n.min(i + up + 1)..n).rev().find(|&j| v[i * n + j] != zero) {
            up = j - i;
        }
    }
    (low, up)
}

/// Whether the square matrix `a` equals `b`, to within `atol + rtol * |b|` if either is given
/// and `a` does not hold integers.
fn close(a: &Array, b: &Array, atol: f64, rtol: f64) -> Result<bool> {
    if (atol != 0.0 || rtol != 0.0) && !a.dtype().is_integer() {
        let load = |x: &Array| -> Result<Vec<numers::Complex<f64>>> {
            Ok(x.astype(DType::C128)?.to_vec().expect("cast to this dtype"))
        };
        return Ok(load(a)?.iter().zip(&load(b)?).all(|(x, y)| {
            let near = (x.re - y.re).hypot(x.im - y.im) <= atol + rtol * y.re.hypot(y.im);
            (x.re == y.re && x.im == y.im) || (near && y.re.is_finite() && y.im.is_finite())
        }));
    }
    let same = call(Ufunc::Equal, &[a, b])?;
    Ok(same.count_nonzero()? == same.shape().iter().product())
}

fn square(a: &Array) -> Result<()> {
    let (m, n) = dims(a)?;
    match m == n {
        true => Ok(()),
        false => Err(invalid("Input array must be square.")),
    }
}

/// `scipy.linalg.issymmetric`: whether a square matrix equals its transpose.
pub fn issymmetric(a: &Array, atol: f64, rtol: f64) -> Result<bool> {
    square(a)?;
    close(a, &a.t(), atol, rtol)
}

/// `scipy.linalg.ishermitian`: whether a square matrix equals its conjugate transpose.
pub fn ishermitian(a: &Array, atol: f64, rtol: f64) -> Result<bool> {
    square(a)?;
    if a.dtype().is_complex() {
        close(a, &call(Ufunc::Conjugate, &[&a.t()])?, atol, rtol)
    } else {
        close(a, &a.t(), atol, rtol)
    }
}
