//! Running filters along an axis: `lfilter`, `sosfilt`, their initial states, filtering forwards
//! and backwards, and `decimate`.

use numers::{Array, DType, Result};

use super::super::base::{Extension, Padding, Taps};
use super::super::base::{axis_of, from_rows, low_pass, resample_poly, rows, upfirdn};
use super::super::windows::{Window, get_window};
use super::design::{Band, Family, iirfilter, zpk2sos};
use super::{cast, precision_of, size, value};
use crate::field::{Field, load, store, with_field, work_dtype};

/// Divides `b` and `a` by `a[0]` and pads them to the same length.
fn coefficients<T: Field>(b: &Array, a: &Array) -> Result<(Vec<T>, Vec<T>)> {
    for (name, c) in [("b", b), ("a", a)] {
        if c.ndim() > 1 || size(c) == 0 {
            return Err(value(format!("{name} must be a non-empty 1-D array")));
        }
    }
    let mut b = load::<T>(b, &[size(b)])?;
    let mut a = load::<T>(a, &[size(a)])?;
    let a0 = a[0];
    if a0 == T::zero() && a.len() > 1 {
        return Err(value(
            "BUG: filter coefficient a[0] == 0 not supported yet".into(),
        ));
    }
    b.iter_mut().for_each(|x| *x = x.over(a0));
    a.iter_mut().for_each(|x| *x = x.over(a0));
    let n = a.len().max(b.len());
    a.resize(n, T::zero());
    b.resize(n, T::zero());
    Ok((b, a))
}

/// Direct form II transposed over `x` in place, with the state `z`.
fn df2t<T: Field>(b: &[T], a: &[T], x: &mut [T], z: &mut [T]) {
    let k = z.len();
    for x in x {
        let input = *x;
        if k == 0 {
            *x = b[0] * input;
            continue;
        }
        let y = z[0] + b[0] * input;
        for i in 0..k - 1 {
            z[i] = z[i + 1] + b[i + 1] * input - a[i + 1] * y;
        }
        z[k - 1] = b[k] * input - a[k] * y;
        *x = y;
    }
}

/// [`df2t`] of a filter without feedback: the same sums, for many outputs at once.
fn fir<T: Field>(b: &[T], x: &mut [T], z: &mut [T]) {
    let k = z.len();
    let mut sums = Vec::new();
    for x in x.chunks_mut(1024.max(k)) {
        sums.clear();
        sums.extend_from_slice(z);
        sums.resize(k + x.len(), T::zero());
        crate::par::simd(|| {
            for (j, &b) in b.iter().enumerate().rev() {
                let sums = sums[j..].iter_mut().zip(&*x);
                sums.for_each(|(s, &x)| *s += b * x);
            }
        });
        x.copy_from_slice(&sums[..x.len()]);
        z.copy_from_slice(&sums[x.len()..]);
    }
}

/// The number of runs along `axis` of an array of `shape`, and the shape with that axis last and of
/// length `len`.
fn lanes(shape: &[usize], axis: usize, len: usize) -> (usize, Vec<usize>) {
    let mut last: Vec<usize> = shape.to_vec();
    last.remove(axis);
    let count = last.iter().product();
    last.push(len);
    (count, last)
}

/// The initial state of `count` runs, from `zi` of the shape of `x` with `order` along `axis`;
/// other dimensions of length 1 are broadcast.
fn state<T: Field>(zi: Option<&Array>, x: &[usize], axis: usize, order: usize) -> Result<Vec<T>> {
    let (count, _) = lanes(x, axis, order);
    let Some(zi) = zi else {
        return Ok(vec![T::zero(); count * order]);
    };
    let mut shape = x.to_vec();
    shape[axis] = order;
    let fits = zi.ndim() == x.len()
        && zi
            .shape()
            .iter()
            .zip(&shape)
            .enumerate()
            .all(|(i, (&have, &want))| have == want || (i != axis && have == 1));
    if !fits {
        return Err(value(format!(
            "Unexpected shape for zi: expected {shape:?}, found {:?}.",
            zi.shape()
        )));
    }
    Ok(rows::<T>(&zi.broadcast_to(&shape)?, axis)?.0)
}

/// `scipy.signal.lfilter`: the output of the filter with numerator `b` and denominator `a` along
/// `axis` of `x`, and the state at the end, which continues the filtering as the `zi` of the next
/// call. `zi` has the shape of `x` with `max(len(a), len(b)) - 1` along `axis`; without it the
/// filter starts at rest.
pub fn lfilter(
    b: &Array,
    a: &Array,
    x: &Array,
    axis: isize,
    zi: Option<&Array>,
) -> Result<(Array, Array)> {
    let mut arrays = vec![b, a, x];
    arrays.extend(zi);
    let dtype = work_dtype(&arrays)?;
    if x.ndim() == 0 {
        return Err(value("x must be at least 1-D".into()));
    }
    let axis = axis_of(axis, x.ndim())?;
    let feedback = size(a) > 1;
    with_field!(dtype, T => {
        let (b, a) = coefficients::<T>(b, a)?;
        let order = b.len() - 1;
        let len = x.shape()[axis];
        let (mut data, shape) = rows::<T>(x, axis)?;
        let (count, z_shape) = lanes(x.shape(), axis, order);
        let mut z = state::<T>(zi, x.shape(), axis, order)?;
        for i in 0..count {
            let (x, z) = (&mut data[i * len..][..len], &mut z[i * order..][..order]);
            // A NaN in the signal stays in the output of a longer `a`, even of zeros, as in SciPy.
            if feedback { df2t(&b, &a, x, z) } else { fir(&b, x, z) }
        }
        Ok((from_rows(data, &shape, axis)?, from_rows(z, &z_shape, axis)?))
    })
}

/// `scipy.signal.lfiltic`: the state of [`lfilter`] after the outputs `y` and the inputs `x`,
/// latest first. Missing ones are 0.
pub fn lfiltic(b: &Array, a: &Array, y: &Array, x: Option<&Array>) -> Result<Array> {
    let mut arrays = vec![b, a, y];
    arrays.extend(x);
    let dtype = work_dtype(&arrays)?;
    with_field!(dtype, T => {
        let flat = |v: &Array| load::<T>(v, &[size(v)]);
        let (b, a) = (flat(b)?, flat(a)?);
        let Some(&a0) = a.first() else {
            return Err(value("There must be at least one `a` coefficient.".into()));
        };
        let (n, m) = (a.len() - 1, b.len().saturating_sub(1));
        let mut y = flat(y)?;
        y.resize(y.len().max(n), T::zero());
        let mut x = match x {
            Some(x) => flat(x)?,
            None => Vec::new(),
        };
        x.resize(x.len().max(m), T::zero());
        let mut zi = vec![T::zero(); n.max(m)];
        for k in 0..m {
            for (b, x) in b[k + 1..].iter().zip(&x) {
                zi[k] += *b * *x;
            }
        }
        for k in 0..n {
            for (a, y) in a[k + 1..].iter().zip(&y) {
                zi[k] -= *a * *y;
            }
        }
        if a0 != T::one() {
            if a0 == T::zero() {
                return Err(value("First `a` filter coefficient must be non-zero.".into()));
            }
            zi.iter_mut().for_each(|z| *z = z.over(a0));
        }
        let len = zi.len();
        store(zi, &[len])
    })
}

/// The state of a filter whose output for an input of ones is already at its limit.
fn steady<T: Field>(b: &[T], a: &[T]) -> Result<Vec<T>> {
    let sum = |v: &[T]| v.iter().fold(T::zero(), |s, &x| s + x);
    let sum_a = sum(a);
    if sum_a == T::zero() {
        return Err(value(
            "Filter not stable due to sum(a) == 0, i.e., having a pole at z = 1!".into(),
        ));
    }
    let limit = sum(b).over(sum_a);
    let mut zi = vec![T::zero(); b.len() - 1];
    let mut acc = T::zero();
    for i in (0..zi.len()).rev() {
        acc += b[i + 1] - limit * a[i + 1];
        zi[i] = acc;
    }
    Ok(zi)
}

/// `scipy.signal.lfilter_zi`: the state of [`lfilter`] in the steady response to a step.
pub fn lfilter_zi(b: &Array, a: &Array) -> Result<Array> {
    with_field!(work_dtype(&[b, a])?, T => {
        if size(a) > 0 && load::<T>(a, &[size(a)])?[0] == T::zero() {
            return Err(value("First coefficient of parameter `a` must be non-zero!".into()));
        }
        let (b, a) = coefficients::<T>(b, a)?;
        let zi = steady(&b, &a)?;
        let n = zi.len();
        store(zi, &[n])
    })
}

/// The sections of `sos`, `(n, 6)`.
fn sections<T: Field>(sos: &Array) -> Result<Vec<T>> {
    let [n, 6] = *sos.shape() else {
        return Err(value("sos array must be shape (n_sections, 6)".into()));
    };
    let s = load::<T>(sos, &[n, 6])?;
    if s.as_chunks::<6>().0.iter().any(|s| s[3] != T::one()) {
        return Err(value("sos[:, 3] should be all ones".into()));
    }
    Ok(s)
}

fn sos_steady<T: Field>(s: &[T]) -> Result<Vec<T>> {
    let mut zi = Vec::with_capacity(s.len() / 3);
    let mut scale = T::one();
    for s in s.as_chunks::<6>().0 {
        if s[3] == T::zero() {
            return Err(value(
                "First coefficient of parameter `a` must be non-zero!".into(),
            ));
        }
        // By the first coefficient of `a`, as `lfilter_zi` does.
        let s: Vec<T> = s.iter().map(|x| x.over(s[3])).collect();
        let (b, a) = s.split_at(3);
        zi.extend(steady(b, a)?.into_iter().map(|z| z * scale));
        scale = (b[0] + b[1] + b[2]).over(a[0] + a[1] + a[2]) * scale;
    }
    Ok(zi)
}

/// `scipy.signal.sosfilt_zi`: the state of [`sosfilt`] in the steady response to a step,
/// `(n_sections, 2)`.
pub fn sosfilt_zi(sos: &Array) -> Result<Array> {
    with_field!(work_dtype(&[sos])?, T => {
        let [n, 6] = *sos.shape() else {
            return Err(value("sos must be shape (n_sections, 6)".into()));
        };
        store(sos_steady(&load::<T>(sos, &[n, 6])?)?, &[n, 2])
    })
}

/// `scipy.signal.sosfilt`: `x` through the second-order sections `sos`, `(n, 6)` as
/// `[b0, b1, b2, 1, a1, a2]`, along `axis`, and the state at the end. `zi` and the state have the
/// shape `(n,) + x.shape` with 2 along `axis`.
pub fn sosfilt(sos: &Array, x: &Array, axis: isize, zi: Option<&Array>) -> Result<(Array, Array)> {
    let mut arrays = vec![sos, x];
    arrays.extend(zi);
    let dtype = work_dtype(&arrays)?;
    if x.ndim() == 0 {
        return Err(value("x must be at least 1-D".into()));
    }
    let axis = axis_of(axis, x.ndim())?;
    with_field!(dtype, T => {
        let s = sections::<T>(sos)?;
        let n = s.len() / 6;
        let len = x.shape()[axis];
        let (mut data, shape) = rows::<T>(x, axis)?;
        let (count, _) = lanes(x.shape(), axis, 2);
        let mut z_shape = x.shape().to_vec();
        z_shape[axis] = 2;
        z_shape.insert(0, n);
        // The states of the sections come first in `z`, and the lanes in the loop.
        let mut z = match zi {
            Some(zi) if zi.shape() == z_shape => rows::<T>(zi, axis + 1)?.0,
            Some(zi) => {
                return Err(value(format!(
                    "Invalid zi shape. With axis={axis}, an input with shape {:?}, and an sos array \
                     with {n} sections, zi must have shape {z_shape:?}, got {:?}.",
                    x.shape(),
                    zi.shape()
                )));
            }
            None => vec![T::zero(); n * count * 2],
        };
        for lane in 0..count {
            let x = &mut data[lane * len..][..len];
            for (j, s) in s.as_chunks::<6>().0.iter().enumerate() {
                let at = (j * count + lane) * 2;
                let (mut z0, mut z1) = (z[at], z[at + 1]);
                for v in x.iter_mut() {
                    let input = *v;
                    let y = s[0] * input + z0;
                    z0 = s[1] * input - s[4] * y + z1;
                    z1 = s[2] * input - s[5] * y;
                    *v = y;
                }
                (z[at], z[at + 1]) = (z0, z1);
            }
        }
        let mut last = z_shape.clone();
        last.remove(axis + 1);
        last.push(2);
        Ok((from_rows(data, &shape, axis)?, from_rows(z, &last, axis + 1)?))
    })
}

/// How [`filtfilt`] and [`sosfiltfilt`] extend a signal before filtering it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pad {
    /// Mirrored through the value at the end.
    Odd,
    /// Mirrored.
    Even,
    /// The value at the end.
    Constant,
}

/// Every run of `len` elements of `x` with `edge` more at both ends.
fn pad<T: Field>(x: &[T], len: usize, count: usize, edge: usize, how: Pad) -> Vec<T> {
    let mut out = Vec::with_capacity(count * (len + 2 * edge));
    let two = T::parts(2.0, 0.0);
    for i in 0..count {
        let x = &x[i * len..][..len];
        let (first, last) = (x[0], x[len - 1]);
        let beyond = |inside: T, end: T| match how {
            Pad::Odd => two * end - inside,
            Pad::Even => inside,
            Pad::Constant => end,
        };
        out.extend((1..=edge).rev().map(|k| beyond(x[k.min(len - 1)], first)));
        out.extend_from_slice(x);
        out.extend((1..=edge).map(|k| beyond(x[len - 1 - k.min(len - 1)], last)));
    }
    out
}

/// `padlen`, and that the signal is longer than it.
fn edge_of(how: Option<Pad>, padlen: Option<usize>, ntaps: usize, len: usize) -> Result<usize> {
    let edge = match how {
        None => 0,
        Some(_) => padlen.unwrap_or(ntaps * 3),
    };
    if len <= edge {
        return Err(value(format!(
            "The length of the input vector x must be greater than padlen, which is {edge}."
        )));
    }
    Ok(edge)
}

/// Pads the runs, runs `filter` forwards and backwards over each, from the state `zi` times its
/// first value, and cuts the padding off again.
fn both_ways<T: Field>(
    data: &[T],
    len: usize,
    count: usize,
    edge: usize,
    how: Option<Pad>,
    zi: &[T],
    mut filter: impl FnMut(&mut [T], &mut [T]),
) -> Vec<T> {
    let mut ext = match how {
        Some(how) if edge > 0 => pad(data, len, count, edge, how),
        _ => data.to_vec(),
    };
    let long = len + 2 * edge;
    let mut z = vec![T::zero(); zi.len()];
    let mut out = Vec::with_capacity(count * len);
    for run in ext.chunks_exact_mut(long) {
        for _ in 0..2 {
            let first = run[0];
            z.iter_mut().zip(zi).for_each(|(z, &zi)| *z = zi * first);
            filter(run, &mut z);
            run.reverse();
        }
        out.extend_from_slice(&run[edge..edge + len]);
    }
    out
}

/// `scipy.signal.filtfilt` with `method="pad"`: `x` filtered forwards and backwards, which keeps
/// its phase. `pad` extends the signal first, by `padlen` elements, by default three times the
/// number of coefficients.
pub fn filtfilt(
    b: &Array,
    a: &Array,
    x: &Array,
    axis: isize,
    pad: Option<Pad>,
    padlen: Option<usize>,
) -> Result<Array> {
    let dtype = work_dtype(&[b, a, x])?;
    if x.ndim() == 0 {
        return Err(value("x must be at least 1-D".into()));
    }
    let axis = axis_of(axis, x.ndim())?;
    let len = x.shape()[axis];
    let edge = edge_of(pad, padlen, size(a).max(size(b)), len)?;
    with_field!(dtype, T => {
        let (b, a) = coefficients::<T>(b, a)?;
        let zi = steady(&b, &a)?;
        let (data, shape) = rows::<T>(x, axis)?;
        let (count, _) = lanes(x.shape(), axis, len);
        let out = both_ways(&data, len, count, edge, pad, &zi, |x, z| df2t(&b, &a, x, z));
        from_rows(out, &shape, axis)
    })
}

/// `scipy.signal.sosfiltfilt`: as [`filtfilt`], with second-order sections.
pub fn sosfiltfilt(
    sos: &Array,
    x: &Array,
    axis: isize,
    pad: Option<Pad>,
    padlen: Option<usize>,
) -> Result<Array> {
    let dtype = work_dtype(&[sos, x])?;
    if x.ndim() == 0 {
        return Err(value("x must be at least 1-D".into()));
    }
    let axis = axis_of(axis, x.ndim())?;
    let len = x.shape()[axis];
    with_field!(dtype, T => {
        let s = sections::<T>(sos)?;
        let zeros = |k: usize| s.as_chunks::<6>().0.iter().filter(|s| s[k] == T::zero()).count();
        let ntaps = s.len() / 3 + 1 - zeros(2).min(zeros(5));
        let edge = edge_of(pad, padlen, ntaps, len)?;
        let zi = sos_steady(&s)?;
        let (data, shape) = rows::<T>(x, axis)?;
        let (count, _) = lanes(x.shape(), axis, len);
        let out = both_ways(&data, len, count, edge, pad, &zi, |x, z| {
            for (s, z) in s.as_chunks::<6>().0.iter().zip(z.as_chunks_mut::<2>().0) {
                let (b, a) = s.split_at(3);
                df2t(b, a, x, z);
            }
        });
        from_rows(out, &shape, axis)
    })
}

/// The result of [`filtfilt_gust`].
#[derive(Clone, Debug)]
pub struct Gust {
    pub y: Array,
    /// The initial states of the forward and of the backward pass, along `axis`.
    pub x0: Array,
    pub x1: Array,
}

/// `scipy.signal.filtfilt` with `method="gust"`: Gustafsson's choice of the initial states, for
/// which filtering forwards-backwards and backwards-forwards agree. `irlen` is the length of the
/// impulse response, if it is short compared to the signal.
pub fn filtfilt_gust(
    b: &Array,
    a: &Array,
    x: &Array,
    axis: isize,
    irlen: Option<usize>,
) -> Result<Gust> {
    let dtype = work_dtype(&[b, a, x])?;
    if x.ndim() == 0 {
        return Err(value("x must be at least 1-D".into()));
    }
    let axis = axis_of(axis, x.ndim())?;
    let order = size(a).max(size(b)).saturating_sub(1);
    let n = x.shape()[axis];
    with_field!(dtype, T => {
        let (b, a) = coefficients::<T>(b, a)?;
        let (data, shape) = rows::<T>(x, axis)?;
        let (count, _) = lanes(x.shape(), axis, n);
        if order == 0 {
            let scale = b[0] * b[0];
            let y = data.iter().map(|&v| scale * v).collect();
            let empty = store(Vec::<T>::new(), &[0])?;
            return Ok(Gust { y: from_rows(y, &shape, axis)?, x0: empty.clone(), x1: empty });
        }
        let m = match irlen {
            Some(l) if n > 2 * l => l,
            _ => n,
        };
        let filtered = |x: &[T]| {
            let mut y = x.to_vec();
            df2t(&b, &a, &mut y, &mut vec![T::zero(); order]);
            y
        };
        let reversed = |x: &[T]| -> Vec<T> { x.iter().rev().copied().collect() };
        // The response to a unit state, its shifts, and each of these filtered backwards.
        let mut unit = vec![T::zero(); order];
        unit[0] = T::one();
        let mut first = vec![T::zero(); m];
        df2t(&b, &a, &mut first, &mut unit);
        let obs: Vec<Vec<T>> = (0..order)
            .map(|k| {
                let mut column = vec![T::zero(); m];
                column[k.min(m)..].copy_from_slice(&first[..m - k.min(m)]);
                column
            })
            .collect();
        let s: Vec<Vec<T>> = obs.iter().map(|c| filtered(&reversed(c))).collect();
        let whole = m == n;
        let rows_m = if whole { m } else { 2 * m };
        let mut mm = vec![T::zero(); rows_m * 2 * order];
        let mut w = vec![T::zero(); rows_m * 2 * order];
        let at = |i: usize, j: usize| i * 2 * order + j;
        for i in 0..m {
            let second = if whole { i } else { m + i };
            for k in 0..order {
                let (sr, obsr) = (s[k][m - 1 - i], obs[k][m - 1 - i]);
                mm[at(i, k)] = sr - obs[k][i];
                mm[at(second, order + k)] = obsr - s[k][i];
                w[at(i, k)] = sr;
                w[at(second, order + k)] = obsr;
            }
        }
        let mut y = Vec::with_capacity(count * n);
        let mut delta = vec![T::zero(); rows_m * count];
        for i in 0..count {
            let x = &data[i * n..][..n];
            let forward = filtered(x);
            let y_fb = reversed(&filtered(&reversed(&forward)));
            let backward = reversed(&filtered(&reversed(x)));
            let y_bf = filtered(&backward);
            for j in 0..rows_m {
                let k = if whole || j < m { j } else { n - 2 * m + j };
                delta[j * count + i] = y_bf[k] - y_fb[k];
            }
            y.extend(y_fb);
        }
        let solved = crate::linalg::lstsq(
            &store(mm, &[rows_m, 2 * order])?,
            &store(delta, &[rows_m, count])?,
            None,
        )?;
        let ic = load::<T>(&solved.x, &[2 * order, count])?;
        let (mut x0, mut x1) = (Vec::new(), Vec::new());
        for i in 0..count {
            let c: Vec<T> = (0..2 * order).map(|k| ic[k * count + i]).collect();
            for j in 0..rows_m {
                let k = if whole || j < m { j } else { n - 2 * m + j };
                let mut add = T::zero();
                for (c, w) in c.iter().zip(&w[j * 2 * order..]) {
                    add += *c * *w;
                }
                y[i * n + k] += add;
            }
            x0.extend_from_slice(&c[..order]);
            x1.extend_from_slice(&c[order..]);
        }
        let (_, z_shape) = lanes(x.shape(), axis, order);
        Ok(Gust {
            y: from_rows(y, &shape, axis)?,
            x0: from_rows(x0, &z_shape, axis)?,
            x1: from_rows(x1, &z_shape, axis)?,
        })
    })
}

/// The filter of [`decimate`].
#[derive(Clone, Copy, Debug)]
pub enum Decimator<'a> {
    /// A Chebyshev filter of type I of this order, by default 8.
    Iir(Option<usize>),
    /// A Hamming window filter of this order, by default 20 times the factor.
    Fir(Option<usize>),
    /// These taps of a FIR filter.
    Taps(&'a Array),
    /// The numerator and denominator of an IIR filter.
    Ba(&'a Array, &'a Array),
    /// Second-order sections.
    Sos(&'a Array),
}

/// Every `q`-th of the first `count` elements along `axis`.
fn every(y: &Array, q: usize, count: Option<usize>, axis: usize) -> Result<Array> {
    with_field!(work_dtype(&[y])?, T => {
        let (data, mut shape) = rows::<T>(y, axis)?;
        let len = y.shape()[axis];
        let (lanes, _) = lanes(y.shape(), axis, len);
        let n = count.unwrap_or(len.div_ceil(q)).min(if count.is_some() { len } else { usize::MAX });
        let step = if count.is_some() { 1 } else { q };
        let mut out: Vec<T> = Vec::with_capacity(lanes * n);
        for i in 0..lanes {
            out.extend(data[i * len..][..len].iter().step_by(step).take(n));
        }
        *shape.last_mut().expect("at least one dimension") = n;
        from_rows(out, &shape, axis)
    })
}

/// `scipy.signal.decimate`: every `q`-th element of `x` along `axis`, after a low-pass filter
/// against aliasing. With `zero_phase` the filter does not shift the signal.
pub fn decimate(
    x: &Array,
    q: usize,
    filter: Decimator<'_>,
    axis: isize,
    zero_phase: bool,
) -> Result<Array> {
    if q == 0 {
        return Err(value("q must be >= 1".into()));
    }
    if x.ndim() == 0 {
        return Err(value("x must be at least 1-D".into()));
    }
    let axis_at = axis_of(axis, x.ndim())?;
    // Integers, booleans and half precision compute in double precision.
    let dtype = match x.dtype() {
        DType::F32 | DType::F64 | DType::C64 | DType::C128 => x.dtype(),
        _ => DType::F64,
    };
    let x = x.astype(dtype)?;
    let single = precision_of(&[&x]);
    let own = |taps: Result<Array>| cast(&taps?, single);
    let fir = |b: Array| -> Result<Array> {
        if zero_phase {
            let pad = Padding::Extend(Extension::Constant(Default::default()));
            resample_poly(&x, 1, q, axis, &Taps::Coefficients(b), pad)
        } else {
            let zero = Extension::Constant(Default::default());
            let y = upfirdn(&b, &x, 1, q, axis, zero)?;
            every(&y, q, Some(x.shape()[axis_at].div_ceil(q)), axis_at)
        }
    };
    let by_sections = |sos: Array| -> Result<Array> {
        let y = if zero_phase {
            sosfiltfilt(&sos, &x, axis, Some(Pad::Odd), None)?
        } else {
            sosfilt(&sos, &x, axis, None)?.0
        };
        every(&y, q, None, axis_at)
    };
    match filter {
        Decimator::Fir(order) => {
            let n = order.unwrap_or(20 * q);
            let window = get_window(&Window::Hamming, n + 1, false)?;
            fir(own(low_pass(&window, 1.0 / q as f64))?)
        }
        Decimator::Taps(b) => fir(own(Ok(b.clone()))?),
        Decimator::Iir(order) => {
            let zpk = iirfilter(
                order.unwrap_or(8),
                Band::Lowpass(0.8 / q as f64),
                Family::Chebyshev1 { rp: 0.05 },
                false,
            )?;
            by_sections(own(zpk2sos(&zpk, None, false))?)
        }
        Decimator::Sos(sos) => by_sections(own(Ok(sos.clone()))?),
        Decimator::Ba(b, a) => {
            let y = if zero_phase {
                filtfilt(b, a, &x, axis, Some(Pad::Odd), None)?
            } else {
                lfilter(b, a, &x, axis, None)?.0
            };
            every(&y, q, None, axis_at)
        }
    }
}
