//! Filters, after `ni_filters.c` of SciPy.
//!
//! The order of the sums and the casts are those of SciPy, so that results agree to the last bit
//! and truncation to integers falls the same way.
//!
//! `origin` shifts the window: element `k` of a window of `n` belongs to the input at
//! `i + k - n / 2 - origin`, and `origin` lies in `-(n / 2) ..= (n - 1) / 2`.

use std::collections::VecDeque;

use numers::{Array, DType, Result};

use crate::par::simd;

use super::{Boundary, cast, check_axis, invalid, load, load_bool, step, strides, wrap};

// ponytail: one thread, as SciPy. The lines and the windows are independent, so `par::with` could split
// them if a filter ever needs to be faster.

/// How many lines are taken at a time where they are not contiguous.
pub(super) const WIDTH: usize = 8;

/// Calls `f` with bundles of lines of `data` along `axis`, continued by `before` and `after`
/// elements, and keeps what it writes. A bundle has its lines side by side: element `i` of line
/// `k` of `w` is at `i * w + k`, and `w`, the last argument, is at most `width`.
pub(crate) fn lines(
    data: &[f64],
    shape: &[usize],
    axis: usize,
    (before, after): (usize, usize),
    b: Boundary,
    width: usize,
    mut f: impl FnMut(&[f64], &mut [f64], usize) -> Result<()>,
) -> Result<Vec<f64>> {
    let n = shape[axis];
    let stride: usize = shape[axis + 1..].iter().product();
    let mut result = vec![0.0; data.len()];
    if data.is_empty() {
        return Ok(result);
    }
    let from: Vec<Option<usize>> = (0..before + n + after)
        .map(|k| b.mode.extend(k as isize - before as isize, n))
        .collect();
    if stride == 1 {
        let mut line = vec![0.0; from.len()];
        for (x, y) in data.chunks_exact(n).zip(result.chunks_exact_mut(n)) {
            if before + after == 0 {
                f(x, y, 1)?;
                continue;
            }
            line[before..before + n].copy_from_slice(x);
            for k in (0..before).chain(before + n..from.len()) {
                line[k] = from[k].map_or(b.cval, |i| x[i]);
            }
            f(&line, y, 1)?;
        }
        return Ok(result);
    }
    let width = width.min(stride);
    let (mut line, mut out) = (vec![0.0; from.len() * width], vec![0.0; n * width]);
    for block in (0..data.len()).step_by(n * stride) {
        for start in (0..stride).step_by(width) {
            let w = width.min(stride - start);
            let (line, out) = (&mut line[..from.len() * w], &mut out[..n * w]);
            for (x, from) in line.chunks_exact_mut(w).zip(&from) {
                match from {
                    Some(i) => x.copy_from_slice(&data[block + start + i * stride..][..w]),
                    None => x.fill(b.cval),
                }
            }
            f(line, out, w)?;
            for (i, y) in out.chunks_exact(w).enumerate() {
                result[block + start + i * stride..][..w].copy_from_slice(y);
            }
        }
    }
    Ok(result)
}

/// `f` of the place of each element, several at a time, with the same operations for each: `f`
/// gets a place and gives the results for it and the next ones.
#[inline(always)]
fn each<const N: usize>(
    out: &mut [f64],
    f: impl Fn(usize) -> [f64; N],
    one: impl Fn(usize) -> f64,
) {
    let whole = out.len() - out.len() % N;
    let (many, rest) = out.split_at_mut(whole);
    for (k, y) in many.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        *y = f(k * N);
    }
    for (k, y) in rest.iter_mut().enumerate() {
        *y = one(whole + k);
    }
}

/// How far a window of `size` reaches before and after its element.
fn reach(size: usize, origin: isize) -> Result<(usize, usize)> {
    if size == 0 {
        return Err(invalid("incorrect filter size"));
    }
    let before = (size / 2) as isize + origin;
    if before < 0 || before >= size as isize {
        return Err(invalid("invalid origin"));
    }
    Ok((before as usize, size - 1 - before as usize))
}

/// A filter of one axis: `f` makes bundles of lines of output from those of [`lines`].
#[allow(clippy::too_many_arguments)]
fn filter1d(
    input: &Array,
    size: usize,
    axis: usize,
    b: Boundary,
    origin: isize,
    output: Option<DType>,
    width: usize,
    f: impl FnMut(&[f64], &mut [f64], usize) -> Result<()>,
) -> Result<Array> {
    let shape = input.shape();
    check_axis(axis, shape.len())?;
    let around = reach(size, origin)?;
    let out = lines(&load(input)?, shape, axis, around, b, width, f)?;
    cast(out, shape, output.unwrap_or(input.dtype()))
}

/// Correlates the lines along `axis` with `weights`.
pub fn correlate1d(
    input: &Array,
    weights: &[f64],
    axis: usize,
    b: Boundary,
    origin: isize,
    output: Option<DType>,
) -> Result<Array> {
    let w = weights;
    if w.is_empty() {
        return Err(invalid("no filter weights given"));
    }
    let size = w.len();
    let c = size / 2;
    // Symmetric and antisymmetric weights of odd length add their pairs first.
    let pairs = |sign: f64| (1..=c).all(|i| (w[c + i] - sign * w[c - i]).abs() <= f64::EPSILON);
    let sign = if size.is_multiple_of(2) {
        0.0
    } else if pairs(1.0) {
        1.0
    } else if pairs(-1.0) {
        -1.0
    } else {
        0.0
    };
    /// The weighted sums of the `N` elements from `at` on.
    #[inline(always)]
    fn sums<const N: usize>(
        line: &[f64],
        at: usize,
        step: usize,
        w: &[f64],
        sign: f64,
    ) -> [f64; N] {
        let take = |j: usize| -> &[f64; N] {
            let from = at + j * step;
            line[from..from + N].try_into().expect("N of them")
        };
        let (c, last) = (w.len() / 2, w.len() - 1);
        if sign != 0.0 {
            let mut t = take(c).map(|x| x * w[c]);
            for (j, &w) in w[..c].iter().enumerate() {
                let (x, y) = (take(j), take(last - j));
                for k in 0..N {
                    t[k] += (x[k] + sign * y[k]) * w;
                }
            }
            t
        } else {
            let mut t = take(last).map(|x| x * w[last]);
            for (j, &w) in w[..last].iter().enumerate() {
                let x = take(j);
                for k in 0..N {
                    t[k] += x[k] * w;
                }
            }
            t
        }
    }
    filter1d(
        input,
        size,
        axis,
        b,
        origin,
        output,
        64,
        |line, out, width| {
            simd(
                #[inline(always)]
                || {
                    each::<16>(
                        out,
                        |i| sums(line, i, width, w, sign),
                        |i| sums::<1>(line, i, width, w, sign)[0],
                    );
                },
            );
            Ok(())
        },
    )
}

/// The mean of the `size` elements about each one along `axis`, as a running sum.
pub fn uniform_filter1d(
    input: &Array,
    size: usize,
    axis: usize,
    b: Boundary,
    origin: isize,
    output: Option<DType>,
) -> Result<Array> {
    fn run<const W: usize>(line: &[f64], out: &mut [f64], size: usize) {
        let (line, out) = (line.as_chunks::<W>().0, out.as_chunks_mut::<W>().0);
        let mut sum = [0.0; W];
        for x in &line[..size] {
            for k in 0..W {
                sum[k] += x[k];
            }
        }
        let n = size as f64;
        out[0] = sum.map(|s| s / n);
        for ((y, new), old) in out[1..].iter_mut().zip(&line[size..]).zip(line) {
            for k in 0..W {
                sum[k] += new[k] - old[k];
                y[k] = sum[k] / n;
            }
        }
    }
    filter1d(
        input,
        size,
        axis,
        b,
        origin,
        output,
        WIDTH,
        |line, out, width| {
            match width {
                WIDTH => run::<WIDTH>(line, out, size),
                1 => run::<1>(line, out, size),
                _ => one_by_one(line, out, width, |line, out| {
                    run::<1>(line, out, size);
                    Ok(())
                })?,
            }
            Ok(())
        },
    )
}

/// Calls `f` with each line of a bundle.
pub(super) fn one_by_one(
    lines: &[f64],
    out: &mut [f64],
    width: usize,
    mut f: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
) -> Result<()> {
    if width == 1 {
        return f(lines, out);
    }
    let mut y = vec![0.0; out.len() / width];
    for k in 0..width {
        let x: Vec<f64> = lines.iter().skip(k).step_by(width).copied().collect();
        f(&x, &mut y)?;
        for (out, &y) in out.iter_mut().skip(k).step_by(width).zip(&y) {
            *out = y;
        }
    }
    Ok(())
}

fn extremum_filter1d(
    input: &Array,
    size: usize,
    axis: usize,
    b: Boundary,
    origin: isize,
    output: Option<DType>,
    minimum: bool,
) -> Result<Array> {
    let beats = |a: f64, than: f64| if minimum { a <= than } else { a >= than };
    // The candidates and the step at which each leaves the window.
    let mut ring: VecDeque<(f64, usize)> = VecDeque::new();
    let mut with_nan = |line: &[f64], out: &mut [f64]| {
        ring.clear();
        ring.push_back((line[0], size));
        for l in 1..line.len() {
            let x = line[l];
            if ring[0].1 == l {
                ring.pop_front();
            }
            if beats(x, ring[0].0) {
                ring.clear();
            } else {
                while ring.back().is_some_and(|&(y, _)| beats(x, y)) {
                    ring.pop_back();
                }
            }
            ring.push_back((x, l + size));
            if l >= size - 1 {
                out[l + 1 - size] = ring[0].0;
            }
        }
        Ok(())
    };
    let (mut best, mut next) = (Vec::new(), Vec::new());
    filter1d(
        input,
        size,
        axis,
        b,
        origin,
        output,
        64,
        |line, out, width| {
            if size == 1 {
                out.copy_from_slice(line);
                return Ok(());
            }
            if line.iter().fold(false, |nan, x| nan | x.is_nan()) {
                return one_by_one(line, out, width, &mut with_nan);
            }
            // `best[i]` is the best of `reach` elements from `i` on; of equal ones the last.
            best.clear();
            best.extend_from_slice(line);
            let mut reach = 1;
            while reach < size {
                let ahead = reach.min(size - reach);
                simd(
                    #[inline(always)]
                    || {
                        next.clear();
                        let later = &best[ahead * width..];
                        let pairs = best.iter().zip(later);
                        next.extend(pairs.map(|(&y, &x)| if beats(x, y) { x } else { y }));
                    },
                );
                std::mem::swap(&mut best, &mut next);
                reach += ahead;
            }
            out.copy_from_slice(&best[..out.len()]);
            Ok(())
        },
    )
}

/// The smallest of the `size` elements about each one along `axis`.
pub fn minimum_filter1d(
    input: &Array,
    size: usize,
    axis: usize,
    b: Boundary,
    origin: isize,
    output: Option<DType>,
) -> Result<Array> {
    extremum_filter1d(input, size, axis, b, origin, output, true)
}

/// The largest of the `size` elements about each one along `axis`.
pub fn maximum_filter1d(
    input: &Array,
    size: usize,
    axis: usize,
    b: Boundary,
    origin: isize,
    output: Option<DType>,
) -> Result<Array> {
    extremum_filter1d(input, size, axis, b, origin, output, false)
}

/// Calls `f` with each line along `axis`, continued at both ends, to write a line of output.
#[allow(clippy::too_many_arguments)]
pub fn generic_filter1d(
    input: &Array,
    size: usize,
    axis: usize,
    b: Boundary,
    origin: isize,
    output: Option<DType>,
    mut f: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
) -> Result<Array> {
    filter1d(input, size, axis, b, origin, output, 1, |line, out, _| {
        f(line, out)
    })
}

/// The elements under a window at every point of an array: the array continued on all sides, and
/// the places of the chosen elements of the window relative to its first.
pub(crate) struct Window {
    pub padded: Vec<f64>,
    pub offsets: Vec<usize>,
    /// The place of the window of each point of the array, in row-major order. Those of a row
    /// follow each other.
    pub bases: Vec<usize>,
}

impl Window {
    /// A number for each window of an array whose rows have `row` elements: `start` of the first
    /// element of the window, and then `next` of that and each other one and its index.
    fn fold(
        &self,
        row: usize,
        start: impl Fn(f64) -> f64,
        next: impl Fn(f64, f64, usize) -> f64,
    ) -> Vec<f64> {
        let mut out = vec![0.0; self.bases.len()];
        let Some((&first, others)) = self.offsets.split_first() else {
            return out;
        };
        let (start, next) = (&start, &next);
        for (out, bases) in out
            .chunks_mut(row.max(1))
            .zip(self.bases.chunks(row.max(1)))
        {
            let base = bases[0];
            #[inline(always)]
            fn take<const N: usize>(x: &[f64], at: usize) -> &[f64; N] {
                x[at..at + N].try_into().expect("N of them")
            }
            simd(
                #[inline(always)]
                || {
                    each::<16>(
                        out,
                        |i| {
                            let mut t = take::<16>(&self.padded, base + i + first).map(start);
                            for (k, o) in others.iter().enumerate() {
                                let x = take::<16>(&self.padded, base + i + o);
                                for (t, &x) in t.iter_mut().zip(x) {
                                    *t = next(*t, x, k + 1);
                                }
                            }
                            t
                        },
                        |i| {
                            let x = |o: usize| self.padded[base + i + o];
                            (others.iter().enumerate())
                                .fold(start(x(first)), |t, (k, &o)| next(t, x(o), k + 1))
                        },
                    );
                },
            );
        }
        out
    }

    /// The window of shape `size`, of which `chosen` says which elements count, in row-major
    /// order.
    pub(crate) fn new(
        data: &[f64],
        shape: &[usize],
        size: &[usize],
        chosen: &[bool],
        origins: &[isize],
        b: Boundary,
    ) -> Result<Window> {
        let ndim = shape.len();
        if size.len() != ndim || origins.len() != ndim {
            return Err(invalid("the window and the origin must match the input"));
        }
        if chosen.len() != size.iter().product::<usize>() {
            return Err(invalid("the footprint does not match its shape"));
        }
        let mut before = Vec::with_capacity(ndim);
        for (&n, &o) in size.iter().zip(origins) {
            before.push(reach(n, o)?.0);
        }
        let outer: Vec<usize> = shape.iter().zip(size).map(|(&n, &s)| n + s - 1).collect();
        let steps = strides(&outer);
        let mut offsets = Vec::new();
        let mut index = vec![0; ndim];
        for &on in chosen {
            if on {
                offsets.push(index.iter().zip(&steps).map(|(i, s)| i * s).sum());
            }
            step(&mut index, size);
        }
        if data.is_empty() {
            return Ok(Window {
                padded: Vec::new(),
                offsets,
                bases: Vec::new(),
            });
        }
        if ndim == 0 {
            return Ok(Window {
                padded: data.to_vec(),
                offsets,
                bases: vec![0],
            });
        }
        // Where each index of a padded axis comes from.
        let inner = strides(shape);
        let from: Vec<Vec<Option<usize>>> = (0..ndim)
            .map(|d| {
                (0..outer[d])
                    .map(|p| {
                        let i = b.mode.extend(p as isize - before[d] as isize, shape[d]);
                        i.map(|i| i * inner[d])
                    })
                    .collect()
            })
            .collect();
        // Along the last axis at once.
        let mut padded = Vec::with_capacity(outer.iter().product());
        let last = ndim - 1;
        index.fill(0);
        for _ in 0..outer[..last].iter().product() {
            let row: Option<usize> = index
                .iter()
                .zip(&from[..last])
                .map(|(&p, from)| from[p])
                .sum();
            match row {
                None => padded.resize(padded.len() + outer[last], b.cval),
                Some(row) => {
                    let x = &data[row..row + shape[last]];
                    let edge = |i: &Option<usize>| i.map_or(b.cval, |i| x[i]);
                    let (a, z) = from[last].split_at(before[last]);
                    padded.extend(a.iter().map(edge));
                    padded.extend_from_slice(x);
                    padded.extend(z[x.len()..].iter().map(edge));
                }
            }
            step(&mut index[..last], &outer[..last]);
        }
        let mut bases = Vec::with_capacity(data.len());
        index.fill(0);
        for _ in 0..data.len() / shape[last] {
            let row: usize = index.iter().zip(&steps).map(|(i, s)| i * s).sum();
            bases.extend(row..row + shape[last]);
            step(&mut index[..last], &shape[..last]);
        }
        Ok(Window {
            padded,
            offsets,
            bases,
        })
    }
}

/// Correlates an array with `weights` of as many dimensions.
pub fn correlate(
    input: &Array,
    weights: &Array,
    origins: &[isize],
    b: Boundary,
    output: Option<DType>,
) -> Result<Array> {
    let mut w = load(weights)?.into_owned();
    let chosen: Vec<bool> = w.iter().map(|x| x.abs() > f64::EPSILON).collect();
    w.retain(|x| x.abs() > f64::EPSILON);
    let shape = input.shape();
    let win = Window::new(&load(input)?, shape, weights.shape(), &chosen, origins, b)?;
    // From 0 on, so that a sum of negative zeros is what it is for SciPy.
    let start = |x| 0.0 + w[0] * x;
    let out = win.fold(shape.last().copied().unwrap_or(1), start, |t, x, k| {
        t + w[k] * x
    });
    cast(out, shape, output.unwrap_or(input.dtype()))
}

fn extremum_filter(
    input: &Array,
    footprint: &Array,
    structure: Option<&Array>,
    origins: &[isize],
    b: Boundary,
    output: Option<DType>,
    minimum: bool,
) -> Result<Array> {
    let chosen = load_bool(footprint)?;
    let dtype = input.dtype();
    // What is added to each element of the window, subtracted by the minimum.
    let added: Option<Vec<f64>> = match structure {
        None => None,
        Some(s) => {
            if s.len() != chosen.len() {
                return Err(invalid("structure array has incorrect shape"));
            }
            let sign = if minimum { -1.0 } else { 1.0 };
            let s = load(s)?;
            let s = s.iter().zip(&chosen).filter(|(_, on)| **on);
            Some(s.map(|(x, _)| sign * x).collect())
        }
    };
    let b = Boundary {
        cval: wrap(b.cval, dtype),
        ..b
    };
    let shape = input.shape();
    let win = Window::new(&load(input)?, shape, footprint.shape(), &chosen, origins, b)?;
    if win.offsets.is_empty() {
        return Err(invalid("All-zero footprint is not supported."));
    }
    let row = shape.last().copied().unwrap_or(1);
    let better = |result: f64, x: f64| {
        if if minimum { x < result } else { x > result } {
            x
        } else {
            result
        }
    };
    let out = match &added {
        None => win.fold(row, |x| x, |t, x, _| better(t, x)),
        Some(s) if dtype == DType::F64 => {
            win.fold(row, |x| x + s[0], |t, x, k| better(t, x + s[k]))
        }
        // As the last one, in a form that the compiler makes vector instructions of.
        Some(s) if dtype == DType::F32 => {
            let next = |t, x, k: usize| better(t, f64::from((x + f64::from(s[k] as f32)) as f32));
            win.fold(row, |x| x + s[0], next)
        }
        Some(s) => {
            let wrapped: Vec<f64> = s.iter().map(|&s| wrap(s, dtype)).collect();
            let next = |t, x, k: usize| better(t, wrap(x + wrapped[k], dtype));
            win.fold(row, |x| x + s[0], next)
        }
    };
    cast(out, shape, output.unwrap_or(dtype))
}

/// The smallest element under the `footprint` at each point. With a `structure` of the same
/// shape, its values are subtracted first, which is the grey erosion.
pub fn minimum_filter(
    input: &Array,
    footprint: &Array,
    structure: Option<&Array>,
    origins: &[isize],
    b: Boundary,
    output: Option<DType>,
) -> Result<Array> {
    extremum_filter(input, footprint, structure, origins, b, output, true)
}

/// The largest element under the `footprint` at each point, after adding the `structure`.
pub fn maximum_filter(
    input: &Array,
    footprint: &Array,
    structure: Option<&Array>,
    origins: &[isize],
    b: Boundary,
    output: Option<DType>,
) -> Result<Array> {
    extremum_filter(input, footprint, structure, origins, b, output, false)
}

/// The element of rank `rank`, counted from the smallest, under the `footprint` at each point.
///
/// As in SciPy, the holes of a one-dimensional footprint count, unless the rank is that of the
/// smallest or the largest.
pub fn rank_filter(
    input: &Array,
    footprint: &Array,
    rank: usize,
    origins: &[isize],
    b: Boundary,
    output: Option<DType>,
) -> Result<Array> {
    let mut chosen = load_bool(footprint)?;
    let count = chosen.iter().filter(|&&on| on).count();
    if rank >= count {
        return Err(invalid("rank not within filter footprint size"));
    }
    let shape = input.shape();
    let dtype = input.dtype();
    let mut widened = None;
    if shape.len() == 1 && origins.len() == 1 && rank > 0 && rank + 1 < count {
        // SciPy's own path for one dimension, which it takes when the window fits.
        let after = (chosen.len().saturating_sub(1) / 2) as isize - origins[0];
        if shape[0] as isize >= after || shape[0] == 1 {
            chosen.fill(true);
            if dtype == DType::F16 {
                widened = Some(input.astype(DType::F32)?);
            }
        }
    }
    let b = Boundary {
        cval: wrap(b.cval, dtype),
        ..b
    };
    let data = load(widened.as_ref().unwrap_or(input))?;
    let win = Window::new(&data, shape, footprint.shape(), &chosen, origins, b)?;
    let mut window = Vec::with_capacity(win.offsets.len());
    let out = win.bases.iter().map(|&base| {
        window.clear();
        window.extend(win.offsets.iter().map(|&o| win.padded[base + o]));
        *window.select_nth_unstable_by(rank, f64::total_cmp).1
    });
    let output = output.unwrap_or(dtype);
    match widened {
        Some(_) if output == DType::F16 => cast(out.collect(), shape, DType::F32)?.astype(output),
        _ => cast(out.collect(), shape, output),
    }
}

/// Calls `f` with the elements under the `footprint` at each point, in row-major order, and keeps
/// the number that it gives.
pub fn generic_filter(
    input: &Array,
    footprint: &Array,
    origins: &[isize],
    b: Boundary,
    output: Option<DType>,
    mut f: impl FnMut(&[f64]) -> Result<f64>,
) -> Result<Array> {
    let chosen = load_bool(footprint)?;
    let shape = input.shape();
    let win = Window::new(&load(input)?, shape, footprint.shape(), &chosen, origins, b)?;
    let mut window = vec![0.0; win.offsets.len()];
    let mut out = Vec::with_capacity(win.bases.len());
    for &base in &win.bases {
        for (x, &o) in window.iter_mut().zip(&win.offsets) {
            *x = win.padded[base + o];
        }
        out.push(f(&window)?);
    }
    cast(out, shape, output.unwrap_or(input.dtype()))
}

/// The sum that NumPy takes of contiguous numbers, pairwise and in eights.
pub(crate) fn pairwise_sum(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 8 {
        x.iter().sum()
    } else if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&x[..8]);
        let whole = n - n % 8;
        for eight in x[8..whole].as_chunks::<8>().0 {
            for (r, x) in r.iter_mut().zip(eight) {
                *r += x;
            }
        }
        let pairs = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        x[whole..].iter().fold(pairs, |s, x| s + x)
    } else {
        let half = n / 2 - n / 2 % 8;
        pairwise_sum(&x[..half]) + pairwise_sum(&x[half..])
    }
}

/// The weights of a Gaussian of standard deviation `sigma`, or of its derivative of order
/// `order`, at `-radius ..= radius`, in the order of a convolution.
pub fn gaussian_kernel1d(sigma: f64, order: usize, radius: usize) -> Vec<f64> {
    let sigma2 = sigma * sigma;
    let x: Vec<f64> = (0..=2 * radius).map(|i| i as f64 - radius as f64).collect();
    let scale = -0.5 / sigma2;
    let mut phi: Vec<f64> = x.iter().map(|x| (scale * (x * x)).exp()).collect();
    let total = pairwise_sum(&phi);
    phi.iter_mut().for_each(|p| *p /= total);
    if order == 0 {
        return phi;
    }
    // The derivative is a polynomial times the Gaussian; `q` holds its coefficients.
    let mut q = vec![0.0; order + 1];
    q[0] = 1.0;
    for _ in 0..order {
        q = (0..=order)
            .map(|i| {
                let lower = if i > 0 { q[i - 1] / -sigma2 } else { 0.0 };
                let higher = if i < order {
                    (i + 1) as f64 * q[i + 1]
                } else {
                    0.0
                };
                lower + higher
            })
            .collect();
    }
    let terms = x.iter().zip(phi);
    terms
        .map(|(x, p)| {
            let terms = q.iter().enumerate().map(|(k, q)| x.powi(k as i32) * q);
            terms.sum::<f64>() * p
        })
        .collect()
}
