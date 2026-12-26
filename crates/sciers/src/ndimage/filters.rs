//! Filters, after `ni_filters.c` of SciPy.
//!
//! The order of the sums and the casts are those of SciPy, so that results agree to the last bit
//! and truncation to integers falls the same way.
//!
//! `origin` shifts the window: element `k` of a window of `n` belongs to the input at
//! `i + k - n / 2 - origin`, and `origin` lies in `-(n / 2) ..= (n - 1) / 2`.

use std::collections::VecDeque;

use numers::{Array, DType, Result};

use super::{Boundary, cast, check_axis, invalid, load, load_bool, step, strides, wrap};

// ponytail: one thread, as SciPy. The lines and the windows are independent, so `par::with` could split
// them if a filter ever needs to be faster.

/// Calls `f` with each line of `data` along `axis`, continued by `before` and `after` elements,
/// and keeps the line that it writes.
pub(crate) fn lines(
    data: &[f64],
    shape: &[usize],
    axis: usize,
    (before, after): (usize, usize),
    b: Boundary,
    mut f: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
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
    let (mut line, mut out) = (vec![0.0; from.len()], vec![0.0; n]);
    for block in (0..data.len()).step_by(n * stride) {
        for start in block..block + stride {
            for (x, from) in line.iter_mut().zip(&from) {
                *x = from.map_or(b.cval, |i| data[start + i * stride]);
            }
            f(&line, &mut out)?;
            for (i, &y) in out.iter().enumerate() {
                result[start + i * stride] = y;
            }
        }
    }
    Ok(result)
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

/// A filter of one axis: `f` makes a line of output from a line continued at both ends.
#[allow(clippy::too_many_arguments)]
fn filter1d(
    input: &Array,
    size: usize,
    axis: usize,
    b: Boundary,
    origin: isize,
    output: Option<DType>,
    f: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
) -> Result<Array> {
    let shape = input.shape();
    check_axis(axis, shape.len())?;
    let around = reach(size, origin)?;
    let out = lines(&load(input)?, shape, axis, around, b, f)?;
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
    let (c, last) = (size / 2, size - 1);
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
    filter1d(input, size, axis, b, origin, output, |line, out| {
        for (l, out) in out.iter_mut().enumerate() {
            let x = &line[l..l + size];
            *out = if sign != 0.0 {
                let mut t = x[c] * w[c];
                for j in 0..c {
                    t += (x[j] + sign * x[last - j]) * w[j];
                }
                t
            } else {
                let mut t = x[last] * w[last];
                for j in 0..last {
                    t += x[j] * w[j];
                }
                t
            };
        }
        Ok(())
    })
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
    filter1d(input, size, axis, b, origin, output, |line, out| {
        let mut sum = 0.0;
        for &x in &line[..size] {
            sum += x;
        }
        out[0] = sum / size as f64;
        for l in 1..out.len() {
            sum += line[l + size - 1] - line[l - 1];
            out[l] = sum / size as f64;
        }
        Ok(())
    })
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
    filter1d(input, size, axis, b, origin, output, |line, out| {
        if size == 1 {
            out.copy_from_slice(line);
            return Ok(());
        }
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
    })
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
    f: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
) -> Result<Array> {
    filter1d(input, size, axis, b, origin, output, f)
}

/// The elements under a window at every point of an array: the array continued on all sides, and
/// the places of the chosen elements of the window relative to its first.
pub(crate) struct Window {
    pub padded: Vec<f64>,
    pub offsets: Vec<usize>,
    /// The place of the window of each point of the array, in row-major order.
    pub bases: Vec<usize>,
}

impl Window {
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
        let total = outer.iter().product();
        let mut padded = Vec::with_capacity(total);
        index.fill(0);
        for _ in 0..total {
            let at: Option<usize> = index.iter().zip(&from).map(|(&p, from)| from[p]).sum();
            padded.push(at.map_or(b.cval, |i| data[i]));
            step(&mut index, &outer);
        }
        let mut bases = Vec::with_capacity(data.len());
        index.fill(0);
        for _ in 0..data.len() {
            bases.push(index.iter().zip(&steps).map(|(i, s)| i * s).sum());
            step(&mut index, shape);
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
    let mut w = load(weights)?;
    let chosen: Vec<bool> = w.iter().map(|x| x.abs() > f64::EPSILON).collect();
    w.retain(|x| x.abs() > f64::EPSILON);
    let shape = input.shape();
    let win = Window::new(&load(input)?, shape, weights.shape(), &chosen, origins, b)?;
    let out = win.bases.iter().map(|&base| {
        let mut t = 0.0;
        for (&o, &w) in win.offsets.iter().zip(&w) {
            t += w * win.padded[base + o];
        }
        t
    });
    cast(out.collect(), shape, output.unwrap_or(input.dtype()))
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
            let s = load(s)?.into_iter().zip(&chosen);
            Some(s.filter(|(_, on)| **on).map(|(x, _)| sign * x).collect())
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
    let out = win.bases.iter().map(|&base| {
        let mut result = win.padded[base + win.offsets[0]];
        if let Some(s) = &added {
            result += s[0];
        }
        for (k, &o) in win.offsets.iter().enumerate().skip(1) {
            let mut x = win.padded[base + o];
            if let Some(s) = &added {
                x = wrap(x + wrap(s[k], dtype), dtype);
            }
            if if minimum { x < result } else { x > result } {
                result = x;
            }
        }
        result
    });
    cast(out.collect(), shape, output.unwrap_or(dtype))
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
