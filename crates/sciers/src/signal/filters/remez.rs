//! The design of equiripple FIR filters by the Remez exchange of Parks and McClellan.
//!
//! Written from the algorithm (J. H. McClellan, T. W. Parks and L. R. Rabiner, 1973), not from
//! SciPy's `_sigtools`. The dense grid is that of their program, so that the filters are the same.

use std::f64::consts::PI;

use numers::{Array, Result};

use super::{real, value, vector};

/// What a filter of [`remez`] does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemezType {
    /// Passes and stops bands; symmetric taps.
    Bandpass,
    /// Differentiates: the gain grows with the frequency. Antisymmetric taps.
    Differentiator,
    /// Shifts the phase by a quarter turn. Antisymmetric taps.
    Hilbert,
}

/// The interpolation in `x = cos(2 pi f)` through the values at the extremal frequencies.
struct Barycentric {
    x: Vec<f64>,
    y: Vec<f64>,
    weights: Vec<f64>,
}

impl Barycentric {
    fn at(&self, x: f64) -> f64 {
        let (mut num, mut den) = (0.0, 0.0);
        for ((&xj, &y), &w) in self.x.iter().zip(&self.y).zip(&self.weights) {
            let d = x - xj;
            if d.abs() < 1e-15 {
                return y;
            }
            let c = w / d;
            num += c * y;
            den += c;
        }
        num / den
    }
}

/// The weights of the barycentric formula, each product taken in strides so that it stays finite.
fn weights(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let stride = (n.saturating_sub(2)) / 15 + 1;
    (0..n)
        .map(|j| {
            let mut product = 1.0;
            for start in 0..stride {
                for i in (start..n).step_by(stride) {
                    if i != j {
                        product *= 2.0 * (x[j] - x[i]);
                    }
                }
            }
            1.0 / product
        })
        .collect()
}

/// The frequencies where the approximation is measured, what it should be there and its weight.
struct Grid {
    f: Vec<f64>,
    des: Vec<f64>,
    weight: Vec<f64>,
    /// Whether a new band starts at the point.
    starts: Vec<bool>,
}

/// Of the local extrema of the error, `count` whose signs alternate, the largest ones.
fn exchange(grid: &Grid, error: &[f64], old: &[usize], count: usize) -> Option<Vec<usize>> {
    let n = error.len();
    let mut found: Vec<usize> = Vec::new();
    for i in 0..n {
        let e = error[i];
        let sign = e.signum();
        let left = if i == 0 || grid.starts[i] {
            f64::NEG_INFINITY
        } else {
            sign * error[i - 1]
        };
        let right = if i + 1 == n || grid.starts[i + 1] {
            f64::NEG_INFINITY
        } else {
            sign * error[i + 1]
        };
        let extremum = sign * e >= left && sign * e > right;
        if !extremum && old.binary_search(&i).is_err() {
            continue;
        }
        match found.last_mut() {
            // Of neighbours with the same sign, the larger one.
            Some(last) if (error[*last] >= 0.0) == (e >= 0.0) => {
                if e.abs() > error[*last].abs() {
                    *last = i;
                }
            }
            _ => found.push(i),
        }
    }
    let size = |i: usize| error[i].abs();
    while found.len() > count {
        let last = found.len() - 1;
        let end = if size(found[0]) < size(found[last]) {
            0
        } else {
            last
        };
        if found.len() == count + 1 {
            found.remove(end);
            continue;
        }
        let least = (0..=last)
            .min_by(|&i, &j| size(found[i]).total_cmp(&size(found[j])))
            .expect("not empty");
        if least == 0 || least == last {
            found.remove(least);
        } else {
            // Its neighbours have the other sign, so one of them goes too.
            let other = if size(found[least - 1]) < size(found[least + 1]) {
                least - 1
            } else {
                least
            };
            found.drain(other..other + 2);
        }
    }
    (found.len() == count).then_some(found)
}

/// The reference with the point of the largest error in place of a neighbour of the same sign,
/// for where the error has too few changes of sign, as at the start of a deviation of 0.
fn single_exchange(error: &[f64], old: &[usize], deviation: f64) -> Vec<usize> {
    let largest = (0..error.len())
        .max_by(|&i, &j| error[i].abs().total_cmp(&error[j].abs()))
        .expect("a grid");
    let positive = error[largest] >= 0.0;
    // The sign of the error at the point `j` of the reference.
    let sign = |j: usize| j.is_multiple_of(2) == (deviation >= 0.0);
    let mut new = old.to_vec();
    let at = new.partition_point(|&i| i < largest);
    if new.get(at) == Some(&largest) {
        return new;
    }
    if at == 0 {
        if sign(0) == positive {
            new[0] = largest;
        } else {
            new.pop();
            new.insert(0, largest);
        }
    } else if at == new.len() {
        if sign(at - 1) == positive {
            new[at - 1] = largest;
        } else {
            new.remove(0);
            new.push(largest);
        }
    } else if sign(at - 1) == positive {
        new[at - 1] = largest;
    } else {
        new[at] = largest;
    }
    new
}

/// The series in `T_k(x)` of the series `c` in `T_k(a x + b)`.
fn substitute(c: &[f64], a: f64, b: f64) -> Vec<f64> {
    let n = c.len();
    let mut out = vec![0.0; n];
    let mut previous = vec![0.0; n];
    let mut current = vec![0.0; n];
    for (k, &ck) in c.iter().enumerate() {
        if k == 0 {
            current[0] = 1.0;
        } else {
            // T_k(t) = 2 t T_(k-1)(t) - T_(k-2)(t), with x T_j = (T_(j+1) + T_|j-1|) / 2.
            let twice = if k == 1 { 1.0 } else { 2.0 };
            let mut next = vec![0.0; n];
            for j in 0..k {
                next[j] += twice * b * current[j];
                let half = twice * a * current[j] / 2.0;
                next[j + 1] += if j == 0 { 2.0 * half } else { half };
                if j > 0 {
                    next[j - 1] += half;
                }
                if k > 1 {
                    next[j] -= previous[j];
                }
            }
            previous = std::mem::replace(&mut current, next);
        }
        out.iter_mut().zip(&current).for_each(|(o, t)| *o += ck * t);
    }
    out
}

/// The `alpha` of `A(f) = sum alpha[k] cos(2 pi k f)`, which `a` interpolates, sampled between the
/// frequencies `low` and `high`.
fn cosine_series(a: &Barycentric, n: usize, low: f64, high: f64) -> Vec<f64> {
    let (top, bottom) = ((2.0 * PI * low).cos(), (2.0 * PI * high).cos());
    let whole = (low == 0.0 && high == 0.5) || n <= 3;
    let (middle, half) = if whole {
        (0.0, 1.0)
    } else {
        ((top + bottom) / 2.0, (top - bottom) / 2.0)
    };
    let count = 2 * n - 1;
    let samples: Vec<f64> = (0..n)
        .map(|j| a.at(middle + half * (2.0 * PI * j as f64 / count as f64).cos()))
        .collect();
    let series: Vec<f64> = (0..n)
        .map(|k| {
            let sum: f64 = (1..n)
                .map(|j| samples[j] * (2.0 * PI * ((k * j) % count) as f64 / count as f64).cos())
                .sum();
            let value = (samples[0] + 2.0 * sum) / count as f64;
            if k == 0 { value } else { 2.0 * value }
        })
        .collect();
    if whole {
        series
    } else {
        substitute(&series, 1.0 / half, -middle / half)
    }
}

/// `scipy.signal.remez`: the `numtaps` taps of the filter whose largest weighted error from
/// `desired` over the `bands` is smallest. `bands` holds the two edges of each band, as parts of
/// the sample rate from 0 to 0.5; `desired` and `weight` one number for each band.
pub fn remez(
    numtaps: usize,
    bands: &Array,
    desired: &Array,
    weight: &Array,
    kind: RemezType,
    maxiter: usize,
    grid_density: usize,
) -> Result<Array> {
    let (bands, desired, weight) = (real(bands)?, real(desired)?, real(weight)?);
    if numtaps < 2 {
        return Err(value("The number of taps must be greater than 1.".into()));
    }
    if bands.len() != 2 * desired.len() || weight.len() != desired.len() || desired.is_empty() {
        return Err(value(
            "The inputs desired and weight must have same length.\n  The input bands must have \
             twice this length."
                .into(),
        ));
    }
    let mut last = 0.0;
    for &edge in &bands {
        if edge < last {
            return Err(value("Bands must be monotonic starting at zero.".into()));
        }
        if edge > 0.5 {
            return Err(value(
                "Band edges should be less than 1/2 the sampling frequency".into(),
            ));
        }
        last = edge;
    }
    let odd_symmetry = kind != RemezType::Bandpass;
    let odd_length = numtaps % 2 == 1;
    // The number of cosines in the approximation.
    let r = numtaps / 2 + usize::from(odd_length && !odd_symmetry);
    let step = 0.5 / (grid_density * r) as f64;

    let mut grid = Grid {
        f: Vec::new(),
        des: Vec::new(),
        weight: Vec::new(),
        starts: Vec::new(),
    };
    let most = grid_density * (numtaps.div_ceil(2) + 2);
    for (band, edges) in bands.as_chunks::<2>().0.iter().enumerate() {
        let mut low = edges[0];
        // Antisymmetric filters have no gain at the frequency 0.
        if band == 0 && odd_symmetry && low < step {
            low = step;
        }
        let high = edges[1];
        let start = grid.f.len();
        let mut f = low;
        loop {
            grid.f.push(f);
            if grid.f.len() > most {
                return Err(value("the grid of frequencies is too dense".into()));
            }
            f += step;
            if f > high {
                break;
            }
        }
        *grid.f.last_mut().expect("a point") = high;
        for i in start..grid.f.len() {
            let f = grid.f[i];
            let (mut d, mut w) = (desired[band], weight[band]);
            if kind == RemezType::Differentiator {
                if d >= 0.0001 {
                    w /= f;
                }
                d *= f;
            }
            grid.des.push(d);
            grid.weight.push(w);
            grid.starts.push(i == start);
        }
    }
    let mut ngrid = grid.f.len();
    if odd_symmetry == odd_length && grid.f[ngrid - 1] > 0.5 - step {
        ngrid -= 1;
    }
    if ngrid < r + 1 {
        return Err(value(format!(
            "Band edges are too close together to build the dense frequency grid: it has only \
             {ngrid} point(s) but at least {} (one per extremal frequency) are required. Widen the \
             bands, reduce numtaps, or increase grid_density.",
            r + 1
        )));
    }
    grid.f.truncate(ngrid);
    grid.des.truncate(ngrid);
    grid.weight.truncate(ngrid);
    grid.starts.truncate(ngrid);
    // The other types are a fixed factor times a sum of cosines.
    for i in 0..ngrid {
        let f = grid.f[i];
        let q = match (odd_symmetry, odd_length) {
            (false, true) => 1.0,
            (false, false) => (PI * f).cos(),
            (true, false) => (PI * f).sin(),
            (true, true) => (2.0 * PI * f).sin(),
        };
        grid.des[i] /= q;
        grid.weight[i] *= q;
    }
    let x: Vec<f64> = grid.f.iter().map(|f| (2.0 * PI * f).cos()).collect();

    let spacing = (ngrid - 1) as f64 / r as f64;
    let mut extrema: Vec<usize> = (0..r).map(|j| (j as f64 * spacing) as usize).collect();
    extrema.push(ngrid - 1);
    let mut deviation = -1.0;
    let mut approximation;
    let mut iteration = 0;
    loop {
        iteration += 1;
        let xs: Vec<f64> = extrema.iter().map(|&i| x[i]).collect();
        let w = weights(&xs);
        let (mut num, mut den) = (0.0, 0.0);
        for (j, (&i, &w)) in extrema.iter().zip(&w).enumerate() {
            let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
            num += w * grid.des[i];
            den += sign * w / grid.weight[i];
        }
        let dev = num / den;
        let y = extrema
            .iter()
            .enumerate()
            .map(|(j, &i)| {
                let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                grid.des[i] - sign * dev / grid.weight[i]
            })
            .collect();
        approximation = Barycentric {
            x: xs,
            y,
            weights: w,
        };
        let failed = || {
            value(format!(
                "Failure to converge at iteration {iteration}, try reducing transition band width.\n"
            ))
        };
        if !dev.is_finite() || dev.abs() < deviation * (1.0 - 1e-6) {
            return Err(failed());
        }
        deviation = dev.abs();
        let error: Vec<f64> = (0..ngrid)
            .map(|i| grid.weight[i] * (grid.des[i] - approximation.at(x[i])))
            .collect();
        let largest = error.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        if largest - deviation <= 1e-9 * deviation || iteration >= maxiter {
            break;
        }
        let next = exchange(&grid, &error, &extrema, r + 1)
            .unwrap_or_else(|| single_exchange(&error, &extrema, dev));
        if next == extrema {
            break;
        }
        extrema = next;
    }

    let alpha = cosine_series(&approximation, r, grid.f[0], grid.f[ngrid - 1]);
    let at = |k: usize| alpha.get(k).copied().unwrap_or(0.0);
    let mut h = vec![0.0; numtaps];
    let middle = numtaps / 2;
    match (odd_symmetry, odd_length) {
        (false, true) => {
            h[middle] = at(0);
            for m in 1..r {
                h[middle - m] = at(m) / 2.0;
                h[middle + m] = at(m) / 2.0;
            }
        }
        (false, false) => {
            for m in 0..r {
                let b = if m == 0 {
                    at(0) + at(1) / 2.0
                } else {
                    (at(m) + at(m + 1)) / 2.0
                };
                h[r - 1 - m] = b / 2.0;
                h[r + m] = b / 2.0;
            }
        }
        (true, true) => {
            for m in 1..=r {
                let c = if m == 1 {
                    at(0) - at(2) / 2.0
                } else {
                    (at(m - 1) - at(m + 1)) / 2.0
                };
                h[middle - m] = c / 2.0;
                h[middle + m] = -c / 2.0;
            }
        }
        (true, false) => {
            for m in 0..r {
                let d = if m == 0 {
                    at(0) - at(1) / 2.0
                } else {
                    (at(m) - at(m + 1)) / 2.0
                };
                h[r - 1 - m] = d / 2.0;
                h[r + m] = -d / 2.0;
            }
        }
    }
    vector(h)
}
