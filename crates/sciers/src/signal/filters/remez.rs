//! The design of equiripple FIR filters by the Remez exchange of Parks and McClellan.
//!
//! Written from the algorithm (J. H. McClellan, T. W. Parks and L. R. Rabiner, 1973), not from
//! SciPy's `_sigtools`. The grid and the search for the extremal frequencies are those of their
//! program: where a design is ill-conditioned, another way to the optimum ends in another filter.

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
}

/// From the point `at`, of error `best`, the last of `onwards` up to which the error keeps growing.
fn climb(
    error: impl Fn(usize) -> f64,
    mut at: usize,
    mut best: f64,
    onwards: impl Iterator<Item = usize>,
) -> (usize, f64) {
    for i in onwards {
        let e = error(i);
        if e <= best {
            break;
        }
        (at, best) = (i, e);
    }
    (at, best)
}

/// The next reference, by the search of the paper's program. In turn, each point moves to where the
/// error of its sign grows past the deviation, between its neighbours; then one point beyond an end
/// may take the place of the point at the other end. `error` is that of the last approximation,
/// whose errors at the `old` points are `dev` with alternating signs.
fn exchange(error: impl Fn(usize) -> f64, ngrid: usize, old: &[usize], dev: f64) -> Vec<usize> {
    let (count, level) = (old.len(), dev.abs());
    // The error with the sign that the point `j` of the reference has turned into a maximum.
    let signed = |j: usize, i: usize| {
        let sign = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
        sign * dev.signum() * error(i)
    };
    let mut new = old.to_vec();
    let mut levels = vec![level; count];
    // The first point that the point `j` may move to, and whether a point has moved.
    let (mut floor, mut moved) = (0, false);
    for j in 0..count {
        let here = old[j];
        let ceiling = old.get(j + 1).copied().unwrap_or(ngrid);
        let error = |i: usize| signed(j, i);
        let larger = |&i: &usize| error(i) > level;
        let up = |i: usize| climb(error, i, error(i), i + 1..ceiling);
        let down = |i: usize| climb(error, i, error(i), (floor..i).rev());
        let found = if here + 1 < ceiling && larger(&(here + 1)) {
            Some(up(here + 1))
        } else {
            // The neighbour below. Until a point has moved, any point between the neighbours.
            let reach = if moved { 1 } else { ngrid };
            let below = (floor..here).rev().take(reach).find(larger).map(down);
            // And then any point further above.
            let above = || (!moved).then(|| (here + 2..ceiling).find(larger)).flatten();
            below.or_else(|| above().map(up))
        };
        floor = here + 1;
        if let Some((i, best)) = found {
            // A point that went up bounds the next one where it is now.
            floor = floor.max(i + 1);
            (new[j], levels[j], moved) = (i, best, true);
        }
    }

    // A point before the first one with the other sign, and one after the last.
    let (start, end) = (old[0].min(new[0]), old[count - 1].max(new[count - 1]));
    let before = |i: usize| signed(1, i);
    let first = (0..start)
        .find(|&i| before(i) > levels[count - 1] * 1.00001)
        .map(|i| climb(before, i, before(i), i + 1..start));
    let bar = first.map_or(levels[0], |(_, best)| levels[0].max(best));
    let after = |i: usize| signed(count, i);
    let last = (end + 1..ngrid)
        .rev()
        .find(|&i| after(i) > bar * 1.00001)
        .map(|i| climb(after, i, after(i), (end + 1..i).rev()));
    if let Some((i, _)) = last {
        new.remove(0);
        new.push(i);
    } else if let Some((i, _)) = first {
        new.pop();
        new.insert(0, i);
    }
    new
}

/// The series in `T_k(x)` of the series `c` in `T_k(a x + b)`, by Clenshaw's recurrence
/// `p_k = c_k + 2 (a x + b) p_(k+1) - p_(k+2)` on series in `x`, which loses less to rounding than
/// summing the expansions of the `T_k(a x + b)`.
fn substitute(c: &[f64], a: f64, b: f64) -> Vec<f64> {
    let n = c.len();
    let (mut next, mut after) = (vec![0.0; n], vec![0.0; n]);
    for (k, &ck) in c.iter().enumerate().rev() {
        let factor = if k == 0 { 1.0 } else { 2.0 };
        // `factor (a x + b) next - after`, with `x T_j = (T_(j+1) + T_|j-1|) / 2`.
        let mut p: Vec<f64> = next
            .iter()
            .zip(&after)
            .map(|(&v, &w)| factor * b * v - w)
            .collect();
        for (j, &v) in next.iter().enumerate().take(n - 1) {
            let half = factor * a * v / 2.0;
            p[j + 1] += if j == 0 { 2.0 * half } else { half };
            if j > 0 {
                p[j - 1] += half;
            }
        }
        p[0] += ck;
        after = std::mem::replace(&mut next, p);
    }
    next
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
    // The transform of the differences from the first sample, so that a constant comes out
    // exactly: the change of variable below can magnify its rounding by many orders.
    let mut series: Vec<f64> = (0..n)
        .map(|k| {
            let sum: f64 = (1..n)
                .map(|j| {
                    let turn = ((k * j) % count) as f64 / count as f64;
                    (samples[j] - samples[0]) * (2.0 * PI * turn).cos()
                })
                .sum();
            let value = 2.0 * sum / count as f64;
            if k == 0 { value } else { 2.0 * value }
        })
        .collect();
    series[0] += samples[0];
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
        let error = |i: usize| grid.weight[i] * (grid.des[i] - approximation.at(x[i]));
        let next = exchange(error, ngrid, &extrema, dev);
        if next == extrema || iteration >= maxiter {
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
