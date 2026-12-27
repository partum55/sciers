//! Quasi-Monte Carlo: Sobol' and van der Corput sequences and the discrepancy of samples.

use crate::par;

/// Joe and Kuo's primitive polynomials and initial direction numbers `new-joe-kuo-6`, packed in
/// bits: for every dimension from the second, the degree `s` in 5, the coefficients `a` in
/// `s - 1`, and `(m_i - 1) / 2` in `i - 1` for `i` from 1 to `s`. See `THIRD_PARTY.md`.
static JOE_KUO: &[u8] = include_bytes!("sobol_joe_kuo.bin");

/// The most dimensions of a [`Sobol`] sequence.
pub const SOBOL_DIMENSIONS: usize = 21201;

/// The points of a Sobol' sequence in Gray code order, in the unit cube of `dim` dimensions.
///
/// ```
/// use sciers::stats::statistics::Sobol;
///
/// let mut sobol = Sobol::new(2, 30).unwrap();
/// let mut points = [0.0; 8];
/// sobol.draw(&mut points);
/// assert_eq!(points, [0.0, 0.0, 0.5, 0.5, 0.75, 0.25, 0.25, 0.75]);
/// ```
pub struct Sobol {
    dim: usize,
    bits: usize,
    /// `bits` direction numbers for every dimension.
    directions: Vec<u64>,
    /// The first point, as integers: the digital shift of a scrambled sequence.
    shift: Vec<u64>,
    state: Vec<u64>,
    generated: u64,
}

impl Sobol {
    /// The sequence of `dim` dimensions with `bits` bits, which has `2^bits` points; `None` if
    /// there are more than [`SOBOL_DIMENSIONS`] dimensions or `bits` is not in `1..=64`.
    #[must_use]
    pub fn new(dim: usize, bits: usize) -> Option<Self> {
        if dim > SOBOL_DIMENSIONS || !(1..=64).contains(&bits) {
            return None;
        }
        let mut directions = vec![0_u64; dim * bits];
        let mut at = 0;
        let mut take = |width: usize| -> u64 {
            let value = (0..width).fold(0, |v, i| {
                v | u64::from(JOE_KUO[(at + i) / 8] >> ((at + i) % 8) & 1) << i
            });
            at += width;
            value
        };
        for (d, v) in directions.chunks_exact_mut(bits).enumerate() {
            if d == 0 {
                v.fill(1);
            } else {
                let s = take(5) as usize;
                let a = take(s - 1);
                for i in 0..s {
                    let m = take(i) << 1 | 1;
                    if let Some(slot) = v.get_mut(i) {
                        *slot = m;
                    }
                }
                // Bratley and Fox's recurrence.
                let poly = 1 << s | a << 1 | 1_u64;
                for j in s..bits {
                    let mut next = v[j - s];
                    for k in 0..s {
                        if poly >> (s - 1 - k) & 1 == 1 {
                            next ^= v[j - k - 1].wrapping_shl(k as u32 + 1);
                        }
                    }
                    v[j] = next;
                }
            }
            for (j, value) in v.iter_mut().enumerate() {
                *value = value.wrapping_shl((bits - 1 - j) as u32);
            }
        }
        Some(Self {
            dim,
            bits,
            directions,
            shift: vec![0; dim],
            state: vec![0; dim],
            generated: 0,
        })
    }

    /// The direction numbers, the digital shift and the number of points drawn: what
    /// [`Sobol::restore`] takes to go on from here.
    #[must_use]
    pub fn parts(&self) -> (&[u64], &[u64], u64) {
        (&self.directions, &self.shift, self.generated)
    }

    /// The sequence of [`Sobol::parts`]; `None` if they do not fit `dim` and `bits`.
    #[must_use]
    pub fn restore(
        dim: usize,
        bits: usize,
        directions: Vec<u64>,
        shift: Vec<u64>,
        generated: u64,
    ) -> Option<Self> {
        let fits = dim <= SOBOL_DIMENSIONS
            && (1..=64).contains(&bits)
            && directions.len() == dim * bits
            && shift.len() == dim;
        fits.then(|| {
            let mut out = Self {
                dim,
                bits,
                directions,
                state: shift.clone(),
                shift,
                generated: 0,
            };
            out.skip(generated);
            out
        })
    }

    /// The number of dimensions.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Scrambles the sequence by a left matrix scramble and a digital shift, and starts it anew.
    ///
    /// `shift` holds `bits` random bits for every dimension, the lowest first, and `matrices` a
    /// `bits` by `bits` matrix of random bits for every dimension, of which the part below the
    /// diagonal is used.
    ///
    /// # Panics
    ///
    /// If the lengths are not `dim * bits` and `dim * bits * bits`.
    pub fn scramble(&mut self, shift: &[u64], matrices: &[u64]) {
        let bits = self.bits;
        assert_eq!(shift.len(), self.dim * bits);
        assert_eq!(matrices.len(), self.dim * bits * bits);
        for (d, start) in self.shift.iter_mut().enumerate() {
            *start = (0..bits).fold(0, |v, j| v | (shift[d * bits + j] & 1) << j);
            // The rows of the lower triangular matrix with a unit diagonal, first column highest.
            let rows: Vec<u64> = (0..bits)
                .map(|p| {
                    let row = &matrices[(d * bits + p) * bits..][..bits];
                    (0..p).fold(1 << (bits - 1 - p), |v, k| {
                        v | (row[k] & 1) << (bits - 1 - k)
                    })
                })
                .collect();
            for v in &mut self.directions[d * bits..][..bits] {
                *v = rows.iter().enumerate().fold(0, |out, (p, row)| {
                    out | u64::from((row & *v).count_ones() & 1) << (bits - 1 - p)
                });
            }
        }
        self.reset();
    }

    /// Starts the sequence anew.
    pub fn reset(&mut self) {
        self.state.copy_from_slice(&self.shift);
        self.generated = 0;
    }

    /// Fills `out`, `dim` coordinates for each point, with the next points.
    ///
    /// # Panics
    ///
    /// If that would pass the `2^bits` points of the sequence.
    pub fn draw(&mut self, out: &mut [f64]) {
        if self.dim == 0 {
            return;
        }
        let scale = 0.5_f64.powi(self.bits as i32);
        for point in out.chunks_exact_mut(self.dim) {
            if self.generated > 0 {
                // The bit in which the Gray codes of the last index and of this one differ.
                let bit = (self.generated - 1).trailing_ones() as usize;
                assert!(bit < self.bits, "the Sobol' sequence has no more points");
                for (d, state) in self.state.iter_mut().enumerate() {
                    *state ^= self.directions[d * self.bits + bit];
                }
            }
            self.generated += 1;
            for (x, &state) in point.iter_mut().zip(&self.state) {
                *x = state as f64 * scale;
            }
        }
    }

    /// Passes over `n` points, in a time that does not depend on `n`.
    pub fn skip(&mut self, n: u64) {
        self.generated = self.generated.saturating_add(n);
        let last = self.generated.saturating_sub(1);
        let gray = last ^ (last >> 1);
        for (d, state) in self.state.iter_mut().enumerate() {
            *state = (0..self.bits)
                .filter(|&b| gray >> b & 1 == 1)
                .fold(self.shift[d], |v, b| v ^ self.directions[d * self.bits + b]);
        }
    }
}

/// The terms `start..start + out.len()` of the van der Corput sequence of `base`, which is at
/// least 2.
///
/// `permutations` scrambles it: rows of `base` values, one permutation of the digits for every
/// place, from the first digit after the point. Only as many digits as there are rows are used.
///
/// # Panics
///
/// If `base < 2`, or the length of `permutations` is not a multiple of `base`.
pub fn van_der_corput(base: u64, start: u64, permutations: Option<&[u64]>, out: &mut [f64]) {
    assert!(base >= 2);
    let inverse = 1.0 / base as f64;
    let work = out.len().saturating_mul(64);
    let chunks: Vec<&mut [f64]> = out.chunks_mut(1024).collect();
    par::for_each(chunks, work, |c, chunk| {
        for (i, x) in chunk.iter_mut().enumerate() {
            let mut quotient = start.saturating_add((c * 1024 + i) as u64);
            let (mut place, mut sum) = (inverse, 0.0);
            // The last digit; a division of 32 bits takes a third of the time.
            let digit = |q: &mut u64| {
                if let (Ok(small), Ok(base)) = (u32::try_from(*q), u32::try_from(base)) {
                    *q = u64::from(small / base);
                    return u64::from(small % base);
                }
                let last = *q % base;
                *q /= base;
                last
            };
            match permutations {
                None => {
                    while quotient > 0 {
                        sum += digit(&mut quotient) as f64 * place;
                        place *= inverse;
                    }
                }
                Some(permutations) => {
                    for row in permutations.chunks_exact(base as usize) {
                        sum += row[digit(&mut quotient) as usize] as f64 * place;
                        place *= inverse;
                    }
                }
            }
            *x = sum;
        }
    });
}

/// How a [`discrepancy`] measures the distance from uniformity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Discrepancy {
    /// Centered.
    Centered,
    /// Wrap around.
    WrapAround,
    /// Mixture.
    Mixture,
    /// The `L2` star discrepancy.
    L2Star,
}

/// The sum over all pairs of rows of the product over the columns of `term`.
fn pairs(sample: &[f64], dim: usize, term: impl Fn(f64, f64) -> f64 + Sync) -> f64 {
    let n = sample.len() / dim.max(1);
    let mut sums = vec![0.0; n];
    let work = n.saturating_mul(sample.len());
    par::for_each(sums.iter_mut().collect(), work, |i, sum| {
        let a = &sample[i * dim..][..dim];
        for b in sample.chunks_exact(dim) {
            *sum += a.iter().zip(b).fold(1.0, |p, (&x, &y)| p * term(x, y));
        }
    });
    sums.iter().sum()
}

/// The discrepancy of the points of `sample`, `dim` coordinates each, in the unit cube.
///
/// With `iterative`, the points count one more, for [`update_discrepancy`].
#[must_use]
pub fn discrepancy(sample: &[f64], dim: usize, method: Discrepancy, iterative: bool) -> f64 {
    let rows = sample.len() / dim.max(1);
    let n = rows as f64 + f64::from(iterative);
    let d = dim as f64;
    let single = |term: fn(f64) -> f64| -> f64 {
        sample
            .chunks_exact(dim.max(1))
            .map(|row| row.iter().fold(1.0, |p, &x| p * term(x)))
            .sum()
    };
    let off = |x: f64| (x - 0.5).abs();
    match method {
        Discrepancy::Centered => {
            let one = single(|x| 1.0 + 0.5 * (x - 0.5).abs() - 0.5 * ((x - 0.5) * (x - 0.5)));
            let two = pairs(sample, dim, |x, y| {
                1.0 + 0.5 * off(x) + 0.5 * off(y) - 0.5 * (x - y).abs()
            });
            (13.0_f64 / 12.0).powf(d) - 2.0 / n * one + 1.0 / (n * n) * two
        }
        Discrepancy::WrapAround => {
            let two = pairs(sample, dim, |x, y| {
                let gap = (x - y).abs();
                1.5 - gap + gap * gap
            });
            -(4.0_f64 / 3.0).powf(d) + 1.0 / (n * n) * two
        }
        Discrepancy::Mixture => {
            let one =
                single(|x| 5.0 / 3.0 - 0.25 * (x - 0.5).abs() - 0.25 * ((x - 0.5) * (x - 0.5)));
            let two = pairs(sample, dim, |x, y| {
                let gap = (x - y).abs();
                15.0 / 8.0 - 0.25 * off(x) - 0.25 * off(y) - 0.75 * gap + 0.5 * gap * gap
            });
            (19.0_f64 / 12.0).powf(d) - 2.0 / n * one + 1.0 / (n * n) * two
        }
        Discrepancy::L2Star => {
            let one = single(|x| 1.0 - x * x);
            let two = pairs(sample, dim, |x, y| 1.0 - x.max(y));
            (3.0_f64.powf(-d) - (1.0 / n) * 2.0_f64.powf(1.0 - d) * one + 1.0 / (n * n) * two)
                .sqrt()
        }
    }
}

/// The centered discrepancy of `sample` with the point `new` added, from `initial`, that of
/// `sample` with `iterative`.
#[must_use]
pub fn update_discrepancy(new: &[f64], sample: &[f64], initial: f64) -> f64 {
    let dim = new.len();
    let n = (sample.len() / dim.max(1) + 1) as f64;
    let off: Vec<f64> = new.iter().map(|x| (x - 0.5).abs()).collect();
    let single = off
        .iter()
        .fold(1.0, |p, &a| p * (1.0 + 0.5 * a - 0.5 * a * a));
    let cross: f64 = sample
        .chunks_exact(dim.max(1))
        .map(|row| {
            row.iter()
                .zip(new)
                .zip(&off)
                .fold(1.0, |p, ((&x, &y), &a)| {
                    p * (1.0 + 0.5 * a + 0.5 * (x - 0.5).abs() - 0.5 * (y - x).abs())
                })
        })
        .sum();
    let own = off.iter().fold(1.0, |p, &a| p * (1.0 + a));
    initial + (-2.0 / n) * single + cross * (2.0 / (n * n)) + 1.0 / (n * n) * own
}

/// The centered discrepancy of `sample` after its points `i` and `j` exchange their coordinate
/// `k`, from `disc`, that before: Jin, Chen and Sudjianto's update.
#[must_use]
pub fn swapped_discrepancy(sample: &[f64], dim: usize, [i, j, k]: [usize; 3], disc: f64) -> f64 {
    let n = (sample.len() / dim) as f64;
    let row = |r: usize| &sample[r * dim..][..dim];
    let z = |x: f64| x - 0.5;
    let cross = |a: &[f64], b: &[f64]| {
        a.iter().zip(b).fold(1.0, |p, (&x, &y)| {
            p * (0.5 * (2.0 + z(x).abs() + z(y).abs() - (z(x) - z(y)).abs()))
        }) / (n * n)
    };
    let grown = |a: &[f64]| a.iter().fold(1.0, |p, &x| p * (1.0 + z(x).abs()));
    let spread = |a: &[f64]| {
        a.iter().fold(1.0, |p, &x| {
            p * (1.0 + 0.5 * z(x).abs() - 0.5 * z(x) * z(x))
        })
    };
    let (first, second) = (row(i), row(j));
    let (zi, zj) = (z(first[k]).abs(), z(second[k]).abs());
    let sum: f64 = sample
        .chunks_exact(dim)
        .enumerate()
        .filter(|&(r, _)| r != i && r != j)
        .map(|(_, other)| {
            let zk = z(other[k]);
            let part = |x: f64| 2.0 + z(x).abs() + zk.abs() - (z(x) - zk).abs();
            let gamma = part(second[k]) / part(first[k]);
            let (ci, cj) = (cross(first, other), cross(second, other));
            gamma * ci - ci + cj / gamma - cj
        })
        .sum();
    let (g_i, g_j) = (grown(first), grown(second));
    let (h_i, h_j) = (spread(first), spread(second));
    let own = |g: f64, h: f64| g / (n * n) - 2.0 / n * h;
    let alpha = (1.0 + zj) / (1.0 + zi);
    let beta = (2.0 - zj) / (2.0 - zi);
    let new_i = g_i * alpha / (n * n) - 2.0 * alpha * beta * h_i / n;
    let new_j = g_j / (n * n * alpha) - 2.0 * h_j / (n * alpha * beta);
    disc + new_i - own(g_i, h_i) + new_j - own(g_j, h_j) + 2.0 * sum
}

/// How many of `draws`, numbers in `[0, 1)`, fall into each of the categories of probabilities
/// `p`, added to `counts`.
///
/// The cumulative probabilities and the draws are rounded to single precision, as SciPy's
/// `MultinomialQMC` rounds them.
pub fn categorize(draws: &[f64], p: &[f64], counts: &mut [f64]) {
    let mut total = 0.0_f32;
    let cumulative: Vec<f64> = p
        .iter()
        .map(|&v| {
            total = (f64::from(total) + v) as f32;
            f64::from(total)
        })
        .collect();
    let Some(last) = p.len().checked_sub(1) else {
        return;
    };
    for &draw in draws {
        let value = f64::from(draw as f32);
        counts[cumulative[..last].partition_point(|&c| value > c)] += 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skipping_is_drawing() {
        let mut a = Sobol::new(5, 30).unwrap();
        let mut all = vec![0.0; 5 * 70];
        a.draw(&mut all);
        for skip in [0, 1, 2, 31, 64] {
            a.reset();
            a.skip(skip);
            let mut next = [0.0; 5];
            a.draw(&mut next);
            assert_eq!(next, all[5 * skip as usize..][..5]);
        }
    }

    #[test]
    fn the_last_dimension_is_there() {
        let mut a = Sobol::new(SOBOL_DIMENSIONS, 18).unwrap();
        let mut points = vec![0.0; 2 * SOBOL_DIMENSIONS];
        a.draw(&mut points);
        assert!(points[SOBOL_DIMENSIONS..].iter().all(|&x| x == 0.5));
    }
}
