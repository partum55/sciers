//! Exact distributions of rank statistics when the hypothesis holds, counted by their generating
//! functions and by paths on a lattice.

use std::collections::HashMap;

/// The most operations an exact distribution may take.
const LIMIT: f64 = 4e9;

/// A distribution on `0..=max` that is symmetric about `max / 2`.
pub(crate) struct Symmetric {
    /// The probabilities up to the middle.
    half: Vec<f64>,
    max: usize,
}

impl Symmetric {
    /// The probability of at most `k`.
    pub(crate) fn cdf(&self, k: f64) -> f64 {
        if k.is_nan() {
            f64::NAN
        } else if k < 0.0 {
            0.0
        } else if k >= self.max as f64 {
            1.0
        } else {
            let k = k.floor() as usize;
            if k < self.half.len() {
                self.half[..=k].iter().sum::<f64>().min(1.0)
            } else {
                (1.0 - self.half[..self.max - k].iter().sum::<f64>()).max(0.0)
            }
        }
    }

    /// The probability of at least `k`.
    pub(crate) fn sf(&self, k: f64) -> f64 {
        self.cdf(self.max as f64 - k)
    }
}

/// The lower half of a product of polynomials of probabilities with the degree `max`, if it can
/// be had with `factors` of them.
fn half_of(max: f64, factors: usize) -> Option<Vec<f64>> {
    let length = (max / 2.0).floor() + 1.0;
    if !(length * factors.max(1) as f64 <= LIMIT && length <= 1e8) {
        return None;
    }
    let mut p = vec![0.0; length as usize];
    p[0] = 1.0;
    Some(p)
}

/// `p (1 - q^a)`.
fn times(p: &mut [f64], a: usize) {
    for i in (a..p.len()).rev() {
        p[i] -= p[i - a];
    }
}

/// `p / (1 - q^a)`.
fn over(p: &mut [f64], a: usize) {
    for i in a..p.len() {
        p[i] += p[i - a];
    }
}

/// The number of inversions of a random permutation of `n`: Kendall's discordant pairs.
pub(crate) fn inversions(n: usize) -> Option<Symmetric> {
    let max = n.checked_mul(n.saturating_sub(1))? / 2;
    let mut p = half_of(max as f64, n)?;
    for j in 2..=n {
        times(&mut p, j);
        over(&mut p, 1);
        p.iter_mut().for_each(|v| *v /= j as f64);
    }
    Some(Symmetric { half: p, max })
}

/// Mann and Whitney's `U` of samples of `m` and `n`: a Gaussian binomial coefficient.
pub(crate) fn mann_whitney(m: usize, n: usize) -> Option<Symmetric> {
    let (m, n) = (m.min(n), m.max(n));
    let max = m.checked_mul(n)?;
    let mut p = half_of(max as f64, m)?;
    for i in 1..=m {
        times(&mut p, n + i);
        over(&mut p, i);
        p.iter_mut().for_each(|v| *v *= i as f64 / (n + i) as f64);
    }
    Some(Symmetric { half: p, max })
}

/// The sum of the ranks, among `1..=n`, that a fair coin each makes positive.
pub(crate) fn signed_rank(n: usize) -> Option<Symmetric> {
    let max = n.checked_mul(n + 1)? / 2;
    // The polynomial of the first `i` ranks ends at `i (i + 1) / 2`, so about half of the
    // operations of a full table are taken.
    let mut p = half_of(max as f64, n / 2)?;
    let mut top = 0;
    for i in 1..=n {
        top = (top + i).min(p.len() - 1);
        // Halves of `p + p q^i`, from the top down, in blocks that do not overlap their source.
        let mut end = top + 1;
        while end > i {
            let start = end.saturating_sub(i).max(i);
            let (low, high) = p.split_at_mut(start);
            for (v, &w) in high[..end - start].iter_mut().zip(&low[start - i..]) {
                *v = 0.5 * (*v + w);
            }
            end = start;
        }
        p[..end].iter_mut().for_each(|v| *v *= 0.5);
    }
    Some(Symmetric { half: p, max })
}

/// The probabilities of the Ansari-Bradley statistic: the sum, over a random `m` of `m + n`
/// places, of the distance of the place from the nearer end.
pub(crate) fn ansari_bradley(m: usize, n: usize) -> Vec<f64> {
    let total = m + n;
    let largest = (total + 1) * (total + 1) / 4 + 1;
    let mut count = vec![vec![0.0; largest]; m + 1];
    count[0][0] = 1.0;
    for place in 1..=total {
        let score = place.min(total + 1 - place);
        for k in (1..=m.min(place)).rev() {
            let (less, rest) = count.split_at_mut(k);
            for (c, &b) in rest[0].iter_mut().skip(score).zip(&less[k - 1]) {
                *c += b;
            }
        }
    }
    let mut p = count.swap_remove(m);
    let all: f64 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= all);
    p
}

/// The probability that Page's `L` of `m` rankings of `n` things is at least `l`.
pub(crate) fn page_sf(l: f64, m: usize, n: usize) -> Option<f64> {
    if !(1..=14).contains(&n) {
        return None;
    }
    // One ranking: the sum of place times rank over the permutations, place by place.
    let mut count: Vec<Vec<f64>> = vec![Vec::new(); 1 << n];
    count[0] = vec![1.0];
    for used in 0..(1_usize << n) - 1 {
        let here = std::mem::take(&mut count[used]);
        let place = used.count_ones() as usize + 1;
        for rank in (1..=n).filter(|r| used & (1 << (r - 1)) == 0) {
            let next = &mut count[used | (1 << (rank - 1))];
            next.resize(next.len().max(here.len() + place * rank), 0.0);
            for (c, &b) in next[place * rank..].iter_mut().zip(&here) {
                *c += b;
            }
        }
    }
    let one = count.pop()?;
    let all: f64 = one.iter().sum();
    let lowest = one.iter().position(|&v| v > 0.0)?;
    let one: Vec<f64> = one[lowest..].iter().map(|v| v / all).collect();
    if (m as f64).powi(2) * (one.len() as f64).powi(2) > 2.0 * LIMIT {
        return None;
    }
    let mut sum = vec![1.0];
    for _ in 0..m {
        let mut next = vec![0.0; sum.len() + one.len() - 1];
        for (i, &a) in sum.iter().enumerate() {
            for (c, &b) in next[i..].iter_mut().zip(&one) {
                *c += a * b;
            }
        }
        sum = next;
    }
    let from = (l - (m * lowest) as f64)
        .ceil()
        .clamp(0.0, sum.len() as f64) as usize;
    Some(sum[from..].iter().sum::<f64>().min(1.0))
}

pub(crate) fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The probability that the distribution functions of two random samples of `m` and `n` differ
/// by `h / lcm(m, n)` or more: the first minus the second, or either way round.
pub(crate) fn smirnov_two_sample(m: usize, n: usize, h: f64, both: bool) -> Option<f64> {
    if h <= 0.0 {
        return Some(1.0);
    }
    if m == n {
        return Some(smirnov_equal(n, h as usize, both));
    }
    if (m + 1) as f64 * (n + 1) as f64 > LIMIT {
        return None;
    }
    let g = gcd(m, n);
    let (up, down) = ((n / g) as i64, (m / g) as i64);
    let h = h as i64;
    // The probability that a path from the origin has been outside by the time it is at (i, j).
    let mut row = vec![0.0; n + 1];
    for i in 0..=m {
        for j in 0..=n {
            let mut gap = i as i64 * up - j as i64 * down;
            if both {
                gap = gap.abs();
            }
            row[j] = if gap >= h {
                1.0
            } else if i + j == 0 {
                0.0
            } else {
                let left = if j == 0 { 0.0 } else { row[j - 1] };
                (i as f64 * row[j] + j as f64 * left) / (i + j) as f64
            };
        }
    }
    Some(row[n])
}

/// [`smirnov_two_sample`] of two samples of `n`, by the reflection principle: of the `C(2n, n)`
/// paths, `C(2n, n + h)` reach a gap of `h` one way, and the two ways alternate in the sum.
fn smirnov_equal(n: usize, h: usize, both: bool) -> f64 {
    let (mut ratio, mut j, mut sum, mut sign) = (1.0, 0, 0.0, 2.0);
    for k in 1..=n / h {
        // C(2n, n + kh) / C(2n, n), from the one before.
        while j < k * h {
            ratio *= (n - j) as f64 / (n + j + 1) as f64;
            j += 1;
        }
        if !both {
            return ratio;
        }
        sum += sign * ratio;
        sign = -sign;
        if ratio < 1e-17 * sum {
            break;
        }
    }
    sum.clamp(0.0, 1.0)
}

/// The probability that the two-sample Cramér-von Mises `U` of random samples of `m` and `n` is at
/// least `u`, following `_pval_cvm_2samp_exact` of `scipy/stats/_hypotests.py`.
pub(crate) fn cramer_von_mises_two_sample(u: f64, m: usize, n: usize) -> Option<f64> {
    if m.checked_mul(n)? > 10_000 {
        return None;
    }
    let g = gcd(m, n);
    let lcm = m / g * n;
    let (a, b) = ((lcm / m) as i64, (lcm / n) as i64);
    let (mf, nf, lf) = (m as f64, n as f64, lcm as f64);
    let mn = mf * nf;
    let bound = (lf * lf * (mf + nf) * (6.0 * u - mn * (4.0 * mn - 1.0)) / (6.0 * mn * mn)).floor();
    // For the paths to (v, u), how many there are with each sum of squared gaps.
    let mut at: Vec<HashMap<i64, f64>> = vec![HashMap::new(); m + 1];
    at[0].insert(0, 1.0);
    for j in 0..=n {
        let mut before: HashMap<i64, f64> = HashMap::new();
        for (v, here) in at.iter_mut().enumerate() {
            let gap = a * v as i64 - b * j as i64;
            let mut merged = before;
            for (&k, &c) in here.iter() {
                *merged.entry(k).or_insert(0.0) += c;
            }
            here.clear();
            here.extend(merged.iter().map(|(&k, &c)| (k + gap * gap, c)));
            before = here.clone();
        }
    }
    let all: f64 = at[m].values().sum();
    let beyond: f64 = at[m]
        .iter()
        .filter(|&(&k, _)| k as f64 >= bound)
        .map(|(_, &c)| c)
        .sum();
    Some(beyond / all)
}
