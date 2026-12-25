//! What needs the values in order: quantiles, ranks, the mode and estimates from spacings.

use std::cmp::Ordering;

use super::summary::{mean, sum, sum_by};
use crate::special;

/// The order of numbers, NaN last.
pub(crate) fn ascending(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

pub(crate) fn sorted(x: &[f64]) -> Vec<f64> {
    let mut y = x.to_vec();
    // The NaNs go to the end, and the integer comparison of the others is the faster one.
    let mut n = y.len();
    let mut i = 0;
    while i < n {
        if y[i].is_nan() {
            n -= 1;
            y.swap(i, n);
        } else {
            i += 1;
        }
    }
    y[..n].sort_unstable_by(f64::total_cmp);
    y
}

/// Puts at each index of `at`, which increase, the value that sorting would put there, with no
/// larger value before it and no smaller one after it: a sort of what is asked for only.
fn place(x: &mut [f64], at: &[usize]) {
    fn part(x: &mut [f64], first: usize, at: &[usize]) {
        let half = at.len() / 2;
        let Some(&k) = at.get(half) else { return };
        let (below, _, above) = x.select_nth_unstable_by(k - first, ascending);
        part(below, first, &at[..half]);
        part(above, k + 1, &at[half + 1..]);
    }
    part(x, 0, at);
}

/// `x` in as much order as [`quantile`] needs for the probabilities `p` of the first `n` values.
fn partly_sorted(x: &[f64], n: usize, p: &[f64], method: Method) -> Vec<f64> {
    if method == Method::HarrellDavis || p.len() > 8 {
        return sorted(x);
    }
    // Every method reads within two places of `p * n`.
    let mut at: Vec<usize> = p
        .iter()
        .filter(|p| (0.0..=1.0).contains(*p))
        .flat_map(|&p| {
            let j = (p * n as f64) as usize;
            (j.saturating_sub(2)..=j.saturating_add(2)).map(|i| i.min(n - 1))
        })
        .collect();
    at.sort_unstable();
    at.dedup();
    let mut y = x.to_vec();
    place(&mut y, &at);
    y
}

/// The difference of the quantiles `high` and `low`.
pub(crate) fn range(x: &[f64], low: f64, high: f64, method: Method) -> f64 {
    let y = partly_sorted(x, x.len(), &[low, high], method);
    quantile(&y, y.len(), high, method) - quantile(&y, y.len(), low, method)
}

/// The mean of the values but the `cut` smallest and the `cut` largest, of which there is one at
/// least.
pub(crate) fn trimmed_mean(x: &[f64], cut: usize) -> f64 {
    let end = x.len() - cut;
    if cut == 0 {
        return mean(x);
    }
    if cut >= end {
        return f64::NAN;
    }
    let mut y = x.to_vec();
    place(&mut y, &[cut, end - 1][..1 + usize::from(cut < end - 1)]);
    mean(&y[cut..end])
}

/// The median of values that hold no NaN. `x` comes back in another order.
pub(crate) fn median(x: &mut [f64]) -> f64 {
    let n = x.len();
    let (below, &mut upper, _) = x.select_nth_unstable_by(n / 2, ascending);
    if n % 2 == 1 {
        return upper;
    }
    let lower = below.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (lower + upper) / 2.0
}

/// The most frequent value, the smallest of them, and how often it occurs. All NaNs are one
/// value.
pub(crate) fn mode(x: &[f64]) -> (f64, usize) {
    let y = sorted(x);
    let mut best = (f64::NAN, 0);
    for group in y.chunk_by(|a, b| a == b || (a.is_nan() && b.is_nan())) {
        if group.len() > best.1 {
            best = (group[0], group.len());
        }
    }
    best
}

/// Which rank equal values get.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ties {
    /// The mean of the ranks that they take together.
    Average,
    Min,
    Max,
    /// As [`Min`](Ties::Min), without gaps after equal values.
    Dense,
    /// Ranks by their order in the array.
    Ordinal,
}

impl Ties {
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "average" => Ties::Average,
            "min" => Ties::Min,
            "max" => Ties::Max,
            "dense" => Ties::Dense,
            "ordinal" => Ties::Ordinal,
            _ => return None,
        })
    }
}

/// The ranks of values that hold no NaN, from 1.
pub(crate) fn ranks(x: &[f64], ties: Ties, out: &mut [f64]) {
    let mut at: Vec<usize> = (0..x.len()).collect();
    at.sort_by(|&i, &j| ascending(&x[i], &x[j]));
    let (mut start, mut group) = (0, 0);
    for equal in at.chunk_by(|&i, &j| x[i] == x[j]) {
        group += 1;
        for (k, &i) in equal.iter().enumerate() {
            out[i] = match ties {
                Ties::Average => start as f64 + (equal.len() as f64 + 1.0) / 2.0,
                Ties::Min => (start + 1) as f64,
                Ties::Max => (start + equal.len()) as f64,
                Ties::Dense => group as f64,
                Ties::Ordinal => (start + k + 1) as f64,
            };
        }
        start += equal.len();
    }
}

/// `1 - sum(t^3 - t) / (n^3 - n)` over the numbers `t` of equal values.
pub(crate) fn tie_correction(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    if n < 2.0 {
        return 1.0;
    }
    let y = sorted(x);
    let ties = y.chunk_by(|a, b| a == b).map(|g| {
        let t = g.len() as f64;
        t * t * t - t
    });
    1.0 - ties.sum::<f64>() / (n * n * n - n)
}

/// How a quantile is taken from values in order: the methods of Hyndman and Fan, the estimator of
/// Harrell and Davis, the four ways of `numpy.percentile`, and three for trimming.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    InvertedCdf,
    AveragedInvertedCdf,
    ClosestObservation,
    InterpolatedInvertedCdf,
    Hazen,
    Weibull,
    Linear,
    MedianUnbiased,
    NormalUnbiased,
    HarrellDavis,
    Lower,
    Midpoint,
    Higher,
    Nearest,
    RoundOutward,
    RoundInward,
    RoundNearest,
}

impl Method {
    /// The method that SciPy calls `name`.
    pub fn named(name: &str) -> Option<Self> {
        use Method::*;
        Some(match name {
            "inverted_cdf" => InvertedCdf,
            "averaged_inverted_cdf" => AveragedInvertedCdf,
            "closest_observation" => ClosestObservation,
            "interpolated_inverted_cdf" => InterpolatedInvertedCdf,
            "hazen" => Hazen,
            "weibull" => Weibull,
            "linear" => Linear,
            "median_unbiased" => MedianUnbiased,
            "normal_unbiased" => NormalUnbiased,
            "harrell-davis" => HarrellDavis,
            "lower" | "_lower" => Lower,
            "midpoint" | "_midpoint" => Midpoint,
            "higher" | "_higher" => Higher,
            "nearest" | "_nearest" => Nearest,
            "round_outward" => RoundOutward,
            "round_inward" => RoundInward,
            "round_nearest" => RoundNearest,
            _ => return None,
        })
    }

    fn discontinuous(self) -> bool {
        matches!(
            self,
            Method::InvertedCdf | Method::AveragedInvertedCdf | Method::ClosestObservation
        )
    }
}

/// The position `j` as an index of the first `n` values.
fn index(j: f64, n: usize) -> usize {
    (j.max(0.0) as usize).min(n.saturating_sub(1))
}

/// Between `y[j]` and `y[j + 1]`, at the position that `method` takes for `jg` and the floor
/// `j` of it.
fn between(y: &[f64], n: usize, jg: f64, j: f64, jp1: f64, method: Method) -> f64 {
    let fraction = jg - jg.floor();
    let mut g = match method {
        Method::InvertedCdf => f64::from(u8::from(fraction > 0.0)),
        Method::AveragedInvertedCdf => (1.0 + f64::from(u8::from(fraction > 0.0))) / 2.0,
        Method::ClosestObservation => {
            1.0 - f64::from(u8::from(fraction == 0.0 && j.rem_euclid(2.0) == 1.0))
        }
        _ => fraction,
    };
    if (method.discontinuous() && jg < 0.0) || j < 0.0 {
        g = 0.0;
    }
    (1.0 - g) * y[index(j, n)] + g * y[index(jp1, n)]
}

/// The shift of the position `p * n` of a method of Hyndman and Fan.
fn shift(p: f64, method: Method) -> f64 {
    match method {
        Method::ClosestObservation => -0.5,
        Method::Hazen => 0.5,
        Method::Weibull => p,
        Method::Linear => 1.0 - p,
        Method::MedianUnbiased => p / 3.0 + 1.0 / 3.0,
        Method::NormalUnbiased => p / 4.0 + 3.0 / 8.0,
        _ => 0.0,
    }
}

/// The quantile `p`, in `[0, 1]`, of the first `n` of the values `y` in order. `n` is not 0, and
/// only [`Method::HarrellDavis`] looks at the values after them.
pub(crate) fn quantile(y: &[f64], n: usize, p: f64, method: Method) -> f64 {
    let last = n as f64 - 1.0;
    match method {
        Method::HarrellDavis => {
            let (a, b) = (p * (n as f64 + 1.0), (1.0 - p) * (n as f64 + 1.0));
            let share = |i: usize| {
                let v = special::betainc(a, b, i as f64 / n as f64);
                if v.is_nan() { 0.0 } else { v }
            };
            let mut before = share(0);
            let mut total = 0.0;
            for (i, &v) in y.iter().enumerate() {
                let after = share(i + 1);
                let weight = if i < n { after - before } else { 0.0 };
                total += weight * if v.is_nan() { 0.0 } else { v };
                before = after;
            }
            total
        }
        Method::Lower => y[index((p * last).floor(), n)],
        Method::Higher => y[index((p * last).ceil(), n)],
        Method::Nearest => y[index((p * last).round_ties_even(), n)],
        Method::Midpoint => {
            (y[index((p * last).floor(), n)] + y[index((p * last).ceil(), n)]) / 2.0
        }
        Method::RoundOutward | Method::RoundInward | Method::RoundNearest => {
            type Round = fn(f64) -> f64;
            let (left, right): (Round, Round) = match method {
                Method::RoundOutward => (f64::floor, f64::ceil),
                Method::RoundInward => (f64::ceil, f64::floor),
                _ => (f64::round_ties_even, f64::round_ties_even),
            };
            let n_ = n as f64;
            let j = if p < 0.5 {
                left(p * n_)
            } else {
                right(n_ * p - 1.0)
            };
            y[index(j, n)]
        }
        _ => {
            let jg = p * n as f64 + shift(p, method);
            let jp1 = jg.floor();
            between(y, n, jg, jp1 - 1.0, jp1, method)
        }
    }
}

/// How many of the values count: not the NaNs, if they are omitted. `None` if there are no
/// results.
fn counted(x: &[f64], omit: bool) -> Option<usize> {
    let nans = x.iter().filter(|v| v.is_nan()).count();
    let n = x.len() - nans;
    (n > 0 && (omit || nans == 0)).then_some(n)
}

/// The quantiles `p` of `x`, with weights if given.
pub(crate) fn quantiles(
    x: &[f64],
    weights: Option<&[f64]>,
    p: &[f64],
    method: Method,
    omit: bool,
    out: &mut [f64],
) {
    let valid = |p: f64| (0.0..=1.0).contains(&p);
    let Some(weights) = weights else {
        let found = counted(x, omit).map(|n| (partly_sorted(x, n, p, method), n));
        for (out, &p) in out.iter_mut().zip(p) {
            *out = match &found {
                Some((y, n)) if valid(p) => quantile(y, *n, p, method),
                _ => f64::NAN,
            };
        }
        return;
    };
    // Values of weight zero go to the end, and do not count.
    let value = |i: usize| {
        if weights[i] == 0.0 {
            f64::INFINITY
        } else {
            x[i]
        }
    };
    let mut at: Vec<usize> = (0..x.len()).collect();
    at.sort_by(|&i, &j| ascending(&value(i), &value(j)));
    let y: Vec<f64> = at.iter().map(|&i| value(i)).collect();
    let mut cumulative = 0.0;
    let cumulative: Vec<f64> = at
        .iter()
        .map(|&i| {
            cumulative += weights[i];
            cumulative
        })
        .collect();
    let nans = y.iter().filter(|v| v.is_nan()).count();
    let n = x.len() - weights.iter().filter(|&&w| w == 0.0).count();
    let n = n.saturating_sub(nans);
    let found = n > 0 && (omit || nans == 0);
    for (out, &p) in out.iter_mut().zip(p) {
        if !found || !valid(p) {
            *out = f64::NAN;
            continue;
        }
        let jg = p * cumulative[n - 1] + shift(p, method);
        let after = |t: f64| cumulative.partition_point(|&c| c <= t) as f64;
        *out = between(&y, n, jg, after(jg - 1.0), after(jg), method);
    }
}

/// The probability, from 0 to 1, that each of the values `at` has in the sample `x`: the inverse
/// of [`quantiles`] for the methods of Hyndman and Fan.
pub(crate) fn estimated_cdf(x: &[f64], at: &[f64], method: Method, omit: bool, out: &mut [f64]) {
    let found = counted(x, omit).map(|n| (sorted(x), n));
    for (out, &v) in out.iter_mut().zip(at) {
        *out = f64::NAN;
        let Some((y, n)) = &found else {
            continue;
        };
        if v.is_nan() {
            continue;
        }
        let n = *n;
        let mut jp1 = y.partition_point(|&t| t <= v);
        let p = if method.discontinuous() {
            let step = if method == Method::ClosestObservation {
                0.5
            } else {
                0.0
            };
            (jp1 as f64 + step) / n as f64
        } else {
            let (a, b) = match method {
                Method::InterpolatedInvertedCdf => (0.0, 1.0),
                Method::Hazen => (0.5, 0.5),
                Method::Weibull => (0.0, 0.0),
                Method::MedianUnbiased => (1.0 / 3.0, 1.0 / 3.0),
                Method::NormalUnbiased => (3.0 / 8.0, 3.0 / 8.0),
                _ => (1.0, 1.0),
            };
            jp1 = jp1.clamp(1.min(n - 1), n - 1);
            let (low, high) = (y[jp1.saturating_sub(1)], y[jp1]);
            let delta = if high > low && low.is_finite() {
                (v - low) / (high - low)
            } else {
                1.0
            };
            (jp1 as f64 + delta - a) / (n as f64 + 1.0 - a - b)
        };
        let p = if v < y[0] {
            0.0
        } else if v > y[n - 1] {
            1.0
        } else {
            p
        };
        *out = p.clamp(0.0, 1.0);
    }
}

/// The estimator of the differential entropy from the spacings of a sample.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Spacing {
    Vasicek,
    VanEs,
    Ebrahimi,
    Correa,
    /// One of the above, by the size of the sample.
    Auto,
}

impl Spacing {
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "vasicek" => Spacing::Vasicek,
            "van es" => Spacing::VanEs,
            "ebrahimi" => Spacing::Ebrahimi,
            "correa" => Spacing::Correa,
            "auto" => Spacing::Auto,
            _ => return None,
        })
    }
}

/// The window of [`Spacing`] estimators for `n` values: `given`, or the square root of `n`;
/// `None` unless it is positive and less than half of `n`.
pub(crate) fn window(given: Option<usize>, n: usize) -> Option<usize> {
    let m = given.unwrap_or(((n as f64).sqrt() + 0.5).floor() as usize);
    (m >= 1 && m.checked_mul(2)? < n).then_some(m)
}

/// The estimate from values in order, with the window `m`.
pub(crate) fn differential_entropy(x: &[f64], m: usize, method: Spacing) -> f64 {
    let n = x.len();
    let (nf, mf) = (n as f64, m as f64);
    // The value at `i`, which the first and last values repeat beyond.
    let at = |i: isize| x[i.clamp(0, n as isize - 1) as usize];
    let gap = |i: usize| at((i + m) as isize) - at(i as isize - m as isize);
    let method = match method {
        Spacing::Auto if n <= 10 => Spacing::VanEs,
        Spacing::Auto if n <= 1000 => Spacing::Ebrahimi,
        Spacing::Auto => Spacing::Vasicek,
        m => m,
    };
    match method {
        Spacing::Vasicek | Spacing::Auto => sum_by(n, &|i| (nf / (2.0 * mf) * gap(i)).ln()) / nf,
        Spacing::VanEs => {
            let spread = sum_by(n - m, &|i| ((nf + 1.0) / mf * (x[i + m] - x[i])).ln());
            let harmonic = sum_by(n - m + 1, &|k| 1.0 / (k + m) as f64);
            spread / (nf - mf) + harmonic + mf.ln() - (nf + 1.0).ln()
        }
        Spacing::Ebrahimi => {
            sum_by(n, &|i| {
                let k = (i + 1) as f64;
                let c = if k >= nf - mf + 1.0 {
                    1.0 + (nf - k) / mf
                } else if k <= mf {
                    1.0 + (k - 1.0) / mf
                } else {
                    2.0
                };
                (nf * gap(i) / (c * mf)).ln()
            }) / nf
        }
        Spacing::Correa => {
            let mut part = vec![0.0; 2 * m + 1];
            let logs: Vec<f64> = (0..n)
                .map(|i| {
                    for (k, v) in part.iter_mut().enumerate() {
                        *v = at(i as isize + k as isize - m as isize);
                    }
                    let center = mean(&part);
                    part.iter_mut().for_each(|v| *v -= center);
                    let top = sum_by(part.len(), &|k| part[k] * (k as f64 - mf));
                    let bottom = nf * sum_by(part.len(), &|k| part[k] * part[k]);
                    (top / bottom).ln()
                })
                .collect();
            -sum(&logs) / nf
        }
    }
}
