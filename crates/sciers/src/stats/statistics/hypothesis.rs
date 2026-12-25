//! The tests and measures of association that [`reduce`](super::reduce) computes. Each gives its
//! statistic first and, if it has one, its p-value second.

use super::dist::Alternative;
use super::null;
use super::order::{self, Ties, ascending};
use super::reduce::{PRECISION, Statistic};
use super::summary::{mean, precision, sum, sum_by, variance};
use crate::special;

/// Flag of [`Reduced`](super::Reduced): a sample is constant, so there is no correlation.
pub const CONSTANT: u8 = 64;
/// Flag: a sample is so near to constant that the correlation is not accurate.
pub const NEARLY_CONSTANT: u8 = 128;
/// Flag: the sizes are too large for the exact distribution.
pub const TOO_LARGE: u8 = 16;
/// Flag: the exact distribution was asked for, and there are ties.
pub const TIED: u8 = 4;
/// Flag: the sums of the observed and the expected frequencies differ.
pub const UNEQUAL_SUMS: u8 = 8;
/// Flag: the degrees of freedom of a t distribution are 0 / 0.
pub const NO_FREEDOM: u8 = 32;

/// How a p-value is found from a discrete statistic.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Exactness {
    /// Exactly where that is cheap and right, otherwise by the limit.
    #[default]
    Auto,
    /// By counting.
    Exact,
    /// By the limiting distribution.
    Asymptotic,
}

/// What is done with the differences that are 0 in Wilcoxon's test.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Zeros {
    /// They are left out.
    #[default]
    Wilcox,
    /// They are ranked, and their ranks left out.
    Pratt,
    /// They are ranked, and half of their ranks goes to each side.
    Split,
}

/// What a sample is centred on before its spread is compared.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Center {
    Median,
    Mean,
    /// The mean without this proportion of the smallest and of the largest values.
    Trimmed(f64),
}

/// The ranks that decide the weights of [`Test::WeightedTau`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RankBy {
    /// Decreasing `(x, y)`, and the mean of that and of decreasing `(y, x)`.
    Both,
    /// Decreasing `(x, y)`.
    First,
    /// The third sample holds the weight of every element.
    Given,
}

/// A test of `scipy.stats`, or a measure of association with its p-value.
#[derive(Clone, PartialEq, Debug)]
pub enum Test {
    /// Pearson's `r` and its p-value; `eps` is the precision of the data.
    Pearson { alternative: Alternative, eps: f64 },
    /// Spearman's rank correlation and its p-value.
    Spearman(Alternative),
    /// The same with the p-value of Pearson's `r` of the ranks, which is 1 for two values.
    SpearmanRho(Alternative),
    /// Kendall's tau-b, or tau-c, and its p-value.
    Kendall {
        alternative: Alternative,
        method: Exactness,
        tau_c: bool,
    },
    /// Vigna's weighted tau. `weights[r]` is the weight of an element of rank `r`.
    WeightedTau {
        weights: Vec<f64>,
        additive: bool,
        rank: RankBy,
    },
    /// Chatterjee's xi and its p-value.
    Chatterjee { continuous: bool },
    /// The slope, the intercept, `r`, the p-value, and the standard errors of the slope and of
    /// the intercept, of a least squares line.
    LinearRegression { alternative: Alternative, eps: f64 },
    /// The slope and the intercept of Theil and Sen, and the ends of a confidence interval of
    /// the slope. The intercept is the median of `y - slope x`, or `median y - slope median x`.
    TheilSlopes { alpha: f64, separate: bool },
    /// The slope and the intercept of Siegel's repeated medians.
    SiegelSlopes { separate: bool },
    /// `t`, the p-value, the degrees of freedom, the standard error and the mean, of the
    /// hypothesis that the mean is the one value of the second sample.
    TTestOne(Alternative),
    /// The same of the difference of the means of two samples.
    TTest {
        alternative: Alternative,
        equal_var: bool,
        trim: f64,
    },
    /// One-way analysis of variance, by Fisher or by Welch.
    OneWay { equal_var: bool },
    /// The test of Alexander and Govern of equal means.
    AlexanderGovern,
    /// Mann and Whitney's `U` of the first sample, its p-value and the normal deviate.
    MannWhitney {
        alternative: Alternative,
        correction: bool,
        method: Exactness,
    },
    /// Wilcoxon's rank sum: the normal deviate and its p-value.
    RankSums(Alternative),
    /// Wilcoxon's signed rank test of differences: the statistic, its p-value and the normal
    /// deviate.
    Wilcoxon {
        alternative: Alternative,
        zeros: Zeros,
        correction: bool,
        method: Exactness,
    },
    /// Kruskal and Wallis' `H`.
    Kruskal,
    /// Friedman's test of paired samples.
    Friedman,
    /// The test of Brunner and Munzel, with a t or a normal distribution.
    BrunnerMunzel {
        alternative: Alternative,
        normal: bool,
    },
    /// The test of Ansari and Bradley of equal scales.
    AnsariBradley {
        alternative: Alternative,
        method: Exactness,
    },
    /// Mood's test of equal scales.
    Mood(Alternative),
    /// Levene's test of equal variances.
    Levene(Center),
    /// Fligner and Killeen's test of equal variances.
    Fligner(Center),
    /// Bartlett's test of equal variances.
    Bartlett,
}

/// The sizes of the groups of equal values.
pub(crate) fn tie_sizes(x: &[f64]) -> Vec<f64> {
    order::sorted(x)
        .chunk_by(|a, b| a == b)
        .map(|g| g.len() as f64)
        .collect()
}

pub(crate) fn average_ranks(x: &[f64]) -> Vec<f64> {
    let mut r = vec![0.0; x.len()];
    order::ranks(x, Ties::Average, &mut r);
    r
}

fn constant(x: &[f64]) -> bool {
    x.iter().all(|&v| v == x[0])
}

fn joined(slices: &[&[f64]]) -> Vec<f64> {
    slices.iter().flat_map(|s| s.iter().copied()).collect()
}

fn square(x: f64) -> f64 {
    x * x
}

/// The sums of squares and of products of the deviations from the means, over `n`.
fn moments(x: &[f64], y: &[f64]) -> (f64, f64, f64, f64, f64) {
    let n = x.len() as f64;
    let (mx, my) = (mean(x), mean(y));
    let xx = sum_by(x.len(), &|i| square(x[i] - mx)) / n;
    let yy = sum_by(x.len(), &|i| square(y[i] - my)) / n;
    let xy = sum_by(x.len(), &|i| (x[i] - mx) * (y[i] - my)) / n;
    (mx, my, xx, yy, xy)
}

/// Pearson's `r` of values that are not constant, and whether one side is nearly constant.
fn correlation(x: &[f64], y: &[f64], eps: f64) -> (f64, bool) {
    let normed = |v: &[f64]| {
        let m = mean(v);
        let far = v.iter().fold(0.0_f64, |a, &b| a.max((b - m).abs()));
        let norm = far * sum_by(v.len(), &|i| square((v[i] - m) / far)).sqrt();
        let near = norm < eps.powf(0.75) * m.abs();
        (m, norm, near)
    };
    let (mx, nx, near_x) = normed(x);
    let (my, ny, near_y) = normed(y);
    let r = sum_by(x.len(), &|i| ((x[i] - mx) / nx) * ((y[i] - my) / ny));
    (r.clamp(-1.0, 1.0), near_x || near_y)
}

fn pearson(x: &[f64], y: &[f64], alternative: Alternative, eps: f64, out: &mut [f64]) -> u8 {
    let n = x.len();
    if constant(x) || constant(y) {
        out.fill(f64::NAN);
        return CONSTANT;
    }
    let (mut r, near) = correlation(x, y, eps);
    let p = if n == 2 {
        r = r.round();
        if r.is_nan() { r } else { 1.0 }
    } else if r.is_nan() {
        r
    } else {
        // r is beta distributed on (-1, 1), symmetrically.
        let a = n as f64 / 2.0 - 1.0;
        alternative.pvalue(
            special::betainc(a, a, (1.0 + r) / 2.0),
            special::betainc(a, a, (1.0 - r) / 2.0),
        )
    };
    out.copy_from_slice(&[r, p]);
    if near { NEARLY_CONSTANT } else { 0 }
}

fn spearman(x: &[f64], y: &[f64], alternative: Alternative, out: &mut [f64]) -> u8 {
    let n = x.len();
    if n <= 1 {
        out.fill(f64::NAN);
        return 0;
    }
    if constant(x) || constant(y) {
        out.fill(f64::NAN);
        return CONSTANT;
    }
    // The ranks and their mean are halves of integers, so these sums are exact, and a perfect
    // correlation is exactly 1.
    let middle = (n as f64 + 1.0) / 2.0;
    let centred = |v: &[f64]| -> Vec<f64> { average_ranks(v).iter().map(|r| r - middle).collect() };
    let (a, b) = (centred(x), centred(y));
    let [ab, aa, bb] = [(&a, &b), (&a, &a), (&b, &b)].map(|(u, v)| sum_by(n, &|i| u[i] * v[i]));
    let r = (ab / (aa * bb).sqrt()).clamp(-1.0, 1.0);
    let df = n as f64 - 2.0;
    let t = r
        * (df / ((r + 1.0) * (1.0 - r)))
            .clamp(0.0, f64::INFINITY)
            .sqrt();
    out.copy_from_slice(&[r, alternative.t(t, df)]);
    0
}

/// The number of pairs `i < j` with `y[i] > y[j]`; `y` comes back in order.
fn inversions(y: &mut [f64], room: &mut [f64]) -> u64 {
    let n = y.len();
    if n < 2 {
        return 0;
    }
    let half = n / 2;
    let (a, b) = y.split_at_mut(half);
    let mut count = inversions(a, room) + inversions(b, room);
    let (mut i, mut j) = (0, 0);
    for slot in room[..n].iter_mut() {
        if j >= b.len() || (i < a.len() && a[i] <= b[j]) {
            *slot = a[i];
            i += 1;
        } else {
            *slot = b[j];
            count += (a.len() - i) as u64;
            j += 1;
        }
    }
    y.copy_from_slice(&room[..n]);
    count
}

fn kendall(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    method: Exactness,
    tau_c: bool,
    out: &mut [f64],
) -> u8 {
    let n = x.len();
    out.fill(f64::NAN);
    if n == 0 {
        return 0;
    }
    let mut pairs: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).collect();
    pairs.sort_unstable_by(|a, b| ascending(&a.0, &b.0).then(ascending(&a.1, &b.1)));
    // Over the groups of equal values: the tied pairs, and two sums for the variance.
    let ties = |sizes: &[f64]| {
        sizes.iter().fold((0.0, 0.0, 0.0), |(a, b, c), &t| {
            (
                a + t * (t - 1.0) / 2.0,
                b + t * (t - 1.0) * (t - 2.0),
                c + t * (t - 1.0) * (2.0 * t + 5.0),
            )
        })
    };
    let x_sizes: Vec<f64> = pairs
        .chunk_by(|a, b| a.0 == b.0)
        .map(|g| g.len() as f64)
        .collect();
    let both: f64 = pairs
        .chunk_by(|a, b| a == b)
        .map(|g| (g.len() * (g.len() - 1) / 2) as f64)
        .sum();
    let mut second: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    let discordant = inversions(&mut second, &mut vec![0.0; n]) as f64;
    // Counting the inversions has sorted `second`.
    let y_sizes: Vec<f64> = second
        .chunk_by(|a, b| a == b)
        .map(|g| g.len() as f64)
        .collect();
    let (x_tied, x0, x1) = ties(&x_sizes);
    let (y_tied, y0, y1) = ties(&y_sizes);
    let size = n as f64;
    let total = size * (size - 1.0) / 2.0;
    if x_tied == total || y_tied == total {
        return 0;
    }
    let difference = total - x_tied - y_tied + both - 2.0 * discordant;
    let tau = if tau_c {
        let classes = x_sizes.len().min(y_sizes.len()) as f64;
        2.0 * difference / (size * size * (classes - 1.0) / classes)
    } else {
        difference / (total - x_tied).sqrt() / (total - y_tied).sqrt()
    };
    out[0] = tau.clamp(-1.0, 1.0);
    let tied = x_tied != 0.0 || y_tied != 0.0;
    if method == Exactness::Exact && tied {
        return TIED;
    }
    let exact = match method {
        Exactness::Exact => true,
        Exactness::Asymptotic => false,
        Exactness::Auto => !tied && (n <= 33 || discordant.min(total - discordant) <= 1.0),
    };
    if exact {
        let concordant = total - discordant;
        let fewer = concordant.min(discordant);
        // With one discordant pair or none, the counts are 1 and n.
        let p = if fewer <= 1.0 && n > 2 {
            let factorial_inverse = (-special::gammaln(size + 1.0)).exp();
            let tail = factorial_inverse * if fewer == 0.0 { 1.0 } else { size };
            let at = factorial_inverse * if fewer == 0.0 { 1.0 } else { size - 1.0 };
            let (low, high) = (concordant == fewer, discordant == fewer);
            let cdf = if low { tail } else { 1.0 - tail + at };
            let sf = if high { tail } else { 1.0 - tail + at };
            alternative.pvalue(cdf, sf)
        } else {
            let Some(d) = null::inversions(n) else {
                return TOO_LARGE;
            };
            alternative.pvalue(d.cdf(concordant), d.sf(concordant))
        };
        out[1] = p;
    } else {
        let m = size * (size - 1.0);
        let var = (m * (2.0 * size + 5.0) - x1 - y1) / 18.0
            + 2.0 * x_tied * y_tied / m
            + x0 * y0 / (9.0 * m * (size - 2.0));
        out[1] = alternative.normal(difference / var.sqrt());
    }
    0
}

/// Vigna's weighted tau, as `_weightedrankedtau` of `scipy/stats/_stats.pyx` computes it: the
/// weights of the exchanges that a merge sort by `y` of the values sorted by `x` makes.
fn weighted_tau(
    x: &[f64],
    y: &[f64],
    weight: Option<&[f64]>,
    table: &[f64],
    additive: bool,
) -> f64 {
    let n = x.len();
    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_by(|&i, &j| ascending(&x[i], &x[j]).then(ascending(&y[i], &y[j])));
    let own;
    let w: &[f64] = match weight {
        Some(w) => w,
        None => {
            let mut w = vec![0.0; n];
            for (r, &i) in perm.iter().rev().enumerate() {
                w[i] = table.get(r).copied().unwrap_or(f64::NAN);
            }
            own = w;
            &own
        }
    };
    // The weight of the tied pairs of a list in order of what ties them.
    let tied = |perm: &[usize], equal: &dyn Fn(usize, usize) -> bool| {
        let mut total = 0.0;
        for g in perm.chunk_by(|&i, &j| equal(i, j)) {
            let s: f64 = g.iter().map(|&i| w[i]).sum();
            let sq: f64 = g.iter().map(|&i| w[i] * w[i]).sum();
            total += if additive {
                s * (g.len() - 1) as f64
            } else {
                (s * s - sq) / 2.0
            };
        }
        total
    };
    let joint = tied(&perm, &|i, j| x[i] == x[j] && y[i] == y[j]);
    let in_x = tied(&perm, &|i, j| x[i] == x[j]);
    if constant(x) {
        return f64::NAN;
    }
    fn merge(
        perm: &mut [usize],
        room: &mut [usize],
        y: &[f64],
        w: &[f64],
        additive: bool,
        exchanges: &mut f64,
    ) -> f64 {
        if perm.len() == 1 {
            return w[perm[0]];
        }
        let half = perm.len() / 2;
        let mut left = merge(&mut perm[..half], room, y, w, additive, exchanges);
        let weight = left + merge(&mut perm[half..], room, y, w, additive, exchanges);
        if y[perm[half - 1]] < y[perm[half]] {
            return weight;
        }
        let (mut i, mut j, mut k) = (0, 0, half);
        while j < half && k < perm.len() {
            if y[perm[j]] <= y[perm[k]] {
                room[i] = perm[j];
                left -= w[room[i]];
                j += 1;
            } else {
                room[i] = perm[k];
                *exchanges += if additive {
                    w[room[i]] * (half - j) as f64 + left
                } else {
                    w[room[i]] * left
                };
                k += 1;
            }
            i += 1;
        }
        perm.copy_within(j..half, i);
        perm[..i].copy_from_slice(&room[..i]);
        weight
    }
    let mut exchanges = 0.0;
    merge(&mut perm, &mut vec![0; n], y, w, additive, &mut exchanges);
    let in_y = tied(&perm, &|i, j| y[i] == y[j]);
    if constant(y) {
        return f64::NAN;
    }
    let s: f64 = perm.iter().map(|&i| w[i]).sum();
    let total = if additive {
        s * (n - 1) as f64
    } else {
        (s * s - perm.iter().map(|&i| w[i] * w[i]).sum::<f64>()) / 2.0
    };
    let tau = ((total - (in_y + in_x - joint)) - 2.0 * exchanges)
        / (total - in_x).sqrt()
        / (total - in_y).sqrt();
    tau.clamp(-1.0, 1.0)
}

fn chatterjee(x: &[f64], y: &[f64], continuous: bool, out: &mut [f64]) -> u8 {
    let n = x.len();
    let size = n as f64;
    let mut at: Vec<usize> = (0..n).collect();
    at.sort_by(|&i, &j| ascending(&x[i], &x[j]));
    let y: Vec<f64> = at.iter().map(|&i| y[i]).collect();
    let mut r = vec![0.0; n];
    let mut l = vec![0.0; n];
    order::ranks(&y, Ties::Max, &mut r);
    order::ranks(&y, Ties::Min, &mut l);
    // l: how many are at least as large.
    l.iter_mut().for_each(|v| *v = size + 1.0 - *v);
    let moved: f64 = r.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
    let spread: f64 = l.iter().map(|&l| (size - l) * l).sum();
    let xi = if continuous {
        1.0 - 3.0 * moved / (size * size - 1.0)
    } else {
        1.0 - size * moved / (2.0 * spread)
    };
    let std = if continuous {
        (2.0_f64 / 5.0).sqrt() / size.sqrt()
    } else {
        let mut u = r.clone();
        u.sort_by(ascending);
        let (mut a, mut b, mut c, mut v) = (0.0, 0.0, 0.0, 0.0);
        for (i, &u) in u.iter().enumerate() {
            let i = (i + 1) as f64;
            v += u;
            a += (2.0 * size - 2.0 * i + 1.0) * u * u;
            b += square(v + (size - i) * u);
            c += (2.0 * size - 2.0 * i + 1.0) * u;
        }
        let (a, b, c) = (a / size.powi(4), b / size.powi(5), c / size.powi(3));
        let d = spread / size.powi(3);
        ((a - 2.0 * b + c * c) / (d * d)).sqrt() / size.sqrt()
    };
    out.copy_from_slice(&[xi, special::ndtr(-xi / std)]);
    0
}

fn regression(x: &[f64], y: &[f64], alternative: Alternative, eps: f64, out: &mut [f64]) -> u8 {
    const TINY: f64 = 1e-20;
    let n = x.len() as f64;
    let (mx, my, xx, yy, xy) = moments(x, y);
    let r = if xx != 0.0 && yy != 0.0 {
        (xy / (xx * yy).sqrt()).clamp(-1.0, 1.0)
    } else if xy == 0.0 {
        f64::NAN
    } else {
        0.0
    };
    let slope = xy / xx;
    let df = n - 2.0;
    let t = r * (df / ((1.0 - r + TINY) * (1.0 + r + TINY))).sqrt();
    let error = ((1.0 - r * r) * yy / xx / df).sqrt();
    out.copy_from_slice(&[
        slope,
        my - slope * mx,
        r,
        alternative.t(t, df),
        error,
        error * (xx + mx * mx).sqrt(),
    ]);
    let far = x.iter().fold(0.0_f64, |a, &b| a.max((b - mx).abs()));
    if x.len() > 1 && far / mx.abs() < 10.0 * eps {
        PRECISION
    } else {
        0
    }
}

/// The median of the values that are not NaN; NaN if there is none.
fn median_of(mut x: Vec<f64>) -> f64 {
    x.retain(|v| !v.is_nan());
    if x.is_empty() {
        f64::NAN
    } else {
        order::median(&mut x)
    }
}

fn median_all(x: Vec<f64>) -> f64 {
    if x.iter().any(|v| v.is_nan()) {
        f64::NAN
    } else {
        median_of(x)
    }
}

/// Room for `n` values, unless there is no such room.
fn room(n: usize) -> Option<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).ok()?;
    Some(v)
}

fn theil(x: &[f64], y: &[f64], alpha: f64, separate: bool, out: &mut [f64]) -> u8 {
    let n = x.len();
    let Some(mut slopes) = n.checked_mul(n - 1).and_then(|m| room(m / 2)) else {
        out.fill(f64::NAN);
        return TOO_LARGE;
    };
    for i in 0..n {
        for j in i + 1..n {
            let dx = x[i] - x[j];
            if dx != 0.0 {
                let s = (y[i] - y[j]) / dx;
                if !s.is_nan() {
                    slopes.push(s);
                }
            }
        }
    }
    slopes.sort_unstable_by(f64::total_cmp);
    let count = slopes.iter().filter(|s| s.is_finite()).count() as f64;
    let slope = median_of(slopes.clone());
    let intercept = if separate {
        median_all(y.to_vec()) - slope * median_all(x.to_vec())
    } else {
        median_all((0..n).map(|i| y[i] - slope * x[i]).collect())
    };
    let alpha = if alpha > 0.5 { 1.0 - alpha } else { alpha };
    let z = special::ndtri(alpha / 2.0);
    let size = n as f64;
    let tied = |v: &[f64]| -> f64 {
        tie_sizes(v)
            .iter()
            .map(|&t| t * (t - 1.0) * (2.0 * t + 5.0))
            .sum()
    };
    let var = (size * (size - 1.0) * (2.0 * size + 5.0) - tied(x) - tied(y)) / 18.0;
    let sigma = var.max(0.0).sqrt();
    let high = ((count - z * sigma) / 2.0)
        .round_ties_even()
        .min(count - 1.0);
    let low = (((count + z * sigma) / 2.0).round_ties_even() - 1.0).max(0.0);
    let at = |i: f64| {
        if var < 0.0 || z.is_nan() || i < 0.0 {
            f64::NAN
        } else {
            slopes.get(i as usize).copied().unwrap_or(f64::NAN)
        }
    };
    out.copy_from_slice(&[slope, intercept, at(low), at(high)]);
    0
}

fn siegel(x: &[f64], y: &[f64], separate: bool, out: &mut [f64]) -> u8 {
    let n = x.len();
    let slopes_of = |i: usize| {
        (0..n).filter_map(move |j| {
            let dx = x[i] - x[j];
            (dx != 0.0).then(|| (j, (y[i] - y[j]) / dx))
        })
    };
    let slope = median_all(
        (0..n)
            .map(|i| median_of(slopes_of(i).map(|s| s.1).collect()))
            .collect(),
    );
    let intercept = if separate {
        median_all(
            (0..n)
                .map(|i| median_of(slopes_of(i).map(|s| y[i] - s.1 * x[i]).collect()))
                .collect(),
        )
    } else {
        median_all((0..n).map(|i| y[i] - slope * x[i]).collect())
    };
    out.copy_from_slice(&[slope, intercept]);
    0
}

/// The degrees of freedom and the denominator of `t` for two samples.
pub(crate) fn t_denominator(v1: f64, n1: f64, v2: f64, n2: f64, equal_var: bool) -> (f64, f64) {
    if equal_var {
        let v1 = if n1 == 1.0 { 0.0 } else { v1 };
        let v2 = if n2 == 1.0 { 0.0 } else { v2 };
        let df = n1 + n2 - 2.0;
        let pooled = ((n1 - 1.0) * v1 + (n2 - 1.0) * v2) / df;
        (df, (pooled * (1.0 / n1 + 1.0 / n2)).sqrt())
    } else {
        let (a, b) = (v1 / n1, v2 / n2);
        let df = square(a + b) / (a * a / (n1 - 1.0) + b * b / (n2 - 1.0));
        (if df.is_nan() { 1.0 } else { df }, (a + b).sqrt())
    }
}

fn finish_t(
    difference: f64,
    df: f64,
    error: f64,
    estimate: f64,
    alt: Alternative,
    out: &mut [f64],
) {
    let t = difference / error;
    out.copy_from_slice(&[t, alt.t(t, df), df, error, estimate]);
}

/// The variance, the mean and the size of a sample, without the proportion `trim` at each end:
/// the variance is that of the sample with those values drawn in to the nearest that stays.
fn trimmed(x: &[f64], trim: f64) -> (f64, f64, f64) {
    let n = x.len();
    let cut = (n as f64 * trim) as usize;
    if cut == 0 {
        return (variance(x, 1.0), mean(x), n as f64);
    }
    let mut y = order::sorted(x);
    let (low, high) = (y[cut.min(n - 1)], y[n - cut - 1]);
    y[..cut].fill(low);
    y[n - cut..].fill(high);
    let left = n.saturating_sub(2 * cut) as f64;
    (
        variance(&y, (2 * cut + 1) as f64),
        order::trimmed_mean(x, cut),
        left,
    )
}

fn one_way(slices: &[&[f64]], equal_var: bool, out: &mut [f64]) -> u8 {
    let all = joined(slices);
    let (k, total) = (slices.len() as f64, all.len() as f64);
    let (f, dfn, dfd) = if equal_var {
        let offset = mean(&all);
        let centred: Vec<f64> = all.iter().map(|v| v - offset).collect();
        let base = square(sum(&centred)) / total;
        let of_all = sum_by(centred.len(), &|i| centred[i] * centred[i]) - base;
        let between: f64 = slices
            .iter()
            .map(|s| square(sum_by(s.len(), &|i| s[i] - offset)) / s.len() as f64)
            .sum::<f64>()
            - base;
        let f = (between / (k - 1.0)) / ((of_all - between) / (total - k));
        (f, k - 1.0, total - k)
    } else {
        let means: Vec<f64> = slices.iter().map(|s| mean(s)).collect();
        let sizes: Vec<f64> = slices.iter().map(|s| s.len() as f64).collect();
        let weights: Vec<f64> = slices
            .iter()
            .zip(&sizes)
            .map(|(s, n)| n / variance(s, 1.0))
            .collect();
        let whole: f64 = weights.iter().sum();
        let grand = weights.iter().zip(&means).map(|(w, m)| w * m).sum::<f64>() / whole;
        let numerator = weights
            .iter()
            .zip(&means)
            .map(|(w, m)| w * square(m - grand))
            .sum::<f64>()
            / (k - 1.0);
        let lack: f64 = weights
            .iter()
            .zip(&sizes)
            .map(|(w, n)| square(1.0 - w / whole) / (n - 1.0))
            .sum();
        let f = numerator / (1.0 + 2.0 * (k - 2.0) / (k * k - 1.0) * lack);
        (f, k - 1.0, (k * k - 1.0) / (3.0 * lack))
    };
    let f = if constant(&all) {
        f64::NAN
    } else if slices.iter().all(|s| constant(s)) {
        f64::INFINITY
    } else {
        f
    };
    out.copy_from_slice(&[f, special::fdtrc(dfn, dfd, f)]);
    if slices.iter().all(|s| constant(s)) {
        CONSTANT
    } else {
        0
    }
}

fn alexander_govern(slices: &[&[f64]], eps: f64, out: &mut [f64]) -> u8 {
    let means: Vec<f64> = slices.iter().map(|s| mean(s)).collect();
    let squares: Vec<f64> = slices
        .iter()
        .map(|s| variance(s, 1.0) / s.len() as f64)
        .collect();
    let inverse: f64 = squares.iter().map(|v| 1.0 / v).sum();
    let grand: f64 = squares
        .iter()
        .zip(&means)
        .map(|(v, m)| m / v / inverse)
        .sum();
    let mut total = 0.0;
    let mut flags = 0;
    for (i, s) in slices.iter().enumerate() {
        flags |= precision(s, means[i], eps);
        let mut error = squares[i].sqrt();
        if error <= (eps * means[i]).abs() {
            error = f64::NAN;
            flags |= CONSTANT;
        }
        let t = (means[i] - grand) / error;
        let v = s.len() as f64 - 1.0;
        let a = v - 0.5;
        let b = 48.0 * a * a;
        let c = (a * (t * t / v).ln_1p()).sqrt();
        let z = c + (c.powi(3) + 3.0 * c) / b
            - (4.0 * c.powi(7) + 33.0 * c.powi(5) + 240.0 * c.powi(3) + 855.0 * c)
                / (b * b * 10.0 + 8.0 * b * c.powi(4) + 1000.0 * b);
        total += z * z;
    }
    out.copy_from_slice(&[total, special::chdtrc(slices.len() as f64 - 1.0, total)]);
    flags
}

fn mann_whitney(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    correction: bool,
    method: Exactness,
    out: &mut [f64],
) -> u8 {
    let (n1, n2) = (x.len() as f64, y.len() as f64);
    let all = joined(&[x, y]);
    let ranks = average_ranks(&all);
    let first = sum(&ranks[..x.len()]) - n1 * (n1 + 1.0) / 2.0;
    let u = match alternative {
        Alternative::Greater => first,
        Alternative::Less => n1 * n2 - first,
        Alternative::TwoSided => first.max(n1 * n2 - first),
    };
    let factor = if alternative == Alternative::TwoSided {
        2.0
    } else {
        1.0
    };
    let ties = tie_sizes(&all);
    let exact = match method {
        Exactness::Exact => true,
        Exactness::Asymptotic => false,
        Exactness::Auto => x.len().min(y.len()) <= 8 && ties.iter().all(|&t| t == 1.0),
    };
    let (p, z) = if exact {
        let Some(d) = null::mann_whitney(x.len(), y.len()) else {
            out.fill(f64::NAN);
            return TOO_LARGE;
        };
        (factor * d.sf(u.trunc()), f64::NAN)
    } else {
        let n = n1 + n2;
        let tied: f64 = ties.iter().map(|&t| t * t * t - t).sum();
        let s = (n1 * n2 / 12.0 * ((n + 1.0) - tied / (n * (n - 1.0)))).sqrt();
        let mut numerator = u - n1 * n2 / 2.0;
        // Toward the mean; a two-sided U at the mean is not moved, so all ties give NaN.
        if correction && !(alternative == Alternative::TwoSided && numerator == 0.0) {
            numerator -= 0.5;
        }
        let z = numerator / s;
        // The deviate that is reported is that of the first sample.
        let shown = match alternative {
            Alternative::Greater => z,
            Alternative::Less => -z,
            Alternative::TwoSided if first == n1 * n2 - first => 0.0,
            Alternative::TwoSided if first < n1 * n2 - first => -z,
            Alternative::TwoSided => z,
        };
        (factor * special::ndtr(-z), shown)
    };
    out.copy_from_slice(&[first, p.clamp(0.0, 1.0), z]);
    0
}

fn wilcoxon(
    d: &[f64],
    alternative: Alternative,
    zeros: Zeros,
    correction: bool,
    method: Exactness,
    out: &mut [f64],
) -> u8 {
    let zero_count = d.iter().filter(|&&v| v == 0.0).count();
    let kept: Vec<f64> = d
        .iter()
        .copied()
        .filter(|&v| zeros != Zeros::Wilcox || v != 0.0)
        .collect();
    let magnitudes: Vec<f64> = kept.iter().map(|v| v.abs()).collect();
    let ranks = average_ranks(&magnitudes);
    let side = |positive: bool| -> f64 {
        kept.iter()
            .zip(&ranks)
            .filter(|&(&v, _)| if positive { v > 0.0 } else { v < 0.0 })
            .map(|(_, &r)| r)
            .sum()
    };
    let (mut plus, mut minus) = (side(true), side(false));
    let count = kept.len() as f64;
    let zero = zero_count as f64;
    if zeros == Zeros::Split {
        let half: f64 = kept
            .iter()
            .zip(&ranks)
            .filter(|&(&v, _)| v == 0.0)
            .map(|(_, &r)| r / 2.0)
            .sum();
        plus += half;
        minus += half;
    }
    let mut middle = count * (count + 1.0) * 0.25;
    let mut spread = count * (count + 1.0) * (2.0 * count + 1.0);
    let mut sizes = tie_sizes(&magnitudes);
    if zeros == Zeros::Pratt && zero_count > 0 {
        middle -= zero * (zero + 1.0) * 0.25;
        spread -= zero * (zero + 1.0) * (2.0 * zero + 1.0);
        // The zeros are the smallest magnitudes; their tie does not count.
        sizes.remove(0);
    }
    let tied: f64 = sizes.iter().map(|&t| t * t * t - t).sum();
    let error = ((spread - tied / 2.0) / 24.0).sqrt();
    let two = alternative == Alternative::TwoSided;
    // The sum of no ranks is -0.
    let statistic = if two { plus.min(minus) } else { plus } + 0.0;
    let ties = sizes.iter().any(|&t| t > 1.0);
    let plain = !ties && zero_count == 0;
    // Few differences are tried with every choice of their signs.
    let every_sign = method == Exactness::Auto && !plain && d.len() <= 13;
    let exact = match method {
        Exactness::Exact => true,
        Exactness::Asymptotic => false,
        Exactness::Auto => d.len() <= 50 && plain,
    };
    let (p, z) = if every_sign {
        // The sum of the positive ranks under each of the signs, counting what zeros give.
        let weights: Vec<f64> = kept
            .iter()
            .zip(&ranks)
            .filter(|&(&v, _)| v != 0.0)
            .map(|(_, &r)| r)
            .collect();
        let base = plus - side(true);
        let n = weights.len();
        let (mut low, mut high) = (0_u32, 0_u32);
        for signs in 0..1_u32 << n {
            let s = base
                + (0..n)
                    .filter(|i| signs >> i & 1 == 1)
                    .map(|i| weights[i])
                    .sum::<f64>();
            let gap = 1e-14 * plus.abs();
            low += u32::from(s <= plus + gap);
            high += u32::from(s >= plus - gap);
        }
        let all = f64::from(1_u32 << n);
        (
            alternative.pvalue(f64::from(low) / all, f64::from(high) / all),
            f64::NAN,
        )
    } else if exact {
        let Some(dist) = null::signed_rank(kept.len()) else {
            out.fill(f64::NAN);
            return TOO_LARGE;
        };
        let p = alternative.pvalue(dist.cdf(plus.ceil()), dist.sf(plus.floor()));
        (p, f64::NAN)
    } else {
        let mut z = (plus - middle) / error;
        if correction {
            let sign = match alternative {
                Alternative::Greater => 1.0,
                Alternative::Less => -1.0,
                Alternative::TwoSided if z == 0.0 => 0.0,
                Alternative::TwoSided => z.signum(),
            };
            z -= sign * 0.5 / error;
        }
        (alternative.normal(z), if two { -z.abs() } else { z })
    };
    out.copy_from_slice(&[statistic, p, z]);
    0
}

fn kruskal(slices: &[&[f64]], out: &mut [f64]) -> u8 {
    let all = joined(slices);
    let ranks = average_ranks(&all);
    let total = all.len() as f64;
    let correction = order::tie_correction(&all);
    let mut start = 0;
    let mut between = 0.0;
    for s in slices {
        between += square(sum(&ranks[start..start + s.len()])) / s.len() as f64;
        start += s.len();
    }
    let h = (12.0 / (total * (total + 1.0)) * between - 3.0 * (total + 1.0)) / correction;
    out.copy_from_slice(&[h, special::chdtrc(slices.len() as f64 - 1.0, h)]);
    0
}

fn friedman(slices: &[&[f64]], out: &mut [f64]) -> u8 {
    let (k, n) = (slices.len(), slices[0].len());
    let mut columns = vec![0.0; k];
    let mut tied = 0.0;
    let mut row = vec![0.0; k];
    for i in 0..n {
        for (v, s) in row.iter_mut().zip(slices) {
            *v = s[i];
        }
        tied += tie_sizes(&row)
            .iter()
            .map(|&t| t * (t * t - 1.0))
            .sum::<f64>();
        for (c, r) in columns.iter_mut().zip(average_ranks(&row)) {
            *c += r;
        }
    }
    let (kf, count) = (k as f64, n as f64);
    let correction = 1.0 - tied / (kf * (kf * kf - 1.0) * count);
    let squares: f64 = columns.iter().map(|&c| c * c).sum();
    let statistic =
        (12.0 / (kf * count * (kf + 1.0)) * squares - 3.0 * count * (kf + 1.0)) / correction;
    out.copy_from_slice(&[statistic, special::chdtrc(kf - 1.0, statistic)]);
    0
}

fn brunner_munzel(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    normal: bool,
    out: &mut [f64],
) -> u8 {
    let (nx, ny) = (x.len() as f64, y.len() as f64);
    let ranks = average_ranks(&joined(&[x, y]));
    // The mean of the ranks of a side in both samples together, and the variance of how they
    // differ from its own ranks.
    let side = |values: &[f64], both: &[f64]| {
        let own = average_ranks(values);
        let (m, o) = (mean(both), mean(&own));
        let s = sum_by(values.len(), &|i| square(both[i] - own[i] - m + o));
        (m, s / (values.len() as f64 - 1.0))
    };
    let (mx, sx) = side(x, &ranks[..x.len()]);
    let (my, sy) = side(y, &ranks[x.len()..]);
    let pooled = nx * sx + ny * sy;
    let w = nx * ny * (my - mx) / ((nx + ny) * pooled.sqrt());
    let mut flags = 0;
    let p = if normal {
        alternative.normal(-w)
    } else {
        let over = square(nx * sx) / (nx - 1.0) + square(ny * sy) / (ny - 1.0);
        if pooled == 0.0 && over == 0.0 {
            flags = NO_FREEDOM;
        }
        alternative.t(-w, pooled * pooled / over)
    };
    out.copy_from_slice(&[w, p]);
    flags
}

fn ansari_bradley(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    method: Exactness,
    out: &mut [f64],
) -> u8 {
    let (m, n) = (x.len(), y.len());
    let total = (m + n) as f64;
    let ranks = average_ranks(&joined(&[x, y]));
    let symmetric: Vec<f64> = ranks.iter().map(|&r| r.min(total - r + 1.0)).collect();
    let statistic = sum(&symmetric[..m]);
    let repeats = tie_sizes(&joined(&[x, y])).iter().any(|&t| t > 1.0);
    let exact = match method {
        Exactness::Exact => true,
        Exactness::Asymptotic => false,
        Exactness::Auto => m < 55 && n < 55 && !repeats,
    };
    let p = if exact {
        if (m + n) as f64 * (m as f64) * total * total > 1e10 {
            out.fill(f64::NAN);
            return TOO_LARGE;
        }
        let pmf = null::ansari_bradley(m, n);
        // With ties the statistic need not be whole: the ends are taken outwards.
        let low = (statistic.floor().max(0.0) as usize + 1).min(pmf.len());
        let high = (statistic.ceil().max(0.0) as usize).min(pmf.len());
        let cdf: f64 = pmf[..low].iter().sum();
        let sf: f64 = pmf[high..].iter().sum();
        match alternative {
            Alternative::TwoSided => (2.0 * cdf.min(sf)).min(1.0),
            Alternative::Greater => cdf.min(1.0),
            Alternative::Less => sf.min(1.0),
        }
    } else {
        let (mf, nf) = (m as f64, n as f64);
        let odd = (m + n) % 2 == 1;
        let middle = if odd {
            mf * square(total + 1.0) / 4.0 / total
        } else {
            mf * (total + 2.0) / 4.0
        };
        let var = if repeats {
            let fac: f64 = symmetric.iter().map(|&s| s * s).sum();
            if odd {
                nf * mf * (16.0 * total * fac - (total + 1.0).powi(4))
                    / (16.0 * total * total * (total - 1.0))
            } else {
                nf * mf * (16.0 * fac - total * square(total + 2.0))
                    / (16.0 * total * (total - 1.0))
            }
        } else if odd {
            mf * nf * (total + 1.0) * (3.0 + total * total) / (48.0 * total * total)
        } else {
            nf * mf * (total + 2.0) * (total - 2.0) / 48.0 / (total - 1.0)
        };
        alternative.normal((middle - statistic) / var.sqrt())
    };
    out.copy_from_slice(&[statistic, p]);
    0
}

fn mood(x: &[f64], y: &[f64], alternative: Alternative, out: &mut [f64]) -> u8 {
    let (m, n) = (x.len() as f64, y.len() as f64);
    let total = m + n;
    let all = joined(&[x, y]);
    let sizes = tie_sizes(&all);
    let z = if sizes.iter().all(|&t| t == 1.0) {
        let ranks = average_ranks(&all);
        let observed = sum_by(x.len(), &|i| square(ranks[i] - (total + 1.0) / 2.0));
        let expected = m * (total * total - 1.0) / 12.0;
        let var = m * n * (total + 1.0) * (total + 2.0) * (total - 2.0) / 180.0;
        (observed - expected) / var.sqrt()
    } else {
        // Every group of equal values takes the mean score of the ranks that it covers.
        let order = order::sorted(&all);
        let first = order::sorted(x);
        let expected = m * (total * total - 1.0) / 12.0;
        let c = (total + 1.0) / 2.0;
        let (mut observed, mut correction, mut before) = (0.0, 0.0, 0.0);
        let mut taken = 0;
        for group in order.chunk_by(|a, b| a == b) {
            let t = group.len() as f64;
            let after = before + t;
            let from = before + 1.0;
            let squares = after * (after + 1.0) * (2.0 * after + 1.0) / 6.0
                - from * (from + 1.0) * (2.0 * from + 1.0) / 6.0
                + from * from;
            let ranks = after * (after + 1.0) / 2.0 - from * (from + 1.0) / 2.0 + from;
            let score = (squares - 2.0 * c * ranks + t * c * c) / t;
            let of_first = first[taken..]
                .iter()
                .take_while(|&&v| v == group[0])
                .count();
            taken += of_first;
            observed += of_first as f64 * score;
            correction += t * (t * t - 1.0) * (t * t - 4.0 + 15.0 * square(total - after - before));
            before = after;
        }
        let var = m * n * (total + 1.0) * (total * total - 4.0) / 180.0
            - m * n / (180.0 * total * (total - 1.0)) * correction;
        (observed - expected) / var.sqrt()
    };
    out.copy_from_slice(&[z, alternative.normal(z)]);
    0
}

fn center_of(x: &[f64], center: Center) -> f64 {
    match center {
        Center::Median => order::median(&mut x.to_vec()),
        Center::Mean => mean(x),
        Center::Trimmed(p) => order::trimmed_mean(x, (x.len() as f64 * p) as usize),
    }
}

/// The distances of the values of every sample from its centre.
fn distances(slices: &[&[f64]], center: Center) -> Vec<Vec<f64>> {
    slices
        .iter()
        .map(|s| {
            let c = center_of(s, center);
            s.iter().map(|v| (v - c).abs()).collect()
        })
        .collect()
}

fn levene(slices: &[&[f64]], center: Center, out: &mut [f64]) -> u8 {
    let z = distances(slices, center);
    let k = z.len() as f64;
    let sizes: Vec<f64> = z.iter().map(|z| z.len() as f64).collect();
    let means: Vec<f64> = z.iter().map(|z| mean(z)).collect();
    let total: f64 = sizes.iter().sum();
    let grand = sizes.iter().zip(&means).map(|(n, m)| n * m).sum::<f64>() / total;
    let between: f64 = sizes
        .iter()
        .zip(&means)
        .map(|(n, m)| n * square(m - grand))
        .sum();
    let within: f64 = z
        .iter()
        .zip(&means)
        .map(|(z, &m)| sum_by(z.len(), &|i| square(z[i] - m)))
        .sum();
    let w = (total - k) * between / ((k - 1.0) * within);
    out.copy_from_slice(&[w, special::fdtrc(k - 1.0, total - k, w)]);
    0
}

fn fligner(slices: &[&[f64]], center: Center, out: &mut [f64]) -> u8 {
    let z = distances(slices, center);
    let all: Vec<f64> = z.iter().flatten().copied().collect();
    let total = all.len() as f64;
    let scores: Vec<f64> = average_ranks(&all)
        .iter()
        .map(|r| special::ndtri(r / (2.0 * (total + 1.0)) + 0.5))
        .collect();
    let (grand, var) = (mean(&scores), variance(&scores, 1.0));
    let mut start = 0;
    let mut statistic = 0.0;
    for z in &z {
        let part = &scores[start..start + z.len()];
        statistic += z.len() as f64 * square(mean(part) - grand);
        start += z.len();
    }
    let statistic = statistic / var;
    out.copy_from_slice(&[statistic, special::chdtrc(z.len() as f64 - 1.0, statistic)]);
    0
}

fn bartlett(slices: &[&[f64]], out: &mut [f64]) -> u8 {
    let k = slices.len() as f64;
    let total: f64 = slices.iter().map(|s| s.len() as f64).sum();
    let free: Vec<f64> = slices.iter().map(|s| s.len() as f64 - 1.0).collect();
    let variances: Vec<f64> = slices.iter().map(|s| variance(s, 1.0)).collect();
    let pooled = free.iter().zip(&variances).map(|(n, v)| n * v).sum::<f64>() / (total - k);
    let logs: f64 = free.iter().zip(&variances).map(|(n, v)| n * v.ln()).sum();
    let numerator = (total - k) * pooled.ln() - logs;
    let inverse: f64 = free.iter().map(|n| 1.0 / n).sum();
    let denominator = 1.0 + (inverse - 1.0 / (total - k)) / (3.0 * (k - 1.0));
    let t = numerator / denominator;
    out.copy_from_slice(&[t.clamp(0.0, f64::INFINITY), special::chdtrc(k - 1.0, t)]);
    0
}

impl Statistic for Test {
    fn outputs(&self, _lengths: &[usize]) -> usize {
        match self {
            Self::WeightedTau { .. } => 1,
            Self::LinearRegression { .. } => 6,
            Self::TTestOne(_) | Self::TTest { .. } => 5,
            Self::TheilSlopes { .. } => 4,
            Self::MannWhitney { .. } | Self::Wilcoxon { .. } => 3,
            _ => 2,
        }
    }

    fn paired(&self) -> usize {
        match self {
            Self::Pearson { .. }
            | Self::Spearman(_)
            | Self::SpearmanRho(_)
            | Self::Kendall { .. }
            | Self::Chatterjee { .. }
            | Self::LinearRegression { .. }
            | Self::TheilSlopes { .. }
            | Self::SiegelSlopes { .. } => 2,
            Self::WeightedTau { rank, .. } => 2 + usize::from(*rank == RankBy::Given),
            Self::Friedman => usize::MAX,
            _ => 0,
        }
    }

    fn too_small(&self, slices: &[&[f64]]) -> bool {
        match self {
            Self::OneWay { .. } => {
                slices.iter().any(|x| x.is_empty()) || slices.iter().all(|x| x.len() == 1)
            }
            Self::Wilcoxon { .. } => slices.iter().any(|x| x.is_empty()),
            Self::Mood(_) => {
                slices.iter().any(|x| x.is_empty())
                    || slices.iter().map(|x| x.len()).sum::<usize>() < 3
            }
            Self::SpearmanRho(_)
            | Self::Kendall { .. }
            | Self::Chatterjee { .. }
            | Self::LinearRegression { .. }
            | Self::TheilSlopes { .. }
            | Self::SiegelSlopes { .. }
            | Self::WeightedTau { .. }
            | Self::AlexanderGovern => slices.iter().any(|x| x.len() <= 1),
            _ => slices.iter().any(|x| x.is_empty()),
        }
    }

    // Weighted tau ranks NaNs above every number.
    fn propagates(&self) -> bool {
        !matches!(self, Self::WeightedTau { .. })
    }

    fn compute(&self, slices: &[&[f64]], out: &mut [f64]) -> u8 {
        let x = slices[0];
        match *self {
            Self::Pearson { alternative, eps } => pearson(x, slices[1], alternative, eps, out),
            Self::Spearman(alternative) => spearman(x, slices[1], alternative, out),
            Self::SpearmanRho(alternative) => {
                let ranks = (average_ranks(x), average_ranks(slices[1]));
                pearson(&ranks.0, &ranks.1, alternative, 0.0, out) & CONSTANT
            }
            Self::Kendall {
                alternative,
                method,
                tau_c,
            } => kendall(x, slices[1], alternative, method, tau_c, out),
            Self::WeightedTau {
                ref weights,
                additive,
                rank,
            } => {
                // NaNs are one value, below all numbers.
                let low = |v: &[f64]| -> Vec<f64> {
                    if !v.iter().any(|v| v.is_nan()) {
                        return v.to_vec();
                    }
                    let numbers = v.iter().copied().filter(|v| !v.is_nan());
                    let below = numbers.fold(0.0, f64::min).next_down();
                    v.iter()
                        .map(|&v| if v.is_nan() { below } else { v })
                        .collect()
                };
                let (x, y) = (&low(x)[..], &low(slices[1])[..]);
                // The weight of each element by the place of its given rank among the ranks.
                let given = (rank == RankBy::Given).then(|| {
                    let ranks = low(slices[2]);
                    let mut distinct = ranks.clone();
                    distinct.sort_by(ascending);
                    distinct.dedup();
                    ranks
                        .iter()
                        .map(|r| {
                            let at = distinct.partition_point(|d| d < r);
                            weights.get(at).copied().unwrap_or(f64::NAN)
                        })
                        .collect::<Vec<f64>>()
                });
                let given = given.as_deref();
                let mut tau = weighted_tau(x, y, given, weights, additive);
                if rank == RankBy::Both {
                    tau = (tau + weighted_tau(y, x, None, weights, additive)) / 2.0;
                }
                out[0] = tau;
                0
            }
            Self::Chatterjee { continuous } => chatterjee(x, slices[1], continuous, out),
            Self::LinearRegression { alternative, eps } => {
                regression(x, slices[1], alternative, eps, out)
            }
            Self::TheilSlopes { alpha, separate } => theil(x, slices[1], alpha, separate, out),
            Self::SiegelSlopes { separate } => siegel(x, slices[1], separate, out),
            Self::TTestOne(alternative) => {
                let n = x.len() as f64;
                let m = mean(x);
                let error = (variance(x, 1.0) / n).sqrt();
                let null = slices[1].first().copied().unwrap_or(f64::NAN);
                finish_t(m - null, n - 1.0, error, m, alternative, out);
                precision(x, m, f64::EPSILON)
            }
            Self::TTest {
                alternative,
                equal_var,
                trim,
            } => {
                let (v1, m1, n1) = trimmed(x, trim);
                let (v2, m2, n2) = trimmed(slices[1], trim);
                let (df, error) = t_denominator(v1, n1, v2, n2, equal_var);
                finish_t(m1 - m2, df, error, m1 - m2, alternative, out);
                precision(x, mean(x), f64::EPSILON)
                    | precision(slices[1], mean(slices[1]), f64::EPSILON)
            }
            Self::OneWay { equal_var } => one_way(slices, equal_var, out),
            Self::AlexanderGovern => alexander_govern(slices, f64::EPSILON, out),
            Self::MannWhitney {
                alternative,
                correction,
                method,
            } => mann_whitney(x, slices[1], alternative, correction, method, out),
            Self::RankSums(alternative) => {
                let (n1, n2) = (x.len() as f64, slices[1].len() as f64);
                let ranks = average_ranks(&joined(slices));
                let expected = n1 * (n1 + n2 + 1.0) / 2.0;
                let z =
                    (sum(&ranks[..x.len()]) - expected) / (n1 * n2 * (n1 + n2 + 1.0) / 12.0).sqrt();
                out.copy_from_slice(&[z, alternative.normal(z)]);
                0
            }
            Self::Wilcoxon {
                alternative,
                zeros,
                correction,
                method,
            } => wilcoxon(x, alternative, zeros, correction, method, out),
            Self::Kruskal => kruskal(slices, out),
            Self::Friedman => friedman(slices, out),
            Self::BrunnerMunzel {
                alternative,
                normal,
            } => brunner_munzel(x, slices[1], alternative, normal, out),
            Self::AnsariBradley {
                alternative,
                method,
            } => ansari_bradley(x, slices[1], alternative, method, out),
            Self::Mood(alternative) => mood(x, slices[1], alternative, out),
            Self::Levene(center) => levene(slices, center, out),
            Self::Fligner(center) => fligner(slices, center, out),
            Self::Bartlett => bartlett(slices, out),
        }
    }
}

/// `scipy.stats.somersd` of a contingency table of `rows` rows: the statistic and the p-value.
pub fn somers_d(table: &[f64], rows: usize, alternative: Alternative) -> (f64, f64) {
    let columns = table.len().checked_div(rows).unwrap_or(0);
    if rows <= 1 || columns <= 1 {
        return (f64::NAN, f64::NAN);
    }
    // cumulative[i][j]: the sum of the table above and left of (i, j).
    let mut cumulative = vec![0.0; (rows + 1) * (columns + 1)];
    let width = columns + 1;
    for i in 0..rows {
        for j in 0..columns {
            cumulative[(i + 1) * width + j + 1] = table[i * columns + j]
                + cumulative[i * width + j + 1]
                + cumulative[(i + 1) * width + j]
                - cumulative[i * width + j];
        }
    }
    let at = |i: usize, j: usize| cumulative[i * width + j];
    let total = at(rows, columns);
    let (mut concordant, mut discordant, mut squares) = (0.0, 0.0, 0.0);
    let mut row_squares = 0.0;
    for i in 0..rows {
        row_squares += square(at(i + 1, columns) - at(i, columns));
        for j in 0..columns {
            let v = table[i * columns + j];
            let same = at(i, j) + total - at(i + 1, columns) - at(rows, j + 1) + at(i + 1, j + 1);
            let crossed = at(rows, j) - at(i + 1, j) + at(i, columns) - at(i, j + 1);
            concordant += v * same;
            discordant += v * crossed;
            squares += v * square(same - crossed);
        }
    }
    let difference = concordant - discordant;
    let d = difference / (total * total - row_squares);
    let spread = squares - difference * difference / total;
    (d, alternative.normal(difference / (4.0 * spread).sqrt()))
}

/// Page's test of an ordered alternative: `L` of rows of ranks, `predicted[j]` being the rank
/// expected of column `j`, and its p-value, exact or by the normal limit. `None` if the exact
/// distribution is too large.
pub fn page_trend(ranks: &[f64], predicted: &[f64], exact: bool) -> Option<(f64, f64)> {
    let n = predicted.len();
    let m = ranks.len().checked_div(n)?;
    let l: f64 = (0..n)
        .map(|j| predicted[j] * (0..m).map(|i| ranks[i * n + j]).sum::<f64>())
        .sum();
    let p = if exact {
        null::page_sf(l, m, n)?
    } else {
        let (m, n) = (m as f64, n as f64);
        let expected = m * n * square(n + 1.0) / 4.0;
        let var = m * n * n * (n + 1.0) * (n * n - 1.0) / 144.0;
        special::ndtr(-(l - expected) / var.sqrt())
    };
    Some((l, p))
}

/// Student's t test from the means, the standard deviations and the sizes of two samples: `t` and
/// the p-value.
pub fn t_test_from_stats(
    [mean1, std1, n1]: [f64; 3],
    [mean2, std2, n2]: [f64; 3],
    equal_var: bool,
    alternative: Alternative,
) -> (f64, f64) {
    let (df, error) = t_denominator(std1 * std1, n1, std2 * std2, n2, equal_var);
    let t = (mean1 - mean2) / error;
    (t, alternative.t(t, df))
}
