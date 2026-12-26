//! Tests of normality and of goodness of fit, and what combines or adjusts p-values.

use faer::{Mat, Side};

use super::dist::{self, Alternative};
use super::hypothesis::{Exactness, NEARLY_CONSTANT, TOO_LARGE, UNEQUAL_SUMS};
use super::null::{self, gcd};
use super::order::{self, Method, ascending};
use super::reduce::Statistic;
use super::summary::{mean, sum, sum_by, variance};
use crate::special;

/// How p-values of several tests of one hypothesis are combined.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Combine {
    Fisher,
    Pearson,
    MudholkarGeorge,
    Tippett,
    Stouffer,
}

/// Which form of the k-sample Anderson-Darling statistic of Scholz and Stephens.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ecdf {
    /// Ties share their rank.
    Midrank,
    /// The empirical distribution function from the right.
    Right,
    /// For values without ties.
    Continuous,
}

/// A test of fit, or what is made of p-values.
#[derive(Clone, PartialEq, Debug)]
pub enum Fit {
    /// The skewness test of D'Agostino: the normal deviate and its p-value.
    Skewness(Alternative),
    /// The kurtosis test of Anscombe and Glynn.
    Kurtosis(Alternative),
    /// D'Agostino and Pearson's sum of the squares of both.
    Normality,
    /// Jarque and Bera's test.
    JarqueBera,
    /// Shapiro and Wilk's `W`, by the approximations of Royston (1992, 1995).
    ShapiroWilk,
    /// The power divergence of observed from expected frequencies: the two samples, or the
    /// observed alone against their mean. `check` is the relative difference of the sums that is
    /// allowed. Gives the statistic, the p-value and the number of frequencies.
    PowerDivergence {
        lambda: f64,
        ddof: f64,
        check: Option<f64>,
    },
    /// The one-sample test of Kolmogorov and Smirnov of values and their distribution function
    /// at them: `D`, the p-value, where `D` is, and on which side.
    KolmogorovSmirnov {
        alternative: Alternative,
        method: Exactness,
        twice: bool,
    },
    /// The same of two samples.
    Smirnov {
        alternative: Alternative,
        method: Exactness,
    },
    /// The test of Cramér and von Mises, from the distribution function at the values.
    CramerVonMises,
    /// The same of two samples.
    CramerVonMisesTwo(Exactness),
    /// The k-sample Anderson-Darling statistic, normalised, and the statistic itself.
    AndersonDarling(Ecdf),
    /// The test of Epps and Singleton with the characteristic function at `t`.
    EppsSingleton(Vec<f64>),
    /// The statistic and the p-value of p-values, with weights for [`Combine::Stouffer`].
    CombinePvalues(Combine),
    /// The adjusted p-values of Benjamini and Hochberg, or of Benjamini and Yekutieli.
    FalseDiscovery { dependent: bool },
    /// The test of where the quantiles `p` of a sample are, against `q`: the second and third
    /// samples. Gives the statistics, which of the two they are, and the p-values.
    Quantile(Alternative),
    /// Confidence intervals of the quantiles `p`, the second sample: the low ends, then the
    /// high ones.
    QuantileInterval {
        alternative: Alternative,
        confidence: f64,
    },
}

/// The smallest `k` of `0..=n` for which `found(k)`, `n` if none.
fn first_of(n: usize, found: impl Fn(f64) -> bool) -> usize {
    let (mut low, mut high) = (0, n);
    while low < high {
        let middle = low + (high - low) / 2;
        if found(middle as f64) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    low
}

fn quantile_test(x: &[f64], q: &[f64], p: &[f64], alternative: Alternative, out: &mut [f64]) {
    let sorted = order::sorted(x);
    let n = x.len() as f64;
    let m = p.len();
    let missing = x.iter().any(|v| v.is_nan());
    for (i, (&q, &p)) in q.iter().zip(p).enumerate() {
        let undefined = missing || x.is_empty() || q.is_nan() || !(p > 0.0 && p < 1.0);
        let (statistic, kind, pvalue) = if undefined {
            (f64::NAN, f64::NAN, f64::NAN)
        } else {
            // How many values are at most q, and how many are below it.
            let most = sorted.partition_point(|&v| v <= q) as f64;
            let below = sorted.partition_point(|&v| v < q) as f64;
            let cdf = special::bdtr(most, n, p);
            let sf = if below < 1.0 {
                1.0
            } else {
                special::bdtrc(below - 1.0, n, p)
            };
            match alternative {
                Alternative::Less => (below, 2.0, sf),
                Alternative::Greater => (most, 1.0, cdf),
                Alternative::TwoSided if cdf > sf => (below, 2.0, (2.0 * sf).min(1.0)),
                Alternative::TwoSided => (most, 1.0, (2.0 * cdf).min(1.0)),
            }
        };
        out[i] = statistic;
        out[m + i] = kind;
        out[2 * m + i] = pvalue;
    }
}

fn quantile_interval(
    x: &[f64],
    p: &[f64],
    alternative: Alternative,
    confidence: f64,
    out: &mut [f64],
) {
    let sorted = order::sorted(x);
    let n = x.len();
    let m = p.len();
    let tail = match alternative {
        Alternative::TwoSided => (1.0 - confidence) / 2.0,
        _ => 1.0 - confidence,
    };
    let missing = x.iter().any(|v| v.is_nan());
    for (i, &p) in p.iter().enumerate() {
        let (mut low, mut high) = (f64::NAN, f64::NAN);
        if !missing && n > 0 && p > 0.0 && p < 1.0 {
            let size = n as f64;
            if alternative == Alternative::Less {
                low = f64::NEG_INFINITY;
            } else {
                // The order statistic below the quantile of the binomial.
                let k = first_of(n, |k| special::bdtr(k, size, p) >= tail);
                if k >= 1 {
                    low = sorted[k - 1];
                }
            }
            if alternative == Alternative::Greater {
                high = f64::INFINITY;
            } else {
                let k = first_of(n, |k| special::bdtrc(k, size, p) <= tail);
                if k < n {
                    high = sorted[k];
                }
            }
        }
        out[i] = low;
        out[m + i] = high;
    }
}

fn square(x: f64) -> f64 {
    x * x
}

/// The central moments of orders 2, 3 and 4.
fn moments(x: &[f64]) -> (f64, f64, f64, f64) {
    let n = x.len() as f64;
    let m = mean(x);
    let at = |k: i32| sum_by(x.len(), &|i| (x[i] - m).powi(k)) / n;
    (m, at(2), at(3), at(4))
}

/// The skewness and the kurtosis, NaN for values that differ from the mean by rounding only.
fn shape(x: &[f64]) -> (f64, f64) {
    let (m, m2, m3, m4) = moments(x);
    if m2 <= square(f64::EPSILON * m) {
        (f64::NAN, f64::NAN)
    } else {
        (m3 / m2.powf(1.5), m4 / (m2 * m2))
    }
}

fn skew_deviate(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    if n < 8.0 {
        return f64::NAN;
    }
    let y = shape(x).0 * ((n + 1.0) * (n + 3.0) / (6.0 * (n - 2.0))).sqrt();
    let beta = 3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0)
        / ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0));
    let w = -1.0 + (2.0 * (beta - 1.0)).sqrt();
    let delta = 1.0 / (0.5 * w.ln()).sqrt();
    let alpha = (2.0 / (w - 1.0)).sqrt();
    let y = if y == 0.0 { 1.0 } else { y };
    delta * (y / alpha + (square(y / alpha) + 1.0).sqrt()).ln()
}

fn kurtosis_deviate(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    if n < 5.0 {
        return f64::NAN;
    }
    let expected = 3.0 * (n - 1.0) / (n + 1.0);
    let var = 24.0 * n * (n - 2.0) * (n - 3.0) / ((n + 1.0) * (n + 1.0) * (n + 3.0) * (n + 5.0));
    let v = (shape(x).1 - expected) / var.sqrt();
    let third = 6.0 * (n * n - 5.0 * n + 2.0) / ((n + 7.0) * (n + 9.0))
        * (6.0 * (n + 3.0) * (n + 5.0) / (n * (n - 2.0) * (n - 3.0))).sqrt();
    let a = 6.0 + 8.0 / third * (2.0 / third + (1.0 + 4.0 / (third * third)).sqrt());
    let first = 1.0 - 2.0 / (9.0 * a);
    let denominator = 1.0 + v * (2.0 / (a - 4.0)).sqrt();
    let second = if denominator == 0.0 {
        f64::NAN
    } else {
        denominator.signum() * ((1.0 - 2.0 / a) / denominator.abs()).cbrt()
    };
    (first - second) / (2.0 / (9.0 * a)).sqrt()
}

/// `W` and its p-value, after J. P. Royston, "Approximating the Shapiro-Wilk W-test for
/// non-normality", Statistics and Computing 2 (1992), and Applied Statistics 44 (1995), R94.
/// Needs `n >= 3`.
fn shapiro_wilk(x: &[f64]) -> (f64, f64) {
    let n = x.len();
    let y = order::sorted(x);
    let range = y[n - 1] - y[0];
    if range == 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let size = n as f64;
    let polynomial = |c: &[f64], v: f64| c.iter().rev().fold(0.0, |s, &c| s * v + c);
    // The weights of the upper half, from the expected normal order statistics.
    let half = n / 2;
    let mut a: Vec<f64> = (0..half)
        .map(|i| -special::ndtri((i as f64 + 1.0 - 0.375) / (size + 0.25)))
        .collect();
    if n == 3 {
        a[0] = std::f64::consts::FRAC_1_SQRT_2;
    } else {
        let squares: f64 = 2.0 * a.iter().map(|v| v * v).sum::<f64>();
        let u = 1.0 / size.sqrt();
        let root = squares.sqrt();
        let first = a[0] / root
            + polynomial(
                &[0.0, 0.221157, -0.147981, -2.071190, 4.434685, -2.706056],
                u,
            );
        let (skip, factor) = if n > 5 {
            let second = a[1] / root
                + polynomial(
                    &[0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633],
                    u,
                );
            let rest = squares - 2.0 * square(a[0]) - 2.0 * square(a[1]);
            let left = 1.0 - 2.0 * square(first) - 2.0 * square(second);
            a[1] = second;
            (2, (rest / left).sqrt())
        } else {
            let rest = squares - 2.0 * square(a[0]);
            (1, (rest / (1.0 - 2.0 * square(first))).sqrt())
        };
        a[0] = first;
        a[skip..].iter_mut().for_each(|v| *v /= factor);
    }
    // The square of the correlation of the values with their weights, and its complement.
    let scaled: Vec<f64> = y.iter().map(|v| v / range).collect();
    let centre = mean(&scaled);
    let along: f64 = (0..half)
        .map(|i| a[i] * (scaled[n - 1 - i] - scaled[i]))
        .sum();
    let weights: f64 = 2.0 * a.iter().map(|v| v * v).sum::<f64>();
    let spread = sum_by(n, &|i| square(scaled[i] - centre));
    let root = (weights * spread).sqrt();
    let complement = (root - along) * (root + along) / (weights * spread);
    let w = 1.0 - complement;
    let p = if n == 3 {
        (6.0 / std::f64::consts::PI) * (w.sqrt().asin() - 0.75_f64.sqrt().asin())
    } else {
        let mut v = complement.ln();
        let (mu, sigma) = if n <= 11 {
            let gamma = polynomial(&[-2.273, 0.459], size);
            if v >= gamma {
                return (w, 1e-19);
            }
            v = -(gamma - v).ln();
            (
                polynomial(&[0.544, -0.39978, 0.025054, -0.0006714], size),
                polynomial(&[1.3822, -0.77857, 0.062767, -0.0020322], size).exp(),
            )
        } else {
            let l = size.ln();
            (
                polynomial(&[-1.5861, -0.31082, -0.083751, 0.0038915], l),
                polynomial(&[-0.4803, -0.082676, 0.0030302], l).exp(),
            )
        };
        special::ndtr(-(v - mu) / sigma)
    };
    (w.clamp(f64::NEG_INFINITY, 1.0), p.clamp(0.0, 1.0))
}

fn power_divergence(
    slices: &[&[f64]],
    lambda: f64,
    ddof: f64,
    check: Option<f64>,
) -> ([f64; 3], u8) {
    let observed = slices[0];
    let n = observed.len();
    let average;
    let expected: &[f64] = match slices.get(1) {
        Some(e) => e,
        None => {
            average = vec![mean(observed); n];
            &average
        }
    };
    let mut flags = 0;
    if let (Some(rtol), Some(_)) = (check, slices.get(1)) {
        let (a, b) = (sum(observed), sum(expected));
        if (a - b).abs() / a.min(b) > rtol {
            flags = UNEQUAL_SUMS;
        }
    }
    let term = |i: usize| {
        let (o, e) = (observed[i], expected[i]);
        if lambda == 1.0 {
            square(o - e) / e
        } else if lambda == 0.0 {
            2.0 * special::xlogy(o, o / e)
        } else if lambda == -1.0 {
            2.0 * special::xlogy(e, e / o)
        } else {
            o * ((o / e).powf(lambda) - 1.0) / (0.5 * lambda * (lambda + 1.0))
        }
    };
    let statistic = sum_by(n, &term);
    let p = special::chdtrc(n as f64 - 1.0 - ddof, statistic);
    ([statistic, p, n as f64], flags)
}

/// The greatest distance of the empirical from the given distribution function, above or below,
/// and the value it is at. `at` holds `(x, cdf(x))` in order of `x`.
fn distance(at: &[(f64, f64)], above: bool) -> (f64, f64) {
    let n = at.len() as f64;
    let mut best = (f64::NEG_INFINITY, f64::NAN);
    for (i, &(x, f)) in at.iter().enumerate() {
        let d = if above {
            (i + 1) as f64 / n - f
        } else {
            f - i as f64 / n
        };
        if d > best.0 || d.is_nan() {
            best = (d, x);
            if d.is_nan() {
                break;
            }
        }
    }
    best
}

fn one_sample_ks(
    x: &[f64],
    cdf: &[f64],
    alternative: Alternative,
    method: Exactness,
    twice: bool,
    out: &mut [f64],
) {
    let mut at: Vec<(f64, f64)> = x.iter().copied().zip(cdf.iter().copied()).collect();
    at.sort_by(|a, b| ascending(&a.0, &b.0));
    let n = at.len();
    let (plus, minus) = (distance(&at, true), distance(&at, false));
    let ((d, location), sign) = match alternative {
        Alternative::Greater => (plus, 1.0),
        Alternative::Less => (minus, -1.0),
        Alternative::TwoSided if plus.0 > minus.0 => (plus, 1.0),
        Alternative::TwoSided => (minus, -1.0),
    };
    let p = if alternative != Alternative::TwoSided {
        special::smirnov(n as f64, d)
    } else if twice {
        2.0 * special::smirnov(n as f64, d)
    } else if method == Exactness::Asymptotic {
        special::kolmogorov(d * (n as f64).sqrt())
    } else {
        dist::kolmogorov_sf(n, d)
    };
    out.copy_from_slice(&[d, p.clamp(0.0, 1.0), location, sign]);
}

fn two_sample_ks(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    method: Exactness,
    out: &mut [f64],
) -> u8 {
    let (a, b) = (order::sorted(x), order::sorted(y));
    let (m, n) = (a.len(), b.len());
    // Over the values of both, the difference of the distribution functions.
    let (mut i, mut j) = (0, 0);
    let mut low = (f64::INFINITY, f64::NAN);
    let mut high = (f64::NEG_INFINITY, f64::NAN);
    while i < m || j < n {
        let v = match (a.get(i), b.get(j)) {
            (Some(&u), Some(&v)) => u.min(v),
            (Some(&u), None) => u,
            (None, Some(&v)) => v,
            (None, None) => break,
        };
        while a.get(i) == Some(&v) {
            i += 1;
        }
        while b.get(j) == Some(&v) {
            j += 1;
        }
        // Rounded as SciPy's, which decides which of equal differences is the largest.
        let at = |i: usize, m: usize| {
            if i == m {
                1.0
            } else {
                i as f64 * (1.0 / m as f64)
            }
        };
        let d = at(i, m) - at(j, n);
        if d < low.0 {
            low = (d, v);
        }
        if d > high.0 {
            high = (d, v);
        }
    }
    let below = (-low.0).clamp(0.0, 1.0);
    let use_low = match alternative {
        Alternative::Less => true,
        Alternative::TwoSided => below > high.0,
        Alternative::Greater => false,
    };
    let (mut d, location, sign) = if use_low {
        (below, low.1, -1.0)
    } else {
        (high.0, high.1, 1.0)
    };
    let two = alternative == Alternative::TwoSided;
    let mut flags = 0;
    let exact = match method {
        Exactness::Exact => true,
        Exactness::Asymptotic => false,
        Exactness::Auto => m.max(n) <= 10_000,
    };
    let mut p = None;
    if exact {
        let lcm = m as f64 / gcd(m, n) as f64 * n as f64;
        let h = (d * lcm).round_ties_even();
        p = null::smirnov_two_sample(m, n, h, two);
        if p.is_some() {
            d = h / lcm;
        } else {
            flags = TOO_LARGE;
        }
    }
    let p = p.unwrap_or_else(|| {
        let (m, n) = (m.max(n) as f64, m.min(n) as f64);
        let effective = m * n / (m + n);
        if two {
            dist::kolmogorov_sf(effective.round_ties_even() as usize, d)
        } else {
            let z = effective.sqrt() * d;
            (-2.0 * z * z - 2.0 * z * (m + 2.0 * n) / (m * n * (m + n)).sqrt() / 3.0).exp()
        }
    });
    out.copy_from_slice(&[d, p.clamp(0.0, 1.0), location, sign]);
    flags
}

fn cramer_von_mises_two(x: &[f64], y: &[f64], method: Exactness, out: &mut [f64]) -> u8 {
    let (m, n) = (x.len(), y.len());
    let (nx, ny) = (m as f64, n as f64);
    let (a, b) = (order::sorted(x), order::sorted(y));
    let both: Vec<f64> = a.iter().chain(&b).copied().collect();
    let mut r = vec![0.0; m + n];
    order::ranks(&both, order::Ties::Average, &mut r);
    let part = |r: &[f64]| sum_by(r.len(), &|i| square(r[i] - (i + 1) as f64));
    let u = nx * part(&r[..m]) + ny * part(&r[m..]);
    let (k, total) = (nx * ny, nx + ny);
    let t = u / (k * total) - (4.0 * k - 1.0) / (6.0 * total);
    let exact = match method {
        Exactness::Exact => true,
        Exactness::Asymptotic => false,
        Exactness::Auto => m.max(n) <= 20,
    };
    let p = if exact {
        match null::cramer_von_mises_two_sample(u, m, n) {
            Some(p) => p,
            None => {
                out.fill(f64::NAN);
                return TOO_LARGE;
            }
        }
    } else {
        let expected = (1.0 + 1.0 / total) / 6.0;
        let var = (total + 1.0) * (4.0 * k * total - 3.0 * (nx * nx + ny * ny) - 2.0 * k)
            / (45.0 * total * total * 4.0 * k);
        let normal = 1.0 / 6.0 + (t - expected) / (45.0 * var).sqrt();
        if normal < 0.003 {
            1.0
        } else {
            dist::cramer_von_mises_sf(normal)
        }
    };
    out.copy_from_slice(&[t, p]);
    0
}

/// Scholz and Stephens' `A2akN` and its standardisation.
fn anderson_darling(slices: &[&[f64]], kind: Ecdf, out: &mut [f64]) {
    let k = slices.len();
    let all = order::sorted(&slices.concat());
    let total = all.len();
    let size = total as f64;
    // The distinct values with the numbers of values below them and equal to them.
    let mut distinct: Vec<(f64, f64, f64)> = Vec::new();
    let mut before = 0;
    for g in all.chunk_by(|a, b| a == b) {
        distinct.push((g[0], before as f64, g.len() as f64));
        before += g.len();
    }
    let mut statistic = 0.0;
    let mut harmonic = 0.0;
    for s in slices {
        let ni = s.len() as f64;
        harmonic += 1.0 / ni;
        let s = order::sorted(s);
        let upto = |v: f64| s.partition_point(|&a| a <= v) as f64;
        let part = match kind {
            Ecdf::Midrank => sum_by(distinct.len(), &|j| {
                let (v, below, equal) = distinct[j];
                let right = upto(v);
                let m = right - (right - s.partition_point(|&a| a < v) as f64) / 2.0;
                let b = below + equal / 2.0;
                equal / size * square(size * m - b * ni) / (b * (size - b) - size * equal / 4.0)
            }),
            Ecdf::Right => sum_by(distinct.len() - 1, &|j| {
                let (v, below, equal) = distinct[j];
                let b = below + equal;
                equal / size * square(size * upto(v) - b * ni) / (b * (size - b))
            }),
            Ecdf::Continuous => sum_by(total - 1, &|j| {
                let b = (j + 1) as f64;
                square(size * upto(all[j]) - b * ni) / (b * (size - b))
            }),
        };
        statistic += part / ni;
    }
    match kind {
        Ecdf::Midrank => statistic *= (size - 1.0) / size,
        Ecdf::Continuous => statistic /= size,
        Ecdf::Right => {}
    }
    // The sums of 1 / (N - i) for i from 1 on.
    let mut partial = 0.0;
    let mut g = 0.0;
    for i in 2..total {
        partial += 1.0 / (size + 1.0 - i as f64);
        g += partial / i as f64;
    }
    let h = partial + 1.0;
    let k = k as f64;
    let big = harmonic;
    let a = (4.0 * g - 6.0) * (k - 1.0) + (10.0 - 6.0 * g) * big;
    let b = (2.0 * g - 4.0) * k * k + 8.0 * h * k + (2.0 * g - 14.0 * h - 4.0) * big - 8.0 * h
        + 4.0 * g
        - 6.0;
    let c = (6.0 * h + 2.0 * g - 2.0) * k * k
        + (4.0 * h - 4.0 * g + 6.0) * k
        + (2.0 * h - 6.0) * big
        + 4.0 * h;
    let d = (2.0 * h + 6.0) * k * k - 4.0 * h * k;
    let var = (a * size.powi(3) + b * size * size + c * size + d)
        / ((size - 1.0) * (size - 2.0) * (size - 3.0));
    out.copy_from_slice(&[(statistic - (k - 1.0)) / var.sqrt(), statistic]);
}

fn epps_singleton(x: &[f64], y: &[f64], t: &[f64], out: &mut [f64]) -> u8 {
    out.fill(f64::NAN);
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return 0;
    }
    let (nx, ny) = (x.len(), y.len());
    let total = (nx + ny) as f64;
    let all: Vec<f64> = x.iter().chain(y).copied().collect();
    let sigma = order::range(&all, 0.25, 0.75, Method::Linear) / 2.0;
    let k = 2 * t.len();
    // cos and sin of t x / sigma, their means and their covariances.
    let features = |v: &[f64]| {
        let len = v.len();
        let mut g = vec![0.0; k * len];
        for (j, &at) in t.iter().enumerate() {
            for (i, &v) in v.iter().enumerate() {
                let (s, c) = (at / sigma * v).sin_cos();
                g[j * len + i] = c;
                g[(t.len() + j) * len + i] = s;
            }
        }
        let means: Vec<f64> = g.chunks(len).map(mean).collect();
        (g, means)
    };
    let (gx, mx) = features(x);
    let (gy, my) = features(y);
    let covariance = |g: &[f64], means: &[f64], n: usize, a: usize, b: usize| {
        sum_by(n, &|i| {
            (g[a * n + i] - means[a]) * (g[b * n + i] - means[b])
        }) / n as f64
    };
    let matrix = Mat::from_fn(k, k, |a, b| {
        total / nx as f64 * covariance(&gx, &mx, nx, a, b)
            + total / ny as f64 * covariance(&gy, &my, ny, a, b)
    });
    let Ok(eigen) = matrix.self_adjoint_eigen(Side::Lower) else {
        return 0;
    };
    let values = eigen.S().column_vector();
    let vectors = eigen.U();
    let largest = (0..k).fold(0.0_f64, |m, i| m.max(values[i].abs()));
    let cut = largest * k as f64 * f64::EPSILON;
    let gap: Vec<f64> = mx.iter().zip(&my).map(|(a, b)| a - b).collect();
    let (mut w, mut rank) = (0.0, 0);
    for i in 0..k {
        if values[i].abs() > cut {
            let along: f64 = (0..k).map(|a| vectors[(a, i)] * gap[a]).sum();
            w += along * along / values[i];
            rank += 1;
        }
    }
    w *= total;
    if nx.max(ny) < 25 {
        w /= 1.0 + total.powf(-0.45) + 10.1 * ((nx as f64).powf(-1.7) + (ny as f64).powf(-1.7));
    }
    out.copy_from_slice(&[w, special::chdtrc(rank as f64, w)]);
    if rank < k { NEARLY_CONSTANT } else { 0 }
}

fn combine(slices: &[&[f64]], method: Combine, out: &mut [f64]) {
    let p = slices[0];
    let n = p.len() as f64;
    let logs = || sum_by(p.len(), &|i| p[i].ln());
    let complements = || sum_by(p.len(), &|i| (-p[i]).ln_1p());
    let (statistic, pvalue) = match method {
        Combine::Fisher => {
            let s = -2.0 * logs();
            (s, special::chdtrc(2.0 * n, s))
        }
        Combine::Pearson => {
            let s = 2.0 * complements();
            (s, special::chdtr(2.0 * n, -s))
        }
        Combine::MudholkarGeorge => {
            let factor = (3.0 / n).sqrt() / std::f64::consts::PI;
            let s = -logs() + complements();
            let nu = 5.0 * n + 4.0;
            let t = s * factor * (nu / (nu - 2.0)).sqrt();
            (s, special::stdtr(nu, -t))
        }
        Combine::Tippett => {
            let s = p.iter().fold(
                f64::INFINITY,
                |a, &b| {
                    if b < a || b.is_nan() { b } else { a }
                },
            );
            // 1 - (1 - s)^n
            (s, -(n * (-s).ln_1p()).exp_m1())
        }
        Combine::Stouffer => {
            let weight = |i: usize| slices.get(1).map_or(1.0, |w| w[i]);
            let norm = sum_by(p.len(), &|i| square(weight(i))).sqrt();
            let s = sum_by(p.len(), &|i| -weight(i) * special::ndtri(p[i])) / norm;
            (s, special::ndtr(-s))
        }
    };
    out.copy_from_slice(&[statistic, pvalue]);
}

fn false_discovery(p: &[f64], dependent: bool, out: &mut [f64]) {
    let m = p.len();
    if m <= 1 {
        out.copy_from_slice(p);
        return;
    }
    let mut at: Vec<usize> = (0..m).collect();
    at.sort_by(|&i, &j| ascending(&p[i], &p[j]));
    let harmonic = if dependent {
        sum_by(m, &|i| 1.0 / (i + 1) as f64)
    } else {
        1.0
    };
    let mut smallest = f64::INFINITY;
    for (rank, &i) in at.iter().enumerate().rev() {
        let v = p[i] * (m as f64 / (rank + 1) as f64) * harmonic;
        // A NaN stays, and spreads to the smaller ones, as with `minimum.accumulate`.
        if v < smallest || v.is_nan() {
            smallest = v;
        }
        out[i] = smallest.clamp(0.0, 1.0);
    }
}

impl Statistic for Fit {
    fn outputs(&self, lengths: &[usize]) -> usize {
        match self {
            Self::KolmogorovSmirnov { .. } | Self::Smirnov { .. } => 4,
            Self::PowerDivergence { .. } => 3,
            Self::FalseDiscovery { .. } => lengths.first().copied().unwrap_or(0),
            Self::Quantile(_) => 3 * lengths.get(1).copied().unwrap_or(0),
            Self::QuantileInterval { .. } => 2 * lengths.get(1).copied().unwrap_or(0),
            _ => 2,
        }
    }

    fn paired(&self) -> usize {
        match self {
            Self::PowerDivergence { .. }
            | Self::KolmogorovSmirnov { .. }
            | Self::CombinePvalues(_) => 2,
            _ => 0,
        }
    }

    fn too_small(&self, slices: &[&[f64]]) -> bool {
        match self {
            // No frequencies give a statistic of 0 and a NaN p-value.
            Self::PowerDivergence { .. } => false,
            Self::ShapiroWilk => slices[0].len() < 3,
            Self::Skewness(_) | Self::Normality => slices[0].len() < 8,
            Self::Kurtosis(_) => slices[0].len() < 5,
            Self::Quantile(_) | Self::QuantileInterval { .. } => false,
            Self::CramerVonMises | Self::CramerVonMisesTwo(_) => {
                slices.iter().any(|x| x.len() <= 1)
            }
            Self::EppsSingleton(_) => slices.iter().any(|x| x.len() <= 4),
            _ => slices.iter().any(|x| x.is_empty()),
        }
    }

    fn compute(&self, slices: &[&[f64]], out: &mut [f64]) -> u8 {
        let x = slices[0];
        match *self {
            Self::Skewness(alternative) => {
                let z = skew_deviate(x);
                out.copy_from_slice(&[z, alternative.normal(z)]);
                0
            }
            Self::Kurtosis(alternative) => {
                let z = kurtosis_deviate(x);
                out.copy_from_slice(&[z, alternative.normal(z)]);
                0
            }
            Self::Normality => {
                let s = square(skew_deviate(x)) + square(kurtosis_deviate(x));
                out.copy_from_slice(&[s, special::chdtrc(2.0, s)]);
                0
            }
            Self::JarqueBera => {
                let (skew, kurtosis) = shape(x);
                let s = x.len() as f64 / 6.0 * (square(skew) + square(kurtosis - 3.0) / 4.0);
                out.copy_from_slice(&[s, special::chdtrc(2.0, s)]);
                0
            }
            Self::ShapiroWilk => {
                let (w, p) = shapiro_wilk(x);
                out.copy_from_slice(&[w, p]);
                0
            }
            Self::PowerDivergence {
                lambda,
                ddof,
                check,
            } => {
                let (values, flags) = power_divergence(slices, lambda, ddof, check);
                out.copy_from_slice(&values);
                flags
            }
            Self::KolmogorovSmirnov {
                alternative,
                method,
                twice,
            } => {
                one_sample_ks(x, slices[1], alternative, method, twice, out);
                0
            }
            Self::Smirnov {
                alternative,
                method,
            } => two_sample_ks(x, slices[1], alternative, method, out),
            Self::CramerVonMises => {
                let y = order::sorted(x);
                let n = y.len() as f64;
                let w = 1.0 / (12.0 * n)
                    + sum_by(y.len(), &|i| {
                        square((2.0 * (i + 1) as f64 - 1.0) / (2.0 * n) - y[i])
                    });
                out.copy_from_slice(&[w, dist::cramer_von_mises_sf_n(w, n)]);
                0
            }
            Self::CramerVonMisesTwo(method) => cramer_von_mises_two(x, slices[1], method, out),
            Self::AndersonDarling(kind) => {
                anderson_darling(slices, kind, out);
                0
            }
            Self::EppsSingleton(ref t) => epps_singleton(x, slices[1], t, out),
            Self::CombinePvalues(method) => {
                combine(slices, method, out);
                0
            }
            Self::FalseDiscovery { dependent } => {
                false_discovery(x, dependent, out);
                0
            }
            Self::Quantile(alternative) => {
                quantile_test(x, slices[1], slices[2], alternative, out);
                0
            }
            Self::QuantileInterval {
                alternative,
                confidence,
            } => {
                quantile_interval(x, slices[1], alternative, confidence, out);
                0
            }
        }
    }

    fn propagates(&self) -> bool {
        !matches!(
            self,
            Self::EppsSingleton(_) | Self::Quantile(_) | Self::QuantileInterval { .. }
        )
    }
}

/// The distribution that [`anderson_darling_fitted`] fits to the sample.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fitted {
    Normal,
    Exponential,
    Logistic,
    GumbelRight,
    GumbelLeft,
}

/// What [`anderson_darling_fitted`] gives.
#[derive(Debug)]
pub struct AndersonDarling {
    pub statistic: f64,
    /// The location and the scale of the fitted distribution.
    pub loc: f64,
    pub scale: f64,
    /// The values of the statistic that are exceeded at the `levels`, in percent.
    pub critical: Vec<f64>,
    pub levels: Vec<f64>,
}

/// The maximum likelihood location and scale of the logistic distribution, by Newton's method.
fn logistic_fit(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let equations = |a: f64, b: f64| {
        let mut f = [-n / 2.0, n];
        let mut jacobian = [0.0; 4];
        for &v in x {
            let t = (v - a) / b;
            let upper = special::expit(-t);
            let both = upper * (1.0 - upper);
            let half = (t / 2.0).tanh();
            let slope = half + 2.0 * t * both;
            f[0] += upper;
            f[1] -= t * half;
            // by a and by b
            jacobian[0] += both / b;
            jacobian[1] += both * t / b;
            jacobian[2] += slope / b;
            jacobian[3] += slope * t / b;
        }
        (f, jacobian)
    };
    let size = |f: [f64; 2]| f[0].abs().max(f[1].abs());
    let (mut a, mut b) = (
        mean(x),
        variance(x, 1.0).sqrt() * 3.0_f64.sqrt() / std::f64::consts::PI,
    );
    let (mut f, mut j) = equations(a, b);
    for _ in 0..200 {
        let det = j[0] * j[3] - j[1] * j[2];
        let (da, db) = (
            (j[3] * f[0] - j[1] * f[1]) / det,
            (j[0] * f[1] - j[2] * f[0]) / det,
        );
        let mut step = 1.0;
        let moved = loop {
            let (na, nb) = (a - step * da, b - step * db);
            if nb > 0.0 {
                let next = equations(na, nb);
                if size(next.0) < size(f) {
                    (a, b, f, j) = (na, nb, next.0, next.1);
                    break true;
                }
            }
            step /= 2.0;
            if step < 1e-10 {
                break false;
            }
        };
        if !moved {
            break;
        }
    }
    (a, b)
}

/// The maximum likelihood location and scale of the Gumbel distribution of maxima.
fn gumbel_fit(x: &[f64]) -> (f64, f64) {
    let smallest = x.iter().copied().fold(f64::INFINITY, f64::min);
    let n = x.len() as f64;
    let average = sum_by(x.len(), &|i| x[i] - smallest) / n;
    // The scale s is the root of s = mean - sum(y e^{-y/s}) / sum(e^{-y/s}).
    let gap = |s: f64| {
        let weights = sum_by(x.len(), &|i| (-(x[i] - smallest) / s).exp());
        let moment = sum_by(x.len(), &|i| {
            (x[i] - smallest) * (-(x[i] - smallest) / s).exp()
        });
        s - average + moment / weights
    };
    let (mut low, mut high) = (0.0, average.max(f64::MIN_POSITIVE));
    for _ in 0..2000 {
        if gap(high) >= 0.0 {
            break;
        }
        high *= 2.0;
    }
    for _ in 0..200 {
        let middle = (low + high) / 2.0;
        if gap(middle) < 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    let s = (low + high) / 2.0;
    let loc = smallest - s * (sum_by(x.len(), &|i| (-(x[i] - smallest) / s).exp()) / n).ln();
    (loc, s)
}

/// `scipy.stats.anderson`: the Anderson-Darling statistic of a sample against a distribution
/// with its location and scale fitted to it, with the critical values of Stephens.
pub fn anderson_darling_fitted(x: &[f64], distribution: Fitted) -> AndersonDarling {
    let y = order::sorted(x);
    let n = y.len();
    let size = n as f64;
    let (table, levels, loc, scale, factor): (&[f64], &[f64], f64, f64, f64) = match distribution {
        Fitted::Normal => (
            &[0.561, 0.631, 0.752, 0.873, 1.035],
            &[15.0, 10.0, 5.0, 2.5, 1.0],
            mean(x),
            variance(x, 1.0).sqrt(),
            1.0 + 0.75 / size + 2.25 / size / size,
        ),
        Fitted::Exponential => (
            &[0.916, 1.062, 1.321, 1.591, 1.959],
            &[15.0, 10.0, 5.0, 2.5, 1.0],
            0.0,
            mean(x),
            1.0 + 0.6 / size,
        ),
        Fitted::Logistic => {
            let (a, b) = logistic_fit(x);
            (
                &[0.426, 0.563, 0.660, 0.769, 0.906, 1.010],
                &[25.0, 10.0, 5.0, 2.5, 1.0, 0.5],
                a,
                b,
                1.0 + 0.25 / size,
            )
        }
        Fitted::GumbelRight | Fitted::GumbelLeft => {
            let (a, b) = if distribution == Fitted::GumbelRight {
                gumbel_fit(x)
            } else {
                let negated: Vec<f64> = x.iter().map(|v| -v).collect();
                let (a, b) = gumbel_fit(&negated);
                (-a, b)
            };
            (
                &[0.474, 0.637, 0.757, 0.877, 1.038],
                &[25.0, 10.0, 5.0, 2.5, 1.0],
                a,
                b,
                1.0 + 0.2 / size.sqrt(),
            )
        }
    };
    // The logarithms of the cdf and of the sf.
    let tails = |v: f64| -> (f64, f64) {
        let w = (v - loc) / scale;
        match distribution {
            Fitted::Normal => (special::log_ndtr(w), special::log_ndtr(-w)),
            Fitted::Exponential if w < 0.0 => (f64::NEG_INFINITY, 0.0),
            Fitted::Exponential => ((-(-w).exp_m1()).ln(), -w),
            Fitted::Logistic => (special::log_expit(w), special::log_expit(-w)),
            Fitted::GumbelRight => (-(-w).exp(), (-(-(-w).exp()).exp_m1()).ln()),
            Fitted::GumbelLeft => ((-(-w.exp()).exp_m1()).ln(), -w.exp()),
        }
    };
    let logs: Vec<(f64, f64)> = y.iter().map(|&v| tails(v)).collect();
    let statistic = -size
        - sum_by(n, &|i| {
            (2.0 * (i + 1) as f64 - 1.0) / size * (logs[i].0 + logs[n - 1 - i].1)
        });
    let critical = table
        .iter()
        .map(|c| (c / factor * 1000.0).round_ties_even() / 1000.0)
        .collect();
    AndersonDarling {
        statistic,
        loc,
        scale,
        critical,
        levels: levels.to_vec(),
    }
}
