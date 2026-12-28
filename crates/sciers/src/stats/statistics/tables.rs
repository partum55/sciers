//! Tests of counts: contingency tables, exact tests, binomial and Poisson proportions.

use numers::{Array, Error, Result};

use super::dist::{Alternative, Hypergeometric, binomial_pmf, poisson_pmf};
use super::summary::{logsum, sum_by};
use crate::field::{lend, store};
use crate::special;

/// What [`chi2_contingency`] gives.
#[derive(Debug)]
pub struct Contingency {
    pub statistic: f64,
    pub pvalue: f64,
    pub dof: usize,
    /// The frequencies expected if the dimensions are independent.
    pub expected: Array,
}

/// The expected frequencies of a table of any number of dimensions under independence.
pub fn expected_frequencies(observed: &Array) -> Result<Array> {
    let shape = observed.shape().to_vec();
    let data = lend::<f64>(observed, &shape)?;
    let total: f64 = data.iter().sum();
    if data.is_empty() {
        return store::<f64>(Vec::new(), &shape);
    }
    let mut expected = vec![total; data.len()];
    let mut inner = 1;
    for axis in (0..shape.len()).rev() {
        let len = shape[axis];
        let mut margin = vec![0.0; len];
        for block in data.chunks(inner * len) {
            for (sum, run) in margin.iter_mut().zip(block.chunks(inner)) {
                run.iter().for_each(|v| *sum += v);
            }
        }
        margin.iter_mut().for_each(|sum| *sum /= total);
        for block in expected.chunks_mut(inner * len) {
            for (share, run) in margin.iter().zip(block.chunks_mut(inner)) {
                run.iter_mut().for_each(|e| *e *= share);
            }
        }
        inner *= len;
    }
    store::<f64>(expected, &shape)
}

/// `scipy.stats.chi2_contingency`: the power divergence `lambda` of a table from independence,
/// with Yates' correction for one degree of freedom if `correction`.
pub fn chi2_contingency(observed: &Array, correction: bool, lambda: f64) -> Result<Contingency> {
    let shape = observed.shape().to_vec();
    let mut data = lend::<f64>(observed, &shape)?;
    if data.iter().any(|&v| v < 0.0) {
        return Err(Error::Value(
            "All values in `observed` must be nonnegative.".into(),
        ));
    }
    if data.is_empty() {
        return Err(Error::Value("No data; `observed` has size 0.".into()));
    }
    let expected = expected_frequencies(observed)?;
    let values = lend::<f64>(&expected, &shape)?;
    if let Some(at) = values.iter().position(|&e| e == 0.0) {
        let mut index = vec![0; shape.len()];
        let mut left = at;
        for (i, &len) in index.iter_mut().zip(&shape).rev() {
            (*i, left) = (left % len, left / len);
        }
        let index: Vec<String> = index.iter().map(ToString::to_string).collect();
        return Err(Error::Value(format!(
            "The internally computed table of expected frequencies has a zero element at ({}).",
            index.join(", ")
        )));
    }
    let dof = data.len() + shape.len() - shape.iter().sum::<usize>() - 1;
    let (statistic, pvalue) = if dof == 0 {
        (0.0, 1.0)
    } else {
        if dof == 1 && correction {
            for (o, &e) in data.to_mut().iter_mut().zip(&*values) {
                let diff = e - *o;
                if diff != 0.0 {
                    *o += diff.abs().min(0.5) * diff.signum();
                }
            }
        }
        let term = |i: usize| {
            let (o, e) = (data[i], values[i]);
            if lambda == 1.0 {
                (o - e) * (o - e) / e
            } else if lambda == 0.0 {
                2.0 * special::xlogy(o, o / e)
            } else if lambda == -1.0 {
                2.0 * special::xlogy(e, e / o)
            } else {
                o * ((o / e).powf(lambda) - 1.0) / (0.5 * lambda * (lambda + 1.0))
            }
        };
        let statistic = sum_by(data.len(), &term);
        (statistic, special::chdtrc(dof as f64, statistic))
    };
    Ok(Contingency {
        statistic,
        pvalue,
        dof,
        expected,
    })
}

/// Fisher's exact test of a 2 by 2 table: the sample odds ratio and the p-value.
pub fn fisher_exact(table: [[u64; 2]; 2], alternative: Alternative) -> (f64, f64) {
    let [[a, b], [c, d]] = table.map(|row| row.map(|v| v as f64));
    if a + b == 0.0 || c + d == 0.0 || a + c == 0.0 || b + d == 0.0 {
        return (f64::NAN, 1.0);
    }
    let odds = if b > 0.0 && c > 0.0 {
        a * d / (b * c)
    } else {
        f64::INFINITY
    };
    // The first cell: of the first row's items, those among the draws of the first column.
    let h = Hypergeometric {
        marked: a + b,
        others: c + d,
        draws: a + c,
    };
    let p = match alternative {
        Alternative::Less => h.cdf(a),
        Alternative::Greater => h.sf(a - 1.0),
        Alternative::TwoSided => two_sided_hypergeometric(h, a),
    };
    (odds, p.min(1.0))
}

/// The probability of the values that are no more likely than `a`.
fn two_sided_hypergeometric(h: Hypergeometric, a: f64) -> f64 {
    let gamma = 1.0 + 1e-14;
    let (low, high) = h.support();
    let mode = h.mode().clamp(low, high);
    let (at, top) = (h.pmf(a), h.pmf(mode));
    if (at - top).abs() / at.max(top) <= 1e-14 {
        return 1.0;
    }
    // On the other side of the mode, the first value from there on that is as unlikely.
    let search = |from: f64, to: f64, rising: bool| {
        let (mut low, mut high) = (from, to);
        while low < high {
            let middle = ((low + high) / 2.0).floor();
            if (h.pmf(middle) <= at * gamma) == rising {
                low = middle + 1.0;
            } else {
                high = middle;
            }
        }
        low
    };
    if a < mode {
        if h.pmf(high) > at * gamma {
            return h.cdf(a);
        }
        let guess = search(mode, high, false);
        h.cdf(a) + h.sf(guess - 1.0)
    } else {
        if h.pmf(low) > at * gamma {
            return h.sf(a - 1.0);
        }
        let guess = search(low, mode, true);
        h.sf(a - 1.0) + h.cdf(guess - 1.0)
    }
}

/// The statistic of an unconditional exact test of two proportions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unconditional {
    /// Barnard's test, with Wald's statistic of a pooled or an unpooled variance.
    Barnard { pooled: bool },
    /// Boschloo's test, with the p-value of Fisher's test as statistic.
    Boschloo,
}

/// The most cells of the tables that have the same column sums.
const CELLS: f64 = 2.5e7;

/// Barnard's or Boschloo's test of a 2 by 2 table whose column sums are given by the design: the
/// statistic and the p-value, the largest over the probability that both columns share. It is
/// found on a grid of at least `points` probabilities and refined by golden section.
pub fn unconditional_exact(
    table: [[u64; 2]; 2],
    test: Unconditional,
    alternative: Alternative,
    points: usize,
) -> Result<(f64, f64)> {
    let first = (table[0][0] + table[1][0]) as usize;
    let second = (table[0][1] + table[1][1]) as usize;
    if first == 0 || second == 0 {
        let statistic = f64::NAN;
        return Ok((
            statistic,
            if test == Unconditional::Boschloo {
                f64::NAN
            } else {
                1.0
            },
        ));
    }
    if (first + 1) as f64 * (second + 1) as f64 > CELLS {
        return Err(Error::Memory(
            "the table is too large for an exact test".into(),
        ));
    }
    let (n1, n2) = (first as f64, second as f64);
    let observed = (table[0][0] as usize, table[0][1] as usize);
    if let (Unconditional::Boschloo, Alternative::TwoSided) = (test, alternative) {
        let less = unconditional_exact(table, test, Alternative::Less, points)?;
        let greater = unconditional_exact(table, test, Alternative::Greater, points)?;
        let best = if less.1 < greater.1 { less } else { greater };
        return Ok((best.0, (2.0 * best.1).min(1.0)));
    }
    let statistic = |x1: usize, x2: usize| -> f64 {
        match test {
            Unconditional::Barnard { pooled } => {
                let (p1, p2) = (x1 as f64 / n1, x2 as f64 / n2);
                if p1 == p2 {
                    return 0.0;
                }
                let variance = if pooled {
                    let p = (x1 + x2) as f64 / (n1 + n2);
                    p * (1.0 - p) * (1.0 / n1 + 1.0 / n2)
                } else {
                    p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2
                };
                (p1 - p2) / variance.sqrt()
            }
            Unconditional::Boschloo => {
                let h = Hypergeometric {
                    marked: n1,
                    others: n2,
                    draws: (x1 + x2) as f64,
                };
                if alternative == Alternative::Greater {
                    // The same of the second column.
                    Hypergeometric {
                        marked: n2,
                        others: n1,
                        ..h
                    }
                    .cdf(x2 as f64)
                } else {
                    h.cdf(x1 as f64)
                }
            }
        }
    };
    let at = statistic(observed.0, observed.1);
    let extreme = |v: f64| match (test, alternative) {
        (Unconditional::Boschloo, _) => v <= at * (1.0 + 1e-13),
        (_, Alternative::TwoSided) => v.abs() >= at.abs(),
        (_, Alternative::Less) => v <= at,
        (_, Alternative::Greater) => v >= at,
    };
    // For every total of successes, the logarithm of the number of extreme tables.
    let log_choose = |n: usize| -> Vec<f64> {
        let whole = special::gammaln(n as f64 + 1.0);
        (0..=n)
            .map(|k| {
                whole - special::gammaln(k as f64 + 1.0) - special::gammaln((n - k) as f64 + 1.0)
            })
            .collect()
    };
    let (c1, c2) = (log_choose(first), log_choose(second));
    let total = first + second;
    let coefficients: Vec<(f64, f64)> = (0..=total)
        .filter_map(|s| {
            let terms: Vec<f64> = (s.saturating_sub(second)..=s.min(first))
                .filter(|&x1| extreme(statistic(x1, s - x1)))
                .map(|x1| c1[x1] + c2[s - x1])
                .collect();
            (!terms.is_empty()).then(|| (s as f64, logsum(terms.len(), |i| terms[i])))
        })
        .collect();
    if coefficients.is_empty() {
        return Ok((at, 0.0));
    }
    // The logarithm of the probability of an extreme table, p = sin^2 of the angle: in the
    // angle, the peaks have about the same width everywhere.
    let log_probability = |angle: f64| {
        let p = angle.sin().powi(2);
        logsum(coefficients.len(), |i| {
            let (s, c) = coefficients[i];
            c + special::xlogy(s, p) + special::xlog1py(total as f64 - s, -p)
        })
    };
    let points = points.max(64 * (total as f64).sqrt() as usize).min(100_000);
    let step = std::f64::consts::FRAC_PI_2 / points as f64;
    let values: Vec<f64> = (0..=points)
        .map(|i| log_probability(i as f64 * step))
        .collect();
    let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut best = top;
    for i in 0..=points {
        let peak =
            (i == 0 || values[i] >= values[i - 1]) && (i == points || values[i] > values[i + 1]);
        if peak && values[i] > top - 1.0 {
            let mut low = (i as f64 - 1.0).max(0.0) * step;
            let mut high = (i as f64 + 1.0).min(points as f64) * step;
            let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
            for _ in 0..40 {
                let a = high - ratio * (high - low);
                let b = low + ratio * (high - low);
                let (fa, fb) = (log_probability(a), log_probability(b));
                best = best.max(fa).max(fb);
                if fa < fb {
                    low = a;
                } else {
                    high = b;
                }
            }
        }
    }
    Ok((at, best.exp().min(1.0)))
}

/// The p-value of `k` successes in `n` trials of probability `p`; NaN if they are none.
pub fn binomial_test(k: f64, n: f64, p: f64, alternative: Alternative) -> f64 {
    let valid = k >= 0.0 && k <= n && k.floor() == k && n >= 1.0 && n.floor() == n;
    if !valid || !(0.0..=1.0).contains(&p) || n == f64::INFINITY {
        return f64::NAN;
    }
    let cdf = |k: f64| if k < 0.0 { 0.0 } else { special::bdtr(k, n, p) };
    let sf = |k: f64| {
        if k < 0.0 {
            1.0
        } else {
            special::bdtrc(k, n, p)
        }
    };
    match alternative {
        Alternative::Less => cdf(k),
        Alternative::Greater => sf(k - 1.0),
        Alternative::TwoSided => {
            let at = binomial_pmf(k, n, p) * (1.0 + 1e-7);
            if k == p * n {
                return 1.0;
            }
            // The first value on the other side of the mean that is as unlikely.
            let below = k < p * n;
            let (mut low, mut high) = if below {
                ((p * n).ceil(), n + 1.0)
            } else {
                (0.0, (p * n).floor() + 1.0)
            };
            while low < high {
                let middle = ((low + high) / 2.0).floor();
                if (binomial_pmf(middle, n, p) <= at) == below {
                    high = middle;
                } else {
                    low = middle + 1.0;
                }
            }
            let other = if below { sf(low - 1.0) } else { cdf(low - 1.0) };
            let own = if below { cdf(k) } else { sf(k - 1.0) };
            (own + other).min(1.0)
        }
    }
}

/// A confidence interval of the probability of success after `k` of `n`: that of Clopper and
/// Pearson, or Wilson's, with the correction for continuity or without.
pub fn proportion_interval(
    k: f64,
    n: f64,
    confidence: f64,
    alternative: Alternative,
    wilson: Option<bool>,
) -> (f64, f64) {
    let two = alternative == Alternative::TwoSided;
    let (low, high) = if let Some(correction) = wilson {
        let p = k / n;
        let z = special::ndtri(if two {
            0.5 + 0.5 * confidence
        } else {
            confidence
        });
        let denominator = 2.0 * (n + z * z);
        let center = (2.0 * n * p + z * z) / denominator;
        let q = 1.0 - p;
        let (below, above) = if correction {
            (
                (1.0 + z * (z * z - 2.0 - 1.0 / n + 4.0 * p * (n * q + 1.0)).sqrt()) / denominator,
                (1.0 + z * (z * z + 2.0 - 1.0 / n + 4.0 * p * (n * q - 1.0)).sqrt()) / denominator,
            )
        } else {
            let delta = z / denominator * (4.0 * n * p * q + z * z).sqrt();
            (delta, delta)
        };
        (center - below, center + above)
    } else {
        let alpha = if two {
            (1.0 - confidence) / 2.0
        } else {
            1.0 - confidence
        };
        (
            special::betaincinv(k, n - k + 1.0, alpha),
            special::betainccinv(k + 1.0, n - k, alpha),
        )
    };
    (
        if k == 0.0 || alternative == Alternative::Less {
            0.0
        } else {
            low
        },
        if k == n || alternative == Alternative::Greater {
            1.0
        } else {
            high
        },
    )
}

/// The E-test of Krishnamoorthy and Thomson that two Poisson rates differ by `diff`: the
/// statistic and the p-value. `None` if the rates are too large to sum over.
pub fn poisson_means_test(
    (k1, n1): (f64, f64),
    (k2, n2): (f64, f64),
    diff: f64,
    alternative: Alternative,
) -> Option<(f64, f64)> {
    let pooled = (k1 + k2) / (n1 + n2) - diff * n1 / (n1 + n2);
    if pooled <= 0.0 {
        return Some((0.0, 1.0));
    }
    let statistic = (k1 / n1 - k2 / n2 - diff) / (k1 / (n1 * n1) + k2 / (n2 * n2)).sqrt();
    // The probabilities of the counts that have all but 1e-10 below and 1e-16 above.
    let counts = |mean: f64| -> Option<(f64, Vec<f64>)> {
        let reach = 12.0 * mean.sqrt() + 40.0;
        if !(mean <= 1e10 && reach < 2e6) {
            return None;
        }
        let from = (mean - reach).max(0.0).floor();
        let pmf: Vec<f64> = (0..(2.0 * reach) as usize)
            .map(|i| poisson_pmf(from + i as f64, mean))
            .collect();
        Some((from, pmf))
    };
    let (from1, p1) = counts(n1 * (pooled + diff))?;
    let (from2, p2) = counts(n2 * pooled)?;
    if p1.len() as f64 * p2.len() as f64 > 2e9 {
        return None;
    }
    let mut p = 0.0;
    for (j, &b) in p2.iter().enumerate() {
        let rate2 = (from2 + j as f64) / n2;
        for (i, &a) in p1.iter().enumerate() {
            let rate1 = (from1 + i as f64) / n1;
            let t = (rate1 - rate2 - diff) / (rate1 / n1 + rate2 / n2).sqrt();
            let extreme = match alternative {
                Alternative::TwoSided => t.abs() >= statistic.abs(),
                Alternative::Less => t <= statistic,
                Alternative::Greater => t >= statistic,
            };
            if extreme {
                p += a * b;
            }
        }
    }
    Some((statistic, p.min(1.0)))
}
