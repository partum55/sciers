//! The statistics that [`reduce`](super::reduce) computes: those of `scipy.stats`.

use std::borrow::Cow;
use std::f64::consts::PI;
use std::ops::Add;

use faer::c64;

use super::order;
use super::reduce::{INSIDE, OUTSIDE, PRECISION, SMALL, Statistic, TOO_BIG};
use crate::special;

/// The pairwise sum of `n` terms, as NumPy adds. On a thread of the pool the others help, which
/// changes nothing in the sum.
pub(crate) fn sum_by<T: Copy + Send + Add<Output = T> + Default>(
    n: usize,
    f: &(impl Fn(usize) -> T + Sync),
) -> T {
    /// From this many terms on they are shared.
    const SHARED: usize = 1 << 14;
    fn part<T: Copy + Send + Add<Output = T> + Default>(
        a: usize,
        n: usize,
        f: &(impl Fn(usize) -> T + Sync),
    ) -> T {
        if n < 8 {
            return (a..a + n).fold(T::default(), |s, i| s + f(i));
        }
        if n <= 128 {
            let mut r: [T; 8] = std::array::from_fn(|k| f(a + k));
            for i in (8..n - n % 8).step_by(8) {
                for (k, r) in r.iter_mut().enumerate() {
                    *r = *r + f(a + i + k);
                }
            }
            let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            return (a + n - n % 8..a + n).fold(s, |s, i| s + f(i));
        }
        let half = n / 2 - (n / 2) % 8;
        if n >= SHARED && rayon::current_thread_index().is_some() {
            let (x, y) = rayon::join(|| part(a, half, f), || part(a + half, n - half, f));
            return x + y;
        }
        part(a, half, f) + part(a + half, n - half, f)
    }
    part(0, n, f)
}

pub(crate) fn sum(x: &[f64]) -> f64 {
    sum_by(x.len(), &|i| x[i])
}

pub(crate) fn mean(x: &[f64]) -> f64 {
    sum(x) / x.len() as f64
}

/// The mean of `f` of the values, weighted if there are weights.
fn mean_of(x: &[f64], weights: Option<&[f64]>, f: impl Fn(f64) -> f64 + Sync) -> f64 {
    match weights {
        None => sum_by(x.len(), &|i| f(x[i])) / x.len() as f64,
        Some(w) => sum_by(x.len(), &|i| f(x[i]) * w[i]) / sum(w),
    }
}

/// `d^order`, a whole order by the squarings and products of `scipy.stats`, to the same rounding.
fn power(d: f64, order: f64) -> f64 {
    let k = order as u32;
    if f64::from(k) != order || k == 0 {
        return d.powf(order);
    }
    (0..k.ilog2()).rev().fold(d, |s, bit| {
        s * s * if (k >> bit) & 1 == 1 { d } else { 1.0 }
    })
}

/// The mean of `(x - center)^order`.
fn central(x: &[f64], center: f64, order: f64) -> f64 {
    let n = x.len() as f64;
    if order == 2.0 {
        sum_by(x.len(), &|i| (x[i] - center) * (x[i] - center)) / n
    } else {
        sum_by(x.len(), &|i| power(x[i] - center, order)) / n
    }
}

/// [`PRECISION`] if the values differ from `center` by little more than rounding, at a precision
/// of `eps`.
pub(crate) fn precision(x: &[f64], center: f64, eps: f64) -> u8 {
    let far = x.iter().fold(0.0_f64, |m, &v| m.max((v - center).abs()));
    if x.len() > 1 && far / center.abs() < 10.0 * eps {
        PRECISION
    } else {
        0
    }
}

/// The variance with `ddof` degrees of freedom less; NaN if none are left.
pub(crate) fn variance(x: &[f64], ddof: f64) -> f64 {
    let n = x.len() as f64;
    if n - ddof > 0.0 {
        central(x, mean(x), 2.0) * (n / (n - ddof))
    } else {
        f64::NAN
    }
}

/// The logarithm of the sum of the exponentials of `n` numbers.
pub(crate) fn logsum(n: usize, f: impl Fn(usize) -> f64 + Sync) -> f64 {
    let top = (0..n).fold(f64::NEG_INFINITY, |m, i| {
        let v = f(i);
        if v > m || v.is_nan() { v } else { m }
    });
    if !top.is_finite() {
        return top;
    }
    top + sum_by(n, &|i| (f(i) - top).exp()).ln()
}

/// The logarithm of the variance of the exponentials of `f`.
fn log_var(n: usize, f: impl Fn(usize) -> f64 + Sync) -> f64 {
    let size = (n as f64).ln();
    let log_mean = logsum(n, &f) - size;
    let spread = |i| {
        let v: f64 = f(i);
        v.max(log_mean) + (-(-(v - log_mean).abs()).exp_m1()).ln()
    };
    logsum(n, |i| 2.0 * spread(i)) - size
}

/// What [`Trimmed`](Summary::Trimmed) takes of the values within the limits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Within {
    Mean,
    Variance,
    Deviation,
    StandardError,
    Min,
    Max,
}

/// What [`Circular`](Summary::Circular) takes of angles.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Circle {
    Mean,
    Variance,
    Deviation,
}

/// The statistics of `scipy.stats`. Samples that a variant calls weights are optional.
#[derive(Clone, PartialEq, Debug)]
pub enum Summary {
    /// The geometric mean, of a sample and weights.
    GeometricMean,
    /// The harmonic mean, of a sample and weights.
    HarmonicMean,
    /// The power mean of this exponent, of a sample and weights.
    PowerMean(f64),
    /// The moments of these orders about `center`, about the mean if it is NaN. `eps` is the
    /// precision of the data.
    Moment {
        orders: Vec<f64>,
        center: f64,
        eps: f64,
    },
    Skew {
        bias: bool,
        eps: f64,
    },
    /// The kurtosis, `fisher` for that in excess of the normal distribution.
    Kurtosis {
        fisher: bool,
        bias: bool,
        eps: f64,
    },
    /// The variance with `ddof` degrees of freedom less, NaN if none are left.
    Variance {
        ddof: f64,
        eps: f64,
    },
    /// The standard error of the mean.
    StandardError {
        ddof: f64,
    },
    /// The standard deviation over the mean.
    Variation {
        ddof: f64,
    },
    /// The most frequent value, the smallest of them, and how often it occurs.
    Mode,
    /// A statistic of the values between `low` and `high`; a limit that is NaN is none.
    Trimmed {
        what: Within,
        low: f64,
        high: f64,
        include: (bool, bool),
        ddof: f64,
    },
    /// The mean without this proportion of the values at both ends.
    TrimMean(f64),
    Median,
    /// The median distance to the median.
    MedianDeviation,
    /// The difference of two quantiles.
    Range {
        low: f64,
        high: f64,
        method: order::Method,
    },
    /// The k-statistic of order 1 to 4.
    KStat(u8),
    /// The variance of the k-statistic of order 1 or 2.
    KStatVariance(u8),
    /// The L-moments of these orders, from 1; of sorted values if `sorted`.
    LMoment {
        orders: Vec<usize>,
        standardize: bool,
        sorted: bool,
    },
    /// The expectile of this level, of a sample and weights.
    Expectile(f64),
    /// A statistic of angles that repeat from `low` to `high`; `normalize` leaves the deviation
    /// in radians.
    Circular {
        what: Circle,
        low: f64,
        high: f64,
        normalize: bool,
    },
    /// The entropy of probabilities `p`, or their divergence from `q`, to the base `base`,
    /// natural if it is NaN.
    Entropy {
        base: f64,
    },
    /// The entropy of a continuous distribution, estimated from a sample; see
    /// [`window`](order::window).
    DifferentialEntropy {
        window: Option<usize>,
        method: order::Spacing,
        base: f64,
    },
    /// The ranks of the values, from 1.
    Rank(order::Ties),
    /// The values of the first sample in standard deviations from the mean of the second. With
    /// `constant`, NaN where the second is constant up to rounding.
    ZMap {
        ddof: f64,
        constant: bool,
        eps: f64,
    },
    /// The correction of rank sums for ties.
    TieCorrection,
    /// The log-likelihood of the Box-Cox transformation with this parameter.
    BoxCoxLogLikelihood(f64),
    /// The log-likelihood of the Yeo-Johnson transformation with this parameter. `eps` and
    /// `tiny` are those of the precision of the data.
    YeoJohnsonLogLikelihood {
        lmbda: f64,
        eps: f64,
        tiny: f64,
    },
    /// Quantiles of a sample, weights if `weighted`, and probabilities. NaNs in the sample are
    /// left out if `omit`.
    Quantile {
        method: order::Method,
        omit: bool,
        weighted: bool,
    },
    /// The inverse of [`Quantile`](Summary::Quantile): of a sample and values.
    EstimatedCdf {
        method: order::Method,
        omit: bool,
    },
}

impl Statistic for Summary {
    fn outputs(&self, lengths: &[usize]) -> usize {
        match self {
            Summary::Moment { orders, .. } => orders.len(),
            Summary::LMoment { orders, .. } => orders.len(),
            Summary::Mode => 2,
            Summary::Rank(_) | Summary::ZMap { .. } => lengths[0],
            Summary::Quantile { .. } | Summary::EstimatedCdf { .. } => lengths[lengths.len() - 1],
            _ => 1,
        }
    }

    fn paired(&self) -> usize {
        match self {
            Summary::GeometricMean
            | Summary::HarmonicMean
            | Summary::PowerMean(_)
            | Summary::Expectile(_)
            | Summary::Entropy { .. } => 2,
            Summary::Quantile { weighted: true, .. } => 2,
            _ => 0,
        }
    }

    fn too_small(&self, x: &[&[f64]]) -> bool {
        match self {
            Summary::Entropy { .. }
            | Summary::Rank(_)
            | Summary::ZMap { .. }
            | Summary::TieCorrection
            | Summary::Quantile { .. }
            | Summary::EstimatedCdf { .. } => false,
            Summary::StandardError { .. } => x[0].len() <= 1,
            Summary::DifferentialEntropy { window, .. } => {
                order::window(*window, x[0].len()).is_none()
            }
            _ => x.iter().any(|x| x.is_empty()),
        }
    }

    fn propagates(&self) -> bool {
        !matches!(
            self,
            Summary::Mode
                | Summary::ZMap { .. }
                | Summary::TieCorrection
                | Summary::Quantile { .. }
                | Summary::EstimatedCdf { .. }
        )
    }

    fn in_place(&self) -> bool {
        matches!(self, Summary::Rank(_) | Summary::ZMap { .. })
    }

    fn compute(&self, slices: &[&[f64]], out: &mut [f64]) -> u8 {
        let x = slices[0];
        let second = slices.get(1).copied();
        let n = x.len() as f64;
        let mut flags = 0;
        match *self {
            Summary::GeometricMean => out[0] = mean_of(x, second, f64::ln).exp(),
            Summary::HarmonicMean => {
                let v = |v: f64| if v < 0.0 { f64::NAN } else { 1.0 / v };
                out[0] = 1.0 / mean_of(x, second, v);
            }
            Summary::PowerMean(p) => {
                let v = |v: f64| if v < 0.0 { f64::NAN } else { v };
                out[0] = if p.abs() <= 2e-6 {
                    // The first terms of the series about the geometric mean.
                    let a = mean_of(x, second, |x| v(x).ln());
                    let b = mean_of(x, second, |x| v(x).ln().powi(2));
                    a.exp() * (1.0 + 0.5 * p * (b - a * a))
                } else {
                    mean_of(x, second, |x| v(x).powf(p)).powf(1.0 / p)
                };
            }
            Summary::Moment {
                ref orders,
                center,
                eps,
            } => {
                let at = if center.is_nan() { mean(x) } else { center };
                flags |= precision(x, at, eps);
                for (out, &order) in out.iter_mut().zip(orders) {
                    *out = if order == 0.0 {
                        1.0
                    } else if order == 1.0 && center.is_nan() {
                        0.0
                    } else {
                        central(x, at, order)
                    };
                }
            }
            Summary::Skew { bias, eps } => {
                let at = mean(x);
                flags |= precision(x, at, eps);
                let (m2, m3) = (central(x, at, 2.0), central(x, at, 3.0));
                let zero = m2 <= (eps * at).powi(2);
                out[0] = if zero {
                    f64::NAN
                } else if !bias && n > 2.0 {
                    ((n - 1.0) * n).sqrt() / (n - 2.0) * m3 / m2.powf(1.5)
                } else {
                    m3 / m2.powf(1.5)
                };
            }
            Summary::Kurtosis { fisher, bias, eps } => {
                let at = mean(x);
                flags |= precision(x, at, eps);
                let (m2, m4) = (central(x, at, 2.0), central(x, at, 4.0));
                let zero = m2 <= (eps * at).powi(2);
                let mut v = if zero { f64::NAN } else { m4 / (m2 * m2) };
                if !bias && !zero && n > 3.0 {
                    v = 1.0 / (n - 2.0) / (n - 3.0)
                        * ((n * n - 1.0) * m4 / (m2 * m2) - 3.0 * (n - 1.0) * (n - 1.0))
                        + 3.0;
                }
                out[0] = if fisher { v - 3.0 } else { v };
            }
            Summary::Variance { ddof, eps } => {
                flags |= precision(x, mean(x), eps);
                out[0] = variance(x, ddof);
            }
            Summary::StandardError { ddof } => {
                let squares = central(x, mean(x), 2.0) * n;
                out[0] = (squares / (n - ddof).max(0.0)).sqrt() / n.sqrt();
            }
            Summary::Variation { ddof } => {
                let at = mean(x);
                let std = central(x, at, 2.0).sqrt();
                out[0] = if ddof != n {
                    std * (n / (n - ddof)).sqrt() / at
                } else if std > 0.0 {
                    f64::INFINITY.copysign(at)
                } else {
                    f64::NAN
                };
            }
            Summary::Mode => {
                let (value, count) = order::mode(x);
                out.copy_from_slice(&[value, count as f64]);
            }
            Summary::Trimmed {
                what,
                low,
                high,
                include,
                ddof,
            } => {
                let inside = |v: f64| {
                    let below = if include.0 { v < low } else { v <= low };
                    let above = if include.1 { v > high } else { v >= high };
                    !(below || above)
                };
                let kept: Cow<[f64]> = match low.is_nan() && high.is_nan() {
                    true => x.into(),
                    false => x.iter().copied().filter(|&v| inside(v)).collect(),
                };
                flags |= if kept.is_empty() { OUTSIDE } else { INSIDE };
                let m = kept.len() as f64;
                out[0] = match what {
                    _ if kept.is_empty() => f64::NAN,
                    Within::Mean => mean(&kept),
                    Within::Variance => variance(&kept, ddof),
                    Within::Deviation => variance(&kept, ddof).sqrt(),
                    Within::StandardError => variance(&kept, ddof).sqrt() / m.sqrt(),
                    Within::Min => kept.iter().copied().fold(f64::INFINITY, f64::min),
                    Within::Max => kept.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                };
            }
            Summary::TrimMean(proportion) => {
                let cut = (proportion * n).max(0.0) as usize;
                if cut > x.len() - cut.min(x.len()) {
                    out[0] = f64::NAN;
                    flags |= TOO_BIG;
                } else {
                    out[0] = order::trimmed_mean(x, cut);
                }
            }
            Summary::Median => out[0] = order::median(&mut x.to_vec()),
            Summary::MedianDeviation => {
                let mut v = x.to_vec();
                let at = order::median(&mut v);
                v.iter_mut().for_each(|v| *v = (*v - at).abs());
                // `inf - inf` is NaN, which has no place in the order.
                out[0] = match v.iter().any(|v| v.is_nan()) {
                    true => f64::NAN,
                    false => order::median(&mut v),
                };
            }
            Summary::Range { low, high, method } => out[0] = order::range(x, low, high, method),
            Summary::KStat(k) => out[0] = kstat(x, k),
            Summary::KStatVariance(k) => {
                let k2 = kstat(x, 2);
                out[0] = if k == 1 {
                    k2 / n
                } else {
                    (2.0 * n * k2 * k2 + (n - 1.0) * kstat(x, 4)) / (n * (n + 1.0))
                };
            }
            Summary::LMoment {
                ref orders,
                standardize,
                sorted,
            } => {
                let y = match sorted {
                    true => x.to_vec(),
                    false => order::sorted(x),
                };
                lmoments(&y, orders, standardize, out);
            }
            Summary::Expectile(alpha) => out[0] = expectile(x, second, alpha),
            Summary::Circular {
                what,
                low,
                high,
                normalize,
            } => {
                let period = high - low;
                let scale = 2.0 * PI / period;
                let c64 { re: c, im: s } = sum_by(x.len(), &|i| {
                    let (s, c) = (x[i] * scale).sin_cos();
                    c64::new(c, s)
                });
                let r = ((s / n).powi(2) + (c / n).powi(2)).sqrt();
                // Equal angles have a resultant of length 1, which rounding may miss.
                let equal = (x.first())
                    .is_some_and(|&a| (a * scale).is_finite() && x.iter().all(|&v| v == a));
                let r = if r > 1.0 || equal { 1.0 } else { r };
                out[0] = match what {
                    Circle::Mean => {
                        let at = s.atan2(c) * (period / (2.0 * PI)) - low;
                        // The remainder with the sign of the period, as Python takes it.
                        let mut m = at % period;
                        if m != 0.0 && (m < 0.0) != (period < 0.0) {
                            m += period;
                        }
                        m + low
                    }
                    Circle::Variance => 1.0 - r,
                    Circle::Deviation => {
                        let v = (-2.0 * r.ln()).sqrt() + 0.0;
                        if normalize {
                            v
                        } else {
                            v * (period / (2.0 * PI))
                        }
                    }
                };
            }
            Summary::Entropy { base } => {
                let p = sum(x);
                out[0] = match second {
                    None => sum_by(x.len(), &|i| special::entr(x[i] / p)),
                    Some(y) => {
                        let q = sum(y);
                        sum_by(x.len(), &|i| special::rel_entr(x[i] / p, y[i] / q))
                    }
                };
                if !base.is_nan() {
                    out[0] /= base.ln();
                }
            }
            Summary::DifferentialEntropy {
                window,
                method,
                base,
            } => {
                let m = order::window(window, x.len()).expect("checked by too_small");
                out[0] = order::differential_entropy(&order::sorted(x), m, method);
                if !base.is_nan() {
                    out[0] /= base.ln();
                }
            }
            Summary::Rank(ties) => order::ranks(x, ties, out),
            Summary::ZMap {
                ddof,
                constant,
                eps,
            } => {
                let y = second.unwrap_or(x);
                let at = mean(y);
                flags |= precision(y, at, eps);
                if y.is_empty() && !constant {
                    flags |= SMALL;
                }
                let std = variance(y, ddof).sqrt();
                let same = constant && std <= (eps * at).abs();
                for (out, &v) in out.iter_mut().zip(x) {
                    *out = if same { f64::NAN } else { (v - at) / std };
                }
            }
            Summary::TieCorrection => out[0] = order::tie_correction(x),
            Summary::BoxCoxLogLikelihood(lmbda) => {
                let logs: Vec<f64> = x.iter().map(|v| v.ln()).collect();
                let var = if lmbda == 0.0 {
                    variance(&logs, 0.0).ln()
                } else {
                    log_var(x.len(), |i| lmbda * logs[i]) - 2.0 * lmbda.abs().ln()
                };
                out[0] = (lmbda - 1.0) * sum(&logs) - n / 2.0 * var;
            }
            Summary::YeoJohnsonLogLikelihood { lmbda, eps, tiny } => {
                // The variance of the transformed values, whose shifts do not matter.
                let one_side = |sign: f64, power: f64| {
                    if power.abs() < eps {
                        let logs: Vec<f64> = x.iter().map(|&v| (sign * v).ln_1p()).collect();
                        variance(&logs, 0.0).ln()
                    } else {
                        log_var(x.len(), |i| power * (sign * x[i]).ln_1p()) - 2.0 * power.abs().ln()
                    }
                };
                let var = if x.iter().all(|&v| v >= 0.0) {
                    one_side(1.0, lmbda)
                } else if x.iter().all(|&v| v < 0.0) {
                    one_side(-1.0, 2.0 - lmbda)
                } else {
                    let y: Vec<f64> = x
                        .iter()
                        .map(|&v| super::yeojohnson_of(v, lmbda, eps))
                        .collect();
                    let var = variance(&y, 0.0);
                    if var >= tiny {
                        var.ln()
                    } else {
                        f64::NEG_INFINITY
                    }
                };
                let logs = sum_by(x.len(), &|i| x[i].abs().ln_1p().copysign(x[i]));
                out[0] = -n / 2.0 * var + (lmbda - 1.0) * logs;
            }
            Summary::Quantile {
                method,
                omit,
                weighted,
            } => {
                let w = weighted.then(|| slices[1]);
                order::quantiles(x, w, slices[slices.len() - 1], method, omit, out);
            }
            Summary::EstimatedCdf { method, omit } => {
                order::estimated_cdf(x, slices[1], method, omit, out);
            }
        }
        flags
    }
}

fn kstat(x: &[f64], order: u8) -> f64 {
    let n = x.len() as f64;
    let s: [f64; 4] = std::array::from_fn(|k| match k {
        _ if k >= usize::from(order) => 0.0,
        0 => sum(x),
        1 => sum_by(x.len(), &|i| x[i] * x[i]),
        2 => sum_by(x.len(), &|i| x[i] * (x[i] * x[i])),
        _ => sum_by(x.len(), &|i| (x[i] * x[i]) * (x[i] * x[i])),
    });
    let [s1, s2, s3, s4] = s;
    match order {
        1 => s1 / n,
        2 => (n * s2 - s1 * s1) / (n * (n - 1.0)),
        3 => (2.0 * s1.powi(3) - 3.0 * n * s1 * s2 + n * n * s3) / (n * (n - 1.0) * (n - 2.0)),
        _ => {
            (-6.0 * s1.powi(4) + 12.0 * n * s1 * s1 * s2
                - 3.0 * n * (n - 1.0) * s2 * s2
                - 4.0 * n * (n + 1.0) * s1 * s3
                + n * n * (n + 1.0) * s4)
                / (n * (n - 1.0) * (n - 2.0) * (n - 3.0))
        }
    }
}

/// The L-moments of sorted values: the orders beyond their number are NaN.
fn lmoments(x: &[f64], orders: &[usize], standardize: bool, out: &mut [f64]) {
    let n = x.len();
    let top = orders.iter().copied().max().unwrap_or(0).min(n);
    // Unbiased estimates of the probability-weighted moments.
    let weighted: Vec<f64> = (0..top)
        .map(|r| {
            let r = r as f64;
            sum_by(n, &|j| special::binom(j as f64, r) * x[j])
                / special::binom(n as f64 - 1.0, r)
                / n as f64
        })
        .collect();
    let moment = |r: usize| {
        sum_by(r + 1, &|k| {
            let sign = if (r - k) % 2 == 0 { 1.0 } else { -1.0 };
            sign * special::binom(r as f64, k as f64)
                * special::binom((r + k) as f64, k as f64)
                * weighted[k]
        })
    };
    for (out, &order) in out.iter_mut().zip(orders) {
        *out = if order == 0 || order > n {
            f64::NAN
        } else if standardize && order > 2 {
            moment(order - 1) / moment(1)
        } else {
            moment(order - 1)
        };
    }
}

/// The `t` at which the weighted mean of `|1{x <= t} - alpha| (t - x)` is zero. The function is
/// linear between the values, so there is no need to search.
fn expectile(x: &[f64], weights: Option<&[f64]>, alpha: f64) -> f64 {
    if x.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let weight = |i: usize| weights.map_or(1.0, |w| w[i]);
    // Newton's method: the mean with weights by the side on which each value is of the last one. The
    // function is of straight pieces and bends one way, so that it ends on the piece of the root.
    let mut t = mean(x);
    for _ in 0..30 {
        let c64 { re, im } = sum_by(x.len(), &|i| {
            let w = weight(i) * if x[i] > t { alpha } else { 1.0 - alpha };
            c64::new(w, w * x[i])
        });
        let last = t;
        t = im / re;
        if t == last {
            return t;
        }
    }
    // Where it does not end soon, as next to the levels 0 and 1, by the values in order.
    let mut at: Vec<usize> = (0..x.len()).collect();
    at.sort_by(|&i, &j| x[i].total_cmp(&x[j]));
    // The sums of weights and of weighted values from each position on.
    let mut above = vec![(0.0, 0.0); x.len() + 1];
    for k in (0..x.len()).rev() {
        let (w, i) = (weight(at[k]), at[k]);
        above[k] = (above[k + 1].0 + w, above[k + 1].1 + w * x[i]);
    }
    let (mut w, mut s) = (0.0, 0.0);
    for (k, &i) in at.iter().enumerate() {
        let t = x[i];
        let value = (1.0 - alpha) * (t * w - s) + alpha * (t * above[k].0 - above[k].1);
        if value >= 0.0 {
            // The root is between this value and the one before it.
            return match k {
                0 => t,
                _ => {
                    let top = (1.0 - alpha) * s + alpha * above[k].1;
                    top / ((1.0 - alpha) * w + alpha * above[k].0)
                }
            };
        }
        w += weight(i);
        s += weight(i) * t;
    }
    at.last().map_or(f64::NAN, |&i| x[i])
}
