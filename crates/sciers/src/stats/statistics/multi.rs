//! The distributions of the largest of several comparisons that share an estimate of the
//! variance: the studentized range of Tukey and the many-to-one `t` of Dunnett. Both are double
//! integrals, over the normal values and over the estimate, done by Gauss-Legendre quadrature.

use std::f64::consts::PI;

use super::dist::{Alternative, stirling_error};
use super::summary::{mean, sum_by, variance};
use crate::integrate::gauss_legendre;
use crate::optimize::{RootOptions, brentq};
use crate::par;
use crate::special;

/// Points and weights on `[0, 1]`.
pub(crate) struct Rule(Vec<(f64, f64)>);

impl Rule {
    pub(crate) fn new() -> Self {
        let (x, w) = gauss_legendre(12).unwrap_or_default();
        Self(
            x.iter()
                .zip(w)
                .map(|(x, w)| ((x + 1.0) / 2.0, w / 2.0))
                .collect(),
        )
    }

    fn panel(&self, from: f64, width: f64, f: &impl Fn(f64) -> f64) -> f64 {
        width
            * self
                .0
                .iter()
                .map(|&(x, w)| w * f(from + x * width))
                .sum::<f64>()
    }

    fn integral(&self, from: f64, to: f64, width: f64, f: &impl Fn(f64) -> f64) -> f64 {
        let panels = ((to - from) / width).ceil().clamp(1.0, 4000.0) as usize;
        let h = (to - from) / panels as f64;
        (0..panels)
            .map(|i| self.panel(from + i as f64 * h, h, f))
            .sum()
    }

    /// `E g(q s)`, where `s` is the root of a chi square with `df` degrees of freedom over `df`,
    /// and `g(w)` falls about as `exp(-decay w^2)` for a large `w`.
    fn scaled(&self, q: f64, df: f64, decay: f64, g: impl Fn(f64) -> f64) -> f64 {
        if df > 1e10 {
            return g(q);
        }
        // In t = ln s, the density is exp(constant + df (t - (e^{2t} - 1) / 2)).
        let constant = 0.5 * (df / PI).ln() - stirling_error(df / 2.0);
        let h = |t: f64| {
            let e = (2.0 * t).exp_m1();
            let density = (constant + df * (t - e / 2.0)).exp();
            if density == 0.0 {
                0.0
            } else {
                density * g(q * t.exp())
            }
        };
        let c = if q > 0.0 { decay * q * q } else { 0.0 };
        let peak = if c.is_finite() {
            0.5 * (df / (df + 2.0 * c)).ln()
        } else {
            (0.5 * df / decay).ln() / 2.0 - q.ln()
        };
        let width = (2.0 / (2.0 * df).sqrt()).min(0.8);
        let mut total = 0.0;
        for direction in [1.0, -1.0] {
            let mut before = f64::INFINITY;
            for i in 0..1000 {
                let from = if direction > 0.0 {
                    peak + i as f64 * width
                } else {
                    peak - (i + 1) as f64 * width
                };
                let part = self.panel(from, width, &h);
                total += part;
                if i >= 2 && part <= before && part <= total * 1e-15 {
                    break;
                }
                before = part;
            }
        }
        total
    }

    /// The probability that the range of `k` standard normal values is more than `w`.
    fn range_sf(&self, w: f64, k: f64) -> f64 {
        if w.is_nan() {
            return f64::NAN;
        }
        if w <= 0.0 {
            return 1.0;
        }
        if w > 77.0 {
            return 0.0;
        }
        // Over the largest value z.
        let f = |z: f64| {
            let below = special::ndtr(z);
            let ratio = special::ndtr(z - w) / below;
            let some = if ratio >= 1.0 {
                1.0
            } else {
                -((k - 1.0) * (-ratio).ln_1p()).exp_m1()
            };
            (-0.5 * z * z).exp() * below.powf(k - 1.0) * some
        };
        let end = (w + 9.0).min(40.0);
        (k / (2.0 * PI).sqrt() * self.integral(-9.0, end, 1.2, &f)).min(1.0)
    }

    /// `sf` of the studentized range of `k` means with `df` degrees of freedom for the variance.
    pub(crate) fn studentized_range_sf(&self, q: f64, k: f64, df: f64) -> f64 {
        if q.is_nan() || df.is_nan() || df <= 0.0 || k < 2.0 {
            return f64::NAN;
        }
        if q <= 0.0 {
            return 1.0;
        }
        if q == f64::INFINITY {
            return 0.0;
        }
        self.scaled(q, df, 0.25, |w| self.range_sf(w, k)).min(1.0)
    }

    /// The probability that one of `lambda_i z + sqrt(1 - lambda_i^2) e_i` is beyond `w`, the
    /// `z` and `e_i` being standard normal: in either direction, or above.
    fn any_beyond(&self, w: f64, lambda: &[f64], two_sided: bool) -> f64 {
        if w > 39.0 {
            return 0.0;
        }
        if two_sided && w <= 0.0 {
            return 1.0;
        }
        if w < -39.0 {
            return 1.0;
        }
        let spread: Vec<f64> = lambda
            .iter()
            .map(|l| ((1.0 - l) * (1.0 + l)).sqrt())
            .collect();
        let f = |z: f64| {
            let mut none = 0.0;
            for (&l, &d) in lambda.iter().zip(&spread) {
                let mut p = special::ndtr((l * z - w) / d);
                if two_sided {
                    p += special::ndtr((-l * z - w) / d);
                }
                none += (-p.min(1.0)).ln_1p();
            }
            (-0.5 * z * z).exp() * -none.exp_m1()
        };
        let narrow = spread.iter().fold(1.0_f64, |a, &b| a.min(b));
        let width = (3.0 * narrow).clamp(0.01, 1.2);
        let end = (w.abs() + 9.0).min(40.0);
        let start = if two_sided { 0.0 } else { -end };
        let factor = if two_sided { 2.0 } else { 1.0 };
        (factor / (2.0 * PI).sqrt() * self.integral(start, end, width, &f)).min(1.0)
    }

    /// The probability that one of Dunnett's statistics is at least as far as `t`: `lambda_i`
    /// is `sqrt(n_i / (n_i + n_0))` for `n_i` values and `n_0` in the control, and `df` those of the
    /// pooled variance.
    pub(crate) fn dunnett_sf(
        &self,
        t: f64,
        lambda: &[f64],
        df: f64,
        alternative: Alternative,
    ) -> f64 {
        if t.is_nan() || df.is_nan() || df <= 0.0 {
            return f64::NAN;
        }
        let two_sided = alternative == Alternative::TwoSided;
        let t = match alternative {
            Alternative::TwoSided => t.abs(),
            Alternative::Greater => t,
            Alternative::Less => -t,
        };
        if two_sided && t <= 0.0 {
            return 1.0;
        }
        if t.is_infinite() {
            return f64::from(u8::from(t < 0.0));
        }
        self.scaled(t, df, 0.5, |w| self.any_beyond(w, lambda, two_sided))
            .min(1.0)
    }
}

/// Tukey's comparison of every pair of `k` groups: `k` by `k` matrices, row by row.
pub struct Tukey {
    /// The mean of the group of the row minus that of the column.
    pub difference: Vec<f64>,
    /// Its standard error, such that the studentized range is the difference over it.
    pub error: Vec<f64>,
    /// The degrees of freedom of the pair.
    pub df: Vec<f64>,
    pub pvalue: Vec<f64>,
}

/// `scipy.stats.tukey_hsd` of groups with two values at least; with `equal_var` the variance is
/// pooled, otherwise the pairs are those of Games and Howell.
pub fn tukey_hsd(groups: &[&[f64]], equal_var: bool) -> Tukey {
    let k = groups.len();
    let means: Vec<f64> = groups.iter().map(|g| mean(g)).collect();
    let variances: Vec<f64> = groups.iter().map(|g| variance(g, 1.0)).collect();
    let sizes: Vec<f64> = groups.iter().map(|g| g.len() as f64).collect();
    let free = sizes.iter().sum::<f64>() - k as f64;
    let pooled = sum_by(k, &|i| variances[i] * (sizes[i] - 1.0)) / free;
    let mut difference = vec![0.0; k * k];
    let mut error = vec![0.0; k * k];
    let mut df = vec![0.0; k * k];
    let mut pairs = Vec::new();
    for i in 0..k {
        for j in 0..k {
            let at = i * k + j;
            difference[at] = means[i] - means[j];
            if equal_var {
                error[at] = (pooled / 2.0 * (1.0 / sizes[i] + 1.0 / sizes[j])).sqrt();
                df[at] = free;
            } else {
                let (a, b) = (variances[i] / sizes[i], variances[j] / sizes[j]);
                error[at] = ((a + b) / 2.0).sqrt();
                df[at] = (a + b) * (a + b) / (a * a / (sizes[i] - 1.0) + b * b / (sizes[j] - 1.0));
            }
            if j >= i {
                pairs.push(at);
            }
        }
    }
    let rule = Rule::new();
    let mut found = vec![0.0; pairs.len()];
    let slots: Vec<&mut f64> = found.iter_mut().collect();
    par::for_each(slots, pairs.len().saturating_mul(1 << 20), |n, slot| {
        let at = pairs[n];
        let q = difference[at].abs() / error[at];
        *slot = rule.studentized_range_sf(q, k as f64, df[at]);
    });
    let mut pvalue = vec![0.0; k * k];
    for (&at, p) in pairs.iter().zip(found) {
        pvalue[at] = p;
        pvalue[(at % k) * k + at / k] = p;
    }
    Tukey {
        difference,
        error,
        df,
        pvalue,
    }
}

/// Where the decreasing `sf`, positive at 0, is `alpha`.
fn quantile_of(sf: impl Fn(f64) -> f64, alpha: f64) -> f64 {
    if !(alpha > 0.0 && alpha < 1.0) {
        return if alpha == 0.0 {
            f64::INFINITY
        } else if alpha == 1.0 {
            0.0
        } else {
            f64::NAN
        };
    }
    let mut high = 4.0;
    while sf(high) > alpha && high < 1e300 {
        high *= 2.0;
    }
    let mut low = 0.0;
    while sf(low) < alpha && low > -1e300 {
        low = low * 2.0 - 4.0;
    }
    let options = RootOptions {
        xtol: 1e-12,
        rtol: 1e-13,
        maxiter: 200,
    };
    let root = brentq(&mut |q| Ok(sf(q) - alpha), low, high, options);
    root.map_or(f64::NAN, |r| r.root)
}

/// The studentized range of `k` means and `df` degrees of freedom that is exceeded with the
/// probability `alpha`.
pub fn studentized_range_isf(alpha: f64, k: usize, df: f64) -> f64 {
    let rule = Rule::new();
    quantile_of(|q| rule.studentized_range_sf(q, k as f64, df), alpha)
}

/// Dunnett's comparisons of groups with a control.
pub struct Dunnett {
    /// The `t` of every group.
    pub statistic: Vec<f64>,
    pub pvalue: Vec<f64>,
    /// The difference of the mean of every group from that of the control.
    pub difference: Vec<f64>,
    /// The standard error of every difference.
    pub error: Vec<f64>,
    /// `sqrt(n_i / (n_i + n_0))`, which gives the correlations of the `t`.
    pub lambda: Vec<f64>,
    pub df: f64,
    /// The pooled standard deviation.
    pub std: f64,
}

/// `scipy.stats.dunnett`: every group against `control`, with the variance pooled.
pub fn dunnett(groups: &[&[f64]], control: &[f64], alternative: Alternative) -> Dunnett {
    let all: Vec<&[f64]> = groups.iter().copied().chain([control]).collect();
    let total: usize = all.iter().map(|g| g.len()).sum();
    let df = total as f64 - all.len() as f64;
    let squares: f64 = all
        .iter()
        .map(|g| {
            let m = mean(g);
            sum_by(g.len(), &|i| (g[i] - m) * (g[i] - m))
        })
        .sum();
    let std = (squares / df).sqrt();
    let n0 = control.len() as f64;
    let base = mean(control);
    let difference: Vec<f64> = groups.iter().map(|g| mean(g) - base).collect();
    let error: Vec<f64> = groups
        .iter()
        .map(|g| std * (1.0 / g.len() as f64 + 1.0 / n0).sqrt())
        .collect();
    let lambda: Vec<f64> = groups
        .iter()
        .map(|g| (g.len() as f64 / (g.len() as f64 + n0)).sqrt())
        .collect();
    let statistic: Vec<f64> = difference.iter().zip(&error).map(|(d, e)| d / e).collect();
    let rule = Rule::new();
    let mut pvalue = vec![0.0; groups.len()];
    let slots: Vec<&mut f64> = pvalue.iter_mut().collect();
    par::for_each(slots, groups.len().saturating_mul(1 << 20), |i, slot| {
        *slot = rule.dunnett_sf(statistic[i], &lambda, df, alternative);
    });
    Dunnett {
        statistic,
        pvalue,
        difference,
        error,
        lambda,
        df,
        std,
    }
}

/// The distance from 0 that one of Dunnett's statistics exceeds with the probability `alpha`.
pub fn dunnett_isf(alpha: f64, lambda: &[f64], df: f64, alternative: Alternative) -> f64 {
    let rule = Rule::new();
    // By the symmetry of the statistics, "less" has the quantile of "greater".
    let side = match alternative {
        Alternative::Less => Alternative::Greater,
        other => other,
    };
    quantile_of(|t| rule.dunnett_sf(t, lambda, df, side), alpha)
}
