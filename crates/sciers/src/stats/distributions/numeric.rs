//! Continuous distributions that need series, integrals or special functions of their own,
//! `argus` to `vonmises`.
//!
//! The definitions, and where noted the formulas, follow `_continuous_distns.py` and
//! `_stats.pyx` of SciPy (see THIRD_PARTY.md).

// `!(x > 0.0)` is how a NaN is turned down here.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::f64::consts::{FRAC_2_PI, LN_2, PI, SQRT_2};
use std::sync::LazyLock;

use super::Continuous;
use super::continuous::{LN_SQRT_2PI, from_raw, norm_log_density};
use super::continuous_kernel::Kernel;
use super::kstwo::{kolmogn, kolmogn_density, kolmogni};
use crate::integrate::{QuadOptions, gauss_legendre, quad};
use crate::special::{
    betainc, betaincc, betainccinv, betaincinv, betaln, chi_square, chndtrix, cosm1, f_pair,
    gammainc, gammainccinv, gammaincinv, gammaln, hyp2f1, i0e, i1e, ive, k1e, kolmogi,
    kolmogorov_density, kolmogorov_pair, kve, ncfdtri, nctdtrit, ndtr, ndtri, owens_t, smirnov,
    smirnovi, t_side,
};

/// The integral of `f` from `a` to `b`, either of which may be infinite.
fn integral(f: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    let options = QuadOptions {
        epsabs: 0.0,
        epsrel: 1e-13,
        limit: 100,
        ..QuadOptions::default()
    };
    quad(&mut |x| Ok(f(x)), a, b, &options).map_or(f64::NAN, |q| q.value)
}

/// Gauss's rule of 20 points, which the integrals of fixed panels use.
pub(super) static RULE: LazyLock<(Vec<f64>, Vec<f64>)> =
    LazyLock::new(|| gauss_legendre(20).expect("20 is positive"));

/// The sum of `f` over the points of Gauss on the panel from `a` to `b`.
fn panel(f: &impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    let (middle, half) = (0.5 * (a + b), 0.5 * (b - a));
    let sum: f64 = RULE
        .0
        .iter()
        .zip(&RULE.1)
        .map(|(z, w)| w * f(middle + half * z))
        .sum();
    sum * half
}

/// `ln` of the integral of `exp(log)`, a function with one maximum at `peak`, no further out
/// than `low` and `high`. `width` is a first guess of how fast it falls.
fn log_integral(log: impl Fn(f64) -> f64, peak: f64, width: f64, low: f64, high: f64) -> f64 {
    let top = log(peak);
    if !top.is_finite() {
        return top;
    }
    // How far from the peak the function has fallen by a factor of exp(-40).
    let reach = |direction: f64, limit: f64| {
        let mut step = width;
        for _ in 0..200 {
            let x = peak + direction * step;
            if (x - limit) * direction >= 0.0 {
                return limit;
            }
            if !(log(x) > top - 40.0) {
                break;
            }
            step *= 2.0;
        }
        peak + direction * step
    };
    let (a, b) = (reach(-1.0, low), reach(1.0, high));
    let value = |x: f64| (log(x) - top).exp();
    let mut sum = 0.0;
    for (from, to) in [(a, peak), (peak, b)] {
        let step = (to - from) / 8.0;
        for i in 0..8 {
            let start = from + step * f64::from(i);
            sum += panel(&value, start, start + step);
        }
    }
    top + sum.ln()
}

/// `ln` of the sum over whole `k >= 0` of positive terms with one maximum near `peak`, from the
/// logarithm of a term and the quotient of the next term by it.
fn log_series(peak: f64, log_term: impl Fn(f64) -> f64, ratio: impl Fn(f64) -> f64) -> f64 {
    if !(peak < 1e12) {
        return f64::NAN;
    }
    let peak = peak.max(0.0).floor();
    let top = log_term(peak);
    if !top.is_finite() {
        return top;
    }
    let mut sum = 1.0;
    let (mut term, mut k) = (1.0, peak);
    for _ in 0..1_000_000 {
        term *= ratio(k);
        k += 1.0;
        sum += term;
        if !(term > 1e-17 * sum) {
            break;
        }
    }
    let (mut term, mut k) = (1.0, peak);
    for _ in 0..1_000_000 {
        if k == 0.0 {
            break;
        }
        k -= 1.0;
        term /= ratio(k);
        sum += term;
        if !(term > 1e-17 * sum) {
            break;
        }
    }
    top + sum.ln()
}

distribution!(
    /// The noncentral chi-square distribution of `df > 0` degrees of freedom and noncentrality
    /// `nc >= 0`.
    NoncentralChi2 { df, nc }
);

impl NoncentralChi2 {
    fn central(&self) -> super::Chi2 {
        super::Chi2 { df: self.df }
    }
}

impl Kernel for NoncentralChi2 {
    fn valid(&self) -> bool {
        self.df > 0.0 && self.df.is_finite() && self.nc >= 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let (df, nc) = (self.df, self.nc);
        if nc == 0.0 {
            return self.central().logpdf(x);
        }
        if x == f64::INFINITY || nc == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if df < 2.0 {
                f64::INFINITY
            } else if df == 2.0 {
                -nc / 2.0 - LN_2
            } else {
                f64::NEG_INFINITY
            };
        }
        let z = (nc * x).sqrt();
        let bessel = ive(df / 2.0 - 1.0, z);
        if bessel.is_finite() && bessel > 1e-280 {
            return -LN_2 - (x.sqrt() - nc.sqrt()).powi(2) / 2.0
                + (df / 4.0 - 0.5) * (x / nc).ln()
                + bessel.ln();
        }
        // The mixture of chi-square densities with Poisson weights.
        let (mu, y, a) = (nc / 2.0, x / 2.0, df / 2.0);
        let peak = 0.5 * ((a * a + 4.0 * mu * y).sqrt() - a);
        log_series(
            peak,
            |k| {
                k * mu.ln() - mu - gammaln(k + 1.0) + (a + k - 1.0) * y.ln()
                    - y
                    - gammaln(a + k)
                    - LN_2
            },
            |k| mu * y / ((k + 1.0) * (a + k)),
        )
    }
    fn below(&self, x: f64) -> f64 {
        if x == f64::INFINITY {
            1.0
        } else if self.nc == f64::INFINITY {
            0.0
        } else {
            chi_square(x, self.df, self.nc).0
        }
    }
    fn above(&self, x: f64) -> f64 {
        if x == f64::INFINITY {
            0.0
        } else if self.nc == f64::INFINITY {
            1.0
        } else {
            chi_square(x, self.df, self.nc).1
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        chndtrix(q, self.df, self.nc)
    }
    fn summary(&self) -> [f64; 4] {
        let (df, nc) = (self.df, self.nc);
        let two = df + 2.0 * nc;
        [
            df + nc,
            2.0 * two,
            8.0_f64.sqrt() * (df + 3.0 * nc) / two.powf(1.5),
            12.0 * (df + 4.0 * nc) / (two * two),
        ]
    }
}

distribution!(
    /// The noncentral F distribution of `dfn > 0` and `dfd > 0` degrees of freedom and
    /// noncentrality `nc >= 0`.
    NoncentralF { dfn, dfd, nc }
);

impl Kernel for NoncentralF {
    fn valid(&self) -> bool {
        self.dfn > 0.0 && self.dfd > 0.0 && self.nc >= 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let (dfn, dfd, nc) = (self.dfn, self.dfd, self.nc);
        if nc == 0.0 {
            return super::F { dfn, dfd }.logpdf(x);
        }
        if x == f64::INFINITY || nc == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if dfn < 2.0 {
                f64::INFINITY
            } else if dfn == 2.0 {
                -nc / 2.0
            } else {
                f64::NEG_INFINITY
            };
        }
        // The mixture of the densities of the beta variable `u = dfn x / (dfd + dfn x)`.
        let (mu, a, b) = (nc / 2.0, dfn / 2.0, dfd / 2.0);
        let ratio = dfn / dfd * x;
        let (log_u, log_v) = (-(1.0 / ratio).ln_1p(), -ratio.ln_1p());
        let c = mu * log_u.exp();
        let peak = 0.5
            * ((c - a - 1.0)
                + ((c - a - 1.0).powi(2) + 4.0 * (c * (a + b) - a))
                    .max(0.0)
                    .sqrt());
        log_series(
            peak,
            |k| {
                k * mu.ln() - mu - gammaln(k + 1.0) + (a + k) * log_u + b * log_v
                    - x.ln()
                    - betaln(a + k, b)
            },
            |k| c * (a + b + k) / ((k + 1.0) * (a + k)),
        )
    }
    fn below(&self, x: f64) -> f64 {
        if x == f64::INFINITY {
            1.0
        } else {
            f_pair(self.dfn, self.dfd, self.nc, x).0
        }
    }
    fn above(&self, x: f64) -> f64 {
        if x == f64::INFINITY {
            0.0
        } else {
            f_pair(self.dfn, self.dfd, self.nc, x).1
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        ncfdtri(self.dfn, self.dfd, self.nc, q)
    }
    fn summary(&self) -> [f64; 4] {
        let (n, d, nc) = (self.dfn, self.dfd, self.nc);
        // The cumulants of the noncentral chi-square variable, then its raw moments.
        let k = [1.0, 2.0, 8.0, 48.0]
            .iter()
            .zip([1.0, 2.0, 3.0, 4.0])
            .map(|(c, order)| c * (n + order * nc))
            .collect::<Vec<_>>();
        let chi = [
            k[0],
            k[1] + k[0] * k[0],
            k[2] + 3.0 * k[1] * k[0] + k[0].powi(3),
            k[3] + 4.0 * k[2] * k[0] + 3.0 * k[1] * k[1] + 6.0 * k[1] * k[0] * k[0] + k[0].powi(4),
        ];
        // Times those of the reciprocal of the central one, and of `dfd / dfn`.
        let mut raw = [0.0; 4];
        let mut factor = 1.0;
        for (i, raw) in raw.iter_mut().enumerate() {
            let order = i as f64 + 1.0;
            factor *= d / n / (d - 2.0 * order);
            *raw = if d > 2.0 * order {
                chi[i] * factor
            } else {
                f64::INFINITY
            };
        }
        let [mean, var, skew, kurtosis] = from_raw(raw);
        [
            if d > 2.0 { mean } else { f64::INFINITY },
            if d > 4.0 { var } else { f64::INFINITY },
            if d > 6.0 { skew } else { f64::NAN },
            if d > 8.0 { kurtosis } else { f64::NAN },
        ]
    }
}

distribution!(
    /// The noncentral t distribution of `df > 0` degrees of freedom and noncentrality `nc`.
    NoncentralT { df, nc }
);

impl Kernel for NoncentralT {
    fn valid(&self) -> bool {
        self.df > 0.0 && !self.nc.is_nan()
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let (df, nc) = (self.df, self.nc);
        if x.is_infinite() || nc.is_infinite() {
            return f64::NEG_INFINITY;
        }
        if df > 1e8 {
            return norm_log_density(x - nc);
        }
        // The integral over `s`, the root of a chi-square variable over `df`, of the normal
        // density at `x s - nc` times `s`, in `u = ln s`.
        let a = df / 2.0;
        let curve = x * x + df;
        if curve == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        let mode = (x * nc + (x * x * nc * nc + 4.0 * curve * (df + 1.0)).sqrt()) / (2.0 * curve);
        // `ln(a^a exp(-a) / gamma(a))`, without the difference of the large terms.
        let constant = if a < 1e4 {
            a * a.ln() - a - gammaln(a)
        } else {
            0.5 * (a / (2.0 * PI)).ln() - 1.0 / (12.0 * a)
        };
        let log = |u: f64| {
            let s = u.exp();
            // `df (ln s - (s^2 - 1) / 2)`, which is small near `s = 1`.
            u + df * (u - 0.5 * (2.0 * u).exp_m1()) - 0.5 * (x * s - nc).powi(2)
        };
        let width = 1.0 / (mode * mode * curve + df + 1.0).sqrt();
        LN_2 + constant - LN_SQRT_2PI
            + log_integral(log, mode.ln(), width, f64::NEG_INFINITY, f64::INFINITY)
    }
    fn below(&self, x: f64) -> f64 {
        if self.nc.is_infinite() {
            return if self.nc < 0.0 { 1.0 } else { 0.0 };
        }
        t_side(self.df, self.nc, x, false)
    }
    fn above(&self, x: f64) -> f64 {
        if self.nc.is_infinite() {
            return if self.nc < 0.0 { 0.0 } else { 1.0 };
        }
        t_side(self.df, self.nc, x, true)
    }
    fn quantile(&self, q: f64) -> f64 {
        nctdtrit(self.df, self.nc, q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -nctdtrit(self.df, -self.nc, q)
    }
    fn summary(&self) -> [f64; 4] {
        let (df, nc) = (self.df, self.nc);
        // `E[T^k] = E[(Z + nc)^k] E[(df / V)^(k / 2)]`.
        let normal = [
            nc,
            nc * nc + 1.0,
            nc.powi(3) + 3.0 * nc,
            nc.powi(4) + 6.0 * nc * nc + 3.0,
        ];
        let half = df / 2.0;
        let ratio = |k: f64| {
            if df > 1e8 {
                1.0 + k * (k + 2.0) / (4.0 * df)
            } else {
                (k / 2.0 * half.ln() + gammaln((df - k) / 2.0) - gammaln(half)).exp()
            }
        };
        let mut raw = [0.0; 4];
        for (i, raw) in raw.iter_mut().enumerate() {
            let order = i as f64 + 1.0;
            *raw = if df > order {
                normal[i] * ratio(order)
            } else {
                f64::NAN
            };
        }
        let [mean, var, skew, kurtosis] = from_raw(raw);
        [
            if df > 1.0 { mean } else { f64::NAN },
            if df > 2.0 { var } else { f64::NAN },
            if df > 3.0 { skew } else { f64::NAN },
            if df > 4.0 { kurtosis } else { f64::NAN },
        ]
    }
}

distribution!(
    /// The distance from the origin of a standard normal point of the plane moved by `b >= 0`.
    Rice { b }
);

/// The `b` from which [`Rice`] is normal about `b + 1 / (2 b)`, to `1 / b^2`.
const FAR: f64 = 1e6;

impl Kernel for Rice {
    fn valid(&self) -> bool {
        self.b >= 0.0 && self.b.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        if x == f64::INFINITY {
            return 0.0;
        }
        x * (-(x - self.b) * (x - self.b) / 2.0).exp() * i0e(x * self.b)
    }
    fn log_density(&self, x: f64) -> f64 {
        if x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        x.ln() - (x - self.b) * (x - self.b) / 2.0 + i0e(x * self.b).ln()
    }
    fn below(&self, x: f64) -> f64 {
        if x * x == f64::INFINITY {
            1.0
        } else if self.b > FAR {
            ndtr(x - self.b - 0.5 / self.b)
        } else {
            chi_square(x * x, 2.0, self.b * self.b).0
        }
    }
    fn above(&self, x: f64) -> f64 {
        if x * x == f64::INFINITY {
            0.0
        } else if self.b > FAR {
            ndtr(self.b + 0.5 / self.b - x)
        } else {
            chi_square(x * x, 2.0, self.b * self.b).1
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        if self.b > FAR {
            self.b + 0.5 / self.b + ndtri(q)
        } else {
            chndtrix(q, 2.0, self.b * self.b).sqrt()
        }
    }
}

distribution!(
    /// The skew-normal distribution of a finite skewness `a`: the density `2 phi(x) Phi(a x)`.
    SkewNorm { a }
);

impl SkewNorm {
    /// The integral of the density up to `x`, for `x` in the thin tail.
    fn tail(&self, x: f64) -> f64 {
        let slope = x.abs()
            * (1.0
                + if self.a * x < 0.0 {
                    self.a * self.a
                } else {
                    0.0
                });
        log_integral(
            |t| self.log_density(t),
            x,
            1.0 / (1.0 + slope),
            f64::NEG_INFINITY,
            x,
        )
        .exp()
    }
}

impl Kernel for SkewNorm {
    fn valid(&self) -> bool {
        self.a.is_finite()
    }
    fn density(&self, x: f64) -> f64 {
        if self.a == 0.0 {
            return (-x * x / 2.0).exp() / (2.0 * PI).sqrt();
        }
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if self.a == 0.0 {
            return norm_log_density(x);
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        LN_2 + norm_log_density(x) + crate::special::log_ndtr(self.a * x)
    }
    fn below(&self, x: f64) -> f64 {
        if x.is_infinite() {
            return if x > 0.0 { 1.0 } else { 0.0 };
        }
        let value = ndtr(x) - 2.0 * owens_t(x, self.a);
        // The difference cancels in the thin tail.
        if value < 1e-3 && self.a > 0.0 && x < 0.0 {
            self.tail(x)
        } else {
            value.clamp(0.0, 1.0)
        }
    }
    fn above(&self, x: f64) -> f64 {
        SkewNorm { a: -self.a }.below(-x)
    }
    fn summary(&self) -> [f64; 4] {
        let c = FRAC_2_PI.sqrt() * self.a / 1.0_f64.hypot(self.a);
        let rest = 1.0 - c * c;
        [
            c,
            rest,
            (4.0 - PI) / 2.0 * (c / rest.sqrt()).powi(3),
            2.0 * (PI - 3.0) * c.powi(4) / (rest * rest),
        ]
    }
}

distribution!(
    /// Pearson's distribution of type III, of mean 0, variance 1 and a finite skewness `skew`.
    Pearson3 { skew }
);

impl Pearson3 {
    /// The shape of the gamma variable and its value at `x`, unless the skewness is so small
    /// that the normal distribution stands in.
    fn gamma(&self, x: f64) -> Option<(super::Gamma, f64)> {
        if self.skew.abs() < 1.6e-5 {
            return None;
        }
        let beta = 2.0 / self.skew;
        Some((super::Gamma { a: beta * beta }, beta * (x + beta)))
    }

    fn inverse(&self, q: f64, upper: bool) -> f64 {
        if self.skew.abs() < 1.6e-5 {
            return if upper { -ndtri(q) } else { ndtri(q) };
        }
        let beta = 2.0 / self.skew;
        let value = if (beta < 0.0) == upper {
            gammaincinv(beta * beta, q)
        } else {
            gammainccinv(beta * beta, q)
        };
        value / beta - beta
    }
}

impl Kernel for Pearson3 {
    fn valid(&self) -> bool {
        self.skew.is_finite()
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        match self.gamma(x) {
            None => norm_log_density(x),
            Some((gamma, y)) => {
                if y < 0.0 || y.is_infinite() {
                    f64::NEG_INFINITY
                } else {
                    (2.0 / self.skew).abs().ln() + gamma.logpdf(y)
                }
            }
        }
    }
    fn below(&self, x: f64) -> f64 {
        match self.gamma(x) {
            None => ndtr(x),
            Some((gamma, y)) if self.skew > 0.0 => gamma.cdf(y),
            Some((gamma, y)) => gamma.sf(y),
        }
    }
    fn above(&self, x: f64) -> f64 {
        match self.gamma(x) {
            None => ndtr(-x),
            Some((gamma, y)) if self.skew > 0.0 => gamma.sf(y),
            Some((gamma, y)) => gamma.cdf(y),
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        self.inverse(q, false)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        self.inverse(q, true)
    }
    fn summary(&self) -> [f64; 4] {
        [0.0, 1.0, self.skew, 1.5 * self.skew * self.skew]
    }
}

distribution!(
    /// The Crystal Ball distribution: a normal core above `-beta`, a power law of order `m`
    /// below, for `beta > 0` and `m > 1`.
    CrystalBall { beta, m }
);

impl CrystalBall {
    /// The mass of the tail and the whole mass, both before normalising.
    fn masses(&self) -> (f64, f64) {
        let (beta, m) = (self.beta, self.m);
        let tail = m / beta / (m - 1.0) * (-beta * beta / 2.0).exp();
        (tail, tail + (2.0 * PI).sqrt() * ndtr(beta))
    }

    /// `ln` of the factor by which the power law at `x` falls from its value at `-beta`.
    fn log_fall(&self, x: f64) -> f64 {
        // `(m / beta - beta - x) / (m / beta)`.
        (-(x + self.beta) * self.beta / self.m).ln_1p()
    }
}

impl Kernel for CrystalBall {
    fn valid(&self) -> bool {
        self.m > 1.0 && self.beta > 0.0 && self.m.is_finite()
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let log = -self.masses().1.ln();
        if x > -self.beta {
            log - x * x / 2.0
        } else {
            log - self.beta * self.beta / 2.0 - self.m * self.log_fall(x)
        }
    }
    fn below(&self, x: f64) -> f64 {
        let (tail, whole) = self.masses();
        if x > -self.beta {
            (tail + (2.0 * PI).sqrt() * (ndtr(x) - ndtr(-self.beta))) / whole
        } else {
            tail * ((1.0 - self.m) * self.log_fall(x)).exp() / whole
        }
    }
    fn above(&self, x: f64) -> f64 {
        if x > -self.beta {
            (2.0 * PI).sqrt() * ndtr(-x) / self.masses().1
        } else {
            1.0 - self.below(x)
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        let (tail, whole) = self.masses();
        let mass = q * whole;
        if mass < tail {
            let fall = (mass / tail).ln() / (1.0 - self.m);
            -self.beta - self.m / self.beta * fall.exp_m1()
        } else {
            ndtri(ndtr(-self.beta) + (mass - tail) / (2.0 * PI).sqrt())
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        let whole = self.masses().1;
        let normal = q * whole / (2.0 * PI).sqrt();
        if normal < ndtr(self.beta) {
            -ndtri(normal)
        } else {
            self.quantile(1.0 - q)
        }
    }
}

distribution!(
    /// The ARGUS distribution of curvature `chi > 0`, on `[0, 1]`.
    Argus { chi }
);

/// `gammainc(1.5, chi^2 / 2) / 2`, which is `Phi(chi) - chi phi(chi) - 1 / 2`.
fn argus_phi(chi: f64) -> f64 {
    gammainc(1.5, chi * chi / 2.0) / 2.0
}

impl Argus {
    /// The `x` whose upper tail is `q`.
    fn at_upper(&self, q: f64) -> f64 {
        let chi = self.chi;
        let y = gammaincinv(1.5, q * gammainc(1.5, chi * chi / 2.0));
        (1.0 - 2.0 * y / (chi * chi)).max(0.0).sqrt()
    }
}

impl Kernel for Argus {
    fn valid(&self) -> bool {
        self.chi > 0.0 && self.chi.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let chi = self.chi;
        let y = (1.0 - x) * (1.0 + x);
        // Where `gammainc` underflows, `phi(chi)` is
        // `chi^3 (1 - 3 chi^2 / 10) / (3 sqrt(2 pi))`.
        let log_mass = if chi < 1e-5 {
            3.0 * chi.ln() - 3.0_f64.ln() - LN_SQRT_2PI + (-0.3 * chi * chi).ln_1p()
        } else {
            argus_phi(chi).ln()
        };
        3.0 * chi.ln() - LN_SQRT_2PI - log_mass + x.ln() + 0.5 * y.ln() - chi * chi * y / 2.0
    }
    fn below(&self, x: f64) -> f64 {
        1.0 - self.above(x)
    }
    fn above(&self, x: f64) -> f64 {
        let chi = self.chi;
        let y = (1.0 - x) * (1.0 + x);
        if chi < 1e-5 {
            return y.powf(1.5) * (1.0 + 0.3 * (chi * x).powi(2));
        }
        argus_phi(chi * y.sqrt()) / argus_phi(chi)
    }
    fn quantile(&self, q: f64) -> f64 {
        if self.chi < 1e-5 {
            return (1.0 - (1.0 - q).powf(2.0 / 3.0)).max(0.0).sqrt();
        }
        self.at_upper(1.0 - q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if self.chi < 1e-5 {
            return (1.0 - q.powf(2.0 / 3.0)).max(0.0).sqrt();
        }
        self.at_upper(q)
    }
    fn summary(&self) -> [f64; 4] {
        let chi = self.chi;
        let phi = argus_phi(chi);
        // Both parts of the quotient underflow near 0, where it is
        // `3 pi (1 + chi^2 / 20) / 16`.
        let mean = if chi < 1e-5 {
            3.0 * PI / 16.0 * (1.0 + chi * chi / 20.0)
        } else {
            (PI / 8.0).sqrt() * chi * ive(1.0, chi * chi / 4.0) / phi
        };
        // The raw second moment, by its series where the formula cancels.
        let second = if chi > 0.1 {
            1.0 - 3.0 / (chi * chi) + chi * norm_log_density(chi).exp() / phi
        } else {
            let c = chi * chi;
            0.4 + c
                * (6.0 / 175.0
                    + c * (2.0 / 2625.0 + c * (-94.0 / 1_010_625.0 + c * (-358.0 / 65_690_625.0))))
        };
        // The difference cancels for a large chi: there by its expansion in `1 / chi^2`, whose coefficients follow
        // from those of the Bessel function.
        let variance = if chi > 20.0 {
            let t = (chi * chi).recip();
            let terms = [
                1.5,
                7.5,
                50.625,
                433.125,
                4508.4375,
                55459.6875,
                788816.6015625,
                12752959.5703125,
                231174039.55078125,
            ];
            t * t * terms.iter().rev().fold(0.0, |sum, c| sum * t + c)
        } else {
            second - mean * mean
        };
        [mean, variance, f64::NAN, f64::NAN]
    }
}

distribution!(
    /// The skew t distribution of Jones and Faddy, of shapes `a > 0` and `b > 0`.
    JfSkewT { a, b }
);

impl JfSkewT {
    /// The beta variable of `x`, `(1 + x / sqrt(a + b + x^2)) / 2`, and 1 minus it.
    fn beta_of(&self, x: f64) -> (f64, f64) {
        let sum = self.a + self.b;
        let root = x.hypot(sum.sqrt());
        if x.is_infinite() {
            return if x > 0.0 { (1.0, 0.0) } else { (0.0, 1.0) };
        }
        // The one of the two that is near 0, without cancellation.
        let small = sum / (2.0 * root * (root + x.abs()));
        if x > 0.0 {
            (1.0 - small, small)
        } else {
            (small, 1.0 - small)
        }
    }

    fn value(&self, y: f64, v: f64) -> f64 {
        (y - v) * (self.a + self.b).sqrt() / (2.0 * (y * v).sqrt())
    }
}

impl Kernel for JfSkewT {
    fn valid(&self) -> bool {
        self.a > 0.0 && self.b > 0.0 && self.a.is_finite() && self.b.is_finite()
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let (a, b) = (self.a, self.b);
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let (y, v) = self.beta_of(x);
        (a + 0.5) * (2.0 * y).ln() + (b + 0.5) * (2.0 * v).ln()
            - (a + b - 1.0) * LN_2
            - betaln(a, b)
            - 0.5 * (a + b).ln()
    }
    fn below(&self, x: f64) -> f64 {
        let (y, v) = self.beta_of(x);
        if x > 0.0 {
            betaincc(self.b, self.a, v)
        } else {
            betainc(self.a, self.b, y)
        }
    }
    fn above(&self, x: f64) -> f64 {
        let (y, v) = self.beta_of(x);
        if x > 0.0 {
            betainc(self.b, self.a, v)
        } else {
            betaincc(self.a, self.b, y)
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        let (y, v) = (
            betaincinv(self.a, self.b, q),
            betainccinv(self.b, self.a, q),
        );
        self.value(y, v)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        let (y, v) = (
            betainccinv(self.a, self.b, q),
            betaincinv(self.b, self.a, q),
        );
        self.value(y, v)
    }
}

/// The distribution function and its complement at `x` of a density with one mode near
/// `centre`, whose tails fall over about `width`: the tail on the far side of `x` from the
/// centre is integrated.
fn tails(
    density: impl Fn(f64) -> f64,
    x: f64,
    (low, high): (f64, f64),
    centre: f64,
    width: f64,
) -> (f64, f64) {
    if x <= low {
        return (0.0, 1.0);
    }
    if x >= high {
        return (1.0, 0.0);
    }
    let width = if width.is_finite() && width > 0.0 {
        width
    } else {
        1.0
    };
    if x <= centre {
        let span = (x - low) / width;
        let p = integral(|t| density(x - width * t), 0.0, span) * width;
        let p = p.clamp(0.0, 1.0);
        (p, 1.0 - p)
    } else {
        let span = (high - x) / width;
        let q = integral(|t| density(x + width * t), 0.0, span) * width;
        let q = q.clamp(0.0, 1.0);
        (1.0 - q, q)
    }
}

distribution!(
    /// The normal inverse Gaussian distribution of tail heaviness `a > 0` and asymmetry
    /// `|b| < a`.
    NormInvGauss { a, b }
);

impl NormInvGauss {
    fn pair(&self, x: f64) -> (f64, f64) {
        let [mean, var, ..] = self.summary();
        let rate = if x > mean {
            self.a - self.b
        } else {
            self.a + self.b
        };
        tails(
            |t| self.density(t),
            x,
            (f64::NEG_INFINITY, f64::INFINITY),
            mean,
            var.sqrt().min(1.0 / rate),
        )
    }
}

impl Kernel for NormInvGauss {
    fn valid(&self) -> bool {
        self.a > 0.0 && self.b.abs() < self.a && self.a.is_finite()
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let (a, b) = (self.a, self.b);
        let root = 1.0_f64.hypot(x);
        (a / PI).ln() + k1e(a * root).ln() + b * x - a * root + ((a + b) * (a - b)).sqrt()
            - root.ln()
    }
    fn below(&self, x: f64) -> f64 {
        self.pair(x).0
    }
    fn above(&self, x: f64) -> f64 {
        self.pair(x).1
    }
    fn summary(&self) -> [f64; 4] {
        let (a, b) = (self.a, self.b);
        let gamma = ((a + b) * (a - b)).sqrt();
        [
            b / gamma,
            a * a / gamma.powi(3),
            3.0 * b / (a * gamma.sqrt()),
            3.0 * (1.0 + 4.0 * b * b / (a * a)) / gamma,
        ]
    }
}

distribution!(
    /// Smirnov's one-sided statistic `D+` of `n` points.
    KsOne { n }
);

impl Kernel for KsOne {
    fn valid(&self) -> bool {
        self.n >= 1.0 && self.n.fract() == 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        crate::special::smirnov_density(self.n, x)
    }
    fn below(&self, x: f64) -> f64 {
        if self.n * x <= 1.0 {
            x * (1.0 + x).powf(self.n - 1.0)
        } else if self.n > 1e7 && x < 1.0 {
            // The complement of the limit that `smirnov` takes there.
            -(-(6.0 * self.n * x + 1.0).powi(2) / (18.0 * self.n)).exp_m1()
        } else {
            1.0 - smirnov(self.n, x)
        }
    }
    fn above(&self, x: f64) -> f64 {
        smirnov(self.n, x)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        smirnovi(self.n, q)
    }
}

distribution!(
    /// Kolmogorov's two-sided statistic `D_n` of `n` points.
    KsTwo { n }
);

impl Kernel for KsTwo {
    fn valid(&self) -> bool {
        self.n >= 1.0 && self.n.fract() == 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.5 / self.n, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        kolmogn_density(self.n, x)
    }
    fn below(&self, x: f64) -> f64 {
        kolmogn(self.n, x, false)
    }
    fn above(&self, x: f64) -> f64 {
        kolmogn(self.n, x, true)
    }
    fn quantile(&self, q: f64) -> f64 {
        kolmogni(self.n, q, 1.0 - q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        kolmogni(self.n, 1.0 - q, q)
    }
}

distribution!(
    /// The limit of `sqrt(n) D_n` for large `n`.
    KsTwoBig
);

impl Kernel for KsTwoBig {
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        kolmogorov_density(x)
    }
    fn below(&self, x: f64) -> f64 {
        kolmogorov_pair(x).0
    }
    fn above(&self, x: f64) -> f64 {
        kolmogorov_pair(x).1
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        kolmogi(q)
    }
}

distribution!(
    /// Landau's distribution, in the form of Boost: `E exp(-s X) = exp(2 s ln(s) / pi)`.
    Landau
);

/// `X = SCALE Y + SHIFT`, where `E exp(-s Y) = exp(s ln s)`.
const SCALE: f64 = FRAC_2_PI;

/// `scale ln scale`.
fn landau_shift() -> f64 {
    SCALE * SCALE.ln()
}

/// The sum of `f` over `[0, end]` in `count` panels.
fn panels(f: impl Fn(f64) -> f64, end: f64, count: u32) -> f64 {
    let step = end / f64::from(count);
    (0..count)
        .map(|i| panel(&f, step * f64::from(i), step * f64::from(i + 1)))
        .sum()
}

/// `ln` of the density of `Y`, or `ln` of the probability below `y` if `cumulative`, both for
/// `y <= 4`, from the Bromwich integral along the line through the saddle point `s = exp(-y - 1)`.
fn saddle(y: f64, cumulative: bool) -> f64 {
    let s = (-y - 1.0).exp();
    if s == 0.0 || s > 1e300 {
        return if s == 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    let phase = |t: f64| {
        let (log, angle) = (0.5 * (t * t).ln_1p(), t.atan());
        (s * (log - t * angle), s * (t * log + angle - t))
    };
    let integrand = |t: f64| {
        let (size, turn) = phase(t);
        let (sine, cosine) = turn.sin_cos();
        if cumulative {
            size.exp() * (cosine + t * sine) / (1.0 + t * t)
        } else {
            size.exp() * cosine
        }
    };
    // Panels that double, each cut in 16, until the integrand is below exp(-40).
    let mut width = (1.0 / s.sqrt()).min(1.0);
    let mut sum = panels(integrand, width, 16);
    let mut from = width;
    for _ in 0..80 {
        if phase(from).0 < -40.0 {
            break;
        }
        sum += panels(|t| integrand(from + t), width, 16);
        from += width;
        width *= 2.0;
    }
    -s + (sum / PI).ln() + if cumulative { 0.0 } else { s.ln() }
}

/// The density of `Y` at `y > 4`, or its upper tail if `cumulative`, from the integral along the
/// cut of the logarithm.
fn cut(y: f64, cumulative: bool) -> f64 {
    // Where the exponent has fallen to -40.
    let mut end = 40.0 / y;
    for _ in 0..20 {
        end = 40.0 / (y + end.ln()).max(1.0);
    }
    // In `t = end v^2`, which smooths the logarithm at 0.
    let integrand = |v: f64| {
        let t = end * v * v;
        let value = (-t * (y + t.ln())).exp() * (PI * t).sin();
        if cumulative {
            2.0 * value / v
        } else {
            2.0 * end * v * value
        }
    };
    panels(integrand, 1.0, 32) / PI
}

/// Chebyshev points of a piece of the tables of [`Landau`].
const NODES: usize = 20;

/// A function on consecutive pieces of width 1 from `start`, from its values at the Chebyshev
/// points of each.
struct Pieces {
    start: f64,
    values: Vec<[f64; NODES]>,
}

/// The point `i` of `NODES` on `[-1, 1]`.
fn node(i: usize) -> f64 {
    (PI * (i as f64 + 0.5) / NODES as f64).cos()
}

impl Pieces {
    fn new(start: f64, count: u32, f: impl Fn(f64) -> f64) -> Pieces {
        let values = (0..count)
            .map(|piece| {
                let middle = start + f64::from(piece) + 0.5;
                std::array::from_fn(|i| f(middle + 0.5 * node(i)))
            })
            .collect();
        Pieces { start, values }
    }

    /// The interpolating polynomial at `x`, in its barycentric form. `None` outside the pieces.
    fn at(&self, x: f64) -> Option<f64> {
        let offset = x - self.start;
        if !(offset >= 0.0 && offset < self.values.len() as f64) {
            return None;
        }
        let values = &self.values[offset as usize];
        let t = 2.0 * offset.fract() - 1.0;
        let (mut top, mut bottom) = (0.0, 0.0);
        for (i, &value) in values.iter().enumerate() {
            let apart = t - node(i);
            if apart == 0.0 {
                return Some(value);
            }
            let weight = (1.0 - node(i) * node(i)).sqrt() / apart;
            let weight = if i % 2 == 0 { weight } else { -weight };
            top += weight * value;
            bottom += weight;
        }
        Some(top / bottom)
    }
}

/// [`saddle`] and [`cut`], each the density or the probability (`cumulative`), from tables of
/// their smooth parts, which are made at the first use: each integral takes about 0.1 ms.
fn tabulated(y: f64, cumulative: bool) -> f64 {
    // `saddle + s` in `y`; and `cut` times `y^2` or `y`, its leading power, in `log2 y`.
    static TABLES: [LazyLock<Pieces>; 4] = [
        LazyLock::new(|| Pieces::new(-8.0, 12, |y| saddle(y, false) + (-y - 1.0).exp())),
        LazyLock::new(|| Pieces::new(-8.0, 12, |y| saddle(y, true) + (-y - 1.0).exp())),
        LazyLock::new(|| Pieces::new(2.0, 20, |u| cut(u.exp2(), false) * u.exp2() * u.exp2())),
        LazyLock::new(|| Pieces::new(2.0, 20, |u| cut(u.exp2(), true) * u.exp2())),
    ];
    let index = usize::from(cumulative);
    if y <= 4.0 {
        match TABLES[index].at(y) {
            Some(value) => value - (-y - 1.0).exp(),
            None => saddle(y, cumulative),
        }
    } else {
        match TABLES[2 + index].at(y.log2()) {
            Some(value) if cumulative => value / y,
            Some(value) => value / (y * y),
            None => cut(y, cumulative),
        }
    }
}

impl Kernel for Landau {
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let y = (x - landau_shift()) / SCALE;
        if x.is_infinite() {
            f64::NEG_INFINITY
        } else if y <= 4.0 {
            tabulated(y, false) - SCALE.ln()
        } else {
            tabulated(y, false).ln() - SCALE.ln()
        }
    }
    fn below(&self, x: f64) -> f64 {
        let y = (x - landau_shift()) / SCALE;
        if x.is_infinite() {
            if x > 0.0 { 1.0 } else { 0.0 }
        } else if y <= 4.0 {
            tabulated(y, true).exp()
        } else {
            1.0 - tabulated(y, true)
        }
    }
    fn above(&self, x: f64) -> f64 {
        let y = (x - landau_shift()) / SCALE;
        if x.is_infinite() || y <= 4.0 {
            1.0 - self.below(x)
        } else {
            tabulated(y, true)
        }
    }
    fn differential_entropy(&self) -> f64 {
        2.372_636_440_004_481_7
    }
}

distribution!(
    /// The sum of `n` uniform variables.
    IrwinHall { n }
);

/// The B-splines of order `order` on the knots `j, .., j + order` at `x`, for `j` below `count`.
fn splines(x: f64, order: usize, count: usize) -> Vec<f64> {
    let mut values: Vec<f64> = (0..count + order)
        .map(|j| {
            let u = x - j as f64;
            if (0.0..1.0).contains(&u) { 1.0 } else { 0.0 }
        })
        .collect();
    for k in 2..=order {
        for j in 0..count + order - k {
            let u = x - j as f64;
            values[j] = (u * values[j] + (k as f64 - u) * values[j + 1]) / (k - 1) as f64;
        }
    }
    values.truncate(count);
    values
}

/// The largest `n` of [`IrwinHall`] that is computed: the work grows with its square.
const MOST_TERMS: f64 = 5000.0;

impl Kernel for IrwinHall {
    fn valid(&self) -> bool {
        self.n >= 1.0 && self.n.fract() == 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, self.n)
    }
    fn density(&self, x: f64) -> f64 {
        let n = self.n;
        if n > MOST_TERMS {
            return f64::NAN;
        }
        let x = x.min(n - x);
        if n == 1.0 {
            return 1.0;
        }
        splines(x, n as usize, 1)[0]
    }
    fn below(&self, x: f64) -> f64 {
        let n = self.n;
        if n > MOST_TERMS {
            return f64::NAN;
        }
        if x > n / 2.0 {
            return 1.0 - self.below(n - x);
        }
        splines(x, n as usize + 1, x.floor() as usize + 1)
            .iter()
            .sum()
    }
    fn above(&self, x: f64) -> f64 {
        self.below(self.n - x)
    }
    fn summary(&self) -> [f64; 4] {
        [self.n / 2.0, self.n / 12.0, 0.0, -6.0 / (5.0 * self.n)]
    }
}

distribution!(
    /// The relativistic Breit-Wigner distribution of `rho > 0`, the mass over the width.
    RelBreitWigner { rho }
);

impl RelBreitWigner {
    /// `sqrt(1 + sqrt(1 + 1 / rho^2))`.
    fn root(&self) -> f64 {
        (1.0 + 1.0_f64.hypot(1.0 / self.rho)).sqrt()
    }
}

/// The `rho` from which [`RelBreitWigner`] is Cauchy's distribution about it to the last digit.
const CAUCHY: f64 = 1e15;

impl Kernel for RelBreitWigner {
    fn valid(&self) -> bool {
        self.rho > 0.0 && self.rho.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        let rho = self.rho;
        let factor = SQRT_2 * 1.0_f64.hypot(1.0 / rho) / self.root() * FRAC_2_PI;
        let distance = (x - rho) * (x + rho) / rho;
        factor / (distance * distance + 1.0)
    }
    fn below(&self, x: f64) -> f64 {
        use faer::c64;
        let rho = self.rho;
        if x == f64::INFINITY {
            return 1.0;
        }
        if rho > CAUCHY {
            return 0.5 + (2.0 * (x - rho)).atan() / PI;
        }
        let factor = SQRT_2 / self.root() / PI;
        let angle = (c64::new(x, 0.0) / (c64::new(rho, 1.0) * -rho).sqrt()).atan();
        let value = c64::new(-1.0, 1.0 / rho).sqrt() * angle;
        (factor * 2.0 * value.im).clamp(0.0, 1.0)
    }
    fn above(&self, x: f64) -> f64 {
        use faer::c64;
        let rho = self.rho;
        if x == f64::INFINITY {
            return 0.0;
        }
        if rho > CAUCHY {
            return 0.5 - (2.0 * (x - rho)).atan() / PI;
        }
        // The same angle from the other end: `atan(x / s) = pi / 2 - atan(s / x)`.
        let square = c64::new(rho, 1.0) * -rho;
        let s = square.sqrt();
        if !(x > 2.0 * rho.hypot(rho.sqrt())) {
            return 1.0 - self.below(x);
        }
        // In the series of `atan(s / x)` the first term is real once multiplied, and drops.
        let real = (c64::new(-1.0, 1.0 / rho).sqrt() * s).re;
        let (mut power, mut sum) = (c64::new(1.0, 0.0), 0.0);
        let step = -square / (x * x);
        for k in 1..60 {
            power *= step;
            let term = power.im / f64::from(2 * k + 1);
            sum += term;
            if !(power.norm() > 1e-17 * sum.abs()) {
                break;
            }
        }
        let factor = SQRT_2 / self.root() / PI;
        (factor * 2.0 * real / x * sum).clamp(0.0, 1.0)
    }
    fn summary(&self) -> [f64; 4] {
        [f64::NAN; 4]
    }
}

distribution!(
    /// Gauss's hypergeometric distribution on `[0, 1]`, for `a > 0`, `b > 0`, `z > -1`.
    GaussHyper { a, b, c, z }
);

impl GaussHyper {
    /// The mass below `x` before normalising.
    fn mass(&self, x: f64) -> f64 {
        let GaussHyper { a, b, c, z } = *self;
        // In `t = x v^(1 / a)` the factor `t^(a - 1)` is gone.
        let rest = integral(
            |v| {
                let t = x * v.powf(1.0 / a);
                (1.0 - t).powf(b - 1.0) * (1.0 + z * t).powf(-c)
            },
            0.0,
            1.0,
        );
        x.powf(a) / a * rest
    }

    fn pair(&self, x: f64) -> (f64, f64) {
        let GaussHyper { a, b, c, z } = *self;
        let whole = self.log_whole().exp();
        if x <= 0.5 {
            let p = (self.mass(x) / whole).clamp(0.0, 1.0);
            (p, 1.0 - p)
        } else {
            // The same from the other end, where `1 + z t` is `(1 + z) (1 - z s / (1 + z))`.
            let mirror = GaussHyper {
                a: b,
                b: a,
                c,
                z: -z / (1.0 + z),
            };
            let q = (mirror.mass(1.0 - x) * (1.0 + z).powf(-c) / whole).clamp(0.0, 1.0);
            (1.0 - q, q)
        }
    }

    fn log_whole(&self) -> f64 {
        let GaussHyper { a, b, c, z } = *self;
        betaln(a, b) + hyp2f1(c, a, a + b, -z).ln()
    }
}

impl Kernel for GaussHyper {
    fn valid(&self) -> bool {
        self.a > 0.0 && self.b > 0.0 && self.c.is_finite() && self.z > -1.0 && self.z.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let GaussHyper { a, b, c, z } = *self;
        crate::special::xlogy(a - 1.0, x) + crate::special::xlog1py(b - 1.0, -x)
            - crate::special::xlog1py(c, z * x)
            - self.log_whole()
    }
    fn below(&self, x: f64) -> f64 {
        self.pair(x).0
    }
    fn above(&self, x: f64) -> f64 {
        self.pair(x).1
    }
}

/// `ln(kve(v, x))`, the logarithm of the scaled Bessel function `K`.
fn log_kve(v: f64, x: f64) -> f64 {
    kve(v, x).ln()
}

distribution!(
    /// The generalized hyperbolic distribution of order `p`, tail heaviness `a` and asymmetry
    /// `b`.
    GenHyperbolic { p, a, b }
);

impl GenHyperbolic {
    /// The logarithm of the factor of the density.
    fn log_norm(&self) -> f64 {
        let GenHyperbolic { p, a, b } = *self;
        let square = (a + b) * (a - b);
        let gamma = square.sqrt();
        if square == 0.0 {
            // The limit, where `K_p(g)` is `gamma(-p) 2^(-p - 1) g^p`.
            return (p + 1.0) * LN_2 - gammaln(-p) - LN_SQRT_2PI - (p - 0.5) * a.ln();
        }
        p * 0.5 * square.ln() - LN_SQRT_2PI - (p - 0.5) * a.ln() - (log_kve(p, gamma) - gamma)
    }

    fn log_density_with(&self, norm: f64, x: f64) -> f64 {
        let GenHyperbolic { p, a, b } = *self;
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let root = 1.0_f64.hypot(x);
        norm + (p - 0.5) * root.ln() + log_kve(p - 0.5, a * root) - a * root + b * x
    }

    fn pair(&self, x: f64) -> (f64, f64) {
        let GenHyperbolic { p, a, b } = *self;
        let gamma = ((a + b) * (a - b)).sqrt();
        let ratio = |n: f64| kve(p + n, gamma) / kve(p, gamma);
        let mean = b / gamma * ratio(1.0);
        let var = ratio(1.0) / gamma + (b / gamma).powi(2) * (ratio(2.0) - ratio(1.0).powi(2));
        let mean = if mean.is_finite() { mean } else { 0.0 };
        let rate = if x > mean { a - b } else { a + b };
        let norm = self.log_norm();
        tails(
            |t| self.log_density_with(norm, t).exp(),
            x,
            (f64::NEG_INFINITY, f64::INFINITY),
            mean,
            var.sqrt().min(1.0 / rate),
        )
    }
}

impl Kernel for GenHyperbolic {
    fn valid(&self) -> bool {
        let (size, a) = (self.b.abs(), self.a);
        self.p.is_finite()
            && a.is_finite()
            && (size < a && self.p >= 0.0 || size <= a && self.p < 0.0)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        self.log_density_with(self.log_norm(), x)
    }
    fn below(&self, x: f64) -> f64 {
        self.pair(x).0
    }
    fn above(&self, x: f64) -> f64 {
        self.pair(x).1
    }
}

distribution!(
    /// The generalized inverse Gaussian distribution of order `p` and shape `b > 0`.
    GenInvGauss { p, b }
);

impl GenInvGauss {
    fn mode(&self) -> f64 {
        let GenInvGauss { p, b } = *self;
        let root = (1.0 - p).hypot(b);
        if p < 1.0 {
            b / (root + 1.0 - p)
        } else {
            (root - (1.0 - p)) / b
        }
    }

    fn log_norm(&self) -> f64 {
        -LN_2 - (log_kve(self.p, self.b) - self.b)
    }

    fn log_density_with(&self, norm: f64, x: f64) -> f64 {
        if !(x > 0.0) || x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        norm + (self.p - 1.0) * x.ln() - self.b * (x + 1.0 / x) / 2.0
    }

    fn pair(&self, x: f64) -> (f64, f64) {
        let mode = self.mode();
        let norm = self.log_norm();
        // The width of the peak, and on the far right that of the exponential tail.
        let curve = (self.b / mode.powi(3) - (self.p - 1.0) / (mode * mode)).sqrt();
        let width = if x > mode {
            (1.0 / curve).max(2.0 / self.b).min(10.0 * (1.0 + mode))
        } else {
            (1.0 / curve).min(mode)
        };
        tails(
            |t| self.log_density_with(norm, t).exp(),
            x,
            (0.0, f64::INFINITY),
            mode,
            width,
        )
    }
}

impl Kernel for GenInvGauss {
    fn valid(&self) -> bool {
        self.p.is_finite() && self.b > 0.0 && self.b.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        self.log_density_with(self.log_norm(), x)
    }
    fn below(&self, x: f64) -> f64 {
        self.pair(x).0
    }
    fn above(&self, x: f64) -> f64 {
        self.pair(x).1
    }
}

distribution!(
    /// The von Mises distribution of concentration `kappa >= 0`, on the whole line: the
    /// distribution function grows by 1 over each turn.
    VonMises { kappa }
);

impl VonMises {
    fn scale(&self) -> f64 {
        2.0 * PI * i0e(self.kappa)
    }

    /// The probability between `-pi` and `x`, for `x` from `-pi` to 0.
    fn left(&self, x: f64) -> f64 {
        let kappa = self.kappa;
        // Beyond `reach` from 0 the density is below `exp(-45)` of its largest value.
        let reach = if kappa > 25.0 {
            (1.0 - 45.0 / kappa).acos()
        } else {
            PI
        };
        let width = 1.0 / (1.0 + kappa.sqrt());
        let low = if x > -reach {
            -reach
        } else {
            (x - width).max(-PI)
        };
        let density = |t: f64| (-2.0 * kappa * (t / 2.0).sin().powi(2)).exp();
        let step = (x - low) / 8.0;
        let sum: f64 = (0..8)
            .map(|i| {
                panel(
                    &density,
                    low + step * f64::from(i),
                    low + step * f64::from(i + 1),
                )
            })
            .sum();
        sum / self.scale()
    }
}

impl Kernel for VonMises {
    fn valid(&self) -> bool {
        self.kappa >= 0.0 && self.kappa.is_finite()
    }
    fn wraps(&self) -> bool {
        true
    }
    fn density(&self, x: f64) -> f64 {
        (self.kappa * cosm1(x)).exp() / self.scale()
    }
    fn log_density(&self, x: f64) -> f64 {
        self.kappa * cosm1(x) - self.scale().ln()
    }
    fn below(&self, x: f64) -> f64 {
        if x.is_infinite() {
            return x;
        }
        let turns = (x / (2.0 * PI)).round();
        let rest = x - turns * 2.0 * PI;
        let value = if rest <= 0.0 {
            self.left(rest)
        } else {
            1.0 - self.left(-rest)
        };
        turns + value
    }
    fn above(&self, x: f64) -> f64 {
        self.below(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        super::invert(|x| self.below(x), |x| self.below(-x), (-PI, PI), q, false)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.quantile(q)
    }
    fn differential_entropy(&self) -> f64 {
        let k = self.kappa;
        -k * i1e(k) / i0e(k) + (2.0 * PI * i0e(k)).ln() + k
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_and_integrals() {
        // The sum of `mu^k exp(-mu) / k!` over `k` is 1.
        let mu = 250.0_f64;
        let log = log_series(
            mu,
            |k| k * mu.ln() - mu - gammaln(k + 1.0),
            |k| mu / (k + 1.0),
        );
        assert!(log.abs() < 1e-12);
        let normal = log_integral(norm_log_density, 0.0, 1.0, -40.0, 40.0);
        assert!(normal.abs() < 1e-13);
    }
}
