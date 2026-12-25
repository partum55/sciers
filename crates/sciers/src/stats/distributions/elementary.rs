//! Continuous distributions with closed forms, `alpha` to `halflogistic`.
//!
//! The formulas follow `_continuous_distns.py` of SciPy (see THIRD_PARTY.md).

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI, SQRT_2};

use super::continuous::{APERY, EULER, LN_SQRT_2PI, log_sum, norm_log_density};
use super::continuous_kernel::Kernel;
use crate::special::{
    beta, betainc, betaincc, betainccinv, betaincinv, betaln, boxcox, boxcox1p, digamma, erf, erfc,
    erfcx, exp1, expit, gamma, gammainc, gammaincc, gammainccinv, gammaincinv, gammaln, inv_boxcox,
    inv_boxcox1p, lambertw_value, log_ndtr, logit, ndtr, ndtri, ndtri_exp, xlog1py, xlogy, zeta,
};

/// `exp(x) * E1(x) * x`, for `x > 0`.
pub(super) fn scaled_exp1(x: f64) -> f64 {
    if x < 50.0 {
        return x * x.exp() * exp1(x);
    }
    // The asymptotic series, whose terms fall until the order reaches `x`.
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..40 {
        term *= -f64::from(k) / x;
        sum += term;
    }
    sum
}

distribution!(
    /// The inverse of a normal variable of mean `a > 0`, kept to the positive side.
    Alpha { a }
);

impl Kernel for Alpha {
    fn valid(&self) -> bool {
        self.a > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        -2.0 * x.ln() + norm_log_density(self.a - 1.0 / x) - log_ndtr(self.a)
    }
    fn below(&self, x: f64) -> f64 {
        (log_ndtr(self.a - 1.0 / x) - log_ndtr(self.a)).exp()
    }
    fn above(&self, x: f64) -> f64 {
        (ndtr(1.0 / x - self.a) - ndtr(-self.a)) / ndtr(self.a)
    }
    fn quantile(&self, q: f64) -> f64 {
        1.0 / (self.a - ndtri_exp(q.ln() + log_ndtr(self.a)))
    }
    fn summary(&self) -> [f64; 4] {
        [f64::INFINITY, f64::INFINITY, f64::NAN, f64::NAN]
    }
}

distribution!(
    /// The density `cos(2 x)` on `[-pi / 4, pi / 4]`.
    Anglit
);

impl Kernel for Anglit {
    fn bounds(&self) -> (f64, f64) {
        (-FRAC_PI_4, FRAC_PI_4)
    }
    fn density(&self, x: f64) -> f64 {
        (2.0 * x).cos()
    }
    fn below(&self, x: f64) -> f64 {
        (x + FRAC_PI_4).sin().powi(2)
    }
    fn above(&self, x: f64) -> f64 {
        (x + FRAC_PI_4).cos().powi(2)
    }
    fn quantile(&self, q: f64) -> f64 {
        q.sqrt().asin() - FRAC_PI_4
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        q.sqrt().acos() - FRAC_PI_4
    }
    fn summary(&self) -> [f64; 4] {
        let p2 = PI * PI;
        [
            0.0,
            p2 / 16.0 - 0.5,
            0.0,
            -2.0 * (p2 * p2 - 96.0) / (p2 - 8.0).powi(2),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        1.0 - LN_2
    }
}

distribution!(
    /// The arcsine distribution on `[0, 1]`.
    Arcsine
);

impl Kernel for Arcsine {
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        1.0 / PI / (x * (1.0 - x)).sqrt()
    }
    fn below(&self, x: f64) -> f64 {
        2.0 / PI * x.sqrt().asin()
    }
    fn above(&self, x: f64) -> f64 {
        2.0 / PI * (1.0 - x).sqrt().asin()
    }
    fn quantile(&self, q: f64) -> f64 {
        (FRAC_PI_2 * q).sin().powi(2)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (FRAC_PI_2 * q).cos().powi(2)
    }
    fn summary(&self) -> [f64; 4] {
        [0.5, 0.125, 0.0, -1.5]
    }
    fn differential_entropy(&self) -> f64 {
        -0.241_564_475_270_490_44
    }
}

distribution!(
    /// The ratio of gamma variables of shapes `a > 0` and `b > 0`.
    BetaPrime { a, b }
);

impl Kernel for BetaPrime {
    fn valid(&self) -> bool {
        self.a > 0.0 && self.b > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        xlogy(self.a - 1.0, x) - xlog1py(self.a + self.b, x) - betaln(self.a, self.b)
    }
    fn below(&self, x: f64) -> f64 {
        if x > 1.0 {
            betaincc(self.b, self.a, 1.0 / (1.0 + x))
        } else {
            betainc(self.a, self.b, x / (1.0 + x))
        }
    }
    fn above(&self, x: f64) -> f64 {
        if x > 1.0 {
            betainc(self.b, self.a, 1.0 / (1.0 + x))
        } else {
            betaincc(self.a, self.b, x / (1.0 + x))
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        let r = betaincinv(self.a, self.b, q);
        if r > 0.9999 {
            1.0 / betainccinv(self.b, self.a, q) - 1.0
        } else {
            r / (1.0 - r)
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        let r = betainccinv(self.a, self.b, q);
        if r > 0.9999 {
            1.0 / betaincinv(self.b, self.a, q) - 1.0
        } else {
            r / (1.0 - r)
        }
    }
}

distribution!(
    /// The density proportional to `1 / (1 + c x)` on `[0, 1]`, for `c > 0`.
    Bradford { c }
);

impl Kernel for Bradford {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        self.c / (self.c * x + 1.0) / self.c.ln_1p()
    }
    fn below(&self, x: f64) -> f64 {
        (self.c * x).ln_1p() / self.c.ln_1p()
    }
    fn above(&self, x: f64) -> f64 {
        (self.c * (1.0 - x) / (1.0 + self.c * x)).ln_1p() / self.c.ln_1p()
    }
    fn quantile(&self, q: f64) -> f64 {
        (q * self.c.ln_1p()).exp_m1() / self.c
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        self.quantile(1.0 - q)
    }
    fn summary(&self) -> [f64; 4] {
        let c = self.c;
        let k = c.ln_1p();
        let mean = (c - k) / (c * k);
        let var = ((c + 2.0) * k - 2.0 * c) / (2.0 * c * k * k);
        let skew = SQRT_2
            * (12.0 * c * c - 9.0 * c * k * (c + 2.0) + 2.0 * k * k * (c * (c + 3.0) + 3.0))
            / ((c * (c * (k - 2.0) + 2.0 * k)).sqrt() * (3.0 * c * (k - 2.0) + 6.0 * k));
        let kurtosis = (c.powi(3) * (k - 3.0) * (k * (3.0 * k - 16.0) + 24.0)
            + 12.0 * k * c * c * (k - 4.0) * (k - 3.0)
            + 6.0 * c * k * k * (3.0 * k - 14.0)
            + 12.0 * k.powi(3))
            / (3.0 * c * (c * (k - 2.0) + 2.0 * k).powi(2));
        [mean, var, skew, kurtosis]
    }
    fn differential_entropy(&self) -> f64 {
        let k = self.c.ln_1p();
        k / 2.0 - (self.c / k).ln()
    }
}

/// The statistics of a Burr distribution (type III) of shapes `c` and `d`.
fn burr_summary(c: f64, d: f64) -> [f64; 4] {
    let [e1, e2, e3, e4] = [1.0, 2.0, 3.0, 4.0].map(|n| beta(d + n / c, 1.0 - n / c) * d);
    let mean = if c > 1.0 { e1 } else { f64::NAN };
    let spread = e2 - mean * mean;
    let var = if c > 2.0 { spread } else { f64::NAN };
    let skew = if c > 3.0 {
        (e3 - 3.0 * e2 * e1 + 2.0 * e1.powi(3)) / spread.powi(3).sqrt()
    } else {
        f64::NAN
    };
    let kurtosis = if c > 4.0 {
        (e4 - 4.0 * e3 * e1 + 6.0 * e2 * e1 * e1 - 3.0 * e1.powi(4)) / spread.powi(2) - 3.0
    } else {
        f64::NAN
    };
    [mean, var, skew, kurtosis]
}

distribution!(
    /// The Burr distribution of type III, with shapes `c > 0` and `d > 0`.
    Burr { c, d }
);

impl Kernel for Burr {
    fn valid(&self) -> bool {
        self.c > 0.0 && self.d > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    // The same density written two ways: in `x^c` below 1 and in `x^-c` above, so that neither
    // power overflows.
    fn density(&self, x: f64) -> f64 {
        let (c, d) = (self.c, self.d);
        if x < 1.0 {
            c * d * x.powf(c * d - 1.0) / (1.0 + x.powf(c)).powf(d + 1.0)
        } else {
            c * d * x.powf(-c - 1.0) / (1.0 + x.powf(-c)).powf(d + 1.0)
        }
    }
    fn log_density(&self, x: f64) -> f64 {
        let (c, d) = (self.c, self.d);
        if x < 1.0 {
            c.ln() + d.ln() + xlogy(c * d - 1.0, x) - xlog1py(d + 1.0, x.powf(c))
        } else {
            c.ln() + d.ln() + xlogy(-c - 1.0, x) - xlog1py(d + 1.0, x.powf(-c))
        }
    }
    fn below(&self, x: f64) -> f64 {
        self.log_below(x).exp()
    }
    fn log_below(&self, x: f64) -> f64 {
        let power = x.powf(-self.c);
        if power == 0.0 {
            return 0.0;
        }
        power.ln_1p() * -self.d
    }
    fn above(&self, x: f64) -> f64 {
        -self.log_below(x).exp_m1()
    }
    fn log_above(&self, x: f64) -> f64 {
        self.above(x).ln()
    }
    fn quantile(&self, q: f64) -> f64 {
        (-q.ln() / self.d).exp_m1().powf(-1.0 / self.c)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        xlog1py(-1.0 / self.d, -q).exp_m1().powf(-1.0 / self.c)
    }
    fn summary(&self) -> [f64; 4] {
        burr_summary(self.c, self.d)
    }
}

distribution!(
    /// The Burr distribution of type XII, with shapes `c > 0` and `d > 0`.
    Burr12 { c, d }
);

impl Kernel for Burr12 {
    fn valid(&self) -> bool {
        self.c > 0.0 && self.d > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let (c, d) = (self.c, self.d);
        c.ln() + d.ln() + xlogy(c - 1.0, x) + xlog1py(-d - 1.0, x.powf(c))
    }
    fn below(&self, x: f64) -> f64 {
        -self.log_above(x).exp_m1()
    }
    fn log_below(&self, x: f64) -> f64 {
        (-(1.0 + x.powf(self.c)).powf(-self.d)).ln_1p()
    }
    fn above(&self, x: f64) -> f64 {
        self.log_above(x).exp()
    }
    fn log_above(&self, x: f64) -> f64 {
        xlog1py(-self.d, x.powf(self.c))
    }
    fn quantile(&self, q: f64) -> f64 {
        (-(-q).ln_1p() / self.d).exp_m1().powf(1.0 / self.c)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (-q.ln() / self.d).exp_m1().powf(1.0 / self.c)
    }
}

distribution!(
    /// The log-logistic distribution of shape `c > 0`: the Burr distribution with `d = 1`.
    Fisk { c }
);

impl Fisk {
    fn burr(&self) -> Burr {
        Burr { c: self.c, d: 1.0 }
    }
}

impl Kernel for Fisk {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.burr().density(x)
    }
    fn log_density(&self, x: f64) -> f64 {
        self.burr().log_density(x)
    }
    fn below(&self, x: f64) -> f64 {
        self.burr().below(x)
    }
    fn log_below(&self, x: f64) -> f64 {
        self.burr().log_below(x)
    }
    fn above(&self, x: f64) -> f64 {
        self.burr().above(x)
    }
    fn log_above(&self, x: f64) -> f64 {
        self.burr().log_above(x)
    }
    fn quantile(&self, q: f64) -> f64 {
        self.burr().quantile(q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        self.burr().upper_quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        burr_summary(self.c, 1.0)
    }
    fn differential_entropy(&self) -> f64 {
        2.0 - self.c.ln()
    }
}

distribution!(
    /// The density `(1 + cos x) / (2 pi)` on `[-pi, pi]`.
    Cosine
);

/// The distribution function of [`Cosine`] at `t - pi`, that is `(t - sin t) / (2 pi)`.
fn cosine_from_end(t: f64) -> f64 {
    if t > 1.0 {
        return (t - t.sin()) / (2.0 * PI);
    }
    // The series of `t - sin t`, without the cancellation of the two.
    let s = t * t;
    let (mut term, mut sum) = (t * s / 6.0, 0.0);
    for k in 2..12 {
        sum += term;
        term *= -s / f64::from(2 * k * (2 * k + 1));
    }
    sum / (2.0 * PI)
}

impl Kernel for Cosine {
    fn bounds(&self) -> (f64, f64) {
        (-PI, PI)
    }
    fn density(&self, x: f64) -> f64 {
        (1.0 + x.cos()) / (2.0 * PI)
    }
    fn log_density(&self, x: f64) -> f64 {
        x.cos().ln_1p() - (2.0 * PI).ln()
    }
    fn below(&self, x: f64) -> f64 {
        if x < 0.0 {
            cosine_from_end(PI + x)
        } else {
            1.0 - cosine_from_end(PI - x)
        }
    }
    fn above(&self, x: f64) -> f64 {
        self.below(-x)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        let p2 = PI * PI;
        [
            0.0,
            p2 / 3.0 - 2.0,
            0.0,
            -6.0 * (p2 * p2 - 90.0) / (5.0 * (p2 - 6.0).powi(2)),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        (4.0 * PI).ln() - 1.0
    }
}

distribution!(
    /// A gamma variable of shape `a > 0` with either sign.
    DGamma { a }
);

impl Kernel for DGamma {
    fn valid(&self) -> bool {
        self.a > 0.0
    }
    fn density(&self, x: f64) -> f64 {
        0.5 * super::Continuous::pdf(&super::Gamma { a: self.a }, x.abs())
    }
    fn log_density(&self, x: f64) -> f64 {
        xlogy(self.a - 1.0, x.abs()) - x.abs() - LN_2 - gammaln(self.a)
    }
    fn below(&self, x: f64) -> f64 {
        if x > 0.0 {
            0.5 + 0.5 * gammainc(self.a, x)
        } else {
            0.5 * gammaincc(self.a, -x)
        }
    }
    fn above(&self, x: f64) -> f64 {
        self.below(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        if q > 0.5 {
            gammaincinv(self.a, 2.0 * q - 1.0)
        } else {
            -gammainccinv(self.a, 2.0 * q)
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        let a = self.a;
        let var = a * (a + 1.0);
        [0.0, var, 0.0, (a + 2.0) * (a + 3.0) / var - 3.0]
    }
    fn differential_entropy(&self) -> f64 {
        super::Continuous::entropy(&super::Gamma { a: self.a }) + LN_2
    }
}

distribution!(
    /// The double Pareto lognormal distribution: a lognormal variable of `u` and `s > 0` times
    /// the ratio of Pareto variables of shapes `a > 0` and `b > 0`.
    DParetoLognorm { u, s, a, b }
);

/// `ln(pdf(z) R(w - z))`, where `R` is the Mills ratio `ndtr(-t) / pdf(t)` of the normal
/// distribution. For `w < z` the two squares are cancelled in advance.
fn log_tail_term(w: f64, z: f64) -> f64 {
    if w > z {
        norm_log_density(z) + ((PI / 2.0).sqrt() * erfcx((w - z) / SQRT_2)).ln()
    } else {
        log_ndtr(z - w) + w * (0.5 * w - z)
    }
}

impl DParetoLognorm {
    /// The normal score of `ln x`, and what the two Pareto tails add to the normal one.
    fn terms(&self, x: f64) -> (f64, f64) {
        let z = (x.ln() - self.u) / self.s;
        let lower = (self.b.ln() + log_tail_term(self.a * self.s, z)).exp();
        let upper = (self.a.ln() + log_tail_term(self.b * self.s, -z)).exp();
        (z, (lower - upper) / (self.a + self.b))
    }
}

impl Kernel for DParetoLognorm {
    fn valid(&self) -> bool {
        self.u.is_finite() && self.s > 0.0 && self.a > 0.0 && self.b > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x == 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let (u, s, a, b) = (self.u, self.s, self.a, self.b);
        let z = (x.ln() - u) / s;
        let sum = log_sum(log_tail_term(a * s, z), log_tail_term(b * s, -z));
        a.ln() + b.ln() - (a + b).ln() - x.ln() + sum
    }
    fn below(&self, x: f64) -> f64 {
        let (z, pareto) = self.terms(x);
        (ndtr(z) - pareto).max(0.0)
    }
    fn above(&self, x: f64) -> f64 {
        let (z, pareto) = self.terms(x);
        (ndtr(-z) + pareto).max(0.0)
    }
}

distribution!(
    /// A Weibull variable of shape `c > 0` with either sign.
    DWeibull { c }
);

impl Kernel for DWeibull {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn density(&self, x: f64) -> f64 {
        let ax = x.abs();
        let tail = (-ax.powf(self.c)).exp();
        if tail == 0.0 {
            return 0.0;
        }
        self.c / 2.0 * ax.powf(self.c - 1.0) * tail
    }
    fn log_density(&self, x: f64) -> f64 {
        let ax = x.abs();
        self.c.ln() - LN_2 + xlogy(self.c - 1.0, ax) - ax.powf(self.c)
    }
    fn below(&self, x: f64) -> f64 {
        let tail = 0.5 * (-x.abs().powf(self.c)).exp();
        if x > 0.0 { 1.0 - tail } else { tail }
    }
    fn above(&self, x: f64) -> f64 {
        self.below(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        let size = (-(2.0 * q.min(1.0 - q)).ln()).powf(1.0 / self.c);
        if q > 0.5 { size } else { -size }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.quantile(q)
    }
    fn differential_entropy(&self) -> f64 {
        super::Continuous::entropy(&super::WeibullMin { c: self.c }) + LN_2
    }
}

distribution!(
    /// The sum of a standard normal variable and an exponential one of mean `k > 0`.
    ExponNorm { k }
);

impl ExponNorm {
    /// What the exponential part takes from the normal distribution function at `x`.
    fn lag(&self, x: f64) -> f64 {
        let u = (1.0 / self.k - x) / SQRT_2;
        if u >= 0.0 && self.k < 1.0 {
            0.5 * (-0.5 * x * x).exp() * erfcx(u)
        } else {
            let inverse = 1.0 / self.k;
            (inverse * (0.5 * inverse - x) + log_ndtr(x - inverse)).exp()
        }
    }
}

impl Kernel for ExponNorm {
    fn valid(&self) -> bool {
        self.k > 0.0
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let k = self.k;
        let u = (1.0 / k - x) / SQRT_2;
        if u >= 0.0 && k < 1.0 {
            -LN_2 - 0.5 * x * x - k.ln() + erfcx(u).ln()
        } else {
            let inverse = 1.0 / k;
            inverse * (0.5 * inverse - x) + log_ndtr(x - inverse) - k.ln()
        }
    }
    fn below(&self, x: f64) -> f64 {
        ndtr(x) - self.lag(x)
    }
    fn above(&self, x: f64) -> f64 {
        ndtr(-x) + self.lag(x)
    }
    fn summary(&self) -> [f64; 4] {
        let k = self.k;
        let s = 1.0 + k * k;
        [
            k,
            s,
            2.0 * k.powi(3) * s.powf(-1.5),
            6.0 * k.powi(4) * s.powi(-2),
        ]
    }
}

distribution!(
    /// The exponential power distribution of shape `b > 0`.
    ExponPow { b }
);

impl Kernel for ExponPow {
    fn valid(&self) -> bool {
        self.b > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let power = x.powf(self.b);
        let tail = power.exp();
        if tail == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        1.0 + self.b.ln() + xlogy(self.b - 1.0, x) + power - tail
    }
    fn below(&self, x: f64) -> f64 {
        -(-x.powf(self.b).exp_m1()).exp_m1()
    }
    fn above(&self, x: f64) -> f64 {
        (-x.powf(self.b).exp_m1()).exp()
    }
    fn quantile(&self, q: f64) -> f64 {
        (-(-q).ln_1p()).ln_1p().powf(1.0 / self.b)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (-q.ln()).ln_1p().powf(1.0 / self.b)
    }
}

distribution!(
    /// The exponentiated Weibull distribution of shapes `a > 0` and `c > 0`.
    ExponWeib { a, c }
);

impl Kernel for ExponWeib {
    fn valid(&self) -> bool {
        self.a > 0.0 && self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let (a, c) = (self.a, self.c);
        let power = -x.powf(c);
        let inner = -power.exp_m1();
        a.ln() + c.ln() + xlogy(a - 1.0, inner) + power + xlogy(c - 1.0, x)
    }
    fn below(&self, x: f64) -> f64 {
        (-(-x.powf(self.c)).exp_m1()).powf(self.a)
    }
    fn above(&self, x: f64) -> f64 {
        -xlog1py(self.a, -(-x.powf(self.c)).exp()).exp_m1()
    }
    fn quantile(&self, q: f64) -> f64 {
        // `ln(1 - q^(1 / a))`, which `q^(1 / a)` alone would round to -inf near 1.
        (-(-(q.ln() / self.a).exp_m1()).ln()).powf(1.0 / self.c)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (-(-xlog1py(1.0 / self.a, -q).exp_m1()).ln()).powf(1.0 / self.c)
    }
}

distribution!(
    /// The Birnbaum-Saunders distribution of shape `c > 0`.
    FatigueLife { c }
);

impl FatigueLife {
    fn score(&self, x: f64) -> f64 {
        (x.sqrt() - 1.0 / x.sqrt()) / self.c
    }

    /// The `x` of a normal score.
    fn value(&self, z: f64) -> f64 {
        let half = self.c * z / 2.0;
        let root = half.hypot(1.0);
        // `half + root` is the root of `x`; for a negative score, as the reciprocal.
        let h = if half < 0.0 {
            1.0 / (root - half)
        } else {
            root + half
        };
        h * h
    }
}

impl Kernel for FatigueLife {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        let c = self.c;
        x.ln_1p()
            - (x - 1.0).powi(2) / (2.0 * x * c * c)
            - (2.0 * c).ln()
            - 0.5 * ((2.0 * PI).ln() + 3.0 * x.ln())
    }
    fn below(&self, x: f64) -> f64 {
        ndtr(self.score(x))
    }
    fn above(&self, x: f64) -> f64 {
        ndtr(-self.score(x))
    }
    fn quantile(&self, q: f64) -> f64 {
        self.value(ndtri(q))
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        self.value(-ndtri(q))
    }
    fn summary(&self) -> [f64; 4] {
        let c = self.c;
        let c2 = c * c;
        let d = 5.0 * c2 + 4.0;
        [
            c2 / 2.0 + 1.0,
            c2 * d / 4.0,
            4.0 * c * (11.0 * c2 + 6.0) / d.powf(1.5),
            6.0 * c2 * (93.0 * c2 + 40.0) / (d * d),
        ]
    }
}

distribution!(
    /// The absolute value of a Cauchy variable of median `c >= 0`.
    FoldCauchy { c }
);

impl Kernel for FoldCauchy {
    fn valid(&self) -> bool {
        self.c >= 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        let c = self.c;
        (1.0 / (1.0 + (x - c).powi(2)) + 1.0 / (1.0 + (x + c).powi(2))) / PI
    }
    fn below(&self, x: f64) -> f64 {
        ((x - self.c).atan() + (x + self.c).atan()) / PI
    }
    fn above(&self, x: f64) -> f64 {
        (1.0_f64.atan2(x - self.c) + 1.0_f64.atan2(x + self.c)) / PI
    }
    fn summary(&self) -> [f64; 4] {
        [f64::INFINITY, f64::INFINITY, f64::NAN, f64::NAN]
    }
}

distribution!(
    /// The absolute value of a normal variable of mean `c >= 0`.
    FoldNorm { c }
);

impl Kernel for FoldNorm {
    fn valid(&self) -> bool {
        self.c >= 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        norm_log_density(x + self.c).exp() + norm_log_density(x - self.c).exp()
    }
    fn below(&self, x: f64) -> f64 {
        0.5 * (erf((x - self.c) / SQRT_2) + erf((x + self.c) / SQRT_2))
    }
    fn above(&self, x: f64) -> f64 {
        ndtr(self.c - x) + ndtr(-self.c - x)
    }
    fn summary(&self) -> [f64; 4] {
        let c = self.c;
        let c2 = c * c;
        let e = (-0.5 * c2).exp() / (2.0 * PI).sqrt();
        let mean = 2.0 * e + c * erf(c / SQRT_2);
        let var = c2 + 1.0 - mean * mean;
        let skew = 2.0 * (mean.powi(3) - c2 * mean - e) / var.powf(1.5);
        let fourth = c2 * (c2 + 6.0)
            + 3.0
            + 8.0 * e * mean
            + (2.0 * (c2 - 3.0) - 3.0 * mean * mean) * mean * mean;
        [mean, var, skew, fourth / (var * var) - 3.0]
    }
}

distribution!(
    /// The generalized logistic distribution of type I, of shape `c > 0`.
    GenLogistic { c }
);

impl Kernel for GenLogistic {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let c = self.c;
        let ax = x.abs();
        let slope = if x < 0.0 { -c } else { -1.0 };
        c.ln() + slope * ax - (c + 1.0) * (-ax).exp().ln_1p()
    }
    fn below(&self, x: f64) -> f64 {
        self.log_below(x).exp()
    }
    fn log_below(&self, x: f64) -> f64 {
        // `ln(1 + exp(-x))`, without the overflow of the exponential.
        let soft = if x < 0.0 {
            x.exp().ln_1p() - x
        } else {
            (-x).exp().ln_1p()
        };
        if soft == 0.0 {
            return 0.0;
        }
        -self.c * soft
    }
    fn above(&self, x: f64) -> f64 {
        -self.log_below(x).exp_m1()
    }
    fn quantile(&self, q: f64) -> f64 {
        let t = -q.ln() / self.c;
        // Past 40, `exp(t) - 1` is `exp(t)`, which would overflow further on.
        if t > 40.0 { -t } else { -t.exp_m1().ln() }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -(-(-q).ln_1p() / self.c).exp_m1().ln()
    }
    fn summary(&self) -> [f64; 4] {
        let c = self.c;
        let var = PI * PI / 6.0 + zeta(2.0, c);
        [
            EULER + digamma(c),
            var,
            (-2.0 * zeta(3.0, c) + 2.0 * APERY) / var.powf(1.5),
            (PI.powi(4) / 15.0 + 6.0 * zeta(4.0, c)) / (var * var),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        let c = self.c;
        if c < 8e6 {
            -c.ln() + digamma(c + 1.0) + EULER + 1.0
        } else {
            1.0 / (2.0 * c) + EULER + 1.0
        }
    }
}

distribution!(
    /// The generalized Pareto distribution of a finite shape `c`.
    GenPareto { c }
);

impl Kernel for GenPareto {
    fn valid(&self) -> bool {
        self.c.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        let top = if self.c < 0.0 {
            -1.0 / self.c
        } else {
            f64::INFINITY
        };
        (0.0, top)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if self.c == 0.0 {
            -x
        } else {
            -xlog1py(self.c + 1.0, self.c * x) / self.c
        }
    }
    fn below(&self, x: f64) -> f64 {
        -inv_boxcox1p(-x, -self.c)
    }
    fn above(&self, x: f64) -> f64 {
        inv_boxcox(-x, -self.c)
    }
    fn log_above(&self, x: f64) -> f64 {
        if self.c == 0.0 {
            -x
        } else {
            -(self.c * x).ln_1p() / self.c
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        -boxcox1p(-q, -self.c)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -boxcox(q, -self.c)
    }
    fn summary(&self) -> [f64; 4] {
        let c = self.c;
        let mean = if c < 1.0 {
            1.0 / (1.0 - c)
        } else {
            f64::INFINITY
        };
        let var = if c < 0.5 {
            1.0 / (1.0 - c).powi(2) / (1.0 - 2.0 * c)
        } else {
            f64::NAN
        };
        let skew = if c < 1.0 / 3.0 {
            2.0 * (1.0 + c) * (1.0 - 2.0 * c).sqrt() / (1.0 - 3.0 * c)
        } else {
            f64::NAN
        };
        let kurtosis = if c < 0.25 {
            3.0 * (1.0 - 2.0 * c) * (2.0 * c * c + c + 3.0) / (1.0 - 3.0 * c) / (1.0 - 4.0 * c)
                - 3.0
        } else {
            f64::NAN
        };
        [mean, var, skew, kurtosis]
    }
    fn differential_entropy(&self) -> f64 {
        1.0 + self.c
    }
}

distribution!(
    /// The generalized exponential distribution of positive shapes `a`, `b` and `c`.
    GenExpon { a, b, c }
);

impl GenExpon {
    /// The logarithm of the upper tail.
    fn exponent(&self, x: f64) -> f64 {
        let (a, b, c) = (self.a, self.b, self.c);
        (-a - b) * x + b * -(-c * x).exp_m1() / c
    }

    /// The `x` where [`GenExpon::exponent`] is `log`.
    fn at(&self, log: f64) -> f64 {
        let (a, b, c) = (self.a, self.b, self.c);
        let s = a + b;
        let t = (b - c * log) / s;
        let w = lambertw_value(faer::c64::new(-b / s * (-t).exp(), 0.0), 0).re;
        let mut x = ((t + w) / c).max(0.0);
        // `t + w` cancels near 0: Newton's method on the logarithm of the tail restores it.
        for _ in 0..3 {
            let step = (self.exponent(x) - log) / (a + b * -(-c * x).exp_m1());
            if step.is_finite() {
                x = (x + step).max(0.0);
            }
        }
        x
    }
}

impl Kernel for GenExpon {
    fn valid(&self) -> bool {
        self.a > 0.0 && self.b > 0.0 && self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        (self.a + self.b * -(-self.c * x).exp_m1()) * self.exponent(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        (self.a + self.b * -(-self.c * x).exp_m1()).ln() + self.exponent(x)
    }
    fn below(&self, x: f64) -> f64 {
        -self.exponent(x).exp_m1()
    }
    fn above(&self, x: f64) -> f64 {
        self.exponent(x).exp()
    }
    fn quantile(&self, q: f64) -> f64 {
        self.at((-q).ln_1p())
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        self.at(q.ln())
    }
}

distribution!(
    /// The generalized extreme value distribution of a finite shape `c`.
    GenExtreme { c }
);

impl GenExtreme {
    /// `ln(-ln(cdf(x)))`.
    fn loglog(&self, x: f64) -> f64 {
        if self.c != 0.0 {
            (-self.c * x).ln_1p() / self.c
        } else {
            -x
        }
    }

    /// The `x` of the value `y` of the Gumbel distribution.
    fn bend(&self, y: f64) -> f64 {
        if self.c != 0.0 {
            -(-self.c * y).exp_m1() / self.c
        } else {
            y
        }
    }
}

impl Kernel for GenExtreme {
    fn valid(&self) -> bool {
        self.c.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        let c = self.c;
        let low = if c < 0.0 {
            1.0 / c.min(-f64::MIN_POSITIVE)
        } else {
            f64::NEG_INFINITY
        };
        let high = if c > 0.0 {
            1.0 / c.max(f64::MIN_POSITIVE)
        } else {
            f64::INFINITY
        };
        (low, high)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let c = self.c;
        if c == 1.0 && x == 1.0 {
            return 0.0;
        }
        let cx = if c != 0.0 { c * x } else { 0.0 };
        if cx == 1.0 || cx == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        let loglog = self.loglog(x);
        -loglog.exp() + loglog - (-cx).ln_1p()
    }
    fn below(&self, x: f64) -> f64 {
        self.log_below(x).exp()
    }
    fn log_below(&self, x: f64) -> f64 {
        -self.loglog(x).exp()
    }
    fn above(&self, x: f64) -> f64 {
        -self.log_below(x).exp_m1()
    }
    fn quantile(&self, q: f64) -> f64 {
        self.bend(-(-q.ln()).ln())
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        self.bend(-(-(-q).ln_1p()).ln())
    }
    fn summary(&self) -> [f64; 4] {
        let c = self.c;
        let [g1, g2, g3, g4] = [1.0, 2.0, 3.0, 4.0].map(|n| gamma(n * c + 1.0));
        let spread = if c.abs() < 1e-7 {
            (c * PI).powi(2) / 6.0
        } else {
            g2 - g1 * g1
        };
        let scaled_spread = if c.abs() >= 1e-7 {
            (gammaln(2.0 * c + 1.0) - 2.0 * gammaln(c + 1.0)).exp_m1() / (c * c)
        } else {
            PI * PI / 6.0
        };
        let eps = 1e-14_f64;
        let shift = if c.abs() >= eps {
            gammaln(c + 1.0).exp_m1() / c
        } else {
            -EULER
        };
        let mean = if c < -1.0 { f64::NAN } else { -shift };
        let var = if c < -0.5 {
            f64::NAN
        } else {
            g1 * g1 * scaled_spread
        };
        let skew = if c.abs() <= eps.powf(0.29) {
            12.0 * 6.0_f64.sqrt() * APERY / PI.powi(3)
        } else if c >= -1.0 / 3.0 {
            c.signum() * (-g3 + (g2 + 2.0 * spread) * g1) / spread.powf(1.5)
        } else {
            f64::NAN
        };
        let kurtosis = if c.abs() <= eps.powf(0.23) {
            12.0 / 5.0
        } else if c >= -0.25 {
            (g4 + (-4.0 * g3 + 3.0 * (g2 + spread) * g1) * g1) / (spread * spread) - 3.0
        } else {
            f64::NAN
        };
        [mean, var, skew, kurtosis]
    }
    fn differential_entropy(&self) -> f64 {
        EULER * (1.0 - self.c) + 1.0
    }
}

distribution!(
    /// The generalized gamma distribution: a gamma variable of shape `a > 0` to the power
    /// `1 / c`, for `c != 0`.
    GenGamma { a, c }
);

impl GenGamma {
    fn quantile_of(&self, q: f64, upper: bool) -> f64 {
        let y = if (self.c > 0.0) != upper {
            gammaincinv(self.a, q)
        } else {
            gammainccinv(self.a, q)
        };
        y.powf(1.0 / self.c)
    }
}

impl Kernel for GenGamma {
    fn valid(&self) -> bool {
        self.a > 0.0 && (self.c > 0.0 || self.c < 0.0)
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let (a, c) = (self.a, self.c);
        if x == 0.0 && c < 0.0 {
            return f64::NEG_INFINITY;
        }
        c.abs().ln() + xlogy(c * a - 1.0, x) - x.powf(c) - gammaln(a)
    }
    fn below(&self, x: f64) -> f64 {
        if self.c > 0.0 {
            gammainc(self.a, x.powf(self.c))
        } else {
            gammaincc(self.a, x.powf(self.c))
        }
    }
    fn above(&self, x: f64) -> f64 {
        if self.c > 0.0 {
            gammaincc(self.a, x.powf(self.c))
        } else {
            gammainc(self.a, x.powf(self.c))
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        self.quantile_of(q, false)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        self.quantile_of(q, true)
    }
    fn differential_entropy(&self) -> f64 {
        let (a, c) = (self.a, self.c);
        if a >= 200.0 {
            LN_SQRT_2PI + 0.5 - a.ln() / 2.0 - c.abs().ln() + 1.0 / a / 6.0 - a.powi(-3) / 90.0
                + (a.ln() - 1.0 / a / 2.0 - a.powi(-2) / 12.0 + a.powi(-4) / 120.0) / c
        } else {
            let psi = digamma(a);
            a * (1.0 - psi) + psi / c + gammaln(a) - c.abs().ln()
        }
    }
}

distribution!(
    /// The generalized half-logistic distribution of shape `c > 0`, up to `1 / c`.
    GenHalfLogistic { c }
);

impl Kernel for GenHalfLogistic {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0 / self.c)
    }
    fn density(&self, x: f64) -> f64 {
        let limit = 1.0 / self.c;
        let t = 1.0 - self.c * x;
        let low = t.powf(limit - 1.0);
        2.0 * low / (1.0 + low * t).powi(2)
    }
    fn below(&self, x: f64) -> f64 {
        let t = (1.0 - self.c * x).powf(1.0 / self.c);
        (1.0 - t) / (1.0 + t)
    }
    fn above(&self, x: f64) -> f64 {
        let t = (1.0 - self.c * x).powf(1.0 / self.c);
        2.0 * t / (1.0 + t)
    }
    fn quantile(&self, q: f64) -> f64 {
        (1.0 - ((1.0 - q) / (1.0 + q)).powf(self.c)) / self.c
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (1.0 - (q / (2.0 - q)).powf(self.c)) / self.c
    }
    fn differential_entropy(&self) -> f64 {
        2.0 - (2.0 * self.c + 1.0) * LN_2
    }
}

distribution!(
    /// The generalized normal distribution: the density proportional to `exp(-|x|^beta)`.
    GenNorm { beta }
);

impl Kernel for GenNorm {
    fn valid(&self) -> bool {
        self.beta > 0.0
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        (0.5 * self.beta).ln() - gammaln(1.0 / self.beta) - x.abs().powf(self.beta)
    }
    fn below(&self, x: f64) -> f64 {
        let tail = 0.5 * gammaincc(1.0 / self.beta, x.abs().powf(self.beta));
        if x > 0.0 { 1.0 - tail } else { tail }
    }
    fn above(&self, x: f64) -> f64 {
        self.below(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        if q == 0.5 {
            return 0.0;
        }
        let size = gammainccinv(1.0 / self.beta, 2.0 * q.min(1.0 - q)).powf(1.0 / self.beta);
        if q > 0.5 { size } else { -size }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        let b = self.beta;
        let [c1, c3, c5] = [1.0, 3.0, 5.0].map(|n| gammaln(n / b));
        [0.0, (c3 - c1).exp(), 0.0, (c5 + c1 - 2.0 * c3).exp() - 3.0]
    }
    fn differential_entropy(&self) -> f64 {
        let b = self.beta;
        1.0 / b - (0.5 * b).ln() + gammaln(1.0 / b)
    }
}

distribution!(
    /// The upper half of [`GenNorm`].
    HalfGenNorm { beta }
);

impl Kernel for HalfGenNorm {
    fn valid(&self) -> bool {
        self.beta > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        self.beta.ln() - gammaln(1.0 / self.beta) - x.powf(self.beta)
    }
    fn below(&self, x: f64) -> f64 {
        gammainc(1.0 / self.beta, x.powf(self.beta))
    }
    fn above(&self, x: f64) -> f64 {
        gammaincc(1.0 / self.beta, x.powf(self.beta))
    }
    fn quantile(&self, q: f64) -> f64 {
        gammaincinv(1.0 / self.beta, q).powf(1.0 / self.beta)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        gammainccinv(1.0 / self.beta, q).powf(1.0 / self.beta)
    }
    fn differential_entropy(&self) -> f64 {
        let b = self.beta;
        1.0 / b - b.ln() + gammaln(1.0 / b)
    }
}

distribution!(
    /// The Gompertz distribution of shape `c > 0`.
    Gompertz { c }
);

impl Kernel for Gompertz {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        self.c.ln() + x - self.c * x.exp_m1()
    }
    fn below(&self, x: f64) -> f64 {
        -(-self.c * x.exp_m1()).exp_m1()
    }
    fn above(&self, x: f64) -> f64 {
        (-self.c * x.exp_m1()).exp()
    }
    fn quantile(&self, q: f64) -> f64 {
        (-(-q).ln_1p() / self.c).ln_1p()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (-q.ln() / self.c).ln_1p()
    }
    fn differential_entropy(&self) -> f64 {
        1.0 - self.c.ln() - scaled_exp1(self.c) / self.c
    }
}

distribution!(
    /// The positive half of the Cauchy distribution.
    HalfCauchy
);

impl Kernel for HalfCauchy {
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        2.0 / PI / (1.0 + x * x)
    }
    fn log_density(&self, x: f64) -> f64 {
        (2.0 / PI).ln() - (x * x).ln_1p()
    }
    fn below(&self, x: f64) -> f64 {
        2.0 / PI * x.atan()
    }
    fn above(&self, x: f64) -> f64 {
        2.0 / PI * 1.0_f64.atan2(x)
    }
    fn quantile(&self, q: f64) -> f64 {
        (FRAC_PI_2 * q).tan()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        1.0 / (FRAC_PI_2 * q).tan()
    }
    fn summary(&self) -> [f64; 4] {
        [f64::INFINITY, f64::INFINITY, f64::NAN, f64::NAN]
    }
    fn differential_entropy(&self) -> f64 {
        (2.0 * PI).ln()
    }
}

distribution!(
    /// The positive half of the logistic distribution.
    HalfLogistic
);

impl Kernel for HalfLogistic {
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        LN_2 - x - 2.0 * (-x).exp().ln_1p()
    }
    fn below(&self, x: f64) -> f64 {
        (x / 2.0).tanh()
    }
    fn above(&self, x: f64) -> f64 {
        2.0 * expit(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        2.0 * q.atanh()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if q < 0.5 {
            -logit(0.5 * q)
        } else {
            2.0 * (1.0 - q).atanh()
        }
    }
    fn differential_entropy(&self) -> f64 {
        2.0 - LN_2
    }
}

distribution!(
    /// The hyperbolic secant distribution.
    HypSecant
);

impl Kernel for HypSecant {
    fn density(&self, x: f64) -> f64 {
        1.0 / (PI * x.cosh())
    }
    fn below(&self, x: f64) -> f64 {
        2.0 / PI * x.exp().atan()
    }
    fn above(&self, x: f64) -> f64 {
        2.0 / PI * (-x).exp().atan()
    }
    fn quantile(&self, q: f64) -> f64 {
        (FRAC_PI_2 * q).tan().ln()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -(FRAC_PI_2 * q).tan().ln()
    }
    fn summary(&self) -> [f64; 4] {
        [0.0, PI * PI / 4.0, 0.0, 2.0]
    }
    fn differential_entropy(&self) -> f64 {
        (2.0 * PI).ln()
    }
}

distribution!(
    /// The lognormal distribution of shape 1.
    Gibrat
);

impl Kernel for Gibrat {
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        let l = x.ln();
        -l * l / 2.0 - l - LN_SQRT_2PI
    }
    fn below(&self, x: f64) -> f64 {
        0.5 * erfc(-x.ln() / SQRT_2)
    }
    fn above(&self, x: f64) -> f64 {
        0.5 * erfc(x.ln() / SQRT_2)
    }
    fn quantile(&self, q: f64) -> f64 {
        ndtri(q).exp()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (-ndtri(q)).exp()
    }
    fn summary(&self) -> [f64; 4] {
        let e = std::f64::consts::E;
        [
            e.sqrt(),
            e * (e - 1.0),
            (e - 1.0).sqrt() * (2.0 + e),
            e.powi(4) + 2.0 * e.powi(3) + 3.0 * e.powi(2) - 6.0,
        ]
    }
    fn differential_entropy(&self) -> f64 {
        LN_SQRT_2PI + 0.5
    }
}
