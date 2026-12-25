//! Continuous distributions with closed forms, `invgauss` to `wrapcauchy`.
//!
//! The formulas follow `_continuous_distns.py` of SciPy (see THIRD_PARTY.md), in forms that keep
//! the digits of the tails where SciPy's subtract nearly equal numbers.

// `!(x > 0.0)` is how a NaN is turned down here.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::f64::consts::{FRAC_2_SQRT_PI, LN_2, PI, SQRT_2};

use super::Continuous;
use super::continuous::{Beta, EULER, LN_SQRT_2PI, Pareto, log_sum, norm_log_density};
use super::continuous_kernel::Kernel;
use super::elementary::{Burr, scaled_exp1};
use crate::special::{
    betainc, boxcox, boxcox1p, digamma, erf, erfc, erfcinv, erfcx, erfinv, gammainc, gammaincc,
    gammainccinv, gammaincinv, gammaln, log_ndtr, ndtr, ndtri, ndtri_exp, poch, polygamma, tklmbda,
    xlog1py, xlogy, zeta,
};

distribution!(
    /// The inverse Gaussian distribution of mean `mu > 0` and shape 1.
    InvGauss { mu }
);

impl InvGauss {
    /// The two normal scores of `x`, and `exp(2 / mu) * ndtr(-second)` without its overflow.
    fn parts(&self, x: f64) -> (f64, f64) {
        let root = x.sqrt();
        // Not as `(x / mu - 1) / root`, which is `inf / inf` at infinity.
        let first = root / self.mu - 1.0 / root;
        let second = root / self.mu + 1.0 / root;
        (
            first,
            0.5 * erfcx(second / SQRT_2) * (-0.5 * first * first).exp(),
        )
    }
}

impl Kernel for InvGauss {
    fn valid(&self) -> bool {
        self.mu > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x == 0.0 || x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        -LN_SQRT_2PI - 1.5 * x.ln() - (x / self.mu - 1.0).powi(2) / (2.0 * x)
    }
    fn below(&self, x: f64) -> f64 {
        let (first, reflected) = self.parts(x);
        ndtr(first) + reflected
    }
    fn log_below(&self, x: f64) -> f64 {
        let root = x.sqrt();
        let first = root / self.mu - 1.0 / root;
        if first > 0.0 {
            return (-self.above(x)).ln_1p();
        }
        if !(first < -1.0 && first > f64::NEG_INFINITY) {
            return self.below(x).ln();
        }
        // Both terms carry `exp(-first^2 / 2)`.
        let second = root / self.mu + 1.0 / root;
        -0.5 * first * first + (0.5 * (erfcx(-first / SQRT_2) + erfcx(second / SQRT_2))).ln()
    }
    fn above(&self, x: f64) -> f64 {
        let (first, reflected) = self.parts(x);
        if first > 0.0 && first < f64::INFINITY {
            return self.log_above(x).exp();
        }
        (ndtr(-first) - reflected).max(0.0)
    }
    fn log_above(&self, x: f64) -> f64 {
        let root = x.sqrt();
        let first = root / self.mu - 1.0 / root;
        if first < 0.0 {
            return (-self.below(x)).ln_1p();
        }
        if !(first > 0.0 && first < f64::INFINITY) {
            return self.above(x).ln();
        }
        // Both tails carry `exp(-first^2 / 2)`.
        let second = root / self.mu + 1.0 / root;
        -0.5 * first * first + (0.5 * (erfcx(first / SQRT_2) - erfcx(second / SQRT_2))).ln()
    }
    fn summary(&self) -> [f64; 4] {
        let mu = self.mu;
        [mu, mu.powi(3), 3.0 * mu.sqrt(), 15.0 * mu]
    }
    fn differential_entropy(&self) -> f64 {
        let r = 2.0 / self.mu;
        0.5 * (1.0 + (2.0 * PI).ln() + 3.0 * self.mu.ln()) - 1.5 * scaled_exp1(r) / r
    }
}

distribution!(
    /// The inverse Gaussian distribution of mean 1.
    Wald
);

const UNIT: InvGauss = InvGauss { mu: 1.0 };

impl Kernel for Wald {
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        UNIT.density(x)
    }
    fn log_density(&self, x: f64) -> f64 {
        UNIT.log_density(x)
    }
    fn below(&self, x: f64) -> f64 {
        UNIT.below(x)
    }
    fn log_below(&self, x: f64) -> f64 {
        UNIT.log_below(x)
    }
    fn above(&self, x: f64) -> f64 {
        UNIT.above(x)
    }
    fn log_above(&self, x: f64) -> f64 {
        UNIT.log_above(x)
    }
    fn summary(&self) -> [f64; 4] {
        UNIT.summary()
    }
    fn differential_entropy(&self) -> f64 {
        UNIT.differential_entropy()
    }
}

distribution!(
    /// The inverse of an inverse Gaussian variable of mean `mu > 0`.
    RecipInvGauss { mu }
);

impl RecipInvGauss {
    fn inverse(&self) -> InvGauss {
        InvGauss { mu: self.mu }
    }
}

impl Kernel for RecipInvGauss {
    fn valid(&self) -> bool {
        self.mu > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if !(x > 0.0) || x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        let mu = self.mu;
        -(1.0 - mu * x).powi(2) / (2.0 * x * mu * mu) - LN_SQRT_2PI - 0.5 * x.ln()
    }
    fn below(&self, x: f64) -> f64 {
        self.inverse().above(1.0 / x)
    }
    fn log_below(&self, x: f64) -> f64 {
        self.inverse().log_above(1.0 / x)
    }
    fn above(&self, x: f64) -> f64 {
        self.inverse().below(1.0 / x)
    }
}

distribution!(
    /// The inverse Weibull (Frechet) distribution of shape `c > 0`.
    InvWeibull { c }
);

impl Kernel for InvWeibull {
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
        let power = x.powf(-self.c);
        if power == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        self.c.ln() - xlogy(self.c + 1.0, x) - power
    }
    fn below(&self, x: f64) -> f64 {
        (-x.powf(-self.c)).exp()
    }
    fn log_below(&self, x: f64) -> f64 {
        -x.powf(-self.c)
    }
    fn above(&self, x: f64) -> f64 {
        -(-x.powf(-self.c)).exp_m1()
    }
    fn quantile(&self, q: f64) -> f64 {
        (-q.ln()).powf(-1.0 / self.c)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (-(-q).ln_1p()).powf(-1.0 / self.c)
    }
    fn differential_entropy(&self) -> f64 {
        1.0 + EULER + EULER / self.c - self.c.ln()
    }
}

distribution!(
    /// Johnson's bounded distribution: `a + b logit(x)` is standard normal.
    JohnsonSb { a, b }
);

impl JohnsonSb {
    fn score(&self, x: f64) -> f64 {
        self.a + self.b * (x.ln() - (-x).ln_1p())
    }
}

impl Kernel for JohnsonSb {
    fn valid(&self) -> bool {
        self.b > 0.0 && !self.a.is_nan()
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if !(x > 0.0 && x < 1.0) {
            return f64::NEG_INFINITY;
        }
        self.b.ln() - x.ln() - (-x).ln_1p() + norm_log_density(self.score(x))
    }
    fn below(&self, x: f64) -> f64 {
        ndtr(self.score(x))
    }
    fn above(&self, x: f64) -> f64 {
        ndtr(-self.score(x))
    }
    fn log_below(&self, x: f64) -> f64 {
        log_ndtr(self.score(x))
    }
    fn log_above(&self, x: f64) -> f64 {
        log_ndtr(-self.score(x))
    }
    fn quantile(&self, q: f64) -> f64 {
        crate::special::expit((ndtri(q) - self.a) / self.b)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        crate::special::expit((-ndtri(q) - self.a) / self.b)
    }
}

distribution!(
    /// Johnson's unbounded distribution: `a + b asinh(x)` is standard normal.
    JohnsonSu { a, b }
);

impl JohnsonSu {
    fn score(&self, x: f64) -> f64 {
        self.a + self.b * x.asinh()
    }
}

impl Kernel for JohnsonSu {
    fn valid(&self) -> bool {
        self.b > 0.0 && !self.a.is_nan()
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        self.b.ln() - 1.0_f64.hypot(x).ln() + norm_log_density(self.score(x))
    }
    fn below(&self, x: f64) -> f64 {
        ndtr(self.score(x))
    }
    fn above(&self, x: f64) -> f64 {
        ndtr(-self.score(x))
    }
    fn log_below(&self, x: f64) -> f64 {
        log_ndtr(self.score(x))
    }
    fn log_above(&self, x: f64) -> f64 {
        log_ndtr(-self.score(x))
    }
    fn quantile(&self, q: f64) -> f64 {
        ((ndtri(q) - self.a) / self.b).sinh()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        ((-ndtri(q) - self.a) / self.b).sinh()
    }
    fn summary(&self) -> [f64; 4] {
        let (a, b) = (self.a, self.b);
        let inverse = b.powi(-2);
        let w = inverse.exp();
        let spread = inverse.exp_m1();
        let r = a / b;
        let wide = 1.0 + w * (2.0 * r).cosh();
        let mean = -w.sqrt() * r.sinh();
        let var = 0.5 * spread * (w * (2.0 * r).cosh() + 1.0);
        let skew = -(w * spread).sqrt() * (3.0 * r.sinh() + w * (w + 2.0) * (3.0 * r).sinh())
            / (SQRT_2 * wide.powf(1.5));
        let t3 = w * w * (4.0 * r).cosh();
        let t4 = -3.0 + 3.0 * w.powi(2) + 2.0 * w.powi(3) + w.powi(4);
        let top = 3.0 + 6.0 * w + 4.0 * w * w * (w + 2.0) * (2.0 * r).cosh() + t3 * t4;
        [mean, var, skew, top / (2.0 * wide * wide) - 3.0]
    }
}

distribution!(
    /// The kappa distribution of three parameters, of shape `a > 0`.
    Kappa3 { a }
);

impl Kappa3 {
    /// `ln(a + x^a)`.
    fn log_sum(&self, x: f64) -> f64 {
        let power = x.powf(self.a);
        if power.is_finite() {
            (self.a + power).ln()
        } else {
            self.a * x.ln()
        }
    }

    /// The `x` whose distribution function has the logarithm `log`.
    fn at(&self, log: f64) -> f64 {
        let a = self.a;
        let t = -a * log;
        // `(a / expm1(t))^(1 / a)`, without the overflow of the exponential.
        if t > 1.0 {
            (a.ln() / a - t / a - (-(-t).exp_m1()).ln() / a).exp()
        } else {
            (a / t.exp_m1()).powf(1.0 / a)
        }
    }
}

impl Kernel for Kappa3 {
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
        if x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        self.a.ln() - (1.0 / self.a + 1.0) * self.log_sum(x)
    }
    fn below(&self, x: f64) -> f64 {
        self.log_below(x).exp()
    }
    fn log_below(&self, x: f64) -> f64 {
        let a = self.a;
        if x.powf(a) > a {
            -(a * x.powf(-a)).ln_1p() / a
        } else {
            x.ln() - self.log_sum(x) / a
        }
    }
    fn above(&self, x: f64) -> f64 {
        -self.log_below(x).exp_m1()
    }
    fn quantile(&self, q: f64) -> f64 {
        self.at(q.ln())
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        self.at((-q).ln_1p())
    }
}

distribution!(
    /// The kappa distribution of four parameters, with shapes `h` and `k`.
    Kappa4 { h, k }
);

impl Kappa4 {
    /// The `t` with `F = (1 - h t)^(1 / h)`: `(1 - k x)^(1 / k)`, or `exp(-x)` where `k = 0`.
    fn t(&self, x: f64) -> f64 {
        if self.k == 0.0 {
            (-x).exp()
        } else {
            ((-self.k * x).max(-1.0).ln_1p() / self.k).exp()
        }
    }

    /// The `x` of the `u` which is `t` above.
    fn at(&self, u: f64) -> f64 {
        if self.k == 0.0 {
            -u.ln()
        } else {
            -(self.k * u.ln()).exp_m1() / self.k
        }
    }

    /// The `x` whose distribution function has the logarithm `log`.
    fn invert(&self, log: f64) -> f64 {
        self.at(if self.h == 0.0 {
            -log
        } else {
            -(self.h * log).exp_m1() / self.h
        })
    }
}

impl Kernel for Kappa4 {
    fn valid(&self) -> bool {
        self.h.is_finite() && self.k.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        let (h, k) = (self.h, self.k);
        let low = if h > 0.0 {
            if k == 0.0 {
                h.ln()
            } else {
                -(-k * h.ln()).exp_m1() / k
            }
        } else if k < 0.0 {
            1.0 / k
        } else {
            f64::NEG_INFINITY
        };
        (low, if k > 0.0 { 1.0 / k } else { f64::INFINITY })
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let (h, k) = (self.h, self.k);
        let t = self.t(x);
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        // The slope of `t`, and that of the distribution function in `t`.
        let slope = if k == 0.0 {
            -x
        } else {
            xlog1py(1.0 / k - 1.0, (-k * x).max(-1.0))
        };
        let outer = if h == 0.0 {
            -t
        } else {
            xlog1py(1.0 / h - 1.0, (-h * t).max(-1.0))
        };
        if t == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        slope + outer
    }
    fn below(&self, x: f64) -> f64 {
        self.log_below(x).exp()
    }
    fn log_below(&self, x: f64) -> f64 {
        if self.h == 0.0 {
            -self.t(x)
        } else {
            (-self.h * self.t(x)).max(-1.0).ln_1p() / self.h
        }
    }
    fn above(&self, x: f64) -> f64 {
        -self.log_below(x).exp_m1()
    }
    fn quantile(&self, q: f64) -> f64 {
        self.invert(q.ln())
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        self.invert((-q).ln_1p())
    }
}

distribution!(
    /// The asymmetric Laplace distribution of asymmetry `kappa > 0`.
    LaplaceAsymmetric { kappa }
);

impl Kernel for LaplaceAsymmetric {
    fn valid(&self) -> bool {
        self.kappa > 0.0 && self.kappa.is_finite()
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let k = self.kappa;
        let slope = if x >= 0.0 { -k } else { 1.0 / k };
        x * slope - (k + 1.0 / k).ln()
    }
    fn below(&self, x: f64) -> f64 {
        let k = self.kappa;
        let both = k + 1.0 / k;
        if x >= 0.0 {
            1.0 - (-x * k).exp() * (1.0 / k / both)
        } else {
            (x / k).exp() * (k / both)
        }
    }
    fn above(&self, x: f64) -> f64 {
        let k = self.kappa;
        let both = k + 1.0 / k;
        if x >= 0.0 {
            (-x * k).exp() * (1.0 / k / both)
        } else {
            1.0 - (x / k).exp() * (k / both)
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        let k = self.kappa;
        let both = k + 1.0 / k;
        if q >= k / both {
            -((1.0 - q) * both * k).ln() / k
        } else {
            (q * both / k).ln() * k
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        let k = self.kappa;
        let both = k + 1.0 / k;
        if q <= 1.0 / k / both {
            -(q * both * k).ln() / k
        } else {
            ((1.0 - q) * both / k).ln() * k
        }
    }
    fn summary(&self) -> [f64; 4] {
        let k = self.kappa;
        let i = 1.0 / k;
        [
            i - k,
            i * i + k * k,
            2.0 * (1.0 - k.powi(6)) / (1.0 + k.powi(4)).powf(1.5),
            6.0 * (1.0 + k.powi(8)) / (1.0 + k.powi(4)).powi(2),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        1.0 + (self.kappa + 1.0 / self.kappa).ln()
    }
}

/// The density of the Levy distribution at `x >= 0`, in logarithms.
fn levy_log_density(x: f64) -> f64 {
    if x == 0.0 || x == f64::INFINITY {
        return f64::NEG_INFINITY;
    }
    -LN_SQRT_2PI - 1.5 * x.ln() - 0.5 / x
}

distribution!(
    /// The Levy distribution.
    Levy
);

impl Kernel for Levy {
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        levy_log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        levy_log_density(x)
    }
    fn below(&self, x: f64) -> f64 {
        erfc((0.5 / x).sqrt())
    }
    fn above(&self, x: f64) -> f64 {
        erf((0.5 / x).sqrt())
    }
    fn quantile(&self, q: f64) -> f64 {
        ndtri(q / 2.0).powi(-2)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        0.5 / erfinv(q).powi(2)
    }
    fn summary(&self) -> [f64; 4] {
        [f64::INFINITY, f64::INFINITY, f64::NAN, f64::NAN]
    }
}

distribution!(
    /// [`Levy`] mirrored to the negative side.
    LevyL
);

impl Kernel for LevyL {
    fn bounds(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, 0.0)
    }
    fn density(&self, x: f64) -> f64 {
        levy_log_density(x.abs()).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        levy_log_density(x.abs())
    }
    fn below(&self, x: f64) -> f64 {
        Levy.above(x.abs())
    }
    fn above(&self, x: f64) -> f64 {
        Levy.below(x.abs())
    }
    fn quantile(&self, q: f64) -> f64 {
        -Levy.upper_quantile(q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -Levy.quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        Levy.summary()
    }
}

distribution!(
    /// The logarithm of a gamma variable of shape `c > 0`.
    LogGamma { c }
);

impl Kernel for LogGamma {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let e = x.exp();
        if x.is_infinite() || e == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        self.c * x - e - gammaln(self.c)
    }
    fn below(&self, x: f64) -> f64 {
        if x < f64::MIN_POSITIVE.ln() {
            (self.c * x - gammaln(self.c + 1.0)).exp()
        } else {
            gammainc(self.c, x.exp())
        }
    }
    fn above(&self, x: f64) -> f64 {
        if x < f64::MIN_POSITIVE.ln() {
            -(self.c * x - gammaln(self.c + 1.0)).exp_m1()
        } else {
            gammaincc(self.c, x.exp())
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        let g = gammaincinv(self.c, q);
        if g < f64::MIN_POSITIVE {
            (q.ln() + gammaln(self.c + 1.0)) / self.c
        } else {
            g.ln()
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        let g = gammainccinv(self.c, q);
        if g < f64::MIN_POSITIVE {
            ((-q).ln_1p() + gammaln(self.c + 1.0)) / self.c
        } else {
            g.ln()
        }
    }
    fn summary(&self) -> [f64; 4] {
        let c = self.c;
        let var = polygamma(1.0, c);
        [
            digamma(c),
            var,
            polygamma(2.0, c) / var.powf(1.5),
            polygamma(3.0, c) / (var * var),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        let c = self.c;
        if c >= 45.0 {
            LN_SQRT_2PI + 0.5 - 0.5 * c.ln() + 1.0 / c / 6.0 - c.powi(-3) / 90.0
                + c.powi(-5) / 210.0
        } else {
            gammaln(c) - c * digamma(c) + c
        }
    }
}

distribution!(
    /// The log-Laplace distribution of shape `c > 0`.
    LogLaplace { c }
);

impl Kernel for LogLaplace {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        let c = if x < 1.0 { self.c } else { -self.c };
        self.c / 2.0 * x.powf(c - 1.0)
    }
    fn log_density(&self, x: f64) -> f64 {
        let c = if x < 1.0 { self.c } else { -self.c };
        (self.c / 2.0).ln() + xlogy(c - 1.0, x)
    }
    fn below(&self, x: f64) -> f64 {
        if x < 1.0 {
            0.5 * x.powf(self.c)
        } else {
            1.0 - 0.5 * x.powf(-self.c)
        }
    }
    fn above(&self, x: f64) -> f64 {
        if x < 1.0 {
            1.0 - 0.5 * x.powf(self.c)
        } else {
            0.5 * x.powf(-self.c)
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        if q < 0.5 {
            (2.0 * q).powf(1.0 / self.c)
        } else {
            (2.0 * (1.0 - q)).powf(-1.0 / self.c)
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if q > 0.5 {
            (2.0 * (1.0 - q)).powf(1.0 / self.c)
        } else {
            (2.0 * q).powf(-1.0 / self.c)
        }
    }
    fn differential_entropy(&self) -> f64 {
        (2.0 / self.c).ln() + 1.0
    }
}

distribution!(
    /// The Lomax (Pareto type II) distribution of shape `c > 0`.
    Lomax { c }
);

impl Kernel for Lomax {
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
        self.c.ln() - (self.c + 1.0) * x.ln_1p()
    }
    fn below(&self, x: f64) -> f64 {
        -(-self.c * x.ln_1p()).exp_m1()
    }
    fn above(&self, x: f64) -> f64 {
        (-self.c * x.ln_1p()).exp()
    }
    fn log_above(&self, x: f64) -> f64 {
        -self.c * x.ln_1p()
    }
    fn quantile(&self, q: f64) -> f64 {
        (-(-q).ln_1p() / self.c).exp_m1()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (-q.ln() / self.c).exp_m1()
    }
    fn summary(&self) -> [f64; 4] {
        let mut summary = Kernel::summary(&Pareto { b: self.c });
        summary[0] -= 1.0;
        summary
    }
    fn differential_entropy(&self) -> f64 {
        1.0 + 1.0 / self.c - self.c.ln()
    }
}

distribution!(
    /// The distribution of the speed of a gas molecule.
    Maxwell
);

impl Kernel for Maxwell {
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x == 0.0 || x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        (2.0 / PI).ln() / 2.0 + 2.0 * x.ln() - 0.5 * x * x
    }
    fn below(&self, x: f64) -> f64 {
        gammainc(1.5, x * x / 2.0)
    }
    fn above(&self, x: f64) -> f64 {
        gammaincc(1.5, x * x / 2.0)
    }
    fn quantile(&self, q: f64) -> f64 {
        (2.0 * gammaincinv(1.5, q)).sqrt()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (2.0 * gammainccinv(1.5, q)).sqrt()
    }
    fn summary(&self) -> [f64; 4] {
        let v = 3.0 * PI - 8.0;
        [
            2.0 * (2.0 / PI).sqrt(),
            3.0 - 8.0 / PI,
            SQRT_2 * (32.0 - 10.0 * PI) / v.powf(1.5),
            (-12.0 * PI * PI + 160.0 * PI - 384.0) / (v * v),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        EULER + LN_SQRT_2PI - 0.5
    }
}

distribution!(
    /// Mielke's beta-kappa distribution of shapes `k > 0` and `s > 0`: the Burr distribution of
    /// type III with `c = s` and `d = k / s`.
    Mielke { k, s }
);

impl Mielke {
    fn burr(&self) -> Burr {
        Burr {
            c: self.s,
            d: self.k / self.s,
        }
    }
}

impl Kernel for Mielke {
    fn valid(&self) -> bool {
        self.k > 0.0 && self.s > 0.0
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
}

distribution!(
    /// Moyal's distribution.
    Moyal
);

impl Kernel for Moyal {
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let e = (-x).exp();
        if x.is_infinite() || e == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        -0.5 * (x + e) - LN_SQRT_2PI
    }
    fn below(&self, x: f64) -> f64 {
        erfc((-0.5 * x).exp() / SQRT_2)
    }
    fn above(&self, x: f64) -> f64 {
        erf((-0.5 * x).exp() / SQRT_2)
    }
    fn quantile(&self, q: f64) -> f64 {
        -(2.0 * erfcinv(q).powi(2)).ln()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if q < f64::MIN_POSITIVE {
            // `erfinv(q)` is `q sqrt(pi) / 2`, whose square underflows.
            return -LN_2 - 2.0 * (q.ln() - FRAC_2_SQRT_PI.ln());
        }
        -LN_2 - 2.0 * erfinv(q).ln()
    }
    fn summary(&self) -> [f64; 4] {
        [
            LN_2 + EULER,
            PI * PI / 2.0,
            28.0 * SQRT_2 * zeta(3.0, 1.0) / PI.powi(3),
            4.0,
        ]
    }
}

distribution!(
    /// Nakagami's distribution of shape `nu > 0`.
    Nakagami { nu }
);

impl Kernel for Nakagami {
    fn valid(&self) -> bool {
        self.nu > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let nu = self.nu;
        if x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        LN_2 + xlogy(nu, nu) - gammaln(nu) + xlogy(2.0 * nu - 1.0, x) - nu * x * x
    }
    fn below(&self, x: f64) -> f64 {
        gammainc(self.nu, self.nu * x * x)
    }
    fn above(&self, x: f64) -> f64 {
        gammaincc(self.nu, self.nu * x * x)
    }
    fn quantile(&self, q: f64) -> f64 {
        (gammaincinv(self.nu, q) / self.nu).sqrt()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (gammainccinv(self.nu, q) / self.nu).sqrt()
    }
    fn summary(&self) -> [f64; 4] {
        let nu = self.nu;
        let mu = poch(nu, 0.5) / nu.sqrt();
        let var = 1.0 - mu * mu;
        let skew = mu * (1.0 - 4.0 * nu * var) / 2.0 / nu / var.powf(1.5);
        let top = -6.0 * mu.powi(4) * nu + (8.0 * nu - 2.0) * mu * mu - 2.0 * nu + 1.0;
        [mu, var, skew, top / (nu * var * var)]
    }
    fn differential_entropy(&self) -> f64 {
        let nu = self.nu;
        let scale = -0.5 * nu.ln() - LN_2;
        if nu > 50000.0 {
            scale + LN_SQRT_2PI + 0.5 - 1.0 / (12.0 * nu)
        } else {
            gammaln(nu) + (nu - (nu - 0.5) * digamma(nu)) + scale
        }
    }
}

distribution!(
    /// The density `a x^(a - 1)` on `[0, 1]`, for `a > 0`.
    PowerLaw { a }
);

impl Kernel for PowerLaw {
    fn valid(&self) -> bool {
        self.a > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        self.a * x.powf(self.a - 1.0)
    }
    fn log_density(&self, x: f64) -> f64 {
        self.a.ln() + xlogy(self.a - 1.0, x)
    }
    fn below(&self, x: f64) -> f64 {
        x.powf(self.a)
    }
    fn log_below(&self, x: f64) -> f64 {
        self.a * x.ln()
    }
    fn above(&self, x: f64) -> f64 {
        -(self.a * x.ln()).exp_m1()
    }
    fn quantile(&self, q: f64) -> f64 {
        q.powf(1.0 / self.a)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        ((-q).ln_1p() / self.a).exp()
    }
    fn summary(&self) -> [f64; 4] {
        let a = self.a;
        [
            a / (a + 1.0),
            a / (a + 2.0) / (a + 1.0).powi(2),
            -2.0 * ((a - 1.0) / (a + 3.0)) * ((a + 2.0) / a).sqrt(),
            6.0 * (((a - 1.0) * a - 6.0) * a + 2.0) / (a * (a + 3.0) * (a + 4.0)),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        1.0 - 1.0 / self.a - self.a.ln()
    }
}

distribution!(
    /// The power lognormal distribution of shapes `c > 0` and `s > 0`.
    PowerLogNorm { c, s }
);

impl PowerLogNorm {
    /// The `x` whose upper tail has the logarithm `log`.
    fn at(&self, log: f64) -> f64 {
        (-self.s * ndtri_exp(log / self.c)).exp()
    }
}

impl Kernel for PowerLogNorm {
    fn valid(&self) -> bool {
        self.c > 0.0 && self.s > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x == 0.0 || x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        let z = x.ln() / self.s;
        self.c.ln() - x.ln() - self.s.ln() + norm_log_density(z) + log_ndtr(-z) * (self.c - 1.0)
    }
    fn below(&self, x: f64) -> f64 {
        -self.log_above(x).exp_m1()
    }
    fn above(&self, x: f64) -> f64 {
        self.log_above(x).exp()
    }
    fn log_above(&self, x: f64) -> f64 {
        log_ndtr(-x.ln() / self.s) * self.c
    }
    fn quantile(&self, q: f64) -> f64 {
        self.at((-q).ln_1p())
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        self.at(q.ln())
    }
}

distribution!(
    /// The power normal distribution of shape `c > 0`.
    PowerNorm { c }
);

impl Kernel for PowerNorm {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        self.c.ln() + norm_log_density(x) + (self.c - 1.0) * log_ndtr(-x)
    }
    fn below(&self, x: f64) -> f64 {
        -self.log_above(x).exp_m1()
    }
    fn above(&self, x: f64) -> f64 {
        self.log_above(x).exp()
    }
    fn log_above(&self, x: f64) -> f64 {
        self.c * log_ndtr(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        -ndtri_exp((-q).ln_1p() / self.c)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -ndtri_exp(q.ln() / self.c)
    }
}

distribution!(
    /// The density proportional to `(1 - x^2)^(c / 2 - 1)` on `[-1, 1]`, for `c > 0`.
    RDist { c }
);

impl RDist {
    /// The beta distribution of `(x + 1) / 2`.
    fn beta(&self) -> Beta {
        Beta {
            a: self.c / 2.0,
            b: self.c / 2.0,
        }
    }
}

impl Kernel for RDist {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (-1.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        0.5 * self.beta().pdf((x + 1.0) / 2.0)
    }
    fn log_density(&self, x: f64) -> f64 {
        self.beta().logpdf((x + 1.0) / 2.0) - LN_2
    }
    fn below(&self, x: f64) -> f64 {
        self.beta().cdf((x + 1.0) / 2.0)
    }
    fn above(&self, x: f64) -> f64 {
        self.below(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        2.0 * self.beta().ppf(q) - 1.0
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.quantile(q)
    }
}

distribution!(
    /// Wigner's semicircle on `[-1, 1]`.
    Semicircular
);

impl Kernel for Semicircular {
    fn bounds(&self) -> (f64, f64) {
        (-1.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        2.0 / PI * ((1.0 - x) * (1.0 + x)).sqrt()
    }
    fn log_density(&self, x: f64) -> f64 {
        (2.0 / PI).ln() + 0.5 * (-x * x).ln_1p()
    }
    fn below(&self, x: f64) -> f64 {
        betainc(1.5, 1.5, (1.0 + x) / 2.0)
    }
    fn above(&self, x: f64) -> f64 {
        self.below(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        RDist { c: 3.0 }.quantile(q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        [0.0, 0.25, 0.0, -1.0]
    }
    fn differential_entropy(&self) -> f64 {
        0.644_729_885_849_400_2
    }
}

distribution!(
    /// The skewed Cauchy distribution of skewness `a` between -1 and 1.
    SkewCauchy { a }
);

impl SkewCauchy {
    fn mirror(&self) -> Self {
        SkewCauchy { a: -self.a }
    }
}

impl Kernel for SkewCauchy {
    fn valid(&self) -> bool {
        self.a.abs() < 1.0
    }
    fn density(&self, x: f64) -> f64 {
        let width = if x > 0.0 { 1.0 + self.a } else { 1.0 - self.a };
        1.0 / (PI * ((x / width).powi(2) + 1.0))
    }
    fn below(&self, x: f64) -> f64 {
        let a = self.a;
        if x <= 0.0 {
            (1.0 - a) / PI * (1.0 - a).atan2(-x)
        } else {
            1.0 - (1.0 + a) / PI * (1.0 + a).atan2(x)
        }
    }
    fn above(&self, x: f64) -> f64 {
        self.mirror().below(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        let a = self.a;
        if q < (1.0 - a) / 2.0 {
            -(1.0 - a) / (PI * q / (1.0 - a)).tan()
        } else if q == 1.0 {
            f64::INFINITY
        } else {
            (1.0 + a) / (PI * (1.0 - q) / (1.0 + a)).tan()
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.mirror().quantile(q)
    }
}

distribution!(
    /// The wrapped Cauchy distribution on the circle, of concentration `c` between 0 and 1.
    WrapCauchy { c }
);

impl Kernel for WrapCauchy {
    fn valid(&self) -> bool {
        self.c > 0.0 && self.c < 1.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, 2.0 * PI)
    }
    fn density(&self, x: f64) -> f64 {
        let c = self.c;
        let sine = (x / 2.0).sin();
        (1.0 - c) * (1.0 + c) / (2.0 * PI * ((1.0 - c).powi(2) + 4.0 * c * sine * sine))
    }
    fn below(&self, x: f64) -> f64 {
        let (sine, cosine) = (x / 2.0).sin_cos();
        ((1.0 + self.c) * sine).atan2((1.0 - self.c) * cosine) / PI
    }
    fn above(&self, x: f64) -> f64 {
        self.below(2.0 * PI - x)
    }
    fn quantile(&self, q: f64) -> f64 {
        let (sine, cosine) = (PI * q).sin_cos();
        2.0 * ((1.0 - self.c) * sine).atan2((1.0 + self.c) * cosine)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        2.0 * PI - self.quantile(q)
    }
    fn differential_entropy(&self) -> f64 {
        (2.0 * PI * (1.0 - self.c) * (1.0 + self.c)).ln()
    }
}

/// `ln |exp(t) - 1|`.
fn ln_abs_expm1(t: f64) -> f64 {
    if t > 0.0 {
        t + (-(-t).exp_m1()).ln()
    } else {
        (-t.exp_m1()).ln()
    }
}

distribution!(
    /// The exponential distribution cut off at `b > 0`.
    TruncExpon { b }
);

impl Kernel for TruncExpon {
    fn valid(&self) -> bool {
        self.b > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, self.b)
    }
    fn density(&self, x: f64) -> f64 {
        (-x).exp() / -(-self.b).exp_m1()
    }
    fn log_density(&self, x: f64) -> f64 {
        -x - (-(-self.b).exp_m1()).ln()
    }
    fn below(&self, x: f64) -> f64 {
        (-x).exp_m1() / (-self.b).exp_m1()
    }
    fn above(&self, x: f64) -> f64 {
        (-x).exp() * (x - self.b).exp_m1() / (-self.b).exp_m1()
    }
    fn quantile(&self, q: f64) -> f64 {
        -(q * (-self.b).exp_m1()).ln_1p()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -((-self.b).exp() - q * (-self.b).exp_m1()).ln()
    }
    fn differential_entropy(&self) -> f64 {
        let b = self.b;
        let tail = (-b).exp();
        let rest = -(-b).exp_m1();
        let shift = if tail == 0.0 {
            1.0 - b
        } else {
            (tail + b - 1.0) / -rest
        };
        b + rest.ln() + shift
    }
}

distribution!(
    /// Pareto's distribution of exponent `b != 0` cut off at `c > 1`.
    TruncPareto { b, c }
);

impl TruncPareto {
    /// `ln |1 - c^-b|`.
    fn log_whole(&self) -> f64 {
        ln_abs_expm1(-self.b * self.c.ln())
    }

    /// The `x` with `x^-b = keep + more * c^-b`, where `keep + more = 1`.
    fn at(&self, keep: f64, more: f64, rest: f64) -> f64 {
        let log = -self.b * self.c.ln();
        // As a logarithm of 1 plus a small number, unless the sum is well below 1 or above it.
        let less = rest * log.exp_m1();
        let power = if log <= 0.0 && less > -0.5 {
            less.ln_1p()
        } else {
            log_sum(keep.ln(), more.ln() + log)
        };
        (-power / self.b).exp()
    }
}

impl Kernel for TruncPareto {
    fn valid(&self) -> bool {
        self.b != 0.0 && self.b.is_finite() && self.c > 1.0
    }
    fn bounds(&self) -> (f64, f64) {
        (1.0, self.c)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        if x == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        self.b.abs().ln() - (self.b + 1.0) * x.ln() - self.log_whole()
    }
    fn below(&self, x: f64) -> f64 {
        self.log_below(x).exp()
    }
    fn log_below(&self, x: f64) -> f64 {
        ln_abs_expm1(-self.b * x.ln()) - self.log_whole()
    }
    fn above(&self, x: f64) -> f64 {
        self.log_above(x).exp()
    }
    fn log_above(&self, x: f64) -> f64 {
        -self.b * x.ln() + ln_abs_expm1(-self.b * (self.c / x).ln()) - self.log_whole()
    }
    fn quantile(&self, q: f64) -> f64 {
        self.at(1.0 - q, q, q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        self.at(q, 1.0 - q, 1.0 - q)
    }
    fn differential_entropy(&self) -> f64 {
        let (b, c) = (self.b, self.c);
        let over = (b * c.ln()).exp_m1();
        -(b.abs().ln() - self.log_whole() + (b + 1.0) * (c.ln() / over - 1.0 / b))
    }
}

distribution!(
    /// The Weibull distribution of shape `c > 0` cut off below `a >= 0` and above `b > a`.
    TruncWeibullMin { c, a, b }
);

impl TruncWeibullMin {
    /// `a^c`, and `exp(a^c - b^c) - 1`, which is minus the mass over that above `a`.
    fn ends(&self) -> (f64, f64) {
        let low = self.a.powf(self.c);
        (low, (low - self.b.powf(self.c)).exp_m1())
    }
}

impl Kernel for TruncWeibullMin {
    fn valid(&self) -> bool {
        self.a >= 0.0 && self.b > self.a && self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (self.a, self.b)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let (low, mass) = self.ends();
        let power = x.powf(self.c);
        if power == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        self.c.ln() + xlogy(self.c - 1.0, x) - (power - low) - (-mass).ln()
    }
    fn below(&self, x: f64) -> f64 {
        let (low, mass) = self.ends();
        (low - x.powf(self.c)).exp_m1() / mass
    }
    fn above(&self, x: f64) -> f64 {
        let (low, mass) = self.ends();
        let power = x.powf(self.c);
        if power == f64::INFINITY {
            return 0.0;
        }
        (low - power).exp() * (power - self.b.powf(self.c)).exp_m1() / mass
    }
    fn quantile(&self, q: f64) -> f64 {
        let (low, mass) = self.ends();
        (low - (q * mass).ln_1p()).powf(1.0 / self.c)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        let (low, mass) = self.ends();
        // `1 + (1 - q) mass`, without the difference from 1 that would lose a small `q`.
        let kept = (low - self.b.powf(self.c)).exp();
        (low - (kept - q * mass).ln()).powf(1.0 / self.c)
    }
}

distribution!(
    /// The triangular distribution on `[0, 1]` of mode `c`.
    Triang { c }
);

impl Kernel for Triang {
    fn valid(&self) -> bool {
        self.c >= 0.0 && self.c <= 1.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        let c = self.c;
        if x < c {
            2.0 * x / c
        } else if c != 1.0 {
            2.0 * (1.0 - x) / (1.0 - c)
        } else {
            2.0 * x
        }
    }
    fn below(&self, x: f64) -> f64 {
        let c = self.c;
        if x < c {
            x * x / c
        } else if c != 1.0 {
            1.0 - (1.0 - x).powi(2) / (1.0 - c)
        } else {
            x * x
        }
    }
    fn above(&self, x: f64) -> f64 {
        Triang { c: 1.0 - self.c }.below(1.0 - x)
    }
    fn quantile(&self, q: f64) -> f64 {
        let c = self.c;
        if q < c {
            (c * q).sqrt()
        } else {
            1.0 - ((1.0 - c) * (1.0 - q)).sqrt()
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        let c = self.c;
        if q < 1.0 - c {
            1.0 - ((1.0 - c) * q).sqrt()
        } else {
            (c * (1.0 - q)).sqrt()
        }
    }
    fn summary(&self) -> [f64; 4] {
        let c = self.c;
        let s = 1.0 - c + c * c;
        [
            (c + 1.0) / 3.0,
            s / 18.0,
            SQRT_2 * (2.0 * c - 1.0) * (c + 1.0) * (c - 2.0) / (5.0 * s.powf(1.5)),
            -3.0 / 5.0,
        ]
    }
    fn differential_entropy(&self) -> f64 {
        0.5 - LN_2
    }
}

distribution!(
    /// The trapezoidal distribution on `[0, 1]`, flat from `c` to `d`.
    Trapezoid { c, d }
);

impl Trapezoid {
    fn mirror(&self) -> Self {
        Trapezoid {
            c: 1.0 - self.d,
            d: 1.0 - self.c,
        }
    }
}

impl Kernel for Trapezoid {
    fn valid(&self) -> bool {
        0.0 <= self.c && self.c <= self.d && self.d <= 1.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        let (c, d) = (self.c, self.d);
        let top = 2.0 / (d - c + 1.0);
        if x < c {
            top * x / c
        } else if x <= d {
            top
        } else {
            top * (1.0 - x) / (1.0 - d)
        }
    }
    fn below(&self, x: f64) -> f64 {
        let (c, d) = (self.c, self.d);
        let width = d - c + 1.0;
        if x < c {
            x * x / c / width
        } else if x <= d {
            (c + 2.0 * (x - c)) / width
        } else {
            1.0 - (1.0 - x).powi(2) / width / (1.0 - d)
        }
    }
    fn above(&self, x: f64) -> f64 {
        self.mirror().below(1.0 - x)
    }
    fn quantile(&self, q: f64) -> f64 {
        let (c, d) = (self.c, self.d);
        let width = d - c + 1.0;
        if q < self.below(c) {
            (q * c * width).sqrt()
        } else if q <= self.below(d) {
            0.5 * q * width + 0.5 * c
        } else {
            // `1 - sqrt((1 - q) width (1 - d))`, without its cancellation near 0.
            -(0.5 * ((-q).ln_1p() + (d - c).ln_1p() + (-d).ln_1p())).exp_m1()
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        1.0 - self.mirror().quantile(q)
    }
    fn differential_entropy(&self) -> f64 {
        let (c, d) = (self.c, self.d);
        0.5 * (1.0 - d + c) / (1.0 + d - c) + (0.5 * (1.0 + d - c)).ln()
    }
}

/// A quotient of two polynomials, the coefficients from the constant up.
fn rational(p: &[f64; 5], q: &[f64; 5], x: f64) -> f64 {
    let value = |c: &[f64; 5]| c.iter().rev().fold(0.0, |sum, &c| sum * x + c);
    value(p) / value(q)
}

/// The variance and excess kurtosis of [`TukeyLambda`], by SciPy's Pade approximants near 0.
fn tukey_moments(l: f64) -> (f64, f64) {
    use crate::special::beta;
    let var = if l < -0.5 {
        f64::NAN
    } else if l == -0.5 {
        f64::INFINITY
    } else if l.abs() < 0.075 {
        rational(
            &[
                3.289_868_133_696_453,
                0.730_612_509_887_112_7,
                -0.537_074_280_635_467_4,
                0.172_920_462_900_401_9,
                -0.023_711_462_846_281_87,
            ],
            &[
                1.0,
                3.683_605_511_659_861,
                4.184_152_498_888_124,
                1.766_092_674_737_727_5,
                0.264_398_931_116_846_5,
            ],
            l,
        )
    } else {
        2.0 / (l * l) * (1.0 / (1.0 + 2.0 * l) - beta(l + 1.0, l + 1.0))
    };
    let kurtosis = if l < -0.25 {
        f64::NAN
    } else if l == -0.25 {
        f64::INFINITY
    } else if l.abs() < 0.055 {
        rational(
            &[
                1.2,
                -5.853_465_139_719_495,
                -22.653_447_381_131_077,
                0.206_011_843_834_068_15,
                4.597_963_022_627_89,
            ],
            &[
                1.0,
                7.171_149_192_233_599,
                12.966_630_943_618_42,
                0.430_752_352_478_530_05,
                -2.789_746_758_009_912,
            ],
            l,
        )
    } else {
        let top = 1.0 / (4.0 * l + 1.0) - 4.0 * beta(3.0 * l + 1.0, l + 1.0)
            + 3.0 * beta(2.0 * l + 1.0, 2.0 * l + 1.0);
        let bottom = 2.0 * (1.0 / (2.0 * l + 1.0) - beta(l + 1.0, l + 1.0)).powi(2);
        top / bottom - 3.0
    };
    (var, kurtosis)
}

distribution!(
    /// Tukey's lambda distribution, whose quantile is `(q^lam - (1 - q)^lam) / lam`.
    TukeyLambda { lam }
);

impl Kernel for TukeyLambda {
    fn valid(&self) -> bool {
        self.lam.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        let top = if self.lam > 0.0 {
            1.0 / self.lam
        } else {
            f64::INFINITY
        };
        (-top, top)
    }
    fn density(&self, x: f64) -> f64 {
        let lam = self.lam;
        if x.is_infinite() || lam > 0.0 && x.abs() >= 1.0 / lam {
            return 0.0;
        }
        let (p, q) = (tklmbda(x, lam), tklmbda(-x, lam));
        1.0 / (p.powf(lam - 1.0) + q.powf(lam - 1.0))
    }
    fn below(&self, x: f64) -> f64 {
        tklmbda(x, self.lam)
    }
    fn above(&self, x: f64) -> f64 {
        tklmbda(-x, self.lam)
    }
    fn quantile(&self, q: f64) -> f64 {
        boxcox(q, self.lam) - boxcox1p(-q, self.lam)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        let (var, kurtosis) = tukey_moments(self.lam);
        [0.0, var, 0.0, kurtosis]
    }
}

distribution!(
    /// The density proportional to `1 / x` from `a > 0` to `b > a`.
    Reciprocal { a, b }
);

impl Reciprocal {
    fn width(&self) -> f64 {
        self.b.ln() - self.a.ln()
    }
}

impl Kernel for Reciprocal {
    fn valid(&self) -> bool {
        self.a > 0.0 && self.b > self.a
    }
    fn bounds(&self) -> (f64, f64) {
        (self.a, self.b)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        -x.ln() - self.width().ln()
    }
    fn below(&self, x: f64) -> f64 {
        (x.ln() - self.a.ln()) / self.width()
    }
    fn above(&self, x: f64) -> f64 {
        (self.b.ln() - x.ln()) / self.width()
    }
    fn quantile(&self, q: f64) -> f64 {
        (self.a.ln() + q * self.width()).exp()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (self.b.ln() - q * self.width()).exp()
    }
    fn differential_entropy(&self) -> f64 {
        0.5 * (self.a.ln() + self.b.ln()) + self.width().ln()
    }
}
