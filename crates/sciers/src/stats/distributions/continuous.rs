//! The continuous distributions, in their standard form.
//!
//! The formulas, and where they give way to asymptotic ones, follow `_continuous_distns.py` of
//! SciPy (see THIRD_PARTY.md).

use std::f64::consts::{FRAC_2_PI, LN_2, PI, SQRT_2};

use std::sync::LazyLock;

use super::continuous_kernel::Kernel;
use crate::integrate::gauss_legendre;
use crate::special::{
    beta, beta_prefix, betainc, betaincc, betainccinv, betaincinv, betaln, digamma, erf, erfinv,
    expit, fdtr, fdtrc, fdtri, gamma, gamma_prefix, gammainc, gammaincc, gammainccinv, gammaincinv,
    gammaln, log_expit, log_ndtr, logit, ndtr, ndtri, ndtri_exp, poch, stdtr, stdtrit, xlog1py,
    xlogy,
};

const EULER: f64 = 0.577_215_664_901_532_9;
/// `zeta(3)`
const APERY: f64 = 1.202_056_903_159_594_2;
/// `ln(sqrt(2 pi))`
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

/// `direct`, unless it has lost digits or is not a number: then the exponential of `log`.
fn or_exp(direct: f64, log: impl Fn() -> f64) -> f64 {
    if direct.is_finite() && direct > 1e-290 {
        direct
    } else {
        log().exp()
    }
}

/// The logarithm of `density`, unless that is out of range: then `log`.
fn or_ln(density: f64, log: impl Fn() -> f64) -> f64 {
    if density.is_finite() && density > 1e-290 {
        density.ln()
    } else {
        log()
    }
}

/// Mean, variance, skewness and excess kurtosis from the first four raw moments.
fn from_raw(m: [f64; 4]) -> [f64; 4] {
    let [mu, m2, m3, m4] = m;
    let var = m2 - mu * mu;
    let mu3 = (-mu * mu - 3.0 * var) * mu + m3;
    let mu4 = ((-mu * mu - 6.0 * var) * mu - 4.0 * mu3) * mu + m4;
    [mu, var, mu3 / var.powf(1.5), mu4 / (var * var) - 3.0]
}

macro_rules! distribution {
    ($(#[$doc:meta])* $name:ident { $($field:ident),* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $name { $(pub $field: f64),* }
    };
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $name;
    };
}

distribution!(
    /// The standard normal distribution.
    Norm
);

fn norm_log_density(x: f64) -> f64 {
    -x * x / 2.0 - LN_SQRT_2PI
}

impl Kernel for Norm {
    fn density(&self, x: f64) -> f64 {
        (-x * x / 2.0).exp() / (2.0 * PI).sqrt()
    }
    fn log_density(&self, x: f64) -> f64 {
        norm_log_density(x)
    }
    fn below(&self, x: f64) -> f64 {
        ndtr(x)
    }
    fn above(&self, x: f64) -> f64 {
        ndtr(-x)
    }
    fn log_below(&self, x: f64) -> f64 {
        log_ndtr(x)
    }
    fn log_above(&self, x: f64) -> f64 {
        log_ndtr(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        ndtri(q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -ndtri(q)
    }
    fn summary(&self) -> [f64; 4] {
        [0.0, 1.0, 0.0, 0.0]
    }
    fn differential_entropy(&self) -> f64 {
        LN_SQRT_2PI + 0.5
    }
}

distribution!(
    /// The exponential distribution of rate 1.
    Expon
);

impl Kernel for Expon {
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        (-x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        -x
    }
    fn below(&self, x: f64) -> f64 {
        -(-x).exp_m1()
    }
    fn above(&self, x: f64) -> f64 {
        (-x).exp()
    }
    fn log_above(&self, x: f64) -> f64 {
        -x
    }
    fn quantile(&self, q: f64) -> f64 {
        -(-q).ln_1p()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -q.ln()
    }
    fn summary(&self) -> [f64; 4] {
        [1.0, 1.0, 2.0, 6.0]
    }
    fn differential_entropy(&self) -> f64 {
        1.0
    }
}

distribution!(
    /// The uniform distribution on `[0, 1]`.
    Uniform
);

impl Kernel for Uniform {
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn density(&self, _: f64) -> f64 {
        1.0
    }
    fn below(&self, x: f64) -> f64 {
        x
    }
    fn quantile(&self, q: f64) -> f64 {
        q
    }
    fn summary(&self) -> [f64; 4] {
        [0.5, 1.0 / 12.0, 0.0, -1.2]
    }
    fn differential_entropy(&self) -> f64 {
        0.0
    }
}

distribution!(
    /// The Cauchy distribution, which has no moments.
    Cauchy
);

impl Kernel for Cauchy {
    fn density(&self, x: f64) -> f64 {
        1.0 / PI / (1.0 + x * x)
    }
    fn log_density(&self, x: f64) -> f64 {
        let a = x.abs();
        if a < 1.0 {
            -PI.ln() - (a * a).ln_1p()
        } else {
            -PI.ln() - (2.0 * a.ln() + (1.0 / a).powi(2).ln_1p())
        }
    }
    fn below(&self, x: f64) -> f64 {
        1.0_f64.atan2(-x) / PI
    }
    fn above(&self, x: f64) -> f64 {
        1.0_f64.atan2(x) / PI
    }
    fn quantile(&self, q: f64) -> f64 {
        if q == 0.5 {
            0.0
        } else if q < 0.5 {
            -1.0 / (PI * q).tan()
        } else {
            1.0 / (PI * (1.0 - q)).tan()
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        [f64::NAN; 4]
    }
    fn differential_entropy(&self) -> f64 {
        (4.0 * PI).ln()
    }
}

distribution!(
    /// The normal distribution folded at 0.
    HalfNorm
);

impl Kernel for HalfNorm {
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        FRAC_2_PI.sqrt() * (-x * x / 2.0).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        0.5 * FRAC_2_PI.ln() - x * x / 2.0
    }
    fn below(&self, x: f64) -> f64 {
        erf(x / SQRT_2)
    }
    fn above(&self, x: f64) -> f64 {
        2.0 * ndtr(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        SQRT_2 * erfinv(q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -ndtri(q / 2.0)
    }
    fn summary(&self) -> [f64; 4] {
        [
            FRAC_2_PI.sqrt(),
            1.0 - FRAC_2_PI,
            SQRT_2 * (4.0 - PI) / (PI - 2.0).powf(1.5),
            8.0 * (PI - 3.0) / (PI - 2.0).powi(2),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        0.5 * (PI / 2.0).ln() + 0.5
    }
}

distribution!(
    /// The Laplace distribution, the exponential one on both sides.
    Laplace
);

impl Kernel for Laplace {
    fn density(&self, x: f64) -> f64 {
        0.5 * (-x.abs()).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        -x.abs() - LN_2
    }
    fn below(&self, x: f64) -> f64 {
        if x > 0.0 {
            1.0 - 0.5 * (-x).exp()
        } else {
            0.5 * x.exp()
        }
    }
    fn above(&self, x: f64) -> f64 {
        self.below(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        if q > 0.5 {
            -(2.0 * (1.0 - q)).ln()
        } else {
            (2.0 * q).ln()
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        [0.0, 2.0, 0.0, 3.0]
    }
    fn differential_entropy(&self) -> f64 {
        LN_2 + 1.0
    }
}

distribution!(
    /// The logistic distribution.
    Logistic
);

impl Kernel for Logistic {
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        let y = -x.abs();
        y - 2.0 * y.exp().ln_1p()
    }
    fn below(&self, x: f64) -> f64 {
        expit(x)
    }
    fn above(&self, x: f64) -> f64 {
        expit(-x)
    }
    fn log_below(&self, x: f64) -> f64 {
        log_expit(x)
    }
    fn log_above(&self, x: f64) -> f64 {
        log_expit(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        logit(q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -logit(q)
    }
    fn summary(&self) -> [f64; 4] {
        [0.0, PI * PI / 3.0, 0.0, 1.2]
    }
    fn differential_entropy(&self) -> f64 {
        2.0
    }
}

distribution!(
    /// The Rayleigh distribution, of the length of two independent normal variables.
    Rayleigh
);

impl Kernel for Rayleigh {
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        x * (-0.5 * x * x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        x.ln() - 0.5 * x * x
    }
    fn below(&self, x: f64) -> f64 {
        -(-0.5 * x * x).exp_m1()
    }
    fn above(&self, x: f64) -> f64 {
        (-0.5 * x * x).exp()
    }
    fn log_above(&self, x: f64) -> f64 {
        -0.5 * x * x
    }
    fn quantile(&self, q: f64) -> f64 {
        (-2.0 * (-q).ln_1p()).sqrt()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (-2.0 * q.ln()).sqrt()
    }
    fn summary(&self) -> [f64; 4] {
        let v = 4.0 - PI;
        [
            (PI / 2.0).sqrt(),
            v / 2.0,
            2.0 * (PI - 3.0) * PI.sqrt() / v.powf(1.5),
            6.0 * PI / v - 16.0 / (v * v),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        EULER / 2.0 + 1.0 - 0.5 * LN_2
    }
}

distribution!(
    /// Gumbel's distribution of maxima.
    GumbelR
);

impl Kernel for GumbelR {
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        -x - (-x).exp()
    }
    fn below(&self, x: f64) -> f64 {
        (-(-x).exp()).exp()
    }
    fn above(&self, x: f64) -> f64 {
        -(-(-x).exp()).exp_m1()
    }
    fn log_below(&self, x: f64) -> f64 {
        -(-x).exp()
    }
    fn quantile(&self, q: f64) -> f64 {
        -(-q.ln()).ln()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -(-(-q).ln_1p()).ln()
    }
    fn summary(&self) -> [f64; 4] {
        [
            EULER,
            PI * PI / 6.0,
            12.0 * 6.0_f64.sqrt() / PI.powi(3) * APERY,
            12.0 / 5.0,
        ]
    }
    fn differential_entropy(&self) -> f64 {
        EULER + 1.0
    }
}

distribution!(
    /// Gumbel's distribution of minima, the mirror image of [`GumbelR`].
    GumbelL
);

impl Kernel for GumbelL {
    fn density(&self, x: f64) -> f64 {
        GumbelR.density(-x)
    }
    fn log_density(&self, x: f64) -> f64 {
        GumbelR.log_density(-x)
    }
    fn below(&self, x: f64) -> f64 {
        GumbelR.above(-x)
    }
    fn above(&self, x: f64) -> f64 {
        GumbelR.below(-x)
    }
    fn log_above(&self, x: f64) -> f64 {
        GumbelR.log_below(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        -GumbelR.upper_quantile(q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -GumbelR.quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        let [mean, var, skew, kurtosis] = GumbelR.summary();
        [-mean, var, -skew, kurtosis]
    }
    fn differential_entropy(&self) -> f64 {
        EULER + 1.0
    }
}

distribution!(
    /// The gamma distribution of shape `a > 0` and rate 1. Erlang's, for a whole `a`.
    Gamma { a }
);

impl Gamma {
    fn formula(&self, x: f64) -> f64 {
        xlogy(self.a - 1.0, x) - x - gammaln(self.a)
    }
}

impl Kernel for Gamma {
    fn valid(&self) -> bool {
        self.a > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        or_exp(gamma_prefix(self.a, x) / x, || self.formula(x))
    }
    fn log_density(&self, x: f64) -> f64 {
        or_ln(gamma_prefix(self.a, x) / x, || self.formula(x))
    }
    fn below(&self, x: f64) -> f64 {
        gammainc(self.a, x)
    }
    fn above(&self, x: f64) -> f64 {
        gammaincc(self.a, x)
    }
    fn quantile(&self, q: f64) -> f64 {
        gammaincinv(self.a, q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        gammainccinv(self.a, q)
    }
    fn summary(&self) -> [f64; 4] {
        let a = self.a;
        [a, a, 2.0 / a.sqrt(), 6.0 / a]
    }
    fn differential_entropy(&self) -> f64 {
        let a = self.a;
        if a < 250.0 {
            digamma(a) * (1.0 - a) + a + gammaln(a)
        } else {
            0.5 * (1.0 + (2.0 * PI).ln() + a.ln())
                - 1.0 / (3.0 * a)
                - a.powi(-2) / 12.0
                - a.powi(-3) / 90.0
                + a.powi(-4) / 120.0
        }
    }
}

distribution!(
    /// The chi-square distribution of `df > 0` degrees of freedom.
    Chi2 { df }
);

impl Chi2 {
    /// Half of a chi-square variable is a gamma one.
    fn half(&self) -> Gamma {
        Gamma { a: self.df / 2.0 }
    }
}

impl Kernel for Chi2 {
    fn valid(&self) -> bool {
        self.df > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.half().density(x / 2.0) / 2.0
    }
    fn log_density(&self, x: f64) -> f64 {
        self.half().log_density(x / 2.0) - LN_2
    }
    fn below(&self, x: f64) -> f64 {
        self.half().below(x / 2.0)
    }
    fn above(&self, x: f64) -> f64 {
        self.half().above(x / 2.0)
    }
    fn quantile(&self, q: f64) -> f64 {
        2.0 * self.half().quantile(q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        2.0 * self.half().upper_quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        let df = self.df;
        [df, 2.0 * df, 2.0 * (2.0 / df).sqrt(), 12.0 / df]
    }
    fn differential_entropy(&self) -> f64 {
        let half = 0.5 * self.df;
        if half < 125.0 {
            half + LN_2 + gammaln(half) + (1.0 - half) * digamma(half)
        } else {
            let c = LN_2 + 0.5 * (1.0 + (2.0 * PI).ln());
            let h = 0.5 / half;
            h * (-2.0 / 3.0 + h * (-1.0 / 3.0 + h * (-4.0 / 45.0 + h / 7.5))) + 0.5 * half.ln() + c
        }
    }
}

distribution!(
    /// The distribution of the square root of a chi-square variable.
    Chi { df }
);

impl Chi {
    fn formula(&self, x: f64) -> f64 {
        let df = self.df;
        LN_2 - 0.5 * LN_2 * df - gammaln(0.5 * df) + xlogy(df - 1.0, x) - 0.5 * x * x
    }
    fn prefix(&self, x: f64) -> f64 {
        2.0 * gamma_prefix(0.5 * self.df, 0.5 * x * x) / x
    }
}

impl Kernel for Chi {
    fn valid(&self) -> bool {
        self.df > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        or_exp(self.prefix(x), || self.formula(x))
    }
    fn log_density(&self, x: f64) -> f64 {
        or_ln(self.prefix(x), || self.formula(x))
    }
    fn below(&self, x: f64) -> f64 {
        gammainc(0.5 * self.df, 0.5 * x * x)
    }
    fn above(&self, x: f64) -> f64 {
        gammaincc(0.5 * self.df, 0.5 * x * x)
    }
    fn quantile(&self, q: f64) -> f64 {
        (2.0 * gammaincinv(0.5 * self.df, q)).sqrt()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (2.0 * gammainccinv(0.5 * self.df, q)).sqrt()
    }
    fn summary(&self) -> [f64; 4] {
        let df = self.df;
        let mu = SQRT_2 * poch(0.5 * df, 0.5);
        if df > 100.0 {
            // The formulas below subtract nearly equal numbers: series in 1 / df instead.
            let x = 1.0 / df;
            let var = 0.5 - x * (1.0 / 8.0 + x * (1.0 / 16.0 - x * 5.0 / 128.0));
            let skew = 1.0 + x * (5.0 / 8.0 - x * (1.0 / 128.0 + x * 0.627_929_687_5));
            let kurtosis = 9.0 / 8.0 - x * (45.0 / 64.0 + x * (495.0 / 128.0 - x * 1125.0 / 512.0));
            let kurtosis = (0.75 + x * kurtosis) * x * x;
            return [mu, var, skew * (x / 2.0).sqrt(), kurtosis];
        }
        let var = df - mu * mu;
        let skew = (2.0 * mu.powi(3) + mu * (1.0 - 2.0 * df)) / var.powf(1.5);
        let k = 2.0 * df * (1.0 - df) - 6.0 * mu.powi(4) + 4.0 * mu * mu * (2.0 * df - 1.0);
        [mu, var, skew, k / (var * var)]
    }
    fn differential_entropy(&self) -> f64 {
        let df = self.df;
        if df < 300.0 {
            gammaln(0.5 * df) + 0.5 * (df - LN_2 - (df - 1.0) * digamma(0.5 * df))
        } else {
            0.5 + PI.ln() / 2.0 - df.powi(-1) / 6.0 - df.powi(-2) / 6.0 - 4.0 / 45.0 * df.powi(-3)
                + df.powi(-4) / 15.0
        }
    }
}

distribution!(
    /// Student's t distribution of `df > 0` degrees of freedom; the normal one for infinite `df`.
    T { df }
);

impl Kernel for T {
    fn valid(&self) -> bool {
        self.df > 0.0
    }
    fn density(&self, x: f64) -> f64 {
        if self.df == f64::INFINITY {
            Norm.density(x)
        } else {
            self.log_density(x).exp()
        }
    }
    fn log_density(&self, x: f64) -> f64 {
        let df = self.df;
        if df == f64::INFINITY {
            return norm_log_density(x);
        }
        let square = x * x / df;
        let ln = if square.is_finite() {
            square.ln_1p()
        } else {
            2.0 * x.abs().ln() - df.ln()
        };
        poch(0.5 * df, 0.5).ln() - 0.5 * (df.ln() + PI.ln()) - (df + 1.0) / 2.0 * ln
    }
    fn below(&self, x: f64) -> f64 {
        stdtr(self.df, x)
    }
    fn above(&self, x: f64) -> f64 {
        stdtr(self.df, -x)
    }
    fn quantile(&self, q: f64) -> f64 {
        stdtrit(self.df, q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -stdtrit(self.df, q)
    }
    fn summary(&self) -> [f64; 4] {
        let df = self.df;
        if df == f64::INFINITY {
            return Norm.summary();
        }
        let mean = if df > 1.0 { 0.0 } else { f64::INFINITY };
        let var = if df > 2.0 {
            df / (df - 2.0)
        } else if df > 1.0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
        let skew = if df > 3.0 { 0.0 } else { f64::NAN };
        let kurtosis = if df > 4.0 {
            6.0 / (df - 4.0)
        } else if df > 2.0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
        [mean, var, skew, kurtosis]
    }
    fn differential_entropy(&self) -> f64 {
        let df = self.df;
        if df < 100.0 {
            let (half, half1) = (df / 2.0, (df + 1.0) / 2.0);
            half1 * (digamma(half1) - digamma(half)) + (df.sqrt() * beta(half, 0.5)).ln()
        } else {
            Norm.differential_entropy() + 1.0 / df + df.powi(-2) / 4.0
                - df.powi(-3) / 6.0
                - df.powi(-4) / 8.0
                + 0.3 * df.powi(-5)
                + df.powi(-6) / 4.0
        }
    }
}

distribution!(
    /// The distribution of `1 / X` for a gamma variable `X` of shape `a`.
    InvGamma { a }
);

impl InvGamma {
    fn formula(&self, x: f64) -> f64 {
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        -(self.a + 1.0) * x.ln() - gammaln(self.a) - 1.0 / x
    }
}

impl Kernel for InvGamma {
    fn valid(&self) -> bool {
        self.a > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        or_exp(gamma_prefix(self.a, 1.0 / x) / x, || self.formula(x))
    }
    fn log_density(&self, x: f64) -> f64 {
        or_ln(gamma_prefix(self.a, 1.0 / x) / x, || self.formula(x))
    }
    fn below(&self, x: f64) -> f64 {
        gammaincc(self.a, 1.0 / x)
    }
    fn above(&self, x: f64) -> f64 {
        gammainc(self.a, 1.0 / x)
    }
    fn quantile(&self, q: f64) -> f64 {
        1.0 / gammainccinv(self.a, q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        1.0 / gammaincinv(self.a, q)
    }
    fn summary(&self) -> [f64; 4] {
        let a = self.a;
        let above = |least: f64, value: f64, under: f64| if a > least { value } else { under };
        [
            above(1.0, 1.0 / (a - 1.0), f64::INFINITY),
            above(2.0, 1.0 / (a - 1.0).powi(2) / (a - 2.0), f64::INFINITY),
            above(3.0, 4.0 * (a - 2.0).sqrt() / (a - 3.0), f64::NAN),
            above(
                4.0,
                6.0 * (5.0 * a - 11.0) / (a - 3.0) / (a - 4.0),
                f64::NAN,
            ),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        let a = self.a;
        if a >= 200.0 {
            (1.0 - 3.0 * a.ln() + LN_2 + PI.ln()) / 2.0 + 2.0 / 3.0 / a + a.powi(-2) / 12.0
                - a.powi(-3) / 90.0
                - a.powi(-4) / 120.0
        } else {
            a - (a + 1.0) * digamma(a) + gammaln(a)
        }
    }
}

distribution!(
    /// The distribution of a variable whose logarithm is normal, with the deviation `s`.
    LogNorm { s }
);

impl Kernel for LogNorm {
    fn valid(&self) -> bool {
        self.s > 0.0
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
        let ln = x.ln();
        -ln * ln / (2.0 * self.s * self.s) - (self.s.ln() + ln + LN_SQRT_2PI)
    }
    fn below(&self, x: f64) -> f64 {
        ndtr(x.ln() / self.s)
    }
    fn above(&self, x: f64) -> f64 {
        ndtr(-x.ln() / self.s)
    }
    fn log_below(&self, x: f64) -> f64 {
        log_ndtr(x.ln() / self.s)
    }
    fn log_above(&self, x: f64) -> f64 {
        log_ndtr(-x.ln() / self.s)
    }
    fn quantile(&self, q: f64) -> f64 {
        (self.s * ndtri(q)).exp()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (-self.s * ndtri(q)).exp()
    }
    fn summary(&self) -> [f64; 4] {
        let square = self.s * self.s;
        let (p, less) = (square.exp(), square.exp_m1());
        [
            p.sqrt(),
            p * less,
            less.sqrt() * (2.0 + p),
            less * (((p + 3.0) * p + 6.0) * p + 6.0),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        0.5 * (1.0 + (2.0 * PI).ln() + 2.0 * self.s.ln())
    }
}

distribution!(
    /// Pareto's distribution with the exponent `b`, from 1 on.
    Pareto { b }
);

impl Kernel for Pareto {
    fn valid(&self) -> bool {
        self.b > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (1.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.b * x.powf(-self.b - 1.0)
    }
    fn log_density(&self, x: f64) -> f64 {
        self.b.ln() - (self.b + 1.0) * x.ln()
    }
    fn below(&self, x: f64) -> f64 {
        -(-self.b * x.ln()).exp_m1()
    }
    fn above(&self, x: f64) -> f64 {
        x.powf(-self.b)
    }
    fn log_above(&self, x: f64) -> f64 {
        -self.b * x.ln()
    }
    fn quantile(&self, q: f64) -> f64 {
        (-(-q).ln_1p() / self.b).exp()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        q.powf(-1.0 / self.b)
    }
    fn summary(&self) -> [f64; 4] {
        let b = self.b;
        let above = |least: f64, value: f64, under: f64| if b > least { value } else { under };
        let kurtosis = 6.0 * (((b + 1.0) * b - 6.0) * b - 2.0) / (((b - 7.0) * b + 12.0) * b);
        [
            above(1.0, b / (b - 1.0), f64::INFINITY),
            above(2.0, b / (b - 2.0) / (b - 1.0).powi(2), f64::INFINITY),
            above(
                3.0,
                2.0 * (b + 1.0) * (b - 2.0).sqrt() / ((b - 3.0) * b.sqrt()),
                f64::NAN,
            ),
            above(4.0, kurtosis, f64::NAN),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        1.0 + 1.0 / self.b - self.b.ln()
    }
}

distribution!(
    /// Weibull's distribution of minima, of shape `c`.
    WeibullMin { c }
);

impl WeibullMin {
    fn formula(&self, x: f64) -> f64 {
        let power = x.powf(self.c);
        if power == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        self.c.ln() + xlogy(self.c - 1.0, x) - power
    }
}

impl Kernel for WeibullMin {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        let direct = self.c * x.powf(self.c - 1.0) * (-x.powf(self.c)).exp();
        or_exp(direct, || self.formula(x))
    }
    fn log_density(&self, x: f64) -> f64 {
        self.formula(x)
    }
    fn below(&self, x: f64) -> f64 {
        -(-x.powf(self.c)).exp_m1()
    }
    fn above(&self, x: f64) -> f64 {
        (-x.powf(self.c)).exp()
    }
    fn log_above(&self, x: f64) -> f64 {
        -x.powf(self.c)
    }
    fn quantile(&self, q: f64) -> f64 {
        (-(-q).ln_1p()).powf(1.0 / self.c)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        (-q.ln()).powf(1.0 / self.c)
    }
    fn summary(&self) -> [f64; 4] {
        let raw = [1.0, 2.0, 3.0, 4.0].map(|n| gamma(1.0 + n / self.c));
        if raw[1].is_infinite() {
            // From the least shapes on, the mean and then the variance overflow.
            return [raw[0], f64::INFINITY, f64::NAN, f64::NAN];
        }
        from_raw(raw)
    }
    fn differential_entropy(&self) -> f64 {
        -EULER / self.c - self.c.ln() + EULER + 1.0
    }
}

distribution!(
    /// Weibull's distribution of maxima, the mirror image of [`WeibullMin`].
    WeibullMax { c }
);

impl WeibullMax {
    fn mirror(&self) -> WeibullMin {
        WeibullMin { c: self.c }
    }
}

impl Kernel for WeibullMax {
    fn valid(&self) -> bool {
        self.c > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, 0.0)
    }
    fn density(&self, x: f64) -> f64 {
        self.mirror().density(-x)
    }
    fn log_density(&self, x: f64) -> f64 {
        self.mirror().log_density(-x)
    }
    fn below(&self, x: f64) -> f64 {
        self.mirror().above(-x)
    }
    fn above(&self, x: f64) -> f64 {
        self.mirror().below(-x)
    }
    fn log_below(&self, x: f64) -> f64 {
        self.mirror().log_above(-x)
    }
    fn quantile(&self, q: f64) -> f64 {
        -self.mirror().upper_quantile(q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        -self.mirror().quantile(q)
    }
    fn summary(&self) -> [f64; 4] {
        let [mean, var, skew, kurtosis] = self.mirror().summary();
        [-mean, var, -skew, kurtosis]
    }
    fn differential_entropy(&self) -> f64 {
        self.mirror().differential_entropy()
    }
}

distribution!(
    /// The beta distribution on `[0, 1]`.
    Beta { a, b }
);

impl Beta {
    fn formula(&self, x: f64) -> f64 {
        xlog1py(self.b - 1.0, -x) + xlogy(self.a - 1.0, x) - betaln(self.a, self.b)
    }
    fn prefix(&self, x: f64) -> f64 {
        beta_prefix(self.a, self.b, x, 1.0 - x) / (x * (1.0 - x))
    }
}

impl Kernel for Beta {
    fn valid(&self) -> bool {
        self.a > 0.0 && self.b > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, 1.0)
    }
    fn density(&self, x: f64) -> f64 {
        // At an end where the density is finite, it is the other parameter, exactly.
        if self.a == 1.0 && x == 0.0 {
            return self.b;
        }
        if self.b == 1.0 && x == 1.0 {
            return self.a;
        }
        or_exp(self.prefix(x), || self.formula(x))
    }
    fn log_density(&self, x: f64) -> f64 {
        or_ln(self.prefix(x), || self.formula(x))
    }
    fn below(&self, x: f64) -> f64 {
        betainc(self.a, self.b, x)
    }
    fn above(&self, x: f64) -> f64 {
        betaincc(self.a, self.b, x)
    }
    fn quantile(&self, q: f64) -> f64 {
        betaincinv(self.a, self.b, q)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        betainccinv(self.a, self.b, q)
    }
    fn summary(&self) -> [f64; 4] {
        let (a, b) = (self.a, self.b);
        let n = a + b;
        let skew = 2.0 * (b - a) * (n + 1.0).sqrt() / ((n + 2.0) * (a * b).sqrt());
        let top = 6.0 * ((a - b).powi(2) * (n + 1.0) - a * b * (n + 2.0));
        [
            a / n,
            a * b / (n * n * (n + 1.0)),
            skew,
            top / (a * b * (n + 2.0) * (n + 3.0)),
        ]
    }
    fn differential_entropy(&self) -> f64 {
        // From this size on the other parameter counts as large.
        let large = |v: f64| {
            if v == 1.0 {
                return 1000.0;
            }
            let j = v.log10().floor();
            ((v / 10.0_f64.powf(j)).floor() + 2.0) * 10.0_f64.powf(7.0 + j)
        };
        let one_large = |a: f64, b: f64| {
            let n = a + b;
            let t1 = gammaln(a) - (a - 1.0) * digamma(a);
            let t2 = -1.0 / (2.0 * b) + 1.0 / (12.0 * b) - b.powi(-2) / 12.0 - b.powi(-3) / 120.0
                + b.powi(-4) / 120.0
                + b.powi(-5) / 252.0
                - b.powi(-6) / 252.0
                + 1.0 / n
                - 1.0 / (12.0 * n)
                + n.powi(-2) / 6.0
                + n.powi(-3) / 120.0
                - n.powi(-4) / 60.0
                - n.powi(-5) / 252.0
                + n.powi(-6) / 126.0;
            t1 + t2 + n * (a / b).ln_1p() + b.ln() - 2.0 * n.ln()
        };
        let (a, b) = (self.a, self.b);
        if a >= 1e6 && b >= 1e6 {
            let n = a + b;
            let log = 0.5 * ((2.0 * PI).ln() + a.ln() + b.ln() - 3.0 * n.ln() + 1.0);
            let t1 = 110.0 / n + 20.0 * n.powi(-2) + n.powi(-3) - 2.0 * n.powi(-4);
            let t = |v: f64| -50.0 / v - 10.0 * v.powi(-2) - v.powi(-3) + v.powi(-4);
            // SciPy lacks the last term, which is the error of its series.
            log + (t1 + t(a) + t(b)) / 120.0 + (1.0 / a + 1.0 / b - 1.0 / n) / 12.0
        } else if a <= 4.9e6 && b - a >= 1e6 && b >= large(a) {
            one_large(a, b)
        } else if b <= 4.9e6 && a - b >= 1e6 && a >= large(b) {
            one_large(b, a)
        } else {
            betaln(a, b) - (a - 1.0) * digamma(a) - (b - 1.0) * digamma(b)
                + (a + b - 2.0) * digamma(a + b)
        }
    }
}

distribution!(
    /// The F distribution of `dfn` and `dfd` degrees of freedom.
    F { dfn, dfd }
);

impl F {
    fn formula(&self, x: f64) -> f64 {
        let (n, m) = (self.dfn, self.dfd);
        m / 2.0 * m.ln() + n / 2.0 * n.ln() + xlogy(n / 2.0 - 1.0, x)
            - ((n + m) / 2.0 * (m + n * x).ln() + betaln(n / 2.0, m / 2.0))
    }
    fn prefix(&self, x: f64) -> f64 {
        let (n, m) = (self.dfn, self.dfd);
        let sum = m + n * x;
        beta_prefix(n / 2.0, m / 2.0, n * x / sum, m / sum) / x
    }
}

impl Kernel for F {
    fn valid(&self) -> bool {
        self.dfn > 0.0 && self.dfd > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        or_exp(self.prefix(x), || self.formula(x))
    }
    fn log_density(&self, x: f64) -> f64 {
        or_ln(self.prefix(x), || self.formula(x))
    }
    fn below(&self, x: f64) -> f64 {
        fdtr(self.dfn, self.dfd, x)
    }
    fn above(&self, x: f64) -> f64 {
        fdtrc(self.dfn, self.dfd, x)
    }
    fn quantile(&self, q: f64) -> f64 {
        fdtri(self.dfn, self.dfd, q)
    }
    // 1 / X has the degrees of freedom the other way round.
    fn upper_quantile(&self, q: f64) -> f64 {
        1.0 / fdtri(self.dfd, self.dfn, q)
    }
    fn summary(&self) -> [f64; 4] {
        let (v1, v2) = (self.dfn, self.dfd);
        let (v2_2, v2_4, v2_6, v2_8) = (v2 - 2.0, v2 - 4.0, v2 - 6.0, v2 - 8.0);
        let above = |least: f64, value: f64, under: f64| if v2 > least { value } else { under };
        let mean = above(2.0, v2 / v2_2, f64::INFINITY);
        let var = above(
            4.0,
            2.0 * v2 * v2 * (v1 + v2_2) / (v1 * v2_2 * v2_2 * v2_4),
            f64::INFINITY,
        );
        let skew = above(
            6.0,
            (2.0 * v1 + v2_2) / v2_6 * (v2_4 / (v1 * (v1 + v2_2))).sqrt(),
            f64::NAN,
        ) * 8.0_f64.sqrt();
        let kurtosis = above(8.0, (8.0 + skew * skew * v2_6) / v2_8, f64::NAN) * 1.5;
        [mean, var, skew, kurtosis]
    }
    fn differential_entropy(&self) -> f64 {
        let (n, m) = (self.dfn, self.dfd);
        let (a, b, sum) = (0.5 * n, 0.5 * m, 0.5 * (n + m));
        m.ln() - n.ln() + betaln(a, b) + (1.0 - a) * digamma(a) - (1.0 + b) * digamma(b)
            + sum * digamma(sum)
    }
}

distribution!(
    /// The standard normal distribution cut to `[a, b]`.
    TruncNorm { a, b }
);

/// The logarithm of the probability that a standard normal variable is between `a` and `b`.
fn log_mass(a: f64, b: f64) -> f64 {
    let left = |a: f64, b: f64| {
        let (la, lb) = (log_ndtr(a), log_ndtr(b));
        lb + (-(la - lb).exp_m1()).ln()
    };
    let (middle, width) = (0.5 * (a + b), b - a);
    if width * middle.abs().max(1.0) < 1e-3 {
        // The ends are too close to subtract: the density at the middle, with the first term of
        // the series in the width. The next is below 1e-14 of it.
        let second = width * width * (middle * middle - 1.0) / 24.0;
        norm_log_density(middle) + width.ln() + second.ln_1p()
    } else if b <= 0.0 {
        left(a, b)
    } else if a > 0.0 {
        left(-b, -a)
    } else {
        // Both terms are positive.
        let mass = 0.5 * (erf(b / SQRT_2) + erf(-a / SQRT_2));
        if mass < 0.5 {
            mass.ln()
        } else {
            (-ndtr(a) - ndtr(-b)).ln_1p()
        }
    }
}

/// `ln(exp(p) + exp(q))`
fn log_sum(p: f64, q: f64) -> f64 {
    let (low, high) = if p < q { (p, q) } else { (q, p) };
    if high == f64::NEG_INFINITY {
        return high;
    }
    high + (low - high).exp().ln_1p()
}

impl TruncNorm {
    /// `phi(x) / (Phi(b) - Phi(a))`, 0 for infinite `x`.
    fn edge(&self, x: f64, mass: f64) -> f64 {
        if x.is_infinite() {
            0.0
        } else {
            (norm_log_density(x) - mass).exp()
        }
    }

    /// The raw moment of order `n`.
    pub fn moment(&self, n: u32) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        let mass = log_mass(self.a, self.b);
        let ends = [
            (self.edge(self.a, mass), self.a),
            (-self.edge(self.b, mass), self.b),
        ];
        let (mut before, mut last) = (0.0, 1.0);
        for k in 1..=n {
            let k = f64::from(k);
            let at_ends: f64 = ends
                .iter()
                .filter(|(p, _)| *p != 0.0)
                .map(|(p, x)| p * x.powf(k - 1.0))
                .sum();
            (before, last) = (last, at_ends + (k - 1.0) * before);
            if !last.is_finite() {
                break;
            }
        }
        last
    }
}

impl Kernel for TruncNorm {
    fn valid(&self) -> bool {
        self.a < self.b
    }
    fn bounds(&self) -> (f64, f64) {
        (self.a, self.b)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        norm_log_density(x) - log_mass(self.a, self.b)
    }
    fn below(&self, x: f64) -> f64 {
        self.log_below(x).exp()
    }
    fn above(&self, x: f64) -> f64 {
        self.log_above(x).exp()
    }
    fn log_below(&self, x: f64) -> f64 {
        let mass = log_mass(self.a, self.b);
        let log = log_mass(self.a, x) - mass;
        if log > -0.1 {
            (-(log_mass(x, self.b) - mass).exp()).ln_1p()
        } else {
            log
        }
    }
    fn log_above(&self, x: f64) -> f64 {
        let mass = log_mass(self.a, self.b);
        let log = log_mass(x, self.b) - mass;
        if log > -0.1 {
            (-(log_mass(self.a, x) - mass).exp()).ln_1p()
        } else {
            log
        }
    }
    fn quantile(&self, q: f64) -> f64 {
        let (a, b) = (self.a, self.b);
        let x = if a < 0.0 {
            ndtri_exp(log_sum(log_ndtr(a), q.ln() + log_mass(a, b)))
        } else {
            -ndtri_exp(log_sum(log_ndtr(-b), (-q).ln_1p() + log_mass(a, b)))
        };
        x.clamp(a, b)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        // As the quantile, mirrored: the probabilities are added, never subtracted.
        let (a, b) = (self.a, self.b);
        let x = if b < 0.0 {
            ndtri_exp(log_sum(log_ndtr(a), (-q).ln_1p() + log_mass(a, b)))
        } else {
            -ndtri_exp(log_sum(log_ndtr(-b), q.ln() + log_mass(a, b)))
        };
        x.clamp(a, b)
    }
    fn summary(&self) -> [f64; 4] {
        self.integrals().0
    }
    fn differential_entropy(&self) -> f64 {
        self.integrals().1
    }
}

impl TruncNorm {
    /// The mean, variance, skewness, excess kurtosis and entropy, by Gauss-Legendre quadrature
    /// over where the density is not negligible. The formulas by the values at the ends lose all
    /// their digits far out in a tail and for a narrow interval.
    fn integrals(&self) -> ([f64; 4], f64) {
        if self.a <= -10.0 && self.b >= 10.0 {
            // A cut beyond 10 deviations changes no digit of the normal distribution.
            return (
                [0.0, 1.0, 0.0, 0.0],
                0.5 * (2.0 * PI * std::f64::consts::E).ln(),
            );
        }
        static RULE: LazyLock<(Vec<f64>, Vec<f64>)> =
            LazyLock::new(|| gauss_legendre(20).expect("20 is positive"));
        const PANELS: usize = 16;
        // The mode, and how far from it the density has fallen by a factor of exp(-45).
        let c = 0.0_f64.clamp(self.a, self.b);
        let reach = 90.0 / (c.hypot(90.0_f64.sqrt()) + c.abs());
        let (low, high) = ((self.a - c).max(-reach), (self.b - c).min(reach));
        let (centre, half) = (0.5 * (low + high), (high - low) / (2 * PANELS) as f64);
        // The points, as distances from the mode, with their weights in the density.
        let points: Vec<(f64, f64)> = (0..PANELS)
            .flat_map(|i| {
                let middle = centre + (2.0 * i as f64 + 1.0 - PANELS as f64) * half;
                RULE.0.iter().zip(&RULE.1).map(move |(z, w)| {
                    let u = middle + half * z;
                    (u, w * half * (-u * (c + 0.5 * u)).exp())
                })
            })
            .collect();
        let total: f64 = points.iter().map(|p| p.1).sum();
        // Summed in mirrored pairs, so that the odd moments of a symmetric interval are 0.
        let average = |f: &dyn Fn(f64) -> f64| {
            let (low, high) = points.split_at(points.len() / 2);
            let pairs = low.iter().zip(high.iter().rev());
            pairs
                .map(|(&(u, v), &(x, w))| v * f(u) + w * f(x))
                .sum::<f64>()
        };
        let mean = average(&|u| u) / total;
        let [m2, m3, m4] = [2, 3, 4].map(|n| average(&|u| (u - mean).powi(n)) / total);
        let entropy = total.ln() + average(&|u| u * (c + 0.5 * u)) / total;
        let stats = [c + mean, m2, m3 / m2.powf(1.5), m4 / (m2 * m2) - 3.0];
        (stats, entropy)
    }
}
