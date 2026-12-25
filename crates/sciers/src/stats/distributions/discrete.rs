//! The distributions of whole numbers.
//!
//! The parameters and the closed forms follow `_discrete_distns.py` of SciPy (see
//! THIRD_PARTY.md). The noncentral hypergeometric distributions are computed from their
//! definitions.

use std::cell::RefCell;
use std::rc::Rc;

use super::discrete_kernel::Kernel;
use crate::special::{
    beta, beta_prefix, betainc, betaincc, betaln, chi_square, gamma_prefix, gammainc, gammaincc,
    gammaln, ive, xlog1py, xlogy, zeta,
};

/// The most terms of a sum. Beyond it the result is NaN.
const TERMS: f64 = 1e7;

/// The least whole number from `a` to `b` that passes `test`, which holds from some number on.
/// `None` of the test, a value that could not be computed, gives NaN.
pub(super) fn least((a, b): (f64, f64), test: impl Fn(f64) -> Option<bool>) -> f64 {
    let start = if a.is_finite() {
        a
    } else if b.is_finite() {
        b
    } else {
        0.0
    };
    least_from(start, (a, b), test)
}

/// [`least`], searched for outwards from `start`, a whole number from `a` to `b`.
fn least_from(start: f64, (a, b): (f64, f64), test: impl Fn(f64) -> Option<bool>) -> f64 {
    let Some(passed) = test(start) else {
        return f64::NAN;
    };
    // Widen in doubling steps to a number that fails and one that passes.
    let (mut low, mut high) = (start, start);
    let mut step = 1.0;
    loop {
        let k = if passed { high - step } else { low + step };
        if !k.is_finite() {
            return f64::NAN;
        }
        if passed && k < a {
            low = a - 1.0;
            break;
        }
        if !passed && k >= b {
            high = b;
            break;
        }
        let Some(found) = test(k) else {
            return f64::NAN;
        };
        if found {
            high = k;
        } else {
            low = k;
        }
        if found != passed {
            break;
        }
        step *= 2.0;
    }
    while high - low > 1.0 {
        let middle = (low / 2.0 + high / 2.0).floor();
        if middle <= low || middle >= high {
            break; // no whole numbers left between, of this precision
        }
        match test(middle) {
            None => return f64::NAN,
            Some(true) => high = middle,
            Some(false) => low = middle,
        }
    }
    high
}

/// Whether `x` is a whole number that is not negative.
fn count(x: f64) -> bool {
    x >= 0.0 && x.is_finite() && x == x.floor()
}

/// The sum of `mass` from `a` to `b`.
fn sum(a: f64, b: f64, mass: impl Fn(f64) -> f64) -> f64 {
    if b - a > TERMS {
        return f64::NAN;
    }
    let terms = (b - a + 1.0).max(0.0) as usize;
    (0..terms).map(|i| mass(a + i as f64)).sum()
}

/// `P(X <= k)` and `P(X > k)` from the sum of the side of `k` away from the mean, or of the other
/// if only that one is short enough to sum.
fn sides(k: f64, mean: f64, (a, b): (f64, f64), mass: impl Fn(f64) -> f64) -> (f64, f64) {
    if (k < mean && k - a <= TERMS) || !(b - k <= TERMS) {
        // `clamp` keeps NaN, which `min` would take for 1.
        let p = sum(a, k, mass).clamp(0.0, 1.0);
        (p, 1.0 - p)
    } else {
        let q = sum(k + 1.0, b, mass).clamp(0.0, 1.0);
        (1.0 - q, q)
    }
}

/// The least `k` with a sum of `mass` from `a` on of at least `q`.
fn walk((a, b): (f64, f64), q: f64, mass: impl Fn(f64) -> f64) -> f64 {
    let (mut k, mut total) = (a, mass(a));
    // What rounding may take from a sum that reaches `q` exactly.
    let q = q * (1.0 - 4.0 * f64::EPSILON);
    while total < q && k < b {
        if k - a > TERMS || total.is_nan() {
            return f64::NAN;
        }
        k += 1.0;
        total += mass(k);
    }
    if total.is_nan() { f64::NAN } else { k }
}

/// The least `k` with a sum of `mass` above it of at most `q`, from the greatest value down.
fn walk_down((a, b): (f64, f64), q: f64, mass: impl Fn(f64) -> f64) -> f64 {
    if b - a > TERMS {
        return f64::NAN;
    }
    let (mut k, mut total) = (b, 0.0);
    while k > a {
        total += mass(k);
        if total.is_nan() {
            return f64::NAN;
        }
        if total > q * (1.0 + 4.0 * f64::EPSILON) {
            break;
        }
        k -= 1.0;
    }
    k
}

/// The sum of the terms from `k` to the end `end`, relative to the first, whose ratios are
/// `ratio(j) = term(j + step) / term(j)`. For terms that fall from some near one on.
fn tail(k: f64, end: f64, step: f64, ratio: impl Fn(f64) -> f64) -> f64 {
    let (mut j, mut term, mut total, mut n) = (k, 1.0, 1.0, 0.0);
    while j != end {
        term *= ratio(j);
        total += term;
        j += step;
        n += 1.0;
        if term <= 1e-18 * total || total.is_infinite() {
            break;
        }
        if n > TERMS || term.is_nan() {
            return f64::NAN;
        }
    }
    total
}

macro_rules! distribution {
    ($(#[$doc:meta])* $name:ident { $($(#[$field_doc:meta])* $field:ident),* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $name { $($(#[$field_doc])* pub $field: f64),* }
    };
}

distribution!(
    /// The number of successes of `n` tries that succeed with probability `p`.
    Binom { n, p }
);

impl Kernel for Binom {
    fn valid(&self) -> bool {
        count(self.n) && (0.0..=1.0).contains(&self.p)
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, self.n)
    }
    fn mass(&self, k: f64) -> f64 {
        let (n, p) = (self.n, self.p);
        if k == 0.0 {
            xlog1py(n, -p).exp()
        } else if k == n {
            p.powf(n)
        } else if p == 0.0 || p == 1.0 {
            0.0
        } else {
            beta_prefix(k + 1.0, n - k + 1.0, p, 1.0 - p) / (p * (1.0 - p) * (n + 1.0))
        }
    }
    fn log_mass(&self, k: f64) -> f64 {
        let (n, p) = (self.n, self.p);
        let m = self.mass(k);
        if m > 1e-290 {
            m.ln()
        } else {
            gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
                + xlogy(k, p)
                + xlog1py(n - k, -p)
        }
    }
    fn below(&self, k: f64) -> f64 {
        betaincc(k + 1.0, self.n - k, self.p)
    }
    fn above(&self, k: f64) -> f64 {
        betainc(k + 1.0, self.n - k, self.p)
    }
    fn summary(&self) -> [f64; 4] {
        let (n, p) = (self.n, self.p);
        let pq = p - p * p;
        let root = (n * pq).sqrt();
        [
            n * p,
            n * p - n * p * p,
            1.0 / root - 2.0 * p / root,
            1.0 / (n * pq) - 6.0 / n,
        ]
    }
    fn shannon_entropy(&self) -> f64 {
        if self.n == 1.0 {
            -xlogy(self.p, self.p) - xlog1py(1.0 - self.p, -self.p)
        } else {
            f64::NAN
        }
    }
}

distribution!(
    /// The number of failures before the `n`th success, `n > 0` not necessarily whole.
    NBinom { n, p }
);

impl Kernel for NBinom {
    fn valid(&self) -> bool {
        self.n > 0.0 && self.p > 0.0 && self.p <= 1.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn mass(&self, k: f64) -> f64 {
        let (n, p) = (self.n, self.p);
        if k == 0.0 {
            p.powf(n)
        } else if p == 1.0 {
            0.0
        } else {
            beta_prefix(n, k + 1.0, p, 1.0 - p) / ((1.0 - p) * (n + k))
        }
    }
    fn log_mass(&self, k: f64) -> f64 {
        let (n, p) = (self.n, self.p);
        let m = self.mass(k);
        if m > 1e-290 {
            m.ln()
        } else {
            gammaln(n + k) - gammaln(k + 1.0) - gammaln(n) + n * p.ln() + xlog1py(k, -p)
        }
    }
    fn below(&self, k: f64) -> f64 {
        betainc(self.n, k + 1.0, self.p)
    }
    fn above(&self, k: f64) -> f64 {
        betaincc(self.n, k + 1.0, self.p)
    }
    fn summary(&self) -> [f64; 4] {
        let (n, p) = (self.n, self.p);
        let q = 1.0 - p;
        [
            n * q / p,
            n * q / (p * p),
            (2.0 - p) / (n * q).sqrt(),
            6.0 / n + p * p / (n * q),
        ]
    }
}

distribution!(
    /// The number of tries to the first success.
    Geom { p }
);

impl Kernel for Geom {
    fn valid(&self) -> bool {
        self.p > 0.0 && self.p <= 1.0
    }
    fn bounds(&self) -> (f64, f64) {
        (1.0, f64::INFINITY)
    }
    fn mass(&self, k: f64) -> f64 {
        xlog1py(k - 1.0, -self.p).exp() * self.p
    }
    fn log_mass(&self, k: f64) -> f64 {
        xlog1py(k - 1.0, -self.p) + self.p.ln()
    }
    fn below(&self, k: f64) -> f64 {
        -((-self.p).ln_1p() * k).exp_m1()
    }
    fn above(&self, k: f64) -> f64 {
        self.log_above(k).exp()
    }
    fn log_above(&self, k: f64) -> f64 {
        k * (-self.p).ln_1p()
    }
    // The quantiles are searched for from their closed forms, which rounding may miss by one.
    fn quantile(&self, q: f64) -> f64 {
        let q = q * (1.0 - f64::EPSILON);
        let guess = ((-q).ln_1p() / (-self.p).ln_1p()).ceil().max(1.0);
        least_from(guess, self.bounds(), |k| Some(self.below(k) >= q))
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        let q = q * (1.0 + f64::EPSILON);
        let guess = (q.ln() / (-self.p).ln_1p()).ceil().max(1.0);
        least_from(guess, self.bounds(), |k| Some(self.above(k) <= q))
    }
    fn summary(&self) -> [f64; 4] {
        let p = self.p;
        let q = 1.0 - p;
        [
            1.0 / p,
            q / p / p,
            (2.0 - p) / q.sqrt(),
            ((p - 6.0) * p + 6.0) / q,
        ]
    }
    fn shannon_entropy(&self) -> f64 {
        -self.p.ln() - xlog1py(1.0 - self.p, -self.p) / self.p
    }
}

distribution!(
    /// The number of events in a unit of time, of `mu` expected.
    Poisson { mu }
);

impl Kernel for Poisson {
    fn valid(&self) -> bool {
        self.mu >= 0.0 && self.mu.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn mass(&self, k: f64) -> f64 {
        match self.mu {
            0.0 => f64::from(k == 0.0),
            mu => gamma_prefix(k + 1.0, mu) / mu,
        }
    }
    fn log_mass(&self, k: f64) -> f64 {
        let m = self.mass(k);
        if m > 1e-290 {
            m.ln()
        } else {
            xlogy(k, self.mu) - gammaln(k + 1.0) - self.mu
        }
    }
    fn below(&self, k: f64) -> f64 {
        gammaincc(k + 1.0, self.mu)
    }
    fn above(&self, k: f64) -> f64 {
        gammainc(k + 1.0, self.mu)
    }
    fn summary(&self) -> [f64; 4] {
        let mu = self.mu;
        [mu, mu, (1.0 / mu).sqrt(), 1.0 / mu]
    }
}

distribution!(
    /// Planck's discrete exponential distribution, `P(k)` falling as `exp(-lambda k)`.
    Planck { lambda }
);

impl Kernel for Planck {
    fn valid(&self) -> bool {
        self.lambda > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn mass(&self, k: f64) -> f64 {
        -(-self.lambda).exp_m1() * (-self.lambda * k).exp()
    }
    fn below(&self, k: f64) -> f64 {
        -(-self.lambda * (k + 1.0)).exp_m1()
    }
    fn above(&self, k: f64) -> f64 {
        self.log_above(k).exp()
    }
    fn log_above(&self, k: f64) -> f64 {
        -self.lambda * (k + 1.0)
    }
    fn summary(&self) -> [f64; 4] {
        let l = self.lambda;
        [
            1.0 / l.exp_m1(),
            (-l).exp() / (-l).exp_m1().powi(2),
            2.0 * (l / 2.0).cosh(),
            4.0 + 2.0 * l.cosh(),
        ]
    }
    fn shannon_entropy(&self) -> f64 {
        let l = self.lambda;
        let c = -(-l).exp_m1();
        l * (-l).exp() / c - c.ln()
    }
}

distribution!(
    /// Planck's distribution cut to the `n` values from 0.
    Boltzmann { lambda, n }
);

impl Kernel for Boltzmann {
    fn valid(&self) -> bool {
        self.lambda > 0.0 && self.n > 0.0 && count(self.n)
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, self.n - 1.0)
    }
    fn mass(&self, k: f64) -> f64 {
        let l = self.lambda;
        (-l).exp_m1() / (-l * self.n).exp_m1() * (-l * k).exp()
    }
    fn below(&self, k: f64) -> f64 {
        (-self.lambda * (k + 1.0)).exp_m1() / (-self.lambda * self.n).exp_m1()
    }
    fn above(&self, k: f64) -> f64 {
        let l = self.lambda;
        (-l * (k + 1.0)).exp() * (-l * (self.n - k - 1.0)).exp_m1() / (-l * self.n).exp_m1()
    }
    fn summary(&self) -> [f64; 4] {
        let (l, n) = (self.lambda, self.n);
        let (z, zn) = ((-l).exp(), (-l * n).exp());
        let mean = z / (1.0 - z) - n * zn / (1.0 - zn);
        let var = z / (1.0 - z).powi(2) - n * n * zn / (1.0 - zn).powi(2);
        let t = (1.0 - zn) / (1.0 - z);
        let t2 = z * t * t - n * n * zn;
        let skew = z * (1.0 + z) * t.powi(3) - n.powi(3) * zn * (1.0 + zn);
        let kurtosis =
            z * (1.0 + 4.0 * z + z * z) * t.powi(4) - n.powi(4) * zn * (1.0 + 4.0 * zn + zn * zn);
        [mean, var, skew / t2.powf(1.5), kurtosis / t2 / t2]
    }
}

distribution!(
    /// The uniform distribution of the whole numbers from `low` to below `high`.
    RandInt { low, high }
);

impl Kernel for RandInt {
    fn valid(&self) -> bool {
        let whole = |x: f64| x.is_finite() && x == x.floor();
        self.high > self.low && whole(self.low) && whole(self.high)
    }
    fn bounds(&self) -> (f64, f64) {
        (self.low, self.high - 1.0)
    }
    fn mass(&self, _: f64) -> f64 {
        1.0 / (self.high - self.low)
    }
    fn below(&self, k: f64) -> f64 {
        (k - self.low + 1.0) / (self.high - self.low)
    }
    fn above(&self, k: f64) -> f64 {
        (self.high - 1.0 - k) / (self.high - self.low)
    }
    fn summary(&self) -> [f64; 4] {
        let d = self.high - self.low;
        [
            (self.high + self.low - 1.0) / 2.0,
            (d * d - 1.0) / 12.0,
            0.0,
            -6.0 / 5.0 * (d * d + 1.0) / (d * d - 1.0),
        ]
    }
    fn shannon_entropy(&self) -> f64 {
        (self.high - self.low).ln()
    }
}

distribution!(
    /// The symmetric discrete Laplace distribution, `P(k)` falling as `exp(-a |k|)`.
    DLaplace { a }
);

impl Kernel for DLaplace {
    fn valid(&self) -> bool {
        self.a > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
    fn mass(&self, k: f64) -> f64 {
        (self.a / 2.0).tanh() * (-self.a * k.abs()).exp()
    }
    fn below(&self, k: f64) -> f64 {
        let norm = 1.0 + (-self.a).exp();
        if k >= 0.0 {
            1.0 - (-self.a * (k + 1.0)).exp() / norm
        } else {
            (self.a * k).exp() / norm
        }
    }
    fn above(&self, k: f64) -> f64 {
        self.below(-k - 1.0)
    }
    fn summary(&self) -> [f64; 4] {
        let a = self.a;
        let var = 2.0 * (-a).exp() / (-a).exp_m1().powi(2);
        [0.0, var, 0.0, a.cosh() + 2.0]
    }
    fn shannon_entropy(&self) -> f64 {
        let a = self.a;
        a / a.sinh() - (a / 2.0).tanh().ln()
    }
}

distribution!(
    /// The difference of two Poisson variables of the means `mu1` and `mu2`.
    Skellam { mu1, mu2 }
);

impl Skellam {
    /// `P(X <= k)` and `P(X > k)`.
    fn tails(&self, k: f64) -> (f64, f64) {
        // Johnson's relation to the noncentral chi-square distribution.
        let (below, above) = if k < 0.0 {
            chi_square(2.0 * self.mu2, -2.0 * k, 2.0 * self.mu1)
        } else {
            let (p, q) = chi_square(2.0 * self.mu1, 2.0 * (k + 1.0), 2.0 * self.mu2);
            (q, p)
        };
        let deviations = (k + 0.5 - (self.mu1 - self.mu2)) / (self.mu1 + self.mu2).sqrt();
        if below.is_nan() && deviations.abs() > 40.0 {
            // Too far out to compute, and to differ from 0 and 1.
            let below = if deviations > 0.0 { 1.0 } else { 0.0 };
            return (below, 1.0 - below);
        }
        (below, above)
    }
}

impl Kernel for Skellam {
    fn valid(&self) -> bool {
        self.mu1 > 0.0 && self.mu2 > 0.0 && self.mu1.is_finite() && self.mu2.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
    fn mass(&self, k: f64) -> f64 {
        self.log_mass(k).exp()
    }
    fn log_mass(&self, k: f64) -> f64 {
        let (mu1, mu2) = (self.mu1, self.mu2);
        let bessel = ive(k.abs(), 2.0 * (mu1 * mu2).sqrt());
        if bessel > 1e-290 {
            return -(mu1.sqrt() - mu2.sqrt()).powi(2) + k / 2.0 * (mu1 / mu2).ln() + bessel.ln();
        }
        // The Bessel function is out of range: its series.
        let (mu, m) = (if k >= 0.0 { mu1 } else { mu2 }, k.abs());
        let series = tail(0.0, f64::INFINITY, 1.0, |j| {
            mu1 * mu2 / ((j + 1.0) * (m + j + 1.0))
        });
        -mu1 - mu2 + xlogy(m, mu) - gammaln(m + 1.0) + series.ln()
    }
    fn below(&self, k: f64) -> f64 {
        self.tails(k).0
    }
    fn above(&self, k: f64) -> f64 {
        self.tails(k).1
    }
    fn summary(&self) -> [f64; 4] {
        let (mean, var) = (self.mu1 - self.mu2, self.mu1 + self.mu2);
        [mean, var, mean / var.powi(3).sqrt(), 1.0 / var]
    }
}

distribution!(
    /// The Yule-Simon distribution.
    YuleSimon { alpha }
);

impl Kernel for YuleSimon {
    fn valid(&self) -> bool {
        self.alpha > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (1.0, f64::INFINITY)
    }
    fn mass(&self, k: f64) -> f64 {
        self.alpha * beta(k, self.alpha + 1.0)
    }
    fn log_mass(&self, k: f64) -> f64 {
        self.alpha.ln() + betaln(k, self.alpha + 1.0)
    }
    fn below(&self, k: f64) -> f64 {
        -self.log_above(k).exp_m1()
    }
    fn above(&self, k: f64) -> f64 {
        k * beta(k, self.alpha + 1.0)
    }
    fn log_above(&self, k: f64) -> f64 {
        k.ln() + betaln(k, self.alpha + 1.0)
    }
    fn summary(&self) -> [f64; 4] {
        let a = self.alpha;
        let mean = if a <= 1.0 {
            f64::INFINITY
        } else {
            a / (a - 1.0)
        };
        let var = if a <= 1.0 {
            f64::NAN
        } else if a > 2.0 {
            a * a / ((a - 2.0) * (a - 1.0).powi(2))
        } else {
            f64::INFINITY
        };
        let skew = if a <= 2.0 {
            f64::NAN
        } else if a > 3.0 {
            (a - 2.0).sqrt() * (a + 1.0).powi(2) / (a * (a - 3.0))
        } else {
            f64::INFINITY
        };
        let kurtosis = if a <= 2.0 {
            f64::NAN
        } else if a > 4.0 {
            a + 3.0 + (11.0 * a.powi(3) - 49.0 * a - 22.0) / (a * (a - 4.0) * (a - 3.0))
        } else {
            f64::INFINITY
        };
        [mean, var, skew, kurtosis]
    }
}

distribution!(
    /// The logarithmic series distribution.
    LogSer { p }
);

impl Kernel for LogSer {
    fn valid(&self) -> bool {
        self.p > 0.0 && self.p < 1.0
    }
    fn bounds(&self) -> (f64, f64) {
        (1.0, f64::INFINITY)
    }
    fn mass(&self, k: f64) -> f64 {
        -self.p.powf(k) / k / (-self.p).ln_1p()
    }
    fn log_mass(&self, k: f64) -> f64 {
        k * self.p.ln() - k.ln() - (-(-self.p).ln_1p()).ln()
    }
    fn below(&self, k: f64) -> f64 {
        if k <= 100.0 {
            sum(1.0, k, |j| self.mass(j))
        } else {
            1.0 - self.above(k)
        }
    }
    fn above(&self, k: f64) -> f64 {
        // The sum of p^j / j above k.
        let (p, next) = (self.p, k + 1.0);
        let sum = if p <= 0.99 {
            let ratio = |j: f64| p * j / (j + 1.0);
            (next * p.ln() - next.ln()).exp() * tail(next, f64::INFINITY, 1.0, ratio)
        } else {
            // Too many terms: the incomplete beta function with b near 0.
            const TINY: f64 = 1e-30;
            betainc(next, TINY, p) * beta(next, TINY)
        };
        -sum / (-p).ln_1p()
    }
    fn summary(&self) -> [f64; 4] {
        let p = self.p;
        let r = (-p).ln_1p();
        let mean = p / (p - 1.0) / r;
        let m2 = -p / r / (p - 1.0).powi(2);
        let var = m2 - mean * mean;
        let m3 = -p / r * (1.0 + p) / (1.0 - p).powi(3);
        let mu3 = m3 - 3.0 * mean * m2 + 2.0 * mean.powi(3);
        let m4 = -p / r
            * (1.0 / (p - 1.0).powi(2) - 6.0 * p / (p - 1.0).powi(3)
                + 6.0 * p * p / (p - 1.0).powi(4));
        let mu4 = m4 - 4.0 * m3 * mean + 6.0 * m2 * mean * mean - 3.0 * mean.powi(4);
        [mean, var, mu3 / var.powf(1.5), mu4 / (var * var) - 3.0]
    }
}

distribution!(
    /// Zipf's distribution, `P(k)` falling as `k^-a`, for `a > 1`.
    Zipf { a }
);

impl Kernel for Zipf {
    fn valid(&self) -> bool {
        self.a > 1.0
    }
    fn bounds(&self) -> (f64, f64) {
        (1.0, f64::INFINITY)
    }
    fn mass(&self, k: f64) -> f64 {
        k.powf(-self.a) / zeta(self.a, 1.0)
    }
    fn log_mass(&self, k: f64) -> f64 {
        -self.a * k.ln() - zeta(self.a, 1.0).ln()
    }
    fn below(&self, k: f64) -> f64 {
        if k <= 100.0 {
            sum(1.0, k, |j| self.mass(j))
        } else {
            1.0 - self.above(k)
        }
    }
    fn above(&self, k: f64) -> f64 {
        zeta(self.a, k + 1.0) / zeta(self.a, 1.0)
    }
    fn summary(&self) -> [f64; 4] {
        let a = self.a;
        let moment = |n: f64| {
            if a > n + 1.0 {
                zeta(a - n, 1.0) / zeta(a, 1.0)
            } else {
                f64::INFINITY
            }
        };
        let [m1, m2, m3, m4] = [1.0, 2.0, 3.0, 4.0].map(moment);
        let var = if m1.is_finite() {
            m2 - m1 * m1
        } else {
            f64::INFINITY
        };
        let mu3 = (-m1 * m1 - 3.0 * var) * m1 + m3;
        let mu4 = ((-m1 * m1 - 6.0 * var) * m1 - 4.0 * mu3) * m1 + m4;
        [m1, var, mu3 / var.powf(1.5), mu4 / (var * var) - 3.0]
    }
}

/// `m^-a + (m + 1)^-a + ... + n^-a` of whole `1 <= m` and `n`, in a time that does not grow with
/// `n`: the first terms one by one, the rest by the formula of Euler and Maclaurin.
fn harmonic(m: f64, n: f64, a: f64) -> f64 {
    let from = (2.0 * a.abs()).max(20.0);
    let mut total = 0.0;
    let mut k = m;
    // A few terms are summed as they are: the formula would subtract nearly equal numbers.
    while k <= n && (k < from || n - k < 32.0) {
        let term = k.powf(-a);
        total += term;
        if a > 1.0 && term <= 1e-18 * total {
            return total;
        }
        k += 1.0;
    }
    if k > n {
        return total;
    }
    let span = ((n - k) / k).ln_1p();
    let integral = if a == 1.0 {
        span
    } else {
        k.powf(1.0 - a) * ((1.0 - a) * span).exp_m1() / (1.0 - a)
    };
    let (low, high) = (k.powf(-a), n.powf(-a));
    total += integral + (low + high) / 2.0;
    // B_2j / (2j)! times the difference of the derivatives of order 2j - 1.
    let coefficients = [
        1.0 / 12.0,
        -1.0 / 720.0,
        1.0 / 30_240.0,
        -1.0 / 1_209_600.0,
        1.0 / 47_900_160.0,
    ];
    let (mut low, mut high, mut order) = (low * a / k, high * a / n, a);
    for c in coefficients {
        total += c * (low - high);
        let rising = (order + 1.0) * (order + 2.0);
        low *= rising / (k * k);
        high *= rising / (n * n);
        order += 2.0;
    }
    total
}

distribution!(
    /// Zipf's distribution of the values 1 to `n`, for `a >= 0`.
    Zipfian { a, n }
);

impl Kernel for Zipfian {
    fn valid(&self) -> bool {
        self.a >= 0.0 && count(self.n) && self.n >= 1.0 && self.n < 2_147_483_648.0
    }
    fn bounds(&self) -> (f64, f64) {
        (1.0, self.n)
    }
    fn mass(&self, k: f64) -> f64 {
        k.powf(-self.a) / harmonic(1.0, self.n, self.a)
    }
    fn below(&self, k: f64) -> f64 {
        harmonic(1.0, k, self.a) / harmonic(1.0, self.n, self.a)
    }
    fn above(&self, k: f64) -> f64 {
        harmonic(k + 1.0, self.n, self.a) / harmonic(1.0, self.n, self.a)
    }
    fn summary(&self) -> [f64; 4] {
        let [h, h1, h2, h3, h4] =
            [0.0, 1.0, 2.0, 3.0, 4.0].map(|i| harmonic(1.0, self.n, self.a - i));
        let top = h2 * h - h1 * h1;
        let var = top / (h * h);
        let skew =
            (h3 / h - 3.0 * h1 * h2 / (h * h) + 2.0 * h1.powi(3) / h.powi(3)) / var.powf(1.5);
        let kurtosis = (h.powi(3) * h4 - 4.0 * h * h * h1 * h3 + 6.0 * h * h1 * h1 * h2
            - 3.0 * h1.powi(4))
            / (top * top);
        [h1 / h, var, skew, kurtosis - 3.0]
    }
}

distribution!(
    /// A binomial variable whose probability has the beta distribution `(a, b)`.
    BetaBinom { n, a, b }
);

impl Kernel for BetaBinom {
    fn valid(&self) -> bool {
        count(self.n) && self.a > 0.0 && self.b > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, self.n)
    }
    fn mass(&self, k: f64) -> f64 {
        self.log_mass(k).exp()
    }
    fn log_mass(&self, k: f64) -> f64 {
        let (n, a, b) = (self.n, self.a, self.b);
        -(n + 1.0).ln() - betaln(n - k + 1.0, k + 1.0) + betaln(k + a, n - k + b) - betaln(a, b)
    }
    fn below(&self, k: f64) -> f64 {
        sides(k, self.summary()[0], self.bounds(), |j| self.mass(j)).0
    }
    fn above(&self, k: f64) -> f64 {
        sides(k, self.summary()[0], self.bounds(), |j| self.mass(j)).1
    }
    fn quantile(&self, q: f64) -> f64 {
        walk(self.bounds(), q, |j| self.mass(j))
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        walk_down(self.bounds(), q, |j| self.mass(j))
    }
    fn summary(&self) -> [f64; 4] {
        let (n, a, b) = (self.n, self.a, self.b);
        let p = a / (a + b);
        let q = 1.0 - p;
        let var = n * (a + b + n) * p * q / (a + b + 1.0);
        let skew = 1.0 / var.sqrt() * (a + b + 2.0 * n) * (b - a) / ((a + b + 2.0) * (a + b));
        let mut k = (a + b) * (a + b - 1.0 + 6.0 * n);
        k += 3.0 * a * b * (n - 2.0);
        k += 6.0 * n * n;
        k -= 3.0 * p * b * n * (6.0 - n);
        k -= 18.0 * p * q * n * n;
        k *= (a + b).powi(2) * (1.0 + a + b);
        k /= n * a * b * (a + b + 2.0) * (a + b + 3.0) * (a + b + n);
        [n * p, var, skew, k - 3.0]
    }
}

distribution!(
    /// A negative binomial variable whose probability has the beta distribution `(a, b)`.
    BetaNBinom { n, a, b }
);

impl Kernel for BetaNBinom {
    fn valid(&self) -> bool {
        count(self.n) && self.a > 0.0 && self.b > 0.0
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn mass(&self, k: f64) -> f64 {
        self.log_mass(k).exp()
    }
    fn log_mass(&self, k: f64) -> f64 {
        let (n, a, b) = (self.n, self.a, self.b);
        if n == 0.0 {
            return if k == 0.0 { 0.0 } else { f64::NEG_INFINITY };
        }
        -(n + k).ln() - betaln(n, k + 1.0) + betaln(a + n, b + k) - betaln(a, b)
    }
    fn below(&self, k: f64) -> f64 {
        sum(0.0, k, |j| self.mass(j))
    }
    fn quantile(&self, q: f64) -> f64 {
        walk(self.bounds(), q, |j| self.mass(j))
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        walk(self.bounds(), 1.0 - q, |j| self.mass(j))
    }
    fn summary(&self) -> [f64; 4] {
        let (n, a, b) = (self.n, self.a, self.b);
        let above = |least: f64, value: f64| if a > least { value } else { f64::INFINITY };
        let mean = above(1.0, n * b / (a - 1.0));
        let var = above(
            2.0,
            n * b * (n + a - 1.0) * (a + b - 1.0) / ((a - 2.0) * (a - 1.0).powi(2)),
        );
        let skew = above(
            3.0,
            (2.0 * n + a - 1.0) * (2.0 * b + a - 1.0)
                / (a - 3.0)
                / (n * b * (n + a - 1.0) * (b + a - 1.0) / (a - 2.0)).sqrt(),
        );
        let top = (a - 1.0).powi(2) * (a * a + a * (6.0 * b - 1.0) + 6.0 * (b - 1.0) * b)
            + 3.0
                * n
                * n
                * ((a + 5.0) * b * b + (a + 5.0) * (a - 1.0) * b + 2.0 * (a - 1.0).powi(2))
            + 3.0
                * (a - 1.0)
                * n
                * ((a + 5.0) * b * b + (a + 5.0) * (a - 1.0) * b + 2.0 * (a - 1.0).powi(2));
        let bottom = (a - 4.0) * (a - 3.0) * b * n * (a + b - 1.0) * (a + n - 1.0);
        let kurtosis = above(4.0, (a - 2.0) * top / bottom - 3.0);
        [mean, var, skew, kurtosis]
    }
}

distribution!(
    /// The number of successes drawn before the `r`th failure from an urn of `total` balls, of
    /// which `good` are successes, without putting them back.
    NHyperGeom { total, good, r }
);

impl Kernel for NHyperGeom {
    fn valid(&self) -> bool {
        count(self.total)
            && count(self.good)
            && count(self.r)
            && self.good <= self.total
            && self.r <= self.total - self.good
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, self.good)
    }
    fn mass(&self, k: f64) -> f64 {
        self.log_mass(k).exp()
    }
    fn log_mass(&self, k: f64) -> f64 {
        let (m, n, r) = (self.total, self.good, self.r);
        if r == 0.0 && k == 0.0 {
            return 0.0;
        }
        -betaln(k + 1.0, r) + betaln(k + r, 1.0) - betaln(n - k + 1.0, m - r - n + 1.0)
            + betaln(m - r - k + 1.0, 1.0)
            + betaln(n + 1.0, m - n + 1.0)
            - betaln(m + 1.0, 1.0)
    }
    fn below(&self, k: f64) -> f64 {
        sides(k, self.summary()[0], self.bounds(), |j| self.mass(j)).0
    }
    fn above(&self, k: f64) -> f64 {
        sides(k, self.summary()[0], self.bounds(), |j| self.mass(j)).1
    }
    fn quantile(&self, q: f64) -> f64 {
        walk(self.bounds(), q, |j| self.mass(j))
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        walk_down(self.bounds(), q, |j| self.mass(j))
    }
    fn summary(&self) -> [f64; 4] {
        let (m, n, r) = (self.total, self.good, self.r);
        let mean = r * n / (m - n + 1.0);
        let var = r * (m + 1.0) * n / ((m - n + 1.0) * (m - n + 2.0)) * (1.0 - r / (m - n + 1.0));
        [mean, var, f64::NAN, f64::NAN]
    }
}

/// The values of the hypergeometric distributions.
fn urn(total: f64, good: f64, draws: f64) -> (f64, f64) {
    ((draws - (total - good)).max(0.0), draws.min(good))
}

fn urn_is_valid(total: f64, good: f64, draws: f64) -> bool {
    count(total) && count(good) && count(draws) && good <= total && draws <= total
}

distribution!(
    /// The number of successes in `draws` from an urn of `total` balls, of which `good` are
    /// successes, without putting them back.
    HyperGeom { total, good, draws }
);

impl HyperGeom {
    /// `P(k + step) / P(k)`
    fn ratio(&self, k: f64, step: f64) -> f64 {
        let (m, n, d) = (self.total, self.good, self.draws);
        if step > 0.0 {
            (n - k) * (d - k) / ((k + 1.0) * (m - n - d + k + 1.0))
        } else {
            k * (m - n - d + k) / ((n - k + 1.0) * (d - k + 1.0))
        }
    }

    /// The logarithm of the probability of the side of `k` away from the mean, and whether it is
    /// the lower one.
    fn side(&self, k: f64) -> (f64, bool) {
        let (a, b) = self.bounds();
        let lower = k < self.draws * (self.good / self.total);
        let (from, end, step) = if lower {
            (k, a, -1.0)
        } else {
            (k + 1.0, b, 1.0)
        };
        let sum = tail(from, end, step, |j| self.ratio(j, step));
        (self.log_mass(from) + sum.ln(), lower)
    }
}

impl Kernel for HyperGeom {
    fn valid(&self) -> bool {
        self.total > 0.0 && urn_is_valid(self.total, self.good, self.draws)
    }
    fn bounds(&self) -> (f64, f64) {
        urn(self.total, self.good, self.draws)
    }
    fn mass(&self, k: f64) -> f64 {
        // Loader's form: three binomial probabilities, each exact to rounding.
        let (total, good, draws) = (self.total, self.good, self.draws);
        let p = draws / total;
        let binom = |n: f64, k: f64| Binom { n, p }.mass(k);
        binom(good, k) * binom(total - good, draws - k) / binom(total, draws)
    }
    fn log_mass(&self, k: f64) -> f64 {
        let m = self.mass(k);
        if m > 1e-290 {
            return m.ln();
        }
        let (total, good, draws) = (self.total, self.good, self.draws);
        let bad = total - good;
        betaln(good + 1.0, 1.0) + betaln(bad + 1.0, 1.0) + betaln(total - draws + 1.0, draws + 1.0)
            - betaln(k + 1.0, good - k + 1.0)
            - betaln(draws - k + 1.0, bad - draws + k + 1.0)
            - betaln(total + 1.0, 1.0)
    }
    fn below(&self, k: f64) -> f64 {
        match self.side(k) {
            (log, true) => log.exp(),
            (log, false) => -log.exp_m1(),
        }
    }
    fn above(&self, k: f64) -> f64 {
        match self.side(k) {
            (log, true) => -log.exp_m1(),
            (log, false) => log.exp(),
        }
    }
    fn log_below(&self, k: f64) -> f64 {
        match self.side(k) {
            (log, true) => log,
            (log, false) => (-log.exp()).ln_1p(),
        }
    }
    fn log_above(&self, k: f64) -> f64 {
        match self.side(k) {
            (log, true) => (-log.exp()).ln_1p(),
            (log, false) => log,
        }
    }
    fn summary(&self) -> [f64; 4] {
        let (m, big, n) = (self.total, self.good, self.draws);
        let small = m - big;
        let mean = n * (big / m);
        let var = n * (big / m) * (small / m) * ((m - n) / (m - 1.0));
        let skew = (m - 2.0 * big) * (m - 1.0).sqrt() * (m - 2.0 * n)
            / ((n * big * small * (m - n)).sqrt() * (m - 2.0));
        let mut k = (m * (m + 1.0) - 6.0 * n * (m - n) - 6.0 * big * small) * (m - 1.0) * m * m;
        k += 6.0 * big * n * (m - n) * small * (5.0 * m - 6.0);
        k /= big * n * (m - n) * small * (m - 2.0) * (m - 3.0);
        [mean, var, skew, k]
    }
    fn shannon_entropy(&self) -> f64 {
        let (a, b) = self.bounds();
        sum(a, b, |k| {
            let p = self.mass(k);
            -xlogy(p, p)
        })
    }
}

distribution!(
    /// Fisher's noncentral hypergeometric distribution: independent binomial draws of the two
    /// kinds, with the odds `odds` between them, given that they are `draws` together.
    NcHypergeomFisher {
        total,
        good,
        draws,
        odds
    }
);

impl NcHypergeomFisher {
    /// `P(k + step) / P(k)`
    fn ratio(&self, k: f64, step: f64) -> f64 {
        let (m, n, d, w) = (self.total, self.good, self.draws, self.odds);
        if step > 0.0 {
            (n - k) * (d - k) * w / ((k + 1.0) * (m - n - d + k + 1.0))
        } else {
            k * (m - n - d + k) / ((n - k + 1.0) * (d - k + 1.0) * w)
        }
    }

    /// The most likely value, and the logarithm of the sum of all probabilities relative to it.
    fn mode(&self) -> (f64, f64) {
        let (a, b) = self.bounds();
        let mode = least((a, b), |k| Some(k >= b || self.ratio(k, 1.0) < 1.0));
        let up = tail(mode, b, 1.0, |j| self.ratio(j, 1.0));
        let down = tail(mode, a, -1.0, |j| self.ratio(j, -1.0));
        (mode, (up + down - 1.0).ln())
    }

    /// The logarithm of `P(k)`, for the mode and the sum of [`Self::mode`].
    fn log_at(&self, k: f64, (mode, sum): (f64, f64)) -> f64 {
        if (k - mode).abs() > TERMS {
            return f64::NAN;
        }
        let step = if k > mode { 1.0 } else { -1.0 };
        let (mut j, mut log, mut product) = (mode, 0.0, 1.0_f64);
        while j != k {
            product *= self.ratio(j, step);
            if !(1e-200..1e200).contains(&product) {
                log += product.ln();
                product = 1.0;
            }
            j += step;
        }
        log + product.ln() - sum
    }

    fn side(&self, k: f64) -> (f64, bool) {
        let (a, b) = self.bounds();
        let at = self.mode();
        let lower = k < at.0;
        let (from, end, step) = if lower {
            (k, a, -1.0)
        } else {
            (k + 1.0, b, 1.0)
        };
        let sum = tail(from, end, step, |j| self.ratio(j, step));
        (self.log_at(from, at) + sum.ln(), lower)
    }
}

impl Kernel for NcHypergeomFisher {
    fn valid(&self) -> bool {
        urn_is_valid(self.total, self.good, self.draws) && self.odds > 0.0 && self.odds.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        urn(self.total, self.good, self.draws)
    }
    fn mass(&self, k: f64) -> f64 {
        self.log_mass(k).exp()
    }
    fn log_mass(&self, k: f64) -> f64 {
        self.log_at(k, self.mode())
    }
    fn below(&self, k: f64) -> f64 {
        match self.side(k) {
            (log, true) => log.exp(),
            (log, false) => -log.exp_m1(),
        }
    }
    fn above(&self, k: f64) -> f64 {
        match self.side(k) {
            (log, true) => -log.exp_m1(),
            (log, false) => log.exp(),
        }
    }
    fn summary(&self) -> [f64; 4] {
        let (a, b) = self.bounds();
        let (mode, total) = self.mode();
        // Sums of (k - mode)^i P(k) relative to the mode.
        let mut sums = [0.0; 3];
        for (end, step) in [(b, 1.0), (a, -1.0)] {
            let (mut k, mut term, mut n) = (mode, 1.0, 0.0);
            while k != end {
                term *= self.ratio(k, step);
                k += step;
                n += 1.0;
                let off = k - mode;
                sums[0] += term;
                sums[1] += off * term;
                sums[2] += off * off * term;
                if off * off * term <= 1e-18 * sums[2] {
                    break;
                }
                if n > TERMS || term.is_nan() {
                    return [f64::NAN; 4];
                }
            }
        }
        let norm = total.exp();
        let (first, second) = (sums[1] / norm, sums[2] / norm);
        [mode + first, second - first * first, f64::NAN, f64::NAN]
    }
}

distribution!(
    /// Wallenius' noncentral hypergeometric distribution: balls drawn one by one, each with a
    /// chance in proportion to its weight, `odds` for the successes and 1 for the others.
    NcHypergeomWallenius {
        total,
        good,
        draws,
        odds
    }
);

impl NcHypergeomWallenius {
    /// [`Self::draw`] of the parameters last asked for on this thread, which are usually the
    /// next ones too: a quantile and samples ask many times.
    fn table(&self) -> Option<Rc<(f64, Vec<f64>)>> {
        type Last = Option<(NcHypergeomWallenius, Option<Rc<(f64, Vec<f64>)>>)>;
        thread_local!(static LAST: RefCell<Last> = const { RefCell::new(None) });
        LAST.with_borrow_mut(|last| match last {
            Some((of, table)) if of == self => table.clone(),
            _ => {
                let table = self.draw().map(Rc::new);
                *last = Some((*self, table.clone()));
                table
            }
        })
    }

    /// The probabilities from the value given on, by following the draws. Those below 1e-100 at
    /// the ends are dropped. None if that would take too long.
    fn draw(&self) -> Option<(f64, Vec<f64>)> {
        let (bad, w) = (self.total - self.good, self.odds);
        if self.draws > TERMS {
            return None;
        }
        let (mut first, mut p, mut work) = (0.0, vec![1.0_f64], 0.0);
        for drawn in 0..self.draws as usize {
            work += p.len() as f64;
            if work > 3e8 {
                return None;
            }
            let mut next = vec![0.0; p.len() + 1];
            for (i, &here) in p.iter().enumerate() {
                let taken = first + i as f64;
                let good = (self.good - taken) * w;
                let others = bad - (drawn as f64 - taken);
                let each = here / (good + others);
                next[i + 1] += each * good;
                next[i] += each * others;
            }
            let start = next.iter().position(|&x| x > 1e-100)?;
            let end = next.iter().rposition(|&x| x > 1e-100)?;
            next.truncate(end + 1);
            next.drain(..start);
            first += start as f64;
            p = next;
        }
        Some((first, p))
    }

    fn part(&self, keep: impl Fn(f64) -> bool) -> f64 {
        let Some(table) = self.table() else {
            return f64::NAN;
        };
        let (first, p) = (table.0, &table.1);
        let kept = p
            .iter()
            .enumerate()
            .filter(|(i, _)| keep(first + *i as f64));
        kept.map(|(_, p)| p).sum()
    }
}

impl Kernel for NcHypergeomWallenius {
    fn valid(&self) -> bool {
        urn_is_valid(self.total, self.good, self.draws) && self.odds > 0.0 && self.odds.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        urn(self.total, self.good, self.draws)
    }
    fn mass(&self, k: f64) -> f64 {
        self.part(|j| j == k)
    }
    fn below(&self, k: f64) -> f64 {
        self.part(|j| j <= k)
    }
    fn above(&self, k: f64) -> f64 {
        self.part(|j| j > k)
    }
    fn summary(&self) -> [f64; 4] {
        let Some(table) = self.table() else {
            return [f64::NAN; 4];
        };
        let (first, p) = (table.0, &table.1);
        let total: f64 = p.iter().sum();
        let moment = |f: &dyn Fn(f64) -> f64| {
            let terms = p.iter().enumerate().map(|(i, p)| p * f(first + i as f64));
            terms.sum::<f64>() / total
        };
        let mean = moment(&|k| k);
        [mean, moment(&|k| (k - mean).powi(2)), f64::NAN, f64::NAN]
    }
}

/// The probabilities of 0 to `p.len()` successes in independent tries that succeed with the
/// probabilities `p`: the Poisson binomial distribution. All NaN if one of `p` is not a
/// probability.
///
/// ```
/// use sciers::stats::distributions::poisson_binomial;
///
/// assert_eq!(poisson_binomial(&[0.5, 0.5]), [0.25, 0.5, 0.25]);
/// ```
pub fn poisson_binomial(p: &[f64]) -> Vec<f64> {
    let mut mass = vec![0.0; p.len() + 1];
    if !p.iter().all(|p| (0.0..=1.0).contains(p)) {
        mass.fill(f64::NAN);
        return mass;
    }
    mass[0] = 1.0;
    for (tries, &p) in p.iter().enumerate() {
        for k in (1..=tries + 1).rev() {
            mass[k] = mass[k] * (1.0 - p) + mass[k - 1] * p;
        }
        mass[0] *= 1.0 - p;
    }
    mass
}
