//! Probability distributions: the univariate ones of `scipy.stats`, in their standard form.
//!
//! A distribution is a value that holds its shape parameters. Location and scale are not part of
//! it: the density of a variable with location `l` and scale `s` is `pdf((x - l) / s) / s`, and
//! its quantiles are `l + s * ppf(q)`.
//!
//! ```
//! use sciers::stats::distributions::{Binom, Continuous, Discrete, Gamma};
//!
//! let g = Gamma { a: 2.0 };
//! assert!((g.cdf(g.ppf(0.3)) - 0.3).abs() < 1e-12);
//! assert_eq!(g.stats()[0], 2.0); // the mean
//!
//! assert!((Binom { n: 4.0, p: 0.5 }.pmf(2.0) - 0.375).abs() < 1e-15);
//! ```
//!
//! Every method takes and gives single numbers. Parameters outside their domain give NaN, and so
//! does a NaN argument. [`function`] finds a method by the names SciPy uses, to call on arrays.

mod continuous;
mod discrete;

pub use continuous::{
    Beta, Cauchy, Chi, Chi2, Expon, F, Gamma, GumbelL, GumbelR, HalfNorm, InvGamma, Laplace,
    LogNorm, Logistic, Norm, Pareto, Rayleigh, T, TruncNorm, Uniform, WeibullMax, WeibullMin,
};
pub use discrete::{
    BetaBinom, BetaNBinom, Binom, Boltzmann, DLaplace, Geom, HyperGeom, LogSer, NBinom, NHyperGeom,
    NcHypergeomFisher, NcHypergeomWallenius, Planck, Poisson, RandInt, Skellam, YuleSimon, Zipf,
    Zipfian, poisson_binomial,
};

use crate::special::Function;

/// What a continuous distribution is made of. The arguments are inside the support and the
/// parameters are valid.
mod continuous_kernel {
    pub trait Kernel {
        fn valid(&self) -> bool {
            true
        }
        fn bounds(&self) -> (f64, f64) {
            (f64::NEG_INFINITY, f64::INFINITY)
        }
        fn density(&self, x: f64) -> f64;
        fn log_density(&self, x: f64) -> f64 {
            self.density(x).ln()
        }
        fn below(&self, x: f64) -> f64;
        fn above(&self, x: f64) -> f64 {
            1.0 - self.below(x)
        }
        fn log_below(&self, x: f64) -> f64 {
            let p = self.below(x);
            if p < 0.5 {
                p.ln()
            } else {
                (-self.above(x)).ln_1p()
            }
        }
        fn log_above(&self, x: f64) -> f64 {
            let q = self.above(x);
            if q < 0.5 {
                q.ln()
            } else {
                (-self.below(x)).ln_1p()
            }
        }
        fn quantile(&self, q: f64) -> f64;
        fn upper_quantile(&self, q: f64) -> f64 {
            self.quantile(1.0 - q)
        }
        /// Mean, variance, skewness and excess kurtosis.
        fn summary(&self) -> [f64; 4];
        fn differential_entropy(&self) -> f64;
    }
}

/// What a discrete distribution is made of. The parameters are valid.
mod discrete_kernel {
    pub trait Kernel {
        fn valid(&self) -> bool;
        /// The least and the greatest value, whole numbers or infinite.
        fn bounds(&self) -> (f64, f64);
        fn mass(&self, k: f64) -> f64;
        fn log_mass(&self, k: f64) -> f64 {
            self.mass(k).ln()
        }
        /// `P(X <= k)` of a whole `k` from the least value to below the greatest.
        fn below(&self, k: f64) -> f64;
        /// `P(X > k)`.
        fn above(&self, k: f64) -> f64 {
            1.0 - self.below(k)
        }
        fn log_below(&self, k: f64) -> f64 {
            let p = self.below(k);
            if p < 0.5 {
                p.ln()
            } else {
                (-self.above(k)).ln_1p()
            }
        }
        fn log_above(&self, k: f64) -> f64 {
            let q = self.above(k);
            if q < 0.5 {
                q.ln()
            } else {
                (-self.below(k)).ln_1p()
            }
        }
        /// The least `k` with `below(k) >= q`.
        fn quantile(&self, q: f64) -> f64 {
            // A probability within rounding of `q` reaches it.
            let q = q * (1.0 - f64::EPSILON);
            super::discrete::least(self.bounds(), |k| {
                let p = self.below(k);
                (!p.is_nan()).then_some(p >= q)
            })
        }
        /// The least `k` with `above(k) <= q`.
        fn upper_quantile(&self, q: f64) -> f64 {
            let q = q * (1.0 + f64::EPSILON);
            super::discrete::least(self.bounds(), |k| {
                let p = self.above(k);
                (!p.is_nan()).then_some(p <= q)
            })
        }
        /// Mean, variance, skewness and excess kurtosis. NaN where there is no closed form.
        fn summary(&self) -> [f64; 4];
        /// NaN where there is no closed form.
        fn shannon_entropy(&self) -> f64 {
            f64::NAN
        }
    }
}

/// A continuous distribution. The crate implements it for its distributions.
pub trait Continuous: continuous_kernel::Kernel {
    /// The least and the greatest value, NaN for parameters outside their domain.
    fn support(&self) -> (f64, f64) {
        if self.valid() {
            self.bounds()
        } else {
            (f64::NAN, f64::NAN)
        }
    }

    /// The probability density.
    fn pdf(&self, x: f64) -> f64 {
        let (a, b) = self.support();
        if x.is_nan() || a.is_nan() {
            f64::NAN
        } else if x < a || x > b || x.is_infinite() {
            0.0
        } else {
            self.density(x)
        }
    }

    /// The logarithm of the density.
    fn logpdf(&self, x: f64) -> f64 {
        let (a, b) = self.support();
        if x.is_nan() || a.is_nan() {
            f64::NAN
        } else if x < a || x > b || x.is_infinite() {
            f64::NEG_INFINITY
        } else {
            self.log_density(x)
        }
    }

    /// `P(X <= x)`.
    fn cdf(&self, x: f64) -> f64 {
        inside(self.support(), x, 0.0, 1.0, |x| self.below(x))
    }

    /// `P(X > x)`, exact where that is small.
    fn sf(&self, x: f64) -> f64 {
        inside(self.support(), x, 1.0, 0.0, |x| self.above(x))
    }

    /// The logarithm of [`Continuous::cdf`].
    fn logcdf(&self, x: f64) -> f64 {
        inside(self.support(), x, f64::NEG_INFINITY, 0.0, |x| {
            self.log_below(x)
        })
    }

    /// The logarithm of [`Continuous::sf`].
    fn logsf(&self, x: f64) -> f64 {
        inside(self.support(), x, 0.0, f64::NEG_INFINITY, |x| {
            self.log_above(x)
        })
    }

    /// The inverse of [`Continuous::cdf`].
    fn ppf(&self, q: f64) -> f64 {
        let (a, b) = self.support();
        if !(0.0..=1.0).contains(&q) || a.is_nan() {
            f64::NAN
        } else if q == 0.0 {
            a
        } else if q == 1.0 {
            b
        } else {
            self.quantile(q)
        }
    }

    /// The inverse of [`Continuous::sf`].
    fn isf(&self, q: f64) -> f64 {
        let (a, b) = self.support();
        if !(0.0..=1.0).contains(&q) || a.is_nan() {
            f64::NAN
        } else if q == 0.0 {
            b
        } else if q == 1.0 {
            a
        } else {
            self.upper_quantile(q)
        }
    }

    /// Mean, variance, skewness and excess kurtosis. NaN or infinite where they are.
    fn stats(&self) -> [f64; 4] {
        if self.valid() {
            self.summary()
        } else {
            [f64::NAN; 4]
        }
    }

    /// The differential entropy.
    fn entropy(&self) -> f64 {
        if self.valid() {
            self.differential_entropy()
        } else {
            f64::NAN
        }
    }
}

impl<T: continuous_kernel::Kernel> Continuous for T {}

fn inside((a, b): (f64, f64), x: f64, under: f64, over: f64, f: impl Fn(f64) -> f64) -> f64 {
    if x.is_nan() || a.is_nan() {
        f64::NAN
    } else if x <= a {
        under
    } else if x >= b {
        over
    } else {
        // A rounded or failed computation does not leave the range of probabilities.
        f(x).clamp(under.min(over), under.max(over))
    }
}

/// A distribution of whole numbers. The crate implements it for its distributions.
pub trait Discrete: discrete_kernel::Kernel {
    /// The least and the greatest value, NaN for parameters outside their domain.
    fn support(&self) -> (f64, f64) {
        if self.valid() {
            self.bounds()
        } else {
            (f64::NAN, f64::NAN)
        }
    }

    /// `P(X = k)`, 0 if `k` is not a whole number.
    fn pmf(&self, k: f64) -> f64 {
        let (a, b) = self.support();
        if k.is_nan() || a.is_nan() {
            f64::NAN
        } else if k < a || k > b || k.is_infinite() || k != k.floor() {
            0.0
        } else {
            self.mass(k).clamp(0.0, 1.0)
        }
    }

    /// The logarithm of [`Discrete::pmf`].
    fn logpmf(&self, k: f64) -> f64 {
        let (a, b) = self.support();
        if k.is_nan() || a.is_nan() {
            f64::NAN
        } else if k < a || k > b || k.is_infinite() || k != k.floor() {
            f64::NEG_INFINITY
        } else {
            self.log_mass(k)
        }
    }

    /// `P(X <= k)`.
    fn cdf(&self, k: f64) -> f64 {
        steps(self.support(), k, 0.0, 1.0, |k| {
            self.below(k).clamp(0.0, 1.0)
        })
    }

    /// `P(X > k)`.
    fn sf(&self, k: f64) -> f64 {
        steps(self.support(), k, 1.0, 0.0, |k| {
            self.above(k).clamp(0.0, 1.0)
        })
    }

    /// The logarithm of [`Discrete::cdf`].
    fn logcdf(&self, k: f64) -> f64 {
        steps(self.support(), k, f64::NEG_INFINITY, 0.0, |k| {
            self.log_below(k).clamp(f64::NEG_INFINITY, 0.0)
        })
    }

    /// The logarithm of [`Discrete::sf`].
    fn logsf(&self, k: f64) -> f64 {
        steps(self.support(), k, 0.0, f64::NEG_INFINITY, |k| {
            self.log_above(k).clamp(f64::NEG_INFINITY, 0.0)
        })
    }

    /// The least `k` with `cdf(k) >= q`; one less than the least value for `q = 0`, as SciPy.
    fn ppf(&self, q: f64) -> f64 {
        let (a, b) = self.support();
        if !(0.0..=1.0).contains(&q) || a.is_nan() {
            f64::NAN
        } else if q == 0.0 {
            a - 1.0
        } else if q == 1.0 || a == b {
            b
        } else {
            self.quantile(q - rounding(q))
        }
    }

    /// The least `k` with `sf(k) <= q`.
    fn isf(&self, q: f64) -> f64 {
        let (a, b) = self.support();
        if !(0.0..=1.0).contains(&q) || a.is_nan() {
            f64::NAN
        } else if q == 0.0 {
            b
        } else if q == 1.0 {
            a - 1.0
        } else if a == b {
            a
        } else if q * (1.0 + f64::EPSILON) >= 1.0 {
            // Next to 1 every upper tail reaches `q` within rounding: `cdf(k) >= 1 - q` still tells them apart.
            self.quantile(1.0 - q)
        } else {
            self.upper_quantile(q + rounding(q))
        }
    }

    /// Mean, variance, skewness and excess kurtosis. NaN also where there is no closed form.
    fn stats(&self) -> [f64; 4] {
        if self.valid() {
            self.summary()
        } else {
            [f64::NAN; 4]
        }
    }

    /// The entropy, NaN where there is no closed form.
    fn entropy(&self) -> f64 {
        if self.valid() {
            self.shannon_entropy()
        } else {
            f64::NAN
        }
    }
}

impl<T: discrete_kernel::Kernel> Discrete for T {}

/// What a distribution function may be off by: a probability that close to `q` counts as `q`, so that the quantile
/// of an exact `cdf(k)` is `k`.
fn rounding(q: f64) -> f64 {
    8.0 * f64::EPSILON * q.min(1.0 - q)
}

fn steps((a, b): (f64, f64), k: f64, under: f64, over: f64, f: impl Fn(f64) -> f64) -> f64 {
    if k.is_nan() || a.is_nan() {
        f64::NAN
    } else if k < a || k == f64::NEG_INFINITY {
        under
    } else if k >= b || k == f64::INFINITY {
        over
    } else {
        f(k.floor())
    }
}

/// The methods of a distribution as functions of arrays. `$n` is the number of shape parameters,
/// `$p` the name of the slice that holds them in `$d`.
macro_rules! methods {
    ($kind:ident, $method:expr, $n:literal, $p:ident => $d:expr; $($name:ident)*) => {
        match $method {
            $(stringify!($name) => Function::Real {
                args: $n + 1,
                results: 1,
                f: |v, y| {
                    let $p = &v[1..];
                    let _ = $p;
                    y[0] = $kind::$name(&$d, v[0]);
                },
            },)*
            // One argument, unused, when there are no shapes.
            "stats" => Function::Real {
                args: if $n == 0 { 1 } else { $n },
                results: 4,
                f: |$p, y| {
                    let _ = $p;
                    y.copy_from_slice(&$kind::stats(&$d))
                },
            },
            "entropy" => Function::Real {
                args: if $n == 0 { 1 } else { $n },
                results: 1,
                f: |$p, y| {
                    let _ = $p;
                    y[0] = $kind::entropy(&$d)
                },
            },
            _ => return None,
        }
    };
}

macro_rules! continuous {
    ($method:expr, $n:literal, $p:ident => $d:expr) => {
        methods!(Continuous, $method, $n, $p => $d; pdf logpdf cdf sf logcdf logsf ppf isf)
    };
}

macro_rules! discrete {
    ($method:expr, $n:literal, $p:ident => $d:expr) => {
        methods!(Discrete, $method, $n, $p => $d; pmf logpmf cdf sf logcdf logsf ppf isf)
    };
}

/// The method of a distribution by their names in `scipy.stats`, such as `("gamma", "cdf")`.
///
/// `pdf` (or `pmf`), `logpdf`, `cdf`, `sf`, `logcdf`, `logsf`, `ppf` and `isf` take the argument
/// and then the shape parameters. `stats` (four results) and `entropy` take the shape parameters,
/// or one unused number if there are none. `truncnorm` also has `moment`, of the order and the
/// shapes.
///
/// ```
/// use sciers::stats::distributions::function;
/// use sciers::Array;
///
/// let x = Array::from_vec(vec![0.0_f64, 1.0], &[2])?;
/// let a = Array::from_vec(vec![1.0_f64], &[1])?;
/// let y = function("expon", "sf").unwrap().call(&[&x])?;
/// assert_eq!(y.to_vec::<f64>(), Some(vec![1.0, (-1.0_f64).exp()]));
/// assert!(function("gamma", "cdf").unwrap().call(&[&x, &a]).is_ok());
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn function(distribution: &str, method: &str) -> Option<Function> {
    Some(match distribution {
        "norm" => continuous!(method, 0, p => Norm),
        "expon" => continuous!(method, 0, p => Expon),
        "uniform" => continuous!(method, 0, p => Uniform),
        "cauchy" => continuous!(method, 0, p => Cauchy),
        "halfnorm" => continuous!(method, 0, p => HalfNorm),
        "laplace" => continuous!(method, 0, p => Laplace),
        "logistic" => continuous!(method, 0, p => Logistic),
        "rayleigh" => continuous!(method, 0, p => Rayleigh),
        "gumbel_r" => continuous!(method, 0, p => GumbelR),
        "gumbel_l" => continuous!(method, 0, p => GumbelL),
        "gamma" | "erlang" => continuous!(method, 1, p => Gamma { a: p[0] }),
        "chi2" => continuous!(method, 1, p => Chi2 { df: p[0] }),
        "chi" => continuous!(method, 1, p => Chi { df: p[0] }),
        "t" => continuous!(method, 1, p => T { df: p[0] }),
        "invgamma" => continuous!(method, 1, p => InvGamma { a: p[0] }),
        "lognorm" => continuous!(method, 1, p => LogNorm { s: p[0] }),
        "pareto" => continuous!(method, 1, p => Pareto { b: p[0] }),
        "weibull_min" => continuous!(method, 1, p => WeibullMin { c: p[0] }),
        "weibull_max" => continuous!(method, 1, p => WeibullMax { c: p[0] }),
        "beta" => continuous!(method, 2, p => Beta { a: p[0], b: p[1] }),
        "f" => continuous!(method, 2, p => F { dfn: p[0], dfd: p[1] }),
        "truncnorm" if method == "moment" => Function::Three(|n, a, b| {
            // The recursion takes as long as the order is high.
            if (0.0..=1e6).contains(&n) {
                TruncNorm { a, b }.moment(n as u32)
            } else {
                f64::NAN
            }
        }),
        "truncnorm" => continuous!(method, 2, p => TruncNorm { a: p[0], b: p[1] }),

        "binom" => discrete!(method, 2, p => Binom { n: p[0], p: p[1] }),
        "bernoulli" => discrete!(method, 1, p => Binom { n: 1.0, p: p[0] }),
        "betabinom" => discrete!(method, 3, p => BetaBinom { n: p[0], a: p[1], b: p[2] }),
        "nbinom" => discrete!(method, 2, p => NBinom { n: p[0], p: p[1] }),
        "betanbinom" => discrete!(method, 3, p => BetaNBinom { n: p[0], a: p[1], b: p[2] }),
        "geom" => discrete!(method, 1, p => Geom { p: p[0] }),
        "hypergeom" => {
            discrete!(method, 3, p => HyperGeom { total: p[0], good: p[1], draws: p[2] })
        }
        "nhypergeom" => discrete!(method, 3, p => NHyperGeom { total: p[0], good: p[1], r: p[2] }),
        "logser" => discrete!(method, 1, p => LogSer { p: p[0] }),
        "poisson" => discrete!(method, 1, p => Poisson { mu: p[0] }),
        "planck" => discrete!(method, 1, p => Planck { lambda: p[0] }),
        "boltzmann" => discrete!(method, 2, p => Boltzmann { lambda: p[0], n: p[1] }),
        "randint" => discrete!(method, 2, p => RandInt { low: p[0], high: p[1] }),
        "zipf" => discrete!(method, 1, p => Zipf { a: p[0] }),
        "zipfian" => discrete!(method, 2, p => Zipfian { a: p[0], n: p[1] }),
        "dlaplace" => discrete!(method, 1, p => DLaplace { a: p[0] }),
        "skellam" => discrete!(method, 2, p => Skellam { mu1: p[0], mu2: p[1] }),
        "yulesimon" => discrete!(method, 1, p => YuleSimon { alpha: p[0] }),
        "nchypergeom_fisher" => discrete!(method, 4, p => NcHypergeomFisher {
            total: p[0], good: p[1], draws: p[2], odds: p[3]
        }),
        "nchypergeom_wallenius" => discrete!(method, 4, p => NcHypergeomWallenius {
            total: p[0], good: p[1], draws: p[2], odds: p[3]
        }),
        _ => return None,
    })
}
