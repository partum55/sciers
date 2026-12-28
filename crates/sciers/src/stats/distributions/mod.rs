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

/// A distribution as a structure of its shape parameters.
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

mod closed;
mod continuous;
mod discrete;
mod elementary;
mod kstwo;
pub mod multivariate;
mod numeric;
pub mod sampling;
mod stable;

pub use closed::{
    InvGauss, InvWeibull, JohnsonSb, JohnsonSu, Kappa3, Kappa4, LaplaceAsymmetric, Levy, LevyL,
    LogGamma, LogLaplace, Lomax, Maxwell, Mielke, Moyal, Nakagami, PowerLaw, PowerLogNorm,
    PowerNorm, RDist, RecipInvGauss, Reciprocal, Semicircular, SkewCauchy, Trapezoid, Triang,
    TruncExpon, TruncPareto, TruncWeibullMin, TukeyLambda, Wald, WrapCauchy,
};
pub use continuous::{
    Beta, Cauchy, Chi, Chi2, Expon, F, Gamma, GumbelL, GumbelR, HalfNorm, InvGamma, Laplace,
    LogNorm, Logistic, Norm, Pareto, Rayleigh, T, TruncNorm, Uniform, WeibullMax, WeibullMin,
};
pub use discrete::{
    BetaBinom, BetaNBinom, Binom, Boltzmann, DLaplace, Geom, HyperGeom, LogSer, NBinom, NHyperGeom,
    NcHypergeomFisher, NcHypergeomWallenius, Planck, Poisson, RandInt, Skellam, YuleSimon, Zipf,
    Zipfian, poisson_binomial,
};
pub use elementary::{
    Alpha, Anglit, Arcsine, BetaPrime, Bradford, Burr, Burr12, Cosine, DGamma, DParetoLognorm,
    DWeibull, ExponNorm, ExponPow, ExponWeib, FatigueLife, Fisk, FoldCauchy, FoldNorm, GenExpon,
    GenExtreme, GenGamma, GenHalfLogistic, GenLogistic, GenNorm, GenPareto, Gibrat, Gompertz,
    HalfCauchy, HalfGenNorm, HalfLogistic, HypSecant,
};
pub use numeric::{
    Argus, CrystalBall, GaussHyper, GenHyperbolic, GenInvGauss, IrwinHall, JfSkewT, KsOne, KsTwo,
    KsTwoBig, Landau, NoncentralChi2, NoncentralF, NoncentralT, NormInvGauss, Pearson3,
    RelBreitWigner, Rice, SkewNorm, VonMises,
};
pub use stable::{LevyStable, LevyStableS0, StudentizedRange};

use std::sync::atomic::{AtomicBool, Ordering};

use numers::{Array, Result};

use crate::special::{Function, MAX_ARGS, elements};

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
        /// Whether the distribution function goes on past 0 and 1, by 1 over each turn of a
        /// circle.
        fn wraps(&self) -> bool {
            false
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
        /// The `x` with `below(x) = q`, inside the support, by a search unless there is a formula.
        fn quantile(&self, q: f64) -> f64 {
            super::invert(
                |x| self.below(x),
                |x| self.above(x),
                self.bounds(),
                q,
                false,
            )
        }
        /// The `x` with `above(x) = q`.
        fn upper_quantile(&self, q: f64) -> f64 {
            super::invert(|x| self.below(x), |x| self.above(x), self.bounds(), q, true)
        }
        /// Mean, variance, skewness and excess kurtosis. NaN where there is no closed form.
        fn summary(&self) -> [f64; 4] {
            [f64::NAN; 4]
        }
        /// NaN where there is no closed form.
        fn differential_entropy(&self) -> f64 {
            f64::NAN
        }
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
        if self.wraps() && self.valid() {
            return self.below(x);
        }
        inside(self.support(), x, 0.0, 1.0, |x| self.below(x))
    }

    /// `P(X > x)`, exact where that is small.
    fn sf(&self, x: f64) -> f64 {
        if self.wraps() && self.valid() {
            return self.above(x);
        }
        inside(self.support(), x, 1.0, 0.0, |x| self.above(x))
    }

    /// The logarithm of [`Continuous::cdf`].
    fn logcdf(&self, x: f64) -> f64 {
        if self.wraps() && self.valid() {
            return self.log_below(x);
        }
        inside(self.support(), x, f64::NEG_INFINITY, 0.0, |x| {
            self.log_below(x)
        })
    }

    /// The logarithm of [`Continuous::sf`].
    fn logsf(&self, x: f64) -> f64 {
        if self.wraps() && self.valid() {
            return self.log_above(x);
        }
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
            within(self.quantile(q), a, b)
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
            within(self.upper_quantile(q), a, b)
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

/// `x` moved into `[a, b]`, to which rounding may take a quantile; NaN stays.
fn within(x: f64, a: f64, b: f64) -> f64 {
    if x < a {
        a
    } else if x > b {
        b
    } else {
        x
    }
}

/// The `x` from `a` to `b` where the distribution function `below` is `q`, or where its
/// complement `above` is, if `upper`. The smaller of the two probabilities is matched.
fn invert(
    below: impl Fn(f64) -> f64,
    above: impl Fn(f64) -> f64,
    (a, b): (f64, f64),
    q: f64,
    upper: bool,
) -> f64 {
    let (q, upper) = if q > 0.5 {
        (1.0 - q, !upper)
    } else {
        (q, upper)
    };
    // Increasing in `x` either way, and the limits of the probabilities at the ends.
    let short = |x: f64| {
        if x <= a {
            if upper { q - 1.0 } else { -q }
        } else if x >= b {
            if upper { q } else { 1.0 - q }
        } else if upper {
            q - above(x)
        } else {
            below(x) - q
        }
    };
    let start = if a.is_finite() && b.is_finite() {
        0.5 * a + 0.5 * b
    } else {
        1.0_f64.clamp(a, b)
    };
    match crate::special::solve(short, a, b, start) {
        // A quantile of 0 is one that no tolerance reaches.
        crate::special::Solved::At(x) if x.abs() < 1e-12 && short(0.0).abs() <= f64::EPSILON => 0.0,
        crate::special::Solved::At(x) => x,
        // The quantile is past the largest number, or closer to the end than any number.
        crate::special::Solved::Above => b,
        crate::special::Solved::Below => a,
        // So is one past the largest number on an unbounded side, where the search fails.
        crate::special::Solved::Failed if b == f64::INFINITY && short(f64::MAX) < 0.0 => b,
        crate::special::Solved::Failed if a == f64::NEG_INFINITY && short(f64::MIN) > 0.0 => a,
        crate::special::Solved::Failed => f64::NAN,
    }
}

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

/// What a method of a distribution gives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Density,
    Lower,
    Upper,
    LowerQuantile,
    UpperQuantile,
}

impl Kind {
    /// That of the method, and whether it is the logarithm.
    pub fn of(method: &str) -> Option<(Kind, bool)> {
        let kind = match method.trim_start_matches("log") {
            "pdf" | "pmf" => Kind::Density,
            "cdf" => Kind::Lower,
            "sf" => Kind::Upper,
            "ppf" => Kind::LowerQuantile,
            "isf" => Kind::UpperQuantile,
            _ => return None,
        };
        Some((kind, method.starts_with("log")))
    }
}

/// A method of a distribution of one variable at the elements of `x`, for fixed parameters: location
/// and scale, and the ends of the support in the standard form. The scale of a discrete one is 1.
#[derive(Clone, Copy, Debug)]
pub struct Located<'a> {
    pub kind: Kind,
    /// Whether the method gives a logarithm.
    pub log: bool,
    /// The function of the standard form, by [`function`].
    pub f: Function,
    pub discrete: bool,
    pub shapes: &'a [f64],
    pub loc: f64,
    pub scale: f64,
    pub support: (f64, f64),
}

impl Located<'_> {
    /// The values, if the shape parameters are in their domain. `None` for a dtype that is not
    /// taken, and where a finite argument leaves the range of floats on the way.
    pub fn at(&self, x: &Array) -> Result<Option<Array>> {
        let left = AtomicBool::new(false);
        let y = {
            let value = |x: f64| {
                let (y, fits) = self.value(x);
                if !fits {
                    left.store(true, Ordering::Relaxed);
                }
                y
            };
            let shape = x.shape();
            // The value for `n` elements `x(i)`: from a table of those of all whole numbers between the least and the
            // greatest, if a discrete distribution has more elements than these.
            let of = |n: usize, x: &(dyn Fn(usize) -> f64 + Sync)| -> Result<Vec<Array>> {
                let quantile = matches!(self.kind, Kind::LowerQuantile | Kind::UpperQuantile);
                if self.discrete && !quantile && n > 16 {
                    let (mut low, mut high, mut whole) = (f64::INFINITY, f64::NEG_INFINITY, true);
                    for i in 0..n {
                        let x = x(i);
                        whole &= x == x.floor();
                        (low, high) = (low.min(x), high.max(x));
                    }
                    if whole && low.abs() < 1e15 && high - low < n as f64 / 2.0 {
                        let table: Vec<f64> = (0..=(high - low) as usize)
                            .map(|k| value(low + k as f64))
                            .collect();
                        let y = (0..n).map(|i| table[(x(i) - low) as usize]).collect();
                        return Ok(vec![Array::from_vec(y, shape)?]);
                    }
                }
                elements::<f64>(shape, |i| value(x(i)))
            };
            if let Some(x) = x.as_slice::<f64>() {
                of(x.len(), &|i| x[i])?
            } else if let Some(x) = x.as_slice::<f32>() {
                of(x.len(), &|i| f64::from(x[i]))?
            } else if let Some(x) = x.as_slice::<i64>() {
                // Larger ones are not all floats.
                if x.iter().any(|x| x.unsigned_abs() >= 1 << 52) {
                    return Ok(None);
                }
                of(x.len(), &|i| x[i] as f64)?
            } else {
                return Ok(None);
            }
        };
        Ok(match left.into_inner() {
            true => None,
            false => y.into_iter().next(),
        })
    }

    /// The value at `x`, and whether nothing on the way to it left the range of floats.
    pub fn value(&self, x: f64) -> (f64, bool) {
        let (loc, scale, (a, b)) = (self.loc, self.scale, self.support);
        let f = |x: f64| {
            let mut v = [0.0; MAX_ARGS];
            v[0] = x;
            v[1..=self.shapes.len()].copy_from_slice(self.shapes);
            self.f.number(&v[..=self.shapes.len()]).unwrap_or(f64::NAN)
        };
        if matches!(self.kind, Kind::LowerQuantile | Kind::UpperQuantile) {
            let upper = self.kind == Kind::UpperQuantile;
            let standard = if 0.0 < x && x < 1.0 {
                f(x)
            } else if x == f64::from(u8::from(upper)) {
                if self.discrete { a - 1.0 } else { a }
            } else if x == f64::from(u8::from(!upper)) {
                b
            } else {
                return (f64::NAN, true);
            };
            let y = standard * scale + loc;
            return (y, y.is_finite() || !standard.is_finite());
        }
        let z = if self.discrete {
            x - loc
        } else {
            (x - loc) / scale
        };
        if z.is_nan() {
            return (f64::NAN, x.is_nan());
        }
        if z.is_infinite() && x.is_finite() {
            return (f64::NAN, false);
        }
        let (none, all) = if self.log {
            (f64::NEG_INFINITY, 0.0)
        } else {
            (0.0, 1.0)
        };
        let density = self.kind == Kind::Density;
        let inside = match (density, self.discrete) {
            (true, false) => a <= z && z <= b,
            (true, true) => a <= z && z <= b && z == z.floor(),
            (false, false) => a < z && z < b,
            (false, true) => a <= z && z < b && z.is_finite(),
        };
        if inside {
            let y = f(z);
            return match (density, self.discrete) {
                (true, false) if self.log => (y - scale.ln(), true),
                (true, false) => (y / scale, (y / scale).is_finite() || !y.is_finite()),
                (_, true) if !self.log => (y.clamp(0.0, 1.0), true),
                _ => (y, true),
            };
        }
        // Outside of the support, or at an end of it.
        let beyond = if self.kind == Kind::Upper {
            z < b
        } else {
            z > a
        };
        (if !density && beyond { all } else { none }, true)
    }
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

        "alpha" => continuous!(method, 1, p => Alpha { a: p[0] }),
        "anglit" => continuous!(method, 0, p => Anglit),
        "arcsine" => continuous!(method, 0, p => Arcsine),
        "betaprime" => continuous!(method, 2, p => BetaPrime { a: p[0], b: p[1] }),
        "bradford" => continuous!(method, 1, p => Bradford { c: p[0] }),
        "burr" => continuous!(method, 2, p => Burr { c: p[0], d: p[1] }),
        "burr12" => continuous!(method, 2, p => Burr12 { c: p[0], d: p[1] }),
        "fisk" => continuous!(method, 1, p => Fisk { c: p[0] }),
        "cosine" => continuous!(method, 0, p => Cosine),
        "dgamma" => continuous!(method, 1, p => DGamma { a: p[0] }),
        "dpareto_lognorm" => {
            continuous!(method, 4, p => DParetoLognorm { u: p[0], s: p[1], a: p[2], b: p[3] })
        }
        "dweibull" => continuous!(method, 1, p => DWeibull { c: p[0] }),
        "exponnorm" => continuous!(method, 1, p => ExponNorm { k: p[0] }),
        "exponpow" => continuous!(method, 1, p => ExponPow { b: p[0] }),
        "exponweib" => continuous!(method, 2, p => ExponWeib { a: p[0], c: p[1] }),
        "fatiguelife" => continuous!(method, 1, p => FatigueLife { c: p[0] }),
        "foldcauchy" => continuous!(method, 1, p => FoldCauchy { c: p[0] }),
        "foldnorm" => continuous!(method, 1, p => FoldNorm { c: p[0] }),
        "genlogistic" => continuous!(method, 1, p => GenLogistic { c: p[0] }),
        "genpareto" => continuous!(method, 1, p => GenPareto { c: p[0] }),
        "genexpon" => continuous!(method, 3, p => GenExpon { a: p[0], b: p[1], c: p[2] }),
        "genextreme" => continuous!(method, 1, p => GenExtreme { c: p[0] }),
        "gengamma" => continuous!(method, 2, p => GenGamma { a: p[0], c: p[1] }),
        "genhalflogistic" => continuous!(method, 1, p => GenHalfLogistic { c: p[0] }),
        "gennorm" => continuous!(method, 1, p => GenNorm { beta: p[0] }),
        "halfgennorm" => continuous!(method, 1, p => HalfGenNorm { beta: p[0] }),
        "gompertz" => continuous!(method, 1, p => Gompertz { c: p[0] }),
        "halfcauchy" => continuous!(method, 0, p => HalfCauchy),
        "halflogistic" => continuous!(method, 0, p => HalfLogistic),
        "hypsecant" => continuous!(method, 0, p => HypSecant),
        "gibrat" => continuous!(method, 0, p => Gibrat),
        "invgauss" => continuous!(method, 1, p => InvGauss { mu: p[0] }),
        "wald" => continuous!(method, 0, p => Wald),
        "recipinvgauss" => continuous!(method, 1, p => RecipInvGauss { mu: p[0] }),
        "invweibull" => continuous!(method, 1, p => InvWeibull { c: p[0] }),
        "johnsonsb" => continuous!(method, 2, p => JohnsonSb { a: p[0], b: p[1] }),
        "johnsonsu" => continuous!(method, 2, p => JohnsonSu { a: p[0], b: p[1] }),
        "kappa3" => continuous!(method, 1, p => Kappa3 { a: p[0] }),
        "kappa4" => continuous!(method, 2, p => Kappa4 { h: p[0], k: p[1] }),
        "laplace_asymmetric" => continuous!(method, 1, p => LaplaceAsymmetric { kappa: p[0] }),
        "levy" => continuous!(method, 0, p => Levy),
        "levy_l" => continuous!(method, 0, p => LevyL),
        "loggamma" => continuous!(method, 1, p => LogGamma { c: p[0] }),
        "loglaplace" => continuous!(method, 1, p => LogLaplace { c: p[0] }),
        "lomax" => continuous!(method, 1, p => Lomax { c: p[0] }),
        "maxwell" => continuous!(method, 0, p => Maxwell),
        "mielke" => continuous!(method, 2, p => Mielke { k: p[0], s: p[1] }),
        "moyal" => continuous!(method, 0, p => Moyal),
        "nakagami" => continuous!(method, 1, p => Nakagami { nu: p[0] }),
        "powerlaw" => continuous!(method, 1, p => PowerLaw { a: p[0] }),
        "powerlognorm" => continuous!(method, 2, p => PowerLogNorm { c: p[0], s: p[1] }),
        "powernorm" => continuous!(method, 1, p => PowerNorm { c: p[0] }),
        "rdist" => continuous!(method, 1, p => RDist { c: p[0] }),
        "semicircular" => continuous!(method, 0, p => Semicircular),
        "skewcauchy" => continuous!(method, 1, p => SkewCauchy { a: p[0] }),
        "wrapcauchy" => continuous!(method, 1, p => WrapCauchy { c: p[0] }),
        "truncexpon" => continuous!(method, 1, p => TruncExpon { b: p[0] }),
        "truncpareto" => continuous!(method, 2, p => TruncPareto { b: p[0], c: p[1] }),
        "truncweibull_min" => {
            continuous!(method, 3, p => TruncWeibullMin { c: p[0], a: p[1], b: p[2] })
        }
        "triang" => continuous!(method, 1, p => Triang { c: p[0] }),
        "trapezoid" => continuous!(method, 2, p => Trapezoid { c: p[0], d: p[1] }),
        "tukeylambda" => continuous!(method, 1, p => TukeyLambda { lam: p[0] }),
        "reciprocal" => continuous!(method, 2, p => Reciprocal { a: p[0], b: p[1] }),
        "ncx2" => continuous!(method, 2, p => NoncentralChi2 { df: p[0], nc: p[1] }),
        "ncf" => continuous!(method, 3, p => NoncentralF { dfn: p[0], dfd: p[1], nc: p[2] }),
        "nct" => continuous!(method, 2, p => NoncentralT { df: p[0], nc: p[1] }),
        "rice" => continuous!(method, 1, p => Rice { b: p[0] }),
        "skewnorm" => continuous!(method, 1, p => SkewNorm { a: p[0] }),
        "pearson3" => continuous!(method, 1, p => Pearson3 { skew: p[0] }),
        "crystalball" => continuous!(method, 2, p => CrystalBall { beta: p[0], m: p[1] }),
        "argus" => continuous!(method, 1, p => Argus { chi: p[0] }),
        "jf_skew_t" => continuous!(method, 2, p => JfSkewT { a: p[0], b: p[1] }),
        "norminvgauss" => continuous!(method, 2, p => NormInvGauss { a: p[0], b: p[1] }),
        "ksone" => continuous!(method, 1, p => KsOne { n: p[0] }),
        "kstwo" => continuous!(method, 1, p => KsTwo { n: p[0] }),
        "kstwobign" => continuous!(method, 0, p => KsTwoBig),
        "landau" => continuous!(method, 0, p => Landau),
        "irwinhall" => continuous!(method, 1, p => IrwinHall { n: p[0] }),
        "rel_breitwigner" => continuous!(method, 1, p => RelBreitWigner { rho: p[0] }),
        "gausshyper" => {
            continuous!(method, 4, p => GaussHyper { a: p[0], b: p[1], c: p[2], z: p[3] })
        }
        "genhyperbolic" => continuous!(method, 3, p => GenHyperbolic { p: p[0], a: p[1], b: p[2] }),
        "geninvgauss" => continuous!(method, 2, p => GenInvGauss { p: p[0], b: p[1] }),
        "vonmises" => continuous!(method, 1, p => VonMises { kappa: p[0] }),
        "levy_stable" => continuous!(method, 2, p => LevyStable { alpha: p[0], beta: p[1] }),
        "levy_stable_s0" => continuous!(method, 2, p => LevyStableS0 { alpha: p[0], beta: p[1] }),
        "studentized_range" => continuous!(method, 2, p => StudentizedRange { k: p[0], df: p[1] }),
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
