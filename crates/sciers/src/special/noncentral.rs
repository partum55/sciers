//! The noncentral chi-square, F and t distributions.
//!
//! The first two are sums over a Poisson variable of the incomplete gamma and beta functions. The
//! last is the integral of the normal density against the incomplete gamma function, as
//! `T = (Z + nc) / sqrt(V / df)` is at most `t > 0` when `Z + nc <= 0`, or `V >= df (Z + nc)^2 /
//! t^2`. All terms and integrands are positive, so both tails keep their digits.

use std::f64::consts::PI;

use super::erf::ndtr;
use super::gamma::{gammaln, rgamma};
use super::incomplete::{
    beta_prefix, beta_split, chdtr, chdtrc, fdtr, fdtrc, gamma_both, gamma_prefix, stdtr,
};
use crate::integrate::{QuadOptions, quad};

/// The largest half noncentrality that the sums are computed for; they take about
/// `20 sqrt(mu)` terms.
const LARGEST: f64 = 1e9;

/// `mu^(j + s) exp(-mu) / gamma(j + s + 1)`.
fn weight(j: f64, s: f64, mu: f64) -> f64 {
    if mu < 1.0 {
        mu.powf(j + s) * (-mu).exp() * rgamma(j + s + 1.0)
    } else {
        gamma_prefix(j + s + 1.0, mu) / mu
    }
}

/// How far from the largest term, near the `m`th, a term can still count.
fn width(m: f64) -> f64 {
    10.0 * m.sqrt() + 12.0
}

/// The sum over `j >= 0` of `mu^(j + s) exp(-mu) / gamma(j + s + 1)` times `F(j)`, for `F`
/// that falls with `j` by `F(j) = F(j + 1) + t(j)`, summed downwards so that `F` is made of
/// positive numbers. `term(j)` is `t(j)`, `ratio(j)` is `t(j) / t(j + 1)`, and the largest
/// part of the sum has `j` between `low` and `high`. Deep in the tail that is far below `mu`.
fn sum_falling(
    mu: f64,
    s: f64,
    (low, high): (f64, f64),
    f: impl Fn(f64) -> f64,
    term: impl Fn(f64) -> f64,
    ratio: impl Fn(f64) -> f64,
) -> f64 {
    let mut j = (high + width(high)).floor();
    let floor = (low - width(low)).floor().max(0.0);
    let mut w = weight(j, s, mu);
    let mut value = f(j);
    let (mut t, mut sum, mut last) = (0.0, 0.0, 0.0);
    loop {
        let part = w * value;
        sum += part;
        if j <= floor || sum > 0.0 && part <= last && part <= 1e-17 * sum {
            return sum;
        }
        last = part;
        w *= (j + s) / mu;
        j -= 1.0;
        // Made anew where it has underflowed, as the recurrence cannot recover from that.
        if w < 1e-280 {
            w = weight(j, s, mu);
        }
        t = if (1e-280..1e280).contains(&t) {
            t * ratio(j)
        } else {
            term(j)
        };
        value += t;
    }
}

/// As [`sum_falling`], for `F` that rises with `j` by `F(j + 1) = F(j) + t(j)`, summed upwards.
/// `ratio(j)` is `t(j) / t(j - 1)`.
fn sum_rising(
    mu: f64,
    s: f64,
    (low, high): (f64, f64),
    f: impl Fn(f64) -> f64,
    term: impl Fn(f64) -> f64,
    ratio: impl Fn(f64) -> f64,
) -> f64 {
    // So far above any `mu` that is summed, every part underflows, and `j + 1.0` can be `j`.
    if high > 1e12 {
        return 0.0;
    }
    let mut j = (low - width(low)).floor().max(0.0);
    let ceiling = high + width(high);
    let mut w = weight(j, s, mu);
    let mut value = f(j);
    let (mut t, mut sum, mut last) = (0.0, 0.0, 0.0);
    loop {
        let part = w * value;
        sum += part;
        if j >= ceiling || sum > 0.0 && part <= last && part <= 1e-17 * sum {
            return sum;
        }
        last = part;
        t = if (1e-280..1e280).contains(&t) {
            t * ratio(j)
        } else {
            term(j)
        };
        value += t;
        j += 1.0;
        w *= mu / (j + s);
    }
}

/// The sums of `I(a + j, b)` at `x = 1 - y`, or of its complement if `upper`, with the weights
/// of [`sum_falling`].
fn beta_sum(mu: f64, s: f64, (a, b): (f64, f64), (x, y): (f64, f64), upper: bool) -> f64 {
    let term = |j: f64| beta_prefix(a + j, b, x, y) / (a + j);
    // Where the ratio of a part to the one before it is 1, if `F` falls or rises by the ratio of
    // its terms: the root of `j^2 + p j - c`.
    let (p, c) = (a - mu * x, mu * x * (a + b));
    let root = p.hypot(2.0 * c.sqrt());
    let turn = if p > 0.0 {
        2.0 * c / (p + root)
    } else {
        0.5 * (root - p)
    };
    // Where `F` steps from 1 to 0, and the width of the step.
    let (step, spread) = (b * x / y - a, 10.0 * (b * x).sqrt() / y);
    if upper {
        let f = |j: f64| beta_split(a + j, b, x, y).1;
        let ratio = |j: f64| (a + j - 1.0 + b) * x / (a + j);
        let bracket = (mu.max(turn.min(step - spread)), mu.max(turn));
        sum_rising(mu, s, bracket, f, term, ratio)
    } else {
        let f = |j: f64| beta_split(a + j, b, x, y).0;
        let ratio = |j: f64| (a + j + 1.0) / ((a + j + b) * x);
        let bracket = (mu.min(turn), mu.min(turn.max(step + spread)));
        sum_falling(mu, s, bracket, f, term, ratio)
    }
}

/// The distribution function and its complement of the noncentral chi-square distribution with
/// `k > 0` degrees of freedom, for finite arguments.
pub(crate) fn chi_square(x: f64, k: f64, nc: f64) -> (f64, f64) {
    if nc == 0.0 {
        return (chdtr(k, x), chdtrc(k, x));
    }
    if x == 0.0 {
        return (0.0, 1.0);
    }
    let (mu, y, a) = (0.5 * nc, 0.5 * x, 0.5 * k);
    if mu > LARGEST {
        return (f64::NAN, f64::NAN);
    }
    // `gamma_prefix(a + j, y) / (a + j)`, whose numerator would be denormal for a tiny `a`.
    let term = |j: f64| weight(j, a, y);
    // As in `beta_sum`: the root of `j^2 + a j - mu y`, and where `F` steps.
    let turn = 2.0 * mu * y / (a + a.hypot(2.0 * (mu * y).sqrt()));
    let (step, spread) = (y - a, 10.0 * y.sqrt());
    if x < k + nc {
        let f = |j: f64| gamma_both(a + j, y).0;
        let bracket = (mu.min(turn), mu.min(turn.max(step + spread)));
        let p = sum_falling(mu, 0.0, bracket, f, term, |j| (a + j + 1.0) / y).min(1.0);
        (p, 1.0 - p)
    } else {
        let f = |j: f64| gamma_both(a + j, y).1;
        let bracket = (mu.max(turn.min(step - spread)), mu.max(turn));
        let q = sum_rising(mu, 0.0, bracket, f, term, |j| y / (a + j)).min(1.0);
        (1.0 - q, q)
    }
}

/// The distribution function of the noncentral chi-square distribution with `k` degrees of
/// freedom and noncentrality `nc`.
pub fn chndtr(x: f64, k: f64, nc: f64) -> f64 {
    if x.is_nan() || k.is_nan() || nc.is_nan() || k < 0.0 || x < 0.0 || nc < 0.0 {
        return f64::NAN;
    }
    // At no noncentrality, as `chdtr` at its edges.
    if nc == 0.0 && (k == 0.0 || x.is_infinite()) {
        return 1.0;
    }
    if nc == 0.0 && k.is_infinite() {
        return 0.0;
    }
    if k == 0.0 || (nc.is_finite() && k.is_infinite()) {
        return f64::NAN;
    }
    if nc.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 0.0 };
    }
    if x.is_infinite() {
        return 1.0;
    }
    chi_square(x, k, nc).0
}

/// The distribution function and its complement of the noncentral F distribution.
pub(crate) fn f_pair(dfn: f64, dfd: f64, nc: f64, x: f64) -> (f64, f64) {
    if nc == 0.0 {
        return (fdtr(dfn, dfd, x), fdtrc(dfn, dfd, x));
    }
    if x == 0.0 {
        return (0.0, 1.0);
    }
    if x.is_infinite() {
        return (1.0, 0.0);
    }
    if dfd > 1e15 {
        return chi_square(x * dfn, dfn, nc);
    }
    let (mu, a, b) = (0.5 * nc, 0.5 * dfn, 0.5 * dfd);
    if mu > LARGEST {
        return (f64::NAN, f64::NAN);
    }
    // u = dfn x / (dfd + dfn x) and v = 1 - u, neither from the other.
    let ratio = dfn / dfd * x;
    let (u, v) = if ratio < 1.0 {
        (ratio / (1.0 + ratio), 1.0 / (1.0 + ratio))
    } else {
        (1.0 / (1.0 + 1.0 / ratio), 1.0 / ratio / (1.0 + 1.0 / ratio))
    };
    if v == 0.0 {
        return (1.0, 0.0);
    }
    if x * dfn < dfn + nc {
        let p = beta_sum(mu, 0.0, (a, b), (u, v), false).min(1.0);
        (p, 1.0 - p)
    } else {
        let q = beta_sum(mu, 0.0, (a, b), (u, v), true).min(1.0);
        (1.0 - q, q)
    }
}

/// The distribution function of the noncentral F distribution with `dfn` and `dfd` degrees of
/// freedom and noncentrality `nc`.
pub fn ncfdtr(dfn: f64, dfd: f64, nc: f64, x: f64) -> f64 {
    if x.is_nan() || dfn.is_nan() || dfd.is_nan() || nc.is_nan() {
        return f64::NAN;
    }
    if dfn <= 0.0 || dfd <= 0.0 || nc < 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 1.0;
    }
    if dfn.is_infinite() || dfd.is_infinite() || nc.is_infinite() {
        return f64::NAN;
    }
    f_pair(dfn, dfd, nc, x).0
}

/// The integral of the normal density at `w - centre`, times `f(w)`, over `w >= 0`, for `f` a
/// function between 0 and 1 that steps at `step` over about `width`.
fn against_normal(centre: f64, step: f64, width: f64, f: impl Fn(f64) -> f64) -> f64 {
    // Beyond this the density is below exp(-800).
    let end = centre.max(0.0) + 40.0;
    let mut points = Vec::with_capacity(12);
    for k in [-8.0, -3.0, 0.0, 3.0, 8.0] {
        points.push(centre + k);
        points.push(step + k * width);
    }
    // A density that falls steeply from 0.
    if centre < -1.0 {
        points.extend([-1.0 / centre, -8.0 / centre]);
    }
    let options = QuadOptions {
        epsabs: 0.0,
        epsrel: 1e-13,
        limit: 200,
        points: Some(points),
    };
    let mut integrand = |w: f64| {
        let d = w - centre;
        let density = (-0.5 * d * d).exp() / (2.0 * PI).sqrt();
        Ok(if density == 0.0 { 0.0 } else { density * f(w) })
    };
    quad(&mut integrand, 0.0, end, &options).map_or(f64::NAN, |q| q.value)
}

/// The noncentral t distribution with `df > 0` degrees of freedom below `t`, or above it if
/// `upper`, for finite noncentrality.
///
/// For `t > 0` it is Lenth's series of incomplete beta functions, "Algorithm AS 243" (1989),
/// but where its two sums would cancel, the integral.
pub(crate) fn t_side(df: f64, nc: f64, t: f64, upper: bool) -> f64 {
    if t.is_infinite() {
        return if (t > 0.0) != upper { 1.0 } else { 0.0 };
    }
    let mu = 0.5 * nc * nc;
    if mu == 0.0 {
        return stdtr(df, if upper { -t } else { t });
    }
    if df > 1e14 {
        return ndtr(if upper { nc - t } else { t - nc });
    }
    if t == 0.0 {
        return ndtr(if upper { nc } else { -nc });
    }
    if t < 0.0 {
        return t_side(df, -nc, -t, !upper);
    }
    let half = 0.5 * df;
    if mu <= 1e6 {
        // x = t^2 / (t^2 + df) and y = 1 - x, neither from the other.
        let ratio = t / df.sqrt();
        let (x, y) = if ratio < 1.0 {
            let s = ratio * ratio;
            (s / (1.0 + s), 1.0 / (1.0 + s))
        } else {
            let s = 1.0 / (ratio * ratio);
            (1.0 / (1.0 + s), s / (1.0 + s))
        };
        let sum = |s: f64| beta_sum(mu, s, (s + 0.5, half), (x, y), upper);
        let (even, odd) = (sum(0.0), nc.signum() * sum(0.5));
        let value = 0.5 * (even + odd);
        if !upper {
            return (ndtr(-nc) + value).clamp(0.0, 1.0);
        }
        // Else the sums cancel, and the integral takes long but keeps the digits.
        if nc > 0.0 || value > 0.03 * even {
            return value.clamp(0.0, 1.0);
        }
    }
    let chi = |w: f64| {
        let r = w / t;
        let z = half * r * r;
        if z < 1e-290 && r > 0.0 {
            // By the first term of the series, as `z` itself has lost its digits.
            let p = (half * (half.ln() + 2.0 * r.ln()) - gammaln(half + 1.0)).exp();
            return (p, 1.0 - p);
        }
        gamma_both(half, z)
    };
    let width = t / (2.0 * df).sqrt();
    if upper {
        against_normal(nc, t, width, |w| chi(w).0).min(1.0)
    } else {
        (ndtr(-nc) + against_normal(nc, t, width, |w| chi(w).1)).min(1.0)
    }
}

/// The distribution function of the noncentral t distribution with `df` degrees of freedom and
/// noncentrality `nc`.
pub fn nctdtr(df: f64, nc: f64, t: f64) -> f64 {
    if t.is_nan() || df.is_nan() || nc.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if t.is_infinite() {
        return if t > 0.0 { 1.0 } else { 0.0 };
    }
    if nc.is_infinite() {
        return f64::NAN;
    }
    t_side(df, nc, t, false)
}
