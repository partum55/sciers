//! The distribution functions solved for one of their parameters.

use super::erf::ndtri;
use super::incomplete::{betainc, betaincc, fdtr, fdtrc, gamma_both, gammaincinv, stdtr};
use super::noncentral::{chi_square, f_pair, t_side};
use crate::optimize::{RootOptions, brentq};

/// Where a rising function is 0.
pub(super) enum Solved {
    At(f64),
    /// It is positive down to the lowest bound.
    Below,
    /// It is negative up to the highest bound.
    Above,
    Failed,
}

/// The zero of a function that rises from `low` to `high`, looking from `start`. With bounds that
/// are not negative, the search goes by factors, else by steps.
pub(super) fn solve(f: impl Fn(f64) -> f64, low: f64, high: f64, start: f64) -> Solved {
    let mut x = start.clamp(low, high);
    let mut value = f(x);
    if value == 0.0 {
        return Solved::At(x);
    }
    if value.is_nan() {
        return Solved::Failed;
    }
    let up = value < 0.0;
    let positive = low >= 0.0;
    let mut factor = 2.0;
    let mut step = 1.0 + 0.5 * x.abs();
    let (mut near, mut far);
    loop {
        near = x;
        x = match (positive, up) {
            (true, true) => x.max(f64::MIN_POSITIVE) * factor,
            (true, false) => x / factor,
            (false, true) => x + step,
            (false, false) => x - step,
        }
        .clamp(low, high);
        // From 1e-300 on downwards, the bound itself.
        if positive && !up && x < 1e-290 {
            x = low;
        }
        value = f(x);
        if value == 0.0 {
            return Solved::At(x);
        }
        if value.is_nan() {
            return Solved::Failed;
        }
        if (value < 0.0) != up {
            far = x;
            break;
        }
        if x == near || x == if up { high } else { low } {
            return if up { Solved::Above } else { Solved::Below };
        }
        factor = (factor * factor).min(1e30);
        step *= 2.0;
    }
    if !up {
        (near, far) = (far, near);
    }
    let (mut a, mut b) = (near, far);
    // Halve on the scale of the numbers while the ends are far apart.
    while positive && b > 4.0 * a {
        let middle = if a == 0.0 {
            if b < 1e-280 {
                break;
            }
            b * 1e-10
        } else {
            a.sqrt() * b.sqrt()
        };
        let v = f(middle);
        if v == 0.0 {
            return Solved::At(middle);
        }
        if v < 0.0 {
            a = middle;
        } else {
            b = middle;
        }
    }
    let options = RootOptions {
        xtol: 1e-300,
        rtol: 4.0 * f64::EPSILON,
        maxiter: 200,
    };
    match brentq(&mut |x| Ok(f(x)), a, b, options) {
        Ok(root) => Solved::At(root.root),
        Err(_) => Solved::Failed,
    }
}

/// What a distribution function is short of `p`, from the smaller of itself and its complement.
pub(super) fn short((below, above): (f64, f64), p: f64) -> f64 {
    if p <= 0.5 {
        below - p
    } else {
        (1.0 - p) - above
    }
}

/// The root, or what `cdflib` gives where it finds none: the bound.
fn bounded(solved: Solved, low: f64, high: f64) -> f64 {
    match solved {
        Solved::At(x) => x,
        Solved::Below => low,
        Solved::Above => high,
        Solved::Failed => f64::NAN,
    }
}

/// The root, or what Boost gives where it finds none: 0 or infinity.
fn unbounded(solved: Solved) -> f64 {
    bounded(solved, 0.0, f64::INFINITY)
}

/// The zero on `[low, high]` of a function that rises or falls, as `cdflib` finds it: from its
/// values at both ends, and where there is none, the bound that `cdflib` gives, `below` or
/// `above`.
fn either_way(f: impl Fn(f64) -> f64, (low, high): (f64, f64), (below, above): (f64, f64)) -> f64 {
    let (at_low, at_high) = (f(low), f(high));
    // A function that is equal at both ends counts as one that does not rise.
    let sign = if at_high > at_low { 1.0 } else { -1.0 };
    let found = |solved: Solved| match solved {
        Solved::At(x) => x,
        Solved::Below => below,
        Solved::Above => above,
        Solved::Failed => f64::NAN,
    };
    if sign * at_low <= 0.0 && sign * at_high >= 0.0 {
        return found(solve(|x| sign * f(x), low, high, 5.0));
    }
    // Some of these functions rise and then fall, as the F distribution in its degrees of
    // freedom: the first change of sign on the way up, if there is one.
    let mut last = (low, at_low);
    for x in [
        1e-50, 1e-10, 1e-4, 0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e5, 1e10,
    ] {
        if x <= low || x >= high {
            continue;
        }
        let at = f(x);
        if at * last.1 < 0.0 {
            let sign = at.signum();
            return found(solve(|x| sign * f(x), last.0, x, x));
        }
        last = (x, at);
    }
    if sign * at_low > 0.0 { below } else { above }
}

fn any_nan(x: &[f64]) -> bool {
    x.iter().any(|x| x.is_nan())
}

/// The widest search of `cdflib`.
const WIDE: (f64, f64) = (1e-100, 1e100);

/// [`short`] of the noncentral t distribution, of which only one side is computed.
fn short_t(df: f64, nc: f64, t: f64, p: f64) -> f64 {
    if p <= 0.5 {
        t_side(df, nc, t, false) - p
    } else {
        (1.0 - p) - t_side(df, nc, t, true)
    }
}

/// The `x` with `chndtr(x, k, nc) = p`.
pub fn chndtrix(p: f64, k: f64, nc: f64) -> f64 {
    if any_nan(&[p, k, nc]) || k < 0.0 || p < 0.0 || nc < 0.0 || p > 1.0 {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if k == 0.0 || k.is_infinite() || nc.is_infinite() {
        return f64::NAN;
    }
    unbounded(solve(
        |x| short(chi_square(x, k, nc), p),
        0.0,
        f64::MAX,
        k + nc,
    ))
}

/// The degrees of freedom `k` with `chndtr(x, k, nc) = p`.
pub fn chndtridf(x: f64, p: f64, nc: f64) -> f64 {
    // As Boost, which has no result at the ends of p, and next to 0 at x = 0.
    if any_nan(&[x, p, nc]) || nc < 0.0 || x < 0.0 || !(p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    if x.is_infinite() || nc.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    let f = |k: f64| -short(chi_square(x, k, nc), p);
    unbounded(solve(f, f64::MIN_POSITIVE, f64::MAX, x.max(1.0)))
}

/// The noncentrality `nc` with `chndtr(x, k, nc) = p`.
pub fn chndtrinc(x: f64, k: f64, p: f64) -> f64 {
    if any_nan(&[x, k, p]) || k <= 0.0 || x < 0.0 || !(p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    if x.is_infinite() || k.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    let f = |nc: f64| -short(chi_square(x, k, nc), p);
    unbounded(solve(f, 0.0, 2e9, x.max(1.0)))
}

/// The `x` with `ncfdtr(dfn, dfd, nc, x) = p`.
pub fn ncfdtri(dfn: f64, dfd: f64, nc: f64, p: f64) -> f64 {
    if any_nan(&[dfn, dfd, nc, p]) || dfn <= 0.0 || dfd <= 0.0 || nc < 0.0 {
        return f64::NAN;
    }
    if !(0.0..=1.0).contains(&p) || dfn.is_infinite() || dfd.is_infinite() || nc.is_infinite() {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    let f = |x: f64| short(f_pair(dfn, dfd, nc, x), p);
    unbounded(solve(f, 0.0, f64::MAX, 1.0 + nc / dfn))
}

/// The `dfd` with `ncfdtr(dfn, dfd, nc, x) = p`, from 1e-100 to 1e100.
pub fn ncfdtridfd(dfn: f64, p: f64, nc: f64, x: f64) -> f64 {
    if any_nan(&[dfn, p, nc, x]) || !(0.0..=1.0 - 1e-16).contains(&p) {
        return f64::NAN;
    }
    if x < 0.0 || dfn <= 0.0 || nc < 0.0 {
        return f64::NAN;
    }
    either_way(|dfd| short(f_pair(dfn, dfd, nc, x), p), WIDE, WIDE)
}

/// The `dfn` with `ncfdtr(dfn, dfd, nc, x) = p`, from 1e-100 to 1e100.
pub fn ncfdtridfn(p: f64, dfd: f64, nc: f64, x: f64) -> f64 {
    if any_nan(&[p, dfd, nc, x]) || !(0.0..=1.0 - 1e-16).contains(&p) {
        return f64::NAN;
    }
    if x < 0.0 || dfd <= 0.0 || nc < 0.0 {
        return f64::NAN;
    }
    either_way(|dfn| short(f_pair(dfn, dfd, nc, x), p), WIDE, WIDE)
}

/// The noncentrality with `ncfdtr(dfn, dfd, nc, x) = p`, from 0 to 1e4.
pub fn ncfdtrinc(dfn: f64, dfd: f64, p: f64, x: f64) -> f64 {
    if any_nan(&[dfn, dfd, p, x]) || !(0.0..=1.0 - 1e-16).contains(&p) {
        return f64::NAN;
    }
    if x < 0.0 || dfn <= 0.0 || dfd <= 0.0 {
        return f64::NAN;
    }
    either_way(
        |nc| short(f_pair(dfn, dfd, nc, x), p),
        (0.0, 1e4),
        (0.0, 1e4),
    )
}

/// The `t` with `nctdtr(df, nc, t) = p`.
pub fn nctdtrit(df: f64, nc: f64, p: f64) -> f64 {
    if any_nan(&[df, nc, p]) || df <= 0.0 || !(0.0..=1.0).contains(&p) || nc.is_infinite() {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    match solve(|t| short_t(df, nc, t, p), -f64::MAX, f64::MAX, nc) {
        Solved::At(t) => t,
        Solved::Below => f64::NEG_INFINITY,
        Solved::Above => f64::INFINITY,
        Solved::Failed => f64::NAN,
    }
}

/// The `df` with `nctdtr(df, nc, t) = p`, from 1e-100 to 1e10.
pub fn nctdtridf(p: f64, nc: f64, t: f64) -> f64 {
    if any_nan(&[p, nc, t]) || !(0.0..=1.0 - 1e-16).contains(&p) || !(-1e6..=1e6).contains(&nc) {
        return f64::NAN;
    }
    either_way(|df| short_t(df, nc, t, p), (1e-100, 1e10), (-1e100, 1e100))
}

/// The noncentrality with `nctdtr(df, nc, t) = p`, from -1e6 to 1e6.
pub fn nctdtrinc(df: f64, p: f64, t: f64) -> f64 {
    if any_nan(&[df, p, t]) || !(0.0..=1.0 - 1e-16).contains(&p) || df <= 0.0 {
        return f64::NAN;
    }
    let df = df.min(1e10);
    either_way(|nc| short_t(df, nc, t, p), (-1e6, 1e6), (0.0, 1e6))
}

/// The degrees of freedom with `stdtr(df, t) = p`, from 1e-100 to 1e10.
pub fn stdtridf(p: f64, t: f64) -> f64 {
    if any_nan(&[p, t]) || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    either_way(
        |df| short((stdtr(df, t), stdtr(df, -t)), p),
        (1e-100, 1e10),
        (-1e100, 1e10),
    )
}

/// The `dfd` with `fdtr(dfn, dfd, x) = p`, from 1e-100 to 1e100.
pub fn fdtridfd(dfn: f64, p: f64, x: f64) -> f64 {
    if any_nan(&[dfn, p, x]) || !(0.0..=1.0).contains(&p) || p == 1.0 || x < 0.0 || dfn <= 0.0 {
        return f64::NAN;
    }
    either_way(
        |dfd| short((fdtr(dfn, dfd, x), fdtrc(dfn, dfd, x)), p),
        WIDE,
        WIDE,
    )
}

fn beta_pair(a: f64, b: f64, x: f64) -> (f64, f64) {
    (betainc(a, b, x), betaincc(a, b, x))
}

/// The `a` with `betainc(a, b, x) = p`.
pub fn btdtria(p: f64, b: f64, x: f64) -> f64 {
    if any_nan(&[p, b, x]) || b <= 0.0 || x <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    // As Boost, which answers at the ends of p before it looks at x.
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p == 1.0 {
        return f64::MIN_POSITIVE;
    }
    if x >= 1.0 {
        return f64::NAN;
    }
    let f = |a: f64| -short(beta_pair(a, b, x), p);
    unbounded(solve(f, f64::MIN_POSITIVE, f64::MAX, 1.0))
}

/// The `b` with `betainc(a, b, x) = p`.
pub fn btdtrib(a: f64, p: f64, x: f64) -> f64 {
    if any_nan(&[a, p, x]) || a <= 0.0 || x <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::MIN_POSITIVE;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if x >= 1.0 {
        return f64::NAN;
    }
    let f = |b: f64| short(beta_pair(a, b, x), p);
    unbounded(solve(f, f64::MIN_POSITIVE, f64::MAX, 1.0))
}

/// The number of successes `k`, taken as a real number, with `bdtr(k, n, p) = y`.
pub fn bdtrik(y: f64, n: f64, p: f64) -> f64 {
    if any_nan(&[y, n, p]) || n < 0.0 || !(0.0..=1.0).contains(&p) || !(0.0..=1.0).contains(&y) {
        return f64::NAN;
    }
    if n.is_infinite() {
        return f64::NAN;
    }
    if y == 1.0 {
        return n;
    }
    if y == 0.0 || y <= (1.0 - p).powf(n) {
        return 0.0;
    }
    let cdf = |k: f64| (betaincc(k + 1.0, n - k, p), betainc(k + 1.0, n - k, p));
    bounded(solve(|k| short(cdf(k), y), 0.0, n, n * p), 0.0, n)
}

/// The number of tries `n`, taken as a real number, with `bdtr(k, n, p) = y`.
pub fn bdtrin(k: f64, y: f64, p: f64) -> f64 {
    if any_nan(&[k, y, p]) || k < 0.0 || !(0.0..=1.0).contains(&y) || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if y == 1.0 {
        return k.max(f64::MIN_POSITIVE);
    }
    if y > 0.0 && (p == 0.0 || p == 1.0) {
        return f64::NAN;
    }
    if y == 0.0 || k.is_infinite() {
        return f64::INFINITY;
    }
    let cdf = |n: f64| (betaincc(k + 1.0, n - k, p), betainc(k + 1.0, n - k, p));
    unbounded(solve(|n| -short(cdf(n), y), k, f64::MAX, k + 1.0))
}

/// The number of failures `k`, taken as a real number, with `nbdtr(k, n, p) = y`.
pub fn nbdtrik(y: f64, n: f64, p: f64) -> f64 {
    if any_nan(&[y, n, p]) || n < 0.0 || !(0.0..=1.0).contains(&p) || !(0.0..=1.0).contains(&y) {
        return f64::NAN;
    }
    if n == 0.0 || n.is_infinite() {
        return f64::NAN;
    }
    if y == 1.0 {
        return f64::INFINITY;
    }
    if y == 0.0 || y <= p.powf(n) {
        return 0.0;
    }
    let cdf = |k: f64| (betainc(n, k + 1.0, p), betaincc(n, k + 1.0, p));
    unbounded(solve(|k| short(cdf(k), y), 0.0, f64::MAX, n))
}

/// The number of successes `n`, taken as a real number, with `nbdtr(k, n, p) = y`.
pub fn nbdtrin(k: f64, y: f64, p: f64) -> f64 {
    if any_nan(&[k, y, p]) || k < 0.0 || !(0.0..=1.0).contains(&p) || y <= 0.0 || y >= 1.0 {
        return f64::NAN;
    }
    if p == 0.0 || p == 1.0 {
        return f64::NAN;
    }
    if k.is_infinite() {
        return f64::INFINITY;
    }
    let cdf = |n: f64| (betainc(n, k + 1.0, p), betaincc(n, k + 1.0, p));
    unbounded(solve(
        |n| -short(cdf(n), y),
        f64::MIN_POSITIVE,
        f64::MAX,
        1.0,
    ))
}

/// `gammaincinv` as that of xsf, which at a shape of 0 has a value only at the ends.
fn xsf_gammaincinv(b: f64, p: f64) -> f64 {
    match b == 0.0 && p > 0.0 && p < 1.0 {
        true => f64::NAN,
        false => gammaincinv(b, p),
    }
}

/// The rate `a` with `gdtr(a, b, x) = p`.
pub fn gdtria(p: f64, b: f64, x: f64) -> f64 {
    if x == 0.0 {
        return f64::NAN;
    }
    if b == 0.0 && p == 0.0 {
        return if x == f64::INFINITY { f64::NAN } else { 0.0 };
    }
    xsf_gammaincinv(b, p) / x
}

/// The value `x` with `gdtr(a, b, x) = p`.
pub fn gdtrix(a: f64, b: f64, p: f64) -> f64 {
    if a == 0.0 && b == 0.0 {
        return f64::NAN;
    }
    if (a.is_infinite() || b.is_infinite()) && a >= 0.0 && b >= 0.0 {
        return f64::NAN;
    }
    xsf_gammaincinv(b, p) / a
}

/// The shape `b` with `gdtr(a, b, x) = p`.
pub fn gdtrib(a: f64, p: f64, x: f64) -> f64 {
    if any_nan(&[a, p, x]) || !(0.0..=1.0).contains(&p) || a <= 0.0 || a.is_infinite() {
        return f64::NAN;
    }
    if x < 0.0 || x.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return if p == 0.0 { f64::NAN } else { 0.0 };
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p == 1.0 {
        return 0.0;
    }
    let f = |b: f64| -short(gamma_both(b, a * x), p);
    unbounded(solve(f, f64::MIN_POSITIVE, f64::MAX, 1.0))
}

/// The number of events `k`, taken as a real number, with `pdtr(k, m) = p`.
pub fn pdtrik(p: f64, m: f64) -> f64 {
    if any_nan(&[p, m]) || m < 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    // As `cdflib` had these edges.
    if p == 1.0 {
        return f64::NAN;
    }
    if p == 0.0 || m == 0.0 {
        return 0.0;
    }
    if m.is_infinite() {
        return f64::NAN;
    }
    // For the shape a = k + 1 of the incomplete gamma function, from 1 on.
    let f = |a: f64| short((gamma_both(a, m).1, gamma_both(a, m).0), p);
    if f(1.0) >= 0.0 {
        return 0.0;
    }
    unbounded(solve(f, 1.0, f64::MAX, m + 1.0)) - 1.0
}

/// The degrees of freedom `v` with `chdtr(v, x) = p`.
pub fn chdtriv(p: f64, x: f64) -> f64 {
    if any_nan(&[p, x]) || x <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 1.0 {
        return 0.0;
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return f64::NAN;
    }
    let f = |a: f64| -short(gamma_both(a, 0.5 * x), p);
    2.0 * unbounded(solve(f, f64::MIN_POSITIVE, f64::MAX, 0.5 * x))
}

/// The mean of the normal distribution with deviation `std` for which `x` is the `p` quantile.
pub fn nrdtrimn(p: f64, std: f64, x: f64) -> f64 {
    if std.is_nan() || std <= 0.0 || p.is_nan() || p <= 0.0 || p >= 1.0 {
        return f64::NAN;
    }
    x - std * ndtri(p)
}

/// The deviation of the normal distribution with mean `mean` for which `x` is the `p` quantile.
pub fn nrdtrisd(mean: f64, p: f64, x: f64) -> f64 {
    if any_nan(&[mean, p, x]) || p <= 0.0 || p >= 1.0 {
        return f64::NAN;
    }
    (x - mean) / ndtri(p)
}
