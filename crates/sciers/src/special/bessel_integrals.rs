//! Integrals of the Bessel functions of order 0, of the Struve functions and of the Airy functions,
//! written from their power series, their asymptotic series and quadrature.
//!
//! An oscillating tail, from `x` to infinity, is an integral of a Hankel function, which is taken
//! up the line `x + i s`, where it falls like `exp(-s)`.

use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, PI};
use std::sync::LazyLock;

use faer::c64;

use super::bessel::kve;
use super::bessel_whole::{j0, y0};
use super::cbessel::{airy, hankel1e};
use super::elementary::fused;
use super::integrals::exp1;
use super::orthogonal::{Family, gauss_points};
use super::struve::Double;

const EULER: f64 = 0.577_215_664_901_532_9;

/// The points and weights of a quadrature of Gauss.
fn rule(family: Family, n: usize) -> Vec<(f64, f64)> {
    let (x, w, _) = gauss_points(family, n).expect("a few points");
    let x = x.to_vec::<f64>().expect("float64");
    let w = w.to_vec::<f64>().expect("float64");
    x.into_iter().zip(w).collect()
}

static LEGENDRE: LazyLock<Vec<(f64, f64)>> = LazyLock::new(|| rule(Family::Legendre, 16));
static LAGUERRE: LazyLock<Vec<(f64, f64)>> = LazyLock::new(|| rule(Family::Laguerre(0.0), 30));

/// The integral of a smooth `f` over `[a, b]`, in pieces no longer than [`PIECE`].
fn quadrature(f: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    let pieces = ((b - a).abs() / PIECE).ceil().max(1.0);
    let half = 0.5 * (b - a) / pieces;
    let mut sum = 0.0;
    for i in 0..pieces as usize {
        let middle = a + half * (2 * i + 1) as f64;
        let part: f64 = LEGENDRE
            .iter()
            .map(|&(t, w)| w * f(middle + half * t))
            .sum();
        sum += part * half;
    }
    sum
}

/// The integral of `H1_v(t) t^-p` from `x` to infinity, for `x` of 15 or more.
fn hankel_tail(v: f64, x: f64, p: i32) -> c64 {
    let sum: c64 = LAGUERRE
        .iter()
        .map(|&(s, w)| {
            let z = c64::new(x, s);
            let f = hankel1e(v, z);
            w * if p == 0 { f } else { f.fdiv(z) }
        })
        .sum();
    sum * c64::new(0.0, 1.0) * c64::new(x.cos(), x.sin())
}

/// The sum of `term(k)` for `k = 0, 1, ...` until it changes nothing, `ratio(k)` being
/// `term(k + 1) / term(k)`.
fn series(first: f64, ratio: impl Fn(f64) -> f64, weight: impl Fn(f64) -> f64) -> f64 {
    let (mut sum, mut term) = (0.0, first);
    let mut k = 0.0;
    loop {
        let part = term * weight(k);
        sum += part;
        if k > 2.0 && part.abs() <= 1e-18 * sum.abs() || k > 2000.0 || !sum.is_finite() {
            return sum;
        }
        term *= ratio(k);
        k += 1.0;
    }
}

/// `1 + 1/2 + ... + 1/k`.
fn harmonic(k: f64) -> f64 {
    (1..=k as u32).map(|i| 1.0 / f64::from(i)).sum()
}

/// Where the power series of `J0`, `Y0` and `H0` stop and quadrature starts.
const NEAR: f64 = 4.0;
/// The length of the pieces of those quadratures: 16 points are exact to rounding on it.
const PIECE: f64 = 8.0;
/// Where the tails start.
const FAR: f64 = 25.0;

/// The integrals of `J0` and `Y0` from 0 to `x`, by their power series.
fn j0y0_series(x: f64) -> (f64, f64) {
    let q = -0.25 * x * x;
    let ratio = |k: f64| q / ((k + 1.0) * (k + 1.0));
    let j = series(x, ratio, |k| 1.0 / (2.0 * k + 1.0));
    let log = (0.5 * x).ln() + EULER;
    let y = series(x, ratio, |k| {
        (log - 1.0 / (2.0 * k + 1.0) - harmonic(k)) / (2.0 * k + 1.0)
    });
    (j, FRAC_2_PI * y)
}

/// The integrals of `J0` and of `Y0` from 0 to `x`; the second is NaN for `x < 0`.
pub fn itj0y0(x: f64) -> (f64, f64) {
    if x < 0.0 {
        return (-itj0y0(-x).0, f64::NAN);
    }
    if x.is_nan() {
        (x, x)
    } else if x == 0.0 {
        (0.0, 0.0)
    } else if x <= NEAR {
        j0y0_series(x)
    } else if x <= FAR {
        let (j, y) = j0y0_series(NEAR);
        (j + quadrature(j0, NEAR, x), y + quadrature(y0, NEAR, x))
    } else if x.is_infinite() {
        (1.0, 0.0)
    } else {
        let t = hankel_tail(0.0, x, 0);
        (1.0 - t.re, -t.im)
    }
}

/// `(1 - J0(t)) / t` integrated from 0 to `x`, by its power series.
fn it2j_series(x: f64) -> f64 {
    let q = -0.25 * x * x;
    let ratio = |k: f64| q / ((k + 2.0) * (k + 2.0));
    series(-q, ratio, |k| 1.0 / (2.0 * k + 2.0))
}

/// `Y0(t) / t` integrated from `x` to infinity, by its power series.
fn it2y_series(x: f64) -> f64 {
    let q = -0.25 * x * x;
    let ratio = |k: f64| q / ((k + 2.0) * (k + 2.0));
    let log = (0.5 * x).ln() + EULER;
    let rest = series(q, ratio, |k| {
        let n = 2.0 * k + 2.0;
        (log - harmonic(k + 1.0) - 1.0 / n) / n
    });
    PI / 6.0 - FRAC_2_PI * (0.5 * log * log + rest)
}

/// The integrals of `(1 - J0(t)) / t` from 0 to `x` and of `Y0(t) / t` from `x` to infinity; the
/// second is NaN for `x < 0`.
pub fn it2j0y0(x: f64) -> (f64, f64) {
    if x < 0.0 {
        return (it2j0y0(-x).0, f64::NAN);
    }
    if x.is_nan() {
        (x, x)
    } else if x == 0.0 {
        (0.0, f64::NEG_INFINITY)
    } else if x <= NEAR {
        (it2j_series(x), it2y_series(x))
    } else if x <= FAR {
        (
            it2j_series(NEAR) + quadrature(|t| (1.0 - j0(t)) / t, NEAR, x),
            it2y_series(NEAR) - quadrature(|t| y0(t) / t, NEAR, x),
        )
    } else if x.is_infinite() {
        (x, 0.0)
    } else {
        let t = hankel_tail(0.0, x, 1);
        ((0.5 * x).ln() + EULER + t.re, t.im)
    }
}

/// The integral of `f(x cosh u)` over `u` from 0 to infinity, by the rule of the trapezes, for an
/// `f` that falls like `exp(-t)`.
fn over_cosh(x: f64, f: impl Fn(f64, f64) -> f64) -> f64 {
    const STEP: f64 = 0.125;
    let mut sum = 0.5 * f(x, 1.0);
    for i in 1..10_000 {
        let c = (f64::from(i) * STEP).cosh();
        let part = f(x * c, c);
        sum += part;
        if part <= 1e-18 * sum {
            break;
        }
    }
    sum * STEP
}

/// The integrals of `I0` and `K0` from 0 to `x`; the second is NaN for `x < 0`.
pub fn iti0k0(x: f64) -> (f64, f64) {
    if x < 0.0 {
        return (-iti0k0(-x).0, f64::NAN);
    }
    if x.is_nan() {
        return (x, x);
    }
    if x == 0.0 {
        return (0.0, 0.0);
    }
    let q = 0.25 * x * x;
    let ratio = |k: f64| q / ((k + 1.0) * (k + 1.0));
    let i = if x > 720.0 {
        f64::INFINITY
    } else {
        series(x, ratio, |k| 1.0 / (2.0 * k + 1.0))
    };
    let k = if x <= 2.0 {
        let log = (0.5 * x).ln() + EULER;
        series(x, ratio, |k| {
            (harmonic(k) + 1.0 / (2.0 * k + 1.0) - log) / (2.0 * k + 1.0)
        })
    } else {
        FRAC_PI_2 - over_cosh(x, |t, c| (-t).exp() / c)
    };
    (i, k)
}

/// The integrals of `(I0(t) - 1) / t` from 0 to `x` and of `K0(t) / t` from `x` to infinity; the
/// second is NaN for `x < 0`.
pub fn it2i0k0(x: f64) -> (f64, f64) {
    if x < 0.0 {
        return (it2i0k0(-x).0, f64::NAN);
    }
    if x.is_nan() {
        return (x, x);
    }
    if x == 0.0 {
        return (0.0, f64::INFINITY);
    }
    let q = 0.25 * x * x;
    let ratio = |k: f64| q / ((k + 2.0) * (k + 2.0));
    let i = if x > 720.0 {
        f64::INFINITY
    } else {
        series(q, ratio, |k| 1.0 / (2.0 * k + 2.0))
    };
    let k = if x <= 2.0 {
        let log = (0.5 * x).ln() + EULER;
        let rest = series(q, ratio, |k| {
            let n = 2.0 * k + 2.0;
            (harmonic(k + 1.0) + 1.0 / n - log) / n
        });
        PI * PI / 24.0 + 0.5 * log * log - rest
    } else if x > 750.0 {
        0.0
    } else {
        over_cosh(x, |t, _| exp1(t))
    };
    (i, k)
}

/// The sum of `(-1)^k (2k - 1)!!^2 / x^(2k)` times a weight, for large `x`: the asymptotic series of
/// `H0 - Y0`.
fn struve_far(x: f64, weight: impl Fn(f64) -> f64) -> f64 {
    let (mut sum, mut term) = (0.0, 1.0f64);
    let mut k = 0.0f64;
    loop {
        sum += term * weight(k);
        let next = -term * (2.0 * k + 1.0) * (2.0 * k + 1.0) / (x * x);
        if next.abs() >= term.abs() || next.abs() < 1e-18 {
            return sum;
        }
        term = next;
        k += 1.0;
    }
}

/// Where the asymptotic series of the Struve function takes over.
const STRUVE_FAR: f64 = 30.0;

/// The sum of `term(k) / weight(k)`, `term(k + 1)` being `term(k) * -x^2 * above / below` for the
/// `(above, below)` of `ratio(k)`, in twice the precision: the terms reach `exp(x)`.
fn precise_series(x: f64, ratio: impl Fn(f64) -> (f64, f64), weight: impl Fn(f64) -> f64) -> f64 {
    fused(#[inline(always)] || precise_sum(x, ratio, weight))
}

#[inline(always)]
fn precise_sum(x: f64, ratio: impl Fn(f64) -> (f64, f64), weight: impl Fn(f64) -> f64) -> f64 {
    let square = Double(x, 0.0).mul(Double(-x, 0.0));
    let (mut sum, mut term) = (Double(0.0, 0.0), Double(1.0, 0.0));
    let mut k = 0.0;
    loop {
        let part = term.div(Double(weight(k), 0.0));
        sum = sum.add(part);
        if k > 2.0 && part.0.abs() <= 1e-18 * sum.0.abs() || k > 200.0 {
            return sum.0;
        }
        let (above, below) = ratio(k);
        term = term
            .mul(square)
            .mul(Double(above, 0.0))
            .div(Double(below, 0.0));
        k += 1.0;
    }
}

/// The integral of the Struve function `H0` from 0 to `x`.
pub fn itstruve0(x: f64) -> f64 {
    let x = x.abs();
    if x <= STRUVE_FAR {
        let ratio = |k: f64| {
            let odd = 2.0 * k + 3.0;
            (2.0 * k + 2.0, odd * odd * (2.0 * k + 4.0))
        };
        x * x / PI * precise_series(x, ratio, |_| 1.0)
    } else if x.is_infinite() || x.is_nan() {
        x
    } else {
        let rest = struve_far(x, |k| if k == 0.0 { 0.0 } else { -1.0 / (2.0 * k) });
        itj0y0(x).1 + FRAC_2_PI * ((2.0 * x).ln() + EULER + rest)
    }
}

/// The integral of `H0(t) / t` from `x` to infinity.
pub fn it2struve0(x: f64) -> f64 {
    if x < 0.0 {
        return PI - it2struve0(-x);
    }
    if x <= STRUVE_FAR {
        let ratio = |k: f64| (1.0, (2.0 * k + 3.0) * (2.0 * k + 3.0));
        FRAC_PI_2 - FRAC_2_PI * x * precise_series(x, ratio, |k| 2.0 * k + 1.0)
    } else if x.is_nan() {
        x
    } else if x.is_infinite() {
        0.0
    } else {
        let rest = struve_far(x, |k| 1.0 / (2.0 * k + 1.0));
        hankel_tail(0.0, x, 1).im + FRAC_2_PI * rest / x
    }
}

/// The integral of the modified Struve function `L0` from 0 to `x`.
pub fn itmodstruve0(x: f64) -> f64 {
    let x = x.abs();
    if x.is_nan() {
        return x;
    }
    if x > 720.0 {
        return f64::INFINITY;
    }
    let ratio =
        |k: f64| x * x / ((2.0 * k + 3.0) * (2.0 * k + 3.0)) * (2.0 * k + 2.0) / (2.0 * k + 4.0);
    series(x * x / PI, ratio, |_| 1.0)
}

/// Up to here the integrals of the Airy functions are their power series.
const AIRY_NEAR: f64 = 4.0;
/// From where the integrals of `Ai(-t)` and `Bi(-t)` are taken by their tails.
const AIRY_FAR: f64 = 10.0;

/// The integrals from 0 to `x` of the two series of which `Ai` and `Bi` are made (DLMF 9.4), times
/// `Ai(0)` and `-Ai'(0)`.
fn airy_series(x: f64) -> (f64, f64) {
    let cube = x * x * x;
    let (mut f, mut g) = (x, 0.5 * x * x);
    let (mut sum_f, mut sum_g) = (f, g);
    let mut k = 0.0;
    loop {
        let t = 3.0 * k;
        f *= (t + 1.0) * cube / ((t + 2.0) * (t + 3.0) * (t + 4.0));
        g *= (t + 2.0) * cube / ((t + 3.0) * (t + 4.0) * (t + 5.0));
        sum_f += f;
        sum_g += g;
        if k > 2.0 && f.abs() <= 1e-18 * sum_f.abs() && g.abs() <= 1e-18 * sum_g.abs()
            || !sum_f.is_finite()
        {
            break;
        }
        k += 1.0;
    }
    (
        0.355_028_053_887_817_2 * sum_f,
        0.258_819_403_792_806_8 * sum_g,
    )
}

/// The integrals from 0 to `x` of `Ai(t)`, `Bi(t)`, `Ai(-t)` and `Bi(-t)`.
pub fn itairy(x: f64) -> [f64; 4] {
    if x < 0.0 {
        let [a, b, c, d] = itairy(-x);
        return [-c, -d, -a, -b];
    }
    if x.is_nan() {
        return [x; 4];
    }
    let root = 3f64.sqrt();
    let zeta = 2.0 / 3.0 * x * x.sqrt();
    let ai = if x <= AIRY_NEAR {
        let (f, g) = airy_series(x);
        f - g
    } else if x > 30.0 {
        1.0 / 3.0
    } else {
        // The tail is that of `K_{1/3}` from `zeta` on.
        let tail: f64 = LAGUERRE
            .iter()
            .map(|&(s, w)| w * kve(1.0 / 3.0, zeta + s))
            .sum();
        1.0 / 3.0 - (-zeta).exp() * tail / (PI * root)
    };
    // The terms of `Bi` are all positive, so its series serves as far as it is finite.
    let bi = if x > 110.0 {
        f64::INFINITY
    } else {
        let (f, g) = airy_series(x);
        root * (f + g)
    };
    let (minus_a, minus_b) = if x <= AIRY_FAR {
        let near = x.min(AIRY_NEAR);
        let (f, g) = airy_series(-near);
        let (mut a, mut b) = (g - f, -root * (f + g));
        if x > near {
            let pieces = ((x - near) / 2.0).ceil();
            let half = 0.5 * (x - near) / pieces;
            for i in 0..pieces as usize {
                let middle = near + half * (2 * i + 1) as f64;
                for &(t, w) in LEGENDRE.iter() {
                    let [ai, _, bi, _] = airy(-(middle + half * t));
                    a += w * half * ai;
                    b += w * half * bi;
                }
            }
        }
        (a, b)
    } else if x.is_infinite() {
        (2.0 / 3.0, 0.0)
    } else {
        let turn = c64::new(root / 2.0, 0.5);
        let t = turn * hankel_tail(1.0 / 3.0, zeta, 0) / root;
        (2.0 / 3.0 - t.re, t.im)
    };
    [ai, bi, minus_a, minus_b]
}
