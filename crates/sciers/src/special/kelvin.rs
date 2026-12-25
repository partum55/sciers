//! The Kelvin functions, `ber(x) + i bei(x) = I0(x e^(i pi/4))` and
//! `ker(x) + i kei(x) = K0(x e^(i pi/4))`.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

const EULER: f64 = 0.577_215_664_901_532_9;

use faer::c64;

use super::cbessel::{cive, ckv};

const W: c64 = c64::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2);

/// Up to here `ber` and `bei` are their power series, which keep both parts.
const SERIES: f64 = 10.0;

/// `ber + i bei` and its derivative.
fn first(x: f64) -> (c64, c64) {
    let a = x.abs();
    let (value, slope) = if a <= SERIES {
        // The terms of `I0(x w)` are those of `J0` in `x`, turned by `i` each.
        let q = 0.25 * a * a;
        let (mut re, mut im, mut dre, mut dim) = (1.0, 0.0, 0.0, 0.0);
        let mut term = 1.0;
        for k in 1..100 {
            let n = f64::from(k);
            term *= q / (n * n);
            let slope = 2.0 * n * term / a;
            let sign = if (k / 2) % 2 == 0 { 1.0 } else { -1.0 };
            if k % 2 == 0 {
                re += sign * term;
                dre += sign * slope;
            } else {
                im += sign * term;
                dim += sign * slope;
            }
            if term <= 1e-18 * im.abs() || a == 0.0 {
                break;
            }
        }
        if a == 0.0 {
            (c64::new(1.0, 0.0), c64::new(0.0, 0.0))
        } else {
            (c64::new(re, im), c64::new(dre, dim))
        }
    } else if a.is_finite() {
        // The scaled functions, and the growth in two halves, which alone may overflow.
        let half = (0.5 * a * W.re).exp();
        let grow = |w: c64| c64::new(w.re * half * half, w.im * half * half);
        (grow(cive(0.0, a * W)), grow(W * cive(1.0, a * W)))
    } else {
        let nan = c64::new(f64::NAN, f64::NAN);
        (nan, nan)
    };
    (value, if x < 0.0 { -slope } else { slope })
}

/// Below here `ker` and `kei` are their power series (DLMF 10.31.2), which keep the small part
/// of the derivative.
const SMALL: f64 = 2.0;

fn second_near_zero(x: f64) -> (c64, c64) {
    let (be, bep) = first(x);
    let log = c64::new((0.5 * x).ln() + EULER, FRAC_PI_4);
    let q = c64::new(0.0, 0.25 * x * x);
    let (mut sum, mut slope) = (c64::new(0.0, 0.0), c64::new(0.0, 0.0));
    let (mut term, mut harmonic) = (c64::new(1.0, 0.0), 0.0);
    for k in 1..40 {
        let n = f64::from(k);
        term *= q / (n * n);
        harmonic += 1.0 / n;
        sum += term * harmonic;
        slope += term * (harmonic * 2.0 * n / x);
        if term.norm() <= 1e-18 * sum.norm() {
            break;
        }
    }
    (sum - log * be, slope - be / x - log * bep)
}

/// `ker + i kei` and its derivative.
fn second(x: f64) -> (c64, c64) {
    let nan = c64::new(f64::NAN, f64::NAN);
    if x < 0.0 || x.is_nan() {
        (nan, nan)
    } else if x == 0.0 {
        (
            c64::new(f64::INFINITY, -FRAC_PI_4),
            c64::new(f64::NEG_INFINITY, 0.0),
        )
    } else if x <= SMALL {
        second_near_zero(x)
    } else if x > 1100.0 {
        (c64::new(0.0, 0.0), c64::new(0.0, 0.0))
    } else {
        (ckv(0.0, x * W), -W * ckv(1.0, x * W))
    }
}

/// `ber + i bei`, `ker + i kei` and their derivatives.
pub fn kelvin(x: f64) -> [c64; 4] {
    let (be, bep) = first(x);
    let (ke, kep) = second(x);
    [be, ke, bep, kep]
}

macro_rules! part {
    ($($name:ident = $of:ident.$value:tt.$part:ident, $doc:literal;)*) => {$(
        #[doc = $doc]
        pub fn $name(x: f64) -> f64 {
            $of(x).$value.$part
        }
    )*};
}

part! {
    ber = first.0.re, "The Kelvin function `ber`.";
    bei = first.0.im, "The Kelvin function `bei`.";
    berp = first.1.re, "The derivative of `ber`.";
    beip = first.1.im, "The derivative of `bei`.";
    ker = second.0.re, "The Kelvin function `ker`.";
    kei = second.0.im, "The Kelvin function `kei`.";
    kerp = second.1.re, "The derivative of `ker`.";
    keip = second.1.im, "The derivative of `kei`.";
}
