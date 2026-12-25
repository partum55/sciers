//! The exponential, trigonometric, hyperbolic and Fresnel integrals of complex arguments.
//!
//! `E1` is its power series and, away from the negative real axis, the continued fraction of
//! DLMF 6.9. `sici` and `shichi` follow `xsf/sici.h` of SciPy, and the real Fresnel integrals are
//! those of Cephes: see `THIRD_PARTY.md`.

// The constants are those of the source.
#![allow(clippy::excessive_precision)]

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use faer::c64;

use super::faddeeva::{cerf, wofz};
use super::gamma::{cos_pi, sin_pi};
use super::integrals::expi;

const EULER: f64 = 0.577_215_664_901_532_9;
const I: c64 = c64::new(0.0, 1.0);

fn real(x: f64) -> c64 {
    c64::new(x, 0.0)
}

/// The exponential integral `E1` of a complex argument, cut along the negative real axis, above
/// which it is `-Ei(-x) - i pi`.
pub fn cexp1(z: c64) -> c64 {
    let r = z.norm();
    if r == 0.0 {
        return real(f64::INFINITY);
    }
    if r.is_nan() {
        return c64::new(f64::NAN, f64::NAN);
    }
    // The series loses as `exp(|z| + Re z)`: only near the negative real axis, or for small `z`.
    let series = r + z.re <= 3.0 && r < 40.0;
    let mut e1 = if series {
        let mut sum = real(1.0);
        let mut term = real(1.0);
        for k in 1..500 {
            let k = f64::from(k);
            term *= -z * (k / ((k + 1.0) * (k + 1.0)));
            sum += term;
            if term.norm() <= 1e-17 * sum.norm() {
                break;
            }
        }
        let log = if z.im == 0.0 && z.re < 0.0 {
            real((-z.re).ln())
        } else {
            z.ln()
        };
        -EULER - log + z * sum
    } else if r >= 40.0 && r + z.re <= 10.0 {
        // The asymptotic series, exact here to rounding.
        let inverse = real(1.0).fdiv(z);
        let (mut sum, mut term) = (real(1.0), real(1.0));
        for k in 1..40 {
            term *= inverse * -f64::from(k);
            sum += term;
            if term.norm() <= 1e-17 {
                break;
            }
        }
        (-z).exp() * inverse * sum
    } else {
        // The continued fraction by the method of Lentz.
        let tiny = 1e-300;
        let mut b = z + 1.0;
        let mut c = real(1.0 / tiny);
        let mut d = real(1.0).fdiv(b);
        let mut h = d;
        for k in 1..100_000 {
            let a = -f64::from(k) * f64::from(k);
            b += 2.0;
            d = real(1.0).fdiv(d * a + b);
            c = b + real(a).fdiv(c);
            let step = c * d;
            h *= step;
            if (step - 1.0).norm() <= f64::EPSILON {
                break;
            }
        }
        h * (-z).exp()
    };
    if z.im == 0.0 && z.re < 0.0 {
        e1.im = -PI.copysign(z.im);
    }
    e1
}

/// The exponential integral `Ei` of a complex argument.
pub fn cexpi(z: c64) -> c64 {
    if z.im == 0.0 && z.re > 0.0 {
        return c64::new(expi(z.re), 0.0f64.copysign(z.im));
    }
    let mut ei = -cexp1(-z);
    if z.im > 0.0 {
        ei.im += PI;
    } else if z.im < 0.0 {
        ei.im -= PI;
    }
    ei
}

/// The power series of `si` and `ci` (`sign = -1`) or `shi` and `chi` (`sign = 1`) without the
/// logarithm.
fn power_series(sign: f64, z: c64) -> (c64, c64) {
    let mut fac = z;
    let mut s = fac;
    let mut c = real(0.0);
    for n in 1..100 {
        let n = f64::from(n);
        fac *= sign * z / (2.0 * n);
        let term2 = fac / (2.0 * n);
        c += term2;
        fac *= z / (2.0 * n + 1.0);
        let term1 = fac / (2.0 * n + 1.0);
        s += term1;
        if term1.norm() <= f64::EPSILON * s.norm() && term2.norm() <= f64::EPSILON * c.norm() {
            break;
        }
    }
    (s, c)
}

/// The sine and cosine integrals of a complex argument.
pub fn csici(z: c64) -> (c64, c64) {
    if z == real(f64::INFINITY) {
        return (real(FRAC_PI_2), real(0.0));
    }
    if z == real(f64::NEG_INFINITY) {
        return (real(-FRAC_PI_2), c64::new(0.0, PI));
    }
    if z.norm() < 0.8 {
        let (s, c) = power_series(-1.0, z);
        if z == real(0.0) {
            return (s, c64::new(f64::NEG_INFINITY, f64::NAN));
        }
        return (s, c + EULER + z.ln());
    }
    let jz = I * z;
    let (a, b) = (cexpi(jz), cexpi(-jz));
    let mut si = c64::new(0.0, -0.5) * (a - b);
    let mut ci = 0.5 * (a + b);
    if z.re == 0.0 {
        if z.im > 0.0 {
            ci.im += FRAC_PI_2;
        } else if z.im < 0.0 {
            ci.im -= FRAC_PI_2;
        }
    } else if z.re > 0.0 {
        si -= FRAC_PI_2;
    } else {
        si += FRAC_PI_2;
        ci.im += if z.im >= 0.0 { PI } else { -PI };
    }
    (si, ci)
}

/// The hyperbolic sine and cosine integrals of a complex argument.
pub fn cshichi(z: c64) -> (c64, c64) {
    if z == real(f64::INFINITY) {
        return (z, z);
    }
    if z == real(f64::NEG_INFINITY) {
        return (z, -z);
    }
    if z.norm() < 0.8 {
        let (s, c) = power_series(1.0, z);
        if z == real(0.0) {
            return (s, c64::new(f64::NEG_INFINITY, f64::NAN));
        }
        return (s, c + EULER + z.ln());
    }
    let (a, b) = (cexpi(z), cexpi(-z));
    let mut shi = 0.5 * (a - b);
    let mut chi = 0.5 * (a + b);
    if z.im > 0.0 {
        shi.im -= FRAC_PI_2;
        chi.im += FRAC_PI_2;
    } else if z.im < 0.0 {
        shi.im += FRAC_PI_2;
        chi.im -= FRAC_PI_2;
    } else if z.re < 0.0 {
        chi.im += PI;
    }
    (shi, chi)
}

/// The hyperbolic sine and cosine integrals `Shi(x)` and `Chi(|x|)`.
pub fn shichi(x: f64) -> (f64, f64) {
    let a = x.abs();
    if a.is_nan() {
        return (x, x);
    }
    if a == 0.0 {
        return (x, f64::NEG_INFINITY);
    }
    if a > 40.0 {
        // `E1(a)` is nothing next to `Ei(a)` here.
        let half = 0.5 * expi(a);
        return (half.copysign(x), half);
    }
    // The terms of `sinh` and `cosh` over their order, all positive.
    let (mut shi, mut chi, mut term) = (0.0, 0.0, 1.0);
    let mut k = 1.0;
    while k < 200.0 {
        term *= a / k;
        let part = term / k;
        if (k as u32) % 2 == 1 {
            shi += part;
        } else {
            chi += part;
            if part < 1e-17 * chi {
                break;
            }
        }
        k += 1.0;
    }
    (shi.copysign(x), EULER + a.ln() + chi)
}

fn polynomial(x: f64, coefficients: &[f64]) -> f64 {
    coefficients.iter().fold(0.0, |s, c| s * x + c)
}

/// The Fresnel integrals `S(x)` and `C(x)`, of `sin` and `cos` of `pi t^2 / 2`.
pub fn fresnel(x: f64) -> (f64, f64) {
    #[rustfmt::skip]
    const SN: [f64; 6] = [
        -2.991_819_194_010_198_5e3, 7.088_400_452_577_386e5, -6.297_414_862_058_625e7,
        2.548_908_805_733_763_6e9, -4.429_795_180_596_978e10, 3.180_162_978_765_678e11,
    ];
    #[rustfmt::skip]
    const SD: [f64; 7] = [
        1.0, 2.813_762_688_899_943e2, 4.558_478_108_065_326e4, 5.173_438_887_700_964e6,
        4.193_202_458_981_112_3e8, 2.244_117_956_453_409e10, 6.073_663_894_900_846e11,
    ];
    #[rustfmt::skip]
    const CN: [f64; 6] = [
        -4.988_431_145_735_736e-8, 9.504_280_628_298_596e-6, -6.451_914_356_839_651e-4,
        1.888_433_193_967_038_5e-2, -2.055_259_009_550_138_8e-1, 1.0,
    ];
    #[rustfmt::skip]
    const CD: [f64; 7] = [
        3.999_829_689_724_959_8e-12, 9.154_392_157_746_574e-10, 1.250_018_624_795_988_2e-7,
        1.222_627_890_241_790_3e-5, 8.680_295_429_417_843e-4, 4.121_420_907_221_998e-2,
        1.0,
    ];
    #[rustfmt::skip]
    const FN: [f64; 10] = [
        4.215_435_550_436_775e-1, 1.434_079_197_807_588_6e-1, 1.152_209_550_735_857_6e-2,
        3.450_179_397_825_740_3e-4, 4.636_137_492_878_673e-6, 3.055_689_837_902_576e-8,
        1.023_045_141_649_072_3e-10, 1.720_107_432_681_618_3e-13, 1.342_832_762_330_627_6e-16,
        3.763_297_112_699_879e-20,
    ];
    #[rustfmt::skip]
    const FD: [f64; 11] = [
        1.0, 7.515_863_983_533_789e-1, 1.168_889_258_591_913_8e-1, 6.440_515_265_088_586e-3,
        1.559_344_091_641_530_2e-4, 1.846_275_673_489_305_5e-6, 1.126_992_247_639_990_4e-8,
        3.601_400_295_893_714e-11, 5.887_545_336_215_784e-14, 4.520_014_340_741_297e-17,
        1.254_432_370_900_112_6e-20,
    ];
    #[rustfmt::skip]
    const GN: [f64; 11] = [
        5.044_420_736_433_832_7e-1, 1.971_028_335_255_234e-1, 1.876_485_840_925_752_5e-2,
        6.840_793_809_153_931e-4, 1.151_388_261_118_842_8e-5, 9.828_524_436_884_222e-8,
        4.453_444_158_617_501_4e-10, 1.082_680_411_390_208_7e-12, 1.375_554_606_332_618e-15,
        8.363_544_356_306_774e-19, 1.869_587_101_627_832_4e-22,
    ];
    #[rustfmt::skip]
    const GD: [f64; 12] = [
        1.0, 1.474_957_599_251_283_2, 3.377_489_891_200_2e-1, 2.536_037_414_203_388e-2,
        8.146_791_071_843_061e-4, 1.275_450_756_677_291_2e-5, 1.043_145_896_575_719_9e-7,
        4.606_807_281_465_204e-10, 1.102_732_150_662_402_7e-12, 1.387_965_312_595_788_7e-15,
        8.391_588_162_831_187e-19, 1.869_587_101_627_832_4e-22,
    ];
    let a = x.abs();
    let (s, c) = if a.is_infinite() {
        (0.5, 0.5)
    } else if a * a < 2.5625 {
        let t = (a * a) * (a * a);
        (
            a * (a * a) * polynomial(t, &SN) / polynomial(t, &SD),
            a * polynomial(t, &CN) / polynomial(t, &CD),
        )
    } else if a > 36974.0 {
        (
            0.5 - 1.0 / (PI * a) * cos_pi(a * a / 2.0),
            0.5 + 1.0 / (PI * a) * sin_pi(a * a / 2.0),
        )
    } else {
        let x2 = a * a;
        let t = PI * x2;
        let u = 1.0 / (t * t);
        let f = 1.0 - u * polynomial(u, &FN) / polynomial(u, &FD);
        let g = polynomial(u, &GN) / polynomial(u, &GD) / t;
        let (cos, sin) = (cos_pi(x2 / 2.0), sin_pi(x2 / 2.0));
        let t = PI * a;
        (0.5 - (f * cos + g * sin) / t, 0.5 + (f * sin - g * cos) / t)
    };
    (s.copysign(x), c.copysign(x))
}

/// The Fresnel integrals `S(z)` and `C(z)` of a complex argument.
pub fn cfresnel(z: c64) -> (c64, c64) {
    if z.im == 0.0 {
        let (s, c) = fresnel(z.re);
        return (c64::new(s, z.im), c64::new(c, z.im));
    }
    if z.re == 0.0 {
        let (s, c) = fresnel(z.im);
        return (c64::new(z.re, -s), c64::new(z.re, c));
    }
    if z.norm() <= 1.6 {
        // The power series, in `(pi/2) z^2`.
        let t = z * z * FRAC_PI_2;
        let (mut s, mut c) = (real(0.0), real(0.0));
        let mut term = z;
        for k in 0..60 {
            let part = term / f64::from(2 * k + 1);
            let sign = if (k / 2) % 2 == 0 { 1.0 } else { -1.0 };
            if k % 2 == 0 {
                c += part * sign;
            } else {
                s += part * sign;
            }
            term *= t / f64::from(k + 1);
            if term.norm() < 1e-18 * s.norm() {
                break;
            }
        }
        return (s, c);
    }
    let half = 0.5 * PI.sqrt();
    let a = c64::new(0.5, 0.5) * cerf(c64::new(half, -half) * z);
    let b = c64::new(0.5, -0.5) * cerf(c64::new(half, half) * z);
    // By parts: a product with `i` would make NaN of an infinity.
    (
        c64::new(0.5 * (a.im - b.im), 0.5 * (b.re - a.re)),
        c64::new(0.5 * (a.re + b.re), 0.5 * (a.im + b.im)),
    )
}

/// The modified Fresnel integrals `F+(x)`, of `exp(i t^2)` from `x` to infinity, and
/// `K+(x) = exp(-i (x^2 + pi/4)) F+(x) / sqrt(pi)`.
pub fn modfresnelp(x: f64) -> (c64, c64) {
    if x.is_infinite() {
        let f = if x > 0.0 {
            real(0.0)
        } else {
            c64::new(1.0, 1.0) * (0.5 * PI).sqrt()
        };
        let k = if x > 0.0 {
            real(0.0)
        } else {
            c64::new(f64::NAN, f64::NAN)
        };
        return (f, k);
    }
    let k = 0.5 * wofz(c64::new(x, x) * std::f64::consts::FRAC_1_SQRT_2);
    let (sin, cos) = (x * x).sin_cos();
    let (s4, c4) = FRAC_PI_4.sin_cos();
    let turn = c64::new(cos, sin) * c64::new(c4, s4);
    (PI.sqrt() * turn * k, k)
}

/// `F-(x)` and `K-(x)`, the conjugates of those of [`modfresnelp`].
pub fn modfresnelm(x: f64) -> (c64, c64) {
    let (f, k) = modfresnelp(x);
    (f.conj(), k.conj())
}
