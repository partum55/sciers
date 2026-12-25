//! The gamma function, its logarithm and derivative and Spence's function of complex arguments,
//! translated from `xsf/loggamma.h`, `digamma.h`, `zlog1.h` and `_spence.pxd` of SciPy: see
//! `THIRD_PARTY.md`.

// The constants are those of the source.
#![allow(clippy::excessive_precision)]

use std::f64::consts::PI;

use faer::c64;

use super::gamma::{cos_pi, sin_pi, zeta};

const NAN: c64 = c64::new(f64::NAN, f64::NAN);

fn poly(coefficients: &[f64], z: c64) -> c64 {
    coefficients
        .iter()
        .fold(c64::new(0.0, 0.0), |s, &c| s * z + c)
}

/// `a / z` for real `a`, without overflow on the way.
fn rdiv(a: f64, z: c64) -> c64 {
    c64::new(a, 0.0).fdiv(z)
}

/// `sin(pi z)`.
fn csin_pi(z: c64) -> c64 {
    let (x, y) = (z.re, PI * z.im);
    let (s, c) = (sin_pi(x), cos_pi(x));
    if y.abs() < 700.0 {
        return c64::new(s * y.cosh(), c * y.sinh());
    }
    let e = (y.abs() / 2.0).exp();
    let big = |v: f64| if v == 0.0 { 0.0 } else { 0.5 * v * e * e };
    c64::new(big(s), big(c) * y.signum())
}

/// `cos(pi z)`.
fn ccos_pi(z: c64) -> c64 {
    csin_pi(c64::new(z.re + 0.5, z.im))
}

fn stirling(z: c64) -> c64 {
    const HLOG2PI: f64 = 0.918_938_533_204_672_7;
    const C: [f64; 8] = [
        -2.955_065_359_477_124e-2,
        6.410_256_410_256_41e-3,
        -1.917_526_917_526_917_5e-3,
        8.417_508_417_508_417e-4,
        -5.952_380_952_380_953e-4,
        7.936_507_936_507_937e-4,
        -2.777_777_777_777_778e-3,
        8.333_333_333_333_333e-2,
    ];
    let rz = rdiv(1.0, z);
    let rzz = rz.fdiv(z);
    (z - 0.5) * z.ln() - z + HLOG2PI + rz * poly(&C, rzz)
}

/// The logarithm of `z (z+1) ... (z+n)`, taken up to where Stirling's series holds, keeping the
/// branch.
fn recurrence(z: c64) -> c64 {
    let mut flips = 0;
    let mut was = false;
    let mut product = z;
    let mut z = z + 1.0;
    while z.re <= 7.0 {
        product *= z;
        let negative = product.im.is_sign_negative();
        flips += i32::from(negative && !was);
        was = negative;
        z += 1.0;
    }
    stirling(z) - product.ln() - c64::new(0.0, f64::from(flips) * 2.0 * PI)
}

/// The series of `loggamma` around 1.
fn taylor(z: c64) -> c64 {
    const C: [f64; 23] = [
        -4.347_826_605_304_026e-2,
        4.545_455_629_320_467e-2,
        -4.761_907_033_014_223e-2,
        5.000_004_769_810_17e-2,
        -5.263_167_937_961_666e-2,
        5.555_576_762_740_361e-2,
        -5.882_397_865_868_458e-2,
        6.250_095_514_121_304e-2,
        -6.666_870_588_242_047e-2,
        7.143_294_629_536_134e-2,
        -7.693_251_641_135_219e-2,
        8.335_384_054_610_9e-2,
        -9.095_401_714_582_904e-2,
        1.000_994_575_127_818e-1,
        -1.113_342_658_695_647e-1,
        1.255_096_695_247_430_4e-1,
        -1.440_498_967_688_461_2e-1,
        1.695_571_769_974_082e-1,
        -2.073_855_510_286_739_9e-1,
        2.705_808_084_277_845_5e-1,
        -4.006_856_343_865_314_3e-1,
        8.224_670_334_241_132e-1,
        -5.772_156_649_015_329e-1,
    ];
    let z = z - 1.0;
    z * poly(&C, z)
}

/// `ln(z)`, by its series near 1.
fn zlog1(z: c64) -> c64 {
    if (z - 1.0).norm() > 0.1 {
        return z.ln();
    }
    let z = z - 1.0;
    let mut coeff = c64::new(-1.0, 0.0);
    let mut res = c64::new(0.0, 0.0);
    if z.re == 0.0 && z.im == 0.0 {
        return res;
    }
    for n in 1..17 {
        coeff *= -z;
        res += coeff / f64::from(n);
        if (res.fdiv(coeff)).norm() < f64::EPSILON {
            break;
        }
    }
    res
}

/// Whether `z` is 0, -1, -2 and so on.
fn is_pole(z: c64) -> bool {
    z.im == 0.0 && z.re <= 0.0 && z.re == z.re.floor()
}

/// The principal branch of the logarithm of the gamma function.
pub fn cloggamma(z: c64) -> c64 {
    const LOGPI: f64 = 1.144_729_885_849_400_2;
    if z.re.is_nan() || z.im.is_nan() || is_pole(z) {
        return NAN;
    }
    if z.re > 7.0 || z.im.abs() > 7.0 {
        stirling(z)
    } else if (z - 1.0).norm() < 0.2 {
        taylor(z)
    } else if (z - 2.0).norm() < 0.2 {
        zlog1(z - 1.0) + taylor(z - 1.0)
    } else if z.re < 0.1 {
        // The reflection formula, on the branch of Hare.
        let turns = (2.0 * PI).copysign(z.im) * (0.5 * z.re + 0.25).floor();
        c64::new(LOGPI, turns) - csin_pi(z).ln() - cloggamma(1.0 - z)
    } else if !z.im.is_sign_negative() {
        recurrence(z)
    } else {
        recurrence(z.conj()).conj()
    }
}

/// `exp(w)` whose parts are infinite, not NaN, where `exp(Re w)` overflows.
fn cexp(w: c64) -> c64 {
    let (sin, cos) = w.im.sin_cos();
    let part = |t: f64| {
        if t == 0.0 {
            t
        } else if w.re > 700.0 {
            (w.re - 700.0).exp() * t * 700f64.exp()
        } else {
            w.re.exp() * t
        }
    };
    c64::new(part(cos), part(sin))
}

/// The gamma function of a complex argument.
pub fn cgamma(z: c64) -> c64 {
    if !z.re.is_finite() || !z.im.is_finite() || is_pole(z) {
        return NAN;
    }
    cexp(cloggamma(z))
}

/// `1 / gamma(z)`.
pub fn crgamma(z: c64) -> c64 {
    if !z.re.is_finite() || !z.im.is_finite() {
        return NAN;
    }
    if is_pole(z) {
        return c64::new(0.0, 0.0);
    }
    cexp(-cloggamma(z))
}

/// The series of `digamma` around one of its roots, in the zeta function of Hurwitz.
fn around_root(z: c64, root: f64, value: f64) -> c64 {
    let mut res = c64::new(value, 0.0);
    let mut coeff = c64::new(-1.0, 0.0);
    let z = z - root;
    for n in 1..100 {
        coeff *= -z;
        let term = coeff * zeta(f64::from(n + 1), root);
        res += term;
        if term.norm() < f64::EPSILON * res.norm() {
            break;
        }
    }
    res
}

fn asymptotic(z: c64) -> c64 {
    // The numbers of Bernoulli of even index, from the second.
    const B: [f64; 16] = [
        0.166_666_666_666_666_66,
        -0.033_333_333_333_333_33,
        0.023_809_523_809_523_808,
        -0.033_333_333_333_333_33,
        0.075_757_575_757_575_76,
        -0.253_113_553_113_553_1,
        1.166_666_666_666_666_7,
        -7.092_156_862_745_098,
        54.971_177_944_862_156,
        -529.124_242_424_242_4,
        6_192.123_188_405_797,
        -86_580.253_113_553_12,
        1_425_517.166_666_666_7,
        -27_298_231.067_816_09,
        601_580_873.900_642_4,
        -15_116_315_767.092_157,
    ];
    if !(z.re.is_finite() && z.im.is_finite()) {
        return z.ln();
    }
    let rzz = rdiv(1.0, z).fdiv(z);
    let mut zfac = c64::new(1.0, 0.0);
    let mut res = z.ln() - rdiv(0.5, z);
    for (k, b) in B.iter().enumerate() {
        zfac *= rzz;
        let term = zfac * (-b / (2 * (k + 1)) as f64);
        res += term;
        if term.norm() < f64::EPSILON * res.norm() {
            break;
        }
    }
    res
}

/// The digamma function of a complex argument.
pub fn cdigamma(z: c64) -> c64 {
    const POSROOT: f64 = 1.461_632_144_968_362_3;
    const POSROOTVAL: f64 = -9.241_265_521_729_427e-17;
    const NEGROOT: f64 = -0.504_083_008_264_455_4;
    const NEGROOTVAL: f64 = 7.289_763_902_976_895e-17;
    const SMALL: f64 = 16.0;
    if z.re <= 0.0 && z.im == 0.0 && z.re.ceil() == z.re {
        return NAN;
    }
    if (z - NEGROOT).norm() < 0.3 {
        return around_root(z, NEGROOT, NEGROOTVAL);
    }
    let mut z = z;
    let mut res = c64::new(0.0, 0.0);
    if z.re < 0.0 && z.im.abs() < SMALL {
        res = -PI * ccos_pi(z).fdiv(csin_pi(z));
        z = 1.0 - z;
    }
    let mut abs = z.norm();
    if abs < 0.5 {
        res += rdiv(-1.0, z);
        z += 1.0;
        abs = z.norm();
    }
    if (z - POSROOT).norm() < 0.5 {
        res += around_root(z, POSROOT, POSROOTVAL);
    } else if abs > SMALL || abs.is_nan() {
        res += asymptotic(z);
    } else if z.re >= 0.0 {
        let n = (SMALL - abs).trunc() + 1.0;
        let far = z + n;
        res += asymptotic(far);
        for k in 1..=n as i32 {
            res -= rdiv(1.0, far - f64::from(k));
        }
    } else {
        let n = (SMALL - abs).trunc() - 1.0;
        let far = z - n;
        res += asymptotic(far);
        for k in 0..n as i32 {
            res += rdiv(1.0, far + f64::from(k));
        }
    }
    res
}

/// `pi^2 / 6`.
const PISQ_6: f64 = 1.644_934_066_848_226_4;

/// Spence's series around 0.
fn spence_near_0(z: c64) -> c64 {
    if z.re == 0.0 && z.im == 0.0 {
        return c64::new(PISQ_6, 0.0);
    }
    let mut zfac = c64::new(1.0, 0.0);
    let (mut sum1, mut sum2) = (c64::new(0.0, 0.0), c64::new(0.0, 0.0));
    for n in 1..500 {
        let n = f64::from(n);
        zfac *= z;
        let term1 = zfac / (n * n);
        sum1 += term1;
        let term2 = zfac / n;
        sum2 += term2;
        if term1.norm() <= f64::EPSILON * sum1.norm() && term2.norm() <= f64::EPSILON * sum2.norm()
        {
            break;
        }
    }
    PISQ_6 - sum1 + zlog1(z) * sum2
}

/// Spence's series around 1.
fn spence_near_1(z: c64) -> c64 {
    if z.re == 1.0 && z.im == 0.0 {
        return c64::new(0.0, 0.0);
    }
    let z = 1.0 - z;
    let zz = z * z;
    let mut zfac = c64::new(1.0, 0.0);
    let mut res = c64::new(0.0, 0.0);
    for n in 1..500 {
        let n = f64::from(n);
        zfac *= z;
        // The divisions one at a time, against overflow.
        let term = zfac / (n * n) / ((n + 1.0) * (n + 1.0)) / ((n + 2.0) * (n + 2.0));
        res += term;
        if term.norm() <= f64::EPSILON * res.norm() {
            break;
        }
    }
    res *= 4.0 * zz;
    res += 4.0 * z + 5.75 * zz + 3.0 * (1.0 - zz) * zlog1(1.0 - z);
    res.fdiv(1.0 + 4.0 * z + zz)
}

/// Spence's function, the integral of `ln(t) / (1 - t)` from 1 to `z`, of a complex argument.
pub fn cspence(z: c64) -> c64 {
    if z.norm() < 0.5 {
        spence_near_0(z)
    } else if (1.0 - z).norm() > 1.0 {
        let l = zlog1(z - 1.0);
        -spence_near_1(z.fdiv(z - 1.0)) - PISQ_6 - 0.5 * l * l
    } else {
        spence_near_1(z)
    }
}

/// The function of Spence of a real number, NaN below 0, by Cephes: see `THIRD_PARTY.md`.
pub fn spence(x: f64) -> f64 {
    #[rustfmt::skip]
    const A: [f64; 8] = [
        4.651_285_860_739_900_5e-5, 7.315_890_452_380_947e-3, 1.338_476_395_783_090_2e-1,
        8.796_913_117_545_303e-1, 2.711_498_511_965_534_7, 4.256_971_560_081_218,
        3.297_713_409_852_251, 1.0,
    ];
    #[rustfmt::skip]
    const B: [f64; 8] = [
        6.909_904_889_125_533e-4, 2.540_437_639_325_444e-2, 2.829_748_606_025_681e-1,
        1.411_725_977_518_310_7, 3.638_005_333_451_370_8, 5.032_788_801_433_17,
        3.547_713_409_852_251, 1.0,
    ];
    let polynomial = |x: f64, c: &[f64; 8]| c.iter().fold(0.0, |s, c| s * x + c);
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return PI * PI / 6.0;
    }
    if x == 1.0 {
        return 0.0;
    }
    if x == f64::INFINITY {
        return f64::NEG_INFINITY;
    }
    // Onto `[0.5, 1.5]` by `1 / x` and `1 - x`.
    let inverted = x > 1.5;
    let x = if x > 2.0 { 1.0 / x } else { x };
    let w = if x > 1.5 {
        1.0 / x - 1.0
    } else if x < 0.5 {
        -x
    } else {
        x - 1.0
    };
    let mut y = -w * polynomial(w, &A) / polynomial(w, &B);
    if x < 0.5 {
        y = PI * PI / 6.0 - x.ln() * (-x).ln_1p() - y;
    }
    if inverted {
        let z = x.ln();
        y = -0.5 * z * z - y;
    }
    y
}

/// `x * ln(y)`, and 0 where `x` is 0.
pub fn cxlogy(x: c64, y: c64) -> c64 {
    if x == c64::new(0.0, 0.0) && !y.re.is_nan() && !y.im.is_nan() {
        c64::new(0.0, 0.0)
    } else {
        x * y.ln()
    }
}

/// `x * ln(1 + y)`, and 0 where `x` is 0.
pub fn cxlog1py(x: c64, y: c64) -> c64 {
    if x == c64::new(0.0, 0.0) && !y.re.is_nan() && !y.im.is_nan() {
        c64::new(0.0, 0.0)
    } else {
        x * super::elementary::clog1p(y)
    }
}
