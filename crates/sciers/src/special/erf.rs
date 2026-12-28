//! The error function, the normal distribution and their inverses.

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

use super::gamma::poly;

/// `2 / sqrt(pi)`
const FRAC_2_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

// The rational functions of FreeBSD's `s_erf.c` (Sun Microsystems): see `THIRD_PARTY.md`.
#[rustfmt::skip]
const NEAR_P: [f64; 5] = [
    0.12837916709551256, -0.3250421072470015, -0.02848174957559851, -0.005770270296489442,
    -2.3763016656650163e-05,
];
#[rustfmt::skip]
const NEAR_Q: [f64; 6] = [
    1.0, 0.39791722395915535, 0.0650222499887673, 0.005081306281875766, 0.00013249473800432164,
    -3.960228278775368e-06,
];
#[rustfmt::skip]
const ONE_P: [f64; 7] = [
    -0.0023621185607526594, 0.41485611868374833, -0.3722078760357013, 0.31834661990116175,
    -0.11089469428239668, 0.035478304325618236, -0.002166375594868791,
];
#[rustfmt::skip]
const ONE_Q: [f64; 7] = [
    1.0, 0.10642088040084423, 0.540397917702171, 0.07182865441419627, 0.12617121980876164,
    0.01363708391202905, 0.011984499846799107,
];
#[rustfmt::skip]
const RIGHT_P: [f64; 8] = [
    -0.009864944034847148, -0.6938585727071818, -10.558626225323291, -62.375332450326006,
    -162.39666946257347, -184.60509290671104, -81.2874355063066, -9.814329344169145,
];
#[rustfmt::skip]
const RIGHT_Q: [f64; 9] = [
    1.0, 19.651271667439257, 137.65775414351904, 434.56587747522923, 645.3872717332679,
    429.00814002756783, 108.63500554177944, 6.570249770319282, -0.0604244152148581,
];
#[rustfmt::skip]
const FAR_P: [f64; 7] = [
    -0.0098649429247001, -0.799283237680523, -17.757954917754752, -160.63638485582192,
    -637.5664433683896, -1025.0951316110772, -483.5191916086514,
];
#[rustfmt::skip]
const FAR_Q: [f64; 8] = [
    1.0, 30.33806074348246, 325.7925129965739, 1536.729586084437, 3199.8582195085955,
    2553.0504064331644, 474.52854120695537, -22.44095244658582,
];
/// `erf(1)` in single precision.
const ERF_ONE: f64 = 0.8450629115104675;

/// The leading half of the digits of `x`, whose square is exact.
fn leading(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0xffff_ffff_0000_0000)
}

/// `exp(-x^2)`, with the digits that rounding the square would lose.
pub(super) fn exp_neg_square(x: f64) -> f64 {
    if x.abs() > 1e3 {
        return 0.0;
    }
    let z = leading(x);
    (-z * z).exp() * (-(x - z) * (x + z)).exp()
}

/// `exp(-x^2 / 2)`, likewise.
pub(super) fn exp_neg_half_square(x: f64) -> f64 {
    if x.abs() > 1e3 {
        return 0.0;
    }
    let z = leading(x);
    (-0.5 * z * z).exp() * (-0.5 * (x - z) * (x + z)).exp()
}

/// `(erf(x) - x) / x` for `|x| < 0.84375`.
fn erf_near(x: f64) -> f64 {
    let z = x * x;
    poly(&NEAR_P, z) / poly(&NEAR_Q, z)
}

/// `erf(1 + s) - ERF_ONE` for `0.84375 <= 1 + s < 1.25`.
fn erf_one(s: f64) -> f64 {
    poly(&ONE_P, s) / poly(&ONE_Q, s)
}

/// `ln(x * exp(x^2) * erfc(x)) + 0.5625` for `x >= 1.25`.
fn erfc_right(x: f64) -> f64 {
    let s = 1.0 / (x * x);
    if x < 1.0 / 0.35 {
        poly(&RIGHT_P, s) / poly(&RIGHT_Q, s)
    } else {
        poly(&FAR_P, s) / poly(&FAR_Q, s)
    }
}

/// The error function.
pub fn erf(x: f64) -> f64 {
    let a = x.abs();
    if a < 0.84375 {
        x + x * erf_near(x)
    } else if a < 1.25 {
        (ERF_ONE + erf_one(a - 1.0)).copysign(x)
    } else if a < 6.0 {
        (1.0 - erfc(a)).copysign(x)
    } else if x.is_nan() {
        x
    } else {
        1f64.copysign(x)
    }
}

/// `1 - erf(x)`, exact where that is small.
pub fn erfc(x: f64) -> f64 {
    if x < 0.25 {
        1.0 - erf(x)
    } else if x < 0.84375 {
        0.5 - (x - 0.5 + x * erf_near(x))
    } else if x < 1.25 {
        1.0 - ERF_ONE - erf_one(x - 1.0)
    } else if x < 28.0 {
        let z = leading(x);
        (-z * z - 0.5625).exp() * ((z - x) * (z + x) + erfc_right(x)).exp() / x
    } else if x.is_nan() {
        x
    } else {
        0.0
    }
}

/// `exp(x^2) * erfc(x)`
pub fn erfcx(x: f64) -> f64 {
    if x >= 1.25 {
        (erfc_right(x) - 0.5625).exp() / x
    } else if x >= 0.0 || x.is_nan() {
        (x * x).exp() * erfc(x)
    } else {
        2.0 / exp_neg_square(x) - erfcx(-x)
    }
}

// Fitted to values of mpmath by Remez's exchange, to relative errors below `2^-54`: `D(x) / x` as
// a function of `x^2` up to `x = 2`, `D(3 + t)` up to 4, and `2 x D(x)` as a function of
// `1 / x^2 - 65 / 1568` up to 7 and of `1 / x^2` beyond.
#[rustfmt::skip]
const DAWSN_A: ([f64; 8], [f64; 8]) = ([
    1.0, -0.1492827593355624, 0.04636927068269781, -0.003029656311961326, 0.0003429762285892917,
    -1.0881998688901394e-05, 4.3561132152927076e-07, -5.140403391098711e-09,
], [
    1.0, 0.5173839073311077, 0.12462520890336296, 0.018275250526407515, 0.0017815968775516146,
    0.00011716703829447031, 4.913788880461572e-06, 1.0476823690595331e-07,
]);
#[rustfmt::skip]
const DAWSN_B: ([f64; 11], [f64; 11]) = ([
    0.1782710306105583, 0.2521914224084886, 0.2471791377033546, 0.1584818991367855,
    0.08117687304706286, 0.031006492395845076, 0.009258068063440676, 0.00208806999254612,
    0.00030015533829109693, 2.7631652572989976e-05, -1.2117676984885495e-07,
], [
    1.0, 1.8052153789073249, 1.919896203412074, 1.411902777653862, 0.7883458305165354,
    0.34217806440943943, 0.11670119862896268, 0.030662593588289183, 0.0059618487739190205,
    0.000773046697033797, 5.222151969852746e-05,
]);
#[rustfmt::skip]
const DAWSN_C: ([f64; 10], [f64; 10]) = ([
    1.0221735923137263, -29.339097611429416, 1922.5403824483408, -54645.42648865687,
    1520496.9112980529, -29065830.608003914, 398899719.9063623, -3394358635.2129,
    11794748882.821114, -5778088502.203731,
], [
    1.0, -29.26453153921965, 1896.217981251939, -54498.28363470265, 1516212.3278013428,
    -29236297.682264615, 405234256.51535285, -3522335125.037288, 13173519272.785418,
    -10409646482.153044,
]);
#[rustfmt::skip]
const DAWSN_D: ([f64; 5], [f64; 5]) = ([
    1.0, -19.794947323892433, 110.41556600047686, -177.42078094399727, 40.36360867295202,
], [
    1.0, -20.29494732389231, 119.81303966227719, -223.98109021716309, 93.98488590656544,
]);

/// The imaginary error function, `-i * erf(i * x)`.
pub fn erfi(x: f64) -> f64 {
    if x.abs() > 30.0 {
        return f64::INFINITY.copysign(x);
    }
    let z = leading(x);
    // In halves, as the exponential overflows before the product.
    let half = (0.5 * z * z).exp();
    FRAC_2_SQRT_PI * dawsn(x) * ((x - z) * (x + z)).exp() * half * half
}

/// The integral of Dawson, `sqrt(pi) / 2 * exp(-x^2) * erfi(x)`.
pub fn dawsn(x: f64) -> f64 {
    let a = x.abs();
    if a <= 2.0 {
        let z = x * x;
        x * (poly(&DAWSN_A.0, z) / poly(&DAWSN_A.1, z))
    } else if a <= 4.0 {
        let t = a - 3.0;
        (poly(&DAWSN_B.0, t) / poly(&DAWSN_B.1, t)).copysign(x)
    } else {
        let w = 1.0 / (x * x);
        let ratio = if a <= 7.0 {
            let t = w - 65.0 / 1568.0;
            poly(&DAWSN_C.0, t) / poly(&DAWSN_C.1, t)
        } else {
            poly(&DAWSN_D.0, w) / poly(&DAWSN_D.1, w)
        };
        0.5 / x * ratio
    }
}

// The rational functions of Cephes' `ndtri` (BSD, Stephen L. Moshier): see `THIRD_PARTY.md`.
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const P0: [f64; 5] = [
    -59.963350101410789527, 98.001075418599966154, -56.676285746907029344,
    13.931260938727967950, -1.2391658386738125802,
];
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const Q0: [f64; 9] = [
    1.0, 1.9544885833814175983, 4.6762791289888153845, 86.360242139089059058,
    -225.46268785411937053, 200.26021238006066036, -82.037225616833333991,
    15.905622512621169551, -1.1833162112133000314,
];
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const P1: [f64; 9] = [
    4.0554489230596241992, 31.525109459989389387, 57.162819224642128816,
    44.080507389320083470, 14.684956192885802401, 2.1866330685079026754,
    -1.4025607917135449588e-1, -3.5042462682784820342e-2, -8.5745678515468541361e-4,
];
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const Q1: [f64; 9] = [
    1.0, 15.779988325646674973, 45.390763512887921058, 41.317203825467203044,
    15.042538569290750341, 2.5046494620830941598, -1.4218292285478778857e-1,
    -3.8080640769157827719e-2, -9.3325948089545742737e-4,
];
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const P2: [f64; 9] = [
    3.2377489177694603597, 6.9152288906898421170, 3.9388102529247444341,
    1.3330346081580754238, 2.0148538954917908154e-1, 1.2371663481782002136e-2,
    3.0158155350823541601e-4, 2.6580697468673755083e-6, 6.2397453918498329373e-9,
];
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const Q2: [f64; 9] = [
    1.0, 6.0242703936474201426, 3.6798356385616085940, 1.3770209948908133027,
    2.1623699359449663589e-1, 1.3420400608854318904e-2, 3.2801446468212773910e-4,
    2.8924786474538068094e-6, 6.7901940800998127443e-9,
];

/// `exp(-2)`, up to where the tails reach.
const TAIL: f64 = 0.135_335_283_236_612_7;

fn polynomial(x: f64, coefficients: &[f64]) -> f64 {
    coefficients.iter().fold(0.0, |s, c| s * x + c)
}

/// The `x` with `ndtr(x) = 0.5 + t`, for `|t|` up to `0.5 - exp(-2)`.
fn central(t: f64) -> f64 {
    let t2 = t * t;
    (t + t * (t2 * polynomial(t2, &P0) / polynomial(t2, &Q0))) * (2.0 * PI).sqrt()
}

/// The `x > 0` with `ndtr(-x) = p`, for `p` up to `exp(-2)`, from `log(p)`.
fn tail(log: f64) -> f64 {
    let x = (-2.0 * log).sqrt();
    if x.is_infinite() {
        return x;
    }
    let z = 1.0 / x;
    let (p, q) = if x < 8.0 { (&P1, &Q1) } else { (&P2, &Q2) };
    (x - x.ln() / x) - z * polynomial(z, p) / polynomial(z, q)
}

/// The inverse of [`erf`].
pub fn erfinv(y: f64) -> f64 {
    let a = y.abs();
    if a > 1.0 || y.is_nan() {
        return f64::NAN;
    }
    let x = if a <= 1.0 - 2.0 * TAIL {
        central(0.5 * a)
    } else {
        tail((0.5 * (1.0 - a)).ln())
    };
    (x * FRAC_1_SQRT_2).copysign(y)
}

/// The inverse of [`erfc`].
pub fn erfcinv(y: f64) -> f64 {
    if !(0.0..=2.0).contains(&y) {
        return f64::NAN;
    }
    let x = if y < 2.0 * TAIL {
        tail(y.ln() - std::f64::consts::LN_2)
    } else if y <= 2.0 - 2.0 * TAIL {
        // Negated twice over, for SciPy's sign of the zero at 1.
        -central(0.5 * (y - 1.0))
    } else {
        -tail((1.0 - 0.5 * y).ln())
    };
    x * FRAC_1_SQRT_2
}

/// The distribution function of the normal distribution.
pub fn ndtr(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.abs() < 1.0 {
        return 0.5 + 0.5 * erf(x * FRAC_1_SQRT_2);
    }
    let a = x.abs();
    let y = a * FRAC_1_SQRT_2;
    let tail = if y < 0.84375 {
        0.5 * erfc(y)
    } else if y < 1.25 {
        // `y - 1` from the exact `a - SQRT_2`, with what `SQRT_2` is rounded by.
        let s = (a - SQRT_2 + 9.667293313452913e-17) * FRAC_1_SQRT_2;
        0.5 * (1.0 - ERF_ONE - erf_one(s))
    } else if y > 1e3 {
        0.0
    } else {
        // As `erfc`, but by the square of `x`, as `y` is rounded.
        let z = leading(a);
        let small = (-0.5 * (a - z) * (a + z) + erfc_right(y)).exp();
        0.5 / y * small * (-0.5 * z * z - 0.5625).exp()
    };
    if x > 0.0 { 1.0 - tail } else { tail }
}

/// The logarithm of [`ndtr`].
pub fn log_ndtr(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > -1.0 {
        return (-ndtr(-x)).ln_1p();
    }
    -0.5 * x * x + (0.5 * erfcx(-x * FRAC_1_SQRT_2)).ln()
}

/// The inverse of [`ndtr`].
pub fn ndtri(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        f64::NAN
    } else if p > 1.0 - TAIL {
        tail((1.0 - p).ln())
    } else if p > TAIL {
        central(p - 0.5)
    } else {
        -tail(p.ln())
    }
}

/// The inverse of [`log_ndtr`].
pub fn ndtri_exp(y: f64) -> f64 {
    if y > 0.0 || y.is_nan() {
        return f64::NAN;
    }
    if y > -1e-2 {
        return -ndtri(-y.exp_m1());
    }
    if y > -5.0 {
        return ndtri(y.exp());
    }
    if y < -1e20 {
        return -SQRT_2 * (-y).sqrt();
    }
    // A step of Newton's method on log_ndtr(-x) = y.
    let x = tail(y);
    let e = erfcx(x * FRAC_1_SQRT_2);
    let f = -0.5 * x * x + (0.5 * e).ln() - y;
    -(x + f * e / FRAC_2_SQRT_PI * SQRT_2)
}
