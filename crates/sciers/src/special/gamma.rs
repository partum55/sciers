//! The gamma function and its relatives.

use std::f64::consts::PI;

/// Euler's constant.
pub(super) const EULER: f64 = 0.577_215_664_901_532_9;
/// `ln(sqrt(2 * pi))`
pub(super) const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

/// `sin(pi * x)`, exact in where its zeros are.
pub(super) fn sin_pi(x: f64) -> f64 {
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let a = x.abs();
    let r = if a < 1e15 {
        a - 2.0 * ((0.5 * a) as i64 as f64)
    } else {
        a % 2.0
    };
    sign * if r < 0.25 {
        (PI * r).sin()
    } else if r <= 0.75 {
        (PI * (0.5 - r)).cos()
    } else if r <= 1.25 {
        (PI * (1.0 - r)).sin()
    } else if r <= 1.75 {
        -(PI * (r - 1.5)).cos()
    } else {
        (PI * (r - 2.0)).sin()
    }
}

/// `cos(pi * x)`, exact in where its zeros are.
pub(super) fn cos_pi(x: f64) -> f64 {
    let a = x.abs();
    let r = if a < 1e15 {
        a - 2.0 * ((0.5 * a) as i64 as f64)
    } else {
        a % 2.0
    };
    sin_pi(r + 0.5)
}

/// The sum of `c[k] * x^k`.
pub(super) fn poly(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |s, &c| s * x + c)
}

/// Whether `x` is an integer.
fn is_whole(x: f64) -> bool {
    // Beyond 2^63 the conversion saturates, and all numbers are integers from 2^52 on.
    x as i64 as f64 == x || x.abs() >= 4_503_599_627_370_496.0
}

// These rational functions are fitted to values of mpmath by Remez's exchange, to relative errors
// below `2^-54`, lowest power first: `gamma(2 + z)` for `0 <= z <= 1`, and
// `x (gamma(x) exp(x) x^(1/2 - x) / sqrt(2 pi) - 1)` as a function of `1 / x` for `x >= 11`.
#[rustfmt::skip]
const GAMMA: ([f64; 7], [f64; 8]) = ([
    1.0, 0.4942144727950632, 0.20744804302429024, 0.04763670878759304, 0.010421363649240019,
    0.0011913487286492738, 0.00016011923620286664,
], [
    1.0, 0.07143013769659343, -0.23459183067401432, 0.035823729175308225, 0.011813967929341697,
    -0.004456425048665052, 0.0005396073705038634, -2.3158338548513568e-05,
]);
#[rustfmt::skip]
const STIRLING: [f64; 8] = [
    0.08333333333333323, 0.0034722222223629545, -0.002681327193345756, -0.00022946916919341066,
    0.0007839111125989315, 7.278717411298261e-05, -0.0006329074667870223, 0.00023453088002655875,
];

/// `gamma(2 + z)` for `0 <= z <= 1`.
fn gamma2(z: f64) -> f64 {
    poly(&GAMMA.0, z) / poly(&GAMMA.1, z)
}

/// The gamma function for `x >= 0.5`.
fn gamma_right(x: f64) -> f64 {
    if x > 171.7 {
        return f64::INFINITY;
    }
    if x < 23.5 && is_whole(x) {
        // Products of integers that are exact.
        return (2..x as u64).map(|k| k as f64).product();
    }
    if x < 1.0 {
        return gamma2(x) / (x * (x + 1.0));
    }
    if x < 2.0 {
        return gamma2(x - 1.0) / x;
    }
    if x < 11.0 {
        let (mut x, mut product) = (x, 1.0);
        while x >= 3.0 {
            x -= 1.0;
            product *= x;
        }
        return product * gamma2(x - 2.0);
    }
    let y = 1.0 / x;
    let front = (2.0 * PI).sqrt() * (1.0 + y * poly(&STIRLING, y)) * (-x).exp();
    if x < 143.0 {
        return front * x.powf(x - 0.5);
    }
    // In two steps, as the power alone overflows before the product does.
    let half = x.powf(0.5 * x - 0.25);
    front * half * half
}

/// The gamma function. NaN at negative integers, a signed infinity at 0.
pub fn gamma(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0 / x;
    }
    if x >= 0.5 || x.is_nan() {
        return gamma_right(x);
    }
    if x == x.floor() {
        return f64::NAN;
    }
    if x > -11.0 {
        // Up to between 1 and 2, in steps that are exact but for the last.
        let (mut x, mut product) = (x, 1.0);
        while x < 1.0 {
            product *= x;
            x += 1.0;
        }
        return gamma2(x - 1.0) / (x * product);
    }
    // The reflection formula, in an order that does not overflow and without rounding `1 - x`.
    let (s, a) = (-x * sin_pi(x), -x);
    if a > 171.0 {
        let rest: f64 = (1..=20).map(|k| 1.0 / (a - k as f64)).product();
        return PI / s / gamma_right(a - 20.0) * rest;
    }
    PI / s / gamma_right(a)
}

/// Taylor coefficients of `1 / gamma(1 + z)` at 0.
pub(super) const RGAMMA1: [f64; 27] = [
    1.0,
    0.5772156649015329,
    -0.6558780715202539,
    -0.04200263503409524,
    0.16653861138229148,
    -0.04219773455554433,
    -0.009621971527876973,
    0.0072189432466631,
    -0.0011651675918590652,
    -0.00021524167411495098,
    0.0001280502823881162,
    -2.013485478078824e-05,
    -1.2504934821426706e-06,
    1.133027231981696e-06,
    -2.056338416977607e-07,
    6.116095104481416e-09,
    5.002007644469223e-09,
    -1.18127457048702e-09,
    1.0434267116911005e-10,
    7.782263439905071e-12,
    -3.696805618642206e-12,
    5.100370287454476e-13,
    -2.0583260535665066e-14,
    -5.348122539423018e-15,
    1.2267786282382608e-15,
    -1.1812593016974588e-16,
    1.1866922547516004e-18,
];

/// The polynomial of least error for `1 / gamma(1 + z)`, `|z| <= 0.5`.
#[rustfmt::skip]
const RGAMMA: [f64; 15] = [
    1.0, 0.5772156649015332, -0.6558780715202528, -0.04200263503413831, 0.16653861138219953,
    -0.04219773455369007, -0.009621971524854207, 0.007218943211309306, -0.001165167640375476,
    -0.0002152413261104447, 0.00012805070342148384, -2.0136706769092766e-05, -1.252510020158512e-06,
    1.1381532273134731e-06, -2.006262097696113e-07,
];

/// The reciprocal of the gamma function, which has no poles.
pub fn rgamma(x: f64) -> f64 {
    if x.abs() <= 0.5 {
        return x * poly(&RGAMMA, x);
    }
    if x > 0.0 || x.is_nan() {
        return match x < 170.0 {
            true => 1.0 / gamma_right(x),
            // Until it underflows, later than gamma overflows.
            false => 1.0 / gamma_right(x - 10.0) / (1..=10).map(|k| x - k as f64).product::<f64>(),
        };
    }
    if x == x.floor() {
        return 0.0;
    }
    sin_pi(x) / PI * gamma_right(-x) * -x
}

// Without the zeros at 1 and 2: `ln(gamma(1 + z)) / (z (z - 1))` for `0 <= z <= 0.5` and
// `ln(gamma(2 + z)) / (z (z + 1))` for `|z| <= 0.5`.
#[rustfmt::skip]
const LN_GAMMA1: ([f64; 6], [f64; 6]) = ([
    0.5772156649015329, 1.2196985807479617, 0.8699462161573188, 0.23902418592888008,
    0.020457991673819897, 0.00014223839788378794,
], [
    1.0, 2.537959446267704, 2.316205292130637, 0.914281116959093, 0.14668220209912364,
    0.006805028969120471,
]);
#[rustfmt::skip]
const LN_GAMMA2: ([f64; 7], [f64; 7]) = ([
    0.42278433509846713, 0.5848570752373842, 0.2998183174110442, 0.06957079377235913,
    0.007063468182509003, 0.0002414024116114659, 6.589487430337482e-07,
], [
    1.0, 1.6206238501058936, 1.0157186366935742, 0.30849126092480744, 0.04635647071145972,
    0.0030947514073510133, 6.454173860521946e-05,
]);

/// `ln(gamma(2 + z))` for `|z| <= 0.5`.
fn ln_gamma2(z: f64) -> f64 {
    z * (z + 1.0) * (poly(&LN_GAMMA2.0, z) / poly(&LN_GAMMA2.1, z))
}

/// `ln(gamma(1 + z))`, exact near 0.
pub(super) fn ln_gamma1p(z: f64) -> f64 {
    if (-0.5..0.0).contains(&z) {
        ln_gamma2(z) - z.ln_1p()
    } else if (0.0..=0.5).contains(&z) {
        z * (z - 1.0) * (poly(&LN_GAMMA1.0, z) / poly(&LN_GAMMA1.1, z))
    } else {
        gammaln(1.0 + z)
    }
}

/// What Stirling's formula leaves out: `ln(gamma(x)) - ((x - 0.5) ln x - x + ln(sqrt(2 pi)))`,
/// for `x > 0`.
pub(super) fn stirling_error(x: f64) -> f64 {
    const C: [f64; 8] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360360.0,
        1.0 / 156.0,
        -3617.0 / 122400.0,
    ];
    if x < 1.0 {
        return gammaln(x) - ((x - 0.5) * x.ln() - x + LN_SQRT_2PI);
    }
    let mut sum = 0.0;
    let mut x = x;
    while x < 10.0 {
        sum += (x + 0.5) * (1.0 / x).ln_1p() - 1.0;
        x += 1.0;
    }
    let y = 1.0 / x;
    sum + y * poly(&C, y * y)
}

/// The logarithm of the magnitude of the gamma function.
pub fn gammaln(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::INFINITY;
        }
        if x > -0.5 {
            return ln_gamma1p(x) - (-x).ln();
        }
        return (PI / sin_pi(x).abs()).ln() - gammaln(1.0 - x);
    }
    if x < 0.5 {
        return ln_gamma1p(x) - x.ln();
    }
    if x < 1.5 {
        return ln_gamma1p(x - 1.0);
    }
    if x < 2.5 {
        return ln_gamma2(x - 2.0);
    }
    if x < 10.0 {
        let mut x = x;
        let mut product = 1.0;
        while x >= 2.5 {
            x -= 1.0;
            product *= x;
        }
        return f64::ln(product) + ln_gamma2(x - 2.0);
    }
    (x - 0.5) * (x.ln() - 1.0) + (LN_SQRT_2PI - 0.5 + stirling_error(x))
}

/// The sign of the gamma function: 0 is positive, and it has none (NaN) at negative integers.
pub fn gammasgn(x: f64) -> f64 {
    if x.is_nan() {
        x
    } else if x > 0.0 {
        1.0
    } else if x == 0.0 {
        1f64.copysign(x)
    } else if x < -1e16 || x as i64 as f64 == x {
        f64::NAN
    } else if x as i64 % 2 != 0 {
        1.0
    } else {
        -1.0
    }
}

/// The principal logarithm of the gamma function; NaN where it is not real.
pub fn loggamma(x: f64) -> f64 {
    if x < 0.0 { f64::NAN } else { gammaln(x) }
}

/// `digamma(r + z) / z` for its positive root `r` and `|z| <= 0.4`.
#[rustfmt::skip]
const DIGAMMA_POSITIVE: ([f64; 6], [f64; 6]) = ([
    0.9676722454476212, 1.0663518376172347, 0.39115446241870744, 0.055191902599933465,
    0.002443967794675048, 7.674560139988054e-06,
], [
    1.0, 1.5595311467290742, 0.8506575010185009, 0.19907152570184364, 0.019159846231965684,
    0.0005525579034533512,
]);
/// Derivatives of the digamma function at its first negative root, over their factorials.
const DIGAMMA_NEGATIVE: [f64; 20] = [
    8.939798558792134,
    -0.8093454625306507,
    32.258572064915505,
    -2.761011648790828,
    128.27342343090902,
    -14.70672173553036,
    513.2704629562862,
    -75.37700066344631,
    2055.5357119463315,
    -368.5783503832191,
    8234.667099203069,
    -1743.364608867363,
    32997.785655255044,
    -8051.818155363498,
    132262.95480834588,
    -36529.94596948565,
    530280.3912420176,
    -163451.79342700253,
    2126602.3725968753,
    -723318.8861804305,
];

/// The digamma function, the derivative of `ln(gamma(x))`.
pub fn digamma(x: f64) -> f64 {
    // Roots, each as a sum of two numbers.
    let positive = (x - 1.4616321449683622) - 9.549995429965697e-17;
    if positive.abs() < 0.4 {
        let (p, q) = &DIGAMMA_POSITIVE;
        return positive * (poly(p, positive) / poly(q, positive));
    }
    let negative = (x + 0.5040830082644554) + 8.15428206243813e-18;
    if negative.abs() < 0.08 {
        return negative * poly(&DIGAMMA_NEGATIVE, negative);
    }
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return -1.0 / x;
    }
    if x < 0.0 {
        if x == x.floor() {
            return f64::NAN;
        }
        let r = x - x.round(); // exact
        return digamma(1.0 - x) - PI * cos_pi(r) / sin_pi(r);
    }
    let mut sum = 0.0;
    let mut x = x;
    while x < 10.0 {
        sum -= 1.0 / x;
        x += 1.0;
    }
    const C: [f64; 7] = [
        1.0 / 12.0,
        -1.0 / 120.0,
        1.0 / 252.0,
        -1.0 / 240.0,
        1.0 / 132.0,
        -691.0 / 32760.0,
        1.0 / 12.0,
    ];
    let y = 1.0 / (x * x);
    sum + (x.ln() - 0.5 / x - y * poly(&C, y))
}

/// The derivative of order `n` of the digamma function, for integers `n >= 0`.
pub fn polygamma(n: f64, x: f64) -> f64 {
    if n == 0.0 {
        return digamma(x);
    }
    if n < 0.0 || n != n.floor() {
        return f64::NAN;
    }
    let sign = if n % 2.0 == 0.0 { -1.0 } else { 1.0 };
    let (f, z) = (gamma(n + 1.0), zeta(n + 1.0, x));
    if f.is_infinite() || z == 0.0 {
        // The factors leave the range before the product does.
        return sign
            * (gammaln(n + 1.0) - (n + 1.0) * x.ln() + (zeta_scaled(n + 1.0, x)).ln()).exp();
    }
    sign * f * z
}

/// `q^s * zeta(s, q)` for large `s`.
fn zeta_scaled(s: f64, q: f64) -> f64 {
    (0..60).map(|k| (1.0 + f64::from(k) / q).powf(-s)).sum()
}

/// The zeta function of Hurwitz, the sum of `(k + q)^-s` over `k = 0, 1, ...`, for `s > 1`.
pub fn zeta(s: f64, q: f64) -> f64 {
    if s == 1.0 {
        return f64::INFINITY;
    }
    if s < 1.0 || s.is_nan() || q.is_nan() {
        return f64::NAN;
    }
    if q <= 0.0 {
        if q == q.floor() {
            return f64::INFINITY;
        }
        if s != s.floor() {
            return f64::NAN; // powers of negative numbers
        }
        // The terms of negative numbers go from |q| down to its fraction.
        let sign = if s % 2.0 == 0.0 { 1.0 } else { -1.0 };
        let r = -q - (-q).floor();
        let negative = zeta(s, r) - zeta(s, 1.0 - q);
        return zeta(s, 1.0 - r) + sign * negative;
    }
    if q > 1e8 {
        return (1.0 / (s - 1.0) + 1.0 / (2.0 * q)) * q.powf(1.0 - s);
    }
    euler_maclaurin(s, q)
}

/// The sum of `(k + q)^-s`, continued to all `s != 1`.
fn euler_maclaurin(s: f64, q: f64) -> f64 {
    // (2 k)! / B(2 k)
    const C: [f64; 12] = [
        12.0,
        -720.0,
        30240.0,
        -1209600.0,
        47900160.0,
        -1.892_437_580_318_379_2e9,
        7.47242496e10,
        -2.950_130_727_918_164e12,
        1.164_678_281_435_006_7e14,
        -4597978722407472.6,
        1.815_210_540_194_354_7e17,
        -7.166_165_256_175_667e18,
    ];
    let mut sum = 0.0;
    let mut a = q;
    let mut term;
    // Until the tail is smooth.
    loop {
        term = a.powf(-s);
        if a >= 10.0 + s.max(0.0) {
            break;
        }
        let before = sum;
        sum += term;
        a += 1.0;
        if sum == before && s > 1.0 {
            return sum;
        }
    }
    let mut tail = term * a / (s - 1.0) + 0.5 * term;
    let mut factor = s * term / a;
    let mut k = 1.0;
    for c in C {
        let t = factor / c;
        tail += t;
        if t.abs() < 1e-17 * tail.abs() {
            break;
        }
        factor *= (s + k) * (s + k + 1.0) / (a * a);
        k += 2.0;
    }
    sum + tail
}

/// The zeta function of Riemann, for every real `s`.
pub fn riemann_zeta(s: f64) -> f64 {
    if s.is_nan() || s == 1.0 {
        return if s == 1.0 { f64::INFINITY } else { s };
    }
    if s == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if s > 1.0 {
        return 1.0 + zetac_right(s);
    }
    if s >= -0.5 {
        return euler_maclaurin(s, 1.0);
    }
    if s % 2.0 == 0.0 {
        return 0.0;
    }
    // The functional equation.
    let t = 1.0 - s;
    let sine = sin_pi(s / 2.0);
    if t < 170.0 {
        return 2.0 * (2.0 * PI).powf(-t) * sine * gamma(t) * riemann_zeta(t);
    }
    // gamma(t) as sqrt(2 pi / t) (t / e)^t, with the power in halves.
    let half = (t / (2.0 * PI * std::f64::consts::E)).powf(0.5 * t);
    2.0 * sine * (2.0 * PI / t).sqrt() * stirling_error(t).exp() * half * half
}

// `(zeta(s) - 1) 2^s`, times `s - 1` in the first, up to 6, 20 and 60.
#[rustfmt::skip]
const ZETA_1: ([f64; 8], [f64; 8]) = ([
    1.5000000000000109, 0.6500696607350381, 0.11979452901880469, 0.01201844861559462,
    0.0007265233843898968, 3.0174038478482458e-05, 1.00101457449091e-06, 2.0255609156246378e-08,
], [
    1.0, 0.12760690446034798, 0.012965398186960658, 0.0007121130314825144, 3.486017996470329e-05,
    8.795964067630899e-07, 2.3100486398246663e-08, -2.4398816293522888e-11,
]);
#[rustfmt::skip]
const ZETA_6: ([f64; 9], [f64; 9]) = ([
    -1.5000028086241175, -0.6389631573895924, -0.11334890646222341, -0.010739962815897619,
    -0.0006244922608796394, -2.861319709539709e-05, -1.1831331443120837e-06,
    -2.0573165840227955e-08, -7.45815275495499e-10,
], [
    1.0, -0.8797953620335478, -0.10927470408492274, -0.010240834228937162, -0.0006605582991979578,
    -2.7459739899653775e-05, -1.2039170529130006e-06, -2.036636949573504e-08,
    -7.467102044968754e-10,
]);
#[rustfmt::skip]
const ZETA_20: ([f64; 10], [f64; 10]) = ([
    0.8202330111533984, -0.4806319276740054, 0.08676021148304698, -0.012632487600181498,
    0.0009808569648494928, -6.187323134829185e-05, 2.3880677318120712e-06, -7.274823383890501e-08,
    1.223705715394501e-09, -1.4792895828304663e-11,
], [
    1.0, -0.5035380188728512, 0.08807998643016875, -0.012677589356144037, 0.000981863782241351,
    -6.188844640331545e-05, 2.3882232776749602e-06, -7.274927041117729e-08, 1.2237097984210283e-09,
    -1.4792903065786298e-11,
]);

/// `zeta(s) - 1` for `s > 1`.
fn zetac_right(s: f64) -> f64 {
    let scaled = if s < 6.0 {
        poly(&ZETA_1.0, s) / poly(&ZETA_1.1, s) / (s - 1.0)
    } else if s < 20.0 {
        poly(&ZETA_6.0, s) / poly(&ZETA_6.1, s)
    } else if s < 60.0 {
        poly(&ZETA_20.0, s) / poly(&ZETA_20.1, s)
    } else {
        1.0 + 1.5f64.powf(-s)
    };
    scaled * (-s).exp2()
}

/// The zeta function of Riemann minus 1, exact where that is small.
pub fn zetac(s: f64) -> f64 {
    if s > 1.0 {
        zetac_right(s)
    } else {
        riemann_zeta(s) - 1.0
    }
}

/// `ln(gamma(b)) - ln(gamma(a + b))` for `b >= 10` and `a > 0`.
pub(super) fn ln_gamma_ratio(a: f64, b: f64) -> f64 {
    let n = a + b;
    a - a * n.ln() - (b - 0.5) * (a / b).ln_1p() + (stirling_error(b) - stirling_error(n))
}

/// The logarithm of the magnitude of the beta function.
pub fn betaln(a: f64, b: f64) -> f64 {
    let (a, b) = if a < b { (a, b) } else { (b, a) };
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a <= 0.0 {
        if is_pole(a) {
            return beta_at_pole(a, b).abs().ln();
        }
        if b <= 0.0 && is_pole(b) {
            return beta_at_pole(b, a).abs().ln();
        }
        if b >= 10.0 && a + b >= 10.0 {
            // gamma(b) / gamma(b - |a|)
            return gammaln(a) - ln_gamma_ratio(-a, a + b);
        }
        return gammaln(a) - gammaln(a + b) + gammaln(b);
    }
    if b.is_infinite() {
        return f64::NEG_INFINITY;
    }
    if a >= 10.0 {
        let n = a + b;
        let corrections = stirling_error(a) + stirling_error(b) - stirling_error(n);
        return LN_SQRT_2PI - 0.5 * b.ln() + corrections
            - (a - 0.5) * (b / a).ln_1p()
            - b * (a / b).ln_1p();
    }
    if b >= 10.0 {
        return gammaln(a) + ln_gamma_ratio(a, b);
    }
    beta(a, b).ln()
}

fn is_pole(x: f64) -> bool {
    x <= 0.0 && x == x.floor()
}

/// The beta function at a pole `a` of the gamma function, which `b` may cancel.
fn beta_at_pole(a: f64, b: f64) -> f64 {
    if b == b.floor() && 1.0 - a - b > 0.0 {
        let sign = if b % 2.0 == 0.0 { 1.0 } else { -1.0 };
        sign * beta(1.0 - a - b, b)
    } else {
        f64::INFINITY
    }
}

/// The beta function, `gamma(a) * gamma(b) / gamma(a + b)`.
pub fn beta(a: f64, b: f64) -> f64 {
    let (a, b) = if a < b { (a, b) } else { (b, a) };
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if is_pole(a) {
        return beta_at_pole(a, b);
    }
    if is_pole(b) {
        return beta_at_pole(b, a);
    }
    let n = a + b;
    if is_pole(n) {
        return 0.0; // 1 / gamma(a + b) is zero and neither gamma(a) nor gamma(b) has a pole
    }
    if b >= 10.0 && 0.0 < a && a < 1.0 {
        return ln_gamma_ratio(a, b).exp() / rgamma(a);
    }
    if n < 170.0 && b < 170.0 && a > -170.0 && n > -170.0 {
        if a.abs() < 1e-3 && b > 0.5 {
            // gamma(b) / gamma(a + b) is close to 1.
            return (gammaln(b) - gammaln(n)).exp() / rgamma(a);
        }
        let mut f = [gamma(a), gamma(b), rgamma(n)];
        f.sort_by(|x, y| x.abs().total_cmp(&y.abs()));
        // The product of the largest and the smallest is the least likely to leave the range.
        return f[0] * f[2] * f[1];
    }
    if a >= 10.0 {
        let corrections = stirling_error(a) + stirling_error(b) - stirling_error(n);
        let front = (2.0 * PI * (n / a / b)).sqrt() * corrections.exp();
        return front * (a / n).powf(a) * (-b * (a / b).ln_1p()).exp();
    }
    if a > 0.0 {
        return betaln(a, b).exp();
    }
    gammasgn(a) * gammasgn(b) * gammasgn(n) * betaln(a, b).exp()
}

/// The number of ways to choose `k` of `n` things, continued to real numbers.
pub fn binom(n: f64, k: f64) -> f64 {
    if n.is_nan() || k.is_nan() {
        return f64::NAN;
    }
    if n < 0.0 && n == n.floor() {
        return f64::NAN;
    }
    let whole = k.floor();
    if k == whole && (n.abs() > 1e-8 || n == 0.0) {
        let mut j = whole;
        let nx = n.floor();
        if nx == n && j > nx / 2.0 && nx > 0.0 {
            j = nx - j; // the same by symmetry
        }
        if (0.0..20.0).contains(&j) {
            let (mut num, mut den) = (1.0f64, 1.0);
            for i in 1..=j as i32 {
                num *= f64::from(i) + n - j;
                den *= f64::from(i);
                if num.abs() > 1e50 {
                    num /= den;
                    den = 1.0;
                }
            }
            return num / den;
        }
    }
    if n >= 1e10 * k && k > 0.0 {
        return (-betaln(1.0 + n - k, 1.0 + k) - (n + 1.0).ln()).exp();
    }
    if k > 1e8 * n.abs() {
        let mut num = gamma(1.0 + n) / k.abs() + gamma(1.0 + n) * n / (2.0 * k * k);
        num /= PI * k.abs().powf(n);
        return if k > 0.0 {
            let dk = k - whole;
            let sign = if whole % 2.0 == 0.0 { 1.0 } else { -1.0 };
            num * sin_pi(dk - n) * sign
        } else if k == whole {
            0.0
        } else {
            num * sin_pi(k)
        };
    }
    1.0 / (n + 1.0) / beta(1.0 + n - k, 1.0 + k)
}

/// The rising factorial `gamma(z + m) / gamma(z)`.
pub fn poch(z: f64, m: f64) -> f64 {
    if z.is_nan() || m.is_nan() {
        return f64::NAN;
    }
    if m == m.floor() && m.abs() < 60.0 {
        let k = m.abs() as i32;
        let product: f64 = if m >= 0.0 {
            (0..k).map(|i| z + f64::from(i)).product()
        } else {
            1.0 / (1..=k).map(|i| z - f64::from(i)).product::<f64>()
        };
        return product;
    }
    if is_pole(z + m) {
        return if is_pole(z) { f64::NAN } else { f64::INFINITY };
    }
    if is_pole(z) {
        return 0.0;
    }
    if z > 0.0 && z < 170.0 && z + m > 0.0 && z + m < 170.0 {
        return gamma(z + m) * rgamma(z);
    }
    if z >= 10.0 && m > 0.0 {
        return (-ln_gamma_ratio(m, z)).exp();
    }
    gammasgn(z) * gammasgn(z + m) * (gammaln(z + m) - gammaln(z)).exp()
}
