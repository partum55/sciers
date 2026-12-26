//! The gamma function and its relatives.

use std::f64::consts::PI;

/// Euler's constant.
pub(super) const EULER: f64 = 0.577_215_664_901_532_9;
/// `ln(sqrt(2 * pi))`
pub(super) const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

/// `sin(pi * x)`, exact in where its zeros are.
pub(super) fn sin_pi(x: f64) -> f64 {
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let r = x.abs() % 2.0;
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
    sin_pi(x.abs() % 2.0 + 0.5)
}

/// The sum of `c[k] * x^k`.
pub(super) fn poly(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |s, &c| s * x + c)
}

/// The rational function in the approximation of Lanczos for `g = 6.0246...`, as fitted for
/// double precision by Godfrey, and by Maddock for Boost.
fn lanczos_sum(x: f64) -> f64 {
    const TOP: [f64; 13] = [
        23531376880.41076,
        42919803642.6491,
        35711959237.35567,
        17921034426.03721,
        6039542586.352028,
        1439720407.3117217,
        248874557.86205417,
        31426415.585400194,
        2876370.6289353724,
        186056.2653952235,
        8071.672002365816,
        210.82427775157936,
        2.5066282746310002,
    ];
    const BOTTOM: [f64; 13] = [
        0.0,
        39916800.0,
        120543840.0,
        150917976.0,
        105258076.0,
        45995730.0,
        13339535.0,
        2637558.0,
        357423.0,
        32670.0,
        1925.0,
        66.0,
        1.0,
    ];
    if x < 5.0 {
        return poly(&TOP, x) / poly(&BOTTOM, x);
    }
    let y = 1.0 / x;
    let flip = |c: &[f64; 13]| c.iter().fold(0.0, |s, &c| s * y + c);
    flip(&TOP) / flip(&BOTTOM)
}
const LANCZOS_G: f64 = 6.024_680_040_776_73;

/// The gamma function for `x >= 0.5`.
fn gamma_right(x: f64) -> f64 {
    if x > 171.7 {
        return f64::INFINITY;
    }
    if x == x.floor() && x < 23.5 {
        // Products of integers that are exact.
        return (2..x as u64).map(|k| k as f64).product();
    }
    let base = x + LANCZOS_G - 0.5;
    // What was rounded off the base counts x times.
    let lost = (base - x) - (LANCZOS_G - 0.5);
    let fix = 1.0 - lost * (x - 0.5) / base + lost;
    // In two steps, as the power alone overflows before the product does.
    let half = base.powf(0.5 * (x - 0.5));
    lanczos_sum(x) * half * (-base).exp() * half * fix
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
    if x.abs() < 0.5 {
        return 1.0 / rgamma(x);
    }
    // The reflection formula, in an order that does not overflow.
    let s = sin_pi(x);
    let g = gamma_right(1.0 - x);
    if g.is_infinite() {
        let g = gamma_right(1.0 - x - 20.0);
        let rest: f64 = (1..=20).map(|k| 1.0 / (1.0 - x - k as f64)).product();
        return PI / s / g * rest;
    }
    PI / s / g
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

/// The reciprocal of the gamma function, which has no poles.
pub fn rgamma(x: f64) -> f64 {
    if x.abs() <= 0.5 {
        return x * poly(&RGAMMA1, x);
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
    sin_pi(x) / PI * gamma_right(1.0 - x)
}

/// `(zeta(k) - 1) / k` for `k = 2, 3, ...`
const ZETA_TAYLOR: [f64; 27] = [
    0.3224670334241132,
    0.0673523010531981,
    0.020580808427784546,
    0.007385551028673986,
    0.0028905103307415234,
    0.001192753911703261,
    0.0005096695247430425,
    0.00022315475845357939,
    9.945751278180853e-05,
    4.492623673813314e-05,
    2.050721277567069e-05,
    9.439488275268397e-06,
    4.374866789907488e-06,
    2.039215753801366e-06,
    9.55141213040742e-07,
    4.492469198764566e-07,
    2.1207184805554665e-07,
    1.0043224823968099e-07,
    4.7698101693639804e-08,
    2.2711094608943164e-08,
    1.0838659214896955e-08,
    5.183475041970047e-09,
    2.4836745438024785e-09,
    1.1921401405860912e-09,
    5.731367241678862e-10,
    2.7595228851242334e-10,
    1.330476437424449e-10,
];

/// `ln(gamma(2 + z))` for `|z| <= 0.5`.
fn ln_gamma2(z: f64) -> f64 {
    z * ((1.0 - EULER) + z * poly(&ZETA_TAYLOR, -z))
}

/// `ln(gamma(1 + z))`, exact near 0.
pub(super) fn ln_gamma1p(z: f64) -> f64 {
    if z.abs() <= 0.5 {
        ln_gamma2(z) - z.ln_1p()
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
    } else if x == x.floor() {
        f64::NAN
    } else if x.floor() % 2.0 == 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// The principal logarithm of the gamma function; NaN where it is not real.
pub fn loggamma(x: f64) -> f64 {
    if x < 0.0 { f64::NAN } else { gammaln(x) }
}

/// Derivatives of the digamma function at its positive root, over their factorials.
const DIGAMMA_POSITIVE: [f64; 35] = [
    0.9676722454476212,
    -0.4427631689835921,
    0.258499760955651,
    -0.16394270544240652,
    0.10782405069126237,
    -0.07219956125645471,
    0.04880428816414311,
    -0.03316112647484736,
    0.022597648232218104,
    -0.01542476590494896,
    0.010538791616612175,
    -0.007204534386356869,
    0.004926781395729853,
    -0.003369801655439328,
    0.002305126326734928,
    -0.0015769367714301972,
    0.0010788252019162967,
    -0.0007380709389960052,
    0.000504953265834602,
    -0.0003454680251063077,
    0.00023635601564027053,
    -0.00016170622091974803,
    0.0001106337276874741,
    -7.569179582195066e-05,
    5.178575795222081e-05,
    -3.5430070947659604e-05,
    2.424006611860132e-05,
    -1.6584242271854135e-05,
    1.134638458466385e-05,
    -7.762817668462094e-06,
    5.3110609208898636e-06,
    -3.6336507898010456e-06,
    2.486022733129538e-06,
    -1.7008538854332607e-06,
    1.1636675363548843e-06,
];
/// The same at the first negative root.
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
        return positive * poly(&DIGAMMA_POSITIVE, positive);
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

/// `zeta(s) - 1` for `s > 1`.
fn zetac_right(s: f64) -> f64 {
    if s > 1100.0 {
        0.0
    } else {
        euler_maclaurin(s, 2.0)
    }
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
