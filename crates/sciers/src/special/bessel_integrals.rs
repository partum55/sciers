//! Integrals of the Bessel functions of order 0, of the Struve functions and of the Airy functions,
//! written from their power series, their asymptotic series and quadrature.
//!
//! An oscillating tail, from `x` to infinity, is an integral of a Hankel function, which is taken
//! up the line `x + i s`, where it falls like `exp(-s)`.

use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, PI};
use std::sync::LazyLock;

use faer::c64;

use super::bessel::kve;
use super::cbessel::{airy, hankel1e};
use super::elementary::fused;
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

// Sums of polynomials of Chebyshev of `2 X / x - 1` for `x >= X`, computed with mpmath from values
// at their nodes: `K_TAIL` and `K_OVER`, `X = 2`, are the integrals from `x` to infinity of `K0(t)`
// times `exp(x) x^(1/2)` and of `K0(t) / t` times `exp(x) x^(3/2)`. With `X = 4`, `H_TAIL` and
// `H_OVER` are those of `H1_0(t)` times `exp(-i x) x^(1/2)` and of `H1_0(t) / t` times
// `exp(-i x) x^(3/2)`, `STRUVE` that of `2 / (pi t) - H0(t) + Y0(t)` times `pi x^2 / 2` and
// `STRUVE_OVER` that of `(H0(t) - Y0(t)) / t` times `pi x / 2`.
#[rustfmt::skip]
const K_TAIL: [f64; 36] = [
    1.1206780274986525, -0.11715459069850548, 0.013036970236823027, -0.0019806761821353283,
    0.00036376878778932644, -7.629903071848918e-05, 1.769140752643676e-05, -4.441259963374044e-06,
    1.1899212195550535e-06, -3.3672827874851224e-07, 9.98585047187354e-08, -3.08453824760776e-08,
    9.876226440707194e-09, -3.2649783182163054e-09, 1.110833576391333e-09, -3.878982558929465e-10,
    1.387035374512601e-10, -5.068767306224177e-11, 1.8898287875308314e-11, -7.177991391723473e-12,
    2.773814268711973e-12, -1.0892937934539393e-12, 4.3427063743150566e-13, -1.756003264530275e-13,
    7.195840250256563e-14, -2.986109432365793e-14, 1.2540208296164467e-14, -5.326129484036143e-15,
    2.286561112358413e-15, -9.917325000802441e-16, 4.3435161336544283e-16, -1.9201449799969138e-16,
    8.564403231939429e-17, -3.8527275208371326e-17, 1.747417254574872e-17, -7.988057136382745e-18,
];
#[rustfmt::skip]
const K_OVER: [f64; 40] = [
    0.9637433023889286, -0.24055129227803507, 0.03915793593101076, -0.0076199063429109965,
    0.0016829222581344146, -0.00040896472465756984, 0.00010717967394643723, -2.98784344121536e-05,
    8.77199424466427e-06, -2.692087071890758e-06, 8.58656660394735e-07, -2.833337823463367e-07,
    9.636367346328719e-08, -3.367724057965297e-08, 1.2063066124933353e-08, -4.419134237727023e-09,
    1.6526107043071648e-09, -6.298869551593918e-10, 2.4434720583495843e-10, -9.635463540375879e-11,
    3.85822589711493e-11, -1.5672335172645783e-11, 6.452620060898882e-12, -2.6906539869729542e-12,
    1.135519451081839e-12, -4.846967385647904e-13, 2.091379617342051e-13, -9.117021341518934e-14,
    4.013465414062345e-14, -1.7833579936253192e-14, 7.995230824416374e-15, -3.615191935432532e-15,
    1.6481093149309017e-15, -7.572724779973728e-16, 3.5058771146648247e-16,
    -1.6349136309729865e-16, 7.677645450459752e-17, -3.629760262634652e-17, 1.7270416480055186e-17,
    -8.265027661076824e-18,
];
#[rustfmt::skip]
const H_TAIL_RE: [f64; 31] = [
    0.5932588415243123, 0.024196060736989163, -0.004678802865990577, 0.00025347017076598246,
    4.2136293415584145e-05, -1.488462909500995e-05, 2.203524502783349e-06, -3.4904700785826945e-09,
    -1.0729904249972377e-07, 3.771104729116712e-08, -7.46497273640407e-09, 3.751164186438385e-10,
    4.1308994259914196e-10, -2.19175305327317e-10, 6.761247986267633e-11, -1.2783434084354305e-11,
    -1.9994562909798121e-13, 1.460456238076428e-12, -7.828844421255079e-13, 2.7479339628430017e-13,
    -6.55615741433772e-14, 4.695511209673457e-15, 5.645049048277191e-15, -4.15393975712113e-15,
    1.8642132704729298e-15, -6.179519008189887e-16, 1.3519803041593e-16, 2.062691590045141e-18,
    -2.2236281744754164e-17, 1.5080862829718216e-17, -7.012983112709981e-18,
];
#[rustfmt::skip]
const H_TAIL_IM: [f64; 30] = [
    0.5144295083733386, -0.05053631007419015, -0.000198454153260756, 0.0005045176047912745,
    -7.40179785586653e-05, 1.9894007409133045e-06, 2.0001796941853157e-06, -6.464952533963286e-07,
    1.0674869519527612e-07, -7.301672616251586e-10, -6.523024105307711e-09, 2.702579971780684e-09,
    -6.639729891855053e-10, 7.702374289378594e-11, 2.255250722722452e-11, -1.853045367194646e-11,
    7.298215001758554e-12, -1.9368754305975065e-12, 2.5743524450206267e-13, 7.857610376784047e-14,
    -7.686910045408741e-14, 3.605093428623392e-14, -1.2044950053479408e-14, 2.6807397751560003e-15,
    -4.018617051783555e-17, -3.5589500368356533e-16, 2.409899487283336e-16, -1.083938161717752e-16,
    3.685195943213916e-17, -8.437657917289227e-18,
];
#[rustfmt::skip]
const H_OVER_RE: [f64; 34] = [
    0.6197505420447808, 0.037478076858986645, -0.016568149109778118, 0.0017375902787790942,
    0.00011152276533011757, -8.994793223012777e-05, 2.0570688890880916e-05,
    -1.8613941526800784e-06, -5.829419669045415e-07, 3.5036914910223493e-07,
    -1.0102254509449819e-07, 1.577258627564137e-08, 1.5720087125162103e-09,
    -2.2396996511608884e-09, 9.737215402592749e-10, -2.746913756259504e-10, 4.131834849713178e-11,
    8.65923583164007e-12, -9.964044323062499e-12, 4.7992778191462024e-12, -1.6091204691903705e-12,
    3.507744695927716e-13, 1.5450014058069477e-15, -5.114629968842811e-14, 3.337263731411258e-14,
    -1.458835091473659e-14, 4.748446577631417e-15, -9.652269108623146e-16, -9.376308292612328e-17,
    2.2655930473826887e-16, -1.4729217173024094e-16, 6.835004074737742e-17,
    -2.4573737431130643e-17, 6.123002278748422e-18,
];
#[rustfmt::skip]
const H_OVER_IM: [f64; 34] = [
    0.4348893048735422, -0.12891103291140024, 0.0028710338005421706, 0.0019840656756747537,
    -0.0004704823254585734, 4.2577745909839336e-05, 8.899304002965153e-06, -5.100050988952245e-06,
    1.2696612124259864e-06, -1.4310322693280282e-07, -3.5800138006819e-08, 2.7331300789601835e-08,
    -9.48753188521728e-09, 2.0299833816910978e-09, -7.980580932765196e-11, -1.7160242805901258e-10,
    1.0183383125233755e-10, -3.709725767073263e-11, 9.062194327918382e-12, -7.013876269908179e-13,
    -7.535303059337471e-13, 5.60749406872302e-13, -2.4994456568542857e-13, 8.100667915061643e-14,
    -1.646600483199396e-14, -1.2223612792774194e-15, 3.379893558358876e-15, -2.139482595337666e-15,
    9.50891616889951e-16, -3.211534220019024e-16, 7.043774396465598e-17, 4.022314708915924e-18,
    -1.5350499419499146e-17, 1.0746158764675192e-17,
];
#[rustfmt::skip]
const STRUVE: [f64; 34] = [
    -0.4650051267521026, 0.043251040347367514, 0.006291209495782613, -0.001819225601696035,
    0.00018646677552143506, 2.2054903250747478e-05, -1.487072511344098e-05, 3.6269895644755912e-06,
    -3.8090952691155226e-07, -1.0157918600835378e-07, 7.087067792059762e-08,
    -2.2834572406892597e-08, 4.317884480366486e-09, 6.01195977440173e-11, -4.629736965939351e-10,
    2.3672692173531294e-10, -7.716222969239453e-11, 1.57255466320427e-11, 2.809771280928485e-13,
    -2.144877482175722e-12, 1.2630427971665296e-12, -4.935001698555053e-13, 1.3656718492959868e-13,
    -1.7415142596414628e-14, -8.677365051673693e-15, 8.441481917976444e-15, -4.395798930121243e-15,
    1.6960056770679846e-15, -4.749726948396921e-16, 5.620874892098146e-17, 3.996646633233416e-17,
    -3.887953192220505e-17, 2.1686577119765217e-17, -9.239963510890921e-18,
];
#[rustfmt::skip]
const STRUVE_OVER: [f64; 27] = [
    0.99337121461093, -0.008576743906668951, -0.0017786866427027914, 0.00017214480513694203,
    -8.39991879150234e-07, -3.011141435152991e-06, 6.548615694282207e-07, -6.316168797882435e-08,
    -8.67922067692852e-09, 5.819474655844803e-09, -1.5613545504148162e-09, 2.3088029865354239e-10,
    1.3440112657108974e-11, -2.3030468233853532e-11, 9.320199011322589e-12, -2.413753786955979e-12,
    3.30203247291247e-13, 6.670683978883751e-14, -6.926503649757418e-14, 3.0623230505161475e-14,
    -9.396950307412694e-15, 1.8245872235646814e-15, 6.777476793430926e-17, -2.717460021718035e-16,
    1.5912578747633455e-16, -6.37005699705165e-17, 1.8829961817722415e-17,
];

/// The sum of `c[k] T_k(t)`.
fn chebyshev(c: &[f64], t: f64) -> f64 {
    let (mut b1, mut b2) = (0.0, 0.0);
    for &c in c[1..].iter().rev() {
        (b1, b2) = (2.0 * t * b1 - b2 + c, b1);
    }
    t * b1 - b2 + c[0]
}

/// The integral of `H1_0(t)` from `x >= 4` to infinity, or if `over` of `H1_0(t) / t`.
fn hankel_rest(x: f64, over: bool) -> c64 {
    let (re, im, front) = match over {
        false => (&H_TAIL_RE[..], &H_TAIL_IM[..], 1.0 / x.sqrt()),
        true => (&H_OVER_RE[..], &H_OVER_IM[..], 1.0 / (x * x.sqrt())),
    };
    let t = 2.0 * NEAR / x - 1.0;
    let (s, c) = x.sin_cos();
    let (re, im) = (chebyshev(re, t), chebyshev(im, t));
    c64::new((re * c - im * s) * front, (re * s + im * c) * front)
}

/// The integral of `H1_v(t)` from `x` to infinity, for `x` of 15 or more.
fn hankel_tail(v: f64, x: f64) -> c64 {
    let sum: c64 = LAGUERRE
        .iter()
        .map(|&(s, w)| hankel1e(v, c64::new(x, s)) * w)
        .sum();
    sum * c64::new(0.0, 1.0) * c64::new(x.cos(), x.sin())
}

/// The sum of `term(k)` for `k = 0, 1, ...` until it changes nothing, `ratio(k)` being
/// `term(k + 1) / term(k)`.
fn series(first: f64, ratio: impl Fn(f64) -> f64, mut weight: impl FnMut(f64) -> f64) -> f64 {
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

/// `1 + 1/2 + ... + 1/k` for one `k` after the other, from the first on.
fn harmonics() -> impl FnMut(f64) -> f64 {
    let (mut sum, mut last) = (0.0, 0.0);
    move |k| {
        while last < k {
            last += 1.0;
            sum += 1.0 / last;
        }
        sum
    }
}

/// Where the power series of `J0`, `Y0` and `H0` stop.
const NEAR: f64 = 4.0;

/// The integrals of `J0` and `Y0` from 0 to `x`, by their power series.
fn j0y0_series(x: f64) -> (f64, f64) {
    let q = -0.25 * x * x;
    let ratio = |k: f64| q / ((k + 1.0) * (k + 1.0));
    let j = series(x, ratio, |k| 1.0 / (2.0 * k + 1.0));
    let log = (0.5 * x).ln() + EULER;
    let mut harmonic = harmonics();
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
    } else if x.is_infinite() {
        (1.0, 0.0)
    } else {
        let t = hankel_rest(x, false);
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
    let mut harmonic = harmonics();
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
    } else if x.is_infinite() {
        (x, 0.0)
    } else {
        let t = hankel_rest(x, true);
        ((0.5 * x).ln() + EULER + t.re, t.im)
    }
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
        let mut harmonic = harmonics();
        series(x, ratio, |k| {
            (harmonic(k) + 1.0 / (2.0 * k + 1.0) - log) / (2.0 * k + 1.0)
        })
    } else {
        FRAC_PI_2 - (-x).exp() / x.sqrt() * chebyshev(&K_TAIL, 4.0 / x - 1.0)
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
        let mut harmonic = harmonics();
        let rest = series(q, ratio, |k| {
            let n = 2.0 * k + 2.0;
            (harmonic(k + 1.0) + 1.0 / n - log) / n
        });
        PI * PI / 24.0 + 0.5 * log * log - rest
    } else if x > 750.0 {
        0.0
    } else {
        (-x).exp() / (x * x.sqrt()) * chebyshev(&K_OVER, 4.0 / x - 1.0)
    };
    (i, k)
}

/// The sum of `term(k) / weight(k)`, `term(k + 1)` being `term(k) * -x^2 * above / below` for the
/// `(above, below)` of `ratio(k)`, in twice the precision: the terms reach `exp(x)`.
fn precise_series(x: f64, ratio: impl Fn(f64) -> (f64, f64), weight: impl Fn(f64) -> f64) -> f64 {
    fused(
        #[inline(always)]
        || precise_sum(x, ratio, weight),
    )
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
    if x <= NEAR {
        let ratio = |k: f64| {
            let odd = 2.0 * k + 3.0;
            (2.0 * k + 2.0, odd * odd * (2.0 * k + 4.0))
        };
        x * x / PI * precise_series(x, ratio, |_| 1.0)
    } else if x.is_infinite() || x.is_nan() {
        x
    } else {
        let rest = chebyshev(&STRUVE, 2.0 * NEAR / x - 1.0) / (x * x);
        FRAC_2_PI * ((2.0 * x).ln() + EULER - rest) - hankel_rest(x, false).im
    }
}

/// The integral of `H0(t) / t` from `x` to infinity.
pub fn it2struve0(x: f64) -> f64 {
    if x < 0.0 {
        return PI - it2struve0(-x);
    }
    if x <= NEAR {
        let ratio = |k: f64| (1.0, (2.0 * k + 3.0) * (2.0 * k + 3.0));
        FRAC_PI_2 - FRAC_2_PI * x * precise_series(x, ratio, |k| 2.0 * k + 1.0)
    } else if x.is_nan() {
        x
    } else if x.is_infinite() {
        0.0
    } else {
        let rest = chebyshev(&STRUVE_OVER, 2.0 * NEAR / x - 1.0);
        hankel_rest(x, true).im + FRAC_2_PI * rest / x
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
        let t = turn * hankel_tail(1.0 / 3.0, zeta) / root;
        (2.0 / 3.0 - t.re, t.im)
    };
    [ai, bi, minus_a, minus_b]
}
