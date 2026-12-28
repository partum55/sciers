//! Elliptic, exponential, sine and cosine integrals, and the function of Lambert.

use std::f64::consts::{FRAC_PI_2, PI};

use faer::c64;

use super::elementary::continued_fraction;
use super::gamma::{EULER, poly, rgamma};

// The polynomials of Cephes' `ellpk` and `ellpe` (BSD, Stephen L. Moshier), lowest power first: see
// `THIRD_PARTY.md`.
#[rustfmt::skip]
const ELLIPK_P: [f64; 11] = [
    1.3862943611198906, 0.09657359028116902, 0.0308851465246712, 0.014938044891680526,
    0.008790782739527438, 0.006189010336376876, 0.006874896874499499, 0.00985821379021226,
    0.007974040132204152, 0.002280257240058756, 0.00013798286460627325,
];
#[rustfmt::skip]
const ELLIPK_Q: [f64; 11] = [
    0.5, 0.12499999999987083, 0.07031249969639575, 0.04882803475709983, 0.037377431417382326,
    0.030120471522760404, 0.023908960271592488, 0.01548505166497624, 0.005940583037531678,
    0.0009141847238659173, 2.940789550485985e-05,
];
#[rustfmt::skip]
const ELLIPE_P: [f64; 11] = [
    1.0, 0.44314718056099084, 0.05680519456178606, 0.021831799601555724, 0.011568843681057412,
    0.007583952894135147, 0.007773954925167871, 0.010735094905607619, 0.008687868165658896,
    0.0025088849216360204, 0.0001535525773010133,
];
#[rustfmt::skip]
const ELLIPE_Q: [f64; 10] = [
    0.2499999999998883, 0.09374999971976443, 0.0585936634471101, 0.04271809265189315,
    0.03348339048882249, 0.026176974245449364, 0.016886216399331133, 0.006506094899769275,
    0.0010096279267935672, 3.2795489857648585e-05,
];

/// The complete elliptic integral of the first kind, of the parameter `m = k^2`.
pub fn ellipk(m: f64) -> f64 {
    ellipkm1(1.0 - m)
}

/// [`ellipk`] at `1 - p`, exact near its singularity.
pub fn ellipkm1(p: f64) -> f64 {
    if p <= 1.0 {
        return if p < 0.0 {
            f64::NAN
        } else if p == 0.0 {
            f64::INFINITY
        } else {
            poly(&ELLIPK_P, p) - p.ln() * poly(&ELLIPK_Q, p)
        };
    }
    if p.is_infinite() || p.is_nan() {
        return 1.0 / p;
    }
    ellipkm1(1.0 / p) / p.sqrt()
}

/// The complete elliptic integral of the second kind, of the parameter `m = k^2`.
pub fn ellipe(m: f64) -> f64 {
    let p = 1.0 - m;
    if p <= 1.0 {
        return if p < 0.0 {
            f64::NAN
        } else if p == 0.0 {
            1.0
        } else {
            poly(&ELLIPE_P, p) - p.ln() * (p * poly(&ELLIPE_Q, p))
        };
    }
    if p.is_infinite() || p.is_nan() {
        return p;
    }
    ellipe(1.0 - 1.0 / p) * p.sqrt()
}

/// The generalized exponential integral of order `n >= 0`, a fraction of which is dropped, for `x >= 0`.
pub fn expn(n: f64, x: f64) -> f64 {
    let n = n.trunc();
    if n.is_nan() || x.is_nan() || n < 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x == 0.0 {
        return if n < 2.0 {
            f64::INFINITY
        } else {
            1.0 / (n - 1.0)
        };
    }
    if n == 0.0 {
        return (-x).exp() / x;
    }
    if x > 1.0 {
        let terms = |k: f64| (-k * (n - 1.0 + k), x + n + 2.0 * k);
        return (-x).exp() / continued_fraction(x + n, terms, f64::abs);
    }
    // The power series, whose term of degree n - 1 has a logarithm.
    let mut sum = if n == 1.0 { 0.0 } else { 1.0 / (1.0 - n) };
    let mut power = 1.0;
    let mut k = 0.0;
    loop {
        k += 1.0;
        power *= -x / k;
        let q = k + 1.0 - n;
        if q != 0.0 {
            let t = power / q;
            sum += t;
            if f64::abs(t) <= 1e-17 * f64::abs(sum) {
                break;
            }
        }
        if k > 500.0 {
            break;
        }
    }
    let mut psi = -EULER - x.ln();
    if n < 1e6 {
        for i in 1..n as u64 {
            psi += 1.0 / i as f64;
        }
    }
    (-x).powf(n - 1.0) * rgamma(n) * psi - sum
}

/// The exponential integral of the first kind, for `x >= 0`.
pub fn exp1(x: f64) -> f64 {
    if x < 0.0 { f64::NAN } else { expn(1.0, x) }
}

/// The exponential integral, the principal value of the integral of `exp(t) / t` up to `x`.
pub fn expi(x: f64) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 {
        return -exp1(-x);
    }
    if x.is_nan() || x.is_infinite() {
        return x;
    }
    if x > 40.0 {
        let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
        while k < x && term > 1e-17 {
            term *= k / x;
            sum += term;
            k += 1.0;
        }
        let half = (0.5 * x).exp();
        return half / x * sum * half;
    }
    let (mut sum, mut power, mut k) = (0.0, 1.0, 1.0);
    loop {
        power *= x / k;
        let t = power / k;
        sum += t;
        if t <= 1e-17 * sum {
            break;
        }
        k += 1.0;
    }
    // Around its root the parts nearly cancel: a sum of the smaller ones first.
    sum + (EULER + x.ln())
}

// Fitted to values of mpmath by Remez's exchange, to relative errors below `2^-54`, lowest power
// first. Up to `x = 4`, as functions of `x^2`: `Si(x) / x` and `(Ci(x) - ln(x) - EULER) / x^2`.
// Beyond, as functions of `1 / x^2`: `x f(x)` and `x^2 g(x)`, the auxiliary functions with
// `Si = pi / 2 - f cos - g sin` and `Ci = f sin - g cos`.
#[rustfmt::skip]
const SI: ([f64; 6], [f64; 6]) = ([
    1.0, -0.04134703298008614, 0.0009769454905220612, -9.757594211211416e-06, 4.62591811617845e-08,
    -8.39168130457641e-11,
], [
    1.0, 0.014208522575469503, 9.964118915904203e-05, 4.4182765163828245e-07, 1.279977951793012e-09,
    2.0326900118674527e-12,
]);
#[rustfmt::skip]
const CI: ([f64; 6], [f64; 6]) = ([
    -0.25, 0.007228992588859345, -0.00011850183562893617, 8.983131486205537e-07,
    -3.3812408694514524e-09, 5.0631079475451814e-12,
], [
    1.0, 0.012750696311229295, 7.936042955768432e-05, 3.080253330606632e-07, 7.66950088336642e-10,
    1.019359504988348e-12,
]);
#[rustfmt::skip]
const SICI_F: ([f64; 11], [f64; 11]) = ([
    1.0, 948.9886066233581, 326118.1842839395, 52691042.66712515, 4355627973.498907,
    188127235570.44836, 4164729330307.8984, 44469225584912.086, 202060521526853.94,
    298688959062636.9, 63041602520571.86,
], [
    1.0, 950.9886066233574, 327996.1614971951, 53324931.26351683, 4455050320.062984,
    195958979837.48636, 4477867419712.406, 50601161040239.77, 255844854806812.97,
    474309110037999.25, 198959491433548.34,
]);
#[rustfmt::skip]
const SICI_G: ([f64; 12], [f64; 12]) = ([
    1.0, 1303.9377122045134, 633476.6648476205, 149549130.08322984, 18786562601.195976,
    1294443199493.7446, 48703490175069.086, 966351741739717.8, 9394138297464594.0,
    3.885341156613676e+16, 5.029482605107409e+16, 6323346722294892.0,
], [
    1.0, 1309.937712204513, 641216.2911208557, 153244275.30443466, 19635321504.365128,
    1396662111701.35, 55312953183621.81, 1192727590306173.0, 1.3309573556132796e+16,
    6.9976682940382776e+16, 1.4503118368283453e+17, 7.81809731604398e+16,
]);

/// The sine and the cosine integral, the latter of `|x|`.
pub fn sici(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (x, x);
    }
    let t = x.abs();
    if t == 0.0 {
        return (0.0, f64::NEG_INFINITY);
    }
    let (s, c) = if t.is_infinite() {
        (FRAC_PI_2, if x > 0.0 { 0.0 } else { f64::NAN })
    } else if t > 4.0 {
        let y = 1.0 / t;
        let w = y * y;
        let f = y * (poly(&SICI_F.0, w) / poly(&SICI_F.1, w));
        let g = w * (poly(&SICI_G.0, w) / poly(&SICI_G.1, w));
        let (sin, cos) = t.sin_cos();
        (FRAC_PI_2 - (f * cos + g * sin), f * sin - g * cos)
    } else {
        let z = t * t;
        let c = z * (poly(&CI.0, z) / poly(&CI.1, z));
        (t * (poly(&SI.0, z) / poly(&SI.1, z)), c + (EULER + t.ln()))
    };
    (s.copysign(x), c)
}

/// The branch `k` of the function of Lambert: the `w` with `w * exp(w) = z`.
pub fn lambertw(z: c64, k: i64) -> c64 {
    let nan = c64::new(f64::NAN, f64::NAN);
    if z.re.is_nan() || z.im.is_nan() {
        return nan;
    }
    let turn = c64::new(0.0, 2.0 * PI * k as f64);
    if z.re == f64::INFINITY {
        return z + turn;
    }
    if z.re == f64::NEG_INFINITY {
        return -z + turn + c64::new(0.0, PI);
    }
    if z.re == 0.0 && z.im == 0.0 {
        return if k == 0 {
            z
        } else {
            c64::new(f64::NEG_INFINITY, 0.0)
        };
    }
    // The distance to the branch point -1 / e, which is a sum of two numbers.
    let near = c64::new((z.re + 0.36787944117144233) - 1.2428753672788363e-17, z.im);
    let size = near.re.hypot(near.im);
    let lower = k == -1 && z.im == 0.0 && z.re < 0.0;
    let mut w;
    if size < 0.3 && (k == 0 || lower) {
        // The series in p = sqrt(2 (e z + 1)).
        const C: [f64; 9] = [
            -1.0,
            1.0,
            -1.0 / 3.0,
            11.0 / 72.0,
            -43.0 / 540.0,
            769.0 / 17280.0,
            -221.0 / 8505.0,
            680863.0 / 43545600.0,
            -1963.0 / 204120.0,
        ];
        let mut p = (near * (2.0 * std::f64::consts::E)).sqrt();
        if lower {
            p = -p;
        }
        w = C.iter().rev().fold(c64::new(0.0, 0.0), |s, &c| s * p + c);
        if p.re.hypot(p.im) < 0.01 {
            return w;
        }
    } else if k == 0
        && z.re > -1.0
        && z.re < 1.5
        && z.im.abs() < 1.0
        && z.re > -0.2 - 2.5 * z.im.abs()
    {
        // Not further left, where ln(z + 1) of a real z never leaves the real axis.
        w = (z + 1.0).ln();
    } else if lower && near.re > 0.0 {
        let l = (-z.re).ln();
        w = c64::new(l - (-l).ln(), 0.0);
    } else {
        w = z.ln() + turn;
        w -= w.ln();
    }
    let size = z.re.hypot(z.im);
    if (size < 1e-100 && k != 0) || size > 1e100 {
        // Newton's method on w + ln(w) = ln(z), as the exponential of w is out of range.
        let goal = z.ln() + turn;
        for _ in 0..10 {
            w -= (w + w.ln() - goal) * w / (w + 1.0);
        }
        return w;
    }
    // The method of Halley.
    for _ in 0..100 {
        let next = if w.re >= 0.0 {
            let f = w - z * (-w).exp();
            w - f / (w + 1.0 - (w + 2.0) * f / (w * 2.0 + 2.0))
        } else {
            let e = w.exp();
            let f = w * e - z;
            w - f / (e * (w + 1.0) - (w + 2.0) * f / (w * 2.0 + 2.0))
        };
        let step = next - w;
        w = next;
        if step.re.hypot(step.im) <= 1e-9 * w.re.hypot(w.im) {
            break; // the error is of the order of the cube
        }
    }
    if w.re.is_nan() { nan } else { w }
}
