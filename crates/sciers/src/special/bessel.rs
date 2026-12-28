//! Bessel functions of real order and argument. `Y` and `K` are computed at an order near 0 and at
//! the next, by power series, continued fractions or the asymptotic series of Hankel, for small,
//! middle and large arguments, and taken from there to their order by the recurrence. `J` and `I`
//! come from their power series, Miller's recurrence and the determinant of Wronski.

use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, PI};

use faer::c64;

use super::bessel_whole::{i0, i0e, i1, i1e, j0, j1, k0e, k1e, y0, y1};
use super::elementary::continued_fraction;
use super::gamma::{RGAMMA1, cos_pi, gamma, rgamma, sin_pi, stirling_error};

const TINY: f64 = 1e-300;
const HUGE: f64 = 1e200;

/// `x / sin(x)` and `sinh(x) / x`, which are 1 at 0.
fn over_sin(x: f64) -> f64 {
    if x.abs() < 1e-8 { 1.0 } else { x / x.sin() }
}
fn sinh_over(x: f64) -> f64 {
    if x.abs() < 1e-8 { 1.0 } else { x.sinh() / x }
}

/// The two sums of Hankel's asymptotic series, whose terms are at `s * i` in turn.
fn hankel_sums(v: f64, x: f64, s: f64) -> (f64, f64) {
    let m = 4.0 * v * v;
    let (mut p, mut q, mut term) = (1.0, 0.0, 1.0f64);
    let mut k = 1.0f64;
    loop {
        let next = term * (m - (2.0 * k - 1.0).powi(2)) / (8.0 * x * k);
        if next.abs() > term.abs() && k > v {
            break;
        }
        term = next;
        // Signs +, +, s, s, +, + ...
        let turn = if (k as u64 / 2).is_multiple_of(2) {
            1.0
        } else {
            s
        };
        if k % 2.0 == 1.0 {
            q += turn * term;
        } else {
            p += turn * term;
        }
        if term.abs() < 1e-17 {
            break;
        }
        k += 1.0;
    }
    (p, q)
}

/// Whether the asymptotic series is exact at this order.
fn far(v: f64, x: f64) -> bool {
    x > 20.0 + 0.5 * v * v
}

/// From where on the asymptotic series is exact at the orders from -0.5 to 1.5.
const FAR: f64 = 21.2;
/// Orders beyond this are too many steps away.
const STEPS: f64 = 1e7;

/// `J(v, x)` and `Y(v, x)` by the asymptotic series.
fn hankel(v: f64, x: f64) -> (f64, f64) {
    let (p, q) = hankel_sums(v, x, -1.0);
    // cos and sin of x - (v / 2 + 1 / 4) pi
    let shift = (0.5 * v + 0.25) % 2.0;
    let (s, c) = (sin_pi(shift), cos_pi(shift));
    let (sx, cx) = x.sin_cos();
    let (cos, sin) = (cx * c + sx * s, sx * c - cx * s);
    let front = (FRAC_2_PI / x).sqrt();
    (front * (p * cos - q * sin), front * (p * sin + q * cos))
}

/// The sum of `(s x^2 / 4)^k / k! / gamma(v + k + 1)` times `(x / 2)^v`: `J` for `s = -1` and `I`
/// for `s = 1`.
fn power_series(v: f64, x: f64, s: f64) -> f64 {
    let half = 0.5 * x;
    let y = s * half * half;
    let (mut sum, mut term) = (1.0, 1.0f64);
    let mut k = 1.0;
    while term.abs() > 1e-17 * sum {
        term *= y / (k * (v + k));
        sum += term;
        k += 1.0;
    }
    let front = if v < 150.0 {
        half.powf(v) * rgamma(v + 1.0)
    } else {
        // gamma(v + 1) by Stirling's formula
        let power = (half * std::f64::consts::E / v).powf(v);
        power * (-stirling_error(v)).exp() / (2.0 * PI * v).sqrt()
    };
    front * sum
}

/// `J` at the orders `m` in `[-0.5, 0.5]`, `m + 1` and `m + steps`, by Miller's recurrence down from
/// a high order, for `2 <= x <= FAR`.
fn miller(m: f64, steps: usize, x: f64) -> (f64, f64, f64) {
    // The sum of c(k) J(m + 2 k) is (x / 2)^m.
    const PAIRS: usize = 32;
    let mut c = [gamma(m + 1.0); PAIRS];
    let mut g = c[0]; // gamma(m + k) / k!
    for (k, c) in c.iter_mut().enumerate().skip(1) {
        let k = k as f64;
        if k > 1.0 {
            g *= (m + k - 1.0) / k;
        }
        *c = (m + 2.0 * k) * g;
    }
    let start = steps.max(x as usize) + 42;
    let (mut above, mut now) = (0.0f64, TINY);
    let (mut sum, mut top, mut first) = (0.0, 0.0, 0.0);
    for n in (0..=start).rev() {
        // `now` is of the order m + n.
        if n == steps {
            top = now;
        }
        if n == 1 {
            first = now;
        }
        if n % 2 == 0 && n / 2 < PAIRS {
            sum += c[n / 2] * now;
        }
        if n > 0 {
            (above, now) = (now, 2.0 * (m + n as f64) / x * now - above);
            if now.abs() > HUGE {
                for v in [&mut above, &mut now, &mut sum, &mut top, &mut first] {
                    *v /= HUGE;
                }
            }
        }
    }
    let scale = (0.5 * x).powf(m) / sum;
    (now * scale, first * scale, top * scale)
}

/// The continued fraction of `J(v + 1, x) / J(v, x)` for `s = -1` and `v >= x`, and of
/// `I(v + 1, x) / I(v, x)` for `s = 1`.
fn next_ratio(v: f64, x: f64, s: f64) -> f64 {
    let b = |k: f64| 2.0 * (v + 1.0 + k) / x;
    1.0 / continued_fraction(b(0.0), |k| (s, b(k)), f64::abs)
}

/// The numerators `(k - 1/2)^2 - m^2` of the continued fractions of [`slope_h`] and [`ratio_k`].
fn numerator(m: f64, k: f64) -> f64 {
    (k - 0.5 - m) * (k - 0.5 + m)
}

/// The real and the imaginary part of `H' / H` for `H = J + i Y` of the order `m`, which is
/// `i - 1 / (2 x) + i / x * a(1) / (b(1) + a(2) / (b(2) + ...))` with `b(k) = 2 (x + i k)`.
fn slope_h(m: f64, x: f64) -> (f64, f64) {
    let b = |k: f64| c64::new(2.0 * x, 2.0 * k);
    let terms = |k: f64| (c64::new(numerator(m, k + 1.0), 0.0), b(k + 1.0));
    let rest = continued_fraction(b(1.0), terms, |z| z.re.abs() + z.im.abs());
    let part = c64::new(0.0, numerator(m, 1.0) / x) / rest;
    (part.re - 0.5 / x, part.im + 1.0)
}

/// `K(m + 1, x) / K(m, x)`, by the same fraction at `i x`, which is real.
fn ratio_k(m: f64, x: f64) -> f64 {
    let b = |k: f64| 2.0 * (x + k);
    let rest = continued_fraction(b(1.0), |k| (-numerator(m, k + 1.0), b(k + 1.0)), f64::abs);
    1.0 + (m + 0.5 - numerator(m, 1.0) / rest) / x
}

/// What `Y` and `K` at the orders `m` in `[-0.5, 0.5]` and `m + 1` are made of, for `x <= 2`.
///
/// The functions of the orders `-m` and `m`, `J` for `s = -1` and `I` for `s = 1`, are the sums over
/// `k` of `w = (s x^2 / 4)^k / k!` times `A = (x / 2)^-m / gamma(k + 1 - m)` and
/// `B = (x / 2)^m / gamma(k + 1 + m)`. `Y` and `K` need `D = (A - B) / (2 m)`, which has a limit at
/// `m = 0` and, as `A` and `B` lose the factors `k - m` and `k + m`, follows from the one before as
/// `(k D + (A + B) / 2) / (k^2 - m^2)`. The derivatives lead to the order `m + 1`. These are the sums
/// of `w` times `D`, `B`, `A - 2 k D` and `k B`.
fn near_zero(m: f64, x: f64, s: f64) -> [f64; 4] {
    // 1 / gamma(1 + m) = even + m * odd
    let part = |odd: usize| {
        let c = RGAMMA1.iter().skip(odd).step_by(2);
        c.rev().fold(0.0, |s, &c| s * m * m + c)
    };
    let (even, odd) = (part(0), part(1));
    let half = 0.5 * x;
    let l = -half.ln();
    let e = m * l;
    let mut a = (even - m * odd) * e.exp();
    let mut b = (even + m * odd) * (-e).exp();
    let mut d = even * l * sinh_over(e) - odd * e.cosh();
    let mut sums = [d, b, a, 0.0];
    let mut w = 1.0;
    for k in 1..=14 {
        let k = f64::from(k);
        d = (k * d + 0.5 * (a + b)) / (k * k - m * m);
        a /= k - m;
        b /= k + m;
        w *= s * half * half / k;
        for (sum, t) in sums.iter_mut().zip([d, b, a - 2.0 * k * d, k * b]) {
            *sum += w * t;
        }
        if f64::abs(w) < 1e-20 {
            break;
        }
    }
    sums
}

/// `Y` at the orders `m` in `[-0.5, 0.5]` and `m + 1`, for `x <= 2`: from
/// `Y(m) = (cos(pi m) J(m) - J(-m)) / sin(pi m)`.
fn small_y(m: f64, x: f64) -> (f64, f64) {
    let [d, b, a, kb] = near_zero(m, x, -1.0);
    let front = FRAC_2_PI * over_sin(PI * m);
    let t = (FRAC_PI_2 * m).tan(); // (1 - cos(pi m)) / sin(pi m)
    (-(front * d + t * b), (2.0 * t * kb - front * a) / x)
}

/// `exp(x) K` at the orders `m` in `[-0.5, 0.5]` and `m + 1`, for `x <= 2`: from
/// `K(m) = pi / 2 (I(-m) - I(m)) / sin(pi m)`.
fn small_k(m: f64, x: f64) -> (f64, f64) {
    let [d, _, a, _] = near_zero(m, x, 1.0);
    let front = over_sin(PI * m) * x.exp();
    (front * d, front * a / x)
}

/// The same for `2 <= x <= FAR`, from the determinant of Wronski,
/// `I(m) K(m + 1) + I(m + 1) K(m) = 1 / x`, whose terms are positive.
fn middle_k(m: f64, x: f64) -> (f64, f64) {
    let ratio = ratio_k(m, x);
    let i = |v: f64| power_series(v, x, 1.0) * (-x).exp();
    let k = 1.0 / (x * (i(m) * ratio + i(m + 1.0)));
    (k, k * ratio)
}

/// `J(v, x)` and `Y(v, x)` for `v >= 0` and `x > 0`.
fn jy(v: f64, x: f64) -> (f64, f64) {
    if far(v, x) {
        return hankel(v, x);
    }
    let small = x <= FAR && 0.25 * x * x < v + 1.0;
    let steps = (v + 0.5).floor();
    if steps > STEPS {
        return match small {
            true => (power_series(v, x, -1.0), f64::NEG_INFINITY),
            false => (f64::NAN, f64::NAN),
        };
    }
    // Y at the orders m and m + 1, from where its recurrence is stable.
    let m = v - steps;
    let mut j = None;
    let (mut y, mut y1);
    if x < 2.0 {
        (y, y1) = small_y(m, x);
    } else if x <= FAR {
        let count = if small { 0 } else { steps as usize };
        let (jm, jm1, top) = miller(m, count, x);
        let (p, q) = slope_h(m, x);
        let slope = m / x * jm - jm1;
        y = (p * jm - slope) / q;
        y1 = m / x * y - (q * jm + p * y);
        j = Some(top);
    } else {
        let (a, b);
        (a, y) = hankel(m, x);
        (b, y1) = hankel(m + 1.0, x);
        if v <= x {
            // That of J is stable too.
            let (mut now, mut next) = (a, b);
            for i in 1..=steps as u64 {
                (now, next) = (next, 2.0 * (m + i as f64) / x * next - now);
            }
            j = Some(now);
        }
    }
    for i in 1..=steps as u64 {
        (y, y1) = (y1, 2.0 * (m + i as f64) / x * y1 - y);
        if y.is_infinite() {
            y1 = y;
            break;
        }
    }
    let j = match j {
        _ if small => power_series(v, x, -1.0),
        Some(j) => j,
        _ if y1.is_infinite() => 0.0,
        // The determinant of Wronski.
        None => FRAC_2_PI / x / (next_ratio(v, x, -1.0) * y - y1),
    };
    (j, y)
}

/// `value * 2^(600 * lifts)`, for numbers out of the range of floats.
#[derive(Clone, Copy)]
struct Lifted {
    value: f64,
    lifts: f64,
}

impl Lifted {
    /// The number times `exp(e)`.
    fn times_exp(self, e: f64) -> f64 {
        if self.value == 0.0 {
            return self.value;
        }
        // In halves, as the exponential can leave the range where the product does not.
        let half = (0.5 * (e + self.lifts * 600.0 * std::f64::consts::LN_2)).exp();
        self.value * half * half
    }
}

/// `exp(-x) I(v, x)` and `exp(x) K(v, x)` for `v >= 0` and `x > 0`.
fn ik(v: f64, x: f64) -> (Lifted, Lifted) {
    let plain = |value: f64| Lifted { value, lifts: 0.0 };
    let asymptotic = |v: f64| {
        let (p, q) = hankel_sums(v, x, 1.0);
        (
            (p - q) / (2.0 * PI * x).sqrt(),
            (PI / (2.0 * x)).sqrt() * (p + q),
        )
    };
    if far(v, x) {
        let (i, k) = asymptotic(v);
        return (plain(i), plain(k));
    }
    let steps = (v + 0.5).floor();
    if steps > STEPS {
        return match x <= FAR {
            true => (plain(0.0), plain(f64::INFINITY)),
            false => (plain(f64::NAN), plain(f64::NAN)),
        };
    }
    let m = v - steps;
    let (mut k, mut k1) = if x < 2.0 {
        small_k(m, x)
    } else if x <= FAR {
        middle_k(m, x)
    } else {
        (asymptotic(m).1, asymptotic(m + 1.0).1)
    };
    let mut lifts = 0.0;
    for i in 1..=steps as u64 {
        (k, k1) = (k1, 2.0 * (m + i as f64) / x * k1 + k);
        if x > FAR && k1 > 1e200 {
            let down = 2f64.powi(-600);
            (k, k1, lifts) = (k * down, k1 * down, lifts + 1.0);
        }
        if k.is_infinite() {
            break;
        }
    }
    let i = match x <= FAR {
        true => plain(power_series(v, x, 1.0) * (-x).exp()),
        // The determinant of Wronski.
        false => Lifted {
            value: 1.0 / (x * (k1 + next_ratio(v, x, 1.0) * k)),
            lifts: -lifts,
        },
    };
    (i, Lifted { value: k, lifts })
}

fn is_whole(v: f64) -> bool {
    v == v.floor()
}

/// The function of the whole order `v` from those of the orders 0 and 1, by the recurrence
/// `f(n + 1) = s f(n - 1) + 2 n / x f(n)`, where it is stable.
fn upwards(v: f64, x: f64, s: f64, zero: f64, one: f64) -> f64 {
    let (mut now, mut next) = (zero, one);
    for n in 1..=v as u64 {
        (now, next) = (next, 2.0 * n as f64 / x * next + s * now);
        if now.is_infinite() {
            break;
        }
    }
    now
}

/// Bessel's function of the first kind, of real order. NaN for `x < 0` unless `v` is an integer.
pub fn jv(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        if !is_whole(v) {
            return f64::NAN;
        }
        return if v % 2.0 == 0.0 {
            jv(v, -x)
        } else {
            -jv(v, -x)
        };
    }
    if v < 0.0 && is_whole(v) {
        return if v % 2.0 == 0.0 {
            jv(-v, x)
        } else {
            -jv(-v, x)
        };
    }
    if x == 0.0 {
        return if v == 0.0 {
            1.0
        } else if v > 0.0 {
            0.0
        } else {
            f64::INFINITY.copysign(super::gamma::gammasgn(v + 1.0))
        };
    }
    if x.is_infinite() {
        return 0.0;
    }
    if v < 0.0 {
        let (j, y) = jy(-v, x);
        let (s, c) = (sin_pi(-v), cos_pi(-v));
        return (if c == 0.0 { 0.0 } else { c * j }) - s * y;
    }
    if v == 0.0 {
        return j0(x);
    }
    if v == 1.0 {
        return j1(x);
    }
    if is_whole(v) && v <= x.min(STEPS) && !far(v, x) {
        return upwards(v, x, -1.0, j0(x), j1(x));
    }
    jy(v, x).0
}

/// Bessel's function of the second kind, of real order, for `x >= 0`.
pub fn yv(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if v < 0.0 && is_whole(v) {
        return if v % 2.0 == 0.0 {
            yv(-v, x)
        } else {
            -yv(-v, x)
        };
    }
    if x == 0.0 {
        return if v < 0.0 && is_whole(v - 0.5) {
            0.0
        } else if v < 0.0 {
            -f64::INFINITY.copysign(cos_pi(v))
        } else {
            f64::NEG_INFINITY
        };
    }
    if x.is_infinite() {
        return 0.0;
    }
    if v < 0.0 {
        let (j, y) = jy(-v, x);
        let (s, c) = (sin_pi(-v), cos_pi(-v));
        return s * j + if c == 0.0 { 0.0 } else { c * y };
    }
    if is_whole(v) && v <= STEPS && (v < 2.0 || !far(v, x)) {
        return upwards(v, x, -1.0, y0(x), y1(x));
    }
    jy(v, x).1
}

/// `exp(-|x|) * iv(v, x)`
pub fn ive(v: f64, x: f64) -> f64 {
    if v == 0.0 {
        return i0e(x);
    }
    if v.abs() == 1.0 {
        return i1e(x);
    }
    first_modified(v, x, 0.0)
}

/// `exp(e - |x|) * iv(v, x)`
fn first_modified(v: f64, x: f64, e: f64) -> f64 {
    if v.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        if !is_whole(v) {
            return f64::NAN;
        }
        let i = first_modified(v, -x, e);
        return if v % 2.0 == 0.0 { i } else { -i };
    }
    let a = v.abs();
    if x == 0.0 {
        return if v == 0.0 {
            1.0
        } else if v > 0.0 || is_whole(v) {
            0.0
        } else {
            f64::INFINITY.copysign(super::gamma::gammasgn(v + 1.0))
        };
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x > 1e17 * a.max(1.0) * a.max(1.0) {
        // The order no longer counts, DLMF 10.40.1.
        let value = i0e(x);
        return Lifted { value, lifts: 0.0 }.times_exp(e);
    }
    let (i, k) = ik(a, x);
    let i = i.times_exp(e);
    if v < 0.0 && !is_whole(v) {
        // `k` is scaled the other way.
        return i + FRAC_2_PI * sin_pi(a) * k.times_exp(e - 2.0 * x);
    }
    i
}

/// The modified Bessel function of the first kind, of real order. NaN for `x < 0` unless `v` is an
/// integer.
pub fn iv(v: f64, x: f64) -> f64 {
    if v == 0.0 {
        return i0(x);
    }
    if v.abs() == 1.0 {
        return i1(x);
    }
    if x.is_infinite() && !v.is_nan() {
        return if x > 0.0 {
            x
        } else {
            f64::INFINITY * ive(v, -1.0)
        };
    }
    first_modified(v, x, x.abs())
}

/// `exp(x) * kv(v, x)`
pub fn kve(v: f64, x: f64) -> f64 {
    second_modified(v, x, 0.0)
}

/// `exp(e + x) * kv(v, x)`
fn second_modified(v: f64, x: f64, e: f64) -> f64 {
    if v.is_nan() || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let v = v.abs();
    if is_whole(v) && v <= 20.0 && !(v > 1.0 && far(v, x)) {
        let value = upwards(v, x, 1.0, k0e(x), k1e(x));
        return Lifted { value, lifts: 0.0 }.times_exp(e);
    }
    ik(v, x).1.times_exp(e)
}

/// The modified Bessel function of the second kind, of real order, for `x >= 0`.
pub fn kv(v: f64, x: f64) -> f64 {
    second_modified(v, x, -x)
}
