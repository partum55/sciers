//! The incomplete gamma and beta functions, their inverses, and the distributions made of them.

use std::f64::consts::PI;

use super::elementary::continued_fraction;
use super::erf::{erfcx, ndtr, ndtri};
use super::gamma::{
    EULER, beta, digamma, gammaln, ln_gamma_ratio, ln_gamma1p, poly, rgamma, stirling_error,
};

/// `x - ln(1 + x)`, exact near 0.
fn x_minus_ln1p(x: f64) -> f64 {
    if !(-0.6..=1.5).contains(&x) {
        return x - x.ln_1p();
    }
    // ln(1 + x) = 2 atanh(r)
    let r = x / (2.0 + x);
    let s = r * r;
    let (mut sum, mut power, mut k) = (0.0, 1.0, 3.0);
    loop {
        let t = power / k;
        sum += t;
        if t < 1e-17 {
            break;
        }
        power *= s;
        k += 2.0;
    }
    r * (x - 2.0 * s * sum)
}

/// `((1 + mu) * exp(-mu))^a`
fn deviance(a: f64, mu: f64, ratio: f64) -> f64 {
    if (-0.5..=1.0).contains(&mu) {
        (-a * x_minus_ln1p(mu)).exp()
    } else if mu > 50.0 {
        (a * (ratio.ln() - mu)).exp()
    } else {
        // `ratio` is 1 + mu.
        (ratio * (-mu).exp()).powf(a)
    }
}

/// `x^a * exp(-x) / gamma(a)`
pub(crate) fn gamma_prefix(a: f64, x: f64) -> f64 {
    if a < 150.0 && x < 700.0 && a * x.ln() < 700.0 && a * x.ln() > -700.0 {
        return x.powf(a) * (-x).exp() * rgamma(a);
    }
    if a < 1.0 {
        return (a * x.ln() - x).exp() * rgamma(a);
    }
    // Loader's saddle point formula.
    (a / (2.0 * PI)).sqrt() * (-stirling_error(a)).exp() * deviance(a, (x - a) / a, x / a)
}

/// The lower and the upper regularized incomplete gamma functions, for `a > 0` and `x > 0`.
fn gamma_pair(a: f64, x: f64) -> (f64, f64) {
    if a > 1000.0 {
        let mu = (x - a) / a;
        if mu.abs() < 0.5 {
            return gamma_uniform(a, mu);
        }
    }
    let upper = |q: f64| (1.0 - q, q);
    let lower = |p: f64| (p, 1.0 - p);
    if x > 1.1 {
        return if x < a {
            lower(gamma_series(a, x))
        } else {
            upper(gamma_fraction(a, x))
        };
    }
    // Where the upper function is small though x is, as a is.
    let small = if x <= 0.5 {
        -0.4 / x.ln() >= a
    } else {
        x * 1.1 >= a
    };
    if small {
        let q = gamma_upper_series(a, x);
        (gamma_series(a, x), q)
    } else {
        lower(gamma_series(a, x))
    }
}

fn gamma_series(a: f64, x: f64) -> f64 {
    let (mut sum, mut term, mut r) = (1.0, 1.0, a);
    for _ in 0..100_000 {
        r += 1.0;
        term *= x / r;
        sum += term;
        if term <= 1e-17 * sum {
            break;
        }
    }
    gamma_prefix(a, x) / a * sum
}

fn gamma_fraction(a: f64, x: f64) -> f64 {
    let front = gamma_prefix(a, x);
    if front == 0.0 {
        return 0.0;
    }
    let b = x + 1.0 - a;
    front / continued_fraction(b, |k| (k * (a - k), b + 2.0 * k), f64::abs)
}

/// The upper function from the series of the lower one, for small `a` and `x`.
fn gamma_upper_series(a: f64, x: f64) -> f64 {
    let (mut factor, mut sum) = (1.0, 0.0);
    for n in 1..2000 {
        let n = f64::from(n);
        factor *= -x / n;
        let term = factor / (a + n);
        sum += term;
        if f64::abs(term) <= 1e-17 * f64::abs(sum) {
            break;
        }
    }
    let ln = a * x.ln();
    -(ln - ln_gamma1p(a)).exp_m1() - ln.exp() * rgamma(a) * sum
}

/// Temme's expansion, uniform in `mu = (x - a) / a`, for large `a`.
fn gamma_uniform(a: f64, mu: f64) -> (f64, f64) {
    const C: [[f64; 20]; 4] = [
        [
            -0.3333333333333333,
            0.08333333333333333,
            -0.014814814814814815,
            0.0011574074074074073,
            0.0003527336860670194,
            -0.0001787551440329218,
            3.919263178522438e-05,
            -2.185448510679992e-06,
            -1.85406221071516e-06,
            8.296711340953087e-07,
            -1.7665952736826078e-07,
            6.707853543401498e-09,
            1.0261809784240309e-08,
            -4.382036018453353e-09,
            9.14769958223679e-10,
            -2.5514193994946248e-11,
            -5.830772132550426e-11,
            2.4361948020667415e-11,
            -5.0276692801141755e-12,
            1.1004392031956135e-13,
        ],
        [
            -0.001851851851851852,
            -0.003472222222222222,
            0.0026455026455026454,
            -0.0009902263374485596,
            0.00020576131687242798,
            -4.018775720164609e-07,
            -1.8098550334489977e-05,
            7.64916091608111e-06,
            -1.6120900894563446e-06,
            4.647127802807434e-09,
            1.378633446915721e-07,
            -5.752545603517705e-08,
            1.1951628599778148e-08,
            -1.7543241719747647e-11,
            -1.0091543710600413e-09,
            4.162792991842583e-10,
            -8.56390702649298e-11,
            6.067215101604758e-14,
            7.1624989648114856e-12,
            -2.933186643771437e-12,
        ],
        [
            0.004133597883597883,
            -0.0026813271604938273,
            0.0007716049382716049,
            2.0093878600823047e-06,
            -0.0001073665322636516,
            5.2923448829120125e-05,
            -1.2760635188618728e-05,
            3.423578734096138e-08,
            1.3721957309062934e-06,
            -6.298992138380055e-07,
            1.4280614206064242e-07,
            -2.0477098421990866e-10,
            -1.409252991086752e-08,
            6.228974084922022e-09,
            -1.3670488396617114e-09,
            9.428356159014678e-13,
            1.2872252400089318e-10,
            -5.5645956134363323e-11,
            1.197593554636698e-11,
            -4.1689782251838634e-15,
        ],
        [
            0.0006494341563786008,
            0.00022947209362139917,
            -0.0004691894943952557,
            0.00026772063206283885,
            -7.561801671883977e-05,
            -2.396505113867297e-07,
            1.1082654115347302e-05,
            -5.6749528269915965e-06,
            1.4230900732435883e-06,
            -2.7861080291528143e-11,
            -1.6958404091930278e-07,
            8.099464905388083e-08,
            -1.9111168485973655e-08,
            2.3928620439808118e-12,
            2.0620131815488797e-09,
            -9.460496661855133e-10,
            2.1541049775774907e-10,
            -1.388823336813903e-14,
            -2.1894761681963938e-11,
            9.790998951171684e-12,
        ],
    ];
    let half = x_minus_ln1p(mu); // eta^2 / 2
    let eta = (2.0 * half).sqrt().copysign(mu);
    let sum = C.iter().rev().fold(0.0, |s, c| s / a + poly(c, eta));
    let front = (-a * half).exp();
    let rest = sum / (2.0 * PI * a).sqrt();
    let root = (a * half).sqrt();
    let near = 0.5 * erfcx(root);
    if mu >= 0.0 {
        let q = front * (near + rest);
        (1.0 - q, q)
    } else {
        let p = front * (near - rest);
        (p, 1.0 - p)
    }
}

/// Both incomplete gamma functions, for all arguments.
pub(super) fn gamma_both(a: f64, x: f64) -> (f64, f64) {
    if a.is_nan() || x.is_nan() || a < 0.0 || x < 0.0 {
        return (f64::NAN, f64::NAN);
    }
    if a == 0.0 {
        return if x > 0.0 {
            (1.0, 0.0)
        } else {
            (f64::NAN, f64::NAN)
        };
    }
    if x == 0.0 {
        return (0.0, 1.0);
    }
    if a.is_infinite() {
        return if x.is_infinite() {
            (f64::NAN, f64::NAN)
        } else {
            (0.0, 1.0)
        };
    }
    if x.is_infinite() {
        return (1.0, 0.0);
    }
    gamma_pair(a, x)
}

/// The regularized lower incomplete gamma function.
pub fn gammainc(a: f64, x: f64) -> f64 {
    gamma_both(a, x).0
}

/// The regularized upper incomplete gamma function.
pub fn gammaincc(a: f64, x: f64) -> f64 {
    gamma_both(a, x).1
}

/// Narrows an interval that holds a root, given a step from a point in it.
struct Interval {
    low: f64,
    high: f64,
}

impl Interval {
    /// The next point: the step if it stays inside, else a middle.
    fn next(&mut self, x: f64, below: bool, step: f64) -> f64 {
        if step.abs() <= 4e-16 * x {
            return x + step;
        }
        if below {
            self.low = self.low.max(x);
        } else {
            self.high = self.high.min(x);
        }
        let to = x + step;
        if to > self.low && to < self.high {
            return to;
        }
        if self.high.is_infinite() {
            return 2.0 * x + 1.0;
        }
        if self.low == 0.0 {
            return if self.high > 1e-3 {
                0.5 * self.high
            } else {
                self.high * 1e-3
            };
        }
        // In the middle on the scale of the numbers.
        match self.high / self.low > 4.0 {
            true => (self.low * self.high).sqrt(),
            false => 0.5 * (self.low + self.high),
        }
    }
}

/// A step of Newton's method this short, next to `x`, is the last that counts for the inverses of the
/// distributions of parameters up to `a`: what it leaves is of the order of its square.
fn last_step(a: f64) -> f64 {
    if a < 1e6 { 1e-10 } else { 0.0 }
}

/// The `x` at which the lower function is `p` and the upper one `q = 1 - p`.
fn gamma_inverse(a: f64, p: f64, q: f64) -> f64 {
    if a.is_infinite() {
        return f64::NAN; // no step would get nearer
    }
    // The first guess: the leading term near 0, Wilson and Hilferty's cube elsewhere.
    let first = ((p.ln() + ln_gamma1p(a)) / a).exp();
    let mut x = first;
    if !(a < 1.0 && first < 0.5) && first > 0.1 * a {
        let z = if p < q { ndtri(p) } else { -ndtri(q) };
        let c = 1.0 / (9.0 * a);
        let guess = a * (1.0 - c + z * c.sqrt()).powi(3);
        x = if guess > 0.0 { guess } else { first };
        if q < 1e-3 && a < 1.0 {
            x = (-(q.ln() + gammaln(a))).max(0.1); // the tail is exponential
        }
    }
    if x == 0.0 {
        return 0.0;
    }
    let mut range = Interval {
        low: 0.0,
        high: f64::INFINITY,
    };
    for _ in 0..200 {
        let (lower, upper) = gamma_pair(a, x);
        let slope = gamma_prefix(a, x) / x;
        let step = if p < q {
            // Near 0 the logarithm of the function is linear in that of x.
            let e = ((lower - p) / p).max(-0.999_999).ln_1p();
            x * (-e * lower / (slope * x)).clamp(-50.0, 50.0).exp_m1()
        } else {
            let e = ((upper - q) / q).max(-0.999_999).ln_1p();
            e * upper / slope
        };
        let below = if p < q { lower < p } else { upper > q };
        let to = range.next(x, below, if step.is_nan() { f64::INFINITY } else { step });
        let done =
            (to - x).abs() <= 4e-16 * x || (to == x + step && step.abs() <= last_step(a) * x);
        x = to;
        if done {
            break;
        }
    }
    x
}

/// The `x` with `gammainc(a, x) = p`.
pub fn gammaincinv(a: f64, p: f64) -> f64 {
    if !(a >= 0.0 && (0.0..=1.0).contains(&p)) {
        return f64::NAN;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p == 0.0 || a == 0.0 {
        return 0.0;
    }
    gamma_inverse(a, p, 1.0 - p)
}

/// The `x` with `gammaincc(a, x) = q`.
pub fn gammainccinv(a: f64, q: f64) -> f64 {
    if !(a >= 0.0 && (0.0..=1.0).contains(&q)) {
        return f64::NAN;
    }
    if q == 1.0 {
        return 0.0;
    }
    if q == 0.0 {
        return f64::INFINITY;
    }
    if a == 0.0 {
        return 0.0;
    }
    gamma_inverse(a, 1.0 - q, q)
}

/// `x^a * y^b / beta(a, b)` for `y = 1 - x`.
pub(crate) fn beta_prefix(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let n = a + b;
    let least = a.min(b);
    if n < 150.0 && least < 10.0 || least < 1.0 {
        let left = if x < 0.5 {
            x.powf(a)
        } else {
            (a * (-y).ln_1p()).exp()
        };
        let right = if y < 0.5 {
            y.powf(b)
        } else {
            (b * (-x).ln_1p()).exp()
        };
        if n >= 150.0 || left > 1e-200 && right > 1e-200 {
            return left * right / beta(a, b);
        }
    }
    // Loader's saddle point formula.
    let apart = if x < y { n * x - a } else { b - n * y };
    let corrections = stirling_error(n) - stirling_error(a) - stirling_error(b);
    (a / (2.0 * PI * n) * b).sqrt()
        * corrections.exp()
        * deviance(a, apart / a, x / a * n)
        * deviance(b, -apart / b, y / b * n)
}

/// The incomplete beta function for `b <= 1`, by its power series, whose terms are positive.
fn beta_series(a: f64, b: f64, x: f64) -> f64 {
    let (mut sum, mut term, mut n) = (0.0, 1.0, 1.0);
    loop {
        term *= (n - b) / n * x;
        let t = term / (a + n);
        sum += t;
        if f64::abs(t) <= 1e-17 * sum || n > 1e5 {
            break;
        }
        n += 1.0;
    }
    x.powf(a) * (1.0 / a + sum) / beta(a, b)
}

/// The incomplete beta function up to `x` and from there on, for `y = 1 - x`, all inside, and
/// [`beta_prefix`].
fn beta_pair(a: f64, b: f64, x: f64, y: f64) -> (f64, f64, f64) {
    let n = a + b + 2.0;
    if if x < y {
        x > (a + 1.0) / n
    } else {
        y < (b + 1.0) / n
    } {
        let (q, p, front) = beta_pair_left(b, a, y, x);
        return (p, q, front);
    }
    beta_pair_left(a, b, x, y)
}

fn beta_pair_left(a: f64, b: f64, x: f64, y: f64) -> (f64, f64, f64) {
    let front = beta_prefix(a, b, x, y);
    if front == 0.0 {
        return (0.0, 1.0, 0.0);
    }
    // The continued fraction of the lower part, by Lentz's method, in the form of DiDonato and
    // Morris: the difference that is small for large parameters is taken once.
    let apart = if x < y {
        a - (a + b) * x
    } else {
        (a + b) * y - b
    };
    let guard = |v: f64| {
        if v.abs() < f64::MIN_POSITIVE {
            f64::MIN_POSITIVE
        } else {
            v
        }
    };
    let mut f = guard(a / (a + 1.0) * (apart + 1.0));
    let mut c = f;
    let mut d = 0.0;
    let mut done = false;
    for m in 1..100_000 {
        let m = f64::from(m);
        let two = a + 2.0 * m;
        let r = m * ((b - m) / (two - 1.0) * x);
        let top = (a + m - 1.0) / (two - 1.0) * ((a + b + m - 1.0) * x) * r;
        let bottom = m + r + (a + m) / (two + 1.0) * (apart + 1.0 + m * (1.0 + y));
        d = 1.0 / guard(bottom + top * d);
        c = guard(bottom + top / c);
        let change = d * c;
        f *= change;
        if (change - 1.0).abs() < 1.2e-16 {
            done = true;
            break;
        }
    }
    if !done || f.is_nan() {
        return (f64::NAN, f64::NAN, front); // parameters beyond about 1e10
    }
    let p = (front / f).min(1.0);
    if p > 0.5 && a <= 1.0 && b < 1e5 {
        // Small though it is the part beyond the crossover.
        if b * x < 1.0 && x < 0.3 {
            return (p, beta_rest(a, b, x), front);
        }
        if x > 1e-3 {
            return (p, beta_series(b, a, y), front);
        }
    }
    (p, 1.0 - p, front)
}

/// The upper incomplete beta function for `a <= 1` and small `x`, from the logarithm of the power
/// series of the lower one.
fn beta_rest(a: f64, b: f64, x: f64) -> f64 {
    let (mut sum, mut term, mut n) = (0.0, 1.0, 1.0);
    while f64::abs(term) > 1e-17 {
        term *= (n - b) / n * x;
        sum += term / (a + n);
        n += 1.0;
    }
    // ln(gamma(a + b) / gamma(b) / gamma(1 + a))
    let ratio = if a < 1e-8 * b.min(1.0) {
        a * (digamma(b) + EULER)
    } else {
        // From a larger b, in parts that are as small as a.
        let (mut b, mut sum) = (b, -ln_gamma1p(a));
        while b < 10.0 {
            sum -= (a / b).ln_1p();
            b += 1.0;
        }
        sum - ln_gamma_ratio(a, b)
    };
    -(a * x.ln() + ratio + (a * sum).ln_1p()).exp_m1()
}

/// The incomplete beta function and its complement, for all arguments.
fn beta_both(a: f64, b: f64, x: f64) -> (f64, f64) {
    beta_split(a, b, x, 1.0 - x)
}

pub(super) fn beta_split(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    let bad = (f64::NAN, f64::NAN);
    if a.is_nan() || b.is_nan() || !(0.0..=1.0).contains(&x) || a < 0.0 || b < 0.0 {
        return bad;
    }
    let (zero, one) = ((0.0, 1.0), (1.0, 0.0));
    if (a == 0.0 && b == 0.0) || (a.is_infinite() && b.is_infinite()) {
        return bad;
    }
    if a == 0.0 || b.is_infinite() {
        return if x > 0.0 { one } else { zero };
    }
    if b == 0.0 || a.is_infinite() {
        return if x < 1.0 { zero } else { one };
    }
    if x == 0.0 {
        return zero;
    }
    if y == 0.0 {
        return one;
    }
    let (p, q, _) = beta_pair(a, b, x, y);
    (p, q)
}

/// The regularized incomplete beta function.
pub fn betainc(a: f64, b: f64, x: f64) -> f64 {
    beta_both(a, b, x).0
}

/// `1 - betainc(a, b, x)`, exact where that is small.
pub fn betaincc(a: f64, b: f64, x: f64) -> f64 {
    beta_both(a, b, x).1
}

/// The `x` with `betainc(a, b, x) = p`, and `1 - x`, for `q = 1 - p`, all inside.
fn beta_inverse(a: f64, b: f64, p: f64, q: f64) -> (f64, f64) {
    // Work from the end that is nearer.
    let (x, y) = beta_solve(a, b, p, q);
    if x <= 0.5 {
        return (x, y);
    }
    let (y, x) = beta_solve(b, a, q, p);
    (x, y)
}

fn beta_solve(a: f64, b: f64, p: f64, q: f64) -> (f64, f64) {
    // From the leading term near 0, if that is small, else from the mean.
    let first = ((p.ln() + a.ln() + super::gamma::betaln(a, b)) / a).exp();
    let mean = a / (a + b);
    let start = if first < 0.1 && (first * (b - 1.0)).abs() < a + 1.0 {
        first
    } else {
        mean
    };
    beta_solve_from(a, b, p, q, start, last_step(a + b))
}

/// [`beta_solve`] from a starting point. It also stops after a step of Newton's method shorter than
/// `close` times `x`, after which only a `start` near the solution leaves nothing to gain.
fn beta_solve_from(a: f64, b: f64, p: f64, q: f64, mut x: f64, close: f64) -> (f64, f64) {
    if x == 0.0 {
        return (0.0, 1.0);
    }
    let mut range = Interval {
        low: 0.0,
        high: 1.0,
    };
    for _ in 0..300 {
        let y = 1.0 - x;
        if y == 0.0 {
            break;
        }
        // `front` is x (1 - x) times the slope.
        let (lower, upper, front) = beta_pair(a, b, x, y);
        let (step, below) = if p < q {
            let e = ((lower - p) / p).max(-0.999_999).ln_1p();
            let t = (-e * lower * y / front).clamp(-50.0, 50.0);
            (x * t.exp_m1(), lower < p)
        } else {
            let e = ((upper - q) / q).max(-0.999_999).ln_1p();
            (e * upper * x * y / front, upper > q)
        };
        let to = range.next(x, below, if step.is_nan() { 2.0 } else { step });
        let done = (to - x).abs() <= 4e-16 * x || (to == x + step && step.abs() <= close * x);
        x = to;
        if done {
            break;
        }
    }
    (x, 1.0 - x)
}

fn beta_inverse_all(a: f64, b: f64, p: f64, q: f64) -> (f64, f64) {
    let inside = |v: f64| (0.0..=1.0).contains(&v);
    if !(a > 0.0 && b > 0.0 && inside(p) && inside(q)) || (a + b).is_infinite() {
        return (f64::NAN, f64::NAN);
    }
    if p == 0.0 {
        return (0.0, 1.0);
    }
    if q == 0.0 {
        return (1.0, 0.0);
    }
    beta_inverse(a, b, p, q)
}

/// The `x` with `betainc(a, b, x) = p`.
pub fn betaincinv(a: f64, b: f64, p: f64) -> f64 {
    beta_inverse_all(a, b, p, 1.0 - p).0
}

/// The `x` with `betaincc(a, b, x) = q`.
pub fn betainccinv(a: f64, b: f64, q: f64) -> f64 {
    beta_inverse_all(a, b, 1.0 - q, q).0
}

/// The distribution function of Student's t distribution with `df` degrees of freedom.
pub fn stdtr(df: f64, t: f64) -> f64 {
    if df.is_nan() || t.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if df > 1e20 {
        return ndtr(t);
    }
    if t.is_infinite() {
        return if t > 0.0 { 1.0 } else { 0.0 };
    }
    let s = t * t;
    let (x, y) = if s < df {
        (1.0 / (1.0 + s / df), s / df / (1.0 + s / df))
    } else {
        (df / s / (1.0 + df / s), 1.0 / (1.0 + df / s))
    };
    let (tail, middle) = beta_split(0.5 * df, 0.5, x, y);
    if t <= 0.0 {
        0.5 * tail
    } else {
        0.5 + 0.5 * middle
    }
}

/// The inverse of [`stdtr`] in `t`.
pub fn stdtrit(df: f64, p: f64) -> f64 {
    if df.is_nan() || df <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if df.is_infinite() {
        return ndtri(p);
    }
    if p == 0.5 {
        return 0.0;
    }
    let sign = if p < 0.5 { -1.0 } else { 1.0 };
    let tail = 2.0 * p.min(1.0 - p);
    if tail == 0.0 {
        return sign * f64::INFINITY;
    }
    if df > 1e10 {
        // The next term is of the order of 1 / df^2.
        let z = ndtri(p);
        return z + z * (z * z + 1.0) / (4.0 * df);
    }
    let (x, y) = t_beta_inverse(df, tail);
    if x == 0.0 {
        // Too far out for x: the leading term of the tail alone.
        let ln = (tail.ln() + (0.5 * df).ln() + super::gamma::betaln(0.5 * df, 0.5)) / df;
        return sign * df.sqrt() * (-ln).exp();
    }
    sign * (df * y / x).sqrt()
}

/// [`beta_inverse`] of `(df / 2, 1 / 2)` for the two tails of the t distribution, started close
/// to the solution where the expansion of the quantile about the normal one holds (Abramowitz and
/// Stegun 26.7.5).
fn t_beta_inverse(df: f64, tail: f64) -> (f64, f64) {
    let z = -ndtri(0.5 * tail);
    let s = z * z;
    let g1 = (s + 1.0) / 4.0;
    let g2 = ((5.0 * s + 16.0) * s + 3.0) / 96.0;
    let g3 = (((3.0 * s + 19.0) * s + 17.0) * s - 15.0) / 384.0;
    let g4 = ((((79.0 * s + 776.0) * s + 1482.0) * s - 1920.0) * s - 945.0) / 92160.0;
    let t = z * (1.0 + (g1 + (g2 + (g3 + g4 / df) / df) / df) / df);
    let square = t * t / df;
    // The terms fall off only where `z * z` is small next to `df`.
    if !(df >= 1.0 && s < df && square.is_finite() && square > 0.0) {
        return beta_inverse(0.5 * df, 0.5, tail, 1.0 - tail);
    }
    if square > 1.0 {
        beta_solve_from(0.5 * df, 0.5, tail, 1.0 - tail, 1.0 / (1.0 + square), 1e-9)
    } else {
        let start = square / (1.0 + square);
        let (y, x) = beta_solve_from(0.5, 0.5 * df, 1.0 - tail, tail, start, 1e-9);
        (x, y)
    }
}

/// The distribution function of the chi-square distribution.
pub fn chdtr(df: f64, x: f64) -> f64 {
    gammainc(0.5 * df, 0.5 * x)
}

/// `1 - chdtr(df, x)`, exact where that is small.
pub fn chdtrc(df: f64, x: f64) -> f64 {
    gammaincc(0.5 * df, 0.5 * x)
}

/// The inverse of [`chdtrc`] in `x`.
pub fn chdtri(df: f64, q: f64) -> f64 {
    if df > 0.0 {
        2.0 * gammainccinv(0.5 * df, q)
    } else {
        f64::NAN
    }
}

/// The distribution function of the gamma distribution, for a rate `a` and a shape `b`.
pub fn gdtr(a: f64, b: f64, x: f64) -> f64 {
    if x < 0.0 {
        f64::NAN
    } else {
        gammainc(b, a * x)
    }
}

/// `1 - gdtr(a, b, x)`, exact where that is small.
pub fn gdtrc(a: f64, b: f64, x: f64) -> f64 {
    if x < 0.0 {
        f64::NAN
    } else {
        gammaincc(b, a * x)
    }
}

/// The two parts of the F distribution.
fn f_both(dfn: f64, dfd: f64, x: f64) -> (f64, f64) {
    if !(dfn > 0.0 && dfd > 0.0 && x >= 0.0) {
        return (f64::NAN, f64::NAN);
    }
    let r = dfn * x / dfd;
    let (u, v) = if r < 1.0 {
        (r / (1.0 + r), 1.0 / (1.0 + r))
    } else {
        let r = dfd / dfn / x;
        (1.0 / (1.0 + r), r / (1.0 + r))
    };
    beta_split(0.5 * dfn, 0.5 * dfd, u, v)
}

/// The distribution function of the F distribution.
pub fn fdtr(dfn: f64, dfd: f64, x: f64) -> f64 {
    f_both(dfn, dfd, x).0
}

/// `1 - fdtr(dfn, dfd, x)`, exact where that is small.
pub fn fdtrc(dfn: f64, dfd: f64, x: f64) -> f64 {
    f_both(dfn, dfd, x).1
}

/// The inverse of [`fdtr`] in `x`.
pub fn fdtri(dfn: f64, dfd: f64, p: f64) -> f64 {
    let (x, y) = beta_inverse_all(0.5 * dfn, 0.5 * dfd, p, 1.0 - p);
    dfd * x / (dfn * y)
}

/// The distribution function of the binomial distribution: at most `k` of `n` tries succeed.
pub fn bdtr(k: f64, n: f64, p: f64) -> f64 {
    if k < 0.0 {
        f64::NAN
    } else {
        binomial(k, n, p).0
    }
}

/// `1 - bdtr(k, n, p)`, exact where that is small.
pub fn bdtrc(k: f64, n: f64, p: f64) -> f64 {
    binomial(k, n, p).1
}

fn binomial(k: f64, n: f64, p: f64) -> (f64, f64) {
    let (k, n) = (k.floor(), n.floor());
    if !((0.0..=1.0).contains(&p) && n >= k) || k.is_nan() || n.is_infinite() {
        return (f64::NAN, f64::NAN);
    }
    if k < 0.0 {
        return (0.0, 1.0);
    }
    if k == n {
        return (1.0, 0.0);
    }
    let (above, below) = beta_both(k + 1.0, n - k, p);
    (below, above)
}

/// The `p` with `bdtr(k, n, p) = y`.
pub fn bdtri(k: f64, n: f64, y: f64) -> f64 {
    let (k, n) = (k.floor(), n.floor());
    if !((0.0..=1.0).contains(&y) && k >= 0.0 && n > k) || n.is_infinite() {
        return f64::NAN;
    }
    beta_inverse_all(k + 1.0, n - k, 1.0 - y, y).0
}

/// The distribution function of the Poisson distribution: at most `k` events of `m` expected.
pub fn pdtr(k: f64, m: f64) -> f64 {
    if k < 0.0 || m < 0.0 || k.is_nan() {
        return f64::NAN;
    }
    if m == 0.0 {
        1.0
    } else {
        gammaincc(k.floor() + 1.0, m)
    }
}

/// `1 - pdtr(k, m)`, exact where that is small.
pub fn pdtrc(k: f64, m: f64) -> f64 {
    if k < 0.0 || m < 0.0 || k.is_nan() {
        return f64::NAN;
    }
    if m == 0.0 {
        0.0
    } else {
        gammainc(k.floor() + 1.0, m)
    }
}

/// The `m` with `pdtr(k, m) = y`.
pub fn pdtri(k: f64, y: f64) -> f64 {
    if k < 0.0 || !(0.0..1.0).contains(&y) || k.is_nan() {
        return f64::NAN;
    }
    gammainccinv(k.floor() + 1.0, y)
}

/// The distribution function of the negative binomial distribution: at most `k` failures before
/// `n` successes.
pub fn nbdtr(k: f64, n: f64, p: f64) -> f64 {
    let k = k.floor();
    if k < 0.0 {
        f64::NAN
    } else {
        betainc(n.floor(), k + 1.0, p)
    }
}

/// `1 - nbdtr(k, n, p)`, exact where that is small.
pub fn nbdtrc(k: f64, n: f64, p: f64) -> f64 {
    let k = k.floor();
    if k < 0.0 {
        f64::NAN
    } else {
        betaincc(n.floor(), k + 1.0, p)
    }
}

/// The `p` with `nbdtr(k, n, p) = y`.
pub fn nbdtri(k: f64, n: f64, y: f64) -> f64 {
    let k = k.floor();
    if k < 0.0 {
        f64::NAN
    } else {
        betaincinv(n.floor(), k + 1.0, y)
    }
}
