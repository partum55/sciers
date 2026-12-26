//! Integrals of a function times a weight that oscillates or is singular, as `dqawoe`, `dqawfe`,
//! `dqawse` and `dqawce` of QUADPACK.

#![allow(clippy::excessive_precision)] // The cosines are as published.

use std::f64::consts::PI;
use std::sync::LazyLock;

use numers::{Array, Result};

use super::quadpack::{
    EPS, Estimate, Extrapolation, HUGE, Intervals, Quad, QuadOptions, QuadStatus, TINY, adapt,
    kronrod15, quad, status,
};
use super::value;
use crate::linalg::solve_banded;
use crate::optimize::NumberFn;

/// What [`quad_weight`] multiplies the function with, on the interval from `a` to `b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weight {
    /// `cos(w x)`
    Cos(f64),
    /// `sin(w x)`
    Sin(f64),
    /// `(x - a)**alpha * (b - x)**beta`, times the logarithms of `x - a` and of `b - x` if these are
    /// wanted.
    Algebraic {
        /// The power of `x - a`.
        alpha: f64,
        /// The power of `b - x`.
        beta: f64,
        /// Whether there is the logarithm of `x - a`.
        log_a: bool,
        /// Whether there is the logarithm of `b - x`.
        log_b: bool,
    },
    /// `1 / (x - c)`, for the principal value.
    Cauchy(f64),
}

type Function<'a> = &'a mut dyn FnMut(f64) -> Result<f64>;

/// `cos(k pi / 24)` up to `k = 12`.
const QUARTER: [f64; 13] = [
    1.0,
    0.991444861373810411144557526928563,
    0.965925826289068286749743199728897,
    0.923879532511286756128183189396788,
    0.866025403784438646763723170752936,
    0.793353340291235164579776961501299,
    0.707106781186547524400844362104849,
    0.608761429008720639416097542898164,
    0.5,
    0.382683432365089771728459984030399,
    0.258819045102520762348898837624048,
    0.130526192220051591548406227895489,
    0.0,
];

/// All of a period, for the Chebyshev polynomials and their points. The symmetries are exact.
static COS: LazyLock<[f64; 48]> = LazyLock::new(|| {
    std::array::from_fn(|k| match k.min(48 - k) {
        k @ 0..=12 => QUARTER[k],
        k => -QUARTER[24 - k],
    })
});

/// The Chebyshev series of `f` on an interval with 13 and with 25 terms (`dqcheb`).
fn chebyshev(f: Function<'_>, centre: f64, half: f64) -> Result<[[f64; 25]; 2]> {
    let mut y = [0.0; 25];
    for (y, x) in y.iter_mut().zip(COS.iter()) {
        *y = f(centre + half * x)?;
    }
    y[0] *= 0.5;
    y[24] *= 0.5;
    Ok([2, 1].map(|step| {
        let last = 24 / step;
        std::array::from_fn(|k| {
            if k > last {
                return 0.0;
            }
            let terms = y.iter().step_by(step).enumerate();
            let sum: f64 = terms.map(|(j, y)| y * COS[j * k * step % 48]).sum();
            let ends = if k == 0 || k == last { 0.5 } else { 1.0 };
            ends * sum * 2.0 / last as f64
        })
    }))
}

fn dot(a: &[f64; 25], b: &[f64; 25]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// An estimate from two series, whose error does not say how smooth the function is.
fn from_series(value: f64, error: f64, abs: f64) -> Estimate {
    Estimate {
        value,
        error,
        abs,
        spread: error,
    }
}

/// The integrals over `[-1, 1]` of the Chebyshev polynomials times `cos(p x)`, if they are even, or
/// `sin(p x)` (the first part of `dqc25f`).
fn moments(p: f64) -> Result<[f64; 25]> {
    let p2 = p * p;
    let (sin, cos) = p.sin_cos();
    let mut all = [0.0; 25];
    for odd in [false, true] {
        // The first ones, the order of the next one, and the inhomogeneous part of the recurrence.
        let (mut v, first, constant, square) = if odd {
            let v = vec![
                2.0 * (sin - p * cos) / p2,
                (18.0 - 48.0 / p2) * sin / p2 + (-2.0 + 48.0 / p2) * cos / p,
            ];
            (v, 5.0, -24.0 * p * cos, -8.0 * sin)
        } else {
            let v = vec![
                2.0 * sin / p,
                (8.0 * cos + (p2 + p2 - 8.0) * sin / p) / p2,
                (32.0 * (p2 - 12.0) * cos + 2.0 * ((p2 - 80.0) * p2 + 192.0) * sin / p) / (p2 * p2),
            ];
            (v, 6.0, 24.0 * p * sin, -8.0 * cos)
        };
        let side = |n: f64| constant + (n * n - 4.0) * square;
        let middle = |n: f64| -2.0 * (n * n - 4.0) * (p2 + 2.0 - 2.0 * n * n);
        let (below, above) = (
            |n: f64| (n + 1.0) * (n + 2.0) * p2,
            |n: f64| (n - 1.0) * (n - 2.0) * p2,
        );
        if p.abs() <= 24.0 {
            // The recurrence is not stable: solve for all, with an asymptotic value at the end.
            const N: usize = 25;
            let n = |i: usize| first + 2.0 * i as f64;
            let mut ab = vec![0.0; 3 * N];
            let mut rhs: Vec<f64> = (0..N).map(|i| side(n(i))).collect();
            for i in 0..N {
                ab[N + i] = middle(n(i));
                if i > 0 {
                    ab[i] = above(n(i - 1));
                    ab[2 * N + i - 1] = below(n(i));
                }
            }
            let end = n(N - 1);
            let e2 = end * end;
            let tail = if odd {
                let ass = p * cos;
                ((((105.0 * p2 - 63.0) * ass + (210.0 * p2 - 1.0) * sin) / e2
                    + (15.0 * p2 - 1.0) * sin
                    - 15.0 * ass)
                    / e2
                    - 3.0 * ass
                    - sin)
                    / e2
                    - sin
            } else {
                let ass = p * sin;
                ((((210.0 * p2 - 1.0) * cos - (105.0 * p2 - 63.0) * ass) / e2
                    - (1.0 - 15.0 * p2) * cos
                    + 15.0 * ass)
                    / e2
                    - cos
                    + 3.0 * ass)
                    / e2
                    - cos
            } / e2;
            rhs[0] -= below(first) * v[v.len() - 1];
            rhs[N - 1] -= 2.0 * tail * above(end);
            let x = solve_banded(
                (1, 1),
                &Array::from_vec(ab, &[3, N])?,
                &Array::from_vec(rhs, &[N])?,
            )?;
            v.extend(x.to_vec::<f64>().expect("float64"));
        } else {
            let mut n = first - 2.0;
            while v.len() < 13 {
                let i = v.len();
                v.push((side(n) - middle(n) * v[i - 1] - below(n) * v[i - 2]) / above(n));
                n += 2.0;
            }
        }
        for (x, v) in all.iter_mut().skip(odd as usize).step_by(2).zip(v) {
            *x = v;
        }
    }
    Ok(all)
}

/// A function times `cos(omega x)` or `sin(omega x)`, with `omega >= 0`.
struct Wave<'a> {
    omega: f64,
    sine: bool,
    /// Half the length of the whole interval.
    half: f64,
    /// The moments for this length, for half of it, and so on.
    moments: &'a mut Vec<[f64; 25]>,
}

impl Wave<'_> {
    /// The second part of `dqc25f`.
    fn rule(&mut self, f: Function<'_>, a: f64, b: f64) -> Result<Estimate> {
        let (centre, half) = (0.5 * (a + b), 0.5 * (b - a));
        let (omega, sine) = (self.omega, self.sine);
        let wave = |x: f64| if sine { x.sin() } else { x.cos() };
        // Also if the length or the frequency is not finite.
        if !(half * omega > 2.0 && self.half * omega < f64::INFINITY) {
            return kronrod15(&mut |x| Ok(f(x)? * wave(omega * x)), a, b);
        }
        let depth = (self.half / half).log2().round() as usize;
        while self.moments.len() <= depth {
            let scale = 0.5_f64.powi(self.moments.len() as i32);
            self.moments.push(moments(omega * self.half * scale)?);
        }
        let m = &self.moments[depth];
        let series = chebyshev(f, centre, half)?;
        let [short, long] = series.map(|c| {
            let mut parts = [0.0; 2];
            for (k, (c, m)) in c.iter().zip(m).enumerate() {
                parts[k % 2] += c * m;
            }
            parts
        });
        let (sin, cos) = (centre * omega).sin_cos();
        // The weight is one of these for the even terms, and the other for the odd ones.
        let (even, odd) = if sine { (sin, cos) } else { (cos, -sin) };
        let abs = series[1].iter().map(|c| c.abs()).sum::<f64>();
        Ok(Estimate {
            value: half * (even * long[0] + odd * long[1]),
            error: half
                * ((even * (long[0] - short[0])).abs() + (odd * (long[1] - short[1])).abs()),
            abs: abs * half,
            spread: HUGE,
        })
    }
}

/// How often the intervals of `q` are halves of the whole one, which has length `2 half`.
fn count_levels(q: &mut Quad, half: f64) {
    let i = &mut q.intervals;
    let level = |(a, b): (&f64, &f64)| (2.0 * half / (b - a)).log2().round() as usize;
    i.levels = i.a.iter().zip(&i.b).map(level).collect();
}

/// The integral over finite limits (`dqawoe`).
fn oscillating(
    f: Function<'_>,
    (a, b): (f64, f64),
    omega: f64,
    sine: bool,
    moments: &mut Vec<[f64; 25]>,
    options: &QuadOptions,
) -> Result<Quad> {
    let half = 0.5 * (b - a);
    let mut wave = Wave {
        omega: omega.abs(),
        sine,
        half,
        moments,
    };
    let mut q = adapt(
        &mut |a, b| wave.rule(f, a, b),
        &[a, b],
        false,
        Some(omega.abs()),
        options,
    )?;
    if sine && omega < 0.0 {
        q.value = -q.value;
    }
    count_levels(&mut q, half);
    Ok(q)
}

/// The integral from `a` to infinity: the sum over cycles, extrapolated (`dqawfe`).
fn cycles(
    f: Function<'_>,
    a: f64,
    omega: f64,
    sine: bool,
    most: usize,
    moments: &mut Vec<[f64; 25]>,
    options: &QuadOptions,
) -> Result<Quad> {
    const P: f64 = 0.9;
    let epsabs = options.epsabs;
    let mut all = Quad {
        value: 0.0,
        error: 0.0,
        neval: 0,
        status: QuadStatus::Converged,
        intervals: Default::default(),
        cycles: Vec::new(),
    };
    if omega == 0.0 {
        if !sine {
            let inner = QuadOptions {
                epsrel: 0.0,
                points: None,
                ..options.clone()
            };
            all = quad(f, a, f64::INFINITY, &inner)?;
        }
        all.cycles = vec![all.status];
        all.intervals = Default::default();
        all.intervals.values = vec![all.value];
        all.intervals.errors = vec![all.error];
        return Ok(all);
    }
    let cycle = (2.0 * omega.abs().floor() + 1.0) * PI / omega.abs();
    let mut wynn = Extrapolation::new();
    let first = if epsabs > TINY / (1.0 - P) {
        epsabs * (1.0 - P)
    } else {
        epsabs
    };
    let (mut eps, mut part) = (first, 1.0);
    let (mut worst, mut errsum, mut last) = (0.0_f64, 0.0, 0.0);
    let (mut result, mut abserr) = (0.0, 0.0);
    let (mut ier, mut misses) = (0, 0);
    let mut plain = false;
    let (mut c1, mut c2) = (a, a + cycle);
    for k in 0..most {
        let inner = QuadOptions {
            epsabs: eps * part,
            epsrel: 0.0,
            points: None,
            ..*options
        };
        let q = oscillating(f, (c1, c2), omega, sine, moments, &inner)?;
        part *= P;
        errsum += q.error;
        last = 50.0 * q.value.abs();
        let i = &mut all.intervals;
        i.a.push(c1);
        i.b.push(c2);
        i.values.push(q.value);
        i.errors.push(q.error);
        all.cycles.push(q.status);
        if errsum + last <= epsabs && k >= 5 {
            plain = true;
            break;
        }
        worst = worst.max(q.error);
        if q.status != QuadStatus::Converged {
            eps = first.max(worst * (1.0 - P));
            ier = 7;
        }
        if ier == 7 && errsum + last <= worst * 10.0 && k > 4 {
            plain = true;
            break;
        }
        wynn.push(wynn.table[wynn.n] + q.value);
        if k >= 2 {
            if k + 1 == most {
                ier = 1;
            }
            let (limit, error) = wynn.limit();
            misses += 1;
            if misses >= 15 && abserr <= 0.001 * (errsum + last) {
                ier = 4;
            }
            if k == 2 || error <= abserr {
                (result, abserr, misses) = (limit, error, 0);
                if abserr + 10.0 * worst <= epsabs || (abserr <= epsabs && 10.0 * worst >= epsabs) {
                    break;
                }
            }
            if ier != 0 && ier != 7 {
                break;
            }
        }
        (c1, c2) = (c2, c2 + cycle);
    }
    let sum = wynn.table[wynn.n];
    if !plain {
        abserr += 10.0 * worst;
        if ier != 0 {
            plain = if result != 0.0 && sum != 0.0 {
                abserr / result.abs() > (errsum + last) / sum.abs()
            } else {
                abserr > errsum
            };
            if !plain && ier != 7 && sum != 0.0 {
                abserr += last;
            }
        }
    }
    if plain {
        (result, abserr) = (sum, errsum + last);
    }
    all.value = result;
    all.error = abserr;
    all.status = match ier {
        0 => QuadStatus::Converged,
        1 => QuadStatus::Limit,
        4 => QuadStatus::NoConvergence,
        _ => QuadStatus::BadCycles,
    };
    Ok(all)
}

/// The integrals over `[-1, 1]` of the Chebyshev polynomials times `(1 + x)**alpha`, and of these
/// times `log((1 + x) / 2)` (`dqmomo`).
fn singular_moments(alpha: f64) -> [[f64; 25]; 2] {
    let (p1, p2) = (alpha + 1.0, alpha + 2.0);
    let power = 2.0_f64.powf(p1);
    let (mut r, mut g) = ([0.0; 25], [0.0; 25]);
    r[0] = power / p1;
    r[1] = r[0] * alpha / p2;
    g[0] = -r[0] / p1;
    g[1] = -2.0 * power / (p2 * p2) - g[0];
    for i in 2..25 {
        let n = i as f64;
        let scale = (n - 1.0) * (n + p1);
        r[i] = -(power + n * (n - p2) * r[i - 1]) / scale;
        g[i] = -(n * (n - p2) * g[i - 1] - n * r[i - 1] + (n - 1.0) * r[i]) / scale;
    }
    [r, g]
}

/// An end of the interval, where the weight is `distance**power`, maybe times its logarithm.
struct End {
    at: f64,
    power: f64,
    log: bool,
    moments: [[f64; 25]; 2],
}

impl End {
    fn new(at: f64, power: f64, log: bool) -> Self {
        End {
            at,
            power,
            log,
            moments: singular_moments(power),
        }
    }

    fn weight(&self, x: f64) -> f64 {
        let d = (x - self.at).abs();
        d.powf(self.power) * if self.log { d.ln() } else { 1.0 }
    }

    /// The integral over an interval that starts here, if the weight is singular (`dqc25s`).
    /// `other` is the end on the other side.
    fn rule(&self, f: Function<'_>, other: &End, a: f64, b: f64) -> Result<Option<Estimate>> {
        let left = self.at == a;
        if (!left && self.at != b) || (self.power == 0.0 && !self.log) {
            return Ok(None);
        }
        let (centre, half) = (0.5 * (a + b), 0.5 * (b - a));
        let mut f = |x: f64| Ok(f(x)? * other.weight(x));
        // Seen from the right end, the odd polynomials change their signs, as `half` does.
        let series = chebyshev(&mut f, centre, if left { half } else { -half })?;
        let scale = half.powf(self.power + 1.0);
        let [short, long] = series.map(|c| {
            let r = dot(&c, &self.moments[0]);
            if self.log {
                [r * (b - a).ln(), dot(&c, &self.moments[1])]
            } else {
                [r, 0.0]
            }
        });
        let error = (long[0] - short[0]).abs() + (long[1] - short[1]).abs();
        Ok(Some(from_series(
            (long[0] + long[1]) * scale,
            error * scale,
            0.0,
        )))
    }
}

/// The principal value of the integral of `f(x) / (x - c)` over an interval (`dqc25c`).
fn cauchy(f: Function<'_>, c: f64, a: f64, b: f64) -> Result<Estimate> {
    let at = (2.0 * c - b - a) / (b - a);
    if at.abs() >= 1.1 {
        return kronrod15(&mut |x| Ok(f(x)? / (x - c)), a, b);
    }
    let [short, long] = chebyshev(f, 0.5 * (a + b), 0.5 * (b - a))?;
    let mut m = [0.0; 25];
    m[0] = ((1.0 - at) / (1.0 + at)).abs().ln();
    m[1] = 2.0 + at * m[0];
    for k in 2..25 {
        m[k] = 2.0 * at * m[k - 1] - m[k - 2];
        if k % 2 == 1 {
            let n = (k - 1) as f64;
            m[k] -= 4.0 / (n * n - 1.0);
        }
    }
    let value = dot(&long, &m);
    Ok(from_series(value, (value - dot(&short, &m)).abs(), 0.0))
}

/// Halves the interval with the largest error until the sum is small enough. An interval with the
/// `pole` inside is divided elsewhere.
fn halve(
    rule: &mut dyn FnMut(f64, f64) -> Result<Estimate>,
    ends: &[f64],
    pole: Option<f64>,
    options: &QuadOptions,
) -> Result<Quad> {
    let mut s = Intervals::new(options.limit);
    let bound = |area: f64| options.epsabs.max(options.epsrel * area.abs());
    let (mut area, mut errsum) = (0.0, 0.0);
    for w in ends.windows(2) {
        let e = rule(w[0], w[1])?;
        area += e.value;
        errsum += e.error;
        s.push(w[0], w[1], e.value, e.error);
    }
    if let [e1, e2] = s.all.errors[..]
        && e2 > e1
    {
        s.all.a.swap(0, 1);
        s.all.b.swap(0, 1);
        s.all.values.swap(0, 1);
        s.all.errors.swap(0, 1);
    }
    s.all.order = (0..s.len()).collect();
    let mut ier = 0;
    let mut done = match pole {
        Some(_) => errsum < bound(area).min(0.01 * area.abs()),
        None => errsum <= bound(area),
    };
    if s.len() == options.limit {
        (ier, done) = (1, true);
    }
    let (mut small_changes, mut larger_errors) = (0, 0);
    while !done {
        let i = s.worst;
        let error = s.all.errors[i];
        let (a1, b2) = (s.all.a[i], s.all.b[i]);
        let mut middle = 0.5 * (a1 + b2);
        if let Some(c) = pole {
            if c <= middle && c > a1 {
                middle = 0.5 * (c + b2);
            } else if c > middle && c < b2 {
                middle = 0.5 * (a1 + c);
            }
        }
        let (e1, e2) = (rule(a1, middle)?, rule(middle, b2)?);
        let (area12, error12) = (e1.value + e2.value, e1.error + e2.error);
        errsum = errsum + error12 - error;
        area = area + area12 - s.all.values[i];
        if e1.spread != e1.error && e2.spread != e2.error {
            let change = (s.all.values[i] - area12).abs();
            if change < 1e-5 * area12.abs() && error12 >= 0.99 * error {
                small_changes += 1;
            }
            if s.len() >= 10 && error12 > error {
                larger_errors += 1;
            }
        }
        s.divide(i, (a1, middle, b2), &e1, &e2);
        done = errsum <= bound(area);
        if !done {
            if small_changes >= 6 || larger_errors >= 20 {
                ier = 2;
            }
            if s.len() == options.limit {
                ier = 1;
            }
            if a1.abs().max(b2.abs()) <= (1.0 + 100.0 * EPS) * (middle.abs() + 1000.0 * TINY) {
                ier = 4;
            }
            done = ier != 0;
        }
        s.sort();
    }
    Ok(Quad {
        value: s.all.values.iter().sum(),
        error: errsum,
        neval: 0,
        status: status(ier),
        intervals: s.all,
        cycles: Vec::new(),
    })
}

/// `scipy.integrate.quad` with `weight`: the integral of `f` times `weight` from `a` to `b`.
///
/// One limit can be infinite if the weight is a sine or cosine. The integral is then a sum over
/// cycles, at most `most_cycles`, which are the intervals of the result. `moments` can be empty, and
/// has afterwards what makes further integrals with the same frequency and length faster.
///
/// ```
/// use sciers::integrate::{QuadOptions, Weight, quad_weight};
///
/// // cos(x) / (1 + x), from 0 to infinity.
/// let options = QuadOptions::default();
/// let mut f = |x: f64| Ok(1.0 / (1.0 + x));
/// let q = quad_weight(&mut f, 0.0, f64::INFINITY, Weight::Cos(1.0), 50, &mut Vec::new(), &options)?;
/// assert!((q.value - 0.3433779615564270).abs() < 1e-8);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn quad_weight(
    f: NumberFn<'_>,
    a: f64,
    b: f64,
    weight: Weight,
    most_cycles: usize,
    moments: &mut Vec<[f64; 25]>,
    options: &QuadOptions,
) -> Result<Quad> {
    if a.is_nan() || b.is_nan() {
        return Err(value("The limits of integration must be numbers."));
    }
    let flip = a > b;
    let (a, b) = if flip { (b, a) } else { (a, b) };
    let mut neval = 0;
    let mut f = |x: f64| {
        neval += 1;
        f(x)
    };
    let infinite = a.is_infinite() || b.is_infinite();
    if options.epsabs <= 0.0 && options.epsrel < (50.0 * EPS).max(5e-29) {
        return Err(value(
            "If 'epsabs'<=0, 'epsrel' must be greater than both 5e-29 and 50*(machine epsilon).",
        ));
    }
    if options.limit < 1 {
        return Err(value(
            "Invalid 'limit' argument. There must be at least one subinterval",
        ));
    }
    let mut q = match weight {
        Weight::Cos(omega) | Weight::Sin(omega) => {
            let sine = matches!(weight, Weight::Sin(_));
            if !infinite {
                oscillating(&mut f, (a, b), omega, sine, moments, options)?
            } else if a.is_infinite() && b.is_infinite() {
                return Err(value(
                    "Cannot integrate with this weight from -Inf to +Inf.",
                ));
            } else if options.epsabs <= 0.0 {
                return Err(value(
                    "Sine or cosine weighted integrals with infinite domain must have 'epsabs'>0.",
                ));
            } else if most_cycles < 3 {
                return Err(value("Cycle limit limlst must be >=3."));
            } else if b.is_infinite() {
                cycles(&mut f, a, omega, sine, most_cycles, moments, options)?
            } else {
                let sign = if sine { -1.0 } else { 1.0 };
                let mut f = |x: f64| Ok(sign * f(-x)?);
                cycles(&mut f, -b, omega, sine, most_cycles, moments, options)?
            }
        }
        _ if infinite => {
            return Err(value(
                "Cannot integrate with this weight over an infinite interval.",
            ));
        }
        Weight::Algebraic {
            alpha,
            beta,
            log_a,
            log_b,
        } => {
            if alpha <= -1.0 || beta <= -1.0 {
                return Err(value("wvar parameters (alpha, beta) must both be >= -1."));
            }
            if options.limit < 2 {
                return Err(value(
                    "Invalid 'limit' argument. There must be at least two subintervals",
                ));
            }
            let ends = [End::new(a, alpha, log_a), End::new(b, beta, log_b)];
            let mut rule = |x1: f64, x2: f64| {
                for (end, other) in [(&ends[0], &ends[1]), (&ends[1], &ends[0])] {
                    if let Some(e) = end.rule(&mut f, other, x1, x2)? {
                        return Ok(e);
                    }
                }
                let mut f = |x: f64| Ok(f(x)? * ends[0].weight(x) * ends[1].weight(x));
                kronrod15(&mut f, x1, x2)
            };
            halve(&mut rule, &[a, 0.5 * (a + b), b], None, options)?
        }
        Weight::Cauchy(c) => {
            if c == a || c == b {
                return Err(value(
                    "Parameter 'wvar' must not equal integration limits 'a' or 'b'.",
                ));
            }
            halve(
                &mut |a, b| cauchy(&mut f, c, a, b),
                &[a, b],
                Some(c),
                options,
            )?
        }
    };
    if q.neval == 0 {
        q.neval = neval;
    }
    if flip {
        q.value = -q.value;
    }
    Ok(q)
}
