//! `scipy.integrate.tanhsinh` and `nsum`: tanh-sinh quadrature of many integrals at once, and
//! sums of long or infinite series.
//!
//! Follows SciPy's `_tanhsinh.py`. See `THIRD_PARTY.md`.

use crate::ndimage::pairwise_sum;
use std::cell::OnceCell;
use std::f64::consts::{LN_2, PI};

use faer::c64;
use numers::{Complex, Error, Result};

use crate::elementwise::{
    Batch, CONVERGED, INPUT_ERROR, Monitor, Precision, Problem, State, VALUE_ERROR, Watch, run,
    states,
};

/// The pairs of points of the first level are those of this many steps.
const BASE_STEPS: usize = 8;
/// A level above this one needs hundreds of millions of points.
const LAST_LEVEL: usize = 24;
/// The most values that one call of the function may ask for.
const MOST: usize = 1 << 27;

/// Options of [`tanhsinh`].
#[derive(Clone, Copy, Debug)]
pub struct TanhSinhOptions {
    /// Whether the function gives logarithms, and the integral is one too.
    pub log: bool,
    /// The level of the first estimate.
    pub minlevel: usize,
    /// The last level: each has twice the points of the one before.
    pub maxlevel: usize,
    /// The absolute error that is enough; its logarithm with `log`.
    pub atol: Option<f64>,
    /// The relative error that is enough; its logarithm with `log`.
    pub rtol: Option<f64>,
    /// The numbers of the function.
    pub precision: Precision,
    /// Whether every call of the function has the points of all the integrals, also of those
    /// that have converged.
    pub every: bool,
}

impl Default for TanhSinhOptions {
    fn default() -> Self {
        TanhSinhOptions {
            log: false,
            minlevel: 2,
            maxlevel: 10,
            atol: None,
            rtol: None,
            precision: Precision::DOUBLE,
            every: false,
        }
    }
}

/// What [`tanhsinh`] found for one integral.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Integral {
    /// The integral, or its logarithm.
    pub integral: Complex<f64>,
    /// An estimate of the absolute error, or its logarithm.
    pub error: f64,
    /// A status of [`crate::elementwise`].
    pub status: i32,
    /// The points at which the function was evaluated.
    pub nfev: usize,
    /// The last level used, `-1` if none.
    pub maxlevel: i64,
}

fn real(x: f64) -> c64 {
    c64::new(x, 0.0)
}

fn finite(z: c64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn nan(z: c64) -> bool {
    z.re.is_nan() || z.im.is_nan()
}

/// The logarithm of the sum of the exponentials of `terms`.
fn logsumexp(terms: impl Iterator<Item = c64> + Clone) -> c64 {
    let mut greatest = f64::NEG_INFINITY;
    for z in terms.clone() {
        if nan(z) {
            return real(f64::NAN);
        }
        greatest = greatest.max(z.re);
    }
    if greatest.is_infinite() {
        return real(greatest);
    }
    let sum: c64 = terms.map(|z| (z - real(greatest)).exp()).sum();
    c64::new(greatest + sum.norm().ln(), sum.arg())
}

/// The greatest of `values`, NaN if one of them is.
fn greatest(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(
        f64::NEG_INFINITY,
        |m, x| {
            if x > m || x.is_nan() { x } else { m }
        },
    )
}

/// The complements of the abscissae and the weights of one level.
type Pairs = (Vec<f64>, Vec<f64>);

struct Shared {
    log: bool,
    minlevel: usize,
    atol: f64,
    rtol: f64,
    precision: Precision,
    h0: f64,
    levels: Vec<OnceCell<Pairs>>,
}

impl Shared {
    fn level(&self, k: usize) -> &Pairs {
        self.levels[k].get_or_init(|| {
            let h = self.h0 / (1u64 << k) as f64;
            let last = BASE_STEPS << k;
            let (first, step) = if k == 0 { (0, 1) } else { (1, 2) };
            let (mut xjc, mut wj): Pairs = (first..=last)
                .step_by(step)
                .map(|j| {
                    let jh = j as f64 * h;
                    let (u1, u2) = (PI / 2.0 * jh.cosh(), PI / 2.0 * jh.sinh());
                    let c = u2.cosh();
                    (1.0 / (u2.exp() * c), u1 / (c * c))
                })
                .unzip();
            if k == 0 {
                wj[0] /= 2.0;
            }
            for x in xjc.iter_mut().chain(&mut wj) {
                *x = self.precision.round(*x);
            }
            (xjc, wj)
        })
    }
}

/// The pairs in the levels below `n`.
fn pairs_below(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        ((BASE_STEPS / 2) << n) + 1
    }
}

#[derive(Clone)]
struct One<'a> {
    shared: &'a Shared,
    a: f64,
    b: f64,
    a0: f64,
    negative: bool,
    abinf: bool,
    ainf: bool,
    binf: bool,
    /// The latest estimate, those before it, and the estimate of its error.
    sn: c64,
    sk: Vec<c64>,
    error: f64,
    /// The outermost abscissa at each end at which the function was finite, its value and
    /// its weight.
    right: (f64, c64, f64),
    left: (f64, c64, f64),
    d4: f64,
    /// The abscissae and weights of the iteration, before the change of variable.
    x: Vec<f64>,
    w: Vec<f64>,
    terms: Vec<c64>,
}

impl One<'_> {
    fn new(shared: &Shared, a: f64, b: f64, first: c64) -> One<'_> {
        let (mut a, mut b) = if a == b { (1.0, 1.0) } else { (a, b) };
        let negative = b < a;
        if negative {
            std::mem::swap(&mut a, &mut b);
        }
        let abinf = a.is_infinite() && b.is_infinite();
        if abinf {
            (a, b) = (-1.0, 1.0);
        }
        let ainf = a.is_infinite();
        if ainf {
            (a, b) = (-b, -a);
        }
        let binf = b.is_infinite();
        let a0 = a;
        if binf {
            (a, b) = (0.0, 1.0);
        }
        let sn = if a.is_nan() || b.is_nan() || nan(first) {
            real(f64::NAN)
        } else {
            real(if shared.log { f64::NEG_INFINITY } else { 0.0 })
        };
        let empty = |x: f64| (x, real(f64::NAN), 0.0);
        One {
            shared,
            a,
            b,
            a0,
            negative,
            abinf,
            ainf,
            binf,
            sn,
            sk: Vec::new(),
            error: f64::NAN,
            right: empty(f64::NEG_INFINITY),
            left: empty(f64::INFINITY),
            d4: 0.0,
            x: Vec::new(),
            w: Vec::new(),
            terms: Vec::new(),
        }
    }

    /// The step of level `n`.
    fn step(&self, n: usize) -> f64 {
        self.shared.h0 / (1u64 << n) as f64
    }

    /// The sum of the terms, times `h`.
    fn sum(&self, terms: impl Iterator<Item = c64> + Clone, h: f64) -> c64 {
        if self.shared.log {
            logsumexp(terms) + real(h.ln())
        } else {
            // Pairwise, as NumPy sums: thousands of terms one by one lose a digit.
            let part =
                |of: fn(c64) -> f64| pairwise_sum(&terms.clone().map(of).collect::<Vec<_>>());
            c64::new(part(|z| z.re), part(|z| z.im)) * h
        }
    }

    /// The relative and the absolute error of the estimate after `nit` iterations.
    fn estimate_error(&mut self, nit: usize) -> (f64, f64) {
        let n = self.shared.minlevel + nit - 1;
        if n == 0 {
            return (f64::NAN, f64::NAN);
        }
        // The first iteration has the estimates of the two levels before its own in its terms.
        let coarse = |one: &Self, level: usize, h: f64| {
            let m = pairs_below(level);
            let half = one.terms.len() / 2;
            let terms = one.terms[..m].iter().chain(&one.terms[half..half + m]);
            one.sum(terms.copied(), h)
        };
        if self.sk.is_empty() {
            let s = coarse(self, n, 2.0 * self.step(n));
            self.sk.insert(0, s);
        }
        if n == 1 {
            return (f64::NAN, f64::NAN);
        }
        if self.sk.len() < 2 {
            let s = coarse(self, n - 1, 4.0 * self.step(n));
            self.sk.insert(0, s);
        }
        let (snm2, snm1) = (self.sk[self.sk.len() - 2], self.sk[self.sk.len() - 1]);
        let e1 = self.shared.precision.eps;
        let sn = self.sn;
        if self.shared.log {
            let minus = |s: c64| logsumexp([sn, s + c64::new(0.0, PI)].into_iter()).re;
            let (d1, d2) = (minus(snm1), minus(snm2));
            let d3 = e1.ln() + greatest(self.terms.iter().map(|t| t.re));
            let d5 = e1.ln() + sn.re;
            let first = if d1 > f64::NEG_INFINITY {
                d1 * d1 / d2
            } else {
                f64::NEG_INFINITY
            };
            let worst = greatest([first, 2.0 * d1, d3, self.d4].into_iter());
            let error = clip(worst, d5, d1);
            (error - sn.re, error)
        } else {
            let (d1, d2) = ((sn - snm1).norm(), (sn - snm2).norm());
            let d3 = e1 * greatest(self.terms.iter().map(|t| t.norm()));
            let d5 = e1 * sn.norm();
            let first = if d1 > 0.0 {
                d1.powf(d1.ln() / d2.ln())
            } else {
                0.0
            };
            let worst = greatest([first, d1 * d1, d3, self.d4].into_iter());
            let error = clip(worst, d5, d1);
            (error / sn.norm(), error)
        }
    }
}

/// `x` within `low` and `high`, NaN if one of the three is.
fn clip(x: f64, low: f64, high: f64) -> f64 {
    if low.is_nan() || high.is_nan() {
        return f64::NAN;
    }
    let x = if x < low { low } else { x };
    if x > high { high } else { x }
}

impl Problem<Complex<f64>> for One<'_> {
    fn points(&mut self, nit: usize, out: &mut Vec<f64>) -> Result<()> {
        if nit > 0 {
            self.sk.push(self.sn);
        }
        let shared = self.shared;
        let n = shared.minlevel + nit;
        if n > LAST_LEVEL {
            return Err(Error::Memory("too many points for tanhsinh".into()));
        }
        let levels = if nit == 0 { 0..=n } else { n..=n };
        let alpha = (self.b - self.a) / 2.0;
        let round = |x: f64| shared.precision.round(x);
        self.x.clear();
        self.w.clear();
        // The right half, then the left one.
        for (sign, end) in [(-1.0, self.b), (1.0, self.a)] {
            for k in levels.clone() {
                let (xjc, wj) = shared.level(k);
                for (&c, &w) in xjc.iter().zip(wj) {
                    let x = round(sign * alpha * c + end);
                    let inside = !(x <= self.a || x >= self.b);
                    self.x.push(x);
                    self.w.push(if inside { round(w * alpha) } else { 0.0 });
                }
            }
        }
        if out.len() + self.x.len() > MOST {
            return Err(Error::Memory("too many points for tanhsinh".into()));
        }
        out.extend(self.x.iter().map(|&x| {
            let mut y = x;
            if self.abinf {
                y = y / (1.0 - y * y);
            }
            if self.binf {
                y = 1.0 / y - 1.0 + self.a0;
            }
            if self.ainf {
                y = -y;
            }
            round(y)
        }));
        Ok(())
    }

    fn update(&mut self, nit: usize, values: &[Complex<f64>]) {
        let shared = self.shared;
        let n = shared.minlevel + nit;
        let log = shared.log;
        let mut f: Vec<c64> = values.iter().map(|v| c64::new(v.re, v.im)).collect();
        for (f, &x) in f.iter_mut().zip(&self.x) {
            if self.abinf {
                if log {
                    *f += real((1.0 + x * x).ln() - 2.0 * (1.0 - x * x).ln());
                } else {
                    *f *= (1.0 + x * x) / ((1.0 - x * x) * (1.0 - x * x));
                }
            }
            if self.binf {
                if log {
                    *f -= real(2.0 * x.ln());
                } else {
                    *f *= 1.0 / (x * x);
                }
            }
        }
        let half = f.len() / 2;
        // At each end, the outermost abscissa at which the term counts.
        for i in 0..half {
            if finite(f[i]) && self.w[i] != 0.0 && self.x[i] > self.right.0 {
                self.right = (self.x[i], f[i], self.w[i]);
            }
            let j = half + i;
            if finite(f[j]) && self.w[j] != 0.0 && self.x[j] < self.left.0 {
                self.left = (self.x[j], f[j], self.w[j]);
            }
        }
        let magnitude = |(_, f, w): (f64, c64, f64)| {
            if log {
                (f + real(w.ln())).re
            } else {
                (f * w).norm()
            }
        };
        self.d4 = greatest([magnitude(self.left), magnitude(self.right)].into_iter());
        for (i, f) in f.iter_mut().enumerate() {
            if !finite(*f) || self.w[i] == 0.0 {
                *f = if i < half { self.right.1 } else { self.left.1 };
            }
        }
        for (f, &w) in f.iter_mut().zip(&self.w) {
            if log {
                *f += real(w.ln());
            } else {
                *f *= w;
            }
        }
        self.terms = f;
        let mut sn = self.sum(self.terms.iter().copied(), self.step(n));
        if let Some(&before) = self.sk.last() {
            sn = if log {
                logsumexp([before - real(LN_2), sn].into_iter())
            } else {
                before * 0.5 + sn
            };
        }
        self.sn = sn;
    }

    fn check(&mut self, nit: usize) -> Option<i32> {
        let log = self.shared.log;
        let mut status = None;
        if nit == 0 {
            if self.a == self.b {
                if !nan(self.sn) {
                    self.sn = real(if log { f64::NEG_INFINITY } else { 0.0 });
                }
                self.error = self.sn.re;
                status = Some(CONVERGED);
            }
        } else {
            let (relative, absolute) = self.estimate_error(nit);
            self.error = self.shared.precision.round(absolute);
            if relative < self.shared.rtol || absolute < self.shared.atol {
                status = Some(CONVERGED);
            }
        }
        let bad = if log {
            self.sn.re == f64::INFINITY || nan(self.sn)
        } else {
            !finite(self.sn)
        };
        if status.is_none() && bad {
            status = Some(VALUE_ERROR);
        }
        status
    }
}

fn result(state: &State<One<'_>>) -> Integral {
    let one = &state.problem;
    let shared = one.shared;
    let mut integral = one.sn;
    if one.negative {
        integral = if shared.log {
            integral + c64::new(0.0, PI)
        } else {
            -integral
        };
    }
    Integral {
        integral: Complex::new(integral.re, integral.im),
        error: one.error,
        status: state.status,
        nfev: state.nfev,
        maxlevel: match state.nit {
            0 => -1,
            nit => (shared.minlevel + nit - 1) as i64,
        },
    }
}

/// The point between the limits at which the function is evaluated first.
pub fn center(a: f64, b: f64) -> f64 {
    match (a.is_infinite(), b.is_infinite()) {
        (true, true) => 0.0,
        (true, false) => b - 1.0,
        (false, true) => a + 1.0,
        (false, false) => (a + b) / 2.0,
    }
}

/// The integrals of `f` from `a[i]` to `b[i]`, either of which may be infinite, by tanh-sinh
/// quadrature. The function is first called at the [`center`] of every interval, then with
/// the abscissae of one level after another for the integrals that have not converged.
/// `monitor` sees the integrals after the start and after each level, and stops with `true`.
///
/// ```
/// use numers::Complex;
/// use sciers::Error;
/// use sciers::integrate::{TanhSinhOptions, tanhsinh};
///
/// // The integrals of exp(-x) from 0 to 1 and to infinity.
/// let mut f = |_: &[usize], x: &[f64]| {
///     Ok::<_, Error>(x.iter().map(|x| Complex::new((-x).exp(), 0.0)).collect())
/// };
/// let r = tanhsinh(&mut f, &[0.0, 0.0], &[1.0, f64::INFINITY], &TanhSinhOptions::default(), None)?;
/// assert!((r[0].integral.re - (1.0 - (-1f64).exp())).abs() < 1e-14);
/// assert!((r[1].integral.re - 1.0).abs() < 1e-14);
/// # Ok::<(), Error>(())
/// ```
pub fn tanhsinh(
    f: &mut Batch<'_, Complex<f64>>,
    a: &[f64],
    b: &[f64],
    options: &TanhSinhOptions,
    monitor: Option<&mut Watch<'_, Integral>>,
) -> Result<Vec<Integral>> {
    if a.len() != b.len() {
        return Err(Error::Value("a and b must have the same length".into()));
    }
    let Precision {
        eps, tiny, single, ..
    } = options.precision;
    let log = options.log;
    let minlevel = options.minlevel.min(options.maxlevel);
    // The base step keeps the outermost abscissae a little away from the limits.
    let h0 = (((2.0 / (4.0 * tiny) - 1.0).ln() / PI).asinh()) / BASE_STEPS as f64;
    let shared = Shared {
        log,
        minlevel,
        atol: options
            .atol
            .unwrap_or(if log { f64::NEG_INFINITY } else { 0.0 }),
        rtol: options
            .rtol
            .unwrap_or_else(|| if log { 0.75 * eps.ln() } else { eps.powf(0.75) }),
        precision: options.precision,
        h0: if single { h0 as f32 as f64 } else { h0 },
        levels: (0..=options.maxlevel.min(LAST_LEVEL))
            .map(|_| OnceCell::new())
            .collect(),
    };
    let all: Vec<usize> = (0..a.len()).collect();
    let centers: Vec<f64> = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| options.precision.round(center(a, b)))
        .collect();
    let first = crate::elementwise::evaluate(f, &all, &centers)?;
    let problems = (0..a.len()).map(|i| {
        let first = c64::new(first[i].re, first[i].im);
        One::new(&shared, a[i], b[i], first)
    });
    let mut all_states = states(problems, 1);
    let maxiter = (options.maxlevel - minlevel) as f64 + 1.0;
    let results = |s: &[State<One<'_>>]| s.iter().map(result).collect::<Vec<_>>();
    match monitor {
        Some(monitor) => {
            let mut see = |s: &[State<One<'_>>]| monitor(&results(s));
            run(
                &mut all_states,
                f,
                maxiter,
                None,
                options.every,
                Some(&mut see as &mut Monitor<'_, _>),
            )?;
        }
        None => run(&mut all_states, f, maxiter, None, options.every, None)?,
    }
    Ok(results(&all_states))
}

/// Options of [`nsum`].
#[derive(Clone, Copy, Debug)]
pub struct NsumOptions {
    /// Whether the function gives logarithms, and the sum is one too.
    pub log: bool,
    /// The most terms that are added one by one.
    pub maxterms: usize,
    /// The absolute error that is enough; its logarithm with `log`.
    pub atol: Option<f64>,
    /// The relative error that is enough; its logarithm with `log`.
    pub rtol: Option<f64>,
    /// The numbers of the function.
    pub precision: Precision,
}

impl Default for NsumOptions {
    fn default() -> Self {
        NsumOptions {
            log: false,
            maxterms: 1 << 20,
            atol: None,
            rtol: None,
            precision: Precision::DOUBLE,
        }
    }
}

/// What [`nsum`] found for one series.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sum {
    /// The sum, or its logarithm.
    pub sum: f64,
    /// An estimate of the absolute error, or its logarithm.
    pub error: f64,
    /// 0 if the sum converged; -1 if the limits or the step are not allowed, -3 if it is not
    /// finite, -4 if the terms stay large, else the status of an integral that failed.
    pub status: i32,
    /// The points at which the function was evaluated.
    pub nfev: usize,
}

struct Series {
    log: bool,
    maxterms: usize,
    atol: f64,
    rtol: f64,
    precision: Precision,
}

/// One series of a group: its place among all, its limits and its step.
#[derive(Clone, Copy)]
struct Term {
    index: usize,
    a: f64,
    b: f64,
    step: f64,
}

impl Series {
    fn zero(&self) -> f64 {
        if self.log { f64::NEG_INFINITY } else { 0.0 }
    }

    fn total(&self, values: impl Iterator<Item = f64> + Clone) -> f64 {
        if self.log {
            logsumexp(values.map(real)).re
        } else {
            pairwise_sum(&values.collect::<Vec<_>>())
        }
    }

    /// The terms of each series from `a` to `b` added one by one: the sum, its error and the
    /// number of terms.
    fn direct(
        &self,
        f: &mut Batch<'_, f64>,
        group: &[Term],
        inclusive: bool,
    ) -> Result<Vec<(f64, f64, usize)>> {
        let adjust = f64::from(u8::from(inclusive));
        let steps = greatest(
            group
                .iter()
                .map(|t| ((t.b - t.a) / t.step).round_ties_even() + adjust),
        );
        let columns = if steps > 0.0 { steps as usize } else { 0 };
        if columns.saturating_mul(group.len()) > MOST {
            return Err(Error::Memory("too many terms for nsum".into()));
        }
        let mut points = Vec::with_capacity(columns * group.len());
        for t in group {
            points.extend((0..columns).map(|k| {
                let k = self.precision.round(t.a + k as f64 * t.step);
                if k >= t.b + adjust * t.step / 2.0 {
                    f64::NAN
                } else {
                    k
                }
            }));
        }
        let indices: Vec<usize> = group.iter().map(|t| t.index).collect();
        let values = if columns == 0 {
            Vec::new()
        } else {
            crate::elementwise::evaluate(f, &indices, &points)?
        };
        Ok((0..group.len())
            .map(|row| {
                let range = row * columns..(row + 1) * columns;
                let outside = points[range.clone()].iter().filter(|k| k.is_nan()).count();
                let terms = points[range.clone()]
                    .iter()
                    .zip(&values[range])
                    .map(|(k, &v)| if k.is_nan() { self.zero() } else { v });
                let s = self.precision.round(self.total(terms));
                let e = if self.log {
                    s + self.precision.eps.ln()
                } else {
                    self.precision.eps * s.abs()
                };
                (s, e, columns - outside)
            })
            .collect())
    }

    fn integrals(
        &self,
        f: &mut Batch<'_, f64>,
        group: &[Term],
        a: &[f64],
    ) -> Result<Vec<Integral>> {
        let indices: Vec<usize> = group.iter().map(|t| t.index).collect();
        let b: Vec<f64> = group.iter().map(|t| t.b).collect();
        let options = TanhSinhOptions {
            log: self.log,
            atol: Some(self.atol),
            rtol: Some(self.rtol),
            precision: self.precision,
            ..Default::default()
        };
        let mut g = |which: &[usize], x: &[f64]| {
            let which: Vec<usize> = which.iter().map(|&i| indices[i]).collect();
            let values = f(&which, x)?;
            Ok(values.into_iter().map(|v| Complex::new(v, 0.0)).collect())
        };
        tanhsinh(&mut g, a, &b, &options, None)
    }

    /// The terms up to some point added one by one, and the rest taken from the integral.
    fn bounded(&self, f: &mut Batch<'_, f64>, group: &[Term]) -> Result<Vec<Sum>> {
        let count = group.len();
        let indices: Vec<usize> = group.iter().map(|t| t.index).collect();
        let a: Vec<f64> = group.iter().map(|t| t.a).collect();
        let below = self.integrals(f, group, &a)?;
        let tolerance: Vec<f64> = below
            .iter()
            .map(|lb| {
                if lb.status == VALUE_ERROR {
                    f64::NAN
                } else if self.log {
                    logsumexp([real(self.atol), real(self.rtol + lb.integral.re)].into_iter()).re
                } else {
                    self.atol + self.rtol * lb.integral.re
                }
            })
            .collect();
        // Powers of two, up to the most terms.
        let powers = self.maxterms.checked_ilog2().unwrap_or(0);
        let tries: Vec<f64> = (0..powers)
            .map(|p| (1u64 << p) as f64)
            .chain([self.maxterms as f64])
            .map(|n| self.precision.round(n))
            .collect();
        let width = tries.len();
        let at = |shift: f64| {
            let tries = &tries;
            let round = move |x| self.precision.round(x);
            group
                .iter()
                .flat_map(move |t| {
                    tries
                        .iter()
                        .map(move |&n| round(t.a + n * t.step + shift * t.step))
                })
                .collect::<Vec<f64>>()
        };
        let here = crate::elementwise::evaluate(f, &indices, &at(0.0))?;
        // The terms must decrease.
        let next = crate::elementwise::evaluate(f, &indices, &at(1.0))?;
        let chosen: Vec<(usize, bool)> = (0..count)
            .map(|i| {
                let range = i * width..(i + 1) * width;
                let short = here[range.clone()]
                    .iter()
                    .zip(&next[range])
                    .filter(|&(&k, &k1)| k > tolerance[i] || k1 > k)
                    .count();
                (short.min(width - 1), short == width)
            })
            .collect();
        let mut split: Vec<f64> = group
            .iter()
            .zip(&chosen)
            .map(|(t, &(i, _))| self.precision.round(t.a + tries[i] * t.step))
            .collect();
        let heads: Vec<Term> = group
            .iter()
            .zip(&split)
            .map(|(&t, &k)| Term { b: k, ..t })
            .collect();
        let left = self.direct(f, &heads, false)?;
        let mut skip: Vec<bool> = below.iter().map(|lb| lb.status == VALUE_ERROR).collect();
        let mut status: Vec<i32> = below.iter().map(|lb| lb.status).collect();
        for i in 0..count {
            if left[i].0 == f64::INFINITY {
                skip[i] = true;
                status[i] = VALUE_ERROR;
            }
            if skip[i] {
                split[i] = f64::NAN;
            }
        }
        let right = self.integrals(f, group, &split)?;
        let ends: Vec<usize> = (0..count).filter(|&i| group[i].b.is_finite()).collect();
        let mut last = vec![self.zero(); count];
        if !ends.is_empty() {
            let which: Vec<usize> = ends.iter().map(|&i| group[i].index).collect();
            let b: Vec<f64> = ends.iter().map(|&i| group[i].b).collect();
            for (&i, v) in ends
                .iter()
                .zip(crate::elementwise::evaluate(f, &which, &b)?)
            {
                last[i] = v;
            }
        }
        Ok((0..count)
            .map(|i| {
                let (left, left_error, left_nfev) = left[i];
                let fk = here[i * width + chosen[i].0];
                let fb = last[i];
                let step = group[i].step;
                let r = &right[i];
                let (sum, error) = if self.log {
                    let s = [left, r.integral.re - step.ln(), fk - LN_2, fb - LN_2];
                    let e = [
                        real(left_error),
                        real(r.error - step.ln()),
                        real(fk - LN_2),
                        c64::new(fb - LN_2, PI),
                    ];
                    (
                        logsumexp(s.into_iter().map(real)).re,
                        logsumexp(e.into_iter()).re,
                    )
                } else {
                    (
                        left + r.integral.re / step + fk / 2.0 + fb / 2.0,
                        left_error + r.error / step + fk / 2.0 - fb / 2.0,
                    )
                };
                let mut status = if skip[i] { status[i] } else { r.status };
                if status == CONVERGED && chosen[i].1 {
                    status = -4;
                }
                let ends = usize::from(group[i].b.is_finite());
                Sum {
                    sum: self.precision.round(sum),
                    error: self.precision.round(error),
                    status,
                    nfev: left_nfev + r.nfev + 2 * width + ends + below[i].nfev,
                }
            })
            .collect())
    }
}

/// The sums of `f(x)` over `x = a[i], a[i] + step[i], ...` up to `b[i]`, either end of which may
/// be infinite. A sum of at most `maxterms` terms is added up; of a longer one the first terms
/// are, and the rest is taken from the integral, for which the terms must decrease. The
/// function is first called at `a`.
pub fn nsum(
    f: &mut Batch<'_, f64>,
    a: &[f64],
    b: &[f64],
    step: &[f64],
    options: &NsumOptions,
) -> Result<Vec<Sum>> {
    if a.len() != b.len() || a.len() != step.len() {
        return Err(Error::Value(
            "a, b and step must have the same length".into(),
        ));
    }
    let eps = options.precision.eps;
    let log = options.log;
    let series = Series {
        log,
        maxterms: options.maxterms,
        atol: options
            .atol
            .unwrap_or(if log { f64::NEG_INFINITY } else { 0.0 }),
        rtol: options
            .rtol
            .unwrap_or_else(|| if log { 0.5 * eps.ln() } else { eps.sqrt() }),
        precision: options.precision,
    };
    let all: Vec<usize> = (0..a.len()).collect();
    crate::elementwise::evaluate(f, &all, a)?;
    let zero = series.zero();
    let mut out = vec![
        Sum {
            sum: f64::NAN,
            error: f64::NAN,
            status: INPUT_ERROR,
            nfev: 1,
        };
        a.len()
    ];
    let (mut direct, mut above, mut below, mut both) = (vec![], vec![], vec![], vec![]);
    for index in 0..a.len() {
        let (a, mut b, step) = (a[index], b[index], step[index]);
        let valid = b >= a && step.is_finite() && step > 0.0;
        let terms = ((b - a) / step).floor();
        if terms.is_finite() {
            b = options.precision.round(a + terms * step);
        }
        let term = Term { index, a, b, step };
        if !valid {
            // The status of SciPy for limits or a step that are not allowed.
            out[index].status = -1;
            if b < a {
                out[index] = Sum {
                    sum: zero,
                    error: zero,
                    status: CONVERGED,
                    nfev: 1,
                };
            }
        } else if terms + 1.0 <= options.maxterms as f64 {
            direct.push(term);
        } else if a.is_finite() {
            above.push(term);
        } else if b.is_finite() {
            below.push(Term {
                a: -b,
                b: -a,
                ..term
            });
        } else {
            both.push(Term { a: 0.0, ..term });
        }
    }
    if !direct.is_empty() {
        for (t, (sum, error, nfev)) in direct.iter().zip(series.direct(f, &direct, true)?) {
            out[t.index] = Sum {
                sum,
                error,
                status: if sum.is_finite() {
                    CONVERGED
                } else {
                    VALUE_ERROR
                },
                nfev: 1 + nfev,
            };
        }
    }
    let mut take = |group: &[Term], sums: Vec<Sum>, calls: usize| {
        for (t, mut s) in group.iter().zip(sums) {
            s.nfev = 1 + calls * s.nfev;
            out[t.index] = s;
        }
    };
    if !above.is_empty() {
        let sums = series.bounded(f, &above)?;
        take(&above, sums, 1);
    }
    if !below.is_empty() {
        let mut mirrored = |which: &[usize], x: &[f64]| {
            let x: Vec<f64> = x.iter().map(|x| -x).collect();
            f(which, &x)
        };
        let sums = series.bounded(&mut mirrored, &below)?;
        take(&below, sums, 1);
    }
    if !both.is_empty() {
        // Both halves at once; the term at 0 is in each of them.
        let mut folded = |which: &[usize], x: &[f64]| {
            let right = f(which, x)?;
            let negated: Vec<f64> = x.iter().map(|x| -x).collect();
            let left = f(which, &negated)?;
            Ok(x.iter()
                .zip(right.into_iter().zip(left))
                .map(|(&x, (r, l))| match (log, x == 0.0) {
                    (true, zero) => {
                        let both = logsumexp([real(r), real(l)].into_iter()).re;
                        if zero { both - LN_2 } else { both }
                    }
                    (false, zero) => (r + l) * if zero { 0.5 } else { 1.0 },
                })
                .collect())
        };
        let sums = series.bounded(&mut folded, &both)?;
        take(&both, sums, 2);
    }
    Ok(out)
}
