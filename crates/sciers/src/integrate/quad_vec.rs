//! Adaptive integration of functions whose values are arrays.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

use faer::c64;
use numers::{Array, Result};

use super::quadpack::kronrod;
use super::{by, value};
use crate::field::{Field, load, store};

const EPS: f64 = f64::EPSILON;

/// The function at some points, each value an array of the same shape.
pub type VecFn<'a> = &'a mut dyn FnMut(&[f64]) -> Result<Vec<Array>>;

/// How [`quad_vec`] measures arrays.
pub enum Norm<'a> {
    /// The root of the sum of the squares.
    Two,
    /// The largest magnitude.
    Max,
    /// Another one.
    Own(&'a mut dyn FnMut(&Array) -> Result<f64>),
}

/// The rule for each interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VecRule {
    /// Gauss and Kronrod's with 21 points.
    GaussKronrod21,
    /// The same with 15 points.
    GaussKronrod15,
    /// The trapezoidal rule on both halves.
    Trapezoid,
}

/// How [`quad_vec`] works.
pub struct QuadVecOptions<'a> {
    /// The error allowed.
    pub epsabs: f64,
    /// The same as a part of the integral.
    pub epsrel: f64,
    /// The norm for errors and integrals.
    pub norm: Norm<'a>,
    /// The most intervals.
    pub limit: usize,
    /// Points where the function is not smooth.
    pub points: Vec<f64>,
    /// The rule; if not given, that with 21 points, and with 15 for infinite intervals.
    pub rule: Option<VecRule>,
    /// The most bytes of integrals to remember. Others are computed again.
    pub cache_size: f64,
    /// How many intervals are given to the function at once.
    pub batch: usize,
}

impl Default for QuadVecOptions<'_> {
    fn default() -> Self {
        QuadVecOptions {
            epsabs: 1e-200,
            epsrel: 1e-8,
            norm: Norm::Two,
            limit: 10_000,
            points: Vec::new(),
            rule: None,
            cache_size: 100e6,
            batch: 1,
        }
    }
}

/// How [`quad_vec`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VecStatus {
    /// With an error below what was allowed.
    Converged,
    /// With the most intervals.
    Limit,
    /// The error is as small as rounding lets it get.
    Roundoff,
    /// The integral of something is not finite.
    NotFinite,
}

/// The result of [`quad_vec`].
#[derive(Clone, Debug)]
pub struct QuadVec {
    /// The integral.
    pub value: Array,
    /// The norm of its error, estimated.
    pub error: f64,
    /// Calls of the function.
    pub neval: usize,
    /// How it ended.
    pub status: VecStatus,
    /// The intervals, of `t` if the integral is infinite: `x = a + (1 - t) / t`, or for both ends
    /// `(1 - |t|) / t`.
    pub intervals: Vec<(f64, f64)>,
    /// The integral over each, along the first axis; NaN for those that were not remembered.
    pub integrals: Array,
    /// The error of each.
    pub errors: Vec<f64>,
}

/// An interval with its error, in the order of a queue: first those with a large error.
struct Interval {
    a: f64,
    b: f64,
    error: f64,
    id: usize,
}

impl Ord for Interval {
    fn cmp(&self, other: &Self) -> Ordering {
        let ends = other.a.total_cmp(&self.a).then(other.b.total_cmp(&self.b));
        self.error.total_cmp(&other.error).then(ends)
    }
}

impl PartialOrd for Interval {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Interval {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Interval {}

/// The integrals that are remembered, the oldest of which are forgotten first.
struct Memory<T> {
    held: HashMap<usize, Vec<T>>,
    order: VecDeque<usize>,
    most: usize,
}

impl<T> Memory<T> {
    fn insert(&mut self, id: usize, x: Vec<T>) {
        self.held.insert(id, x);
        self.order.push_back(id);
        while self.held.len() > self.most {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            self.held.remove(&old);
        }
    }
}

/// How `t` in the interval of integration gives `x`.
#[derive(Clone, Copy)]
enum Map {
    Same,
    /// `start + sign (1 - t) / t`.
    Half {
        start: f64,
        sign: f64,
    },
    /// `(1 - |t|) / t`.
    Whole,
}

impl Map {
    /// The point, and what the function is multiplied by twice; nothing where that overflows.
    fn point(self, t: f64) -> Option<(f64, f64)> {
        if matches!(self, Map::Same) {
            return Some((t, 1.0));
        }
        if t.abs() < f64::MIN_POSITIVE.sqrt() {
            return None;
        }
        Some(match self {
            Map::Half { start, sign } => (start + sign * (1.0 - t) / t, 1.0 / t),
            _ => ((1.0 - t.abs()) / t, 1.0 / t),
        })
    }

    fn back(self, x: f64) -> f64 {
        match self {
            Map::Same => x,
            Map::Half { start, sign } => 1.0 / (sign * (x - start) + 1.0),
            Map::Whole => f64::copysign(1.0, x) / (x.abs() + 1.0),
        }
    }
}

/// The integral over an interval, the norm of its error, and that from rounding.
struct Estimate<T> {
    value: Vec<T>,
    error: f64,
    rounding: f64,
}

struct Integrator<'a, 'b> {
    f: VecFn<'a>,
    norm: Norm<'b>,
    rule: VecRule,
    map: Map,
    /// Of the values, once there is one.
    shape: Vec<usize>,
    /// Whether one was complex.
    complex: bool,
    neval: usize,
}

impl Integrator<'_, '_> {
    /// The values at each `t` and what they are multiplied by twice, or nothing where that
    /// overflows.
    fn fetch(&mut self, ts: &[f64]) -> Result<Vec<Option<(Array, f64)>>> {
        let at: Vec<_> = ts.iter().map(|&t| self.map.point(t)).collect();
        let xs: Vec<f64> = at.iter().flatten().map(|&(x, _)| x).collect();
        self.neval += xs.len();
        let found = (self.f)(&xs)?;
        if found.len() != xs.len() {
            return Err(value("the function must give one array for each point."));
        }
        self.complex |= found.iter().any(|y| y.dtype().is_complex());
        let mut found = found.into_iter();
        let pairs = at
            .into_iter()
            .map(|at| at.and_then(|(_, over)| Some((found.next()?, over))));
        Ok(pairs.collect())
    }

    /// The values as lists.
    fn lists<T: Field>(&self, found: Vec<Option<(Array, f64)>>) -> Result<Vec<Vec<T>>> {
        let size: usize = self.shape.iter().product();
        let lists = found.into_iter().map(|found| {
            let Some((y, over)) = found else {
                return Ok(vec![T::zero(); size]);
            };
            let y = load::<T>(&y, &self.shape)?;
            Ok(match over {
                1.0 => y,
                _ => y.into_iter().map(|y| by(by(y, over), over)).collect(),
            })
        });
        lists.collect()
    }

    fn norm<T: Field>(&mut self, x: Vec<T>) -> Result<f64> {
        Ok(match &mut self.norm {
            // As Python's `max`, but a NaN stays.
            Norm::Max => x
                .iter()
                .map(|x| x.modulus())
                .fold(0.0, |a, b| if b > a || b.is_nan() { b } else { a }),
            Norm::Two => match x.as_slice() {
                [x] => x.modulus(),
                _ => {
                    let squares = x.iter().map(|x| x.re().powi(2) + x.im().powi(2));
                    squares.sum::<f64>().sqrt()
                }
            },
            Norm::Own(norm) => norm(&store(x, &self.shape)?)?,
        })
    }

    /// The points of the rule on an interval.
    fn points(&self, a: f64, b: f64, nodes: &[[f64; 3]]) -> Vec<f64> {
        match self.rule {
            VecRule::Trapezoid => vec![a, 0.5 * (a + b), b],
            _ => {
                let (centre, half) = (0.5 * (a + b), 0.5 * (b - a));
                nodes.iter().map(|x| centre + half * x[0]).collect()
            }
        }
    }

    /// The estimate from the values at these points.
    fn estimate<T: Field>(
        &mut self,
        a: f64,
        b: f64,
        nodes: &[[f64; 3]],
        values: &[Vec<T>],
    ) -> Result<Estimate<T>> {
        let half = 0.5 * (b - a);
        if self.rule == VecRule::Trapezoid {
            let [f1, f3, f2] = values else {
                unreachable!("there are three points")
            };
            let ends: Vec<T> = f1.iter().zip(f2).map(|(&x, &y)| x + y).collect();
            let fine = ends.iter().zip(f3);
            let fine: Vec<T> = fine
                .map(|(&e, &m)| by(e + by(m, 2.0), 0.5 * half))
                .collect();
            let change = ends.iter().zip(&fine).map(|(&e, &s)| by(e, half) - s);
            let error = self.norm(change.collect())? / 3.0;
            let sizes = self.norm(f1.clone())? + 2.0 * self.norm(f3.clone())?;
            let sizes = sizes + self.norm(f2.clone())?;
            return Ok(Estimate {
                value: fine,
                error,
                rounding: 0.5 * half.abs() * sizes * 2e-16,
            });
        }
        let size = values[0].len();
        let (mut outer, mut inner) = (vec![T::zero(); size], vec![T::zero(); size]);
        let mut magnitude = vec![0.0; size];
        for (&[_, w, w_inner], y) in nodes.iter().zip(values) {
            for (((o, i), m), &y) in outer.iter_mut().zip(&mut inner).zip(&mut magnitude).zip(y) {
                *o += by(y, w);
                *m += w * y.modulus();
                if w_inner != 0.0 {
                    *i += by(y, w_inner);
                }
            }
        }
        let mut spread = vec![0.0; size];
        for (&[_, w, _], y) in nodes.iter().zip(values) {
            for ((s, &o), &y) in spread.iter_mut().zip(&outer).zip(y) {
                *s += w * (y - by(o, 0.5)).modulus();
            }
        }
        let real = |x: Vec<f64>, r: f64| x.into_iter().map(|x| T::parts(x * r, 0.0)).collect();
        let change = outer.iter().zip(&inner).map(|(&o, &i)| by(o - i, half));
        let mut error = self.norm(change.collect())?;
        let spread = self.norm::<T>(real(spread, half))?;
        if spread != 0.0 && error != 0.0 {
            error = spread * (200.0 * error / spread).powf(1.5).min(1.0);
        }
        let rounding = self.norm::<T>(real(magnitude, 50.0 * EPS * half))?;
        if rounding > f64::MIN_POSITIVE {
            error = error.max(rounding);
        }
        Ok(Estimate {
            value: outer.into_iter().map(|o| by(o, half)).collect(),
            error,
            rounding,
        })
    }
}

/// `scipy.integrate.quad_vec`: the integral from `a` to `b` of a function whose values are arrays,
/// by halving the intervals with the largest errors. Its magnitude is measured by one norm.
///
/// ```
/// use sciers::Array;
/// use sciers::integrate::{VecStatus, quad_vec};
///
/// // The integrals of x and of x^2.
/// let mut f = |x: &[f64]| x.iter().map(|x| Array::from_vec(vec![*x, x * x], &[2])).collect();
/// let r = quad_vec(&mut f, 0.0, 3.0, Default::default())?;
/// assert_eq!(r.status, VecStatus::Converged);
/// let y = r.value.to_vec::<f64>().unwrap();
/// assert!((y[0] - 4.5).abs() < 1e-12 && (y[1] - 9.0).abs() < 1e-12);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn quad_vec(f: VecFn<'_>, a: f64, b: f64, options: QuadVecOptions<'_>) -> Result<QuadVec> {
    if a.is_nan() || b.is_nan() {
        return Err(value(format!("invalid integration bounds a={a}, b={b}")));
    }
    // The interval of `t`, and the sign of the integral.
    let half = |start: f64, end: f64| Map::Half {
        start,
        sign: end.signum(),
    };
    let (map, from, to, sign) = match (a.is_infinite(), b.is_infinite()) {
        (false, false) => (Map::Same, a, b, 1.0),
        (false, true) => (half(a, b), 0.0, 1.0, b.signum()),
        (true, false) => (half(b, a), 0.0, 1.0, -a.signum()),
        _ if a == b => (Map::Whole, 1.0, 1.0, 1.0),
        _ => (Map::Whole, -1.0, 1.0, b.signum()),
    };
    let finite = matches!(map, Map::Same);
    let rule = options.rule.unwrap_or(match finite {
        true => VecRule::GaussKronrod21,
        false => VecRule::GaussKronrod15,
    });
    let nodes = match rule {
        VecRule::Trapezoid => Vec::new(),
        VecRule::GaussKronrod21 => kronrod(21),
        VecRule::GaussKronrod15 => kronrod(15),
    };

    let mut ends = vec![from];
    let mut points: Vec<f64> = options.points.iter().map(|&x| map.back(x)).collect();
    if matches!(map, Map::Whole) {
        points.push(0.0);
    }
    points.retain(|&t| from.min(to) < t && t < from.max(to));
    points.sort_by(f64::total_cmp);
    points.dedup();
    if to < from {
        points.reverse();
    }
    ends.extend(points);
    ends.push(to);

    let mut integrator = Integrator {
        f,
        norm: options.norm,
        rule,
        map,
        shape: Vec::new(),
        complex: false,
        neval: 0,
    };
    // The first values say what the shape and the type are.
    let first = integrator.points(ends[0], ends[1], &nodes);
    let first = integrator.fetch(&first)?;
    if let Some((y, _)) = first.iter().flatten().next() {
        integrator.shape = y.shape().to_vec();
    }
    let settings = Settings {
        epsabs: options.epsabs,
        epsrel: options.epsrel,
        limit: options.limit,
        cache_size: options.cache_size,
        batch: options.batch.max(1),
        sign,
    };
    if !integrator.complex
        && let Some(r) = run::<f64>(&mut integrator, first.clone(), &ends, &nodes, &settings)?
    {
        return Ok(r);
    }
    let r = run::<c64>(&mut integrator, first, &ends, &nodes, &settings)?;
    Ok(r.expect("complex numbers can hold all values"))
}

struct Settings {
    epsabs: f64,
    epsrel: f64,
    limit: usize,
    cache_size: f64,
    batch: usize,
    sign: f64,
}

/// The integral as numbers `T`, or nothing if a value was complex and `T` is not. `first` are the
/// values for the first interval.
fn run<T: Field>(
    integrator: &mut Integrator<'_, '_>,
    first: Vec<Option<(Array, f64)>>,
    ends: &[f64],
    nodes: &[[f64; 3]],
    settings: &Settings,
) -> Result<Option<QuadVec>> {
    let real = T::parts(0.0, 1.0) == T::zero();
    let size: usize = integrator.shape.iter().product();
    let width = size * if real { 8 } else { 16 } + 100;
    let mut memory = Memory {
        held: HashMap::new(),
        order: VecDeque::new(),
        most: (settings.cache_size / width as f64) as usize,
    };
    let mut intervals = BinaryHeap::new();
    let mut ids = 0..;
    let mut keep = |a, b, error, x: Vec<T>, memory: &mut Memory<T>, heap: &mut BinaryHeap<_>| {
        let id = ids.next().expect("without end");
        memory.insert(id, x);
        heap.push(Interval { a, b, error, id });
    };

    let mut total = vec![T::zero(); size];
    let (mut error, mut rounding) = (0.0, 0.0);
    let mut first = Some(first);
    for w in ends.windows(2) {
        let found = match first.take() {
            Some(found) => found,
            None => integrator.fetch(&integrator.points(w[0], w[1], nodes))?,
        };
        if real && integrator.complex {
            return Ok(None);
        }
        let values = integrator.lists::<T>(found)?;
        let e = integrator.estimate(w[0], w[1], nodes, &values)?;
        total.iter_mut().zip(&e.value).for_each(|(t, &x)| *t += x);
        error += e.error;
        rounding += e.rounding;
        keep(w[0], w[1], e.error, e.value, &mut memory, &mut intervals);
    }

    let mut status = VecStatus::Limit;
    'all: while !intervals.is_empty() && intervals.len() < settings.limit {
        let size = integrator.norm(total.clone())?;
        let tol = settings.epsabs.max(settings.epsrel * size);
        // Several at a time, until those left matter no more.
        let mut chosen = Vec::new();
        let mut sum = 0.0;
        while chosen.len() < 128 && (chosen.is_empty() || sum <= error - tol / 8.0) {
            let Some(next) = intervals.pop() else {
                break;
            };
            sum += next.error;
            chosen.push(next);
        }
        for some in chosen.chunks(settings.batch) {
            let mut points = Vec::new();
            for i in some {
                let c = 0.5 * (i.a + i.b);
                let known = memory.held.contains_key(&i.id);
                let left = integrator.points(i.a, c, nodes);
                let right = integrator.points(c, i.b, nodes);
                if integrator.rule == VecRule::Trapezoid {
                    // The two halves have a point in common, and the points of the whole.
                    points.extend_from_slice(&left);
                    points.extend_from_slice(&right[1..]);
                } else {
                    points.extend(left.into_iter().chain(right));
                    if !known {
                        points.extend(integrator.points(i.a, i.b, nodes));
                    }
                }
            }
            let found = integrator.fetch(&points)?;
            if real && integrator.complex {
                return Ok(None);
            }
            let mut values = integrator.lists::<T>(found)?.into_iter();
            for i in some {
                let c = 0.5 * (i.a + i.b);
                let held = memory.held.remove(&i.id);
                let (left, right, whole): (Vec<_>, Vec<_>, Option<Vec<_>>);
                if integrator.rule == VecRule::Trapezoid {
                    let five: Vec<Vec<T>> = values.by_ref().take(5).collect();
                    left = five[..3].to_vec();
                    right = five[2..].to_vec();
                    whole = Some(vec![five[0].clone(), five[2].clone(), five[4].clone()]);
                } else {
                    let n = nodes.len();
                    left = values.by_ref().take(n).collect();
                    right = values.by_ref().take(n).collect();
                    whole = held.is_none().then(|| values.by_ref().take(n).collect());
                }
                let old = match (held, whole) {
                    (Some(old), _) => old,
                    (_, Some(whole)) => integrator.estimate(i.a, i.b, nodes, &whole)?.value,
                    _ => unreachable!("computed if not held"),
                };
                let left = integrator.estimate(i.a, c, nodes, &left)?;
                let right = integrator.estimate(c, i.b, nodes, &right)?;
                for ((t, &old), (&l, &r)) in total
                    .iter_mut()
                    .zip(&old)
                    .zip(left.value.iter().zip(&right.value))
                {
                    *t += l + r - old;
                }
                error += left.error + right.error - i.error;
                rounding += left.rounding + right.rounding;
                keep(i.a, c, left.error, left.value, &mut memory, &mut intervals);
                keep(
                    c,
                    i.b,
                    right.error,
                    right.value,
                    &mut memory,
                    &mut intervals,
                );
            }
        }
        if intervals.len() >= 2 {
            let size = integrator.norm(total.clone())?;
            let tol = settings.epsabs.max(settings.epsrel * size);
            status = if error <= tol / 8.0 {
                VecStatus::Converged
            } else if error < rounding {
                VecStatus::Roundoff
            } else {
                VecStatus::Limit
            };
            if status != VecStatus::Limit {
                break 'all;
            }
        }
        if !(error.is_finite() && rounding.is_finite()) {
            status = VecStatus::NotFinite;
            break;
        }
    }

    let intervals = intervals.into_sorted_vec();
    let mut integrals = Vec::with_capacity(intervals.len() * size);
    for i in intervals.iter().rev() {
        match memory.held.remove(&i.id) {
            Some(x) => integrals.extend(x),
            None => integrals.resize(integrals.len() + size, T::parts(f64::NAN, 0.0)),
        }
    }
    let shape = &integrator.shape;
    let shapes: Vec<usize> = [intervals.len()].iter().chain(shape).copied().collect();
    Ok(Some(QuadVec {
        value: store(
            total.into_iter().map(|x| by(x, settings.sign)).collect(),
            shape,
        )?,
        error: error + rounding,
        neval: integrator.neval,
        status,
        intervals: intervals.iter().rev().map(|i| (i.a, i.b)).collect(),
        integrals: store(integrals, &shapes)?,
        errors: intervals.iter().rev().map(|i| i.error).collect(),
    }))
}
