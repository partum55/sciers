//! Adaptive integration over boxes, of functions whose values are arrays.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use faer::c64;
use numers::{Array, DType, Error, Result};

use super::quadpack::kronrod;
use super::{by, value};
use crate::field::{Field, lend, load, store};

/// The function at the points of some regions, `(points, dimensions)` for each. A value has the
/// points along its first axis.
pub type CubatureFn<'a> = &'a mut dyn FnMut(&[Array]) -> Result<Vec<Array>>;

/// The rule for each region.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CubatureRule {
    /// Gauss and Kronrod's with 21 points along each axis.
    #[default]
    GaussKronrod21,
    /// The same with 15 points.
    GaussKronrod15,
    /// Genz and Malik's of degree 7, with `2^n + 2 n^2 + 2 n + 1` points in `n > 1` dimensions.
    GenzMalik,
}

/// How [`cubature`] works.
#[derive(Clone, Debug)]
pub struct CubatureOptions {
    /// The rule.
    pub rule: CubatureRule,
    /// The error allowed as a part of each element of the integral.
    pub rtol: f64,
    /// The error allowed.
    pub atol: f64,
    /// The most regions that are divided, or no bound.
    pub max_subdivisions: Option<usize>,
    /// Points at which the function is not to be evaluated: regions meet there.
    pub points: Vec<Vec<f64>>,
}

impl Default for CubatureOptions {
    fn default() -> Self {
        CubatureOptions {
            rule: CubatureRule::default(),
            rtol: 1e-8,
            atol: 0.0,
            max_subdivisions: Some(10_000),
            points: Vec::new(),
        }
    }
}

/// A part of the box, in the variables `t` where the box is infinite: `x = (1 - |t|) / t` if it
/// is at both ends, else `x = a + (1 - t) / t` or `x = b - (1 - t) / t`.
#[derive(Clone, Debug)]
pub struct Region {
    /// The corner with the smallest coordinates.
    pub a: Array,
    /// That with the largest ones.
    pub b: Array,
    /// The integral over the region.
    pub estimate: Array,
    /// The error of that.
    pub error: Array,
}

/// The result of [`cubature`].
#[derive(Clone, Debug)]
pub struct Cubature {
    /// The integral.
    pub estimate: Array,
    /// The error of each element of it, estimated.
    pub error: Array,
    /// Whether the error is as small as asked for.
    pub converged: bool,
    /// How many regions were divided.
    pub subdivisions: usize,
    /// The regions.
    pub regions: Vec<Region>,
}

/// A region with its estimates; the largest is that with the largest error.
struct Part<T> {
    a: Vec<f64>,
    b: Vec<f64>,
    estimate: Vec<T>,
    error: Vec<f64>,
    largest: f64,
}

impl<T> Ord for Part<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.largest.total_cmp(&other.largest)
    }
}

impl<T> PartialOrd for Part<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> PartialEq for Part<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<T> Eq for Part<T> {}

/// How a variable `t` gives `x`.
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
    /// The point and by what the function is multiplied.
    fn point(self, t: f64) -> (f64, f64) {
        match self {
            Map::Same => (t, 1.0),
            Map::Half { start, sign } => (start + sign * (1.0 - t) / t, 1.0 / (t * t)),
            Map::Whole => ((1.0 - t.abs()) / t, 1.0 / (t * t)),
        }
    }

    fn back(self, x: f64) -> f64 {
        match self {
            Map::Same => x,
            Map::Half { start, sign } => 1.0 / (sign * (x - start) + 1.0),
            Map::Whole => f64::copysign(1.0, x) / (x.abs() + 1.0),
        }
    }
}

/// The points of a rule on `[-1, 1]^n`, one after the other, with the weights of it and by how
/// much those of a worse rule are less.
struct Nodes {
    x: Vec<f64>,
    weights: Vec<[f64; 2]>,
}

fn nodes(rule: CubatureRule, n: usize) -> Result<Nodes> {
    let large = || Error::Memory(format!("the rule has too many points in {n} dimensions."));
    let count = match rule {
        CubatureRule::GenzMalik if n < 2 => {
            return Err(value("Genz-Malik cubature is only defined for ndim >= 2"));
        }
        CubatureRule::GenzMalik => {
            let corners = u32::try_from(n).ok().and_then(|n| 2_usize.checked_pow(n));
            corners.and_then(|c| c.checked_add(2 * n * (n + 1) + 1))
        }
        _ => {
            let each: usize = if rule == CubatureRule::GaussKronrod21 {
                21
            } else {
                15
            };
            u32::try_from(n).ok().and_then(|n| each.checked_pow(n))
        }
    };
    let count = count.ok_or_else(large)?;
    let (mut x, mut weights) = (Vec::new(), Vec::new());
    x.try_reserve_exact(count.checked_mul(n).ok_or_else(large)?)
        .map_err(|_| large())?;
    weights.try_reserve_exact(count).map_err(|_| large())?;

    if rule != CubatureRule::GenzMalik {
        let line = kronrod(if rule == CubatureRule::GaussKronrod21 {
            21
        } else {
            15
        });
        for i in 0..count {
            // The digits of `i` say which point of the line each coordinate is.
            let (mut rest, mut w) = (i, [1.0, 1.0]);
            let start = x.len();
            for _ in 0..n {
                let [at, outer, inner] = line[rest % line.len()];
                rest /= line.len();
                x.push(at);
                w = [w[0] * outer, w[1] * inner];
            }
            x[start..].reverse();
            weights.push([w[0], w[0] - w[1]]);
        }
        return Ok(Nodes { x, weights });
    }
    let (near, far, corner) = (
        (9.0_f64 / 70.0).sqrt(),
        0.9_f64.sqrt(),
        (9.0_f64 / 19.0).sqrt(),
    );
    let (d, volume) = (n as f64, 2_f64.powi(n as i32));
    // The weights of the rules of degree 7 and 5.
    let centre = [
        volume * (12824.0 - 9120.0 * d + 400.0 * d * d) / 19683.0,
        volume * (729.0 - 950.0 * d + 50.0 * d * d) / 729.0,
    ];
    let on_near = [volume * 980.0 / 6561.0, volume * 245.0 / 486.0];
    let on_far = [
        volume * (1820.0 - 400.0 * d) / 19683.0,
        volume * (265.0 - 100.0 * d) / 1458.0,
    ];
    let on_pair = [volume * 200.0 / 19683.0, volume * 25.0 / 729.0];
    let mut add = |at: &[(usize, f64)], w: [f64; 2]| {
        let start = x.len();
        x.resize(start + n, 0.0);
        for &(i, v) in at {
            x[start + i] = v;
        }
        weights.push([w[0], w[0] - w[1]]);
    };
    add(&[], centre);
    for (length, w) in [(near, on_near), (far, on_far)] {
        for i in 0..n {
            add(&[(i, length)], w);
            add(&[(i, -length)], w);
        }
    }
    for i in 0..n {
        for j in 0..i {
            for (a, b) in [(far, far), (far, -far), (-far, far), (-far, -far)] {
                add(&[(i, a), (j, b)], on_pair);
            }
        }
    }
    let mut all: Vec<(usize, f64)> = (0..n).map(|i| (i, corner)).collect();
    for which in 0..1_usize << n {
        for (i, x) in &mut all {
            *x = if which >> *i & 1 == 1 {
                -corner
            } else {
                corner
            };
        }
        add(&all, [6859.0 / 19683.0, 0.0]);
    }
    Ok(Nodes { x, weights })
}

/// The `2^n` regions that a point divides one into, but for those without a volume.
fn split(a: &[f64], b: &[f64], at: &[f64]) -> Vec<(Vec<f64>, Vec<f64>)> {
    let mut parts = vec![(Vec::new(), Vec::new())];
    for ((&a, &b), &at) in a.iter().zip(b).zip(at) {
        let mut next = Vec::with_capacity(2 * parts.len());
        let whole = a == b;
        let sides = [(a, if whole { b } else { at }), (at, b)];
        for (low, high) in parts {
            // An axis without a length is not divided.
            let sides = sides[..if whole { 1 } else { 2 }].iter();
            for &(from, to) in sides.filter(|(from, to)| whole || from != to) {
                let (mut low, mut high): (Vec<f64>, Vec<f64>) = (low.clone(), high.clone());
                low.push(from);
                high.push(to);
                next.push((low, high));
            }
        }
        parts = next;
    }
    parts
}

struct Integrator<'a> {
    f: CubatureFn<'a>,
    maps: Vec<Map>,
    nodes: Nodes,
    dtype: DType,
    /// Of the values without the points.
    shape: Option<Vec<usize>>,
    complex: bool,
}

/// A region with the values at its points and what these are multiplied by.
type Values = (Vec<f64>, Vec<f64>, Array, Vec<f64>);

impl Integrator<'_> {
    /// The function on each region.
    fn fetch(&mut self, regions: Vec<(Vec<f64>, Vec<f64>)>) -> Result<Vec<Values>> {
        let n = self.maps.len();
        let count = self.nodes.weights.len();
        let (mut points, mut factors) = (Vec::new(), Vec::new());
        for (a, b) in &regions {
            let mut x = Vec::with_capacity(count * n);
            let mut factor = Vec::with_capacity(count);
            for at in self.nodes.x.chunks_exact(n) {
                let mut product = 1.0;
                for (i, at) in at.iter().enumerate() {
                    let t = (at + 1.0) * (0.5 * (b[i] - a[i])) + a[i];
                    let (point, by) = self.maps[i].point(t);
                    x.push(point);
                    product *= by;
                }
                factor.push(product);
            }
            points.push(store(x, &[count, n])?.astype(self.dtype)?);
            factors.push(factor);
        }
        let found = (self.f)(&points)?;
        if found.len() != regions.len() {
            return Err(value("the function must give one array for each region."));
        }
        let mut values = Vec::with_capacity(regions.len());
        for (((a, b), y), factor) in regions.into_iter().zip(found).zip(factors) {
            let shape = y.shape();
            if shape.first() != Some(&count) {
                return Err(value(format!(
                    "`f` must return an array with one value for each of the {count} points \
                     along its first axis, but its shape is {shape:?}."
                )));
            }
            let first = self.shape.get_or_insert_with(|| shape[1..].to_vec());
            if shape[1..] != first[..] {
                return Err(value("`f` must always return arrays of the same shape."));
            }
            self.complex |= y.dtype().is_complex();
            values.push((a, b, y, factor));
        }
        Ok(values)
    }

    /// The estimates from the values.
    fn part<T: Field>(&self, (a, b, y, factor): Values) -> Result<Part<T>> {
        let y = lend::<T>(&y, y.shape())?;
        let count = self.nodes.weights.len();
        let size = y.len() / count;
        let lengths = a.iter().zip(&b).map(|(a, b)| 0.5 * (b - a));
        let volume: f64 = lengths.product();
        let (mut estimate, mut change) = (vec![T::zero(); size], vec![T::zero(); size]);
        for (i, (&[w, less], factor)) in self.nodes.weights.iter().zip(factor).enumerate() {
            let (w, less) = (w * volume * factor, less * volume * factor);
            for ((e, c), &y) in estimate
                .iter_mut()
                .zip(&mut change)
                .zip(&y[i * size..][..size])
            {
                *e += by(y, w);
                *c += by(y, less);
            }
        }
        let error: Vec<f64> = change.iter().map(|x| x.modulus()).collect();
        Ok(Part {
            a,
            b,
            estimate,
            largest: largest(&error),
            error,
        })
    }
}

/// The largest number, or NaN if there is one.
fn largest(x: &[f64]) -> f64 {
    x.iter()
        .fold(0.0, |a, &b| if b > a || b.is_nan() { b } else { a })
}

/// `scipy.integrate.cubature`: the integral of a function over the box from `a` to `b`, by
/// dividing the regions with the largest errors at their middles. The error of each element of it
/// has to be small.
///
/// ```
/// use sciers::Array;
/// use sciers::integrate::{CubatureOptions, CubatureRule, cubature};
///
/// // exp(-x^2 - y^2) over the plane.
/// let mut f = |parts: &[Array]| {
///     let values = parts.iter().map(|x| {
///         let x = x.to_vec::<f64>().unwrap();
///         let y = x.chunks(2).map(|x| (-x[0] * x[0] - x[1] * x[1]).exp()).collect();
///         Array::from_vec(y, &[x.len() / 2])
///     });
///     values.collect()
/// };
/// let a = Array::from_vec(vec![f64::NEG_INFINITY; 2], &[2])?;
/// let b = Array::from_vec(vec![f64::INFINITY; 2], &[2])?;
/// let options = CubatureOptions { rule: CubatureRule::GaussKronrod15, ..Default::default() };
/// let r = cubature(&mut f, &a, &b, &options)?;
/// assert!(r.converged);
/// assert!((r.estimate.to_vec::<f64>().unwrap()[0] - std::f64::consts::PI).abs() < 1e-7);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn cubature(
    f: CubatureFn<'_>,
    a: &Array,
    b: &Array,
    options: &CubatureOptions,
) -> Result<Cubature> {
    if a.is_empty() || b.is_empty() {
        return Err(value("`a` and `b` must be nonempty"));
    }
    if a.ndim() != 1 || b.ndim() != 1 || a.len() != b.len() {
        return Err(value("`a` and `b` must be 1D arrays"));
    }
    // Single precision only if both ends have it.
    let single = |x: &Array| matches!(x.dtype(), DType::F16 | DType::F32);
    let dtype = match single(a) && single(b) {
        true => DType::F32,
        false => DType::F64,
    };
    let n = a.len();
    let (from, to): (Vec<f64>, Vec<f64>) = (load(a, &[n])?, load(b, &[n])?);
    if from.iter().chain(&to).any(|x| x.is_nan()) {
        return Err(value("the limits must not be NaN."));
    }
    let nodes = nodes(options.rule, n)?;
    let (mut a, mut b, mut maps) = (Vec::new(), Vec::new(), Vec::new());
    let mut sign = 1.0;
    for (&from, &to) in from.iter().zip(&to) {
        if from > to {
            sign = -sign;
        }
        let (low, high) = (from.min(to), from.max(to));
        let (map, low, high) = match (low.is_finite(), high.is_finite()) {
            (true, true) => (Map::Same, low, high),
            _ if low == high => (Map::Whole, 1.0, 1.0),
            (true, false) => (
                Map::Half {
                    start: low,
                    sign: 1.0,
                },
                0.0,
                1.0,
            ),
            (false, true) => (
                Map::Half {
                    start: high,
                    sign: -1.0,
                },
                0.0,
                1.0,
            ),
            _ => (Map::Whole, -1.0, 1.0),
        };
        maps.push(map);
        a.push(low);
        b.push(high);
    }

    let mut regions = vec![(a.clone(), b.clone())];
    // First where the map of a whole line has its singularity; the other axes are left alone.
    let middle = maps.iter().zip(&a).map(|(map, &a)| match map {
        Map::Whole => 0.0,
        _ => a,
    });
    let mut points: Vec<Vec<f64>> = vec![middle.collect()];
    for point in &options.points {
        if point.len() != n {
            return Err(value(
                "each point must have one coordinate for each dimension.",
            ));
        }
        let t = point.iter().zip(&maps).map(|(&x, map)| map.back(x));
        points.push(t.collect());
    }
    for point in points {
        let mut next = Vec::with_capacity(regions.len());
        for (a, b) in regions {
            let inside = |x: (&f64, (&f64, &f64))| x.1.0 <= x.0 && x.0 <= x.1.1;
            let strictly = |x: (&f64, (&f64, &f64))| x.1.0 < x.0 && x.0 < x.1.1;
            let pairs = || point.iter().zip(a.iter().zip(&b));
            match pairs().all(inside) && pairs().any(strictly) {
                true => next.extend(split(&a, &b, &point)),
                false => next.push((a, b)),
            }
        }
        regions = next;
    }

    let mut integrator = Integrator {
        f,
        maps,
        nodes,
        dtype,
        shape: None,
        complex: false,
    };
    let first = integrator.fetch(regions)?;
    if !integrator.complex
        && let Some(r) = run::<f64>(&mut integrator, first.clone(), sign, options)?
    {
        return Ok(r);
    }
    let r = run::<c64>(&mut integrator, first, sign, options)?;
    Ok(r.expect("complex numbers can hold all values"))
}

/// The integral as numbers `T`, or nothing if a value was complex and `T` is not.
fn run<T: Field>(
    integrator: &mut Integrator<'_>,
    first: Vec<Values>,
    sign: f64,
    options: &CubatureOptions,
) -> Result<Option<Cubature>> {
    let real = T::parts(0.0, 1.0) == T::zero();
    let shape = integrator.shape.clone().expect("there were values");
    let size = shape.iter().product();
    let (mut total, mut error) = (vec![T::zero(); size], vec![0.0; size]);
    let mut heap: BinaryHeap<Part<T>> = BinaryHeap::new();
    let add = |part: &Part<T>, sign: f64, total: &mut [T], error: &mut [f64]| {
        for (t, &x) in total.iter_mut().zip(&part.estimate) {
            *t += by(x, sign);
        }
        for (e, x) in error.iter_mut().zip(&part.error) {
            *e += sign * x;
        }
    };
    for values in first {
        let part = integrator.part(values)?;
        add(&part, 1.0, &mut total, &mut error);
        heap.push(part);
    }
    let mut subdivisions = 0;
    let converged = loop {
        let mut each = total.iter().zip(&error);
        if !each
            .clone()
            .all(|(t, e)| t.modulus().is_finite() && e.is_finite())
        {
            break false;
        }
        if each.all(|(t, &e)| e <= options.atol + options.rtol * t.modulus()) {
            break true;
        }
        if options
            .max_subdivisions
            .is_some_and(|most| subdivisions >= most)
        {
            break false;
        }
        let Some(worst) = heap.pop() else {
            break false;
        };
        let middle: Vec<f64> = worst
            .a
            .iter()
            .zip(&worst.b)
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let parts = split(&worst.a, &worst.b, &middle);
        if parts.len() < 2 {
            // It is as small as numbers let it be.
            heap.push(worst);
            break false;
        }
        add(&worst, -1.0, &mut total, &mut error);
        let found = integrator.fetch(parts)?;
        if real && integrator.complex {
            return Ok(None);
        }
        for values in found {
            let part = integrator.part(values)?;
            add(&part, 1.0, &mut total, &mut error);
            heap.push(part);
        }
        subdivisions += 1;
    };

    let dtype = match (integrator.dtype, real) {
        (DType::F32, false) => DType::C64,
        (dtype, true) => dtype,
        _ => DType::C128,
    };
    let numbers = |x: Vec<f64>, shape: &[usize]| store(x, shape)?.astype(integrator.dtype);
    let n = integrator.maps.len();
    let regions = heap.into_sorted_vec().into_iter().rev().map(|part| {
        Ok(Region {
            a: numbers(part.a, &[n])?,
            b: numbers(part.b, &[n])?,
            estimate: store(part.estimate, &shape)?.astype(dtype)?,
            error: numbers(part.error, &shape)?,
        })
    });
    Ok(Some(Cubature {
        regions: regions.collect::<Result<_>>()?,
        estimate: store(total.into_iter().map(|x| by(x, sign)).collect(), &shape)?.astype(dtype)?,
        error: numbers(error, &shape)?,
        converged,
        subdivisions,
    }))
}
