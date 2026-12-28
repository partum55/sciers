//! Splines as sums of B-splines.

use faer::MatMut;
use numers::{Array, Error, Result};

use super::ppoly::roots;
use super::ring::length;
use super::{
    Extrapolate, Rows, is_complex, modulo, reals, scale, value, vector, with_number, zeros,
};
use crate::field::{Field, load, store};
use crate::linalg::Trans;
use crate::linalg::factor::BandLu;
use crate::sparse::Compressed;

/// A spline of degree `k` with the knots `t` and the coefficients `c`, one for each of the
/// `len(t) - k - 1` B-splines along the first axis (`scipy.interpolate.BSpline`). Further
/// coefficients are allowed and do nothing.
#[derive(Clone, Debug)]
pub struct BSpline {
    /// The knots, in ascending order.
    pub t: Vec<f64>,
    /// The coefficients.
    pub c: Array,
    /// The degree.
    pub k: usize,
}

/// Derivatives given at one end of the data.
#[derive(Clone, Debug)]
pub struct Derivatives {
    /// Which derivatives.
    pub orders: Vec<usize>,
    /// Their values, along the first axis.
    pub values: Array,
}

impl Derivatives {
    /// No derivatives.
    pub fn none() -> Self {
        Derivatives {
            orders: Vec::new(),
            values: Array::from_vec(Vec::<f64>::new(), &[0]).expect("no elements"),
        }
    }
}

/// The interval of knots that `x` lies in, among those between `t[k]` and `t[-k-1]`. Points outside
/// belong to the nearest one if they may.
pub(super) fn find(t: &[f64], k: usize, x: f64, extrapolate: bool) -> Option<usize> {
    let n = t.len() - k - 1;
    if x.is_nan() || (!extrapolate && (x < t[k] || x > t[n])) {
        return None;
    }
    Some(k + t[k + 1..n].partition_point(|&t| t <= x))
}

/// The derivatives of order `nu` at `x` of the `k + 1` B-splines that are not 0 in `interval`: the
/// first is number `interval - k`.
pub(super) fn basis(t: &[f64], k: usize, x: f64, interval: usize, nu: usize, h: &mut Vec<f64>) {
    h.clear();
    h.resize(k + 1, 0.0);
    if nu > k {
        return;
    }
    h[0] = 1.0;
    for j in 1..=k {
        // The B-splines of degree j from those of degree j - 1, or their derivatives.
        let mut before = std::mem::take(&mut h[0]);
        for n in 1..=j {
            let (to, from) = (t[interval + n], t[interval + n - j]);
            let old = std::mem::replace(&mut h[n], 0.0);
            if to != from {
                let w = before / (to - from);
                if j <= k - nu {
                    h[n - 1] += w * (to - x);
                    h[n] = w * (x - from);
                } else {
                    let w = w * j as f64;
                    h[n - 1] -= w;
                    h[n] = w;
                }
            }
            before = old;
        }
    }
}

impl BSpline {
    /// Checks that the knots and the coefficients make a spline.
    pub fn new(t: &Array, c: Array, k: usize) -> Result<Self> {
        if t.ndim() != 1 {
            return Err(value("Knot vector must be one-dimensional."));
        }
        let t = reals(t)?;
        if t.len() < 2 * k + 2 {
            return Err(value(format!(
                "Need at least {} knots for degree {k}",
                2 * k + 2
            )));
        }
        let n = t.len() - k - 1;
        if t.windows(2).any(|p| p[1] < p[0]) {
            return Err(value("Knots must be in a non-decreasing order."));
        }
        if t[k..=n].windows(2).all(|p| p[0] == p[1]) {
            return Err(value("Need at least two internal knots."));
        }
        if !t.iter().all(|t| t.is_finite()) {
            return Err(value("Knots should not have nans or infs."));
        }
        match c.shape().first() {
            None => Err(value("Coefficients must be at least 1-dimensional.")),
            Some(&rows) if rows < n => {
                Err(value("Knots, coefficients and degree are inconsistent."))
            }
            _ => Ok(BSpline { t, c, k }),
        }
    }

    /// The first and the last point between which the spline is not extrapolated.
    pub fn domain(&self) -> (f64, f64) {
        (self.t[self.k], self.t[self.t.len() - self.k - 1])
    }

    /// That there are enough knots and coefficients to compute with.
    fn check(&self) -> Result<()> {
        let n = self.t.len().saturating_sub(self.k + 1);
        match n > self.k && self.c.shape().first().is_some_and(|&rows| rows >= n) {
            true => Ok(()),
            false => Err(value("Knots, coefficients and degree are inconsistent.")),
        }
    }

    /// The derivative of order `nu` at `at`, of shape `at.shape + c.shape[1:]`.
    pub fn evaluate(&self, at: &Array, nu: usize, extrapolate: Extrapolate) -> Result<Array> {
        self.check()?;
        let (from, to) = self.domain();
        let mut points = reals(at)?;
        if extrapolate == Extrapolate::Periodic {
            for x in &mut points {
                *x = from + modulo(*x - from, to - from);
            }
        }
        let shape = [at.shape(), &self.c.shape()[1..]].concat();
        with_number!(is_complex(&self.c)?, T => {
            let c = Rows::<T>::load(&self.c)?;
            let mut out = Rows::<T>::zeros(points.len(), c.width);
            let mut h = Vec::new();
            for (row, &x) in points.iter().enumerate() {
                let Some(i) = find(&self.t, self.k, x, extrapolate == Extrapolate::Yes) else {
                    out.row_mut(row).fill(<T as Field>::parts(f64::NAN, 0.0));
                    continue;
                };
                basis(&self.t, self.k, x, i, nu, &mut h);
                let out = out.row_mut(row);
                for (a, &h) in h.iter().enumerate() {
                    for (out, &c) in out.iter_mut().zip(c.row(i - self.k + a)) {
                        *out += scale(c, h);
                    }
                }
            }
            store(out.data, &shape)
        })
    }

    /// The coefficients, with zeros for as many as there are knots.
    fn padded<T: Field>(&self) -> Result<Rows<T>> {
        self.check()?;
        let mut c = Rows::<T>::load(&self.c)?;
        c.data.resize(self.t.len() * c.width, T::zero());
        Ok(c)
    }

    fn with<T: Field>(&self, t: Vec<f64>, c: Rows<T>, k: usize) -> Result<BSpline> {
        let shape = [&[t.len()], &self.c.shape()[1..]].concat();
        Ok(BSpline {
            t,
            c: store(c.data, &shape)?,
            k,
        })
    }

    /// The spline that is the derivative of order `nu`.
    pub fn derivative(&self, nu: usize) -> Result<BSpline> {
        if nu > self.k {
            return Err(value(format!(
                "Order of derivative (n = {nu}) must be <= order of spline (k = {})",
                self.k
            )));
        }
        with_number!(is_complex(&self.c)?, T => {
            let (mut t, mut c, mut k) = (self.t.clone(), self.padded::<T>()?, self.k);
            for _ in 0..nu {
                let mut d = Rows::<T>::zeros(t.len() - 2, c.width);
                for i in 0..t.len() - k - 2 {
                    let dt = t[i + k + 1] - t[i + 1];
                    if dt == 0.0 {
                        return Err(value(format!(
                            "The spline has internal repeated knots and is not differentiable {nu} times"
                        )));
                    }
                    d.set(i, |j| scale(c.row(i + 1)[j] - c.row(i)[j], k as f64 / dt));
                }
                (t, c, k) = (t[1..t.len() - 1].to_vec(), d, k - 1);
            }
            self.with(t, c, k)
        })
    }

    /// The antiderivative of order `nu` that is 0 at the first knot.
    pub fn antiderivative(&self, nu: usize) -> Result<BSpline> {
        with_number!(is_complex(&self.c)?, T => {
            let (mut t, mut c, mut k) = (self.t.clone(), self.padded::<T>()?, self.k);
            for _ in 0..nu {
                let n = t.len();
                let mut d = Rows::<T>::zeros(n + 2, c.width);
                for i in 0..n - k - 1 {
                    let by = (t[i + k + 1] - t[i]) / (k + 1) as f64;
                    for j in 0..c.width {
                        d.row_mut(i + 1)[j] = d.row(i)[j] + scale(c.row(i)[j], by);
                    }
                }
                let last = d.row(n - k - 1).to_vec();
                for i in n - k..n + 2 {
                    d.set(i, |j| last[j]);
                }
                t.insert(0, t[0]);
                t.push(t[n]);
                (c, k) = (d, k + 1);
            }
            self.with(t, c, k)
        })
    }

    /// The integral from `a` to `b`, of shape `c.shape[1:]`.
    pub fn integrate(&self, a: f64, b: f64, extrapolate: Extrapolate) -> Result<Array> {
        self.check()?;
        let (from, to) = self.domain();
        let (a, b, sign) = if b < a { (b, a, -1.0) } else { (a, b, 1.0) };
        // Pairs of ends, and how often each counts.
        let mut ends = Vec::new();
        match extrapolate {
            Extrapolate::Yes => ends.push((a, b, 1.0)),
            Extrapolate::No => ends.push((a.max(from).min(to), b.max(from).min(to), 1.0)),
            Extrapolate::Periodic => {
                let period = to - from;
                let (periods, left) = (((b - a) / period).floor(), modulo(b - a, period));
                if periods > 0.0 {
                    ends.push((from, to, periods));
                }
                let a = from + modulo(a - from, period);
                if a + left <= to {
                    ends.push((a, a + left, 1.0));
                } else {
                    ends.push((a, to, 1.0));
                    ends.push((from, from + a + left - to, 1.0));
                }
            }
        }
        with_number!(is_complex(&self.c)?, T => {
            let c = Rows::<T>::load(&self.c)?;
            let mut out = vec![<T as Field>::zero(); c.width];
            for (a, b, times) in ends {
                self.add_integral(&c, a, b, sign * times, &mut out);
            }
            store(out, &self.c.shape()[1..])
        })
    }

    /// Adds `times` the integral from `a` to `b >= a`: the difference of the antiderivative that is 0 where the first
    /// B-spline at `a` starts, so that only the coefficients between the two points count.
    fn add_integral<T: Field>(&self, c: &Rows<T>, a: f64, b: f64, times: f64, out: &mut [T]) {
        let k = self.k;
        // The knots of the antiderivative, which has the degree k + 1.
        let t = [&self.t[..1], &self.t, &self.t[self.t.len() - 1..]].concat();
        let ends = (find(&t, k + 1, a, true), find(&t, k + 1, b, true));
        let (Some(first), Some(last)) = ends else {
            return out.fill(T::parts(f64::NAN, 0.0));
        };
        let (mut from, mut to) = (Vec::new(), Vec::new());
        basis(&t, k + 1, a, first, 0, &mut from);
        basis(&t, k + 1, b, last, 0, &mut to);
        let start = first - k - 1;
        for (j, out) in out.iter_mut().enumerate() {
            // The coefficients of the antiderivative, from number `start` on.
            let mut d = T::zero();
            let (mut low, mut high) = (T::zero(), T::zero());
            for i in start..=last {
                if i > start {
                    // The B-spline i - 1 of degree k.
                    let by = (t[i + k + 1] - t[i]) / (k + 1) as f64;
                    d += scale(c.row(i - 1)[j], by);
                }
                if let Some(&h) = from.get(i - start) {
                    low += scale(d, h);
                }
                if let Some(&h) = (i + k + 1).checked_sub(last).and_then(|at| to.get(at)) {
                    high += scale(d, h);
                }
            }
            *out += scale(high - low, times);
        }
    }

    /// The derivatives of all orders from 0 to `k` at points on one axis, a row for each point. The coefficients are on
    /// one axis.
    pub fn all_derivatives(&self, at: &Array) -> Result<Array> {
        self.check()?;
        let (points, k) = (reals(at)?, self.k);
        with_number!(is_complex(&self.c)?, T => {
            let c = Rows::<T>::load(&self.c)?.data;
            let mut out = Vec::with_capacity(points.len() * (k + 1));
            for &x in &points {
                match find(&self.t, k, x, true) {
                    Some(i) => out.extend((0..=k).map(|nu| self.value(&c, x, i, nu))),
                    None => out.resize(out.len() + k + 1, <T as Field>::parts(f64::NAN, 0.0)),
                }
            }
            store(out, &[points.len(), k + 1])
        })
    }

    fn value<T: Field>(&self, c: &[T], x: f64, interval: usize, nu: usize) -> T {
        let mut h = Vec::new();
        basis(&self.t, self.k, x, interval, nu, &mut h);
        let mut sum = T::zero();
        for (&h, &c) in h.iter().zip(&c[interval - self.k..=interval]) {
            sum += scale(c, h);
        }
        sum
    }

    /// The first `most` places of the domain where the spline is 0. The coefficients are real and on one axis, and the
    /// knots of the domain differ.
    pub fn roots(&self, most: usize) -> Result<Vec<f64>> {
        self.check()?;
        if is_complex(&self.c)? {
            return Err(value("Root finding is only for real-valued polynomials"));
        }
        let (k, c) = (self.k, vector(&self.c, "c")?);
        let x = &self.t[k..self.t.len() - k];
        if !x.is_sorted_by(|a, b| a < b) {
            return Err(value("the knots of the domain must increase"));
        }
        // The values lie between the coefficients that count for a piece.
        let without = |i: usize| {
            let c = &c[i..=i + k];
            c.iter().all(|&c| c > 0.0) || c.iter().all(|&c| c < 0.0)
        };
        let piece = |i: usize, to: &mut Vec<f64>| {
            to.clear();
            to.extend((0..=k).rev().map(|nu| {
                let factorial: f64 = (1..=nu).map(|v| v as f64).product();
                self.value(&c, x[i], i + k, nu) / factorial
            }));
        };
        // A root at an end may come out beyond it, and as many as the degree lie farther out.
        let mut found = roots(x, piece, without, 0.0, true, true, most.saturating_add(k))?;
        let (low, high) = (x[0], x[x.len() - 1]);
        let slack = 1e-14 * (high - low);
        found.retain(|r| (low - slack..=high + slack).contains(r));
        found.truncate(most);
        found.iter_mut().for_each(|r| *r = r.clamp(low, high));
        Ok(found)
    }

    /// The same spline with one more knot at `x`. A periodic spline stays one.
    pub fn insert_knot(&self, x: f64, periodic: bool) -> Result<BSpline> {
        self.check()?;
        let (t, k) = (&self.t, self.k);
        let fail = || value(format!("Cannot insert a knot at {x}."));
        let mut at = find(t, k, x, false).ok_or_else(fail)?;
        if t[at] == t[at + k + 1] {
            at -= 1;
        }
        if periodic && at < 2 * k && at + 1 + 2 * k >= t.len() {
            return Err(value("Not enough internal knots."));
        }
        with_number!(is_complex(&self.c)?, T => {
            let c = self.padded::<T>()?;
            let mut t = t.clone();
            t.insert(at + 1, x);
            let mut d = Rows::<T>::zeros(t.len(), c.width);
            for i in 0..t.len() {
                if i + k <= at {
                    d.set(i, |j| c.row(i)[j]);
                } else if i > at {
                    d.set(i, |j| c.row(i - 1)[j]);
                } else {
                    let f = (x - t[i]) / (t[i + k + 1] - t[i]);
                    d.set(i, |j| {
                        let before = if i > 0 { c.row(i - 1)[j] } else { <T as Field>::zero() };
                        scale(c.row(i)[j], f) + scale(before, 1.0 - f)
                    });
                }
            }
            if periodic {
                let n = t.len();
                let (nk, n2k) = (n - k - 1, n - 2 * k - 1);
                let period = t[nk] - t[k];
                if at + k >= nk {
                    for i in 0..k {
                        t[i] = t[nk - k + i] - period;
                        let row = d.row(n2k + i).to_vec();
                        d.set(i, |j| row[j]);
                    }
                }
                if at < 2 * k {
                    for i in 0..k {
                        t[n - k + i] = t[k + 1 + i] + period;
                        let row = d.row(i).to_vec();
                        d.set(n2k + i, |j| row[j]);
                    }
                }
            }
            self.with(t, d, k)
        })
    }
}

/// The values at `x` of all B-splines of degree `k` with the knots `t`: a sparse matrix with a row for
/// each point, which stores the `k + 1` values that can be other than zero, in the order of their
/// columns.
pub fn design_matrix(
    x: &Array,
    t: &Array,
    k: usize,
    extrapolate: Extrapolate,
) -> Result<Compressed> {
    let (mut x, t) = (vector(x, "x")?, vector(t, "t")?);
    if t.windows(2).any(|p| p[1] < p[0]) {
        return Err(value("Expect t to be a 1-D sorted array_like."));
    }
    if t.len() < 2 * k + 2 {
        return Err(value(format!("Length t is not enough for k={k}.")));
    }
    let n = t.len() - k - 1;
    if extrapolate == Extrapolate::Periodic {
        x.iter_mut()
            .for_each(|x| *x = t[k] + modulo(*x - t[k], t[n] - t[k]));
    }
    let nnz = x.len() * (k + 1);
    let (mut columns, mut values) = (Vec::with_capacity(nnz), Vec::with_capacity(nnz));
    let mut h = Vec::new();
    for &x in &x {
        let i = find(&t, k, x, extrapolate == Extrapolate::Yes).ok_or_else(|| outside(x))?;
        basis(&t, k, x, i, 0, &mut h);
        columns.extend(i - k..=i);
        values.extend_from_slice(&h);
    }
    // 32-bit indices where they are wide enough, as SciPy takes them.
    let indices = |of: Vec<usize>| {
        let shape = [of.len()];
        match i32::try_from(nnz) {
            Ok(_) => Array::from_vec(of.into_iter().map(|i| i as i32).collect(), &shape),
            Err(_) => Array::from_vec(of.into_iter().map(|i| i as i64).collect(), &shape),
        }
    };
    Compressed::new(
        x.len(),
        n,
        &indices((0..=x.len()).map(|i| i * (k + 1)).collect())?,
        &indices(columns)?,
        &store(values, &[nnz])?,
    )
}

/// A row of a system for the coefficients: the first column and the values.
type Row = (usize, Vec<f64>);

fn row(t: &[f64], k: usize, x: f64, nu: usize) -> Result<Row> {
    let i = find(t, k, x, false).ok_or_else(|| outside(x))?;
    let mut h = Vec::new();
    basis(t, k, x, i, nu, &mut h);
    Ok((i - k, h))
}

fn outside(x: f64) -> Error {
    value(format!("Out of bounds w/ x = {x}."))
}

fn singular() -> Error {
    Error::LinAlg("Colocation matrix is singular.".into())
}

/// Checks of the data that all fits share.
fn check(x: &[f64], y: &Array) -> Result<()> {
    match y.shape().first() == Some(&x.len()) {
        true => Ok(()),
        false => Err(value(format!(
            "Shapes of x ({},) and y {:?} are incompatible",
            x.len(),
            y.shape()
        ))),
    }
}

/// `scipy.interpolate.make_interp_spline`: the spline of degree `k` with the knots `t` through the
/// points, with the derivatives `start` and `end` there. There must be as many conditions as
/// B-splines.
pub fn interp_spline(
    x: &Array,
    y: &Array,
    t: &Array,
    k: usize,
    start: &Derivatives,
    end: &Derivatives,
) -> Result<BSpline> {
    let x = vector(x, "x")?;
    check(&x, y)?;
    let t = vector(t, "t")?;
    let conditions = x.len() + start.orders.len() + end.orders.len();
    if x.is_empty() || t.len() < 2 * k + 2 || t.len() - k - 1 != conditions {
        return Err(value(format!(
            "{} knots of degree {k} do not go with {conditions} conditions",
            t.len()
        )));
    }
    let n = conditions;
    // Each row by its first column, and the `k + 1` values from there on.
    let (mut first, mut values) = (Vec::with_capacity(n), zeros::<f64>(n, k + 1)?);
    let ends = [(&start.orders, x[0]), (&end.orders, x[x.len() - 1])];
    let at_end =
        |(orders, x): (&Vec<usize>, f64)| orders.iter().map(move |&nu| (x, nu)).collect::<Vec<_>>();
    let [start_rows, end_rows] = ends.map(at_end);
    let conditions = (start_rows.into_iter())
        .chain(x.iter().map(|&x| (x, 0)))
        .chain(end_rows);
    let mut h = Vec::new();
    for ((x, nu), to) in conditions.zip(values.chunks_exact_mut(k + 1)) {
        let i = find(&t, k, x, false).ok_or_else(|| outside(x))?;
        basis(&t, k, x, i, nu, &mut h);
        first.push(i - k);
        to.copy_from_slice(&h);
    }
    // No matrix with something else outside the band has a solution.
    if (first.iter().enumerate()).any(|(i, &from)| from > i + k || from + k < i.saturating_sub(k)) {
        return Err(singular());
    }
    let complex = |d: &Derivatives| Ok::<_, Error>(!d.orders.is_empty() && is_complex(&d.values)?);
    with_number!(is_complex(y)? || complex(start)? || complex(end)?, T => {
        let rest = &y.shape()[1..];
        let width = rest.iter().product();
        let mut b = Vec::with_capacity(n * width);
        for (d, y) in [(start, None), (end, Some(y))] {
            if let Some(y) = y {
                b.extend(load::<T>(y, y.shape())?);
            }
            if !d.orders.is_empty() {
                let shape = [&[d.orders.len()], rest].concat();
                b.extend(load::<T>(&d.values, &shape)?);
            }
        }
        if width > 0 {
            let band = k.min(n - 1);
            let get = |i: usize, j: usize| {
                let v = j.checked_sub(first[i]).filter(|&a| a <= k);
                <T as Field>::parts(v.map_or(0.0, |a| values[i * (k + 1) + a]), 0.0)
            };
            let lu = BandLu::<T>::new(n, band, band, get).map_err(|_| singular())?;
            lu.solve(Trans::No, MatMut::from_row_major_slice_mut(&mut b, n, width));
        }
        let c = store(b, &[&[n], rest].concat())?;
        Ok(BSpline { t, c, k })
    })
}

/// The spline of degree `k` through the points that needs no further conditions, with the ends of its domain moved to
/// `ends`. It has as many coefficients as knots, as FITPACK's splines do; the last `k + 1` are 0.
pub fn spline_through(x: &Array, y: &Array, k: usize, ends: (f64, f64)) -> Result<BSpline> {
    let points = vector(x, "x")?;
    let n = points.len();
    if n <= k
        || !(ends.0 <= points[0] && points[n - 1] <= ends.1)
        || points.windows(2).any(|p| p[1] <= p[0])
    {
        return Err(value("Error on input data"));
    }
    let mut t = not_a_knot(&points, k);
    t[..=k].fill(ends.0);
    t[n..].fill(ends.1);
    let none = Derivatives::none();
    let s = interp_spline(x, y, &store(t, &[n + k + 1])?, k, &none, &none)?;
    with_number!(is_complex(&s.c)?, T => {
        let c = s.padded::<T>()?;
        s.with(s.t.clone(), c, k)
    })
}

/// The periodic spline of degree `k >= 1` through the points, the last of which repeats the first.
/// Its knots are the points for an odd degree and the middles between them for an even one.
pub fn periodic_spline(x: &Array, y: &Array, k: usize) -> Result<BSpline> {
    let x = vector(x, "x")?;
    check(&x, y)?;
    if x.len() < 2 || k == 0 {
        return Err(value(
            "a periodic spline needs two points and a degree of at least 1",
        ));
    }
    let n = x.len();
    let mut inner = x.clone();
    if k.is_multiple_of(2) {
        for i in 1..n - 1 {
            inner[i] = x[i] - (x[i] - x[i - 1]) / 2.0;
        }
    }
    let dx: Vec<f64> = inner.windows(2).map(|p| p[1] - p[0]).collect();
    let mut t = vec![0.0; n + 2 * k];
    t[k..n + k].copy_from_slice(&inner);
    for i in 0..k {
        t[k - i - 1] = t[k - i] - dx[n - 2 - i % (n - 1)];
        t[n + k + i] = t[n + k + i - 1] + dx[i % (n - 1)];
    }
    // The last k coefficients repeat the first, so there are m unknowns in a matrix with a band and
    // two corners. In the order first, last, second, last but one, ... it has a band only.
    let m = n - 1;
    let place = |i: usize| {
        if i < m.div_ceil(2) {
            2 * i
        } else {
            2 * (m - 1 - i) + 1
        }
    };
    let mut order = vec![0; m];
    (0..m).for_each(|i| order[place(i)] = i);
    let shift = k / 2;
    let rows = x[..m]
        .iter()
        .map(|&x| row(&t, k, x, 0))
        .collect::<Result<Vec<_>>>()?;
    let get = |i: usize, j: usize| {
        let (from, h) = &rows[order[i]];
        let column = order[j] + shift;
        h.iter()
            .enumerate()
            .filter(|(a, _)| (from + a) % m == column % m)
            .map(|(_, h)| h)
            .sum::<f64>()
    };
    let band = (k + 2).min(m - 1);
    let shape = [&[n + k - 1], &y.shape()[1..]].concat();
    with_number!(is_complex(y)?, T => {
        let y = Rows::<T>::load(y)?;
        let mut b = Rows::<T>::zeros(m, y.width);
        for (i, &from) in order.iter().enumerate() {
            b.set(i, |j| y.row(from)[j]);
        }
        if y.width > 0 {
            let lu = BandLu::<T>::new(m, band, band, |i, j| <T as Field>::parts(get(i, j), 0.0))
                .map_err(|_| singular())?;
            lu.solve(Trans::No, MatMut::from_row_major_slice_mut(&mut b.data, m, y.width));
        }
        let mut c = Rows::<T>::zeros(n + k - 1, y.width);
        for i in 0..n + k - 1 {
            let from = place((i + m - shift % m) % m);
            c.set(i, |j| b.row(from)[j]);
        }
        Ok(BSpline { t, c: store(c.data, &shape)?, k })
    })
}

/// `scipy.interpolate.make_lsq_spline`: the spline of degree `k` with the knots `t` for which the
/// sum of the squares of `w * (y - spline(x))` is the least.
pub fn lsq_spline(x: &Array, y: &Array, t: &Array, k: usize, w: &Array) -> Result<BSpline> {
    let (x, t, w) = (vector(x, "x")?, vector(t, "t")?, vector(w, "w")?);
    check(&x, y)?;
    if w.len() != x.len() || t.len() < 2 * k + 2 {
        return Err(value("the weights or the knots do not go with the data"));
    }
    let n = t.len() - k - 1;
    with_number!(is_complex(y)?, T => {
        let r = Triangle::fit(&x, &Rows::<T>::load(y)?, &t, k, &w, k + 1, None)?;
        let c = store(r.solve()?.data, &[&[n], &y.shape()[1..]].concat())?;
        Ok(BSpline { t, c, k })
    })
}

/// The triangle of the QR decomposition of a matrix whose rows have few elements that are not 0,
/// all next to each other, and the right-hand sides that go with it.
#[derive(Clone)]
pub(super) struct Triangle<T> {
    band: usize,
    r: Vec<f64>,
    c: Rows<T>,
}

/// What a B-spline basis lacks to be a polynomial, rows with one element more than the degree has terms, and by what they
/// are divided.
pub(super) type Penalty<'a> = Option<(&'a [Vec<f64>], f64)>;

/// Calls `add` with the first column, the elements and the right-hand sides of each equation for the coefficients of a
/// spline: those of the data, and those of the penalty as soon as no later one starts before them. In this order no row
/// of a triangle fills more than a band.
pub(super) fn equations<T: Field>(
    x: &[f64],
    y: &Rows<T>,
    t: &[f64],
    k: usize,
    w: &[f64],
    penalty: Penalty,
    mut add: impl FnMut(usize, Vec<f64>, Vec<T>),
) -> Result<()> {
    let (jumps, p) = penalty.unwrap_or((&[], 1.0));
    let mut jumps = jumps.iter().enumerate().peekable();
    let mut jump = |add: &mut dyn FnMut(usize, Vec<f64>, Vec<T>), before: usize| {
        while let Some((from, row)) = jumps.next_if(|(from, _)| *from < before) {
            let row = row.iter().map(|b| b / p).collect();
            add(from, row, vec![T::zero(); y.width]);
        }
    };
    for (i, (&x, &w)) in x.iter().zip(w).enumerate() {
        let (from, mut h) = row(t, k, x, 0)?;
        jump(&mut add, from);
        h.iter_mut().for_each(|h| *h *= w);
        add(from, h, y.row(i).iter().map(|&y| scale(y, w)).collect());
    }
    jump(&mut add, usize::MAX);
    Ok(())
}

impl<T: Field> Triangle<T> {
    /// For `n` unknowns, rows with room for `band` elements, and `width` right-hand sides.
    pub fn new(n: usize, band: usize, width: usize) -> Result<Self> {
        let r = zeros(n, band)?;
        Ok(Triangle {
            band,
            r,
            c: Rows {
                data: zeros(n, width)?,
                width,
            },
        })
    }

    /// The least-squares problem for the coefficients of a spline, in a triangle whose rows have
    /// room for `band` elements.
    pub fn fit(
        x: &[f64],
        y: &Rows<T>,
        t: &[f64],
        k: usize,
        w: &[f64],
        band: usize,
        penalty: Penalty,
    ) -> Result<Self> {
        let mut out = Triangle::new(t.len() - k - 1, band, y.width)?;
        equations(x, y, t, k, w, penalty, |from, h, rest| {
            out.add(from, h, rest);
        })?;
        Ok(out)
    }

    /// Another equation: `h` from column `from` on, and its right-hand sides. What is left of these after all unknowns
    /// are taken out.
    pub fn add(&mut self, from: usize, mut h: Vec<f64>, mut rest: Vec<T>) -> Vec<T> {
        let band = self.band;
        debug_assert!(h.len() <= band);
        h.resize(band, 0.0);
        for at in from..self.r.len() / band {
            // Take out the first of the elements that are left, and let the others move up.
            let first = h[0];
            if first == 0.0 {
                if h.iter().all(|&h| h == 0.0) {
                    break;
                }
                h.copy_within(1.., 0);
                h[band - 1] = 0.0;
                continue;
            }
            let row = &mut self.r[at * band..][..band];
            let norm = length(row[0], first);
            let (cos, sin) = (row[0] / norm, first / norm);
            row[0] = norm;
            for j in 1..band {
                let (r, x) = (row[j], h[j]);
                row[j] = cos * r + sin * x;
                h[j - 1] = cos * x - sin * r;
            }
            h[band - 1] = 0.0;
            for (c, y) in self.c.row_mut(at).iter_mut().zip(&mut rest) {
                let (old, new) = (*c, *y);
                *c = scale(old, cos) + scale(new, sin);
                *y = scale(new, cos) - scale(old, sin);
            }
        }
        rest
    }

    /// The elements on the diagonal.
    fn diagonal(&self) -> impl Iterator<Item = f64> {
        self.r.iter().step_by(self.band).copied()
    }

    /// The sum of the elements on the diagonal.
    pub fn trace(&self) -> f64 {
        self.diagonal().sum()
    }

    /// The same with room for `band` elements in each row, which are not fewer.
    pub fn widened(&self, band: usize) -> Result<Self> {
        let mut out = Triangle::new(self.c.data.len() / self.c.width, band, self.c.width)?;
        for (to, from) in (out.r.chunks_exact_mut(band)).zip(self.r.chunks_exact(self.band)) {
            to[..self.band].copy_from_slice(from);
        }
        out.c = self.c.clone();
        Ok(out)
    }

    /// The right-hand sides after all turns.
    pub fn right(&self) -> &Rows<T> {
        &self.c
    }

    /// The solution of the least-squares problem.
    pub fn solve(&self) -> Result<Rows<T>> {
        self.solve_for(self.c.clone())
    }

    /// The solution for other right-hand sides, which have the turns already.
    pub fn solve_for(&self, mut c: Rows<T>) -> Result<Rows<T>> {
        let n = self.r.len() / self.band;
        for i in (0..n).rev() {
            let row = &self.r[i * self.band..][..self.band];
            if row[0] == 0.0 {
                return Err(Error::LinAlg(
                    "the points do not determine the spline with these knots".into(),
                ));
            }
            let (to, below) = c.data[i * c.width..].split_at_mut(c.width);
            for (&r, below) in row[1..].iter().zip(below.chunks_exact(to.len().max(1))) {
                if r != 0.0 {
                    for (to, &x) in to.iter_mut().zip(below) {
                        *to -= scale(x, r);
                    }
                }
            }
            to.iter_mut().for_each(|to| *to = scale(*to, 1.0 / row[0]));
        }
        Ok(c)
    }
}

/// A solution of [`Triangle::solve_deficient`].
pub(super) struct Solution {
    pub c: Vec<f64>,
    /// How much the sum of squares is larger than without unknowns being taken for dependent.
    pub lost: f64,
    pub rank: usize,
}

impl Triangle<f64> {
    /// The solution for one right-hand side. Unknowns whose diagonal element is not above `eps` times the largest are taken
    /// for dependent on the others, and the solution is then the one with the least norm.
    pub fn solve_deficient(&self, eps: f64) -> Result<Solution> {
        let (n, band) = (self.c.data.len(), self.band);
        let limit = eps * self.diagonal().fold(0.0, f64::max);
        if self.diagonal().all(|d| d > limit) {
            let c = self.solve()?.data;
            return Ok(Solution {
                c,
                lost: 0.0,
                rank: n,
            });
        }
        let mut a = self.clone();
        let mut lost = 0.0;
        // Rows with a small diagonal element go into those below. `at` are the numbers of the others among themselves.
        let mut at = Vec::with_capacity(n);
        let mut rank = 0;
        for i in 0..n {
            let row = &a.r[i * band..][..band];
            if row[0] > limit {
                at.push(Some(rank));
                rank += 1;
                continue;
            }
            at.push(None);
            let left = a.add(i + 1, row[1..].to_vec(), vec![a.c.data[i]]);
            lost += left[0] * left[0];
        }
        if rank == 0 {
            return Ok(Solution {
                c: vec![0.0; n],
                lost,
                rank,
            });
        }
        let r = |i: usize, j: usize| a.r[i * band + j - i];
        // The rows above `i` that have an element in column `i` and are kept, the nearest first.
        let above = |i: usize| {
            let rows = (i.saturating_sub(band - 1)..i).rev();
            rows.filter_map(|j| Some((j, at[j]?)))
        };
        // The kept rows and columns are a triangle `b`; the other columns are rotated into it.
        let mut b = vec![0.0; rank * band];
        let mut v = vec![0.0; rank];
        for (i, &to) in at.iter().enumerate() {
            if let Some(to) = to {
                b[to * band] = r(i, i);
                v[to] = a.c.data[i];
                above(i).for_each(|(j, row)| b[row * band + to - row] = r(j, i));
            }
        }
        let mut kept = 0;
        for (i, to) in at.iter().enumerate() {
            if to.is_some() {
                kept += 1;
                continue;
            }
            // Of the rows kept - 1, kept - 2, ...
            let mut h: Vec<f64> = above(i).map(|(j, _)| r(j, i)).collect();
            h.resize(band, 0.0);
            for column in (0..kept).rev() {
                let first = h[0];
                let others = column.min(band - 1);
                if first != 0.0 {
                    let d = &mut b[column * band];
                    let norm = d.hypot(first);
                    let (cos, sin) = (*d / norm, first / norm);
                    *d = norm;
                    for up in 1..=others {
                        let x = &mut b[(column - up) * band + up];
                        (*x, h[up]) = (cos * *x + sin * h[up], cos * h[up] - sin * *x);
                    }
                }
                h[0] = 0.0;
                h.rotate_left(1);
            }
        }
        // `b b^T v = v`, and the solution is the transpose of the kept rows times `v`.
        for i in (0..rank).rev() {
            let sum: f64 = (1..band.min(rank - i))
                .map(|j| b[i * band + j] * v[i + j])
                .sum();
            v[i] = (v[i] - sum) / b[i * band];
        }
        for i in 0..rank {
            let sum: f64 = (1..band.min(i + 1))
                .map(|j| b[(i - j) * band + j] * v[i - j])
                .sum();
            v[i] = (v[i] - sum) / b[i * band];
        }
        let c: Vec<f64> = (0..n)
            .map(|i| {
                let own = at[i].map_or(0.0, |row| r(i, i) * v[row]);
                own + above(i).map(|(j, row)| r(j, i) * v[row]).sum::<f64>()
            })
            .collect();
        for i in (0..n).filter(|&i| at[i].is_none()) {
            let sum: f64 = (i + 1..n.min(i + band)).map(|j| c[j] * r(i, j)).sum();
            let own = r(i, i) * c[i];
            lost += own * (own - 2.0 * (a.c.data[i] - sum));
        }
        Ok(Solution { c, lost, rank })
    }
}

/// The knots of degree `k >= 1` with which a spline through the points `x` needs no further
/// conditions: the points but the first and last ones, or the middles between them.
pub fn not_a_knot(x: &[f64], k: usize) -> Vec<f64> {
    let n = x.len();
    let cut = k.div_ceil(2);
    let inner: Vec<f64> = match k % 2 {
        1 => x.to_vec(),
        _ => x.windows(2).map(|p| (p[0] + p[1]) / 2.0).collect(),
    };
    let inner = inner
        .get(cut..inner.len().saturating_sub(cut))
        .unwrap_or(&[]);
    [&vec![x[0]; k + 1][..], inner, &vec![x[n - 1]; k + 1]].concat()
}
