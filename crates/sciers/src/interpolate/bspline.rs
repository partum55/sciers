//! Splines as sums of B-splines.

use faer::MatMut;
use numers::{Array, Error, Result};

use super::{Extrapolate, Rows, is_complex, modulo, reals, scale, value, vector, with_number};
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
        let at = ends.iter().flat_map(|e| [e.0, e.1]).collect();
        let at = Array::from_vec(at, &[2 * ends.len()])?;
        let v = self.antiderivative(1)?.evaluate(&at, 0, Extrapolate::Yes)?;
        with_number!(is_complex(&v)?, T => {
            let v = Rows::<T>::load(&v)?;
            let sum = |j: usize| {
                let mut sum = <T as Field>::zero();
                for (i, e) in ends.iter().enumerate() {
                    sum += scale(v.row(2 * i + 1)[j] - v.row(2 * i)[j], sign * e.2);
                }
                sum
            };
            store((0..v.width).map(sum).collect(), &self.c.shape()[1..])
        })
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
        let i = find(&t, k, x, extrapolate == Extrapolate::Yes)
            .ok_or_else(|| value(format!("Out of bounds w/ x = {x}.")))?;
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
    let i = find(t, k, x, false).ok_or_else(|| value(format!("Out of bounds w/ x = {x}.")))?;
    let mut h = Vec::new();
    basis(t, k, x, i, nu, &mut h);
    Ok((i - k, h))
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
    let mut rows = Vec::with_capacity(n);
    for &nu in &start.orders {
        rows.push(row(&t, k, x[0], nu)?);
    }
    for &x in &x {
        rows.push(row(&t, k, x, 0)?);
    }
    for &nu in &end.orders {
        rows.push(row(&t, k, x[x.len() - 1], nu)?);
    }
    // No matrix with something else outside the band has a solution.
    if rows
        .iter()
        .enumerate()
        .any(|(i, r)| r.0 > i + k || r.0 + k < i.saturating_sub(k))
    {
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
                let (from, h): &Row = &rows[i];
                let v = j.checked_sub(*from).and_then(|a| h.get(a)).copied();
                <T as Field>::parts(v.unwrap_or(0.0), 0.0)
            };
            let lu = BandLu::<T>::new(n, band, band, get).map_err(|_| singular())?;
            lu.solve(Trans::No, MatMut::from_row_major_slice_mut(&mut b, n, width));
        }
        let c = store(b, &[&[n], rest].concat())?;
        Ok(BSpline { t, c, k })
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
        let r = Triangle::fit(&x, &Rows::<T>::load(y)?, &t, k, &w, k + 1)?;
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

impl<T: Field> Triangle<T> {
    /// The least-squares problem for the coefficients of a spline, in a triangle whose rows have
    /// room for `band` elements.
    pub fn fit(
        x: &[f64],
        y: &Rows<T>,
        t: &[f64],
        k: usize,
        w: &[f64],
        band: usize,
    ) -> Result<Self> {
        let n = t.len() - k - 1;
        let mut out = Triangle {
            band,
            r: vec![0.0; n * band],
            c: Rows::zeros(n, y.width),
        };
        for (i, (&x, &w)) in x.iter().zip(w).enumerate() {
            let (from, mut h) = row(t, k, x, 0)?;
            h.iter_mut().for_each(|h| *h *= w);
            out.add(from, h, y.row(i).iter().map(|&y| scale(y, w)).collect());
        }
        Ok(out)
    }

    /// Another equation: `h` from column `from` on, and its right-hand sides.
    pub fn add(&mut self, from: usize, mut h: Vec<f64>, mut rest: Vec<T>) {
        h.resize(self.band, 0.0);
        for at in from..self.r.len() / self.band {
            // Take out the first element. What is left goes one column further each time.
            if at > from {
                h.rotate_left(1);
                h[self.band - 1] = 0.0;
            }
            if h[0] == 0.0 {
                if h.iter().all(|&h| h == 0.0) {
                    break;
                }
                continue;
            }
            let row = &mut self.r[at * self.band..][..self.band];
            let norm = row[0].hypot(h[0]);
            let (cos, sin) = (row[0] / norm, h[0] / norm);
            for (r, h) in row.iter_mut().zip(&mut h) {
                (*r, *h) = (cos * *r + sin * *h, cos * *h - sin * *r);
            }
            for (c, y) in self.c.row_mut(at).iter_mut().zip(&mut rest) {
                let (old, new) = (*c, *y);
                *c = scale(old, cos) + scale(new, sin);
                *y = scale(new, cos) - scale(old, sin);
            }
        }
    }

    /// The sum of the elements on the diagonal.
    pub fn trace(&self) -> f64 {
        self.r.iter().step_by(self.band).sum()
    }

    /// The solution of the least-squares problem.
    pub fn solve(&self) -> Result<Rows<T>> {
        let mut c = self.c.clone();
        let n = self.r.len() / self.band;
        for i in (0..n).rev() {
            let row = &self.r[i * self.band..][..self.band];
            if row[0] == 0.0 {
                return Err(Error::LinAlg(
                    "the points do not determine the spline with these knots".into(),
                ));
            }
            for j in 0..c.width {
                let mut sum = c.row(i)[j];
                for (a, &r) in row.iter().enumerate().take(n - i).skip(1) {
                    sum -= scale(c.row(i + a)[j], r);
                }
                c.row_mut(i)[j] = scale(sum, 1.0 / row[0]);
            }
        }
        Ok(c)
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
