//! Piecewise polynomials in the power basis and in the Bernstein basis.

use faer::{Mat, Par};
use numers::{Array, Result};

use super::{Extrapolate, Rows, is_complex, modulo, scale, value, vector, with_number};
use crate::field::{Field, store};

/// What the coefficients of a [`PPoly`] multiply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Basis {
    /// Powers of the distance from the left end of the piece, the highest first.
    #[default]
    Power,
    /// Bernstein polynomials.
    Bernstein,
}

/// Polynomials on the pieces between breakpoints (`scipy.interpolate.PPoly` and `BPoly`).
#[derive(Clone, Debug)]
pub struct PPoly {
    /// The coefficients, `(k, m, ...)` for `m` pieces.
    pub c: Array,
    /// The `m + 1` breakpoints, in ascending or descending order.
    pub x: Array,
    /// What the coefficients multiply.
    pub basis: Basis,
}

/// The coefficients and breakpoints of a [`PPoly`], ready to compute with.
struct Pieces<T> {
    c: Vec<T>,
    /// Coefficients of each polynomial.
    k: usize,
    /// Pieces.
    m: usize,
    width: usize,
    x: Vec<f64>,
}

/// The polynomial with the `k` coefficients `c`, the highest first, or its derivative of order `nu`. A negative one asks for
/// the antiderivative that is 0 at 0.
fn polynomial<T: Field>(c: impl Fn(usize) -> T, k: usize, s: f64, nu: i32) -> T {
    let mut sum = T::zero();
    let mut z = if nu < 0 { s.powi(-nu) } else { 1.0 };
    for p in 0..k {
        let q = p as i32;
        if q < nu {
            continue;
        }
        let factor = if nu >= 0 {
            (q - nu + 1..=q).map(f64::from).product::<f64>()
        } else {
            1.0 / (q + 1..=q - nu).map(f64::from).product::<f64>()
        };
        sum += scale(c(k - 1 - p), z * factor);
        z *= s;
    }
    sum
}

impl<T: Field> Pieces<T> {
    fn at(&self, order: usize, piece: usize, j: usize) -> T {
        self.c[(order * self.m + piece) * self.width + j]
    }

    fn at_mut(&mut self, order: usize, piece: usize, j: usize) -> &mut T {
        &mut self.c[(order * self.m + piece) * self.width + j]
    }

    fn ascending(&self) -> bool {
        self.x[self.m] >= self.x[0]
    }

    /// The piece that `x` lies in, or the first or last one if it lies outside and may.
    fn find(&self, x: f64, extrapolate: bool) -> Option<usize> {
        let last = self.m - 1;
        // With descending breakpoints, look at everything from the other side.
        let sign = if self.ascending() { 1.0 } else { -1.0 };
        let (x, first, end) = (sign * x, sign * self.x[0], sign * self.x[self.m]);
        if x.is_nan() {
            None
        } else if x < first {
            extrapolate.then_some(0)
        } else if x > end {
            extrapolate.then_some(last)
        } else {
            let inner = &self.x[1..self.m];
            Some(inner.partition_point(|&b| sign * b <= x))
        }
    }

    /// The polynomial of a piece, its derivative of order `nu` or, for a negative one, its
    /// antiderivative that is 0 at the left end, at a distance of `s` from there.
    fn polynomial(&self, s: f64, piece: usize, j: usize, nu: i32) -> T {
        polynomial(|a| self.at(a, piece, j), self.k, s, nu)
    }

    /// The same in the Bernstein basis, for `nu >= 0`.
    fn bernstein(&self, x: f64, piece: usize, j: usize, nu: usize) -> T {
        let (from, to) = (self.x[piece], self.x[piece + 1]);
        let degree = self.k - 1;
        if nu > degree {
            return T::zero();
        }
        let s = (x - from) / (to - from);
        let mut b: Vec<T> = (0..self.k).map(|a| self.at(a, piece, j)).collect();
        let mut factor = 1.0;
        for d in 0..nu {
            for a in 0..b.len() - 1 {
                b[a] = b[a + 1] - b[a];
            }
            b.pop();
            factor *= (degree - d) as f64 / (to - from);
        }
        // De Casteljau's algorithm.
        while b.len() > 1 {
            for a in 0..b.len() - 1 {
                b[a] = scale(b[a], 1.0 - s) + scale(b[a + 1], s);
            }
            b.pop();
        }
        scale(b[0], factor)
    }

    /// Adds the integral from `a` to `b >= a` to `out`; NaN if it leaves the breakpoints and may
    /// not.
    fn integrate(&self, a: f64, b: f64, extrapolate: bool, out: &mut [T], times: f64) {
        let (a, b, times) = match self.ascending() {
            true => (a, b, times),
            false => (b, a, -times),
        };
        let (Some(first), Some(last)) = (self.find(a, extrapolate), self.find(b, extrapolate))
        else {
            return out.fill(T::parts(f64::NAN, 0.0));
        };
        for (j, out) in out.iter_mut().enumerate() {
            let mut sum = T::zero();
            for i in first..=last {
                let from = if i == first { a } else { self.x[i] };
                let to = if i == last { b } else { self.x[i + 1] };
                sum += self.polynomial(to - self.x[i], i, j, -1);
                sum -= self.polynomial(from - self.x[i], i, j, -1);
            }
            *out += scale(sum, times);
        }
    }
}

impl PPoly {
    /// Checks the shapes and that the breakpoints are in order.
    pub fn new(c: Array, x: Array, basis: Basis) -> Result<Self> {
        let points = vector(&x, "x")?;
        let shape = c.shape();
        if points.len() < 2 {
            return Err(value("at least 2 breakpoints are needed"));
        }
        if shape.len() < 2 {
            return Err(value("Coefficients array must be at least 2-dimensional."));
        }
        if shape[0] == 0 {
            return Err(value("polynomial must be at least of order 0"));
        }
        if shape[1] != points.len() - 1 {
            return Err(value("number of coefficients != len(x)-1"));
        }
        let ordered = |f: fn(f64) -> bool| points.windows(2).all(|p| f(p[1] - p[0]));
        if !ordered(|d| d >= 0.0) && !ordered(|d| d <= 0.0) {
            return Err(value("`x` must be strictly increasing or decreasing."));
        }
        Ok(PPoly { c, x, basis })
    }

    fn pieces<T: Field>(&self) -> Result<Pieces<T>> {
        let [k, m, rest @ ..] = self.c.shape() else {
            return Err(value("Coefficients array must be at least 2-dimensional."));
        };
        let x = vector(&self.x, "x")?;
        if *k == 0 || *m == 0 || x.len() != m + 1 {
            return Err(value("number of coefficients != len(x)-1"));
        }
        Ok(Pieces {
            c: Rows::<T>::load(&self.c)?.data,
            k: *k,
            m: *m,
            width: rest.iter().product(),
            x,
        })
    }

    fn rest(&self) -> &[usize] {
        &self.c.shape()[2..]
    }

    fn with<T: Field>(&self, c: Vec<T>, k: usize) -> Result<PPoly> {
        let shape = [&[k], &self.c.shape()[1..]].concat();
        Ok(PPoly {
            c: store(c, &shape)?,
            x: self.x.clone(),
            basis: self.basis,
        })
    }

    /// The derivative of order `nu` at `at`, of shape `at.shape + c.shape[2:]`.
    pub fn evaluate(&self, at: &Array, nu: usize, extrapolate: Extrapolate) -> Result<Array> {
        let points = super::reals(at)?;
        let shape = [at.shape(), self.rest()].concat();
        with_number!(is_complex(&self.c)?, T => {
            let p = self.pieces::<T>()?;
            let (from, period) = (p.x[0], p.x[p.m] - p.x[0]);
            let mut out = Vec::with_capacity(points.len() * p.width);
            for x in points {
                let x = match extrapolate {
                    Extrapolate::Periodic => from + modulo(x - from, period),
                    _ => x,
                };
                match p.find(x, extrapolate == Extrapolate::Yes) {
                    None => out.extend((0..p.width).map(|_| <T as Field>::parts(f64::NAN, 0.0))),
                    Some(i) => out.extend((0..p.width).map(|j| match self.basis {
                        Basis::Power => p.polynomial(x - p.x[i], i, j, nu as i32),
                        Basis::Bernstein => p.bernstein(x, i, j, nu),
                    })),
                }
            }
            store(out, &shape)
        })
    }

    /// The piecewise polynomial that is the derivative of order `nu`.
    pub fn derivative(&self, nu: usize) -> Result<PPoly> {
        if self.basis == Basis::Bernstein {
            return (0..nu).try_fold(self.clone(), |p, _| p.bernstein_derivative());
        }
        with_number!(is_complex(&self.c)?, T => {
            let p = self.pieces::<T>()?;
            let k = p.k.saturating_sub(nu);
            if k == 0 {
                return self.with(vec![<T as Field>::zero(); p.m * p.width], 1);
            }
            let mut c = Vec::with_capacity(k * p.m * p.width);
            for a in 0..k {
                let power = p.k - 1 - a;
                let factor: f64 = (power + 1 - nu..=power).map(|v| v as f64).product();
                c.extend(p.c[a * p.m * p.width..][..p.m * p.width].iter().map(|&x| scale(x, factor)));
            }
            self.with(c, k)
        })
    }

    /// The antiderivative of order `nu` that is 0 at the first breakpoint, with as many continuous
    /// derivatives as it can have.
    pub fn antiderivative(&self, nu: usize) -> Result<PPoly> {
        if self.basis == Basis::Bernstein {
            return (0..nu).try_fold(self.clone(), |p, _| p.bernstein_antiderivative());
        }
        if nu == 0 {
            return self.derivative(0);
        }
        with_number!(is_complex(&self.c)?, T => {
            let p = self.pieces::<T>()?;
            let size = p.m * p.width;
            let mut c = Vec::with_capacity((p.k + nu) * size);
            for a in 0..p.k {
                let factor: f64 = (p.k - a..p.k - a + nu).map(|v| v as f64).product();
                c.extend(p.c[a * size..][..size].iter().map(|&x| scale(x, 1.0 / factor)));
            }
            c.resize((p.k + nu) * size, <T as Field>::zero());
            let mut q = Pieces { c, k: p.k + nu, ..p };
            for i in 1..q.m {
                let s = q.x[i] - q.x[i - 1];
                for order in (0..nu).rev() {
                    let factorial: f64 = (1..=order).map(|v| v as f64).product();
                    for j in 0..q.width {
                        let v = q.polynomial(s, i - 1, j, order as i32);
                        let a = q.k - 1 - order;
                        *q.at_mut(a, i, j) = scale(v, 1.0 / factorial);
                    }
                }
            }
            let k = q.k;
            self.with(q.c, k)
        })
    }

    /// The integral from `a` to `b`, of shape `c.shape[2:]`.
    pub fn integrate(&self, a: f64, b: f64, extrapolate: Extrapolate) -> Result<Array> {
        if self.basis == Basis::Bernstein {
            return self.to_power()?.integrate(a, b, extrapolate);
        }
        let (a, b, sign) = if b < a { (b, a, -1.0) } else { (a, b, 1.0) };
        with_number!(is_complex(&self.c)?, T => {
            let p = self.pieces::<T>()?;
            let mut out = vec![<T as Field>::zero(); p.width];
            if extrapolate == Extrapolate::Periodic {
                let (from, to) = (p.x[0], p.x[p.m]);
                let period = to - from;
                let periods = ((b - a) / period).floor();
                let left = modulo(b - a, period);
                if periods > 0.0 {
                    p.integrate(from, to, false, &mut out, periods);
                }
                let a = from + modulo(a - from, period);
                if a + left <= to {
                    p.integrate(a, a + left, false, &mut out, 1.0);
                } else {
                    p.integrate(a, to, false, &mut out, 1.0);
                    p.integrate(from, from + left + a - to, false, &mut out, 1.0);
                }
            } else {
                p.integrate(a, b, extrapolate == Extrapolate::Yes, &mut out, 1.0);
            }
            store(out.into_iter().map(|x| scale(x, sign)).collect(), self.rest())
        })
    }

    /// Where the polynomials take the value `y`, for each of them in turn. A piece that is `y`
    /// throughout gives its left end and NaN. With `discontinuity`, jumps across `y` count.
    pub fn solve(&self, y: f64, discontinuity: bool, extrapolate: bool) -> Result<Vec<Vec<f64>>> {
        self.solve_first(y, discontinuity, extrapolate, usize::MAX)
    }

    /// [`solve`](Self::solve), but only until there are `enough` places for each polynomial.
    pub fn solve_first(
        &self,
        y: f64,
        discontinuity: bool,
        extrapolate: bool,
        enough: usize,
    ) -> Result<Vec<Vec<f64>>> {
        if self.basis == Basis::Bernstein {
            return (self.to_power()?).solve_first(y, discontinuity, extrapolate, enough);
        }
        if is_complex(&self.c)? {
            return Err(value("Root finding is only for real-valued polynomials"));
        }
        let p = self.pieces::<f64>()?;
        (0..p.width)
            .map(|j| {
                let piece = |i: usize, to: &mut Vec<f64>| {
                    to.clear();
                    to.extend((0..p.k).map(|a| p.at(a, i, j)));
                };
                roots(
                    &p.x,
                    piece,
                    |_| false,
                    y,
                    discontinuity,
                    extrapolate,
                    enough,
                )
            })
            .collect()
    }
}

/// Where the polynomials between the breakpoints `x` are `y`, until there are `enough` places. `piece` gives the coefficients
/// of a polynomial, the highest first, and `without` tells that a polynomial is nowhere `y`.
pub(super) fn roots(
    x: &[f64],
    piece: impl Fn(usize, &mut Vec<f64>),
    without: impl Fn(usize) -> bool,
    y: f64,
    discontinuity: bool,
    extrapolate: bool,
    enough: usize,
) -> Result<Vec<f64>> {
    let mut out: Vec<f64> = Vec::new();
    let mut last = f64::NAN;
    let m = x.len() - 1;
    let up = x[m] >= x[0];
    let not_before = |r: f64, x: f64| if up { r >= x } else { r <= x };
    let (mut c, mut previous) = (Vec::new(), Vec::new());
    let mut skipped = false;
    let at = |c: &[f64], s: f64, nu: i32| polynomial(|a| c[a], c.len(), s, nu);
    for i in 0..m {
        if out.len() >= enough {
            break;
        }
        let skip = without(i);
        if skip && (skipped || i == 0) {
            skipped = true;
            continue;
        }
        if skipped {
            piece(i - 1, &mut previous);
        } else {
            std::mem::swap(&mut c, &mut previous);
        }
        piece(i, &mut c);
        skipped = skip;
        if discontinuity && i > 0 {
            let before = at(&previous, x[i] - x[i - 1], 0) - y;
            let after = at(&c, 0.0, 0) - y;
            if before * after < 0.0 && x[i] != last {
                last = x[i];
                out.push(last);
            }
        }
        if skip {
            continue;
        }
        let Some(found) = real_roots(&c, y)? else {
            last = x[i];
            out.extend([last, f64::NAN]);
            continue;
        };
        for mut r in found {
            // One step of Newton's method.
            let (f, d) = (at(&c, r, 0) - y, at(&c, r, 1));
            if d != 0.0 && (f / d).abs() < r.abs() {
                r -= f / d;
            }
            r += x[i];
            let after = not_before(r, x[i]) || (i == 0 && extrapolate);
            let before = not_before(x[i + 1], r) || (i == m - 1 && extrapolate);
            if after && before && r != last {
                last = r;
                out.push(r);
            }
        }
    }
    Ok(out)
}

/// The real roots of the polynomial with these coefficients, the highest first, minus `y`. `None`
/// if it is `y` everywhere.
fn real_roots(c: &[f64], y: f64) -> Result<Option<Vec<f64>>> {
    let first = c.iter().position(|&c| c != 0.0).unwrap_or(c.len() - 1);
    let mut c = c[first..].to_vec();
    let order = c.len() - 1;
    c[order] -= y;
    Ok(match c[..] {
        [a] => {
            if a == 0.0 {
                None
            } else {
                Some(Vec::new())
            }
        }
        [a, b] => Some(vec![-b / a]),
        [a, b, d] => {
            let q = b * b - 4.0 * a * d;
            let s = q.sqrt();
            Some(if q < 0.0 || q.is_nan() {
                Vec::new()
            } else if q == 0.0 {
                vec![-b / (2.0 * a); 2]
            } else if b >= 0.0 {
                vec![(-b - s) / (2.0 * a), 2.0 * d / (-b - s)]
            } else {
                vec![2.0 * d / (-b + s), (-b + s) / (2.0 * a)]
            })
        }
        _ => {
            let companion = Mat::from_fn(order, order, |i, j| match (i, j) {
                (_, j) if j == order - 1 => -c[order - i] / c[0],
                (i, j) if i == j + 1 => 1.0,
                _ => 0.0,
            });
            if !c.iter().all(|c| c.is_finite()) {
                return Ok(Some(Vec::new()));
            }
            let (w, _, _) = <f64 as Field>::eig(companion.as_ref(), false, false, Par::Seq)
                .ok_or_else(|| numers::Error::LinAlg("Eigenvalues did not converge".into()))?;
            let mut r: Vec<f64> = w.iter().filter(|w| w.im == 0.0).map(|w| w.re).collect();
            r.sort_by(f64::total_cmp);
            Some(r)
        }
    })
}
