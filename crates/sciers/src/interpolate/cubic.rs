//! Cubic interpolants: from given slopes, splines, and those of Fritsch and Butland (PCHIP) and of
//! Akima, with the formulas of `scipy.interpolate`.

use numers::{Array, Error, Result};

use super::{Basis, PPoly, Rows, is_complex, scale, value, vector, with_number};
use crate::field::{Field, load, store};
use crate::linalg::Trans;
use crate::linalg::factor::BandLu;

/// The points, which must be finite and ascend, and the distances between them.
fn points(x: &Array, y: &Array) -> Result<(Vec<f64>, Vec<f64>)> {
    let x = vector(x, "x")?;
    if x.len() < 2 {
        return Err(value("`x` must contain at least 2 elements."));
    }
    if y.shape().first() != Some(&x.len()) {
        return Err(value("The length of `y` doesn't match the length of `x`"));
    }
    if !x.iter().all(|x| x.is_finite()) {
        return Err(value("`x` must contain only finite values."));
    }
    let dx: Vec<f64> = x.windows(2).map(|p| p[1] - p[0]).collect();
    if dx.iter().any(|&d| d <= 0.0) {
        return Err(value("`x` must be strictly increasing sequence."));
    }
    Ok((x, dx))
}

fn finite<T: Field>(y: &[T], name: &str) -> Result<()> {
    match y.iter().all(|y| y.re().is_finite() && y.im().is_finite()) {
        true => Ok(()),
        false => Err(value(format!("`{name}` must contain only finite values."))),
    }
}

/// The slopes of the lines between the points.
fn secants<T: Field>(y: &Rows<T>, dx: &[f64]) -> Rows<T> {
    let mut m = Rows::zeros(dx.len(), y.width);
    for (i, d) in dx.iter().enumerate() {
        m.set(i, |j| scale(y.row(i + 1)[j] - y.row(i)[j], 1.0 / d));
    }
    m
}

/// The cubics with these values and slopes at the points.
fn from_slopes<T: Field>(
    x: &Array,
    shape: &[usize],
    dx: &[f64],
    y: &Rows<T>,
    s: &Rows<T>,
) -> Result<PPoly> {
    let m = dx.len();
    let secant = secants(y, dx);
    let mut c = vec![T::zero(); 4 * m * y.width];
    for (i, &d) in dx.iter().enumerate() {
        for j in 0..y.width {
            let (a, b, slope) = (s.row(i)[j], s.row(i + 1)[j], secant.row(i)[j]);
            let t = scale(a + b - scale(slope, 2.0), 1.0 / d);
            let at = |order: usize| (order * m + i) * y.width + j;
            c[at(0)] = scale(t, 1.0 / d);
            c[at(1)] = scale(slope - a, 1.0 / d) - t;
            c[at(2)] = a;
            c[at(3)] = y.row(i)[j];
        }
    }
    let shape = [&[4, m], &shape[1..]].concat();
    Ok(PPoly {
        c: store(c, &shape)?,
        x: Array::from_vec(vector(x, "x")?, &[m + 1])?,
        basis: Basis::Power,
    })
}

/// `scipy.interpolate.CubicHermiteSpline`: cubics with the values `y` and the slopes `dydx` at `x`.
pub fn hermite(x: &Array, y: &Array, dydx: &Array) -> Result<PPoly> {
    if y.shape() != dydx.shape() {
        return Err(value("The shapes of `y` and `dydx` must be identical."));
    }
    let (_, dx) = points(x, y)?;
    with_number!(is_complex(y)? || is_complex(dydx)?, T => {
        let (ys, s) = (Rows::<T>::load(y)?, Rows::<T>::load(dydx)?);
        finite(&ys.data, "y")?;
        finite(&s.data, "dydx")?;
        from_slopes(x, y.shape(), &dx, &ys, &s)
    })
}

/// The values, which must be real for a method that compares them.
fn real_values(y: &Array, method: &str) -> Result<Rows<f64>> {
    if is_complex(y)? {
        return Err(value(format!(
            "`{method}` only works with real values for `y`."
        )));
    }
    let y = Rows::load(y)?;
    finite(&y.data, "y")?;
    Ok(y)
}

/// `scipy.interpolate.PchipInterpolator`: cubics that keep to the ups and downs of the data.
pub fn pchip(x: &Array, y: &Array) -> Result<PPoly> {
    let (_, dx) = points(x, y)?;
    let ys = real_values(y, "PchipInterpolator")?;
    let s = pchip_slopes(&dx, &ys);
    from_slopes(x, y.shape(), &dx, &ys, &s)
}

/// The slopes of Fritsch and Butland.
pub(super) fn pchip_slopes(dx: &[f64], y: &Rows<f64>) -> Rows<f64> {
    let m = secants(y, dx);
    let n = dx.len() + 1;
    let mut s = Rows::zeros(n, y.width);
    if n == 2 {
        s.set(0, |j| m.row(0)[j]);
        s.set(1, |j| m.row(0)[j]);
        return s;
    }
    let sign = |x: f64| if x == 0.0 { 0.0 } else { x.signum() };
    for i in 1..n - 1 {
        let (h0, h1) = (dx[i - 1], dx[i]);
        let (w1, w2) = (2.0 * h1 + h0, h1 + 2.0 * h0);
        s.set(i, |j| {
            let (a, b) = (m.row(i - 1)[j], m.row(i)[j]);
            match sign(a) != sign(b) || a == 0.0 || b == 0.0 {
                true => 0.0,
                false => 1.0 / ((w1 / a + w2 / b) / (w1 + w2)),
            }
        });
    }
    // A parabola through three points, held to the shape of the data.
    let end = |h0: f64, h1: f64, m0: f64, m1: f64| {
        let d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
        if sign(d) != sign(m0) {
            0.0
        } else if sign(m0) != sign(m1) && d.abs() > 3.0 * m0.abs() {
            3.0 * m0
        } else {
            d
        }
    };
    s.set(0, |j| end(dx[0], dx[1], m.row(0)[j], m.row(1)[j]));
    s.set(n - 1, |j| {
        end(dx[n - 2], dx[n - 3], m.row(n - 2)[j], m.row(n - 3)[j])
    });
    s
}

/// `scipy.interpolate.Akima1DInterpolator`: cubics that outliers disturb only nearby; `modified`
/// is `method="makima"`, which overshoots less where the data are flat.
pub fn akima(x: &Array, y: &Array, modified: bool) -> Result<PPoly> {
    let (_, dx) = points(x, y)?;
    let ys = real_values(y, "Akima1DInterpolator")?;
    let n = dx.len() + 1;
    let secant = secants(&ys, &dx);
    let mut s = Rows::zeros(n, ys.width);
    if n == 2 {
        s.set(0, |j| secant.row(0)[j]);
        s.set(1, |j| secant.row(0)[j]);
        return from_slopes(x, y.shape(), &dx, &ys, &s);
    }
    // The slopes with two more at each end.
    let lines: Vec<Vec<f64>> = (0..ys.width)
        .map(|j| {
            let mut m = vec![0.0; n + 3];
            for i in 0..n - 1 {
                m[i + 2] = secant.row(i)[j];
            }
            m[1] = 2.0 * m[2] - m[3];
            m[0] = 2.0 * m[1] - m[2];
            m[n + 1] = 2.0 * m[n] - m[n - 1];
            m[n + 2] = 2.0 * m[n + 1] - m[n];
            m
        })
        .collect();
    let weight = |m: &[f64], i: usize| {
        let d = (m[i + 1] - m[i]).abs();
        if modified {
            d + 0.5 * (m[i + 1] + m[i]).abs()
        } else {
            d
        }
    };
    let weights = |m: &[f64], i: usize| (weight(m, i + 2), weight(m, i));
    let largest = lines
        .iter()
        .flat_map(|m| (0..n).map(|i| weights(m, i)))
        .fold(f64::NEG_INFINITY, |a, (f1, f2)| a.max(f1 + f2));
    for i in 0..n {
        s.set(i, |j| {
            let m = &lines[j];
            let (f1, f2) = weights(m, i);
            match f1 + f2 > 1e-9 * largest {
                true => m[i + 1] + f2 / (f1 + f2) * (m[i + 2] - m[i + 1]),
                false => 0.5 * (m[i + 3] + m[i]),
            }
        });
    }
    from_slopes(x, y.shape(), &dx, &ys, &s)
}

/// What a [`cubic_spline`] satisfies at one end.
#[derive(Clone, Debug)]
pub enum Boundary {
    /// The first two (or last two) pieces are one cubic.
    NotAKnot,
    /// The spline and its first two derivatives are the same at both ends. It holds for both.
    Periodic,
    /// The first derivative, of the shape of one value.
    First(Array),
    /// The second derivative, of the shape of one value.
    Second(Array),
}

/// [`Boundary`] with the derivative in memory.
enum End<T> {
    NotAKnot,
    Periodic,
    First(Vec<T>),
    Second(Vec<T>),
}

impl<T: Field> End<T> {
    fn load(b: &Boundary, shape: &[usize]) -> Result<Self> {
        let get = |a: &Array| match a.shape() == shape {
            true => load::<T>(a, shape),
            false => Err(value(format!(
                "`deriv_value` shape {:?} is not the expected one {shape:?}.",
                a.shape()
            ))),
        };
        Ok(match b {
            Boundary::NotAKnot => End::NotAKnot,
            Boundary::Periodic => End::Periodic,
            Boundary::First(a) => End::First(get(a)?),
            Boundary::Second(a) => End::Second(get(a)?),
        })
    }
}

/// Solves with a tridiagonal matrix, given by its rows.
fn tridiagonal<T: Field>(rows: &[[f64; 3]], b: &mut Rows<T>) -> Result<()> {
    let n = rows.len();
    let band = 1.min(n - 1);
    let lu = BandLu::<T>::new(n, band, band, |i, j| T::parts(rows[i][j + 1 - i], 0.0))
        .map_err(|_| Error::LinAlg("singular matrix".into()))?;
    let x = faer::MatMut::from_row_major_slice_mut(&mut b.data, n, b.width);
    lu.solve(Trans::No, x);
    Ok(())
}

/// `scipy.interpolate.CubicSpline`: cubics with two continuous derivatives.
pub fn cubic_spline(x: &Array, y: &Array, start: Boundary, end: Boundary) -> Result<PPoly> {
    let (x_in, dx) = points(x, y)?;
    let derivative = |b: &Boundary| match b {
        Boundary::First(a) | Boundary::Second(a) => is_complex(a),
        _ => Ok(false),
    };
    with_number!(is_complex(y)? || derivative(&start)? || derivative(&end)?, T => {
        let ys = Rows::<T>::load(y)?;
        finite(&ys.data, "y")?;
        let shape = &y.shape()[1..];
        let (start, end) = (End::load(&start, shape)?, End::load(&end, shape)?);
        let s = match ys.width {
            0 => Rows::zeros(x_in.len(), 0),
            _ => spline_slopes(&x_in, &dx, &ys, start, end)?,
        };
        from_slopes(x, y.shape(), &dx, &ys, &s)
    })
}

fn spline_slopes<T: Field>(
    x: &[f64],
    dx: &[f64],
    y: &Rows<T>,
    mut start: End<T>,
    mut end: End<T>,
) -> Result<Rows<T>> {
    let (n, w) = (x.len(), y.width);
    let m = secants(y, dx);
    let periodic = matches!(start, End::Periodic);
    if n == 2 {
        // A line.
        if matches!(start, End::NotAKnot | End::Periodic) {
            start = End::First(m.row(0).to_vec());
        }
        if matches!(end, End::NotAKnot | End::Periodic) {
            end = End::First(m.row(0).to_vec());
        }
    } else if n == 3 && periodic {
        let mut s = Rows::zeros(3, w);
        let total = 1.0 / dx[0] + 1.0 / dx[1];
        for i in 0..3 {
            s.set(i, |j| {
                let sum = scale(m.row(0)[j], 1.0 / dx[0]) + scale(m.row(1)[j], 1.0 / dx[1]);
                scale(sum, 1.0 / total)
            });
        }
        return Ok(s);
    } else if n == 3 && matches!((&start, &end), (End::NotAKnot, End::NotAKnot)) {
        // A parabola.
        let mut s = Rows::zeros(3, w);
        for i in 0..3 {
            s.set(i, |j| {
                let (a, b) = (m.row(0)[j], m.row(1)[j]);
                let bend = scale(b - a, 1.0 / (dx[0] + dx[1]));
                a + scale(bend, 2.0 * x[i] - x[0] - x[1])
            });
        }
        return Ok(s);
    }
    let mut rows = vec![[0.0; 3]; n];
    let mut b = Rows::<T>::zeros(n, w);
    // Row i for the distances before and after point i and the slopes there.
    let inner = |b: &mut Rows<T>, i: usize, before: usize, after: usize| {
        let (h0, h1) = (dx[before], dx[after]);
        b.set(i, |j| {
            scale(m.row(before)[j], 3.0 * h1) + scale(m.row(after)[j], 3.0 * h0)
        });
        [h1, 2.0 * (h0 + h1), h0]
    };
    for (i, row) in rows.iter_mut().enumerate().take(n - 1).skip(1) {
        *row = inner(&mut b, i, i - 1, i);
    }
    if periodic && n > 3 {
        // The slope at the last point is that at the first. Without the one before it, the rest is
        // tridiagonal.
        rows[0] = inner(&mut b, 0, n - 2, 0);
        let last = rows[n - 2];
        let k = n - 2;
        let mut one = Rows::<T>::zeros(k, w);
        one.data.copy_from_slice(&b.data[..k * w]);
        let mut two = Rows::<T>::zeros(k, 1);
        two.data[0] = T::parts(-rows[0][0], 0.0);
        two.data[k - 1] = T::parts(-rows[k - 1][2], 0.0);
        tridiagonal(&rows[..k], &mut one)?;
        tridiagonal(&rows[..k], &mut two)?;
        let (first, before) = (two.data[0].re(), two.data[k - 1].re());
        let pivot = last[1] + last[2] * first + last[0] * before;
        let mut s = Rows::zeros(n, w);
        s.set(k, |j| {
            let known = scale(one.row(0)[j], last[2]) + scale(one.row(k - 1)[j], last[0]);
            scale(b.row(k)[j] - known, 1.0 / pivot)
        });
        let edge = s.row(k).to_vec();
        for (i, t) in two.data.iter().enumerate() {
            s.set(i, |j| one.row(i)[j] + scale(edge[j], t.re()));
        }
        let first = s.row(0).to_vec();
        s.set(n - 1, |j| first[j]);
        return Ok(s);
    }
    // The distances and slopes at an end, from there on.
    let mut finish = |at: usize, h: [f64; 2], i: [usize; 2], bc: End<T>, sign: f64| {
        let first = at == 0;
        let mut row = |own: f64, next: f64| {
            rows[at] = if first {
                [0.0, own, next]
            } else {
                [next, own, 0.0]
            };
        };
        match bc {
            End::First(v) => {
                row(1.0, 0.0);
                b.set(at, |j| v[j]);
            }
            End::Second(v) => {
                row(2.0 * h[0], h[0]);
                b.set(at, |j| {
                    scale(m.row(i[0])[j], 3.0 * h[0]) - scale(v[j], sign * 0.5 * h[0] * h[0])
                });
            }
            _ => {
                let d = h[0] + h[1];
                row(h[1], d);
                b.set(at, |j| {
                    let near = scale(m.row(i[0])[j], (h[0] + 2.0 * d) * h[1]);
                    scale(near + scale(m.row(i[1])[j], h[0] * h[0]), 1.0 / d)
                });
            }
        }
    };
    let far = usize::from(n > 2);
    finish(0, [dx[0], dx[far]], [0, far], start, 1.0);
    finish(
        n - 1,
        [dx[n - 2], dx[n - 2 - far]],
        [n - 2, n - 2 - far],
        end,
        -1.0,
    );
    tridiagonal(&rows, &mut b)?;
    Ok(b)
}
