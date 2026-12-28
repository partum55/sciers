//! Integrals of functions known at some points.

use numers::{Array, Order, Result, resolve_axis};

use super::{by, value};
use crate::field::{Field, lend, load, store, with_field, work_dtype};

/// Where samples were taken.
#[derive(Clone, Copy, Debug)]
pub enum Spacing<'a> {
    /// At this distance from each other.
    Even(f64),
    /// At these points: as many as there are samples along the axis, or an array of the shape of
    /// the samples.
    At(&'a Array),
}

/// The integral of one line of `n` samples `y` with the distances `h` between them.
trait Rule {
    /// Whether it gives the integrals up to each of the samples but the first.
    const CUMULATIVE: bool;

    fn line<T: Field>(y: impl Fn(usize) -> T, n: usize, h: Steps<'_, T>, out: &mut Vec<T>);
}

/// The distances between the samples of a line.
#[derive(Clone, Copy)]
enum Steps<'a, T> {
    Even(T),
    Each(&'a [T]),
}

impl<T: Copy> Steps<'_, T> {
    fn at(self, i: usize) -> T {
        match self {
            Steps::Even(h) => h,
            Steps::Each(h) => h[i],
        }
    }
}

/// `a` with `axis` as its last one.
fn axis_last(a: &Array, axis: usize) -> Result<Array> {
    let order: Vec<usize> = (0..a.ndim()).filter(|&i| i != axis).chain([axis]).collect();
    a.permute(&order)
}

/// The distances between the samples: of all lines, or of one line after the other.
fn distances<T: Field>(
    y: &Array,
    spacing: Spacing<'_>,
    axis: usize,
    shape: &[usize],
) -> Result<(Vec<T>, bool)> {
    let n = y.shape()[axis];
    let diff = |x: &[T]| x.windows(2).map(|w| w[1] - w[0]).collect::<Vec<T>>();
    match spacing {
        Spacing::Even(_) => Ok((Vec::new(), false)),
        Spacing::At(x) if x.ndim() == 1 => {
            if x.len() != n {
                return Err(value(
                    "If given, length of x along axis must be the same as y.",
                ));
            }
            Ok((diff(&lend::<T>(x, x.shape())?), false))
        }
        Spacing::At(x) => {
            if x.ndim() != y.ndim() {
                return Err(value("If given, shape of x must be 1-D or the same as y."));
            }
            if x.shape()[axis] != n {
                return Err(value(
                    "If given, length of x along axis must be the same as y.",
                ));
            }
            let x = load::<T>(&axis_last(&x.broadcast_to(y.shape())?, axis)?, shape)?;
            Ok((x.chunks_exact(n.max(1)).flat_map(diff).collect(), true))
        }
    }
}

/// Applies a rule to each line along `axis`.
fn integrate<R: Rule>(y: &Array, spacing: Spacing<'_>, axis: isize) -> Result<Array> {
    let dtype = match spacing {
        Spacing::Even(_) => work_dtype(&[y])?,
        Spacing::At(x) => work_dtype(&[y, x])?,
    };
    let axis = resolve_axis(axis, y.ndim())?;
    let n = y.shape()[axis];
    let moved = axis_last(y, axis)?;
    let mut shape = moved.shape().to_vec();
    let result = with_field!(dtype, S => {
        type T = <S as Field>::Wide;
        // Sums are of double precision, but the samples need no copy for that.
        let samples = lend::<S>(&moved, &shape)?;
        let (steps, each) = distances::<T>(y, spacing, axis, &shape)?;
        let mut out = Vec::new();
        for (i, line) in samples.chunks_exact(n.max(1)).enumerate() {
            let h = match spacing {
                Spacing::Even(h) => Steps::Even(T::parts(h, 0.0)),
                _ if each => Steps::Each(&steps[i * (n - 1)..][..n - 1]),
                _ => Steps::Each(&steps),
            };
            R::line(|i| line[i].widen(), n, h, &mut out);
        }
        shape.pop();
        if R::CUMULATIVE {
            shape.push(n - 1);
        } else if n == 0 {
            out = vec![T::zero(); shape.iter().product()];
        }
        store(out, &shape)?
    });
    let result = if R::CUMULATIVE {
        // The last axis goes back to its place.
        let last = result.ndim() - 1;
        let mut order: Vec<usize> = (0..last).collect();
        order.insert(axis, last);
        result.permute(&order)?.copy(Order::C)
    } else {
        result
    };
    result.astype(dtype)
}

fn not_empty(y: &Array, axis: isize) -> Result<usize> {
    match y.shape()[resolve_axis(axis, y.ndim())?] {
        0 => Err(value("At least one point is required along `axis`.")),
        n => Ok(n),
    }
}

/// `scipy.integrate.trapezoid`: the integral along `axis` by the trapezoidal rule.
///
/// ```
/// use sciers::Array;
/// use sciers::integrate::{Spacing, trapezoid};
///
/// let y = Array::from_vec(vec![1.0, 2.0, 3.0], &[3])?;
/// let i = trapezoid(&y, Spacing::Even(0.5), -1)?;
/// assert_eq!(i.to_vec::<f64>(), Some(vec![2.0]));
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn trapezoid(y: &Array, spacing: Spacing<'_>, axis: isize) -> Result<Array> {
    struct Trapezoid;
    impl Rule for Trapezoid {
        const CUMULATIVE: bool = false;

        fn line<T: Field>(y: impl Fn(usize) -> T, n: usize, h: Steps<'_, T>, out: &mut Vec<T>) {
            // Sums side by side: one alone would wait for each of its additions.
            const LANES: usize = 8;
            let mut sums = [T::zero(); LANES];
            let mut start = 1;
            while start < n {
                for (l, sum) in sums.iter_mut().enumerate().take(n - start) {
                    let i = start + l;
                    *sum += h.at(i - 1) * (y(i - 1) + y(i));
                }
                start += LANES;
            }
            let sum = sums.into_iter().fold(T::zero(), |a, b| a + b);
            out.push(by(sum, 0.5));
        }
    }
    let r = integrate::<Trapezoid>(y, spacing, axis)?;
    if r.dtype().is_complex() {
        return Ok(r);
    }
    // The precision is that of the samples.
    r.astype(work_dtype(&[y])?)
}

/// `scipy.integrate.cumulative_trapezoid`: the integrals from the first sample to each of the
/// others by the trapezoidal rule.
pub fn cumulative_trapezoid(y: &Array, spacing: Spacing<'_>, axis: isize) -> Result<Array> {
    struct Cumulative;
    impl Rule for Cumulative {
        const CUMULATIVE: bool = true;

        fn line<T: Field>(y: impl Fn(usize) -> T, n: usize, h: Steps<'_, T>, out: &mut Vec<T>) {
            let mut sum = T::zero();
            for i in 1..n {
                sum += by(h.at(i - 1) * (y(i - 1) + y(i)), 0.5);
                out.push(sum);
            }
        }
    }
    not_empty(y, axis)?;
    integrate::<Cumulative>(y, spacing, axis)
}

/// `a / b`, or 0 where `b` is 0.
fn ratio<T: Field>(a: T, b: T) -> T {
    if b == T::zero() { T::zero() } else { a.over(b) }
}

/// `scipy.integrate.simpson`: the integral along `axis` by Simpson's rule, with a correction for
/// the last interval if their number is odd.
pub fn simpson(y: &Array, spacing: Spacing<'_>, axis: isize) -> Result<Array> {
    struct Simpson;
    impl Rule for Simpson {
        const CUMULATIVE: bool = false;

        fn line<T: Field>(y: impl Fn(usize) -> T, n: usize, h: Steps<'_, T>, out: &mut Vec<T>) {
            let two = T::parts(2.0, 0.0);
            let mut sum = T::zero();
            if n == 2 {
                out.push(by(h.at(0) * (y(0) + y(1)), 0.5));
                return;
            }
            let even = n.is_multiple_of(2);
            let end = if even { n - 3 } else { n - 1 };
            for i in (0..end).step_by(2) {
                let (h0, h1) = (h.at(i), h.at(i + 1));
                if h0 == h1 {
                    sum += by(h0, 1.0 / 3.0) * (y(i) + y(i + 2) + by(y(i + 1), 4.0));
                    continue;
                }
                let (total, product) = (h0 + h1, h0 * h1);
                let r = ratio(h0, h1);
                sum += by(total, 1.0 / 6.0)
                    * (y(i) * (two - ratio(T::one(), r))
                        + y(i + 1) * (total * ratio(total, product))
                        + y(i + 2) * (two - r));
            }
            if even {
                // The last interval, from the parabola through the last three points
                // (Cartwright).
                let (h0, h1) = (h.at(n - 3), h.at(n - 2));
                let alpha = ratio(by(h1 * h1, 2.0) + by(h0 * h1, 3.0), by(h1 + h0, 6.0));
                let beta = ratio(h1 * h1 + by(h0 * h1, 3.0), by(h0, 6.0));
                let eta = ratio(h1 * h1 * h1, by(h0 * (h0 + h1), 6.0));
                sum += alpha * y(n - 1) + beta * y(n - 2) - eta * y(n - 3);
            }
            out.push(sum);
        }
    }
    not_empty(y, axis)?;
    integrate::<Simpson>(y, spacing, axis)
}

/// The integral over the first of two intervals, from the parabola through three points.
fn first<T: Field>(f: [T; 3], h: [T; 2]) -> T {
    let [x21, x32] = h;
    let x31 = x21 + x32;
    let a = ratio(x21, x31);
    let c = a * ratio(x21, x32);
    let three = T::parts(3.0, 0.0);
    by(x21, 1.0 / 6.0) * ((three - a) * f[0] + (three + c + a) * f[1] - c * f[2])
}

/// `scipy.integrate.cumulative_simpson`: the integrals from the first sample to each of the others
/// by Simpson's rule, each interval from the parabola through three points. Points must increase.
pub fn cumulative_simpson(y: &Array, spacing: Spacing<'_>, axis: isize) -> Result<Array> {
    struct Cumulative;
    impl Rule for Cumulative {
        const CUMULATIVE: bool = true;

        fn line<T: Field>(y: impl Fn(usize) -> T, n: usize, h: Steps<'_, T>, out: &mut Vec<T>) {
            let n = n - 1;
            let mut sum = T::zero();
            for i in 0..n {
                sum += if n == 1 {
                    by(h.at(0) * (y(0) + y(1)), 0.5)
                } else if i % 2 == 0 && i + 1 < n {
                    first([y(i), y(i + 1), y(i + 2)], [h.at(i), h.at(i + 1)])
                } else {
                    first([y(i + 1), y(i), y(i - 1)], [h.at(i), h.at(i - 1)])
                };
                out.push(sum);
            }
        }
    }
    let n = not_empty(y, axis)?;
    if let Spacing::At(x) = spacing
        && n > 2
    {
        let axis = match x.ndim() {
            1 => 0,
            ndim => resolve_axis(axis, ndim)?,
        };
        let x = axis_last(x, axis)?;
        let len = x.shape()[x.ndim() - 1].max(1);
        let points = load::<f64>(&x, x.shape())?;
        let up = |line: &[f64]| line.windows(2).all(|w| w[1] > w[0]);
        if !points.chunks_exact(len).all(up) {
            return Err(value("Input x must be strictly increasing."));
        }
    }
    integrate::<Cumulative>(y, spacing, axis)
}

/// `scipy.integrate.romb`: the integral along `axis` of `2^k + 1` samples at a distance of `dx` by
/// Romberg's method, and the table of extrapolations for the first line, row by row.
pub fn romb(y: &Array, dx: f64, axis: isize) -> Result<(Array, Vec<Vec<f64>>)> {
    let axis = resolve_axis(axis, y.ndim())?;
    let n = y.shape()[axis];
    if n < 2 || !(n - 1).is_power_of_two() {
        return Err(value(
            "Number of samples must be one plus a non-negative power of 2.",
        ));
    }
    let moved = axis_last(y, axis)?;
    let shape = &moved.shape()[..y.ndim() - 1];
    let mut table = Vec::new();
    with_field!(work_dtype(&[y])?, S => {
        let samples = lend::<S>(&moved, moved.shape())?;
        let mut out = Vec::new();
        for (i, y) in samples.chunks_exact(n).enumerate() {
            let rows = romberg(y, dx);
            out.push(rows[rows.len() - 1][rows.len() - 1]);
            if i == 0 {
                table = rows.iter().map(|r| r.iter().map(|x| x.re()).collect()).collect();
            }
        }
        Ok((store(out, shape)?, table))
    })
}

/// The table of extrapolations.
fn romberg<S: Field>(y: &[S], dx: f64) -> Vec<Vec<S::Wide>> {
    let intervals = y.len() - 1;
    let mut h = intervals as f64 * dx;
    let mut rows = vec![vec![by(y[0].widen() + y[intervals].widen(), 0.5 * h)]];
    let mut step = intervals;
    while step > 1 {
        let mut sum = S::Wide::zero();
        for &y in y[step / 2..].iter().step_by(step) {
            sum += y.widen();
        }
        let last = &rows[rows.len() - 1];
        let mut row = vec![by(last[0] + by(sum, h), 0.5)];
        let mut power = 1.0;
        for (j, &before) in last.iter().enumerate() {
            power *= 4.0;
            let x = row[j];
            row.push(x + by(x - before, 1.0 / (power - 1.0)));
        }
        rows.push(row);
        step /= 2;
        h /= 2.0;
    }
    rows
}
