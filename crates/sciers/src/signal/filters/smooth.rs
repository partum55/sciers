//! Smoothing: the Savitzky-Golay filter and the Whittaker-Henderson one.

use numers::poly::{Cov, polyfit};
use numers::{Array, DType, Error, Result};

use super::{real, value, vector};
use crate::field::{Field, lend, load, store, with_field};
use crate::linalg::lstsq;
use crate::ndimage::{Boundary, Mode, correlate1d};
use crate::optimize::{bracket, brent};
use crate::special::binom;

fn factorial(n: usize) -> f64 {
    (1..=n).map(|i| i as f64).product()
}

/// `scipy.signal.savgol_coeffs`: the weights that give, from `window_length` samples `delta`
/// apart, the derivative `deriv` at the position `pos` (the centre if `None`) of the polynomial of
/// degree `polyorder` fitted to them. In the order of a convolution if `convolution`, else of a
/// dot product.
pub fn savgol_coeffs(
    window_length: usize,
    polyorder: usize,
    deriv: usize,
    delta: f64,
    pos: Option<f64>,
    convolution: bool,
) -> Result<Array> {
    if polyorder >= window_length {
        return Err(value("polyorder must be less than window_length.".into()));
    }
    let pos = pos.unwrap_or((window_length - 1) as f64 / 2.0);
    if !(0.0..window_length as f64).contains(&pos) {
        return Err(value(
            "pos must be nonnegative and less than window_length.".into(),
        ));
    }
    if deriv > polyorder {
        return vector(vec![0.0; window_length]);
    }
    let mut x: Vec<f64> = (0..window_length).map(|i| i as f64 - pos).collect();
    if convolution {
        x.reverse();
    }
    let powers: Vec<f64> = (0..=polyorder)
        .flat_map(|k| x.iter().map(move |x| x.powi(k as i32)))
        .collect();
    let a = Array::from_vec(powers, &[polyorder + 1, window_length])?;
    let mut y = vec![0.0; polyorder + 1];
    y[deriv] = factorial(deriv) / delta.powi(deriv as i32);
    Ok(lstsq(&a, &vector(y)?, Some(f64::EPSILON))?.x)
}

/// `scipy.signal.savgol_filter` along `axis`: `x` smoothed, or its derivative `deriv` for samples
/// `delta` apart, by fits of polynomials of degree `polyorder` to `window_length` samples. Beyond
/// the edges `x` is continued as `boundary` says; with `None` the polynomials fitted to the first
/// and last windows give the values near the edges.
pub fn savgol_filter(
    x: &Array,
    window_length: usize,
    polyorder: usize,
    deriv: usize,
    delta: f64,
    axis: usize,
    boundary: Option<Boundary>,
) -> Result<Array> {
    let x = match x.dtype() {
        DType::F32 | DType::F64 => x.clone(),
        _ => x.astype(DType::F64)?,
    };
    if axis >= x.ndim() {
        return Err(Error::Value("axis is out of bounds".into()));
    }
    let coeffs = real(&savgol_coeffs(
        window_length,
        polyorder,
        deriv,
        delta,
        None,
        false,
    )?)?;
    let n = x.shape()[axis];
    if boundary.is_none() && window_length > n {
        return Err(value(
            "If mode is 'interp', window_length must be less than or equal to the size of x."
                .into(),
        ));
    }
    // Weights in the order of a dot product, and centred as a convolution with them reversed.
    let origin = if window_length.is_multiple_of(2) {
        -1
    } else {
        0
    };
    let zeros = Boundary {
        mode: Mode::Constant,
        cval: 0.0,
    };
    let y = correlate1d(&x, &coeffs, axis, boundary.unwrap_or(zeros), origin, None)?;
    if boundary.is_some() {
        return Ok(y);
    }
    let half = window_length / 2;
    let at = vector((0..window_length).map(|i| i as f64).collect())?;
    let shape = x.shape();
    let inner: usize = shape[axis + 1..].iter().product();
    let count = shape[..axis].iter().product::<usize>() * inner;
    // The place of sample `i` of line `c`.
    let place = |i: usize, c: usize| (c / inner * n + i) * inner + c % inner;
    with_field!(x.dtype(), T => {
        let samples = lend::<T>(&x, shape)?;
        let mut out = load::<T>(&y, shape)?;
        // The first and the last window, and the samples each gives.
        for (start, from) in [(0, 0), (n - window_length, n - half)] {
            let window = (start..start + window_length)
                .flat_map(|i| (0..count).map(move |c| (i, c)))
                .map(|(i, c)| samples[place(i, c)].re());
            let window = Array::from_vec(window.collect(), &[window_length, count])?;
            let fit = real(&polyfit(&at, &window, polyorder, None, None, Cov::None)?.coef)?;
            for i in from..from + half {
                let t = (i - start) as f64;
                for c in 0..count {
                    // Horner's rule on the derivative, highest power first.
                    let value = (0..(polyorder + 1).saturating_sub(deriv)).fold(0.0, |sum, k| {
                        let power = polyorder - k;
                        let factor = factorial(power) / factorial(power - deriv);
                        sum * t + factor * fit[k * count + c]
                    });
                    out[place(i, c)] = T::parts(value / delta.powi(deriv as i32), 0.0);
                }
            }
        }
        store(out, shape)
    })
}

/// The result of [`whittaker_henderson`].
#[derive(Clone, Debug)]
pub struct Smoothed {
    /// The smoothed signal.
    pub x: Array,
    /// The penalty used.
    pub lambda: f64,
    /// Whether the system could not be solved and the polynomial was taken instead.
    pub unstable: bool,
}

/// The Cholesky factor `l` of a symmetric band matrix, `band[i * (p + 1) + d]` being element
/// `(i + d, i)`, and `false` if it is not positive definite.
fn cholesky(band: &mut [f64], n: usize, p: usize) -> bool {
    let w = p + 1;
    for j in 0..n {
        for d in 0..w.min(n - j) {
            let i = j + d;
            let mut sum = band[j * w + d];
            for k in i.saturating_sub(p)..j {
                sum -= band[k * w + (i - k)] * band[k * w + (j - k)];
            }
            if d == 0 {
                if sum <= 0.0 || sum.is_nan() {
                    return false;
                }
                band[j * w] = sum.sqrt();
            } else {
                band[j * w + d] = sum / band[j * w];
            }
        }
    }
    true
}

/// The data of the smoother.
struct Whittaker<'a> {
    y: &'a [f64],
    order: usize,
    weights: Option<&'a [f64]>,
    /// The coefficients of the difference of this order.
    difference: Vec<f64>,
}

impl Whittaker<'_> {
    /// The weighted least squares polynomial of degree `order - 1`.
    fn polynomial(&self) -> Result<Vec<f64>> {
        let n = self.y.len();
        let w = |i: usize| self.weights.map_or(1.0, |w| w[i]);
        let t = |i: usize| (2 * i) as f64 / (n - 1) as f64 - 1.0;
        let v: Vec<f64> = (0..n)
            .flat_map(|i| (0..self.order).map(move |k| w(i) * t(i).powi(k as i32)))
            .collect();
        let v = Array::from_vec(v, &[n, self.order])?;
        let rhs = vector((0..n).map(|i| w(i) * self.y[i]).collect())?;
        let c = real(&lstsq(&v, &rhs, None)?.x)?;
        Ok((0..n)
            .map(|i| c.iter().rev().fold(0.0, |sum, &c| sum * t(i) + c))
            .collect())
    }

    /// The solution of `(w + lambda d' d) x = w y`, the logarithm of the determinant of the matrix
    /// and whether it could not be solved.
    fn solve(&self, lambda: f64) -> Result<(Vec<f64>, f64, bool)> {
        let (n, p) = (self.y.len(), self.order);
        let w = p + 1;
        let d = &self.difference;
        let mut band = vec![0.0; n * w];
        for row in 0..n - p {
            for i in 0..w {
                for j in i..w {
                    band[(row + i) * w + (j - i)] += d[i] * d[j];
                }
            }
        }
        band.iter_mut().for_each(|v| *v *= lambda);
        // So large a penalty that the weights would be lost to rounding.
        let lost = match self.weights {
            None => lambda * f64::EPSILON > 8.0,
            Some(weights) => (0..n).all(|i| band[i * w] == band[i * w] + weights[i] * 8.0),
        };
        let mut x: Vec<f64> = self.y.to_vec();
        for i in 0..n {
            let weight = self.weights.map_or(1.0, |w| w[i]);
            band[i * w] += weight;
            x[i] *= weight;
        }
        let penalty = |logdet: f64| (n - p) as f64 * lambda.ln() + logdet;
        if lost || !cholesky(&mut band, n, p) {
            let logdet = penalty(log_difference_determinant(p, n));
            return Ok((self.polynomial()?, logdet, !lost));
        }
        for i in 0..n {
            for k in i.saturating_sub(p)..i {
                x[i] -= band[k * w + (i - k)] * x[k];
            }
            x[i] /= band[i * w];
        }
        for i in (0..n).rev() {
            for k in i + 1..n.min(i + w) {
                x[i] -= band[i * w + (k - i)] * x[k];
            }
            x[i] /= band[i * w];
        }
        let logdet = 2.0 * (0..n).map(|i| band[i * w].ln()).sum::<f64>();
        Ok((x, logdet, false))
    }

    /// The restricted marginal likelihood of a penalty.
    fn likelihood(&self, lambda: f64) -> Result<f64> {
        let (n, p) = (self.y.len(), self.order);
        let (x, logdet, _) = self.solve(lambda)?;
        let weight = |i: usize| self.weights.map_or(1.0, |w| w[i]);
        let fit: f64 = (0..n).map(|i| weight(i) * (self.y[i] - x[i]).powi(2)).sum();
        let rough: f64 = x
            .windows(p + 1)
            .map(|s| {
                let d: f64 = s.iter().zip(&self.difference).map(|(x, d)| x * d).sum();
                d * d
            })
            .sum();
        let free = (n - p) as f64;
        let mut reml = free * (1.0 + ((fit + lambda * rough) / free).ln());
        reml -= free * lambda.ln() + log_difference_determinant(p, n);
        reml += logdet;
        Ok(-0.5 * reml)
    }
}

/// `ln det(d d')` of the difference matrix of the order `p` on `n` points.
fn log_difference_determinant(p: usize, n: usize) -> f64 {
    let n = n as f64;
    if p == 1 {
        return n.ln();
    }
    let sum: f64 = (1..=p)
        .map(|i| {
            let i = i as f64;
            (binom(n + i - 1.0, 2.0 * i - 1.0) / binom(2.0 * i, i)).ln()
        })
        .sum();
    sum + binom(2.0 * p as f64, p as f64).ln()
}

/// `scipy.signal.whittaker_henderson`: the `x` that minimizes
/// `sum w (y - x)^2 + lambda sum (diff^order x)^2`, with `lambda` chosen by the restricted marginal
/// likelihood if `None`.
pub fn whittaker_henderson(
    signal: &Array,
    lambda: Option<f64>,
    order: usize,
    weights: Option<&Array>,
) -> Result<Smoothed> {
    if signal.ndim() != 1 {
        return Err(value("signal must be 1-D".into()));
    }
    let y = real(signal)?;
    if order == 0 || y.len() <= order {
        return Err(value(format!(
            "Input array signal must be at least of shape ({},); got {}.",
            order + 1,
            y.len()
        )));
    }
    let weights = weights.map(real).transpose()?;
    // The coefficients of `(x - 1)^order`, lowest power first.
    let difference = (0..=order)
        .map(|i| {
            binom(order as f64, i as f64)
                * if (order - i).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                }
        })
        .collect();
    let data = Whittaker {
        y: &y,
        order,
        weights: weights.as_deref(),
        difference,
    };
    let lambda = match lambda {
        Some(lambda) => lambda,
        None => {
            let mut criterion = |x: f64| data.likelihood(x.exp()).map(|v| -v);
            let around = bracket(&mut criterion, -10.0, 10.0, 110.0, 1000)?;
            brent(&mut criterion, &around, 1.48e-8, 500)?.x.exp()
        }
    };
    if lambda < 0.0 || lambda.is_nan() {
        return Err(value(format!(
            "Parameter lamb must be string 'reml' or a non-negative float; got lamb={lambda}."
        )));
    }
    let (x, unstable) = if lambda == 0.0 {
        (y.clone(), false)
    } else {
        let (x, _, unstable) = data.solve(lambda)?;
        (x, unstable)
    };
    Ok(Smoothed {
        x: vector(x)?,
        lambda,
        unstable,
    })
}
