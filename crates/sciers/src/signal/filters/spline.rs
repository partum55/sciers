//! B-splines on equally spaced points and the recursive filters that give their coefficients.

use numers::{Array, DType, Order, Result};

use super::{real, value, vector};
use crate::field::{Field, load, store, with_field, work_dtype};
use crate::signal::exp;

/// The index within `0..n` of `i` in a signal mirrored about the edges of its end elements.
fn mirrored(i: isize, n: usize) -> usize {
    let n = n as isize;
    let i = i.rem_euclid(2 * n);
    (if i < n { i } else { 2 * n - 1 - i }) as usize
}

/// The lines and their length of a 1-D or 2-D signal.
fn lines(signal: &Array) -> Result<(usize, usize)> {
    match *signal.shape() {
        [n] if n > 0 => Ok((1, n)),
        [m, n] if n > 0 => Ok((m, n)),
        [_] | [_, _] => Err(value("Input is empty".into())),
        _ => Err(value("Input must be 1D or 2D".into())),
    }
}

/// `scipy.signal.sepfir2d`: a 2-D array convolved along its rows with `hrow` and then along its
/// columns with `hcol`, both of odd length, with the edges mirrored.
pub fn sepfir2d(input: &Array, hrow: &Array, hcol: &Array) -> Result<Array> {
    let &[m, n] = input.shape() else {
        return Err(value("input must be a 2D array".into()));
    };
    if hrow.ndim() != 1 || hcol.ndim() != 1 || hrow.shape()[0] % 2 != 1 || hcol.shape()[0] % 2 != 1
    {
        return Err(value("hrow and hcol must be odd length".into()));
    }
    with_field!(work_dtype(&[input])?, T => {
        let x = load::<T>(input, input.shape())?;
        let filter = |h: &Array| load::<T>(h, h.shape());
        let (hrow, hcol) = (filter(hrow)?, filter(hcol)?);
        // `out[i] += h * x[i]`: all sums at once, each in the order of the coefficients.
        let add = |out: &mut [T], x: &[T], h: T| {
            crate::par::simd(|| out.iter_mut().zip(x).for_each(|(o, &x)| *o += h * x))
        };
        let half = hrow.len() / 2;
        let mut rows = vec![T::zero(); m * n];
        let mut wide = vec![T::zero(); n + 2 * half];
        for (out, line) in rows.chunks_mut(n.max(1)).zip(x.chunks(n.max(1))) {
            for (j, w) in wide.iter_mut().enumerate() {
                *w = line[mirrored(j as isize - half as isize, n)];
            }
            for (k, &h) in hrow.iter().enumerate() {
                add(out, &wide[2 * half - k..], h);
            }
        }
        let half = (hcol.len() / 2) as isize;
        let mut out = vec![T::zero(); m * n];
        for (i, out) in out.chunks_mut(n.max(1)).enumerate() {
            for (k, &h) in hcol.iter().enumerate() {
                let r = mirrored(i as isize + half - k as isize, m);
                add(out, &rows[r * n..][..n], h);
            }
        }
        store::<T>(out, &[m, n])
    })
}

/// The precision up to which the initial states are summed.
fn summed(precision: f64, dtype: DType) -> f64 {
    let usual = match dtype {
        DType::F32 | DType::C64 => 1e-6,
        _ => 1e-11,
    };
    if precision <= 0.0 || precision > 1.0 {
        usual
    } else {
        precision
    }
}

/// The sum of `weight(k) * at(k)` over `k < n` up to the first weight whose square is at most
/// `tolerance`.
fn series<T: Field>(
    n: usize,
    tolerance: f64,
    weight: impl Fn(usize) -> T,
    at: impl Fn(usize) -> T,
) -> Result<T> {
    let mut sum = T::zero();
    for k in 0..n {
        let w = weight(k);
        sum += w * at(k);
        let size = w.modulus();
        // As SciPy, which gives up if only the last term was small enough.
        if size * size <= tolerance && k + 1 < n {
            return Ok(sum);
        }
    }
    Err(value(
        "Sum to find symmetric boundary conditions did not converge.".into(),
    ))
}

/// The output of the symmetric first order filter for one line.
fn first_order<T: Field>(x: &[T], c0: T, z1: T, precision: f64) -> Result<Vec<T>> {
    let n = x.len();
    let power = |k: usize| (0..=k).fold(T::one(), |p, _| p * z1);
    let mut forward = Vec::with_capacity(n);
    // `power` costs `k`, and `k` stays small where the sum converges.
    let start = x[0] + series(n, precision * precision, power, |k| x[k])?;
    forward.push(start);
    for i in 1..n {
        forward.push(x[i] + z1 * forward[i - 1]);
    }
    let mut out = vec![T::zero(); n];
    out[n - 1] = (c0 * forward[n - 1]).over(T::one() - z1);
    for i in (0..n - 1).rev() {
        out[i] = c0 * forward[i] + z1 * out[i + 1];
    }
    Ok(out)
}

/// `scipy.signal.symiirorder1`: the filter `c0 / ((1 - z1 / z) (1 - z1 z))` along the last axis of
/// a signal mirrored at its ends, `|z1| < 1`. The initial state is summed up to `precision`, a
/// negative one for the usual of the dtype.
pub fn symiirorder1(
    signal: &Array,
    c0: (f64, f64),
    z1: (f64, f64),
    precision: f64,
) -> Result<Array> {
    let (_, n) = lines(signal)?;
    if z1.0.hypot(z1.1) >= 1.0 {
        return Err(value("|z1| must be less than 1.0".into()));
    }
    let dtype = work_dtype(&[signal])?;
    let precision = summed(precision, dtype);
    with_field!(dtype, T => {
        let x = load::<T>(signal, signal.shape())?;
        let (c0, z1) = (T::parts(c0.0, c0.1), T::parts(z1.0, z1.1));
        let mut out = Vec::with_capacity(x.len());
        for line in x.chunks(n) {
            out.extend(first_order(line, c0, z1, precision)?);
        }
        store::<T>(out, signal.shape())
    })
}

/// The impulse response of the two poles `r e^(+-i omega)`, scaled to the sum 1 of the filter.
fn causal(k: usize, cs: f64, r: f64, omega: f64) -> f64 {
    let power = cs * r.powi(k as i32);
    if omega == 0.0 {
        power * (k + 1) as f64
    } else if omega == std::f64::consts::PI {
        power * (k + 1) as f64 * if k.is_multiple_of(2) { 1.0 } else { -1.0 }
    } else {
        power * (omega * (k + 1) as f64).sin() / omega.sin()
    }
}

/// The impulse response of those poles forwards and backwards.
fn symmetric(k: isize, cs: f64, r: f64, omega: f64) -> f64 {
    let rsq = r * r;
    let k = k.unsigned_abs() as f64;
    let decay = rsq.powf(k / 2.0);
    if omega == 0.0 || omega == std::f64::consts::PI {
        let c0 = (1.0 + rsq) / (1.0 - rsq).powi(3) * cs * cs;
        let sign = if omega == 0.0 || k % 2.0 == 0.0 {
            1.0
        } else {
            -1.0
        };
        let gamma = (1.0 - rsq) / (1.0 + rsq) * sign;
        return c0 * decay * (1.0 + gamma * k);
    }
    let c0 =
        cs * cs * (1.0 + rsq) / (1.0 - rsq) / (1.0 - 2.0 * rsq * (2.0 * omega).cos() + rsq * rsq);
    let gamma = (1.0 - rsq) / (1.0 + rsq) / omega.tan();
    c0 * decay * ((omega * k).cos() + gamma * (omega * k).sin())
}

/// The output of the symmetric second order filter for one line.
fn second_order<T: Field>(x: &[T], r: f64, omega: f64, precision: f64) -> Result<Vec<T>> {
    let n = x.len();
    if n < 3 {
        return Err(value("the signal must have at least 3 elements".into()));
    }
    let cs = 1.0 - 2.0 * r * omega.cos() + r * r;
    let t = |v: f64| T::parts(v, 0.0);
    let (a2, a3, gain) = (t(2.0 * r * omega.cos()), t(-r * r), t(cs));
    let tail = precision * precision;
    let hc = |k: usize| t(causal(k, cs, r, omega));
    let hs = |k: isize| symmetric(k, cs, r, omega);
    let first = hc(0) * x[0] + series(n, tail, |k| hc(k + 1), |k| x[k])?;
    let second = hc(0) * x[1] + hc(1) * x[0] + series(n, tail, |k| hc(k + 2), |k| x[k])?;
    let mut forward = vec![first, second];
    for i in 2..n {
        forward.push(gain * x[i] + a2 * forward[i - 1] + a3 * forward[i - 2]);
    }
    // Backwards the tolerance is not squared, as in SciPy.
    let last = |k: usize| x[n - 1 - k];
    let mut out = vec![T::zero(); n];
    out[n - 1] = series(
        n,
        precision,
        |k| t(hs(k as isize) + hs(k as isize + 1)),
        last,
    )?;
    out[n - 2] = series(
        n,
        precision,
        |k| t(hs(k as isize - 1) + hs(k as isize + 2)),
        last,
    )?;
    for i in (0..n - 2).rev() {
        out[i] = gain * forward[i] + a2 * out[i + 1] + a3 * out[i + 2];
    }
    Ok(out)
}

/// `scipy.signal.symiirorder2`: as [`symiirorder1`], with the pair of poles `r e^(+-i omega)`,
/// `r < 1`.
pub fn symiirorder2(input: &Array, r: f64, omega: f64, precision: f64) -> Result<Array> {
    if r >= 1.0 {
        return Err(value("r must be less than 1.0".into()));
    }
    let (_, n) = lines(input)?;
    let dtype = work_dtype(&[input])?;
    let precision = summed(precision, dtype);
    with_field!(dtype, T => {
        let x = load::<T>(input, input.shape())?;
        let mut out = Vec::with_capacity(x.len());
        for line in x.chunks(n) {
            out.extend(second_order(line, r, omega, precision)?);
        }
        store::<T>(out, input.shape())
    })
}

/// `filter` along the rows and then along the columns of a 1-D or 2-D signal; a 1-D one is its
/// own column, and is filtered twice.
fn both_axes(signal: &Array, filter: impl Fn(&Array) -> Result<Array>) -> Result<Array> {
    let rows = filter(signal)?;
    if rows.ndim() < 2 {
        return filter(&rows);
    }
    Ok(filter(&rows.t().copy(Order::C))?.t().copy(Order::C))
}

/// The precision of the 2-D spline coefficients.
fn spline_precision(precision: f64, signal: &Array) -> f64 {
    if (0.0..1.0).contains(&precision) {
        precision
    } else if matches!(signal.dtype(), DType::F32 | DType::C64) {
        1e-3
    } else {
        1e-6
    }
}

/// `scipy.signal.cspline2d`: the coefficients of the cubic spline through a signal, smoothed by
/// `lambda` if it is above 1/144.
pub fn cspline2d(signal: &Array, lambda: f64, precision: f64) -> Result<Array> {
    let precision = spline_precision(precision, signal);
    if lambda <= 1.0 / 144.0 {
        let r = -2.0 + 3f64.sqrt();
        return both_axes(signal, |s| {
            symiirorder1(s, (-r * 6.0, 0.0), (r, 0.0), precision)
        });
    }
    let root = (3.0 + 144.0 * lambda).sqrt();
    let xi = 1.0 - 96.0 * lambda + 24.0 * lambda * root;
    let omega = ((144.0 * lambda - 1.0) / xi).sqrt().atan();
    let r = (24.0 * lambda - 1.0 - xi.sqrt()) / (24.0 * lambda)
        * (48.0 * lambda + 24.0 * lambda * root).sqrt()
        / xi.sqrt();
    both_axes(signal, |s| symiirorder2(s, r, omega, precision))
}

/// `scipy.signal.qspline2d`: the coefficients of the quadratic spline through a signal.
pub fn qspline2d(signal: &Array, lambda: f64, precision: f64) -> Result<Array> {
    if lambda > 0.0 {
        return Err(value("lambda must be negative or zero".into()));
    }
    let precision = spline_precision(precision, signal);
    let r = -3.0 + 2.0 * 2f64.sqrt();
    both_axes(signal, |s| {
        symiirorder1(s, (-r * 8.0, 0.0), (r, 0.0), precision)
    })
}

/// The coefficients of an interpolating spline by the recursive filter with pole `z`, times `gain`.
fn interpolating<T: Field>(s: &[T], z: f64, gain: f64) -> Vec<T> {
    let (n, t) = (s.len(), |v: f64| T::parts(v, 0.0));
    let (sum, _) = s.iter().fold((T::zero(), 1.0), |(sum, power), &x| {
        (sum + t(power) * x, power * z)
    });
    let start = s[0] + t(z) * sum;
    let factor = t(z / (z - 1.0));
    if n == 1 {
        return vec![factor * start];
    }
    let mut forward = vec![start];
    for i in 1..n {
        forward.push(s[i] + t(z) * forward[i - 1]);
    }
    let mut out = vec![T::zero(); n];
    out[n - 1] = factor * forward[n - 1];
    for i in (0..n - 1).rev() {
        out[i] = t(z) * (out[i + 1] - forward[i]);
    }
    out.into_iter().map(|c| c * t(gain)).collect()
}

/// The coefficients of a smoothing cubic spline.
fn smoothing<T: Field>(s: &[T], lambda: f64) -> Vec<T> {
    let n = s.len();
    let root = (3.0 + 144.0 * lambda).sqrt();
    let xi = 1.0 - 96.0 * lambda + 24.0 * lambda * root;
    let omega = (144.0 * lambda - 1.0).sqrt().atan2(xi.sqrt());
    let r = (24.0 * lambda - 1.0 - xi.sqrt()) / (24.0 * lambda)
        * ((48.0 * lambda + 24.0 * lambda * root) / xi).sqrt();
    let cs = 1.0 - 2.0 * r * omega.cos() + r * r;
    let t = |v: f64| T::parts(v, 0.0);
    let (gain, a1, a2) = (t(cs), t(2.0 * r * omega.cos()), t(-r * r));
    let hc = |k: usize| t(causal(k, cs, r, omega));
    let hs = |k: isize| symmetric(k, cs, r, omega);
    let dot = |w: &dyn Fn(usize) -> T, at: &dyn Fn(usize) -> T| {
        (0..n).fold(T::zero(), |sum, k| sum + w(k) * at(k))
    };
    let mut forward = vec![
        hc(0) * s[0] + dot(&|k| hc(k + 1), &|k| s[k]),
        hc(0) * s[0] + hc(1) * s[1] + dot(&|k| hc(k + 2), &|k| s[k]),
    ];
    for i in 2..n {
        forward.push(gain * s[i] + a1 * forward[i - 1] + a2 * forward[i - 2]);
    }
    let back = |k: usize| s[n - 1 - k];
    let mut out = vec![T::zero(); n];
    out[n - 1] = dot(&|k| t(hs(k as isize) + hs(k as isize + 1)), &back);
    out[n - 2] = dot(&|k| t(hs(k as isize - 1) + hs(k as isize + 2)), &back);
    for i in (0..n - 2).rev() {
        out[i] = gain * forward[i] + a1 * out[i + 1] + a2 * out[i + 2];
    }
    out
}

/// The coefficients of a 1-D spline through `signal`.
fn coefficients(signal: &Array, cubic: bool, lambda: f64) -> Result<Array> {
    let &[n] = signal.shape() else {
        return Err(value("signal must be 1-D".into()));
    };
    if n == 0 || (lambda != 0.0 && n < 2) {
        return Err(value("signal is too short".into()));
    }
    with_field!(work_dtype(&[signal])?, T => {
        let s = load::<T>(signal, signal.shape())?;
        let out = if !cubic {
            interpolating(&s, -3.0 + 2.0 * 2f64.sqrt(), 8.0)
        } else if lambda == 0.0 {
            // One sample is not scaled by 6, as in SciPy.
            interpolating(&s, -2.0 + 3f64.sqrt(), if n == 1 { 1.0 } else { 6.0 })
        } else {
            smoothing(&s, lambda)
        };
        store::<T>(out, &[n])
    })
}

/// `scipy.signal.cspline1d`: the coefficients of the cubic spline through `signal`, smoothed by
/// `lambda` if it is not 0.
pub fn cspline1d(signal: &Array, lambda: f64) -> Result<Array> {
    coefficients(signal, true, lambda)
}

/// `scipy.signal.qspline1d`: the coefficients of the quadratic spline through `signal`.
pub fn qspline1d(signal: &Array) -> Result<Array> {
    coefficients(signal, false, 0.0)
}

/// The cubic or quadratic B-spline centred at 0.
fn basis(x: f64, cubic: bool) -> f64 {
    let x = x.abs();
    match cubic {
        true if x < 1.0 => 2.0 / 3.0 - x * x + x * x * x / 2.0,
        true => (2.0 - x).max(0.0).powi(3) / 6.0,
        false if x < 0.5 => 0.75 - x * x,
        false => (1.5 - x).max(0.0).powi(2) / 2.0,
    }
}

/// The spline with coefficients `cj` at the points `x0 + i dx`, `newx`, continued beyond its ends
/// by mirroring. `cubic` is `scipy.signal.cspline1d_eval`, else `qspline1d_eval`.
pub fn spline_eval(cj: &Array, newx: &Array, dx: f64, x0: f64, cubic: bool) -> Result<Array> {
    let x = real(newx)?;
    let dtype = if cubic {
        work_dtype(&[cj])?
    } else {
        work_dtype(&[newx])?
    };
    with_field!(dtype, T => {
        if x.is_empty() {
            return store::<T>(Vec::new(), newx.shape());
        }
        let cj = load::<T>(cj, cj.shape())?;
        let n = cj.len();
        if n == 0 {
            return Err(value("Spline coefficients 'cj' must not be empty.".into()));
        }
        let end = (n - 1) as f64;
        let width = if cubic { 2.0 } else { 1.5 };
        let at = |x: f64| {
            let mut x = (x - x0) / dx;
            if !(0.0..=end).contains(&x) && !x.is_nan() {
                x = if n == 1 { 0.0 } else { x.rem_euclid(2.0 * end) };
                if x > end {
                    x = 2.0 * end - x;
                }
            }
            let lower = (x - width).floor() as isize + 1;
            (0..if cubic { 4 } else { 3 }).fold(T::zero(), |sum, i| {
                let j = lower + i;
                let c = cj[j.clamp(0, n as isize - 1) as usize];
                sum + c * T::parts(basis(x - j as f64, cubic), 0.0)
            })
        };
        store::<T>(x.iter().map(|&x| at(x)).collect(), newx.shape())
    })
}

/// `scipy.signal.gauss_spline`: the Gaussian that approximates the B-spline of order `n` at `x`.
pub fn gauss_spline(x: &Array, n: usize) -> Result<Array> {
    let variance = (n + 1) as f64 / 12.0;
    let scale = (2.0 * std::f64::consts::PI * variance).sqrt().recip();
    let powers = real(x)?.into_iter().map(|x| -x * x / 2.0 / variance);
    let y = exp(powers.collect())?.into_iter().map(|y| scale * y);
    Ok((vector(y.collect())?.reshape(x.shape())).expect("as many elements"))
}
