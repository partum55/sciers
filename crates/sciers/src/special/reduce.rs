//! Sums of exponentials along axes, without overflow.

use numers::{Array, Error, Result, normalize_axes};

use crate::field::{load, store, with_field, work_dtype};

/// `a` with the axes to reduce at the end and in one, the shape of the others, and the order of
/// the axes. `None` reduces all.
fn lanes(a: &Array, axes: Option<&[isize]>) -> Result<(Array, Vec<usize>, Vec<usize>)> {
    let n = a.ndim();
    let gone: Vec<usize> = match axes {
        Some(axes) => normalize_axes(axes, n)?.to_vec(),
        None => (0..n).collect(),
    };
    let rest: Vec<usize> = (0..n).filter(|i| !gone.contains(i)).collect();
    let shape: Vec<usize> = rest.iter().map(|&i| a.shape()[i]).collect();
    let order = [rest, gone].concat();
    Ok((a.permute(&order)?, shape, order))
}

fn real(arrays: &[&Array]) -> Result<numers::DType> {
    if arrays.iter().any(|a| a.dtype().is_complex()) {
        return Err(Error::Type(
            "expected real numbers, got complex ones".into(),
        ));
    }
    work_dtype(arrays)
}

/// `scipy.special.logsumexp`: `ln(sum(b * exp(a)))` over the axes, or over all of them, and the
/// sign of the sum. The logarithm is that of its magnitude.
pub fn logsumexp(a: &Array, axes: Option<&[isize]>, b: Option<&Array>) -> Result<(Array, Array)> {
    let inputs: Vec<&Array> = [Some(a), b].into_iter().flatten().collect();
    let dtype = real(&inputs)?;
    let shape = match b {
        Some(b) => numers::broadcast_shapes(a.shape(), b.shape())?.to_vec(),
        None => a.shape().to_vec(),
    };
    let (a, rest, _) = lanes(&a.broadcast_to(&shape)?, axes)?;
    let b = b
        .map(|b| Ok::<_, Error>(lanes(&b.broadcast_to(&shape)?, axes)?.0))
        .transpose()?;
    let count: usize = rest.iter().product();
    let size = a.len().checked_div(count).unwrap_or(0);
    let av = load::<f64>(&a, a.shape())?;
    let bv = b.map(|b| load::<f64>(&b, b.shape())).transpose()?;
    let (mut out, mut signs) = (Vec::with_capacity(count), Vec::with_capacity(count));
    for i in 0..count {
        let lane = &av[i * size..][..size];
        let (y, sign) = match &bv {
            Some(b) => lane_sum(lane, |k| b[i * size + k]),
            None => lane_sum(lane, |_| 1.0),
        };
        out.push(y);
        signs.push(sign);
    }
    let save = |v: Vec<f64>| {
        with_field!(dtype, T => {
            store::<T>(v.into_iter().map(|x| <T as crate::field::Field>::parts(x, 0.0)).collect(), &rest)
        })
    };
    Ok((save(out)?, save(signs)?))
}

fn lane_sum(a: &[f64], b: impl Fn(usize) -> f64) -> (f64, f64) {
    // Elements that do not count must not set the scale.
    let top = (0..a.len())
        .filter(|&k| b(k) != 0.0)
        .fold(f64::NEG_INFINITY, |m, k| {
            if a[k].is_nan() || m.is_nan() {
                f64::NAN
            } else {
                m.max(a[k])
            }
        });
    if top == f64::NEG_INFINITY {
        return (top, 0.0);
    }
    if top.is_nan() {
        return (top, top);
    }
    // The largest elements apart, so that the logarithm of one of them is exact.
    let (mut large, mut small) = (0.0, 0.0);
    for (k, &x) in a.iter().enumerate() {
        let b = b(k);
        if b == 0.0 {
            continue;
        }
        if x == top {
            large += b;
        } else {
            small += b * (x - top).exp();
        }
    }
    if large == 0.0 {
        return (small.abs().ln() + top, sign(small));
    }
    let ratio: f64 = small / large;
    let total = 1.0 + ratio;
    let ln = if total > 0.0 {
        ratio.ln_1p()
    } else {
        total.abs().ln()
    };
    (ln + large.abs().ln() + top, sign(total) * sign(large))
}

fn sign(x: f64) -> f64 {
    if x == 0.0 || x.is_nan() {
        x
    } else {
        x.signum()
    }
}

/// `scipy.special.softmax`: `exp(x) / sum(exp(x))` over the axes, or over all of them.
pub fn softmax(x: &Array, axes: Option<&[isize]>) -> Result<Array> {
    scaled(x, axes, false)
}

/// `scipy.special.log_softmax`: the logarithm of [`softmax`].
pub fn log_softmax(x: &Array, axes: Option<&[isize]>) -> Result<Array> {
    scaled(x, axes, true)
}

fn scaled(x: &Array, axes: Option<&[isize]>, log: bool) -> Result<Array> {
    let dtype = real(&[x])?;
    let (a, rest, order) = lanes(x, axes)?;
    let count: usize = rest.iter().product();
    let size = a.len().checked_div(count).unwrap_or(0);
    let mut v = load::<f64>(&a, a.shape())?;
    for lane in v.chunks_mut(size.max(1)) {
        let top = lane.iter().fold(
            f64::NEG_INFINITY,
            |m, &x| if x.is_nan() { x } else { m.max(x) },
        );
        let top = if top.is_finite() { top } else { 0.0 };
        let sum: f64 = lane.iter().map(|x| (x - top).exp()).sum();
        let ln = sum.ln();
        for x in lane {
            *x = if log {
                (*x - top) - ln
            } else {
                (*x - top).exp() / sum
            };
        }
    }
    let out = with_field!(dtype, T => {
        store::<T>(v.into_iter().map(|x| <T as crate::field::Field>::parts(x, 0.0)).collect(), a.shape())
    })?;
    // Back to the order of the axes, in memory too.
    let mut back = vec![0; order.len()];
    for (i, &axis) in order.iter().enumerate() {
        back[axis] = i;
    }
    Ok(out.permute(&back)?.copy(numers::Order::C))
}
