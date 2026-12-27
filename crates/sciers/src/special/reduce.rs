//! Sums of exponentials along axes, without overflow.

use faer::c64;
use numers::ufunc::{self, Arg, Ufunc};
use numers::{Array, Error, Result, normalize_axes};

use crate::field::{load, store, with_field, work_dtype};
use crate::stats::statistics::sum;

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

/// `exp` of the numbers, by the vectorized loop of numers.
fn exp(v: Vec<f64>) -> Result<Array> {
    let n = v.len();
    let v = Array::from_vec(v, &[n])?;
    Ok(ufunc::call(Ufunc::Exp, &[Arg::Array(&v)], None)?.array)
}

/// `scipy.special.logsumexp`: `ln(sum(b * exp(a)))` over the axes, or over all of them, and the
/// sign of the sum. The logarithm is that of its magnitude. Of complex numbers the sign is the phase of the sum,
/// a complex number of magnitude 1.
pub fn logsumexp(a: &Array, axes: Option<&[isize]>, b: Option<&Array>) -> Result<(Array, Array)> {
    let inputs: Vec<&Array> = [Some(a), b].into_iter().flatten().collect();
    if inputs.iter().any(|x| x.dtype().is_complex()) {
        return complex_logsumexp(a, axes, b, work_dtype(&inputs)?);
    }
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
    // `a` less the largest of its lane.
    let mut tops = Vec::with_capacity(count);
    let mut below = av;
    for (i, lane) in below.chunks_exact_mut(size.max(1)).enumerate() {
        let top = match &bv {
            // Elements that do not count must not set the scale.
            Some(b) => top(lane, |k| b[i * size + k] != 0.0),
            None => top(lane, |_| true),
        };
        lane.iter_mut().for_each(|x| *x -= top);
        tops.push(top);
    }
    tops.resize(count, f64::NEG_INFINITY);
    let powers = exp(below)?;
    let powers: &[f64] = powers.as_slice().expect("a new array of f64");
    for (i, &top) in tops.iter().enumerate() {
        let lane = &powers[i * size..][..size];
        let (y, sign) = match &bv {
            Some(b) => lane_sum(top, lane, |k| b[i * size + k]),
            None => lane_sum(top, lane, |_| 1.0),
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

fn complex_logsumexp(
    a: &Array,
    axes: Option<&[isize]>,
    b: Option<&Array>,
    dtype: numers::DType,
) -> Result<(Array, Array)> {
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
    let av = load::<c64>(&a, a.shape())?;
    let bv = b.map(|b| load::<c64>(&b, b.shape())).transpose()?;
    let (mut out, mut signs) = (Vec::with_capacity(count), Vec::with_capacity(count));
    for i in 0..count {
        let lane = &av[i * size..][..size];
        let (y, sign) = match &bv {
            Some(b) => complex_lane_sum(lane, |k| b[i * size + k]),
            None => complex_lane_sum(lane, |_| c64::new(1.0, 0.0)),
        };
        out.push(y);
        signs.push(sign);
    }
    let y = with_field!(dtype, T => {
        store::<T>(out.into_iter().map(|y| <T as crate::field::Field>::parts(y, 0.0)).collect(), &rest)
    })?;
    let signs = with_field!(dtype, T => {
        store::<T>(signs.into_iter().map(|s| <T as crate::field::Field>::parts(s.re, s.im)).collect(), &rest)
    })?;
    Ok((y, signs))
}

/// The logarithm of the magnitude of `sum(b * exp(a))` and its phase.
fn complex_lane_sum(a: &[c64], b: impl Fn(usize) -> c64) -> (f64, c64) {
    let zero = c64::new(0.0, 0.0);
    let counted = |k: &usize| b(*k) != zero;
    // As NumPy orders complex numbers for this: by the real part, with NaN above all.
    let top = (0..a.len())
        .filter(counted)
        .fold(f64::NEG_INFINITY, |m, k| {
            if a[k].re.is_nan() || m.is_nan() {
                f64::NAN
            } else {
                m.max(a[k].re)
            }
        });
    // Where the largest is not finite, so is every scaled sum: the plain one says which way.
    let scale = if top.is_finite() { top } else { 0.0 };
    let (mut large, mut small) = (zero, zero);
    for k in (0..a.len()).filter(counted) {
        let x = a[k] - c64::new(scale, 0.0);
        let power = if x.im == 0.0 {
            c64::new(x.re.exp(), 0.0)
        } else {
            x.exp()
        };
        // A real weight scales the parts: as a complex one it would turn `inf + 0j` into `inf + nan j`.
        let weight = b(k);
        let term = if weight.im == 0.0 {
            power * weight.re
        } else {
            weight * power
        };
        if a[k].re == top {
            large += term;
        } else {
            small += term;
        }
    }
    let total = large + small;
    if total == zero {
        return (f64::NEG_INFINITY, zero);
    }
    let ratio = small / large;
    // The logarithm of the largest term, then that of 1 plus the others over it, which loses no digits.
    let ln = if top.is_finite() && large != zero && ratio.norm() < 0.5 {
        let (x, y) = (ratio.re, ratio.im);
        large.norm().ln() + 0.5 * (2.0 * x + x * x + y * y).ln_1p()
    } else {
        total.norm().ln()
    };
    let phase = if total.norm().is_finite() {
        total / total.norm()
    } else {
        c64::from_polar(1.0, total.arg())
    };
    (ln + scale, phase)
}

/// The largest of the `counted` elements, NaN if one of them is.
fn top(a: &[f64], counted: impl Fn(usize) -> bool) -> f64 {
    // Several at a time, which the compiler makes one instruction of.
    let mut most = [f64::NEG_INFINITY; 8];
    let mut nan = false;
    for (j, part) in a.chunks(8).enumerate() {
        for (k, &x) in part.iter().enumerate() {
            let on = counted(8 * j + k);
            nan |= on & x.is_nan();
            most[k] = if on & (x > most[k]) { x } else { most[k] };
        }
    }
    if nan {
        return f64::NAN;
    }
    most.into_iter().fold(f64::NEG_INFINITY, f64::max)
}

/// The logarithm of the magnitude of `sum(b * power) * exp(top)`, and the sign of the sum.
fn lane_sum(top: f64, powers: &[f64], b: impl Fn(usize) -> f64) -> (f64, f64) {
    if top == f64::NEG_INFINITY {
        return (top, 0.0);
    }
    if top.is_nan() {
        return (top, top);
    }
    // The largest elements apart, so that the logarithm of one of them is exact.
    let (mut large, mut small) = (0.0, 0.0);
    for (k, &power) in powers.iter().enumerate() {
        let b = b(k);
        if b == 0.0 {
            continue;
        }
        // An infinite `top` less itself is NaN.
        if power == 1.0 || power.is_nan() {
            large += b;
        } else {
            small += b * power;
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
        let top = top(lane, |_| true);
        let top = if top.is_infinite() { 0.0 } else { top };
        lane.iter_mut().for_each(|x| *x -= top);
    }
    let powers = exp(if log {
        v.clone()
    } else {
        std::mem::take(&mut v)
    })?;
    let powers: &[f64] = powers.as_slice().expect("a new array of f64");
    let lanes = powers.chunks(size.max(1));
    if log {
        for (lane, powers) in v.chunks_mut(size.max(1)).zip(lanes) {
            let ln = sum(powers).ln();
            lane.iter_mut().for_each(|x| *x -= ln);
        }
    } else {
        v.reserve_exact(powers.len());
        for powers in lanes {
            let sum = sum(powers);
            v.extend(powers.iter().map(|x| x / sum));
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
