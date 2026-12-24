//! Frequency responses and group delay, of the points where a filter is evaluated.
//!
//! Follows `scipy/signal/_filter_design.py`.

use faer::c64;
use numers::layout::Order;
use numers::poly;
use numers::{Array, DType, Result};

use super::{cast, complex, precision_of, product, value, vector};
use crate::field::{Field, load, store};

fn result(h: Vec<c64>, shape: &[usize], single: bool) -> Result<Array> {
    cast(&store::<c64>(h, shape)?, single)
}

/// The response `b(e^-jw) / a(e^-jw)` of a digital filter at `w` radians per sample, `scipy.signal`
/// `freqz`. The first axis of `b` and of `a` holds the coefficients; the others broadcast with `w`.
pub fn freqz(b: &Array, a: &Array, w: &Array) -> Result<Array> {
    let single = precision_of(&[b, a]);
    let coefficients = |c: &Array| {
        if c.ndim() == 0 {
            c.broadcast_to(&[1])
        } else {
            Ok(c.clone())
        }
    };
    let (b, a) = (coefficients(b)?, coefficients(a)?);
    let mut shape: Vec<usize> = w.shape().to_vec();
    for c in [&b, &a] {
        shape = numers::broadcast_shapes(&c.shape()[1..], &shape)?.to_vec();
    }
    let size: usize = shape.iter().product();
    let w = load::<c64>(w, &shape)?;
    let x: Vec<c64> = w.iter().map(|w| (c64::new(0.0, -1.0) * w).exp()).collect();
    let evaluate = |c: &Array| -> Result<Vec<c64>> {
        let m = c.shape()[0];
        let mut to = vec![1; shape.len() + 1 - c.ndim()];
        to.splice(0..0, [m]);
        to.extend_from_slice(&c.shape()[1..]);
        let spread = c.copy(Order::C).reshape(&to).expect("contiguous");
        let c = load::<c64>(&spread, &[&[m], &shape[..]].concat())?;
        let mut out = vec![c64::new(0.0, 0.0); size];
        for i in (0..m).rev() {
            for (j, out) in out.iter_mut().enumerate() {
                *out = *out * x[j] + c[i * size + j];
            }
        }
        Ok(out)
    };
    let (num, den) = (evaluate(&b)?, evaluate(&a)?);
    // Smith's division, which does not overflow on the way.
    let h = num.iter().zip(den).map(|(n, d)| n.over(d)).collect();
    result(h, &shape, single)
}

/// The response `b(jw) / a(jw)` of an analog filter at `w` radians per second, `scipy.signal`
/// `freqs`.
pub fn freqs(b: &Array, a: &Array, w: &Array) -> Result<Array> {
    let single = precision_of(&[b, a, w]);
    let (b, a) = (complex(b)?, complex(a)?);
    let at = |c: &[c64], x: c64| c.iter().fold(c64::new(0.0, 0.0), |s, &c| s * x + c);
    let h = complex(w)?
        .into_iter()
        .map(|w| {
            let s = c64::new(0.0, 1.0) * w;
            at(&b, s).over(at(&a, s))
        })
        .collect();
    result(h, w.shape(), single)
}

/// `k (x - z[0]) ... / ((x - p[0]) ...)` at every element of `x`: the response of a filter in zero
/// and pole form, at `e^jw` for a digital and `jw` for an analog one (`freqz_zpk`, `freqs_zpk`).
pub fn response_zpk(z: &Array, p: &Array, k: &Array, x: &Array) -> Result<Array> {
    let single = precision_of(&[z, p]);
    let (z, p) = (complex(z)?, complex(p)?);
    let k = complex(k)?;
    let [k] = k[..] else {
        return Err(value("k must be a single scalar gain".into()));
    };
    let product = |roots: &[c64], x: c64| roots.iter().fold(c64::new(1.0, 0.0), |s, r| s * (x - r));
    let h = complex(x)?
        .into_iter()
        .map(|x| (k * product(&z, x)).over(product(&p, x)))
        .collect();
    result(h, x.shape(), single)
}

/// The result of [`group_delay`].
#[derive(Clone, Debug)]
pub struct GroupDelay {
    /// The delay in samples.
    pub delay: Array,
    /// Where the delay is singular, and set to 0.
    pub singular: Vec<usize>,
    /// Where the denominator is close to 0.
    pub near_singular: Vec<usize>,
}

/// `scipy.signal.group_delay`: the delay of a digital filter at `w` radians per sample.
pub fn group_delay(b: &Array, a: &Array, w: &Array) -> Result<GroupDelay> {
    let (b, a) = (complex(b)?, complex(a)?);
    let reversed: Vec<c64> = a.iter().rev().map(|a| a.conj()).collect();
    let c = product(&b, &reversed);
    let (mut delay, mut singular, mut near_singular) = (Vec::new(), Vec::new(), Vec::new());
    for (i, w) in load::<f64>(w, w.shape())?.into_iter().enumerate() {
        let z = c64::new(0.0, -w).exp();
        let (mut num, mut den) = (c64::new(0.0, 0.0), c64::new(0.0, 0.0));
        for (j, &c) in c.iter().enumerate().rev() {
            num = num * z + c * j as f64;
            den = den * z + c;
        }
        let mut d = num.over(den).re - a.len() as f64 + 1.0;
        if !d.is_finite() {
            singular.push(i);
            d = 0.0;
        } else if den.norm() < 10.0 * 2e-16 {
            near_singular.push(i);
        }
        delay.push(d);
    }
    Ok(GroupDelay {
        delay: vector(delay)?,
        singular,
        near_singular,
    })
}

/// `n` frequencies, spaced evenly in their logarithm, around those where the analog filter with
/// these zeros and poles changes (`scipy.signal.findfreqs` with `kind="zp"`).
pub fn findfreqs_zpk(z: &Array, p: &Array, n: usize) -> Result<Array> {
    let mut poles = complex(p)?;
    if poles.is_empty() {
        poles.push(c64::new(-1000.0, 0.0));
    }
    let mut ez: Vec<c64> = poles.into_iter().filter(|p| p.im >= 0.0).collect();
    ez.extend(
        complex(z)?
            .into_iter()
            .filter(|z| z.norm() < 1e5 && z.im >= 0.0),
    );
    let (mut high, mut low) = (f64::NEG_INFINITY, f64::INFINITY);
    for e in ez {
        let integrator = f64::from(u8::from(e.norm() < 1e-10));
        high = high.max(3.0 * (e.re + integrator).abs() + 1.5 * e.im);
        low = low.min((e.re + integrator).abs() + 2.0 * e.im);
    }
    if !(high.is_finite() && low.is_finite()) {
        return Err(value("no zeros or poles to find frequencies from".into()));
    }
    let high = (high.log10() + 0.5).round_ties_even();
    let low = ((0.1 * low).log10() - 0.5).round_ties_even();
    let step = if n > 1 {
        (high - low) / (n - 1) as f64
    } else {
        0.0
    };
    let mut w: Vec<f64> = (0..n).map(|i| 10f64.powf(low + i as f64 * step)).collect();
    if n > 1 {
        w[n - 1] = 10f64.powf(high);
    }
    vector(w)
}

/// `scipy.signal.findfreqs` of the coefficients of a transfer function.
pub fn findfreqs(b: &Array, a: &Array, n: usize) -> Result<Array> {
    let roots = |c: &Array| -> Result<Array> {
        let c = if c.ndim() == 0 {
            c.broadcast_to(&[1])?
        } else {
            c.clone()
        };
        let c = match c.dtype() {
            DType::C64 | DType::C128 | DType::F64 => c,
            _ => c.astype(DType::F64)?,
        };
        poly::roots(&c)
    };
    findfreqs_zpk(&roots(b)?, &roots(a)?, n)
}
