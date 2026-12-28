//! Order statistics of neighbourhoods, and the filter of Wiener.

use std::cmp::Ordering;

use numers::layout::Order;
use numers::math_fn::ConvolveMode;
use numers::{Array, DType, Error, Result};

use super::conv::{Method, correlate, next};
use crate::field::load;
use crate::ndimage::strides;
use crate::par;

/// How many elements a thread takes at a time.
const PART: usize = 1024;

/// For every element of `a`, the element of `rank` among those of its neighbourhood, sorted:
/// `footprint` is true, in row-major order, where an element of the box of `size` around it
/// belongs. Beyond the ends lie zeros.
fn rank_filter(a: &Array, size: &[usize], footprint: &[bool], rank: usize) -> Result<Array> {
    fn filter<T: numers::dtype::Item + Default>(
        a: &Array,
        size: &[usize],
        footprint: &[bool],
        rank: usize,
        cmp: impl Fn(&T, &T) -> Ordering + Sync,
    ) -> Result<Array> {
        let shape = a.shape();
        // The array with zeros around it, so that the elements of a window are always as far apart.
        let half: Vec<usize> = size.iter().map(|n| n / 2).collect();
        let outer: Vec<usize> = shape.iter().zip(&half).map(|(n, h)| n + 2 * h).collect();
        let apart = strides(&outer);
        let place = |at: &[usize]| -> usize { at.iter().zip(&apart).map(|(i, a)| i * a).sum() };
        let a = a.astype(T::DTYPE)?;
        let data = a.to_vec::<T>().expect("cast to this dtype");
        if data.is_empty() {
            return Array::from_vec(data, shape);
        }
        let row = shape.last().copied().unwrap_or(1);
        // Where the first window of each row begins.
        let mut rows = Vec::with_capacity(data.len() / row);
        let mut at = vec![0; size.len()];
        for i in 0..data.len() / row {
            if i > 0 {
                next(&mut at[..size.len() - 1], &shape[..size.len() - 1]);
            }
            rows.push(place(&at));
        }
        let middle = place(&half);
        let mut padded = vec![T::default(); outer.iter().product()];
        for (&first, x) in rows.iter().zip(data.chunks_exact(row)) {
            padded[first + middle..][..row].copy_from_slice(x);
        }
        let mut offsets = Vec::new();
        at.fill(0);
        for (i, &inside) in footprint.iter().enumerate() {
            if i > 0 {
                next(&mut at, size);
            }
            if inside {
                offsets.push(place(&at));
            }
        }
        let one = |i: usize, window: &mut Vec<T>| {
            let first = rows[i / row] + i % row;
            window.clear();
            window.extend(offsets.iter().map(|o| padded[first + o]));
            *window.select_nth_unstable_by(rank, &cmp).1
        };
        let mut out = vec![T::default(); data.len()];
        // Some comparisons for each element of the windows.
        par::for_each(
            out.chunks_mut(PART).collect(),
            data.len() * offsets.len() * 4,
            |part, out| {
                let mut window = Vec::with_capacity(offsets.len());
                for (i, out) in out.iter_mut().enumerate() {
                    *out = one(part * PART + i, &mut window);
                }
            },
        );
        Array::from_vec(out, shape)
    }
    macro_rules! of {
        ($t:ty, $cmp:expr) => {
            filter::<$t>(a, size, footprint, rank, $cmp)
        };
    }
    match a.dtype() {
        DType::I8 => of!(i8, Ord::cmp),
        DType::U8 => of!(u8, Ord::cmp),
        DType::I16 => of!(i16, Ord::cmp),
        DType::U16 => of!(u16, Ord::cmp),
        DType::I32 => of!(i32, Ord::cmp),
        DType::U32 => of!(u32, Ord::cmp),
        DType::I64 => of!(i64, Ord::cmp),
        DType::U64 => of!(u64, Ord::cmp),
        DType::F32 => of!(f32, f32::total_cmp),
        DType::F64 => of!(f64, f64::total_cmp),
        d => Err(Error::Value(format!("dtype={d} is not supported"))),
    }
}

/// `scipy.signal.order_filter`: every element replaced by the element of `rank`, from 0 on (or
/// from -1 down, from the largest), among those where `domain`, centred on it, is not zero.
pub fn order_filter(a: &Array, domain: &Array, rank: isize) -> Result<Array> {
    if domain.shape().iter().any(|n| n % 2 != 1) {
        return Err(Error::Value(
            "Each dimension of domain argument should have an odd number of elements.".into(),
        ));
    }
    if domain.ndim() != a.ndim() {
        return Err(Error::Runtime(
            "footprint array has incorrect shape.".into(),
        ));
    }
    let footprint = domain
        .astype(DType::Bool)?
        .to_vec::<numers::RawBool>()
        .expect("cast to bool");
    let footprint: Vec<bool> = footprint.iter().map(|b| b.0 != 0).collect();
    let count = footprint.iter().filter(|&&b| b).count() as isize;
    let rank = if rank < 0 { rank + count } else { rank };
    if !(0..count).contains(&rank) {
        return Err(Error::Runtime(
            "rank not within filter footprint size".into(),
        ));
    }
    rank_filter(a, domain.shape(), &footprint, rank as usize)
}

/// `scipy.signal.medfilt`: the median of the box of `size`, odd in every dimension, around every
/// element, with zeros beyond the ends. Also `scipy.signal.medfilt2d`, for two dimensions.
pub fn medfilt(volume: &Array, size: &[usize]) -> Result<Array> {
    if size.len() != volume.ndim() {
        return Err(Error::Runtime(
            "sequence argument must have length equal to input rank".into(),
        ));
    }
    if size.iter().any(|n| n % 2 != 1) {
        return Err(Error::Value(
            "Each element of kernel_size should be odd.".into(),
        ));
    }
    let count: usize = size.iter().product();
    rank_filter(volume, size, &vec![true; count], count / 2)
}

/// `scipy.signal.wiener`: the filter of Wiener, with the mean and the variance of the box of `size`
/// around every element. The noise power is by default the mean of those variances. In `float64`.
pub fn wiener(im: &Array, size: &[usize], noise: Option<&Array>) -> Result<Array> {
    if im.dtype().is_complex() {
        return Err(Error::NotImplemented("wiener of complex numbers"));
    }
    let im = im.astype(DType::F64)?.copy(Order::C);
    let shape = im.shape();
    let count: usize = size.iter().product();
    let ones = Array::from_vec(vec![1.0; count], size)?;
    let mean_of = |a: &Array| -> Result<Vec<f64>> {
        let sum = correlate(a, &ones, ConvolveMode::Same, Method::Auto)?;
        let sum = load::<f64>(&sum, shape)?;
        Ok(sum.iter().map(|s| s / count as f64).collect())
    };
    let x = load::<f64>(&im, shape)?;
    let squares: Vec<f64> = x.iter().map(|x| x * x).collect();
    let mean = mean_of(&im)?;
    let mut variance = mean_of(&Array::from_vec(squares, shape)?)?;
    variance
        .iter_mut()
        .zip(&mean)
        .for_each(|(v, m)| *v -= m * m);
    let noise = match noise {
        Some(noise) => load::<f64>(noise, shape)?,
        None => vec![variance.iter().sum::<f64>() / variance.len() as f64; variance.len()],
    };
    let out: Vec<f64> = (0..x.len())
        .map(|i| {
            if variance[i] < noise[i] {
                mean[i]
            } else {
                (x[i] - mean[i]) * (1.0 - noise[i] / variance[i]) + mean[i]
            }
        })
        .collect();
    Array::from_vec(out, shape)
}
