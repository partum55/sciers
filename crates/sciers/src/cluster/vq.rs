//! `scipy.cluster.vq`: vector quantization and k-means. The observations are the rows of a matrix,
//! or the elements of a vector. Everything is `f32` if the arrays are, else `f64`.

use numers::{Array, DType, Error, Result, promote_types};
use rayon::prelude::*;

use crate::field::{Field, load, store};
use crate::par;

/// The number of elementary operations from which they pay for waking the threads.
const WORK: usize = 1 << 17;

/// `f32` for arrays of at most that precision, else `f64`.
fn precision(arrays: &[&Array]) -> Result<DType> {
    let mut dtype = arrays[0].dtype();
    for a in arrays {
        if a.dtype().is_complex() {
            return Err(Error::Type(format!("Unsupported dtype {}", a.dtype())));
        }
        dtype = promote_types(dtype, a.dtype())?;
    }
    Ok(match dtype {
        DType::F16 | DType::F32 => DType::F32,
        _ => DType::F64,
    })
}

/// The number of rows and features of a vector or matrix.
fn rows(x: &Array) -> Result<(usize, usize)> {
    match *x.shape() {
        [n] => Ok((n, 1)),
        [n, m] => Ok((n, m)),
        _ => Err(Error::Value(
            "ndim different than 1 or 2 are not supported".into(),
        )),
    }
}

macro_rules! in_precision {
    ($dtype:expr, $T:ident => $body:expr) => {
        match $dtype {
            DType::F32 => {
                type $T = f32;
                $body
            }
            _ => {
                type $T = f64;
                $body
            }
        }
    };
}

/// `scipy.cluster.vq.vq`: for every observation the index of the nearest code (`int32`), the first
/// of equal ones, and its Euclidean distance.
pub fn vq(obs: &Array, code_book: &Array) -> Result<(Array, Array)> {
    if obs.ndim() != code_book.ndim() {
        return Err(Error::Value(
            "observation and code should have same number of dimensions".into(),
        ));
    }
    let ((n, m), (codes, features)) = (rows(obs)?, rows(code_book)?);
    if m != features {
        return Err(Error::Value(
            "obs and code should have same number of features (columns)".into(),
        ));
    }
    in_precision!(precision(&[obs, code_book])?, T => {
        let (x, c) = (load::<T>(obs, obs.shape())?, load::<T>(code_book, code_book.shape())?);
        let nearest = |i: usize| {
            let row = &x[i * m..][..m];
            let (mut at, mut min) = (0, T::INFINITY);
            for j in 0..codes {
                let code = &c[j * m..][..m];
                let d = row.iter().zip(code).fold(0.0, |s, (a, b)| s + (a - b) * (a - b));
                if d < min {
                    (at, min) = (j, d);
                }
            }
            (at as i32, min.sqrt())
        };
        // `par::with` asks for the order of a matrix; any large one stands for "enough".
        let work = n.saturating_mul(codes).saturating_mul(m);
        let order = if work >= WORK { usize::MAX } else { 0 };
        let found: Vec<(i32, T)> = par::with(order, |par| match par {
            faer::Par::Seq => (0..n).map(nearest).collect(),
            _ => (0..n).into_par_iter().map(nearest).collect(),
        });
        let (at, d): (Vec<i32>, Vec<T>) = found.into_iter().unzip();
        Ok((Array::from_vec(at, &[n])?, store(d, &[n])?))
    })
}

/// The mean of the observations with each of the labels `0..codes`, in the precision of `obs`, and
/// the number (`int64`) of observations of each; the mean of none is zero.
pub fn update_cluster_means(obs: &Array, labels: &Array, codes: usize) -> Result<(Array, Array)> {
    let dtype = obs.dtype();
    if !matches!(dtype, DType::F32 | DType::F64) {
        return Err(Error::Type(
            "type other than float or double not supported".into(),
        ));
    }
    let (n, m) = rows(obs)?;
    if labels.shape() != [n] || !labels.dtype().is_integer() {
        return Err(Error::Value(
            "labels must be a 1d array of the observations".into(),
        ));
    }
    let labels = labels
        .astype(DType::I64)?
        .to_vec::<i64>()
        .expect("cast to this dtype");
    let mut shape = vec![codes];
    shape.extend_from_slice(&obs.shape()[1..]);
    let len = codes.checked_mul(m).ok_or(Error::Overflow)?;
    in_precision!(dtype, T => {
        let x = load::<T>(obs, obs.shape())?;
        let mut means = vec![T::zero(); len];
        let mut count = vec![0usize; codes];
        for (i, &label) in labels.iter().enumerate() {
            let label = usize::try_from(label)
                .ok()
                .filter(|&l| l < codes)
                .ok_or_else(|| Error::Value(format!("label {label} is out of range")))?;
            count[label] += 1;
            for (sum, v) in means[label * m..][..m].iter_mut().zip(&x[i * m..][..m]) {
                *sum += *v;
            }
        }
        for (j, &k) in count.iter().enumerate().filter(|&(_, &k)| k > 0) {
            for v in &mut means[j * m..][..m] {
                *v /= k as T;
            }
        }
        let count = count.into_iter().map(|k| k as i64).collect();
        Ok((store(means, &shape)?, Array::from_vec(count, &[codes])?))
    })
}

/// The mean of the elements of a vector, as `f64`.
fn mean(x: &Array) -> Result<f64> {
    let x = load::<f64>(x, x.shape())?;
    Ok(x.iter().sum::<f64>() / x.len() as f64)
}

/// `scipy.cluster.vq.kmeans` from a given code book: moves every code to the mean of the
/// observations nearest to it, and drops those that none is, until the mean distance changes by
/// `thresh` or less. Returns the code book and the mean distance to it, a 0-d array.
pub fn kmeans(obs: &Array, guess: &Array, thresh: f64) -> Result<(Array, Array)> {
    let mut code_book = guess.copy(numers::Order::C);
    let (mut last, mut change) = (f64::INFINITY, f64::INFINITY);
    while change > thresh {
        let (labels, distances) = vq(obs, &code_book)?;
        let now = mean(&distances)?;
        let (means, count) = update_cluster_means(obs, &labels, code_book.shape()[0])?;
        let kept: Vec<i64> = count
            .to_vec::<i64>()
            .expect("int64 counts")
            .iter()
            .enumerate()
            .filter_map(|(j, &count)| (count > 0).then_some(j as i64))
            .collect();
        let len = kept.len();
        code_book = means.take(&Array::from_vec(kept, &[len])?, Some(0))?;
        change = (last - now).abs();
        last = now;
    }
    let (_, distances) = vq(obs, &code_book)?;
    let distortion = in_precision!(distances.dtype(), T => {
        store(vec![mean(&distances)? as T], &[])?
    });
    Ok((code_book, distortion))
}

/// `scipy.cluster.vq.whiten`: every feature divided by its standard deviation over the
/// observations, which are along the first axis. Features that do not vary are left as they are;
/// the second value says whether there are any.
pub fn whiten(obs: &Array) -> Result<(Array, bool)> {
    let Some(&n) = obs.shape().first() else {
        return Err(Error::Value("obs must have at least one axis".into()));
    };
    let m: usize = obs.shape()[1..].iter().product();
    in_precision!(precision(&[obs])?, T => {
        let mut x = load::<T>(obs, obs.shape())?;
        let mut constant = false;
        for j in 0..m {
            let column = || x.iter().skip(j).step_by(m).map(|v| v.re());
            let mean = column().sum::<f64>() / n as f64;
            let var = column().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
            let mut std = var.sqrt() as T;
            if std == 0.0 {
                (std, constant) = (1.0, true);
            }
            x.iter_mut().skip(j).step_by(m).for_each(|v| *v /= std);
        }
        Ok((store(x, obs.shape())?, constant))
    })
}
