//! A statistic of every slice of one or several arrays along some axes, with SciPy's rules for
//! broadcasting and NaNs.

use std::ops::Deref;
use std::sync::atomic::{AtomicU8, Ordering};

use numers::{Array, DType, Error, Result, broadcast_shapes};

use crate::field::load;
use crate::par;

/// What a NaN in a slice does.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum NanPolicy {
    /// The results of its slice are NaN.
    #[default]
    Propagate,
    /// It is left out, and so are the values paired with it.
    Omit,
    /// An error.
    Raise,
}

/// Flag of [`Reduced`]: a slice had too few values, and gave NaN.
pub const SMALL: u8 = 1;
/// Flag: the values of a slice are too close to their mean for moments to be accurate.
pub const PRECISION: u8 = 2;
/// Flag: a slice had no value within the limits.
pub const OUTSIDE: u8 = 4;
/// Flag: a slice had a value within the limits.
pub const INSIDE: u8 = 8;
/// Flag: the proportion to trim is too large.
pub const TOO_BIG: u8 = 16;
/// Flag: a root was not found.
pub const FAILED: u8 = 32;

/// What [`reduce`] computes from the slices at one position of the samples.
pub trait Statistic: Sync {
    /// How many numbers it gives for slices of these lengths.
    fn outputs(&self, _lengths: &[usize]) -> usize {
        1
    }
    /// How many of the leading samples are paired: they are broadcast along the axes too, and
    /// lose their values together.
    fn paired(&self) -> usize {
        0
    }
    /// Whether these slices are too small for a result.
    fn too_small(&self, slices: &[&[f64]]) -> bool {
        slices.iter().any(|x| x.is_empty())
    }
    /// Whether, unless NaNs are omitted, a NaN makes every result of its slice NaN. If not,
    /// [`compute`](Statistic::compute) sees it.
    fn propagates(&self) -> bool {
        true
    }
    /// Whether the results are at the places of the values of the first sample, so that omitted
    /// values leave NaN at their places.
    fn in_place(&self) -> bool {
        false
    }
    /// The results, and flags such as [`PRECISION`].
    fn compute(&self, slices: &[&[f64]], out: &mut [f64]) -> u8;
}

/// What [`reduce`] gives.
#[derive(Debug)]
pub struct Reduced {
    /// `f64` results, shaped as the axes that were kept, then one for the results of a slice.
    pub values: Array,
    /// The flags of all slices together, such as [`SMALL`].
    pub flags: u8,
}

/// Whether a NaN is among the values.
fn any_nan(x: &[f64]) -> bool {
    let block = |x: &[f64]| x.iter().fold(false, |any, v| any | v.is_nan());
    x.chunks(1024).any(block)
}

fn product(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1_usize, |a, &b| a.checked_mul(b))
        .ok_or_else(too_large)
}

fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    match broadcast_shapes(a, b) {
        Ok(shape) => Ok(shape.to_vec()),
        Err(_) => Err(Error::Value(
            "Array shapes are incompatible for broadcasting.".into(),
        )),
    }
}

fn too_large() -> Error {
    Error::Memory("the result does not fit in memory".into())
}

fn zeros(n: usize) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| too_large())?;
    v.resize(n, 0.0);
    Ok(v)
}

/// Numbers in order: those of an array where they are, or a copy.
enum Values {
    Held(Array),
    Own(Vec<f64>),
}

impl Values {
    /// Of `a`, broadcast to `shape`.
    fn new(a: &Array, shape: &[usize]) -> Result<Self> {
        // An error, and not the end of the process, if there is no memory.
        Vec::<f64>::new()
            .try_reserve_exact(product(shape)?)
            .map_err(|_| too_large())?;
        if a.shape() == shape {
            let a = a.astype(DType::F64)?;
            if a.as_slice::<f64>().is_some() {
                return Ok(Values::Held(a));
            }
        }
        load::<f64>(a, shape).map(Values::Own)
    }
}

impl Deref for Values {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        match self {
            Values::Held(a) => a.as_slice().expect("checked when it was made"),
            Values::Own(v) => v,
        }
    }
}

/// A sample with the values of each slice next to each other.
struct Lanes {
    data: Values,
    /// One for every value that is to be left out.
    mask: Option<Values>,
    len: usize,
}

/// The positions of `a`, among `ndim` axes, that are `axes`, and those that are not.
fn split(a: &Array, ndim: usize, axes: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut shape = vec![1; ndim - a.ndim()];
    shape.extend_from_slice(a.shape());
    let along = axes.iter().map(|&i| shape[i]).collect();
    let rest = (0..ndim)
        .filter(|i| !axes.contains(i))
        .map(|i| shape[i])
        .collect();
    (rest, along)
}

/// `a`, broadcast to `rest` across the axes and `along` in them, as `f64` in that order.
fn gather(
    a: &Array,
    ndim: usize,
    axes: &[usize],
    rest: &[usize],
    along: &[usize],
) -> Result<Values> {
    let mut shape = vec![1; ndim - a.ndim()];
    shape.extend_from_slice(a.shape());
    // Adding leading ones is a view of any array.
    let a = a.broadcast_to(&shape)?;
    let from: Vec<isize> = axes.iter().map(|&i| i as isize).collect();
    let to: Vec<isize> = (ndim - axes.len()..ndim).map(|i| i as isize).collect();
    let a = a.moveaxis(&from, &to)?;
    let full: Vec<usize> = rest.iter().chain(along).copied().collect();
    Values::new(&a, &full)
}

/// `statistic` of the slices of `samples` along `axes`, all of them if `None`. The samples are
/// broadcast together across the other axes. `masks` is empty, or says for each sample which
/// values to leave out.
pub fn reduce(
    statistic: &dyn Statistic,
    samples: &[&Array],
    masks: &[Option<&Array>],
    axes: Option<&[isize]>,
    nan: NanPolicy,
) -> Result<Reduced> {
    if samples.is_empty() {
        return Err(Error::Value("there are no samples".into()));
    }
    let paired = statistic.paired().min(samples.len());
    let ndim = samples.iter().map(|a| a.ndim()).max().unwrap_or(0).max(1);
    let mask = |i: usize| masks.get(i).copied().flatten();

    let mut lanes = Vec::with_capacity(samples.len());
    let mut rest: Vec<usize> = Vec::new();
    match axes {
        None => {
            let mut shared = samples.first().map_or(&[][..], |a| a.shape()).to_vec();
            for a in &samples[..paired] {
                shared = broadcast(&shared, a.shape())?;
            }
            for (i, a) in samples.iter().enumerate() {
                let shape = if i < paired { &shared[..] } else { a.shape() };
                lanes.push(Lanes {
                    data: Values::new(a, shape)?,
                    mask: mask(i).map(|m| Values::new(m, shape)).transpose()?,
                    len: product(shape)?,
                });
            }
        }
        Some(axes) => {
            let mut at = Vec::with_capacity(axes.len());
            for &axis in axes {
                let i = if axis < 0 { axis + ndim as isize } else { axis };
                if i < 0 || i as usize >= ndim {
                    return Err(Error::AxisOutOfRange {
                        axis: axis.unsigned_abs(),
                        ndim,
                    });
                }
                if at.contains(&(i as usize)) {
                    return Err(Error::Value(
                        "`axis` must contain only distinct elements".into(),
                    ));
                }
                at.push(i as usize);
            }
            rest = vec![1; ndim - at.len()];
            let mut shared = vec![1; at.len()];
            for (i, a) in samples.iter().enumerate() {
                let (r, along) = split(a, ndim, &at);
                rest = broadcast(&rest, &r)?;
                if i < paired {
                    shared = broadcast(&shared, &along)?;
                }
            }
            for (i, a) in samples.iter().enumerate() {
                let along = if i < paired {
                    shared.clone()
                } else {
                    split(a, ndim, &at).1
                };
                lanes.push(Lanes {
                    data: gather(a, ndim, &at, &rest, &along)?,
                    mask: mask(i)
                        .map(|m| gather(m, ndim, &at, &rest, &along))
                        .transpose()?,
                    len: product(&along)?,
                });
            }
        }
    }

    // A value that is masked is not there.
    let has_nan = |l: &Lanes| {
        let hidden = |i: usize| l.mask.as_ref().is_some_and(|m| m[i] != 0.0);
        l.data
            .iter()
            .enumerate()
            .any(|(i, x)| x.is_nan() && !hidden(i))
    };
    if nan == NanPolicy::Raise && lanes.iter().any(has_nan) {
        return Err(Error::Value("The input contains nan values".into()));
    }
    let count = product(&rest)?;
    let lengths: Vec<usize> = lanes.iter().map(|l| l.len).collect();
    let m = statistic.outputs(&lengths);
    let total = count.checked_mul(m).ok_or_else(too_large)?;
    let mut out = zeros(total)?;
    let flags = AtomicU8::new(0);
    let work = lanes.iter().map(|l| l.data.len()).sum::<usize>() + total;
    let chunks: Vec<&mut [f64]> = out.chunks_mut(m.max(1)).collect();
    par::for_each(chunks, work.saturating_mul(8), |i, out| {
        flags.fetch_or(
            one(statistic, &lanes, paired, nan, i, out),
            Ordering::Relaxed,
        );
    });
    let mut shape = rest;
    shape.push(m);
    Ok(Reduced {
        values: Array::from_vec(out, &shape)?,
        flags: flags.into_inner(),
    })
}

/// The results at position `i`.
fn one(
    statistic: &dyn Statistic,
    lanes: &[Lanes],
    paired: usize,
    nan: NanPolicy,
    i: usize,
    out: &mut [f64],
) -> u8 {
    let mut slices: Vec<&[f64]> = lanes
        .iter()
        .map(|l| &l.data[i * l.len..(i + 1) * l.len])
        .collect();
    let masked = |l: &Lanes, j: usize| l.mask.as_ref().is_some_and(|m| m[i * l.len + j] != 0.0);
    let has_mask = lanes.iter().any(|l| l.mask.is_some());
    let has_nan = slices.iter().any(|x| any_nan(x));
    if has_nan && nan != NanPolicy::Omit && statistic.propagates() && !has_mask {
        out.fill(f64::NAN);
        return 0;
    }
    let mut kept: Vec<Vec<f64>> = Vec::new();
    // Where the values of the first sample were.
    let mut places: Vec<usize> = Vec::new();
    if has_mask || (has_nan && nan == NanPolicy::Omit) {
        let omit = nan == NanPolicy::Omit;
        let dropped = |k: usize, j: usize| masked(&lanes[k], j) || (omit && slices[k][j].is_nan());
        for k in 0..lanes.len() {
            let group = if k < paired { 0..paired } else { k..k + 1 };
            let keep = (0..lanes[k].len).filter(|&j| !group.clone().any(|g| dropped(g, j)));
            if k == 0 {
                places = keep.clone().collect();
            }
            kept.push(keep.map(|j| slices[k][j]).collect());
        }
        slices = kept.iter().map(Vec::as_slice).collect();
        if !omit && statistic.propagates() && slices.iter().any(|x| any_nan(x)) {
            out.fill(f64::NAN);
            return 0;
        }
    }
    if statistic.too_small(&slices) {
        out.fill(f64::NAN);
        return SMALL;
    }
    if statistic.in_place() && !kept.is_empty() {
        let mut part = vec![0.0; places.len()];
        let flags = statistic.compute(&slices, &mut part);
        out.fill(f64::NAN);
        for (&j, v) in places.iter().zip(part) {
            out[j] = v;
        }
        return flags;
    }
    statistic.compute(&slices, out)
}
