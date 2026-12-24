//! Windows, convolution, resampling and the other basic tools of `scipy.signal`.

mod analytic;
mod conv;
mod rank;
mod resample;
pub mod windows;

pub use analytic::{EnvelopeOptions, Residual, Trend, detrend, envelope, hilbert, hilbert2};
pub use conv::{
    Boundary, Method, choose_conv_method, convolve, convolve2d, correlate, correlate2d, deconvolve,
    fftconvolve, oaconvolve,
};
pub use numers::math_fn::ConvolveMode;
pub use rank::{medfilt, order_filter, wiener};
pub use resample::{
    Domain, Extension, Padding, Taps, low_pass, resample, resample_poly, upfirdn, upfirdn_len,
};
pub use windows::get_window;

use numers::layout::Order;
use numers::ufunc::{self, Arg, Ufunc};
use numers::{Array, Error, Result};

use crate::field::{Field, load, store};

/// `a` in an array of its own, with its elements in row-major order.
pub(super) fn contiguous(a: &Array) -> Array {
    a.copy(Order::C)
}

/// NumPy's ufunc `what` of two arrays.
fn op(what: Ufunc, a: &Array, b: &Array) -> Result<Array> {
    Ok(ufunc::call(what, &[Arg::Array(a), Arg::Array(b)], None)?.array)
}

pub(super) fn axis_of(axis: isize, ndim: usize) -> Result<usize> {
    let a = if axis < 0 { axis + ndim as isize } else { axis };
    usize::try_from(a)
        .ok()
        .filter(|&a| a < ndim)
        .ok_or_else(|| {
            Error::Value(format!(
                "axis {axis} is out of bounds for {ndim} dimensions"
            ))
        })
}

/// The elements of `a`, one run along `axis` after the other, and its shape with that axis last.
pub(super) fn rows<T: Field>(a: &Array, axis: usize) -> Result<(Vec<T>, Vec<usize>)> {
    let a = a.moveaxis(&[axis as isize], &[-1])?;
    Ok((load::<T>(&a, a.shape())?, a.shape().to_vec()))
}

/// The array of runs along `axis`, from [`rows`] and the shape with that axis last.
pub(super) fn from_rows<T: Field>(data: Vec<T>, shape: &[usize], axis: usize) -> Result<Array> {
    let a = store(data, shape)?;
    Ok(match axis + 1 == shape.len() {
        true => a,
        false => contiguous(&a.moveaxis(&[-1], &[axis as isize])?),
    })
}
