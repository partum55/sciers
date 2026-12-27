//! Images and other arrays of any number of dimensions: `scipy.ndimage`.
//!
//! Values are computed in double precision and stored as SciPy stores them: in the dtype of the
//! input unless another is asked for, truncated toward zero by the filters and rounded by the
//! interpolation.
//!
//! ```
//! use sciers::{Array, ndimage};
//!
//! let a = Array::from_vec(vec![1.0, 5.0, 2.0, 8.0, 3.0], &[5])?;
//! let b = ndimage::Boundary::default();
//! let peaks = ndimage::maximum_filter1d(&a, 3, 0, b, 0, None)?;
//! assert_eq!(peaks.to_vec::<f64>(), Some(vec![5.0, 5.0, 8.0, 8.0, 8.0]));
//! # Ok::<(), sciers::Error>(())
//! ```

mod distance;
mod filters;
mod fourier;
mod interpolate;
mod measure;
mod morphology;

pub use distance::{Metric, distance_transform_bf, distance_transform_cdt, distance_transform_edt};
pub use filters::*;
pub use fourier::{Kernel, fourier_filter, fourier_shift};
pub use interpolate::{
    Interpolation, affine_transform, geometric_transform, map_coordinates, spline_filter,
    spline_filter1d, zoom_shift,
};
pub use measure::*;
pub(crate) use morphology::Neighbors;
pub use morphology::{Morphology, binary_dilation, binary_erosion, generate_binary_structure};

use std::borrow::Cow;

use numers::{Array, DType, Error, Result};

/// How an array is continued beyond its edges, shown here for the values `abcd`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// `dcba|abcd|dcba`, about the edge of the last element.
    #[default]
    Reflect,
    /// `kkkk|abcd|kkkk`. Interpolation does not blend the edge with `k`.
    Constant,
    /// `aaaa|abcd|dddd`.
    Nearest,
    /// `dcb|abcd|cba`, about the centre of the last element.
    Mirror,
    /// `abcd|abcd|abcd` for filters. Interpolation takes the period to be one shorter, so that
    /// the first and last elements overlap.
    Wrap,
    /// As [`Mode::Constant`], but interpolation blends the edge with the constant.
    GridConstant,
    /// As [`Mode::Wrap`], with the full period also in interpolation.
    GridWrap,
}

impl Mode {
    /// The mode of this name in SciPy.
    pub fn from_name(name: &str) -> Option<Mode> {
        Some(match name {
            "reflect" | "grid-mirror" => Mode::Reflect,
            "constant" => Mode::Constant,
            "nearest" => Mode::Nearest,
            "mirror" => Mode::Mirror,
            "wrap" => Mode::Wrap,
            "grid-constant" => Mode::GridConstant,
            "grid-wrap" => Mode::GridWrap,
            _ => return None,
        })
    }

    /// The index inside `0..n` of the element that a filter finds at `i`; `None` for the constant.
    pub(crate) fn extend(self, i: isize, n: usize) -> Option<usize> {
        let len = n as isize;
        if (0..len).contains(&i) {
            return Some(i as usize);
        }
        if len == 0 {
            return None;
        }
        let j = match self {
            Mode::Constant | Mode::GridConstant => return None,
            Mode::Nearest => i.clamp(0, len - 1),
            Mode::Wrap | Mode::GridWrap => i.rem_euclid(len),
            Mode::Reflect => {
                let j = i.rem_euclid(2 * len);
                if j >= len { 2 * len - 1 - j } else { j }
            }
            Mode::Mirror if len == 1 => 0,
            Mode::Mirror => {
                let j = i.rem_euclid(2 * len - 2);
                if j >= len { 2 * len - 2 - j } else { j }
            }
        };
        Some(j as usize)
    }
}

/// The values beyond the edges of an array.
#[derive(Clone, Copy, Debug, Default)]
pub struct Boundary {
    /// How the array is continued.
    pub mode: Mode,
    /// The value beyond the edges in the constant modes.
    pub cval: f64,
}

pub(crate) fn invalid(message: &str) -> Error {
    Error::Value(message.into())
}

/// SciPy's kernels have no half precision.
pub(crate) fn supported(dtype: DType) -> Result<()> {
    if dtype == DType::F16 {
        return Err(Error::Runtime("array type float16 not supported".into()));
    }
    Ok(())
}

/// The elements of a real array as `f64`, in row-major order: where they are, if they are so already.
pub(crate) fn load(a: &Array) -> Result<Cow<'_, [f64]>> {
    if a.dtype().is_complex() {
        return Err(Error::Type("Complex type not supported".into()));
    }
    supported(a.dtype())?;
    if let Some(x) = a.as_slice::<f64>() {
        return Ok(Cow::Borrowed(x));
    }
    let a = a.astype(DType::F64)?;
    Ok(Cow::Owned(a.to_vec::<f64>().expect("cast to f64")))
}

/// Which elements of a real array are not zero.
pub(crate) fn load_bool(a: &Array) -> Result<Vec<bool>> {
    let a = a.astype(DType::Bool)?.astype(DType::U8)?;
    let bytes = a.to_vec::<u8>().expect("cast to u8");
    Ok(bytes.into_iter().map(|x| x != 0).collect())
}

/// `data` as an array of `dtype`. Numbers are stored in integers as C casts them: truncated
/// toward zero, and wrapped if they do not fit.
pub(crate) fn cast(data: Vec<f64>, shape: &[usize], dtype: DType) -> Result<Array> {
    supported(dtype)?;
    if dtype.is_float() {
        let a = Array::from_vec(data, shape)?;
        return match dtype {
            DType::F64 => Ok(a),
            d => a.astype(d),
        };
    }
    let whole: Vec<i64> = if dtype.is_bool() {
        let bytes: Vec<u8> = data.into_iter().map(|x| x as i64 as u8).collect();
        return Array::from_vec(bytes, shape)?.astype(dtype);
    } else if dtype == DType::U64 {
        // Beyond the range of `i64`, the bits are those of the `u64`.
        data.into_iter()
            .map(|x| if x > -1.0 { x as u64 as i64 } else { x as i64 })
            .collect()
    } else if dtype.is_integer() {
        data.into_iter().map(|x| x as i64).collect()
    } else {
        return Err(Error::Type(format!("array type {dtype} not supported")));
    };
    Array::from_vec(whole, shape)?.astype(dtype)
}

/// `x` as an element of `dtype` holds it, for the places where SciPy computes in that type.
pub(crate) fn wrap(x: f64, dtype: DType) -> f64 {
    match dtype {
        DType::F64 => x,
        DType::F32 | DType::F16 => x as f32 as f64,
        DType::Bool => (x as i64 as u8) as f64,
        d => {
            let shift = 64 - 8 * d.size() as u32;
            let bits = if x > i64::MAX as f64 {
                x as u64 as i64
            } else {
                x as i64
            };
            if d.is_unsigned() {
                ((bits as u64) << shift >> shift) as f64
            } else {
                (bits << shift >> shift) as f64
            }
        }
    }
}

/// The distance in row-major elements between neighbours along each axis.
pub(crate) fn strides(shape: &[usize]) -> Vec<usize> {
    let mut out = vec![1; shape.len()];
    for i in (1..shape.len()).rev() {
        out[i - 1] = out[i] * shape[i];
    }
    out
}

/// The next multi-index in row-major order.
pub(crate) fn step(index: &mut [usize], shape: &[usize]) {
    for (i, &n) in index.iter_mut().zip(shape).rev() {
        *i += 1;
        if *i < n {
            return;
        }
        *i = 0;
    }
}

pub(crate) fn check_axis(axis: usize, ndim: usize) -> Result<()> {
    if axis >= ndim {
        return Err(Error::AxisOutOfRange { axis, ndim });
    }
    Ok(())
}
