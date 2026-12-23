//! Filters of Fourier transforms, after `ni_fourier.c` of SciPy.
//!
//! The input is the transform of an array, with its zero frequency first along every axis, as
//! an FFT gives it. `real` says that it is the transform of a real array along `axis`, of the
//! length given, so that it holds no negative frequencies along it.

use std::f64::consts::PI;

use numers::{Array, Complex, DType, Error, Result};

use super::{check_axis, step, supported};
use crate::special::j1;

/// The window that [`fourier_filter`] smooths with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// A Gaussian whose standard deviations are `sizes`.
    Gaussian,
    /// A box with sides `sizes`.
    Uniform,
    /// An ellipsoid with axes `sizes`, in one to three dimensions.
    Ellipsoid,
}

/// The elements of an array as complex numbers.
fn load(a: &Array) -> Result<Vec<Complex<f64>>> {
    if supported(a.dtype()).is_err() {
        return Err(Error::Runtime("data type not supported".into()));
    }
    let a = a.astype(DType::C128)?;
    Ok(a.to_vec::<Complex<f64>>().expect("cast to complex128"))
}

/// The frequency of element `k` of an axis of `n`, in cycles per length.
fn frequency(k: usize, n: usize, real: bool) -> f64 {
    if real || k < n.div_ceil(2) {
        k as f64
    } else {
        k as f64 - n as f64
    }
}

fn finish(values: Vec<Complex<f64>>, shape: &[usize], output: DType) -> Result<Array> {
    let a = Array::from_vec(values, shape)?;
    if output.is_complex() {
        a.astype(output)
    } else {
        numers::complex::real(&a)?.astype(output)
    }
}

/// Multiplies a Fourier transform by that of the window. The `output` type is complex for a
/// complex input, and may be real for a real one.
pub fn fourier_filter(
    input: &Array,
    kernel: Kernel,
    sizes: &[f64],
    real: Option<usize>,
    axis: usize,
    output: DType,
) -> Result<Array> {
    let shape = input.shape();
    let ndim = shape.len();
    check_axis(axis, ndim)?;
    if sizes.len() != ndim {
        return Err(super::invalid(
            "sequence argument must have length equal to input rank",
        ));
    }
    if kernel == Kernel::Ellipsoid && ndim > 3 {
        return Err(Error::Runtime(
            "Only 1d, 2d and 3d inputs are supported".into(),
        ));
    }
    if input.dtype().is_complex() && !output.is_complex() {
        return Err(Error::Runtime("data type not supported".into()));
    }
    // What each element of each axis contributes: the factor of the separable kernels, and the
    // term of the radius of the ellipsoid.
    let tables: Vec<Vec<f64>> = (0..ndim)
        .map(|d| {
            let (n, size) = (shape[d], sizes[d]);
            let real = if d == axis { real } else { None };
            let length = real.unwrap_or(n) as f64;
            let at = |k| frequency(k, n, real.is_some());
            (0..n)
                .map(|k| match kernel {
                    _ if n == 1 && kernel != Kernel::Ellipsoid => 1.0,
                    Kernel::Gaussian => {
                        let p = size * PI / length;
                        let x = -2.0 * p * p * at(k) * at(k);
                        if x.abs() > 50.0 { 0.0 } else { x.exp() }
                    }
                    Kernel::Uniform => {
                        let p = PI * size / length;
                        let x = p * at(k);
                        match (k, p > 0.0) {
                            (0, _) => 1.0,
                            (_, true) => x.sin() / x,
                            _ => 0.0,
                        }
                    }
                    Kernel::Ellipsoid => {
                        let x = at(k) * (PI * size / length);
                        if ndim > 1 { x * x } else { x }
                    }
                })
                .collect()
        })
        .collect();
    let mut index = vec![0; ndim];
    let mut values = load(input)?;
    for value in &mut values {
        let terms = tables.iter().zip(&index).map(|(t, &k)| t[k]);
        let factor = if kernel != Kernel::Ellipsoid {
            terms.fold(1.0, |a, b| a * b)
        } else {
            match ndim {
                1 => {
                    let x = tables[0][index[0]];
                    if x != 0.0 { x.sin() / x } else { 1.0 }
                }
                2 => {
                    let r = terms.fold(0.0, |a, b| a + b).sqrt();
                    if r > 0.0 { 2.0 * j1(r) / r } else { 1.0 }
                }
                _ => {
                    let r = terms.fold(0.0, |a, b| a + b).sqrt();
                    if r > 0.0 {
                        3.0 * (r.sin() - r * r.cos()) / (r * r * r)
                    } else {
                        1.0
                    }
                }
            }
        };
        *value = Complex::new(value.re * factor, value.im * factor);
        step(&mut index, shape);
    }
    finish(values, shape, output)
}

/// Multiplies a Fourier transform by the phases that shift the array by `shifts`. The `output`
/// type is complex.
pub fn fourier_shift(
    input: &Array,
    shifts: &[f64],
    real: Option<usize>,
    axis: usize,
    output: DType,
) -> Result<Array> {
    let shape = input.shape();
    let ndim = shape.len();
    check_axis(axis, ndim)?;
    if shifts.len() != ndim {
        return Err(super::invalid(
            "sequence argument must have length equal to input rank",
        ));
    }
    if !output.is_complex() {
        return Err(Error::Runtime("data type not supported".into()));
    }
    let tables: Vec<Vec<f64>> = (0..ndim)
        .map(|d| {
            let n = shape[d];
            let real = if d == axis { real } else { None };
            let turn = -2.0 * PI * shifts[d] / real.unwrap_or(n) as f64;
            (0..n)
                .map(|k| {
                    if n > 1 {
                        turn * frequency(k, n, real.is_some())
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    let mut index = vec![0; ndim];
    let mut values = load(input)?;
    for value in &mut values {
        let phase = tables.iter().zip(&index).fold(0.0, |a, (t, &k)| a + t[k]);
        let (sin, cos) = phase.sin_cos();
        *value = Complex::new(
            value.re * cos - value.im * sin,
            value.re * sin + value.im * cos,
        );
        step(&mut index, shape);
    }
    finish(values, shape, output)
}
