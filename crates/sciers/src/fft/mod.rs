//! Discrete Fourier and related transforms: `scipy.fft`.
//!
//! The complex, real and Hermitian transforms are those of [`numers::fft`], which keep `f32` and
//! `f64` precision. To them this adds the n-dimensional Hermitian transforms, the cosine and sine
//! transforms, the fast Hankel transform and the fast lengths.
//!
//! ```
//! use sciers::{Array, fft};
//!
//! let x = Array::from_vec(vec![1.0_f32, 2.0, 3.0, 4.0], &[4])?;
//! let n = fft::next_fast_len(7, true);
//! let spectrum = fft::rfft(&x, Some(n), -1, fft::Norm::Backward)?;
//! assert_eq!(spectrum.shape(), &[n / 2 + 1]);
//! let back = fft::irfft(&spectrum, Some(n), -1, fft::Norm::Backward)?;
//! let y = fft::dct(&x, 2, None, -1, fft::Norm::Ortho, None)?;
//! assert_eq!((back.dtype(), y.dtype()), (x.dtype(), x.dtype()));
//! # Ok::<(), sciers::Error>(())
//! ```

mod fftlog;
mod length;
mod real;

use numers::complex::conj;
use numers::{Array, Result};

pub use fftlog::{fht, fht_is_singular, fhtoffset, ifht};
pub use length::{next_fast_len, prev_fast_len};
pub use numers::fft::{
    Norm, fft, fft2, fftfreq, fftn, fftshift, hfft, ifft, ifft2, ifftn, ifftshift, ihfft, irfft,
    irfft2, irfftn, rfft, rfft2, rfftfreq, rfftn,
};
pub use real::{dct, dctn, dst, dstn, idct, idctn, idst, idstn};

/// The norm of the transform in the other direction.
fn swapped(norm: Norm) -> Norm {
    match norm {
        Norm::Backward => Norm::Forward,
        Norm::Forward => Norm::Backward,
        Norm::Ortho => Norm::Ortho,
    }
}

/// The n-dimensional [`hfft`], of an array with Hermitian symmetry, which gives real numbers.
/// `s` and `axes` are those of [`irfftn`].
pub fn hfftn(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    irfftn(&conj(a, None)?, s, axes, swapped(norm))
}

/// The inverse of [`hfftn`], of a real array.
pub fn ihfftn(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    conj(&rfftn(a, s, axes, swapped(norm))?, None)
}

/// [`hfftn`] over two axes, by default the last two.
pub fn hfft2(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    hfftn(a, s, Some(axes.unwrap_or(&[-2, -1])), norm)
}

/// [`ihfftn`] over two axes, by default the last two.
pub fn ihfft2(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    ihfftn(a, s, Some(axes.unwrap_or(&[-2, -1])), norm)
}
