//! Spectra, peaks and waveforms: the analysis part of `scipy.signal`.

use std::borrow::Cow;

use numers::{Array, DType, Error, Result};

use crate::field::{lend, load, store};

mod czt;
mod lombscargle;
mod peaks;
mod stft;
mod waveforms;
mod welch;

pub use czt::{Czt, czt, czt_points, zoom_fft};
pub use lombscargle::{Periodogram, lombscargle, vectorstrength};
pub use peaks::{
    CwtPeaks, Interval, PeakConditions, Peaks, argrelextrema, argrelmax, argrelmin, find_peaks,
    find_peaks_cwt, peak_prominences, peak_widths, ricker,
};
pub use stft::{
    Detrend, FftMode, ShortTimeFft, SlicePadding, Slices, StftScaling, closest_stft_dual_window,
    dual_window, window_equals_dual,
};
pub use waveforms::{
    Chirp, chirp, gausspulse, gausspulse_cutoff, gausspulse_in_phase, max_len_seq, sawtooth,
    square, sweep_poly, unit_impulse,
};
pub use welch::{
    Average, Inverse, Segments, SpectralScaling, SpectrogramMode, check_cola, check_nola,
    coherence, csd, istft, spectrogram, stft,
};

/// The real numbers of `a`, in row-major order.
fn reals(a: &Array) -> Result<Vec<f64>> {
    if a.dtype().is_complex() {
        return Err(Error::Type(format!(
            "real numbers needed, not {}",
            a.dtype()
        )));
    }
    load::<f64>(a, a.shape())
}

/// The elements of a 1-dimensional real array.
fn vector(a: &Array) -> Result<Cow<'_, [f64]>> {
    if a.ndim() != 1 {
        return Err(Error::Value("a 1-dimensional array is needed".into()));
    }
    match a.dtype() {
        DType::F64 => lend::<f64>(a, a.shape()),
        _ => reals(a).map(Cow::Owned),
    }
}

/// The array of `shape` with these numbers, in single precision if `dtype` is one.
fn real_array(data: Vec<f64>, shape: &[usize], dtype: DType) -> Result<Array> {
    match dtype {
        DType::F32 => store(data.into_iter().map(|x| x as f32).collect(), shape),
        _ => store(data, shape),
    }
}

/// Indices, as NumPy's `intp` holds them.
fn indices(data: impl IntoIterator<Item = usize>) -> Result<Array> {
    let data: Vec<i64> = data.into_iter().map(|i| i as i64).collect();
    let n = data.len();
    Array::from_vec(data, &[n])
}
