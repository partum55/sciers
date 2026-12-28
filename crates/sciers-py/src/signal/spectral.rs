//! Peaks, waveforms, chirp z-transforms, periodograms and short-time transforms.

use numers::{Array, Complex};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sciers::signal::{
    self, Average, Chirp, CwtPeaks, Czt, Detrend, FftMode, Interval, PeakConditions, Periodogram,
    Segments, ShortTimeFft, SlicePadding, Slices, SpectralScaling, SpectrogramMode, StftScaling,
    Trend,
};

use crate::bridge::{Arg, to_python};
use crate::caller::Caller;
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;
type Two<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;
type Three<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)>;
type Four<'py> = PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
)>;

/// Runs `f` without the GIL.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> numers::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

fn array(py: Python<'_>, f: impl FnOnce() -> numers::Result<Array> + Send) -> Object<'_> {
    to_python(py, run(py, f)?)
}

/// The smallest and largest value of a property of peaks.
type Bounds = Option<(Option<Arg>, Option<Arg>)>;

fn interval(bounds: Bounds) -> Option<Interval> {
    bounds.map(|(min, max)| Interval {
        min: min.map(|a| a.0),
        max: max.map(|a| a.0),
    })
}

/// The peaks, their properties, and whether there was a prominence or a width of 0.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn find_peaks<'py>(
    py: Python<'py>,
    x: Arg,
    height: Bounds,
    threshold: Bounds,
    distance: Option<f64>,
    prominence: Bounds,
    width: Bounds,
    wlen: Option<usize>,
    rel_height: f64,
    plateau_size: Bounds,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>, bool, bool)> {
    let conditions = PeakConditions {
        height: interval(height),
        threshold: interval(threshold),
        distance,
        prominence: interval(prominence),
        width: interval(width),
        wlen,
        rel_height,
        plateau_size: interval(plateau_size),
    };
    let found = run(py, || signal::find_peaks(&x.0, &conditions))?;
    let properties = PyDict::new(py);
    for (name, value) in found.properties {
        properties.set_item(name, to_python(py, value)?)?;
    }
    Ok((
        to_python(py, found.peaks)?,
        properties,
        found.zero_prominence,
        found.zero_width,
    ))
}

/// The indices of an array, negative ones as too large ones, which the checks refuse.
fn places(a: &Arg) -> Vec<usize> {
    let a = a.0.to_vec::<i64>().unwrap_or_default();
    (a.into_iter()
        .map(|i| usize::try_from(i).unwrap_or(usize::MAX)))
    .collect()
}

#[pyfunction]
fn peak_prominences<'py>(py: Python<'py>, x: Arg, peaks: Arg, wlen: Option<usize>) -> Three<'py> {
    let peaks = places(&peaks);
    let (p, left, right) = run(py, || signal::peak_prominences(&x.0, &peaks, wlen))?;
    Ok((
        to_python(py, p)?,
        to_python(py, left)?,
        to_python(py, right)?,
    ))
}

#[pyfunction]
fn peak_widths<'py>(
    py: Python<'py>,
    x: Arg,
    peaks: Arg,
    rel_height: f64,
    data: Option<(Arg, Arg, Arg)>,
    wlen: Option<usize>,
) -> Four<'py> {
    let peaks = places(&peaks);
    let data = data.map(|(p, left, right)| {
        let p = p.0.to_vec::<f64>().unwrap_or_default();
        (p, places(&left), places(&right))
    });
    let data = data
        .as_ref()
        .map(|d| (d.0.as_slice(), d.1.as_slice(), d.2.as_slice()));
    let (w, h, from, to) = run(py, || {
        signal::peak_widths(&x.0, &peaks, rel_height, data, wlen)
    })?;
    Ok((
        to_python(py, w)?,
        to_python(py, h)?,
        to_python(py, from)?,
        to_python(py, to)?,
    ))
}

#[pyfunction]
fn argrelextrema<'py>(
    py: Python<'py>,
    data: Arg,
    comparator: Bound<'py, PyAny>,
    axis: isize,
    order: usize,
    wrap: bool,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let call = Caller::new(py);
    let compare = |a: &Array, b: &Array| {
        let given = |a: &Array| to_python(py, a.clone());
        call.keep(given(a).and_then(|a| Ok(comparator.call1((a, given(b)?))?.extract::<Arg>()?.0)))
    };
    let found = signal::argrelextrema(&data.0, compare, axis, order, wrap);
    let found = call.finish(found)?;
    found.into_iter().map(|a| to_python(py, a)).collect()
}

/// `wavelet` is a function of the number of points and the width, or `None` for Ricker's.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn find_peaks_cwt<'py>(
    py: Python<'py>,
    vector: Arg,
    widths: Vec<f64>,
    wavelet: Option<Bound<'py, PyAny>>,
    max_distances: Option<Vec<f64>>,
    gap_thresh: Option<f64>,
    min_length: Option<f64>,
    min_snr: f64,
    noise_perc: f64,
    window_size: Option<f64>,
) -> Object<'py> {
    let options = CwtPeaks {
        max_distances,
        gap_thresh,
        min_length,
        min_snr,
        noise_perc,
        window_size,
    };
    let Some(f) = wavelet else {
        return array(py, || {
            signal::find_peaks_cwt(&vector.0, &widths, signal::ricker, &options)
        });
    };
    let call = Caller::new(py);
    let wave = |points: f64, width: f64| {
        // Whole numbers are passed as `int`, for functions such as `numers.zeros`.
        let result = match points.fract() == 0.0 {
            true => f.call1((points as i64, width)),
            false => f.call1((points, width)),
        };
        call.keep(result.and_then(|y| Ok(y.extract::<Arg>()?.0)))
    };
    let found = signal::find_peaks_cwt(&vector.0, &widths, wave, &options);
    to_python(py, call.finish(found)?)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn chirp<'py>(
    py: Python<'py>,
    t: Arg,
    f0: f64,
    t1: f64,
    f1: f64,
    method: &str,
    vertex_zero: bool,
    phi: f64,
    complex: bool,
) -> Object<'py> {
    let method = match method {
        "linear" => Chirp::Linear,
        "quadratic" => Chirp::Quadratic { vertex_zero },
        "logarithmic" => Chirp::Logarithmic,
        _ => Chirp::Hyperbolic,
    };
    array(py, || signal::chirp(&t.0, f0, t1, f1, method, phi, complex))
}

#[pyfunction]
fn sawtooth<'py>(py: Python<'py>, t: Arg, width: Arg) -> Object<'py> {
    array(py, || signal::sawtooth(&t.0, &width.0))
}

#[pyfunction]
fn square<'py>(py: Python<'py>, t: Arg, duty: Arg) -> Object<'py> {
    array(py, || signal::square(&t.0, &duty.0))
}

#[pyfunction]
fn gausspulse<'py>(
    py: Python<'py>,
    t: Arg,
    fc: f64,
    bw: f64,
    bwr: f64,
    quadrature: bool,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let parts = run(py, || match quadrature {
        true => signal::gausspulse(&t.0, fc, bw, bwr).map(|(i, q, e)| vec![i, e, q]),
        false => signal::gausspulse_in_phase(&t.0, fc, bw, bwr).map(|(i, e)| vec![i, e]),
    })?;
    parts.into_iter().map(|a| to_python(py, a)).collect()
}

#[pyfunction]
fn gausspulse_cutoff(py: Python<'_>, fc: f64, bw: f64, bwr: f64, tpr: f64) -> PyResult<f64> {
    run(py, || signal::gausspulse_cutoff(fc, bw, bwr, tpr))
}

#[pyfunction]
fn sweep_poly<'py>(py: Python<'py>, t: Arg, poly: Arg, phi: f64) -> Object<'py> {
    array(py, || signal::sweep_poly(&t.0, &poly.0, phi))
}

#[pyfunction]
fn max_len_seq<'py>(
    py: Python<'py>,
    nbits: usize,
    state: Option<Vec<bool>>,
    length: Option<usize>,
    taps: Option<Vec<usize>>,
) -> Two<'py> {
    let (seq, state) = run(py, || {
        signal::max_len_seq(nbits, state.as_deref(), length, taps.as_deref())
    })?;
    Ok((to_python(py, seq)?, to_python(py, state)?))
}

#[pyfunction]
fn vectorstrength<'py>(py: Python<'py>, events: Arg, period: Arg) -> Two<'py> {
    let (strength, phase) = run(py, || signal::vectorstrength(&events.0, &period.0))?;
    Ok((to_python(py, strength)?, to_python(py, phase)?))
}

/// The real and imaginary part of a complex number.
type Parts = (f64, f64);

fn complex((re, im): Parts) -> Complex<f64> {
    Complex { re, im }
}

#[pyfunction]
fn czt_points(py: Python<'_>, m: usize, w: Option<Parts>, a: Parts) -> Object<'_> {
    array(py, || signal::czt_points(m, w.map(complex), complex(a)))
}

#[pyclass(frozen, module = "sciers._sciers")]
struct Plan(Czt);

#[pymethods]
impl Plan {
    fn apply<'py>(&self, py: Python<'py>, x: Arg, axis: isize) -> Object<'py> {
        array(py, || self.0.apply(&x.0, axis))
    }
}

#[pyfunction]
fn czt_plan(py: Python<'_>, n: usize, m: usize, w: Option<Parts>, a: Parts) -> PyResult<Plan> {
    run(py, || Czt::new(n, m, w.map(complex), complex(a))).map(Plan)
}

#[pyfunction]
fn zoom_plan(
    py: Python<'_>,
    n: usize,
    m: usize,
    f: Parts,
    fs: f64,
    endpoint: bool,
) -> PyResult<Plan> {
    run(py, || Czt::zoom(n, m, f, fs, endpoint)).map(Plan)
}

#[pyfunction]
fn lombscargle<'py>(
    py: Python<'py>,
    x: Arg,
    y: Arg,
    freqs: Arg,
    weights: Option<Arg>,
    floating_mean: bool,
    normalize: &str,
) -> Object<'py> {
    let normalize = match normalize {
        "power" => Periodogram::Power,
        "normalize" => Periodogram::Normalize,
        _ => Periodogram::Amplitude,
    };
    let weights = weights.as_ref().map(|w| &w.0);
    array(py, || {
        signal::lombscargle(&x.0, &y.0, &freqs.0, weights, floating_mean, normalize)
    })
}

// Short-time transforms and the spectra of segments.

/// The value that `name` stands for.
fn named<T: Copy>(name: &str, values: &[(&str, T)]) -> PyResult<T> {
    let found = values.iter().find(|(n, _)| *n == name);
    found
        .map(|&(_, v)| v)
        .ok_or_else(|| PyValueError::new_err(format!("unknown value '{name}'")))
}

fn padding(name: &str) -> PyResult<SlicePadding> {
    let values = [
        ("zeros", SlicePadding::Zeros),
        ("constant", SlicePadding::Edge),
        ("edge", SlicePadding::Edge),
        ("even", SlicePadding::Even),
        ("odd", SlicePadding::Odd),
    ];
    named(name, &values)
}

/// The window, the dual window, hop, fs, fft_mode, mfft, phase_shift and scaling of a
/// `ShortTimeFFT`.
type Spec = (
    Arg,
    Option<Arg>,
    usize,
    f64,
    String,
    usize,
    Option<isize>,
    Option<String>,
);

fn plan(spec: Spec) -> PyResult<ShortTimeFft> {
    let (win, dual, hop, fs, mode, mfft, phase_shift, scaling) = spec;
    let modes = [
        ("twosided", FftMode::TwoSided),
        ("centered", FftMode::Centered),
        ("onesided", FftMode::OneSided),
        ("onesided2X", FftMode::OneSided2X),
    ];
    let scalings = [
        ("magnitude", StftScaling::Magnitude),
        ("psd", StftScaling::Psd),
        ("unitary", StftScaling::Unitary),
    ];
    Ok(ShortTimeFft {
        win: win.0,
        dual_win: dual.map(|d| d.0),
        hop,
        fs,
        fft_mode: named(&mode, &modes)?,
        mfft,
        phase_shift,
        scaling: scaling.map(|s| named(&s, &scalings)).transpose()?,
    })
}

/// Runs `f` with the function that `detr` names or is.
fn detrending<T: Send>(
    py: Python<'_>,
    detr: Option<&Bound<'_, PyAny>>,
    f: impl FnOnce(Detrend<'_>) -> numers::Result<T> + Send,
) -> PyResult<T> {
    let Some(detr) = detr else {
        return run(py, || f(None));
    };
    if let Ok(name) = detr.extract::<String>() {
        let trends = [
            ("constant", false),
            ("c", false),
            ("linear", true),
            ("l", true),
        ];
        let trend = match named(&name, &trends) {
            Ok(true) => Trend::Linear(Vec::new()),
            Ok(false) => Trend::Constant,
            Err(_) => {
                return Err(PyValueError::new_err(
                    "Trend type must be 'linear' or 'constant'.",
                ));
            }
        };
        return run(py, || {
            f(Some(&mut |a: &Array| signal::detrend(a, -1, &trend)))
        });
    }
    let call = Caller::new(py);
    let out = f(Some(&mut |a: &Array| call.vector(detr, a)));
    call.finish(out)
}

#[pyfunction]
fn stft_border(py: Python<'_>, spec: Spec, which: &str, n: usize) -> PyResult<(isize, isize)> {
    let stft = plan(spec)?;
    let out = match which {
        "pre" => stft.pre_padding(),
        "post" => stft.post_padding(n),
        "lower" => stft.lower_border_end(),
        _ => stft.upper_border_begin(n),
    };
    out.map_err(|e| to_py(py, e))
}

#[pyfunction]
fn stft_factor(py: Python<'_>, spec: Spec, scaling: &str) -> PyResult<f64> {
    let stft = plan(spec)?;
    let out = match scaling {
        "magnitude" => stft.fac_magnitude(),
        _ => stft.fac_psd(),
    };
    out.map_err(|e| to_py(py, e))
}

#[pyfunction]
fn stft_f(py: Python<'_>, spec: Spec) -> Object<'_> {
    let stft = plan(spec)?;
    array(py, move || stft.f())
}

#[pyfunction]
fn stft_t(
    py: Python<'_>,
    spec: Spec,
    n: usize,
    p0: isize,
    p1: isize,
    k_offset: isize,
) -> Object<'_> {
    let stft = plan(spec)?;
    array(py, move || stft.t(n, Some(p0), Some(p1), k_offset))
}

#[pyfunction]
fn stft_segments<'py>(
    py: Python<'py>,
    spec: Spec,
    x: Arg,
    p0: isize,
    p1: isize,
    k_offset: isize,
    pad: &str,
) -> Object<'py> {
    let (stft, pad) = (plan(spec)?, padding(pad)?);
    array(py, move || stft.segments(&x.0, p0, p1, k_offset, pad))
}

#[pyfunction]
fn stft_fft(py: Python<'_>, spec: Spec, x: Arg) -> Object<'_> {
    let stft = plan(spec)?;
    array(py, move || stft.fft(&x.0))
}

#[pyfunction]
fn stft_ifft(py: Python<'_>, spec: Spec, s: Arg) -> Object<'_> {
    let stft = plan(spec)?;
    array(py, move || stft.ifft(&s.0))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn stft_forward<'py>(
    py: Python<'py>,
    spec: Spec,
    x: Arg,
    detr: Option<Bound<'py, PyAny>>,
    p0: isize,
    p1: isize,
    k_offset: isize,
    pad: &str,
    axis: isize,
) -> Object<'py> {
    let stft = plan(spec)?;
    let slices = Slices {
        p0: Some(p0),
        p1: Some(p1),
        k_offset,
        padding: padding(pad)?,
    };
    let out = detrending(py, detr.as_ref(), move |detrend| {
        stft.stft(&x.0, &slices, detrend, axis)
    })?;
    to_python(py, out)
}

#[pyfunction]
fn stft_inverse<'py>(
    py: Python<'py>,
    spec: Spec,
    s: Arg,
    k0: isize,
    k1: Option<isize>,
    f_axis: isize,
    t_axis: isize,
) -> Object<'py> {
    let stft = plan(spec)?;
    array(py, move || stft.istft(&s.0, k0, k1, f_axis, t_axis))
}

#[pyfunction]
fn dual_window(py: Python<'_>, win: Arg, hop: usize) -> Object<'_> {
    array(py, move || signal::dual_window(&win.0, hop))
}

#[pyfunction]
fn closest_dual_window<'py>(
    py: Python<'py>,
    win: Arg,
    hop: usize,
    desired: Arg,
    scaled: bool,
) -> PyResult<(Bound<'py, PyAny>, Parts)> {
    let (dual, alpha) = run(py, move || {
        signal::closest_stft_dual_window(&win.0, hop, &desired.0, scaled)
    })?;
    Ok((to_python(py, dual)?, (alpha.re, alpha.im)))
}

#[pyfunction]
fn window_equals_dual(py: Python<'_>, desired: Arg, hop: usize) -> Object<'_> {
    array(py, move || signal::window_equals_dual(&desired.0, hop))
}

/// The window, noverlap, nfft, whether the spectrum is one-sided, the scaling and the axis.
type Cut = (Arg, isize, usize, bool, String, isize);

fn cut(cut: Cut) -> PyResult<Segments> {
    let (window, noverlap, nfft, onesided, scaling, axis) = cut;
    let scalings = [
        ("density", SpectralScaling::Density),
        ("psd", SpectralScaling::Density),
        ("spectrum", SpectralScaling::Spectrum),
    ];
    Ok(Segments {
        window: window.0,
        noverlap,
        nfft,
        onesided,
        scaling: named(&scaling, &scalings)?,
        axis,
    })
}

#[pyfunction]
fn csd<'py>(
    py: Python<'py>,
    x: Arg,
    y: Option<Arg>,
    fs: f64,
    segments: Cut,
    median: bool,
    detr: Option<Bound<'py, PyAny>>,
) -> Two<'py> {
    let segments = cut(segments)?;
    let average = match median {
        true => Average::Median,
        false => Average::Mean,
    };
    let (f, pxy) = detrending(py, detr.as_ref(), move |detrend| {
        let y = y.as_ref().map(|y| &y.0);
        signal::csd(&x.0, y, fs, &segments, average, detrend)
    })?;
    Ok((to_python(py, f)?, to_python(py, pxy)?))
}

#[pyfunction]
fn stft_segmented<'py>(
    py: Python<'py>,
    x: Arg,
    fs: f64,
    segments: Cut,
    boundary: Option<&str>,
    pad_end: bool,
    detr: Option<Bound<'py, PyAny>>,
) -> Three<'py> {
    let segments = cut(segments)?;
    let boundary = boundary.map(padding).transpose()?;
    let (f, t, z) = detrending(py, detr.as_ref(), move |detrend| {
        signal::stft(&x.0, fs, &segments, boundary, pad_end, detrend)
    })?;
    Ok((to_python(py, f)?, to_python(py, t)?, to_python(py, z)?))
}

#[pyfunction]
fn spectrogram<'py>(
    py: Python<'py>,
    x: Arg,
    fs: f64,
    segments: Cut,
    mode: &str,
    detr: Option<Bound<'py, PyAny>>,
) -> Three<'py> {
    let segments = cut(segments)?;
    let modes = [
        ("psd", SpectrogramMode::Psd),
        ("complex", SpectrogramMode::Complex),
        ("magnitude", SpectrogramMode::Magnitude),
        ("angle", SpectrogramMode::Angle),
        ("phase", SpectrogramMode::Phase),
    ];
    let mode = named(mode, &modes)?;
    let (f, t, z) = detrending(py, detr.as_ref(), move |detrend| {
        signal::spectrogram(&x.0, fs, &segments, mode, detrend)
    })?;
    Ok((to_python(py, f)?, to_python(py, t)?, to_python(py, z)?))
}

/// The signal, and whether the NOLA condition held.
#[pyfunction]
fn istft_segmented<'py>(
    py: Python<'py>,
    zxx: Arg,
    fs: f64,
    segments: Cut,
    boundary: bool,
    time_axis: isize,
    freq_axis: isize,
) -> PyResult<(Bound<'py, PyAny>, bool)> {
    let segments = cut(segments)?;
    let out = run(py, move || {
        signal::istft(&zxx.0, fs, &segments, boundary, time_axis, freq_axis)
    })?;
    Ok((to_python(py, out.x)?, out.invertible))
}

#[pyfunction]
fn check_cola(py: Python<'_>, window: Arg, noverlap: usize, tol: f64) -> PyResult<bool> {
    run(py, move || signal::check_cola(&window.0, noverlap, tol))
}

#[pyfunction]
fn check_nola(py: Python<'_>, window: Arg, noverlap: usize, tol: f64) -> PyResult<bool> {
    run(py, move || signal::check_nola(&window.0, noverlap, tol))
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(find_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(peak_prominences, m)?)?;
    m.add_function(wrap_pyfunction!(peak_widths, m)?)?;
    m.add_function(wrap_pyfunction!(argrelextrema, m)?)?;
    m.add_function(wrap_pyfunction!(find_peaks_cwt, m)?)?;
    m.add_function(wrap_pyfunction!(chirp, m)?)?;
    m.add_function(wrap_pyfunction!(sawtooth, m)?)?;
    m.add_function(wrap_pyfunction!(square, m)?)?;
    m.add_function(wrap_pyfunction!(gausspulse, m)?)?;
    m.add_function(wrap_pyfunction!(gausspulse_cutoff, m)?)?;
    m.add_function(wrap_pyfunction!(sweep_poly, m)?)?;
    m.add_function(wrap_pyfunction!(max_len_seq, m)?)?;
    m.add_function(wrap_pyfunction!(vectorstrength, m)?)?;
    m.add_function(wrap_pyfunction!(czt_points, m)?)?;
    m.add_function(wrap_pyfunction!(czt_plan, m)?)?;
    m.add_function(wrap_pyfunction!(zoom_plan, m)?)?;
    m.add_function(wrap_pyfunction!(lombscargle, m)?)?;
    m.add_function(wrap_pyfunction!(stft_border, m)?)?;
    m.add_function(wrap_pyfunction!(stft_factor, m)?)?;
    m.add_function(wrap_pyfunction!(stft_f, m)?)?;
    m.add_function(wrap_pyfunction!(stft_t, m)?)?;
    m.add_function(wrap_pyfunction!(stft_segments, m)?)?;
    m.add_function(wrap_pyfunction!(stft_fft, m)?)?;
    m.add_function(wrap_pyfunction!(stft_ifft, m)?)?;
    m.add_function(wrap_pyfunction!(stft_forward, m)?)?;
    m.add_function(wrap_pyfunction!(stft_inverse, m)?)?;
    m.add_function(wrap_pyfunction!(dual_window, m)?)?;
    m.add_function(wrap_pyfunction!(closest_dual_window, m)?)?;
    m.add_function(wrap_pyfunction!(window_equals_dual, m)?)?;
    m.add_function(wrap_pyfunction!(csd, m)?)?;
    m.add_function(wrap_pyfunction!(stft_segmented, m)?)?;
    m.add_function(wrap_pyfunction!(spectrogram, m)?)?;
    m.add_function(wrap_pyfunction!(istft_segmented, m)?)?;
    m.add_function(wrap_pyfunction!(check_cola, m)?)?;
    m.add_function(wrap_pyfunction!(check_nola, m)?)?;
    Ok(())
}
