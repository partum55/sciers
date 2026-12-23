//! Peaks, waveforms, chirp z-transforms and periodograms.

use numers::{Array, Complex, Order};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sciers::signal::{self, Chirp, CwtPeaks, Czt, Interval, PeakConditions, Periodogram};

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

#[pyfunction]
fn peak_prominences<'py>(
    py: Python<'py>,
    x: Arg,
    peaks: Vec<usize>,
    wlen: Option<usize>,
) -> Three<'py> {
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
    peaks: Vec<usize>,
    rel_height: f64,
    data: Option<(Vec<f64>, Vec<usize>, Vec<usize>)>,
    wlen: Option<usize>,
) -> Four<'py> {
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
    // The comparator gets copies, which it may change.
    let copy = |a: &Array| to_python(py, a.copy(Order::C));
    let compare = |a: &Array, b: &Array| {
        call.keep(copy(a).and_then(|a| Ok(comparator.call1((a, copy(b)?))?.extract::<Arg>()?.0)))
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
fn gausspulse<'py>(py: Python<'py>, t: Arg, fc: f64, bw: f64, bwr: f64) -> Three<'py> {
    let (i, q, e) = run(py, || signal::gausspulse(&t.0, fc, bw, bwr))?;
    Ok((to_python(py, i)?, to_python(py, q)?, to_python(py, e)?))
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
    Ok(())
}
