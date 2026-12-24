//! What `sciers/signal/_base.py` and `windows.py` call.

use numers::{Array, Complex};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::signal::windows::{DpssNorm, Window, dpss as dpss_windows, get_window};
use sciers::signal::{
    Boundary, ConvolveMode, Domain, EnvelopeOptions, Extension, Method, Padding, Residual, Taps,
    Trend,
};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;
type Pair<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

/// Runs `f` without the GIL.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> numers::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

fn array(py: Python<'_>, f: impl FnOnce() -> numers::Result<Array> + Send) -> Object<'_> {
    to_python(py, run(py, f)?)
}

fn unknown(what: &str, name: &str) -> PyErr {
    PyValueError::new_err(format!("unknown {what}: {name}"))
}

/// The window of a name of `scipy.signal.windows` and its parameters.
fn window_of(name: &str, p: &[f64]) -> PyResult<Window> {
    let one = || p.first().copied().ok_or_else(|| unknown("window", name));
    Ok(match name {
        "boxcar" => Window::Boxcar,
        "triang" => Window::Triang,
        "parzen" => Window::Parzen,
        "bohman" => Window::Bohman,
        "blackman" => Window::Blackman,
        "nuttall" => Window::Nuttall,
        "blackmanharris" => Window::BlackmanHarris,
        "flattop" => Window::FlatTop,
        "bartlett" => Window::Bartlett,
        "barthann" => Window::BartHann,
        "hann" => Window::Hann,
        "hamming" => Window::Hamming,
        "cosine" => Window::Cosine,
        "lanczos" => Window::Lanczos,
        "tukey" => Window::Tukey(one()?),
        "kaiser" => Window::Kaiser(one()?),
        "kaiser_bessel_derived" => Window::KaiserBesselDerived(one()?),
        "gaussian" => Window::Gaussian(one()?),
        "general_hamming" => Window::GeneralHamming(one()?),
        "general_cosine" => Window::GeneralCosine(p.to_vec()),
        "chebwin" => Window::Chebwin(one()?),
        "dpss" => Window::Dpss(one()?),
        "general_gaussian" if p.len() == 2 => Window::GeneralGaussian { p: p[0], sig: p[1] },
        "exponential" => Window::Exponential {
            tau: one()?,
            center: p.get(1).copied(),
        },
        "taylor" if p.len() == 3 => Window::Taylor {
            nbar: p[0] as usize,
            sll: p[1],
            norm: p[2] != 0.0,
        },
        _ => return Err(unknown("window", name)),
    })
}

#[pyfunction]
fn window<'py>(py: Python<'py>, name: &str, m: usize, sym: bool, params: Vec<f64>) -> Object<'py> {
    let window = window_of(name, &params)?;
    array(py, || get_window(&window, m, !sym))
}

#[pyfunction]
fn dpss<'py>(py: Python<'py>, m: usize, nw: f64, kmax: usize, sym: bool, norm: &str) -> Pair<'py> {
    let norm = match norm {
        "two" => DpssNorm::Two,
        "approximate" => DpssNorm::Approximate,
        "subsample" => DpssNorm::Subsample,
        _ => return Err(unknown("norm", norm)),
    };
    let (windows, ratios) = run(py, || {
        let (w, r) = dpss_windows(m, nw, kmax, sym, norm)?;
        let k = r.len();
        Ok((Array::from_vec(w, &[k, m])?, Array::from_vec(r, &[k])?))
    })?;
    Ok((to_python(py, windows)?, to_python(py, ratios)?))
}

fn mode_of(name: &str) -> PyResult<ConvolveMode> {
    match name {
        "full" => Ok(ConvolveMode::Full),
        "same" => Ok(ConvolveMode::Same),
        "valid" => Ok(ConvolveMode::Valid),
        _ => Err(unknown("mode", name)),
    }
}

fn method_of(name: &str) -> PyResult<Method> {
    match name {
        "auto" => Ok(Method::Auto),
        "direct" => Ok(Method::Direct),
        "fft" => Ok(Method::Fft),
        _ => Err(unknown("method", name)),
    }
}

#[pyfunction]
fn convolve<'py>(py: Python<'py>, x: Arg, h: Arg, mode: &str, method: &str) -> Object<'py> {
    let (mode, method) = (mode_of(mode)?, method_of(method)?);
    array(py, || sciers::signal::convolve(&x.0, &h.0, mode, method))
}

#[pyfunction]
fn correlate<'py>(py: Python<'py>, x: Arg, y: Arg, mode: &str, method: &str) -> Object<'py> {
    let (mode, method) = (mode_of(mode)?, method_of(method)?);
    array(py, || sciers::signal::correlate(&x.0, &y.0, mode, method))
}

#[pyfunction]
fn choose_conv_method(py: Python<'_>, x: Arg, h: Arg, mode: &str) -> PyResult<&'static str> {
    let mode = mode_of(mode)?;
    let method = run(py, || sciers::signal::choose_conv_method(&x.0, &h.0, mode))?;
    Ok(match method {
        Method::Fft => "fft",
        _ => "direct",
    })
}

#[pyfunction]
fn fftconvolve<'py>(
    py: Python<'py>,
    x: Arg,
    h: Arg,
    mode: &str,
    axes: Option<Vec<isize>>,
    overlap_add: bool,
) -> Object<'py> {
    let mode = mode_of(mode)?;
    let f = match overlap_add {
        true => sciers::signal::oaconvolve,
        false => sciers::signal::fftconvolve,
    };
    array(py, || f(&x.0, &h.0, mode, axes.as_deref()))
}

#[pyfunction]
fn convolve2d<'py>(
    py: Python<'py>,
    x: Arg,
    h: Arg,
    mode: &str,
    boundary: &str,
    fill: Arg,
    correlate: bool,
) -> Object<'py> {
    let mode = mode_of(mode)?;
    let boundary = match boundary {
        "fill" => Boundary::Fill(fill.0.item_flat(0).map_err(|e| to_py(py, e))?),
        "wrap" => Boundary::Wrap,
        "symm" => Boundary::Symm,
        _ => return Err(unknown("boundary", boundary)),
    };
    let f = match correlate {
        true => sciers::signal::correlate2d,
        false => sciers::signal::convolve2d,
    };
    array(py, || f(&x.0, &h.0, mode, boundary))
}

#[pyfunction]
fn deconvolve<'py>(py: Python<'py>, signal: Arg, divisor: Arg) -> Pair<'py> {
    let (q, r) = run(py, || sciers::signal::deconvolve(&signal.0, &divisor.0))?;
    Ok((to_python(py, q)?, to_python(py, r)?))
}

fn extension_of(mode: &str, cval: (f64, f64)) -> PyResult<Extension> {
    Ok(match mode {
        "constant" => Extension::Constant(Complex {
            re: cval.0,
            im: cval.1,
        }),
        "symmetric" => Extension::Symmetric,
        "reflect" => Extension::Reflect,
        "edge" => Extension::Edge,
        "wrap" => Extension::Wrap,
        "smooth" => Extension::Smooth,
        "antisymmetric" => Extension::Antisymmetric,
        "antireflect" => Extension::Antireflect,
        "line" => Extension::Line,
        _ => return Err(PyValueError::new_err(format!("Unknown mode: {mode}"))),
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn upfirdn<'py>(
    py: Python<'py>,
    h: Arg,
    x: Arg,
    up: usize,
    down: usize,
    axis: isize,
    mode: &str,
    cval: (f64, f64),
) -> Object<'py> {
    let extension = extension_of(mode, cval)?;
    array(py, || {
        sciers::signal::upfirdn(&h.0, &x.0, up, down, axis, extension)
    })
}

#[pyfunction]
fn resample<'py>(
    py: Python<'py>,
    x: Arg,
    num: usize,
    axis: isize,
    window: Option<Arg>,
    freq: bool,
) -> Object<'py> {
    let domain = if freq { Domain::Freq } else { Domain::Time };
    array(py, || {
        sciers::signal::resample(&x.0, num, axis, window.as_ref().map(|w| &w.0), domain)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn resample_poly<'py>(
    py: Python<'py>,
    x: Arg,
    up: usize,
    down: usize,
    axis: isize,
    taps: Arg,
    padtype: &str,
    cval: (f64, f64),
) -> Object<'py> {
    let taps = Taps::Coefficients(taps.0);
    let padding = match padtype {
        "mean" => Padding::Mean,
        "median" => Padding::Median,
        "minimum" => Padding::Minimum,
        "maximum" => Padding::Maximum,
        mode => Padding::Extend(extension_of(mode, cval)?),
    };
    array(py, || {
        sciers::signal::resample_poly(&x.0, up, down, axis, &taps, padding)
    })
}

#[pyfunction]
fn low_pass<'py>(py: Python<'py>, window: Arg, cutoff: f64) -> Object<'py> {
    array(py, || sciers::signal::low_pass(&window.0, cutoff))
}

#[pyfunction]
fn detrend<'py>(
    py: Python<'py>,
    x: Arg,
    axis: isize,
    linear: bool,
    breakpoints: Vec<usize>,
) -> Object<'py> {
    let trend = match linear {
        true => Trend::Linear(breakpoints),
        false => Trend::Constant,
    };
    array(py, || sciers::signal::detrend(&x.0, axis, &trend))
}

#[pyfunction]
fn hilbert<'py>(py: Python<'py>, x: Arg, n: Option<usize>, axis: isize) -> Object<'py> {
    array(py, || sciers::signal::hilbert(&x.0, n, axis))
}

#[pyfunction]
fn hilbert2<'py>(py: Python<'py>, x: Arg, n: Option<[usize; 2]>, axes: [isize; 2]) -> Object<'py> {
    array(py, || sciers::signal::hilbert2(&x.0, n, axes))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn envelope<'py>(
    py: Python<'py>,
    z: Arg,
    low: Option<i64>,
    high: Option<i64>,
    n_out: Option<usize>,
    squared: bool,
    residual: Option<&str>,
    axis: isize,
) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyAny>>)> {
    let residual = match residual {
        Some("lowpass") => Some(Residual::Lowpass),
        Some("all") => Some(Residual::All),
        Some(other) => return Err(unknown("residual", other)),
        None => None,
    };
    let options = EnvelopeOptions {
        bp_in: (low, high),
        n_out,
        squared,
        residual,
    };
    let (envelope, rest) = run(py, || sciers::signal::envelope(&z.0, axis, options))?;
    let rest = rest.map(|r| to_python(py, r)).transpose()?;
    Ok((to_python(py, envelope)?, rest))
}

#[pyfunction]
fn order_filter<'py>(py: Python<'py>, a: Arg, domain: Arg, rank: isize) -> Object<'py> {
    array(py, || sciers::signal::order_filter(&a.0, &domain.0, rank))
}

#[pyfunction]
fn medfilt<'py>(py: Python<'py>, volume: Arg, size: Vec<usize>) -> Object<'py> {
    array(py, || sciers::signal::medfilt(&volume.0, &size))
}

#[pyfunction]
fn wiener<'py>(py: Python<'py>, im: Arg, size: Vec<usize>, noise: Option<Arg>) -> Object<'py> {
    array(py, || {
        sciers::signal::wiener(&im.0, &size, noise.as_ref().map(|n| &n.0))
    })
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    macro_rules! add {
        ($($f:ident),*) => { $(m.add_function(wrap_pyfunction!($f, m)?)?;)* };
    }
    add!(
        window,
        dpss,
        convolve,
        correlate,
        choose_conv_method,
        fftconvolve,
        convolve2d,
        deconvolve,
        upfirdn,
        resample,
        resample_poly,
        low_pass,
        detrend,
        hilbert,
        hilbert2,
        envelope,
        order_filter,
        medfilt,
        wiener
    );
    Ok(())
}
