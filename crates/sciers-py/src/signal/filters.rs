//! What `sciers/signal/_filters*.py` calls.

use numers::{Array, Complex};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::ndimage::{Boundary, Mode};
use sciers::signal::{
    self as s, Band, BesselNorm, Decimator, Discretization, Family, OrderKind, Pad, Pairing,
    PhaseMethod, PlaceMethod, RemezType, RootType, StateSpace, Tf, Zpk,
};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;
type Pair<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;
type Triple<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)>;
/// Zeros, poles and the real and imaginary parts of the gain.
type ZpkOut<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, (f64, f64))>;

/// Runs `f` without the GIL.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> numers::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

fn array(py: Python<'_>, f: impl FnOnce() -> numers::Result<Array> + Send) -> Object<'_> {
    to_python(py, run(py, f)?)
}

fn pair(py: Python<'_>, f: impl FnOnce() -> numers::Result<(Array, Array)> + Send) -> Pair<'_> {
    let (a, b) = run(py, f)?;
    Ok((to_python(py, a)?, to_python(py, b)?))
}

fn triple(py: Python<'_>, a: Array, b: Array, c: Array) -> Triple<'_> {
    Ok((to_python(py, a)?, to_python(py, b)?, to_python(py, c)?))
}

fn tf(py: Python<'_>, f: impl FnOnce() -> numers::Result<Tf> + Send) -> Pair<'_> {
    pair(py, || f().map(|t| (t.b, t.a)))
}

fn zpk(py: Python<'_>, f: impl FnOnce() -> numers::Result<Zpk> + Send) -> ZpkOut<'_> {
    let f = run(py, f)?;
    Ok((to_python(py, f.z)?, to_python(py, f.p)?, (f.k.re, f.k.im)))
}

fn filter(z: Arg, p: Arg, k: (f64, f64)) -> Zpk {
    Zpk {
        z: z.0,
        p: p.0,
        k: Complex { re: k.0, im: k.1 },
    }
}

fn unknown(what: &str, name: &str) -> PyErr {
    PyValueError::new_err(format!("unknown {what}: {name}"))
}

fn pad_of(name: Option<&str>) -> PyResult<Option<Pad>> {
    Ok(match name {
        None => None,
        Some("odd") => Some(Pad::Odd),
        Some("even") => Some(Pad::Even),
        Some("constant") => Some(Pad::Constant),
        Some(other) => return Err(unknown("padtype", other)),
    })
}

fn norm_of(name: &str) -> PyResult<BesselNorm> {
    match name {
        "phase" => Ok(BesselNorm::Phase),
        "delay" => Ok(BesselNorm::Delay),
        "mag" => Ok(BesselNorm::Mag),
        _ => Err(PyValueError::new_err("normalization not understood")),
    }
}

fn kind_of(name: &str) -> PyResult<OrderKind> {
    match name {
        "butter" => Ok(OrderKind::Butterworth),
        "cheby" | "cheby1" => Ok(OrderKind::Chebyshev1),
        "cheby2" => Ok(OrderKind::Chebyshev2),
        "ellip" => Ok(OrderKind::Elliptic),
        _ => Err(PyValueError::new_err(format!("Incorrect type: {name}"))),
    }
}

fn rtype_of(name: &str) -> PyResult<RootType> {
    match name {
        "max" | "maximum" => Ok(RootType::Max),
        "min" | "minimum" => Ok(RootType::Min),
        "avg" | "mean" => Ok(RootType::Avg),
        _ => Err(PyValueError::new_err(
            "`rtype` must be one of {'max', 'maximum', 'min', 'minimum', 'avg', 'mean'}",
        )),
    }
}

// Running filters.

#[pyfunction]
fn lfilter<'py>(
    py: Python<'py>,
    b: Arg,
    a: Arg,
    x: Arg,
    axis: isize,
    zi: Option<Arg>,
) -> Pair<'py> {
    pair(py, || {
        s::lfilter(&b.0, &a.0, &x.0, axis, zi.as_ref().map(|z| &z.0))
    })
}

#[pyfunction]
fn lfiltic<'py>(py: Python<'py>, b: Arg, a: Arg, y: Arg, x: Option<Arg>) -> Object<'py> {
    array(py, || {
        s::lfiltic(&b.0, &a.0, &y.0, x.as_ref().map(|x| &x.0))
    })
}

#[pyfunction]
fn lfilter_zi<'py>(py: Python<'py>, b: Arg, a: Arg) -> Object<'py> {
    array(py, || s::lfilter_zi(&b.0, &a.0))
}

#[pyfunction]
fn sosfilt_zi<'py>(py: Python<'py>, sos: Arg) -> Object<'py> {
    array(py, || s::sosfilt_zi(&sos.0))
}

#[pyfunction]
fn sosfilt<'py>(py: Python<'py>, sos: Arg, x: Arg, axis: isize, zi: Option<Arg>) -> Pair<'py> {
    pair(py, || {
        s::sosfilt(&sos.0, &x.0, axis, zi.as_ref().map(|z| &z.0))
    })
}

#[pyfunction]
fn filtfilt<'py>(
    py: Python<'py>,
    b: Arg,
    a: Arg,
    x: Arg,
    axis: isize,
    padtype: Option<&str>,
    padlen: Option<usize>,
) -> Object<'py> {
    let pad = pad_of(padtype)?;
    array(py, || s::filtfilt(&b.0, &a.0, &x.0, axis, pad, padlen))
}

#[pyfunction]
fn filtfilt_gust<'py>(
    py: Python<'py>,
    b: Arg,
    a: Arg,
    x: Arg,
    axis: isize,
    irlen: Option<usize>,
) -> Triple<'py> {
    let out = run(py, || s::filtfilt_gust(&b.0, &a.0, &x.0, axis, irlen))?;
    triple(py, out.y, out.x0, out.x1)
}

#[pyfunction]
fn sosfiltfilt<'py>(
    py: Python<'py>,
    sos: Arg,
    x: Arg,
    axis: isize,
    padtype: Option<&str>,
    padlen: Option<usize>,
) -> Object<'py> {
    let pad = pad_of(padtype)?;
    array(py, || s::sosfiltfilt(&sos.0, &x.0, axis, pad, padlen))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn decimate<'py>(
    py: Python<'py>,
    x: Arg,
    q: usize,
    kind: &str,
    order: Option<usize>,
    b: Option<Arg>,
    a: Option<Arg>,
    axis: isize,
    zero_phase: bool,
) -> Object<'py> {
    let filter = match (kind, &b, &a) {
        ("iir", ..) => Decimator::Iir(order),
        ("fir", ..) => Decimator::Fir(order),
        ("taps", Some(b), _) => Decimator::Taps(&b.0),
        ("sos", Some(b), _) => Decimator::Sos(&b.0),
        ("ba", Some(b), Some(a)) => Decimator::Ba(&b.0, &a.0),
        _ => return Err(PyValueError::new_err("invalid ftype")),
    };
    array(py, || s::decimate(&x.0, q, filter, axis, zero_phase))
}

// Design.

#[pyfunction]
fn buttap<'py>(py: Python<'py>, n: usize) -> ZpkOut<'py> {
    zpk(py, || s::buttap(n))
}

#[pyfunction]
fn cheb1ap<'py>(py: Python<'py>, n: usize, rp: f64) -> ZpkOut<'py> {
    zpk(py, || s::cheb1ap(n, rp))
}

#[pyfunction]
fn cheb2ap<'py>(py: Python<'py>, n: usize, rs: f64) -> ZpkOut<'py> {
    zpk(py, || s::cheb2ap(n, rs))
}

#[pyfunction]
fn ellipap<'py>(py: Python<'py>, n: usize, rp: f64, rs: f64) -> ZpkOut<'py> {
    zpk(py, || s::ellipap(n, rp, rs))
}

#[pyfunction]
fn besselap<'py>(py: Python<'py>, n: usize, norm: &str) -> ZpkOut<'py> {
    let norm = norm_of(norm)?;
    zpk(py, || s::besselap(n, norm))
}

/// One of the transforms of a filter in zero and pole form.
#[pyfunction]
fn transform_zpk<'py>(
    py: Python<'py>,
    name: &str,
    z: Arg,
    p: Arg,
    k: (f64, f64),
    wo: f64,
    bw: f64,
) -> ZpkOut<'py> {
    let f = filter(z, p, k);
    match name {
        "bilinear" => zpk(py, || s::bilinear_zpk(&f, wo)),
        "lp2lp" => zpk(py, || s::lp2lp_zpk(&f, wo)),
        "lp2hp" => zpk(py, || s::lp2hp_zpk(&f, wo)),
        "lp2bp" => zpk(py, || s::lp2bp_zpk(&f, wo, bw)),
        "lp2bs" => zpk(py, || s::lp2bs_zpk(&f, wo, bw)),
        _ => Err(unknown("transform", name)),
    }
}

/// One of the transforms of a filter given by its coefficients.
#[pyfunction]
fn transform_tf<'py>(py: Python<'py>, name: &str, b: Arg, a: Arg, wo: f64, bw: f64) -> Pair<'py> {
    match name {
        "bilinear" => tf(py, || s::bilinear(&b.0, &a.0, wo)),
        "lp2lp" => tf(py, || s::lp2lp(&b.0, &a.0, wo)),
        "lp2hp" => tf(py, || s::lp2hp(&b.0, &a.0, wo)),
        "lp2bp" => tf(py, || s::lp2bp(&b.0, &a.0, wo, bw)),
        "lp2bs" => tf(py, || s::lp2bs(&b.0, &a.0, wo, bw)),
        _ => Err(unknown("transform", name)),
    }
}

#[pyfunction]
fn normalize<'py>(
    py: Python<'py>,
    b: Arg,
    a: Arg,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, usize)> {
    let (t, dropped) = run(py, || s::normalize(&b.0, &a.0))?;
    Ok((to_python(py, t.b)?, to_python(py, t.a)?, dropped))
}

#[pyfunction]
fn tf2zpk<'py>(py: Python<'py>, b: Arg, a: Arg) -> ZpkOut<'py> {
    zpk(py, || s::tf2zpk(&b.0, &a.0))
}

#[pyfunction]
fn zpk2tf<'py>(py: Python<'py>, z: Arg, p: Arg, k: Arg) -> Pair<'py> {
    tf(py, || s::zpk2tf(&z.0, &p.0, &k.0))
}

#[pyfunction]
fn sos2tf<'py>(py: Python<'py>, sos: Arg) -> Pair<'py> {
    tf(py, || s::sos2tf(&sos.0))
}

#[pyfunction]
fn sos2zpk<'py>(py: Python<'py>, sos: Arg) -> ZpkOut<'py> {
    zpk(py, || s::sos2zpk(&sos.0))
}

#[pyfunction]
fn zpk2sos<'py>(
    py: Python<'py>,
    z: Arg,
    p: Arg,
    k: (f64, f64),
    pairing: Option<&str>,
    analog: bool,
) -> Object<'py> {
    let pairing = match pairing {
        None => None,
        Some("nearest") => Some(Pairing::Nearest),
        Some("keep_odd") => Some(Pairing::KeepOdd),
        Some("minimal") => Some(Pairing::Minimal),
        Some(other) => return Err(unknown("pairing", other)),
    };
    let f = filter(z, p, k);
    array(py, || s::zpk2sos(&f, pairing, analog))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn iirfilter<'py>(
    py: Python<'py>,
    n: usize,
    band: &str,
    wn: Vec<f64>,
    family: &str,
    rp: f64,
    rs: f64,
    analog: bool,
) -> ZpkOut<'py> {
    let at = |i: usize| {
        wn.get(i).copied().ok_or_else(|| {
            PyValueError::new_err(
                "Wn must specify start and stop frequencies for bandpass or bandstop filter",
            )
        })
    };
    let band = match band {
        "lowpass" => Band::Lowpass(at(0)?),
        "highpass" => Band::Highpass(at(0)?),
        "bandpass" => Band::Bandpass(at(0)?, at(1)?),
        "bandstop" => Band::Bandstop(at(0)?, at(1)?),
        _ => return Err(unknown("band", band)),
    };
    let family = match family {
        "butter" => Family::Butterworth,
        "cheby1" => Family::Chebyshev1 { rp },
        "cheby2" => Family::Chebyshev2 { rs },
        "ellip" => Family::Elliptic { rp, rs },
        bessel => Family::Bessel(norm_of(bessel)?),
    };
    zpk(py, || s::iirfilter(n, band, family, analog))
}

#[pyfunction]
fn filter_order(
    py: Python<'_>,
    kind: &str,
    wp: Vec<f64>,
    ws: Vec<f64>,
    gpass: f64,
    gstop: f64,
    analog: bool,
) -> PyResult<(usize, Vec<f64>)> {
    let kind = kind_of(kind)?;
    run(py, || s::filter_order(kind, &wp, &ws, gpass, gstop, analog))
}

#[pyfunction]
fn band_stop_obj(
    wp: f64,
    ind: usize,
    passb: [f64; 2],
    stopb: [f64; 2],
    gpass: f64,
    gstop: f64,
    kind: &str,
) -> PyResult<f64> {
    let kind = kind_of(kind)?;
    Ok(s::band_stop_obj(wp, ind, passb, stopb, gpass, gstop, kind))
}

#[pyfunction]
fn iirnotch<'py>(py: Python<'py>, w0: f64, q: f64, peak: bool) -> Pair<'py> {
    tf(py, || s::iirnotch(w0, q, peak))
}

#[pyfunction]
fn iircomb<'py>(
    py: Python<'py>,
    n: usize,
    w0: f64,
    q: f64,
    peak: bool,
    pass_zero: bool,
) -> Pair<'py> {
    tf(py, || s::iircomb(n, w0, q, peak, pass_zero))
}

#[pyfunction]
fn gammatone_fir<'py>(
    py: Python<'py>,
    freq: f64,
    order: usize,
    numtaps: usize,
    fs: f64,
) -> Pair<'py> {
    tf(py, || s::gammatone_fir(freq, order, numtaps, fs))
}

#[pyfunction]
fn gammatone_iir<'py>(py: Python<'py>, freq: f64, fs: f64) -> Pair<'py> {
    tf(py, || s::gammatone_iir(freq, fs))
}

// Responses.

#[pyfunction]
fn freqz<'py>(py: Python<'py>, b: Arg, a: Arg, w: Arg) -> Object<'py> {
    array(py, || s::freqz(&b.0, &a.0, &w.0))
}

#[pyfunction]
fn freqs<'py>(py: Python<'py>, b: Arg, a: Arg, w: Arg) -> Object<'py> {
    array(py, || s::freqs(&b.0, &a.0, &w.0))
}

#[pyfunction]
fn response_zpk<'py>(py: Python<'py>, z: Arg, p: Arg, k: Arg, x: Arg) -> Object<'py> {
    array(py, || s::response_zpk(&z.0, &p.0, &k.0, &x.0))
}

#[pyfunction]
fn group_delay<'py>(
    py: Python<'py>,
    b: Arg,
    a: Arg,
    w: Arg,
) -> PyResult<(Bound<'py, PyAny>, Vec<usize>, Vec<usize>)> {
    let out = run(py, || s::group_delay(&b.0, &a.0, &w.0))?;
    Ok((to_python(py, out.delay)?, out.singular, out.near_singular))
}

#[pyfunction]
fn findfreqs<'py>(py: Python<'py>, num: Arg, den: Arg, n: usize, zp: bool) -> Object<'py> {
    array(py, || match zp {
        true => s::findfreqs_zpk(&num.0, &den.0, n),
        false => s::findfreqs(&num.0, &den.0, n),
    })
}

// Partial fractions.

#[pyfunction]
fn unique_roots<'py>(
    py: Python<'py>,
    p: Arg,
    tol: f64,
    rtype: &str,
) -> PyResult<(Bound<'py, PyAny>, Vec<usize>)> {
    let rtype = rtype_of(rtype)?;
    let (unique, multiplicity) = run(py, || s::unique_roots(&p.0, tol, rtype))?;
    Ok((to_python(py, unique)?, multiplicity))
}

#[pyfunction]
fn residue<'py>(
    py: Python<'py>,
    b: Arg,
    a: Arg,
    tol: f64,
    rtype: &str,
    inverse: bool,
) -> Triple<'py> {
    let rtype = rtype_of(rtype)?;
    let out = run(py, || s::residue(&b.0, &a.0, tol, rtype, inverse))?;
    triple(py, out.r, out.p, out.k)
}

#[pyfunction]
fn invres<'py>(py: Python<'py>, r: Arg, p: Arg, k: Arg, tol: f64, inverse: bool) -> Pair<'py> {
    pair(py, || s::invres(&r.0, &p.0, &k.0, tol, inverse))
}

// FIR design.

#[pyfunction]
fn kaiser_beta(a: f64) -> f64 {
    s::kaiser_beta(a)
}

#[pyfunction]
fn kaiserord(py: Python<'_>, ripple: f64, width: f64) -> PyResult<(usize, f64)> {
    run(py, || s::kaiserord(ripple, width))
}

#[pyfunction]
fn firwin<'py>(
    py: Python<'py>,
    window: Arg,
    cutoff: Vec<f64>,
    pass_zero: bool,
    scale: bool,
) -> Object<'py> {
    array(py, || s::firwin(&window.0, &cutoff, pass_zero, scale))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn firwin2<'py>(
    py: Python<'py>,
    numtaps: usize,
    freq: Arg,
    gain: Arg,
    nfreqs: usize,
    window: Option<Arg>,
    antisymmetric: bool,
    nyquist: f64,
) -> Object<'py> {
    array(py, || {
        let window = window.as_ref().map(|w| &w.0);
        s::firwin2(
            numtaps,
            &freq.0,
            &gain.0,
            nfreqs,
            window,
            antisymmetric,
            nyquist,
        )
    })
}

#[pyfunction]
fn firls<'py>(
    py: Python<'py>,
    numtaps: usize,
    bands: Vec<f64>,
    desired: Vec<f64>,
    weight: Vec<f64>,
) -> Object<'py> {
    array(py, || s::firls(numtaps, &bands, &desired, &weight))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn remez<'py>(
    py: Python<'py>,
    numtaps: usize,
    bands: Arg,
    desired: Arg,
    weight: Arg,
    kind: &str,
    maxiter: usize,
    grid_density: usize,
) -> Object<'py> {
    let kind = match kind {
        "bandpass" => RemezType::Bandpass,
        "differentiator" => RemezType::Differentiator,
        "hilbert" => RemezType::Hilbert,
        _ => return Err(unknown("type", kind)),
    };
    array(py, || {
        s::remez(
            numtaps,
            &bands.0,
            &desired.0,
            &weight.0,
            kind,
            maxiter,
            grid_density,
        )
    })
}

#[pyfunction]
fn minimum_phase<'py>(
    py: Python<'py>,
    h: Arg,
    hilbert: bool,
    n_fft: usize,
    half: bool,
) -> Object<'py> {
    let method = match hilbert {
        true => PhaseMethod::Hilbert,
        false => PhaseMethod::Homomorphic,
    };
    array(py, || s::minimum_phase(&h.0, method, n_fft, half))
}

#[pyfunction]
fn firwin_2d_circular<'py>(py: Python<'py>, taps: Arg, rows: usize, cols: usize) -> Object<'py> {
    array(py, || s::firwin_2d_circular(&taps.0, rows, cols))
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    macro_rules! add {
        ($($f:ident),*) => { $(m.add_function(wrap_pyfunction!($f, m)?)?;)* };
    }
    add!(
        lfilter,
        lfiltic,
        lfilter_zi,
        sosfilt_zi,
        sosfilt,
        filtfilt,
        filtfilt_gust,
        sosfiltfilt,
        decimate,
        buttap,
        cheb1ap,
        cheb2ap,
        ellipap,
        besselap,
        transform_zpk,
        transform_tf,
        normalize,
        tf2zpk,
        zpk2tf,
        sos2tf,
        sos2zpk,
        zpk2sos,
        iirfilter,
        filter_order,
        band_stop_obj,
        iirnotch,
        iircomb,
        gammatone_fir,
        gammatone_iir,
        freqz,
        freqs,
        response_zpk,
        group_delay,
        findfreqs,
        unique_roots,
        residue,
        invres,
        kaiser_beta,
        kaiserord,
        firwin,
        firwin2,
        firls,
        remez,
        minimum_phase,
        firwin_2d_circular,
        abcd_normalize,
        tf2ss,
        ss2tf,
        cont2discrete,
        lsim,
        dlsim,
        place_poles,
        sepfir2d,
        symiirorder1,
        symiirorder2,
        cspline2d,
        qspline2d,
        cspline1d,
        qspline1d,
        spline_eval,
        gauss_spline,
        savgol_coeffs,
        savgol_filter,
        whittaker_henderson
    );
    Ok(())
}

// Linear systems.

type Four<'py> = PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
)>;

fn system(py: Python<'_>, f: impl FnOnce() -> numers::Result<StateSpace> + Send) -> Four<'_> {
    let s = run(py, f)?;
    Ok((
        to_python(py, s.a)?,
        to_python(py, s.b)?,
        to_python(py, s.c)?,
        to_python(py, s.d)?,
    ))
}

fn state_space(a: Arg, b: Arg, c: Arg, d: Arg) -> StateSpace {
    StateSpace {
        a: a.0,
        b: b.0,
        c: c.0,
        d: d.0,
    }
}

#[pyfunction]
fn abcd_normalize(
    py: Python<'_>,
    a: Option<Arg>,
    b: Option<Arg>,
    c: Option<Arg>,
    d: Option<Arg>,
) -> Four<'_> {
    let [a, b, c, d] = [a, b, c, d].map(|m| m.map(|m| m.0));
    system(py, || {
        s::abcd_normalize(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref())
    })
}

#[pyfunction]
fn tf2ss(py: Python<'_>, num: Arg, den: Arg) -> Four<'_> {
    system(py, || s::tf2ss(&num.0, &den.0))
}

#[pyfunction]
fn ss2tf(py: Python<'_>, a: Arg, b: Arg, c: Arg, d: Arg, input: usize) -> Pair<'_> {
    let sys = state_space(a, b, c, d);
    tf(py, || s::ss2tf(&sys, input))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn cont2discrete<'py>(
    py: Python<'py>,
    a: Arg,
    b: Arg,
    c: Arg,
    d: Arg,
    dt: f64,
    method: &str,
    alpha: f64,
) -> Four<'py> {
    let sys = state_space(a, b, c, d);
    let method = match method {
        "zoh" => Discretization::Zoh,
        "foh" => Discretization::Foh,
        "impulse" => Discretization::Impulse,
        "gbt" => Discretization::Gbt(alpha),
        other => return Err(unknown("transformation method", other)),
    };
    system(py, || s::cont2discrete(&sys, dt, method))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn lsim<'py>(
    py: Python<'py>,
    a: Arg,
    b: Arg,
    c: Arg,
    d: Arg,
    u: Option<Arg>,
    t: Arg,
    x0: Option<Arg>,
    interp: bool,
) -> Pair<'py> {
    let sys = state_space(a, b, c, d);
    let (u, x0) = (u.map(|u| u.0), x0.map(|x| x.0));
    pair(py, || {
        s::lsim(&sys, u.as_ref(), &t.0, x0.as_ref(), interp).map(|r| (r.y, r.x))
    })
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn dlsim<'py>(
    py: Python<'py>,
    a: Arg,
    b: Arg,
    c: Arg,
    d: Arg,
    u: Arg,
    x0: Option<Arg>,
    steps: usize,
) -> Pair<'py> {
    let sys = state_space(a, b, c, d);
    let x0 = x0.map(|x| x.0);
    pair(py, || {
        s::dlsim(&sys, &u.0, x0.as_ref(), steps).map(|r| (r.y, r.x))
    })
}

/// The gain, the computed and requested poles, the eigenvectors, the last relative change, the
/// number of iterations and whether they stopped by the tolerance.
type PlacementOut<'py> = PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    f64,
    Option<usize>,
    bool,
)>;

#[pyfunction]
fn place_poles<'py>(
    py: Python<'py>,
    a: Arg,
    b: Arg,
    poles: Arg,
    knv0: bool,
    rtol: f64,
    maxiter: usize,
) -> PlacementOut<'py> {
    let method = if knv0 {
        PlaceMethod::Knv0
    } else {
        PlaceMethod::Yt
    };
    let p = run(py, || {
        s::place_poles(&a.0, &b.0, &poles.0, method, rtol, maxiter)
    })?;
    Ok((
        to_python(py, p.gain)?,
        to_python(py, p.computed_poles)?,
        to_python(py, p.requested_poles)?,
        to_python(py, p.x)?,
        p.rtol,
        p.iterations,
        p.converged,
    ))
}

// Splines and smoothing.

#[pyfunction]
fn sepfir2d(py: Python<'_>, input: Arg, hrow: Arg, hcol: Arg) -> Object<'_> {
    array(py, || s::sepfir2d(&input.0, &hrow.0, &hcol.0))
}

#[pyfunction]
fn symiirorder1(
    py: Python<'_>,
    signal: Arg,
    c0: (f64, f64),
    z1: (f64, f64),
    precision: f64,
) -> Object<'_> {
    array(py, || s::symiirorder1(&signal.0, c0, z1, precision))
}

#[pyfunction]
fn symiirorder2(py: Python<'_>, input: Arg, r: f64, omega: f64, precision: f64) -> Object<'_> {
    array(py, || s::symiirorder2(&input.0, r, omega, precision))
}

#[pyfunction]
fn cspline2d(py: Python<'_>, signal: Arg, lambda: f64, precision: f64) -> Object<'_> {
    array(py, || s::cspline2d(&signal.0, lambda, precision))
}

#[pyfunction]
fn qspline2d(py: Python<'_>, signal: Arg, lambda: f64, precision: f64) -> Object<'_> {
    array(py, || s::qspline2d(&signal.0, lambda, precision))
}

#[pyfunction]
fn cspline1d(py: Python<'_>, signal: Arg, lambda: f64) -> Object<'_> {
    array(py, || s::cspline1d(&signal.0, lambda))
}

#[pyfunction]
fn qspline1d(py: Python<'_>, signal: Arg) -> Object<'_> {
    array(py, || s::qspline1d(&signal.0))
}

#[pyfunction]
fn spline_eval(py: Python<'_>, cj: Arg, newx: Arg, dx: f64, x0: f64, cubic: bool) -> Object<'_> {
    array(py, || s::spline_eval(&cj.0, &newx.0, dx, x0, cubic))
}

#[pyfunction]
fn gauss_spline(py: Python<'_>, x: Arg, n: usize) -> Object<'_> {
    array(py, || s::gauss_spline(&x.0, n))
}

#[pyfunction]
fn savgol_coeffs(
    py: Python<'_>,
    window_length: usize,
    polyorder: usize,
    deriv: usize,
    delta: f64,
    pos: Option<f64>,
    convolution: bool,
) -> Object<'_> {
    array(py, || {
        s::savgol_coeffs(window_length, polyorder, deriv, delta, pos, convolution)
    })
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn savgol_filter<'py>(
    py: Python<'py>,
    x: Arg,
    window_length: usize,
    polyorder: usize,
    deriv: usize,
    delta: f64,
    axis: usize,
    mode: &str,
    cval: f64,
) -> Object<'py> {
    let mode = match mode {
        "interp" => None,
        "mirror" => Some(Mode::Mirror),
        "constant" => Some(Mode::Constant),
        "nearest" => Some(Mode::Nearest),
        "wrap" => Some(Mode::Wrap),
        other => return Err(unknown("mode", other)),
    };
    let boundary = mode.map(|mode| Boundary { mode, cval });
    array(py, || {
        s::savgol_filter(&x.0, window_length, polyorder, deriv, delta, axis, boundary)
    })
}

#[pyfunction]
fn whittaker_henderson<'py>(
    py: Python<'py>,
    signal: Arg,
    lambda: Option<f64>,
    order: usize,
    weights: Option<Arg>,
) -> PyResult<(Bound<'py, PyAny>, f64, bool)> {
    let weights = weights.map(|w| w.0);
    let r = run(py, || {
        s::whittaker_henderson(&signal.0, lambda, order, weights.as_ref())
    })?;
    Ok((to_python(py, r.x)?, r.lambda, r.unstable))
}
