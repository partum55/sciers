//! `sciers._sciers._ndimage`: what `sciers/ndimage.py` calls. Modes come as SciPy's names, and
//! `output` as the name of the dtype of the result.

use numers::{Array, DType};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use sciers::ndimage::{self, Boundary, Mode};

use crate::bridge::{Arg, to_python};
use crate::caller::Caller;
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;

/// Runs `f` without the GIL and gives its array.
fn array(py: Python<'_>, f: impl FnOnce() -> numers::Result<Array> + Send) -> Object<'_> {
    to_python(py, py.detach(f).map_err(|e| to_py(py, e))?)
}

fn mode(name: &str) -> PyResult<Mode> {
    Mode::from_name(name).ok_or_else(|| PyRuntimeError::new_err("boundary mode not supported"))
}

fn boundary(name: &str, cval: f64) -> PyResult<Boundary> {
    Ok(Boundary {
        mode: mode(name)?,
        cval,
    })
}

fn dtype(py: Python<'_>, name: &str) -> PyResult<Option<DType>> {
    DType::parse(name).map(Some).map_err(|e| to_py(py, e))
}

/// The positional and keyword arguments that follow those of a filter.
fn extra<'py>(
    args: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyAny>,
) -> PyResult<(Vec<Bound<'py, PyAny>>, Bound<'py, PyDict>)> {
    let args = args
        .cast::<PyTuple>()
        .map_err(|_| PyRuntimeError::new_err("extra_arguments must be a tuple"))?;
    let kwargs = kwargs
        .cast::<PyDict>()
        .map_err(|_| PyRuntimeError::new_err("extra_keywords must be a dictionary"))?;
    Ok((args.iter().collect(), kwargs.clone()))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn correlate1d<'py>(
    py: Python<'py>,
    x: Arg,
    weights: Vec<f64>,
    axis: usize,
    mode: &str,
    cval: f64,
    origin: isize,
    output: &str,
) -> Object<'py> {
    let (b, o) = (boundary(mode, cval)?, dtype(py, output)?);
    array(py, move || {
        ndimage::correlate1d(&x.0, &weights, axis, b, origin, o)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn uniform_filter1d<'py>(
    py: Python<'py>,
    x: Arg,
    size: usize,
    axis: usize,
    mode: &str,
    cval: f64,
    origin: isize,
    output: &str,
) -> Object<'py> {
    let (b, o) = (boundary(mode, cval)?, dtype(py, output)?);
    array(py, move || {
        ndimage::uniform_filter1d(&x.0, size, axis, b, origin, o)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn extremum_filter1d<'py>(
    py: Python<'py>,
    x: Arg,
    size: usize,
    axis: usize,
    mode: &str,
    cval: f64,
    origin: isize,
    output: &str,
    minimum: bool,
) -> Object<'py> {
    let (b, o) = (boundary(mode, cval)?, dtype(py, output)?);
    let f = if minimum {
        ndimage::minimum_filter1d
    } else {
        ndimage::maximum_filter1d
    };
    array(py, move || f(&x.0, size, axis, b, origin, o))
}

#[pyfunction]
fn correlate<'py>(
    py: Python<'py>,
    x: Arg,
    weights: Arg,
    origins: Vec<isize>,
    mode: &str,
    cval: f64,
    output: &str,
) -> Object<'py> {
    let (b, o) = (boundary(mode, cval)?, dtype(py, output)?);
    array(py, move || {
        ndimage::correlate(&x.0, &weights.0, &origins, b, o)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn extremum_filter<'py>(
    py: Python<'py>,
    x: Arg,
    footprint: Arg,
    structure: Option<Arg>,
    origins: Vec<isize>,
    mode: &str,
    cval: f64,
    output: &str,
    minimum: bool,
) -> Object<'py> {
    let (b, o) = (boundary(mode, cval)?, dtype(py, output)?);
    let f = if minimum {
        ndimage::minimum_filter
    } else {
        ndimage::maximum_filter
    };
    let s = structure.map(|s| s.0);
    array(py, move || {
        f(&x.0, &footprint.0, s.as_ref(), &origins, b, o)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rank_filter<'py>(
    py: Python<'py>,
    x: Arg,
    footprint: Arg,
    rank: usize,
    origins: Vec<isize>,
    mode: &str,
    cval: f64,
    output: &str,
) -> Object<'py> {
    let (b, o) = (boundary(mode, cval)?, dtype(py, output)?);
    array(py, move || {
        ndimage::rank_filter(&x.0, &footprint.0, rank, &origins, b, o)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn generic_filter<'py>(
    py: Python<'py>,
    x: Arg,
    function: Bound<'py, PyAny>,
    footprint: Arg,
    origins: Vec<isize>,
    mode: &str,
    cval: f64,
    output: &str,
    args: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyAny>,
) -> Object<'py> {
    let (b, o) = (boundary(mode, cval)?, dtype(py, output)?);
    let (args, kwargs) = extra(args, kwargs)?;
    let caller = Caller::new(py);
    let out = ndimage::generic_filter(&x.0, &footprint.0, &origins, b, o, |window| {
        let window = Array::from_vec(window.to_vec(), &[window.len()])?;
        caller.keep((|| {
            let mut all = vec![to_python(py, window)?];
            all.extend(args.iter().cloned());
            function
                .call(PyTuple::new(py, all)?, Some(&kwargs))?
                .extract::<f64>()
        })())
    });
    to_python(py, caller.finish(out)?)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn generic_filter1d<'py>(
    py: Python<'py>,
    x: Arg,
    function: Bound<'py, PyAny>,
    size: usize,
    axis: usize,
    mode: &str,
    cval: f64,
    origin: isize,
    output: &str,
    args: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyAny>,
) -> Object<'py> {
    let (b, o) = (boundary(mode, cval)?, dtype(py, output)?);
    let (args, kwargs) = extra(args, kwargs)?;
    let caller = Caller::new(py);
    let out = ndimage::generic_filter1d(&x.0, size, axis, b, origin, o, |line, out| {
        let line = Array::from_vec(line.to_vec(), &[line.len()])?;
        let zeros = Array::from_vec(vec![0.0; out.len()], &[out.len()])?;
        let written = caller.keep((|| {
            let written = to_python(py, zeros)?;
            let mut all = vec![to_python(py, line)?, written.clone()];
            all.extend(args.iter().cloned());
            function.call(PyTuple::new(py, all)?, Some(&kwargs))?;
            Ok(written.extract::<Arg>()?.0)
        })())?;
        out.copy_from_slice(&written.to_vec::<f64>().expect("float64"));
        Ok(())
    });
    to_python(py, caller.finish(out)?)
}

#[pyfunction]
fn gaussian_kernel1d(py: Python<'_>, sigma: f64, order: usize, radius: usize) -> Object<'_> {
    array(py, move || {
        let w = ndimage::gaussian_kernel1d(sigma, order, radius);
        let n = w.len();
        Array::from_vec(w, &[n])
    })
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_ndimage")?;
    m.add_function(wrap_pyfunction!(correlate1d, &m)?)?;
    m.add_function(wrap_pyfunction!(uniform_filter1d, &m)?)?;
    m.add_function(wrap_pyfunction!(extremum_filter1d, &m)?)?;
    m.add_function(wrap_pyfunction!(correlate, &m)?)?;
    m.add_function(wrap_pyfunction!(extremum_filter, &m)?)?;
    m.add_function(wrap_pyfunction!(rank_filter, &m)?)?;
    m.add_function(wrap_pyfunction!(generic_filter, &m)?)?;
    m.add_function(wrap_pyfunction!(generic_filter1d, &m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_kernel1d, &m)?)?;
    Ok(m)
}
