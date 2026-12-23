//! `sciers._sciers._ndimage`: what `sciers/ndimage.py` calls. Modes come as SciPy's names, and
//! `output` as the name of the dtype of the result.

use numers::{Array, DType};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use sciers::ndimage::{self, Boundary, Interpolation, Kernel, Metric, Mode, Morphology};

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

fn exact(py: Python<'_>, name: &str) -> PyResult<DType> {
    DType::parse(name).map_err(|e| to_py(py, e))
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

type Pair<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

/// Runs `f` without the GIL.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> numers::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

fn pair<'py>(py: Python<'py>, (a, b): (Array, Array)) -> Pair<'py> {
    Ok((to_python(py, a)?, to_python(py, b)?))
}

/// A list of positions in an array; -1 for none.
fn positions<'py>(py: Python<'py>, x: impl Iterator<Item = Option<usize>>) -> Object<'py> {
    let x: Vec<i64> = x.map(|x| x.map_or(-1, |x| x as i64)).collect();
    let n = x.len();
    to_python(py, Array::from_vec(x, &[n]).map_err(|e| to_py(py, e))?)
}

#[pyfunction]
fn generate_binary_structure(py: Python<'_>, rank: usize, connectivity: usize) -> Object<'_> {
    array(py, move || {
        ndimage::generate_binary_structure(rank, connectivity)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn binary_morphology<'py>(
    py: Python<'py>,
    x: Arg,
    structure: Arg,
    mask: Option<Arg>,
    iterations: isize,
    border_value: bool,
    origins: Vec<isize>,
    dilate: bool,
    output: &str,
) -> Object<'py> {
    let o = DType::parse(output).map_err(|e| to_py(py, e))?;
    let mask = mask.map(|m| m.0);
    array(py, move || {
        let how = Morphology {
            structure: &structure.0,
            mask: mask.as_ref(),
            iterations,
            border_value,
            origins: &origins,
        };
        match dilate {
            true => ndimage::binary_dilation(&x.0, how, o),
            false => ndimage::binary_erosion(&x.0, how, o),
        }
    })
}

#[pyfunction]
fn distance_transform_bf<'py>(
    py: Python<'py>,
    x: Arg,
    metric: &str,
    sampling: Option<Vec<f64>>,
) -> Pair<'py> {
    let metric = match metric {
        "euclidean" => Metric::Euclidean,
        "taxicab" | "cityblock" | "manhattan" => Metric::Taxicab,
        "chessboard" => Metric::Chessboard,
        _ => return Err(PyRuntimeError::new_err("distance metric not supported")),
    };
    let out = run(py, move || {
        ndimage::distance_transform_bf(&x.0, metric, sampling.as_deref())
    })?;
    pair(py, out)
}

#[pyfunction]
fn distance_transform_cdt<'py>(py: Python<'py>, x: Arg, structure: Arg) -> Pair<'py> {
    let out = run(py, move || {
        ndimage::distance_transform_cdt(&x.0, &structure.0)
    })?;
    pair(py, out)
}

#[pyfunction]
fn distance_transform_edt<'py>(py: Python<'py>, x: Arg, sampling: Option<Vec<f64>>) -> Pair<'py> {
    let out = run(py, move || {
        ndimage::distance_transform_edt(&x.0, sampling.as_deref())
    })?;
    pair(py, out)
}

#[pyfunction]
fn label<'py>(py: Python<'py>, x: Arg, structure: Arg) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let (labels, n) = run(py, move || ndimage::label(&x.0, &structure.0))?;
    Ok((to_python(py, labels)?, n))
}

type Ranges = Vec<Option<Vec<(usize, usize)>>>;

#[pyfunction]
fn find_objects(py: Python<'_>, x: Arg, max_label: usize) -> PyResult<Ranges> {
    run(py, move || ndimage::find_objects(&x.0, max_label))
}

type Values<'py> = PyResult<(Bound<'py, PyAny>, Vec<Vec<Bound<'py, PyAny>>>)>;

#[pyfunction]
fn value_indices<'py>(py: Python<'py>, x: Arg, ignore: Option<i128>) -> Values<'py> {
    let (values, indices) = run(py, move || ndimage::value_indices(&x.0, ignore))?;
    let indices = indices
        .into_iter()
        .map(|axes| axes.into_iter().map(|a| to_python(py, a)).collect())
        .collect::<PyResult<_>>()?;
    Ok((to_python(py, values)?, indices))
}

#[pyfunction]
fn label_positions<'py>(
    py: Python<'py>,
    labels: Arg,
    index: Arg,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let groups = run(py, move || ndimage::label_positions(&labels.0, &index.0))?;
    groups
        .into_iter()
        .map(|g| positions(py, g.into_iter().map(Some)))
        .collect()
}

/// The number, sum and sum of squared deviations of the elements of each label of `index`.
#[pyfunction]
fn grouped_sums<'py>(
    py: Python<'py>,
    x: Arg,
    labels: Arg,
    index: Arg,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (count, sum, squares) = run(py, move || {
        let groups = ndimage::label_positions(&labels.0, &index.0)?;
        ndimage::grouped_sums(&x.0, &groups)
    })?;
    let numbers = |v: Vec<f64>| {
        let n = v.len();
        to_python(py, Array::from_vec(v, &[n]).map_err(|e| to_py(py, e))?)
    };
    Ok((
        positions(py, count.into_iter().map(Some))?,
        numbers(sum)?,
        numbers(squares)?,
    ))
}

/// The positions of the minimum, the maximum and the two medians of each label of `index`, and
/// that of the smallest element of the smallest label.
#[pyfunction]
fn grouped_order<'py>(
    py: Python<'py>,
    x: Arg,
    labels: Arg,
    index: Arg,
) -> PyResult<(Vec<Bound<'py, PyAny>>, Option<usize>)> {
    let (order, first) = run(py, move || {
        let groups = ndimage::label_positions(&labels.0, &index.0)?;
        Ok((
            ndimage::grouped_order(&x.0, &groups)?,
            ndimage::first_of_labels(&x.0, &labels.0)?,
        ))
    })?;
    let all = vec![
        positions(py, order.iter().map(|o| o.map(|o| o.min)))?,
        positions(py, order.iter().map(|o| o.map(|o| o.max)))?,
        positions(py, order.iter().map(|o| o.map(|o| o.median.0)))?,
        positions(py, order.iter().map(|o| o.map(|o| o.median.1)))?,
    ];
    Ok((all, first))
}

#[pyfunction]
fn watershed_ift<'py>(
    py: Python<'py>,
    x: Arg,
    markers: Arg,
    structure: Arg,
    output: &str,
) -> Object<'py> {
    let o = DType::parse(output).map_err(|e| to_py(py, e))?;
    array(py, move || {
        ndimage::watershed_ift(&x.0, &markers.0, &structure.0, o)
    })
}

fn interpolation(order: usize, how: &str, cval: f64, prefilter: bool) -> PyResult<Interpolation> {
    Ok(Interpolation {
        order,
        mode: mode(how)?,
        cval,
        prefilter,
    })
}

#[pyfunction]
fn spline_filter1d<'py>(
    py: Python<'py>,
    x: Arg,
    order: usize,
    axis: usize,
    how: &str,
    output: &str,
) -> Object<'py> {
    let (m, o) = (mode(how)?, exact(py, output)?);
    array(py, move || {
        ndimage::spline_filter1d(&x.0, order, axis, m, o)
    })
}

#[pyfunction]
fn spline_filter<'py>(
    py: Python<'py>,
    x: Arg,
    order: usize,
    how: &str,
    output: &str,
) -> Object<'py> {
    let (m, o) = (mode(how)?, exact(py, output)?);
    array(py, move || ndimage::spline_filter(&x.0, order, m, o))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn map_coordinates<'py>(
    py: Python<'py>,
    x: Arg,
    coordinates: Arg,
    order: usize,
    how: &str,
    cval: f64,
    prefilter: bool,
    output: &str,
) -> Object<'py> {
    let how = interpolation(order, how, cval, prefilter)?;
    let o = exact(py, output)?;
    array(py, move || {
        ndimage::map_coordinates(&x.0, &coordinates.0, how, o)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn affine_transform<'py>(
    py: Python<'py>,
    x: Arg,
    matrix: Vec<f64>,
    offset: Vec<f64>,
    shape: Vec<usize>,
    order: usize,
    how: &str,
    cval: f64,
    prefilter: bool,
    output: &str,
) -> Object<'py> {
    let how = interpolation(order, how, cval, prefilter)?;
    let o = exact(py, output)?;
    array(py, move || {
        ndimage::affine_transform(&x.0, &matrix, &offset, &shape, how, o)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn zoom_shift<'py>(
    py: Python<'py>,
    x: Arg,
    zoom: Vec<f64>,
    shift: Vec<f64>,
    grid_mode: bool,
    shape: Vec<usize>,
    order: usize,
    how: &str,
    cval: f64,
    prefilter: bool,
    output: &str,
) -> Object<'py> {
    let how = interpolation(order, how, cval, prefilter)?;
    let o = exact(py, output)?;
    array(py, move || {
        ndimage::zoom_shift(&x.0, &zoom, &shift, grid_mode, &shape, how, o)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn geometric_transform<'py>(
    py: Python<'py>,
    x: Arg,
    mapping: &Bound<'py, PyAny>,
    shape: Vec<usize>,
    order: usize,
    how: &str,
    cval: f64,
    prefilter: bool,
    output: &str,
    args: &Bound<'py, PyTuple>,
    kwargs: &Bound<'py, PyDict>,
) -> Object<'py> {
    let how = interpolation(order, how, cval, prefilter)?;
    let o = exact(py, output)?;
    let caller = Caller::new(py);
    let out = ndimage::geometric_transform(&x.0, &shape, how, o, |index, at| {
        caller.keep((|| {
            let mut all = vec![PyTuple::new(py, index)?.into_any()];
            all.extend(args.iter());
            let result = mapping.call(PyTuple::new(py, all)?, Some(kwargs))?;
            for (d, x) in at.iter_mut().enumerate() {
                *x = result.get_item(d)?.extract()?;
            }
            Ok(())
        })())
    });
    to_python(py, caller.finish(out)?)
}

#[pyfunction]
fn fourier_filter<'py>(
    py: Python<'py>,
    x: Arg,
    kernel: &str,
    sizes: Vec<f64>,
    real: Option<usize>,
    axis: usize,
    output: &str,
) -> Object<'py> {
    let kernel = match kernel {
        "gaussian" => Kernel::Gaussian,
        "uniform" => Kernel::Uniform,
        _ => Kernel::Ellipsoid,
    };
    let o = exact(py, output)?;
    array(py, move || {
        ndimage::fourier_filter(&x.0, kernel, &sizes, real, axis, o)
    })
}

#[pyfunction]
fn fourier_shift<'py>(
    py: Python<'py>,
    x: Arg,
    shifts: Vec<f64>,
    real: Option<usize>,
    axis: usize,
    output: &str,
) -> Object<'py> {
    let o = exact(py, output)?;
    array(py, move || {
        ndimage::fourier_shift(&x.0, &shifts, real, axis, o)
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
    m.add_function(wrap_pyfunction!(generate_binary_structure, &m)?)?;
    m.add_function(wrap_pyfunction!(binary_morphology, &m)?)?;
    m.add_function(wrap_pyfunction!(distance_transform_bf, &m)?)?;
    m.add_function(wrap_pyfunction!(distance_transform_cdt, &m)?)?;
    m.add_function(wrap_pyfunction!(distance_transform_edt, &m)?)?;
    m.add_function(wrap_pyfunction!(label, &m)?)?;
    m.add_function(wrap_pyfunction!(find_objects, &m)?)?;
    m.add_function(wrap_pyfunction!(value_indices, &m)?)?;
    m.add_function(wrap_pyfunction!(label_positions, &m)?)?;
    m.add_function(wrap_pyfunction!(grouped_sums, &m)?)?;
    m.add_function(wrap_pyfunction!(grouped_order, &m)?)?;
    m.add_function(wrap_pyfunction!(watershed_ift, &m)?)?;
    m.add_function(wrap_pyfunction!(spline_filter1d, &m)?)?;
    m.add_function(wrap_pyfunction!(spline_filter, &m)?)?;
    m.add_function(wrap_pyfunction!(map_coordinates, &m)?)?;
    m.add_function(wrap_pyfunction!(affine_transform, &m)?)?;
    m.add_function(wrap_pyfunction!(zoom_shift, &m)?)?;
    m.add_function(wrap_pyfunction!(geometric_transform, &m)?)?;
    m.add_function(wrap_pyfunction!(fourier_filter, &m)?)?;
    m.add_function(wrap_pyfunction!(fourier_shift, &m)?)?;
    Ok(m)
}
