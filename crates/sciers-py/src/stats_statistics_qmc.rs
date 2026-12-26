//! `scipy.stats.qmc`.

use numers::Array;
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use sciers::stats::statistics::{self as stats, Discrepancy};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Out<'py> = PyResult<Bound<'py, PyAny>>;

fn floats(a: &Arg) -> PyResult<Vec<f64>> {
    a.0.to_vec()
        .ok_or_else(|| PyTypeError::new_err("expected float64 data"))
}

fn integers(a: &Arg) -> PyResult<Vec<u64>> {
    a.0.to_vec()
        .ok_or_else(|| PyTypeError::new_err("expected uint64 data"))
}

/// Room for `rows` rows of `columns` numbers.
fn room(rows: usize, columns: usize) -> PyResult<Vec<f64>> {
    let mut out = Vec::new();
    rows.checked_mul(columns)
        .filter(|&len| out.try_reserve_exact(len).is_ok())
        .map(|len| {
            out.resize(len, 0.0);
            out
        })
        .ok_or_else(|| PyMemoryError::new_err("the sample does not fit in memory"))
}

fn shaped<'py>(py: Python<'py>, data: Vec<f64>, shape: &[usize]) -> Out<'py> {
    let out = Array::from_vec(data, shape);
    to_python(py, out.map_err(|e| to_py(py, e))?)
}

#[pyclass(module = "sciers._sciers")]
struct Sobol(stats::Sobol);

#[pymethods]
impl Sobol {
    #[new]
    fn new(py: Python<'_>, d: usize, bits: usize) -> PyResult<Self> {
        py.detach(|| stats::Sobol::new(d, bits))
            .map(Self)
            .ok_or_else(|| PyValueError::new_err("unsupported dimensions or bits"))
    }

    fn scramble(&mut self, py: Python<'_>, shift: Arg, matrices: Arg) -> PyResult<()> {
        let (shift, matrices) = (integers(&shift)?, integers(&matrices)?);
        py.detach(|| self.0.scramble(&shift, &matrices));
        Ok(())
    }

    fn draw<'py>(&mut self, py: Python<'py>, n: usize) -> Out<'py> {
        let d = self.0.dim();
        let mut out = room(n, d)?;
        py.detach(|| self.0.draw(&mut out));
        shaped(py, out, &[n, d])
    }

    fn parts(&self) -> (Vec<u64>, Vec<u64>, u64) {
        let (directions, shift, generated) = self.0.parts();
        (directions.to_vec(), shift.to_vec(), generated)
    }

    #[staticmethod]
    fn restore(
        dim: usize,
        bits: usize,
        directions: Vec<u64>,
        shift: Vec<u64>,
        generated: u64,
    ) -> PyResult<Self> {
        stats::Sobol::restore(dim, bits, directions, shift, generated)
            .map(Self)
            .ok_or_else(|| PyValueError::new_err("not the state of a Sobol' engine"))
    }

    fn skip(&mut self, n: u64) {
        self.0.skip(n);
    }

    fn reset(&mut self) {
        self.0.reset();
    }
}

#[pyfunction]
fn van_der_corput<'py>(
    py: Python<'py>,
    n: usize,
    base: u64,
    start: u64,
    permutations: Option<Arg>,
) -> Out<'py> {
    let permutations = permutations.as_ref().map(integers).transpose()?;
    let mut out = room(n, 1)?;
    py.detach(|| stats::van_der_corput(base, start, permutations.as_deref(), &mut out));
    shaped(py, out, &[n])
}

fn method(name: &str) -> Option<Discrepancy> {
    Some(match name {
        "CD" => Discrepancy::Centered,
        "WD" => Discrepancy::WrapAround,
        "MD" => Discrepancy::Mixture,
        "L2-star" => Discrepancy::L2Star,
        _ => return None,
    })
}

#[pyfunction]
fn discrepancy(
    py: Python<'_>,
    sample: Arg,
    dim: usize,
    name: &str,
    iterative: bool,
) -> PyResult<Option<f64>> {
    let sample = floats(&sample)?;
    Ok(method(name).map(|m| py.detach(|| stats::discrepancy(&sample, dim, m, iterative))))
}

#[pyfunction]
fn update_discrepancy(x_new: Arg, sample: Arg, initial: f64) -> PyResult<f64> {
    Ok(stats::update_discrepancy(
        &floats(&x_new)?,
        &floats(&sample)?,
        initial,
    ))
}

#[pyfunction]
fn swapped_discrepancy(sample: Arg, dim: usize, places: [usize; 3], disc: f64) -> PyResult<f64> {
    Ok(stats::swapped_discrepancy(
        &floats(&sample)?,
        dim,
        places,
        disc,
    ))
}

#[pyfunction]
fn categorize(draws: Arg, p: Vec<f64>) -> PyResult<Vec<f64>> {
    let mut counts = vec![0.0; p.len()];
    stats::categorize(&floats(&draws)?, &p, &mut counts);
    Ok(counts)
}

type Steps<'py> = [Bound<'py, PyAny>; 5];

/// The distinct times, the cdf, the sf, the numbers at risk and of events.
#[pyfunction]
fn survival<'py>(py: Python<'py>, events: Arg, censored: Arg) -> PyResult<Steps<'py>> {
    let (events, censored) = (floats(&events)?, floats(&censored)?);
    let s = py.detach(|| stats::survival(&events, &censored));
    let n = s.times.len();
    let counts = |v: Vec<u64>| {
        let out = Array::from_vec(v.into_iter().map(|c| c as i64).collect(), &[n]);
        to_python(py, out.map_err(|e| to_py(py, e))?)
    };
    Ok([
        shaped(py, s.times, &[n])?,
        shaped(py, s.cdf, &[n])?,
        shaped(py, s.sf, &[n])?,
        counts(s.at_risk)?,
        counts(s.events)?,
    ])
}

#[pyfunction]
fn logrank(
    py: Python<'_>,
    x_events: Vec<f64>,
    x_censored: Vec<f64>,
    y_events: Vec<f64>,
    y_censored: Vec<f64>,
) -> f64 {
    py.detach(|| stats::logrank((&x_events, &x_censored), (&y_events, &y_censored)))
}

/// The statistic, the map of local correlations, its two sizes and the scale of the statistic.
#[pyfunction]
fn graph_correlation<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
    n: usize,
) -> (f64, Vec<f64>, usize, usize, Option<(usize, usize)>) {
    let r = py.detach(|| stats::graph_correlation(&x, &y, n));
    (r.statistic, r.map, r.rows, r.columns, r.scale)
}

#[pyfunction]
fn graph_correlation_null(
    py: Python<'_>,
    x: Vec<f64>,
    y: Vec<f64>,
    n: usize,
    orders: Vec<usize>,
) -> Vec<f64> {
    py.detach(|| stats::graph_correlation_null(&x, &y, n, &orders))
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Sobol>()?;
    m.add_function(wrap_pyfunction!(van_der_corput, m)?)?;
    m.add_function(wrap_pyfunction!(survival, m)?)?;
    m.add_function(wrap_pyfunction!(logrank, m)?)?;
    m.add_function(wrap_pyfunction!(graph_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(graph_correlation_null, m)?)?;
    m.add_function(wrap_pyfunction!(discrepancy, m)?)?;
    m.add_function(wrap_pyfunction!(update_discrepancy, m)?)?;
    m.add_function(wrap_pyfunction!(swapped_discrepancy, m)?)?;
    m.add_function(wrap_pyfunction!(categorize, m)?)
}
