//! The distributions of `scipy.stats`.

use numers::{Array, Error};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use sciers::special::{Function, MAX_ARGS};
use sciers::stats::distributions::multivariate::{
    normal_probability, patefield, t_probability, unit_diagonal,
};
use sciers::stats::distributions::{self, Kind, function, poisson_binomial};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;
use crate::special::{double, is_array, number};

type Out<'py> = PyResult<Bound<'py, PyAny>>;

/// The method of a distribution, of every element of arrays that are broadcast together: an
/// array, or a tuple of them if it has several results.
#[pyfunction]
fn call<'py>(py: Python<'py>, distribution: &str, method: &str, args: Vec<Arg>) -> Out<'py> {
    let args: Vec<&Array> = args.iter().map(|a| &a.0).collect();
    let r = py.detach(|| match function(distribution, method) {
        Some(f) => f.call_all(&args),
        None => Err(Error::Value(format!(
            "there is no function {distribution}.{method}"
        ))),
    });
    let mut out = r.map_err(|e| to_py(py, e))?;
    if out.len() == 1 {
        return to_python(py, out.remove(0));
    }
    let out = out.into_iter().map(|a| to_python(py, a));
    Ok(PyTuple::new(py, out.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

/// A method of a distribution for one set of parameters.
#[pyclass(frozen)]
struct Located {
    f: Function,
    kind: Kind,
    log: bool,
    discrete: bool,
}

#[pymethods]
impl Located {
    /// `None` if there is no such method.
    #[staticmethod]
    fn find(distribution: &str, method: &str, discrete: bool) -> Option<Self> {
        let (kind, log) = Kind::of(method)?;
        let f = function(distribution, method)?;
        Some(Located {
            f,
            kind,
            log,
            discrete,
        })
    }

    /// The values at `x`, a plain array or a number, for allowed parameters that are numbers.
    /// `None` for all else, and where a finite argument leaves the range of floats on the way.
    fn call<'py>(
        &self,
        x: &Bound<'py, PyAny>,
        shapes: &Bound<'py, PyTuple>,
        loc: &Bound<'py, PyAny>,
        scale: &Bound<'py, PyAny>,
        support: (f64, f64),
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = x.py();
        if shapes.len() + 1 != self.f.arity() {
            return Ok(None);
        }
        let mut values = [0.0; MAX_ARGS];
        for (to, a) in values.iter_mut().zip(shapes.iter_borrowed()) {
            let Some((a, _)) = number(&a)? else {
                return Ok(None);
            };
            *to = a;
        }
        let (Some((loc, _)), Some((scale, _))) = (number(loc)?, number(scale)?) else {
            return Ok(None);
        };
        if scale <= 0.0 || scale.is_nan() || loc.is_nan() {
            return Ok(None);
        }
        let f = distributions::Located {
            kind: self.kind,
            log: self.log,
            f: self.f,
            discrete: self.discrete,
            shapes: &values[..shapes.len()],
            loc,
            scale,
            support,
        };
        if let Some((x, _)) = number(x)? {
            let (y, fits) = f.value(x);
            return fits.then(|| double(py, y)).transpose();
        }
        if !is_array(x)? {
            return Ok(None);
        }
        let x = x.extract::<Arg>()?.0;
        if x.ndim() == 0 {
            return Ok(None);
        }
        let y = match x.len() < 100 {
            true => f.at(&x),
            false => py.detach(|| f.at(&x)),
        };
        y.map_err(|e| to_py(py, e))?
            .map(|y| to_python(py, y))
            .transpose()
    }
}

/// The probability of `k[i]`, or of at most `k[i]`, successes of tries with the probabilities in
/// the row `i` of `p`.
#[pyfunction]
fn poisson_binom<'py>(py: Python<'py>, k: Arg, p: Arg, cumulative: bool) -> Out<'py> {
    let r = py.detach(|| {
        let bad = || Error::Value("p must have one row of probabilities for each k".into());
        let (k, p) = (
            k.0.to_vec::<f64>().ok_or_else(bad)?,
            (p.0.shape().to_vec(), p.0.to_vec::<f64>().ok_or_else(bad)?),
        );
        let &[rows, tries] = p.0.as_slice() else {
            return Err(bad());
        };
        if rows != k.len() {
            return Err(bad());
        }
        let mut last: (&[f64], Vec<f64>) = (&[], vec![1.0]);
        let values: Vec<f64> = (0..rows)
            .map(|i| {
                let row = &p.1[i * tries..(i + 1) * tries];
                if last.0 != row {
                    last = (row, poisson_binomial(row));
                }
                let k = k[i];
                if !(k >= 0.0 && k <= tries as f64) {
                    return 0.0;
                }
                match cumulative {
                    true => last.1[..=k as usize].iter().sum::<f64>().min(1.0),
                    false => last.1[k as usize],
                }
            })
            .collect();
        let len = values.len();
        Array::from_vec(values, &[len])
    });
    to_python(py, r.map_err(|e| to_py(py, e))?)
}

/// The numbers of a Python function of the number wanted, which fills `out`.
fn fill(draw: &Py<PyAny>, out: &mut [f64], raised: &mut Option<PyErr>) -> bool {
    Python::attach(|py| {
        let mut copy = || -> PyResult<()> {
            py.check_signals()?;
            let given = draw.call1(py, (out.len(),))?.extract::<Arg>(py)?;
            match given.0.to_vec::<f64>() {
                Some(v) if v.len() == out.len() => out.copy_from_slice(&v),
                _ => return Err(to_py(py, Error::Value("wrong uniform numbers".into()))),
            }
            Ok(())
        };
        copy().map_err(|e| *raised = Some(e)).is_ok()
    })
}

/// A matrix or the rows of limits as their numbers, row by row.
fn numbers(a: &Arg) -> Result<Vec<f64>, Error> {
    a.0.to_vec::<f64>()
        .ok_or_else(|| Error::Type("float64 numbers are needed".into()))
}

/// The probability that a normal vector of covariance `cov`, or with `df` a Student's t vector
/// of shape `cov`, is between each row of `low` and of `high`. `draw(k)` gives `k` uniform
/// numbers.
#[pyfunction]
#[pyo3(signature = (cov, low, high, df, tolerance, points, draw))]
#[allow(clippy::too_many_arguments)]
fn probabilities<'py>(
    py: Python<'py>,
    cov: Arg,
    low: Arg,
    high: Arg,
    df: Option<f64>,
    tolerance: f64,
    points: usize,
    draw: Py<PyAny>,
) -> Out<'py> {
    let mut raised = None;
    let shape = cov.0.shape().to_vec();
    let r = py.detach(|| {
        let (cov, low, high) = (numbers(&cov)?, numbers(&low)?, numbers(&high)?);
        let &[n, m] = shape.as_slice() else {
            return Err(Error::ShapeMismatch);
        };
        if n != m || n == 0 || low.len() != high.len() || !low.len().is_multiple_of(n) {
            return Err(Error::ShapeMismatch);
        }
        let mut uniforms = |out: &mut [f64]| fill(&draw, out, &mut raised);
        let values = low
            .chunks_exact(n)
            .zip(high.chunks_exact(n))
            .map(|(low, high)| {
                let r = match df {
                    None => normal_probability(&cov, low, high, tolerance, points, &mut uniforms),
                    Some(df) => t_probability(df, &cov, low, high, points, &mut uniforms),
                };
                Ok(r?.0)
            })
            .collect::<Result<Vec<f64>, Error>>()?;
        let len = values.len();
        Array::from_vec(values, &[len])
    });
    match raised {
        Some(e) => Err(e),
        None => to_python(py, r.map_err(|e| to_py(py, e))?),
    }
}

/// `count` random tables with the sums `rows` and `columns`, by Patefield's algorithm, and how
/// many uniform numbers of `draw` they took.
#[pyfunction]
fn random_tables<'py>(
    py: Python<'py>,
    rows: Vec<i64>,
    columns: Vec<i64>,
    count: usize,
    draw: Py<PyAny>,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let mut raised = None;
    let mut used = 0;
    let r = py.detach(|| {
        let cells = rows.len() * columns.len();
        let len = count.checked_mul(cells).ok_or(Error::Overflow)?;
        let mut tables = Vec::new();
        tables
            .try_reserve_exact(len)
            .map_err(|_| Error::Memory(format!("Unable to allocate {len} counts")))?;
        tables.resize(len, 0i64);
        let mut block = vec![0.0; 4096];
        let mut at = block.len();
        let mut failed = false;
        let mut uniform = || {
            if at == block.len() {
                failed |= !fill(&draw, &mut block, &mut raised);
                at = 0;
            }
            used += 1;
            // After a failure, 0 ends every search at its first step.
            at += 1;
            if failed { 0.0 } else { block[at - 1] }
        };
        for table in tables.chunks_exact_mut(cells.max(1)) {
            patefield(&rows, &columns, &mut uniform, table)?;
        }
        Array::from_vec(tables, &[count, rows.len(), columns.len()])
    });
    match raised {
        Some(e) => Err(e),
        None => Ok((to_python(py, r.map_err(|e| to_py(py, e))?)?, used)),
    }
}

/// The matrix `m`, of trace its order, rotated to a diagonal of ones.
#[pyfunction]
fn to_unit_diagonal<'py>(py: Python<'py>, m: Arg) -> Out<'py> {
    let r = py.detach(|| {
        let &[n, k] = m.0.shape() else {
            return Err(Error::ShapeMismatch);
        };
        if n != k {
            return Err(Error::ShapeMismatch);
        }
        let mut values = numbers(&m)?;
        unit_diagonal(&mut values, n);
        Array::from_vec(values, &[n, n])
    });
    to_python(py, r.map_err(|e| to_py(py, e))?)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_stats_distributions")?;
    m.add_class::<Located>()?;
    m.add_function(wrap_pyfunction!(call, &m)?)?;
    m.add_function(wrap_pyfunction!(poisson_binom, &m)?)?;
    m.add_function(wrap_pyfunction!(probabilities, &m)?)?;
    m.add_function(wrap_pyfunction!(random_tables, &m)?)?;
    m.add_function(wrap_pyfunction!(to_unit_diagonal, &m)?)?;
    Ok(m)
}
