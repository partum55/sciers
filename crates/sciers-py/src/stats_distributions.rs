//! The distributions of `scipy.stats`.

use numers::{Array, Error};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use sciers::stats::distributions::{function, poisson_binomial};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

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

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_stats_distributions")?;
    m.add_function(wrap_pyfunction!(call, &m)?)?;
    m.add_function(wrap_pyfunction!(poisson_binom, &m)?)?;
    Ok(m)
}
