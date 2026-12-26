//! The generators of `scipy.stats.sampling`. A generator keeps no Python function: those of the
//! distribution are given at each call that needs one, so that no cycle of references forms.

use numers::{Array, Error};
use pyo3::prelude::*;
use sciers::stats::distributions::sampling::{
    AliasTable, GuideTable, Hinv, Inverted, Pinv, Srou, Tdr, TdrOptions,
};

use crate::bridge::{Arg, to_python};
use crate::caller::Caller;
use crate::error::to_py;

type Out<'py> = PyResult<Bound<'py, PyAny>>;

/// The function of one float.
fn number<'a, 'py>(
    caller: &'a Caller<'py>,
    f: &'a Bound<'py, PyAny>,
) -> impl FnMut(f64) -> numers::Result<f64> + use<'a, 'py> {
    move |x| caller.keep(f.call1((x,)).and_then(|y| y.extract::<f64>()))
}

fn floats(py: Python<'_>, a: &Arg) -> PyResult<Vec<f64>> {
    a.0.to_vec::<f64>().ok_or_else(|| {
        to_py(
            py,
            Error::Type("the numbers must be real, in float64".into()),
        )
    })
}

fn array<'py, T: numers::Item>(py: Python<'py>, values: Vec<T>) -> Out<'py> {
    let len = values.len();
    to_python(
        py,
        Array::from_vec(values, &[len]).map_err(|e| to_py(py, e))?,
    )
}

enum Kind {
    Alias(AliasTable),
    Guide(GuideTable),
    Pinv(Pinv),
    Hinv(Hinv),
    Tdr(Tdr),
    Srou(Srou),
}

#[pyclass(frozen, module = "sciers._sciers")]
struct Generator(Kind);

#[pymethods]
impl Generator {
    /// The inverse distribution function at `u`; of the hat for a rejection from a hat.
    fn ppf<'py>(&self, py: Python<'py>, u: Arg) -> Out<'py> {
        let u = floats(py, &u)?;
        match &self.0 {
            Kind::Guide(t) => array(py, u.iter().map(|&u| t.ppf(u) as i64).collect()),
            Kind::Alias(t) => array(py, u.iter().map(|&u| t.sample(u) as i64).collect()),
            Kind::Pinv(t) => array(py, u.iter().map(|&u| t.ppf(u)).collect()),
            Kind::Hinv(t) => array(py, u.iter().map(|&u| t.ppf(u)).collect()),
            Kind::Tdr(t) => array(py, u.iter().map(|&u| t.ppf_hat(u)).collect()),
            Kind::Srou(_) => Err(to_py(py, Error::NotImplemented("ppf"))),
        }
    }

    /// The values accepted out of the pairs of uniform numbers `u[i]`, `v[i]`.
    fn draw<'py>(&self, py: Python<'py>, pdf: Bound<'py, PyAny>, u: Arg, v: Arg) -> Out<'py> {
        let (u, v) = (floats(py, &u)?, floats(py, &v)?);
        let caller = Caller::new(py);
        let mut pdf = number(&caller, &pdf);
        let mut values = Vec::with_capacity(u.len());
        let r = u.iter().zip(&v).try_for_each(|(&u, &v)| {
            let value = match &self.0 {
                Kind::Tdr(t) => t.sample(&mut pdf, u, v)?,
                Kind::Srou(t) => t.sample(&mut pdf, u, v)?,
                _ => return Err(Error::NotImplemented("draw")),
            };
            values.extend(value);
            Ok(())
        });
        drop(pdf);
        caller.finish(r)?;
        array(py, values)
    }

    /// The distribution function of an inversion by polynomials.
    fn cdf<'py>(&self, py: Python<'py>, pdf: Bound<'py, PyAny>, x: Arg) -> Out<'py> {
        let x = floats(py, &x)?;
        let Kind::Pinv(t) = &self.0 else {
            return Err(to_py(py, Error::NotImplemented("cdf")));
        };
        let caller = Caller::new(py);
        let mut pdf = number(&caller, &pdf);
        let r: numers::Result<Vec<f64>> = x.iter().map(|&x| t.cdf(&mut pdf, x)).collect();
        drop(pdf);
        array(py, caller.finish(r)?)
    }

    #[getter]
    fn intervals(&self) -> usize {
        match &self.0 {
            Kind::Pinv(t) => t.intervals(),
            Kind::Hinv(t) => t.intervals(),
            _ => 0,
        }
    }

    #[getter]
    fn short_intervals(&self) -> bool {
        matches!(&self.0, Kind::Hinv(t) if t.short_intervals())
    }

    /// The areas below the hat and below the squeeze.
    #[getter]
    fn areas(&self) -> (f64, f64) {
        match &self.0 {
            Kind::Tdr(t) => (t.hat_area(), t.squeeze_area()),
            _ => (f64::NAN, f64::NAN),
        }
    }
}

#[pyfunction]
fn alias(py: Python<'_>, probabilities: Vec<f64>, urn_factor: f64) -> PyResult<Generator> {
    AliasTable::new(&probabilities, urn_factor)
        .map(|t| Generator(Kind::Alias(t)))
        .map_err(|e| to_py(py, e))
}

#[pyfunction]
fn guide(py: Python<'_>, probabilities: Vec<f64>, guide_factor: f64) -> PyResult<Generator> {
    GuideTable::new(&probabilities, guide_factor)
        .map(|t| Generator(Kind::Guide(t)))
        .map_err(|e| to_py(py, e))
}

#[pyfunction]
fn pinv(
    py: Python<'_>,
    pdf: Bound<'_, PyAny>,
    log: bool,
    domain: (f64, f64),
    center: f64,
    order: usize,
    u_resolution: f64,
) -> PyResult<Generator> {
    let caller = Caller::new(py);
    let mut given = number(&caller, &pdf);
    let r = if log {
        // The density up to a factor, 1 at the center, so that it does not underflow there.
        given(center).and_then(|shift| {
            let shift = if shift.is_finite() { shift } else { 0.0 };
            let mut density = |x| given(x).map(|y| (y - shift).exp());
            Pinv::new(&mut density, domain, center, order, u_resolution)
        })
    } else {
        Pinv::new(&mut given, domain, center, order, u_resolution)
    };
    drop(given);
    Ok(Generator(Kind::Pinv(caller.finish(r)?)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn hinv<'py>(
    py: Python<'py>,
    cdf: Bound<'py, PyAny>,
    pdf: Option<Bound<'py, PyAny>>,
    dpdf: Option<Bound<'py, PyAny>>,
    domain: (f64, f64),
    order: usize,
    u_resolution: f64,
    points: Vec<f64>,
    max_intervals: usize,
) -> PyResult<Generator> {
    let caller = Caller::new(py);
    let mut cdf = number(&caller, &cdf);
    let mut pdf = pdf.as_ref().map(|f| number(&caller, f));
    let mut dpdf = dpdf.as_ref().map(|f| number(&caller, f));
    let of = Inverted {
        cdf: &mut cdf,
        pdf: pdf.as_mut().map(|f| f as _),
        dpdf: dpdf.as_mut().map(|f| f as _),
    };
    let r = Hinv::new(of, domain, order, u_resolution, &points, max_intervals);
    drop((cdf, pdf, dpdf));
    Ok(Generator(Kind::Hinv(caller.finish(r)?)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn tdr<'py>(
    py: Python<'py>,
    pdf: Bound<'py, PyAny>,
    dpdf: Bound<'py, PyAny>,
    domain: (f64, f64),
    center: f64,
    log: bool,
    points: Option<Vec<f64>>,
    count: usize,
    max_squeeze_hat_ratio: f64,
) -> PyResult<Generator> {
    let options = TdrOptions {
        domain,
        center,
        log,
        points: points.ok_or(count),
        max_squeeze_hat_ratio,
    };
    let caller = Caller::new(py);
    let (mut pdf, mut dpdf) = (number(&caller, &pdf), number(&caller, &dpdf));
    let r = Tdr::new(&mut pdf, &mut dpdf, &options);
    drop((pdf, dpdf));
    Ok(Generator(Kind::Tdr(caller.finish(r)?)))
}

#[pyfunction]
fn srou(
    py: Python<'_>,
    pdf: Bound<'_, PyAny>,
    domain: (f64, f64),
    mode: f64,
    area: f64,
    cdf_at_mode: Option<f64>,
) -> PyResult<Generator> {
    let caller = Caller::new(py);
    let mut pdf = number(&caller, &pdf);
    let r = Srou::new(&mut pdf, domain, mode, area, cdf_at_mode);
    drop(pdf);
    Ok(Generator(Kind::Srou(caller.finish(r)?)))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_stats_sampling")?;
    m.add_class::<Generator>()?;
    m.add_function(wrap_pyfunction!(alias, &m)?)?;
    m.add_function(wrap_pyfunction!(guide, &m)?)?;
    m.add_function(wrap_pyfunction!(pinv, &m)?)?;
    m.add_function(wrap_pyfunction!(hinv, &m)?)?;
    m.add_function(wrap_pyfunction!(tdr, &m)?)?;
    m.add_function(wrap_pyfunction!(srou, &m)?)?;
    Ok(m)
}
