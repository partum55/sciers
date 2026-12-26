//! The statistics and tests of `scipy.stats`.

use numers::Array;
use pyo3::prelude::*;
use sciers::stats::statistics::{
    self as stats, Circle, Method, NanPolicy, Spacing, Summary, Ties, Within,
};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;
use crate::stats_statistics_hypothesis as hypothesis;
use crate::stats_statistics_qmc as qmc;

type Out<'py> = PyResult<Bound<'py, PyAny>>;

/// The statistic of that name with these numbers, in the order of the fields of its variant.
fn named(name: &str, p: &[f64], word: &str) -> Option<Summary> {
    let flag = |i: usize| p.get(i).is_some_and(|&v| v != 0.0);
    let at = |i: usize| p.get(i).copied().unwrap_or(f64::NAN);
    let within = |what| Summary::Trimmed {
        what,
        low: at(0),
        high: at(1),
        include: (flag(2), flag(3)),
        ddof: at(4),
    };
    let circular = |what| Summary::Circular {
        what,
        low: at(0),
        high: at(1),
        normalize: flag(2),
    };
    Some(match name {
        "gmean" => Summary::GeometricMean,
        "hmean" => Summary::HarmonicMean,
        "pmean" => Summary::PowerMean(at(0)),
        "moment" => Summary::Moment {
            eps: at(0),
            center: at(1),
            orders: p.get(2..)?.to_vec(),
        },
        "skew" => Summary::Skew {
            eps: at(0),
            bias: flag(1),
        },
        "kurtosis" => Summary::Kurtosis {
            eps: at(0),
            fisher: flag(1),
            bias: flag(2),
        },
        "var" => Summary::Variance {
            eps: at(0),
            ddof: at(1),
        },
        "sem" => Summary::StandardError { ddof: at(0) },
        "variation" => Summary::Variation { ddof: at(0) },
        "mode" => Summary::Mode,
        "tmean" => within(Within::Mean),
        "tvar" => within(Within::Variance),
        "tstd" => within(Within::Deviation),
        "tsem" => within(Within::StandardError),
        "tmin" => within(Within::Min),
        "tmax" => within(Within::Max),
        "trim_mean" => Summary::TrimMean(at(0)),
        "median" => Summary::Median,
        "mad" => Summary::MedianDeviation,
        "range" => Summary::Range {
            low: at(0),
            high: at(1),
            method: Method::named(word)?,
        },
        "kstat" => Summary::KStat(at(0) as u8),
        "kstatvar" => Summary::KStatVariance(at(0) as u8),
        "lmoment" => Summary::LMoment {
            standardize: flag(0),
            sorted: flag(1),
            orders: p.get(2..)?.iter().map(|&v| v as usize).collect(),
        },
        "expectile" => Summary::Expectile(at(0)),
        "circmean" => circular(Circle::Mean),
        "circvar" => circular(Circle::Variance),
        "circstd" => circular(Circle::Deviation),
        "entropy" => Summary::Entropy { base: at(0) },
        "differential_entropy" => Summary::DifferentialEntropy {
            base: at(0),
            window: p.get(1).map(|&v| v as usize),
            method: Spacing::named(word)?,
        },
        "rank" => Summary::Rank(Ties::named(word)?),
        "zmap" => Summary::ZMap {
            eps: at(0),
            ddof: at(1),
            constant: flag(2),
        },
        "tiecorrect" => Summary::TieCorrection,
        "boxcox_llf" => Summary::BoxCoxLogLikelihood(at(0)),
        "yeojohnson_llf" => Summary::YeoJohnsonLogLikelihood {
            lmbda: at(0),
            eps: at(1),
            tiny: at(2),
        },
        "quantile" => Summary::Quantile {
            omit: flag(0),
            weighted: flag(1),
            method: Method::named(word)?,
        },
        "estimated_cdf" => Summary::EstimatedCdf {
            omit: flag(0),
            method: Method::named(word)?,
        },
        _ => return None,
    })
}

/// The statistic of every slice of the samples: an array with one more axis for its results, and
/// flags.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn reduce<'py>(
    py: Python<'py>,
    name: &str,
    params: Vec<f64>,
    word: &str,
    samples: Vec<Arg>,
    masks: Vec<Option<Arg>>,
    axes: Option<Vec<isize>>,
    nan_policy: &str,
) -> PyResult<(Bound<'py, PyAny>, u8)> {
    let samples: Vec<&Array> = samples.iter().map(|a| &a.0).collect();
    let masks: Vec<Option<&Array>> = masks.iter().map(|a| a.as_ref().map(|a| &a.0)).collect();
    let nan = match nan_policy {
        "omit" => NanPolicy::Omit,
        "raise" => NanPolicy::Raise,
        _ => NanPolicy::Propagate,
    };
    let r = py.detach(|| {
        let statistic = named(name, &params, word)
            .map(|s| Box::new(s) as Box<dyn stats::Statistic>)
            .or_else(|| hypothesis::named(name, &params))
            .ok_or_else(|| numers::Error::Value(format!("there is no statistic {name}")))?;
        stats::reduce(statistic.as_ref(), &samples, &masks, axes.as_deref(), nan)
    });
    let r = r.map_err(|e| to_py(py, e))?;
    Ok((to_python(py, r.values)?, r.flags))
}

#[pyfunction]
fn yeojohnson(py: Python<'_>, x: Arg, lmbda: f64, eps: f64) -> Out<'_> {
    let r = py.detach(|| stats::yeojohnson(&x.0, lmbda, eps));
    to_python(py, r.map_err(|e| to_py(py, e))?)
}

#[pyfunction]
fn cdf_distance(
    py: Python<'_>,
    p: f64,
    u: Vec<f64>,
    v: Vec<f64>,
    u_weights: Option<Vec<f64>>,
    v_weights: Option<Vec<f64>>,
) -> PyResult<f64> {
    py.detach(|| stats::cdf_distance(p, &u, &v, u_weights.as_deref(), v_weights.as_deref()))
        .map_err(|e| to_py(py, e))
}

#[pyfunction]
fn kernel_estimate<'py>(
    py: Python<'py>,
    points: Arg,
    weights: Arg,
    at: Arg,
    factor: Arg,
    log: bool,
) -> Out<'py> {
    let r =
        py.detach(|| stats::gaussian_kernel_estimate(&points.0, &weights.0, &at.0, &factor.0, log));
    to_python(py, r.map_err(|e| to_py(py, e))?)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_stats_statistics")?;
    m.add_function(wrap_pyfunction!(reduce, &m)?)?;
    m.add_function(wrap_pyfunction!(yeojohnson, &m)?)?;
    m.add_function(wrap_pyfunction!(cdf_distance, &m)?)?;
    m.add_function(wrap_pyfunction!(kernel_estimate, &m)?)?;
    hypothesis::add(&m)?;
    qmc::add(&m)?;
    Ok(m)
}
