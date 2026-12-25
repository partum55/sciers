//! The trust-region methods of `minimize` and the Hessian update strategies.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sciers::optimize::{
    Curvature, Derivative, HessianStrategy, HessianUpdate, InitialScale, QuasiNewtonHessian,
    RegionMethod, TrustRegionOptions, trust_region,
};

use crate::bridge::{Arg, to_python};
use crate::caller::Caller;
use crate::error::to_py;
use crate::optimize::{Dict, Steps, differences, minimum};

/// A `HessianUpdateStrategy` of Python as the core takes it.
pub(crate) struct Strategy<'c, 'py> {
    pub caller: &'c Caller<'py>,
    pub object: Bound<'py, PyAny>,
}

impl Strategy<'_, '_> {
    fn array_of(&self, r: PyResult<Bound<'_, PyAny>>) -> numers::Result<Array> {
        self.caller.keep(r.and_then(|y| Ok(y.extract::<Arg>()?.0)))
    }
}

impl HessianStrategy for Strategy<'_, '_> {
    fn initialize(&mut self, n: usize) -> numers::Result<()> {
        let r = self.object.call_method1("initialize", (n, "hess"));
        self.caller.keep(r.map(drop))
    }

    fn update(&mut self, dx: &Array, dg: &Array) -> numers::Result<()> {
        let py = self.object.py();
        let call = || {
            let args = (to_python(py, dx.clone())?, to_python(py, dg.clone())?);
            self.object.call_method1("update", args).map(drop)
        };
        self.caller.keep(call())
    }

    fn dot(&mut self, p: &Array) -> numers::Result<Array> {
        let py = self.object.py();
        let call = || {
            let p = to_python(py, p.clone())?;
            self.object.call_method1("dot", (p,))
        };
        self.array_of(call())
    }

    fn matrix(&mut self) -> numers::Result<Array> {
        self.array_of(self.object.call_method0("get_matrix"))
    }
}

/// The state of `BFGS` or `SR1`.
#[pyclass]
struct FullHessian(QuasiNewtonHessian);

#[pymethods]
impl FullHessian {
    /// `update` is `(is BFGS, damped, minimum)`, `scale` a number, a matrix or `None` for
    /// `'auto'`.
    #[new]
    fn new(
        update: (bool, bool, f64),
        number: Option<f64>,
        matrix: Option<Arg>,
        inverse: bool,
    ) -> Self {
        let (bfgs, damped, least) = update;
        let update = match bfgs {
            true => HessianUpdate::Bfgs {
                min_curvature: least,
                damped,
            },
            false => HessianUpdate::Sr1 {
                min_denominator: least,
            },
        };
        let scale = match (number, matrix) {
            (Some(s), _) => InitialScale::Number(s),
            (None, Some(m)) => InitialScale::Matrix(m.0),
            (None, None) => InitialScale::Auto,
        };
        FullHessian(QuasiNewtonHessian::new(update, scale).inverse(inverse))
    }

    fn initialize(&mut self, py: Python<'_>, n: usize) -> PyResult<()> {
        self.0.initialize(n).map_err(|e| to_py(py, e))
    }

    fn update(&mut self, py: Python<'_>, dx: Arg, dg: Arg) -> PyResult<()> {
        self.0.update(&dx.0, &dg.0).map_err(|e| to_py(py, e))
    }

    fn dot<'py>(&mut self, py: Python<'py>, p: Arg) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, self.0.dot(&p.0).map_err(|e| to_py(py, e))?)
    }

    fn matrix<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, self.0.matrix().map_err(|e| to_py(py, e))?)
    }
}

/// Runs `$call` with `$h` as the Hessian: the kind `$kind` and the object `$of` of Python.
macro_rules! with_curvature {
    ($caller:ident, $kind:expr, $of:expr, $h:ident => $call:expr) => {{
        let of = $of;
        match $kind {
            "matrix" => {
                let mut f = |x: &Array| $caller.vector(&of, x);
                let $h = Curvature::Matrix(&mut f);
                $call
            }
            "product" => {
                let mut f = |x: &Array, p: &Array| $caller.product(&of, x, p);
                let $h = Curvature::Product(&mut f);
                $call
            }
            "update" => {
                let mut s = Strategy {
                    caller: &$caller,
                    object: of,
                };
                let $h = Curvature::Update(&mut s);
                $call
            }
            kind => {
                let how = differences((kind.to_string(), None, None))?;
                let $h = Curvature::Differences(how.scheme);
                $call
            }
        }
    }};
}

#[pyfunction]
#[pyo3(name = "trust_region")]
#[allow(clippy::too_many_arguments)]
fn region<'py>(
    py: Python<'py>,
    method: &str,
    f: Bound<'py, PyAny>,
    x0: Arg,
    jac: Option<Bound<'py, PyAny>>,
    steps: Steps,
    hessian: (String, Bound<'py, PyAny>),
    callback: Option<Bound<'py, PyAny>>,
    initial_radius: f64,
    max_radius: f64,
    eta: f64,
    gtol: f64,
    maxiter: Option<usize>,
    subproblem_maxiter: Option<usize>,
    inexact: bool,
) -> Dict<'py> {
    let method = match method {
        "dogleg" => RegionMethod::Dogleg,
        "trust-ncg" => RegionMethod::Ncg,
        "trust-exact" => RegionMethod::Exact {
            maxiter: subproblem_maxiter,
        },
        "trust-krylov" => RegionMethod::Krylov { inexact },
        _ => return Err(PyValueError::new_err(format!("Unknown solver {method}"))),
    };
    let options = TrustRegionOptions {
        initial_radius,
        max_radius,
        eta,
        gtol,
        maxiter,
    };
    let caller = Caller::new(py);
    let (kind, of) = hessian;
    let mut f = |x: &Array| caller.scalar(&f, x);
    let mut callback = callback.map(|c| {
        let caller = &caller;
        move |x: &Array, y: f64| caller.stop(&c, x, y)
    });
    let callback = callback
        .as_mut()
        .map(|c| c as sciers::optimize::Callback<'_>);
    let mut gradient = jac.map(|jac| {
        let caller = &caller;
        move |x: &Array| caller.vector(&jac, x)
    });
    let gradient = match &mut gradient {
        Some(g) => Derivative::Exact(g),
        None => Derivative::Approx(differences(steps)?),
    };
    let r = with_curvature!(caller, kind.as_str(), of, h => {
        trust_region(&mut f, &x0.0, gradient, h, method, options, callback)
    });
    let m = caller.finish(r)?;
    let nhev = m.nhev;
    let d = minimum(py, m)?;
    d.set_item("nhev", nhev)?;
    Ok(d)
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FullHessian>()?;
    m.add_function(wrap_pyfunction!(region, m)?)?;
    Ok(())
}
