//! `sciers._sciers._integrate`: what `sciers/integrate.py` calls.

use numers::{Array, Order};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyTuple};
use sciers::integrate::{
    self, Event, IvpOptions, IvpStatus, Jacobian, Method, OdeSolver, QuadOptions, QuadStatus,
    SolverStatus, Spacing, StepOptions, System, Weight,
};
use sciers::sparse::Compressed;

use crate::bridge::{Arg, to_python};
use crate::caller::{Caller, as_real_as, to_number, values};
use crate::error::to_py;
use crate::sparse::Matrix;

type Object<'py> = PyResult<Bound<'py, PyAny>>;
type Rule = fn(&Array, Spacing<'_>, isize) -> numers::Result<Array>;

fn sampled<'py>(
    py: Python<'py>,
    rule: Rule,
    y: Arg,
    x: Option<Arg>,
    dx: f64,
    axis: isize,
) -> Object<'py> {
    let spacing = match &x {
        Some(x) => Spacing::At(&x.0),
        None => Spacing::Even(dx),
    };
    to_python(py, rule(&y.0, spacing, axis).map_err(|e| to_py(py, e))?)
}

#[pyfunction]
fn trapezoid(py: Python<'_>, y: Arg, x: Option<Arg>, dx: f64, axis: isize) -> Object<'_> {
    sampled(py, integrate::trapezoid, y, x, dx, axis)
}

#[pyfunction]
fn cumulative_trapezoid(
    py: Python<'_>,
    y: Arg,
    x: Option<Arg>,
    dx: f64,
    axis: isize,
) -> Object<'_> {
    sampled(py, integrate::cumulative_trapezoid, y, x, dx, axis)
}

#[pyfunction]
fn simpson(py: Python<'_>, y: Arg, x: Option<Arg>, dx: f64, axis: isize) -> Object<'_> {
    sampled(py, integrate::simpson, y, x, dx, axis)
}

#[pyfunction]
fn cumulative_simpson(py: Python<'_>, y: Arg, x: Option<Arg>, dx: f64, axis: isize) -> Object<'_> {
    sampled(py, integrate::cumulative_simpson, y, x, dx, axis)
}

/// The integral, and the table of extrapolations.
#[pyfunction]
fn romb(
    py: Python<'_>,
    y: Arg,
    dx: f64,
    axis: isize,
) -> PyResult<(Bound<'_, PyAny>, Vec<Vec<f64>>)> {
    let (r, table) = integrate::romb(&y.0, dx, axis).map_err(|e| to_py(py, e))?;
    Ok((to_python(py, r)?, table))
}

#[pyfunction]
fn gauss_legendre(py: Python<'_>, n: usize) -> PyResult<(Vec<f64>, Vec<f64>)> {
    integrate::gauss_legendre(n).map_err(|e| to_py(py, e))
}

#[pyfunction]
fn newton_cotes(py: Python<'_>, points: Vec<f64>, even: bool) -> PyResult<(Vec<f64>, f64)> {
    integrate::newton_cotes(&points, even).map_err(|e| to_py(py, e))
}

/// A dict with the integral, its error, how it ended, and the intervals.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn quad<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: f64,
    b: f64,
    epsabs: f64,
    epsrel: f64,
    limit: usize,
    points: Option<Vec<f64>>,
    weight: Option<(String, f64, f64)>,
    most_cycles: usize,
    moments: Vec<[f64; 25]>,
    args: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let caller = Caller::new(py);
    let options = QuadOptions {
        epsabs,
        epsrel,
        limit,
        points,
    };
    let mut moments = moments;
    // The point, and what comes after it.
    let mut given = [vec![py.None().into_bound(py)], args].concat();
    let mut f = |x: f64| {
        let mut call = || {
            given[0] = PyFloat::new(py, x).into_any();
            to_number(&f.call1(PyTuple::new(py, &given)?)?)
        };
        caller.keep(call())
    };
    let q = match weight {
        None => integrate::quad(&mut f, a, b, &options),
        Some((name, p, q)) => {
            let weight = match name.as_str() {
                "cos" => Weight::Cos(p),
                "sin" => Weight::Sin(p),
                "cauchy" => Weight::Cauchy(p),
                _ => Weight::Algebraic {
                    alpha: p,
                    beta: q,
                    log_a: matches!(name.as_str(), "alg-loga" | "alg-log"),
                    log_b: matches!(name.as_str(), "alg-logb" | "alg-log"),
                },
            };
            integrate::quad_weight(&mut f, a, b, weight, most_cycles, &mut moments, &options)
        }
    };
    let q = caller.finish(q)?;
    let d = PyDict::new(py);
    d.set_item("value", q.value)?;
    d.set_item("error", q.error)?;
    d.set_item("neval", q.neval)?;
    let status = |s: QuadStatus| match s {
        QuadStatus::Converged => 0,
        QuadStatus::Limit => 1,
        QuadStatus::Roundoff => 2,
        QuadStatus::BadIntegrand => 3,
        QuadStatus::NoConvergence => 4,
        QuadStatus::Divergent => 5,
        QuadStatus::BadCycles => 7,
    };
    d.set_item("status", status(q.status))?;
    d.set_item(
        "cycles",
        q.cycles.into_iter().map(status).collect::<Vec<_>>(),
    )?;
    d.set_item("moments", moments)?;
    let i = q.intervals;
    d.set_item("alist", i.a)?;
    d.set_item("blist", i.b)?;
    d.set_item("rlist", i.values)?;
    d.set_item("elist", i.errors)?;
    d.set_item("iord", i.order)?;
    d.set_item("level", i.levels)?;
    d.set_item("ndin", i.suspect)?;
    Ok(d)
}

fn method(name: &str) -> PyResult<Method> {
    Ok(match name {
        "RK23" => Method::Rk23,
        "RK45" => Method::Rk45,
        "DOP853" => Method::Dop853,
        "Radau" => Method::Radau,
        "BDF" => Method::Bdf,
        "LSODA" => Method::Lsoda,
        _ => return Err(PyValueError::new_err(format!("Unknown method '{name}'."))),
    })
}

/// `(rtol, atol, max_step, first_step, min_step)`
type Steps = (Vec<f64>, Vec<f64>, f64, Option<f64>, f64);

/// The diagonals of a Jacobian below and above the main one.
type Band = Option<(usize, usize)>;

fn step_options((rtol, atol, max_step, first_step, min_step): Steps) -> StepOptions {
    StepOptions {
        rtol,
        atol,
        max_step,
        first_step,
        min_step,
    }
}

/// `f(t, y)`, where nobody else has `y`.
fn at<'py>(
    caller: &Caller<'py>,
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    t: f64,
    y: &Array,
) -> numers::Result<Array> {
    let call = || {
        let f = f.call1((t, to_python(py, y.clone())?))?;
        as_real_as(values(&f)?, y)
    };
    caller.keep(call())
}

/// `f(t, y)` as a sparse matrix.
fn sparse_at<'py>(
    caller: &Caller<'py>,
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    t: f64,
    y: &Array,
) -> numers::Result<Compressed> {
    let call = || {
        let y = f.call1((t, to_python(py, y.clone())?))?;
        Ok(y.extract::<Matrix>()?.0)
    };
    caller.keep(call())
}

/// Runs `$call` with `$system` as the equations of these Python objects. `$sparse` says what
/// `$jac` is where the Jacobian is sparse: a `"function"`, a `"matrix"` or its `"structure"`.
macro_rules! with_system {
    ($caller:ident, $py:ident, $fun:expr, $jac:expr, $sparse:expr, $band:expr, $vectorized:expr,
     $system:pat => $call:expr) => {{
        let fun = $fun;
        let mut fun = |t: f64, y: &Array| at(&$caller, $py, fun, t, y);
        let function = $jac.filter(|j: &&Bound<'_, PyAny>| j.is_callable());
        let (mut constant, mut matrix) = (None, None);
        match (&function, $jac, $sparse) {
            (None, Some(j), None) => constant = Some(j.extract::<Arg>()?.0),
            (None, Some(j), Some(_)) => matrix = Some(j.extract::<Matrix>()?.0),
            _ => {}
        }
        let mut jac = |t: f64, y: &Array| at(&$caller, $py, function.expect("one"), t, y);
        let mut sparse_jac =
            |t: f64, y: &Array| sparse_at(&$caller, $py, function.expect("one"), t, y);
        let $system = System {
            fun: &mut fun,
            jac: match (&constant, &matrix) {
                (Some(j), _) => Jacobian::Constant(j),
                (_, Some(j)) if $sparse == Some("structure") => Jacobian::SparseDifferences(j),
                (_, Some(j)) => Jacobian::SparseConstant(j),
                _ if function.is_none() => {
                    $band.map_or(Jacobian::Differences, Jacobian::BandDifferences)
                }
                _ if $sparse.is_some() => Jacobian::SparseFunction(&mut sparse_jac),
                _ => match $band {
                    Some(band) => Jacobian::BandFunction(&mut jac, band),
                    None => Jacobian::Function(&mut jac),
                },
            },
            vectorized: $vectorized,
        };
        $call
    }};
}

/// The solution inside one step.
#[pyclass(frozen, module = "sciers._sciers")]
struct DenseOutput {
    inner: integrate::DenseOutput,
}

#[pymethods]
impl DenseOutput {
    #[getter]
    fn t_old(&self) -> f64 {
        self.inner.t_old
    }

    #[getter]
    fn t(&self) -> f64 {
        self.inner.t
    }

    #[getter]
    fn t_min(&self) -> f64 {
        self.inner.t.min(self.inner.t_old)
    }

    #[getter]
    fn t_max(&self) -> f64 {
        self.inner.t.max(self.inner.t_old)
    }

    fn __call__<'py>(&self, py: Python<'py>, t: Arg) -> Object<'py> {
        let err = |e| to_py(py, e);
        let ts = t.0.astype(numers::DType::F64).map_err(err)?;
        let ts = ts.to_vec::<f64>().expect("cast to this dtype");
        let y = match t.0.ndim() {
            0 => self.inner.at(ts[0]),
            1 => self.inner.at_each(&ts),
            _ => {
                return Err(PyValueError::new_err("`t` must be a float or a 1-D array."));
            }
        };
        to_python(py, y.map_err(err)?)
    }
}

/// A solver that makes one step after the other.
#[pyclass(module = "sciers._sciers")]
struct Solver {
    inner: OdeSolver,
    fun: Py<PyAny>,
    jac: Option<Py<PyAny>>,
    sparse: Option<String>,
    band: Band,
    vectorized: bool,
}

#[pymethods]
impl Solver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new<'py>(
        py: Python<'py>,
        name: &str,
        fun: Bound<'py, PyAny>,
        t0: f64,
        y0: Arg,
        t_bound: f64,
        steps: Steps,
        jac: Option<Bound<'py, PyAny>>,
        sparse: Option<String>,
        band: Band,
        vectorized: bool,
    ) -> PyResult<Self> {
        let caller = Caller::new(py);
        let method = method(name)?;
        let options = step_options(steps);
        let inner = with_system!(caller, py, &fun, jac.as_ref(), sparse.as_deref(), band, vectorized, mut system => {
            OdeSolver::new(&mut system, method, t0, &y0.0, t_bound, &options)
        });
        Ok(Solver {
            inner: caller.finish(inner)?,
            fun: fun.unbind(),
            jac: jac.map(Bound::unbind),
            sparse,
            band,
            vectorized,
        })
    }

    /// Whether there was a step.
    fn step(&mut self, py: Python<'_>) -> PyResult<bool> {
        let caller = Caller::new(py);
        let jac = self.jac.as_ref().map(|j| j.bind(py));
        let solver = &mut self.inner;
        let sparse = self.sparse.as_deref();
        let status = with_system!(caller, py, self.fun.bind(py), jac, sparse, self.band, self.vectorized, mut system => {
            solver.step(&mut system)
        });
        Ok(caller.finish(status)? != SolverStatus::Failed)
    }

    fn dense_output(&mut self, py: Python<'_>) -> PyResult<DenseOutput> {
        let caller = Caller::new(py);
        let jac = self.jac.as_ref().map(|j| j.bind(py));
        let solver = &mut self.inner;
        let sparse = self.sparse.as_deref();
        let inner = with_system!(caller, py, self.fun.bind(py), jac, sparse, self.band, self.vectorized, mut system => {
            solver.dense_output(&mut system)
        });
        Ok(DenseOutput {
            inner: caller.finish(inner)?,
        })
    }

    #[getter]
    fn t(&self) -> f64 {
        self.inner.t()
    }

    #[getter]
    fn t_old(&self) -> Option<f64> {
        self.inner.t_old()
    }

    #[getter]
    fn y<'py>(&self, py: Python<'py>) -> Object<'py> {
        to_python(py, self.inner.y())
    }

    #[getter]
    fn h_abs(&self) -> f64 {
        self.inner.h_abs()
    }

    #[getter]
    fn direction(&self) -> f64 {
        self.inner.direction()
    }

    #[getter]
    fn status(&self) -> &'static str {
        match self.inner.status() {
            SolverStatus::Running => "running",
            SolverStatus::Finished => "finished",
            SolverStatus::Failed => "failed",
        }
    }

    #[getter]
    fn nfev(&self) -> usize {
        self.inner.counts().nfev
    }

    #[getter]
    fn njev(&self) -> usize {
        self.inner.counts().njev
    }

    #[getter]
    fn nlu(&self) -> usize {
        self.inner.counts().nlu
    }
}

/// `(function, terminal, direction)`
type PyEvent<'py> = (Bound<'py, PyAny>, Option<usize>, f64);

/// The number that an event function gives. It may change `y`, which the core still needs.
fn event<'py>(
    caller: &Caller<'py>,
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    t: f64,
    y: &Array,
) -> numers::Result<f64> {
    let call = || to_number(&f.call1((t, to_python(py, y.copy(Order::C))?))?);
    caller.keep(call())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn solve_ivp<'py>(
    py: Python<'py>,
    fun: Bound<'py, PyAny>,
    span: (f64, f64),
    y0: Arg,
    name: &str,
    t_eval: Option<Vec<f64>>,
    dense_output: bool,
    events: Vec<PyEvent<'py>>,
    steps: Steps,
    jac: Option<Bound<'py, PyAny>>,
    sparse: Option<&str>,
    band: Band,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let caller = Caller::new(py);
    let method = method(name)?;
    let mut functions: Vec<_> = events
        .iter()
        .map(|(f, _, _)| |t: f64, y: &Array| event(&caller, py, f, t, y))
        .collect();
    let events = functions.iter_mut().zip(&events);
    let events = events
        .map(|(fun, &(_, terminal, direction))| Event {
            fun,
            terminal,
            direction,
        })
        .collect();
    let steps = step_options(steps);
    let r = with_system!(caller, py, &fun, jac.as_ref(), sparse, band, vectorized, system => {
        let options = IvpOptions {
            method,
            t_eval,
            dense_output,
            events,
            vectorized: system.vectorized,
            jac: system.jac,
            steps,
        };
        integrate::solve_ivp(system.fun, span, &y0.0, options)
    });
    drop(functions);
    let r = caller.finish(r)?;
    let d = PyDict::new(py);
    d.set_item("t", r.t)?;
    d.set_item("y", to_python(py, r.y)?)?;
    let steps = r.sol.map(|sol| {
        let each = sol.steps().iter();
        let each: Vec<DenseOutput> = each.map(|s| DenseOutput { inner: s.clone() }).collect();
        (sol.ts().to_vec(), each)
    });
    d.set_item("sol", steps)?;
    d.set_item("t_events", r.t_events)?;
    let y_events = r.y_events.into_iter();
    let y_events = y_events.map(|y| to_python(py, y.copy(Order::C)));
    d.set_item("y_events", y_events.collect::<PyResult<Vec<_>>>()?)?;
    d.set_item("nfev", r.counts.nfev)?;
    d.set_item("njev", r.counts.njev)?;
    d.set_item("nlu", r.counts.nlu)?;
    let status = match r.status {
        IvpStatus::Finished => 0,
        IvpStatus::Event => 1,
        IvpStatus::Failed => -1,
    };
    d.set_item("status", status)?;
    Ok(d)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_integrate")?;
    m.add_function(wrap_pyfunction!(trapezoid, &m)?)?;
    m.add_function(wrap_pyfunction!(cumulative_trapezoid, &m)?)?;
    m.add_function(wrap_pyfunction!(simpson, &m)?)?;
    m.add_function(wrap_pyfunction!(cumulative_simpson, &m)?)?;
    m.add_function(wrap_pyfunction!(romb, &m)?)?;
    m.add_function(wrap_pyfunction!(gauss_legendre, &m)?)?;
    m.add_function(wrap_pyfunction!(newton_cotes, &m)?)?;
    m.add_function(wrap_pyfunction!(quad, &m)?)?;
    m.add_function(wrap_pyfunction!(solve_ivp, &m)?)?;
    m.add_class::<Solver>()?;
    m.add_class::<DenseOutput>()?;
    Ok(m)
}
