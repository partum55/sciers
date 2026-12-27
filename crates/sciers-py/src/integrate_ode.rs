//! `sciers._sciers._integrate_ode`: `odeint` and the integrators of `ode`.

use numers::{Array, DType};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use sciers::integrate::{
    self, Corrector, DopriOptions, Family, Goal, Jacobian, Lsoda, LsodaOptions, Method, OdeStatus,
    StepInfo, Stop, System, Vode, VodeOptions,
};

use crate::bridge::{Arg, to_python};
use crate::caller::{Caller, as_real_as, values};
use crate::error::to_py;

/// A function of `t` and `y`, or of `y` and `t`, and of more arguments.
struct Function<'py> {
    f: Bound<'py, PyAny>,
    args: Bound<'py, PyTuple>,
    t_first: bool,
    /// Whether the function gives the transpose of a matrix.
    transposed: bool,
    /// The error for a value of the wrong shape.
    wrong: fn(String) -> PyErr,
}

impl<'py> Function<'py> {
    fn call(&self, py: Python<'py>, t: f64, y: &Array) -> PyResult<Array> {
        let (t, x) = (t.into_pyobject(py)?.into_any(), to_python(py, y.clone())?);
        let first = if self.t_first { [t, x] } else { [x, t] };
        let all: Vec<_> = first.into_iter().chain(self.args.iter()).collect();
        let r = self.f.call1(PyTuple::new(py, all)?)?;
        // What is not made of numbers has no type for an array; NumPy fails to convert it instead.
        let f = values(&r).map_err(|e| {
            if e.is_instance_of::<PyTypeError>(py) {
                PyValueError::new_err(e.value(py).to_string())
            } else {
                e
            }
        })?;
        as_real_as(f, y)
    }

    /// The value of a system, which has to have the size of `y`.
    fn slope(&self, py: Python<'py>, t: f64, y: &Array) -> PyResult<Array> {
        let f = self.call(py, t, y)?;
        if f.ndim() > 1 {
            return Err((self.wrong)(format!(
                "The array returned by func must be one-dimensional, but got ndim={}.",
                f.ndim()
            )));
        }
        if f.len() != y.len() {
            return Err((self.wrong)(format!(
                "The size of the array returned by func ({}) does not match the size of y0 ({}).",
                f.len(),
                y.len()
            )));
        }
        Ok(f)
    }

    /// The Jacobian, which can have fewer axes than two if its first ones have a length of 1.
    fn matrix(&self, py: Python<'py>, t: f64, y: &Array, band: Band) -> PyResult<Array> {
        let j = self.call(py, t, y)?;
        let n = y.len();
        let mut shape = [band.map_or(n, |(lower, upper)| lower + upper + 1), n];
        if self.transposed {
            shape.reverse();
        }
        let mut got = [1, 1];
        if j.ndim() > 2 {
            return Err(PyRuntimeError::new_err(format!(
                "The Jacobian array must be two dimensional, but got ndim={}.",
                j.ndim()
            )));
        }
        got[2 - j.ndim()..].copy_from_slice(j.shape());
        if got != shape {
            return Err(PyRuntimeError::new_err(format!(
                "Expected a {}Jacobian array with shape ({}, {}), but got ({}, {})",
                if band.is_some() { "banded " } else { "" },
                shape[0],
                shape[1],
                got[0],
                got[1]
            )));
        }
        let j = j.broadcast_to(&got).map_err(|e| to_py(py, e))?;
        Ok(if self.transposed { j.t() } else { j })
    }
}

type Band = Option<(usize, usize)>;

/// Runs `$call` with `$system` as the equations of these functions.
macro_rules! with_equations {
    ($caller:ident, $py:ident, $f:expr, $jac:expr, $band:expr, $system:ident => $call:expr) => {{
        let (f, jac) = (&$f, &$jac);
        let mut fun = |t: f64, y: &Array| $caller.keep(f.slope($py, t, y));
        let mut jacobian = |t: f64, y: &Array| {
            let jac = jac.as_ref().expect("only asked for if there is one");
            $caller.keep(jac.matrix($py, t, y, $band))
        };
        let mut $system = System {
            fun: &mut fun,
            jac: match (jac, $band) {
                (Some(_), Some(band)) => Jacobian::BandFunction(&mut jacobian, band),
                (Some(_), None) => Jacobian::Function(&mut jacobian),
                (None, Some(band)) => Jacobian::BandDifferences(band),
                (None, None) => Jacobian::Differences,
            },
            vectorized: false,
        };
        $call
    }};
}

/// The return codes of ODEPACK.
fn code(status: OdeStatus) -> i32 {
    match status {
        OdeStatus::Success | OdeStatus::Interrupted => 2,
        OdeStatus::TooManySteps => -1,
        OdeStatus::TooMuchAccuracy => -2,
        OdeStatus::IllegalInput | OdeStatus::Stiff => -3,
        OdeStatus::ErrorTest => -4,
        OdeStatus::NoConvergence => -5,
        OdeStatus::ZeroWeight => -6,
    }
}

/// `(rtol, atol, first_step, max_step, min_step, max_steps)`
type Limits = (Vec<f64>, Vec<f64>, f64, f64, f64, usize);

fn lsoda_options(limits: Limits, max_order_adams: usize, max_order_bdf: usize) -> LsodaOptions {
    let (rtol, atol, first_step, max_step, min_step, max_steps) = limits;
    LsodaOptions {
        rtol,
        atol,
        first_step,
        max_step,
        min_step,
        max_steps,
        max_order_adams,
        max_order_bdf,
    }
}

fn numbers<'py>(py: Python<'py>, x: impl Iterator<Item = f64>) -> PyResult<Bound<'py, PyAny>> {
    let x: Vec<f64> = x.collect();
    let n = [x.len()];
    to_python(py, Array::from_vec(x, &n).map_err(|e| to_py(py, e))?)
}

fn counts<'py>(py: Python<'py>, x: impl Iterator<Item = usize>) -> PyResult<Bound<'py, PyAny>> {
    let x: Vec<i64> = x.map(|x| x as i64).collect();
    let n = [x.len()];
    let x = Array::from_vec(x, &n).and_then(|x| x.astype(DType::I32));
    to_python(py, x.map_err(|e| to_py(py, e))?)
}

/// The solution, the dict of what was done, and the return code.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn odeint<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    y0: Arg,
    ts: Vec<f64>,
    args: Bound<'py, PyTuple>,
    jac: Option<Bound<'py, PyAny>>,
    band: Band,
    col_deriv: bool,
    t_first: bool,
    critical: Vec<f64>,
    limits: Limits,
    max_order_adams: usize,
    max_order_bdf: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>, i32)> {
    let caller = Caller::new(py);
    let function = |f| Function {
        f,
        args: args.clone(),
        t_first,
        transposed: col_deriv,
        wrong: PyRuntimeError::new_err::<String>,
    };
    let (f, jac) = (function(f), jac.map(function));
    let options = lsoda_options(limits, max_order_adams, max_order_bdf);
    let r = with_equations!(caller, py, f, jac, band, system => {
        integrate::odeint(&mut system, &y0.0, &ts, &critical, options)
    });
    let r = caller.finish(r)?;
    let d = PyDict::new(py);
    let info = || r.info.iter();
    d.set_item("hu", numbers(py, info().map(|i| i.hu))?)?;
    d.set_item("tcur", numbers(py, info().map(|i| i.tcur))?)?;
    d.set_item("tolsf", numbers(py, info().map(|i| i.tolsf))?)?;
    d.set_item("tsw", numbers(py, info().map(|i| i.tsw))?)?;
    d.set_item("nst", counts(py, info().map(|i| i.nst))?)?;
    d.set_item("nfe", counts(py, info().map(|i| i.nfe))?)?;
    d.set_item("nje", counts(py, info().map(|i| i.nje))?)?;
    d.set_item("nqu", counts(py, info().map(|i| i.nqu))?)?;
    let worst = info().filter_map(|i| i.imxer).next_back();
    d.set_item("imxer", worst.map_or(-1, |i| i as i64 + 1))?;
    // 0 before the first step, 1 for Adams' method, 2 for backward differentiation.
    let method = |i: &StepInfo| {
        if i.nqu == 0 {
            0
        } else {
            1 + usize::from(i.stiff)
        }
    };
    d.set_item("mused", counts(py, info().map(method))?)?;
    Ok((to_python(py, r.y)?, d, r.status.map_or(1, code)))
}

enum Inner {
    Lsoda(Box<Lsoda>),
    Vode(Box<Vode>),
}

/// The solvers `lsoda`, `vode` and `zvode`.
#[pyclass(module = "sciers._sciers")]
struct Multistep {
    inner: Inner,
}

#[pymethods]
impl Multistep {
    #[staticmethod]
    fn lsoda(
        py: Python<'_>,
        y0: Arg,
        t0: f64,
        limits: Limits,
        max_order_adams: usize,
        max_order_bdf: usize,
    ) -> PyResult<Self> {
        let options = lsoda_options(limits, max_order_adams, max_order_bdf);
        let inner = Lsoda::new(&y0.0, t0, options).map_err(|e| to_py(py, e))?;
        Ok(Multistep {
            inner: Inner::Lsoda(Box::new(inner)),
        })
    }

    #[staticmethod]
    fn vode(
        py: Python<'_>,
        y0: Arg,
        t0: f64,
        limits: Limits,
        bdf: bool,
        corrector: &str,
        max_order: usize,
    ) -> PyResult<Self> {
        let (rtol, atol, first_step, max_step, min_step, max_steps) = limits;
        let options = VodeOptions {
            family: if bdf { Family::Bdf } else { Family::Adams },
            corrector: match corrector {
                "functional" => Corrector::Functional,
                "diagonal" => Corrector::Diagonal,
                _ => Corrector::Newton,
            },
            max_order,
            rtol,
            atol,
            first_step,
            max_step,
            min_step,
            max_steps,
        };
        let inner = Vode::new(&y0.0, t0, options).map_err(|e| to_py(py, e))?;
        Ok(Multistep {
            inner: Inner::Vode(Box::new(inner)),
        })
    }

    /// Goes on to `t`, or to the end of the step past it (`"past"`), or makes one step
    /// (`"step"`), and gives the return code.
    #[allow(clippy::too_many_arguments)]
    fn integrate<'py>(
        &mut self,
        py: Python<'py>,
        f: Bound<'py, PyAny>,
        args: Bound<'py, PyTuple>,
        jac: Option<(Bound<'py, PyAny>, Bound<'py, PyTuple>)>,
        band: Band,
        t: f64,
        stop: &str,
    ) -> PyResult<i32> {
        let caller = Caller::new(py);
        let wrong = match self.inner {
            Inner::Lsoda(_) => PyRuntimeError::new_err::<String>,
            Inner::Vode(_) => PyValueError::new_err::<String>,
        };
        let function = |f, args| Function {
            f,
            args,
            t_first: true,
            transposed: false,
            wrong,
        };
        let (f, jac) = (function(f, args), jac.map(|(f, args)| function(f, args)));
        let goal = Goal {
            t,
            stop: match stop {
                "step" => Stop::Step,
                "past" => Stop::Past,
                _ => Stop::At,
            },
            critical: None,
        };
        let status = with_equations!(caller, py, f, jac, band, system => match &mut self.inner {
            Inner::Lsoda(s) => s.integrate(&mut system, goal),
            Inner::Vode(s) => s.integrate(&mut system, goal),
        });
        Ok(code(caller.finish(status)?))
    }

    #[getter]
    fn t(&self) -> f64 {
        match &self.inner {
            Inner::Lsoda(s) => s.t(),
            Inner::Vode(s) => s.t(),
        }
    }

    #[getter]
    fn y<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(
            py,
            match &self.inner {
                Inner::Lsoda(s) => s.y(),
                Inner::Vode(s) => s.y(),
            },
        )
    }

    /// The steps, the calls of the function, the Jacobians, and the order of the last step.
    #[getter]
    fn info(&self) -> (usize, usize, usize, usize) {
        let i = match &self.inner {
            Inner::Lsoda(s) => s.info(),
            Inner::Vode(s) => s.info(),
        };
        (i.nst, i.nfe, i.nje, i.nqu)
    }
}

/// Whether `solout` wants to go on.
fn goes_on(r: &Bound<'_, PyAny>) -> PyResult<bool> {
    if r.is_none() {
        return Ok(true);
    }
    match r.extract::<i64>() {
        Ok(r) => Ok(r >= 0),
        Err(_) => Err(PyTypeError::new_err(
            "solout function must return -1 for stopping, and otherwise 0, 1 or None.",
        )),
    }
}

/// `(safety, grow, shrink, beta)`
type Control = (f64, f64, f64, f64);

/// Where the integration ended, the solution there, and the return code.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dopri<'py>(
    py: Python<'py>,
    high: bool,
    f: Bound<'py, PyAny>,
    args: Bound<'py, PyTuple>,
    y0: Arg,
    span: (f64, f64),
    limits: Limits,
    control: Control,
    solout: Option<Bound<'py, PyAny>>,
) -> PyResult<(f64, Bound<'py, PyAny>, i32)> {
    let caller = Caller::new(py);
    let f = Function {
        f,
        args,
        t_first: true,
        transposed: false,
        wrong: PyValueError::new_err::<String>,
    };
    let (rtol, atol, first_step, max_step, _, max_steps) = limits;
    let (safety, grow, shrink, beta) = control;
    let options = DopriOptions {
        method: if high { Method::Dop853 } else { Method::Rk45 },
        rtol,
        atol,
        first_step,
        max_step,
        max_steps,
        safety,
        grow,
        shrink,
        beta,
    };
    let mut watch = |t: f64, y: &Array| {
        let solout = solout.as_ref().expect("only asked if there is one");
        let call = || goes_on(&solout.call1((t, to_python(py, y.clone())?))?);
        caller.keep(call())
    };
    let r = with_equations!(caller, py, f, None::<Function<'py>>, None, system => {
        let watch = solout.is_some().then_some(&mut watch as integrate::StepWatch<'_>);
        integrate::dopri(&mut system, &y0.0, span, &options, watch)
    });
    let r = caller.finish(r)?;
    let code = match r.status {
        OdeStatus::Success => 1,
        OdeStatus::Interrupted => 2,
        OdeStatus::TooManySteps => -2,
        OdeStatus::ErrorTest => -3,
        OdeStatus::Stiff => -4,
        _ => -1,
    };
    Ok((r.t, to_python(py, r.y)?, code))
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_integrate_ode")?;
    m.add_function(wrap_pyfunction!(odeint, &m)?)?;
    m.add_function(wrap_pyfunction!(dopri, &m)?)?;
    m.add_class::<Multistep>()?;
    Ok(m)
}
