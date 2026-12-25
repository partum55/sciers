//! Roots of systems, of many numbers at once and in brackets, for `sciers/optimize`.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict};
use sciers::optimize::{
    self, Broyden, Jacobian, Krylov, KrylovMethod, KrylovOptions, Mixing, NonlinOptions,
    NonlinSearch, NonlinStatus, Reduction, RootOptions, RootStatus, SpectralOptions,
    SpectralSearch, VectorFn,
};

use crate::bridge::{Arg, to_python};
use crate::caller::{Caller, to_number};
use crate::optimize::Dict;
use crate::sparse_iterative::Operator;

enum Kind {
    Broyden(Box<Broyden>),
    Krylov(Box<Krylov>),
}

/// The state of a Jacobian approximation.
#[pyclass(name = "Approximation", unsendable)]
struct Approximation(Kind);

#[pyfunction]
#[pyo3(signature = (kind, alpha=None, reduction="restart", to_retain=None, max_rank=None, w0=0.01, m=5, alpha_max=1.0))]
#[allow(clippy::too_many_arguments)]
fn broyden(
    kind: &str,
    alpha: Option<f64>,
    reduction: &str,
    to_retain: Option<usize>,
    max_rank: Option<usize>,
    w0: f64,
    m: usize,
    alpha_max: f64,
) -> PyResult<Approximation> {
    let reduction = match reduction {
        "restart" => Reduction::Restart,
        "simple" => Reduction::Simple,
        "svd" => Reduction::Svd { to_retain },
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown rank reduction method '{other}'"
            )));
        }
    };
    let kind = match kind {
        "first" => Mixing::First {
            alpha,
            reduction,
            max_rank,
        },
        "second" => Mixing::Second {
            alpha,
            reduction,
            max_rank,
        },
        "anderson" => Mixing::Anderson { alpha, w0, m },
        "diagonal" => Mixing::Diagonal { alpha },
        "linear" => Mixing::Linear { alpha },
        _ => Mixing::Exciting { alpha, alpha_max },
    };
    Ok(Approximation(Kind::Broyden(Box::new(Broyden::new(kind)))))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn krylov(
    rdiff: Option<f64>,
    method: &str,
    inner_maxiter: usize,
    inner_m: usize,
    outer_k: usize,
    rtol: Option<f64>,
    atol: f64,
) -> PyResult<Approximation> {
    let method = match method {
        "lgmres" => KrylovMethod::Lgmres,
        "gmres" => KrylovMethod::Gmres,
        "bicgstab" => KrylovMethod::Bicgstab,
        "cgs" => KrylovMethod::Cgs,
        "minres" => KrylovMethod::Minres,
        _ => KrylovMethod::Tfqmr,
    };
    Ok(Approximation(Kind::Krylov(Box::new(Krylov::new(
        KrylovOptions {
            rdiff,
            method,
            inner_maxiter,
            inner_m,
            outer_k,
            rtol,
            atol,
        },
    )))))
}

/// A function that Broyden's matrices never call.
fn unused(_: &Array) -> numers::Result<Array> {
    Err(numers::Error::Runtime("no function".into()))
}

#[pymethods]
impl Approximation {
    fn setup(&mut self, py: Python<'_>, x: Arg, f: Arg) -> PyResult<()> {
        let caller = Caller::new(py);
        let r = match &mut self.0 {
            Kind::Broyden(b) => b.setup(&x.0, &f.0, &mut unused),
            Kind::Krylov(k) => k.begin(&x.0, &f.0),
        };
        caller.finish(r)
    }

    fn update(&mut self, py: Python<'_>, x: Arg, f: Arg) -> PyResult<()> {
        let caller = Caller::new(py);
        let r = match &mut self.0 {
            Kind::Broyden(b) => b.update(&x.0, &f.0, &mut unused),
            Kind::Krylov(k) => k.go(&x.0, &f.0),
        };
        caller.finish(r)
    }

    /// `J^-1 v`, or `J^-H v`; `fun` and `m` are for the Krylov method.
    #[pyo3(signature = (v, adjoint=false, tol=0.0, fun=None, m=None))]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        v: Arg,
        adjoint: bool,
        tol: f64,
        fun: Option<Bound<'py, PyAny>>,
        m: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let caller = Caller::new(py);
        let out = match &mut self.0 {
            Kind::Broyden(b) => b.inverse_product(&v.0, adjoint),
            Kind::Krylov(k) => {
                let fun = fun.ok_or_else(|| PyValueError::new_err("no function"))?;
                let m = Operator::optional(m.as_ref(), &caller)?;
                let mut f = |x: &Array| caller.vector(&fun, x);
                k.solve_with(&v.0, tol, &mut f, crate::sparse_iterative::as_dyn(&m))
            }
        };
        let out = caller.finish(out)?;
        Ok(to_python(py, out)?.unbind())
    }

    /// `J v`, or `J^H v`.
    #[pyo3(signature = (v, adjoint=false, fun=None))]
    fn product<'py>(
        &mut self,
        py: Python<'py>,
        v: Arg,
        adjoint: bool,
        fun: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let caller = Caller::new(py);
        let out = match &mut self.0 {
            Kind::Broyden(b) => b.product(&v.0, adjoint),
            Kind::Krylov(k) => {
                let fun = fun.ok_or_else(|| PyValueError::new_err("no function"))?;
                let mut f = |x: &Array| caller.vector(&fun, x);
                k.product(&v.0, &mut f)
            }
        };
        let out = caller.finish(out)?;
        Ok(to_python(py, out)?.unbind())
    }

    fn to_dense(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let caller = Caller::new(py);
        let out = match &self.0 {
            Kind::Broyden(b) => caller.finish(b.to_dense())?,
            Kind::Krylov(_) => return Err(PyValueError::new_err("no dense matrix")),
        };
        Ok(to_python(py, out)?.unbind())
    }
}

/// A Python object with `setup`, `update` and `solve`.
struct Given<'a, 'py> {
    object: &'a Bound<'py, PyAny>,
    fun: &'a Bound<'py, PyAny>,
    caller: &'a Caller<'py>,
}

impl<'py> Given<'_, 'py> {
    fn array(&self, x: &Array) -> PyResult<Bound<'py, PyAny>> {
        to_python(self.object.py(), x.clone())
    }
}

impl Jacobian for Given<'_, '_> {
    fn setup(&mut self, x: &Array, f: &Array, _: VectorFn<'_>) -> numers::Result<()> {
        let call = || {
            self.object
                .call_method1("setup", (self.array(x)?, self.array(f)?, self.fun))?;
            Ok(())
        };
        self.caller.keep(call())
    }

    fn update(&mut self, x: &Array, f: &Array, _: VectorFn<'_>) -> numers::Result<()> {
        let call = || {
            self.object
                .call_method1("update", (self.array(x)?, self.array(f)?))?;
            Ok(())
        };
        self.caller.keep(call())
    }

    fn solve(&mut self, v: &Array, tol: f64, _: VectorFn<'_>) -> numers::Result<Array> {
        let call = || {
            let kwargs = PyDict::new(self.object.py());
            kwargs.set_item("tol", tol)?;
            let out = self
                .object
                .call_method("solve", (self.array(v)?,), Some(&kwargs))?;
            Ok(out.extract::<Arg>()?.0)
        };
        self.caller.keep(call())
    }
}

type Tolerances = [Option<f64>; 4];

/// `(x, f, nit, status)`; `step(x, f, s)` is called after each step.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn nonlin_solve<'py>(
    py: Python<'py>,
    fun: Bound<'py, PyAny>,
    x0: Arg,
    jacobian: Bound<'py, PyAny>,
    iter: Option<usize>,
    maxiter: Option<usize>,
    tolerances: Tolerances,
    tol_norm: Option<Bound<'py, PyAny>>,
    line_search: Option<&str>,
    step: Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, usize, &'static str)> {
    let [f_tol, f_rtol, x_tol, x_rtol] = tolerances;
    let caller = Caller::new(py);
    let mut f = |x: &Array| caller.vector(&fun, x);
    let mut given = Given {
        object: &jacobian,
        fun: &fun,
        caller: &caller,
    };
    let mut norm = |v: &Array| caller.scalar(tol_norm.as_ref().expect("given"), v);
    let mut after = |x: &Array, f: &Array, s: f64| {
        let call = || {
            py.check_signals()?;
            step.call1((to_python(py, x.clone())?, to_python(py, f.clone())?, s))?;
            Ok(())
        };
        caller.keep(call())
    };
    let options = NonlinOptions {
        iter,
        maxiter,
        f_tol,
        f_rtol,
        x_tol,
        x_rtol,
        tol_norm: tol_norm
            .is_some()
            .then_some(&mut norm as optimize::NormFn<'_>),
        line_search: match line_search {
            Some("armijo") => NonlinSearch::Armijo,
            Some("wolfe") => NonlinSearch::Wolfe,
            _ => NonlinSearch::Full,
        },
        callback: Some(&mut after),
    };
    let r = optimize::nonlin_solve(&mut f, &x0.0, &mut given, options);
    let r = caller.finish(r)?;
    let status = match r.status {
        NonlinStatus::Converged => "converged",
        NonlinStatus::Done => "done",
        NonlinStatus::MaxIterations => "maxiter",
    };
    Ok((to_python(py, r.x)?, to_python(py, r.fun)?, r.nit, status))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn df_sane<'py>(
    py: Python<'py>,
    fun: Bound<'py, PyAny>,
    x0: Vec<f64>,
    f0: Vec<f64>,
    f_tol: f64,
    f_abs_tol: f64,
    max_evaluations: usize,
    norm: Option<Bound<'py, PyAny>>,
    callback: Option<Bound<'py, PyAny>>,
    memory: usize,
    slack: Option<Bound<'py, PyAny>>,
    sigma_eps: f64,
    sigma_0: f64,
    cheng: bool,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let mut f = |x: &Array| {
        caller.keep(py.check_signals())?;
        caller.vector(&fun, x)
    };
    let mut size = |v: &Array| caller.scalar(norm.as_ref().expect("given"), v);
    let mut after = |x: &Array, f: &Array| {
        let call = || {
            let g = callback.as_ref().expect("given");
            g.call1((to_python(py, x.clone())?, to_python(py, f.clone())?))?;
            Ok(())
        };
        caller.keep(call())
    };
    let mut eta = |k: usize, x: &Array, f: &Array| {
        let call = || {
            let g = slack.as_ref().expect("given");
            to_number(&g.call1((k, to_python(py, x.clone())?, to_python(py, f.clone())?))?)
        };
        caller.keep(call())
    };
    let options = SpectralOptions {
        f_tol,
        f_abs_tol,
        max_evaluations,
        norm: norm.is_some().then_some(&mut size as optimize::NormFn<'_>),
        callback: callback
            .is_some()
            .then_some(&mut after as optimize::PointCallback<'_>),
        memory,
        slack: slack.is_some().then_some(&mut eta as optimize::SlackFn<'_>),
        sigma_eps,
        sigma_0,
        line_search: if cheng {
            SpectralSearch::Cheng
        } else {
            SpectralSearch::Cruz
        },
    };
    let r = optimize::df_sane(&mut f, &x0, &f0, options);
    let r = caller.finish(r)?;
    let d = PyDict::new(py);
    d.set_item(
        "x",
        to_python(py, Array::from_vec(r.x, &[x0.len()]).map_err(value)?)?,
    )?;
    d.set_item(
        "fun",
        to_python(py, Array::from_vec(r.fun, &[x0.len()]).map_err(value)?)?,
    )?;
    d.set_item("nit", r.nit)?;
    d.set_item("nfev", r.nfev)?;
    d.set_item("success", r.success)?;
    Ok(d)
}

fn value(e: numers::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

type Found = (f64, usize, usize, bool);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn toms748<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: f64,
    b: f64,
    k: usize,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
) -> PyResult<Found> {
    let caller = Caller::new(py);
    let mut f = |x| caller.number(&f, x);
    let options = RootOptions {
        xtol,
        rtol,
        maxiter,
    };
    let r = optimize::toms748(&mut f, a, b, k, options);
    let r = caller.finish(r)?;
    Ok((
        r.root,
        r.iterations,
        r.function_calls,
        r.status == RootStatus::Converged,
    ))
}

use numers::Complex;

fn complex(py: Python<'_>, f: &Bound<'_, PyAny>, x: Complex<f64>) -> PyResult<Complex<f64>> {
    let y = f.call1((PyComplex::from_doubles(py, x.re, x.im),))?;
    Ok(Complex {
        re: to_number(&y.getattr("real")?)?,
        im: to_number(&y.getattr("imag")?)?,
    })
}

/// `newton` for a complex root: `((re, im), iterations, calls, status)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn root_near_complex<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    fprime: Option<Bound<'py, PyAny>>,
    fprime2: Option<Bound<'py, PyAny>>,
    x0: (f64, f64),
    x1: Option<(f64, f64)>,
    tol: f64,
    rtol: f64,
    maxiter: usize,
) -> PyResult<((f64, f64), usize, usize, &'static str)> {
    let caller = Caller::new(py);
    let options = RootOptions {
        xtol: tol,
        rtol,
        maxiter,
    };
    let complex_of = |(re, im)| Complex { re, im };
    let x0 = complex_of(x0);
    let mut f = |x| caller.keep(complex(py, &f, x));
    let r = match fprime {
        None => optimize::secant_complex(&mut f, x0, x1.map(complex_of), options),
        Some(d) => {
            let mut d = |x| caller.keep(complex(py, &d, x));
            match fprime2 {
                None => optimize::newton_complex(&mut f, &mut d, None, x0, options),
                Some(d2) => {
                    let mut d2 = |x| caller.keep(complex(py, &d2, x));
                    optimize::newton_complex(&mut f, &mut d, Some(&mut d2), x0, options)
                }
            }
        }
    };
    let r = caller.finish(r)?;
    let status = match r.status {
        RootStatus::Converged => "converged",
        RootStatus::MaxIterations => "maxiter",
        RootStatus::ZeroDerivative => "zero derivative",
        RootStatus::Flat => "flat",
    };
    Ok((
        (r.root.re, r.root.im),
        r.iterations,
        r.function_calls,
        status,
    ))
}

type ArrayFound<'py> = (Bound<'py, PyAny>, Vec<bool>, Vec<bool>, Option<f64>);

/// `(x, failed, zero_derivative, spread)`
#[pyfunction]
fn newton_array<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    fprime: Option<Bound<'py, PyAny>>,
    fprime2: Option<Bound<'py, PyAny>>,
    x0: Arg,
    tol: f64,
    maxiter: usize,
) -> PyResult<ArrayFound<'py>> {
    let caller = Caller::new(py);
    let checked = |f: &Bound<'py, PyAny>, x: &Array| {
        caller.keep(py.check_signals())?;
        caller.vector(f, x)
    };
    let mut fun = |x: &Array| checked(&f, x);
    let mut first = fprime.as_ref().map(|d| move |x: &Array| checked(d, x));
    let mut second = fprime2.as_ref().map(|d| move |x: &Array| checked(d, x));
    let r = optimize::newton_array(
        &mut fun,
        first.as_mut().map(|f| f as VectorFn<'_>),
        second.as_mut().map(|f| f as VectorFn<'_>),
        &x0.0,
        tol,
        maxiter,
    );
    let r = caller.finish(r)?;
    Ok((to_python(py, r.x)?, r.failed, r.zero_derivative, r.spread))
}

#[pyfunction]
fn fixed_point<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x0: Arg,
    xtol: f64,
    maxiter: usize,
    accelerate: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let caller = Caller::new(py);
    let mut f = |x: &Array| {
        caller.keep(py.check_signals())?;
        caller.vector(&f, x)
    };
    let r = optimize::fixed_point(&mut f, &x0.0, xtol, maxiter, accelerate);
    to_python(py, caller.finish(r)?)
}

pub(crate) fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Approximation>()?;
    m.add_function(wrap_pyfunction!(broyden, m)?)?;
    m.add_function(wrap_pyfunction!(krylov, m)?)?;
    m.add_function(wrap_pyfunction!(nonlin_solve, m)?)?;
    m.add_function(wrap_pyfunction!(df_sane, m)?)?;
    m.add_function(wrap_pyfunction!(toms748, m)?)?;
    m.add_function(wrap_pyfunction!(root_near_complex, m)?)?;
    m.add_function(wrap_pyfunction!(newton_array, m)?)?;
    m.add_function(wrap_pyfunction!(fixed_point, m)?)?;
    Ok(())
}
