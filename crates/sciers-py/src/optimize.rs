//! `sciers._sciers._optimize`: what `sciers/optimize.py` calls. Results are dicts.

use numers::Array;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use sciers::optimize::{
    self, Bounds, Bracket, Constraint, Derivative, Differences, FinalJacobian, Hessian,
    HybridOptions, JacobianMatrix, LevenbergOptions, LimitedMemory, LinearLeastSquares, LinearLsmr,
    LinearMethod, LinearOptions, Loss, LsmrOptions, Minimum, NelderMead, NewtonCg, PowellOptions,
    QuasiNewton, Root, RootOptions, RootStatus, ScalarMinimum, Scale, Scheme, SequentialOptions,
    Status, TrustJacobian, TrustOptions, TrustSolver,
};

use crate::bridge::{Arg, to_python};
use crate::caller::Caller;
use crate::error::to_py;
use crate::sparse::{Matrix, arrays};
use crate::sparse_iterative::Operator;

/// Finite differences: `(scheme, absolute steps, relative steps)`.
pub(crate) type Steps = (String, Option<Vec<f64>>, Option<Vec<f64>>);

pub(crate) fn differences((scheme, abs_step, rel_step): Steps) -> PyResult<Differences> {
    Ok(Differences {
        scheme: match scheme.as_str() {
            "2-point" => Scheme::TwoPoint,
            "3-point" => Scheme::ThreePoint,
            _ => return Err(PyValueError::new_err(format!("Unknown method '{scheme}'."))),
        },
        abs_step,
        rel_step,
    })
}

type Limits = Option<(Vec<f64>, Vec<f64>)>;

fn bounds(limits: Limits) -> Option<Bounds> {
    limits.map(|(lower, upper)| Bounds { lower, upper })
}

/// Runs `$call` with `$d` as the derivative: the function `$jac`, or the differences `$steps`.
macro_rules! with_derivative {
    ($caller:ident, $jac:expr, $steps:expr, $d:ident => $call:expr) => {
        match $jac {
            Some(jac) => {
                let mut jac = |x: &Array| $caller.vector(&jac, x);
                let $d = Derivative::Exact(&mut jac);
                $call
            }
            None => {
                let $d = Derivative::Approx(differences($steps)?);
                $call
            }
        }
    };
}

/// Runs `$call` with `$c` as the callback.
macro_rules! with_callback {
    ($caller:ident, $callback:expr, $c:ident => $call:expr) => {
        match $callback {
            Some(f) => {
                let mut f = |x: &Array, y: f64| $caller.stop(&f, x, y);
                let $c: Option<optimize::Callback<'_>> = Some(&mut f);
                $call
            }
            None => {
                let $c: Option<optimize::Callback<'_>> = None;
                $call
            }
        }
    };
}

pub(crate) type Dict<'py> = PyResult<Bound<'py, PyDict>>;

pub(crate) fn minimum(py: Python<'_>, m: Minimum) -> Dict<'_> {
    let d = PyDict::new(py);
    let status = match m.status {
        Status::Converged => "converged",
        Status::SmallDecrease => "small decrease",
        Status::MaxIterations => "maxiter",
        Status::MaxEvaluations => "maxfev",
        Status::PrecisionLoss => "precision",
        Status::NotANumber => "nan",
        Status::Stopped => "stopped",
        Status::OutOfBounds => "out of bounds",
        Status::NotConvex => "not convex",
    };
    d.set_item("status", status)?;
    d.set_item("x", to_python(py, m.x)?)?;
    d.set_item("fun", m.fun)?;
    d.set_item("nit", m.nit)?;
    d.set_item("nfev", m.nfev)?;
    d.set_item("njev", m.njev)?;
    if let Some(jac) = m.jac {
        d.set_item("jac", to_python(py, jac)?)?;
    }
    if let Some(h) = m.hess_inv {
        d.set_item("hess_inv", to_python(py, h)?)?;
    }
    if let Some((s, y)) = m.corrections {
        d.set_item("corrections", (to_python(py, s)?, to_python(py, y)?))?;
    }
    if let Some((x, f)) = m.simplex {
        d.set_item("final_simplex", (to_python(py, x)?, to_python(py, f)?))?;
    }
    if let Some(hess) = m.hess {
        d.set_item("hess", to_python(py, hess)?)?;
    }
    if let Some(directions) = m.directions {
        d.set_item("direc", to_python(py, directions)?)?;
    }
    Ok(d)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn powell<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x0: Arg,
    limits: Limits,
    callback: Option<Bound<'py, PyAny>>,
    xtol: f64,
    ftol: f64,
    maxiter: Option<usize>,
    maxfev: Option<usize>,
    directions: Option<Arg>,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let options = PowellOptions {
        xtol,
        ftol,
        maxiter,
        maxfev,
        directions: directions.map(|d| d.0),
        bounds: bounds(limits),
    };
    let mut f = |x: &Array| caller.scalar(&f, x);
    let r = with_callback!(caller, callback, c => {
        optimize::powell(&mut f, &x0.0, options, c)
    });
    minimum(py, caller.finish(r)?)
}

/// `hessian` is a kind, and the function for the kinds `matrix` and `product`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn newton_cg<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x0: Arg,
    jac: Option<Bound<'py, PyAny>>,
    steps: Steps,
    hessian: (String, Option<Bound<'py, PyAny>>),
    eps: f64,
    callback: Option<Bound<'py, PyAny>>,
    xtol: f64,
    maxiter: Option<usize>,
    c1: f64,
    c2: f64,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let options = NewtonCg {
        xtol,
        maxiter,
        c1,
        c2,
    };
    let (kind, h) = hessian;
    // The kinds without a function never call this.
    let h = h.unwrap_or_else(|| py.None().into_bound(py));
    let mut matrix = |x: &Array| caller.vector(&h, x);
    let mut product = |x: &Array, p: &Array| caller.product(&h, x, p);
    let mut strategy = crate::optimize_trust::Strategy {
        caller: &caller,
        object: h.clone(),
    };
    let hessian = match kind.as_str() {
        "update" => Hessian::Update(&mut strategy),
        "matrix" => Hessian::Matrix(&mut matrix),
        "product" => Hessian::Product(&mut product),
        "forward" => Hessian::Forward(eps),
        _ => Hessian::Along(differences((kind, None, None))?.scheme),
    };
    let mut f = |x: &Array| caller.scalar(&f, x);
    let r = with_callback!(caller, callback, c => {
        with_derivative!(caller, jac, steps, d => {
            optimize::newton_cg(&mut f, &x0.0, d, hessian, options, c)
        })
    });
    let m = caller.finish(r)?;
    let nhev = m.nhev;
    let d = minimum(py, m)?;
    d.set_item("nhev", nhev)?;
    Ok(d)
}

/// Whether the values must be 0, the function and its Jacobian.
type ConstraintArg<'py> = (bool, Bound<'py, PyAny>, Option<Bound<'py, PyAny>>);

/// A function of a point as the core takes it.
type Values<'a> = Box<dyn FnMut(&Array) -> numers::Result<Array> + 'a>;

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn slsqp<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x0: Arg,
    jac: Option<Bound<'py, PyAny>>,
    steps: Steps,
    constraints: Vec<ConstraintArg<'py>>,
    limits: Limits,
    callback: Option<Bound<'py, PyAny>>,
    ftol: f64,
    maxiter: usize,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let options = SequentialOptions {
        ftol,
        maxiter,
        bounds: bounds(limits),
    };
    let how = differences(steps.clone())?;
    let call = |f: Bound<'py, PyAny>| -> Values<'_> {
        let caller = &caller;
        Box::new(move |x| caller.vector(&f, x))
    };
    let mut functions: Vec<(bool, Values<'_>, Option<Values<'_>>)> = constraints
        .into_iter()
        .map(|(equality, f, jac)| (equality, call(f), jac.map(call)))
        .collect();
    let constraints = functions
        .iter_mut()
        .map(|(equality, f, jac)| Constraint {
            equality: *equality,
            fun: f.as_mut(),
            jacobian: match jac {
                Some(jac) => Derivative::Exact(jac.as_mut()),
                None => Derivative::Approx(how.clone()),
            },
        })
        .collect();
    let mut f = |x: &Array| caller.scalar(&f, x);
    let r = with_callback!(caller, callback, c => {
        with_derivative!(caller, jac, steps, d => {
            optimize::slsqp(&mut f, &x0.0, d, constraints, options, c)
        })
    });
    drop(functions);
    let m = caller.finish(r)?;
    let d = PyDict::new(py);
    d.set_item("x", to_python(py, m.x)?)?;
    d.set_item("fun", m.fun)?;
    d.set_item("jac", to_python(py, m.jac)?)?;
    d.set_item("nit", m.nit)?;
    d.set_item("nfev", m.nfev)?;
    d.set_item("njev", m.njev)?;
    d.set_item("multipliers", to_python(py, m.multipliers)?)?;
    d.set_item("status", m.status as i32)?;
    Ok(d)
}

#[pyfunction]
fn nnls<'py>(
    py: Python<'py>,
    a: Arg,
    b: Arg,
    maxiter: Option<usize>,
) -> PyResult<(Bound<'py, PyAny>, f64)> {
    let (x, norm) = optimize::nnls(&a.0, &b.0, maxiter).map_err(|e| to_py(py, e))?;
    Ok((to_python(py, x)?, norm))
}

fn linear_result<U>(py: Python<'_>, l: LinearLeastSquares<U>) -> Dict<'_> {
    let d = PyDict::new(py);
    d.set_item("x", to_python(py, l.x)?)?;
    d.set_item("fun", to_python(py, l.fun)?)?;
    d.set_item("cost", l.cost)?;
    d.set_item("optimality", l.optimality)?;
    let n = l.active_mask.len();
    let mask = Array::from_vec(l.active_mask, &[n]).map_err(|e| to_py(py, e))?;
    d.set_item("active_mask", to_python(py, mask)?)?;
    d.set_item("nit", l.nit)?;
    d.set_item("status", l.status)?;
    d.set_item("initial_cost", l.initial_cost)?;
    Ok(d)
}

/// `lsmr` is `(tol, auto, maxiter)` where `a` is an operator that LSMR solves with.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lsq_linear<'py>(
    py: Python<'py>,
    a: Bound<'py, PyAny>,
    b: Arg,
    lower: Vec<f64>,
    upper: Vec<f64>,
    active_set: bool,
    tol: f64,
    max_iter: Option<usize>,
    lsmr: Option<(Option<f64>, bool, Option<usize>)>,
) -> Dict<'py> {
    let options = LinearOptions {
        method: match active_set {
            true => LinearMethod::ActiveSet,
            false => LinearMethod::Interior,
        },
        tol,
        max_iter,
    };
    let bounds = Bounds { lower, upper };
    if let Some((tol, auto, maxiter)) = lsmr {
        let how = LinearLsmr { tol, auto, maxiter };
        let caller = Caller::new(py);
        let l = {
            let a = Operator::new(&a, &caller)?;
            optimize::lsq_linear_lsmr(&a, &b.0, bounds, options, how)
        };
        let l = caller.finish(l)?;
        let u = l.unbounded.clone();
        let d = linear_result(py, l)?;
        let x = to_python(py, u.x)?;
        let norms = (u.r1norm, u.arnorm, u.anorm, u.acond, u.xnorm);
        let (r, ar, an, cond, xn) = norms;
        d.set_item("unbounded_sol", (x, u.istop, u.itn, r, ar, an, cond, xn))?;
        return Ok(d);
    }
    let a = a.extract::<Arg>()?;
    let r = optimize::lsq_linear(&a.0, &b.0, bounds, options);
    let l = r.map_err(|e| to_py(py, e))?;
    let u = l.unbounded.clone();
    let d = linear_result(py, l)?;
    let residual: Vec<f64> = u.residual.into_iter().collect();
    let n = residual.len();
    let residual = Array::from_vec(residual, &[n]).map_err(|e| to_py(py, e))?;
    let residual = to_python(py, residual)?;
    let unbounded = (to_python(py, u.x)?, residual, u.rank, to_python(py, u.s)?);
    d.set_item("unbounded_sol", unbounded)?;
    Ok(d)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn nelder_mead<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x0: Arg,
    limits: Limits,
    callback: Option<Bound<'py, PyAny>>,
    xatol: f64,
    fatol: f64,
    maxiter: Option<usize>,
    maxfev: Option<usize>,
    adaptive: bool,
    simplex: Option<Arg>,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let options = NelderMead {
        xatol,
        fatol,
        maxiter,
        maxfev,
        adaptive,
        simplex: simplex.map(|s| s.0),
        bounds: bounds(limits),
    };
    let mut f = |x: &Array| caller.scalar(&f, x);
    let r = with_callback!(caller, callback, c => {
        optimize::nelder_mead(&mut f, &x0.0, options, c)
    });
    minimum(py, caller.finish(r)?)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn quasi_newton<'py>(
    py: Python<'py>,
    method: &str,
    f: Bound<'py, PyAny>,
    x0: Arg,
    jac: Option<Bound<'py, PyAny>>,
    steps: Steps,
    callback: Option<Bound<'py, PyAny>>,
    gtol: f64,
    norm: f64,
    maxiter: Option<usize>,
    c1: f64,
    c2: f64,
    xrtol: f64,
    hess_inv: Option<Arg>,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let options = QuasiNewton {
        gtol,
        norm,
        maxiter,
        c1,
        c2: Some(c2),
        xrtol,
        hess_inv: hess_inv.map(|h| h.0),
    };
    let solver = if method == "cg" {
        optimize::cg
    } else {
        optimize::bfgs
    };
    let mut f = |x: &Array| caller.scalar(&f, x);
    let r = with_callback!(caller, callback, c => {
        with_derivative!(caller, jac, steps, d => solver(&mut f, &x0.0, d, options, c))
    });
    minimum(py, caller.finish(r)?)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lbfgsb<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x0: Arg,
    jac: Option<Bound<'py, PyAny>>,
    steps: Steps,
    limits: Limits,
    callback: Option<Bound<'py, PyAny>>,
    maxcor: usize,
    ftol: f64,
    gtol: f64,
    maxfun: usize,
    maxiter: usize,
    maxls: usize,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let options = LimitedMemory {
        maxcor,
        ftol,
        gtol,
        maxfun,
        maxiter,
        maxls,
        bounds: bounds(limits),
    };
    let mut f = |x: &Array| caller.scalar(&f, x);
    let r = with_callback!(caller, callback, c => {
        with_derivative!(caller, jac, steps, d => {
            optimize::lbfgsb(&mut f, &x0.0, d, options, c)
        })
    });
    minimum(py, caller.finish(r)?)
}

/// Three points and the function there, as Python holds them.
type Points = ([f64; 3], [f64; 3], usize, bool);

#[pyfunction]
fn bracket<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    xa: f64,
    xb: f64,
    grow_limit: f64,
    maxiter: usize,
) -> PyResult<Points> {
    let caller = Caller::new(py);
    let mut f = |x| caller.number(&f, x);
    let r = optimize::bracket(&mut f, xa, xb, grow_limit, maxiter);
    let b = caller.finish(r)?;
    Ok((b.x, b.f, b.calls, b.valid))
}

/// `(x, fun, nit, nfev, success)`
type ScalarResult = (f64, f64, usize, usize, bool);

fn scalar_result(m: ScalarMinimum) -> ScalarResult {
    (m.x, m.fun, m.nit, m.nfev, m.success)
}

#[pyfunction]
fn minimize_bracketed<'py>(
    py: Python<'py>,
    method: &str,
    f: Bound<'py, PyAny>,
    points: Points,
    xtol: f64,
    maxiter: usize,
) -> PyResult<ScalarResult> {
    let caller = Caller::new(py);
    let (x, fx, calls, valid) = points;
    let mut f = |x| caller.number(&f, x);
    let b = Bracket {
        x,
        f: fx,
        calls,
        valid,
    };
    let r = match method {
        "golden" => optimize::golden(&mut f, &b, xtol, maxiter),
        _ => optimize::brent(&mut f, &b, xtol, maxiter),
    };
    caller.finish(r).map(scalar_result)
}

#[pyfunction]
fn minimize_bounded<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    lower: f64,
    upper: f64,
    xatol: f64,
    maxiter: usize,
) -> PyResult<ScalarResult> {
    let caller = Caller::new(py);
    let mut f = |x| caller.number(&f, x);
    let r = optimize::bounded(&mut f, lower, upper, xatol, maxiter);
    caller.finish(r).map(scalar_result)
}

/// `(root, iterations, function calls, status)`
type RootResult = (f64, usize, usize, &'static str);

fn root_result(r: Root) -> RootResult {
    let status = match r.status {
        RootStatus::Converged => "converged",
        RootStatus::MaxIterations => "maxiter",
        RootStatus::ZeroDerivative => "zero derivative",
        RootStatus::Flat => "flat",
    };
    (r.root, r.iterations, r.function_calls, status)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn root_between<'py>(
    py: Python<'py>,
    method: &str,
    f: Bound<'py, PyAny>,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
) -> PyResult<RootResult> {
    let caller = Caller::new(py);
    let mut f = |x| caller.number(&f, x);
    let options = RootOptions {
        xtol,
        rtol,
        maxiter,
    };
    let solver = match method {
        "bisect" => optimize::bisect,
        "ridder" => optimize::ridder,
        "brenth" => optimize::brenth,
        _ => optimize::brentq,
    };
    let r = solver(&mut f, a, b, options);
    caller.finish(r).map(root_result)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn root_near<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    fprime: Option<Bound<'py, PyAny>>,
    fprime2: Option<Bound<'py, PyAny>>,
    x0: f64,
    x1: Option<f64>,
    tol: f64,
    rtol: f64,
    maxiter: usize,
) -> PyResult<RootResult> {
    let caller = Caller::new(py);
    let options = RootOptions {
        xtol: tol,
        rtol,
        maxiter,
    };
    let mut f = |x| caller.number(&f, x);
    let r = match (fprime, fprime2) {
        (None, _) => optimize::secant(&mut f, x0, x1, options),
        (Some(d), None) => {
            optimize::newton(&mut f, &mut |x| caller.number(&d, x), None, x0, options)
        }
        (Some(d), Some(d2)) => {
            let mut second = |x| caller.number(&d2, x);
            let mut d = |x| caller.number(&d, x);
            optimize::newton(&mut f, &mut d, Some(&mut second), x0, options)
        }
    };
    caller.finish(r).map(root_result)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn hybrid<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x0: Arg,
    jac: Option<Bound<'py, PyAny>>,
    xtol: f64,
    maxfev: Option<usize>,
    epsfcn: f64,
    factor: f64,
    diag: Option<Vec<f64>>,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let options = HybridOptions {
        xtol,
        maxfev,
        epsfcn,
        factor,
        diag,
    };
    let exact = jac.is_some();
    let mut f = |x: &Array| caller.vector(&f, x);
    let steps = ("2-point".into(), None, None);
    let r = with_derivative!(caller, jac, steps, d => {
        optimize::hybrid(&mut f, &x0.0, d, options)
    });
    let h = caller.finish(r)?;
    let d = PyDict::new(py);
    d.set_item("x", to_python(py, h.x)?)?;
    d.set_item("status", h.info)?;
    d.set_item("nfev", h.nfev)?;
    if exact {
        d.set_item("njev", h.njev)?;
    }
    d.set_item("fjac", to_python(py, h.fjac)?)?;
    d.set_item("r", to_python(py, h.r)?)?;
    d.set_item("qtf", to_python(py, h.qtf)?)?;
    d.set_item("fun", to_python(py, h.fun)?)?;
    Ok(d)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn levenberg<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x0: Arg,
    jac: Option<Bound<'py, PyAny>>,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    maxfev: Option<usize>,
    epsfcn: f64,
    factor: f64,
    diag: Option<Vec<f64>>,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let options = LevenbergOptions {
        ftol,
        xtol,
        gtol,
        maxfev,
        epsfcn,
        factor,
        diag,
    };
    let exact = jac.is_some();
    let mut f = |x: &Array| caller.vector(&f, x);
    let steps = ("2-point".into(), None, None);
    let r = with_derivative!(caller, jac, steps, d => {
        optimize::levenberg(&mut f, &x0.0, d, options)
    });
    let l = caller.finish(r)?;
    let d = PyDict::new(py);
    d.set_item("x", to_python(py, l.x)?)?;
    d.set_item("cov_x", l.cov_x.map(|c| to_python(py, c)).transpose()?)?;
    d.set_item("info", l.info)?;
    d.set_item("fvec", to_python(py, l.fun)?)?;
    d.set_item("nfev", l.nfev)?;
    if exact {
        d.set_item("njev", l.njev)?;
    }
    d.set_item("fjac", to_python(py, l.fjac)?)?;
    let order: Vec<i32> = l.ipvt.iter().map(|&i| i as i32).collect();
    let n = order.len();
    let order = Array::from_vec(order, &[n]).map_err(|e| to_py(py, e))?;
    d.set_item("ipvt", to_python(py, order)?)?;
    d.set_item("qtf", to_python(py, l.qtf)?)?;
    Ok(d)
}

/// A name of a loss, or a function.
#[derive(FromPyObject)]
enum LossArg<'py> {
    Name(String),
    Function(Bound<'py, PyAny>),
}

/// The options of LSMR inside `trf`, as Python passes them.
#[derive(FromPyObject)]
struct Lsmr(f64, f64, f64, f64, Option<usize>, Option<Arg>, bool);

impl Lsmr {
    fn options(self) -> LsmrOptions {
        let Lsmr(damp, atol, btol, conlim, maxiter, x0, regularize) = self;
        LsmrOptions {
            damp,
            atol,
            btol,
            conlim,
            maxiter,
            x0: x0.map(|x| x.0),
            regularize,
        }
    }
}

/// `jac(x)`: the arrays of a CSR matrix, an operator or a dense array.
fn jacobian_at<'c, 'py: 'c>(
    py: Python<'py>,
    caller: &'c Caller<'py>,
    jac: &Bound<'py, PyAny>,
    x: &Array,
) -> PyResult<JacobianMatrix<'c>> {
    matrix_of(caller, jac.call1((to_python(py, x.clone())?,))?)
}

/// A matrix that a function gave.
pub(crate) fn matrix_of<'c, 'py: 'c>(
    caller: &'c Caller<'py>,
    j: Bound<'py, PyAny>,
) -> PyResult<JacobianMatrix<'c>> {
    Ok(if j.cast::<PyTuple>().is_ok() {
        JacobianMatrix::Sparse(j.extract::<Matrix>()?.0)
    } else if j.hasattr("matvec")? {
        JacobianMatrix::Operator(Box::new(Operator::new(&j, caller)?))
    } else {
        JacobianMatrix::Dense(j.extract::<Arg>()?.0)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn trf<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x0: Arg,
    jac: Option<Bound<'py, PyAny>>,
    steps: Steps,
    sparsity: Option<Matrix>,
    limits: Limits,
    loss: LossArg<'py>,
    f_scale: f64,
    x_scale: Option<Vec<f64>>,
    jac_scale: bool,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
    callback: Option<Bound<'py, PyAny>>,
    solver: Option<&str>,
    lsmr: Lsmr,
    dogbox: bool,
) -> Dict<'py> {
    let caller = Caller::new(py);
    let options = TrustOptions {
        ftol,
        xtol,
        gtol,
        max_nfev,
        x_scale: match jac_scale {
            true => Some(Scale::Jacobian),
            false => x_scale.map(Scale::Values),
        },
        f_scale,
        bounds: bounds(limits),
        solver: solver.map(|s| match s {
            "exact" => TrustSolver::Exact,
            _ => TrustSolver::Lsmr,
        }),
        lsmr: lsmr.options(),
    };
    let mut f = |x: &Array| caller.vector(&f, x);
    let mut custom = |z: &Array| match &loss {
        LossArg::Function(l) => caller.vector(l, z),
        LossArg::Name(_) => unreachable!("a name is no function"),
    };
    let loss = match &loss {
        LossArg::Function(_) => Loss::Custom(&mut custom),
        LossArg::Name(name) => match name.as_str() {
            "linear" => Loss::Linear,
            "soft_l1" => Loss::SoftL1,
            "huber" => Loss::Huber,
            "cauchy" => Loss::Cauchy,
            "arctan" => Loss::Arctan,
            _ => return Err(PyValueError::new_err(format!("Unknown loss '{name}'."))),
        },
    };
    let r = {
        let mut function = |x: &Array| {
            let jac = jac.as_ref().expect("there is a function");
            caller.keep(jacobian_at(py, &caller, jac, x))
        };
        let source = match (&jac, &sparsity) {
            (Some(_), _) => TrustJacobian::Function(&mut function),
            (None, Some(s)) => TrustJacobian::Sparsity(differences(steps)?, &s.0),
            (None, None) => Derivative::Approx(differences(steps)?).into(),
        };
        with_callback!(caller, callback, c => {
            if dogbox {
                optimize::dogbox(&mut f, &x0.0, source, loss, options, c)
            } else {
                optimize::trf(&mut f, &x0.0, source, loss, options, c)
            }
        })
    };
    let l = caller.finish(r)?;
    let d = PyDict::new(py);
    d.set_item("x", to_python(py, l.x)?)?;
    d.set_item("cost", l.cost)?;
    d.set_item("fun", to_python(py, l.fun)?)?;
    match l.jac {
        FinalJacobian::Dense(j) => d.set_item("jac", to_python(py, j)?)?,
        FinalJacobian::Sparse(j) => {
            let shape = j.shape();
            let (p, j, x) = arrays(py, j)?;
            d.set_item("jac", (shape, p, j, x))?;
        }
        FinalJacobian::Operator(w) => {
            d.set_item("jac", py.None())?;
            d.set_item("weights", w.map(|w| to_python(py, w)).transpose()?)?;
        }
    }
    d.set_item("grad", to_python(py, l.grad)?)?;
    d.set_item("optimality", l.optimality)?;
    let n = l.active_mask.len();
    let mask = Array::from_vec(l.active_mask, &[n]).map_err(|e| to_py(py, e))?;
    d.set_item("active_mask", to_python(py, mask)?)?;
    d.set_item("nfev", l.nfev)?;
    d.set_item("njev", l.njev)?;
    d.set_item("status", l.status)?;
    Ok(d)
}

#[pyfunction]
fn approx_derivative<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x: Arg,
    steps: Steps,
    limits: Limits,
) -> PyResult<Bound<'py, PyAny>> {
    let caller = Caller::new(py);
    let how = differences(steps)?;
    let limits = bounds(limits);
    let mut f = |x: &Array| caller.vector(&f, x);
    let r = optimize::approx_derivative(&mut f, &x.0, &how, limits.as_ref());
    to_python(py, caller.finish(r)?)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_optimize")?;
    m.add_function(wrap_pyfunction!(nelder_mead, &m)?)?;
    m.add_function(wrap_pyfunction!(quasi_newton, &m)?)?;
    m.add_function(wrap_pyfunction!(lbfgsb, &m)?)?;
    m.add_function(wrap_pyfunction!(powell, &m)?)?;
    m.add_function(wrap_pyfunction!(newton_cg, &m)?)?;
    m.add_function(wrap_pyfunction!(slsqp, &m)?)?;
    m.add_function(wrap_pyfunction!(nnls, &m)?)?;
    m.add_function(wrap_pyfunction!(lsq_linear, &m)?)?;
    m.add_function(wrap_pyfunction!(bracket, &m)?)?;
    m.add_function(wrap_pyfunction!(minimize_bracketed, &m)?)?;
    m.add_function(wrap_pyfunction!(minimize_bounded, &m)?)?;
    m.add_function(wrap_pyfunction!(root_between, &m)?)?;
    m.add_function(wrap_pyfunction!(root_near, &m)?)?;
    m.add_function(wrap_pyfunction!(hybrid, &m)?)?;
    m.add_function(wrap_pyfunction!(levenberg, &m)?)?;
    m.add_function(wrap_pyfunction!(trf, &m)?)?;
    m.add_function(wrap_pyfunction!(approx_derivative, &m)?)?;
    crate::optimize_linear::add(&m)?;
    crate::optimize_trust::add(&m)?;
    crate::optimize_free::add(&m)?;
    crate::optimize_roots::add(&m)?;
    crate::optimize_global::add(&m)?;
    Ok(m)
}
