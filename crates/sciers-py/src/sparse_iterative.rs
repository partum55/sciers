//! `sciers._sciers._sparse_iterative`: what `sciers/sparse/linalg/_iterative.py` and
//! `_matfuncs.py` call.

use numers::{Array, Complex, DType, Result};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use sciers::sparse::Compressed;
use sciers::sparse::linalg::{self, IterOptions, Iterated, LinearOperator, Transposed};

use crate::bridge::{Arg, to_python};
use crate::caller::Caller;
use crate::sparse::Matrix;

type Object<'py> = PyResult<Bound<'py, PyAny>>;

/// A matrix or operator as Python passes it: the arrays of a CSR or CSC matrix with a flag
/// for the latter, a dense array, or an object with `matvec` and friends.
enum Operand<'py> {
    Sparse(Box<Compressed>, bool),
    Dense(Box<Array>),
    Python(Bound<'py, PyAny>),
}

impl<'py> Operand<'py> {
    fn new(a: &Bound<'py, PyAny>) -> PyResult<Self> {
        if a.cast::<PyTuple>().is_ok() {
            let (m, transposed): (Matrix, bool) = a.extract()?;
            return Ok(Operand::Sparse(Box::new(m.0), transposed));
        }
        Ok(match a.hasattr("matvec")? {
            true => Operand::Python(a.clone()),
            false => Operand::Dense(Box::new(a.extract::<Arg>()?.0)),
        })
    }
}

/// An [`Operand`] with what it takes to call Python.
///
/// ponytail: the GIL is held for a whole solve, so that one code path serves sparse, dense and
/// Python operators. Detach around the solves without Python in them if threads need it.
pub(crate) struct Operator<'c, 'py> {
    operand: Operand<'py>,
    shape: (usize, usize),
    dtype: DType,
    caller: &'c Caller<'py>,
    py: Python<'py>,
}

impl<'c, 'py> Operator<'c, 'py> {
    pub(crate) fn new(a: &Bound<'py, PyAny>, caller: &'c Caller<'py>) -> PyResult<Self> {
        let operand = Operand::new(a)?;
        let (shape, dtype) = match &operand {
            Operand::Sparse(m, false) => (m.shape(), m.data().dtype()),
            Operand::Sparse(m, true) => (Transposed(m).shape(), m.data().dtype()),
            Operand::Dense(a) => (LinearOperator::shape(&**a), a.dtype()),
            Operand::Python(o) => {
                let dtype = o.getattr("dtype")?;
                // An operator may leave its dtype open: then `b` decides.
                let dtype = match dtype.is_none() {
                    true => DType::F32,
                    false => {
                        let name: String = dtype.getattr("str")?.extract()?;
                        DType::parse(&name).unwrap_or(DType::F64)
                    }
                };
                (o.getattr("shape")?.extract()?, dtype)
            }
        };
        Ok(Operator {
            operand,
            shape,
            dtype,
            caller,
            py: a.py(),
        })
    }

    pub(crate) fn optional(
        a: Option<&Bound<'py, PyAny>>,
        caller: &'c Caller<'py>,
    ) -> PyResult<Option<Self>> {
        a.map(|a| Operator::new(a, caller)).transpose()
    }

    fn call(&self, o: &Bound<'py, PyAny>, names: [&str; 2], x: &Array) -> Result<Array> {
        let name = names[usize::from(x.ndim() > 1)];
        let call = || {
            let y = o.call_method1(name, (to_python(self.py, x.clone())?,))?;
            Ok(y.extract::<Arg>()?.0)
        };
        self.caller.keep(call())
    }

    fn product(&self, x: &Array, adjoint: bool) -> Result<Array> {
        // So that Ctrl-C ends a long solve.
        self.caller.keep(self.py.check_signals())?;
        match (&self.operand, adjoint) {
            (Operand::Sparse(m, false), false) => m.matmul_dense(x),
            (Operand::Sparse(m, false), true) => m.adjoint_matmul(x),
            (Operand::Sparse(m, true), false) => Transposed(m).matmul(x),
            (Operand::Sparse(m, true), true) => Transposed(m).adjoint_matmul(x),
            (Operand::Dense(a), false) => LinearOperator::matmul(&**a, x),
            (Operand::Dense(a), true) => a.adjoint_matmul(x),
            (Operand::Python(o), false) => self.call(o, ["matvec", "matmat"], x),
            (Operand::Python(o), true) => self.call(o, ["rmatvec", "rmatmat"], x),
        }
    }
}

impl LinearOperator for Operator<'_, '_> {
    fn shape(&self) -> (usize, usize) {
        self.shape
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn matmul(&self, x: &Array) -> Result<Array> {
        self.product(x, false)
    }

    fn adjoint_matmul(&self, x: &Array) -> Result<Array> {
        self.product(x, true)
    }

    fn norm1_shifted(&self, mu: Complex<f64>) -> Result<Option<f64>> {
        match &self.operand {
            Operand::Sparse(m, false) => m.norm1_shifted(mu),
            Operand::Sparse(m, true) => Transposed(m).norm1_shifted(mu),
            Operand::Dense(a) => a.norm1_shifted(mu),
            Operand::Python(_) => Ok(None),
        }
    }

    fn trace(&self) -> Result<Option<Complex<f64>>> {
        match &self.operand {
            Operand::Sparse(m, _) => m.trace(),
            Operand::Dense(a) => a.trace(),
            Operand::Python(_) => Ok(None),
        }
    }
}

pub(crate) fn as_dyn<'a>(a: &'a Option<Operator<'_, '_>>) -> Option<&'a dyn LinearOperator> {
    a.as_ref().map(|a| a as &dyn LinearOperator)
}

/// The Python function `f` of the solution, for the core.
fn callback<'a, 'py: 'a>(
    f: Option<Bound<'py, PyAny>>,
    caller: &'a Caller<'py>,
    py: Python<'py>,
) -> Option<impl FnMut(&Array) -> Result<()> + 'a> {
    f.map(|f| {
        move |x: &Array| caller.keep(to_python(py, x.clone()).and_then(|x| f.call1((x,)).map(drop)))
    })
}

/// `IterOptions` of the arguments that every solver has; `$callback` outlives them.
macro_rules! options {
    ($x0:ident, $rtol:ident, $atol:expr, $maxiter:ident, $m:ident, $callback:ident) => {
        IterOptions {
            x0: $x0.map(|x| x.0),
            rtol: $rtol,
            atol: $atol,
            maxiter: $maxiter,
            preconditioner: as_dyn(&$m),
            callback: $callback.as_mut().map(|f| f as linalg::Callback<'_>),
        }
    };
}

fn solution<'py>(py: Python<'py>, s: Iterated) -> PyResult<(Bound<'py, PyAny>, i64, usize)> {
    Ok((to_python(py, s.x)?, s.info, s.iterations))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn krylov<'py>(
    py: Python<'py>,
    kind: &str,
    a: Bound<'py, PyAny>,
    b: Arg,
    x0: Option<Arg>,
    rtol: f64,
    atol: f64,
    maxiter: Option<usize>,
    m: Option<Bound<'py, PyAny>>,
    report: Option<Bound<'py, PyAny>>,
    m2: Option<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, i64, usize)> {
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        let m = Operator::optional(m.as_ref(), &caller)?;
        let m2 = Operator::optional(m2.as_ref(), &caller)?;
        let mut report = callback(report, &caller, py);
        let o = options!(x0, rtol, atol, maxiter, m, report);
        match kind {
            "cg" => linalg::cg(&a, &b.0, o),
            "cgs" => linalg::cgs(&a, &b.0, o),
            "bicg" => linalg::bicg(&a, &b.0, o),
            "bicgstab" => linalg::bicgstab(&a, &b.0, o),
            "tfqmr" => linalg::tfqmr(&a, &b.0, o),
            _ => linalg::qmr(&a, &b.0, as_dyn(&m2), o),
        }
    };
    solution(py, caller.finish(found)?)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gmres<'py>(
    py: Python<'py>,
    a: Bound<'py, PyAny>,
    b: Arg,
    x0: Option<Arg>,
    rtol: f64,
    atol: f64,
    restart: Option<usize>,
    maxiter: Option<usize>,
    m: Option<Bound<'py, PyAny>>,
    report: Option<Bound<'py, PyAny>>,
    residual: Option<Bound<'py, PyAny>>,
    count_inner: bool,
) -> PyResult<(Bound<'py, PyAny>, i64)> {
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        let m = Operator::optional(m.as_ref(), &caller)?;
        let mut report = callback(report, &caller, py);
        let mut residual = residual.map(|f| {
            let caller = &caller;
            move |r: f64| caller.keep(f.call1((r,)).map(drop))
        });
        let own = linalg::GmresOptions {
            restart,
            count_inner,
            residual: residual
                .as_mut()
                .map(|f| f as &mut dyn FnMut(f64) -> Result<()>),
        };
        linalg::gmres(&a, &b.0, options!(x0, rtol, atol, maxiter, m, report), own)
    };
    let (x, info, _) = solution(py, caller.finish(found)?)?;
    Ok((x, info))
}

type Pairs<'py> = Vec<(Bound<'py, PyAny>, Option<Bound<'py, PyAny>>)>;

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lgmres<'py>(
    py: Python<'py>,
    a: Bound<'py, PyAny>,
    b: Arg,
    x0: Option<Arg>,
    rtol: f64,
    atol: f64,
    maxiter: Option<usize>,
    m: Option<Bound<'py, PyAny>>,
    report: Option<Bound<'py, PyAny>>,
    inner_m: usize,
    outer_k: usize,
    outer_v: Vec<(Arg, Option<Arg>)>,
    store_outer_av: bool,
    prepend_outer_v: bool,
) -> PyResult<(Bound<'py, PyAny>, i64, Pairs<'py>)> {
    let mut kept: Vec<_> = outer_v
        .into_iter()
        .map(|(v, av)| (v.0, av.map(|w| w.0)))
        .collect();
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        let m = Operator::optional(m.as_ref(), &caller)?;
        let mut report = callback(report, &caller, py);
        let own = linalg::LgmresOptions {
            inner_m,
            outer_k,
            outer_v: &mut kept,
            store_outer_av,
            prepend_outer_v,
        };
        linalg::lgmres(&a, &b.0, options!(x0, rtol, atol, maxiter, m, report), own)
    };
    let (x, info, _) = solution(py, caller.finish(found)?)?;
    // Vectors that were not replaced are copied, so that every one is a fresh array.
    let fresh = |v: Array| to_python(py, v.copy(numers::Order::C));
    let kept = kept
        .into_iter()
        .map(|(v, av)| Ok((fresh(v)?, av.map(fresh).transpose()?)))
        .collect::<PyResult<_>>()?;
    Ok((x, info, kept))
}

type Vectors<'py> = Vec<(Option<Bound<'py, PyAny>>, Bound<'py, PyAny>)>;

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gcrotmk<'py>(
    py: Python<'py>,
    a: Bound<'py, PyAny>,
    b: Arg,
    x0: Option<Arg>,
    rtol: f64,
    atol: f64,
    maxiter: Option<usize>,
    m: Option<Bound<'py, PyAny>>,
    report: Option<Bound<'py, PyAny>>,
    inner: usize,
    k: usize,
    cu: Vec<(Option<Arg>, Arg)>,
    discard_c: bool,
    smallest: bool,
) -> PyResult<(Bound<'py, PyAny>, i64, Vectors<'py>)> {
    let mut kept: Vec<_> = cu.into_iter().map(|(c, u)| (c.map(|c| c.0), u.0)).collect();
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        let m = Operator::optional(m.as_ref(), &caller)?;
        let mut report = callback(report, &caller, py);
        let own = linalg::GcrotOptions {
            m: inner,
            k,
            cu: &mut kept,
            discard_c,
            truncate: match smallest {
                true => linalg::Truncate::Smallest,
                false => linalg::Truncate::Oldest,
            },
        };
        linalg::gcrotmk(&a, &b.0, options!(x0, rtol, atol, maxiter, m, report), own)
    };
    let (x, info, _) = solution(py, caller.finish(found)?)?;
    let fresh = |v: Array| to_python(py, v.copy(numers::Order::C));
    let kept = kept
        .into_iter()
        .map(|(c, u)| Ok((c.map(fresh).transpose()?, fresh(u)?)))
        .collect::<PyResult<_>>()?;
    Ok((x, info, kept))
}

/// Calls the Python function `f(itn, x0, numbers)`.
#[allow(clippy::type_complexity)]
fn monitor<'a, 'py: 'a>(
    f: Option<Bound<'py, PyAny>>,
    caller: &'a Caller<'py>,
    py: Python<'py>,
) -> Option<impl FnMut(usize, Complex<f64>, &[f64]) -> Result<()> + 'a> {
    f.map(|f| {
        move |itn: usize, first: Complex<f64>, numbers: &[f64]| {
            let first = pyo3::types::PyComplex::from_doubles(py, first.re, first.im);
            caller.keep(f.call1((itn, first, numbers.to_vec())).map(drop))
        }
    })
}

type Minres<'py> = (Bound<'py, PyAny>, i64, Option<i32>, [f64; 6]);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn minres<'py>(
    py: Python<'py>,
    a: Bound<'py, PyAny>,
    b: Arg,
    x0: Option<Arg>,
    rtol: f64,
    shift: f64,
    maxiter: Option<usize>,
    m: Option<Bound<'py, PyAny>>,
    report: Option<Bound<'py, PyAny>>,
    check: bool,
    show: Option<Bound<'py, PyAny>>,
) -> PyResult<Minres<'py>> {
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        let m = Operator::optional(m.as_ref(), &caller)?;
        let mut report = callback(report, &caller, py);
        let mut show = monitor(show, &caller, py);
        let own = linalg::MinresOptions {
            shift,
            check,
            monitor: show.as_mut().map(|f| f as linalg::Monitor<'_>),
        };
        linalg::minres(&a, &b.0, options!(x0, rtol, 0.0, maxiter, m, report), own)
    };
    let s = caller.finish(found)?;
    Ok((to_python(py, s.x)?, s.info, s.istop, s.stats))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lsq<'py>(
    py: Python<'py>,
    kind: &str,
    a: Bound<'py, PyAny>,
    b: Arg,
    damp: f64,
    atol: f64,
    btol: f64,
    conlim: f64,
    maxiter: usize,
    x0: Option<Arg>,
    calc_var: bool,
    show: Option<Bound<'py, PyAny>>,
) -> Object<'py> {
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        let mut show = monitor(show, &caller, py);
        let o = linalg::LsqOptions {
            damp,
            atol,
            btol,
            conlim,
            maxiter: Some(maxiter),
            x0: x0.map(|x| x.0),
            calc_var,
            monitor: show.as_mut().map(|f| f as linalg::Monitor<'_>),
        };
        match kind {
            "lsqr" => linalg::lsqr(&a, &b.0, o),
            _ => linalg::lsmr(&a, &b.0, o),
        }
    };
    let s = caller.finish(found)?;
    let found = (
        to_python(py, s.x)?,
        s.istop,
        s.itn,
        s.r1norm,
        s.r2norm,
        s.anorm,
        s.acond,
        s.arnorm,
        s.xnorm,
        to_python(py, s.var)?,
    );
    Ok(found.into_pyobject(py)?.into_any())
}

/// The Python function that gives `n` random signs.
fn random<'a, 'py: 'a>(
    f: Bound<'py, PyAny>,
    caller: &'a Caller<'py>,
) -> impl FnMut(usize) -> Result<Vec<f64>> + 'a {
    move |n| {
        let call = || {
            let s = f.call1((n,))?.extract::<Arg>()?.0;
            let s = s.astype(DType::F64).and_then(|s| s.ravel(numers::Order::C));
            let s = s.map_err(|e| crate::error::to_py(f.py(), e))?;
            Ok(s.to_vec::<f64>().expect("cast to float64"))
        };
        caller.keep(call())
    }
}

#[pyfunction]
fn onenormest<'py>(
    py: Python<'py>,
    a: Bound<'py, PyAny>,
    t: usize,
    itmax: usize,
    signs: Bound<'py, PyAny>,
) -> PyResult<(f64, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        linalg::onenormest(&a, t, itmax, &mut random(signs, &caller))
    };
    let s = caller.finish(found)?;
    Ok((s.estimate, to_python(py, s.v)?, to_python(py, s.w)?))
}

#[pyfunction]
fn expm_multiply<'py>(
    py: Python<'py>,
    a: Bound<'py, PyAny>,
    b: Arg,
    times: Option<(f64, f64, usize)>,
    trace: Option<(f64, f64)>,
    signs: Bound<'py, PyAny>,
) -> Object<'py> {
    let times = times.map(|(start, step, samples)| linalg::Times {
        start,
        step,
        samples,
    });
    let trace = trace.map(|(re, im)| Complex { re, im });
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        linalg::expm_multiply(&a, &b.0, times, trace, &mut random(signs, &caller))
    };
    to_python(py, caller.finish(found)?)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn funm_multiply_krylov<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    a: Bound<'py, PyAny>,
    b: Arg,
    hermitian: bool,
    t: (f64, f64),
    atol: f64,
    rtol: f64,
    restart_every_m: usize,
    max_restarts: usize,
) -> Object<'py> {
    let options = linalg::FunmOptions {
        hermitian,
        t: Complex { re: t.0, im: t.1 },
        atol,
        rtol,
        restart_every_m: Some(restart_every_m),
        max_restarts,
    };
    let caller = Caller::new(py);
    let found = {
        let a = Operator::new(&a, &caller)?;
        let mut function = |h: &Array| caller.vector(&f, h);
        linalg::funm_multiply_krylov(&mut function, &a, &b.0, options)
    };
    to_python(py, caller.finish(found)?)
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_sparse_iterative")?;
    m.add_function(wrap_pyfunction!(krylov, &m)?)?;
    m.add_function(wrap_pyfunction!(gmres, &m)?)?;
    m.add_function(wrap_pyfunction!(lgmres, &m)?)?;
    m.add_function(wrap_pyfunction!(gcrotmk, &m)?)?;
    m.add_function(wrap_pyfunction!(minres, &m)?)?;
    m.add_function(wrap_pyfunction!(lsq, &m)?)?;
    m.add_function(wrap_pyfunction!(onenormest, &m)?)?;
    m.add_function(wrap_pyfunction!(expm_multiply, &m)?)?;
    m.add_function(wrap_pyfunction!(funm_multiply_krylov, &m)?)?;
    Ok(m)
}
