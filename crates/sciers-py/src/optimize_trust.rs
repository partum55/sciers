//! The trust-region methods of `minimize`, `trust-constr` and the Hessian update strategies.

use numers::{Array, DType};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sciers::optimize::{
    Bounds, ConstraintMatrix, Curvature, Derivative, Factorization, HessianStrategy, HessianUpdate,
    InitialScale, JacobianMatrix, QuasiNewtonHessian, RangeBounds, RangeConstraint, RangeFunction,
    RangeJacobian, RegionMethod, Scheme, SecondDerivative, TrustConstraintOptions,
    TrustConstraintState, TrustRegionOptions, trust_constr, trust_region,
};
use sciers::sparse::Compressed;
use sciers::sparse::linalg::LinearOperator;

use crate::bridge::{Arg, to_python};
use crate::caller::Caller;
use crate::error::to_py;
use crate::optimize::{Dict, Steps, differences, matrix_of, minimum};
use crate::sparse::{Matrix, arrays};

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

/// `p -> hessp(x, p)` as an operator.
struct ProductAt<'c, 'py> {
    caller: &'c Caller<'py>,
    f: Bound<'py, PyAny>,
    x: Array,
}

impl LinearOperator for ProductAt<'_, '_> {
    fn shape(&self) -> (usize, usize) {
        (self.x.len(), self.x.len())
    }

    fn dtype(&self) -> DType {
        DType::F64
    }

    fn matmul(&self, p: &Array) -> numers::Result<Array> {
        self.caller.product(&self.f, &self.x, p)
    }
}

type Matrices<'a, 'c> = Box<dyn FnMut(&Array) -> numers::Result<JacobianMatrix<'c>> + 'a>;
type Seconds<'a, 'c> = Box<dyn FnMut(&Array, &Array) -> numers::Result<JacobianMatrix<'c>> + 'a>;
type Values<'a> = Box<dyn FnMut(&Array) -> numers::Result<Array> + 'a>;

/// A second derivative as Python gives it: the kind and the object.
enum Second<'c, 'py> {
    Function(Seconds<'c, 'c>),
    Differences(Scheme),
    Update(Strategy<'c, 'py>),
}

impl<'c, 'py: 'c> Second<'c, 'py> {
    fn new(caller: &'c Caller<'py>, (kind, of): (String, Bound<'py, PyAny>)) -> PyResult<Self> {
        let py = of.py();
        Ok(match kind.as_str() {
            "matrix" => Second::Function(Box::new(move |x: &Array, v: &Array| {
                let call = || {
                    let args = (to_python(py, x.clone())?, to_python(py, v.clone())?);
                    matrix_of(caller, of.call1(args)?)
                };
                caller.keep(call())
            })),
            "product" => Second::Function(Box::new(move |x: &Array, _: &Array| {
                let at = ProductAt {
                    caller,
                    f: of.clone(),
                    x: x.clone(),
                };
                Ok(JacobianMatrix::Operator(Box::new(at)))
            })),
            "update" => Second::Update(Strategy { caller, object: of }),
            kind => Second::Differences(differences((kind.to_string(), None, None))?.scheme),
        })
    }

    fn core(&mut self) -> SecondDerivative<'_, 'c> {
        match self {
            Second::Function(f) => SecondDerivative::Function(&mut **f),
            Second::Differences(scheme) => SecondDerivative::Differences(*scheme),
            Second::Update(s) => SecondDerivative::Update(s),
        }
    }
}

/// A constraint as Python passes it: `A` or the function, its Jacobian or `None`, the steps of
/// differences, the structure of the Jacobian, the Hessian and the limits.
type Passed<'py> = (
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
    Steps,
    Option<Matrix>,
    Option<(String, Bound<'py, PyAny>)>,
    Vec<f64>,
    Vec<f64>,
    Vec<bool>,
);

enum Held<'c, 'py> {
    Linear(Option<ConstraintMatrix>),
    Nonlinear {
        fun: Values<'c>,
        jacobian: Option<Matrices<'c, 'c>>,
        steps: Steps,
        structure: Option<Compressed>,
        hessian: Second<'c, 'py>,
    },
}

/// `(xtol, gtol, barrier_tol, sparse_jacobian, maxiter, initial_constr_penalty,
/// initial_tr_radius, initial_barrier_parameter, initial_barrier_tolerance, factorization,
/// finite_diff_rel_step)`
type Settings = (
    f64,
    f64,
    f64,
    Option<bool>,
    usize,
    f64,
    f64,
    f64,
    f64,
    Option<String>,
    Option<Vec<f64>>,
);

fn constraint_matrix<'py>(py: Python<'py>, m: &ConstraintMatrix) -> PyResult<Bound<'py, PyAny>> {
    Ok(match m {
        ConstraintMatrix::Dense(a) => to_python(py, a.clone())?,
        ConstraintMatrix::Sparse(a) => {
            let shape = a.shape();
            let (p, j, x) = arrays(py, a.clone())?;
            (shape, p, j, x).into_pyobject(py)?.into_any()
        }
    })
}

fn state_of<'py>(py: Python<'py>, s: &TrustConstraintState) -> Dict<'py> {
    let d = PyDict::new(py);
    let each = |all: &[Array]| {
        all.iter()
            .map(|a| to_python(py, a.clone()))
            .collect::<PyResult<Vec<_>>>()
    };
    d.set_item("x", to_python(py, s.x.clone())?)?;
    d.set_item("fun", s.fun)?;
    d.set_item("grad", to_python(py, s.grad.clone())?)?;
    d.set_item("lagrangian_grad", to_python(py, s.lagrangian_grad.clone())?)?;
    d.set_item("constr", each(&s.constr)?)?;
    let jac = s.jac.iter().map(|j| constraint_matrix(py, j));
    d.set_item("jac", jac.collect::<PyResult<Vec<_>>>()?)?;
    d.set_item("v", each(&s.v)?)?;
    d.set_item("constr_nfev", &s.constr_nfev)?;
    d.set_item("constr_njev", &s.constr_njev)?;
    d.set_item("constr_nhev", &s.constr_nhev)?;
    d.set_item("optimality", s.optimality)?;
    d.set_item("constr_violation", s.constr_violation)?;
    d.set_item("tr_radius", s.tr_radius)?;
    d.set_item("constr_penalty", s.constr_penalty)?;
    if let Some((parameter, tolerance)) = s.barrier {
        d.set_item("barrier_parameter", parameter)?;
        d.set_item("barrier_tolerance", tolerance)?;
    }
    d.set_item("nit", s.nit)?;
    d.set_item("nfev", s.nfev)?;
    d.set_item("njev", s.njev)?;
    d.set_item("nhev", s.nhev)?;
    d.set_item("cg_niter", s.cg_niter)?;
    d.set_item("cg_stop_cond", s.cg_stop_cond)?;
    d.set_item("status", s.status.map(|s| s as usize))?;
    Ok(d)
}

#[pyfunction]
#[pyo3(name = "trust_constr")]
#[allow(clippy::too_many_arguments)]
fn constrained<'py>(
    py: Python<'py>,
    f: Bound<'py, PyAny>,
    x0: Arg,
    jac: Option<Bound<'py, PyAny>>,
    steps: Steps,
    hessian: (String, Bound<'py, PyAny>),
    constraints: Vec<Passed<'py>>,
    limits: Option<(Vec<f64>, Vec<f64>, Vec<bool>)>,
    settings: Settings,
    callback: Option<Bound<'py, PyAny>>,
) -> Dict<'py> {
    let (
        xtol,
        gtol,
        barrier_tol,
        sparse_jacobian,
        maxiter,
        initial_constr_penalty,
        initial_tr_radius,
        initial_barrier_parameter,
        initial_barrier_tolerance,
        factorization,
        rel_step,
    ) = settings;
    let factorization = factorization
        .map(|name| match name.as_str() {
            "NormalEquation" => Ok(Factorization::NormalEquation),
            "AugmentedSystem" => Ok(Factorization::AugmentedSystem),
            "QRFactorization" => Ok(Factorization::Qr),
            "SVDFactorization" => Ok(Factorization::Svd),
            // Said as SciPy says it, whatever the kind of the Jacobian.
            _ => Err(PyValueError::new_err("Method not allowed for dense array.")),
        })
        .transpose()?;
    let options = TrustConstraintOptions {
        xtol,
        gtol,
        barrier_tol,
        sparse_jacobian,
        maxiter,
        initial_constr_penalty,
        initial_tr_radius,
        initial_barrier_parameter,
        initial_barrier_tolerance,
        factorization,
        rel_step,
    };
    let caller = Caller::new(py);
    // What borrows the caller ends with this block.
    let r = {
        let c = &caller;
        let mut held = Vec::with_capacity(constraints.len());
        let mut ranges = Vec::with_capacity(constraints.len());
        for (of, jacobian, steps, structure, hessian, lower, upper, keep) in constraints {
            held.push(match hessian {
                None => {
                    let a = match matrix_of(c, of)? {
                        JacobianMatrix::Dense(a) => ConstraintMatrix::Dense(a),
                        JacobianMatrix::Sparse(a) => ConstraintMatrix::Sparse(a),
                        JacobianMatrix::Operator(_) => {
                            return Err(PyValueError::new_err("`A` must be a matrix."));
                        }
                    };
                    Held::Linear(Some(a))
                }
                Some(hessian) => Held::Nonlinear {
                    fun: Box::new(move |x: &Array| c.vector(&of, x)),
                    jacobian: jacobian.map(|jac| {
                        Box::new(move |x: &Array| {
                            let call = || matrix_of(c, jac.call1((to_python(py, x.clone())?,))?);
                            c.keep(call())
                        }) as Matrices<'_, '_>
                    }),
                    steps,
                    structure: structure.map(|s| s.0),
                    hessian: Second::new(c, hessian)?,
                },
            });
            ranges.push((lower, upper, keep));
        }
        let mut parts = Vec::with_capacity(held.len());
        for (held, (lower, upper, keep_feasible)) in held.iter_mut().zip(ranges) {
            let function = match held {
                Held::Linear(a) => RangeFunction::Linear(a.take().expect("taken once")),
                Held::Nonlinear {
                    fun,
                    jacobian,
                    steps,
                    structure,
                    hessian,
                } => RangeFunction::Nonlinear {
                    fun: &mut **fun,
                    jacobian: match jacobian {
                        Some(j) => RangeJacobian::Function(&mut **j),
                        None => RangeJacobian::Differences(
                            differences(std::mem::take(steps))?,
                            structure.as_ref(),
                        ),
                    },
                    hessian: hessian.core(),
                },
            };
            parts.push(RangeConstraint {
                function,
                lower,
                upper,
                keep_feasible,
            });
        }
        let bounds = limits.map(|(lower, upper, keep_feasible)| RangeBounds {
            bounds: Bounds { lower, upper },
            keep_feasible,
        });
        let mut objective = |x: &Array| c.scalar(&f, x);
        let mut gradient = jac.map(|jac| move |x: &Array| c.vector(&jac, x));
        let gradient = match &mut gradient {
            Some(g) => Derivative::Exact(g),
            None => Derivative::Approx(differences(steps)?),
        };
        let mut hessian = Second::new(c, hessian)?;
        let mut callback = callback.map(|f| {
            move |s: &TrustConstraintState| {
                let call = || f.call1((state_of(py, s)?,))?.is_truthy();
                c.keep(call())
            }
        });
        let callback = callback
            .as_mut()
            .map(|f| f as sciers::optimize::TrustConstraintCallback<'_>);
        trust_constr(
            &mut objective,
            &x0.0,
            gradient,
            hessian.core(),
            parts,
            bounds,
            options,
            callback,
        )
    };
    let state = caller.finish(r)?;
    let d = state_of(py, &state)?;
    d.set_item("singular", state.singular)?;
    Ok(d)
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(constrained, m)?)?;
    m.add_class::<FullHessian>()?;
    m.add_function(wrap_pyfunction!(region, m)?)?;
    Ok(())
}
