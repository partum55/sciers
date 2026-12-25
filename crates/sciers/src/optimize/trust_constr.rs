//! `minimize(method="trust-constr")`, after `scipy/optimize/_trustregion_constr`: sequential quadratic programming in
//! a trust region, with a barrier for inequalities (Byrd, Hribar and Nocedal; Lalee, Nocedal and Plantenga).

use numers::{Array, DType, Result};

use super::diff::{Derivative, Differences, Scheme, System};
use super::hessian::HessianStrategy;
use super::sqp::{
    Cg, ConstraintMatrix, Csr, Factorization, Jac, Projections, boxed, dogleg, projected_cg,
};
use super::trust::{JacobianFn, JacobianMatrix, entries};
use super::vector::{array, dot, elements, matrix, norm, norm_inf, operate, step, times, value};
use super::{Bounds, ScalarFn, VectorFn};
use crate::integrate::Pattern;
use crate::sparse::Compressed;
use crate::sparse::linalg::LinearOperator;

/// A function of a point and of multipliers that gives a matrix.
pub type HessianFn<'f, 'm> = &'f mut dyn FnMut(&Array, &Array) -> Result<JacobianMatrix<'m>>;

/// Where a second derivative comes from: of the objective, or of `v . c(x)` of a constraint.
pub enum SecondDerivative<'f, 'm> {
    /// A function of the point and of the multipliers `v` that gives the matrix, which can be
    /// dense, sparse or an operator. For the objective, `v` is `[1]`.
    Function(HessianFn<'f, 'm>),
    /// Differences of the exact first derivative.
    Differences(Scheme),
    /// An approximation that learns from the steps.
    Update(&'f mut dyn HessianStrategy),
}

/// Where the Jacobian of a constraint comes from.
pub enum RangeJacobian<'f, 'm> {
    /// A function that gives it, dense or sparse.
    Function(JacobianFn<'f, 'm>),
    /// Finite differences, with `jac_sparsity` if only the entries that it stores can be other
    /// than zero.
    Differences(Differences, Option<&'f Compressed>),
}

/// The values that a constraint keeps in a range.
#[allow(clippy::large_enum_variant)] // a few at a time
pub enum RangeFunction<'f, 'm> {
    /// `A x`
    Linear(ConstraintMatrix),
    /// `c(x)` with its derivatives.
    Nonlinear {
        /// `c`
        fun: VectorFn<'f>,
        /// Its Jacobian.
        jacobian: RangeJacobian<'f, 'm>,
        /// The Hessian of `v . c(x)`.
        hessian: SecondDerivative<'f, 'm>,
    },
}

/// `lower <= c(x) <= upper`; where both are the same, it is an equality.
pub struct RangeConstraint<'f, 'm> {
    /// `c`
    pub function: RangeFunction<'f, 'm>,
    /// One for each value, or one for all.
    pub lower: Vec<f64>,
    /// One for each value, or one for all.
    pub upper: Vec<f64>,
    /// Whether the value may leave its range on the way: one for each value, or one for all.
    pub keep_feasible: Vec<bool>,
}

/// The bounds on the variables of [`trust_constr`].
#[derive(Clone, Debug)]
pub struct RangeBounds {
    /// The least and the greatest values.
    pub bounds: Bounds,
    /// Whether a variable may leave its bounds on the way: one for each, or one for all.
    pub keep_feasible: Vec<bool>,
}

/// What [`trust_constr`] takes besides the problem.
#[derive(Clone, Debug)]
pub struct TrustConstraintOptions {
    /// Stop when the trust region is smaller than this.
    pub xtol: f64,
    /// Stop when the gradient of the Lagrangian and the constraint violation are below this.
    pub gtol: f64,
    /// The barrier parameter below which `xtol` stops.
    pub barrier_tol: f64,
    /// Sparse or dense Jacobians; by default as the constraints give them.
    pub sparse_jacobian: Option<bool>,
    /// Iterations.
    pub maxiter: usize,
    /// The weight of the constraints in the merit function at the start.
    pub initial_constr_penalty: f64,
    /// The radius of the trust region at the start.
    pub initial_tr_radius: f64,
    /// The barrier parameter at the start.
    pub initial_barrier_parameter: f64,
    /// The tolerance of the first barrier problem.
    pub initial_barrier_tolerance: f64,
    /// How projections are made; by default by the kind of the Jacobian.
    pub factorization: Option<Factorization>,
    /// The steps of the differences of the objective, as parts of the variables.
    pub rel_step: Option<Vec<f64>>,
}

impl Default for TrustConstraintOptions {
    fn default() -> Self {
        TrustConstraintOptions {
            xtol: 1e-8,
            gtol: 1e-8,
            barrier_tol: 1e-8,
            sparse_jacobian: None,
            maxiter: 1000,
            initial_constr_penalty: 1.0,
            initial_tr_radius: 1.0,
            initial_barrier_parameter: 0.1,
            initial_barrier_tolerance: 0.1,
            factorization: None,
            rel_step: None,
        }
    }
}

/// Why [`trust_constr`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrustConstraintStatus {
    /// `maxiter` iterations were done.
    MaxIterations = 0,
    /// The gradient of the Lagrangian and the violation are below `gtol`.
    Gtol = 1,
    /// The trust region is smaller than `xtol`.
    Xtol = 2,
    /// The callback said so.
    Stopped = 3,
    /// `gtol` or `xtol` was met where the constraints are violated by more than `gtol`.
    Infeasible = 4,
}

/// Where [`trust_constr`] is after an iteration, and at the end. The lists hold one entry for each
/// constraint, and one more for the bounds, if there are any.
#[derive(Clone, Debug)]
pub struct TrustConstraintState {
    /// The point.
    pub x: Array,
    /// The objective there.
    pub fun: f64,
    /// Its gradient.
    pub grad: Array,
    /// The gradient of the Lagrangian.
    pub lagrangian_grad: Array,
    /// The values of the constraints.
    pub constr: Vec<Array>,
    /// Their Jacobians.
    pub jac: Vec<ConstraintMatrix>,
    /// Their multipliers.
    pub v: Vec<Array>,
    /// Calls of each constraint.
    pub constr_nfev: Vec<usize>,
    /// Jacobians of each constraint.
    pub constr_njev: Vec<usize>,
    /// Hessians of each constraint.
    pub constr_nhev: Vec<usize>,
    /// The infinity norm of `lagrangian_grad`.
    pub optimality: f64,
    /// The greatest violation of a constraint or a bound.
    pub constr_violation: f64,
    /// The radius of the trust region.
    pub tr_radius: f64,
    /// The weight of the constraints in the merit function.
    pub constr_penalty: f64,
    /// The barrier parameter and the tolerance of the barrier problem, if there are inequalities.
    pub barrier: Option<(f64, f64)>,
    /// Iterations.
    pub nit: usize,
    /// Calls of the objective.
    pub nfev: usize,
    /// Its gradients.
    pub njev: usize,
    /// Its Hessians.
    pub nhev: usize,
    /// Steps of conjugate gradients.
    pub cg_niter: usize,
    /// How the last ones stopped: 1 all steps taken, 2 on the edge, 3 negative curvature, 4 small enough.
    pub cg_stop_cond: usize,
    /// Why it stopped, at the end.
    pub status: Option<TrustConstraintStatus>,
    /// A Jacobian was singular on the way.
    pub singular: bool,
}

/// Called after each iteration with the state; `true` stops.
pub type TrustConstraintCallback<'a> = &'a mut dyn FnMut(&TrustConstraintState) -> Result<bool>;

type Values<'a> = Box<dyn FnMut(&[f64]) -> Result<Vec<f64>> + 'a>;
/// The Jacobian at a point, of so many rows.
type Rows<'a> = Box<dyn FnMut(&[f64], usize) -> Result<Jac> + 'a>;

enum Source<'a> {
    Function(Rows<'a>),
    Differences(Differences, Option<(Pattern, Vec<Vec<usize>>)>),
}

/// The second derivative where it was asked for last.
enum Held<'m> {
    Zero,
    Matrix(Jac),
    Operator(Box<dyn LinearOperator + 'm>),
    /// The point, `J^T v` there, and `v`.
    Differences(Vec<f64>, Vec<f64>, Vec<f64>),
    /// The strategy has it.
    Live,
}

/// A function with its derivatives as SciPy's `VectorFunction` has it: it stands at one point,
/// remembers what it computed last and counts it.
struct Differentiable<'a, 'm> {
    fun: Values<'a>,
    jacobian: Source<'a>,
    /// `None` for linear functions.
    hessian: Option<SecondDerivative<'a, 'm>>,
    bounds: Bounds,
    /// The objective counts Jacobians from differences too.
    objective: bool,
    x: Vec<f64>,
    v: Vec<f64>,
    f: Vec<f64>,
    j: Jac,
    held: Held<'m>,
    f_fresh: bool,
    j_fresh: bool,
    h_fresh: bool,
    previous: Option<(Vec<f64>, Jac)>,
    nfev: usize,
    njev: usize,
    nhev: usize,
}

/// The Jacobian that a function gave, of `m` rows and `n` columns.
fn jacobian_of(j: JacobianMatrix<'_>, m: usize, n: usize) -> Result<Jac> {
    Ok(match j {
        JacobianMatrix::Dense(a) => Jac::Dense(matrix(&a, m, n)?),
        JacobianMatrix::Sparse(a) => Jac::Sparse(rows_of(&a, m, n)?),
        JacobianMatrix::Operator(_) => {
            return Err(value(
                "`trust-constr` needs the Jacobians of constraints as matrices",
            ));
        }
    })
}

fn rows_of(a: &Compressed, m: usize, n: usize) -> Result<Csr> {
    if a.shape() != (m, n) {
        return Err(value(format!(
            "The return value of `jac` has wrong shape: expected ({m}, {n}), actual {:?}.",
            a.shape()
        )));
    }
    let a = a.unblocked()?.sum_duplicates()?;
    let (ptr, col, val) = entries(&a)?;
    Ok(Csr {
        ncols: n,
        ptr,
        col,
        val,
    })
}

impl<'a, 'm> Differentiable<'a, 'm> {
    #[allow(clippy::too_many_arguments)] // what SciPy's `VectorFunction` takes
    fn new(
        fun: Values<'a>,
        jacobian: Source<'a>,
        hessian: Option<SecondDerivative<'a, 'm>>,
        bounds: Bounds,
        objective: bool,
        sparse: Option<bool>,
        x0: &[f64],
    ) -> Result<Self> {
        if matches!(jacobian, Source::Differences(..))
            && matches!(hessian, Some(SecondDerivative::Differences(_)))
        {
            let what = if objective { "gradient" } else { "Jacobian" };
            return Err(value(format!(
                "Whenever the {what} is estimated via finite-differences, we require the Hessian to be estimated \
                 using one of the quasi-Newton strategies.",
            )));
        }
        let mut new = Differentiable {
            fun,
            jacobian,
            hessian,
            bounds,
            objective,
            x: x0.to_vec(),
            v: Vec::new(),
            f: Vec::new(),
            j: Jac::Sparse(Csr::empty(x0.len())),
            held: Held::Zero,
            f_fresh: false,
            j_fresh: false,
            h_fresh: false,
            previous: None,
            nfev: 0,
            njev: 0,
            nhev: 0,
        };
        new.update_value()?;
        new.v = vec![if objective { 1.0 } else { 0.0 }; new.f.len()];
        new.update_jacobian()?;
        let sparse = sparse.unwrap_or(matches!(new.j, Jac::Sparse(_)));
        new.j = std::mem::replace(&mut new.j, Jac::Sparse(Csr::empty(0))).with(sparse);
        let n = x0.len();
        match &mut new.hessian {
            Some(SecondDerivative::Update(s)) => {
                s.initialize(n)?;
                new.h_fresh = true;
                new.held = Held::Live;
            }
            _ => new.update_hessian()?,
        }
        Ok(new)
    }

    fn sparse(&self) -> bool {
        matches!(self.j, Jac::Sparse(_))
    }

    fn update_value(&mut self) -> Result<()> {
        if !self.f_fresh {
            self.nfev += 1;
            let f = (self.fun)(&self.x)?;
            if !self.f.is_empty() && f.len() != self.f.len() {
                return Err(value("The function gives results of different sizes."));
            }
            self.f = f;
            self.f_fresh = true;
        }
        Ok(())
    }

    fn update_jacobian(&mut self) -> Result<()> {
        if self.j_fresh {
            return Ok(());
        }
        let first = self.j.shape().0 == 0 && self.previous.is_none();
        let (m, n) = (self.f.len(), self.x.len());
        let j = match &mut self.jacobian {
            Source::Function(jac) => {
                self.njev += 1;
                jac(&self.x, m)?
            }
            Source::Differences(..) => {
                self.update_value()?;
                self.njev += usize::from(self.objective);
                self.differences()?
            }
        };
        debug_assert_eq!(j.shape(), (m, n));
        let sparse = if first {
            matches!(j, Jac::Sparse(_))
        } else {
            self.sparse()
        };
        self.j = j.with(sparse);
        self.j_fresh = true;
        Ok(())
    }

    fn differences(&mut self) -> Result<Jac> {
        let Source::Differences(how, pattern) = &self.jacobian else {
            unreachable!("asked for differences")
        };
        let (fun, nfev) = (&mut self.fun, &mut self.nfev);
        let mut call = |x: &Array| {
            *nfev += 1;
            Ok(array(&fun(&elements(x)?)?))
        };
        let mut system = System::new(
            &mut call,
            Derivative::Approx(how.clone()),
            self.bounds.clone(),
        );
        Ok(match pattern {
            None => Jac::Dense(system.jacobian(&self.x, &self.f)?),
            Some((pattern, groups)) => {
                let values = system.sparse_differences(&self.x, &self.f, how, pattern, groups)?;
                // The columns are the compressed rows of the transpose.
                let (m, n) = (self.f.len(), self.x.len());
                let columns = Csr {
                    ncols: m,
                    ptr: pattern.ptr.clone(),
                    col: pattern.row.clone(),
                    val: values,
                };
                debug_assert_eq!(columns.nrows(), n);
                Jac::Sparse(rows_of(&columns.compressed()?.transposed()?, m, n)?)
            }
        })
    }

    /// Stand at `x`. An approximation of the Hessian learns from the step there.
    fn go(&mut self, x: &[f64]) -> Result<()> {
        if self.x == x {
            return Ok(());
        }
        let learns = matches!(self.hessian, Some(SecondDerivative::Update(_)));
        if learns {
            self.update_jacobian()?;
            self.previous = Some((self.x.clone(), self.j.clone()));
        }
        self.x = x.to_vec();
        (self.f_fresh, self.j_fresh, self.h_fresh) = (false, false, false);
        if learns {
            self.update_hessian()?;
        }
        Ok(())
    }

    fn update_hessian(&mut self) -> Result<()> {
        if self.h_fresh {
            return Ok(());
        }
        let n = self.x.len();
        match &mut self.hessian {
            None => self.held = Held::Zero,
            Some(SecondDerivative::Function(h)) => {
                self.nhev += 1;
                self.held = match h(&array(&self.x), &array(&self.v))? {
                    JacobianMatrix::Operator(a) => {
                        if a.shape() != (n, n) {
                            return Err(value("The Hessian has the wrong shape."));
                        }
                        Held::Operator(a)
                    }
                    h => Held::Matrix(jacobian_of(h, n, n)?),
                };
            }
            Some(SecondDerivative::Differences(_)) => {
                self.update_jacobian()?;
                self.held = Held::Differences(self.x.clone(), self.j.tmul(&self.v), self.v.clone());
            }
            Some(SecondDerivative::Update(_)) => {
                self.update_jacobian()?;
                let learned = self.previous.as_ref().map(|(x, j)| {
                    (
                        step(&self.x, -1.0, x),
                        step(&self.j.tmul(&self.v), -1.0, &j.tmul(&self.v)),
                    )
                });
                if let (Some((dx, dg)), Some(SecondDerivative::Update(s))) =
                    (learned, &mut self.hessian)
                {
                    s.update(&array(&dx), &array(&dg))?;
                }
            }
        }
        self.h_fresh = true;
        Ok(())
    }

    fn value(&mut self, x: &[f64]) -> Result<&[f64]> {
        self.go(x)?;
        self.update_value()?;
        Ok(&self.f)
    }

    fn jacobian(&mut self, x: &[f64]) -> Result<&Jac> {
        self.go(x)?;
        self.update_jacobian()?;
        Ok(&self.j)
    }

    /// Stand at `x` with the multipliers `v` and hold the second derivative there.
    fn second(&mut self, x: &[f64], v: Option<&[f64]>) -> Result<()> {
        if let Some(v) = v
            && self.v != v
        {
            self.v = v.to_vec();
            self.h_fresh = false;
        }
        self.go(x)?;
        self.update_hessian()
    }

    /// The product of the second derivative that is held with `p`.
    fn product(&mut self, p: &[f64]) -> Result<Vec<f64>> {
        let n = p.len();
        Ok(match &self.held {
            Held::Zero => vec![0.0; n],
            Held::Matrix(h) => h.mul(p),
            Held::Operator(h) => operate(&**h, p, false)?,
            Held::Live => {
                let Some(SecondDerivative::Update(s)) = &mut self.hessian else {
                    unreachable!("held by a strategy")
                };
                elements(&s.dot(&array(p))?)?
            }
            Held::Differences(x, g0, v) => {
                let size = norm(p);
                if size == 0.0 {
                    return Ok(vec![0.0; n]);
                }
                let Some(SecondDerivative::Differences(scheme)) = &self.hessian else {
                    unreachable!("held for differences")
                };
                let Source::Function(jac) = &mut self.jacobian else {
                    return Err(value(
                        "Finite differences of the Hessian need an exact Jacobian.",
                    ));
                };
                let m = v.len();
                let mut gradient = |x: &[f64]| -> Result<Vec<f64>> {
                    self.njev += 1;
                    Ok(jac(x, m)?.tmul(v))
                };
                match scheme {
                    Scheme::TwoPoint => {
                        let t = f64::EPSILON.sqrt() / size;
                        let ahead = gradient(&step(x, t, p))?;
                        ahead.iter().zip(g0).map(|(a, b)| (a - b) / t).collect()
                    }
                    Scheme::ThreePoint => {
                        let t = 2.0 * f64::EPSILON.cbrt() / size;
                        let behind = gradient(&step(x, -t / 2.0, p))?;
                        let ahead = gradient(&step(x, t / 2.0, p))?;
                        ahead
                            .iter()
                            .zip(&behind)
                            .map(|(a, b)| (a - b) / t)
                            .collect()
                    }
                }
            }
        })
    }
}

/// A constraint with its values split into equalities `c(x) = 0` and inequalities `c(x) <= 0`.
struct Part<'a, 'm> {
    of: Differentiable<'a, 'm>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    /// `(row, sign, limit)`: `sign * (c - limit)`.
    equal: Vec<(usize, f64, f64)>,
    unequal: Vec<(usize, f64, f64)>,
    keep_feasible: Vec<bool>,
    /// Calls of linear constraints are not counted.
    counted: bool,
}

/// `values` for each of `m`.
fn each<T: Copy>(values: &[T], m: usize, what: &str) -> Result<Vec<T>> {
    match values.len() {
        k if k == m => Ok(values.to_vec()),
        1 => Ok(vec![values[0]; m]),
        _ => Err(value(format!("{what} has a wrong shape."))),
    }
}

impl<'a, 'm> Part<'a, 'm> {
    fn new(
        of: Differentiable<'a, 'm>,
        lower: &[f64],
        upper: &[f64],
        keep: &[bool],
        counted: bool,
    ) -> Result<Self> {
        let m = of.f.len();
        let (lower, upper) = (each(lower, m, "`lb`")?, each(upper, m, "`ub`")?);
        let keep = each(keep, m, "`keep_feasible`")?;
        let infeasible = (0..m)
            .any(|i| keep[i] && lower[i] != upper[i] && (of.f[i] < lower[i] || of.f[i] > upper[i]));
        if infeasible {
            return Err(value(
                "`x0` is infeasible with respect to some inequality constraint with `keep_feasible` set to True.",
            ));
        }
        let (mut equal, mut less, mut greater, mut above, mut below) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..m {
            let (l, u) = (lower[i], upper[i]);
            let (no_lower, no_upper) = (l == f64::NEG_INFINITY, u == f64::INFINITY);
            if l == u {
                equal.push((i, 1.0, l));
            } else if no_lower && !no_upper {
                less.push((i, 1.0, u));
            } else if no_upper && !no_lower {
                greater.push((i, -1.0, l));
            } else if !no_lower && !no_upper {
                above.push((i, 1.0, u));
                below.push((i, -1.0, l));
            }
        }
        let unequal = [less, greater, above, below].concat();
        let keep_feasible = unequal.iter().map(|&(i, ..)| keep[i]).collect();
        Ok(Part {
            of,
            lower,
            upper,
            equal,
            unequal,
            keep_feasible,
            counted,
        })
    }

    fn empty(&self) -> bool {
        self.equal.is_empty() && self.unequal.is_empty()
    }

    fn rows(rows: &[(usize, f64, f64)]) -> Vec<(usize, f64)> {
        rows.iter().map(|&(i, sign, _)| (i, sign)).collect()
    }
}

struct Problem<'a, 'm> {
    objective: Differentiable<'a, 'm>,
    parts: Vec<Part<'a, 'm>>,
    sparse: bool,
}

/// The values `sign * (c - limit)`.
fn shifted(f: &[f64], rows: &[(usize, f64, f64)], out: &mut Vec<f64>) {
    out.extend(rows.iter().map(|&(i, sign, limit)| {
        // `limit - c` as SciPy computes it, which is not the same as `-(c - limit)` for zeros.
        if sign > 0.0 {
            f[i] - limit
        } else {
            limit - f[i]
        }
    }));
}

impl Problem<'_, '_> {
    /// The equalities and inequalities at `x`, or where each constraint stands.
    fn constraints(&mut self, x: Option<&[f64]>) -> Result<(Vec<f64>, Vec<f64>)> {
        let (mut equal, mut unequal) = (Vec::new(), Vec::new());
        for part in self.parts.iter_mut().filter(|p| !p.empty()) {
            if let Some(x) = x {
                part.of.value(x)?;
            }
            shifted(&part.of.f, &part.equal, &mut equal);
            shifted(&part.of.f, &part.unequal, &mut unequal);
        }
        Ok((equal, unequal))
    }

    fn jacobians(&mut self, x: Option<&[f64]>) -> Result<(Jac, Jac)> {
        let n = self.objective.x.len();
        let (mut equal, mut unequal) = (Vec::new(), Vec::new());
        for part in self.parts.iter_mut().filter(|p| !p.empty()) {
            if let Some(x) = x {
                part.of.jacobian(x)?;
            }
            equal.push(part.of.j.rows(&Part::rows(&part.equal)));
            unequal.push(part.of.j.rows(&Part::rows(&part.unequal)));
        }
        Ok((
            Jac::stack(equal, n, self.sparse),
            Jac::stack(unequal, n, self.sparse),
        ))
    }

    /// Hold the second derivative of the Lagrangian at `x`.
    fn second(&mut self, x: &[f64], v_eq: &[f64], v_ineq: &[f64]) -> Result<()> {
        self.objective.second(x, None)?;
        let (mut at_eq, mut at_ineq) = (0, 0);
        for part in self.parts.iter_mut().filter(|p| !p.empty()) {
            let mut v = vec![0.0; part.of.f.len()];
            for &(i, ..) in &part.equal {
                v[i] = v_eq[at_eq];
                at_eq += 1;
            }
            for &(i, sign, _) in &part.unequal {
                v[i] += sign * v_ineq[at_ineq];
                at_ineq += 1;
            }
            part.of.second(x, Some(&v))?;
        }
        Ok(())
    }

    fn product(&mut self, p: &[f64]) -> Result<Vec<f64>> {
        let mut constraints = vec![0.0; p.len()];
        for part in self.parts.iter_mut().filter(|p| !p.empty()) {
            constraints = step(&constraints, 1.0, &part.of.product(p)?);
        }
        Ok(step(&self.objective.product(p)?, 1.0, &constraints))
    }
}

/// The barrier problem in `z = (x, s)`; without inequalities it is the problem itself.
struct Run<'a, 'm, 'c> {
    problem: Problem<'a, 'm>,
    n: usize,
    n_eq: usize,
    n_ineq: usize,
    /// The barrier parameter and the tolerance of the barrier problem.
    barrier: Option<(f64, f64)>,
    enforce: Vec<bool>,
    finite: Bounds,
    /// The diagonal of the Hessian with respect to the slacks.
    slack_curvature: Vec<f64>,
    options: TrustConstraintOptions,
    state: TrustConstraintState,
    callback: Option<TrustConstraintCallback<'c>>,
    /// The global criteria are met.
    done: bool,
}

fn greatest(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

impl Run<'_, '_, '_> {
    fn mu(&self) -> f64 {
        self.barrier.map_or(0.0, |b| b.0)
    }

    /// The objective and the constraints of the barrier problem from those of the problem. The
    /// slacks of the constraints that stay feasible are set from them.
    fn barrier_values(
        &self,
        f: f64,
        c_ineq: &[f64],
        c_eq: &[f64],
        s: &mut [f64],
    ) -> (f64, Vec<f64>) {
        for ((s, &c), &held) in s.iter_mut().zip(c_ineq).zip(&self.enforce) {
            if held {
                *s = -c;
            }
        }
        let logs: f64 = s
            .iter()
            .map(|&s| if s > 0.0 { s.ln() } else { f64::NEG_INFINITY })
            .sum();
        let f = if self.n_ineq == 0 {
            f
        } else {
            f - self.mu() * logs
        };
        let constr = c_eq
            .iter()
            .copied()
            .chain(c_ineq.iter().zip(s.iter()).map(|(c, s)| c + s))
            .collect();
        (f, constr)
    }

    fn function(&mut self, z: &mut [f64]) -> Result<(f64, Vec<f64>)> {
        let (x, s) = z.split_at_mut(self.n);
        let outside = self.n_ineq > 0
            && x.iter()
                .zip(&self.finite.lower)
                .zip(&self.finite.upper)
                .any(|((x, l), u)| x < l || x > u);
        let (f, c_eq, c_ineq);
        if outside {
            (f, c_eq, c_ineq) = (f64::INFINITY, vec![0.0; self.n_eq], vec![0.0; self.n_ineq]);
        } else if self.n_ineq == 0 {
            f = self.problem.objective.value(x)?[0];
            (c_eq, c_ineq) = self.problem.constraints(Some(x))?;
        } else {
            (c_eq, c_ineq) = self.problem.constraints(Some(x))?;
            let broken = c_ineq
                .iter()
                .zip(&self.enforce)
                .any(|(&c, &held)| held && c >= 0.0);
            f = match broken {
                true => f64::INFINITY,
                false => self.problem.objective.value(x)?[0],
            };
        }
        Ok(self.barrier_values(f, &c_ineq, &c_eq, s))
    }

    /// The gradient and the Jacobian of the barrier problem.
    fn derivatives(&self, g: Vec<f64>, c_eq: Jac, c_ineq: &Jac, s: &[f64]) -> (Vec<f64>, Jac) {
        if self.n_ineq == 0 {
            return (g, c_eq);
        }
        let mut g = g;
        g.extend(std::iter::repeat_n(-self.mu(), self.n_ineq));
        (g, Jac::with_slacks(&c_eq, c_ineq, s))
    }

    fn gradient_and_jacobian(&mut self, z: &[f64]) -> Result<(Vec<f64>, Jac)> {
        let x = &z[..self.n];
        let g = self.problem.objective.jacobian(x)?.tmul(&[1.0]);
        let (c_eq, c_ineq) = self.problem.jacobians(Some(x))?;
        Ok(self.derivatives(g, c_eq, &c_ineq, &z[self.n..]))
    }

    fn second(&mut self, z: &[f64], v: &[f64]) -> Result<()> {
        let (v_eq, v_ineq) = v.split_at(self.n_eq);
        self.problem.second(&z[..self.n], v_eq, v_ineq)?;
        let mu = self.mu();
        self.slack_curvature = v_ineq
            .iter()
            .zip(&z[self.n..])
            .map(|(&v, &s)| if v > 0.0 { v * s } else { mu })
            .collect();
        Ok(())
    }

    fn product(&mut self, p: &[f64]) -> Result<Vec<f64>> {
        let mut y = self.problem.product(&p[..self.n])?;
        y.extend(times(&self.slack_curvature, &p[self.n..]));
        Ok(y)
    }

    fn scaling(&self, z: &[f64]) -> Vec<f64> {
        let mut d = vec![1.0; self.n];
        d.extend_from_slice(&z[self.n..]);
        d
    }

    /// Record the iteration and say whether to stop.
    #[allow(clippy::too_many_arguments)] // what SciPy's stop criteria take
    fn stop(
        &mut self,
        z: &[f64],
        failed: bool,
        optimality: f64,
        violation: f64,
        radius: f64,
        penalty: f64,
        cg: Cg,
    ) -> Result<bool> {
        let (problem, state) = (&self.problem, &mut self.state);
        state.nit += 1;
        state.nfev = problem.objective.nfev;
        state.njev = problem.objective.njev;
        state.nhev = problem.objective.nhev;
        let count = |of: fn(&Differentiable) -> usize| {
            problem
                .parts
                .iter()
                .map(|p| if p.counted { of(&p.of) } else { 0 })
                .collect()
        };
        state.constr_nfev = count(|d| d.nfev);
        state.constr_njev = count(|d| d.njev);
        state.constr_nhev = count(|d| d.nhev);
        if !failed {
            state.x = array(&z[..self.n]);
            state.fun = problem.objective.f[0];
            let grad = problem.objective.j.tmul(&[1.0]);
            let mut lagrangian = grad.clone();
            for part in &problem.parts {
                lagrangian = step(&lagrangian, 1.0, &part.of.j.tmul(&part.of.v));
            }
            state.grad = array(&grad);
            state.v = problem.parts.iter().map(|p| array(&p.of.v)).collect();
            state.constr = problem.parts.iter().map(|p| array(&p.of.f)).collect();
            state.jac = problem
                .parts
                .iter()
                .map(|p| p.of.j.array())
                .collect::<Result<_>>()?;
            state.optimality = norm_inf(&lagrangian);
            state.lagrangian_grad = array(&lagrangian);
            let mut worst = 0.0;
            for p in &problem.parts {
                for ((&c, &l), &u) in p.of.f.iter().zip(&p.lower).zip(&p.upper) {
                    worst = greatest(worst, greatest(l - c, c - u));
                }
            }
            state.constr_violation = worst;
        }
        state.tr_radius = radius;
        state.constr_penalty = penalty;
        state.cg_niter += cg.niter;
        state.cg_stop_cond = cg.stop;
        state.barrier = self.barrier;
        state.status = None;
        if let Some(callback) = &mut self.callback
            && callback(state)?
        {
            state.status = Some(TrustConstraintStatus::Stopped);
        } else {
            let options = &self.options;
            let small_barrier = self.barrier.is_none_or(|(mu, _)| mu < options.barrier_tol);
            state.status =
                if state.optimality < options.gtol && state.constr_violation < options.gtol {
                    Some(TrustConstraintStatus::Gtol)
                } else if state.tr_radius < options.xtol && small_barrier {
                    Some(TrustConstraintStatus::Xtol)
                } else if state.nit >= options.maxiter {
                    Some(TrustConstraintStatus::MaxIterations)
                } else {
                    None
                };
        }
        if state.status.is_some() {
            self.done = true;
            return Ok(true);
        }
        // The barrier problem is solved well enough.
        Ok(self.barrier.is_some_and(|(_, tolerance)| {
            (optimality < tolerance && violation < tolerance) || radius < self.options.xtol
        }))
    }

    /// Byrd and Omojokun's method for `min f(z)` with `c(z) = 0`, from `z` where `f`, `g`, `b` and `a` are known.
    #[allow(clippy::too_many_arguments)] // the state of the method
    fn sequential(
        &mut self,
        mut z: Vec<f64>,
        mut f: f64,
        mut g: Vec<f64>,
        mut b: Vec<f64>,
        mut a: Jac,
        mut radius: f64,
        lb: &[f64],
        ub: &[f64],
    ) -> Result<Vec<f64>> {
        const PENALTY_FACTOR: f64 = 0.3;
        const SUFFICIENT: f64 = 1e-8;
        let mut penalty = self.options.initial_constr_penalty;
        let method = self.options.factorization;
        let mut scale = self.scaling(&z);
        let mut projections = Projections::new(&a, method)?;
        let multipliers = |p: &Projections, a: &Jac, g: &[f64]| -> Result<Vec<f64>> {
            Ok(p.least_squares(a, g)?.iter().map(|v| -v).collect())
        };
        let optimality_of = |a: &Jac, g: &[f64], v: &[f64]| norm_inf(&step(g, 1.0, &a.tmul(v)));
        let violation_of = |b: &[f64]| if b.is_empty() { 0.0 } else { norm_inf(b) };
        self.state.singular |= projections.singular;
        let mut v = multipliers(&projections, &a, &g)?;
        self.second(&z, &v)?;
        let mut optimality = optimality_of(&a, &g, &v);
        let mut violation = violation_of(&b);
        let mut cg = Cg::default();
        let mut failed = false;
        while !self.stop(&z, failed, optimality, violation, radius, penalty, cg)? {
            let halved = |x: &[f64]| x.iter().map(|x| 0.5 * x).collect::<Vec<_>>();
            let normal = dogleg(&a, &projections, &b, 0.8 * radius, &halved(lb), &halved(ub))?;
            let c_t = step(&self.product(&normal)?, 1.0, &g);
            let rest = (radius * radius - norm(&normal).powi(2)).sqrt();
            let (lb_t, ub_t) = (step(lb, -1.0, &normal), step(ub, -1.0, &normal));
            let tangent;
            (tangent, cg) = projected_cg(
                &mut |p| self.product(p),
                &c_t,
                &a,
                &projections,
                rest,
                &lb_t,
                &ub_t,
            )?;
            let d = step(&normal, 1.0, &tangent);
            let hd = self.product(&d)?;
            let model = 0.5 * dot(&hd, &d) + dot(&g, &d);
            let linearized = step(&a.mul(&d), 1.0, &b);
            let reduced = norm(&b) - norm(&linearized);
            let reduced = if reduced > 1e-16 { reduced } else { 1e-16 };
            let previous = penalty;
            if model > 0.0 {
                penalty = penalty.max(model / ((1.0 - PENALTY_FACTOR) * reduced));
            }
            let predicted = -model + penalty * reduced;
            let merit = f + penalty * norm(&b);
            let mut next = step(&z, 1.0, &times(&scale, &d));
            let (mut f_next, mut b_next) = self.function(&mut next)?;
            let mut ratio = (merit - (f_next + penalty * norm(&b_next))) / predicted;
            // A second-order correction.
            if ratio < SUFFICIENT && norm(&normal) <= 0.1 * norm(&tangent) {
                let y: Vec<f64> = projections
                    .row_space(&a, &b_next)?
                    .iter()
                    .map(|y| -y)
                    .collect();
                let (_, t, meets) = boxed(&d, &y, lb, ub, false);
                let mut corrected = step(&z, 1.0, &times(&scale, &step(&d, t, &y)));
                let (f_soc, b_soc) = self.function(&mut corrected)?;
                let ratio_soc = (merit - (f_soc + penalty * norm(&b_soc))) / predicted;
                if meets && ratio_soc >= SUFFICIENT {
                    (next, f_next, b_next, ratio) = (corrected, f_soc, b_soc, ratio_soc);
                }
            }
            if ratio >= 0.9 {
                radius = radius.max(7.0 * norm(&d));
            } else if ratio >= 0.3 {
                radius = radius.max(2.0 * norm(&d));
            } else if ratio < SUFFICIENT {
                let smaller = (1.0 - SUFFICIENT) / (1.0 - ratio) * norm(&d);
                if smaller >= 0.5 * radius {
                    radius *= 0.5;
                } else if smaller >= 0.1 * radius {
                    radius = smaller;
                } else {
                    radius *= 0.1;
                }
            }
            if ratio >= SUFFICIENT {
                (z, f, b) = (next, f_next, b_next);
                (g, a) = self.gradient_and_jacobian(&z)?;
                scale = self.scaling(&z);
                projections = Projections::new(&a, method)?;
                self.state.singular |= projections.singular;
                v = multipliers(&projections, &a, &g)?;
                self.second(&z, &v)?;
                failed = false;
                optimality = optimality_of(&a, &g, &v);
                violation = violation_of(&b);
            } else {
                penalty = previous;
                failed = true;
            }
        }
        Ok(z)
    }

    fn solve(&mut self, x0: &[f64]) -> Result<()> {
        let n = self.n;
        let f = self.problem.objective.f[0];
        let g = self.problem.objective.j.tmul(&[1.0]);
        let (c_eq, c_ineq) = self.problem.constraints(None)?;
        let (j_eq, j_ineq) = self.problem.jacobians(None)?;
        let radius = self.options.initial_tr_radius;
        if self.n_ineq == 0 {
            let unbounded = Bounds::none(n);
            self.sequential(
                x0.to_vec(),
                f,
                g,
                c_eq,
                j_eq,
                radius,
                &unbounded.lower,
                &unbounded.upper,
            )?;
            return Ok(());
        }
        self.barrier = Some((
            self.options.initial_barrier_parameter,
            self.options.initial_barrier_tolerance,
        ));
        let mut s: Vec<f64> = c_ineq.iter().map(|&c| greatest(-1.5 * c, 1.0)).collect();
        let (mut f, mut b) = self.barrier_values(f, &c_ineq, &c_eq, &mut s);
        let (mut g, mut a) = self.derivatives(g, j_eq, &j_ineq, &s);
        let mut z = x0.to_vec();
        z.extend(s);
        let mut lb = vec![f64::NEG_INFINITY; n];
        lb.extend(std::iter::repeat_n(-0.995, self.n_ineq));
        let ub = vec![f64::INFINITY; n + self.n_ineq];
        let mut radius = radius;
        loop {
            z = self.sequential(z, f, g, b, a, radius, &lb, &ub)?;
            if self.done {
                return Ok(());
            }
            radius = self
                .options
                .initial_tr_radius
                .max(5.0 * self.state.tr_radius);
            let (mu, tolerance) = self.barrier.expect("set above");
            self.barrier = Some((0.2 * mu, 0.2 * tolerance));
            (f, b) = self.function(&mut z)?;
            (g, a) = self.gradient_and_jacobian(&z)?;
        }
    }
}

/// The range of values that finite differences may visit.
fn strict(range: Option<&(Bounds, Vec<bool>)>, n: usize) -> Bounds {
    let mut out = Bounds::none(n);
    if let Some((bounds, keep)) = range {
        for i in (0..n).filter(|&i| keep[i]) {
            (out.lower[i], out.upper[i]) = (bounds.lower[i], bounds.upper[i]);
        }
    }
    out
}

/// `minimize(method="trust-constr")`: a minimum of `f` with `lower <= c(x) <= upper` for each of
/// `constraints`, inside `bounds`.
///
/// ```
/// use sciers::optimize::*;
/// use sciers::Array;
///
/// // The point of the line x + y = 1 that is closest to (2, 2).
/// let mut f = |x: &Array| {
///     let x = x.to_vec::<f64>().unwrap();
///     Ok((x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2))
/// };
/// let line = RangeConstraint {
///     function: RangeFunction::Linear(ConstraintMatrix::Dense(Array::from_vec(vec![1.0, 1.0], &[1, 2])?)),
///     lower: vec![1.0],
///     upper: vec![1.0],
///     keep_feasible: vec![false],
/// };
/// let mut bfgs = QuasiNewtonHessian::new(
///     HessianUpdate::Bfgs { min_curvature: 1e-8, damped: false },
///     InitialScale::Auto,
/// );
/// let r = trust_constr(
///     &mut f,
///     &Array::from_vec(vec![0.0, 0.0], &[2])?,
///     Derivative::default(),
///     SecondDerivative::Update(&mut bfgs),
///     vec![line],
///     None,
///     Default::default(),
///     None,
/// )?;
/// assert!((r.x.to_vec::<f64>().unwrap()[0] - 0.5).abs() < 1e-6);
/// # Ok::<(), sciers::Error>(())
/// ```
#[allow(clippy::too_many_arguments)] // the parts of a problem
pub fn trust_constr<'a, 'm>(
    f: ScalarFn<'a>,
    x0: &Array,
    gradient: Derivative<'a>,
    hessian: SecondDerivative<'a, 'm>,
    constraints: Vec<RangeConstraint<'a, 'm>>,
    bounds: Option<RangeBounds>,
    options: TrustConstraintOptions,
    callback: Option<TrustConstraintCallback<'_>>,
) -> Result<TrustConstraintState> {
    let x0 = elements(&x0.astype(DType::F64)?)?;
    let n = x0.len();
    // The bounds get one float of room, so that a variable can sit on them.
    let range = bounds
        .map(|b| {
            b.bounds.check(n)?;
            let lower = b
                .bounds
                .lower
                .iter()
                .map(|&l| if l.is_finite() { l.next_down() } else { l })
                .collect();
            let upper = b
                .bounds
                .upper
                .iter()
                .map(|&u| if u.is_finite() { u.next_up() } else { u })
                .collect();
            Ok::<_, numers::Error>((
                Bounds { lower, upper },
                each(&b.keep_feasible, n, "`keep_feasible`")?,
            ))
        })
        .transpose()?;
    let finite = strict(range.as_ref(), n);
    let value_of: Values<'a> = Box::new(move |x| Ok(vec![f(&array(x))?]));
    let gradient = match gradient {
        Derivative::Exact(g) => Source::Function(Box::new(move |x: &[f64], _| {
            let g = elements(&g(&array(x))?)?;
            match g.len() == x.len() {
                true => Ok(Jac::Dense(faer::Mat::from_fn(1, g.len(), |_, j| g[j]))),
                false => Err(value(format!(
                    "The gradient has {} elements for {} variables.",
                    g.len(),
                    x.len()
                ))),
            }
        })),
        Derivative::Approx(mut how) => {
            how.rel_step = how.rel_step.or(options.rel_step.clone());
            Source::Differences(how, None)
        }
    };
    let objective = Differentiable::new(
        value_of,
        gradient,
        Some(hessian),
        finite.clone(),
        true,
        Some(false),
        &x0,
    )?;
    let sparse = options.sparse_jacobian;
    let mut parts = Vec::with_capacity(constraints.len() + 1);
    for c in constraints {
        let (of, counted) = match c.function {
            RangeFunction::Linear(a) => {
                let a = match a {
                    ConstraintMatrix::Dense(a) => {
                        let shape = a.shape();
                        let m = if shape.len() == 2 { shape[0] } else { 1 };
                        Jac::Dense(matrix(&a, m, n)?)
                    }
                    ConstraintMatrix::Sparse(a) => Jac::Sparse(rows_of(&a, a.shape().0, n)?),
                };
                let product = a.clone();
                let of = Differentiable::new(
                    Box::new(move |x: &[f64]| Ok(product.mul(x))),
                    Source::Function(Box::new(move |_: &[f64], _| Ok(a.clone()))),
                    None,
                    finite.clone(),
                    false,
                    sparse,
                    &x0,
                )?;
                (of, false)
            }
            RangeFunction::Nonlinear {
                fun,
                jacobian,
                hessian,
            } => {
                let jacobian = match jacobian {
                    RangeJacobian::Function(j) => {
                        Source::Function(Box::new(move |x: &[f64], m| {
                            jacobian_of(j(&array(x))?, m, x.len())
                        }))
                    }
                    RangeJacobian::Differences(how, structure) => {
                        let pattern = structure
                            .map(|s| {
                                let pattern = Pattern::new(s)?.0;
                                let mut groups: Vec<Vec<usize>> = Vec::new();
                                for (j, g) in pattern.groups().into_iter().enumerate() {
                                    if g == groups.len() {
                                        groups.push(Vec::new());
                                    }
                                    groups[g].push(j);
                                }
                                Ok::<_, numers::Error>((pattern, groups))
                            })
                            .transpose()?;
                        Source::Differences(how, pattern)
                    }
                };
                let fun: Values<'a> = Box::new(move |x| elements(&fun(&array(x))?));
                let of = Differentiable::new(
                    fun,
                    jacobian,
                    Some(hessian),
                    finite.clone(),
                    false,
                    sparse,
                    &x0,
                )?;
                (of, true)
            }
        };
        parts.push(Part::new(
            of,
            &c.lower,
            &c.upper,
            &c.keep_feasible,
            counted,
        )?);
    }
    let n_sparse = parts.iter().filter(|p| p.of.sparse()).count();
    if 0 < n_sparse && n_sparse < parts.len() {
        return Err(value(
            "All constraints must have the same kind of the Jacobian --- either all sparse or all dense. You can set \
             the sparsity globally by setting `sparse_jacobian` to either True of False.",
        ));
    }
    let mut sparse = if parts.is_empty() {
        sparse
    } else {
        Some(n_sparse > 0)
    };
    if let Some((bounds, keep)) = &range {
        let wide = *sparse.get_or_insert(true);
        let identity = Jac::Sparse(Csr::identity(n)).with(wide);
        let of = Differentiable::new(
            Box::new(|x: &[f64]| Ok(x.to_vec())),
            Source::Function(Box::new(move |_: &[f64], _| Ok(identity.clone()))),
            None,
            Bounds::none(n),
            false,
            Some(wide),
            &x0,
        )?;
        parts.push(Part::new(of, &bounds.lower, &bounds.upper, keep, false)?);
    }
    // Without constraints the empty Jacobians are dense, as SciPy has them.
    let sparse = sparse.unwrap_or(false);
    let problem = Problem {
        objective,
        parts,
        sparse,
    };
    let n_eq = problem.parts.iter().map(|p| p.equal.len()).sum();
    let n_ineq = problem.parts.iter().map(|p| p.unequal.len()).sum();
    let enforce = problem
        .parts
        .iter()
        .flat_map(|p| p.keep_feasible.iter().copied())
        .collect();
    let none = array(&[]);
    let state = TrustConstraintState {
        x: array(&x0),
        fun: problem.objective.f[0],
        grad: none.clone(),
        lagrangian_grad: none,
        constr: Vec::new(),
        jac: Vec::new(),
        v: Vec::new(),
        constr_nfev: Vec::new(),
        constr_njev: Vec::new(),
        constr_nhev: Vec::new(),
        optimality: f64::INFINITY,
        constr_violation: 0.0,
        tr_radius: options.initial_tr_radius,
        constr_penalty: options.initial_constr_penalty,
        barrier: None,
        nit: 0,
        nfev: 0,
        njev: 0,
        nhev: 0,
        cg_niter: 0,
        cg_stop_cond: 0,
        status: None,
        singular: false,
    };
    let mut run = Run {
        problem,
        n,
        n_eq,
        n_ineq,
        barrier: None,
        enforce,
        finite,
        slack_curvature: Vec::new(),
        options,
        state,
        callback,
        done: false,
    };
    run.solve(&x0)?;
    let mut state = run.state;
    let met = matches!(
        state.status,
        Some(TrustConstraintStatus::Gtol | TrustConstraintStatus::Xtol)
    );
    if met && state.constr_violation > run.options.gtol {
        state.status = Some(TrustConstraintStatus::Infeasible);
    }
    Ok(state)
}
