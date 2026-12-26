//! What all methods share: the state of an integration, and the first step.

use faer::c64;
use numers::{Array, Error, Result};

use super::bdf::Bdf;
use super::dense::{DenseOutput, Interpolant};
use super::lsoda::{self, LsodaOptions};
use super::multistep::{Driver, Goal, Multistep, OdeStatus, Stop};
use super::radau::Radau;
use super::rk::RungeKutta;
use crate::field::{Field, load, store};
use crate::integrate::{by, value};
use crate::sparse::Compressed;

/// `f(t, y)`, and also the Jacobian of it.
pub type OdeFn<'a> = &'a mut dyn FnMut(f64, &Array) -> Result<Array>;

/// A function of `t` and `y` that gives a sparse matrix.
pub type SparseOdeFn<'a> = &'a mut dyn FnMut(f64, &Array) -> Result<Compressed>;

/// Where an implicit method gets the derivatives of `f` with respect to `y`.
#[derive(Default)]
pub enum Jacobian<'a> {
    /// From differences of `f`.
    #[default]
    Differences,
    /// From a function of `t` and `y`, of which row `i` has the derivatives of `f[i]`.
    Function(OdeFn<'a>),
    /// They are always these.
    Constant(&'a Array),
    /// From differences of `f`, where only the entries that this matrix stores can be other than
    /// zero, whatever their values: scipy's `jac_sparsity`. Columns with no row in common are
    /// moved at once, and the Jacobian is factorized as a sparse matrix.
    SparseDifferences(&'a Compressed),
    /// As [`Jacobian::Function`], for a sparse matrix.
    SparseFunction(SparseOdeFn<'a>),
    /// As [`Jacobian::Constant`], for a sparse matrix.
    SparseConstant(&'a Compressed),
    /// As [`Jacobian::Function`], for a matrix with diagonals only: so many below the main one,
    /// and so many above. The function gives them as rows, the highest one first; the derivative
    /// of `f[i]` with respect to `y[j]` is in row `above + i - j` of column `j`. Only for LSODA
    /// and VODE, as the next one.
    BandFunction(OdeFn<'a>, (usize, usize)),
    /// From differences of `f`, for such a matrix.
    BandDifferences((usize, usize)),
}

/// The equations.
pub struct System<'a> {
    /// The right-hand side.
    pub fun: OdeFn<'a>,
    /// Its derivatives. Only the implicit methods use them.
    pub jac: Jacobian<'a>,
    /// Whether `fun` takes `y` as the columns of a matrix, and gives a matrix.
    pub vectorized: bool,
}

/// The methods of [`OdeSolver`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Method {
    /// Runge-Kutta of order 3(2), by Bogacki and Shampine.
    Rk23,
    /// Runge-Kutta of order 5(4), by Dormand and Prince.
    #[default]
    Rk45,
    /// Runge-Kutta of order 8(5, 3), by Hairer.
    Dop853,
    /// Implicit Runge-Kutta of order 5, for stiff equations. Real `y` only.
    Radau,
    /// Backward differentiation of orders 1 to 5, for stiff equations.
    Bdf,
    /// Adams' method, and backward differentiation where the equations are stiff. Real `y` only,
    /// and no sparse Jacobians.
    Lsoda,
}

/// How long the steps are.
#[derive(Clone, Debug)]
pub struct StepOptions {
    /// The error allowed as a part of `y`: one number, or one for each element.
    pub rtol: Vec<f64>,
    /// The error allowed: one number, or one for each element.
    pub atol: Vec<f64>,
    /// The longest step.
    pub max_step: f64,
    /// The first step; chosen if there is none.
    pub first_step: Option<f64>,
    /// The shortest step of [`Method::Lsoda`]; the others stop where numbers have no room.
    pub min_step: f64,
}

impl Default for StepOptions {
    fn default() -> Self {
        StepOptions {
            rtol: vec![1e-3],
            atol: vec![1e-6],
            max_step: f64::INFINITY,
            first_step: None,
            min_step: 0.0,
        }
    }
}

/// Whether an [`OdeSolver`] can go on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverStatus {
    /// It can.
    Running,
    /// It reached the end.
    Finished,
    /// It needs a step that is shorter than the distance between numbers.
    Failed,
}

/// How much work was done.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Calls of the function, without those for differences.
    pub nfev: usize,
    /// Jacobians.
    pub njev: usize,
    /// LU decompositions.
    pub nlu: usize,
}

impl Counts {
    /// The function at `y`, counted.
    pub(super) fn call<T: Field>(
        &mut self,
        system: &mut System<'_>,
        t: f64,
        y: &[T],
    ) -> Result<Vec<T>> {
        self.nfev += 1;
        call(system, t, y)
    }
}

/// The function at `y`.
pub(super) fn call<T: Field>(system: &mut System<'_>, t: f64, y: &[T]) -> Result<Vec<T>> {
    let n = y.len();
    let shape: &[usize] = if system.vectorized { &[n, 1] } else { &[n] };
    let f = (system.fun)(t, &store(y.to_vec(), shape)?)?;
    if f.len() == n {
        load(&f, f.shape())
    } else if f.ndim() == 0 {
        load(&f, &[n])
    } else {
        Err(value(format!(
            "`fun` must return an array of shape ({n},), got {:?}.",
            f.shape()
        )))
    }
}

/// `a` where `b` is not less, also if `b` is NaN.
pub(super) fn least(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `a` where `b` is not greater, also if `b` is NaN.
pub(super) fn most(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// The root mean square of `x / scale`.
pub(super) fn norm<T: Field>(x: &[T], scale: &[f64]) -> f64 {
    let sum: f64 = x
        .iter()
        .zip(scale.iter().cycle())
        .map(|(x, s)| (x.modulus() / s).powi(2))
        .sum();
    (sum / x.len() as f64).sqrt()
}

/// `y + sum of a[j] * k[j]`, with the sum times `h`.
pub(super) fn combine<T: Field>(y: &[T], h: f64, a: &[f64], k: &[Vec<T>]) -> Vec<T> {
    let mut sum = vec![T::zero(); y.len()];
    for (&a, k) in a.iter().zip(k) {
        if a != 0.0 {
            for (s, &k) in sum.iter_mut().zip(k) {
                *s += by(k, a);
            }
        }
    }
    y.iter().zip(sum).map(|(&y, s)| y + by(s, h)).collect()
}

/// What the methods know and change.
pub(super) struct State<T> {
    pub t: f64,
    pub y: Vec<T>,
    pub t_bound: f64,
    pub direction: f64,
    pub max_step: f64,
    /// One for each element of `y`, as `atol`.
    pub rtol: Vec<f64>,
    pub atol: Vec<f64>,
    pub h_abs: f64,
    pub counts: Counts,
}

impl<T: Field> State<T> {
    /// The shortest step.
    pub fn min_step(&self) -> f64 {
        let next = if self.direction > 0.0 {
            self.t.next_up()
        } else {
            self.t.next_down()
        };
        10.0 * (next - self.t).abs()
    }

    /// The end of a step of length `h`, not after the bound.
    pub fn end(&self, h: f64) -> f64 {
        let t = self.t + h * self.direction;
        if self.direction * (t - self.t_bound) > 0.0 {
            self.t_bound
        } else {
            t
        }
    }

    /// The error allowed where `y` has these magnitudes.
    pub fn scale(&self, magnitude: impl Iterator<Item = f64>) -> Vec<f64> {
        let tolerances = self.atol.iter().zip(&self.rtol);
        tolerances
            .zip(magnitude)
            .map(|((atol, rtol), y)| atol + y * rtol)
            .collect()
    }

    /// The first step that the options ask for.
    fn given_first(&self, options: &StepOptions) -> Result<Option<f64>> {
        match options.first_step {
            Some(h) if h <= 0.0 => Err(value("`first_step` must be positive.")),
            Some(h) if h > (self.t_bound - self.t).abs() => {
                Err(value("`first_step` exceeds bounds."))
            }
            h => Ok(h),
        }
    }

    /// The first step for a method whose error is of this order.
    pub fn choose_first(
        &mut self,
        system: &mut System<'_>,
        f0: &[T],
        order: i32,
        options: &StepOptions,
    ) -> Result<()> {
        let interval = (self.t_bound - self.t).abs();
        self.h_abs = match self.given_first(options)? {
            Some(h) => h,
            None if self.y.is_empty() => f64::INFINITY,
            None if interval == 0.0 => 0.0,
            None => {
                let scale = self.scale(self.y.iter().map(|y| y.modulus()));
                let (d0, d1) = (norm(&self.y, &scale), norm(f0, &scale));
                let h0 = if d0 < 1e-5 || d1 < 1e-5 {
                    1e-6
                } else {
                    0.01 * d0 / d1
                };
                let h0 = least(h0, interval);
                let step = h0 * self.direction;
                let y1: Vec<T> = self
                    .y
                    .iter()
                    .zip(f0)
                    .map(|(&y, &f)| y + by(f, step))
                    .collect();
                let f1 = self.counts.call(system, self.t + step, &y1)?;
                let change: Vec<T> = f1.iter().zip(f0).map(|(&a, &b)| a - b).collect();
                let d2 = norm(&change, &scale) / h0;
                let h1 = if d1 <= 1e-15 && d2 <= 1e-15 {
                    most(1e-6, h0 * 1e-3)
                } else {
                    (0.01 / most(d1, d2)).powf(1.0 / f64::from(order + 1))
                };
                [h1, interval, self.max_step]
                    .into_iter()
                    .fold(100.0 * h0, least)
            }
        };
        Ok(())
    }
}

/// The part of the state that belongs to a method.
enum Stepper<T: Field> {
    Rk(RungeKutta<T>),
    Radau(Box<Radau<T>>),
    Bdf(Box<Bdf<T>>),
    Lsoda(Box<Multi<T>>),
}

/// LSODA as a method of [`OdeSolver`].
/// After so many steps that do not change `t` there will not be one that does.
const MOST_STALLED: usize = 100;

struct Multi<T: Field> {
    driver: Driver<T, lsoda::Core<T>>,
    orders: lsoda::Orders,
    /// The steps in a row that were too short to change `t`.
    stalled: usize,
}

impl<T: Field> Multi<T> {
    fn new(s: &State<T>, options: &StepOptions) -> Result<Self> {
        if options.min_step < 0.0 {
            return Err(value("`min_step` must be nonnegative."));
        }
        let options = LsodaOptions {
            rtol: s.rtol.clone(),
            atol: s.atol.clone(),
            first_step: s.h_abs,
            max_step: options.max_step,
            min_step: options.min_step,
            ..Default::default()
        };
        let (driver, orders) = lsoda::driver(s.y.clone(), s.t, &options);
        Ok(Multi {
            driver,
            orders,
            stalled: 0,
        })
    }

    fn step(&mut self, s: &mut State<T>, system: &mut System<'_>) -> Result<bool> {
        let goal = Goal {
            t: s.t_bound,
            stop: Stop::Step,
            critical: Some(s.t_bound),
        };
        let status = self.driver.integrate(system, goal, &self.orders)?;
        let info = self.driver.info;
        s.counts = Counts {
            nfev: info.nfe,
            njev: info.nje,
            nlu: info.nje,
        };
        self.stalled = match self.driver.t == s.t {
            true => self.stalled + 1,
            false => 0,
        };
        s.t = self.driver.t;
        s.y = self.driver.y.clone();
        if let Some(method) = &self.driver.method {
            s.h_abs = method.past().h.abs();
        }
        Ok(status == OdeStatus::Success && self.stalled < MOST_STALLED)
    }

    fn interpolant(&self) -> Interpolant<T> {
        let past = self.driver.method.as_ref().expect("after a step").past();
        let order = past.info.nqu;
        let mut y: Vec<Vec<T>> = (0..=order).map(|j| past.column(j).to_vec()).collect();
        if past.nq < order {
            // The last derivative is still that for the length of the last step.
            let r = (past.h / past.info.hu).powi(order as i32);
            y[order].iter_mut().for_each(|x| *x = by(*x, r));
        }
        Interpolant::Nordsieck { h: past.h, y }
    }
}

struct Run<T: Field> {
    state: State<T>,
    stepper: Stepper<T>,
}

impl<T: Field> Run<T> {
    fn new(
        system: &mut System<'_>,
        method: Method,
        t0: f64,
        y0: &Array,
        t_bound: f64,
        options: &StepOptions,
    ) -> Result<Self> {
        let y: Vec<T> = load(y0, y0.shape())?;
        let n = y.len();
        if !y.iter().all(|y| y.modulus().is_finite()) {
            return Err(value(
                "All components of the initial state `y0` must be finite.",
            ));
        }
        if options.max_step <= 0.0 {
            return Err(value("`max_step` must be positive."));
        }
        let expand = |tol: &[f64], name: &str| match tol {
            [one] => Ok(vec![*one; n]),
            each if each.len() == n => Ok(each.to_vec()),
            _ => Err(value(format!("`{name}` has wrong shape."))),
        };
        let mut rtol = expand(&options.rtol, "rtol")?;
        let atol = expand(&options.atol, "atol")?;
        for r in &mut rtol {
            *r = r.max(100.0 * f64::EPSILON);
        }
        if atol.iter().any(|&a| a < 0.0) {
            return Err(value("`atol` must be positive."));
        }
        let tightest = options.rtol.iter().copied().fold(f64::INFINITY, least);
        let mut state = State {
            t: t0,
            y,
            t_bound,
            direction: if t_bound < t0 { -1.0 } else { 1.0 },
            max_step: options.max_step,
            rtol,
            atol,
            h_abs: 0.0,
            counts: Counts::default(),
        };
        if method == Method::Lsoda {
            state.h_abs = state.given_first(options)?.unwrap_or(0.0);
            let stepper = Stepper::Lsoda(Box::new(Multi::new(&state, options)?));
            return Ok(Run { state, stepper });
        }
        let f = state.counts.call(system, t0, &state.y.clone())?;
        let order = match method {
            Method::Rk23 => 2,
            Method::Rk45 => 4,
            Method::Dop853 => 7,
            Method::Radau => 3,
            _ => 1,
        };
        state.choose_first(system, &f, order, options)?;
        let stepper = match method {
            Method::Rk23 | Method::Rk45 | Method::Dop853 => Stepper::Rk(RungeKutta::new(method, f)),
            Method::Radau => Stepper::Radau(Box::new(Radau::new(&mut state, system, f, tightest)?)),
            _ => Stepper::Bdf(Box::new(Bdf::new(&mut state, system, f, tightest)?)),
        };
        Ok(Run { state, stepper })
    }

    fn step(&mut self, system: &mut System<'_>) -> Result<bool> {
        match &mut self.stepper {
            Stepper::Rk(s) => s.step(&mut self.state, system),
            Stepper::Radau(s) => s.step(&mut self.state, system),
            Stepper::Bdf(s) => s.step(&mut self.state, system),
            Stepper::Lsoda(s) => s.step(&mut self.state, system),
        }
    }

    fn interpolant(&mut self, system: &mut System<'_>, t_old: f64) -> Result<Interpolant<T>> {
        if self.state.y.is_empty() || self.state.t == t_old {
            return Ok(Interpolant::Constant(self.state.y.clone()));
        }
        match &mut self.stepper {
            Stepper::Rk(s) => s.interpolant(&mut self.state, system, t_old),
            Stepper::Radau(s) => Ok(s.interpolant()),
            Stepper::Bdf(s) => Ok(s.interpolant(&self.state)),
            Stepper::Lsoda(s) => Ok(s.interpolant()),
        }
    }
}

enum Runs {
    Real(Run<f64>),
    Complex(Run<c64>),
}

/// Runs `$body` on the state of either type.
macro_rules! on_run {
    ($runs:expr, $r:ident => $body:expr) => {
        match $runs {
            Runs::Real($r) => $body,
            Runs::Complex($r) => $body,
        }
    };
}

/// Integrates a system of equations step by step: the classes `RK23`, `RK45`, `DOP853`, `Radau`,
/// `BDF` and `LSODA` of `scipy.integrate`. The system is not kept, so each call must get the same one.
pub struct OdeSolver {
    runs: Runs,
    t_old: Option<f64>,
    status: SolverStatus,
}

impl OdeSolver {
    /// At `y(t0) = y0`, to go to `t_bound`.
    pub fn new(
        system: &mut System<'_>,
        method: Method,
        t0: f64,
        y0: &Array,
        t_bound: f64,
        options: &StepOptions,
    ) -> Result<Self> {
        let complex = y0.dtype().is_complex();
        if complex && matches!(method, Method::Radau | Method::Lsoda) {
            return Err(value(
                "`y0` is complex, but the chosen solver does not support integration in a \
                 complex domain.",
            ));
        }
        if y0.ndim() != 1 {
            return Err(value("`y0` must be 1-dimensional."));
        }
        let runs = if complex {
            Runs::Complex(Run::new(system, method, t0, y0, t_bound, options)?)
        } else {
            Runs::Real(Run::new(system, method, t0, y0, t_bound, options)?)
        };
        Ok(OdeSolver {
            runs,
            t_old: None,
            status: SolverStatus::Running,
        })
    }

    /// Makes one step, and tells whether there can be another.
    pub fn step(&mut self, system: &mut System<'_>) -> Result<SolverStatus> {
        if self.status != SolverStatus::Running {
            return Err(Error::Runtime(
                "Attempt to step on a failed or finished solver.".into(),
            ));
        }
        let t = self.t();
        let (empty, bound, direction) = on_run!(&self.runs, r => (
            r.state.y.is_empty(),
            r.state.t_bound,
            r.state.direction,
        ));
        if empty || t == bound {
            self.t_old = Some(t);
            on_run!(&mut self.runs, r => r.state.t = bound);
            self.status = SolverStatus::Finished;
        } else if on_run!(&mut self.runs, r => r.step(system)?) {
            self.t_old = Some(t);
            if direction * (self.t() - bound) >= 0.0 {
                self.status = SolverStatus::Finished;
            }
        } else {
            self.status = SolverStatus::Failed;
        }
        Ok(self.status)
    }

    /// The solution inside the last step.
    pub fn dense_output(&mut self, system: &mut System<'_>) -> Result<DenseOutput> {
        let Some(t_old) = self.t_old else {
            return Err(Error::Runtime(
                "Dense output is available after a successful step was made.".into(),
            ));
        };
        let t = self.t();
        Ok(match &mut self.runs {
            Runs::Real(r) => DenseOutput::real(t_old, t, r.interpolant(system, t_old)?),
            Runs::Complex(r) => DenseOutput::complex(t_old, t, r.interpolant(system, t_old)?),
        })
    }

    /// Where the solver is.
    pub fn t(&self) -> f64 {
        on_run!(&self.runs, r => r.state.t)
    }

    /// Where it was before the last step.
    pub fn t_old(&self) -> Option<f64> {
        self.t_old
    }

    /// The solution at `t`.
    pub fn y(&self) -> Array {
        on_run!(&self.runs, r => store(r.state.y.clone(), &[r.state.y.len()]))
            .expect("one axis of this length")
    }

    /// The length that the next step is tried with.
    pub fn h_abs(&self) -> f64 {
        on_run!(&self.runs, r => r.state.h_abs)
    }

    /// 1 if `t` grows, else -1.
    pub fn direction(&self) -> f64 {
        on_run!(&self.runs, r => r.state.direction)
    }

    /// Whether it can go on.
    pub fn status(&self) -> SolverStatus {
        self.status
    }

    /// How much work was done.
    pub fn counts(&self) -> Counts {
        on_run!(&self.runs, r => r.state.counts)
    }
}
