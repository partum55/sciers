//! Integrals of samples and of functions, and ordinary differential equations: `scipy.integrate`
//! on [`numers::Array`].
//!
//! ```
//! use sciers::Array;
//! use sciers::integrate::{IvpOptions, QuadOptions, StepOptions, quad, solve_ivp};
//!
//! // The integral of exp(-x^2) over all numbers.
//! let all = (f64::NEG_INFINITY, f64::INFINITY);
//! let q = quad(&mut |x| Ok((-x * x).exp()), all.0, all.1, &QuadOptions::default())?;
//! assert!((q.value - std::f64::consts::PI.sqrt()).abs() < 1e-8);
//!
//! // y' = -y from y(0) = 1.
//! let mut f = |_: f64, y: &Array| {
//!     let y = y.to_vec::<f64>().unwrap();
//!     Array::from_vec(vec![-y[0]], &[1])
//! };
//! let y0 = Array::from_vec(vec![1.0], &[1])?;
//! let steps = StepOptions { rtol: vec![1e-8], ..Default::default() };
//! let options = IvpOptions { steps, ..Default::default() };
//! let r = solve_ivp(&mut f, (0.0, 2.0), &y0, options)?;
//! let y = r.y.to_vec::<f64>().unwrap();
//! assert!((y[y.len() - 1] - (-2f64).exp()).abs() < 1e-5);
//! # Ok::<(), sciers::Error>(())
//! ```
//!
//! [`quad`] follows QUADPACK and [`solve_ivp`] follows SciPy, step by step. See
//! `THIRD_PARTY.md`.

mod bvp;
mod gauss;
mod ivp;
pub(crate) use ivp::Pattern;
mod cubature;
mod lebedev;
mod quad_vec;
mod quadpack;
mod samples;
mod tanhsinh;
mod weight;

pub use bvp::{
    BcJac, Bvp, BvpFn, BvpIteration, BvpJac, BvpOptions, BvpResult, BvpStatus, solve_bvp,
};
pub use cubature::{Cubature, CubatureFn, CubatureOptions, CubatureRule, Region, cubature};
pub use gauss::{fixed_quad, gauss_legendre, newton_cotes};
pub use ivp::{
    Corrector, Counts, DenseOutput, DopriOptions, DopriResult, Event, Family, Goal, IvpOptions,
    IvpResult, IvpStatus, Jacobian, Lsoda, LsodaOptions, Method, OdeFn, OdeSolution, OdeSolver,
    OdeStatus, OdeintResult, SolverStatus, SparseOdeFn, StepInfo, StepOptions, StepWatch, Stop,
    System, Vode, VodeOptions, dopri, odeint, solve_ivp,
};
pub use lebedev::lebedev_rule;
pub use quad_vec::{Norm, QuadVec, QuadVecOptions, VecFn, VecRule, VecStatus, quad_vec};
pub use quadpack::{Quad, QuadOptions, QuadStatus, Subdivision, quad};
pub use samples::{Spacing, cumulative_simpson, cumulative_trapezoid, romb, simpson, trapezoid};
pub use tanhsinh::{Integral, NsumOptions, Sum, TanhSinhOptions, center, nsum, tanhsinh};
pub use weight::{Weight, quad_weight};

use numers::Error;

use crate::field::Field;

fn value(msg: impl Into<String>) -> Error {
    Error::Value(msg.into())
}

/// `x * a`
fn by<T: Field>(x: T, a: f64) -> T {
    T::parts(x.re() * a, x.im() * a)
}
