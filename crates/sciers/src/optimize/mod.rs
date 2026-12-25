//! Minimization, root finding and least squares: `scipy.optimize` on [`numers::Array`].
//!
//! Functions to optimize are closures that take the point as an [`Array`] (or an `f64`, for
//! functions of one number) and return a [`Result`]. An error they return ends the call and comes
//! back from it.
//!
//! ```
//! use sciers::optimize::{Derivative, QuasiNewton, bfgs, brentq, RootOptions};
//! use sciers::Array;
//!
//! // The minimum of (x - 1)^2 + (y + 2)^2, with gradients from finite differences.
//! let mut f = |x: &Array| {
//!     let x = x.to_vec::<f64>().unwrap();
//!     Ok((x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2))
//! };
//! let x0 = Array::from_vec(vec![0.0, 0.0], &[2])?;
//! let m = bfgs(&mut f, &x0, Derivative::default(), QuasiNewton::default(), None)?;
//! let x = m.x.to_vec::<f64>().unwrap();
//! assert!((x[0] - 1.0).abs() < 1e-6 && (x[1] + 2.0).abs() < 1e-6);
//!
//! let r = brentq(&mut |x| Ok(x * x - 2.0), 0.0, 2.0, RootOptions::default())?;
//! assert!((r.root - 2f64.sqrt()).abs() < 1e-11);
//! # Ok::<(), sciers::Error>(())
//! ```
//!
//! The algorithms and their constants are those of SciPy and of MINPACK, so that they take the
//! same steps. See `THIRD_PARTY.md`. [`slsqp()`] and [`nnls()`] are written from the published
//! methods.

mod annealing;
mod assignment;
mod basinhopping;
mod brute;
mod cobyla;
mod cobyqa;
mod cobyqa_model;
mod cobyqa_step;
mod diff;
mod direct;
mod dogbox;
mod draws;
pub mod elementwise;
mod evolution;
mod hessian;
mod homology;
mod hybrid;
mod isotonic;
mod lbfgsb;
mod levenberg;
mod linear;
mod linesearch;
mod milp;
mod minimize;
mod newton_cg;
mod nnls;
mod nonlin;
mod powell;
mod program;
mod quadratic;
mod roots;
mod scalar;
mod simplex;
mod slsqp;
mod smooth;
mod spectral;
mod sqp;
mod tnc;
mod toms748;
mod tridiagonal;
mod trust;
mod trust_constr;
mod trust_region;
mod vector;
mod vectorized;
mod wolfe;

pub use annealing::{
    Annealed, Annealing, AnnealingOptions, AnnealingStop, LocalMinimum, dual_annealing,
};
pub use assignment::linear_sum_assignment;
pub use basinhopping::{Basin, BasinOptions, BasinStop, Basins, Quenched, Verdict, basinhopping};
pub use brute::{GridMinimum, brute};
pub use cobyla::{
    Cobyla, CobylaCallback, CobylaIterate, CobylaOptions, CobylaStatus, ConstrainedFn, LinearRows,
    cobyla,
};
pub use cobyqa::{Cobyqa, CobyqaOptions, CobyqaStatus, LinearIntervals, NonlinearInterval, cobyqa};
pub use diff::{Derivative, Differences, Scheme, approx_derivative};
pub use direct::{DirectOptions, DirectProblem, DirectStop, Directed, direct};
pub use dogbox::dogbox;
pub use draws::Draws;
pub use evolution::{
    Evolution, EvolutionOptions, EvolutionStatus, Evolved, Generation, InitialPopulation, Mutation,
    Strategy, differential_evolution,
};
pub use hessian::{HessianStrategy, HessianUpdate, InitialScale, QuasiNewtonHessian};
pub use homology::{Homology, Shgo, ShgoOptions, ShgoStop, shgo};
pub use hybrid::{Hybrid, HybridOptions, hybrid};
pub use isotonic::{Isotonic, isotonic_regression};
pub use lbfgsb::{LimitedMemory, lbfgsb};
pub use levenberg::{LeastSquaresMinpack, LevenbergOptions, levenberg};
pub use linear::{
    LinearLeastSquares, LinearLsmr, LinearMethod, LinearOptions, Unbounded, lsq_linear,
    lsq_linear_lsmr,
};
pub use milp::{MixedOptions, MixedSolution, milp};
pub use minimize::{Minimum, NelderMead, QuasiNewton, Status, bfgs, cg, nelder_mead};
pub use newton_cg::{Hessian, NewtonCg, newton_cg};
pub use nnls::nnls;
pub use nonlin::{
    Broyden, Jacobian, Krylov, KrylovMethod, KrylovOptions, Mixing, NonlinCallback, NonlinOptions,
    NonlinSearch, NonlinSolution, NonlinStatus, NormFn, Reduction, nonlin_solve,
};
pub use powell::{PowellOptions, powell};
pub use program::{
    Integrality, LinearProgram, ProgramOptions, ProgramSolution, ProgramStatus, linprog,
};
pub use quadratic::{
    FaqOptions, FaqStart, QuadraticAssignment, quadratic_assignment_2opt, quadratic_assignment_faq,
};
pub use roots::{
    Root, RootOptions, RootStatus, bisect, brenth, brentq, newton, newton_complex, ridder, secant,
    secant_complex,
};
pub use scalar::{Bracket, ScalarMinimum, bounded, bracket, brent, golden};
pub use slsqp::{Constraint, Sequential, SequentialOptions, SequentialStatus, slsqp};
pub use smooth::Curvature;
pub use spectral::{PointCallback, SlackFn, Spectral, SpectralOptions, SpectralSearch, df_sane};
pub use sqp::{ConstraintMatrix, Factorization};
pub use tnc::{Tnc, TncOptions, TncStatus, tnc};
pub use toms748::toms748;
pub use trust::{
    FinalJacobian, JacobianFn, JacobianMatrix, LeastSquares, Loss, LsmrOptions, Scale,
    TrustJacobian, TrustOptions, TrustSolver, trf,
};
pub use trust_constr::{
    HessianFn, RangeBounds, RangeConstraint, RangeFunction, RangeJacobian, SecondDerivative,
    TrustConstraintCallback, TrustConstraintOptions, TrustConstraintState, TrustConstraintStatus,
    trust_constr,
};
pub use trust_region::{RegionMethod, TrustRegionOptions, trust_region};
pub use vectorized::{ArrayRoots, fixed_point, newton_array};
pub use wolfe::{WolfeFailure, WolfeOptions, WolfeStep, line_search_wolfe};

use numers::{Array, Result};

/// A function of a point with one value.
pub type ScalarFn<'a> = &'a mut dyn FnMut(&Array) -> Result<f64>;
/// A function of a point with an array of values.
pub type VectorFn<'a> = &'a mut dyn FnMut(&Array) -> Result<Array>;
/// Called after each iteration with the point and the function there; `true` stops.
pub type Callback<'a> = &'a mut dyn FnMut(&Array, f64) -> Result<bool>;
/// A function of a point and a vector that gives a vector.
pub type ProductFn<'a> = &'a mut dyn FnMut(&Array, &Array) -> Result<Array>;
/// A function of one number.
pub type NumberFn<'a> = &'a mut dyn FnMut(f64) -> Result<f64>;

/// The box that the variables stay in; infinities where there is no bound.
#[derive(Clone, Debug)]
pub struct Bounds {
    /// The least value of each variable.
    pub lower: Vec<f64>,
    /// The greatest value of each variable.
    pub upper: Vec<f64>,
}

impl Bounds {
    /// No bounds on `n` variables.
    pub fn none(n: usize) -> Self {
        Bounds {
            lower: vec![f64::NEG_INFINITY; n],
            upper: vec![f64::INFINITY; n],
        }
    }

    fn check(&self, n: usize) -> Result<()> {
        if self.lower.len() != n || self.upper.len() != n {
            return Err(vector::value(
                "Inconsistent shapes between bounds and `x0`.",
            ));
        }
        if self.lower.iter().zip(&self.upper).any(|(l, u)| l > u) {
            return Err(vector::value(
                "An upper bound is less than the corresponding lower bound.",
            ));
        }
        Ok(())
    }

    fn clip(&self, x: &mut [f64]) {
        for ((x, &l), &u) in x.iter_mut().zip(&self.lower).zip(&self.upper) {
            *x = x.max(l).min(u);
        }
    }
}
