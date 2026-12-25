//! Newton's method with conjugate gradients for its equations, step by step as
//! `scipy.optimize.minimize(method="newton-cg")`.

use numers::{Array, Result};

use super::diff::{Derivative, Objective, Scheme};
use super::hessian::HessianStrategy;
use super::linesearch::{Line, search};
use super::minimize::{Minimum, Status};
use super::vector::{apply, array, dot, elements, matrix, norm, step, value};
use super::{Bounds, Callback, ProductFn, ScalarFn, VectorFn};

/// Where products with the Hessian come from.
pub enum Hessian<'a> {
    /// The difference of the gradients at `x + eps * p` and `x`.
    Forward(f64),
    /// Differences of the gradients along `p`, over a length for this scheme.
    Along(Scheme),
    /// A function that gives the Hessian at a point.
    Matrix(VectorFn<'a>),
    /// A function that gives the product of the Hessian at a point with a vector.
    Product(ProductFn<'a>),
    /// An approximation that learns from the steps. SciPy's also learns from the points that the
    /// line search tries.
    Update(&'a mut dyn HessianStrategy),
}

/// How [`newton_cg`] works.
#[derive(Clone, Debug)]
pub struct NewtonCg {
    /// Stop when a step is shorter, on average over the variables.
    pub xtol: f64,
    /// The most iterations; 200 for each variable by default.
    pub maxiter: Option<usize>,
    /// The part of the decrease the slope promises that a step must bring.
    pub c1: f64,
    /// The part of the slope that may be left after a step.
    pub c2: f64,
}

impl Default for NewtonCg {
    fn default() -> Self {
        NewtonCg {
            xtol: 1e-5,
            maxiter: None,
            c1: 1e-4,
            c2: 0.9,
        }
    }
}

fn sum_abs(x: &[f64]) -> f64 {
    x.iter().map(|x| x.abs()).sum()
}

/// The elements of a result of the user's function, which must be `n`.
fn sized(a: &Array, n: usize) -> Result<Vec<f64>> {
    let v = elements(a)?;
    if v.len() == n {
        return Ok(v);
    }
    Err(value(format!(
        "The product with the Hessian has {} elements for {n} variables.",
        v.len()
    )))
}

/// `minimize(method="newton-cg")`: Newton's method for many variables.
pub fn newton_cg(
    f: ScalarFn<'_>,
    x0: &Array,
    gradient: Derivative<'_>,
    mut hessian: Hessian<'_>,
    options: NewtonCg,
    mut callback: Option<Callback<'_>>,
) -> Result<Minimum> {
    let mut x = elements(x0)?;
    let n = x.len();
    let maxiter = options.maxiter.unwrap_or(200 * n);
    let mut o = Objective::new(f, gradient, Bounds::none(n));
    let mut fx = o.value(&x)?;
    let mut before = f64::NAN; // for a first step of 1
    let (mut nit, mut nhev) = (0, 0);
    let mut moved = f64::MAX;
    let mut last: Option<Vec<f64>> = None;
    let mut from = x.clone();
    if let Hessian::Update(h) = &mut hessian {
        h.initialize(n)?;
    }
    let status = 'main: loop {
        if moved.is_nan() || moved <= options.xtol * n as f64 {
            break match fx.is_nan() || moved.is_nan() {
                true => Status::NotANumber,
                false => Status::Converged,
            };
        }
        if nit >= maxiter {
            break Status::MaxIterations;
        }
        let g = o.gradient(&x)?;
        if let Hessian::Update(h) = &mut hessian {
            if let Some(before) = &last {
                h.update(
                    &array(&step(&x, -1.0, &from)),
                    &array(&step(&g, -1.0, before)),
                )?;
            }
            from.clone_from(&x);
            nhev += 1;
        }
        let size = sum_abs(&g);
        let enough = size.sqrt().min(0.5) * size;
        let full = match &mut hessian {
            Hessian::Matrix(h) => {
                nhev += 1;
                Some(matrix(&h(&array(&x))?, n, n)?)
            }
            _ => None,
        };
        // Solve H p = -g, as exactly as pays off here.
        let mut p = vec![0.0; n];
        let mut r = g.clone();
        let mut d: Vec<f64> = r.iter().map(|r| -r).collect();
        let mut rr = dot(&r, &r);
        let mut solved = false;
        for i in 0..20 * n {
            if sum_abs(&r) <= enough {
                solved = true;
                break;
            }
            let hd = match &mut hessian {
                Hessian::Matrix(_) => apply(full.as_ref().expect("computed above"), &d),
                Hessian::Product(h) => {
                    nhev += 1;
                    sized(&h(&array(&x), &array(&d))?, n)?
                }
                Hessian::Update(h) => sized(&h.dot(&array(&d))?, n)?,
                Hessian::Forward(eps) => {
                    let ahead = o.gradient(&step(&x, *eps, &d))?;
                    ahead.iter().zip(&g).map(|(a, g)| (a - g) / *eps).collect()
                }
                Hessian::Along(scheme) => {
                    nhev += 1;
                    let (t, from) = match scheme {
                        Scheme::TwoPoint => (f64::EPSILON.sqrt() / norm(&d), g.clone()),
                        Scheme::ThreePoint => {
                            let t = f64::EPSILON.cbrt() / norm(&d);
                            (t, o.gradient(&step(&x, -t, &d))?)
                        }
                    };
                    let width = match scheme {
                        Scheme::TwoPoint => t,
                        Scheme::ThreePoint => 2.0 * t,
                    };
                    let ahead = o.gradient(&step(&x, t, &d))?;
                    let pairs = ahead.iter().zip(&from);
                    pairs.map(|(a, b)| (a - b) / width).collect()
                }
            };
            let curve = dot(&d, &hd);
            if (0.0..=3.0 * f64::EPSILON).contains(&curve) {
                solved = true;
                break;
            }
            if curve < 0.0 {
                if i == 0 {
                    // Not convex: down the gradient.
                    p = g.iter().map(|g| rr / curve * g).collect();
                }
                solved = true;
                break;
            }
            let alpha = rr / curve;
            p = step(&p, alpha, &d);
            r = step(&r, alpha, &hd);
            let next = dot(&r, &r);
            let beta = next / rr;
            d = d.iter().zip(&r).map(|(d, r)| beta * d - r).collect();
            rr = next;
        }
        if !solved {
            break Status::NotConvex;
        }
        let line = Line {
            x: &x,
            p: &p,
            g: &g,
            f: fx,
            before,
            c1: options.c1,
            c2: options.c2,
            steps: [1e-8, 50.0],
        };
        let found = search(&mut o, &line, &mut |_, _, _| true)?;
        last = Some(g);
        let Some(s) = found else {
            break Status::PrecisionLoss;
        };
        (before, fx) = (fx, s.f);
        x = step(&x, s.alpha, &p);
        moved = s.alpha.abs() * sum_abs(&p);
        nit += 1;
        if let Some(c) = &mut callback
            && c(&array(&x), fx)?
        {
            break 'main Status::Stopped;
        }
    };
    Ok(Minimum {
        x: array(&x),
        fun: fx,
        jac: last.map(|g| array(&g)),
        hess_inv: None,
        corrections: None,
        simplex: None,
        directions: None,
        hess: None,
        nit,
        nfev: o.nfev,
        njev: o.njev,
        nhev,
        status,
    })
}
