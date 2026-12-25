//! A function with its gradient and Hessian, as `scipy.optimize`'s `ScalarFunction`: it stands at
//! one point, and counts what it computes there.

use std::rc::Rc;

use faer::Mat;
use numers::Result;

use super::diff::{Derivative, Objective, Scheme};
use super::hessian::HessianStrategy;
use super::vector::{apply, array, elements, matrix, norm, step, value};
use super::{Bounds, ProductFn, ScalarFn, VectorFn};

/// Where the Hessian comes from.
pub enum Curvature<'a> {
    /// A function that gives the matrix at a point.
    Matrix(VectorFn<'a>),
    /// A function that gives the product of the Hessian at a point with a vector.
    Product(ProductFn<'a>),
    /// Differences of the gradient along the vector.
    Differences(Scheme),
    /// An approximation that learns from the steps.
    Update(&'a mut dyn HessianStrategy),
}

pub(super) struct Smooth<'f, 'g, 'h> {
    pub o: Objective<'f, 'g>,
    pub curvature: Curvature<'h>,
    x: Vec<f64>,
    /// Shared with the model of the trust region at this point.
    matrix: Option<Rc<Mat<f64>>>,
    seen: bool,
    pub nhev: usize,
}

/// The values of a result of the user's function, which must be `n`.
fn sized(y: Vec<f64>, n: usize, what: &str) -> Result<Vec<f64>> {
    match y.len() == n {
        true => Ok(y),
        false => Err(value(format!(
            "The {what} has {} elements for {n} variables.",
            y.len()
        ))),
    }
}

impl<'f, 'g, 'h> Smooth<'f, 'g, 'h> {
    /// Evaluates everything at `x0`, as SciPy does before any step.
    pub fn new(
        f: ScalarFn<'f>,
        gradient: Derivative<'g>,
        mut curvature: Curvature<'h>,
        bounds: Bounds,
        x0: &[f64],
    ) -> Result<Self> {
        if matches!(curvature, Curvature::Differences(_))
            && matches!(gradient, Derivative::Approx(_))
        {
            return Err(value(
                "Whenever the gradient is estimated via finite-differences, we require the \
                 Hessian to be estimated using one of the quasi-Newton strategies.",
            ));
        }
        let mut o = Objective::new(f, gradient, bounds);
        o.value(x0)?;
        o.gradient(x0)?;
        if let Curvature::Update(s) = &mut curvature {
            s.initialize(x0.len())?;
        }
        // SciPy counts a call of the stand-in that it makes up where there are only products.
        let nhev = usize::from(matches!(curvature, Curvature::Product(_)));
        let mut new = Smooth {
            o,
            curvature,
            x: x0.to_vec(),
            matrix: None,
            seen: false,
            nhev,
        };
        new.hessian(x0)?;
        Ok(new)
    }

    /// Stand at `x`. An approximation of the Hessian learns from the step there.
    fn go(&mut self, x: &[f64]) -> Result<()> {
        if self.x == x {
            return Ok(());
        }
        if let Curvature::Update(strategy) = &mut self.curvature {
            let before = self.o.gradient(&self.x)?;
            let dx = step(x, -1.0, &self.x);
            let dg = step(&self.o.gradient(x)?, -1.0, &before);
            strategy.update(&array(&dx), &array(&dg))?;
        }
        self.x = x.to_vec();
        self.matrix = None;
        self.seen = false;
        Ok(())
    }

    pub fn value(&mut self, x: &[f64]) -> Result<f64> {
        self.go(x)?;
        self.o.value(x)
    }

    pub fn gradient(&mut self, x: &[f64]) -> Result<Vec<f64>> {
        self.go(x)?;
        self.o.gradient(x)
    }

    /// The Hessian at `x`, if it is a matrix that a function gives.
    pub fn hessian(&mut self, x: &[f64]) -> Result<Option<&Rc<Mat<f64>>>> {
        self.go(x)?;
        let n = x.len();
        match &mut self.curvature {
            Curvature::Matrix(h) => {
                if self.matrix.is_none() {
                    self.nhev += 1;
                    self.matrix = Some(Rc::new(matrix(&h(&array(x))?, n, n)?));
                }
                Ok(self.matrix.as_ref())
            }
            Curvature::Differences(_) => {
                // SciPy computes the gradient here again if it was computed elsewhere since.
                if !self.seen {
                    self.seen = true;
                    self.o.gradient(x)?;
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    /// The product of the Hessian at `x` with `p`.
    pub fn product(&mut self, x: &[f64], p: &[f64]) -> Result<Vec<f64>> {
        let n = x.len();
        if let Some(h) = self.hessian(x)? {
            return Ok(apply(h, p));
        }
        self.nhev += 1;
        match &mut self.curvature {
            Curvature::Matrix(_) => unreachable!("answered above"),
            Curvature::Product(h) => {
                let y = elements(&h(&array(x), &array(p))?)?;
                sized(y, n, "product with the Hessian")
            }
            Curvature::Update(s) => sized(elements(&s.dot(&array(p))?)?, n, "update"),
            Curvature::Differences(scheme) => {
                let scheme = *scheme;
                let size = norm(p);
                if size == 0.0 {
                    return Ok(vec![0.0; n]);
                }
                match scheme {
                    Scheme::TwoPoint => {
                        let t = f64::EPSILON.sqrt() / size;
                        let from = self.o.gradient(x)?;
                        let ahead = self.o.gradient_elsewhere(&step(x, t, p))?;
                        Ok(ahead.iter().zip(&from).map(|(a, b)| (a - b) / t).collect())
                    }
                    Scheme::ThreePoint => {
                        let t = 2.0 * f64::EPSILON.cbrt() / size;
                        let behind = self.o.gradient_elsewhere(&step(x, -t / 2.0, p))?;
                        let ahead = self.o.gradient_elsewhere(&step(x, t / 2.0, p))?;
                        let pairs = ahead.iter().zip(&behind);
                        Ok(pairs.map(|(a, b)| (a - b) / t).collect())
                    }
                }
            }
        }
    }
}
