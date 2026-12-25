//! Quasi-Newton approximations of Hessians, as `scipy.optimize.BFGS` and `SR1`.

use faer::Mat;
use numers::{Array, Result};

use super::vector::{apply, array, dot, elements, from_matrix, matrix, norm, value};

/// An approximation of a Hessian that learns from the steps of a minimization.
pub trait HessianStrategy {
    /// Start anew with `n` variables.
    fn initialize(&mut self, n: usize) -> Result<()>;
    /// Learn from a step `dx` and the change `dg` of the gradient over it.
    fn update(&mut self, dx: &Array, dg: &Array) -> Result<()>;
    /// The product of the approximation with `p`.
    fn dot(&mut self, p: &Array) -> Result<Array>;
    /// The approximation, `(n, n)`.
    fn matrix(&mut self) -> Result<Array>;
}

/// Which update [`QuasiNewtonHessian`] makes.
#[derive(Clone, Copy, Debug)]
pub enum HessianUpdate {
    /// Broyden, Fletcher, Goldfarb and Shanno. A step along which the curvature is below
    /// `min_curvature` times that of the matrix is left out, or damped.
    Bfgs { min_curvature: f64, damped: bool },
    /// The symmetric update of rank 1, left out where its denominator is relatively below this.
    Sr1 { min_denominator: f64 },
}

/// What the matrix is before the first update.
#[derive(Clone, Debug)]
pub enum InitialScale {
    /// The identity, scaled by the curvature of the first step.
    Auto,
    /// The identity times a number.
    Number(f64),
    /// This symmetric matrix.
    Matrix(Array),
}

/// A dense approximation of a Hessian, or of its inverse.
#[derive(Clone, Debug)]
pub struct QuasiNewtonHessian {
    update: HessianUpdate,
    scale: InitialScale,
    inverse: bool,
    first: bool,
    m: Mat<f64>,
}

/// `m += a * x * y.T`
fn outer(m: &mut Mat<f64>, a: f64, x: &[f64], y: &[f64]) {
    for (j, &y) in y.iter().enumerate() {
        for (m, &x) in m.col_as_slice_mut(j).iter_mut().zip(x) {
            *m += a * x * y;
        }
    }
}

impl QuasiNewtonHessian {
    /// An approximation that [`initialize`](HessianStrategy::initialize) still has to size.
    pub fn new(update: HessianUpdate, scale: InitialScale) -> Self {
        QuasiNewtonHessian {
            update,
            scale,
            inverse: false,
            first: true,
            m: Mat::new(),
        }
    }

    /// Approximate the inverse of the Hessian instead.
    pub fn inverse(mut self, inverse: bool) -> Self {
        self.inverse = inverse;
        self
    }

    /// The curvature of one step: what the identity is multiplied by.
    fn auto_scale(&self, dx: &[f64], dg: &[f64]) -> f64 {
        let (ss, yy, ys) = (dot(dx, dx), dot(dg, dg), dot(dg, dx).abs());
        match (ys == 0.0 || yy == 0.0 || ss == 0.0, self.inverse) {
            (true, _) => 1.0,
            (false, false) => yy / ys,
            (false, true) => ys / yy,
        }
    }

    fn size(&self, given: usize) -> Result<()> {
        match given == self.m.nrows() {
            true => Ok(()),
            false => Err(value(format!(
                "A vector of {given} elements for a Hessian of {} variables.",
                self.m.nrows()
            ))),
        }
    }
}

impl HessianStrategy for QuasiNewtonHessian {
    fn initialize(&mut self, n: usize) -> Result<()> {
        (self.first, self.m) = (true, Mat::identity(n, n));
        Ok(())
    }

    fn update(&mut self, dx: &Array, dg: &Array) -> Result<()> {
        let (dx, dg) = (elements(dx)?, elements(dg)?);
        let n = self.m.nrows();
        self.size(dx.len())?;
        self.size(dg.len())?;
        if dx.iter().all(|&v| v == 0.0) || dg.iter().all(|&v| v == 0.0) {
            return Ok(());
        }
        if self.first {
            let scale = match &self.scale {
                InitialScale::Auto => Ok(self.auto_scale(&dx, &dg)),
                InitialScale::Number(s) => Ok(*s),
                InitialScale::Matrix(m) => Err(matrix(m, n, n)?),
            };
            match scale {
                Ok(s) => self.m = Mat::from_fn(n, n, |i, j| s * self.m[(i, j)]),
                Err(m) => self.m = m,
            }
            self.first = false;
        }
        let (w, mut z) = match self.inverse {
            false => (dx.clone(), dg.clone()),
            true => (dg.clone(), dx.clone()),
        };
        match self.update {
            HessianUpdate::Bfgs {
                min_curvature,
                damped,
            } => {
                let mut wz = dot(&w, &z);
                let mut mw = apply(&self.m, &w);
                let mut wmw = dot(&mw, &w);
                if wmw <= 0.0 {
                    // Rounding has made it indefinite.
                    let s = self.auto_scale(&dx, &dg);
                    self.m = Mat::from_fn(n, n, |i, j| if i == j { s } else { 0.0 });
                    mw = apply(&self.m, &w);
                    wmw = dot(&mw, &w);
                }
                if wz <= min_curvature * wmw {
                    if !damped {
                        return Ok(());
                    }
                    let part = (1.0 - min_curvature) / (1.0 - wz / wmw);
                    z = z
                        .iter()
                        .zip(&mw)
                        .map(|(z, m)| part * z + (1.0 - part) * m)
                        .collect();
                    wz = dot(&w, &z);
                }
                if self.inverse {
                    outer(&mut self.m, -1.0 / wz, &z, &mw);
                    outer(&mut self.m, -1.0 / wz, &mw, &z);
                    outer(&mut self.m, (wz + wmw) / (wz * wz), &z, &z);
                } else {
                    outer(&mut self.m, 1.0 / wz, &z, &z);
                    outer(&mut self.m, -1.0 / wmw, &mw, &mw);
                }
            }
            HessianUpdate::Sr1 { min_denominator } => {
                let mw = apply(&self.m, &w);
                let r: Vec<f64> = z.iter().zip(&mw).map(|(z, m)| z - m).collect();
                let denominator = dot(&w, &r);
                if denominator.abs() > min_denominator * norm(&w) * norm(&r) {
                    outer(&mut self.m, 1.0 / denominator, &r, &r);
                }
            }
        }
        // Rounding is not symmetric.
        for j in 0..n {
            for i in 0..j {
                self.m[(j, i)] = self.m[(i, j)];
            }
        }
        Ok(())
    }

    fn dot(&mut self, p: &Array) -> Result<Array> {
        let p = elements(p)?;
        self.size(p.len())?;
        Ok(array(&apply(&self.m, &p)))
    }

    fn matrix(&mut self) -> Result<Array> {
        Ok(from_matrix(&self.m))
    }
}
