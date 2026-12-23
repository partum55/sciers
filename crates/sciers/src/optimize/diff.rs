//! Derivatives from finite differences, as `scipy.optimize._numdiff`.

use faer::Mat;
use numers::{Array, Result};

use super::vector::{array, elements, from_matrix, matrix, value};
use super::{Bounds, ScalarFn, VectorFn};

/// The points at which finite differences evaluate a function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scheme {
    /// The point itself and one beside it.
    #[default]
    TwoPoint,
    /// One on each side, or two on one side next to a bound: twice the work, more digits.
    ThreePoint,
}

/// How to take finite differences. Steps hold one number, or one for each variable.
#[derive(Clone, Debug, Default)]
pub struct Differences {
    /// The points to use.
    pub scheme: Scheme,
    /// The steps; they win over `rel_step`.
    pub abs_step: Option<Vec<f64>>,
    /// The steps as parts of the variables. By default, steps are what balances the errors of
    /// truncation and rounding.
    pub rel_step: Option<Vec<f64>>,
}

/// Where derivatives come from.
pub enum Derivative<'a> {
    /// Finite differences.
    Approx(Differences),
    /// A function that gives the gradient, or the Jacobian with a row for each value.
    Exact(VectorFn<'a>),
}

impl Default for Derivative<'_> {
    fn default() -> Self {
        Derivative::Approx(Differences::default())
    }
}

fn check_steps(steps: &Option<Vec<f64>>, n: usize) -> Result<()> {
    match steps {
        Some(s) if s.len() != 1 && s.len() != n => {
            Err(value("Steps must be one number, or one for each variable."))
        }
        _ => Ok(()),
    }
}

impl Differences {
    /// The step for variable `i`, before bounds are looked at.
    fn step(&self, x: f64, i: usize) -> f64 {
        let eps = match self.scheme {
            Scheme::TwoPoint => f64::EPSILON.sqrt(),
            Scheme::ThreePoint => f64::EPSILON.cbrt(),
        };
        let sign = if x >= 0.0 { 1.0 } else { -1.0 };
        let default = eps * sign * x.abs().max(1.0);
        let pick = |s: &Vec<f64>| if s.len() == 1 { s[0] } else { s[i] };
        let h = match (&self.abs_step, &self.rel_step) {
            (Some(s), _) => pick(s),
            (None, Some(s)) => pick(s) * sign * x.abs(),
            (None, None) => return default,
        };
        if (x + h) - x == 0.0 { default } else { h }
    }

    /// The step that stays inside the bounds, and whether both points lie on one side.
    fn fit(&self, x: f64, h: f64, lower: f64, upper: f64) -> (f64, bool) {
        let one_sided = self.scheme == Scheme::TwoPoint;
        if lower == f64::NEG_INFINITY && upper == f64::INFINITY {
            return if one_sided {
                (h, true)
            } else {
                (h.abs(), false)
            };
        }
        let (below, above) = (x - lower, upper - x);
        if one_sided {
            let violated = x + h < lower || x + h > upper;
            return if h.abs() <= below.max(above) {
                (if violated { -h } else { h }, true)
            } else if above >= below {
                (above, true)
            } else {
                (-below, true)
            };
        }
        let h = h.abs();
        if below >= h && above >= h {
            return (h, false);
        }
        let side = if above >= below {
            h.min(0.5 * above)
        } else {
            -h.min(0.5 * below)
        };
        let least = above.min(below);
        if side.abs() <= least {
            (least, false)
        } else {
            (side, true)
        }
    }

    /// The Jacobian of `f` at `x`, where it is `f0`, with a row for each value.
    pub(super) fn jacobian(
        &self,
        f: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
        x: &[f64],
        f0: &[f64],
        bounds: &Bounds,
    ) -> Result<Mat<f64>> {
        check_steps(&self.abs_step, x.len())?;
        check_steps(&self.rel_step, x.len())?;
        let mut out = Mat::zeros(f0.len(), x.len());
        let mut call = |x: &[f64]| {
            let y = f(x)?;
            match y.len() == f0.len() {
                true => Ok(y),
                false => Err(value("The function gives results of different sizes.")),
            }
        };
        let mut at = x.to_vec();
        for i in 0..x.len() {
            let (lower, upper) = (bounds.lower[i], bounds.upper[i]);
            if lower == upper {
                continue; // a fixed variable, which has no step
            }
            let (h, one_sided) = self.fit(x[i], self.step(x[i], i), lower, upper);
            let mut go = |to: f64| {
                at[i] = to;
                let y = call(&at);
                at[i] = x[i];
                y
            };
            let col = out.col_as_slice_mut(i);
            match (self.scheme, one_sided) {
                (Scheme::TwoPoint, _) => {
                    let y = go(x[i] + h)?;
                    let dx = (x[i] + h) - x[i];
                    for ((o, y), f0) in col.iter_mut().zip(y).zip(f0) {
                        *o = (y - f0) / dx;
                    }
                }
                (_, true) => {
                    let (y1, y2) = (go(x[i] + h)?, go(x[i] + 2.0 * h)?);
                    let dx = (x[i] + 2.0 * h) - x[i];
                    for (((o, y1), y2), f0) in col.iter_mut().zip(y1).zip(y2).zip(f0) {
                        *o = (-3.0 * f0 + 4.0 * y1 - y2) / dx;
                    }
                }
                (_, false) => {
                    let (y1, y2) = (go(x[i] - h)?, go(x[i] + h)?);
                    let dx = (x[i] + h) - (x[i] - h);
                    for ((o, y1), y2) in col.iter_mut().zip(y1).zip(y2) {
                        *o = (y2 - y1) / dx;
                    }
                }
            }
        }
        Ok(out)
    }
}

/// The Jacobian of `f` at `x`, of shape `(m, n)`, by finite differences inside `bounds`.
pub fn approx_derivative(
    f: VectorFn<'_>,
    x: &Array,
    how: &Differences,
    bounds: Option<&Bounds>,
) -> Result<Array> {
    let x = elements(x)?;
    let bounds = bounds.cloned().unwrap_or_else(|| Bounds::none(x.len()));
    bounds.check(x.len())?;
    let mut call = |x: &[f64]| elements(&f(&array(x))?);
    let f0 = call(&x)?;
    Ok(from_matrix(&how.jacobian(&mut call, &x, &f0, &bounds)?))
}

/// A function with its gradient, which remembers the last point.
pub(super) struct Objective<'f, 'g> {
    fun: ScalarFn<'f>,
    gradient: Derivative<'g>,
    bounds: Bounds,
    x: Vec<f64>,
    f: Option<f64>,
    g: Option<Vec<f64>>,
    pub nfev: usize,
    pub njev: usize,
}

impl<'f, 'g> Objective<'f, 'g> {
    pub fn new(fun: ScalarFn<'f>, gradient: Derivative<'g>, bounds: Bounds) -> Self {
        Objective {
            fun,
            gradient,
            bounds,
            x: Vec::new(),
            f: None,
            g: None,
            nfev: 0,
            njev: 0,
        }
    }

    fn go(&mut self, x: &[f64]) {
        if self.x != x {
            self.x = x.to_vec();
            self.f = None;
            self.g = None;
        }
    }

    pub fn value(&mut self, x: &[f64]) -> Result<f64> {
        self.go(x);
        if let Some(f) = self.f {
            return Ok(f);
        }
        self.nfev += 1;
        let f = (self.fun)(&array(x))?;
        self.f = Some(f);
        Ok(f)
    }

    pub fn gradient(&mut self, x: &[f64]) -> Result<Vec<f64>> {
        self.go(x);
        if let Some(g) = &self.g {
            return Ok(g.clone());
        }
        let f0 = match self.gradient {
            Derivative::Approx(_) => self.value(x)?,
            Derivative::Exact(_) => 0.0,
        };
        self.njev += 1;
        let g = match &mut self.gradient {
            Derivative::Exact(g) => {
                let g = elements(&g(&array(x))?)?;
                if g.len() != x.len() {
                    return Err(value(format!(
                        "The gradient has {} elements for {} variables.",
                        g.len(),
                        x.len()
                    )));
                }
                g
            }
            Derivative::Approx(d) => {
                let (fun, nfev) = (&mut self.fun, &mut self.nfev);
                let mut call = |x: &[f64]| {
                    *nfev += 1;
                    Ok(vec![fun(&array(x))?])
                };
                let j = d.jacobian(&mut call, x, &[f0], &self.bounds)?;
                (0..x.len()).map(|i| j[(0, i)]).collect()
            }
        };
        self.g = Some(g.clone());
        Ok(g)
    }
}

/// A vector function with its Jacobian.
pub(super) struct System<'f, 'j> {
    fun: VectorFn<'f>,
    jacobian: Derivative<'j>,
    bounds: Bounds,
}

impl<'f, 'j> System<'f, 'j> {
    pub fn new(fun: VectorFn<'f>, jacobian: Derivative<'j>, bounds: Bounds) -> Self {
        System {
            fun,
            jacobian,
            bounds,
        }
    }

    pub fn value(&mut self, x: &[f64]) -> Result<Vec<f64>> {
        elements(&(self.fun)(&array(x))?)
    }

    /// The Jacobian at `x`, where the function is `f`.
    pub fn jacobian(&mut self, x: &[f64], f: &[f64]) -> Result<Mat<f64>> {
        match &mut self.jacobian {
            Derivative::Exact(j) => matrix(&j(&array(x))?, f.len(), x.len()),
            Derivative::Approx(d) => {
                let fun = &mut self.fun;
                let mut call = |x: &[f64]| elements(&fun(&array(x))?);
                d.jacobian(&mut call, x, f, &self.bounds)
            }
        }
    }
}
