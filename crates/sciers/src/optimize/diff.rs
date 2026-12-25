//! Derivatives from finite differences, as `scipy.optimize._numdiff`.

use std::borrow::Cow;

use faer::Mat;
use numers::{Array, DType, Result};

use super::vector::{array, elements, from_matrix, matrix, value};
use super::{Bounds, ScalarFn, VectorFn};
use crate::integrate::Pattern;

/// What gets the derivatives of a column: its number, and the one in each row.
type Column<'a> = dyn FnMut(usize, &dyn Fn(usize) -> f64) + 'a;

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
        let mut out = Mat::zeros(f0.len(), x.len());
        let each: Vec<Vec<usize>> = (0..x.len()).map(|i| vec![i]).collect();
        self.columns(f, x, f0, bounds, &each, &mut |j, d| {
            for (i, o) in out.col_as_slice_mut(j).iter_mut().enumerate() {
                *o = d(i);
            }
        })?;
        Ok(out)
    }

    /// The differences along the columns: those of one group are moved at once, and `column`
    /// gets each of them with its derivative in every row.
    pub(super) fn columns(
        &self,
        f: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
        x: &[f64],
        f0: &[f64],
        bounds: &Bounds,
        groups: &[Vec<usize>],
        column: &mut Column<'_>,
    ) -> Result<()> {
        check_steps(&self.abs_step, x.len())?;
        check_steps(&self.rel_step, x.len())?;
        let mut call = |x: &[f64]| {
            let y = f(x)?;
            match y.len() == f0.len() {
                true => Ok(y),
                false => Err(value("The function gives results of different sizes.")),
            }
        };
        let two_point = self.scheme == Scheme::TwoPoint;
        for group in groups {
            // A fixed variable has no step.
            let steps: Vec<(usize, f64, bool)> = group
                .iter()
                .filter(|&&i| bounds.lower[i] != bounds.upper[i])
                .map(|&i| {
                    let h = self.step(x[i], i);
                    let (h, one_sided) = self.fit(x[i], h, bounds.lower[i], bounds.upper[i]);
                    (i, h, one_sided)
                })
                .collect();
            if steps.is_empty() {
                continue;
            }
            // The one point of two, or both of three.
            let (mut first, mut second) = (x.to_vec(), x.to_vec());
            for &(i, h, one_sided) in &steps {
                (first[i], second[i]) = match (two_point, one_sided) {
                    (true, _) => (x[i] + h, x[i]),
                    (false, true) => (x[i] + h, x[i] + 2.0 * h),
                    (false, false) => (x[i] - h, x[i] + h),
                };
            }
            let y1 = call(&first)?;
            let y2 = match two_point {
                true => Vec::new(),
                false => call(&second)?,
            };
            for &(j, _, one_sided) in &steps {
                match (two_point, one_sided) {
                    (true, _) => {
                        let dx = first[j] - x[j];
                        column(j, &|i| (y1[i] - f0[i]) / dx);
                    }
                    (false, true) => {
                        let dx = second[j] - x[j];
                        column(j, &|i| (-3.0 * f0[i] + 4.0 * y1[i] - y2[i]) / dx);
                    }
                    (false, false) => {
                        let dx = second[j] - first[j];
                        column(j, &|i| (y2[i] - y1[i]) / dx);
                    }
                }
            }
        }
        Ok(())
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

    /// The exact gradient at a point other than the one stood at, which stays.
    pub(super) fn gradient_elsewhere(&mut self, x: &[f64]) -> Result<Vec<f64>> {
        let (here, f, g) = (std::mem::take(&mut self.x), self.f.take(), self.g.take());
        let there = self.gradient(x);
        (self.x, self.f, self.g) = (here, f, g);
        there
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

/// `how`, with the steps for single precision where the function is that rough and no steps are asked for.
fn in_precision<'a>(how: &'a Differences, single: bool, x: &[f64]) -> Cow<'a, Differences> {
    if !single || how.abs_step.is_some() || how.rel_step.is_some() {
        return Cow::Borrowed(how);
    }
    let eps = match how.scheme {
        Scheme::TwoPoint => f64::from(f32::EPSILON).sqrt(),
        Scheme::ThreePoint => f64::from(f32::EPSILON).cbrt(),
    };
    let step = |&x: &f64| eps * if x >= 0.0 { 1.0 } else { -1.0 } * x.abs().max(1.0);
    Cow::Owned(Differences {
        abs_step: Some(x.iter().map(step).collect()),
        ..how.clone()
    })
}

/// A vector function with its Jacobian.
pub(super) struct System<'f, 'j> {
    fun: VectorFn<'f>,
    jacobian: Derivative<'j>,
    bounds: Bounds,
    /// The function has given values in single precision.
    single: bool,
}

impl<'f, 'j> System<'f, 'j> {
    pub fn new(fun: VectorFn<'f>, jacobian: Derivative<'j>, bounds: Bounds) -> Self {
        System {
            fun,
            jacobian,
            bounds,
            single: false,
        }
    }

    pub fn value(&mut self, x: &[f64]) -> Result<Vec<f64>> {
        let y = (self.fun)(&array(x))?;
        self.single |= y.dtype() == DType::F32;
        elements(&y)
    }

    /// The entries of `pattern` in the Jacobian from differences, where the columns of each of
    /// `groups` have no row in common.
    pub fn sparse_differences(
        &mut self,
        x: &[f64],
        f: &[f64],
        how: &Differences,
        pattern: &Pattern,
        groups: &[Vec<usize>],
    ) -> Result<Vec<f64>> {
        let mut out = vec![0.0; pattern.row.len()];
        let fun = &mut self.fun;
        let mut call = |x: &[f64]| elements(&fun(&array(x))?);
        let how = in_precision(how, self.single, x);
        how.columns(&mut call, x, f, &self.bounds, groups, &mut |j, d| {
            let at = pattern.ptr[j];
            for (out, &i) in out[at..].iter_mut().zip(pattern.column(j)) {
                *out = d(i);
            }
        })?;
        Ok(out)
    }

    /// The Jacobian at `x`, where the function is `f`.
    pub fn jacobian(&mut self, x: &[f64], f: &[f64]) -> Result<Mat<f64>> {
        match &mut self.jacobian {
            Derivative::Exact(j) => matrix(&j(&array(x))?, f.len(), x.len()),
            Derivative::Approx(d) => {
                let fun = &mut self.fun;
                let mut call = |x: &[f64]| elements(&fun(&array(x))?);
                in_precision(d, self.single, x).jacobian(&mut call, x, f, &self.bounds)
            }
        }
    }
}
