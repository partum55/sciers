//! The solution between the ends of steps.

use faer::c64;
use numers::{Array, Result};

use crate::field::{Field, store};
use crate::integrate::{by, value};

/// The solution inside one step.
#[derive(Clone, Debug)]
pub(super) enum Interpolant<T> {
    Constant(Vec<T>),
    /// `y_old + scale * (q[0] x + q[1] x^2 + ...)`, with `x` from 0 to 1.
    Powers {
        y_old: Vec<T>,
        scale: f64,
        q: Vec<Vec<T>>,
    },
    /// The nested form of DOP853.
    Nested {
        y_old: Vec<T>,
        f: Vec<Vec<T>>,
    },
    /// Newton's form with backward differences.
    Differences {
        h: f64,
        d: Vec<Vec<T>>,
    },
    /// `y[0] + y[1] x + y[2] x^2 + ...`, with `x` the distance from the end in steps of `h`.
    Nordsieck {
        h: f64,
        y: Vec<Vec<T>>,
    },
}

impl<T: Field> Interpolant<T> {
    fn len(&self) -> usize {
        match self {
            Interpolant::Constant(y) => y.len(),
            Interpolant::Powers { y_old, .. } | Interpolant::Nested { y_old, .. } => y_old.len(),
            Interpolant::Differences { d: y, .. } | Interpolant::Nordsieck { y, .. } => y[0].len(),
        }
    }

    pub fn at(&self, t_old: f64, t_new: f64, t: f64) -> Vec<T> {
        let x = (t - t_old) / (t_new - t_old);
        let add = |y: &mut [T], a: f64, k: &[T]| {
            for (y, &k) in y.iter_mut().zip(k) {
                *y += by(k, a);
            }
        };
        match self {
            Interpolant::Constant(y) => y.clone(),
            Interpolant::Powers { y_old, scale, q } => {
                let mut sum = vec![T::zero(); y_old.len()];
                let mut p = 1.0;
                for q in q {
                    p *= x;
                    add(&mut sum, p, q);
                }
                let mut y = y_old.clone();
                add(&mut y, *scale, &sum);
                y
            }
            Interpolant::Nested { y_old, f } => {
                let mut y = vec![T::zero(); y_old.len()];
                for (i, f) in f.iter().rev().enumerate() {
                    let times = if i % 2 == 0 { x } else { 1.0 - x };
                    for (y, &f) in y.iter_mut().zip(f) {
                        *y = by(*y + f, times);
                    }
                }
                add(&mut y, 1.0, y_old);
                y
            }
            Interpolant::Differences { h, d } => {
                let mut y = vec![T::zero(); d[0].len()];
                let mut p = 1.0;
                for (i, d) in d[1..].iter().enumerate() {
                    let i = i as f64;
                    p *= (t - (t_new - h * i)) / (h * (1.0 + i));
                    add(&mut y, p, d);
                }
                add(&mut y, 1.0, &d[0]);
                y
            }
            Interpolant::Nordsieck { h, y } => {
                let mut sum = vec![T::zero(); y[0].len()];
                let mut p = 1.0;
                for y in y {
                    add(&mut sum, p, y);
                    p *= (t - t_new) / h;
                }
                sum
            }
        }
    }

    /// One column for each `t`.
    fn columns(&self, t_old: f64, t_new: f64, ts: &[f64]) -> Result<Array> {
        let (n, m) = (self.len(), ts.len());
        let mut out = vec![T::zero(); n * m];
        for (j, &t) in ts.iter().enumerate() {
            for (i, y) in self.at(t_old, t_new, t).into_iter().enumerate() {
                out[i * m + j] = y;
            }
        }
        store(out, &[n, m])
    }
}

#[derive(Clone, Debug)]
enum Kind {
    Real(Interpolant<f64>),
    Complex(Interpolant<c64>),
}

/// The solution inside one step of an [`OdeSolver`](super::OdeSolver).
#[derive(Clone, Debug)]
pub struct DenseOutput {
    /// Where the step started.
    pub t_old: f64,
    /// Where it ended.
    pub t: f64,
    kind: Kind,
}

impl DenseOutput {
    pub(super) fn real(t_old: f64, t: f64, y: Interpolant<f64>) -> Self {
        let kind = Kind::Real(y);
        DenseOutput { t_old, t, kind }
    }

    pub(super) fn complex(t_old: f64, t: f64, y: Interpolant<c64>) -> Self {
        let kind = Kind::Complex(y);
        DenseOutput { t_old, t, kind }
    }

    /// The solution at `t`.
    pub fn at(&self, t: f64) -> Result<Array> {
        match &self.kind {
            Kind::Real(y) => store(y.at(self.t_old, self.t, t), &[y.len()]),
            Kind::Complex(y) => store(y.at(self.t_old, self.t, t), &[y.len()]),
        }
    }

    /// The solution at each of `ts`, in the columns of a matrix.
    pub fn at_each(&self, ts: &[f64]) -> Result<Array> {
        match &self.kind {
            Kind::Real(y) => y.columns(self.t_old, self.t, ts),
            Kind::Complex(y) => y.columns(self.t_old, self.t, ts),
        }
    }
}

/// `scipy.integrate.OdeSolution`: the solution over all steps.
#[derive(Clone, Debug)]
pub struct OdeSolution {
    ts: Vec<f64>,
    steps: Vec<DenseOutput>,
    later: bool,
}

impl OdeSolution {
    /// From the ends of the steps, first the start, and the solution inside each. At the end of a
    /// step both that and the next one have a solution; `later` takes the next one.
    pub fn new(ts: Vec<f64>, steps: Vec<DenseOutput>, later: bool) -> Result<Self> {
        let up = ts.windows(2).all(|w| w[1] > w[0]);
        let down = ts.windows(2).all(|w| w[1] < w[0]);
        if !(up || down || (ts.len() == 2 && ts[0] == ts[1])) {
            return Err(value("`ts` must be strictly increasing or decreasing."));
        }
        if steps.is_empty() || ts.len() != steps.len() + 1 {
            return Err(value(
                "Numbers of time stamps and interpolants don't match.",
            ));
        }
        Ok(OdeSolution { ts, steps, later })
    }

    /// The ends of the steps.
    pub fn ts(&self) -> &[f64] {
        &self.ts
    }

    /// The solution inside each step.
    pub fn steps(&self) -> &[DenseOutput] {
        &self.steps
    }

    /// The solution at `t`; outside of the steps, that of the first or the last one goes on.
    pub fn at(&self, t: f64) -> Result<Array> {
        let direction = if self.ts[self.ts.len() - 1] >= self.ts[0] {
            1.0
        } else {
            -1.0
        };
        let before = |&end: &f64| {
            let d = direction * (t - end);
            d > 0.0 || (self.later && d == 0.0)
        };
        let i = self.ts.partition_point(before);
        self.steps[i.clamp(1, self.steps.len()) - 1].at(t)
    }
}
