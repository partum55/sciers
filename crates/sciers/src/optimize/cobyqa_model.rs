//! The quadratic models of COBYQA, after `cobyqa/models.py` (T. M. Ragonneau and Z. Zhang): the interpolation points
//! and Powell's least Frobenius norm updates of the models through them.

use faer::{Mat, Side};

use super::cobyla::first_greatest;
use super::vector::{dot, step};
use crate::field::mul;

const EPS: f64 = f64::EPSILON;

/// The interpolation system of the points, factorized.
struct System {
    values: Vec<f64>,
    vectors: Mat<f64>,
    scaling: Vec<f64>,
    finite: bool,
}

/// The points `base + points[k]`.
pub(super) struct Interpolation {
    pub base: Vec<f64>,
    points: Vec<Vec<f64>>,
    system: std::cell::OnceCell<Option<System>>,
}

impl Interpolation {
    /// `base` moved so that the first points are inside the bounds, and the points around it.
    pub fn new(mut base: Vec<f64>, xl: &[f64], xu: &[f64], radius: f64, count: usize) -> Self {
        let n = base.len();
        let mut near_low = vec![false; n];
        let mut near_high = vec![false; n];
        for i in 0..n {
            near_low[i] = base[i] <= xl[i] + 0.5 * radius;
            if near_low[i] {
                base[i] = xl[i];
            }
            if xl[i] + 0.5 * radius < base[i] && base[i] <= xl[i] + radius {
                base[i] = (xl[i] + radius).min(xu[i]);
            }
            near_high[i] = base[i] >= xu[i] - 0.5 * radius;
            if near_high[i] {
                base[i] = xu[i];
            }
            if base[i] < xu[i] - 0.5 * radius && xu[i] - radius <= base[i] {
                base[i] = (xu[i] - radius).max(xl[i]);
            }
        }
        let mut points = vec![vec![0.0; n]; count];
        for k in 1..count {
            if k <= n {
                points[k][k - 1] = if near_high[k - 1] { -radius } else { radius };
            } else if k <= 2 * n {
                let i = k - n - 1;
                points[k][i] = if near_low[i] {
                    2.0 * radius
                } else if near_high[i] {
                    -2.0 * radius
                } else {
                    -radius
                };
            } else {
                let spread = (k - n - 1) / n;
                let first = k - (1 + spread) * n - 1;
                let second = (first + spread) % n;
                points[k][first] = points[first + 1][first];
                points[k][second] = points[second + 1][second];
            }
        }
        Interpolation {
            base,
            points,
            system: Default::default(),
        }
    }

    pub fn n(&self) -> usize {
        self.base.len()
    }

    pub fn count(&self) -> usize {
        self.points.len()
    }

    /// The points less the base.
    pub fn offsets(&self) -> &[Vec<f64>] {
        &self.points
    }

    pub fn point(&self, k: usize) -> Vec<f64> {
        step(&self.base, 1.0, &self.points[k])
    }

    fn offset_of(&self, x: &[f64]) -> Vec<f64> {
        step(x, -1.0, &self.base)
    }

    fn factorize(&self) -> Option<System> {
        let (n, count) = (self.n(), self.count());
        let size = count + n + 1;
        let scale = self
            .points
            .iter()
            .map(|p| dot(p, p).sqrt())
            .fold(EPS, |m, v| if v.is_nan() || v > m { v } else { m });
        let scaled: Vec<Vec<f64>> = self
            .points
            .iter()
            .map(|p| p.iter().map(|v| v / scale).collect())
            .collect();
        let mut a = Mat::<f64>::zeros(size, size);
        for i in 0..count {
            for j in 0..count {
                let d = dot(&scaled[i], &scaled[j]);
                a[(i, j)] = 0.5 * (d * d);
            }
            a[(i, count)] = 1.0;
            a[(count, i)] = 1.0;
            for k in 0..n {
                a[(i, count + 1 + k)] = scaled[i][k];
                a[(count + 1 + k, i)] = scaled[i][k];
            }
        }
        let squared = scale * scale;
        let mut scaling = vec![1.0 / squared; count];
        scaling.push(squared);
        scaling.extend(std::iter::repeat_n(scale, n));
        let finite = (0..size).all(|j| a.col_as_slice(j).iter().all(|v| v.is_finite()));
        if !finite {
            return None;
        }
        let eigen = a.self_adjoint_eigen(Side::Lower).ok()?;
        let values = eigen.S().column_vector();
        Some(System {
            values: (0..size).map(|i| values[i]).collect(),
            vectors: eigen.U().to_owned(),
            scaling,
            finite,
        })
    }

    /// The solutions of the interpolation system for the right-hand sides `rhs`, and whether it is ill-conditioned.
    fn solve(&self, rhs: Mat<f64>) -> Option<(Mat<f64>, bool)> {
        let system = self.system.get_or_init(|| self.factorize()).as_ref()?;
        let size = rhs.nrows();
        let mut rhs = rhs;
        for j in 0..rhs.ncols() {
            for i in 0..size {
                rhs[(i, j)] *= system.scaling[i];
            }
        }
        if !system.finite
            || !(0..rhs.ncols()).all(|j| rhs.col_as_slice(j).iter().all(|v| v.is_finite()))
        {
            return None;
        }
        let large: Vec<usize> = (0..size)
            .filter(|&i| system.values[i].abs() > EPS)
            .collect();
        let vectors = Mat::from_fn(size, large.len(), |i, j| system.vectors[(i, large[j])]);
        let mut middle = mul(vectors.transpose(), rhs.as_ref());
        for j in 0..middle.ncols() {
            for (i, &k) in large.iter().enumerate() {
                middle[(i, j)] *= 1.0 / system.values[k];
            }
        }
        let mut x = mul(vectors.as_ref(), middle.as_ref());
        for j in 0..x.ncols() {
            for i in 0..size {
                x[(i, j)] *= system.scaling[i];
            }
        }
        Some((x, large.len() < size))
    }
}

/// `c + g @ d + d @ H @ d / 2` with `d` from the base of the interpolation points, where
/// `H = dense + sum(weights[k] * p_k * p_k^T)`.
pub(super) struct Quadratic {
    constant: f64,
    gradient: Vec<f64>,
    weights: Vec<f64>,
    /// The explicit part of the Hessian, by columns.
    dense: Vec<Vec<f64>>,
}

impl Quadratic {
    /// The model of least Frobenius norm that takes `values` at the points.
    pub fn new(at: &Interpolation, values: &[f64]) -> Option<Quadratic> {
        let n = at.n();
        let (constant, gradient, weights, _) = Self::fit(at, values)?;
        Some(Quadratic {
            constant,
            gradient,
            weights,
            dense: vec![vec![0.0; n]; n],
        })
    }

    #[allow(clippy::type_complexity)]
    fn fit(at: &Interpolation, values: &[f64]) -> Option<(f64, Vec<f64>, Vec<f64>, bool)> {
        let (n, count) = (at.n(), at.count());
        let rhs = Mat::from_fn(
            count + n + 1,
            1,
            |i, _| if i < count { values[i] } else { 0.0 },
        );
        let (x, ill) = at.solve(rhs)?;
        let x = x.col_as_slice(0);
        Some((x[count], x[count + 1..].to_vec(), x[..count].to_vec(), ill))
    }

    fn dense_times(&self, v: &[f64]) -> Vec<f64> {
        self.dense.iter().map(|c| dot(c, v)).collect()
    }

    pub fn value(&self, x: &[f64], at: &Interpolation) -> f64 {
        let d = at.offset_of(x);
        let implicit: f64 = self
            .weights
            .iter()
            .zip(&at.points)
            .map(|(w, p)| {
                let along = dot(p, &d);
                w * (along * along)
            })
            .sum();
        self.constant + dot(&self.gradient, &d) + 0.5 * (implicit + dot(&d, &self.dense_times(&d)))
    }

    pub fn hess_prod(&self, v: &[f64], at: &Interpolation) -> Vec<f64> {
        let mut out = self.dense_times(v);
        for (w, p) in self.weights.iter().zip(&at.points) {
            let scale = w * dot(p, v);
            for (o, &p) in out.iter_mut().zip(p) {
                *o += p * scale;
            }
        }
        out
    }

    pub fn gradient(&self, x: &[f64], at: &Interpolation) -> Vec<f64> {
        step(&self.gradient, 1.0, &self.hess_prod(&at.offset_of(x), at))
    }

    pub fn curvature(&self, v: &[f64], at: &Interpolation) -> f64 {
        let implicit: f64 = self
            .weights
            .iter()
            .zip(&at.points)
            .map(|(w, p)| {
                let along = dot(p, v);
                w * (along * along)
            })
            .sum();
        dot(v, &self.dense_times(v)) + implicit
    }

    /// Point `k` has moved from `old`, and the model is to change by `changes` at the points.
    fn update(
        &mut self,
        at: &Interpolation,
        k: usize,
        old: &[f64],
        changes: &[f64],
    ) -> Option<bool> {
        for (column, &o) in self.dense.iter_mut().zip(old) {
            let scale = self.weights[k] * o;
            for (h, &v) in column.iter_mut().zip(old) {
                *h += scale * v;
            }
        }
        self.weights[k] = 0.0;
        let (constant, gradient, weights, ill) = Self::fit(at, changes)?;
        self.constant += constant;
        self.gradient = step(&self.gradient, 1.0, &gradient);
        self.weights = step(&self.weights, 1.0, &weights);
        Some(ill)
    }

    fn shift(&mut self, at: &Interpolation, base: &[f64]) {
        let constant = self.value(base, at);
        let gradient = self.gradient(base, at);
        self.constant = constant;
        self.gradient = gradient;
        let shift = step(base, -1.0, &at.base);
        let mut w = vec![0.0; shift.len()];
        for (&weight, p) in self.weights.iter().zip(&at.points) {
            for i in 0..w.len() {
                w[i] += (p[i] - 0.5 * shift[i]) * weight;
            }
        }
        for j in 0..w.len() {
            for i in 0..w.len() {
                self.dense[j][i] += shift[i] * w[j] + shift[j] * w[i];
            }
        }
    }
}

/// The values at a point: of the function and of the constraints `ub <= 0` and `eq = 0`.
#[derive(Clone, Debug)]
pub(super) struct Values {
    pub fun: f64,
    pub ub: Vec<f64>,
    pub eq: Vec<f64>,
}

/// The models of the function and of each nonlinear constraint.
pub(super) struct Models {
    pub at: Interpolation,
    pub values: Vec<Values>,
    pub fun: Quadratic,
    pub ub: Vec<Quadratic>,
    pub eq: Vec<Quadratic>,
}

impl Models {
    fn fit_all(
        at: &Interpolation,
        values: &[Values],
    ) -> Option<(Quadratic, Vec<Quadratic>, Vec<Quadratic>)> {
        let fun: Vec<f64> = values.iter().map(|v| v.fun).collect();
        let ub = (0..values[0].ub.len())
            .map(|i| Quadratic::new(at, &values.iter().map(|v| v.ub[i]).collect::<Vec<_>>()))
            .collect::<Option<_>>()?;
        let eq = (0..values[0].eq.len())
            .map(|i| Quadratic::new(at, &values.iter().map(|v| v.eq[i]).collect::<Vec<_>>()))
            .collect::<Option<_>>()?;
        Some((Quadratic::new(at, &fun)?, ub, eq))
    }

    pub fn new(at: Interpolation, values: Vec<Values>) -> Option<Models> {
        let (fun, ub, eq) = Self::fit_all(&at, &values)?;
        Some(Models {
            at,
            values,
            fun,
            ub,
            eq,
        })
    }

    /// Fit the models anew, forgetting what the updates have kept.
    pub fn reset(&mut self) -> Option<()> {
        (self.fun, self.ub, self.eq) = Self::fit_all(&self.at, &self.values)?;
        Some(())
    }

    pub fn ub(&self, x: &[f64]) -> Vec<f64> {
        self.ub.iter().map(|m| m.value(x, &self.at)).collect()
    }

    pub fn eq(&self, x: &[f64]) -> Vec<f64> {
        self.eq.iter().map(|m| m.value(x, &self.at)).collect()
    }

    pub fn ub_gradients(&self, x: &[f64]) -> Vec<Vec<f64>> {
        self.ub.iter().map(|m| m.gradient(x, &self.at)).collect()
    }

    pub fn eq_gradients(&self, x: &[f64]) -> Vec<Vec<f64>> {
        self.eq.iter().map(|m| m.gradient(x, &self.at)).collect()
    }

    /// Put the point `x` with the values `new` in place of point `k`; whether the system is ill-conditioned.
    pub fn replace(&mut self, k: usize, x: &[f64], new: Values) -> Option<bool> {
        let count = self.at.count();
        let changes = |change: f64| -> Vec<f64> {
            (0..count)
                .map(|i| if i == k { change } else { 0.0 })
                .collect()
        };
        let fun = changes(new.fun - self.fun.value(x, &self.at));
        let ub: Vec<_> = self
            .ub(x)
            .iter()
            .zip(&new.ub)
            .map(|(m, v)| changes(v - m))
            .collect();
        let eq: Vec<_> = self
            .eq(x)
            .iter()
            .zip(&new.eq)
            .map(|(m, v)| changes(v - m))
            .collect();
        self.values[k] = new;
        let old = self.at.points[k].clone();
        self.at.points[k] = self.at.offset_of(x);
        self.at.system = Default::default();
        let mut ill = self.fun.update(&self.at, k, &old, &fun)?;
        for (model, changes) in self
            .ub
            .iter_mut()
            .zip(&ub)
            .chain(self.eq.iter_mut().zip(&eq))
        {
            ill |= model.update(&self.at, k, &old, changes)?;
        }
        Some(ill)
    }

    /// The denominators of Powell's updating formula for the new point `x` in place of each point.
    pub fn determinants(&self, x: &[f64], only: Option<usize>) -> Option<Vec<f64>> {
        let (n, count) = (self.at.n(), self.at.count());
        let size = count + n + 1;
        let shift = self.at.offset_of(x);
        let column = Mat::from_fn(size, 1, |i, _| {
            if i < count {
                let along = dot(&self.at.points[i], &shift);
                0.5 * (along * along)
            } else if i == count {
                1.0
            } else {
                shift[i - count - 1]
            }
        });
        let (solved, _) = self.at.solve(column.clone())?;
        let squared = dot(&shift, &shift);
        let beta = 0.5 * (squared * squared) - dot(column.col_as_slice(0), solved.col_as_slice(0));
        let which: Vec<usize> = match only {
            Some(k) => vec![k],
            None => (0..count).collect(),
        };
        let units = Mat::from_fn(size, which.len(), |i, j| f64::from(u8::from(i == which[j])));
        let (inverse, _) = self.at.solve(units)?;
        Some(
            which
                .iter()
                .enumerate()
                .map(|(j, &k)| {
                    let tau = solved[(k, 0)];
                    inverse[(k, j)] * beta + tau * tau
                })
                .collect(),
        )
    }

    /// Move the base of the models to `base`.
    pub fn shift(&mut self, base: &[f64]) {
        let at = &self.at;
        self.fun.shift(at, base);
        for model in self.ub.iter_mut().chain(&mut self.eq) {
            model.shift(at, base);
        }
        let shift = step(base, -1.0, &self.at.base);
        self.at.base = step(&self.at.base, 1.0, &shift);
        for p in &mut self.at.points {
            *p = step(p, -1.0, &shift);
        }
        self.at.system = Default::default();
    }

    /// The place where `weights * |sigma|` is largest, and its distance from point `best`.
    pub fn farthest(
        &self,
        best: usize,
        x_new: Option<&[f64]>,
        radius: f64,
    ) -> Option<(usize, f64)> {
        let distances: Vec<f64> = self
            .at
            .points
            .iter()
            .map(|p| {
                let away = step(p, -1.0, &self.at.points[best]);
                dot(&away, &away)
            })
            .collect();
        let score: Vec<f64> = match x_new {
            None => distances.clone(),
            Some(x) => {
                let sigma = self.determinants(x, None)?;
                distances
                    .iter()
                    .zip(&sigma)
                    .enumerate()
                    .map(|(k, (d, s))| {
                        let w = (d / (radius * radius)).max(1.0);
                        let w = if k == best { -1.0 } else { w * w * w };
                        w * s.abs()
                    })
                    .collect()
            }
        };
        // NumPy's argmax, where the first NaN wins.
        let k = match score.iter().position(|v| v.is_nan()) {
            Some(k) => k,
            None => first_greatest(score.iter().copied()),
        };
        Some((k, distances[k].sqrt()))
    }
}
