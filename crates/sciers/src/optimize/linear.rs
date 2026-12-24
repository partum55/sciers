//! Linear least squares with bounds, step by step as `scipy.optimize.lsq_linear`.

use faer::Mat;
use numers::{Array, Result};

use super::Bounds;
use super::levenberg::Reflectors;
use super::trust::{Model, active, least, strictly_inside, to_bound};
use super::vector::{
    Product, Scaled, apply, apply_transpose, array, dot, elements, matrix, norm, norm_inf, operate,
    step, times, value,
};
use crate::linalg::decomp::{Vectors, svd_one};
use crate::par;
use crate::sparse::linalg::{self, LinearOperator, LsqOptions, lsmr};

/// The algorithms of [`lsq_linear`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinearMethod {
    /// Steps inside the bounds (`trf`), for many variables.
    #[default]
    Interior,
    /// An active set (`bvls`), for few.
    ActiveSet,
}

/// How [`lsq_linear`] works.
#[derive(Clone, Debug)]
pub struct LinearOptions {
    /// The algorithm.
    pub method: LinearMethod,
    /// Stop when the cost decreases by less than this part of it, or no element of the scaled
    /// gradient is larger.
    pub tol: f64,
    /// The most iterations; 100, or the number of variables for the active set, by default.
    pub max_iter: Option<usize>,
}

impl Default for LinearOptions {
    fn default() -> Self {
        LinearOptions {
            method: LinearMethod::default(),
            tol: 1e-10,
            max_iter: None,
        }
    }
}

/// The shortest least squares solution without bounds.
#[derive(Clone, Debug)]
pub struct Unbounded {
    /// The solution.
    pub x: Array,
    /// The square of the norm of the residuals, if there are more rows than columns and the
    /// columns are independent.
    pub residual: Option<f64>,
    /// The rank of the matrix.
    pub rank: usize,
    /// Its singular values.
    pub s: Array,
}

/// How [`lsq_linear_lsmr`] calls LSMR.
#[derive(Clone, Copy, Debug, Default)]
pub struct LinearLsmr {
    /// Its two stopping tolerances; a hundredth of [`LinearOptions::tol`] by default.
    pub tol: Option<f64>,
    /// Whether to tighten them as the gradient gets small instead (SciPy's `lsmr_tol='auto'`).
    pub auto: bool,
    /// The most iterations of each call; the number of variables by default.
    pub maxiter: Option<usize>,
}

/// The result of [`lsq_linear`], and of [`lsq_linear_lsmr`], where the solution without bounds is
/// that of LSMR.
#[derive(Clone, Debug)]
pub struct LinearLeastSquares<U = Unbounded> {
    /// The solution.
    pub x: Array,
    /// The residuals `a @ x - b`.
    pub fun: Array,
    /// Half the sum of their squares.
    pub cost: f64,
    /// The largest element of the gradient, as far as the bounds let one follow it.
    pub optimality: f64,
    /// -1 for variables at the lower bound, 1 for those at the upper one, else 0.
    pub active_mask: Vec<i64>,
    /// The solution without the bounds.
    pub unbounded: U,
    /// Iterations done.
    pub nit: usize,
    /// SciPy's `status`: -1 if the last step led uphill, 0 for too many iterations, 1 for a small
    /// gradient, 2 for a small decrease, 3 if the solution without bounds is within them.
    pub status: i8,
    /// The cost at the start.
    pub initial_cost: f64,
}

/// The shortest `x` that minimizes the norm of `a x - b`, the rank and the singular values, where
/// those less than `rcond` times the largest count as 0.
fn shortest(a: &Mat<f64>, b: &[f64], rcond: f64) -> Result<(Vec<f64>, usize, Vec<f64>)> {
    let (u, s, v) = par::with(a.ncols(), |par| svd_one(a.as_ref(), Vectors::Thin, par))?;
    let least = rcond * s.first().copied().unwrap_or(0.0);
    let rank = s.iter().take_while(|&&s| s > least).count();
    let mut y = apply_transpose(&u, b);
    for (i, (y, s)) in y.iter_mut().zip(&s).enumerate() {
        *y = if i < rank { *y / s } else { 0.0 };
    }
    Ok((apply(&v, &y), rank, s))
}

/// The matrix, and how to find the step without a region.
enum Matrix<'a> {
    Dense(Mat<f64>),
    Iterative(&'a dyn LinearOperator, LinearLsmr),
}

impl Product for Matrix<'_> {
    fn size(&self) -> (usize, usize) {
        match self {
            Matrix::Dense(a) => (a.nrows(), a.ncols()),
            Matrix::Iterative(a, _) => a.shape(),
        }
    }

    fn times(&self, x: &[f64]) -> Result<Vec<f64>> {
        match self {
            Matrix::Dense(a) => Ok(apply(a, x)),
            Matrix::Iterative(a, _) => operate(*a, x, false),
        }
    }

    fn transposed_times(&self, y: &[f64]) -> Result<Vec<f64>> {
        match self {
            Matrix::Dense(a) => Ok(apply_transpose(a, y)),
            Matrix::Iterative(a, _) => operate(*a, y, true),
        }
    }
}

struct Problem<'a> {
    a: Matrix<'a>,
    b: Vec<f64>,
    bounds: Bounds,
    tol: f64,
}

/// What the algorithms find.
struct Found {
    x: Vec<f64>,
    r: Vec<f64>,
    optimality: f64,
    mask: Vec<i64>,
    nit: usize,
    status: i8,
    initial_cost: f64,
}

fn half_square(r: &[f64]) -> f64 {
    0.5 * dot(r, r)
}

impl Problem<'_> {
    fn residuals(&self, x: &[f64]) -> Result<Vec<f64>> {
        Ok(step(&self.a.times(x)?, -1.0, &self.b))
    }

    /// The solution without bounds is in them, so it is the answer.
    fn solved(&self, x: Vec<f64>, r: Vec<f64>) -> Result<Found> {
        Ok(Found {
            optimality: norm_inf(&self.a.transposed_times(&r)?),
            initial_cost: half_square(&r),
            mask: vec![0; x.len()],
            x,
            r,
            nit: 0,
            status: 3,
        })
    }

    fn inside(&self, x: &[f64]) -> bool {
        let b = &self.bounds;
        (0..x.len()).all(|i| x[i] >= b.lower[i] && x[i] <= b.upper[i])
    }

    fn dense(&self) -> &Mat<f64> {
        match &self.a {
            Matrix::Dense(a) => a,
            Matrix::Iterative(..) => unreachable!("the active set is for dense matrices"),
        }
    }

    /// The solution for these variables, where the others stay as in `x`.
    fn solve_free(&self, x: &[f64], free: &[usize]) -> Result<Vec<f64>> {
        let all = self.dense();
        let a = Mat::from_fn(all.nrows(), free.len(), |i, j| all[(i, free[j])]);
        let mut held = x.to_vec();
        for &j in free {
            held[j] = 0.0;
        }
        let b = step(&self.b, -1.0, &apply(all, &held));
        let rcond = f64::EPSILON * a.nrows().max(a.ncols()) as f64;
        Ok(shortest(&a, &b, rcond)?.0)
    }

    /// The bounded-variable algorithm of Stark and Parker (1995).
    fn active_set(&self, start: &[f64], max_iter: Option<usize>) -> Result<Found> {
        let (lower, upper) = (&self.bounds.lower, &self.bounds.upper);
        let n = start.len();
        let mut x = start.to_vec();
        let mut mask = vec![0i64; n];
        for i in 0..n {
            if x[i] <= lower[i] {
                (x[i], mask[i]) = (lower[i], -1);
            }
            if x[i] >= upper[i] {
                (x[i], mask[i]) = (upper[i], 1);
            }
        }
        let free = |mask: &[i64]| (0..n).filter(|&i| mask[i] == 0).collect::<Vec<usize>>();
        let mut r = self.residuals(&x)?;
        let mut cost = half_square(&r);
        let initial_cost = cost;
        let mut nit = 0;
        // First hold every variable that leaves the bounds, until none does.
        loop {
            let at = free(&mask);
            if at.is_empty() {
                break;
            }
            nit += 1;
            let z = self.solve_free(&x, &at)?;
            let mut held = false;
            for (&i, z) in at.iter().zip(z) {
                (x[i], mask[i]) = if z < lower[i] {
                    (lower[i], -1)
                } else if z > upper[i] {
                    (upper[i], 1)
                } else {
                    (z, 0)
                };
                held |= mask[i] != 0;
            }
            r = self.residuals(&x)?;
            cost = half_square(&r);
            if !held {
                break;
            }
        }
        let optimality = |g: &[f64], mask: &[i64]| {
            let each = g.iter().zip(mask);
            each.map(|(g, &m)| if m == 0 { g.abs() } else { g * m as f64 })
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let mut g = self.a.transposed_times(&r)?;
        let mut best = optimality(&g, &mask);
        let most = nit + max_iter.unwrap_or(n);
        let mut status = 0;
        // Then free one at a time, the one whose bound costs most.
        while nit < most {
            if best < self.tol {
                status = 1;
            }
            if status != 0 {
                nit += 1;
                break;
            }
            let gain = |i: usize| g[i] * mask[i] as f64;
            let next = (1..n).fold(0, |t, i| if gain(i) > gain(t) { i } else { t });
            mask[next] = 0;
            loop {
                let at = free(&mask);
                let z = self.solve_free(&x, &at)?;
                let mut hit: Option<(f64, usize, i64)> = None;
                for side in [-1, 1] {
                    for (k, &i) in at.iter().enumerate() {
                        let bound = if side < 0 { lower[i] } else { upper[i] };
                        if (z[k] - bound) * side as f64 > 0.0 {
                            let alpha = (bound - x[i]) / (z[k] - x[i]);
                            if hit.is_none_or(|h| alpha < h.0) {
                                hit = Some((alpha, i, side));
                            }
                        }
                    }
                }
                let alpha = hit.map_or(1.0, |h| h.0);
                for (&i, z) in at.iter().zip(&z) {
                    x[i] = if hit.is_some() {
                        (x[i] * (1.0 - alpha) + alpha * z).clamp(lower[i], upper[i])
                    } else {
                        *z
                    };
                }
                let Some((_, i, side)) = hit else { break };
                x[i] = if side < 0 { lower[i] } else { upper[i] };
                mask[i] = side;
            }
            r = self.residuals(&x)?;
            let new_cost = half_square(&r);
            if cost - new_cost < self.tol * cost {
                status = 2;
            }
            cost = new_cost;
            g = self.a.transposed_times(&r)?;
            best = optimality(&g, &mask);
            nit += 1;
        }
        Ok(Found {
            x,
            r,
            optimality: best,
            mask,
            nit,
            status,
            initial_cost,
        })
    }

    /// The reflective trust region algorithm of Branch, Coleman and Li (1999), without a region.
    fn interior(&self, start: &[f64], max_iter: Option<usize>) -> Result<Found> {
        let (a, b) = (&self.a, &self.bounds);
        let (m, n) = a.size();
        let mut x = strictly_inside(&reflected(start, b), b, 0.1);
        let rows = m.min(n);
        let factored = match a {
            Matrix::Dense(a) => {
                let qr = Reflectors::new(a.clone(), true);
                let triangle = qr.triangle(rows);
                Some((qr, triangle))
            }
            Matrix::Iterative(..) => None,
        };
        let mut r = self.residuals(&x)?;
        let mut g = a.transposed_times(&r)?;
        let mut cost = half_square(&r);
        let initial_cost = cost;
        let mut status = None;
        let (mut nit, mut size) = (0, 0.0);
        for _ in 0..max_iter.unwrap_or(100) {
            nit += 1;
            // Distances to the bounds that the gradient points at, and their derivatives.
            let (v, dv): (Vec<f64>, Vec<f64>) = (0..n)
                .map(|i| {
                    if g[i] < 0.0 && b.upper[i].is_finite() {
                        (b.upper[i] - x[i], -1.0)
                    } else if g[i] > 0.0 && b.lower[i].is_finite() {
                        (x[i] - b.lower[i], 1.0)
                    } else {
                        (1.0, 0.0)
                    }
                })
                .unzip();
            size = norm_inf(&times(&g, &v));
            if size < self.tol {
                status = Some(1);
            }
            if status.is_some() {
                break;
            }
            let diag = times(&g, &dv);
            let d: Vec<f64> = v.iter().map(|v| v.sqrt()).collect();
            let g_h = times(&d, &g);
            let a_h = Scaled {
                j: a,
                d: &d,
                diag: None,
            };
            let p_h = match (a, &factored) {
                (_, Some((qr, triangle))) => {
                    let mut qr_r = r.clone();
                    qr.turn(&mut qr_r);
                    qr_r.truncate(rows);
                    qr_r.resize(n, 0.0);
                    let scaled = Mat::from_fn(n, n, |i, j| match i < rows {
                        true => triangle[(i, j)] * d[qr.order[j]],
                        false => 0.0,
                    });
                    let root: Vec<f64> = qr.order.iter().map(|&j| diag[j].sqrt()).collect();
                    let y = regularized(scaled, qr_r, &root, m);
                    let mut p_h = vec![0.0; n];
                    for (&j, y) in qr.order.iter().zip(y) {
                        p_h[j] = -y;
                    }
                    p_h
                }
                (Matrix::Iterative(_, how), None) => {
                    let root: Vec<f64> = diag.iter().map(|d| d.sqrt()).collect();
                    let augmented = Scaled {
                        j: a,
                        d: &d,
                        diag: Some(&root),
                    };
                    let mut rhs = r.clone();
                    rhs.resize(m + n, 0.0);
                    let tol = match how.auto {
                        true => (1e-2 * size.min(0.5) * size).clamp(f64::EPSILON, 0.1),
                        false => how.tol.unwrap_or(1e-2 * self.tol),
                    };
                    let y = lsmr(&augmented, &array(&rhs), lsmr_options(tol, how.maxiter))?;
                    elements(&y.x)?.into_iter().map(|y| -y).collect()
                }
                (Matrix::Dense(_), None) => unreachable!("dense matrices are factored"),
            };
            let mut p = times(&d, &p_h);
            let slope = dot(&p, &g);
            if slope > 0.0 {
                status = Some(-1);
            }
            let theta = 1.0 - size.min(0.005);
            let model = Model {
                j: &a_h,
                g: &g_h,
                diag: Some(&diag),
            };
            let mut s = select(&x, &model, &mut p, p_h, &d, b, theta)?;
            let plain = Model {
                j: a,
                g: &g,
                diag: None,
            };
            let mut change = -plain.value(&s)?;
            if change < 0.0 {
                (x, s) = back(&x, &plain, &p, slope, theta, b)?;
                change = -plain.value(&s)?;
            } else {
                x = strictly_inside(&step(&x, 1.0, &s), b, 0.0);
            }
            r = self.residuals(&x)?;
            g = a.transposed_times(&r)?;
            if change < self.tol * cost {
                status = Some(2);
            }
            cost = half_square(&r);
        }
        Ok(Found {
            mask: active(&x, b, self.tol),
            x,
            r,
            optimality: size,
            nit,
            status: status.unwrap_or(0),
            initial_cost,
        })
    }
}

/// `x`, reflected from the bounds until it is between them.
fn reflected(x: &[f64], b: &Bounds) -> Vec<f64> {
    (0..x.len())
        .map(|i| {
            let (x, l, u) = (x[i], b.lower[i], b.upper[i]);
            match (l.is_finite(), u.is_finite()) {
                (false, false) => x,
                (true, false) => x.max(2.0 * l - x),
                (false, true) => x.min(2.0 * u - x),
                (true, true) if x >= l && x <= u => x,
                (true, true) => {
                    let t = (x - l).rem_euclid(2.0 * (u - l));
                    l + t.min(2.0 * (u - l) - t)
                }
            }
        })
        .collect()
}

/// The least squares solution of `r x = v` with `diag x = 0` below it, for an upper triangular
/// `r` that comes from `m` rows. Works by rotations; variables that nothing determines are 0.
fn regularized(mut r: Mat<f64>, mut v: Vec<f64>, diag: &[f64], m: usize) -> Vec<f64> {
    let n = v.len();
    for k in (0..n).filter(|&k| diag[k] != 0.0) {
        let mut row = vec![0.0; n];
        row[k] = diag[k];
        let mut end = 0.0;
        for i in k..n {
            if row[i] == 0.0 {
                continue;
            }
            let size = r[(i, i)].hypot(row[i]);
            let (c, s) = (r[(i, i)] / size, row[i] / size);
            r[(i, i)] = size;
            for j in i + 1..n {
                let (p, q) = (r[(i, j)], row[j]);
                r[(i, j)] = c * p + s * q;
                row[j] = c * q - s * p;
            }
            (v[i], end) = (c * v[i] + s * end, c * end - s * v[i]);
        }
    }
    let top = (0..n).fold(0.0, |t: f64, i| t.max(r[(i, i)].abs()));
    let least = f64::EPSILON * m.max(n) as f64 * top;
    for i in (0..n).rev() {
        if r[(i, i)].abs() <= least || top == 0.0 {
            v[i] = 0.0;
            continue;
        }
        v[i] /= r[(i, i)];
        let t = v[i];
        for (v, r) in v[..i].iter_mut().zip(r.col_as_slice(i)) {
            *v -= r * t;
        }
    }
    v
}

/// The step `p`, cut where it leaves the bounds, reflected from them, or along the gradient: the
/// best of them. Leaves `p` as short as it was tried.
fn select(
    x: &[f64],
    model: &Model<'_>,
    p: &mut Vec<f64>,
    p_h: Vec<f64>,
    d: &[f64],
    b: &Bounds,
    theta: f64,
) -> Result<Vec<f64>> {
    let inside = |i: usize| {
        let y = x[i] + p[i];
        y >= b.lower[i] && y <= b.upper[i]
    };
    if (0..x.len()).all(inside) {
        return Ok(p.clone());
    }
    let by = |t: f64, v: &[f64]| v.iter().map(|v| t * v).collect::<Vec<f64>>();
    let (stride, hits) = to_bound(x, p, b);
    let turn = |(p, &h): (&f64, &bool)| if h { -p } else { *p };
    let mut r_h: Vec<f64> = p_h.iter().zip(&hits).map(turn).collect();
    let mut r = times(d, &r_h);
    *p = by(stride, p);
    let p_h = by(stride, &p_h);
    let (far, _) = to_bound(&step(x, 1.0, p), &r, b);
    let mut r_value = f64::INFINITY;
    if theta * far > 0.0 {
        let along = model.along(&r_h, Some(&p_h))?;
        let (t, v) = least(along, (1.0 - theta) * far, theta * far);
        r_value = v;
        r_h = step(&p_h, t, &r_h);
        r = times(d, &r_h);
    }
    *p = by(theta, p);
    let p_value = model.value(&by(theta, &p_h))?;
    let ag_h: Vec<f64> = model.g.iter().map(|g| -g).collect();
    let ag = times(d, &ag_h);
    let (far, _) = to_bound(x, &ag, b);
    let (t, ag_value) = least(model.along(&ag_h, None)?, 0.0, theta * far);
    Ok(if p_value < r_value && p_value < ag_value {
        p.clone()
    } else if r_value < p_value && r_value < ag_value {
        r
    } else {
        by(t, &ag)
    })
}

/// Halves `p`, reflected from the bounds, until the cost decreases enough: the new point and the
/// step to it.
fn back(
    x: &[f64],
    plain: &Model<'_>,
    p: &[f64],
    slope: f64,
    theta: f64,
    b: &Bounds,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let to = |t: f64| reflected(&step(x, t, p), b);
    let mut alpha = 1.0;
    let mut new = to(alpha);
    for _ in 0..100 {
        if -plain.value(&step(&new, -1.0, x))? > -0.1 * alpha * slope {
            break;
        }
        alpha *= 0.5;
        new = to(alpha);
    }
    if active(&new, b, 1e-10).iter().any(|&side| side != 0) {
        new = strictly_inside(&to(theta * alpha), b, 0.0);
    }
    let s = step(&new, -1.0, x);
    Ok((new, s))
}

fn lsmr_options(tol: f64, maxiter: Option<usize>) -> LsqOptions<'static> {
    LsqOptions {
        atol: tol,
        btol: tol,
        maxiter,
        ..LsqOptions::default()
    }
}

fn check(m: usize, n: usize, b: &[f64], bounds: &Bounds) -> Result<()> {
    if b.len() != m {
        return Err(value("Inconsistent shapes between `A` and `b`."));
    }
    if m == 0 || n == 0 {
        return Err(value("`A` must not be empty."));
    }
    if bounds.lower.len() != n || bounds.upper.len() != n {
        return Err(value("Bounds have wrong shape."));
    }
    if (0..n).any(|i| bounds.lower[i] >= bounds.upper[i]) {
        return Err(value(
            "Each lower bound must be strictly less than each upper bound.",
        ));
    }
    Ok(())
}

impl Found {
    fn result<U>(self, unbounded: U) -> LinearLeastSquares<U> {
        LinearLeastSquares {
            x: array(&self.x),
            cost: half_square(&self.r),
            fun: array(&self.r),
            optimality: self.optimality,
            active_mask: self.mask,
            unbounded,
            nit: self.nit,
            status: self.status,
            initial_cost: self.initial_cost,
        }
    }
}

/// `scipy.optimize.lsq_linear`: the minimum of the norm of `a @ x - b` inside bounds.
pub fn lsq_linear(
    a: &Array,
    b: &Array,
    bounds: Bounds,
    options: LinearOptions,
) -> Result<LinearLeastSquares> {
    let &[m, n] = a.shape() else {
        return Err(value("`A` must have at most 2 dimensions."));
    };
    let b = elements(b)?;
    check(m, n, &b, &bounds)?;
    let p = Problem {
        a: Matrix::Dense(matrix(a, m, n)?),
        b,
        bounds,
        tol: options.tol,
    };
    let (start, rank, s) = shortest(p.dense(), &p.b, f64::EPSILON)?;
    let r = p.residuals(&start)?;
    let unbounded = Unbounded {
        x: array(&start),
        residual: (rank == n && m > n).then(|| norm(&r).powi(2)),
        rank,
        s: array(&s),
    };
    let found = if p.inside(&start) {
        p.solved(start, r)?
    } else {
        match options.method {
            LinearMethod::Interior => p.interior(&start, options.max_iter)?,
            LinearMethod::ActiveSet => p.active_set(&start, options.max_iter)?,
        }
    };
    Ok(found.result(unbounded))
}

/// [`lsq_linear`] with LSMR in place of factorizations (SciPy's `lsq_solver='lsmr'`), for sparse
/// matrices and operators. Only [`LinearMethod::Interior`] works this way.
pub fn lsq_linear_lsmr(
    a: &dyn LinearOperator,
    b: &Array,
    bounds: Bounds,
    options: LinearOptions,
    how: LinearLsmr,
) -> Result<LinearLeastSquares<linalg::LeastSquares>> {
    if options.method == LinearMethod::ActiveSet {
        return Err(value("method='bvls' can't be used with lsq_solver='lsmr'"));
    }
    let (m, n) = a.shape();
    let right = elements(b)?;
    check(m, n, &right, &bounds)?;
    let p = Problem {
        a: Matrix::Iterative(a, how),
        b: right,
        bounds,
        tol: options.tol,
    };
    let tol = how.tol.filter(|_| !how.auto).unwrap_or(1e-2 * p.tol);
    let unbounded = lsmr(a, b, lsmr_options(tol, how.maxiter))?;
    let start = elements(&unbounded.x)?;
    let found = if p.inside(&start) {
        let r = p.residuals(&start)?;
        p.solved(start, r)?
    } else {
        p.interior(&start, options.max_iter)?
    };
    Ok(found.result(unbounded))
}
