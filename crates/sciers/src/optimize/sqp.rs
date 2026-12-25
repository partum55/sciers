//! The parts of one step of sequential quadratic programming, after `projections.py` and
//! `qp_subproblem.py` of `scipy/optimize/_trustregion_constr`: the Jacobian, the projections on its
//! null space and row space, and the two steps of Byrd and Omojokun.

use faer::Mat;
use numers::{Array, Result};

use super::vector::{apply, apply_transpose, array, dot, elements, from_matrix, norm, step, value};
use crate::linalg::QrOptions;
use crate::linalg::decomp::qr_one;
use crate::sparse::Compressed;
use crate::sparse::linalg::{LuOptions, SparseLu, Trans};

/// Compressed rows: what the sparse Jacobians of constraints are.
#[derive(Clone, Debug)]
pub(super) struct Csr {
    pub ncols: usize,
    pub ptr: Vec<usize>,
    pub col: Vec<usize>,
    pub val: Vec<f64>,
}

impl Csr {
    pub fn empty(ncols: usize) -> Self {
        Csr {
            ncols,
            ptr: vec![0],
            col: Vec::new(),
            val: Vec::new(),
        }
    }

    pub fn identity(n: usize) -> Self {
        Csr {
            ncols: n,
            ptr: (0..=n).collect(),
            col: (0..n).collect(),
            val: vec![1.0; n],
        }
    }

    pub fn nrows(&self) -> usize {
        self.ptr.len() - 1
    }

    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let at = self.ptr[i]..self.ptr[i + 1];
        self.col[at.clone()]
            .iter()
            .copied()
            .zip(self.val[at].iter().copied())
    }

    pub fn push_row(&mut self, row: impl Iterator<Item = (usize, f64)>) {
        for (j, v) in row {
            self.col.push(j);
            self.val.push(v);
        }
        self.ptr.push(self.col.len());
    }

    pub fn mul(&self, x: &[f64]) -> Vec<f64> {
        (0..self.nrows())
            .map(|i| self.row(i).map(|(j, v)| v * x[j]).sum())
            .collect()
    }

    pub fn tmul(&self, y: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.ncols];
        for (i, &y) in y.iter().enumerate() {
            for (j, v) in self.row(i) {
                out[j] += v * y;
            }
        }
        out
    }

    pub fn compressed(&self) -> Result<Compressed> {
        let wide = |x: &[usize]| {
            Array::from_vec(x.iter().map(|&i| i as i64).collect(), &[x.len()]).expect("one axis")
        };
        Compressed::new(
            self.nrows(),
            self.ncols,
            &wide(&self.ptr),
            &wide(&self.col),
            &array(&self.val),
        )
    }
}

/// A Jacobian, dense or sparse.
#[derive(Clone, Debug)]
pub(super) enum Jac {
    Dense(Mat<f64>),
    Sparse(Csr),
}

impl Jac {
    pub fn shape(&self) -> (usize, usize) {
        match self {
            Jac::Dense(a) => (a.nrows(), a.ncols()),
            Jac::Sparse(a) => (a.nrows(), a.ncols),
        }
    }

    pub fn mul(&self, x: &[f64]) -> Vec<f64> {
        match self {
            Jac::Dense(a) => apply(a, x),
            Jac::Sparse(a) => a.mul(x),
        }
    }

    pub fn tmul(&self, y: &[f64]) -> Vec<f64> {
        match self {
            Jac::Dense(a) => apply_transpose(a, y),
            Jac::Sparse(a) => a.tmul(y),
        }
    }

    pub fn dense(&self) -> Mat<f64> {
        match self {
            Jac::Dense(a) => a.clone(),
            Jac::Sparse(a) => {
                let mut out = Mat::zeros(a.nrows(), a.ncols);
                for i in 0..a.nrows() {
                    for (j, v) in a.row(i) {
                        out[(i, j)] += v;
                    }
                }
                out
            }
        }
    }

    /// The same as dense or as compressed rows without the zeros.
    pub fn with(self, sparse: bool) -> Jac {
        match (&self, sparse) {
            (Jac::Dense(a), true) => {
                let mut out = Csr::empty(a.ncols());
                for i in 0..a.nrows() {
                    out.push_row(
                        (0..a.ncols())
                            .map(|j| (j, a[(i, j)]))
                            .filter(|e| e.1 != 0.0),
                    );
                }
                Jac::Sparse(out)
            }
            (Jac::Sparse(_), false) => Jac::Dense(self.dense()),
            _ => self,
        }
    }

    pub fn array(&self) -> Result<ConstraintMatrix> {
        Ok(match self {
            Jac::Dense(a) => ConstraintMatrix::Dense(from_matrix(a)),
            Jac::Sparse(a) => ConstraintMatrix::Sparse(a.compressed()?),
        })
    }

    fn norm_fro(&self) -> f64 {
        match self {
            Jac::Dense(a) => (0..a.ncols())
                .map(|j| dot(a.col_as_slice(j), a.col_as_slice(j)))
                .sum::<f64>()
                .sqrt(),
            Jac::Sparse(a) => norm(&a.val),
        }
    }

    /// The rows `(index, sign)`.
    pub fn rows(&self, rows: &[(usize, f64)]) -> Jac {
        match self {
            Jac::Dense(a) => Jac::Dense(Mat::from_fn(rows.len(), a.ncols(), |k, j| {
                rows[k].1 * a[(rows[k].0, j)]
            })),
            Jac::Sparse(a) => {
                let mut out = Csr::empty(a.ncols);
                for &(i, sign) in rows {
                    out.push_row(a.row(i).map(|(j, v)| (j, sign * v)));
                }
                Jac::Sparse(out)
            }
        }
    }

    /// One below the other, sparse if `sparse`.
    pub fn stack(parts: Vec<Jac>, n: usize, sparse: bool) -> Jac {
        if sparse {
            let mut out = Csr::empty(n);
            for part in parts {
                let Jac::Sparse(part) = part.with(true) else {
                    unreachable!("asked for")
                };
                for i in 0..part.nrows() {
                    out.push_row(part.row(i));
                }
            }
            return Jac::Sparse(out);
        }
        let parts: Vec<Mat<f64>> = parts.iter().map(Jac::dense).collect();
        let mut out = Mat::zeros(parts.iter().map(Mat::nrows).sum(), n);
        let mut at = 0;
        for part in parts {
            for i in 0..part.nrows() {
                for j in 0..n {
                    out[(at + i, j)] = part[(i, j)];
                }
            }
            at += part.nrows();
        }
        Jac::Dense(out)
    }

    /// `[[eq, 0], [ineq, diag(s)]]`: the Jacobian with the slacks of the inequalities.
    pub fn with_slacks(eq: &Jac, ineq: &Jac, s: &[f64]) -> Jac {
        let (n_eq, n) = eq.shape();
        match (eq, ineq) {
            (Jac::Dense(a), Jac::Dense(b)) => {
                Jac::Dense(Mat::from_fn(n_eq + s.len(), n + s.len(), |i, j| {
                    match (i < n_eq, j < n) {
                        (true, true) => a[(i, j)],
                        (false, true) => b[(i - n_eq, j)],
                        (false, false) if j - n == i - n_eq => s[i - n_eq],
                        _ => 0.0,
                    }
                }))
            }
            _ => {
                let Jac::Sparse(mut out) =
                    Jac::stack(vec![eq.clone(), Jac::Sparse(Csr::empty(n))], n, true)
                else {
                    unreachable!("asked for")
                };
                out.ncols = n + s.len();
                let ineq = ineq.clone().with(true);
                let Jac::Sparse(ineq) = ineq else {
                    unreachable!("asked for")
                };
                for (i, &s) in s.iter().enumerate() {
                    out.push_row(ineq.row(i).chain([(n + i, s)]));
                }
                Jac::Sparse(out)
            }
        }
    }
}

/// A dense matrix or compressed rows, as results give them.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // a few at a time
pub enum ConstraintMatrix {
    /// A dense one.
    Dense(Array),
    /// A sparse one in compressed rows.
    Sparse(Compressed),
}

/// How the projections on the null space of the Jacobian are made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Factorization {
    /// Of sparse Jacobians; there is no sparse Cholesky here, so it is [`Self::AugmentedSystem`].
    NormalEquation,
    /// The sparse LU factorization of `[[I, A^T], [A, 0]]`.
    AugmentedSystem,
    /// The QR factorization with pivoting of `A^T`.
    Qr,
    /// The singular value decomposition of `A`.
    Svd,
}

enum Factors {
    /// There are no constraints.
    Nothing,
    /// `A^T P = Q R`
    Qr(Mat<f64>, Mat<f64>, Vec<usize>),
    /// `A = U S V^T`, without the singular values of zero.
    Svd(Mat<f64>, Vec<f64>, Mat<f64>),
    Augmented(Box<SparseLu>, Csr),
}

/// The projections that a Jacobian `A` gives: on its null space, the least squares solution
/// with `A^T`, and the least norm solution with `A`.
pub(super) struct Projections {
    factors: Factors,
    /// The Jacobian was singular and the singular value decomposition was taken instead.
    pub singular: bool,
}

const ORTHOGONALITY: f64 = 1e-12;
const REFINEMENTS: usize = 3;
const SMALL: f64 = 1e-15;

/// `R^-1 b` or `R^-T b` of an upper triangle.
fn triangular(r: &Mat<f64>, b: &mut [f64], transposed: bool) {
    let n = b.len();
    if transposed {
        for i in 0..n {
            let before: f64 = (0..i).map(|k| r[(k, i)] * b[k]).sum();
            b[i] = (b[i] - before) / r[(i, i)];
        }
    } else {
        for i in (0..n).rev() {
            let after: f64 = (i + 1..n).map(|k| r[(i, k)] * b[k]).sum();
            b[i] = (b[i] - after) / r[(i, i)];
        }
    }
}

impl Projections {
    pub fn new(a: &Jac, method: Option<Factorization>) -> Result<Self> {
        let (m, n) = a.shape();
        let sparse = matches!(a, Jac::Sparse(_)) || m == 0;
        let method = match (sparse, method) {
            (true, None | Some(Factorization::NormalEquation)) => Factorization::AugmentedSystem,
            (true, Some(Factorization::AugmentedSystem)) => Factorization::AugmentedSystem,
            (true, _) => return Err(value("Method not allowed for sparse array.")),
            (false, None) => Factorization::Qr,
            (false, Some(m @ (Factorization::Qr | Factorization::Svd))) => m,
            (false, _) => return Err(value("Method not allowed for dense array.")),
        };
        let factors = match method {
            _ if m == 0 => Factors::Nothing,
            Factorization::Svd => Self::svd(a)?,
            Factorization::Qr => {
                let at = a.dense().transpose().to_owned();
                let k = m.min(n);
                let options = QrOptions {
                    r_only: false,
                    economic: true,
                    pivoting: true,
                };
                let (q, r, p) = crate::par::with(k, |par| qr_one(at.as_ref(), k, options, par));
                if (0..m).all(|j| r[(k - 1, j)].abs() < SMALL) {
                    return Ok(Projections {
                        factors: Self::svd(a)?,
                        singular: true,
                    });
                }
                if m > n {
                    return Err(value(
                        "The 'expected square matrix' error can occur if there are more equality constraints than \
                         independent variables. Consider how your constraints are set up, or use \
                         factorization_method='SVDFactorization'.",
                    ));
                }
                Factors::Qr(q.expect("asked for"), r, p)
            }
            _ => {
                let Jac::Sparse(a_rows) = a.clone().with(true) else {
                    unreachable!("asked for")
                };
                let mut columns = vec![Vec::new(); n];
                for i in 0..m {
                    for (j, v) in a_rows.row(i) {
                        columns[j].push((n + i, v));
                    }
                }
                // Symmetric, so that its rows are its columns.
                let mut k = Csr::empty(n + m);
                for (j, column) in columns.into_iter().enumerate() {
                    k.push_row([(j, 1.0)].into_iter().chain(column));
                }
                for i in 0..m {
                    k.push_row(a_rows.row(i));
                }
                match SparseLu::new(&k.compressed()?, &LuOptions::default()) {
                    Ok(lu) => Factors::Augmented(Box::new(lu), k),
                    Err(_) => {
                        return Ok(Projections {
                            factors: Self::svd(a)?,
                            singular: true,
                        });
                    }
                }
            }
        };
        Ok(Projections {
            factors,
            singular: false,
        })
    }

    fn svd(a: &Jac) -> Result<Factors> {
        let a = a.dense();
        let svd = a.thin_svd().map_err(|_| value("SVD did not converge"))?;
        let s = svd.S().column_vector();
        let keep = (0..s.nrows()).filter(|&i| s[i] > SMALL).count();
        let u = svd.U().subcols(0, keep).to_owned();
        let v = svd.V().subcols(0, keep).to_owned();
        Ok(Factors::Svd(u, (0..keep).map(|i| s[i]).collect(), v))
    }

    fn solve(lu: &SparseLu, b: &[f64]) -> Result<Vec<f64>> {
        elements(&lu.solve(&array(b), Trans::No)?)
    }

    /// The least squares solution `v` of `A^T v = x`.
    pub fn least_squares(&self, a: &Jac, x: &[f64]) -> Result<Vec<f64>> {
        let (m, n) = a.shape();
        Ok(match &self.factors {
            Factors::Nothing => vec![0.0; m],
            Factors::Qr(q, r, p) => {
                let mut w = apply_transpose(q, x);
                triangular(r, &mut w, false);
                let mut v = vec![0.0; m];
                for (&p, w) in p.iter().zip(w) {
                    v[p] = w;
                }
                v
            }
            Factors::Svd(u, s, v) => {
                let w = apply_transpose(v, x);
                apply(u, &w.iter().zip(s).map(|(w, s)| w / s).collect::<Vec<_>>())
            }
            Factors::Augmented(lu, _) => {
                let mut b = x.to_vec();
                b.resize(n + m, 0.0);
                Self::solve(lu, &b)?.split_off(n)
            }
        })
    }

    /// The part of `x` in the null space of `A`.
    pub fn null_space(&self, a: &Jac, x: &[f64]) -> Result<Vec<f64>> {
        let (m, n) = a.shape();
        let size = a.norm_fro();
        let off = |z: &[f64]| {
            let length = norm(z);
            length != 0.0 && size != 0.0 && norm(&a.mul(z)) / (size * length) > ORTHOGONALITY
        };
        if let Factors::Augmented(lu, k) = &self.factors {
            let mut b = x.to_vec();
            b.resize(n + m, 0.0);
            let mut all = Self::solve(lu, &b)?;
            for _ in 0..REFINEMENTS {
                if !off(&all[..n]) {
                    break;
                }
                let rest = step(&b, -1.0, &k.mul(&all));
                all = step(&all, 1.0, &Self::solve(lu, &rest)?);
            }
            all.truncate(n);
            return Ok(all);
        }
        if matches!(self.factors, Factors::Nothing) {
            return Ok(x.to_vec());
        }
        let mut z = step(x, -1.0, &a.tmul(&self.least_squares(a, x)?));
        for _ in 0..REFINEMENTS {
            if !off(&z) {
                break;
            }
            z = step(&z, -1.0, &a.tmul(&self.least_squares(a, &z)?));
        }
        Ok(z)
    }

    /// The least norm solution `y` of `A y = x`.
    pub fn row_space(&self, a: &Jac, x: &[f64]) -> Result<Vec<f64>> {
        let (m, n) = a.shape();
        Ok(match &self.factors {
            Factors::Nothing => vec![0.0; n],
            Factors::Qr(q, r, p) => {
                let mut w: Vec<f64> = p.iter().map(|&p| x[p]).collect();
                triangular(r, &mut w, true);
                apply(q, &w)
            }
            Factors::Svd(u, s, v) => {
                let w = apply_transpose(u, x);
                apply(v, &w.iter().zip(s).map(|(w, s)| w / s).collect::<Vec<_>>())
            }
            Factors::Augmented(lu, _) => {
                let mut b = vec![0.0; n];
                b.extend_from_slice(&x[..m]);
                let mut y = Self::solve(lu, &b)?;
                y.truncate(n);
                y
            }
        })
    }
}

/// Where `z + t d` is inside the sphere: `(from, to, anywhere)`, of the segment `0 <= t <= 1` or
/// of the whole line.
fn sphere(z: &[f64], d: &[f64], radius: f64, line: bool) -> (f64, f64, bool) {
    if norm(d) == 0.0 {
        return (0.0, 0.0, false);
    }
    if radius.is_infinite() {
        return match line {
            true => (f64::NEG_INFINITY, f64::INFINITY, true),
            false => (0.0, 1.0, true),
        };
    }
    let (a, b, c) = (dot(d, d), 2.0 * dot(z, d), dot(z, z) - radius * radius);
    let discriminant = b * b - 4.0 * a * c;
    if discriminant < 0.0 {
        return (0.0, 0.0, false);
    }
    let aux = b + discriminant.sqrt().copysign(b);
    let (mut from, mut to) = (-aux / (2.0 * a), -2.0 * c / aux);
    if to < from {
        std::mem::swap(&mut from, &mut to);
    }
    if line {
        (from, to, true)
    } else if to < 0.0 || from > 1.0 {
        (0.0, 0.0, false)
    } else {
        (from.max(0.0), to.min(1.0), true)
    }
}

/// The same for a box.
pub(super) fn boxed(z: &[f64], d: &[f64], lb: &[f64], ub: &[f64], line: bool) -> (f64, f64, bool) {
    if norm(d) == 0.0 {
        return (0.0, 0.0, false);
    }
    let (mut from, mut to) = (f64::NEG_INFINITY, f64::INFINITY);
    for i in 0..d.len() {
        if d[i] == 0.0 {
            if z[i] < lb[i] || z[i] > ub[i] {
                return (0.0, 0.0, false);
            }
            continue;
        }
        let (a, b) = ((lb[i] - z[i]) / d[i], (ub[i] - z[i]) / d[i]);
        from = from.max(a.min(b));
        to = to.min(a.max(b));
    }
    let meet = from <= to;
    if line {
        (from, to, meet)
    } else if to < 0.0 || from > 1.0 {
        (0.0, 0.0, false)
    } else {
        (from.max(0.0), to.min(1.0), meet)
    }
}

/// Where `z + t d` leaves the box or the sphere, and whether it is inside both at all.
fn both(z: &[f64], d: &[f64], lb: &[f64], ub: &[f64], radius: f64, line: bool) -> (f64, bool) {
    let (from_box, to_box, in_box) = boxed(z, d, lb, ub, line);
    let (from, to, in_sphere) = sphere(z, d, radius, line);
    let (from, to) = (from.max(from_box), to.min(to_box));
    (to, in_box && in_sphere && from <= to)
}

fn inside(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    x.iter().zip(lb).zip(ub).all(|((x, l), u)| l <= x && x <= u)
}

fn clip(x: &mut [f64], lb: &[f64], ub: &[f64]) {
    for ((x, &l), &u) in x.iter_mut().zip(lb).zip(ub) {
        // NaN stays, as with numpy's minimum and maximum.
        if *x < l {
            *x = l;
        }
        if *x > u {
            *x = u;
        }
    }
}

/// The step towards `A x + b = 0` inside the sphere and the box, by the dogleg through the
/// Cauchy point and the least norm solution.
pub(super) fn dogleg(
    a: &Jac,
    projections: &Projections,
    b: &[f64],
    radius: f64,
    lb: &[f64],
    ub: &[f64],
) -> Result<Vec<f64>> {
    let newton: Vec<f64> = projections.row_space(a, b)?.iter().map(|y| -y).collect();
    if inside(&newton, lb, ub) && norm(&newton) <= radius {
        return Ok(newton);
    }
    let g = a.tmul(b);
    let ag = a.mul(&g);
    let t = -dot(&g, &g) / dot(&ag, &ag);
    let cauchy: Vec<f64> = g.iter().map(|g| t * g).collect();
    let origin = vec![0.0; cauchy.len()];
    let towards = step(&newton, -1.0, &cauchy);
    let (alpha, meet) = both(&cauchy, &towards, lb, ub, radius, false);
    let first = match meet {
        true => step(&cauchy, alpha, &towards),
        false => {
            let (alpha, _) = both(&origin, &cauchy, lb, ub, radius, false);
            step(&origin, alpha, &cauchy)
        }
    };
    let (alpha, _) = both(&origin, &newton, lb, ub, radius, false);
    let second = step(&origin, alpha, &newton);
    let off = |x: &[f64]| norm(&step(&a.mul(x), 1.0, b));
    Ok(match off(&first) < off(&second) {
        true => first,
        false => second,
    })
}

/// How conjugate gradients went.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Cg {
    pub niter: usize,
    /// 1: all steps taken; 2: on the sphere; 3: negative curvature; 4: small enough.
    pub stop: usize,
}

/// The minimum of `x^T H x / 2 + c^T x` with `A x = 0` inside the sphere and the box, by
/// projected conjugate gradients. `product` multiplies with `H`.
pub(super) fn projected_cg(
    product: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
    c: &[f64],
    a: &Jac,
    projections: &Projections,
    radius: f64,
    lb: &[f64],
    ub: &[f64],
) -> Result<(Vec<f64>, Cg)> {
    const CLOSE_TO_ZERO: f64 = 1e-25;
    let n = c.len();
    let m = a.shape().0;
    let mut x = vec![0.0; n];
    let mut r = projections.null_space(a, &step(&product(&x)?, 1.0, c))?;
    let mut g = projections.null_space(a, &r)?;
    let mut p: Vec<f64> = g.iter().map(|g| -g).collect();
    let mut hp = product(&p)?;
    let mut rt_g = norm(&g).powi(2);
    let room = radius - norm(&x);
    if room < 0.0 {
        return Err(value("Trust region problem does not have a solution."));
    }
    if room < CLOSE_TO_ZERO {
        return Ok((x, Cg { niter: 0, stop: 2 }));
    }
    let tolerance = (0.01 * rt_g.sqrt()).min(0.1 * rt_g);
    let tolerance = if tolerance > CLOSE_TO_ZERO {
        tolerance
    } else {
        CLOSE_TO_ZERO
    };
    let most = n.saturating_sub(m);
    let mut cg = Cg { niter: 0, stop: 1 };
    let mut outside = 0;
    let mut last_inside = vec![0.0; n];
    for _ in 0..most {
        if rt_g < tolerance {
            cg.stop = 4;
            break;
        }
        cg.niter += 1;
        let curvature = dot(&hp, &p);
        if curvature <= 0.0 {
            if radius.is_infinite() {
                return Err(value(
                    "Negative curvature not allowed for unrestricted problems.",
                ));
            }
            let (alpha, meet) = both(&x, &p, lb, ub, radius, true);
            if meet {
                x = step(&x, alpha, &p);
            }
            clip(&mut x, lb, ub);
            cg.stop = 3;
            break;
        }
        let alpha = rt_g / curvature;
        let next = step(&x, alpha, &p);
        let along: Vec<f64> = p.iter().map(|p| alpha * p).collect();
        if norm(&next) >= radius {
            let (theta, meet) = both(&x, &along, lb, ub, radius, false);
            if meet {
                x = step(&x, theta, &along);
            }
            clip(&mut x, lb, ub);
            cg.stop = 2;
            break;
        }
        outside = if inside(&next, lb, ub) {
            0
        } else {
            outside + 1
        };
        if outside > 0 {
            let (theta, meet) = both(&x, &along, lb, ub, radius, false);
            if meet {
                last_inside = step(&x, theta, &along);
                clip(&mut last_inside, lb, ub);
                outside = 0;
            }
        }
        if outside > most {
            break;
        }
        r = step(&r, alpha, &hp);
        let g_next = projections.null_space(a, &r)?;
        let rt_next = norm(&g_next).powi(2);
        let beta = rt_next / rt_g;
        p = g_next.iter().zip(&p).map(|(g, p)| -g + beta * p).collect();
        x = next;
        g = g_next;
        r.clone_from(&g);
        rt_g = norm(&g).powi(2);
        hp = product(&p)?;
    }
    if !inside(&x, lb, ub) {
        x = last_inside;
    }
    Ok((x, cg))
}
