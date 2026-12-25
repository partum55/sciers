//! The trust-region methods of `scipy.optimize.minimize`: `dogleg`, `trust-ncg`, `trust-exact`
//! and `trust-krylov`. All but the last take the steps of SciPy; `trust-krylov` is the method of
//! Gould, Lucidi, Roma and Toint, with the tolerances of trlib.

use std::rc::Rc;

use faer::Mat;
use numers::{Array, Result};

use crate::sparse::linalg::dot as lanes;

use super::diff::Derivative;
use super::minimize::{Minimum, Status};
use super::smooth::{Curvature, Smooth};
use super::tridiagonal;
use super::vector::{apply, array, dot, elements, from_matrix, norm, step, value};
use super::{Bounds, Callback, ScalarFn};

/// How a step is found from the quadratic model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionMethod {
    /// Between the steps of steepest descent and of Newton; needs a positive definite Hessian.
    Dogleg,
    /// Conjugate gradients, after Steihaug.
    Ncg,
    /// Nearly exactly, by Cholesky factorizations, after Moré and Sorensen. `maxiter` is the most
    /// factorizations for one step, 25 by default.
    Exact { maxiter: Option<usize> },
    /// In a growing Krylov space; `inexact` solves it only as far as pays off.
    Krylov { inexact: bool },
}

/// How [`trust_region`] works.
#[derive(Clone, Copy, Debug)]
pub struct TrustRegionOptions {
    /// The radius of the first region.
    pub initial_radius: f64,
    /// The greatest radius.
    pub max_radius: f64,
    /// The part of the predicted decrease above which a step is taken.
    pub eta: f64,
    /// Stop when the gradient is shorter.
    pub gtol: f64,
    /// The most iterations; 200 for each variable by default.
    pub maxiter: Option<usize>,
}

impl Default for TrustRegionOptions {
    fn default() -> Self {
        TrustRegionOptions {
            initial_radius: 1.0,
            max_radius: 1000.0,
            eta: 0.15,
            gtol: 1e-4,
            maxiter: None,
        }
    }
}

/// The quadratic model at a point, and what was computed for it.
struct Model {
    x: Vec<f64>,
    f: Option<f64>,
    g: Option<Vec<f64>>,
    h: Option<Rc<Mat<f64>>>,
    /// The lower bound on the damping of [`exact`], and the radius it was found for.
    damping: Option<(f64, f64)>,
    lanczos: Lanczos,
}

impl Model {
    fn at(x: Vec<f64>) -> Self {
        Model {
            x,
            f: None,
            g: None,
            h: None,
            damping: None,
            lanczos: Lanczos::default(),
        }
    }

    fn value(&mut self, s: &mut Smooth<'_, '_, '_>) -> Result<f64> {
        if self.f.is_none() {
            self.f = Some(s.value(&self.x)?);
        }
        Ok(self.f.expect("just set"))
    }

    fn gradient(&mut self, s: &mut Smooth<'_, '_, '_>) -> Result<Vec<f64>> {
        if self.g.is_none() {
            self.g = Some(s.gradient(&self.x)?);
        }
        Ok(self.g.clone().expect("just set"))
    }

    /// The Hessian, which must be a matrix.
    fn hessian(&mut self, s: &mut Smooth<'_, '_, '_>) -> Result<&Mat<f64>> {
        if self.h.is_none() {
            let h = s.hessian(&self.x)?;
            self.h = Some(
                h.ok_or_else(|| value("Hessian is required for this method"))?
                    .clone(),
            );
        }
        Ok(self.h.as_ref().expect("just set"))
    }

    fn product(&mut self, s: &mut Smooth<'_, '_, '_>, p: &[f64]) -> Result<Vec<f64>> {
        match s.curvature {
            Curvature::Matrix(_) => Ok(apply(self.hessian(s)?, p)),
            _ => s.product(&self.x, p),
        }
    }

    fn predicted(&mut self, s: &mut Smooth<'_, '_, '_>, p: &[f64]) -> Result<f64> {
        let (f, g) = (self.value(s)?, self.gradient(s)?);
        let hp = self.product(s, p)?;
        Ok(f + dot(&g, p) + 0.5 * dot(p, &hp))
    }
}

/// The two `t`, the lower first, with `||z + t * d|| == radius`.
fn intersections(z: &[f64], d: &[f64], radius: f64) -> (f64, f64) {
    let (a, b, c) = (dot(d, d), 2.0 * dot(z, d), dot(z, z) - radius * radius);
    let aux = b + (b * b - 4.0 * a * c).sqrt().copysign(b);
    let (s, t) = (-aux / (2.0 * a), -2.0 * c / aux);
    if t < s { (t, s) } else { (s, t) }
}

/// A step, and whether it ends on the edge of the region; `None` where no step can be found.
type Found = Option<(Vec<f64>, bool)>;

fn dogleg(s: &mut Smooth<'_, '_, '_>, m: &mut Model, radius: f64) -> Result<Found> {
    let g = m.gradient(s)?;
    let n = g.len();
    let mut u = vec![0.0; n * n];
    if cholesky(m.hessian(s)?, 0.0, &mut u).is_err() {
        return Ok(None);
    }
    let best: Vec<f64> = upper_solve(&u, &lower_solve(&u, &g))
        .iter()
        .map(|v| -v)
        .collect();
    if norm(&best) < radius {
        return Ok(Some((best, false)));
    }
    let bg = m.product(s, &g)?;
    let scale = -(dot(&g, &g) / dot(&g, &bg));
    let cauchy: Vec<f64> = g.iter().map(|g| scale * g).collect();
    let size = norm(&cauchy);
    if size >= radius {
        return Ok(Some((
            cauchy.iter().map(|v| v * (radius / size)).collect(),
            true,
        )));
    }
    let d = step(&best, -1.0, &cauchy);
    let (_, t) = intersections(&cauchy, &d, radius);
    Ok(Some((step(&cauchy, t, &d), true)))
}

fn steihaug(s: &mut Smooth<'_, '_, '_>, m: &mut Model, radius: f64) -> Result<Found> {
    let g = m.gradient(s)?;
    let size = norm(&g);
    let tolerance = size.sqrt().min(0.5) * size;
    let mut z = vec![0.0; g.len()];
    if size < tolerance {
        return Ok(Some((z, false)));
    }
    let mut r = g.clone();
    let mut d: Vec<f64> = r.iter().map(|v| -v).collect();
    // Exact arithmetic ends within n steps; a Hessian that is not symmetric or not a number
    // must not keep this going for ever.
    for _ in 0..20 * g.len() + 20 {
        let bd = m.product(s, &d)?;
        let curvature = dot(&d, &bd);
        if curvature <= 0.0 {
            let (a, b) = intersections(&z, &d, radius);
            let (a, b) = (step(&z, a, &d), step(&z, b, &d));
            let first = m.predicted(s, &a)? < m.predicted(s, &b)?;
            return Ok(Some((if first { a } else { b }, true)));
        }
        let rr = dot(&r, &r);
        let alpha = rr / curvature;
        let next = step(&z, alpha, &d);
        if norm(&next) >= radius {
            let (_, b) = intersections(&z, &d, radius);
            return Ok(Some((step(&z, b, &d), true)));
        }
        r = step(&r, alpha, &bd);
        let after = dot(&r, &r);
        if after.is_nan() {
            return Ok(None);
        }
        if after.sqrt() < tolerance {
            return Ok(Some((next, false)));
        }
        let beta = after / rr;
        d = d.iter().zip(&r).map(|(d, r)| beta * d - r).collect();
        z = next;
    }
    Ok(Some((z, false)))
}

/// `U` with `U.T @ U == h + shift * I`, column by column into `u`; else the number of the first
/// leading block that is not positive definite, the columns before it and its own above the
/// diagonal being filled.
// ponytail: unblocked, O(n^3) with a small constant; faer's factorization does not tell where it
// failed.
fn cholesky(h: &Mat<f64>, shift: f64, u: &mut [f64]) -> std::result::Result<(), usize> {
    let n = h.nrows();
    u.fill(0.0);
    for j in 0..n {
        let (done, rest) = u.split_at_mut(j * n);
        let column = &mut rest[..n];
        for i in 0..j {
            let other = &done[i * n..][..n];
            column[i] = (h[(i, j)] - lanes(&other[..i], &column[..i])) / other[i];
        }
        let d = h[(j, j)] + shift - lanes(&column[..j], &column[..j]);
        if d.is_nan() || d <= 0.0 {
            return Err(j + 1);
        }
        column[j] = d.sqrt();
    }
    Ok(())
}

/// Solves `U.T @ x = b` for the leading block of the size of `b`.
fn lower_solve(u: &[f64], b: &[f64]) -> Vec<f64> {
    let n = u.len().isqrt();
    let mut x = b.to_vec();
    for i in 0..x.len() {
        let column = &u[i * n..][..=i];
        x[i] = (x[i] - dot(&column[..i], &x[..i])) / column[i];
    }
    x
}

/// Solves `U @ x = b` for the leading block of the size of `b`.
fn upper_solve(u: &[f64], b: &[f64]) -> Vec<f64> {
    let n = u.len().isqrt();
    let mut x = b.to_vec();
    for j in (0..x.len()).rev() {
        let column = &u[j * n..][..=j];
        x[j] /= column[j];
        let xj = x[j];
        for (x, u) in x[..j].iter_mut().zip(column) {
            *x -= u * xj;
        }
    }
    x
}

/// An estimate of the smallest singular value of `U` and of its right singular vector.
fn smallest_singular(u: &[f64]) -> (f64, Vec<f64>) {
    let n = u.len().isqrt();
    let mut p = vec![0.0; n];
    let mut w = vec![0.0; n];
    for k in 0..n {
        let diagonal = u[k * n + k];
        let (plus, minus) = ((1.0 - p[k]) / diagonal, (-1.0 - p[k]) / diagonal);
        let after = |v: f64| -> Vec<f64> { (k + 1..n).map(|i| p[i] + u[i * n + k] * v).collect() };
        let (with_plus, with_minus) = (after(plus), after(minus));
        let size = |v: &[f64]| v.iter().map(|v| v.abs()).sum::<f64>();
        let (v, rest) = match plus.abs() + size(&with_plus) >= minus.abs() + size(&with_minus) {
            true => (plus, with_plus),
            false => (minus, with_minus),
        };
        w[k] = v;
        p[k + 1..].copy_from_slice(&rest);
    }
    let v = upper_solve(u, &w);
    let (size_v, size_w) = (norm(&v), norm(&w));
    (size_w / size_v, v.iter().map(|v| v / size_v).collect())
}

fn exact(s: &mut Smooth<'_, '_, '_>, m: &mut Model, radius: f64, maxiter: usize) -> Result<Found> {
    const UPDATE: f64 = 0.01;
    let (k_easy, k_hard) = (0.1, 0.2);
    let g = m.gradient(s)?;
    let n = g.len();
    let previous = m.damping;
    let h = m.hessian(s)?;
    let size = norm(&g);
    let (mut low, mut high, mut frobenius, mut infinity) =
        (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0f64);
    let mut least = f64::INFINITY;
    for i in 0..n {
        let d = h[(i, i)];
        let row: f64 = (0..n).map(|j| h[(i, j)].abs()).sum();
        frobenius += (0..n).map(|j| h[(i, j)] * h[(i, j)]).sum::<f64>();
        infinity = infinity.max(row);
        low = low.min(d + d.abs() - row);
        high = high.max(d - d.abs() + row);
        least = least.min(d);
    }
    let frobenius = frobenius.sqrt();
    let close = n as f64 * f64::EPSILON * infinity;
    let mut upper = (size / radius + (-low).min(frobenius).min(infinity)).max(0.0);
    let mut lower = (-least)
        .max(size / radius - high.min(frobenius).min(infinity))
        .max(0.0);
    if let Some((bound, before)) = previous
        && radius < before
    {
        lower = lower.max(bound);
    }
    let between = |lower: f64, upper: f64| {
        (lower * upper)
            .abs()
            .sqrt()
            .max(lower + UPDATE * (upper - lower))
    };
    let mut lambda = if lower == 0.0 {
        0.0
    } else {
        between(lower, upper)
    };
    let minus: Vec<f64> = g.iter().map(|v| -v).collect();
    let mut u = vec![0.0; n * n];
    let mut failed = Ok(());
    let mut factorized = false;
    let mut shift = lambda;
    let mut p = vec![0.0; n];
    let mut hits = true;
    for _ in 0..maxiter {
        if !std::mem::take(&mut factorized) {
            shift = lambda;
            failed = cholesky(h, shift, &mut u);
        }
        match failed {
            Ok(()) if size > close => {
                p = upper_solve(&u, &lower_solve(&u, &minus));
                let length = norm(&p);
                if length <= radius && lambda == 0.0 {
                    hits = false;
                    break;
                }
                let w = lower_solve(&u, &p);
                let ratio = length / norm(&w);
                let new = lambda + ratio * ratio * (length - radius) / radius;
                if length < radius {
                    let (smallest, z) = smallest_singular(&u);
                    let (a, b) = intersections(&p, &z, radius);
                    let t = if b.abs() < a.abs() { b } else { a };
                    let hp = step(&apply(h, &p), shift, &p);
                    let quadratic = dot(&p, &hp);
                    if (t * t * smallest * smallest) / (quadratic + lambda * radius * radius)
                        <= k_hard
                    {
                        p = step(&p, t, &z);
                        break;
                    }
                    upper = lambda;
                    lower = lower.max(lambda - smallest * smallest);
                    let mut c = vec![0.0; n * n];
                    failed = cholesky(h, new, &mut c);
                    shift = new;
                    if failed.is_ok() {
                        lambda = new;
                        factorized = true;
                        u = c;
                    } else {
                        lower = lower.max(new);
                        lambda = between(lower, upper);
                    }
                } else {
                    if (length - radius).abs() / radius <= k_easy {
                        break;
                    }
                    lower = lambda;
                    lambda = new;
                }
            }
            Ok(()) => {
                // The gradient is all but 0.
                if lambda == 0.0 {
                    p = vec![0.0; n];
                    hits = false;
                    break;
                }
                let (smallest, z) = smallest_singular(&u);
                p = z.iter().map(|z| radius * z).collect();
                if radius * radius * smallest * smallest <= k_hard * lambda * radius * radius {
                    break;
                }
                upper = lambda;
                lower = lower.max(lambda - smallest * smallest);
                lambda = between(lower, upper);
            }
            Err(k) => {
                // What to add to the corner of the leading block to make it singular.
                let above = &u[(k - 1) * n..][..k - 1];
                let delta = dot(above, above) - (h[(k - 1, k - 1)] + shift);
                let mut v: Vec<f64> = above.iter().map(|v| -v).collect();
                v = upper_solve(&u, &v);
                v.push(1.0);
                lower = lower.max(lambda + delta / dot(&v, &v));
                lambda = between(lower, upper);
            }
        }
    }
    m.damping = Some((lower, radius));
    Ok(Some((p, hits)))
}

/// The Lanczos basis of the Krylov space of the Hessian and the gradient, and the tridiagonal
/// matrix that the Hessian is in it.
#[derive(Default)]
struct Lanczos {
    q: Vec<Vec<f64>>,
    diagonal: Vec<f64>,
    off: Vec<f64>,
    /// What is left of the last product, beyond the basis.
    rest: Vec<f64>,
}

impl Lanczos {
    fn grow(&mut self, s: &mut Smooth<'_, '_, '_>, m: &mut Model, g: &[f64]) -> Result<()> {
        let q: Vec<f64> = match self.q.is_empty() {
            true => {
                let size = norm(g);
                g.iter().map(|g| g / size).collect()
            }
            false => {
                let size = norm(&self.rest);
                self.off.push(size);
                self.rest.iter().map(|r| r / size).collect()
            }
        };
        let mut r = m.product(s, &q)?;
        self.diagonal.push(dot(&q, &r));
        self.q.push(q);
        // Against the whole basis, twice: rounding would else bring old directions back.
        for _ in 0..2 {
            for q in &self.q {
                r = step(&r, -dot(q, &r), q);
            }
        }
        self.rest = r;
        Ok(())
    }
}

fn krylov(s: &mut Smooth<'_, '_, '_>, m: &mut Model, radius: f64, inexact: bool) -> Result<Found> {
    let g = m.gradient(s)?;
    let n = g.len();
    let size = norm(&g);
    if size == 0.0 {
        return Ok(Some((vec![0.0; n], false)));
    }
    let (interior, boundary) = match inexact {
        true => (size.min(0.5), size.sqrt().clamp(1e-6, 0.5)),
        false => (1e-8, 1e-6),
    };
    let mut basis = std::mem::take(&mut m.lanczos);
    if basis.q.is_empty() {
        basis.grow(s, m, &g)?;
    }
    let mut history: Vec<f64> = Vec::new();
    let found = loop {
        let Some((h, lambda)) = tridiagonal::solve(&basis.diagonal, &basis.off, size, radius)
        else {
            break None;
        };
        let left = norm(&basis.rest);
        let residual = left * h[h.len() - 1].abs();
        let tolerance = size * if lambda == 0.0 { interior } else { boundary };
        history.push(residual / tolerance);
        let k = history.len();
        // On the edge and ten steps without much progress: more are unlikely to help.
        let stalled = lambda > 0.0
            && k > 11
            && history[k - 11] <= 10.0 * history[k - 1]
            && history[k - 11..].windows(2).all(|w| w[1] <= w[0]);
        if residual <= tolerance
            || left * left <= 2e-16
            || basis.q.len() >= n.min(1_000_000_000 / n)
            || stalled
        {
            let mut p = vec![0.0; n];
            for (q, &h) in basis.q.iter().zip(&h) {
                p = step(&p, h, q);
            }
            break Some((p, lambda > 0.0));
        }
        basis.grow(s, m, &g)?;
    };
    m.lanczos = basis;
    Ok(found)
}

/// `minimize` with a trust region: steps are those that lower the quadratic model the most
/// within a distance that grows while the model is good.
///
/// The gradient must be exact ([`Derivative::Exact`]). [`RegionMethod::Dogleg`] and
/// [`RegionMethod::Exact`] need [`Curvature::Matrix`].
pub fn trust_region(
    f: ScalarFn<'_>,
    x0: &Array,
    gradient: Derivative<'_>,
    curvature: Curvature<'_>,
    method: RegionMethod,
    options: TrustRegionOptions,
    mut callback: Option<Callback<'_>>,
) -> Result<Minimum> {
    let TrustRegionOptions {
        initial_radius,
        max_radius,
        eta,
        gtol,
        maxiter,
    } = options;
    if !(0.0..0.25).contains(&eta) {
        return Err(value("invalid acceptance stringency"));
    }
    if max_radius.is_nan() || max_radius <= 0.0 {
        return Err(value("the max trust radius must be positive"));
    }
    if initial_radius.is_nan() || initial_radius <= 0.0 {
        return Err(value("the initial trust radius must be positive"));
    }
    if initial_radius >= max_radius {
        return Err(value(
            "the initial trust radius must be less than the max trust radius",
        ));
    }
    let x = elements(x0)?;
    let n = x.len();
    let maxiter = maxiter.unwrap_or(n * 200);
    let mut s = Smooth::new(f, gradient, curvature, Bounds::none(n), &x)?;
    // As SciPy's, the models of some methods look at their derivatives as soon as they are made.
    let prepare = |m: &mut Model, s: &mut Smooth<'_, '_, '_>| -> Result<()> {
        match method {
            RegionMethod::Exact { .. } => m.hessian(s).map(drop),
            RegionMethod::Krylov { .. } => m.gradient(s).map(drop),
            _ => Ok(()),
        }
    };
    let mut m = Model::at(x);
    prepare(&mut m, &mut s)?;
    let mut radius = initial_radius;
    let mut nit = 0;
    let mut status = Status::Converged;
    loop {
        let gradient = m.gradient(&mut s)?;
        // SciPy's norm raises for these; `NaN >= gtol` would pass for convergence.
        if gradient.iter().any(|g| !g.is_finite()) {
            return Err(value("array must not contain infs or NaNs"));
        }
        let size = norm(&gradient);
        if size < gtol {
            break;
        }
        // A limit of 0 lets one step through, as in SciPy.
        if nit > 0 && nit >= maxiter {
            status = Status::MaxIterations;
            break;
        }
        let found = match method {
            RegionMethod::Dogleg => dogleg(&mut s, &mut m, radius)?,
            RegionMethod::Ncg => steihaug(&mut s, &mut m, radius)?,
            RegionMethod::Exact { maxiter } => {
                // A limit that is given as infinite must not hang.
                exact(&mut s, &mut m, radius, maxiter.unwrap_or(25).min(100_000))?
            }
            RegionMethod::Krylov { inexact } => krylov(&mut s, &mut m, radius, inexact)?,
        };
        let Some((p, hits)) = found else {
            status = Status::NotConvex;
            break;
        };
        let predicted = m.predicted(&mut s, &p)?;
        let mut proposed = Model::at(step(&m.x, 1.0, &p));
        prepare(&mut proposed, &mut s)?;
        let before = m.value(&mut s)?;
        let actual = before - proposed.value(&mut s)?;
        let promised = before - predicted;
        if promised <= 0.0 {
            status = Status::PrecisionLoss;
            break;
        }
        let rho = actual / promised;
        if rho < 0.25 {
            radius *= 0.25;
        } else if rho > 0.75 && hits {
            radius = (2.0 * radius).min(max_radius);
        }
        if rho > eta {
            m = proposed;
        }
        nit += 1;
        if let Some(c) = &mut callback {
            let f = m.value(&mut s)?;
            if c(&array(&m.x), f)? {
                status = Status::Stopped;
                break;
            }
        }
        // SciPy says success also where the last step ends the iterations.
        if norm(&m.gradient(&mut s)?) < gtol {
            break;
        }
    }
    let fun = m.value(&mut s)?;
    let g = m.gradient(&mut s)?;
    // Counted before the Hessian of the result is looked up, as SciPy does.
    let nhev = s.nhev;
    let hess = match s.curvature {
        Curvature::Matrix(_) => Some(from_matrix(m.hessian(&mut s)?)),
        _ => None,
    };
    Ok(Minimum {
        x: array(&m.x),
        fun,
        jac: Some(array(&g)),
        hess_inv: None,
        corrections: None,
        simplex: None,
        directions: None,
        hess,
        nit,
        nfev: s.o.nfev,
        njev: s.o.njev,
        nhev,
        status,
    })
}
