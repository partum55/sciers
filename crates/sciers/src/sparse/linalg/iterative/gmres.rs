//! GMRES, LGMRES and GCROT(m,k), as SciPy's `_isolve/iterative.py`, `lgmres.py` and
//! `_gcrotmk.py` (Pauli Virtanen).

use faer::Mat;
use numers::{Array, Error, Result};

use super::{
    IterOptions, Iterated, LinearOperator, apply, axpy, dot, dtype_of, nrm2, precondition, real,
    report, residual, scale, system, zeros,
};
use crate::field::{Field, store, with_field};

/// The rotation `[c s; -conj(s) c]` that takes `(f, g)` to `(r, 0)`, with real `c`.
fn givens<T: Field>(f: T, g: T) -> (f64, T, T) {
    if g == T::zero() {
        return (1.0, T::zero(), f);
    }
    let (af, ag) = (f.modulus(), g.modulus());
    if af == 0.0 {
        return (0.0, g.conj() * real::<T>(1.0 / ag), real(ag));
    }
    let d = af.hypot(ag);
    let phase = f * real::<T>(1.0 / af);
    (
        af / d,
        phase * g.conj() * real::<T>(1.0 / d),
        phase * real::<T>(d),
    )
}

fn rotate<T: Field>((c, s): (f64, T), v: &mut [T], k: usize) {
    let (a, b) = (v[k], v[k + 1]);
    v[k] = real::<T>(c) * a + s * b;
    v[k + 1] = -s.conj() * a + real::<T>(c) * b;
}

/// The least squares problem `min |H y - beta e1|` of an Arnoldi process, column by column.
struct Hessenberg<T> {
    /// The columns of `H`.
    h: Vec<Vec<T>>,
    /// Those of its triangular factor.
    r: Vec<Vec<T>>,
    rotations: Vec<(f64, T)>,
    /// The rotated right-hand side.
    g: Vec<T>,
}

impl<T: Field> Hessenberg<T> {
    fn new(beta: T) -> Self {
        Hessenberg {
            h: Vec::new(),
            r: Vec::new(),
            rotations: Vec::new(),
            g: vec![beta],
        }
    }

    /// Adds a column of `j + 2` elements and gives the norm of the residual.
    fn push(&mut self, column: Vec<T>) -> f64 {
        let j = self.r.len();
        let mut r = column.clone();
        self.h.push(column);
        for (k, &rotation) in self.rotations.iter().enumerate() {
            rotate(rotation, &mut r, k);
        }
        let (c, s, diagonal) = givens(r[j], r[j + 1]);
        r[j] = diagonal;
        r.truncate(j + 1);
        self.r.push(r);
        self.rotations.push((c, s));
        self.g.push(T::zero());
        rotate((c, s), &mut self.g, j);
        self.g[j + 1].modulus()
    }

    /// The solution, with zeros for the diagonal elements up to `tol`.
    fn solve(&self, tol: f64) -> Vec<T> {
        let n = self.r.len();
        let mut y = self.g[..n].to_vec();
        for k in (0..n).rev() {
            let diagonal = self.r[k][k];
            y[k] = if diagonal.modulus() > tol {
                y[k].over(diagonal)
            } else {
                T::zero()
            };
            let found = -y[k];
            axpy(&mut y[..k], found, &self.r[k][..k]);
        }
        y
    }

    /// The `y` of least norm among those of the least residual, from the singular values of
    /// the triangular factor: a breakdown leaves it rank deficient.
    fn least_squares(&self) -> Result<Vec<T>> {
        let n = self.r.len();
        let r = Mat::<T>::from_fn(n, n, |i, j| self.r[j].get(i).copied().unwrap_or(T::zero()));
        let svd = r.svd().map_err(|_| Error::NoConvergence)?;
        let (u, s, v) = (svd.U(), svd.S().column_vector(), svd.V());
        let mut y = zeros::<T>(n);
        for k in 0..n {
            // They come largest first.
            if s[k].modulus() <= 2.0 * T::EPS * s[0].modulus() {
                break;
            }
            let part = (0..n).fold(T::zero(), |part, i| part + u[(i, k)].conj() * self.g[i]);
            let part = part.over(s[k]);
            for (i, y) in y.iter_mut().enumerate() {
                *y += v[(i, k)] * part;
            }
        }
        Ok(y)
    }

    /// `H y`.
    fn product(&self, y: &[T]) -> Vec<T> {
        let mut out = zeros(self.h.len() + 1);
        for (column, &y) in self.h.iter().zip(y) {
            axpy(&mut out, y, column);
        }
        out
    }
}

/// The sum of the vectors times their coefficients.
fn combine<T: Field>(vectors: &[Vec<T>], coefficients: &[T]) -> Vec<T> {
    let mut out = zeros(vectors.first().map_or(0, Vec::len));
    for (v, &c) in vectors.iter().zip(coefficients) {
        axpy(&mut out, c, v);
    }
    out
}

/// How [`gmres`] works, besides [`IterOptions`].
#[derive(Default)]
pub struct GmresOptions<'a> {
    /// Iterations between restarts; 20 by default.
    pub restart: Option<usize>,
    /// `maxiter` counts inner iterations, not restarts.
    pub count_inner: bool,
    /// Called with the relative preconditioned residual after each inner iteration.
    pub residual: Option<&'a mut dyn FnMut(f64) -> Result<()>>,
}

fn done<T: Field>(x: Vec<T>, info: i64) -> Result<Iterated> {
    let n = x.len();
    Ok(Iterated {
        x: store(x, &[n])?,
        info,
        iterations: 0,
    })
}

fn gmres_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    mut o: IterOptions<'_>,
    mut own: GmresOptions<'_>,
) -> Result<Iterated> {
    if o.atol < 0.0 {
        return Err(Error::Value("`atol` must be a non-negative number".into()));
    }
    let (b, mut x) = system::<T>(a, b, o.x0.as_ref())?;
    let n = b.len();
    let bnorm = nrm2(&b);
    let atol = o.atol.max(o.rtol * bnorm);
    if bnorm == 0.0 {
        return done(b, 0);
    }
    let eps = 2.0 * T::EPS;
    let maxiter = o.maxiter.unwrap_or(10 * n);
    let restart = own.restart.unwrap_or(20).min(n);
    if restart == 0 {
        return Err(Error::Value("`restart` must be positive".into()));
    }
    let m = o.preconditioner;
    let mut ptol_factor = 1.0_f64;
    let mut ptol = nrm2(&precondition(m, &b)?) * ptol_factor.min(atol / bnorm);
    let mut inner = 0;
    let mut rnorm = 0.0;
    let mut r = Vec::new();

    for iteration in 0..maxiter {
        if iteration == 0 {
            r = match x.iter().any(|&v| v != T::zero()) {
                true => residual(a, &x, &b)?,
                false => b.clone(),
            };
            if nrm2(&r) < atol {
                return done(x, 0);
            }
        }
        let mut v = vec![precondition(m, &r)?];
        let beta = nrm2(&v[0]);
        scale(&mut v[0], real(1.0 / beta));
        let mut problem = Hessenberg::new(real::<T>(beta));
        let mut presid = 0.0;
        let mut breakdown = false;
        for col in 0..restart {
            let mut w = precondition(m, &apply(a, &v[col])?)?;
            // Modified Gram-Schmidt.
            let h0 = nrm2(&w);
            let mut h = Vec::with_capacity(col + 2);
            for basis in &v {
                let c = dot(basis, &w);
                h.push(c);
                axpy(&mut w, -c, basis);
            }
            let h1 = nrm2(&w);
            // An exact solution.
            breakdown = h1 <= eps * h0;
            h.push(real(if breakdown { 0.0 } else { h1 }));
            if !breakdown {
                scale(&mut w, real(1.0 / h1));
            }
            v.push(w);
            presid = problem.push(h);
            inner += 1;
            if let Some(f) = &mut own.residual {
                f(presid / bnorm)?;
            }
            if own.count_inner && inner == maxiter {
                break;
            }
            if presid <= ptol || breakdown {
                break;
            }
        }
        axpy(&mut x, T::one(), &combine(&v, &problem.solve(0.0)));
        r = residual(a, &x, &b)?;
        rnorm = nrm2(&r);

        if own.count_inner && inner == maxiter {
            let info = if rnorm <= atol { 0 } else { maxiter };
            return done(x, info as i64);
        }
        report(&mut o.callback, &x)?;
        if rnorm <= atol || breakdown {
            break;
        }
        ptol_factor = match presid <= ptol {
            // The inner loop passed but the outer one did not.
            true => (0.25 * ptol_factor).max(eps),
            false => (1.5 * ptol_factor).min(1.0),
        };
        ptol = presid * ptol_factor.min(atol / rnorm);
    }
    let info = if rnorm <= atol { 0 } else { maxiter };
    done(x, info as i64)
}

/// The generalized minimal residual method, restarted and preconditioned from the left.
pub fn gmres(
    a: &dyn LinearOperator,
    b: &Array,
    options: IterOptions<'_>,
    own: GmresOptions<'_>,
) -> Result<Iterated> {
    with_field!(dtype_of(a, b)?, T => gmres_impl::<T>(a, b, options, own))
}

/// The result of [`fgmres`].
struct Arnoldi<T> {
    problem: Hessenberg<T>,
    /// The orthonormal basis.
    v: Vec<Vec<T>>,
    /// The preconditioned vectors.
    z: Vec<Vec<T>>,
    /// The projections of the basis on `cs`, a column each.
    b: Vec<Vec<T>>,
    y: Vec<T>,
    residual: f64,
}

/// What [`fgmres`] preconditions with and projects out.
struct Flexible<'a, T> {
    left: Option<&'a dyn LinearOperator>,
    right: Option<&'a dyn LinearOperator>,
    /// The vectors `C` of GCROT.
    cs: Vec<&'a [T]>,
    /// The augmentation vectors of LGMRES, and `A` times them if known.
    outer: &'a [(Vec<T>, Option<Vec<T>>)],
    prepend: bool,
}

/// The flexible Arnoldi process. `None` if it meets numbers that are not finite.
fn fgmres<T: Field>(
    a: &dyn LinearOperator,
    v0: Vec<T>,
    m: usize,
    atol: f64,
    f: &Flexible<'_, T>,
) -> Result<Option<Arnoldi<T>>> {
    let eps = 2.0 * T::EPS;
    let m = m + f.outer.len();
    let mut v = vec![v0];
    let mut z = Vec::new();
    let mut b = Vec::new();
    let mut problem = Hessenberg::new(T::one());
    let mut res = f64::NAN;
    for j in 0..m {
        let augmented = match f.prepend {
            true => f.outer.get(j),
            false => j.checked_sub(m - f.outer.len()).map(|i| &f.outer[i]),
        };
        let (zj, known) = match augmented {
            Some((zj, w)) => (zj.clone(), w.clone()),
            None => {
                // With the augmentation first, the Krylov vectors start again from `v0`.
                let from = if f.prepend && j == f.outer.len() {
                    &v[0]
                } else {
                    &v[j]
                };
                (precondition(f.right, from)?, None)
            }
        };
        let mut w = match known {
            Some(w) => w,
            None => precondition(f.left, &apply(a, &zj)?)?,
        };
        let w_norm = nrm2(&w);
        let projected = f.cs.iter().map(|c| {
            let alpha = dot(c, &w);
            axpy(&mut w, -alpha, c);
            alpha
        });
        b.push(projected.collect::<Vec<_>>());
        let mut h = Vec::with_capacity(j + 2);
        for basis in &v {
            let alpha = dot(basis, &w);
            h.push(alpha);
            axpy(&mut w, -alpha, basis);
        }
        let last = nrm2(&w);
        h.push(real(last));
        // Careful with denormals.
        if (1.0 / last).is_finite() {
            scale(&mut w, real(1.0 / last));
        }
        // `w` is in the span of the vectors before it, or has NaNs.
        let breakdown = last.is_nan() || last <= eps * w_norm;
        v.push(w);
        z.push(zj);
        res = problem.push(h);
        if res < atol || breakdown {
            break;
        }
    }
    let Some(diagonal) = problem.r.last().and_then(|r| r.last()) else {
        return Err(Error::Value("the inner iterations need a vector".into()));
    };
    if !diagonal.modulus().is_finite() {
        return Ok(None);
    }
    let y = problem.least_squares()?;
    Ok(Some(Arnoldi {
        problem,
        v,
        z,
        b,
        y,
        residual: res,
    }))
}

/// How [`lgmres`] works, besides [`IterOptions`].
pub struct LgmresOptions<'a> {
    /// Inner iterations of each outer one.
    pub inner_m: usize,
    /// Vectors to carry from one to the next.
    pub outer_k: usize,
    /// Those vectors, each with `A` times it if known. They are read and updated.
    pub outer_v: &'a mut Vec<(Array, Option<Array>)>,
    /// Keep the products in `outer_v`.
    pub store_outer_av: bool,
    /// Put the vectors of `outer_v` before the Krylov ones.
    pub prepend_outer_v: bool,
}

fn lgmres_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    mut o: IterOptions<'_>,
    own: LgmresOptions<'_>,
) -> Result<Iterated> {
    if o.atol < 0.0 {
        return Err(Error::Value("`atol` must be a non-negative number".into()));
    }
    let (b, mut x) = system::<T>(a, b, o.x0.as_ref())?;
    let n = b.len();
    let bnorm = nrm2(&b);
    let atol = o.atol.max(o.rtol * bnorm);
    if bnorm == 0.0 {
        return done(b, 0);
    }
    let maxiter = o.maxiter.unwrap_or(1000);
    let m = o.preconditioner;
    let mut outer = Vec::with_capacity(own.outer_v.len());
    for (v, av) in own.outer_v.iter() {
        let av = av.as_ref().map(|w| super::vector(w, n)).transpose()?;
        outer.push((super::vector::<T>(v, n)?, av));
    }
    let mut factor = 1.0_f64;
    let mut info = maxiter;
    let mut converged = false;
    for k_outer in 0..maxiter {
        let mut r = residual(a, &x, &b)?;
        report(&mut o.callback, &x)?;
        let rnorm = nrm2(&r);
        if rnorm <= atol {
            converged = true;
            break;
        }
        // The inner iterations start from -M (A x - b).
        r = precondition(m, &r)?;
        let first = nrm2(&r);
        if first == 0.0 {
            return Err(Error::Runtime(format!(
                "Preconditioner returned a zero vector; |v| ~ {rnorm:.1e}, |M v| = 0"
            )));
        }
        scale(&mut r, real(1.0 / first));
        let ptol = factor.min(atol / rnorm);
        let inner = Flexible {
            left: m,
            right: None,
            cs: Vec::new(),
            outer: &outer,
            prepend: own.prepend_outer_v,
        };
        let found = fgmres(a, r, own.inner_m, ptol, &inner)?;
        let found = found.map(|mut s| {
            scale(&mut s.y, real(first));
            s
        });
        let Some(found) = found.filter(|s| s.y.iter().all(|y| y.modulus().is_finite())) else {
            // Overflow or the like, which nothing here can repair.
            info = k_outer + 1;
            break;
        };
        factor = match found.residual > ptol {
            true => (1.5 * factor).min(1.0),
            false => (0.25 * factor).max(1e-16),
        };
        let dx = combine(&found.z, &found.y);
        let norm = nrm2(&dx);
        if norm > 0.0 {
            let product = own.store_outer_av.then(|| {
                let mut av = combine(&found.v, &found.problem.product(&found.y));
                scale(&mut av, real(1.0 / norm));
                av
            });
            let mut kept = dx.clone();
            scale(&mut kept, real(1.0 / norm));
            outer.push((kept, product));
        }
        let extra = outer.len().saturating_sub(own.outer_k);
        outer.drain(..extra);
        axpy(&mut x, T::one(), &dx);
    }
    own.outer_v.clear();
    for (v, av) in outer {
        let av = av.map(|w| store(w, &[n])).transpose()?;
        own.outer_v.push((store(v, &[n])?, av));
    }
    done(x, if converged { 0 } else { info as i64 })
}

/// GMRES that keeps some vectors between restarts.
pub fn lgmres(
    a: &dyn LinearOperator,
    b: &Array,
    options: IterOptions<'_>,
    own: LgmresOptions<'_>,
) -> Result<Iterated> {
    with_field!(dtype_of(a, b)?, T => lgmres_impl::<T>(a, b, options, own))
}

/// Which vectors [`gcrotmk`] drops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Truncate {
    /// The oldest.
    #[default]
    Oldest,
    /// Those of the smallest singular values.
    Smallest,
}

/// How [`gcrotmk`] works, besides [`IterOptions`].
pub struct GcrotOptions<'a> {
    /// Inner iterations of each outer one.
    pub m: usize,
    /// Vectors to carry from one to the next.
    pub k: usize,
    /// Pairs `(c, u)` with `c = A u`, or `None` to have it computed. They are read and updated.
    pub cu: &'a mut Vec<(Option<Array>, Array)>,
    /// Leave the vectors `c` out of `cu` at the end.
    pub discard_c: bool,
    /// Which vectors to drop.
    pub truncate: Truncate,
}

/// The QR factorization of the columns `c` with pivoting, as `u := u P R^-1`: the orthonormal
/// vectors with those of `u` that belong to them. Columns that depend on the others are dropped.
fn orthonormalize<T: Field>(mut columns: Vec<(Vec<T>, Vec<T>)>) -> Vec<(Vec<T>, Vec<T>)> {
    let mut out: Vec<(Vec<T>, Vec<T>)> = Vec::new();
    let mut first = 0.0;
    while !columns.is_empty() && out.len() < columns.first().map_or(0, |c| c.0.len()) {
        let norms: Vec<f64> = columns.iter().map(|c| nrm2(&c.0)).collect();
        let pivot = (1..norms.len()).fold(0, |p, i| if norms[i] > norms[p] { i } else { p });
        let norm = norms[pivot];
        if out.is_empty() {
            first = norm;
        }
        if norm < 1e-12 * first || norm == 0.0 {
            break;
        }
        let (mut q, mut u) = columns.remove(pivot);
        scale(&mut q, real(1.0 / norm));
        scale(&mut u, real(1.0 / norm));
        for (c, v) in &mut columns {
            let r = dot(&q, c);
            axpy(c, -r, &q);
            axpy(v, -r, &u);
        }
        out.push((q, u));
    }
    out
}

/// The new vectors of the "smallest" truncation, from the `k - 1` largest singular values of
/// `B R^-1`.
fn truncate_smallest<T: Field>(
    cu: &[(Vec<T>, Vec<T>)],
    found: &Arnoldi<T>,
    keep: usize,
) -> Result<Vec<(Vec<T>, Vec<T>)>> {
    let columns = found.problem.r.len();
    let mut d = Mat::<T>::zeros(cu.len(), columns);
    for i in 0..cu.len() {
        for j in 0..columns {
            let mut x = found.b[j][i];
            for k in 0..j {
                x -= d[(i, k)] * found.problem.r[j][k];
            }
            d[(i, j)] = x.over(found.problem.r[j][j]);
        }
    }
    let svd = d.svd().map_err(|_| Error::NoConvergence)?;
    let u = svd.U();
    let mut new: Vec<(Vec<T>, Vec<T>)> = Vec::new();
    for w in 0..keep.min(u.ncols()) {
        let n = cu[0].0.len();
        let (mut c, mut v) = (zeros::<T>(n), zeros::<T>(n));
        for (i, (ci, ui)) in cu.iter().enumerate() {
            axpy(&mut c, u[(i, w)], ci);
            axpy(&mut v, u[(i, w)], ui);
        }
        // Rounding errors add up here, so orthogonalize again.
        for (cp, up) in &new {
            let alpha = dot(cp, &c);
            axpy(&mut c, -alpha, cp);
            axpy(&mut v, -alpha, up);
        }
        let alpha = real::<T>(1.0 / nrm2(&c));
        scale(&mut c, alpha);
        scale(&mut v, alpha);
        new.push((c, v));
    }
    Ok(new)
}

fn gcrotmk_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    mut o: IterOptions<'_>,
    own: GcrotOptions<'_>,
) -> Result<Iterated> {
    if o.atol < 0.0 {
        return Err(Error::Value("`atol` must be a non-negative number".into()));
    }
    let (b, mut x) = system::<T>(a, b, o.x0.as_ref())?;
    let n = b.len();
    let bnorm = nrm2(&b);
    let atol = o.atol.max(o.rtol * bnorm);
    if bnorm == 0.0 {
        return done(b, 0);
    }
    let mut r = match o.x0 {
        Some(_) => residual(a, &x, &b)?,
        None => b.clone(),
    };
    let mut given = Vec::with_capacity(own.cu.len());
    for (c, u) in own.cu.iter() {
        let c = c
            .as_ref()
            .filter(|_| !own.discard_c)
            .map(|c| super::vector::<T>(c, n))
            .transpose()?;
        given.push((c, super::vector::<T>(u, n)?));
    }
    // Vectors that came with their products go to the back, as SciPy sorts them.
    given.sort_by_key(|(c, _)| c.is_some());
    let mut columns = Vec::with_capacity(given.len());
    for (c, u) in given {
        let c = match c {
            Some(c) => c,
            None => apply(a, &u)?,
        };
        columns.push((c, u));
    }
    let mut cu = orthonormalize(columns);
    cu.reverse();
    // Solve first in the span of these vectors.
    for (c, u) in &cu {
        let y = dot(c, &r);
        axpy(&mut x, y, u);
        axpy(&mut r, -y, c);
    }

    let maxiter = o.maxiter.unwrap_or(1000);
    let mut info = maxiter;
    for j_outer in 0..maxiter {
        report(&mut o.callback, &x)?;
        let mut beta = nrm2(&r);
        if beta <= atol && (j_outer > 0 || !cu.is_empty()) {
            // Recompute the residual to avoid rounding errors.
            r = residual(a, &x, &b)?;
            beta = nrm2(&r);
        }
        if beta <= atol {
            info = 0;
            break;
        }
        let ml = own.m + own.k.saturating_sub(cu.len());
        let inner = Flexible {
            left: None,
            right: o.preconditioner,
            cs: cu.iter().map(|(c, _)| c.as_slice()).collect(),
            outer: &[],
            prepend: false,
        };
        let mut v0 = r.clone();
        scale(&mut v0, real(1.0 / beta));
        let Some(mut found) = fgmres(a, v0, ml, atol / beta, &inner)? else {
            info = j_outer + 1;
            break;
        };
        scale(&mut found.y, real(beta));

        // ux = (Z - U B) y and cx = V H y, with cx = A ux.
        let mut ux = combine(&found.z, &found.y);
        for (i, (_, u)) in cu.iter().enumerate() {
            let by = found
                .b
                .iter()
                .zip(&found.y)
                .fold(T::zero(), |mut s, (b, &y)| {
                    s += b[i] * y;
                    s
                });
            axpy(&mut ux, -by, u);
        }
        let mut cx = combine(&found.v, &found.problem.product(&found.y));
        let alpha = 1.0 / nrm2(&cx);
        if !alpha.is_finite() {
            continue;
        }
        scale(&mut cx, real(alpha));
        scale(&mut ux, real(alpha));
        let gamma = dot(&cx, &r);
        axpy(&mut r, -gamma, &cx);
        axpy(&mut x, gamma, &ux);

        match own.truncate {
            Truncate::Oldest => {
                let extra = (cu.len() + 1).saturating_sub(own.k).min(cu.len());
                cu.drain(..extra);
            }
            Truncate::Smallest => {
                if cu.len() >= own.k && !cu.is_empty() {
                    cu = truncate_smallest(&cu, &found, own.k.saturating_sub(1))?;
                }
            }
        }
        cu.push((cx, ux));
    }

    own.cu.clear();
    for (c, u) in cu {
        let c = (!own.discard_c).then(|| store(c, &[n])).transpose()?;
        own.cu.push((c, store(u, &[n])?));
    }
    // The solution joins the span.
    own.cu.push((None, store(x.clone(), &[n])?));
    done(x, info as i64)
}

/// GCROT(m,k): flexible GMRES that recycles vectors between restarts.
pub fn gcrotmk(
    a: &dyn LinearOperator,
    b: &Array,
    options: IterOptions<'_>,
    own: GcrotOptions<'_>,
) -> Result<Iterated> {
    with_field!(dtype_of(a, b)?, T => gcrotmk_impl::<T>(a, b, options, own))
}
