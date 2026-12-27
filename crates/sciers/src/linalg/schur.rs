//! Hessenberg, Schur and QZ decompositions, the generalized eigenproblem, matrix equations and
//! functions of matrices.
//!
//! These functions take one matrix. They compute in double precision and give results in the
//! precision of their arguments.
//!
//! The Schur form comes from QR iterations on the Hessenberg matrix that `faer` reduces to, the
//! generalized one from the QZ iterations of `faer`. Blocks are reordered by direct swapping, through the
//! solution of a small Sylvester equation.

mod equations;
mod matfuncs;
mod qr;
pub(super) mod qz;
pub(super) mod sylvester;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::ComputeEigenvectors;
use faer::linalg::gevd::{self, GeneralizedSchurParams};
use faer::linalg::matmul::matmul;
use faer::linalg::{evd::hessenberg, householder};
use faer::{Accum, Auto, Col, Conj, Mat, MatMut, MatRef, Par, c64};
use numers::{Array, Complex, DType, Error, Result};

use super::decomp::{pow2, scaled};
use crate::field::{Field, load, owned, push, store, view, work_dtype};
use crate::par;

pub use equations::{
    solve_continuous_are, solve_continuous_lyapunov, solve_discrete_are, solve_discrete_lyapunov,
    solve_sylvester,
};
pub use matfuncs::{
    Logm, Sqrtm, coshm, cosm, expm_cond, expm_frechet, fractional_matrix_power, funm, logm, signm,
    sinhm, sinm, sqrtm, tanhm, tanm,
};
pub use qz::{GeneralizedEig, Qz, eig_generalized, ordqz, qz};

/// `f64` or `c64`: what this module computes in.
pub(in crate::linalg) trait Num:
    Field + faer::traits::ComplexField<Real = f64>
{
    const REAL: bool;
    /// The QR iterations on the upper Hessenberg `h`, as in [`qr`].
    fn qr_iterate(h: &mut Mat<Self>, z: &mut Mat<Self>) -> bool;

    /// The QZ iterations on `(h, t)`, an upper Hessenberg and an upper triangular matrix, which
    /// are overwritten by their generalized Schur form. `q` and `z` are multiplied from the right.
    fn qz_iterate(
        h: MatMut<'_, Self>,
        t: MatMut<'_, Self>,
        q: Option<MatMut<'_, Self>>,
        z: MatMut<'_, Self>,
        par: Par,
    );

    fn c(self) -> c64 {
        c64::new(self.re(), self.im())
    }
}

impl Num for f64 {
    const REAL: bool = true;

    fn qr_iterate(h: &mut Mat<f64>, z: &mut Mat<f64>) -> bool {
        qr::real(h, z)
    }

    fn qz_iterate(
        h: MatMut<'_, f64>,
        t: MatMut<'_, f64>,
        q: Option<MatMut<'_, f64>>,
        z: MatMut<'_, f64>,
        par: Par,
    ) {
        use gevd::qz_real::{hessenberg_to_qz, hessenberg_to_qz_scratch};
        let n = h.nrows();
        let params = unblocked::<f64>();
        let (mut re, mut im, mut beta) = (Col::zeros(n), Col::zeros(n), Col::zeros(n));
        let mut mem = MemBuffer::new(hessenberg_to_qz_scratch::<f64>(n, par, params));
        hessenberg_to_qz(
            h,
            t,
            q,
            Some(z),
            re.as_mut(),
            im.as_mut(),
            beta.as_mut(),
            ComputeEigenvectors::Yes,
            par,
            params,
            MemStack::new(&mut mem),
        );
    }
}

impl Num for c64 {
    const REAL: bool = false;

    fn qr_iterate(h: &mut Mat<c64>, z: &mut Mat<c64>) -> bool {
        qr::complex(h, z)
    }

    fn qz_iterate(
        h: MatMut<'_, c64>,
        t: MatMut<'_, c64>,
        q: Option<MatMut<'_, c64>>,
        z: MatMut<'_, c64>,
        par: Par,
    ) {
        use gevd::qz_cplx::{hessenberg_to_qz, hessenberg_to_qz_scratch};
        let n = h.nrows();
        let params = unblocked::<c64>();
        let (mut alpha, mut beta) = (Col::zeros(n), Col::zeros(n));
        let mut mem = MemBuffer::new(hessenberg_to_qz_scratch::<c64>(n, par, params));
        hessenberg_to_qz(
            h,
            t,
            q,
            Some(z),
            alpha.as_mut(),
            beta.as_mut(),
            ComputeEigenvectors::Yes,
            par,
            params,
            MemStack::new(&mut mem),
        );
    }
}

/// Parameters of faer's QZ iterations without blocking: the blocked ones of faer 0.24 lose
/// orthogonality (1e-11 at order 78) and underestimate their scratch space.
// ponytail: single bulge, one thread; large pencils wait for a fixed faer.
fn unblocked<W: Num>() -> GeneralizedSchurParams {
    let mut params: GeneralizedSchurParams = Auto::<W>::auto();
    params.blocking_threshold = usize::MAX;
    params
}

/// Runs `$body` with `$W` as `c64` if `$dtype` is complex, else `f64`.
macro_rules! with_wide {
    ($dtype:expr, $W:ident => $body:expr) => {
        match $dtype {
            numers::DType::C64 | numers::DType::C128 => {
                type $W = faer::c64;
                $body
            }
            _ => {
                type $W = f64;
                $body
            }
        }
    };
}
use with_wide;

fn complex_of(dtype: DType) -> DType {
    match dtype {
        DType::F32 | DType::C64 => DType::C64,
        _ => DType::C128,
    }
}

/// A two-dimensional array as a matrix.
fn matrix<W: Num>(a: &Array) -> Result<Mat<W>> {
    let [m, n] = *a.shape() else {
        return Err(Error::Value("expected a two-dimensional array".into()));
    };
    Ok(owned(view(&load::<W>(a, a.shape())?, m, n)))
}

fn square_matrix<W: Num>(a: &Array) -> Result<Mat<W>> {
    match a.shape() {
        [m, n] if m == n => matrix(a),
        _ => Err(Error::Value("expected square matrix".into())),
    }
}

/// `m` as an array of `dtype`, which must be complex if `m` is.
fn array<W: Num>(m: MatRef<'_, W>, dtype: DType) -> Result<Array> {
    let mut data = Vec::with_capacity(m.nrows() * m.ncols());
    push(&mut data, m);
    cast(store(data, &[m.nrows(), m.ncols()])?, dtype)
}

fn cast(a: Array, dtype: DType) -> Result<Array> {
    match a.dtype() == dtype {
        true => Ok(a),
        false => a.astype(dtype),
    }
}

fn vector(v: &[c64], dtype: DType) -> Result<Array> {
    let data = v.iter().map(|x| Complex { re: x.re, im: x.im }).collect();
    cast(Array::from_vec(data, &[v.len()])?, dtype)
}

/// `v` as `dtype`, dropping the imaginary parts if that is a real one.
fn vector_of(v: &[c64], dtype: DType) -> Result<Array> {
    match dtype {
        DType::F32 | DType::F64 => cast(
            Array::from_vec(v.iter().map(|x| x.re).collect(), &[v.len()])?,
            dtype,
        ),
        _ => vector(v, dtype),
    }
}

fn mul<W: Num>(a: MatRef<'_, W>, b: MatRef<'_, W>) -> Mat<W> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    par::with(a.nrows().max(b.ncols()), |par| {
        matmul(&mut out, Accum::Replace, a, b, W::one(), par)
    });
    out
}

/// The conjugate transpose.
fn adjoint<W: Num>(a: MatRef<'_, W>) -> Mat<W> {
    Mat::from_fn(a.ncols(), a.nrows(), |i, j| a[(j, i)].conj())
}

/// The largest magnitude of the elements.
fn max_abs<W: Num>(a: MatRef<'_, W>) -> f64 {
    let mut big = 0.0f64;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            big = big.max(a[(i, j)].modulus());
        }
    }
    big
}

/// The size of the diagonal block of a (quasi-)triangular matrix that starts at `k`.
pub(in crate::linalg) fn block<W: Num>(s: MatRef<'_, W>, k: usize) -> usize {
    1 + usize::from(k + 1 < s.nrows() && s[(k + 1, k)] != W::zero())
}

/// The unitary 2 by 2 matrix whose first column is `(x0, x1)`, scaled to norm 1.
fn unitary<W: Num>(x0: W, x1: W) -> Mat<W> {
    let norm = x0.modulus().hypot(x1.modulus());
    let (x0, x1) = match norm > 0.0 && norm.is_finite() {
        true => (
            W::parts(x0.re() / norm, x0.im() / norm),
            W::parts(x1.re() / norm, x1.im() / norm),
        ),
        false => (W::one(), W::zero()),
    };
    let rows = [[x0, -x1.conj()], [x1, x0.conj()]];
    Mat::from_fn(2, 2, |i, j| rows[i][j])
}

/// `s = q^H a z` in Schur form, or `(s, t) = q^H (a, b) z` in generalized Schur form. `q` is not
/// kept for the former.
pub(in crate::linalg) struct Pencil<W> {
    pub s: Mat<W>,
    pub t: Option<Mat<W>>,
    pub q: Option<Mat<W>>,
    pub z: Mat<W>,
}

impl<W: Num> Pencil<W> {
    /// Multiplies the rows from `k` of `s` and `t` by `u^H`, and their columns by `v`.
    fn transform(&mut self, k: usize, u: MatRef<'_, W>, v: MatRef<'_, W>) {
        let (n, m) = (self.z.nrows(), u.nrows());
        let columns = |a: &mut Mat<W>, rows: usize, v: MatRef<'_, W>| {
            let mut old = vec![W::zero(); m];
            for i in 0..rows {
                for (j, x) in old.iter_mut().enumerate() {
                    *x = a[(i, k + j)];
                }
                for j in 0..m {
                    a[(i, k + j)] = (0..m).fold(W::zero(), |sum, l| sum + old[l] * v[(l, j)]);
                }
            }
        };
        for a in [Some(&mut self.s), self.t.as_mut()].into_iter().flatten() {
            let mut old = vec![W::zero(); m];
            for j in k..n {
                for (i, x) in old.iter_mut().enumerate() {
                    *x = a[(k + i, j)];
                }
                for i in 0..m {
                    a[(k + i, j)] =
                        (0..m).fold(W::zero(), |sum, l| sum + u[(l, i)].conj() * old[l]);
                }
            }
            columns(a, k + m, v);
        }
        if let Some(q) = &mut self.q {
            columns(q, n, u);
        }
        columns(&mut self.z, n, v);
    }

    /// The diagonal element of `t` at `i`, which is 1 for a Schur form.
    fn diagonal(&self, i: usize) -> W {
        self.t.as_ref().map_or(W::one(), |t| t[(i, i)])
    }

    /// The block of 2 by 2 at `k` with each row divided by the diagonal of `t`, whose eigenvalues
    /// are those of the block: half the sum and half the difference of its diagonal elements,
    /// its off-diagonal ones, and the discriminant over the square of the scale.
    fn quadratic(&self, k: usize, unit: f64) -> [f64; 6] {
        let (b1, b2) = (
            self.diagonal(k).re() / unit,
            self.diagonal(k + 1).re() / unit,
        );
        let s = |i: usize, j: usize| self.s[(k + i, k + j)].re();
        let (a, b, c, d) = (s(0, 0) / b1, s(0, 1) / b1, s(1, 0) / b2, s(1, 1) / b2);
        let (p, h) = (a / 2.0 + d / 2.0, a / 2.0 - d / 2.0);
        let scale = h.abs().max(b.abs()).max(c.abs());
        let disc = match scale > 0.0 {
            true => (h / scale).powi(2) + (b / scale) * (c / scale),
            false => 0.0,
        };
        [p, h, b, c, disc, scale]
    }

    /// Brings the diagonal block of size `size` at `k` to the standard form: `t` diagonal and not
    /// negative there, a 2 by 2 block only for a pair of complex eigenvalues, and for a Schur
    /// form with equal diagonal elements.
    fn standardize(&mut self, k: usize, size: usize) {
        let zero = W::zero();
        if size == 1 {
            let Some(t) = &mut self.t else { return };
            let d = t[(k, k)];
            let modulus = d.modulus();
            if modulus > 0.0 && (d.im() != 0.0 || d.re() < 0.0) {
                let turn = W::parts(d.re() / modulus, -d.im() / modulus);
                for a in [&mut self.s, t, &mut self.z] {
                    for x in a.col_as_slice_mut(k) {
                        *x *= turn;
                    }
                }
                t[(k, k)] = W::parts(modulus, 0.0);
            }
            return;
        }
        if let Some(t) = &self.t
            && (t[(k, k + 1)] != zero
                || t[(k + 1, k)] != zero
                || t[(k, k)].re() < 0.0
                || t[(k + 1, k + 1)].re() < 0.0)
        {
            let b = owned(t.as_ref().submatrix(k, k, 2, 2));
            if let Ok(svd) = b.svd() {
                let (u, v) = (owned(svd.U()), owned(svd.V()));
                let d = [svd.S()[0], svd.S()[1]];
                self.transform(k, u.as_ref(), v.as_ref());
                let t = self.t.as_mut().expect("there is one");
                for i in 0..2 {
                    for j in 0..2 {
                        t[(k + i, k + j)] = if i == j { d[i] } else { zero };
                    }
                }
            }
        }
        let [p, h, b, c, disc, scale] = self.quadratic(k, 1.0);
        if disc < 0.0 {
            // A Schur form turns until the diagonal elements are equal.
            if self.t.is_none() && h != 0.0 {
                // The smaller of the two angles, as in LAPACK.
                let sum = b + c;
                let (sn, cs) = (0.5 * (-2.0 * h * 1f64.copysign(sum)).atan2(sum.abs())).sin_cos();
                let g = unitary(W::parts(cs, 0.0), W::parts(sn, 0.0));
                self.transform(k, g.as_ref(), g.as_ref());
                let mean = W::parts(p, 0.0);
                self.s[(k, k)] = mean;
                self.s[(k + 1, k + 1)] = mean;
            }
            return;
        }
        // Real eigenvalues: two blocks of one element, the eigenvalue of the larger magnitude
        // first.
        let l = p + (scale * disc.sqrt()).copysign(p);
        let (b1, b2) = (self.diagonal(k).re(), self.diagonal(k + 1).re());
        let s = |i: usize, j: usize| self.s[(k + i, k + j)].re();
        let (first, second) = ([s(0, 0) - l * b1, s(0, 1)], [s(1, 0), s(1, 1) - l * b2]);
        let row = match first[0].hypot(first[1]) >= second[0].hypot(second[1]) {
            true => first,
            false => second,
        };
        let v = unitary(W::parts(-row[1], 0.0), W::parts(row[0], 0.0));
        let u = match &self.t {
            None => v.clone(),
            Some(t) => left_vector(
                self.s.as_ref().submatrix(k, k, 2, 2),
                t.as_ref().submatrix(k, k, 2, 2),
                v.as_ref().submatrix(0, 0, 2, 1),
            ),
        };
        self.transform(k, u.as_ref(), v.as_ref());
        for a in [Some(&mut self.s), self.t.as_mut()].into_iter().flatten() {
            a[(k + 1, k)] = zero;
        }
        self.standardize(k, 1);
        self.standardize(k + 1, 1);
    }

    /// Standardizes every diagonal block.
    fn standardize_all(&mut self) {
        let mut k = 0;
        while k < self.s.nrows() {
            let size = block(self.s.as_ref(), k);
            self.standardize(k, size);
            k += size;
        }
    }

    /// Swaps the neighbouring diagonal blocks of sizes `p` and `q` that start at `k`.
    pub fn swap(&mut self, k: usize, p: usize, q: usize) -> Result<()> {
        let m = p + q;
        let s = owned(self.s.as_ref().submatrix(k, k, m, m));
        let t = self
            .t
            .as_ref()
            .map(|t| owned(t.as_ref().submatrix(k, k, m, m)));
        let (u, v) = if m == 2 {
            // The eigenvector of the second eigenvalue goes first.
            let (t11, t12, t22) = match &t {
                Some(t) => (t[(0, 0)], t[(0, 1)], t[(1, 1)]),
                None => (W::one(), W::zero(), W::one()),
            };
            let x0 = t22 * s[(0, 1)] - s[(1, 1)] * t12;
            let mut x1 = s[(1, 1)] * t11 - t22 * s[(0, 0)];
            // Every vector is one of them if the second of the pair is 0 / 0.
            if x0 == W::zero() && x1 == W::zero() {
                x1 = W::one();
            }
            // With a real first element that is not negative, as in LAPACK.
            let turn = match x0.modulus() {
                size if size > 0.0 => W::parts(x0.re() / size, -x0.im() / size),
                _ => W::one(),
            };
            let v = unitary(x0 * turn, x1 * turn);
            let u = match &t {
                None => v.clone(),
                Some(t) => left_vector(s.as_ref(), t.as_ref(), v.as_ref().submatrix(0, 0, 2, 1)),
            };
            (u, v)
        } else {
            // s11 r - l s22 = -s12 and t11 r - l t22 = -t12, with l = r for a Schur form.
            let count = p * q;
            let unknowns = if t.is_some() { 2 * count } else { count };
            let l_at = unknowns - count;
            let mut system = vec![W::zero(); unknowns * unknowns];
            let mut rhs = vec![W::zero(); unknowns];
            for (e, a) in [Some(&s), t.as_ref()].into_iter().flatten().enumerate() {
                for i in 0..p {
                    for j in 0..q {
                        let row = (e * count + i * q + j) * unknowns;
                        for h in 0..p {
                            system[row + h * q + j] += a[(i, h)];
                        }
                        for h in 0..q {
                            system[row + l_at + i * q + h] += -a[(p + h, p + j)];
                        }
                        rhs[e * count + i * q + j] = -a[(i, p + j)];
                    }
                }
            }
            let big = max_abs(s.as_ref()).max(t.as_ref().map_or(1.0, |t| max_abs(t.as_ref())));
            sylvester::small_solve(&mut system, &mut rhs, (W::EPS * big).max(f64::MIN_POSITIVE));
            let basis = |at: usize| {
                let x = Mat::from_fn(m, q, |i, j| match i < p {
                    true => rhs[at + i * q + j],
                    false if i - p == j => W::one(),
                    false => W::zero(),
                });
                x.qr().compute_Q()
            };
            let v = if t.is_none() && (p, q) == (1, 2) {
                // The reflector that LAPACK takes, which turns what is orthogonal to the basis into the last unit vector.
                let mut w = [1.0, -rhs[0].re(), -rhs[1].re()];
                w[2] += w.iter().map(|x| x * x).sum::<f64>().sqrt().copysign(w[2]);
                let norm = w.iter().map(|x| x * x).sum::<f64>();
                Mat::from_fn(m, m, |i, j| {
                    W::parts(f64::from(u8::from(i == j)) - 2.0 * w[i] / norm * w[j], 0.0)
                })
            } else {
                basis(0)
            };
            let u = if t.is_some() { basis(l_at) } else { v.clone() };
            (u, v)
        };
        // What should become 0 must be negligible.
        for a in [Some(&s), t.as_ref()].into_iter().flatten() {
            let new = mul(
                adjoint(u.as_ref()).as_ref(),
                mul(a.as_ref(), v.as_ref()).as_ref(),
            );
            let left = max_abs(new.as_ref().submatrix(q, 0, p, q));
            let small = (20.0 * W::EPS * max_abs(a.as_ref())).max(f64::MIN_POSITIVE);
            if left > small || left.is_nan() {
                return Err(Error::LinAlg(
                    "Reordering failed: the eigenvalues are too close to be separated.".into(),
                ));
            }
        }
        self.transform(k, u.as_ref(), v.as_ref());
        for a in [Some(&mut self.s), self.t.as_mut()].into_iter().flatten() {
            for i in q..m {
                for j in 0..q {
                    a[(k + i, k + j)] = W::zero();
                }
            }
        }
        self.standardize(k, q);
        self.standardize(k + q, p);
        Ok(())
    }

    /// Moves the blocks of the selected eigenvalues to the top, in their order, and gives their
    /// number. A pair goes if either of it is selected.
    pub fn reorder(&mut self, mut select: Vec<bool>) -> Result<usize> {
        let n = self.s.nrows();
        if select.len() != n {
            return Err(Error::Value(format!(
                "one selection for each of the {n} eigenvalues is needed"
            )));
        }
        let mut k = 0;
        while k < n {
            let size = block(self.s.as_ref(), k);
            let any = select[k..k + size].contains(&true);
            select[k..k + size].fill(any);
            k += size;
        }
        self.near_one(|p| {
            let mut done = 0;
            while let Some(at) = (done..n).find(|&k| select[k]) {
                if at == done {
                    done += 1;
                    continue;
                }
                let size = block(p.s.as_ref(), at);
                let before = 1 + usize::from(at >= 2 && p.s[(at - 1, at - 2)] != W::zero());
                p.swap(at - before, before, size)?;
                select[at - before..at + size].rotate_left(before);
            }
            Ok(done)
        })
    }

    /// Calls `f` with elements near one, as [`swap`](Self::swap) needs them, which multiplies them with each other.
    pub fn near_one<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        // Before either changes: `rescale` keeps nothing of a matrix that it refuses.
        for a in [Some(&self.s), self.t.as_ref()].into_iter().flatten() {
            if !a.is_all_finite() {
                return Err(not_finite());
            }
        }
        let es = rescale(&mut self.s)?;
        let et = self.t.as_mut().map(rescale).transpose()?;
        let out = f(self);
        unscale(&mut self.s, es);
        if let (Some(t), Some(et)) = (&mut self.t, et) {
            unscale(t, et);
        }
        out
    }

    /// The eigenvalues `alpha / beta` of the diagonal blocks, in their order.
    pub fn eigenvalues(&self) -> (Vec<c64>, Vec<c64>) {
        let n = self.s.nrows();
        let (mut alpha, mut beta) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut k = 0;
        while k < n {
            let size = block(self.s.as_ref(), k);
            if size == 1 {
                alpha.push(self.s[(k, k)].c());
                beta.push(self.diagonal(k).c());
            } else {
                let (b1, b2) = (self.diagonal(k).re(), self.diagonal(k + 1).re());
                // Relative to the larger, so that the quotients by them do not overflow.
                let unit = b1.abs().max(b2.abs());
                let [p, .., disc, scale] = self.quadratic(k, unit);
                let im = scale * (-disc).max(0.0).sqrt();
                let (d1, d2) = (b1 / unit, b2 / unit);
                alpha.extend([c64::new(p * d1, im * d1), c64::new(p * d2, -im * d2)]);
                beta.extend([c64::new(b1, 0.0), c64::new(b2, 0.0)]);
            }
            k += size;
        }
        (alpha, beta)
    }

    /// Zeroes what lies below the (quasi-)diagonal, after checking that the iterations have
    /// converged, which faer does not say.
    fn clean(&mut self) -> Result<()> {
        let n = self.s.nrows();
        let failed = no_schur_form;
        let small = W::EPS.sqrt() * max_abs(self.s.as_ref());
        for j in 0..n {
            for i in j + 1 + usize::from(W::REAL)..n {
                let size = self.s[(i, j)].modulus();
                if size > small || size.is_nan() {
                    return Err(failed());
                }
                self.s[(i, j)] = W::zero();
            }
            if let Some(t) = &mut self.t {
                for i in j + 1..n {
                    t[(i, j)] = W::zero();
                }
            }
        }
        let below = |k: usize| self.s[(k, k - 1)] != W::zero();
        if (2..n).any(|k| below(k) && below(k - 1)) {
            return Err(failed());
        }
        Ok(())
    }
}

/// For a pencil of order 2 whose right eigenvector is the column `x`: the unitary matrix whose
/// first column has the direction of `s x` and `t x`.
fn left_vector<W: Num>(s: MatRef<'_, W>, t: MatRef<'_, W>, x: MatRef<'_, W>) -> Mat<W> {
    let (sx, tx) = (mul(s, x), mul(t, x));
    let relative = |y: &Mat<W>, a: MatRef<'_, W>| match max_abs(a) {
        0.0 => 0.0,
        big => max_abs(y.as_ref()) / big,
    };
    let y = match relative(&sx, s) >= relative(&tx, t) {
        true => sx,
        false => tx,
    };
    unitary(y[(0, 0)], y[(1, 0)])
}

fn no_schur_form() -> Error {
    Error::LinAlg("Schur form not found. Possibly ill-conditioned.".into())
}

fn not_finite() -> Error {
    Error::LinAlg("array must not contain infs or NaNs".into())
}

pub(in crate::linalg) fn eye<W: Num>(n: usize) -> Mat<W> {
    Mat::from_fn(n, n, |i, j| if i == j { W::one() } else { W::zero() })
}

/// The Householder reduction: `a = q @ h @ q^H` with an upper Hessenberg `h`.
fn reduce<W: Num>(mut a: Mat<W>, with_q: bool, par: Par) -> (Mat<W>, Option<Mat<W>>) {
    let n = a.nrows();
    let mut q = with_q.then(|| eye::<W>(n));
    if n > 2 {
        let size = faer::linalg::qr::no_pivoting::factor::recommended_block_size::<W>(n - 1, n - 1);
        let mut factors = Mat::<W>::zeros(size, n - 1);
        let mut mem = MemBuffer::new(hessenberg::hessenberg_in_place_scratch::<W>(
            n,
            size,
            par,
            Default::default(),
        ));
        hessenberg::hessenberg_in_place(
            a.as_mut(),
            factors.as_mut(),
            par,
            MemStack::new(&mut mem),
            Default::default(),
        );
        if let Some(q) = &mut q {
            let mut mem = MemBuffer::new(
                householder::apply_block_householder_sequence_on_the_right_in_place_scratch::<W>(
                    n - 1,
                    size,
                    n - 1,
                ),
            );
            householder::apply_block_householder_sequence_on_the_right_in_place_with_conj(
                a.as_ref().submatrix(1, 0, n - 1, n - 1),
                factors.as_ref(),
                Conj::No,
                q.as_mut().submatrix_mut(1, 1, n - 1, n - 1),
                par,
                MemStack::new(&mut mem),
            );
        }
        for j in 0..n {
            for i in j + 2..n {
                a[(i, j)] = W::zero();
            }
        }
    }
    (a, q)
}

/// [`scaled`] in place, and the exponent that [`unscale`] takes.
fn rescale<W: Num>(m: &mut Mat<W>) -> Result<i32> {
    let (scaled, e) = scaled(std::mem::replace(m, Mat::new())).ok_or_else(not_finite)?;
    *m = scaled;
    Ok(e)
}

fn unscale<W: Num>(m: &mut Mat<W>, e: i32) {
    if e == 0 {
        return;
    }
    for j in 0..m.ncols() {
        for x in m.col_as_slice_mut(j) {
            *x = W::parts(pow2(x.re(), -e), pow2(x.im(), -e));
        }
    }
}

/// The Schur form `s = z^H a z` of a square matrix.
pub(in crate::linalg) fn schur_of<W: Num>(a: Mat<W>) -> Result<Pencil<W>> {
    let n = a.nrows();
    let (a, e) = scaled(a).ok_or_else(not_finite)?;
    let (mut h, q) = par::with(n, |par| reduce(a, true, par));
    let mut z = q.expect("asked for");
    if !W::qr_iterate(&mut h, &mut z) {
        return Err(no_schur_form());
    }
    let mut p = Pencil {
        s: h,
        t: None,
        q: None,
        z,
    };
    p.standardize_all();
    unscale(&mut p.s, e);
    Ok(p)
}

/// `scipy.linalg.hessenberg`: `(h, q)` with `a = q @ h @ q.conj().T` and `h` upper Hessenberg.
/// `q` is `None` unless `calc_q`.
///
/// ```
/// use sciers::{Array, linalg};
///
/// let a = Array::from_vec(vec![4.0_f64, 1.0, 2.0, 3.0, 4.0, 1.0, 4.0, 2.0, 4.0], &[3, 3])?;
/// let (h, _) = linalg::hessenberg(&a, false)?;
/// assert!((h.to_vec::<f64>().unwrap()[3] + 5.0).abs() < 1e-14);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn hessenberg(a: &Array, calc_q: bool) -> Result<(Array, Option<Array>)> {
    let dtype = work_dtype(&[a])?;
    with_wide!(dtype, W => {
        let a = square_matrix::<W>(a)?;
        let (h, q) = par::with(a.nrows(), |par| reduce(a, calc_q, par));
        Ok((
            array(h.as_ref(), dtype)?,
            q.map(|q| array(q.as_ref(), dtype)).transpose()?,
        ))
    })
}

/// The result of [`schur`].
#[derive(Clone, Debug)]
pub struct Schur {
    /// Upper triangular; for a real matrix, with 2 by 2 blocks on the diagonal for the pairs of
    /// complex eigenvalues, whose diagonal elements are equal.
    pub t: Array,
    /// Unitary, `a = z @ t @ z.conj().T`.
    pub z: Array,
    /// The number of eigenvalues that were selected, which lead.
    pub sdim: usize,
}

/// Chooses among eigenvalues: `true` for each that is to lead.
pub type Select<'a> = dyn FnMut(&[Complex<f64>]) -> Result<Vec<bool>> + 'a;

/// `scipy.linalg.schur`: the Schur decomposition of a square matrix, real for a real one and
/// complex for a complex one.
///
/// With `select`, the eigenvalues for which it says `true` are moved to the top, and it is an
/// error if rounding makes one of them fail it there.
///
/// ```
/// use sciers::{Array, linalg};
///
/// let a = Array::from_vec(vec![0.0_f64, 2.0, 2.0, 3.0], &[2, 2])?;
/// let s = linalg::schur(&a, None)?;
/// let t = s.t.to_vec::<f64>().unwrap();
/// assert!(t[2] == 0.0 && (t[0] * t[3] + 4.0).abs() < 1e-14);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn schur(a: &Array, select: Option<&mut Select<'_>>) -> Result<Schur> {
    let dtype = work_dtype(&[a])?;
    with_wide!(dtype, W => {
        let mut p = schur_of(square_matrix::<W>(a)?)?;
        let mut sdim = 0;
        if let Some(select) = select {
            let values = |p: &Pencil<W>| -> Vec<Complex<f64>> {
                let alpha = p.eigenvalues().0.into_iter();
                alpha.map(|x| Complex { re: x.re, im: x.im }).collect()
            };
            sdim = p.reorder(select(&values(&p))?)?;
            let after = select(&values(&p))?;
            let mut k = 0;
            while k < sdim {
                let size = block(p.s.as_ref(), k);
                if !after[k..k + size].contains(&true) {
                    return Err(Error::LinAlg(
                        "Leading eigenvalues do not satisfy sort condition.".into(),
                    ));
                }
                k += size;
            }
        }
        Ok(Schur {
            t: array(p.s.as_ref(), dtype)?,
            z: array(p.z.as_ref(), dtype)?,
            sdim,
        })
    })
}

/// Turns the 2 by 2 blocks of a real Schur form into pairs of complex elements on the diagonal of
/// a triangular matrix.
fn triangularize(t: &mut Mat<c64>, z: &mut Mat<c64>) {
    let n = t.nrows();
    for m in (1..n).rev() {
        let below = t[(m, m - 1)];
        let tolerance = 2.0 * <f64 as Field>::EPS * (t[(m - 1, m - 1)].norm() + t[(m, m)].norm());
        if below.norm() > tolerance {
            // An eigenvalue of the block, less its last element: (mu, below) is its eigenvector.
            let half = (t[(m - 1, m - 1)] - t[(m, m)]) * 0.5;
            let b = t[(m - 1, m)];
            let scale = half.norm().max(b.norm()).max(below.norm());
            let root = ((half / scale).powi(2) + (b / scale) * (below / scale)).sqrt() * scale;
            let mu = half + root;
            let r = mu.norm().hypot(below.norm());
            let (cs, sn) = (mu / r, below / r);
            for j in m - 1..n {
                let (x, y) = (t[(m - 1, j)], t[(m, j)]);
                t[(m - 1, j)] = cs.conj() * x + sn.conj() * y;
                t[(m, j)] = cs * y - sn * x;
            }
            for (a, rows) in [(&mut *t, m + 1), (&mut *z, n)] {
                for i in 0..rows {
                    let (x, y) = (a[(i, m - 1)], a[(i, m)]);
                    a[(i, m - 1)] = x * cs + y * sn;
                    a[(i, m)] = y * cs.conj() - x * sn.conj();
                }
            }
        }
        t[(m, m - 1)] = c64::new(0.0, 0.0);
    }
}

/// `scipy.linalg.rsf2csf`: the complex Schur form `(t, z)` of the real Schur form `(t, z)`.
pub fn rsf2csf(t: &Array, z: &Array) -> Result<(Array, Array)> {
    let dtype = complex_of(work_dtype(&[t, z])?);
    let mut t = square_matrix::<c64>(t)?;
    let mut z = square_matrix::<c64>(z)?;
    if t.nrows() != z.nrows() {
        return Err(Error::Value("the shapes of z and t differ".into()));
    }
    triangularize(&mut t, &mut z);
    Ok((array(t.as_ref(), dtype)?, array(z.as_ref(), dtype)?))
}

/// `scipy.linalg.cdf2rdf`: eigenvalues `w` and eigenvectors `v` of a real matrix `x`, or of a stack
/// of them, as real `(wr, vr)` with `x @ vr = vr @ wr`. A conjugate pair becomes a 2 by 2 block on
/// the diagonal of `wr`. The complex eigenvalues have to be in pairs, though not next to each other.
pub fn cdf2rdf(w: &Array, v: &Array) -> Result<(Array, Array)> {
    let [batch @ .., n] = w.shape() else {
        return Err(Error::Value("expected w to be at least 1D".into()));
    };
    let n = *n;
    let shape = [batch, &[n, n]].concat();
    if v.shape() != shape {
        return Err(Error::Value(
            "expected a square matrix of eigenvectors for each row of eigenvalues".into(),
        ));
    }
    let (wc, vc) = (load::<c64>(w, w.shape())?, load::<c64>(v, &shape)?);
    let mut wr = vec![0.0; vc.len()];
    let mut vr: Vec<f64> = vc.iter().map(|z| z.re).collect();
    // One matrix at a time; those of order 0 have no elements to go through.
    let (order, square) = (n.max(1), (n * n).max(1));
    for (((w, v), wr), vr) in wc
        .chunks_exact(order)
        .zip(vc.chunks_exact(square))
        .zip(wr.chunks_exact_mut(square))
        .zip(vr.chunks_exact_mut(square))
    {
        for (i, w) in w.iter().enumerate() {
            wr[i * n + i] = w.re;
        }
        let complex: Vec<usize> = (0..n).filter(|&i| w[i].im != 0.0).collect();
        if complex.len() % 2 != 0 {
            return Err(Error::Value(
                "expected complex-conjugate pairs of eigenvalues".into(),
            ));
        }
        for &[j, k] in complex.as_chunks().0 {
            wr[j * n + k] = w[j].im;
            wr[k * n + j] = w[k].im;
            for (v, vr) in v.chunks_exact(n).zip(vr.chunks_exact_mut(n)) {
                vr[j] = 0.5 * (v[k].im - v[j].im);
                vr[k] = 0.5 * (v[j].re + v[k].re);
            }
        }
    }
    let dtype = match work_dtype(&[w])? {
        DType::F32 | DType::C64 => DType::F32,
        _ => DType::F64,
    };
    Ok((store(wr, &shape)?.astype(dtype)?, store(vr, &shape)?))
}

fn widened<W: Num>(m: &Mat<W>) -> Mat<c64> {
    Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)].c())
}

/// The complex Schur form of a real or complex matrix.
fn complex_schur<W: Num>(a: Mat<W>) -> Result<(Mat<c64>, Mat<c64>)> {
    let p = schur_of(a)?;
    let (mut t, mut z) = (widened(&p.s), widened(&p.z));
    if W::REAL {
        triangularize(&mut t, &mut z);
    }
    Ok((t, z))
}
