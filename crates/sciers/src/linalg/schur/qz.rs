//! The QZ decomposition of a pair of matrices, and the generalized eigenproblem.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::gevd::gen_hessenberg;
use faer::{Auto, Mat, c64};
use numers::{Array, DType, Error, Result};

use super::super::decomp::{Vectors, normalized, pow2, scaled, svd_one};
use super::{
    Num, Pencil, adjoint, array, block, complex_of, eye, left_vector, max_abs, mul, not_finite,
    square_matrix, unitary, unscale, vector, vector_of, widened, with_wide,
};
use crate::field::{owned, work_dtype};
use crate::par;

fn pair<W: Num>(a: &Array, b: &Array) -> Result<(Mat<W>, Mat<W>)> {
    let (a, b) = (square_matrix::<W>(a)?, square_matrix::<W>(b)?);
    match a.nrows() == b.nrows() {
        true => Ok((a, b)),
        false => Err(Error::Value(
            "Array dimensions must be square and agree".into(),
        )),
    }
}

/// The complex iteration of faer 0.24 turns rows of `q` where it has to turn columns when `b` is singular. `s`, `t`
/// and `z` are right all the same, so if `q` does not fit them it is made again from `q [s t] = [a z, b z]`.
fn repair_q<W: Num>(p: &mut Pencil<W>, a: &Mat<W>, b: &Mat<W>) -> Result<()> {
    let n = a.nrows();
    let t = p.t.as_ref().expect("a pair");
    let q = p.q.as_ref().expect("a pair");
    let right = [mul(a.as_ref(), p.z.as_ref()), mul(b.as_ref(), p.z.as_ref())];
    let left = [mul(q.as_ref(), p.s.as_ref()), mul(q.as_ref(), t.as_ref())];
    let fits = right
        .iter()
        .zip(&left)
        .zip([a, b])
        .all(|((right, left), m)| {
            let off = Mat::from_fn(n, n, |i, j| right[(i, j)] - left[(i, j)]);
            max_abs(off.as_ref()) <= 100.0 * n as f64 * f64::EPSILON * max_abs(m.as_ref())
        });
    if fits {
        return Ok(());
    }
    // With `[s t] = u w v^H`, the product of `[a z, b z]`, `v` and `u^H` is `q` times a positive matrix.
    let both = |x: &Mat<W>, y: &Mat<W>| {
        Mat::from_fn(
            n,
            2 * n,
            |i, j| if j < n { x[(i, j)] } else { y[(i, j - n)] },
        )
    };
    let (u, _, v) = par::with(n, |par| svd_one(both(&p.s, t).as_ref(), Vectors::Thin, par))?;
    let rotated = mul(both(&right[0], &right[1]).as_ref(), v.as_ref());
    let product = mul(rotated.as_ref(), adjoint(u.as_ref()).as_ref());
    let (u, _, v) = par::with(n, |par| svd_one(product.as_ref(), Vectors::Thin, par))?;
    p.q = Some(mul(u.as_ref(), adjoint(v.as_ref()).as_ref()));
    Ok(())
}

/// The generalized Schur form `(s, t) = q^H (a, b) z`.
pub(in crate::linalg) fn qz_of<W: Num>(a: Mat<W>, b: Mat<W>) -> Result<Pencil<W>> {
    let n = a.nrows();
    let (a, ea) = scaled(a).ok_or_else(not_finite)?;
    let (b, eb) = scaled(b).ok_or_else(not_finite)?;
    let mut p = par::with(n, |par| {
        // b = q r, then both to Hessenberg-triangular form.
        // A triangular b stays as it is, which keeps the diagonals of a singular pencil.
        let mut q = match (0..n).all(|j| (j + 1..n).all(|i| b[(i, j)] == W::zero())) {
            true => eye(n),
            false => b.qr().compute_Q(),
        };
        let mut h = mul(adjoint(q.as_ref()).as_ref(), a.as_ref());
        let mut t = mul(adjoint(q.as_ref()).as_ref(), b.as_ref());
        for j in 0..n {
            for i in j + 1..n {
                t[(i, j)] = W::zero();
            }
        }
        let mut z = eye::<W>(n);
        if n > 1 {
            let params: gen_hessenberg::GeneralizedHessenbergParams = Auto::<W>::auto();
            let mut mem = MemBuffer::new(gen_hessenberg::generalized_hessenberg_scratch::<W>(
                n, params,
            ));
            gen_hessenberg::generalized_hessenberg(
                h.as_mut(),
                t.as_mut(),
                Some(q.as_mut()),
                Some(z.as_mut()),
                par,
                MemStack::new(&mut mem),
                params,
            );
            for j in 0..n {
                for i in j + 2..n {
                    h[(i, j)] = W::zero();
                }
                for i in j + 1..n {
                    t[(i, j)] = W::zero();
                }
            }
            W::qz_iterate(h.as_mut(), t.as_mut(), Some(q.as_mut()), z.as_mut(), par);
        }
        Pencil {
            s: h,
            t: Some(t),
            q: Some(q),
            z,
        }
    });
    p.clean()?;
    repair_q(&mut p, &a, &b)?;
    p.standardize_all();
    unscale(&mut p.s, ea);
    unscale(p.t.as_mut().expect("a pair"), eb);
    Ok(p)
}

/// The result of [`qz`]: `a = q @ aa @ z.conj().T` and `b = q @ bb @ z.conj().T`.
#[derive(Clone, Debug)]
pub struct Qz {
    /// Upper triangular, for a real pair with 2 by 2 blocks for pairs of complex eigenvalues.
    pub aa: Array,
    /// Upper triangular, with a diagonal that is real and not negative.
    pub bb: Array,
    /// Unitary.
    pub q: Array,
    /// Unitary.
    pub z: Array,
}

fn result<W: Num>(p: &Pencil<W>, dtype: DType) -> Result<Qz> {
    Ok(Qz {
        aa: array(p.s.as_ref(), dtype)?,
        bb: array(p.t.as_ref().expect("a pair").as_ref(), dtype)?,
        q: array(p.q.as_ref().expect("a pair").as_ref(), dtype)?,
        z: array(p.z.as_ref(), dtype)?,
    })
}

/// `scipy.linalg.qz`: the generalized Schur decomposition of a pair of square matrices.
pub fn qz(a: &Array, b: &Array) -> Result<Qz> {
    let dtype = work_dtype(&[a, b])?;
    with_wide!(dtype, W => {
        let (a, b) = pair::<W>(a, b)?;
        result(&qz_of(a, b)?, dtype)
    })
}

/// `scipy.linalg.ordqz`: [`qz`] with the eigenvalues `alpha / beta` for which `select` says
/// `true` moved to the top. Gives `(qz, alpha, beta)`; `alpha` is complex, `beta` of the dtype of
/// the pair.
///
/// `select` gets `alpha` and `beta`.
pub fn ordqz(
    a: &Array,
    b: &Array,
    select: impl FnOnce(&Array, &Array) -> Result<Vec<bool>>,
) -> Result<(Qz, Array, Array)> {
    let dtype = work_dtype(&[a, b])?;
    with_wide!(dtype, W => {
        let (a, b) = pair::<W>(a, b)?;
        let mut p = qz_of(a, b)?;
        let values = |p: &Pencil<W>| -> Result<(Array, Array)> {
            let (alpha, beta) = p.eigenvalues();
            Ok((vector(&alpha, complex_of(dtype))?, vector_of(&beta, dtype)?))
        };
        let (alpha, beta) = values(&p)?;
        p.reorder(select(&alpha, &beta)?)?;
        let (alpha, beta) = values(&p)?;
        Ok((result(&p, dtype)?, alpha, beta))
    })
}

/// The result of [`eig_generalized`].
#[derive(Clone, Debug)]
pub struct GeneralizedEig {
    /// The eigenvalues are `alpha / beta`, `(n,)`, complex.
    pub alpha: Array,
    /// `(n,)`, complex.
    pub beta: Array,
    /// The left eigenvectors in the columns, with norm 1:
    /// `vl.conj().T @ a * beta[:, None] = alpha[:, None] * vl.conj().T @ b`.
    pub vl: Option<Array>,
    /// The right eigenvectors in the columns, with norm 1: `a @ vr * beta = b @ vr * alpha`.
    pub vr: Option<Array>,
}

/// Turns the 2 by 2 blocks of the generalized Schur form of a real pair into pairs of complex
/// elements on the diagonals of triangular matrices.
fn triangular<W: Num>(p: &Pencil<W>, alpha: &[c64], beta: &[c64]) -> Pencil<c64> {
    let mut c = Pencil {
        s: widened(&p.s),
        t: p.t.as_ref().map(widened),
        q: p.q.as_ref().map(widened),
        z: widened(&p.z),
    };
    let zero = c64::new(0.0, 0.0);
    let mut k = 0;
    while k < p.s.nrows() {
        let size = block(p.s.as_ref(), k);
        if size == 2 {
            let s = owned(c.s.as_ref().submatrix(k, k, 2, 2));
            let t = owned(c.t.as_ref().expect("a pair").as_ref().submatrix(k, k, 2, 2));
            // The null vector of beta s - alpha t, from its larger row.
            let norm = alpha[k].norm().max(beta[k].norm());
            let (a, b) = (alpha[k] / norm, beta[k] / norm);
            let row = |i: usize| [b * s[(i, 0)] - a * t[(i, 0)], b * s[(i, 1)] - a * t[(i, 1)]];
            let (first, second) = (row(0), row(1));
            let r = match first[0].norm().hypot(first[1].norm())
                >= second[0].norm().hypot(second[1].norm())
            {
                true => first,
                false => second,
            };
            let v = unitary(-r[1], r[0]);
            let u = left_vector(s.as_ref(), t.as_ref(), v.as_ref().submatrix(0, 0, 2, 1));
            c.transform(k, u.as_ref(), v.as_ref());
            for m in [Some(&mut c.s), c.t.as_mut()].into_iter().flatten() {
                m[(k + 1, k)] = zero;
            }
        }
        k += size;
    }
    c
}

/// The eigenvectors of the triangular pencil `(s, t)`, whose largest elements are about 1, by
/// substitution: in the columns of an upper triangular matrix the `x` with
/// `(t[j, j] s - s[j, j] t) x = 0`, or in those of a lower triangular one the `y` with
/// `(t[j, j] s - s[j, j] t)^H y = 0`.
fn substitute(s: &Mat<c64>, t: &Mat<c64>, left: bool) -> Mat<c64> {
    let n = s.nrows();
    let (zero, one) = (c64::new(0.0, 0.0), c64::new(1.0, 0.0));
    let mut x = Mat::<c64>::zeros(n, n);
    let mut sum = vec![zero; n];
    for j in 0..n {
        x[(j, j)] = one;
        let (a, b) = (s[(j, j)], t[(j, j)]);
        let norm = a.norm().max(b.norm());
        if norm == 0.0 {
            continue;
        }
        let (a, b) = (a / norm, b / norm);
        let m = |i: usize, k: usize| b * s[(i, k)] - a * t[(i, k)];
        // Pivots that vanish, as those of repeated eigenvalues, are raised to rounding errors,
        // and vectors that grow large are scaled down.
        let divide = |r: c64, d: c64| match d.norm() < f64::EPSILON {
            true => -r / f64::EPSILON,
            false => -r / d,
        };
        let shrink = |column: &mut [c64], sum: &mut [c64], size: f64| {
            if size > 1e100 {
                column.iter_mut().chain(sum).for_each(|v| *v /= size);
            }
        };
        if left {
            for k in j + 1..n {
                let r = (j..k).fold(zero, |r, i| r + m(i, k).conj() * x[(i, j)]);
                let v = divide(r, m(k, k).conj());
                x[(k, j)] = v;
                shrink(x.col_as_slice_mut(j), &mut [], v.norm());
            }
        } else {
            for (i, v) in sum[..j].iter_mut().enumerate() {
                *v = m(i, j);
            }
            for k in (0..j).rev() {
                let v = divide(sum[k], m(k, k));
                x[(k, j)] = v;
                for (i, r) in sum[..k].iter_mut().enumerate() {
                    *r += m(i, k) * v;
                }
                shrink(x.col_as_slice_mut(j), &mut sum[..k], v.norm());
            }
        }
    }
    x
}

/// `scipy.linalg.eig(a, b)`: the `alpha / beta` and the `v` with `a @ v * beta = b @ v * alpha`,
/// and the left eigenvectors if asked for.
///
/// The eigenvectors come by substitution from the generalized Schur form; `faer`'s own solver
/// gives NaNs from order 40.
pub fn eig_generalized(a: &Array, b: &Array, left: bool, right: bool) -> Result<GeneralizedEig> {
    let dtype = work_dtype(&[a, b])?;
    let complex = complex_of(dtype);
    with_wide!(dtype, W => {
        let (a, b) = pair::<W>(a, b)?;
        let n = a.nrows();
        // Near one, so that quotients of the eigenvalues do not overflow on the way.
        let (a, ea) = scaled(a).ok_or_else(not_finite)?;
        let (b, eb) = scaled(b).ok_or_else(not_finite)?;
        let p = qz_of(a, b)?;
        let (mut alpha, mut beta) = p.eigenvalues();
        // The second of each pair of a real pencil.
        let mut pairs = Vec::new();
        let mut k = 0;
        while k < n {
            let size = block(p.s.as_ref(), k);
            if size == 2 {
                (alpha[k + 1], beta[k + 1]) = (alpha[k].conj(), beta[k]);
                pairs.push(k + 1);
            }
            k += size;
        }
        let (mut vl, mut vr) = (None, None);
        if left || right {
            let c = triangular(&p, &alpha, &beta);
            let unit = |m: &Mat<c64>| {
                let size = max_abs(m.as_ref()).max(f64::MIN_POSITIVE);
                Mat::from_fn(n, n, |i, j| m[(i, j)] / size)
            };
            let (s, t) = (unit(&c.s), unit(c.t.as_ref().expect("a pair")));
            let vectors = |basis: &Mat<c64>, left: bool| -> Result<Array> {
                let x = substitute(&s, &t, left);
                let mut v = normalized(&mul(basis.as_ref(), x.as_ref()));
                if <W as Num>::REAL {
                    for (j, w) in alpha.iter().enumerate() {
                        if w.im == 0.0 {
                            // The real and the imaginary part of a vector of a real eigenvalue
                            // are vectors of it; for a repeated one, both can be large.
                            let col = v.col_as_slice_mut(j);
                            let part = |f: fn(&c64) -> f64| col.iter().map(|x| f(x).powi(2)).sum::<f64>();
                            let imaginary = part(|x| x.im) > part(|x| x.re);
                            for x in col {
                                *x = c64::new(if imaginary { x.im } else { x.re }, 0.0);
                            }
                        }
                    }
                    for &j in &pairs {
                        for i in 0..n {
                            v[(i, j)] = v[(i, j - 1)].conj();
                        }
                    }
                    v = normalized(&v);
                }
                array(v.as_ref(), complex)
            };
            if left {
                vl = Some(vectors(c.q.as_ref().expect("a pair"), true)?);
            }
            if right {
                vr = Some(vectors(&c.z, false)?);
            }
        }
        let unscaled = |x: &[c64], e: i32| -> Vec<c64> {
            x.iter().map(|x| c64::new(pow2(x.re, -e), pow2(x.im, -e))).collect()
        };
        Ok(GeneralizedEig {
            alpha: vector(&unscaled(&alpha, ea), complex)?,
            beta: vector(&unscaled(&beta, eb), complex)?,
            vl,
            vr,
        })
    })
}
