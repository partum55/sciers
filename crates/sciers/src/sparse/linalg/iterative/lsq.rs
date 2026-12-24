//! LSQR (C. C. Paige and M. A. Saunders) and LSMR (D. C.-L. Fong and M. A. Saunders), as
//! SciPy's `_isolve/lsqr.py` and `lsmr.py`.

use numers::{Array, Complex, DType, Error, Result, promote_types};

use super::{
    LinearOperator, Monitor, apply, apply_adjoint, axpy, dtype_of, nrm2, real, scale, vector, xpay,
    zeros,
};
use crate::field::{Field, store, with_field};

/// The rotation `(c, s, r)` of real `a` and `b`, without overflow.
fn sym_ortho(a: f64, b: f64) -> (f64, f64, f64) {
    let sign = |x: f64| if x == 0.0 { 0.0 } else { x.signum() };
    if b == 0.0 {
        (sign(a), 0.0, a.abs())
    } else if a == 0.0 {
        (0.0, sign(b), b.abs())
    } else if b.abs() > a.abs() {
        let tau = a / b;
        let s = sign(b) / (1.0 + tau * tau).sqrt();
        (s * tau, s, b / s)
    } else {
        let tau = b / a;
        let c = sign(a) / (1.0 + tau * tau).sqrt();
        (c, c * tau, a / c)
    }
}

/// How [`lsqr`] and [`lsmr`] work.
pub struct LsqOptions<'a> {
    /// The damping coefficient.
    pub damp: f64,
    /// Stopping tolerances, relative to `A` and to `b`.
    pub atol: f64,
    /// See `atol`.
    pub btol: f64,
    /// Stop if the estimate of the condition number is larger.
    pub conlim: f64,
    /// The most iterations: `2 n` for `lsqr` and `min(m, n)` for `lsmr` by default.
    pub maxiter: Option<usize>,
    /// The first guess.
    pub x0: Option<Array>,
    /// Estimate the diagonal of `(A^H A + damp^2 I)^-1` (`lsqr` only).
    pub calc_var: bool,
    /// Called at the start and after each iteration with `[rnorm, r2norm or arnorm, test1,
    /// test2, anorm, acond, test3, rtol, istop]`.
    pub monitor: Option<Monitor<'a>>,
}

impl Default for LsqOptions<'_> {
    fn default() -> Self {
        LsqOptions {
            damp: 0.0,
            atol: 1e-6,
            btol: 1e-6,
            conlim: 1e8,
            maxiter: None,
            x0: None,
            calc_var: false,
            monitor: None,
        }
    }
}

/// The result of [`lsqr`] and [`lsmr`], by SciPy's names.
#[derive(Clone, Debug)]
pub struct LeastSquares {
    /// The solution.
    pub x: Array,
    /// Why it stopped.
    pub istop: i32,
    /// Iterations done.
    pub itn: usize,
    /// The norm of `b - A x`.
    pub r1norm: f64,
    /// The norm with the damping; of `lsqr` only.
    pub r2norm: f64,
    /// The estimate of the norm of `A`.
    pub anorm: f64,
    /// The estimate of the condition number of `A`.
    pub acond: f64,
    /// The norm of `A^H r - damp^2 x`.
    pub arnorm: f64,
    /// The norm of `x`.
    pub xnorm: f64,
    /// The variances, if `calc_var`.
    pub var: Array,
}

fn call<T: Field>(
    monitor: &mut Option<Monitor<'_>>,
    itn: usize,
    x: &[T],
    numbers: [f64; 9],
) -> Result<()> {
    let Some(f) = monitor else { return Ok(()) };
    let (re, im) = x.first().map_or((0.0, 0.0), |v| (v.re(), v.im()));
    f(itn, Complex { re, im }, &numbers)
}

/// `b`, the first guess and the first vector `u = b - A x` with its norm.
#[allow(clippy::type_complexity)]
fn first<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    x0: Option<&Array>,
) -> Result<(Vec<T>, f64, Vec<T>, f64)> {
    let (m, n) = a.shape();
    let mut u: Vec<T> = vector(b, m)?;
    let bnorm = nrm2(&u);
    let (x, beta) = match x0 {
        None => (zeros(n), bnorm),
        Some(x0) => {
            let x: Vec<T> = vector(x0, n)?;
            axpy(&mut u, -T::one(), &apply(a, &x)?);
            (x, nrm2(&u))
        }
    };
    Ok((u, bnorm, x, beta))
}

fn lsqr_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    mut o: LsqOptions<'_>,
) -> Result<LeastSquares> {
    let n = a.shape().1;
    let (mut u, bnorm, mut x, mut beta) = first::<T>(a, b, o.x0.as_ref())?;
    let iter_lim = o.maxiter.unwrap_or(2 * n);
    let eps = f64::EPSILON;
    let mut var = zeros::<T>(n);
    let (mut itn, mut istop) = (0, 0);
    let ctol = if o.conlim > 0.0 { 1.0 / o.conlim } else { 0.0 };
    let (mut anorm, mut acond, mut ddnorm, mut res2, mut xnorm, mut xxnorm) =
        (0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0);
    let dampsq = o.damp * o.damp;
    let (mut z, mut cs2, mut sn2) = (0.0, -1.0, 0.0);

    // The first vectors of the bidiagonalization: beta u = b - A x, alfa v = A^H u.
    let (mut v, mut alfa);
    if beta > 0.0 {
        scale(&mut u, real(1.0 / beta));
        v = apply_adjoint(a, &u)?;
        alfa = nrm2(&v);
    } else {
        v = x.clone();
        alfa = 0.0;
    }
    if alfa > 0.0 {
        scale(&mut v, real(1.0 / alfa));
    }
    let mut w = v.clone();
    let (mut rhobar, mut phibar) = (alfa, beta);
    let (mut r1norm, mut r2norm) = (beta, beta);
    let mut arnorm = alfa * beta;

    let finish = |x, istop, itn, norms: [f64; 6], var| {
        let [r1norm, r2norm, anorm, acond, arnorm, xnorm] = norms;
        Ok(LeastSquares {
            x: store::<T>(x, &[n])?,
            istop,
            itn,
            r1norm,
            r2norm,
            anorm,
            acond,
            arnorm,
            xnorm,
            var: store::<T>(var, &[n])?,
        })
    };
    if arnorm == 0.0 {
        let norms = [r1norm, r2norm, anorm, acond, arnorm, xnorm];
        return finish(x, istop, itn, norms, var);
    }
    let numbers = [r1norm, r2norm, 1.0, alfa / beta, 0.0, 0.0, 0.0, 0.0, 0.0];
    call(&mut o.monitor, itn, &x, numbers)?;

    while itn < iter_lim {
        itn += 1;
        // beta u = A v - alfa u, alfa v = A^H u - beta v.
        let mut next = apply(a, &v)?;
        axpy(&mut next, real(-alfa), &u);
        u = next;
        beta = nrm2(&u);
        if beta > 0.0 {
            scale(&mut u, real(1.0 / beta));
            anorm = (anorm * anorm + alfa * alfa + beta * beta + dampsq).sqrt();
            let mut next = apply_adjoint(a, &u)?;
            axpy(&mut next, real(-beta), &v);
            v = next;
            alfa = nrm2(&v);
            if alfa > 0.0 {
                scale(&mut v, real(1.0 / alfa));
            }
        }

        // Rotate the damping away, then the subdiagonal element.
        let (mut rhobar1, mut psi) = (rhobar, 0.0);
        if o.damp > 0.0 {
            rhobar1 = (rhobar * rhobar + dampsq).sqrt();
            psi = o.damp / rhobar1 * phibar;
            phibar *= rhobar / rhobar1;
        }
        let (cs, sn, rho) = sym_ortho(rhobar1, beta);
        let theta = sn * alfa;
        rhobar = -cs * alfa;
        let phi = cs * phibar;
        phibar *= sn;
        let tau = sn * phi;

        // Update x and w.
        let (t1, t2) = (phi / rho, -theta / rho);
        let dk = nrm2(&w) / rho.abs();
        ddnorm += dk * dk;
        if o.calc_var {
            for (s, &w) in var.iter_mut().zip(&w) {
                let d = w * real::<T>(1.0 / rho);
                *s += d * d;
            }
        }
        axpy(&mut x, real(t1), &w);
        xpay(&mut w, real(t2), &v);

        // A rotation from the right, to estimate the norm of x.
        let delta = sn2 * rho;
        let gambar = -cs2 * rho;
        let rhs = phi - delta * z;
        let zbar = rhs / gambar;
        xnorm = (xxnorm + zbar * zbar).sqrt();
        let gamma = (gambar * gambar + theta * theta).sqrt();
        cs2 = gambar / gamma;
        sn2 = theta / gamma;
        z = rhs / gamma;
        xxnorm += z * z;

        acond = anorm * ddnorm.sqrt();
        res2 += psi * psi;
        let rnorm = (phibar * phibar + res2).sqrt();
        arnorm = alfa * tau.abs();
        r1norm = rnorm;
        if o.damp > 0.0 {
            let r1sq = rnorm * rnorm - dampsq * xxnorm;
            r1norm = r1sq.abs().sqrt();
            if r1sq < 0.0 {
                r1norm = -r1norm;
            }
        }
        r2norm = rnorm;

        let test1 = rnorm / bnorm;
        let test2 = arnorm / (anorm * rnorm + eps);
        let test3 = 1.0 / (acond + eps);
        let t1 = test1 / (1.0 + anorm * xnorm / bnorm);
        let rtol = o.btol + o.atol * anorm * xnorm / bnorm;
        // Against tolerances that are too small for the machine.
        if itn >= iter_lim {
            istop = 7;
        }
        if 1.0 + test3 <= 1.0 {
            istop = 6;
        }
        if 1.0 + test2 <= 1.0 {
            istop = 5;
        }
        if 1.0 + t1 <= 1.0 {
            istop = 4;
        }
        // Those of the caller.
        if test3 <= ctol {
            istop = 3;
        }
        if test2 <= o.atol {
            istop = 2;
        }
        if test1 <= rtol {
            istop = 1;
        }
        let numbers = [
            r1norm,
            r2norm,
            test1,
            test2,
            anorm,
            acond,
            test3,
            rtol,
            f64::from(istop),
        ];
        call(&mut o.monitor, itn, &x, numbers)?;
        if istop != 0 {
            break;
        }
    }
    let norms = [r1norm, r2norm, anorm, acond, arnorm, xnorm];
    finish(x, istop, itn, norms, var)
}

fn lsmr_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    mut o: LsqOptions<'_>,
) -> Result<LeastSquares> {
    let (m, n) = a.shape();
    let (mut u, normb, mut x, mut beta) = first::<T>(a, b, o.x0.as_ref())?;
    let maxiter = o.maxiter.unwrap_or(m.min(n));
    let (mut v, mut alpha);
    if beta > 0.0 {
        scale(&mut u, real(1.0 / beta));
        v = apply_adjoint(a, &u)?;
        alpha = nrm2(&v);
    } else {
        v = zeros(n);
        alpha = 0.0;
    }
    if alpha > 0.0 {
        scale(&mut v, real(1.0 / alpha));
    }

    let mut itn = 0;
    let mut zetabar = alpha * beta;
    let mut alphabar = alpha;
    let (mut rho, mut rhobar, mut cbar, mut sbar) = (1.0, 1.0, 1.0, 0.0);
    let mut h = v.clone();
    let mut hbar = zeros::<T>(n);
    // For the estimate of the norm of r.
    let mut betadd = beta;
    let mut betad = 0.0;
    let mut rhodold = 1.0;
    let (mut tautildeold, mut thetatilde, mut zeta, mut d) = (0.0, 0.0, 0.0, 0.0);
    // For those of the norm and the condition number of A.
    let mut norm_a2 = alpha * alpha;
    let (mut maxrbar, mut minrbar) = (0.0_f64, 1e100_f64);
    let mut norm_a = norm_a2.sqrt();
    let (mut cond_a, mut normx) = (1.0, 0.0);
    let mut istop = 0;
    let ctol = if o.conlim > 0.0 { 1.0 / o.conlim } else { 0.0 };
    let mut normr = beta;
    let mut normar = alpha * beta;

    let finish = |x, istop, itn, norms: [f64; 5]| {
        let [normr, normar, norm_a, cond_a, normx] = norms;
        Ok(LeastSquares {
            x: store::<T>(x, &[n])?,
            istop,
            itn,
            r1norm: normr,
            r2norm: normr,
            anorm: norm_a,
            acond: cond_a,
            arnorm: normar,
            xnorm: normx,
            var: store::<T>(Vec::new(), &[0])?,
        })
    };
    if normar == 0.0 || normb == 0.0 {
        if normar != 0.0 {
            x.fill(T::zero());
        }
        return finish(x, istop, itn, [normr, normar, norm_a, cond_a, normx]);
    }
    let numbers = [normr, normar, 1.0, alpha / beta, 0.0, 0.0, 0.0, 0.0, 0.0];
    call(&mut o.monitor, itn, &x, numbers)?;

    while itn < maxiter {
        itn += 1;
        // beta u = A v - alpha u, alpha v = A^H u - beta v.
        scale(&mut u, real(-alpha));
        axpy(&mut u, T::one(), &apply(a, &v)?);
        beta = nrm2(&u);
        if beta > 0.0 {
            scale(&mut u, real(1.0 / beta));
            scale(&mut v, real(-beta));
            axpy(&mut v, T::one(), &apply_adjoint(a, &u)?);
            alpha = nrm2(&v);
            if alpha > 0.0 {
                scale(&mut v, real(1.0 / alpha));
            }
        }

        let (chat, shat, alphahat) = sym_ortho(alphabar, o.damp);
        // Turn B into R.
        let rhoold = rho;
        let (c, s, new) = sym_ortho(alphahat, beta);
        rho = new;
        let thetanew = s * alpha;
        alphabar = c * alpha;
        // Turn R^T into Rbar.
        let rhobarold = rhobar;
        let zetaold = zeta;
        let thetabar = sbar * rho;
        let rhotemp = cbar * rho;
        (cbar, sbar, rhobar) = sym_ortho(cbar * rho, thetanew);
        zeta = cbar * zetabar;
        zetabar *= -sbar;

        // Update h, hbar and x.
        xpay(
            &mut hbar,
            real(-(thetabar * rho / (rhoold * rhobarold))),
            &h,
        );
        axpy(&mut x, real(zeta / (rho * rhobar)), &hbar);
        xpay(&mut h, real(-(thetanew / rho)), &v);

        // The estimate of the norm of r.
        let betaacute = chat * betadd;
        let betacheck = -shat * betadd;
        let betahat = c * betaacute;
        betadd = -s * betaacute;
        let thetatildeold = thetatilde;
        let (ctildeold, stildeold, rhotildeold) = sym_ortho(rhodold, thetabar);
        thetatilde = stildeold * rhobar;
        rhodold = ctildeold * rhobar;
        betad = -stildeold * betad + ctildeold * betahat;
        tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold;
        let taud = (zeta - thetatilde * tautildeold) / rhodold;
        d += betacheck * betacheck;
        normr = (d + (betad - taud).powi(2) + betadd * betadd).sqrt();

        norm_a2 += beta * beta;
        norm_a = norm_a2.sqrt();
        norm_a2 += alpha * alpha;

        maxrbar = maxrbar.max(rhobarold);
        if itn > 1 {
            minrbar = minrbar.min(rhobarold);
        }
        cond_a = maxrbar.max(rhotemp) / minrbar.min(rhotemp);

        normar = zetabar.abs();
        normx = nrm2(&x);
        let test1 = normr / normb;
        let test2 = match norm_a * normr != 0.0 {
            true => normar / (norm_a * normr),
            false => f64::INFINITY,
        };
        let test3 = 1.0 / cond_a;
        let t1 = test1 / (1.0 + norm_a * normx / normb);
        let rtol = o.btol + o.atol * norm_a * normx / normb;
        if itn >= maxiter {
            istop = 7;
        }
        if 1.0 + test3 <= 1.0 {
            istop = 6;
        }
        if 1.0 + test2 <= 1.0 {
            istop = 5;
        }
        if 1.0 + t1 <= 1.0 {
            istop = 4;
        }
        if test3 <= ctol {
            istop = 3;
        }
        if test2 <= o.atol {
            istop = 2;
        }
        if test1 <= rtol {
            istop = 1;
        }
        let numbers = [
            normr,
            normar,
            test1,
            test2,
            norm_a,
            cond_a,
            test3,
            rtol,
            f64::from(istop),
        ];
        call(&mut o.monitor, itn, &x, numbers)?;
        if istop > 0 {
            break;
        }
    }
    finish(x, istop, itn, [normr, normar, norm_a, cond_a, normx])
}

/// Both work in double precision.
fn double(a: &dyn LinearOperator, b: &Array) -> Result<DType> {
    if a.shape().0 != b.len() {
        return Err(Error::Value(format!(
            "dimension mismatch: {} rows and {} values in b",
            a.shape().0,
            b.len()
        )));
    }
    promote_types(dtype_of(a, b)?, DType::F64)
}

/// The least squares solution of `A x = b`, damped, by LSQR. Needs the adjoint.
pub fn lsqr(a: &dyn LinearOperator, b: &Array, options: LsqOptions<'_>) -> Result<LeastSquares> {
    with_field!(double(a, b)?, T => lsqr_impl::<T>(a, b, options))
}

/// The least squares solution of `A x = b`, damped, by LSMR. Needs the adjoint.
pub fn lsmr(a: &dyn LinearOperator, b: &Array, options: LsqOptions<'_>) -> Result<LeastSquares> {
    with_field!(double(a, b)?, T => lsmr_impl::<T>(a, b, options))
}
