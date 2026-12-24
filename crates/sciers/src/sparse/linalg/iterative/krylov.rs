//! Conjugate gradients and their relatives, QMR, TFQMR and MINRES, as SciPy's
//! `_isolve/iterative.py`, `tfqmr.py` and `minres.py`.

use numers::{Array, Complex, Error, Result};

use super::{
    IterOptions, Iterated, LinearOperator, apply, apply_adjoint, axpy, dot, dtype_of, nrm2,
    precondition, real, report, residual, scale, system, xpay, zeros,
};
use crate::field::{Field, store, with_field};

/// NumPy's `eps` of the precision.
fn eps<T: Field>() -> f64 {
    2.0 * T::EPS
}

/// The state that the solvers share at the start.
struct Start<T> {
    b: Vec<T>,
    x: Vec<T>,
    r: Vec<T>,
    bnorm: f64,
    atol: f64,
    maxiter: usize,
}

fn start<T: Field>(a: &dyn LinearOperator, b: &Array, o: &IterOptions<'_>) -> Result<Start<T>> {
    if o.atol < 0.0 {
        return Err(Error::Value("`atol` must be a non-negative number".into()));
    }
    let (b, x) = system::<T>(a, b, o.x0.as_ref())?;
    let bnorm = nrm2(&b);
    let r = match x.iter().any(|&v| v != T::zero()) {
        true => residual(a, &x, &b)?,
        false => b.clone(),
    };
    Ok(Start {
        atol: o.atol.max(o.rtol * bnorm),
        maxiter: o.maxiter.unwrap_or(10 * b.len()),
        bnorm,
        b,
        x,
        r,
    })
}

fn done<T: Field>(x: Vec<T>, info: i64) -> Result<Iterated> {
    let n = x.len();
    Ok(Iterated {
        x: store(x, &[n])?,
        info,
        iterations: 0,
    })
}

fn cg_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    mut o: IterOptions<'_>,
) -> Result<Iterated> {
    let Start {
        b,
        mut x,
        mut r,
        bnorm,
        atol,
        maxiter,
    } = start::<T>(a, b, &o)?;
    if bnorm == 0.0 {
        return done(b, 0);
    }
    let (mut p, mut previous) = (zeros::<T>(b.len()), T::one());
    for iteration in 0..maxiter {
        if nrm2(&r) < atol {
            return done(x, 0);
        }
        let z = precondition(o.preconditioner, &r)?;
        let rho = dot(&r, &z);
        if iteration > 0 {
            xpay(&mut p, rho.over(previous), &z);
        } else {
            p = z;
        }
        let q = apply(a, &p)?;
        let alpha = rho.over(dot(&p, &q));
        axpy(&mut x, alpha, &p);
        axpy(&mut r, -alpha, &q);
        previous = rho;
        report(&mut o.callback, &x)?;
    }
    done(x, maxiter as i64)
}

fn bicg_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    mut o: IterOptions<'_>,
) -> Result<Iterated> {
    let Start {
        b,
        mut x,
        mut r,
        bnorm,
        atol,
        maxiter,
    } = start::<T>(a, b, &o)?;
    if bnorm == 0.0 {
        return done(b, 0);
    }
    let tol = eps::<T>() * eps::<T>();
    let mut rt = r.clone();
    let (mut p, mut pt, mut previous) = (Vec::new(), Vec::new(), T::one());
    for iteration in 0..maxiter {
        if nrm2(&r) < atol {
            return done(x, 0);
        }
        let z = precondition(o.preconditioner, &r)?;
        let zt = match o.preconditioner {
            Some(m) => apply_adjoint(m, &rt)?,
            None => rt.clone(),
        };
        let rho = dot(&rt, &z);
        if rho.modulus() < tol {
            return done(x, -10);
        }
        if iteration > 0 {
            let beta = rho.over(previous);
            xpay(&mut p, beta, &z);
            xpay(&mut pt, beta.conj(), &zt);
        } else {
            (p, pt) = (z, zt);
        }
        let q = apply(a, &p)?;
        let qt = apply_adjoint(a, &pt)?;
        let rv = dot(&pt, &q);
        if rv == T::zero() {
            return done(x, -11);
        }
        let alpha = rho.over(rv);
        axpy(&mut x, alpha, &p);
        axpy(&mut r, -alpha, &q);
        axpy(&mut rt, -alpha.conj(), &qt);
        previous = rho;
        report(&mut o.callback, &x)?;
    }
    done(x, maxiter as i64)
}

fn bicgstab_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    mut o: IterOptions<'_>,
) -> Result<Iterated> {
    let Start {
        b,
        mut x,
        mut r,
        bnorm,
        atol,
        maxiter,
    } = start::<T>(a, b, &o)?;
    if bnorm == 0.0 {
        return done(b, 0);
    }
    let tol = eps::<T>() * eps::<T>();
    let rt = r.clone();
    let (mut p, mut v) = (Vec::new(), Vec::new());
    let (mut previous, mut alpha, mut omega) = (T::one(), T::one(), T::one());
    for iteration in 0..maxiter {
        if nrm2(&r) < atol {
            return done(x, 0);
        }
        let rho = dot(&rt, &r);
        if rho.modulus() < tol {
            return done(x, -10);
        }
        if iteration > 0 {
            if omega.modulus() < tol {
                return done(x, -11);
            }
            let beta = rho.over(previous) * alpha.over(omega);
            axpy(&mut p, -omega, &v);
            xpay(&mut p, beta, &r);
        } else {
            p = r.clone();
        }
        let phat = precondition(o.preconditioner, &p)?;
        v = apply(a, &phat)?;
        let rv = dot(&rt, &v);
        if rv == T::zero() {
            return done(x, -11);
        }
        alpha = rho.over(rv);
        axpy(&mut r, -alpha, &v);
        if nrm2(&r) < atol {
            axpy(&mut x, alpha, &phat);
            return done(x, 0);
        }
        let shat = precondition(o.preconditioner, &r)?;
        let t = apply(a, &shat)?;
        omega = dot(&t, &r).over(dot(&t, &t));
        axpy(&mut x, alpha, &phat);
        axpy(&mut x, omega, &shat);
        axpy(&mut r, -omega, &t);
        previous = rho;
        report(&mut o.callback, &x)?;
    }
    done(x, maxiter as i64)
}

fn cgs_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    mut o: IterOptions<'_>,
) -> Result<Iterated> {
    let Start {
        b,
        mut x,
        mut r,
        bnorm,
        atol,
        maxiter,
    } = start::<T>(a, b, &o)?;
    if bnorm == 0.0 {
        return done(b, 0);
    }
    let tol = eps::<T>() * eps::<T>();
    let rt = r.clone();
    let (mut p, mut q) = (Vec::new(), Vec::new());
    let mut previous = T::one();
    for iteration in 0..maxiter {
        if nrm2(&r) < atol {
            return done(x, 0);
        }
        let rho = dot(&rt, &r);
        if rho.modulus() < tol {
            return done(x, -10);
        }
        let mut u = r.clone();
        if iteration > 0 {
            let beta = rho.over(previous);
            // u = r + beta q and p = u + beta (q + beta p).
            axpy(&mut u, beta, &q);
            xpay(&mut p, beta, &q);
            xpay(&mut p, beta, &u);
        } else {
            p.clone_from(&r);
        }
        let vhat = apply(a, &precondition(o.preconditioner, &p)?)?;
        let rv = dot(&rt, &vhat);
        if rv == T::zero() {
            return done(x, -11);
        }
        let alpha = rho.over(rv);
        q = u.clone();
        axpy(&mut q, -alpha, &vhat);
        axpy(&mut u, T::one(), &q);
        let uhat = precondition(o.preconditioner, &u)?;
        axpy(&mut x, alpha, &uhat);
        // The residual itself, so that rounding errors do not add up in an update of it.
        r = residual(a, &x, &b)?;
        previous = rho;
        report(&mut o.callback, &x)?;
    }
    done(x, maxiter as i64)
}

fn qmr_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    m2: Option<&dyn LinearOperator>,
    mut o: IterOptions<'_>,
) -> Result<Iterated> {
    let Start {
        b,
        mut x,
        mut r,
        bnorm,
        atol,
        maxiter,
    } = start::<T>(a, b, &o)?;
    if bnorm == 0.0 {
        return done(b, 0);
    }
    let m1 = o.preconditioner;
    let adjoint = |m: Option<&dyn LinearOperator>, v: &[T]| match m {
        Some(m) => apply_adjoint(m, v),
        None => Ok(v.to_vec()),
    };
    let tol = eps::<T>();
    let n = b.len();
    let mut vt = r.clone();
    let mut y = precondition(m1, &vt)?;
    let mut rho = nrm2(&y);
    let mut wt = r.clone();
    let mut z = adjoint(m2, &wt)?;
    let mut xi = nrm2(&z);
    let (mut gamma, mut eta, mut theta) = (1.0_f64, -T::one(), 0.0_f64);
    let (mut p, mut q) = (zeros::<T>(n), zeros::<T>(n));
    let (mut d, mut s) = (zeros::<T>(n), zeros::<T>(n));
    let mut epsilon = T::one();
    for iteration in 0..maxiter {
        if nrm2(&r) < atol {
            return done(x, 0);
        }
        if rho < tol {
            return done(x, -10);
        }
        if xi < tol {
            return done(x, -15);
        }
        let mut v = vt.clone();
        scale(&mut v, real(1.0 / rho));
        scale(&mut y, real(1.0 / rho));
        let mut w = wt.clone();
        scale(&mut w, real(1.0 / xi));
        scale(&mut z, real(1.0 / xi));
        let delta = dot(&z, &y);
        if delta.modulus() < tol {
            return done(x, -13);
        }
        let yt = precondition(m2, &y)?;
        let zt = adjoint(m1, &z)?;
        if iteration > 0 {
            xpay(&mut p, -(real::<T>(xi) * delta).over(epsilon), &yt);
            xpay(&mut q, -(real::<T>(rho) * delta.over(epsilon).conj()), &zt);
        } else {
            (p, q) = (yt, zt);
        }
        let pt = apply(a, &p)?;
        epsilon = dot(&q, &pt);
        if epsilon.modulus() < tol {
            return done(x, -14);
        }
        let beta = epsilon.over(delta);
        if beta.modulus() < tol {
            return done(x, -11);
        }
        vt = pt.clone();
        axpy(&mut vt, -beta, &v);
        y = precondition(m1, &vt)?;
        let previous = rho;
        rho = nrm2(&y);
        wt = apply_adjoint(a, &q)?;
        axpy(&mut wt, -beta.conj(), &w);
        z = adjoint(m2, &wt)?;
        xi = nrm2(&z);
        let (gamma_before, theta_before) = (gamma, theta);
        theta = rho / (gamma_before * beta.modulus());
        gamma = 1.0 / (1.0 + theta * theta).sqrt();
        if gamma < tol {
            return done(x, -12);
        }
        let ratio = (gamma / gamma_before).powi(2);
        eta = -(real::<T>(previous).over(beta) * real::<T>(ratio)) * eta;
        let keep = real::<T>((theta_before * gamma).powi(2));
        for (d, &p) in d.iter_mut().zip(&p) {
            *d = keep * *d + eta * p;
        }
        for (s, &p) in s.iter_mut().zip(&pt) {
            *s = keep * *s + eta * p;
        }
        axpy(&mut x, T::one(), &d);
        axpy(&mut r, -T::one(), &s);
        report(&mut o.callback, &x)?;
    }
    done(x, maxiter as i64)
}

fn tfqmr_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    mut o: IterOptions<'_>,
) -> Result<Iterated> {
    let Start {
        b, mut x, r, bnorm, ..
    } = start::<T>(a, b, &o)?;
    if bnorm == 0.0 {
        return done(b, 0);
    }
    let n = b.len();
    let maxiter = o.maxiter.unwrap_or((10 * n).min(10000));
    let m = o.preconditioner;
    let product = |v: &[T]| precondition(m, &apply(a, v)?);
    let (mut u, mut w) = (r.clone(), r.clone());
    let rstar = r.clone();
    let mut v = product(&r)?;
    let mut uhat = v.clone();
    let mut d = zeros::<T>(n);
    let (mut theta, mut eta) = (0.0_f64, T::zero());
    let mut rho = real::<T>(dot(&rstar, &r).re());
    let mut previous = rho;
    let mut tau = rho.re().sqrt();
    if tau == 0.0 {
        return done(x, 0);
    }
    let atol = o.atol.max(o.rtol * tau);
    let (mut alpha, mut unext) = (T::one(), Vec::new());
    for iteration in 0..maxiter {
        let even = iteration % 2 == 0;
        if even {
            let vr = dot(&rstar, &v);
            if vr == T::zero() {
                return done(x, -1);
            }
            alpha = rho.over(vr);
            unext = u.clone();
            axpy(&mut unext, -alpha, &v);
        }
        axpy(&mut w, -alpha, &uhat);
        xpay(&mut d, real::<T>(theta * theta).over(alpha) * eta, &u);
        theta = nrm2(&w) / tau;
        let c = (1.0 / (1.0 + theta * theta)).sqrt();
        tau *= theta * c;
        eta = real::<T>(c * c) * alpha;
        axpy(&mut x, eta, &precondition(m, &d)?);
        report(&mut o.callback, &x)?;
        if tau * ((iteration + 1) as f64).sqrt() < atol {
            return done(x, 0).map(|s| Iterated {
                iterations: iteration + 1,
                ..s
            });
        }
        if !even {
            rho = dot(&rstar, &w);
            let beta = rho.over(previous);
            xpay(&mut u, beta, &w);
            scale(&mut v, beta * beta);
            axpy(&mut v, beta, &uhat);
            uhat = product(&u)?;
            axpy(&mut v, T::one(), &uhat);
        } else {
            uhat = product(&unext)?;
            u = std::mem::take(&mut unext);
            previous = rho;
        }
    }
    done(x, maxiter as i64).map(|s| Iterated {
        iterations: maxiter,
        ..s
    })
}

macro_rules! solver {
    ($(#[$doc:meta])* $name:ident, $imp:ident) => {
        $(#[$doc])*
        pub fn $name(a: &dyn LinearOperator, b: &Array, options: IterOptions<'_>) -> Result<Iterated> {
            with_field!(dtype_of(a, b)?, T => $imp::<T>(a, b, options))
        }
    };
}

solver!(
    /// Conjugate gradients, for a Hermitian positive definite matrix.
    cg,
    cg_impl
);
solver!(
    /// Conjugate gradients squared.
    cgs,
    cgs_impl
);
solver!(
    /// Biconjugate gradients; needs the adjoint.
    bicg,
    bicg_impl
);
solver!(
    /// Stabilized biconjugate gradients.
    bicgstab,
    bicgstab_impl
);
solver!(
    /// The transpose-free quasi-minimal residual method.
    tfqmr,
    tfqmr_impl
);

/// The quasi-minimal residual method; needs the adjoint. `options.preconditioner` is the left
/// preconditioner and `right` the right one.
pub fn qmr(
    a: &dyn LinearOperator,
    b: &Array,
    right: Option<&dyn LinearOperator>,
    options: IterOptions<'_>,
) -> Result<Iterated> {
    with_field!(dtype_of(a, b)?, T => qmr_impl::<T>(a, b, right, options))
}

/// What a solver reports of an iteration: its number, the first element of the solution and
/// numbers of its own.
pub type Monitor<'a> = &'a mut dyn FnMut(usize, Complex<f64>, &[f64]) -> Result<()>;

/// How [`minres`] works.
#[derive(Default)]
pub struct MinresOptions<'a> {
    /// Solve `(A - shift I) x = b`.
    pub shift: f64,
    /// Check that `A` and the preconditioner are symmetric.
    pub check: bool,
    /// Called after each iteration with `[test1, test2, anorm, acond, gbar / anorm, qrnorm,
    /// epsx, epsr, istop]`.
    pub monitor: Option<Monitor<'a>>,
}

/// The result of [`minres`].
#[derive(Clone, Debug)]
pub struct Minres {
    /// The solution.
    pub x: Array,
    /// SciPy's `info`.
    pub info: i64,
    /// Why it stopped, SciPy's `istop`; `None` if it did not iterate.
    pub istop: Option<i32>,
    /// `[itn, anorm, acond, rnorm, ynorm, arnorm]` at the end.
    pub stats: [f64; 6],
}

fn minres_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    mut o: IterOptions<'_>,
    mut own: MinresOptions<'_>,
) -> Result<Minres> {
    let (b, mut x) = system::<T>(a, b, o.x0.as_ref())?;
    let n = b.len();
    let maxiter = o.maxiter.unwrap_or(5 * n);
    let m = o.preconditioner;
    let finished = |x: Vec<T>, info, istop, stats| {
        Ok(Minres {
            x: store(x, &[n])?,
            info,
            istop,
            stats,
        })
    };
    let eps = eps::<T>();
    let mut r1 = match o.x0 {
        Some(_) => residual(a, &x, &b)?,
        None => b.clone(),
    };
    let mut y = precondition(m, &r1)?;
    let beta1 = dot(&r1, &y);
    if beta1.re() < 0.0 {
        return Err(Error::Value("indefinite preconditioner".into()));
    } else if beta1 == T::zero() {
        return finished(x, 0, None, [0.0; 6]);
    }
    if nrm2(&b) == 0.0 {
        return finished(b, 0, None, [0.0; 6]);
    }
    let beta1 = beta1.re().sqrt();

    if own.check {
        let symmetric = |s: T, t: T| (s - t).modulus() <= (s.re() + eps) * eps.cbrt();
        let w = apply(a, &y)?;
        if !symmetric(dot(&w, &w), dot(&y, &apply(a, &w)?)) {
            return Err(Error::Value("non-symmetric matrix".into()));
        }
        let r2 = precondition(m, &y)?;
        if !symmetric(dot(&y, &y), dot(&r1, &r2)) {
            return Err(Error::Value("non-symmetric preconditioner".into()));
        }
    }

    let (mut istop, mut itn) = (0, 0);
    let (mut anorm, mut acond, mut rnorm, mut ynorm, mut arnorm) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut oldb, mut beta, mut epsln, mut phibar) = (0.0, beta1, 0.0, beta1);
    let (mut dbar, mut cs, mut sn) = (T::zero(), -T::one(), 0.0);
    let mut tnorm2 = T::zero();
    let (mut gmax, mut gmin) = (0.0_f64, f64::MAX);
    let (mut w, mut w2) = (zeros::<T>(n), zeros::<T>(n));
    let mut r2 = r1.clone();

    while itn < maxiter {
        itn += 1;
        let mut v = y;
        scale(&mut v, real(1.0 / beta));
        y = apply(a, &v)?;
        axpy(&mut y, real(-own.shift), &v);
        if itn >= 2 {
            axpy(&mut y, real(-beta / oldb), &r1);
        }
        let alfa = dot(&v, &y);
        axpy(&mut y, -(alfa * real::<T>(1.0 / beta)), &r2);
        r1 = std::mem::replace(&mut r2, y);
        y = precondition(m, &r2)?;
        oldb = beta;
        let next = dot(&r2, &y).re();
        if next < 0.0 {
            return Err(Error::Value("non-symmetric matrix".into()));
        }
        beta = next.sqrt();
        tnorm2 += alfa * alfa + real::<T>(oldb * oldb + beta * beta);
        if itn == 1 && beta / beta1 <= 10.0 * eps {
            istop = -1;
        }

        // Apply the previous rotation, then find the next one.
        let oldeps = epsln;
        let delta = cs * dbar + real::<T>(sn) * alfa;
        let gbar = real::<T>(sn) * dbar - cs * alfa;
        epsln = sn * beta;
        dbar = -cs * real::<T>(beta);
        let root = gbar.modulus().hypot(dbar.modulus());
        arnorm = phibar * root;
        let gamma = f64::max(real::<T>(gbar.modulus().hypot(beta)).re(), eps);
        cs = gbar * real::<T>(1.0 / gamma);
        sn = beta / gamma;
        let phi = cs * real::<T>(phibar);
        phibar *= sn;

        let w1 = std::mem::replace(&mut w2, w);
        w = v;
        axpy(&mut w, real(-oldeps), &w1);
        axpy(&mut w, -delta, &w2);
        scale(&mut w, real(1.0 / gamma));
        axpy(&mut x, phi, &w);

        gmax = gmax.max(gamma);
        gmin = gmin.min(gamma);
        anorm = tnorm2.re().sqrt();
        ynorm = nrm2(&x);
        let epsx = anorm * ynorm * eps;
        let epsr = anorm * ynorm * o.rtol;
        let qrnorm = phibar;
        rnorm = qrnorm;
        let test1 = match ynorm == 0.0 || anorm == 0.0 {
            true => f64::INFINITY,
            false => rnorm / (anorm * ynorm),
        };
        let test2 = if anorm == 0.0 {
            f64::INFINITY
        } else {
            root / anorm
        };
        acond = gmax / gmin;

        if istop == 0 {
            if 1.0 + test2 <= 1.0 {
                istop = 2;
            }
            if 1.0 + test1 <= 1.0 {
                istop = 1;
            }
            if itn >= maxiter {
                istop = 6;
            }
            if acond >= 0.1 / eps {
                istop = 4;
            }
            if epsx >= beta1 {
                istop = 3;
            }
            if test2 <= o.rtol {
                istop = 2;
            }
            if test1 <= o.rtol {
                istop = 1;
            }
        }
        if let Some(monitor) = &mut own.monitor {
            let first = x.first().map_or((0.0, 0.0), |v| (v.re(), v.im()));
            let first = Complex {
                re: first.0,
                im: first.1,
            };
            let gbar = gbar.re() / anorm;
            let numbers = [
                test1,
                test2,
                anorm,
                acond,
                gbar,
                qrnorm,
                epsx,
                epsr,
                istop as f64,
            ];
            monitor(itn, first, &numbers)?;
        }
        report(&mut o.callback, &x)?;
        if istop != 0 {
            break;
        }
    }
    let info = if istop == 6 { maxiter as i64 } else { 0 };
    let stats = [itn as f64, anorm, acond, rnorm, ynorm, arnorm];
    finished(x, info, Some(istop), stats)
}

/// The minimum residual method, for a Hermitian matrix that may be indefinite or singular.
/// It stops by `options.rtol` alone.
pub fn minres(
    a: &dyn LinearOperator,
    b: &Array,
    options: IterOptions<'_>,
    own: MinresOptions<'_>,
) -> Result<Minres> {
    with_field!(dtype_of(a, b)?, T => minres_impl::<T>(a, b, options, own))
}
