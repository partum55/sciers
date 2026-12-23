//! Roots of functions of one number, step by step as `scipy.optimize` finds them.

use numers::Result;

use super::NumberFn;
use super::vector::value;

/// When to stop looking for a root.
#[derive(Clone, Copy, Debug)]
pub struct RootOptions {
    /// The error allowed in the root.
    pub xtol: f64,
    /// The same as a part of the root.
    pub rtol: f64,
    /// The most iterations.
    pub maxiter: usize,
}

impl Default for RootOptions {
    fn default() -> Self {
        RootOptions {
            xtol: 2e-12,
            rtol: 4.0 * f64::EPSILON,
            maxiter: 100,
        }
    }
}

/// How the search for a root ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootStatus {
    /// The root is as exact as asked for.
    Converged,
    /// The most iterations were done.
    MaxIterations,
    /// [`newton`]: the derivative was 0.
    ZeroDerivative,
    /// [`secant`]: two points have the same value.
    Flat,
}

/// A root of a function, or how far the search for it came.
#[derive(Clone, Copy, Debug)]
pub struct Root {
    /// The root.
    pub root: f64,
    /// Iterations done.
    pub iterations: usize,
    /// Calls of the function and its derivatives.
    pub function_calls: usize,
    /// How the search ended.
    pub status: RootStatus,
}

/// Counts calls, and refuses NaN.
struct Counted<'a> {
    f: NumberFn<'a>,
    calls: usize,
}

impl Counted<'_> {
    fn at(&mut self, x: f64) -> Result<f64> {
        self.calls += 1;
        let y = (self.f)(x)?;
        match y.is_nan() {
            true => Err(value(format!(
                "The function value at x={x:?} is NaN; solver cannot continue."
            ))),
            false => Ok(y),
        }
    }

    fn done(&self, root: f64, iterations: usize, status: RootStatus) -> Result<Root> {
        Ok(Root {
            root,
            iterations,
            function_calls: self.calls,
            status,
        })
    }
}

fn check(o: RootOptions) -> Result<()> {
    let least = 4.0 * f64::EPSILON;
    if o.xtol.is_nan() || o.xtol <= 0.0 {
        return Err(value(format!("xtol too small ({} <= 0)", o.xtol)));
    }
    if o.rtol.is_nan() || o.rtol < least {
        return Err(value(format!("rtol too small ({} < {least})", o.rtol)));
    }
    Ok(())
}

/// The values at both ends, or the end that is a root.
fn ends(f: &mut Counted<'_>, a: f64, b: f64) -> Result<std::result::Result<(f64, f64), f64>> {
    let (fa, fb) = (f.at(a)?, f.at(b)?);
    if fa == 0.0 {
        return Ok(Err(a));
    }
    if fb == 0.0 {
        return Ok(Err(b));
    }
    if same_sign(fa, fb) {
        return Err(value("f(a) and f(b) must have different signs"));
    }
    Ok(Ok((fa, fb)))
}

fn same_sign(x: f64, y: f64) -> bool {
    x.is_sign_negative() == y.is_sign_negative()
}

/// `scipy.optimize.bisect`: a root between `a` and `b`, where `f` has different signs, by halving.
pub fn bisect(f: NumberFn<'_>, a: f64, b: f64, options: RootOptions) -> Result<Root> {
    check(options)?;
    let mut f = Counted { f, calls: 0 };
    let fa = match ends(&mut f, a, b)? {
        Ok((fa, _)) => fa,
        Err(root) => return f.done(root, 0, RootStatus::Converged),
    };
    let (mut a, mut dm) = (a, b - a);
    for i in 1..=options.maxiter {
        dm *= 0.5;
        let xm = a + dm;
        let fm = f.at(xm)?;
        if same_sign(fm, fa) {
            a = xm;
        }
        if fm == 0.0 || dm.abs() < options.xtol + options.rtol * xm.abs() {
            return f.done(xm, i, RootStatus::Converged);
        }
    }
    f.done(a, options.maxiter, RootStatus::MaxIterations)
}

/// `scipy.optimize.ridder`: a root between `a` and `b`, where `f` has different signs, by
/// Ridder's method.
pub fn ridder(f: NumberFn<'_>, a: f64, b: f64, options: RootOptions) -> Result<Root> {
    check(options)?;
    let mut f = Counted { f, calls: 0 };
    let (mut fa, mut fb) = match ends(&mut f, a, b)? {
        Ok(v) => v,
        Err(root) => return f.done(root, 0, RootStatus::Converged),
    };
    let (mut a, mut b) = (a, b);
    let mut last = a;
    let mut tol = options.xtol + options.rtol * a.abs().min(b.abs());
    let sign = |x: f64| if x > 0.0 { 1.0 } else { -1.0 };
    for i in 1..=options.maxiter {
        let dm = 0.5 * (b - a);
        let xm = a + dm;
        let fm = f.at(xm)?;
        if fm == 0.0 {
            return f.done(xm, i, RootStatus::Converged);
        }
        let mut ratio = fm / (fm * fm - fa * fb).sqrt();
        if ratio.is_nan() || ratio.abs() > 1.0 {
            // The squares are too small or too large to be numbers.
            let s = fa.abs().max(fb.abs()).max(fm.abs());
            ratio = fm / s / ((fm / s).powi(2) - fa / s * (fb / s)).sqrt();
        }
        let dn = sign(fb - fa) * dm * ratio;
        let xn = xm - sign(dn) * dn.abs().min(dm.abs() - 0.5 * tol);
        let fnew = f.at(xn)?;
        if !same_sign(fnew, fm) {
            (a, fa, b, fb) = (xn, fnew, xm, fm);
        } else if !same_sign(fnew, fa) {
            (b, fb) = (xn, fnew);
        } else {
            (a, fa) = (xn, fnew);
        }
        tol = options.xtol + options.rtol * xn;
        if fnew == 0.0 || (b - a).abs() < tol {
            return f.done(xn, i, RootStatus::Converged);
        }
        last = xn;
    }
    f.done(last, options.maxiter, RootStatus::MaxIterations)
}

/// `scipy.optimize.brentq`: a root between `a` and `b`, where `f` has different signs, by Brent's
/// method with inverse quadratic extrapolation. The one to use unless there is a reason not to.
pub fn brentq(f: NumberFn<'_>, a: f64, b: f64, options: RootOptions) -> Result<Root> {
    brent(f, a, b, options, |cur, pre, blk, dpre, dblk| {
        -cur * (blk * dblk - pre * dpre) / (dblk * dpre * (blk - pre))
    })
}

/// `scipy.optimize.brenth`: [`brentq`] with hyperbolic extrapolation.
pub fn brenth(f: NumberFn<'_>, a: f64, b: f64, options: RootOptions) -> Result<Root> {
    brent(f, a, b, options, |cur, pre, blk, dpre, dblk| {
        -cur * (blk - pre) / (blk * dpre - pre * dblk)
    })
}

fn brent(
    f: NumberFn<'_>,
    a: f64,
    b: f64,
    options: RootOptions,
    extrapolate: impl Fn(f64, f64, f64, f64, f64) -> f64,
) -> Result<Root> {
    check(options)?;
    let mut f = Counted { f, calls: 0 };
    let (mut fpre, mut fcur) = match ends(&mut f, a, b)? {
        Ok(v) => v,
        Err(root) => return f.done(root, 0, RootStatus::Converged),
    };
    let (mut xpre, mut xcur) = (a, b);
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0, 0.0f64, 0.0f64, 0.0);
    for i in 1..=options.maxiter {
        if fpre != 0.0 && fcur != 0.0 && !same_sign(fpre, fcur) {
            (xblk, fblk) = (xpre, fpre);
            scur = xcur - xpre;
            spre = scur;
        }
        if fblk.abs() < fcur.abs() {
            (xpre, xcur, xblk) = (xcur, xblk, xcur);
            (fpre, fcur, fblk) = (fcur, fblk, fcur);
        }
        let delta = (options.xtol + options.rtol * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return f.done(xcur, i, RootStatus::Converged);
        }
        let mut next = None;
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                extrapolate(fcur, fpre, fblk, dpre, dblk)
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                next = Some((scur, stry));
            }
        }
        (spre, scur) = next.unwrap_or((sbis, sbis));
        (xpre, fpre) = (xcur, fcur);
        xcur += if scur.abs() > delta {
            scur
        } else if sbis > 0.0 {
            delta
        } else {
            -delta
        };
        fcur = f.at(xcur)?;
    }
    f.done(xcur, options.maxiter, RootStatus::MaxIterations)
}

/// `|p - q| <= tol + rtol * |q|`, false for NaN.
fn near(p: f64, q: f64, tol: f64, rtol: f64) -> bool {
    p == q || (p.is_finite() && q.is_finite() && (p - q).abs() <= tol + rtol * q.abs())
}

/// `scipy.optimize.newton` with `fprime`: a root near `x0` by Newton's method, or Halley's if
/// there is a second derivative. `options.xtol` is SciPy's `tol`, whose `rtol` is 0 by default.
pub fn newton(
    f: NumberFn<'_>,
    derivative: NumberFn<'_>,
    mut second: Option<NumberFn<'_>>,
    x0: f64,
    options: RootOptions,
) -> Result<Root> {
    let mut calls = 0;
    let mut p0 = x0;
    let done = |root, iterations, function_calls, status| {
        Ok(Root {
            root,
            iterations,
            function_calls,
            status,
        })
    };
    for i in 1..=options.maxiter {
        let y = f(p0)?;
        calls += 1;
        if y == 0.0 {
            return done(p0, i - 1, calls, RootStatus::Converged);
        }
        let d = derivative(p0)?;
        calls += 1;
        if d == 0.0 {
            return done(p0, i, calls, RootStatus::ZeroDerivative);
        }
        let mut step = y / d;
        if let Some(second) = &mut second {
            let d2 = second(p0)?;
            calls += 1;
            let adjust = step * d2 / d / 2.0;
            if adjust.abs() < 1.0 {
                step /= 1.0 - adjust;
            }
        }
        let p = p0 - step;
        if near(p, p0, options.xtol, options.rtol) {
            return done(p, i, calls, RootStatus::Converged);
        }
        p0 = p;
    }
    done(p0, options.maxiter, calls, RootStatus::MaxIterations)
}

/// `scipy.optimize.newton` without `fprime`: a root near `x0` by the secant method, from `x0` and
/// `x1`, or a point close to `x0`.
pub fn secant(f: NumberFn<'_>, x0: f64, x1: Option<f64>, options: RootOptions) -> Result<Root> {
    let mut p0 = x0;
    let mut p1 = match x1 {
        Some(x1) if x1 == x0 => return Err(value("x1 and x0 must be different")),
        Some(x1) => x1,
        None => {
            let p = x0 * (1.0 + 1e-4);
            p + if p >= 0.0 { 1e-4 } else { -1e-4 }
        }
    };
    let (mut q0, mut q1) = (f(p0)?, f(p1)?);
    let mut calls = 2;
    if q1.abs() < q0.abs() {
        (p0, p1, q0, q1) = (p1, p0, q1, q0);
    }
    let done = |root, iterations, function_calls, status| {
        Ok(Root {
            root,
            iterations,
            function_calls,
            status,
        })
    };
    for i in 1..=options.maxiter {
        if q1 == q0 {
            return done((p1 + p0) / 2.0, i, calls, RootStatus::Flat);
        }
        let p = if q1.abs() > q0.abs() {
            (-q0 / q1 * p1 + p0) / (1.0 - q0 / q1)
        } else {
            (-q1 / q0 * p0 + p1) / (1.0 - q1 / q0)
        };
        if near(p, p1, options.xtol, options.rtol) {
            return done(p, i, calls, RootStatus::Converged);
        }
        (p0, q0, p1) = (p1, q1, p);
        q1 = f(p1)?;
        calls += 1;
    }
    done(p1, options.maxiter, calls, RootStatus::MaxIterations)
}
