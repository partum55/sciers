//! Roots of functions of one number, step by step as `scipy.optimize` finds them.

use numers::Result;

use faer::c64;

use super::NumberFn;
use super::vector::value;
use crate::field::Field;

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
pub struct Root<T = f64> {
    /// The root.
    pub root: T,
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
fn near<T: Field>(p: T, q: T, tol: f64, rtol: f64) -> bool {
    let finite = |v: T| v.modulus().is_finite();
    p == q || (finite(p) && finite(q) && (p + -q).modulus() <= tol + rtol * q.modulus())
}

/// A function of one number of the type `T`.
type Of<'a, T> = &'a mut dyn FnMut(T) -> Result<T>;

/// `scipy.optimize.newton` with `fprime`: a root near `x0` by Newton's method, or Halley's if
/// there is a second derivative. `options.xtol` is SciPy's `tol`, whose `rtol` is 0 by default.
pub fn newton(
    f: NumberFn<'_>,
    derivative: NumberFn<'_>,
    second: Option<NumberFn<'_>>,
    x0: f64,
    options: RootOptions,
) -> Result<Root> {
    newton_in(f, derivative, second, x0, options)
}

type Complex = numers::Complex<f64>;

/// [`newton`] for a complex root.
pub fn newton_complex(
    f: Of<'_, Complex>,
    derivative: Of<'_, Complex>,
    second: Option<Of<'_, Complex>>,
    x0: Complex,
    options: RootOptions,
) -> Result<Root<Complex>> {
    let mut f = |x: c64| f(c64::item(x)).map(c64::of);
    let mut derivative = |x: c64| derivative(c64::item(x)).map(c64::of);
    let root = match second {
        Some(second) => {
            let mut second = |x: c64| second(c64::item(x)).map(c64::of);
            newton_in(
                &mut f,
                &mut derivative,
                Some(&mut second),
                c64::of(x0),
                options,
            )
        }
        None => newton_in(&mut f, &mut derivative, None, c64::of(x0), options),
    };
    root.map(of_numers)
}

fn of_numers(r: Root<c64>) -> Root<Complex> {
    Root {
        root: c64::item(r.root),
        iterations: r.iterations,
        function_calls: r.function_calls,
        status: r.status,
    }
}

fn newton_in<T: Field>(
    f: Of<'_, T>,
    derivative: Of<'_, T>,
    mut second: Option<Of<'_, T>>,
    x0: T,
    options: RootOptions,
) -> Result<Root<T>> {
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
        if y == T::zero() {
            return done(p0, i - 1, calls, RootStatus::Converged);
        }
        let d = derivative(p0)?;
        calls += 1;
        if d == T::zero() {
            return done(p0, i, calls, RootStatus::ZeroDerivative);
        }
        let mut step = y.over(d);
        if let Some(second) = &mut second {
            let d2 = second(p0)?;
            calls += 1;
            let adjust = (step * d2).over(d).over(T::parts(2.0, 0.0));
            if adjust.modulus() < 1.0 {
                step = step.over(T::one() + -adjust);
            }
        }
        let p = p0 + -step;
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
    secant_in(f, x0, x1, options)
}

/// [`secant`] for a complex root.
pub fn secant_complex(
    f: Of<'_, Complex>,
    x0: Complex,
    x1: Option<Complex>,
    options: RootOptions,
) -> Result<Root<Complex>> {
    let mut f = |x: c64| f(c64::item(x)).map(c64::of);
    secant_in(&mut f, c64::of(x0), x1.map(c64::of), options).map(of_numers)
}

fn secant_in<T: Field>(
    f: Of<'_, T>,
    x0: T,
    x1: Option<T>,
    options: RootOptions,
) -> Result<Root<T>> {
    let mut p0 = x0;
    let mut p1 = match x1 {
        Some(x1) if x1 == x0 => return Err(value("x1 and x0 must be different")),
        Some(x1) => x1,
        None => {
            let p = x0 * T::parts(1.0 + 1e-4, 0.0);
            let up = Field::re(p) > 0.0 || (Field::re(p) == 0.0 && Field::im(p) >= 0.0);
            p + T::parts(if up { 1e-4 } else { -1e-4 }, 0.0)
        }
    };
    let (mut q0, mut q1) = (f(p0)?, f(p1)?);
    let mut calls = 2;
    if q1.modulus() < q0.modulus() {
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
            let middle = (p1 + p0) * T::parts(0.5, 0.0);
            return done(middle, i, calls, RootStatus::Flat);
        }
        let p = if q1.modulus() > q0.modulus() {
            let ratio = q0.over(q1);
            (-ratio * p1 + p0).over(T::one() + -ratio)
        } else {
            let ratio = q1.over(q0);
            (-ratio * p0 + p1).over(T::one() + -ratio)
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
