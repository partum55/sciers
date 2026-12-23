//! Minima of functions of one number, step by step as `scipy.optimize.minimize_scalar`.

use numers::Result;

use super::NumberFn;
use super::vector::value;

/// Three points, the function at each, and the calls it took to find them.
#[derive(Clone, Copy, Debug)]
pub struct Bracket {
    /// The points.
    pub x: [f64; 3],
    /// The function there.
    pub f: [f64; 3],
    /// Calls of the function.
    pub calls: usize,
    /// Whether the function is lowest in the middle, so that there is a minimum in between.
    pub valid: bool,
}

/// A minimum of a function of one number.
#[derive(Clone, Copy, Debug)]
pub struct ScalarMinimum {
    /// Where it is.
    pub x: f64,
    /// The function there.
    pub fun: f64,
    /// Iterations done.
    pub nit: usize,
    /// Calls of the function.
    pub nfev: usize,
    /// Whether the search ended before the most iterations, on numbers.
    pub success: bool,
}

/// `scipy.optimize.bracket`: goes downhill from two points to three that enclose a minimum.
pub fn bracket(
    f: NumberFn<'_>,
    xa: f64,
    xb: f64,
    grow_limit: f64,
    maxiter: usize,
) -> Result<Bracket> {
    const GOLD: f64 = 1.618034;
    const TINY: f64 = 1e-21;
    let (mut xa, mut xb) = (xa, xb);
    let (mut fa, mut fb) = (f(xa)?, f(xb)?);
    if fa < fb {
        (xa, xb, fa, fb) = (xb, xa, fb, fa);
    }
    let mut xc = xb + GOLD * (xb - xa);
    let mut fc = f(xc)?;
    let mut calls = 3;
    let mut iter = 0;
    while fc < fb {
        let tmp1 = (xb - xa) * (fb - fc);
        let tmp2 = (xb - xc) * (fb - fa);
        let val = tmp2 - tmp1;
        let denom = 2.0 * if val.abs() < TINY { TINY } else { val };
        let mut w = xb - ((xb - xc) * tmp2 - (xb - xa) * tmp1) / denom;
        let wlim = xb + grow_limit * (xc - xb);
        if iter > maxiter {
            return Err(numers::Error::Runtime(
                "No valid bracket was found before the iteration limit was reached. Consider \
                 trying different initial points or increasing `maxiter`."
                    .into(),
            ));
        }
        iter += 1;
        let mut fw;
        if (w - xc) * (xb - w) > 0.0 {
            fw = f(w)?;
            calls += 1;
            if fw < fc {
                (xa, xb, fa, fb) = (xb, w, fb, fw);
                break;
            } else if fw > fb {
                (xc, fc) = (w, fw);
                break;
            }
            w = xc + GOLD * (xc - xb);
            fw = f(w)?;
            calls += 1;
        } else if (w - wlim) * (wlim - xc) >= 0.0 {
            w = wlim;
            fw = f(w)?;
            calls += 1;
        } else if (w - wlim) * (xc - w) > 0.0 {
            fw = f(w)?;
            calls += 1;
            if fw < fc {
                (xb, xc) = (xc, w);
                w = xc + GOLD * (xc - xb);
                (fb, fc) = (fc, fw);
                fw = f(w)?;
                calls += 1;
            }
        } else {
            w = xc + GOLD * (xc - xb);
            fw = f(w)?;
            calls += 1;
        }
        (xa, xb, xc) = (xb, xc, w);
        (fa, fb, fc) = (fb, fc, fw);
    }
    let low = (fb < fc && fb <= fa) || (fb < fa && fb <= fc);
    let ordered = (xa < xb && xb < xc) || (xc < xb && xb < xa);
    let finite = xa.is_finite() && xb.is_finite() && xc.is_finite();
    Ok(Bracket {
        x: [xa, xb, xc],
        f: [fa, fb, fc],
        calls,
        valid: low && ordered && finite,
    })
}

/// `minimize_scalar(method="brent")`: the minimum in a bracket by Brent's method, to a relative
/// error of `xtol` (SciPy's default is `1.48e-8`).
pub fn brent(
    f: NumberFn<'_>,
    bracket: &Bracket,
    xtol: f64,
    maxiter: usize,
) -> Result<ScalarMinimum> {
    const MINTOL: f64 = 1.0e-11;
    const CG: f64 = 0.3819660;
    let [xa, xb, xc] = bracket.x;
    let (mut x, mut w, mut v) = (xb, xb, xb);
    let (mut fx, mut fw, mut fv) = (bracket.f[1], bracket.f[1], bracket.f[1]);
    let (mut a, mut b) = if xa < xc { (xa, xc) } else { (xc, xa) };
    let (mut deltax, mut rat) = (0.0f64, 0.0f64);
    let (mut iter, mut calls) = (0, bracket.calls);
    while iter < maxiter {
        let tol1 = xtol * x.abs() + MINTOL;
        let tol2 = 2.0 * tol1;
        let xmid = 0.5 * (a + b);
        if (x - xmid).abs() < tol2 - 0.5 * (b - a) {
            break;
        }
        let golden = |deltax: &mut f64| {
            *deltax = if x >= xmid { a - x } else { b - x };
            CG * *deltax
        };
        if deltax.abs() <= tol1 {
            rat = golden(&mut deltax);
        } else {
            let tmp1 = (x - w) * (fx - fv);
            let mut tmp2 = (x - v) * (fx - fw);
            let mut p = (x - v) * tmp2 - (x - w) * tmp1;
            tmp2 = 2.0 * (tmp2 - tmp1);
            if tmp2 > 0.0 {
                p = -p;
            }
            tmp2 = tmp2.abs();
            let before = deltax;
            deltax = rat;
            if p > tmp2 * (a - x) && p < tmp2 * (b - x) && p.abs() < (0.5 * tmp2 * before).abs() {
                rat = p / tmp2;
                let u = x + rat;
                if u - a < tol2 || b - u < tol2 {
                    rat = if xmid - x >= 0.0 { tol1 } else { -tol1 };
                }
            } else {
                rat = golden(&mut deltax);
            }
        }
        let u = if rat.abs() >= tol1 {
            x + rat
        } else if rat >= 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = f(u)?;
        calls += 1;
        if fu > fx {
            if u < x {
                a = u
            } else {
                b = u
            }
            if fu <= fw || w == x {
                (v, w, fv, fw) = (w, u, fw, fu);
            } else if fu <= fv || v == x || v == w {
                (v, fv) = (u, fu);
            }
        } else {
            if u >= x {
                a = x
            } else {
                b = x
            }
            (v, w, x) = (w, x, u);
            (fv, fw, fx) = (fw, fx, fu);
        }
        iter += 1;
    }
    Ok(ScalarMinimum {
        x,
        fun: fx,
        nit: iter,
        nfev: calls,
        success: iter < maxiter && !x.is_nan() && !fx.is_nan(),
    })
}

/// `minimize_scalar(method="golden")`: the minimum in a bracket by golden section search.
pub fn golden(
    f: NumberFn<'_>,
    bracket: &Bracket,
    xtol: f64,
    maxiter: usize,
) -> Result<ScalarMinimum> {
    const R: f64 = 0.61803399;
    const C: f64 = 1.0 - R;
    let [xa, xb, xc] = bracket.x;
    let (mut x0, mut x3) = (xa, xc);
    let (mut x1, mut x2) = if (xc - xb).abs() > (xb - xa).abs() {
        (xb, xb + C * (xc - xb))
    } else {
        (xb - C * (xb - xa), xb)
    };
    let (mut f1, mut f2) = (f(x1)?, f(x2)?);
    let (mut calls, mut nit) = (bracket.calls + 2, 0);
    while nit < maxiter && (x3 - x0).abs() > xtol * (x1.abs() + x2.abs()) {
        if f2 < f1 {
            x0 = x1;
            x1 = x2;
            x2 = R * x1 + C * x3;
            f1 = f2;
            f2 = f(x2)?;
        } else {
            x3 = x2;
            x2 = x1;
            x1 = R * x2 + C * x0;
            f2 = f1;
            f1 = f(x1)?;
        }
        calls += 1;
        nit += 1;
    }
    let (x, fun) = if f1 < f2 { (x1, f1) } else { (x2, f2) };
    Ok(ScalarMinimum {
        x,
        fun,
        nit,
        nfev: calls,
        success: nit < maxiter && !x.is_nan() && !fun.is_nan(),
    })
}

/// `minimize_scalar(method="bounded")`: a minimum between `lower` and `upper`, to an absolute
/// error of `xatol` (SciPy's default is `1e-5`).
pub fn bounded(
    f: NumberFn<'_>,
    lower: f64,
    upper: f64,
    xatol: f64,
    maxiter: usize,
) -> Result<ScalarMinimum> {
    if !lower.is_finite() || !upper.is_finite() {
        return Err(value("Optimization bounds must be finite scalars."));
    }
    if lower > upper {
        return Err(value("The lower bound exceeds the upper bound."));
    }
    let sqrt_eps = 2.2e-16f64.sqrt();
    let golden_mean = 0.5 * (3.0 - 5f64.sqrt());
    let sign = |x: f64| if x < 0.0 { -1.0 } else { 1.0 };
    let (mut a, mut b) = (lower, upper);
    let mut fulc = a + golden_mean * (b - a);
    let (mut nfc, mut xf) = (fulc, fulc);
    let (mut rat, mut e) = (0.0f64, 0.0f64);
    let mut fx = f(xf)?;
    let mut num = 1;
    let mut fu = f64::INFINITY;
    let (mut ffulc, mut fnfc) = (fx, fx);
    let mut xm = 0.5 * (a + b);
    let mut tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
    let mut tol2 = 2.0 * tol1;
    let mut success = true;
    while (xf - xm).abs() > tol2 - 0.5 * (b - a) {
        let mut golden = true;
        if e.abs() > tol1 {
            let mut r = (xf - nfc) * (fx - ffulc);
            let mut q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            r = e;
            e = rat;
            if p.abs() < (0.5 * q * r).abs() && p > q * (a - xf) && p < q * (b - xf) {
                golden = false;
                rat = p / q;
                let x = xf + rat;
                if x - a < tol2 || b - x < tol2 {
                    rat = tol1 * sign(xm - xf);
                }
            }
        }
        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }
        let x = xf + sign(rat) * rat.abs().max(tol1);
        fu = f(x)?;
        num += 1;
        if fu <= fx {
            if x >= xf {
                a = xf
            } else {
                b = xf
            }
            (fulc, ffulc) = (nfc, fnfc);
            (nfc, fnfc) = (xf, fx);
            (xf, fx) = (x, fu);
        } else {
            if x < xf {
                a = x
            } else {
                b = x
            }
            if fu <= fnfc || nfc == xf {
                (fulc, ffulc) = (nfc, fnfc);
                (nfc, fnfc) = (x, fu);
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                (fulc, ffulc) = (x, fu);
            }
        }
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
        tol2 = 2.0 * tol1;
        if num >= maxiter {
            success = false;
            break;
        }
    }
    Ok(ScalarMinimum {
        x: xf,
        fun: fx,
        nit: num,
        nfev: num,
        success: success && !xf.is_nan() && !fx.is_nan() && !fu.is_nan(),
    })
}
