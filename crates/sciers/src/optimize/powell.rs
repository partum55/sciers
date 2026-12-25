//! Powell's conjugate directions, step by step as `scipy.optimize.minimize(method="powell")`.

use faer::Mat;
use numers::{Array, Result};

use super::minimize::{Limited, Minimum, Status};
use super::scalar::{bounded, bracket, brent};
use super::vector::{array, elements, matrix, step, value};
use super::{Bounds, Callback, ScalarFn};

/// How [`powell`] works.
#[derive(Clone, Debug)]
pub struct PowellOptions {
    /// The error allowed in `x`, for the searches along lines.
    pub xtol: f64,
    /// Stop when an iteration lowers the function by less than this part of it.
    pub ftol: f64,
    /// The most iterations; 1000 for each variable if neither limit is given.
    pub maxiter: Option<usize>,
    /// The most calls of the function.
    pub maxfev: Option<usize>,
    /// The first directions, in rows; those of the variables by default.
    pub directions: Option<Array>,
    /// Bounds on the variables.
    pub bounds: Option<Bounds>,
}

impl Default for PowellOptions {
    fn default() -> Self {
        PowellOptions {
            xtol: 1e-4,
            ftol: 1e-4,
            maxiter: None,
            maxfev: None,
            directions: None,
            bounds: None,
        }
    }
}

/// How far one may go from `x` along `d`, in both directions.
fn room(x: &[f64], d: &[f64], b: &Bounds) -> (f64, f64) {
    let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
    let mut any = false;
    for i in (0..x.len()).filter(|&i| d[i] != 0.0) {
        let (to_lower, to_upper) = ((b.lower[i] - x[i]) / d[i], (b.upper[i] - x[i]) / d[i]);
        let (from, to) = match d[i] > 0.0 {
            true => (to_lower, to_upper),
            false => (to_upper, to_lower),
        };
        (low, high) = (low.max(from), high.min(to));
        any = true;
    }
    if any && high >= low {
        (low, high)
    } else {
        (0.0, 0.0)
    }
}

/// The function at a minimum along a line, the point, and the step to it.
type Found = (f64, Vec<f64>, Vec<f64>);

/// The minimum along `d` from `x`, where the function is `fx`. `None` if the calls run out.
fn along(
    f: &mut Limited<'_>,
    (fx, x): (f64, &[f64]),
    d: &[f64],
    tol: f64,
    b: Option<&Bounds>,
) -> Result<Option<Found>> {
    if d.iter().all(|&d| d == 0.0) {
        return Ok(Some((fx, x.to_vec(), d.to_vec())));
    }
    let mut out = false;
    let mut at = |t: f64| match f.at(&step(x, t, d))? {
        Some(y) => Ok(y),
        None => {
            out = true;
            Err(value("the calls of the function ran out"))
        }
    };
    let (low, high) = b.map_or((f64::NEG_INFINITY, f64::INFINITY), |b| room(x, d, b));
    let mut search = || -> Result<(f64, f64)> {
        if low == f64::NEG_INFINITY && high == f64::INFINITY {
            let points = bracket(&mut at, 0.0, 1.0, 110.0, 1000)?;
            if points.valid {
                let m = brent(&mut at, &points, tol, 500)?;
                return Ok((m.x, m.fun));
            }
            // No minimum in between: the lowest point that was seen.
            if points.x.iter().chain(&points.f).any(|v| v.is_nan()) {
                return Ok((f64::NAN, f64::NAN));
            }
            let best = (1..3).fold(0, |t, k| if points.f[k] < points.f[t] { k } else { t });
            Ok((points.x[best], points.f[best]))
        } else if low.is_finite() && high.is_finite() {
            let m = bounded(&mut at, low, high, tol / 100.0, 500)?;
            Ok((m.x, m.fun))
        } else {
            // A half line, as an interval of angles.
            let mut turned = |a: f64| at(a.tan());
            let m = bounded(&mut turned, low.atan(), high.atan(), tol / 100.0, 500)?;
            Ok((m.x.tan(), m.fun))
        }
    };
    match search() {
        Ok((t, y)) => {
            let s: Vec<f64> = d.iter().map(|d| t * d).collect();
            Ok(Some((y, step(x, 1.0, &s), s)))
        }
        Err(_) if out => Ok(None),
        Err(e) => Err(e),
    }
}

/// `minimize(method="powell")`: searches along lines in turn, which uses no derivatives.
pub fn powell(
    f: ScalarFn<'_>,
    x0: &Array,
    options: PowellOptions,
    mut callback: Option<Callback<'_>>,
) -> Result<Minimum> {
    let mut x = elements(x0)?;
    let n = x.len();
    let b = options.bounds.as_ref();
    if let Some(b) = b {
        b.check(n)?;
    }
    let mut directions: Vec<Vec<f64>> = match &options.directions {
        Some(d) => {
            let d: Mat<f64> = matrix(d, n, n)?;
            (0..n)
                .map(|i| (0..n).map(|j| d[(i, j)]).collect())
                .collect()
        }
        None => (0..n)
            .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
            .collect(),
    };
    let default = (options.maxiter.is_none() && options.maxfev.is_none()).then_some(1000 * n);
    let maxiter = options.maxiter.or(default).unwrap_or(usize::MAX);
    let mut f = Limited {
        f,
        calls: 0,
        most: options.maxfev.or(default).unwrap_or(usize::MAX),
    };
    let tol = options.xtol * 100.0;
    let mut nit = 0;
    let mut stopped = false;
    let mut fx = f.at(&x)?.unwrap_or(f64::NAN);
    let mut start = x.clone();
    'main: loop {
        let before = fx;
        // The direction along which the function decreased most.
        let (mut steepest, mut drop) = (0, 0.0);
        for (i, d) in directions.iter().enumerate() {
            let last = fx;
            let Some((y, at, _)) = along(&mut f, (fx, &x), d, tol, b)? else {
                break 'main;
            };
            (fx, x) = (y, at);
            if last - fx > drop {
                (steepest, drop) = (i, last - fx);
            }
        }
        nit += 1;
        if let Some(c) = &mut callback
            && c(&array(&x), fx)?
        {
            stopped = true;
            break;
        }
        let small = options.ftol * (before.abs() + fx.abs()) + 1e-20;
        if 2.0 * (before - fx) <= small
            || f.calls >= f.most
            || nit >= maxiter
            || (before.is_nan() && fx.is_nan())
        {
            break;
        }
        // The way of the whole iteration, once more and as a new direction if that pays.
        let way = step(&x, -1.0, &start);
        start.clone_from(&x);
        let far = b.map_or(1.0, |b| room(&x, &way, b).1.min(1.0));
        let Some(beyond) = f.at(&step(&x, far, &way))? else {
            break;
        };
        if before > beyond {
            let t = 2.0 * (before + beyond - 2.0 * fx) * (before - fx - drop).powi(2)
                - drop * (before - beyond).powi(2);
            if t < 0.0 {
                let Some((y, at, d)) = along(&mut f, (fx, &x), &way, tol, b)? else {
                    break;
                };
                (fx, x) = (y, at);
                if d.iter().any(|&d| d != 0.0) {
                    directions.swap_remove(steepest);
                    directions.push(d);
                }
            }
        }
    }
    let outside = |b: &Bounds| (0..n).any(|i| b.lower[i] > x[i] || x[i] > b.upper[i]);
    let status = if stopped {
        Status::Stopped
    } else if b.is_some_and(outside) {
        Status::OutOfBounds
    } else if f.calls >= f.most {
        Status::MaxEvaluations
    } else if nit >= maxiter {
        Status::MaxIterations
    } else if fx.is_nan() || x.iter().any(|x| x.is_nan()) {
        Status::NotANumber
    } else {
        Status::Converged
    };
    Ok(Minimum {
        x: array(&x),
        fun: fx,
        jac: None,
        hess_inv: None,
        corrections: None,
        simplex: None,
        directions: Some(Array::from_vec(directions.concat(), &[n, n])?),
        hess: None,
        nit,
        nfev: f.calls,
        njev: 0,
        nhev: 0,
        status,
    })
}
