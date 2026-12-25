//! Nelder-Mead, BFGS and conjugate gradients, step by step as `scipy.optimize.minimize`.

use numers::{Array, Result};

use super::diff::{Derivative, Objective};
use super::linesearch::{Line, search};
use super::vector::{array, dot, elements, norm, norm_of, step, value};
use super::{Bounds, Callback, ScalarFn};

/// How a minimization ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// At a minimum, as exactly as asked for.
    Converged,
    /// The most iterations were done.
    MaxIterations,
    /// The most calls of the function were made.
    MaxEvaluations,
    /// No better point can be found, for the precision of the function or its gradient.
    PrecisionLoss,
    /// The function or a variable is not a number.
    NotANumber,
    /// The callback stopped it.
    Stopped,
    /// [`lbfgsb`](super::lbfgsb): the function decreased by less than `ftol`.
    SmallDecrease,
    /// [`powell`](super::powell): the lowest point is not within the bounds.
    OutOfBounds,
    /// [`newton_cg`](super::newton_cg): the equations for a step could not be solved.
    NotConvex,
}

/// The lowest point that a minimization found.
#[derive(Clone, Debug)]
pub struct Minimum {
    /// The point.
    pub x: Array,
    /// The function there.
    pub fun: f64,
    /// The gradient there, unless the method uses none.
    pub jac: Option<Array>,
    /// An approximation of the inverse of the Hessian there, from [`bfgs`].
    pub hess_inv: Option<Array>,
    /// The last steps of [`lbfgsb`](super::lbfgsb) and the changes of the gradient over them, in
    /// rows, from which it knows the Hessian.
    pub corrections: Option<(Array, Array)>,
    /// The corners of the last simplex of [`nelder_mead`], and the function there.
    pub simplex: Option<(Array, Array)>,
    /// The last directions of [`powell`](super::powell), in rows.
    pub directions: Option<Array>,
    /// The Hessian there, from [`trust_region`](super::trust_region) with a matrix.
    pub hess: Option<Array>,
    /// Iterations done.
    pub nit: usize,
    /// Calls of the function, those for finite differences included.
    pub nfev: usize,
    /// How often the gradient was computed.
    pub njev: usize,
    /// How often [`newton_cg`](super::newton_cg) computed the Hessian, or a product with it.
    pub nhev: usize,
    /// How it ended.
    pub status: Status,
}

/// How [`nelder_mead`] works.
#[derive(Clone, Debug)]
pub struct NelderMead {
    /// The error allowed in `x`.
    pub xatol: f64,
    /// The error allowed in the function.
    pub fatol: f64,
    /// The most iterations; 200 for each variable if neither limit is given.
    pub maxiter: Option<usize>,
    /// The most calls of the function.
    pub maxfev: Option<usize>,
    /// Adapt the steps to the number of variables, which helps if there are many.
    pub adaptive: bool,
    /// The simplex to start from, `(n + 1, n)`.
    pub simplex: Option<Array>,
    /// Bounds on the variables.
    pub bounds: Option<Bounds>,
}

impl Default for NelderMead {
    fn default() -> Self {
        NelderMead {
            xatol: 1e-4,
            fatol: 1e-4,
            maxiter: None,
            maxfev: None,
            adaptive: false,
            simplex: None,
            bounds: None,
        }
    }
}

/// The function of a search without derivatives, which gives `None` once it was called often
/// enough.
pub(super) struct Limited<'a> {
    pub f: ScalarFn<'a>,
    pub calls: usize,
    pub most: usize,
}

impl Limited<'_> {
    pub fn at(&mut self, x: &[f64]) -> Result<Option<f64>> {
        if self.calls >= self.most {
            return Ok(None);
        }
        self.calls += 1;
        (self.f)(&array(x)).map(Some)
    }
}

/// `minimize(method="nelder-mead")`: the simplex search, which uses no derivatives.
pub fn nelder_mead(
    f: ScalarFn<'_>,
    x0: &Array,
    options: NelderMead,
    mut callback: Option<Callback<'_>>,
) -> Result<Minimum> {
    let mut x0 = elements(x0)?;
    let n = x0.len();
    let limit = |x: Vec<f64>| match &options.bounds {
        Some(b) => {
            let mut x = x;
            b.clip(&mut x);
            x
        }
        None => x,
    };
    if let Some(b) = &options.bounds {
        b.check(n)?;
        b.clip(&mut x0);
    }
    let (chi, psi, sigma) = if options.adaptive {
        let d = n as f64;
        (1.0 + 2.0 / d, 0.75 - 1.0 / (2.0 * d), 1.0 - 1.0 / d)
    } else {
        (2.0, 0.5, 0.5)
    };
    let mut corners: Vec<(Vec<f64>, f64)> = match &options.simplex {
        Some(s) => {
            if s.shape() != [n + 1, n] {
                return Err(value(
                    "`initial_simplex` should be an array of shape (N+1,N)",
                ));
            }
            let s = elements(s)?;
            (0..=n)
                .map(|i| (s[i * n..][..n].to_vec(), f64::INFINITY))
                .collect()
        }
        None => {
            let mut s = vec![(x0.clone(), f64::INFINITY)];
            for k in 0..n {
                let mut y = x0.clone();
                y[k] = if y[k] != 0.0 {
                    (1.0 + 0.05) * y[k]
                } else {
                    0.00025
                };
                s.push((y, f64::INFINITY));
            }
            s
        }
    };
    if let Some(b) = &options.bounds {
        // Reflect corners above the bounds back inside, so that the simplex is not flat.
        for (x, _) in &mut corners {
            for (x, &u) in x.iter_mut().zip(&b.upper) {
                if *x > u {
                    *x = 2.0 * u - *x;
                }
            }
            b.clip(x);
        }
    }
    let (maxiter, maxfev) = match (options.maxiter, options.maxfev) {
        (None, None) => (n * 200, n * 200),
        (i, f) => (i.unwrap_or(usize::MAX), f.unwrap_or(usize::MAX)),
    };
    let mut f = Limited {
        f,
        calls: 0,
        most: maxfev,
    };
    for (x, y) in &mut corners {
        match f.at(x)? {
            Some(v) => *y = v,
            None => break,
        }
    }
    let sort = |c: &mut Vec<(Vec<f64>, f64)>| {
        c.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(a.1.is_nan().cmp(&b.1.is_nan()))
        })
    };
    sort(&mut corners);
    let mut iterations = 1;
    let mut stopped = false;
    while f.calls < maxfev && iterations < maxiter {
        let (best, rest) = corners.split_first().expect("n + 1 corners");
        let small = rest.iter().all(|(x, _)| {
            let mut pairs = x.iter().zip(&best.0);
            pairs.all(|(x, b)| (x - b).abs() <= options.xatol)
        });
        let flat = rest
            .iter()
            .all(|(_, y)| (best.1 - y).abs() <= options.fatol);
        if small && flat {
            break;
        }
        if turn(&mut f, &mut corners, [chi, psi, sigma], &limit)?.is_some() {
            iterations += 1;
        }
        sort(&mut corners);
        if let Some(c) = &mut callback
            && c(&array(&corners[0].0), corners[0].1)?
        {
            stopped = true;
            break;
        }
    }
    let status = if stopped {
        Status::Stopped
    } else if f.calls >= maxfev {
        Status::MaxEvaluations
    } else if iterations >= maxiter {
        Status::MaxIterations
    } else {
        Status::Converged
    };
    let values: Vec<f64> = corners.iter().map(|c| c.1).collect();
    let points: Vec<f64> = corners.iter().flat_map(|c| c.0.clone()).collect();
    Ok(Minimum {
        x: array(&corners[0].0),
        fun: values[0],
        jac: None,
        hess_inv: None,
        corrections: None,
        simplex: Some((Array::from_vec(points, &[n + 1, n])?, array(&values))),
        directions: None,
        hess: None,
        nit: iterations,
        nfev: f.calls,
        njev: 0,
        nhev: 0,
        status,
    })
}

/// One step of the simplex; `None` if the calls ran out on the way.
fn turn(
    f: &mut Limited<'_>,
    corners: &mut [(Vec<f64>, f64)],
    [chi, psi, sigma]: [f64; 3],
    limit: &dyn Fn(Vec<f64>) -> Vec<f64>,
) -> Result<Option<()>> {
    let n = corners.len() - 1;
    let mut mean = vec![0.0; n];
    for (x, _) in &corners[..n] {
        for (m, x) in mean.iter_mut().zip(x) {
            *m += x;
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }
    // `a * mean + b * worst`
    let worst = corners[n].clone();
    let point = |a: f64, b: f64| {
        limit(
            mean.iter()
                .zip(&worst.0)
                .map(|(m, w)| a * m + b * w)
                .collect(),
        )
    };
    macro_rules! at {
        ($x:expr) => {
            match f.at($x)? {
                Some(y) => y,
                None => return Ok(None),
            }
        };
    }
    let xr = point(2.0, -1.0);
    let fr = at!(&xr);
    if fr < corners[0].1 {
        let xe = point(1.0 + chi, -chi);
        let fe = at!(&xe);
        corners[n] = if fe < fr { (xe, fe) } else { (xr, fr) };
        return Ok(Some(()));
    }
    // With one variable, the best corner is also the second worst.
    if fr < corners[n.max(1) - 1].1 {
        corners[n] = (xr, fr);
        return Ok(Some(()));
    }
    let (xc, limit_f) = if fr < worst.1 {
        (point(1.0 + psi, -psi), fr)
    } else {
        (point(1.0 - psi, psi), worst.1)
    };
    let fc = at!(&xc);
    if fc < limit_f || (fr < worst.1 && fc == fr) {
        corners[n] = (xc, fc);
        return Ok(Some(()));
    }
    let best = corners[0].0.clone();
    for corner in &mut corners[1..] {
        let x = best.iter().zip(&corner.0).map(|(b, x)| b + sigma * (x - b));
        corner.0 = limit(x.collect());
        corner.1 = at!(&corner.0);
    }
    Ok(Some(()))
}

/// How [`bfgs`] and [`cg`] work.
#[derive(Clone, Debug)]
pub struct QuasiNewton {
    /// The norm of the gradient at which to stop.
    pub gtol: f64,
    /// Which norm: infinity for the largest element, 2 for the Euclidean norm.
    pub norm: f64,
    /// The most iterations; 200 for each variable by default.
    pub maxiter: Option<usize>,
    /// How much of the decrease that the gradient promises a step must achieve.
    pub c1: f64,
    /// By how much a step must flatten the slope. SciPy's default is 0.9 for [`bfgs`] and 0.4 for
    /// [`cg`], which `None` stands for.
    pub c2: Option<f64>,
    /// [`bfgs`]: stop at steps of less than this part of `x`.
    pub xrtol: f64,
    /// [`bfgs`]: the first inverse of the Hessian, `(n, n)`; the identity by default.
    pub hess_inv: Option<Array>,
}

impl Default for QuasiNewton {
    fn default() -> Self {
        QuasiNewton {
            gtol: 1e-5,
            norm: f64::INFINITY,
            maxiter: None,
            c1: 1e-4,
            c2: None,
            xrtol: 0.0,
            hess_inv: None,
        }
    }
}

impl QuasiNewton {
    fn wolfe(&self, c2: f64) -> Result<[f64; 2]> {
        let (c1, c2) = (self.c1, self.c2.unwrap_or(c2));
        match 0.0 < c1 && c1 < c2 && c2 < 1.0 {
            true => Ok([c1, c2]),
            false => Err(value("'c1' and 'c2' do not satisfy'0 < c1 < c2 < 1'.")),
        }
    }
}

/// `minimize(method="bfgs")`: the quasi-Newton method of Broyden, Fletcher, Goldfarb and Shanno.
pub fn bfgs(
    f: ScalarFn<'_>,
    x0: &Array,
    gradient: Derivative<'_>,
    options: QuasiNewton,
    mut callback: Option<Callback<'_>>,
) -> Result<Minimum> {
    let mut x = elements(x0)?;
    let n = x.len();
    let [c1, c2] = options.wolfe(0.9)?;
    let maxiter = options.maxiter.unwrap_or(n * 200);
    // Symmetric, row by row.
    let mut h = match &options.hess_inv {
        Some(h) if h.shape() != [n, n] => {
            return Err(value(
                "'hess_inv0' must have a row and a column for each variable.",
            ));
        }
        Some(h) => {
            super::super::linalg::cholesky(h, true)
                .map_err(|_| value("'hess_inv0' matrix isn't positive definite."))?;
            elements(h)?
        }
        None => (0..n * n)
            .map(|i| f64::from(u8::from(i % (n + 1) == 0)))
            .collect(),
    };
    let mut o = Objective::new(f, gradient, Bounds::none(n));
    let mut fx = o.value(&x)?;
    let mut g = o.gradient(&x)?;
    let mut before = fx + norm(&g) / 2.0;
    let mut size = norm_of(&g, options.norm);
    let (mut nit, mut status) = (0, None);
    while size > options.gtol && nit < maxiter {
        let p: Vec<f64> = h.chunks_exact(n).map(|row| -dot(row, &g)).collect();
        let line = Line {
            x: &x,
            p: &p,
            g: &g,
            f: fx,
            before,
            c1,
            c2,
            steps: [1e-100, 1e100],
        };
        let Some(s) = search(&mut o, &line, &mut |_, _, _| true)? else {
            status = Some(Status::PrecisionLoss);
            break;
        };
        let sk: Vec<f64> = p.iter().map(|p| s.alpha * p).collect();
        x = step(&x, 1.0, &sk);
        (before, fx) = (fx, s.f);
        let new = match s.g {
            Some(g) => g,
            None => o.gradient(&x)?,
        };
        let yk = step(&new, -1.0, &g);
        g = new;
        nit += 1;
        if let Some(c) = &mut callback
            && c(&array(&x), fx)?
        {
            status = Some(Status::Stopped);
            break;
        }
        size = norm_of(&g, options.norm);
        if size <= options.gtol || s.alpha * norm(&p) <= options.xrtol * (options.xrtol + norm(&x))
        {
            break;
        }
        if !fx.is_finite() {
            status = Some(Status::PrecisionLoss);
            break;
        }
        let ys = dot(&yk, &sk);
        let rho = if ys == 0.0 { 1000.0 } else { 1.0 / ys };
        // (I - rho s y') H (I - rho y s') + rho s s', one factor at a time: multiplied out, the terms
        // cancel, and nothing right is left if the new matrix is much smaller than the old one.
        let mut yh = vec![0.0; n];
        for (row, y) in h.chunks_exact_mut(n).zip(&yk) {
            let hy = dot(row, &yk);
            for ((h, s), yh) in row.iter_mut().zip(&sk).zip(&mut yh) {
                *h -= hy * s * rho;
                *yh += y * *h;
            }
        }
        for (row, s) in h.chunks_exact_mut(n).zip(&sk) {
            for ((h, t), yh) in row.iter_mut().zip(&sk).zip(&yh) {
                *h += rho * s * t - s * yh * rho;
            }
        }
        for i in 0..n {
            for j in 0..i {
                h[i * n + j] = h[j * n + i]; // rounding is not symmetric
            }
        }
    }
    let status = finish(status, nit >= maxiter, size, fx, &x);
    Ok(Minimum {
        x: array(&x),
        fun: fx,
        jac: Some(array(&g)),
        hess_inv: Some(Array::from_vec(h, &[n, n])?),
        corrections: None,
        simplex: None,
        directions: None,
        hess: None,
        nit,
        nfev: o.nfev,
        njev: o.njev,
        nhev: 0,
        status,
    })
}

fn finish(status: Option<Status>, all: bool, size: f64, fx: f64, x: &[f64]) -> Status {
    match status {
        Some(s) => s,
        None if all => Status::MaxIterations,
        None if size.is_nan() || fx.is_nan() || x.iter().any(|x| x.is_nan()) => Status::NotANumber,
        None => Status::Converged,
    }
}

/// `minimize(method="cg")`: nonlinear conjugate gradients by Polak and Ribière.
pub fn cg(
    f: ScalarFn<'_>,
    x0: &Array,
    gradient: Derivative<'_>,
    options: QuasiNewton,
    mut callback: Option<Callback<'_>>,
) -> Result<Minimum> {
    let mut x = elements(x0)?;
    let n = x.len();
    let [c1, c2] = options.wolfe(0.4)?;
    let maxiter = options.maxiter.unwrap_or(n * 200);
    let mut o = Objective::new(f, gradient, Bounds::none(n));
    let mut fx = o.value(&x)?;
    let mut g = o.gradient(&x)?;
    let mut before = fx + norm(&g) / 2.0;
    let mut p: Vec<f64> = g.iter().map(|g| -g).collect();
    let mut size = norm_of(&g, options.norm);
    let (mut nit, mut status) = (0, None);
    while size > options.gtol && nit < maxiter {
        let delta = dot(&g, &g);
        let next = |new: &[f64]| {
            let beta = (dot(&step(new, -1.0, &g), new) / delta).max(0.0);
            let p: Vec<f64> = new.iter().zip(&p).map(|(g, p)| -g + beta * p).collect();
            p
        };
        // Steps must lead to a direction of descent.
        let mut accept = |_: f64, _: &[f64], new: &[f64]| {
            norm_of(new, options.norm) <= options.gtol
                || dot(&next(new), new) <= -0.01 * dot(new, new)
        };
        let line = Line {
            x: &x,
            p: &p,
            g: &g,
            f: fx,
            before,
            c1,
            c2,
            steps: [1e-100, 1e100],
        };
        let Some(s) = search(&mut o, &line, &mut accept)? else {
            status = Some(Status::PrecisionLoss);
            break;
        };
        let at = step(&x, s.alpha, &p);
        let new = match s.g {
            Some(g) => g,
            None => o.gradient(&at)?,
        };
        let direction = next(&new);
        (before, fx) = (fx, s.f);
        (x, p, g) = (at, direction, new);
        size = norm_of(&g, options.norm);
        nit += 1;
        if let Some(c) = &mut callback
            && c(&array(&x), fx)?
        {
            status = Some(Status::Stopped);
            break;
        }
    }
    let status = finish(status, nit >= maxiter, size, fx, &x);
    Ok(Minimum {
        x: array(&x),
        fun: fx,
        jac: Some(array(&g)),
        hess_inv: None,
        corrections: None,
        simplex: None,
        directions: None,
        hess: None,
        nit,
        nfev: o.nfev,
        njev: o.njev,
        nhev: 0,
        status,
    })
}
