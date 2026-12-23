//! Minimization with equality and inequality constraints by sequential least squares, after Kraft,
//! "A software package for sequential quadratic programming" (1988), and for the subproblems Lawson
//! and Hanson, "Solving Least Squares Problems" (1974), chapter 23.

use faer::Mat;
use numers::{Array, Result};

use super::diff::{Derivative, Objective, System};
use super::levenberg::Reflectors;
use super::nnls;
use super::vector::{apply, apply_transpose, array, dot, elements, norm, step, value};
use super::{Bounds, Callback, ScalarFn, VectorFn};

/// A constraint: all values of a function are 0, or none of them is negative.
pub struct Constraint<'a> {
    /// Whether the values must be 0.
    pub equality: bool,
    /// The function.
    pub fun: VectorFn<'a>,
    /// Its Jacobian.
    pub jacobian: Derivative<'a>,
}

/// How [`slsqp`] works.
#[derive(Clone, Debug)]
pub struct SequentialOptions {
    /// Stop when the function, the step or the violation of the constraints is this small.
    pub ftol: f64,
    /// The most iterations.
    pub maxiter: usize,
    /// Bounds on the variables, which hold at every call of the functions.
    pub bounds: Option<Bounds>,
}

impl Default for SequentialOptions {
    fn default() -> Self {
        SequentialOptions {
            ftol: 1e-6,
            maxiter: 100,
            bounds: None,
        }
    }
}

/// How [`slsqp`] ended. The numbers are SciPy's `status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequentialStatus {
    /// At a minimum, as exactly as asked for.
    Converged = 0,
    /// The callback stopped it.
    Stopped = 1,
    /// There are more equality constraints than variables.
    TooManyEqualities = 2,
    /// A subproblem took too many iterations.
    SubproblemLimit = 3,
    /// No point satisfies the constraints, as far as their slopes tell.
    Incompatible = 4,
    /// The approximation of the Hessian became singular.
    SingularHessian = 5,
    /// The slopes of the equality constraints depend on each other.
    SingularConstraints = 6,
    /// No direction leads down.
    NoDescent = 8,
    /// The most iterations were done.
    MaxIterations = 9,
}

/// The result of [`slsqp`].
#[derive(Clone, Debug)]
pub struct Sequential {
    /// The point.
    pub x: Array,
    /// The function there.
    pub fun: f64,
    /// The gradient there.
    pub jac: Array,
    /// The Lagrange multipliers of the constraints, those of the equalities first.
    pub multipliers: Array,
    /// Iterations done.
    pub nit: usize,
    /// Calls of the function, those for finite differences included.
    pub nfev: usize,
    /// How often the gradient was computed.
    pub njev: usize,
    /// How it ended.
    pub status: SequentialStatus,
}

/// `L D L'` for a unit lower triangular `L`: the approximation of the Hessian of the Lagrangian.
struct Hessian {
    l: Mat<f64>,
    d: Vec<f64>,
}

impl Hessian {
    fn identity(n: usize) -> Self {
        Hessian {
            l: Mat::from_fn(n, n, |i, j| f64::from(u8::from(i == j))),
            d: vec![1.0; n],
        }
    }

    fn times(&self, x: &[f64]) -> Vec<f64> {
        let lx = apply_transpose(&self.l, x);
        let dlx: Vec<f64> = lx.iter().zip(&self.d).map(|(x, d)| x * d).collect();
        apply(&self.l, &dlx)
    }

    /// Adds `sigma z z'`, by the composite t-method of Fletcher and Powell (1974).
    fn add(&mut self, mut z: Vec<f64>, sigma: f64) {
        if sigma == 0.0 {
            return;
        }
        let n = self.d.len();
        let mut t = 1.0 / sigma;
        let mut w = vec![0.0; n];
        if sigma < 0.0 {
            // The values of t from the end on, which keep the factors positive.
            w.clone_from(&z);
            for i in 0..n {
                let v = w[i];
                t += v * v / self.d[i];
                for (w, l) in w[i + 1..].iter_mut().zip(&self.l.col_as_slice(i)[i + 1..]) {
                    *w -= v * l;
                }
            }
            if t >= 0.0 {
                t = f64::EPSILON / sigma;
            }
            for i in (0..n).rev() {
                let u = w[i];
                w[i] = t;
                t -= u * u / self.d[i];
            }
        }
        for i in 0..n {
            let v = z[i];
            let delta = v / self.d[i];
            let next = if sigma < 0.0 { w[i] } else { t + delta * v };
            let alpha = next / t;
            self.d[i] *= alpha;
            let beta = delta / next;
            let col = &mut self.l.col_as_slice_mut(i)[i + 1..];
            for (l, z) in col.iter_mut().zip(&mut z[i + 1..]) {
                if alpha > 4.0 {
                    let u = *l;
                    *l = t / next * u + beta * *z;
                    *z -= v * u;
                } else {
                    *z -= v * *l;
                    *l += beta * *z;
                }
            }
            t = next;
        }
    }
}

/// Why a subproblem has no solution.
type Failure = SequentialStatus;

/// The shortest `x` with `g x >= h` (`LDP`), and the multipliers.
fn least_distance(g: &Mat<f64>, h: &[f64]) -> std::result::Result<(Vec<f64>, Vec<f64>), Failure> {
    let (m, n) = (g.nrows(), g.ncols());
    if m == 0 {
        return Ok((vec![0.0; n], Vec::new()));
    }
    let e = Mat::from_fn(n + 1, m, |i, j| if i < n { g[(j, i)] } else { h[j] });
    let mut f = vec![0.0; n + 1];
    f[n] = 1.0;
    let r = nnls::solve(e, f, 3 * m.max(n));
    if !r.converged {
        return Err(Failure::SubproblemLimit);
    }
    // 1 - h'u is the square of the residual, which has more digits if it is small.
    let left = r.residual * r.residual;
    if 1.0 + left == 1.0 || 1.0 - dot(h, &r.x) <= 0.0 {
        return Err(Failure::Incompatible);
    }
    // Few digits are left for a long x. The rows that hold with equality are exact: solve again
    // with them alone, for the shortest x = g' u.
    let at: Vec<usize> = (0..m).filter(|&i| r.x[i] > 0.0).collect();
    if at.len() <= n {
        let k = at.len();
        let qr = Reflectors::new(Mat::from_fn(n, k, |i, j| g[(at[j], i)]), false);
        let triangle = qr.triangle(k);
        if !singular(&triangle) {
            let mut x: Vec<f64> = at.iter().map(|&i| h[i]).collect();
            forward(&triangle, &mut x);
            let mut held = x.clone();
            back(&triangle, &mut held);
            if held.iter().all(|&u| u > 0.0) {
                let mut u = vec![0.0; m];
                for (&i, held) in at.iter().zip(held) {
                    u[i] = held;
                }
                x.resize(n, 0.0);
                qr.turn_back(&mut x);
                return Ok((x, u));
            }
        }
    }
    let u: Vec<f64> = r.x.iter().map(|x| x / left).collect();
    Ok((apply_transpose(g, &u), u))
}

/// Solves `r x = b` for an upper triangular `r`.
fn back(r: &Mat<f64>, b: &mut [f64]) {
    for i in (0..b.len()).rev() {
        b[i] /= r[(i, i)];
        let t = b[i];
        for (b, r) in b[..i].iter_mut().zip(r.col_as_slice(i)) {
            *b -= r * t;
        }
    }
}

/// Solves `r' x = b` for an upper triangular `r`.
fn forward(r: &Mat<f64>, b: &mut [f64]) {
    for i in 0..b.len() {
        let sum = dot(&r.col_as_slice(i)[..i], &b[..i]);
        b[i] = (b[i] - sum) / r[(i, i)];
    }
}

/// Whether a factor has a diagonal element that is 0 but for rounding.
fn singular(r: &Mat<f64>) -> bool {
    (0..r.ncols()).any(|i| r[(i, i)].abs() < f64::EPSILON)
}

/// The matrix times the orthogonal matrix of `qr` from the right.
fn turned(a: &Mat<f64>, qr: &Reflectors) -> Mat<f64> {
    let mut rows = Mat::from_fn(a.ncols(), a.nrows(), |i, j| a[(j, i)]);
    for j in 0..rows.ncols() {
        qr.turn(rows.col_as_slice_mut(j));
    }
    rows.transpose().to_owned()
}

/// The `x` that minimizes the norm of `e x - f` with `c x = d` and `g x >= h` (`LSEI`), and the
/// multipliers of both.
fn constrained(
    e: &Mat<f64>,
    f: &[f64],
    c: &Mat<f64>,
    d: &[f64],
    g: &Mat<f64>,
    h: &[f64],
) -> std::result::Result<(Vec<f64>, Vec<f64>), Failure> {
    let (n, k) = (e.ncols(), d.len());
    if k > n {
        return Err(Failure::TooManyEqualities);
    }
    // In the coordinates in which the equalities fix the first k.
    let basis = Reflectors::new(c.transpose().to_owned(), false);
    let fixed = basis.triangle(k);
    if singular(&fixed) {
        return Err(Failure::SingularConstraints);
    }
    let mut first = d.to_vec();
    forward(&fixed, &mut first);
    let (eq, gq) = (turned(e, &basis), turned(g, &basis));
    let known = |a: &Mat<f64>| {
        let mut y = first.clone();
        y.resize(n, 0.0);
        apply(a, &y)
    };
    let f2 = step(f, -1.0, &known(&eq));
    let h2 = step(h, -1.0, &known(&gq));
    let free = n - k;
    let rest = |a: &Mat<f64>| Mat::from_fn(a.nrows(), free, |i, j| a[(i, k + j)]);
    let (e2, g2) = (rest(&eq), rest(&gq));
    // With e2 = q r and z = r y - q' f2, the norm to minimize is that of z.
    let qr = Reflectors::new(e2, false);
    let r = qr.triangle(free);
    if singular(&r) {
        return Err(Failure::SingularHessian);
    }
    let mut qf = f2;
    qr.turn(&mut qf);
    qf.truncate(free);
    let mut gr = Mat::from_fn(free, g2.nrows(), |i, j| g2[(j, i)]);
    for j in 0..gr.ncols() {
        forward(&r, gr.col_as_slice_mut(j));
    }
    let h3: Vec<f64> = (0..h.len())
        .map(|j| h2[j] - dot(gr.col_as_slice(j), &qf))
        .collect();
    let (z, u) = least_distance(&gr.transpose().to_owned(), &h3)?;
    let mut y = step(&z, 1.0, &qf);
    back(&r, &mut y);
    let mut x = first;
    x.extend(y);
    // e' (e x - f) = c' v + g' u gives the multipliers v of the equalities.
    let left = step(&apply(&eq, &x), -1.0, f);
    let mut v = step(
        &apply_transpose(&eq, &left),
        -1.0,
        &apply_transpose(&gq, &u),
    );
    v.truncate(k);
    back(&fixed, &mut v);
    basis.turn_back(&mut x);
    v.extend(u);
    Ok((x, v))
}

/// The quadratic model with the constraints on their slopes.
struct Subproblem<'p> {
    hessian: &'p Hessian,
    g: &'p [f64],
    a: &'p Mat<f64>,
    c: &'p [f64],
    equalities: usize,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl Subproblem<'_> {
    /// The step to the minimum of the model and the multipliers of the constraints. With `slack`,
    /// there is one more variable between 0 and 1 that costs that much, and by which every
    /// violated constraint may be missed; it is returned too.
    fn solve(&self, slack: Option<f64>) -> std::result::Result<(Vec<f64>, Vec<f64>, f64), Failure> {
        let (n, m) = (self.g.len(), self.c.len());
        let all = n + usize::from(slack.is_some());
        // The model is the square of the norm of sqrt(D) L' s + (L sqrt(D))^-1 g.
        let root: Vec<f64> = self.hessian.d.iter().map(|d| d.sqrt()).collect();
        let e = Mat::from_fn(all, all, |i, j| match (i < n, j < n) {
            (true, true) => root[i] * self.hessian.l[(j, i)],
            (false, false) => slack.unwrap_or(0.0),
            _ => 0.0,
        });
        let mut f: Vec<f64> = self.g.iter().map(|g| -g).collect();
        for i in 0..n {
            let t = f[i];
            for (f, l) in f[i + 1..]
                .iter_mut()
                .zip(&self.hessian.l.col_as_slice(i)[i + 1..])
            {
                *f -= l * t;
            }
            f[i] /= root[i];
        }
        f.resize(all, 0.0);
        let row = |i: usize, j: usize| {
            if j < n {
                self.a[(i, j)]
            } else if i < self.equalities {
                -self.c[i]
            } else {
                (-self.c[i]).max(0.0)
            }
        };
        let k = self.equalities;
        let c = Mat::from_fn(k, all, row);
        let d: Vec<f64> = self.c[..k].iter().map(|c| -c).collect();
        let (mut lower, mut upper) = (self.lower.clone(), self.upper.clone());
        if slack.is_some() {
            lower.push(0.0);
            upper.push(1.0);
        }
        // Bounds as inequalities: the variable, the sign and the limit.
        let sides = (0..all)
            .filter(|&j| lower[j].is_finite())
            .map(|j| (j, 1.0, lower[j]));
        let others = (0..all)
            .filter(|&j| upper[j].is_finite())
            .map(|j| (j, -1.0, -upper[j]));
        let bounds: Vec<(usize, f64, f64)> = sides.chain(others).collect();
        let g = Mat::from_fn(m - k + bounds.len(), all, |i, j| {
            match i.checked_sub(m - k) {
                None => row(k + i, j),
                Some(b) if bounds[b].0 == j => bounds[b].1,
                Some(_) => 0.0,
            }
        });
        let h: Vec<f64> = self.c[k..]
            .iter()
            .map(|c| -c)
            .chain(bounds.iter().map(|b| b.2))
            .collect();
        let (mut x, mut multipliers) = constrained(&e, &f, &c, &d, &g, &h)?;
        for ((x, l), u) in x.iter_mut().zip(&lower).zip(&upper) {
            *x = x.max(*l).min(*u);
        }
        multipliers.truncate(m);
        let missed = if slack.is_some() {
            x.pop().unwrap_or(0.0)
        } else {
            0.0
        };
        Ok((x, multipliers, missed))
    }
}

/// The constraints with what is known of them.
struct Constraints<'f, 'j> {
    systems: Vec<System<'f, 'j>>,
    equalities: usize,
}

impl Constraints<'_, '_> {
    fn values(&mut self, x: &[f64]) -> Result<Vec<Vec<f64>>> {
        self.systems.iter_mut().map(|s| s.value(x)).collect()
    }

    /// The Jacobian of all, where they are `c`.
    fn jacobian(&mut self, x: &[f64], c: &[Vec<f64>]) -> Result<Mat<f64>> {
        let rows = c.iter().map(Vec::len).sum();
        let mut out = Mat::zeros(rows, x.len());
        let mut from = 0;
        for (s, c) in self.systems.iter_mut().zip(c) {
            let j = s.jacobian(x, c)?;
            for col in 0..x.len() {
                out.col_as_slice_mut(col)[from..from + c.len()]
                    .copy_from_slice(j.col_as_slice(col));
            }
            from += c.len();
        }
        Ok(out)
    }
}

/// How much each constraint is missed by.
fn missed(c: &[f64], equalities: usize) -> impl Iterator<Item = f64> {
    c.iter().enumerate().map(move |(i, &c)| {
        if i < equalities {
            c.abs()
        } else {
            (-c).max(0.0)
        }
    })
}

/// `minimize(method="slsqp")`: the minimum of a smooth function with smooth constraints.
pub fn slsqp<'c>(
    f: ScalarFn<'_>,
    x0: &Array,
    gradient: Derivative<'_>,
    constraints: Vec<Constraint<'c>>,
    options: SequentialOptions,
    mut callback: Option<Callback<'_>>,
) -> Result<Sequential> {
    let mut x = elements(x0)?;
    let n = x.len();
    let b = options.bounds.clone().unwrap_or_else(|| Bounds::none(n));
    b.check(n)?;
    b.clip(&mut x);
    let (acc, loose) = (options.ftol.abs(), 10.0 * options.ftol.abs());
    let (equal, unequal): (Vec<_>, Vec<_>) = constraints.into_iter().partition(|c| c.equality);
    let first = equal.len();
    let mut con = Constraints {
        systems: equal
            .into_iter()
            .chain(unequal)
            .map(|c| System::new(c.fun, c.jacobian, b.clone()))
            .collect(),
        equalities: 0,
    };
    let mut parts = con.values(&x)?;
    con.equalities = parts[..first].iter().map(Vec::len).sum();
    let equalities = con.equalities;
    let sizes: Vec<usize> = parts.iter().map(Vec::len).collect();
    let mut o = Objective::new(f, gradient, b.clone());
    let mut fx = o.value(&x)?;
    let mut g = o.gradient(&x)?;
    let mut a = con.jacobian(&x, &parts)?;
    let mut c = parts.concat();
    let m = c.len();
    let mut multipliers = vec![0.0; m];
    // The weights of the constraints in the function that the line search follows.
    let mut mu = vec![0.0f64; m];
    let mut h = Hessian::identity(n);
    let (mut nit, mut resets) = (0, 1);
    // The point of the last step, for when no direction leads down any more.
    let mut last = (fx, 0.0);
    let penalty = |mu: &[f64], c: &[f64]| -> f64 {
        missed(c, equalities).zip(mu).map(|(c, mu)| mu * c).sum()
    };
    let status = if equalities > n {
        nit = 1; // as SciPy counts
        SequentialStatus::TooManyEqualities
    } else {
        'main: loop {
            nit += 1;
            if nit > options.maxiter {
                nit = options.maxiter;
                break SequentialStatus::MaxIterations;
            }
            let problem = Subproblem {
                hessian: &h,
                g: &g,
                a: &a,
                c: &c,
                equalities,
                lower: step(&b.lower, -1.0, &x),
                upper: step(&b.upper, -1.0, &x),
            };
            let mut solved = problem.solve(None);
            let incompatible = match &solved {
                Err(Failure::Incompatible) => true,
                Err(Failure::SingularConstraints) => equalities == n,
                _ => false,
            };
            if incompatible {
                // Allow the constraints to be missed, at a price that rises.
                let mut price = 100.0;
                for _ in 0..6 {
                    solved = problem.solve(Some(price));
                    if !matches!(solved, Err(Failure::Incompatible)) {
                        break;
                    }
                    price *= 10.0;
                }
            }
            let (s, r, slack) = match solved {
                Ok(s) => s,
                Err(e) => break e,
            };
            multipliers.clone_from(&r);
            let old = step(&g, -1.0, &apply_transpose(&a, &r));
            let slope = dot(&g, &s);
            let violation: f64 = missed(&c, equalities).sum();
            let mut change = slope.abs();
            for ((mu, r), c) in mu.iter_mut().zip(&r).zip(&c) {
                *mu = r.abs().max((*mu + r.abs()) / 2.0);
                change += r.abs() * c.abs();
            }
            if change < acc && violation < acc && !incompatible && !fx.is_nan() {
                if let Some(c) = &mut callback
                    && c(&array(&x), fx)?
                {
                    break SequentialStatus::Stopped;
                }
                break SequentialStatus::Converged;
            }
            let missing = penalty(&mu, &c);
            let mut expected = slope - missing * (1.0 - slack);
            if expected >= 0.0 {
                // Start again with the identity, unless that was tried too often.
                resets += 1;
                if resets > 5 {
                    let (before, length) = last;
                    let near = (fx - before).abs() < loose || length < loose;
                    break match near && violation < loose && !incompatible && !fx.is_nan() {
                        true => SequentialStatus::Converged,
                        false => SequentialStatus::NoDescent,
                    };
                }
                h = Hessian::identity(n);
                continue;
            }
            // Shorten the step until the function with the penalties decreases enough.
            let (from, before, merit) = (x.clone(), fx, fx + missing);
            let mut s = s;
            let mut tries = 0;
            let mut alpha = 1.0;
            loop {
                tries += 1;
                expected *= alpha;
                s.iter_mut().for_each(|s| *s *= alpha);
                x = step(&from, 1.0, &s);
                b.clip(&mut x);
                fx = o.value(&x)?;
                parts = con.values(&x)?;
                if parts.iter().map(Vec::len).ne(sizes.iter().copied()) {
                    return Err(value("A constraint gives results of different sizes."));
                }
                c = parts.concat();
                if tries == 1
                    && let Some(c) = &mut callback
                    && c(&array(&x), fx)?
                {
                    break 'main SequentialStatus::Stopped;
                }
                let gained = fx + penalty(&mu, &c) - merit;
                if gained <= expected / 10.0 || tries > 10 {
                    break;
                }
                alpha = (expected / (2.0 * (expected - gained))).max(0.1);
            }
            let violation: f64 = missed(&c, equalities).sum();
            let length = norm(&s);
            last = (before, length);
            if ((fx - before).abs() < acc || length < acc)
                && violation < acc
                && !incompatible
                && !fx.is_nan()
            {
                break SequentialStatus::Converged;
            }
            g = o.gradient(&x)?;
            a = con.jacobian(&x, &parts)?;
            // The BFGS update, of the change of the gradient of the Lagrangian, moved towards the
            // old Hessian where the curvature is not positive (Powell).
            let mut u = step(&step(&g, -1.0, &apply_transpose(&a, &r)), -1.0, &old);
            let v = h.times(&s);
            let (mut su, sv) = (dot(&s, &u), dot(&s, &v));
            if su < 0.2 * sv {
                let t = (sv - 0.2 * sv) / (sv - su);
                su = 0.2 * sv;
                u = u
                    .iter()
                    .zip(&v)
                    .map(|(u, v)| t * u + (1.0 - t) * v)
                    .collect();
            }
            if su == 0.0 || sv == 0.0 {
                resets += 1;
                h = Hessian::identity(n);
                continue;
            }
            h.add(u, 1.0 / su);
            h.add(v, -1.0 / sv);
        }
    };
    Ok(Sequential {
        x: array(&x),
        fun: fx,
        jac: array(&g),
        multipliers: array(&multipliers),
        nit,
        nfev: o.nfev,
        njev: o.njev,
        status,
    })
}
