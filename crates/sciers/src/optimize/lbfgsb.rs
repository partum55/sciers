//! L-BFGS-B: minimization of many variables in a box, after Byrd, Lu, Nocedal and Zhu (1995) and
//! the changes of Morales and Nocedal (2011).

use std::borrow::Cow;

use faer::Mat;
use numers::{Array, Result};

use super::diff::{Derivative, Objective};
use super::linesearch::{Search, Task};
use super::minimize::{Minimum, Status};
use super::vector::{array, dot, elements, norm, step, value};
use super::{Bounds, Callback, ScalarFn};
use crate::linalg::factor::{Lu, Trans};

/// How [`lbfgsb`] works.
#[derive(Clone, Debug)]
pub struct LimitedMemory {
    /// How many steps to remember.
    pub maxcor: usize,
    /// Stop when the function decreases by less than this part of it.
    pub ftol: f64,
    /// Stop when no element of the gradient that points into the box is larger.
    pub gtol: f64,
    /// The most calls of the function.
    pub maxfun: usize,
    /// The most iterations.
    pub maxiter: usize,
    /// The most tries for each step.
    pub maxls: usize,
    /// Bounds on the variables.
    pub bounds: Option<Bounds>,
}

impl Default for LimitedMemory {
    fn default() -> Self {
        LimitedMemory {
            maxcor: 10,
            ftol: 2.220446049250313e-09,
            gtol: 1e-5,
            maxfun: 15000,
            maxiter: 15000,
            maxls: 20,
            bounds: None,
        }
    }
}

/// The approximation `theta I - W M W'` of the Hessian, for `W = [Y, theta S]`.
struct Memory {
    most: usize,
    s: Vec<Vec<f64>>,
    y: Vec<Vec<f64>>,
    /// `S'S`, `S'Y` and `Y'Y`, in rows.
    ss: Vec<Vec<f64>>,
    sy: Vec<Vec<f64>>,
    yy: Vec<Vec<f64>>,
    theta: f64,
    /// Factors of the inverse of `M`.
    inverse: Option<Lu<f64>>,
}

/// The sum of products in eight sums, which a processor adds at once.
fn fast_dot(x: &[f64], y: &[f64]) -> f64 {
    let ((a, x), (b, y)) = (x.as_chunks::<8>(), y.as_chunks::<8>());
    let rest = dot(x, y);
    let mut sums = [0.0; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f64>() + rest
}

/// `x += a * y`
fn add_to(x: &mut [f64], a: f64, y: &[f64]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += a * y;
    }
}

/// A matrix of products with a row and a column more, without the first ones if it is full.
fn grow(m: &mut Vec<Vec<f64>>, full: bool, column: Vec<f64>, row: Vec<f64>) {
    if full {
        m.remove(0);
        m.iter_mut().for_each(|r| {
            r.remove(0);
        });
    }
    for (r, x) in m.iter_mut().zip(column) {
        r.push(x);
    }
    m.push(row);
}

impl Memory {
    fn new(most: usize) -> Self {
        Memory {
            most,
            s: Vec::new(),
            y: Vec::new(),
            ss: Vec::new(),
            sy: Vec::new(),
            yy: Vec::new(),
            theta: 1.0,
            inverse: None,
        }
    }

    fn clear(&mut self) {
        *self = Memory::new(self.most);
    }

    fn len(&self) -> usize {
        self.s.len()
    }

    /// Remembers a step and the change of the gradient over it. False if the numbers no longer
    /// allow for an approximation.
    fn add(&mut self, s: Vec<f64>, y: Vec<f64>) -> bool {
        let full = self.len() == self.most;
        if full {
            self.s.remove(0);
            self.y.remove(0);
        }
        self.s.push(s);
        self.y.push(y);
        let k = self.len();
        let (s, y) = (&self.s[k - 1], &self.y[k - 1]);
        // Only the products with the new step are new.
        let with =
            |v: &[Vec<f64>], x: &[f64]| -> Vec<f64> { v.iter().map(|v| fast_dot(v, x)).collect() };
        let (ss, yy, sy) = (with(&self.s, s), with(&self.y, y), with(&self.y, s));
        let ys = with(&self.s[..k - 1], y);
        self.theta = yy[k - 1] / sy[k - 1];
        grow(&mut self.ss, full, ss.clone(), ss);
        grow(&mut self.yy, full, yy.clone(), yy);
        grow(&mut self.sy, full, ys, sy);
        // [[-D, L'], [L, theta S'S]] with S'Y = L + D + R
        let sy = |i: usize, j: usize| self.sy[i][j];
        let m = Mat::from_fn(2 * k, 2 * k, |i, j| match (i < k, j < k) {
            (true, true) => {
                if i == j {
                    -sy(i, i)
                } else {
                    0.0
                }
            }
            (false, true) => {
                if i - k > j {
                    sy(i - k, j)
                } else {
                    0.0
                }
            }
            (true, false) => {
                if j - k > i {
                    sy(j - k, i)
                } else {
                    0.0
                }
            }
            (false, false) => self.theta * self.ss[i - k][j - k],
        });
        let lu = Lu::new(m.as_ref(), faer::Par::Seq);
        let good = lu.zero_pivot().is_none() && (0..2 * k).all(|i| lu.lu[(i, i)].is_finite());
        self.inverse = Some(lu);
        good
    }

    /// Row `i` of `W`.
    fn row(&self, i: usize) -> Vec<f64> {
        let y = self.y.iter().map(|y| y[i]);
        y.chain(self.s.iter().map(|s| self.theta * s[i])).collect()
    }

    /// `W' v`
    fn project(&self, v: &[f64]) -> Vec<f64> {
        let y = self.y.iter().map(|y| fast_dot(y, v));
        y.chain(self.s.iter().map(|s| self.theta * fast_dot(s, v)))
            .collect()
    }

    /// The rows `at` of the columns of `W`, but those of `S` without `theta`.
    fn columns(&self, at: &[usize]) -> Vec<Cow<'_, [f64]>> {
        let all = self.y.iter().chain(&self.s);
        all.map(|c| match at.len() == c.len() {
            true => Cow::Borrowed(&c[..]),
            false => Cow::Owned(at.iter().map(|&i| c[i]).collect()),
        })
        .collect()
    }

    /// `W'ZZ'W`, from these columns of `Z'W`.
    fn products(&self, columns: &[Cow<'_, [f64]>]) -> Mat<f64> {
        let k = self.len();
        let whole = columns.first().is_some_and(|c| c.len() == self.s[0].len());
        let scale = |i: usize| if i < k { 1.0 } else { self.theta };
        let mut out = Mat::zeros(2 * k, 2 * k);
        for j in 0..2 * k {
            for i in 0..=j {
                let product = match (whole, i < k, j < k) {
                    (false, ..) => fast_dot(&columns[i], &columns[j]),
                    (true, true, true) => self.yy[i][j],
                    (true, true, false) => self.sy[j - k][i],
                    (true, false, _) => self.ss[i - k][j - k],
                };
                out[(i, j)] = scale(i) * scale(j) * product;
                out[(j, i)] = out[(i, j)];
            }
        }
        out
    }

    /// `M v`
    fn middle(&self, v: &[f64]) -> Vec<f64> {
        let Some(inverse) = &self.inverse else {
            return Vec::new();
        };
        let mut x = Mat::from_fn(v.len(), 1, |i, _| v[i]);
        inverse.solve(Trans::No, x.as_mut(), faer::Par::Seq);
        x.col_as_slice(0).to_vec()
    }
}

/// The first minimum of the quadratic model along the projected gradient, `W'(xc - x)` for it, and
/// which variables are not held by a bound there.
fn cauchy_point(x: &[f64], g: &[f64], b: &Bounds, m: &Memory) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let n = x.len();
    let breaks: Vec<f64> = (0..n)
        .map(|i| {
            if g[i] < 0.0 {
                (x[i] - b.upper[i]) / g[i]
            } else if g[i] > 0.0 {
                (x[i] - b.lower[i]) / g[i]
            } else {
                f64::INFINITY
            }
        })
        .collect();
    let mut d: Vec<f64> = (0..n)
        .map(|i| if breaks[i] <= 0.0 { 0.0 } else { -g[i] })
        .collect();
    let mut free: Vec<bool> = breaks.iter().map(|&t| t > 0.0).collect();
    let mut xc = x.to_vec();
    let mut p = m.project(&d);
    let mut c = vec![0.0; p.len()];
    let mut slope = -dot(&d, &d);
    if slope == 0.0 {
        return (xc, c, free);
    }
    let first = -m.theta * slope;
    let mut curve = first - dot(&p, &m.middle(&p));
    let mut best = -slope / curve;
    let mut order: Vec<usize> = (0..n)
        .filter(|&i| breaks[i] > 0.0 && breaks[i].is_finite())
        .collect();
    order.sort_by(|&i, &j| breaks[i].total_cmp(&breaks[j]));
    let mut old = 0.0;
    for i in order {
        let dt = breaks[i] - old;
        if best < dt {
            break;
        }
        // Variable i meets its bound.
        old = breaks[i];
        xc[i] = if d[i] > 0.0 { b.upper[i] } else { b.lower[i] };
        free[i] = false;
        let z = xc[i] - x[i];
        c = step(&c, dt, &p);
        let w = m.row(i);
        let mw = m.middle(&w);
        slope += dt * curve + g[i] * g[i] + m.theta * g[i] * z - g[i] * dot(&mw, &c);
        curve -= m.theta * g[i] * g[i] + 2.0 * g[i] * dot(&mw, &p) + g[i] * g[i] * dot(&mw, &w);
        curve = curve.max(f64::EPSILON * first);
        p = step(&p, g[i], &w);
        d[i] = 0.0;
        best = -slope / curve;
        if d.iter().all(|&d| d == 0.0) {
            best = 0.0;
            break;
        }
    }
    let best = best.max(0.0);
    let t = old + best;
    for i in 0..n {
        if d[i] != 0.0 {
            xc[i] = x[i] + t * d[i];
        }
    }
    (xc, step(&c, best, &p), free)
}

/// The minimum of the model over the free variables, brought back into the box.
fn subspace_minimum(
    x: &[f64],
    g: &[f64],
    b: &Bounds,
    m: &Memory,
    (xc, c, free): (Vec<f64>, Vec<f64>, Vec<bool>),
) -> Vec<f64> {
    let at: Vec<usize> = (0..x.len()).filter(|&i| free[i]).collect();
    if at.is_empty() || m.len() == 0 {
        return xc;
    }
    let k = 2 * m.len();
    let scale = |j: usize| if j < k / 2 { 1.0 } else { m.theta };
    let columns = m.columns(&at);
    let mut r: Vec<f64> = at
        .iter()
        .map(|&i| g[i] + m.theta * (xc[i] - x[i]))
        .collect();
    if c.iter().any(|&c| c != 0.0) {
        for (j, mc) in m.middle(&c).into_iter().enumerate() {
            add_to(&mut r, -mc * scale(j), &columns[j]);
        }
    }
    // (I - M W'ZZ'W / theta)^-1 M W'Z r
    let wr: Vec<f64> = (0..k)
        .map(|j| scale(j) * fast_dot(&columns[j], &r))
        .collect();
    let ww = m.products(&columns);
    let mv = m.middle(&wr);
    let mw: Vec<Vec<f64>> = (0..k).map(|j| m.middle(ww.col_as_slice(j))).collect();
    let system = Mat::from_fn(k, k, |i, j| {
        f64::from(u8::from(i == j)) - mw[j][i] / m.theta
    });
    let mut v = Mat::from_fn(k, 1, |i, _| mv[i]);
    Lu::new(system.as_ref(), faer::Par::Seq).solve(Trans::No, v.as_mut(), faer::Par::Seq);
    let mut d: Vec<f64> = r.iter().map(|r| -r / m.theta).collect();
    for (j, column) in columns.iter().enumerate() {
        add_to(&mut d, -v[(j, 0)] * scale(j) / (m.theta * m.theta), column);
    }
    if d.iter().any(|d| !d.is_finite()) {
        return xc;
    }
    let mut out = xc.clone();
    for (&i, d) in at.iter().zip(&d) {
        out[i] = (xc[i] + d).max(b.lower[i]).min(b.upper[i]);
    }
    if dot(&step(&out, -1.0, x), g) <= 0.0 {
        return out;
    }
    // The projection leads uphill: go straight, up to the first bound.
    let mut alpha = 1.0f64;
    for (&i, &d) in at.iter().zip(&d) {
        if d > 0.0 {
            alpha = alpha.min((b.upper[i] - xc[i]) / d);
        } else if d < 0.0 {
            alpha = alpha.min((b.lower[i] - xc[i]) / d);
        }
    }
    let mut out = xc;
    for (&i, &d) in at.iter().zip(&d) {
        out[i] = (out[i] + alpha * d).max(b.lower[i]).min(b.upper[i]);
    }
    out
}

/// The largest element of the gradient, as far as the box lets one follow it.
fn projected_norm(x: &[f64], g: &[f64], b: &Bounds) -> f64 {
    (0..x.len())
        .map(|i| {
            if g[i] < 0.0 {
                g[i].max(x[i] - b.upper[i])
            } else {
                g[i].min(x[i] - b.lower[i])
            }
        })
        .fold(0.0, |m: f64, v| if v.is_nan() { v } else { m.max(v.abs()) })
}

/// `minimize(method="l-bfgs-b")`: a quasi-Newton method for many variables, with bounds.
pub fn lbfgsb(
    f: ScalarFn<'_>,
    x0: &Array,
    gradient: Derivative<'_>,
    options: LimitedMemory,
    mut callback: Option<Callback<'_>>,
) -> Result<Minimum> {
    let mut x = elements(x0)?;
    let n = x.len();
    let b = options.bounds.clone().unwrap_or_else(|| Bounds::none(n));
    b.check(n)?;
    if options.maxls == 0 || options.maxcor == 0 {
        return Err(value("maxls and maxcor must be positive."));
    }
    b.clip(&mut x);
    let bounded = |i: usize| (b.lower[i].is_finite(), b.upper[i].is_finite());
    let constrained = (0..n).any(|i| bounded(i) != (false, false));
    let boxed = (0..n).all(|i| bounded(i) == (true, true));
    let mut o = Objective::new(f, gradient, b.clone());
    let mut fx = o.value(&x)?;
    let mut g = o.gradient(&x)?;
    let mut m = Memory::new(options.maxcor);
    let mut nit = 0;
    let mut status = (projected_norm(&x, &g, &b) <= options.gtol).then_some(Status::Converged);
    while status.is_none() {
        let target = if !constrained && m.len() > 0 {
            subspace_minimum(
                &x,
                &g,
                &b,
                &m,
                (x.clone(), vec![0.0; 2 * m.len()], vec![true; n]),
            )
        } else {
            subspace_minimum(&x, &g, &b, &m, cauchy_point(&x, &g, &b, &m))
        };
        let d = step(&target, -1.0, &x);
        let length = norm(&d);
        // How far the box lets a step go.
        let mut most = 1e10;
        if constrained {
            if nit == 0 {
                most = 1.0;
            } else {
                for i in 0..n {
                    let room = if d[i] < 0.0 {
                        b.lower[i] - x[i]
                    } else {
                        b.upper[i] - x[i]
                    };
                    if d[i] != 0.0 && room.is_finite() {
                        most = f64::min(most, (room / d[i]).max(0.0));
                    }
                }
            }
        }
        let mut stp = if nit == 0 && !boxed {
            (1.0 / length).min(most)
        } else {
            1.0
        };
        let slope0 = dot(&g, &d);
        let (mut s, mut task) = Search::new([1e-3, 0.9, 0.1], [0.0, most], stp, fx, slope0);
        let (mut new_x, mut new_f, mut new_g) = (x.clone(), fx, g.clone());
        let mut tries = 0;
        let mut failed = slope0 >= 0.0 || task == Task::Error;
        while !failed && task == Task::Evaluate {
            if tries >= options.maxls {
                failed = true;
                break;
            }
            new_x = if stp == 1.0 {
                target.clone()
            } else {
                step(&x, stp, &d)
            };
            b.clip(&mut new_x);
            new_f = o.value(&new_x)?;
            new_g = o.gradient(&new_x)?;
            tries += 1;
            (stp, task) = s.next(stp, new_f, dot(&new_g, &d));
        }
        if failed {
            if m.len() == 0 {
                status = Some(Status::PrecisionLoss);
                break;
            }
            m.clear(); // start again from the steepest descent
            continue;
        }
        let (old_f, old_g, old_x) = (fx, g, x);
        (x, fx, g) = (new_x, new_f, new_g);
        nit += 1;
        if let Some(c) = &mut callback
            && c(&array(&x), fx)?
        {
            status = Some(Status::Stopped);
            break;
        }
        status = if nit >= options.maxiter {
            Some(Status::MaxIterations)
        } else if o.nfev > options.maxfun {
            Some(Status::MaxEvaluations)
        } else if projected_norm(&x, &g, &b) <= options.gtol {
            Some(Status::Converged)
        } else if old_f - fx <= options.ftol * old_f.abs().max(fx.abs()).max(1.0) {
            Some(Status::SmallDecrease)
        } else if fx.is_nan() {
            Some(Status::PrecisionLoss)
        } else {
            None
        };
        if status.is_some() {
            break;
        }
        let y = step(&g, -1.0, &old_g);
        let sk = step(&x, -1.0, &old_x);
        let curved = dot(&y, &sk) > f64::EPSILON * -slope0 * stp;
        if curved && !m.add(sk, y) {
            m.clear();
        }
    }
    let shape = [m.len(), n];
    let rows = |v: &[Vec<f64>]| Array::from_vec(v.concat(), &shape);
    Ok(Minimum {
        x: array(&x),
        fun: fx,
        jac: Some(array(&g)),
        hess_inv: None,
        corrections: Some((rows(&m.s)?, rows(&m.y)?)),
        simplex: None,
        directions: None,
        hess: None,
        nit,
        nfev: o.nfev,
        njev: o.njev,
        nhev: 0,
        status: status.expect("the loop ends with one"),
    })
}
