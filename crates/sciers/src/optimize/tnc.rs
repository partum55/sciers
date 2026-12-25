//! `minimize(method="TNC")`: S. G. Nash's truncated Newton method with bounds, after J.-S. Roy's TNC, which SciPy
//! bundles. See `THIRD_PARTY.md`.

use numers::{Array, Result};

use super::diff::Objective;
use super::vector::{array, dot, elements, value};
use super::{Bounds, Callback, Derivative, ScalarFn};

const EPS: f64 = f64::EPSILON;

/// The settings of [`tnc`]. Where a number is negative, the usual value is taken.
#[derive(Clone, Debug)]
pub struct TncOptions {
    pub bounds: Option<Bounds>,
    /// What each variable is divided by; by default the width of its bounds, or `1 + |x0|`.
    pub scale: Option<Vec<f64>>,
    /// What is taken from each variable; by default the middle of its bounds, or `x0`.
    pub offset: Option<Vec<f64>>,
    /// Evaluations of the Hessian times a vector in one iteration; by default `n / 2`, from 1 to 50.
    pub max_cg: Option<usize>,
    /// Evaluations of the function; by default `max(100, 10 n)`. Differences are not counted.
    pub max_fun: Option<usize>,
    /// How exact the line search is, from 0 to 1; 0.25 by default.
    pub eta: f64,
    /// The longest step of the line search; it grows where needed.
    pub stepmx: f64,
    /// The relative accuracy of the function, for the differences of the gradient.
    pub accuracy: f64,
    /// A guess of the least value of the function.
    pub fmin: f64,
    /// Stop when the value changes less than this.
    pub ftol: f64,
    /// Stop when the scaled variables change less than this.
    pub xtol: f64,
    /// Stop when the projected scaled gradient is shorter than this.
    pub pgtol: f64,
    /// The decimal logarithm of the gradient's length beyond which the function is rescaled; 1.3 by default.
    pub rescale: f64,
    /// What to print to the standard error: 1 each iteration, 2 what happens, 8 why it ends, added together.
    pub messages: u32,
}

impl Default for TncOptions {
    fn default() -> Self {
        TncOptions {
            bounds: None,
            scale: None,
            offset: None,
            max_cg: None,
            max_fun: None,
            eta: -1.0,
            stepmx: 0.0,
            accuracy: 0.0,
            fmin: 0.0,
            ftol: -1.0,
            xtol: -1.0,
            pgtol: -1.0,
            rescale: -1.0,
            messages: 0,
        }
    }
}

/// Why [`tnc`] stopped. The numbers are those of TNC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TncStatus {
    /// The projected gradient is zero.
    LocalMinimum = 0,
    /// The value no longer changes.
    ValueConverged = 1,
    /// The variables no longer change.
    VariablesConverged = 2,
    /// `max_fun` evaluations are made.
    MaxEvaluations = 3,
    /// No lower point is found along the direction.
    LineSearchFailed = 4,
    /// The bounds fix all variables.
    Constant = 5,
    /// No step can be made.
    NoProgress = 6,
}

/// The result of [`tnc`].
#[derive(Clone, Debug)]
pub struct Tnc {
    pub x: Array,
    pub fun: f64,
    /// The gradient at `x`, NaN for the variables that the bounds fix.
    pub jac: Array,
    /// Iterations.
    pub nit: usize,
    /// Calls of the function, differences included.
    pub nfev: usize,
    pub status: TncStatus,
}

/// Prints to the standard error if `messages` asks for this level.
fn say(level: u32, messages: u32, text: impl FnOnce() -> String) {
    if messages & level != 0 {
        eprintln!("{}", text());
    }
}

/// A number as C's `%.*E` writes it.
fn scientific(v: f64, digits: usize) -> String {
    let s = format!("{v:.digits$E}");
    match s.split_once('E') {
        Some((m, e)) => format!("{m}E{:+03}", e.parse().unwrap_or(0i32)),
        None => s.to_uppercase(),
    }
}

fn print_iteration(f: f64, g: &[f64], nit: usize, nfev: usize, pivot: &[f64]) {
    let gtg: f64 = g
        .iter()
        .zip(pivot)
        .filter(|(_, p)| **p == 0.0)
        .map(|(g, _)| g * g)
        .sum();
    eprintln!(
        " {nit:4} {nfev:4} {:>22}  {:>15}",
        scientific(f, 15),
        scientific(gtg, 8)
    );
}

/// The Euclidean norm, scaled so that it does not overflow.
fn norm(x: &[f64]) -> f64 {
    let (mut sum, mut scale) = (1.0, 0.0f64);
    for &v in x.iter().filter(|&&v| v != 0.0) {
        let v = v.abs();
        if scale < v {
            let ratio = scale / v;
            sum = 1.0 + sum * ratio * ratio;
            scale = v;
        } else {
            let ratio = v / scale;
            sum += ratio * ratio;
        }
    }
    scale * sum.sqrt()
}

/// Zeroes the elements of the variables held at a bound.
fn project(x: &mut [f64], pivot: &[f64]) {
    for (x, &p) in x.iter_mut().zip(pivot) {
        if p != 0.0 {
            *x = 0.0;
        }
    }
}

fn add_scaled(a: f64, x: &[f64], y: &mut [f64]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

fn negated(x: &[f64]) -> Vec<f64> {
    x.iter().map(|v| -v).collect()
}

/// The problem in the scaled variables.
struct Scaled<'f, 'g> {
    o: Objective<'f, 'g>,
    low: Vec<f64>,
    up: Vec<f64>,
    scale: Vec<f64>,
    offset: Vec<f64>,
    fscale: f64,
    /// Evaluations that count against `max_fun`.
    nfev: usize,
}

impl Scaled<'_, '_> {
    fn coerce(&self, x: &mut [f64]) {
        for ((x, &l), &u) in x.iter_mut().zip(&self.low).zip(&self.up) {
            if *x < l {
                *x = l;
            } else if *x > u {
                *x = u;
            }
        }
    }

    fn unscaled(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(&self.scale)
            .zip(&self.offset)
            .map(|((x, s), o)| x * s + o)
            .collect()
    }

    fn scale_gradient(&self, g: &[f64]) -> Vec<f64> {
        g.iter()
            .zip(&self.scale)
            .map(|(g, s)| g * (s * self.fscale))
            .collect()
    }

    /// The value and the gradient at a point of the scaled variables.
    fn evaluate(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>)> {
        let mut x = self.unscaled(x);
        self.coerce(&mut x);
        self.nfev += 1;
        Ok((self.o.value(&x)?, self.o.gradient(&x)?))
    }

    /// Which variables a bound holds: -1 the lower, 1 the upper, 2 it has no room, 0 none.
    fn pivots(&self, x: &[f64]) -> Vec<f64> {
        (0..x.len())
            .map(|i| {
                let (l, u) = (self.low[i], self.up[i]);
                let y = x[i] * self.scale[i] + self.offset[i];
                if self.scale[i] == 0.0 {
                    2.0
                } else if l != f64::NEG_INFINITY && y - l <= EPS * 10.0 * (l.abs() + 1.0) {
                    -1.0
                } else if u != f64::INFINITY && y - u >= EPS * 10.0 * (u.abs() + 1.0) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// The longest step along `dir` that stays inside the bounds, at most `step`.
    fn step_max(&self, mut step: f64, x: &[f64], dir: &[f64], pivot: &[f64]) -> f64 {
        for i in 0..x.len() {
            if pivot[i] == 0.0 && dir[i] != 0.0 {
                let limit = if dir[i] < 0.0 {
                    self.low[i]
                } else {
                    self.up[i]
                };
                let t = (limit - self.offset[i]) / self.scale[i] - x[i];
                if (dir[i] < 0.0 && t > step * dir[i]) || (dir[i] >= 0.0 && t < step * dir[i]) {
                    step = t / dir[i];
                }
            }
        }
        step
    }

    /// Holds the variables that the step along `p` has brought to a bound; whether there are any.
    fn add_constraints(&self, x: &mut [f64], p: &[f64], pivot: &mut [f64]) -> bool {
        let mut added = false;
        for i in 0..x.len() {
            if pivot[i] != 0.0 || p[i] == 0.0 {
                continue;
            }
            let (l, u) = (self.low[i], self.up[i]);
            let y = x[i] * self.scale[i] + self.offset[i];
            let held = if p[i] < 0.0 && l != f64::NEG_INFINITY {
                (y - l <= EPS * 10.0 * (l.abs() + 1.0)).then_some((-1.0, l))
            } else if u != f64::INFINITY {
                (u - y <= EPS * 10.0 * (u.abs() + 1.0)).then_some((1.0, u))
            } else {
                None
            };
            if let Some((side, limit)) = held {
                pivot[i] = side;
                x[i] = (limit - self.offset[i]) / self.scale[i];
                added = true;
            }
        }
        added
    }
}

/// Releases the variable whose bound holds it most wrongly; whether there is one.
fn remove_constraint(
    gtp: f64,
    gnorm: f64,
    pgtol: f64,
    f: f64,
    f_last: f64,
    g: &[f64],
    pivot: &mut [f64],
) -> bool {
    if f_last - f <= gtp * -0.5 && gnorm > pgtol {
        return false;
    }
    let (mut imax, mut cmax) = (None, 0.0);
    for i in 0..g.len() {
        if pivot[i] == 2.0 {
            continue;
        }
        let t = -pivot[i] * g[i];
        if t < cmax {
            cmax = t;
            imax = Some(i);
        }
    }
    if let Some(i) = imax {
        pivot[i] = 0.0;
    }
    imax.is_some()
}

/// The pairs of steps and changes of the gradient that precondition the conjugate gradients.
struct Memory {
    /// The last step and change.
    sk: Vec<f64>,
    yk: Vec<f64>,
    /// Their sums since the last reset.
    sr: Vec<f64>,
    yr: Vec<f64>,
    yksk: f64,
    yrsr: f64,
    /// There are none yet.
    empty: bool,
    reset: bool,
}

/// The self-scaled BFGS update of `hv`, with `gamma = 1`.
fn update(s: &[f64], hv: &[f64], hy: &[f64], ys: f64, yhy: f64, vs: f64, vhy: f64) -> Vec<f64> {
    let (delta, beta) = if ys == 0.0 {
        (0.0, 0.0)
    } else {
        ((yhy / ys + 1.0) * vs / ys - vhy / ys, -vs / ys)
    };
    (0..s.len())
        .map(|i| hv[i] + delta * s[i] + beta * hy[i])
        .collect()
}

impl Memory {
    /// `g` times the preconditioner, the inverse of the diagonal `d` with up to two updates.
    fn solve(&self, g: &[f64], d: &[f64]) -> Vec<f64> {
        let divided = |v: &[f64]| {
            v.iter()
                .zip(d)
                .map(|(v, d)| v * (1.0 / d))
                .collect::<Vec<_>>()
        };
        if self.empty {
            return g.iter().zip(d).map(|(g, d)| g / d).collect();
        }
        let (mut hg, mut hyk) = (divided(g), divided(&self.yk));
        if !self.reset {
            let hyr = divided(&self.yr);
            let yrhyr = dot(&self.yr, &hyr);
            hg = update(
                &self.sr,
                &hg,
                &hyr,
                self.yrsr,
                yrhyr,
                dot(g, &self.sr),
                dot(g, &hyr),
            );
            hyk = update(
                &self.sr,
                &hyk,
                &hyr,
                self.yrsr,
                yrhyr,
                dot(&self.yk, &self.sr),
                dot(&self.yk, &hyr),
            );
        }
        update(
            &self.sk,
            &hg,
            &hyk,
            self.yksk,
            dot(&self.yk, &hyk),
            dot(g, &self.sk),
            dot(g, &hyk),
        )
    }

    /// The diagonal for the next iteration's scaling, from the diagonal `d` and the pairs.
    fn diagonal(&self, d: &[f64]) -> Vec<f64> {
        if self.empty {
            return d.to_vec();
        }
        let nonzero = |v: f64| if v == 0.0 { 1.0 } else { v };
        let (yksk, yrsr) = (nonzero(self.yksk), nonzero(self.yrsr));
        let n = d.len();
        let times_d = |v: &[f64]| v.iter().zip(d).map(|(v, d)| d * v).collect::<Vec<_>>();
        if self.reset {
            let sds = nonzero(dot(&self.sk, &times_d(&self.sk)));
            (0..n)
                .map(|i| {
                    d[i] - d[i] * d[i] * self.sk[i] * self.sk[i] / sds
                        + self.yk[i] * self.yk[i] / yksk
                })
                .collect()
        } else {
            let mut bsk = times_d(&self.sr);
            let sds = nonzero(dot(&self.sr, &bsk));
            let srds = dot(&self.sk, &bsk);
            let yrsk = dot(&self.yr, &self.sk);
            let mut e = vec![0.0; n];
            for i in 0..n {
                bsk[i] = d[i] * self.sk[i] - bsk[i] * srds / sds + self.yr[i] * yrsk / yrsr;
                e[i] = d[i] - d[i] * d[i] * self.sr[i] * self.sr[i] / sds
                    + self.yr[i] * self.yr[i] / yrsr;
            }
            let sds = nonzero(dot(&self.sk, &bsk));
            for i in 0..n {
                e[i] -= bsk[i] * bsk[i] / sds + self.yk[i] * self.yk[i] / yksk;
            }
            e
        }
    }
}

/// A search direction: a Newton step by preconditioned conjugate gradients, cut short once the model falls enough.
#[allow(clippy::too_many_arguments)]
fn direction(
    pb: &mut Scaled<'_, '_>,
    memory: &Memory,
    diagonal: &mut Vec<f64>,
    x: &[f64],
    g: &[f64],
    pivot: &[f64],
    (max_cg, max_fun): (usize, usize),
    accuracy: f64,
    gnorm: f64,
    xnorm: f64,
) -> Result<Vec<f64>> {
    let n = x.len();
    let mut steepest = negated(g);
    project(&mut steepest, pivot);
    if max_cg == 0 {
        return Ok(steepest);
    }
    let tol = 1e-12;
    let (mut qold, mut rzold) = (0.0, 0.0);
    let mut emat = memory.diagonal(diagonal);
    let mut r = negated(g);
    let (mut v, mut z) = (vec![0.0; n], vec![0.0; n]);
    for k in 0..max_cg {
        project(&mut r, pivot);
        let mut zk = memory.solve(&r, diagonal);
        project(&mut zk, pivot);
        let rz = dot(&r, &zk);
        if rz / gnorm < tol || pb.nfev + 1 >= max_fun {
            if k == 0 {
                z = steepest;
            }
            break;
        }
        let beta = if k == 0 { 0.0 } else { rz / rzold };
        for i in 0..n {
            v[i] = zk[i] + beta * v[i];
        }
        project(&mut v, pivot);
        // The Hessian times `v`, from the gradient at a point near by.
        let delta = accuracy * (xnorm + 1.0);
        let near: Vec<f64> = x.iter().zip(&v).map(|(x, v)| x + delta * v).collect();
        let (_, gradient) = pb.evaluate(&near)?;
        let mut gv = pb.scale_gradient(&gradient);
        let inverse = 1.0 / delta;
        for i in 0..n {
            gv[i] = if pb.scale[i] == 0.0 {
                0.0
            } else {
                (gv[i] - g[i]) * inverse
            };
        }
        project(&mut gv, pivot);
        let vgv = dot(&v, &gv);
        if vgv / gnorm < tol {
            if k == 0 {
                z = negated(&memory.solve(g, diagonal));
                project(&mut z, pivot);
            }
            break;
        }
        let (vr, vv) = (1.0 / dot(&v, &r), 1.0 / vgv);
        for i in 0..n {
            emat[i] += -r[i] * r[i] * vr + gv[i] * gv[i] * vv;
            if emat[i] <= 1e-6 {
                emat[i] = 1.0;
            }
        }
        let alpha = rz / vgv;
        add_scaled(alpha, &v, &mut z);
        add_scaled(-alpha, &gv, &mut r);
        let gtp = dot(&z, g);
        let qnew = (gtp + dot(&r, &z)) * 0.5;
        if (k + 1) as f64 * (1.0 - qold / qnew) <= 0.5 {
            break;
        }
        if gtp > 0.0 {
            add_scaled(-alpha, &v, &mut z);
            break;
        }
        (qold, rzold) = (qnew, rz);
    }
    *diagonal = emat;
    Ok(z)
}

/// Gill and Murray's search for a step length by cubic interpolation, one evaluation at a time.
struct Search {
    reltol: f64,
    abstol: f64,
    tnytol: f64,
    fpresn: f64,
    xbnd: f64,
    /// The next point, from the best one.
    u: f64,
    fu: f64,
    gu: f64,
    /// The best step, and the value and slope there.
    xmin: f64,
    fmin: f64,
    gmin: f64,
    /// The second best.
    xw: f64,
    fw: f64,
    gw: f64,
    /// The interval of uncertainty.
    a: f64,
    b: f64,
    oldf: f64,
    b1: f64,
    scxbnd: f64,
    e: f64,
    step: f64,
    factor: f64,
    bracketed: bool,
    gtest1: f64,
    gtest2: f64,
    tol: f64,
}

#[derive(PartialEq)]
enum Outcome {
    Found,
    Evaluate,
    Failed,
}

impl Search {
    fn start(&mut self, eta: f64) -> Outcome {
        if self.u <= 0.0 || self.xbnd <= self.tnytol || self.gu > 0.0 {
            return Outcome::Failed;
        }
        if self.xbnd < self.abstol {
            self.abstol = self.xbnd;
        }
        self.tol = self.abstol;
        (self.oldf, self.fmin, self.fw) = (self.fu, self.fu, self.fu);
        (self.gw, self.gmin) = (self.gu, self.gu);
        self.step = self.u;
        self.factor = 5.0;
        self.scxbnd = self.xbnd;
        self.b = self.scxbnd + self.reltol * self.scxbnd.abs() + self.abstol;
        self.e = self.b + self.b;
        self.b1 = self.b;
        self.gtest1 = -1e-4 * self.gu;
        self.gtest2 = -eta * self.gu;
        self.next_point()
    }

    /// Takes `step` as the next point, not past the bound and not too close to the best one.
    fn next_point(&mut self) -> Outcome {
        if self.step >= self.scxbnd {
            self.step = self.scxbnd;
            self.scxbnd -= (self.reltol * self.xbnd.abs() + self.abstol) / (1.0 + self.reltol);
        }
        self.u = self.step;
        if self.step.abs() < self.tol && self.step < 0.0 {
            self.u = -self.tol;
        }
        if self.step.abs() < self.tol && self.step >= 0.0 {
            self.u = self.tol;
        }
        Outcome::Evaluate
    }

    /// Takes the value `fu` and the slope `gu` at `xmin + u`.
    fn advance(&mut self) -> Outcome {
        let mut moved = false;
        if self.fu <= self.fmin {
            let chordu = self.oldf - (self.xmin + self.u) * self.gtest1;
            if self.fu > chordu {
                // Not enough decrease: the upper bound moves here.
                let chordm = self.oldf - self.xmin * self.gtest1;
                self.gu = -self.gmin;
                let mut denom = chordm - self.fmin;
                if denom.abs() < 1e-15 {
                    denom = if chordm - self.fmin < 0.0 {
                        -1e-15
                    } else {
                        1e-15
                    };
                }
                if self.xmin != 0.0 {
                    self.gu = self.gmin * (chordu - self.fu) / denom;
                }
                self.fu = 0.5 * self.u * (self.gmin + self.gu) + self.fmin;
                if self.fu < self.fmin {
                    self.fu = self.fmin;
                }
            } else {
                (self.fw, self.fmin) = (self.fmin, self.fu);
                (self.gw, self.gmin) = (self.gmin, self.gu);
                self.xmin += self.u;
                self.a -= self.u;
                self.b -= self.u;
                self.xw = -self.u;
                self.scxbnd -= self.u;
                if self.gu <= 0.0 {
                    self.a = 0.0;
                } else {
                    self.b = 0.0;
                    self.bracketed = true;
                }
                self.tol = self.xmin.abs() * self.reltol + self.abstol;
                moved = true;
            }
        }
        if !moved {
            if self.u < 0.0 {
                self.a = self.u;
            } else {
                self.b = self.u;
                self.bracketed = true;
            }
            (self.xw, self.fw, self.gw) = (self.u, self.fu, self.gu);
        }

        let mut twotol = self.tol + self.tol;
        let middle = 0.5 * (self.a + self.b);
        let converged = middle.abs() <= twotol - 0.5 * (self.b - self.a)
            || (self.gmin.abs() <= self.gtest2
                && self.fmin < self.oldf
                && ((self.xmin - self.xbnd).abs() > self.tol || !self.bracketed));
        if converged {
            if self.xmin != 0.0 {
                return Outcome::Found;
            }
            if (self.oldf - self.fw).abs() <= self.fpresn {
                return Outcome::Failed;
            }
            self.tol *= 0.1;
            if self.tol < self.tnytol {
                return Outcome::Failed;
            }
            self.reltol *= 0.1;
            self.abstol *= 0.1;
            twotol *= 0.1;
        }

        // A cubic through the two best points.
        let (mut r, mut q, mut s) = (0.0, 0.0, 0.0);
        if self.e.abs() > self.tol {
            r = 3.0 * (self.fmin - self.fw) / self.xw + self.gmin + self.gw;
            let absr = r.abs();
            q = absr;
            let mut no_root = false;
            if self.gw != 0.0 && self.gmin != 0.0 {
                let (abgw, abgmin) = (self.gw.abs(), self.gmin.abs());
                s = abgmin.sqrt() * abgw.sqrt();
                if self.gw / abgw * self.gmin > 0.0 {
                    if r >= s || r <= -s {
                        q = (r + s).abs().sqrt() * (r - s).abs().sqrt();
                    } else {
                        (r, q) = (0.0, 0.0);
                        no_root = true;
                    }
                } else {
                    // The root of r*r + s*s, without underflow and overflow.
                    let rtsmll = EPS;
                    let big = 1.0 / (EPS * EPS);
                    let (small, scale) = if absr >= s { (s, absr) } else { (absr, s) };
                    let p = if scale > rtsmll { scale * rtsmll } else { 0.0 };
                    let mut sumsq = 1.0;
                    if small >= p {
                        let ratio = small / scale;
                        sumsq = 1.0 + ratio * ratio;
                    }
                    sumsq = sumsq.sqrt();
                    q = if scale < big / sumsq {
                        scale * sumsq
                    } else {
                        big
                    };
                }
            }
            if !no_root {
                if self.xw < 0.0 {
                    q = -q;
                }
                s = self.xw * (self.gmin - r - q);
                q = self.gw - self.gmin + q + q;
                if q > 0.0 {
                    s = -s;
                }
                if q <= 0.0 {
                    q = -q;
                }
                r = self.e;
                if self.b1 != self.step || self.bracketed {
                    self.e = self.step;
                }
            }
        }

        // Bounds for the step length.
        let mut a1 = self.a;
        self.b1 = self.b;
        self.step = middle;
        if !self.bracketed || (self.a == 0.0 && self.xw < 0.0) || (self.b == 0.0 && self.xw > 0.0) {
            if self.bracketed {
                let d1 = self.xw;
                let d2 = if self.a == 0.0 { self.b } else { self.a };
                self.u = -d1 / d2;
                self.step = 5.0 * d2 * (0.1 + 1.0 / self.u) / 11.0;
                if self.u < 1.0 {
                    self.step = 0.5 * d2 * self.u.sqrt();
                }
            } else {
                self.step = -self.factor * self.xw;
                if self.step > self.scxbnd {
                    self.step = self.scxbnd;
                }
                if self.step != self.scxbnd {
                    self.factor *= 5.0;
                }
            }
            if self.step <= 0.0 {
                a1 = self.step;
            }
            if self.step > 0.0 {
                self.b1 = self.step;
            }
        }

        // The interpolated step is taken only if it is inside and short enough.
        if s.abs() <= (0.5 * q * r).abs() || s <= q * a1 || s >= q * self.b1 {
            self.e = self.b - self.a;
        } else {
            self.step = s / q;
            if self.step - self.a < twotol || self.b - self.step < twotol {
                self.step = if middle <= 0.0 { -self.tol } else { self.tol };
            }
        }
        self.next_point()
    }
}

#[derive(PartialEq)]
enum Line {
    Found,
    MaxEvaluations,
    Failed,
}

/// Searches along `p` from `x` for a point lower enough, at most `xbnd` far; moves `x`, `f` and the gradient `g`
/// there if it finds one.
#[allow(clippy::too_many_arguments)]
fn line_search(
    pb: &mut Scaled<'_, '_>,
    pivot: &[f64],
    (eta, ftol): (f64, f64),
    xbnd: f64,
    p: &[f64],
    x: &mut [f64],
    f: &mut f64,
    alpha: f64,
    g: &mut Vec<f64>,
    max_fun: usize,
) -> Result<(Line, f64)> {
    let gu = dot(&pb.scale_gradient(g), p);
    let mut at = x.to_vec();
    project(&mut at, pivot);
    let xnorm = norm(&at);
    let pe = norm(p) + EPS;
    let mut search = Search {
        reltol: EPS.sqrt() * (xnorm + 1.0) / pe,
        abstol: -EPS * (1.0 + f.abs()) / (gu - EPS),
        tnytol: EPS * (xnorm + 1.0) / pe,
        fpresn: ftol,
        xbnd,
        u: alpha,
        fu: *f,
        gu,
        xmin: alpha,
        fmin: *f,
        gmin: 0.0,
        xw: 0.0,
        fw: 0.0,
        gw: 0.0,
        a: 0.0,
        b: 0.0,
        oldf: 0.0,
        b1: 0.0,
        scxbnd: 0.0,
        e: 0.0,
        step: 0.0,
        factor: 0.0,
        bracketed: false,
        gtest1: 0.0,
        gtest2: 0.0,
        tol: 0.0,
    };
    let mut outcome = search.start(eta);
    if outcome == Outcome::Evaluate {
        search.xmin = 0.0;
    }
    let mut best = Vec::new();
    let mut count = 0;
    while outcome == Outcome::Evaluate {
        count += 1;
        if count > 64 || pb.nfev >= max_fun {
            break;
        }
        let ualpha = search.xmin + search.u;
        let point: Vec<f64> = x.iter().zip(p).map(|(x, p)| x + ualpha * p).collect();
        let (value, gradient) = pb.evaluate(&point)?;
        search.fu = value * pb.fscale;
        search.gu = dot(&pb.scale_gradient(&gradient), p);
        outcome = search.advance();
        if search.xmin == ualpha {
            best = gradient;
        }
    }
    let line = if outcome == Outcome::Found {
        *f = search.fmin;
        add_scaled(search.xmin, p, x);
        g.clone_from(&best);
        Line::Found
    } else if count > 64 || outcome != Outcome::Evaluate {
        Line::Failed
    } else {
        Line::MaxEvaluations
    };
    Ok((line, search.xmin))
}

struct Settings {
    max_cg: usize,
    max_fun: usize,
    eta: f64,
    stepmx: f64,
    accuracy: f64,
    fmin: f64,
    ftol: f64,
    xtol: f64,
    pgtol: f64,
    rescale: f64,
    messages: u32,
}

/// The iterations. `x` is scaled here, `f` and `gfull` are the value and the unscaled gradient at it.
fn iterate(
    pb: &mut Scaled<'_, '_>,
    x: &mut [f64],
    f: &mut f64,
    mut gfull: Vec<f64>,
    s: Settings,
    nit: &mut usize,
    callback: &mut dyn FnMut(&[f64], f64) -> Result<()>,
) -> Result<TncStatus> {
    let n = x.len();
    let Settings {
        max_cg,
        max_fun,
        eta,
        mut stepmx,
        accuracy,
        fmin,
        ftol,
        xtol,
        pgtol,
        rescale,
        messages,
    } = s;
    let (mut difnew, mut epsred) = (0.0, 0.05);
    let mut icycle = n - 1;
    let mut newcon = true;
    let mut memory = Memory {
        sk: vec![0.0; n],
        yk: vec![0.0; n],
        sr: vec![0.0; n],
        yr: vec![0.0; n],
        yksk: 0.0,
        yrsr: 0.0,
        empty: true,
        reset: false,
    };
    let mut pivot = pb.pivots(x);
    let mut g = pb.scale_gradient(&gfull);
    for i in 0..n {
        if -pivot[i] * g[i] < 0.0 {
            pivot[i] = 0.0;
        }
    }
    project(&mut g, &pivot);
    let mut gnorm = norm(&g);
    let (mut f_constraint, mut f_reset) = (*f, *f);
    let mut diagonal = vec![1.0; n];
    let header = messages & 1 != 0;
    say(1, messages, || {
        "  NIT   NF   F                       GTG".into()
    });
    if header {
        print_iteration(*f / pb.fscale, &gfull, *nit, pb.nfev, &pivot);
    }

    let status = loop {
        if norm(&g) <= pgtol * pb.fscale {
            say(2, messages, || {
                let mut pg = gfull.clone();
                project(&mut pg, &pivot);
                format!("tnc: |pg| = {:e} -> local minimum", norm(&pg) / pb.fscale)
            });
            break TncStatus::LocalMinimum;
        }
        // ponytail: TNC has no limit on iterations, and one without evaluations could repeat for ever.
        if pb.nfev >= max_fun {
            break TncStatus::MaxEvaluations;
        }
        if *nit > 10 * (max_fun + n) {
            break TncStatus::NoProgress;
        }

        let length = norm(&g);
        if length > EPS && length.log10().abs() > rescale {
            let factor = 1.0 / length;
            *f *= factor;
            pb.fscale *= factor;
            gnorm *= factor;
            f_constraint *= factor;
            f_reset *= factor;
            difnew *= factor;
            g.iter_mut().for_each(|g| *g *= factor);
            diagonal.fill(1.0);
            memory.empty = true;
            icycle = n - 1;
            newcon = true;
            say(2, messages, || format!("tnc: fscale = {:e}", pb.fscale));
        }

        let mut projected = x.to_vec();
        project(&mut projected, &pivot);
        let xnorm = norm(&projected);
        let before = pb.nfev;
        let p = direction(
            pb,
            &memory,
            &mut diagonal,
            x,
            &g,
            &pivot,
            (max_cg, max_fun),
            accuracy,
            gnorm,
            xnorm,
        )?;

        if !newcon {
            if memory.reset {
                memory.sr.clone_from(&memory.sk);
                memory.yr.clone_from(&memory.yk);
                f_reset = *f;
                icycle = 1;
            } else {
                add_scaled(1.0, &memory.sk, &mut memory.sr);
                add_scaled(1.0, &memory.yk, &mut memory.yr);
                icycle += 1;
            }
        }

        let old_g = g.clone();
        let old_f = *f;
        let gtp = dot(&p, &g);
        let longest = stepmx / (norm(&p) + EPS);
        let spe = pb.step_max(longest, x, &p, &pivot);
        let mut alpha = 0.0;
        if spe > 0.0 {
            let d = (*f - fmin / pb.fscale).abs();
            let mut first = 1.0;
            if d * 2.0 <= -gtp && d >= EPS {
                first = d * -2.0 / gtp;
            }
            if first >= spe {
                first = spe;
            }
            let (line, found) = line_search(
                pb,
                &pivot,
                (eta, ftol),
                spe,
                &p,
                x,
                f,
                first,
                &mut gfull,
                max_fun,
            )?;
            alpha = found;
            if line == Line::Failed {
                break TncStatus::LineSearchFailed;
            }
            if alpha >= 0.9 * longest {
                stepmx *= 1e2;
                say(2, messages, || format!("tnc: stepmx = {stepmx:e}"));
            }
            if alpha - spe >= -EPS * 10.0 {
                newcon = true;
            } else {
                if line == Line::MaxEvaluations {
                    break TncStatus::MaxEvaluations;
                }
                newcon = false;
            }
        } else {
            newcon = true;
        }
        if newcon {
            if !pb.add_constraints(x, &p, &mut pivot) && pb.nfev == before {
                break TncStatus::NoProgress;
            }
            f_constraint = *f;
        }

        *nit += 1;
        callback(&pb.unscaled(x), *f / pb.fscale)?;

        let difold = difnew;
        difnew = old_f - *f;
        if icycle == 1 {
            if difnew > difold * 2.0 {
                epsred += epsred;
            }
            if difnew < difold * 0.5 {
                epsred *= 0.5;
            }
        }

        g = pb.scale_gradient(&gfull);
        let mut projected = g.clone();
        project(&mut projected, &pivot);
        gnorm = norm(&projected);
        let removed = remove_constraint(
            gtp,
            gnorm,
            pgtol * pb.fscale,
            *f,
            f_constraint,
            &g,
            &mut pivot,
        );
        if removed {
            let mut projected = g.clone();
            project(&mut projected, &pivot);
            gnorm = norm(&projected);
            f_constraint = *f;
        }
        if !removed && !newcon {
            if difnew.abs() <= ftol * pb.fscale {
                say(2, messages, || {
                    format!(
                        "tnc: |fn-fn-1] = {:e} -> convergence",
                        difnew.abs() / pb.fscale
                    )
                });
                break TncStatus::ValueConverged;
            }
            if alpha * norm(&p) <= xtol {
                say(2, messages, || {
                    format!("tnc: |xn-xn-1] = {:e} -> convergence", alpha * norm(&p))
                });
                break TncStatus::VariablesConverged;
            }
        }
        project(&mut g, &pivot);
        if header {
            print_iteration(*f / pb.fscale, &gfull, *nit, pb.nfev, &pivot);
        }

        if !newcon {
            for i in 0..n {
                memory.yk[i] = g[i] - old_g[i];
                memory.sk[i] = alpha * p[i];
            }
            memory.yksk = dot(&memory.yk, &memory.sk);
            if icycle == n - 1 || difnew < epsred * (f_reset - *f) {
                memory.reset = true;
            } else {
                memory.yrsr = dot(&memory.yr, &memory.sr);
                memory.reset = memory.yrsr <= 0.0;
            }
            memory.empty = false;
        }
    };
    if header {
        print_iteration(*f / pb.fscale, &gfull, *nit, pb.nfev, &pivot);
    }
    Ok(status)
}

/// What TNC does with the free variables; `x` is inside the bounds.
fn minimize(
    pb: &mut Scaled<'_, '_>,
    x: &mut [f64],
    o: &TncOptions,
    nit: &mut usize,
    callback: &mut dyn FnMut(&[f64], f64) -> Result<()>,
) -> Result<TncStatus> {
    let n = x.len();
    let max_fun = o.max_fun.unwrap_or_else(|| 100.max(10 * n));
    if max_fun < 1 {
        return Ok(TncStatus::MaxEvaluations);
    }
    pb.nfev += 1;
    let mut f = pb.o.value(x)?;
    let g = pb.o.gradient(x)?;
    let constant =
        (0..n).all(|i| pb.low[i] == pb.up[i] || o.scale.as_ref().is_some_and(|s| s[i] == 0.0));
    if constant {
        return Ok(TncStatus::Constant);
    }
    for i in 0..n {
        let (l, u) = (pb.low[i], pb.up[i]);
        if let Some(scale) = &o.scale {
            pb.scale[i] = scale[i].abs();
            if pb.scale[i] == 0.0 {
                (pb.offset[i], pb.low[i], pb.up[i]) = (x[i], x[i], x[i]);
            } else {
                pb.offset[i] = x[i];
            }
        } else if l != f64::NEG_INFINITY && u != f64::INFINITY {
            (pb.scale[i], pb.offset[i]) = (u - l, (u + l) * 0.5);
        } else {
            (pb.scale[i], pb.offset[i]) = (1.0 + x[i].abs(), x[i]);
        }
        if let Some(offset) = &o.offset {
            pb.offset[i] = offset[i];
        }
    }

    let root = EPS.sqrt();
    let accuracy = if o.accuracy <= EPS { root } else { o.accuracy };
    let settings = Settings {
        max_cg: o.max_cg.unwrap_or_else(|| (n / 2).clamp(1, 50)).min(n),
        max_fun,
        eta: if o.eta < 0.0 || o.eta >= 1.0 {
            0.25
        } else {
            o.eta
        },
        stepmx: if o.stepmx < root * 10.0 {
            1e1
        } else {
            o.stepmx
        },
        accuracy,
        fmin: o.fmin,
        ftol: if o.ftol < 0.0 { accuracy } else { o.ftol },
        xtol: if o.xtol < 0.0 { root } else { o.xtol },
        pgtol: if o.pgtol < 0.0 {
            1e-2 * accuracy.sqrt()
        } else {
            o.pgtol
        },
        rescale: if o.rescale < 0.0 { 1.3 } else { o.rescale },
        messages: o.messages,
    };
    for i in 0..n {
        if pb.scale[i] > 0.0 {
            x[i] = (x[i] - pb.offset[i]) / pb.scale[i];
        }
    }
    let status = iterate(pb, x, &mut f, g, settings, nit, callback)?;
    let mut point = pb.unscaled(x);
    pb.coerce(&mut point);
    x.copy_from_slice(&point);
    Ok(status)
}

/// A local minimum of `fun` inside bounds, by a truncated Newton method: each step solves the Newton equations by
/// conjugate gradients, with the Hessian from differences of `gradient`. `x0` is moved into the bounds. Variables
/// with equal bounds are taken out of the problem. `callback` sees each new point; what it returns changes nothing.
///
/// ```
/// use sciers::Array;
/// use sciers::optimize::{Bounds, Derivative, TncOptions, tnc};
///
/// // The minimum of (x - 3)^2 + (y + 1)^2 with x <= 2.
/// let mut f = |x: &Array| {
///     let x = x.to_vec::<f64>().unwrap();
///     Ok((x[0] - 3.0).powi(2) + (x[1] + 1.0).powi(2))
/// };
/// let options = TncOptions {
///     bounds: Some(Bounds { lower: vec![0.0, -5.0], upper: vec![2.0, 5.0] }),
///     ..Default::default()
/// };
/// let r = tnc(&mut f, &Array::from_vec(vec![1.0, 1.0], &[2])?, Derivative::default(), options, None)?;
/// let x = r.x.to_vec::<f64>().unwrap();
/// assert!((x[0] - 2.0).abs() < 1e-6 && (x[1] + 1.0).abs() < 1e-6);
/// # Ok::<(), sciers::Error>(())
/// ```
///
/// # Errors
///
/// `x0` is not a vector, the bounds, `scale` or `offset` do not fit it, or `fun`, `gradient` or `callback` fail.
pub fn tnc(
    fun: ScalarFn<'_>,
    x0: &Array,
    gradient: Derivative<'_>,
    options: TncOptions,
    mut callback: Option<Callback<'_>>,
) -> Result<Tnc> {
    let mut whole = elements(x0)?;
    let size = whole.len();
    let bounds = options.bounds.clone().unwrap_or_else(|| Bounds::none(size));
    bounds.check(size)?;
    if [&options.scale, &options.offset]
        .into_iter()
        .flatten()
        .any(|v| v.len() != size)
    {
        return Err(value("tnc: vector sizes must be equal"));
    }
    for ((x, &l), &u) in whole.iter_mut().zip(&bounds.lower).zip(&bounds.upper) {
        if *x < l {
            *x = l;
        } else if *x > u {
            *x = u;
        }
    }
    // Variables with equal bounds are taken out, as SciPy does.
    let free: Vec<usize> = (0..size)
        .filter(|&i| bounds.lower[i] != bounds.upper[i])
        .collect();
    for i in 0..size {
        if bounds.lower[i] == bounds.upper[i] {
            whole[i] = bounds.lower[i];
        }
    }
    let pick = |v: &[f64]| free.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let mut x = pick(&whole);
    let n = x.len();
    let fixed = whole.clone();
    let expand = |x: &Array| -> Result<Array> {
        let mut out = fixed.clone();
        for (&i, v) in free.iter().zip(elements(x)?) {
            out[i] = v;
        }
        Ok(array(&out))
    };

    let mut reduced_fun = |x: &Array| fun(&expand(x)?);
    let exact;
    let mut reduced_gradient;
    let gradient = match gradient {
        Derivative::Exact(g) => {
            exact = g;
            reduced_gradient = |x: &Array| {
                let all = elements(&exact(&expand(x)?)?)?;
                if all.len() != size {
                    return Err(value("tnc: gradient must have shape (len(x0),)"));
                }
                Ok(array(&free.iter().map(|&i| all[i]).collect::<Vec<_>>()))
            };
            Derivative::Exact(&mut reduced_gradient)
        }
        Derivative::Approx(mut d) => {
            for step in [&mut d.abs_step, &mut d.rel_step].into_iter().flatten() {
                if step.len() == size {
                    *step = pick(step);
                }
            }
            Derivative::Approx(d)
        }
    };
    let inner = Bounds {
        lower: pick(&bounds.lower),
        upper: pick(&bounds.upper),
    };
    let mut o = options;
    o.scale = o.scale.map(|v| pick(&v));
    o.offset = o.offset.map(|v| pick(&v));
    let mut pb = Scaled {
        low: inner.lower.clone(),
        up: inner.upper.clone(),
        o: Objective::new(&mut reduced_fun, gradient, inner),
        scale: vec![1.0; n],
        offset: vec![0.0; n],
        fscale: 1.0,
        nfev: 0,
    };
    let mut nit = 0;
    let mut report = |x: &[f64], f: f64| -> Result<()> {
        if let Some(callback) = &mut callback {
            callback(&expand(&array(x))?, f)?;
        }
        Ok(())
    };
    let status = if n == 0 {
        TncStatus::Constant
    } else {
        minimize(&mut pb, &mut x, &o, &mut nit, &mut report)?
    };
    say(8, o.messages, || format!("tnc: {}", reason(status)));

    let fun = pb.o.value(&x)?;
    let g = if n == 0 {
        Vec::new()
    } else {
        pb.o.gradient(&x)?
    };
    let nfev = pb.o.nfev;
    let mut jac = vec![f64::NAN; size];
    for (k, &i) in free.iter().enumerate() {
        whole[i] = x[k];
        jac[i] = g[k];
    }
    Ok(Tnc {
        x: array(&whole),
        fun,
        jac: array(&jac),
        nit,
        nfev,
        status,
    })
}

fn reason(status: TncStatus) -> &'static str {
    match status {
        TncStatus::LocalMinimum => "Local minima reach (|pg| ~= 0)",
        TncStatus::ValueConverged => "Converged (|f_n-f_(n-1)| ~= 0)",
        TncStatus::VariablesConverged => "Converged (|x_n-x_(n-1)| ~= 0)",
        TncStatus::MaxEvaluations => "Maximum number of function evaluations reached",
        TncStatus::LineSearchFailed => "Linear search failed",
        TncStatus::Constant => "All lower bounds are equal to the upper bounds",
        TncStatus::NoProgress => "Unable to progress",
    }
}
